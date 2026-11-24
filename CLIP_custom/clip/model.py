from collections import OrderedDict
from typing import Tuple, Union

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
import math
from functools import reduce
from operator import mul
from torchvision import transforms
from timm.models.layers import trunc_normal_

# Fixed (not learned) sine/cosine encoding of the frame index, for the temporal path's grid image.
# The 16 frames of a clip are tiled into a 4x4 grid and resized to one 224x224 image (14x14 patch tokens).
# Each patch token gets the index (1..16) of the frame it falls in; the index map is built at 16x16 and
# resized to 14x14, so tokens on a cell border get an in-between value; the class token gets index 0.
# Each index i is then turned into a D-dim vector [sin(i*f_1), cos(i*f_1), ..., sin(i*f_384), cos(i*f_384)].
#
# PROBLEM 2 (see VisionTransformer.forward): every (sin, cos) pair has length 1, so every token's encoding
# has norm sqrt(D/2) = sqrt(384) = 19.6, whatever the index. The patch embeddings it is added to have
# norm ~14.3, and CLIP's own positional embedding ~0.8. At full size, the encoding outweighs the image.
#   --temporal_pos code      added at full size (released code)
#   --temporal_pos clip+sin  multiplied by a learnable scale that starts at 0.05 (19.6 * 0.05 ~ 1)
#   --temporal_pos clip      not used

class TemporalPositionalEmbedding(nn.Module):
    def __init__(self, channels): # C = 768 Each image patch is represented by a vector of length 768.
        super(TemporalPositionalEmbedding, self).__init__()
        self.channels = channels
        # torch.arange(0, channels, 2) [0,2,4,6,....,766] 384 values 
        self.inv_freq = 1.0 / (10000 ** (torch.arange(0, channels, 2).float() / channels)) #frequencies used by sinusoidal positional encoding

    def forward(self, tensor):
        if len(tensor.shape) == 3: # tensor shape: [batch_size, N, channels]  N = 196 (14x14) + 1 (class token)
            batch_size, N, channels = tensor.shape
            resize_shape = int(math.sqrt(N-1)) #CLIP ViT-B/16 represents a 224×224 input as a 14×14 patch grid.
            num_frame_per_width = 4
            width = int(16 / num_frame_per_width)    # resized frame size
            temp = torch.zeros(batch_size, 16, width, width).to(tensor.device) #uses a temporary 16×16 positional grid in which every frame occupies a 4×4 region.
            for i in range(num_frame_per_width ** 2): #assigns the frame number to every element in its 4×4 map.
                temp[:, i, :, :] = i + 1
            temp = temp.reshape(batch_size, num_frame_per_width, num_frame_per_width, width, width)
            temp = temp.permute(0, 1, 3, 2, 4).reshape(batch_size, 16, 16) #temp is a 16×16 matrix
            resize = transforms.Resize((resize_shape, resize_shape)) #CLIP representation contains 14×14 patch tokens rather than 16×16.
            temp = resize(temp) #16×16 matrix is resized to 14×14.
            emb = temp.view(batch_size, -1)[0] #Add the [CLS] token position
            emb = torch.cat([torch.tensor([0.0]).view(1).to(tensor.device), emb]) # [0,p_1,p_2,.....,p_{196}] 0 is CLS token position, p_i is the position of the i-th patch token in the 14×14 grid.
            emb = torch.einsum("i,j->ij", emb, self.inv_freq.to(tensor.device))   # Convert frame indices into sinusoidal embeddings [N,D]
            emb = torch.stack((emb.sin(), emb.cos()), dim = -1) # calculates the sine and cosine of each element in emb, and stacks them along a new dimension at the end. The resulting tensor has shape [N, D/2, 2], where the last dimension contains the sine and cosine values for each element in emb.
            emb = torch.flatten(emb, -2, -1)
            return emb.repeat(batch_size, 1, 1) # [batch_size, N(197), D(768)] 
        else:
            batch_size, Tt, N, channels = tensor.shape #multiple frames are processed together, and the input tensor has shape [batch_size, Tt, N, channels], where Tt is the number of frames in the temporal path.
            resize_shape = int(math.sqrt(N-1))
            # emb = torch.zeros(batch_size, N, channels)
            num_frame_per_width = 4
            width = int(16 / num_frame_per_width)    # resized frame size
            temp = torch.zeros(batch_size, 16 * Tt, width, width).to(tensor.device)
            for i in range((num_frame_per_width ** 2) * Tt):
                temp[:, i, :, :] = i + 1
            temp = temp.reshape(batch_size, Tt, num_frame_per_width, num_frame_per_width, width, width)
            temp = temp.permute(0, 1, 2, 4, 3, 5).reshape(batch_size, Tt, 16, 16)
            resize = transforms.Resize((resize_shape, resize_shape))
            temp = resize(temp) # [B, Tt, root(N), root(N)]
            emb = temp.view(batch_size, Tt, -1)[0]  # [B, Tt, N]
            emb = torch.cat([torch.tensor([[0.0]]*Tt).to(tensor.device), emb], dim = 1) #[Tt, N]
            emb = emb.view(-1)  # [TtxN]
            emb = torch.einsum("i,j->ij", emb, self.inv_freq.to(tensor.device))   # [N, D/2]
            emb = torch.stack((emb.sin(), emb.cos()), dim = -1)
            emb = torch.flatten(emb, -2, -1).reshape(Tt, N, -1)
            return emb.repeat(batch_size, 1, 1, 1)


class Adapter(nn.Module):
    def __init__(self,
                 d_model: int = 768,
                 bottleneck: int = 128, #down projection size
                 dropout=0.0,
                 init_option="lora", #weight intialization option: "bert" or "lora"
                 adapter_scalar="1.0",
                 adapter_layernorm_option="out"):
        super().__init__()
        self.n_embd = d_model
        self.down_size = bottleneck

        #_before
        self.adapter_layernorm_option = adapter_layernorm_option

        self.adapter_layer_norm_before = None
        if adapter_layernorm_option == "in" or adapter_layernorm_option == "out":
            self.adapter_layer_norm_before = nn.LayerNorm(self.n_embd)

        if adapter_scalar == "learnable_scalar":
            self.scale = nn.Parameter(torch.ones(1))
        else:
            self.scale = float(adapter_scalar)

        self.down_proj = nn.Linear(self.n_embd, self.down_size)
        self.non_linear_func = nn.GELU()
        self.up_proj = nn.Linear(self.down_size, self.n_embd)

        self.dropout = dropout
        if init_option == "bert":
            raise NotImplementedError
        elif init_option == "lora":
            with torch.no_grad():
                nn.init.kaiming_uniform_(self.down_proj.weight, a=math.sqrt(5))
                nn.init.zeros_(self.up_proj.weight)
                nn.init.zeros_(self.down_proj.bias)
                nn.init.zeros_(self.up_proj.bias)

    def forward(self, x, add_residual=False, residual=None):
        # Returns only the change up(GELU(down(x))) unless add_residual=True. The DualPath blocks call it
        # without add_residual, and up_proj is zero-initialised above ("lora"), so at the start of training
        # every adapter outputs exactly 0. This is what makes PROBLEM 1 (ResidualAttentionBlock.forward) happen.
        residual = x if residual is None else residual
        if self.adapter_layernorm_option == 'in':
            x = self.adapter_layer_norm_before(x)

        down = self.down_proj(x)
        down = self.non_linear_func(down)
        down = nn.functional.dropout(down, p=self.dropout, training=self.training)
        up = self.up_proj(down)

        up = up * self.scale

        if self.adapter_layernorm_option == 'out':
            up = self.adapter_layer_norm_before(up)

        if add_residual:
            output = up + residual
        else:
            output = up

        return output


class Bottleneck(nn.Module):
    expansion = 4

    def __init__(self, inplanes, planes, stride=1):
        super().__init__()

        # all conv layers have stride 1. an avgpool is performed after the second convolution when stride > 1
        self.conv1 = nn.Conv2d(inplanes, planes, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(planes)
        self.relu1 = nn.ReLU(inplace=True)

        self.conv2 = nn.Conv2d(planes, planes, 3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(planes)
        self.relu2 = nn.ReLU(inplace=True)

        self.avgpool = nn.AvgPool2d(stride) if stride > 1 else nn.Identity()

        self.conv3 = nn.Conv2d(planes, planes * self.expansion, 1, bias=False)
        self.bn3 = nn.BatchNorm2d(planes * self.expansion)
        self.relu3 = nn.ReLU(inplace=True)

        self.downsample = None
        self.stride = stride

        if stride > 1 or inplanes != planes * Bottleneck.expansion:
            # downsampling layer is prepended with an avgpool, and the subsequent convolution has stride 1
            self.downsample = nn.Sequential(OrderedDict([
                ("-1", nn.AvgPool2d(stride)),
                ("0", nn.Conv2d(inplanes, planes * self.expansion, 1, stride=1, bias=False)),
                ("1", nn.BatchNorm2d(planes * self.expansion))
            ]))

    def forward(self, x: torch.Tensor):
        identity = x

        out = self.relu1(self.bn1(self.conv1(x)))
        out = self.relu2(self.bn2(self.conv2(out)))
        out = self.avgpool(out)
        out = self.bn3(self.conv3(out))

        if self.downsample is not None:
            identity = self.downsample(x)

        out += identity
        out = self.relu3(out)
        return out


class AttentionPool2d(nn.Module):
    def __init__(self, spacial_dim: int, embed_dim: int, num_heads: int, output_dim: int = None):
        super().__init__()
        self.positional_embedding = nn.Parameter(torch.randn(spacial_dim ** 2 + 1, embed_dim) / embed_dim ** 0.5)
        self.k_proj = nn.Linear(embed_dim, embed_dim)
        self.q_proj = nn.Linear(embed_dim, embed_dim)
        self.v_proj = nn.Linear(embed_dim, embed_dim)
        self.c_proj = nn.Linear(embed_dim, output_dim or embed_dim)
        self.num_heads = num_heads

    def forward(self, x):
        x = x.flatten(start_dim=2).permute(2, 0, 1)  # NCHW -> (HW)NC
        x = torch.cat([x.mean(dim=0, keepdim=True), x], dim=0)  # (HW+1)NC
        x = x + self.positional_embedding[:, None, :].to(x.dtype)  # (HW+1)NC
        x, _ = F.multi_head_attention_forward(
            query=x[:1], key=x, value=x,
            embed_dim_to_check=x.shape[-1],
            num_heads=self.num_heads,
            q_proj_weight=self.q_proj.weight,
            k_proj_weight=self.k_proj.weight,
            v_proj_weight=self.v_proj.weight,
            in_proj_weight=None,
            in_proj_bias=torch.cat([self.q_proj.bias, self.k_proj.bias, self.v_proj.bias]),
            bias_k=None,
            bias_v=None,
            add_zero_attn=False,
            dropout_p=0,
            out_proj_weight=self.c_proj.weight,
            out_proj_bias=self.c_proj.bias,
            use_separate_proj_weight=True,
            training=self.training,
            need_weights=False
        )
        return x.squeeze(0)


class ModifiedResNet(nn.Module):
    """
    A ResNet class that is similar to torchvision's but contains the following changes:
    - There are now 3 "stem" convolutions as opposed to 1, with an average pool instead of a max pool.
    - Performs anti-aliasing strided convolutions, where an avgpool is prepended to convolutions with stride > 1
    - The final pooling layer is a QKV attention instead of an average pool
    """

    def __init__(self, layers, output_dim, heads, input_resolution=224, width=64):
        super().__init__()
        self.output_dim = output_dim
        self.input_resolution = input_resolution

        # the 3-layer stem
        self.conv1 = nn.Conv2d(3, width // 2, kernel_size=3, stride=2, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(width // 2)
        self.relu1 = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(width // 2, width // 2, kernel_size=3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(width // 2)
        self.relu2 = nn.ReLU(inplace=True)
        self.conv3 = nn.Conv2d(width // 2, width, kernel_size=3, padding=1, bias=False)
        self.bn3 = nn.BatchNorm2d(width)
        self.relu3 = nn.ReLU(inplace=True)
        self.avgpool = nn.AvgPool2d(2)

        # residual layers
        self._inplanes = width  # this is a *mutable* variable used during construction
        self.layer1 = self._make_layer(width, layers[0])
        self.layer2 = self._make_layer(width * 2, layers[1], stride=2)
        self.layer3 = self._make_layer(width * 4, layers[2], stride=2)
        self.layer4 = self._make_layer(width * 8, layers[3], stride=2)

        embed_dim = width * 32  # the ResNet feature dimension
        self.attnpool = AttentionPool2d(input_resolution // 32, embed_dim, heads, output_dim)

    def _make_layer(self, planes, blocks, stride=1):
        layers = [Bottleneck(self._inplanes, planes, stride)]

        self._inplanes = planes * Bottleneck.expansion
        for _ in range(1, blocks):
            layers.append(Bottleneck(self._inplanes, planes))

        return nn.Sequential(*layers)

    def forward(self, x):
        def stem(x):
            x = self.relu1(self.bn1(self.conv1(x)))
            x = self.relu2(self.bn2(self.conv2(x)))
            x = self.relu3(self.bn3(self.conv3(x)))
            x = self.avgpool(x)
            return x

        x = x.type(self.conv1.weight.dtype)
        x = stem(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        x = self.attnpool(x)

        return x


class LayerNorm(nn.LayerNorm):
    """Subclass torch's LayerNorm to handle fp16."""

    def forward(self, x: torch.Tensor):
        orig_type = x.dtype
        ret = super().forward(x.type(torch.float32))
        return ret.type(orig_type)


class QuickGELU(nn.Module):
    def forward(self, x: torch.Tensor):
        return x * torch.sigmoid(1.702 * x)


class ResidualAttentionBlock(nn.Module):
    def __init__(self, d_model: int, n_head: int, num_frames: int, attn_mask: torch.Tensor = None, adapter: str = None):
        super().__init__()

        self.attn = nn.MultiheadAttention(d_model, n_head)
        self.ln_1 = LayerNorm(d_model)
        self.mlp = nn.Sequential(OrderedDict([
            ("c_fc", nn.Linear(d_model, d_model * 4)),
            ("gelu", QuickGELU()),
            ("c_proj", nn.Linear(d_model * 4, d_model))
        ]))
        self.ln_2 = LayerNorm(d_model)
        self.attn_mask = attn_mask
        self.num_frames = num_frames

        self.adapter = adapter
        if self.adapter == 'w-adapter':
            self.t_adapter_attn_b = Adapter(d_model=d_model, bottleneck=int(0.25 * d_model), dropout=0.1, adapter_layernorm_option=None)
            self.s_adapter_attn = Adapter(d_model=d_model, bottleneck=int(0.25 * d_model), dropout=0.1, adapter_layernorm_option=None)
            self.t_adapter_attn = Adapter(d_model=d_model, bottleneck=int(0.25 * d_model), dropout=0.1, adapter_layernorm_option=None)
            self.s_adapter_mlp = Adapter(d_model=d_model, bottleneck=int(0.25 * d_model), dropout=0.1, adapter_layernorm_option=None)
            self.t_adapter_mlp = Adapter(d_model=d_model, bottleneck=int(0.25 * d_model), dropout=0.1, adapter_layernorm_option=None)
        elif self.adapter in ('dualpath-paper', 'dualpath-res'):
            # paper configuration: parallel adapters in the spatial path (Eq. 7), serial adapters in the temporal path (Eq. 9)
            # 'dualpath-res' uses the same adapters; its serial adapters keep the frozen layer's output (see forward)
            self.s_adapter_attn = Adapter(d_model=d_model, bottleneck=128, dropout=0.1, adapter_layernorm_option=None)
            self.t_adapter_attn = Adapter(d_model=d_model, bottleneck=128, dropout=0.1, adapter_layernorm_option=None)
            self.s_adapter_mlp = Adapter(d_model=d_model, bottleneck=128, dropout=0.1, adapter_layernorm_option=None)
            self.t_adapter_mlp = Adapter(d_model=d_model, bottleneck=128, dropout=0.1, adapter_layernorm_option=None)

    def attention(self, x: torch.Tensor):
        self.attn_mask = self.attn_mask.to(dtype=x.dtype, device=x.device) if self.attn_mask is not None else None
        return self.attn(x, x, x, need_weights=False, attn_mask=self.attn_mask)[0]

    def forward(self, x: torch.Tensor):
        if self.adapter == None:
            x = x + self.attention(self.ln_1(x))
            x = x + self.mlp(self.ln_2(x))
            return x
        elif self.adapter == 'w-adapter':
            T = self.num_frames
            Ts = 8
            Tt = int(T - Ts)
            B, N, D = int(x.shape[1] / (T)), x.shape[0], x.shape[2]
            x_t_residual = x.reshape(N, B, T, D)[:, :, 0:Tt, :].reshape(N, -1, D)
            x_s_residual = x.reshape(N, B, T, D)[:, :, Tt:, :].reshape(N, -1, D)
            x = self.ln_1(x)
            x = x.reshape(N, B, T, D)
            x_s = x[:, :, Tt:, :].reshape(N, -1, D)  # [N+1, B*Ts, D]
            x_t = x[:, :, 0:Tt, :].reshape(N, -1, D) # [N+1, B*Tt, D]
            x_t = self.t_adapter_attn_b(x_t, add_residual=False)
            x_t = self.attention(x_t)
            x_t = self.t_adapter_attn(x_t)
            x_t = x_t + x_t_residual
            x_t_residual2 = x_t
            x_t = self.ln_2(x_t)
            x_t = self.mlp(x_t)
            x_t = self.t_adapter_mlp(x_t) + x_t_residual2

            x_s_adapt = self.s_adapter_attn(x_s)
            x_s = self.attention(x_s) + x_s_adapt + x_s_residual
            x_s_residual2 = x_s
            x_s = self.ln_2(x_s)
            x_s_mlp = self.s_adapter_mlp(x_s)
            x_s = self.mlp(x_s) + x_s_mlp + x_s_residual2
            x = torch.cat([x_t.reshape(N, B, -1, D), x_s.reshape(N, B, -1, D)], dim=2).reshape(N, -1, D)
            return x
        elif self.adapter in ('dualpath-paper', 'dualpath-res'):
            T = self.num_frames
            Ts = 8
            Tt = int(T - Ts)
            B, N, D = int(x.shape[1] / (T)), x.shape[0], x.shape[2]
            x = x.reshape(N, B, T, D)
            h_t = x[:, :, 0:Tt, :].reshape(N, -1, D)  # [N+1, B*Tt, D]
            h_s = x[:, :, Tt:, :].reshape(N, -1, D)   # [N+1, B*Ts, D]

            if self.adapter == 'dualpath-paper':
                # PROBLEM 1 -- temporal path, Eq. 9 as written (serial adapter A, no skip around it):
                #     z  = h + A(MHSA(LN(h)))
                #     h' = z + A(MLP(LN(z)))
                # The frozen attention and MLP sit INSIDE the adapter, so their output reaches the stream
                # only through A. A returns 0 at initialisation (see Adapter.forward), so every block is
                # the identity, h' = h, and the 12 blocks pass the input tokens through unchanged.
                # Only the class token is used as the path's output, and it never receives any image content
                # (that would need attention, which is switched off). So the temporal feature is
                # class_embedding + its positional encoding: the same vector for every video.
                # The path carries information only as far as the adapters move away from zero during training.
                z_t = h_t + self.t_adapter_attn(self.attention(self.ln_1(h_t)))
                h_t = z_t + self.t_adapter_mlp(self.mlp(self.ln_2(z_t)))
            else:
                # FIX 1 (--adapter dualpath-res): the frozen layer's output is also added to the stream directly,
                # i.e. the standard serial adapter x + A(x) applied to the frozen layer's output:
                #     a  = MHSA(LN(h))      z  = h + a + A(a)
                #     m  = MLP(LN(z))       h' = z + m + A(m)
                # At initialisation A = 0, so this is exactly the pretrained CLIP block: the path starts as
                # frozen CLIP applied to the grid image, and the adapters learn a correction on top of it.
                # Same adapters and parameter count as 'dualpath-paper'; only the two "+ a" / "+ m" terms differ.
                a_t = self.attention(self.ln_1(h_t))
                z_t = h_t + a_t + self.t_adapter_attn(a_t)
                m_t = self.mlp(self.ln_2(z_t))
                h_t = z_t + m_t + self.t_adapter_mlp(m_t)

            # spatial path, Eq. 7 (parallel adapters, same for both options): the adapter reads the same
            # normalised input as the frozen layer and its output is added next to the frozen output.
            # The frozen output always reaches the stream, so this path never had problem 1.
            n_s = self.ln_1(h_s)
            z_s = h_s + self.attention(n_s) + self.s_adapter_attn(n_s)
            n_s = self.ln_2(z_s)
            h_s = z_s + self.mlp(n_s) + self.s_adapter_mlp(n_s)

            x = torch.cat([h_t.reshape(N, B, -1, D), h_s.reshape(N, B, -1, D)], dim=2).reshape(N, -1, D)
            return x


class Transformer(nn.Module):
    def __init__(self, width: int, layers: int, heads: int, num_frames: int, attn_mask: torch.Tensor = None, adapter: str = None):
        super().__init__()
        self.width = width
        self.layers = layers
        self.adapter = adapter
        self.num_frames = num_frames
        self.resblocks = nn.Sequential(*[ResidualAttentionBlock(width, heads, num_frames, attn_mask, adapter=adapter) for _ in range(layers)])

    def forward(self, x: torch.Tensor):
        return self.resblocks(x)


class VisionTransformer(nn.Module):
    def __init__(self,
                input_resolution: int,
                patch_size: int,
                width: int,
                layers: int,
                heads: int,
                output_dim: int,
                num_class: int,
                num_frame: int,
                adapter: str = 'w-adapter',
                temporal_pos: str = 'code',
                sin_scale: float = 0.05,
                temporal_head: bool = False,
                ):
        super().__init__()
        if temporal_pos not in ('code', 'clip', 'clip+sin'):
            raise ValueError("temporal_pos must be 'code', 'clip' or 'clip+sin'")
        adapter_list =[None, 'w-adapter', 'dualpath-paper', 'dualpath-res', 'protuning', 'vpt', 'st-adapter', 'adaptformer', 'aim']
        if adapter not in adapter_list:
            raise ValueError("Warning: Check adapt method!")
        self.input_resolution = input_resolution
        self.output_dim = output_dim
        self.conv1 = nn.Conv2d(in_channels=3, out_channels=width, kernel_size=patch_size, stride=patch_size, bias=False) #Patch embedding using a convolution

        scale = width ** -0.5
        self.class_embedding = nn.Parameter(scale * torch.randn(width))
        self.positional_embedding = nn.Parameter(scale * torch.randn((input_resolution // patch_size) ** 2 + 1, width))
        self.ln_pre = LayerNorm(width)

        self.transformer = Transformer(width, layers, heads, num_frames=num_frame, attn_mask=None, adapter=adapter)

        self.ln_post = LayerNorm(width)
        self.proj = nn.Parameter(scale * torch.randn(width, output_dim)) #transform the final transformer class-token features from 768 dimensions to CLIP's 512-dimensional output space.

        self.num_classes = num_class
        if adapter == 'w-adapter':
            # CLASSIFICATION HEAD: The model combines two feature vectors (spatial and temporal) into a single vector of size output_dim, which is then passed through a linear layer to produce the final class predictions. If num_classes is 0, it uses an identity mapping instead of a linear layer.
            self.head = nn.Sequential(OrderedDict([
          #Linear 1: 1024 → 512
          ('linear1', nn.Linear(output_dim * 2, output_dim)), #input dimension output_dim * 2 , the model combines two feature vectors ( spatial and temporal) into a single vector of size output_dim.
          ('gelu', nn.GELU()),
          #Linear 1: 512 → num_classes (51 action-class scores (HMDB51))
          ('linear2', nn.Linear(output_dim, self.num_classes) if self.num_classes > 0 else nn.Identity()),
        ]))
            # nn.Linear(output_dim * 2, num_classes) if num_classes > 0 else nn.Identity()
        else:
            self.head = nn.Sequential(OrderedDict([
          ('linear1', nn.Linear(output_dim * 2, output_dim)),
          ('gelu', nn.GELU()),
          ('linear2', nn.Linear(output_dim, self.num_classes) if self.num_classes > 0 else nn.Identity()),
        ]))
        # trunc_normal_(self.head.weight, std=.02)

        self.adapter = adapter
        self.dual_path = adapter in ('w-adapter', 'dualpath-paper', 'dualpath-res') #This determines whether the input features will be separated into spatial and temporal branches.
        self.num_frames = num_frame

        # The two positional encodings of the TEMPORAL path (the spatial path uses CLIP's self.positional_embedding):
        #   temporal_positional_embedding  fixed sine/cosine of the frame index (no parameters), see its class
        #   spatial_positional_embedding   learnable, one vector per patch position of the grid image. Despite the
        #                                  name, only the temporal path uses it. Random here; build_model overwrites
        #                                  it with CLIP's pretrained embedding unless --temporal_pos code (FIX 2).
        #                                  Not renamed, so that existing checkpoints still load.
        self.temporal_positional_embedding = TemporalPositionalEmbedding(width)
        self.spatial_positional_embedding = nn.Parameter(scale * torch.randn((input_resolution // patch_size) ** 2 + 1, width))

        # positional encoding of the temporal path:
        #   'code'      fixed sine/cosine of the frame index at full size + the learnable embedding above (released code)
        #   'clip'      the learnable embedding only, initialised from CLIP's pretrained one in build_model
        #   'clip+sin'  as 'clip', plus the sine/cosine multiplied by a learnable scale that starts at sin_scale
        self.temporal_pos = temporal_pos
        if temporal_pos == 'clip+sin':
            self.temporal_pos_scale = nn.Parameter(torch.tensor(float(sin_scale)))

        # Auxiliary classifier on the temporal feature alone (--temporal_loss_weight > 0). Without it the main
        # head can lean on the spatial path and leave the temporal path weak: on HMDB51 split 1 the trained
        # model kept 62% top-1 with the temporal feature replaced by its mean, and shuffling the grid frames
        # changed nothing. Its loss is added in train_one_epoch; it is not used for prediction.
        self.temporal_head = None
        self.temporal_logits = None
        if temporal_head and self.dual_path and self.num_classes > 0:
            self.temporal_head = nn.Linear(output_dim, self.num_classes)


    def forward(self, x: torch.Tensor):
        #Step A: Extract patch embeddings
        x = self.conv1(x)  # shape = [*, width, grid, grid]
        x = x.reshape(x.shape[0], x.shape[1], -1)  # shape = [*, width, grid ** 2]
        x = x.permute(0, 2, 1)  # shape = [*, grid ** 2, width]
        #Step B: Add class token 
        x = torch.cat([self.class_embedding.to(x.dtype) + torch.zeros(x.shape[0], 1, x.shape[-1], dtype=x.dtype, device=x.device), x], dim=1)  # shape = [*, grid ** 2 + 1, width]
        #Step C: Separate the temporal and spatial inputs
        if self.dual_path:
            GB, N, D = x.shape
            Ts = 8
            Tt = int(self.num_frames - 8)
            x = x.reshape(int(GB / self.num_frames), self.num_frames, N, D)
            # x[:, 0:Tt] are the grid images (temporal path), x[:, Tt:] the 8 single frames (spatial path).
            # PROBLEM 2 / FIX 2 -- what is added to the grid tokens (patch embeddings, norm ~14.3):
            #   'code'      sine/cosine (norm 19.6) + randomly initialised embedding. The encoding is larger than
            #               the image, and CLIP never saw such an input in pretraining. A linear probe on the
            #               temporal feature of frozen CLIP gets 11% on HMDB51.
            #   'clip'      CLIP's pretrained embedding only (norm ~0.8): the grid enters like an ordinary CLIP image.
            #               Probe 55%. The frame order is still available: each grid cell sits at its own patch positions.
            #   'clip+sin'  as 'clip' + temporal_pos_scale * sine/cosine, scale learnable and starting at 0.05,
            #               so the explicit frame index is kept but at about the size of CLIP's own embedding.
        #Step D: Add temporal positional embeddings    
            if self.temporal_pos == 'code':
                x[:, 0:Tt, :, :] = x[:, 0:Tt, :, :] + self.temporal_positional_embedding(x[:, 0:Tt, :, :]) + self.spatial_positional_embedding.expand(int(GB / self.num_frames), Tt, -1, -1)
            elif self.temporal_pos == 'clip':
                x[:, 0:Tt, :, :] = x[:, 0:Tt, :, :] + self.spatial_positional_embedding.expand(int(GB / self.num_frames), Tt, -1, -1)
            else:
                x[:, 0:Tt, :, :] = x[:, 0:Tt, :, :] + self.temporal_pos_scale * self.temporal_positional_embedding(x[:, 0:Tt, :, :]) + self.spatial_positional_embedding.expand(int(GB / self.num_frames), Tt, -1, -1)
        #Step E: Add spatial positional embeddings    
            # spatial path: the 8 single frames get CLIP's own positional embedding, exactly as in pretraining
            x[:, Tt:, :, :] = (x[:, Tt:, :, :].reshape(-1, N, D) + self.positional_embedding.to(x.dtype)).reshape(int(GB / self.num_frames), 8, N, D)
            x = x.reshape(-1, N, D)
        else:
            x = x + self.positional_embedding.to(x.dtype)
        #Step F: Apply layer normalization and the transformer
        x = self.ln_pre(x)

        x = x.permute(1, 0, 2)  # NLD -> LND
        x = self.transformer(x)
        x = x.permute(1, 0, 2)  # LND -> NLD    [B*T, N+1, D] This transformer implementation expects the token sequence dimension first.

        #Step G: Extract the class token
        x_temp = x[:, 1:, :]    # [B*T, N, D]
        x = self.ln_post(x[:, 0, :])    # [B*T, 1, D]
        #Step H: Apply CLIP's projection
        if self.proj is not None:
            x = x @ self.proj

        #Step I: Average the features for each path
        if self.dual_path:
            x = x.reshape(-1, Ts + Tt, x.shape[-1])
            x_t = x[:, 0:Tt, :].mean(1)
            # auxiliary temporal-only logits, read by train_one_epoch (training only)
            self.temporal_logits = self.temporal_head(x_t) if self.temporal_head is not None and self.training else None
            x = torch.cat([x_t, x[:, Tt:, :].mean(1)], dim = -1) # concatenate the temporal and spatial features into a single vector of size output_dim * 2
        else:
            x = x.mean(1)
        #Step J: Final classification
        out = self.head(x)

        return out


class CLIP(nn.Module):
    def __init__(self,
                 embed_dim: int,
                 # vision
                 image_resolution: int,
                 vision_layers: Union[Tuple[int, int, int, int], int],
                 vision_width: int,
                 vision_patch_size: int,
                 # text
                 context_length: int,
                 vocab_size: int,
                 transformer_width: int,
                 transformer_heads: int,
                 transformer_layers: int,
                 num_class: int,
                 num_frame: int,
                 adapter: str = 'w-adapter',
                 temporal_pos: str = 'code',
                 sin_scale: float = 0.05,
                 temporal_head: bool = False
                 ):
        super().__init__()

        self.context_length = context_length

        if isinstance(vision_layers, (tuple, list)):
            vision_heads = vision_width * 32 // 64
            self.visual = ModifiedResNet(
                layers=vision_layers,
                output_dim=embed_dim,
                heads=vision_heads,
                input_resolution=image_resolution,
                width=vision_width
            )
        else:
            vision_heads = vision_width // 64
            self.visual = VisionTransformer(
                input_resolution=image_resolution,
                patch_size=vision_patch_size,
                width=vision_width,
                layers=vision_layers,
                heads=vision_heads,
                output_dim=embed_dim,
                num_class=num_class,
                num_frame=num_frame,
                adapter=adapter,
                temporal_pos=temporal_pos,
                sin_scale=sin_scale,
                temporal_head=temporal_head,
            )

        self.transformer = Transformer(
            width=transformer_width,
            layers=transformer_layers,
            heads=transformer_heads,
            num_frames=num_frame,
            attn_mask=self.build_attention_mask()
        )

        self.vocab_size = vocab_size
        self.token_embedding = nn.Embedding(vocab_size, transformer_width)
        self.positional_embedding = nn.Parameter(torch.empty(self.context_length, transformer_width))
        self.ln_final = LayerNorm(transformer_width)

        self.text_projection = nn.Parameter(torch.empty(transformer_width, embed_dim))
        self.logit_scale = nn.Parameter(torch.ones([]) * np.log(1 / 0.07))

        self.initialize_parameters()

    def initialize_parameters(self):
        nn.init.normal_(self.token_embedding.weight, std=0.02)
        nn.init.normal_(self.positional_embedding, std=0.01)

        if isinstance(self.visual, ModifiedResNet):
            if self.visual.attnpool is not None:
                std = self.visual.attnpool.c_proj.in_features ** -0.5
                nn.init.normal_(self.visual.attnpool.q_proj.weight, std=std)
                nn.init.normal_(self.visual.attnpool.k_proj.weight, std=std)
                nn.init.normal_(self.visual.attnpool.v_proj.weight, std=std)
                nn.init.normal_(self.visual.attnpool.c_proj.weight, std=std)

            for resnet_block in [self.visual.layer1, self.visual.layer2, self.visual.layer3, self.visual.layer4]:
                for name, param in resnet_block.named_parameters():
                    if name.endswith("bn3.weight"):
                        nn.init.zeros_(param)

        proj_std = (self.transformer.width ** -0.5) * ((2 * self.transformer.layers) ** -0.5)
        attn_std = self.transformer.width ** -0.5
        fc_std = (2 * self.transformer.width) ** -0.5
        for block in self.transformer.resblocks:
            nn.init.normal_(block.attn.in_proj_weight, std=attn_std)
            nn.init.normal_(block.attn.out_proj.weight, std=proj_std)
            nn.init.normal_(block.mlp.c_fc.weight, std=fc_std)
            nn.init.normal_(block.mlp.c_proj.weight, std=proj_std)

        if self.text_projection is not None:
            nn.init.normal_(self.text_projection, std=self.transformer.width ** -0.5)

    def build_attention_mask(self):
        # lazily create causal attention mask, with full attention between the vision tokens
        # pytorch uses additive attention mask; fill with -inf
        mask = torch.empty(self.context_length, self.context_length)
        mask.fill_(float("-inf"))
        mask.triu_(1)  # zero out the lower diagonal
        return mask

    @property
    def dtype(self):
        return self.visual.conv1.weight.dtype

    def encode_image(self, image):
        return self.visual(image.type(self.dtype))

    def encode_text(self, text):
        x = self.token_embedding(text).type(self.dtype)  # [batch_size, n_ctx, d_model]

        x = x + self.positional_embedding.type(self.dtype)
        x = x.permute(1, 0, 2)  # NLD -> LND
        x = self.transformer(x)
        x = x.permute(1, 0, 2)  # LND -> NLD
        x = self.ln_final(x).type(self.dtype)

        # x.shape = [batch_size, n_ctx, transformer.width]
        # take features from the eot embedding (eot_token is the highest number in each sequence)
        x = x[torch.arange(x.shape[0]), text.argmax(dim=-1)] @ self.text_projection

        return x

    def forward(self, image, text):
        image_features = self.encode_image(image)
        text_features = self.encode_text(text)

        # normalized features
        image_features = image_features / image_features.norm(dim=1, keepdim=True)
        text_features = text_features / text_features.norm(dim=1, keepdim=True)

        # cosine similarity as logits
        logit_scale = self.logit_scale.exp()
        logits_per_image = logit_scale * image_features @ text_features.t()
        logits_per_text = logits_per_image.t()

        # shape = [global_batch_size, global_batch_size]
        return logits_per_image, logits_per_text


def convert_weights(model: nn.Module):
    """Convert applicable model parameters to fp16"""

    def _convert_weights_to_fp16(l):
        if isinstance(l, (nn.Conv1d, nn.Conv2d, nn.Linear)):
            l.weight.data = l.weight.data.half()
            if l.bias is not None:
                l.bias.data = l.bias.data.half()

        if isinstance(l, nn.MultiheadAttention):
            for attr in [*[f"{s}_proj_weight" for s in ["in", "q", "k", "v"]], "in_proj_bias", "bias_k", "bias_v"]:
                tensor = getattr(l, attr)
                if tensor is not None:
                    tensor.data = tensor.data.half()

        for name in ["text_projection", "proj"]:
            if hasattr(l, name):
                attr = getattr(l, name)
                if attr is not None:
                    attr.data = attr.data.half()

    model.apply(_convert_weights_to_fp16)


def build_model(state_dict: dict, num_class: int, num_frame: int, adapter: str = 'w-adapter',
                temporal_pos: str = 'code', sin_scale: float = 0.05, temporal_head: bool = False):
    vit = "visual.proj" in state_dict

    if vit:
        vision_width = state_dict["visual.conv1.weight"].shape[0]
        vision_layers = len([k for k in state_dict.keys() if k.startswith("visual.") and k.endswith(".attn.in_proj_weight")])
        vision_patch_size = state_dict["visual.conv1.weight"].shape[-1]
        grid_size = round((state_dict["visual.positional_embedding"].shape[0] - 1) ** 0.5)
        image_resolution = vision_patch_size * grid_size
    else:
        counts: list = [len(set(k.split(".")[2] for k in state_dict if k.startswith(f"visual.layer{b}"))) for b in [1, 2, 3, 4]]
        vision_layers = tuple(counts)
        vision_width = state_dict["visual.layer1.0.conv1.weight"].shape[0]
        output_width = round((state_dict["visual.attnpool.positional_embedding"].shape[0] - 1) ** 0.5)
        vision_patch_size = None
        assert output_width ** 2 + 1 == state_dict["visual.attnpool.positional_embedding"].shape[0]
        image_resolution = output_width * 32

    embed_dim = state_dict["text_projection"].shape[1]
    context_length = state_dict["positional_embedding"].shape[0]
    vocab_size = state_dict["token_embedding.weight"].shape[0]
    transformer_width = state_dict["ln_final.weight"].shape[0]
    transformer_heads = transformer_width // 64
    transformer_layers = len(set(k.split(".")[2] for k in state_dict if k.startswith("transformer.resblocks")))
    # num_class = num_class
    model = CLIP(
        embed_dim,
        image_resolution, vision_layers, vision_width, vision_patch_size,
        context_length, vocab_size, transformer_width, transformer_heads, transformer_layers,
        num_class=num_class, num_frame=num_frame, adapter=adapter,
        temporal_pos=temporal_pos, sin_scale=sin_scale, temporal_head=temporal_head
    )

    for key in ["input_resolution", "context_length", "vocab_size"]:
        if key in state_dict:
            del state_dict[key]

    # convert_weights(model)
    model.load_state_dict(state_dict, strict=False)
    msg = load_checkpoint(model, state_dict)
    if temporal_pos != 'code' and isinstance(model.visual, VisionTransformer):
        # FIX 2: start the temporal path's learnable embedding (named spatial_positional_embedding) from CLIP's
        # pretrained positional embedding instead of random values, so the grid image enters the frozen
        # transformer with the kind of position signal CLIP was trained with. It is copied after the CLIP
        # weights are loaded, and stays trainable (loop below).
        with torch.no_grad():
            model.visual.spatial_positional_embedding.copy_(model.visual.positional_embedding)
    # Freeze everything, then train only: parameters that are not in the CLIP checkpoint (adapters, head,
    # temporal_pos_scale), the class token, and every positional embedding. The 'positional_embedding' match
    # also unfreezes CLIP's own embedding used by the spatial path.
    for name, p in model.named_parameters():
        p.requires_grad = False
        if name in msg.missing_keys:
            p.requires_grad = True
        if 'class_embedding' in name:
            p.requires_grad = True
        if 'spatial_positional_embedding' in name:
            p.requires_grad = True
        if 'positional_embedding' in name:
            p.requires_grad = True
    return model

def load_checkpoint(model, state_dict, strict=False):
    # state_dict = load_state_dict(checkpoint_path)
    # resize_pos_embed(state_dict, model)
    incompatible_keys = model.load_state_dict(state_dict, strict=strict)
    # print("Checkpoint is loaded from: ", checkpoint_path)
    # print(incompatible_keys)
    return incompatible_keys
