"""
CLIP model definition, modified for DualPath video action recognition.

Big picture
-----------
The original CLIP (OpenAI) has an image encoder (ViT or ResNet) and a text encoder.
This file keeps CLIP's structure but changes the *vision* side so it can classify videos
by fine-tuning only a few parameters (parameter-efficient transfer learning):

  * The pretrained CLIP weights are FROZEN.
  * Small "Adapter" modules (bottleneck MLPs) are inserted inside each transformer block,
    and only those adapters (plus a few embeddings and a classification head) are trained.

DualPath idea (from the paper)
------------------------------
Each video clip is fed to the ViT as T = Tt + Ts "images" per video:

  * Spatial path  (Ts = 8 frames): ordinary video frames at full resolution.
                  They capture *what* appears in the video (appearance).
  * Temporal path (Tt images):     "grid" images. Several consecutive frames are shrunk and
                  tiled into ONE image (e.g. 16 frames -> a 4x4 grid). Attention between
                  patches of the grid then works across time, capturing *motion*.

Both paths run through the SAME frozen ViT weights but use DIFFERENT adapters.
At the end, the CLS token of each path is averaged over its frames, the two results
are concatenated, and a small MLP head predicts the action class.

Shape conventions used in comments
----------------------------------
  B  = number of videos in the batch
  T  = total images per video (Tt + Ts)
  Tt = temporal-path grid images per video, Ts = spatial-path frames per video (always 8 here)
  N  = number of tokens per image (patches + 1 CLS token); sometimes written N+1
  D  = token embedding width (e.g. 768 for ViT-B)
  "LND" = [sequence length, batch, dim] -- the layout nn.MultiheadAttention expects by default
  "NLD" = [batch, sequence length, dim]
"""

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
            # Arrange the 16 frame cells into a 4x4 mosaic -> [B, 16, 16]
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
                temp[:, i, :, :] = i + 1             # frame i -> label i+1
            temp = temp.reshape(batch_size, Tt, num_frame_per_width, num_frame_per_width, width, width)
            temp = temp.permute(0, 1, 2, 4, 3, 5).reshape(batch_size, Tt, 16, 16)  # one 4x4 mosaic per grid
            resize = transforms.Resize((resize_shape, resize_shape))
            temp = resize(temp) # [B, Tt, root(N), root(N)]
            emb = temp.view(batch_size, Tt, -1)[0]  # [Tt, N-1] (taken from sample 0; identical for all samples)
            emb = torch.cat([torch.tensor([[0.0]]*Tt).to(tensor.device), emb], dim = 1) # add CLS position 0 -> [Tt, N]
            emb = emb.view(-1)  # [Tt*N]
            emb = torch.einsum("i,j->ij", emb, self.inv_freq.to(tensor.device))   # [Tt*N, D/2]
            emb = torch.stack((emb.sin(), emb.cos()), dim = -1)
            emb = torch.flatten(emb, -2, -1).reshape(Tt, N, -1)                  # [Tt, N, D]
            return emb.repeat(batch_size, 1, 1, 1)                               # [B, Tt, N, D]


class Adapter(nn.Module):
    """
    A small bottleneck MLP that is inserted into the frozen transformer and trained.

        x -> (optional LayerNorm) -> Linear(D -> bottleneck) -> GELU -> Dropout
          -> Linear(bottleneck -> D) -> * scale -> (optional LayerNorm) -> (+ residual)

    With init_option="lora", `up_proj` starts at ZERO, so at the start of training the adapter
    outputs exactly 0. This means the model initially behaves like the original pretrained CLIP,
    and the adapter gradually learns a correction.
    """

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

        self.down_proj = nn.Linear(self.n_embd, self.down_size)   # D -> bottleneck
        self.non_linear_func = nn.GELU()
        self.up_proj = nn.Linear(self.down_size, self.n_embd)     # bottleneck -> D

        self.dropout = dropout
        if init_option == "bert":
            raise NotImplementedError
        elif init_option == "lora":
            # LoRA-style init: down_proj random, up_proj zero -> adapter output is 0 at the start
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

        down = self.down_proj(x)                  # [.., D] -> [.., bottleneck]
        down = self.non_linear_func(down)
        down = nn.functional.dropout(down, p=self.dropout, training=self.training)
        up = self.up_proj(down)                   # [.., bottleneck] -> [.., D]

        up = up * self.scale

        if self.adapter_layernorm_option == 'out':
            up = self.adapter_layer_norm_before(up)

        if add_residual:
            output = up + residual
        else:
            output = up

        return output


# ----------------------------------------------------------------------------------------------
# ResNet image encoder (unchanged from original CLIP). Only used if a ResNet CLIP checkpoint
# (e.g. RN50) is loaded. The DualPath method uses the ViT encoder further below.
# ----------------------------------------------------------------------------------------------

class Bottleneck(nn.Module):
    """Standard ResNet bottleneck block (1x1 -> 3x3 -> 1x1 conv) with CLIP's anti-aliased downsampling."""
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

        out += identity          # residual connection
        out = self.relu3(out)
        return out


class AttentionPool2d(nn.Module):
    """
    Replaces ResNet's final global average pool with one attention layer:
    the mean of all spatial features acts as the query and attends over every spatial position.
    """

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
        x = torch.cat([x.mean(dim=0, keepdim=True), x], dim=0)  # (HW+1)NC  (prepend the mean token)
        x = x + self.positional_embedding[:, None, :].to(x.dtype)  # (HW+1)NC
        x, _ = F.multi_head_attention_forward(
            query=x[:1], key=x, value=x,          # only the mean token is used as the query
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
        return x.squeeze(0)   # [N, output_dim]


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


# ----------------------------------------------------------------------------------------------
# Transformer building blocks (shared by the ViT image encoder and the text encoder)
# ----------------------------------------------------------------------------------------------

class LayerNorm(nn.LayerNorm):
    """Subclass torch's LayerNorm to handle fp16."""
    # Computes the norm in float32 for numerical stability, then casts back to the input dtype.

    def forward(self, x: torch.Tensor):
        orig_type = x.dtype
        ret = super().forward(x.type(torch.float32))
        return ret.type(orig_type)


class QuickGELU(nn.Module):
    """Fast approximation of GELU used by the original CLIP weights."""
    def forward(self, x: torch.Tensor):
        return x * torch.sigmoid(1.702 * x)


class ResidualAttentionBlock(nn.Module):
    """
    One transformer layer. Standard (pre-norm) form, as in original CLIP:

        x = x + Attention(LN1(x))
        x = x + MLP(LN2(x))

    The `adapter` argument selects where trainable adapters are added:
      None             -> plain frozen CLIP block (also used for the text encoder)
      'w-adapter'      -> the authors' released DualPath code
      'dualpath-paper' -> DualPath exactly as the equations in the paper (Eq. 7 and Eq. 9)
      'dualpath-res'   -> paper variant whose temporal adapters also keep the frozen output

    In the dual-path modes the incoming tokens contain BOTH paths for every video. They are split
    into temporal tokens (first Tt images of each video) and spatial tokens (last Ts images),
    processed with the SAME frozen attention/MLP weights but DIFFERENT adapters, then re-joined.
    """

    def __init__(self, d_model: int, n_head: int, num_frames: int, attn_mask: torch.Tensor = None, adapter: str = None):
        super().__init__()

        # ---- Frozen pretrained CLIP parts ----
        self.attn = nn.MultiheadAttention(d_model, n_head)
        self.ln_1 = LayerNorm(d_model)
        self.mlp = nn.Sequential(OrderedDict([
            ("c_fc", nn.Linear(d_model, d_model * 4)),
            ("gelu", QuickGELU()),
            ("c_proj", nn.Linear(d_model * 4, d_model))
        ]))
        self.ln_2 = LayerNorm(d_model)
        self.attn_mask = attn_mask          # causal mask for the text encoder; None for the image encoder
        self.num_frames = num_frames        # T = Tt + Ts images per video

        # ---- New trainable adapters (naming: s_ = spatial path, t_ = temporal path) ----
        self.adapter = adapter
        if self.adapter == 'w-adapter':
            # bottleneck = D/4 (e.g. 192 for D=768)
            self.t_adapter_attn_b = Adapter(d_model=d_model, bottleneck=int(0.25 * d_model), dropout=0.1, adapter_layernorm_option=None)  # temporal, BEFORE attention
            self.s_adapter_attn = Adapter(d_model=d_model, bottleneck=int(0.25 * d_model), dropout=0.1, adapter_layernorm_option=None)    # spatial, parallel to attention
            self.t_adapter_attn = Adapter(d_model=d_model, bottleneck=int(0.25 * d_model), dropout=0.1, adapter_layernorm_option=None)    # temporal, AFTER attention
            self.s_adapter_mlp = Adapter(d_model=d_model, bottleneck=int(0.25 * d_model), dropout=0.1, adapter_layernorm_option=None)     # spatial, parallel to MLP
            self.t_adapter_mlp = Adapter(d_model=d_model, bottleneck=int(0.25 * d_model), dropout=0.1, adapter_layernorm_option=None)     # temporal, AFTER MLP
        elif self.adapter in ('dualpath-paper', 'dualpath-res'):
            # paper configuration: parallel adapters in the spatial path (Eq. 7), serial adapters in the temporal path (Eq. 9)
            # 'dualpath-res' uses the same adapters; its serial adapters keep the frozen layer's output (see forward)
            self.s_adapter_attn = Adapter(d_model=d_model, bottleneck=128, dropout=0.1, adapter_layernorm_option=None)
            self.t_adapter_attn = Adapter(d_model=d_model, bottleneck=128, dropout=0.1, adapter_layernorm_option=None)
            self.s_adapter_mlp = Adapter(d_model=d_model, bottleneck=128, dropout=0.1, adapter_layernorm_option=None)
            self.t_adapter_mlp = Adapter(d_model=d_model, bottleneck=128, dropout=0.1, adapter_layernorm_option=None)

    def attention(self, x: torch.Tensor):
        """Self-attention over the tokens of each image. x is [L, batch, D] (LND)."""
        self.attn_mask = self.attn_mask.to(dtype=x.dtype, device=x.device) if self.attn_mask is not None else None
        return self.attn(x, x, x, need_weights=False, attn_mask=self.attn_mask)[0]

    def forward(self, x: torch.Tensor):
        # x arrives as [N (tokens), B*T (images), D]

        if self.adapter == None:
            # ---- Plain CLIP block (no adapters) ----
            x = x + self.attention(self.ln_1(x))
            x = x + self.mlp(self.ln_2(x))
            return x

        elif self.adapter == 'w-adapter':
            # ---- DualPath as implemented in the authors' released code ----
            T = self.num_frames
            Ts = 8                     # spatial frames per video
            Tt = int(T - Ts)           # temporal grid images per video
            B, N, D = int(x.shape[1] / (T)), x.shape[0], x.shape[2]
            # Save the un-normalised inputs of each path for the residual connections
            x_t_residual = x.reshape(N, B, T, D)[:, :, 0:Tt, :].reshape(N, -1, D)
            x_s_residual = x.reshape(N, B, T, D)[:, :, Tt:, :].reshape(N, -1, D)
            x = self.ln_1(x)
            # Split images into the two paths. Per video: first Tt images = temporal, rest = spatial.
            x = x.reshape(N, B, T, D)
            x_s = x[:, :, Tt:, :].reshape(N, -1, D)  # [N+1, B*Ts, D]
            x_t = x[:, :, 0:Tt, :].reshape(N, -1, D) # [N+1, B*Tt, D]

            # -- Temporal path: adapters in SERIES (adapter -> attention -> adapter) --
            x_t = self.t_adapter_attn_b(x_t, add_residual=False)
            x_t = self.attention(x_t)
            x_t = self.t_adapter_attn(x_t)
            x_t = x_t + x_t_residual
            x_t_residual2 = x_t
            x_t = self.ln_2(x_t)
            x_t = self.mlp(x_t)
            x_t = self.t_adapter_mlp(x_t) + x_t_residual2

            # -- Spatial path: adapters in PARALLEL (frozen output + adapter output + residual) --
            x_s_adapt = self.s_adapter_attn(x_s)
            x_s = self.attention(x_s) + x_s_adapt + x_s_residual
            x_s_residual2 = x_s
            x_s = self.ln_2(x_s)
            x_s_mlp = self.s_adapter_mlp(x_s)
            x_s = self.mlp(x_s) + x_s_mlp + x_s_residual2

            # Put the two paths back together in the original order: [temporal..., spatial...] per video
            x = torch.cat([x_t.reshape(N, B, -1, D), x_s.reshape(N, B, -1, D)], dim=2).reshape(N, -1, D)
            return x

        elif self.adapter in ('dualpath-paper', 'dualpath-res'):
            # ---- DualPath following the paper's equations ----
            T = self.num_frames
            Ts = 8
            Tt = int(T - Ts)
            B, N, D = int(x.shape[1] / (T)), x.shape[0], x.shape[2]
            x = x.reshape(N, B, T, D)
            h_t = x[:, :, 0:Tt, :].reshape(N, -1, D)  # [N+1, B*Tt, D]  temporal-path tokens
            h_s = x[:, :, Tt:, :].reshape(N, -1, D)   # [N+1, B*Ts, D]  spatial-path tokens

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

            # Re-join the paths: [temporal..., spatial...] per video -> [N+1, B*T, D]
            x = torch.cat([h_t.reshape(N, B, -1, D), h_s.reshape(N, B, -1, D)], dim=2).reshape(N, -1, D)
            return x


class Transformer(nn.Module):
    """A stack of `layers` ResidualAttentionBlocks applied one after another."""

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
    """
    CLIP's ViT image encoder, extended into a video classifier.

    Input : [B*T, 3, H, W]  -- for each video, Tt temporal grid images followed by Ts=8 spatial frames
    Output: [B, num_class]  -- class scores (logits)

    Steps:
      1. Cut every image into patches and embed them (conv1), prepend a CLS token.
      2. Add positional embeddings (different ones for the temporal and spatial paths).
      3. Run the (frozen + adapters) transformer.
      4. Take each image's CLS token, project it, average per path, concatenate, classify.
    """

    def __init__(self,
                input_resolution: int,   # image size, e.g. 224
                patch_size: int,         # e.g. 16 for ViT-B/16
                width: int,              # D, token dimension
                layers: int,             # number of transformer blocks
                heads: int,              # attention heads
                output_dim: int,         # size of CLIP's projected embedding (e.g. 512)
                num_class: int,          # number of action classes
                num_frame: int,          # T = Tt + Ts images per video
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
        self.class_embedding = nn.Parameter(scale * torch.randn(width))  # the learnable CLS token
        # CLIP's pretrained (learnable) positional embedding: one vector per patch position + CLS.
        # Used for the SPATIAL path.
        self.positional_embedding = nn.Parameter(scale * torch.randn((input_resolution // patch_size) ** 2 + 1, width))
        self.ln_pre = LayerNorm(width)

        self.transformer = Transformer(width, layers, heads, num_frames=num_frame, attn_mask=None, adapter=adapter)

        self.ln_post = LayerNorm(width)
        self.proj = nn.Parameter(scale * torch.randn(width, output_dim)) #transform the final transformer class-token features from 768 dimensions to CLIP's 512-dimensional output space.

        # Classification head. Input is 2*output_dim because the temporal-path and spatial-path
        # features are concatenated. (Both branches below are currently identical.)
        # Note: for non-dual-path adapters the forward pass produces only output_dim features,
        # which would not match this head's input size.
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
            GB, N, D = x.shape                 # GB = B*T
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
                # sin/cos frame-index encoding + learnable grid embedding
                x[:, 0:Tt, :, :] = x[:, 0:Tt, :, :] + self.temporal_positional_embedding(x[:, 0:Tt, :, :]) + self.spatial_positional_embedding.expand(int(GB / self.num_frames), Tt, -1, -1)
            elif self.temporal_pos == 'clip':
                # learnable grid embedding only
                x[:, 0:Tt, :, :] = x[:, 0:Tt, :, :] + self.spatial_positional_embedding.expand(int(GB / self.num_frames), Tt, -1, -1)
            else:
                # 'clip+sin': learnable grid embedding + (learnable scale) * sin/cos frame-index encoding
                x[:, 0:Tt, :, :] = x[:, 0:Tt, :, :] + self.temporal_pos_scale * self.temporal_positional_embedding(x[:, 0:Tt, :, :]) + self.spatial_positional_embedding.expand(int(GB / self.num_frames), Tt, -1, -1)
        #Step E: Add spatial positional embeddings    
            # spatial path: the 8 single frames get CLIP's own positional embedding, exactly as in pretraining
            x[:, Tt:, :, :] = (x[:, Tt:, :, :].reshape(-1, N, D) + self.positional_embedding.to(x.dtype)).reshape(int(GB / self.num_frames), 8, N, D)
            x = x.reshape(-1, N, D)            # back to [B*T, N, D]
        else:
            x = x + self.positional_embedding.to(x.dtype)
        #Step F: Apply layer normalization and the transformer
        x = self.ln_pre(x)

        # ---- 3. Transformer ----
        x = x.permute(1, 0, 2)  # NLD -> LND
        x = self.transformer(x)
        x = x.permute(1, 0, 2)  # LND -> NLD    [B*T, N+1, D] This transformer implementation expects the token sequence dimension first.

        #Step G: Extract the class token
        x_temp = x[:, 1:, :]    # [B*T, N, D]
        x = self.ln_post(x[:, 0, :])    # [B*T, 1, D]
        #Step H: Apply CLIP's projection
        if self.proj is not None:
            x = x @ self.proj   # [B*T, output_dim]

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
    """
    Full CLIP model = image encoder (self.visual) + text encoder (self.transformer, etc.).

    For video classification in this project only `self.visual` matters: training code
    calls encode_image(), which returns class logits. The text encoder is still built so that
    the pretrained checkpoint loads cleanly, but it is frozen and not used for classification.
    """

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

        # A tuple of layer counts means a ResNet checkpoint; an int means a ViT checkpoint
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

        # Text encoder: plain transformer (adapter=None) with a causal attention mask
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
        self.logit_scale = nn.Parameter(torch.ones([]) * np.log(1 / 0.07))   # learnable temperature for CLIP's contrastive loss

        self.initialize_parameters()

    def initialize_parameters(self):
        # Random init (from original CLIP). Mostly overwritten afterwards by the pretrained checkpoint.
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
        # (each text token may only attend to itself and earlier tokens)
        mask = torch.empty(self.context_length, self.context_length)
        mask.fill_(float("-inf"))
        mask.triu_(1)  # zero out the lower diagonal
        return mask

    @property
    def dtype(self):
        return self.visual.conv1.weight.dtype

    def encode_image(self, image):
        # In this project this returns class logits [B, num_class] (see VisionTransformer.forward)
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
        # Original CLIP image-text matching (not used for video classification here)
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
    # (Currently not called -- see the commented-out line in build_model.)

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

    # These are metadata entries in the checkpoint, not weights
    for key in ["input_resolution", "context_length", "vocab_size"]:
        if key in state_dict:
            del state_dict[key]

    # convert_weights(model)
    # strict=False: new modules (adapters, head, ...) are absent from the checkpoint, which is fine
    model.load_state_dict(state_dict, strict=False)
    msg = load_checkpoint(model, state_dict)   # loads again, but this time keeps the list of missing keys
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
        p.requires_grad = False                     # freeze everything by default
        if name in msg.missing_keys:                # new parameters (adapters, head, temporal_pos_scale, ...)
            p.requires_grad = True
        if 'class_embedding' in name:               # CLS token
            p.requires_grad = True
        if 'spatial_positional_embedding' in name:  # temporal-path learnable embedding
            p.requires_grad = True
        if 'positional_embedding' in name:          # matches ALL positional embeddings (visual + text)
            p.requires_grad = True
    return model

def load_checkpoint(model, state_dict, strict=False):
    """Load weights and return the result, which lists missing_keys and unexpected_keys."""
    # state_dict = load_state_dict(checkpoint_path)
    # resize_pos_embed(state_dict, model)
    incompatible_keys = model.load_state_dict(state_dict, strict=strict)
    # print("Checkpoint is loaded from: ", checkpoint_path)
    # print(incompatible_keys)
    return incompatible_keys
