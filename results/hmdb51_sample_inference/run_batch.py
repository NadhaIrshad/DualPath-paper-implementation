import sys, os, json, random, time, base64, io
sys.path.insert(0, '/home/nithira/dula')
import torch
from PIL import Image
from decord import VideoReader, cpu
import infer_video as iv
import clip

RAW = os.path.expanduser('~/hmdb_remote/raw')
OUT = sys.argv[1]
N = int(sys.argv[2])
names = [l.strip().split(maxsplit=1)[-1] for l in open('/home/nithira/dula/hmdb51_classes.txt') if l.strip()]
random.seed(7)
classes = random.sample(names, N)
model, _ = clip.load('ViT-B/16', device='cuda', num_classes=51, num_frame=9, adapter='dualpath-res', temporal_pos='clip+sin')
ck = torch.load('/home/nithira/dula/s1_res_clipsin_checkpoint-49.pth.zip', map_location='cpu', weights_only=False)
print(model.load_state_dict(ck.get('model', ck.get('module', ck))))
model.eval()
res = []
for c in classes:
    f = random.choice(sorted(os.listdir(os.path.join(RAW, c))))
    p = os.path.join(RAW, c, f)
    t0 = time.time()
    frames, n, fps = iv.load_clip(p)
    t_load = time.time() - t0
    x = iv.to_dualpath(frames.unsqueeze(0)).cuda()
    with torch.no_grad(), torch.autocast('cuda'):
        t0 = time.time(); lg = model.encode_image(x).float(); torch.cuda.synchronize(); t_fw = time.time() - t0
    pr = lg.softmax(-1)[0]; top = pr.topk(5)
    vr = VideoReader(p, ctx=cpu(0))
    im = Image.fromarray(vr[len(vr) // 2].asnumpy()); im.thumbnail((240, 180))
    b = io.BytesIO(); im.save(b, 'JPEG', quality=72)
    r = dict(file=f, true=c, frames=n, fps=round(fps, 1), load_ms=round(t_load*1000), fwd_ms=round(t_fw*1000, 1),
             top5=[[names[i], round(v, 4)] for v, i in zip(top.values.tolist(), top.indices.tolist())],
             thumb=base64.b64encode(b.getvalue()).decode())
    res.append(r)
    print(f"{c:16s} -> {r['top5'][0][0]:16s} {r['top5'][0][1]:.3f}  load {r['load_ms']}ms fwd {r['fwd_ms']}ms", flush=True)
json.dump(res, open(OUT, 'w'))
print('top1', sum(r['true'] == r['top5'][0][0] for r in res), '/', len(res))
