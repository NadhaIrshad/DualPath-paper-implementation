import json, html, statistics, sys
res = json.load(open(sys.argv[1]))
for r in res:
    r['ok'] = r['true'] == r['top5'][0][0]
    r['rank'] = next((i + 1 for i, (n, _) in enumerate(r['top5']) if n == r['true']), None)
res.sort(key=lambda r: (r['ok'], r['top5'][0][1] if not r['ok'] else -r['top5'][0][1]))
n = len(res); top1 = sum(r['ok'] for r in res); top5 = sum(r['rank'] is not None for r in res)
fw = statistics.mean(r['fwd_ms'] for r in res[1:] ) if n > 1 else res[0]['fwd_ms']
fw = statistics.mean(sorted(r['fwd_ms'] for r in res)[:-1])  # drop the CUDA warm-up call
ld = statistics.mean(r['load_ms'] for r in res)
misses = n - top1
E = html.escape

def card(r):
    pred, conf = r['top5'][0]
    if r['ok']:
        verdict = f'<span class="pill ok">Correct</span>'
    else:
        verdict = f'<span class="pill miss">Miss · true class ranked #{r["rank"]}</span>'
    rows = []
    for i, (name, p) in enumerate(r['top5']):
        cls = 'true' if name == r['true'] else ('wrong' if i == 0 else '')
        rows.append(f'<li class="{cls}"><span class="lbl">{E(name)}</span>'
                    f'<span class="bar"><i style="width:{max(p*100,0.6):.1f}%"></i></span>'
                    f'<span class="pct">{p*100:.1f}%</span></li>')
    return f'''<article class="card {'is-ok' if r['ok'] else 'is-miss'}" data-ok="{int(r['ok'])}">
  <figure><img src="data:image/jpeg;base64,{r['thumb']}" alt="Middle frame of {E(r['true'])} clip" width="240" height="180" loading="lazy"><figcaption>{r['frames']} frames · {r['fps']} fps</figcaption></figure>
  <div class="body">
    <div class="head"><div><span class="k">True class</span><h3>{E(r['true'])}</h3></div>{verdict}</div>
    <ol class="top5">{''.join(rows)}</ol>
    <p class="file">{E(r['file'])}</p>
  </div>
</article>'''

cards = '\n'.join(card(r) for r in res)
page = f'''<title>HMDB51 Inference Samples</title>
<meta name="claude:viewport-fit-sides" content="cover">
<link rel="preconnect" href="https://fonts.googleapis.com"><link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=Archivo:wght@500;700;800&family=IBM+Plex+Sans:wght@400;500;600&family=IBM+Plex+Mono:wght@400;500&display=swap">
<style>
/* Layout: report header with run config + four stat cells, filter chips, then a responsive grid of clip cards (frame left of top-5 on wide cards). */
:root {{
  --bg: #f5f6f9; --surface: #ffffff; --ink: #161a26; --muted: #5d6478; --line: #dfe2ea;
  --accent: #3949c7; --accent-soft: #e3e6fb; --track: #eceef4;
  --ok: #1d7a4a; --ok-soft: #dff3e7; --miss: #b23a1e; --miss-soft: #fbe4dc;
  --f-display: "Archivo", "Helvetica Neue", Arial, sans-serif;
  --f-body: "IBM Plex Sans", system-ui, -apple-system, "Segoe UI", sans-serif;
  --f-mono: "IBM Plex Mono", ui-monospace, "SFMono-Regular", Menlo, monospace;
}}
@media (prefers-color-scheme: dark) {{ :root:not([data-theme="light"]) {{
  --bg: #10131b; --surface: #181c27; --ink: #e8eaf2; --muted: #9aa1b5; --line: #2a3040;
  --accent: #8e9bff; --accent-soft: #262c52; --track: #242a38;
  --ok: #5fd096; --ok-soft: #173426; --miss: #ff8a6b; --miss-soft: #3d1f17; color-scheme: dark; }} }}
:root[data-theme="dark"] {{
  --bg: #10131b; --surface: #181c27; --ink: #e8eaf2; --muted: #9aa1b5; --line: #2a3040;
  --accent: #8e9bff; --accent-soft: #262c52; --track: #242a38;
  --ok: #5fd096; --ok-soft: #173426; --miss: #ff8a6b; --miss-soft: #3d1f17; color-scheme: dark; }}
* {{ box-sizing: border-box; }}
body {{ background: var(--bg); color: var(--ink); font: 15px/1.5 var(--f-body); }}
.wrap {{ max-width: 1180px; margin: 0 auto; padding-block: 40px 64px;
  padding-left: max(16px, env(safe-area-inset-left, 0px)); padding-right: max(16px, env(safe-area-inset-right, 0px));
  display: grid; gap: 28px; }}
header {{ display: grid; gap: 14px; }}
.eyebrow {{ font: 500 12px/1 var(--f-mono); letter-spacing: .08em; text-transform: uppercase; color: var(--accent); }}
h1 {{ font: 800 clamp(28px, 4.4vw, 42px)/1.08 var(--f-display); letter-spacing: -.02em; margin: 0; text-wrap: balance; }}
.lede {{ color: var(--muted); margin: 0; max-width: 68ch; }}
.config {{ display: flex; flex-wrap: wrap; gap: 6px 8px; margin: 0; padding: 0; list-style: none; }}
.config li {{ font: 400 12.5px/1 var(--f-mono); padding: 6px 9px; border: 1px solid var(--line); border-radius: 6px; background: var(--surface); color: var(--muted); }}
.config b {{ color: var(--ink); font-weight: 500; }}
.stats {{ display: grid; grid-template-columns: repeat(4, minmax(0, 1fr)); border: 1px solid var(--line); border-radius: 10px; background: var(--surface); overflow: hidden; }}
.stat {{ padding: 18px 20px; display: grid; gap: 4px; border-left: 1px solid var(--line); }}
.stat:first-child {{ border-left: 0; }}
.stat .v {{ font: 700 30px/1.05 var(--f-display); font-variant-numeric: tabular-nums; letter-spacing: -.01em; }}
.stat .v small {{ font-size: 15px; color: var(--muted); font-weight: 500; }}
.stat .l {{ font-size: 13px; color: var(--muted); }}
.note {{ margin: 0; padding: 12px 14px; border-radius: 8px; background: var(--accent-soft); font-size: 13.5px; max-width: 100%; }}
.note b {{ font-weight: 600; }}
.toolbar {{ display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between; gap: 12px; }}
.toolbar h2 {{ font: 700 19px/1.2 var(--f-display); margin: 0; }}
.chips {{ display: flex; gap: 6px; flex-wrap: wrap; }}
.chips button {{ font: 500 13px/1 var(--f-body); color: var(--ink); background: var(--surface); border: 1px solid var(--line); border-radius: 999px; padding: 8px 13px; cursor: pointer; }}
.chips button[aria-pressed="true"] {{ background: var(--ink); color: var(--bg); border-color: var(--ink); }}
.chips button:focus-visible {{ outline: 2px solid var(--accent); outline-offset: 2px; }}
.grid {{ display: grid; grid-template-columns: repeat(auto-fill, minmax(min(100%, 340px), 1fr)); gap: 14px; }}
.card {{ background: var(--surface); border: 1px solid var(--line); border-radius: 10px; overflow: hidden; display: grid; grid-template-rows: auto 1fr; }}
.card.is-miss {{ border-color: color-mix(in srgb, var(--miss) 45%, var(--line)); }}
figure {{ margin: 0; position: relative; background: #000; aspect-ratio: 4 / 3; max-width: 100%; }}
figure img {{ display: block; width: 100%; height: 100%; object-fit: cover; }}
figcaption {{ position: absolute; left: 8px; bottom: 8px; font: 400 11px/1 var(--f-mono); color: #fff; background: rgba(0,0,0,.6); padding: 5px 7px; border-radius: 4px; }}
.body {{ padding: 14px 16px 16px; display: grid; gap: 12px; align-content: start; min-width: 0; }}
.head {{ display: flex; justify-content: space-between; align-items: flex-start; gap: 10px; flex-wrap: wrap; }}
.k {{ font-size: 11px; text-transform: uppercase; letter-spacing: .07em; color: var(--muted); }}
h3 {{ font: 500 18px/1.2 var(--f-mono); margin: 2px 0 0; overflow-wrap: anywhere; }}
.pill {{ font: 600 12px/1 var(--f-body); padding: 6px 9px; border-radius: 999px; white-space: nowrap; }}
.pill.ok {{ color: var(--ok); background: var(--ok-soft); }}
.pill.miss {{ color: var(--miss); background: var(--miss-soft); }}
.top5 {{ list-style: none; margin: 0; padding: 0; display: grid; gap: 7px; }}
.top5 li {{ display: grid; grid-template-columns: minmax(0, 8.5em) minmax(0, 1fr) 3.6em; align-items: center; gap: 10px; font-size: 13px; }}
.lbl {{ font-family: var(--f-mono); font-size: 12.5px; overflow-wrap: anywhere; color: var(--muted); }}
.bar {{ height: 8px; background: var(--track); border-radius: 4px; overflow: hidden; }}
.bar i {{ display: block; height: 100%; background: color-mix(in srgb, var(--muted) 55%, var(--track)); border-radius: 4px; }}
.pct {{ text-align: right; font: 400 12.5px/1 var(--f-mono); font-variant-numeric: tabular-nums; color: var(--muted); }}
.top5 li.true .lbl, .top5 li.true .pct {{ color: var(--ink); font-weight: 500; }}
.top5 li.true .bar i {{ background: var(--accent); }}
.top5 li.wrong .lbl, .top5 li.wrong .pct {{ color: var(--miss); font-weight: 500; }}
.top5 li.wrong .bar i {{ background: var(--miss); }}
.file {{ margin: 0; font: 400 11px/1.4 var(--f-mono); color: var(--muted); overflow-wrap: anywhere; }}
.legend {{ display: flex; flex-wrap: wrap; gap: 14px; font-size: 12.5px; color: var(--muted); }}
.legend span::before {{ content: ""; display: inline-block; width: 18px; height: 8px; border-radius: 4px; margin-right: 6px; vertical-align: 1px; background: var(--c); }}
@media (max-width: 760px) {{
  .stats {{ grid-template-columns: repeat(2, minmax(0, 1fr)); }}
  .stat:nth-child(3) {{ border-left: 0; }}
  .stat:nth-child(n+3) {{ border-top: 1px solid var(--line); }}
}}
</style>
<div class="wrap">
<header>
  <span class="eyebrow">DualPath CLIP · HMDB51 · checkpoint epoch 49</span>
  <h1>{top1} of {n} clips classified correctly</h1>
  <p class="lede">A random sample of {n} HMDB51 videos, one per class, read over sshfs from aberdeen and classified on gartmore. Each card shows the middle frame and the model's top-5 classes.</p>
  <ul class="config">
    <li>ckpt <b>s1_res_clipsin_checkpoint-49</b></li>
    <li>backbone <b>ViT-B/16</b></li>
    <li>adapter <b>dualpath-res</b></li>
    <li>temporal_pos <b>clip+sin</b></li>
    <li>clip <b>16 frames × rate 4, centre</b></li>
    <li>GPU <b>RTX 3090</b></li>
  </ul>
</header>
<section class="stats" aria-label="Summary">
  <div class="stat"><span class="v">{top1}<small> / {n}</small></span><span class="l">Top-1 correct ({top1/n*100:.0f}%)</span></div>
  <div class="stat"><span class="v">{top5}<small> / {n}</small></span><span class="l">True class in top-5</span></div>
  <div class="stat"><span class="v">{fw:.1f}<small> ms</small></span><span class="l">Forward pass per clip</span></div>
  <div class="stat"><span class="v">{ld:.0f}<small> ms</small></span><span class="l">Decode over sshfs per clip</span></div>
</section>
<p class="note"><b>Read this as a sanity check, not a benchmark.</b> The official split lists could not be downloaded, so some of these clips may come from the training set. Labels use the alphabetical class order the model was trained with.</p>
<section style="display:grid;gap:14px">
  <div class="toolbar">
    <h2>Clips</h2>
    <div class="chips" role="group" aria-label="Filter clips">
      <button id="f-all" data-f="all" aria-pressed="true">All {n}</button>
      <button id="f-miss" data-f="0" aria-pressed="false">Misses {misses}</button>
      <button id="f-ok" data-f="1" aria-pressed="false">Correct {top1}</button>
    </div>
  </div>
  <div class="legend"><span style="--c: var(--accent)">True class</span><span style="--c: var(--miss)">Wrong top prediction</span></div>
  <div class="grid" id="grid">
{cards}
  </div>
</section>
</div>
<script>
document.querySelectorAll('.chips button').forEach(b => b.addEventListener('click', () => {{
  document.querySelectorAll('.chips button').forEach(x => x.setAttribute('aria-pressed', String(x === b)));
  document.querySelectorAll('#grid .card').forEach(c => {{ c.hidden = b.dataset.f !== 'all' && c.dataset.ok !== b.dataset.f; }});
}}));
</script>
'''
open(sys.argv[2], 'w').write(page)
print(len(page) // 1024, 'KB', top1, top5, round(fw, 1), round(ld))
