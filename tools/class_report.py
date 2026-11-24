"""How one class is predicted, from the per-view scores a run's final test saved (<run>/0.txt). No GPU, no model.

For each run: the class's accuracy, what its test videos were predicted as (and with what probability), and which
other classes' videos were wrongly predicted as this class. With several runs, a side-by-side table per video.
Views are merged as in engine_finetune_clip.merge: the mean of the 6 views' scores, then the highest wins.

Usage (from the repository root):
    python tools/class_report.py --cls run --runs runs/hmdb_s1_res_clipsin runs/lat_s1_t2s_b3-6-9
    python tools/class_report.py --all --runs runs/hmdb_s1_res_clipsin runs/lat_s1_t2s_b3-6-9   # every class
"""
import argparse
import os
from collections import Counter, defaultdict

import numpy as np


def load_run(run_dir):
    """-> {video: (label, mean scores over views)}"""
    feats, labels = defaultdict(dict), {}
    with open(os.path.join(run_dir, '0.txt')) as fh:
        next(fh)                                           # first line is a summary
        for line in fh:
            line = line.strip()
            if not line:
                continue
            name = line.split('[')[0].strip()
            scores = np.array([float(v) for v in line.split('[')[1].split(']')[0].split(',')])
            label, chunk, split = line.split(']')[1].split()[:3]
            feats[name][(chunk, split)] = scores           # duplicates of a view are kept once
            labels[name] = int(label)
    return {n: (labels[n], np.mean(list(v.values()), axis=0)) for n, v in feats.items()}


def softmax(x):
    e = np.exp(x - x.max())
    return e / e.sum()


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--runs', nargs='+', required=True, help='run folders that contain 0.txt from the final test')
    p.add_argument('--cls', help='class name, e.g. run')
    p.add_argument('--all', action='store_true', help='per-class accuracy for every class instead of one class')
    p.add_argument('--classes', default='data/hmdb51/classes.txt')
    args = p.parse_args()
    names = {int(i): n for i, n in (l.split() for l in open(args.classes) if l.strip())}
    ids = {n: i for i, n in names.items()}
    runs = {os.path.basename(r.rstrip('/')): load_run(r) for r in args.runs}

    if args.all:
        print('%-16s' % 'class' + ''.join('%26s' % r[:24] for r in runs) + ('%9s' % 'diff' if len(runs) == 2 else ''))
        rows = []
        for c in sorted(names):
            accs = []
            for res in runs.values():
                vids = [(l, s) for l, s in res.values() if l == c]
                accs.append(100 * np.mean([s.argmax() == l for l, s in vids]))
            rows.append((names[c], accs))
        if len(runs) == 2:
            rows.sort(key=lambda r: r[1][1] - r[1][0])
        for n, accs in rows:
            print('%-16s' % n + ''.join('%26.1f' % a for a in accs) + ('%+9.1f' % (accs[1] - accs[0]) if len(accs) == 2 else ''))
        return

    c = ids[args.cls]
    per_video = defaultdict(dict)
    for rname, res in runs.items():
        vids = sorted(v for v, (l, _) in res.items() if l == c)
        preds = {v: res[v][1].argmax() for v in vids}
        correct = sum(preds[v] == c for v in vids)
        print('=' * 78)
        print('%s: %s  %d/%d correct (%.1f%%)' % (rname, args.cls, correct, len(vids), 100 * correct / len(vids)))
        wrong = Counter(names[preds[v]] for v in vids if preds[v] != c)
        if wrong:
            print('  %s videos predicted as: %s' % (args.cls, ', '.join('%s x%d' % kv for kv in wrong.most_common())))
        fp = Counter(names[l] for v, (l, s) in res.items() if l != c and s.argmax() == c)
        print('  other videos predicted as %s: %s' % (args.cls, ', '.join('%s x%d' % kv for kv in fp.most_common()) or 'none'))
        for v in vids:
            pr = softmax(res[v][1])
            top = pr.argsort()[::-1][:3]
            per_video[v][rname] = (names[top[0]], pr[top[0]], pr[c], ', '.join('%s %.2f' % (names[k], pr[k]) for k in top))

    print('=' * 78)
    print('per video: top-3 predictions with probabilities (* = wrong)')
    for v in sorted(per_video):
        print(v)
        for rname in runs:
            top1, p1, pc, top3 = per_video[v][rname]
            print('   %s %-26s p(%s)=%.2f   %s' % ('*' if top1 != args.cls else ' ', rname[:26], args.cls, pc, top3))


if __name__ == '__main__':
    main()
