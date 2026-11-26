"""Build the csv files expected by datasets/video_datasets.py (data_set 'Diving48') from the official Diving-48 release.

Input (--raw): the folder with Diving48_train.json, Diving48_test.json, Diving48_vocab.json and rgb/<vid_name>.mp4
Layout produced under --out:
    train.csv, test.csv, val.csv   rows of "<vid_name>.mp4,<label>"; val.csv is the test list
                                   (Diving-48 has no separate validation set; main_clip reads test.csv for both anyway)
    videos                         symlink to <raw>/rgb
    classes.txt                    label index -> class name (the four vocab parts joined with '_')
The json start_frame/end_frame span the whole clip, so the whole video file is used, as in the released loader.
mp4 files in rgb/ that are in neither json file are ignored.

Usage (from the repository root):
    python tools/prepare_diving48.py --raw data/diving48/raw --out data/diving48
"""
import argparse
import json
import os

parser = argparse.ArgumentParser()
parser.add_argument('--raw', required=True)
parser.add_argument('--out', required=True)
args = parser.parse_args()

rgb = os.path.abspath(os.path.join(args.raw, 'rgb'))
have = {f[:-4] for f in os.listdir(rgb) if f.endswith('.mp4')}
vocab = json.load(open(os.path.join(args.raw, 'Diving48_vocab.json')))
assert len(vocab) == 48, len(vocab)
os.makedirs(args.out, exist_ok=True)

with open(os.path.join(args.out, 'classes.txt'), 'w') as fh:
    fh.writelines('%d %s\n' % (i, '_'.join(parts)) for i, parts in enumerate(vocab))

link = os.path.join(args.out, 'videos')
if not os.path.lexists(link):
    os.symlink(rgb, link)

names = {}
for split in ('train', 'test'):
    items = json.load(open(os.path.join(args.raw, 'Diving48_%s.json' % split)))
    missing = [d['vid_name'] for d in items if d['vid_name'] not in have]
    rows = ['%s.mp4,%d\n' % (d['vid_name'], d['label']) for d in items if d['vid_name'] in have]
    assert all(0 <= d['label'] < 48 for d in items)
    names[split] = {d['vid_name'] for d in items}
    outs = ('train',) if split == 'train' else ('test', 'val')
    for o in outs:
        with open(os.path.join(args.out, '%s.csv' % o), 'w') as fh:
            fh.writelines(rows)
    print('%s: %d videos written, %d listed but missing%s' % (split, len(rows), len(missing),
                                                              (' e.g. ' + ', '.join(missing[:3])) if missing else ''))

overlap = names['train'] & names['test']
print('train/test overlap: %d' % len(overlap))
print('mp4 files in neither list (ignored): %d' % len(have - names['train'] - names['test']))
