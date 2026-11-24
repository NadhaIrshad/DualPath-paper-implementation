"""Build the csv files expected by datasets/video_datasets.py for the three official HMDB51 splits.

Layout produced under --out:
    videos/<class>_<index>.avi      symlinks to the extracted videos (names without spaces, commas or dots,
                                    because the test-time merge keys predictions on the file name)
    split{1,2,3}/train.csv, val.csv, test.csv   rows of "<file name>,<label>"; val.csv is the test list,
                                    because HMDB51 has no separate validation set
    split{1,2,3}/videos             symlink to ../videos
    classes.txt                     label index -> class name
"""
import argparse
import os
import re

parser = argparse.ArgumentParser()
parser.add_argument('--raw', required=True, help='folder with one sub-folder of .avi files per class')
parser.add_argument('--splits', required=True, help='folder with the <class>_test_split<k>.txt files')
parser.add_argument('--out', required=True)
args = parser.parse_args()

classes = sorted(os.listdir(args.raw))
assert len(classes) == 51, len(classes)
video_dir = os.path.join(args.out, 'videos')
os.makedirs(video_dir, exist_ok=True)

def key(f):
    # match split-file names to video files ignoring punctuation: some copies of HMDB51 (e.g. the
    # jili5044/hmdb51 zip on Hugging Face) strip characters such as '[' and ']' from the file names
    return re.sub(r'[^A-Za-z0-9]', '', f)


link_name = {}
for c in classes:
    for i, f in enumerate(sorted(os.listdir(os.path.join(args.raw, c)))):
        name = '%s_%04d.avi' % (c, i)
        link_name[(c, key(f))] = name
        dst = os.path.join(video_dir, name)
        if not os.path.lexists(dst):
            os.symlink(os.path.abspath(os.path.join(args.raw, c, f)), dst)

with open(os.path.join(args.out, 'classes.txt'), 'w') as fh:
    fh.writelines('%d %s\n' % (i, c) for i, c in enumerate(classes))

for k in (1, 2, 3):
    train, test, missing = [], [], []
    for label, c in enumerate(classes):
        with open(os.path.join(args.splits, '%s_test_split%d.txt' % (c, k))) as fh:
            for line in fh:
                if not line.strip():
                    continue
                f, tag = line.split()
                if (c, key(f)) not in link_name:
                    # listed in the split file but not in this copy of the dataset
                    if tag in ('1', '2'):
                        missing.append(f)
                    continue
                row = '%s,%d\n' % (link_name[(c, key(f))], label)
                if tag == '1':
                    train.append(row)
                elif tag == '2':
                    test.append(row)
    d = os.path.join(args.out, 'split%d' % k)
    os.makedirs(d, exist_ok=True)
    for fname, rows in (('train.csv', train), ('val.csv', test), ('test.csv', test)):
        with open(os.path.join(d, fname), 'w') as fh:
            fh.writelines(rows)
    link = os.path.join(d, 'videos')
    if not os.path.lexists(link):
        os.symlink(os.path.abspath(video_dir), link)
    print('split %d: %d train, %d test' % (k, len(train), len(test))
          + (', %d listed videos not found and skipped' % len(missing) if missing else ''))
