# HMDB51 sample inference

24 random HMDB51 videos (one per class, seed 7), classified with `s1_res_clipsin_checkpoint-49.pth.zip`
(ViT-B/16, `--adapter dualpath-res --temporal_pos clip+sin`, 16 frames x rate 4, single centre clip) on an RTX 3090.
Videos were read over sshfs from aberdeen (`aberdeen:datasets/hmdb/raw`, mounted at `~/hmdb_remote`).

| Metric | Value |
|---|---|
| Top-1 | 20 / 24 (83%) |
| Top-5 | 24 / 24 |
| Forward pass / clip | ~31 ms |
| Decode over sshfs / clip | ~35 ms |

Misses: run -> walk, cartwheel -> handstand, sword_exercise -> fencing, sit -> fencing.

Sanity check only: the official split lists were unavailable, so some clips may be from the training set.
Class names use the alphabetical order the model was trained with (see `hmdb51_classes.txt`).

## Files
- `report.html` - visual report (open in a browser)
- `predictions.csv` / `predictions.json` - per-video predictions with top-5 probabilities
- `thumbs/` - middle frame of each video
- `run_batch.py` - inference script (`python run_batch.py <out.json> <num_videos>`, run with the `cotyle` env)
- `make_page.py` - builds `report.html` from the JSON
