# Speed, round 3, 20–21 December 2026

Noise removal (SCUNet) is the largest remaining cost of Faster at 720p and 1080p. Tried on Faster's way (half precision, whole frames, the quicker attention), 5 real frames each (`compile_test.py`, `run.sh`):

| | 1280×720 | 1920×1080 | Against the plain way |
|---|---:|---:|---|
| Plain | 0.59 s | 1.25 s | |
| Channels-last memory order | 0.54 s | 1.14 s | mean 0.008, at most 0.25 of a level |
| torch.compile (default) | 0.74 s | | slower |
| torch.compile (max-autotune) | 0.69 s | | slower |
| `PYTORCH_MPS_FAST_MATH=1` | 0.59 s | 1.25 s | no change |
| `PYTORCH_MPS_PREFER_METAL=1` | 0.59 s | 1.26 s | no change |

torch.compile first stopped at the hand-written Metal routines; with those kept outside (`torch.compiler.disable`) it ran, but slower.

Channels-last is now part of Faster (not for 4K's half-size way). Whole exports of 3-second clips, Faster: 720p made 1080p 1m 28s → 1m 23s, 1080p 2m 10s → 2m 00s, piano lesson with faces 1m 38s → 1m 36s. Against the standard export: 47.68 dB (was 47.68) and 48.41 dB (was 48.41). Default exports stayed byte-identical.

## In-between frames (RIFE)

`ncnn_torch.py` runs RIFE v4.6's own ncnn files with PyTorch, without downloading anything. Against rife-ncnn-vulkan (`compare.py`, `speed.py`, 1080p): full precision agrees to 0.13 of a level on average (99.9% within 4) and takes 101 ms per in-between frame; half precision takes 59 ms but is 0.7 of a level off on average (99.9% within 19). rife-ncnn-vulkan takes about 77 ms per output frame including loading and saving.

In a Faster export of a 12 fps 720p clip made 30 fps, in-between frames took 5.5 s of 44 s. A faster or overlapped version could save at most about 12%, only on low frame-rate video, so it was not built.

The scripts expect the scratch clips they were written with (set `CLIPS`) and are kept as a record.
