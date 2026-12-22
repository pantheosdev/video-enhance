# Noise removal (SCUNet) on the Neural Engine, 21 December 2026

`ane_scunet.py` rewrites SCUNet for the Neural Engine: channels first, 1x1 convolutions for the
linear layers, a channel layer norm, rolls as slices, the score scale folded into q, and small
broadcast masks (-1e4) for shifted windows. In full precision it matches the original within
0.0003 of a level. `ANE_MODE` picks how pictures are cut into 8x8 windows and put back.

720p (padded to 768x1280), M6, Core ML fp16, CPU and Neural Engine (`convert.py`, `bench.py`):

| Way | Placement | s/frame |
|---|---|---:|
| 5-D permute (first rewrite) | all Neural Engine | 2.81 |
| no attention at all (timing only) | all Neural Engine | 0.53 |
| attention without rearranging (timing only) | all Neural Engine | 0.76 |
| pixel_unshuffle / pixel_shuffle | most on CPU | 95 |
| copy-convolutions + 2-D transpose | all CPU | – |
| two-step in, two-step out | all CPU (no op rejected at small size) | – |
| two-step in, 5-D permute out | all Neural Engine | 0.98 |
| **two-step in, copy-convolution out (`twoC`)** | all Neural Engine | **0.90** |

Against the full-precision original: at most 0.62, mean 0.048 of a level (the graphics chip's fp16: 0.22 / 0.018).
The first load compiles for the Neural Engine: about 2 minutes at 720p; then cached (load in seconds).

Both chips at once (`gpu_loop.py` with Faster's settings, `ne_loop.py`): the graphics chip went
0.537 → 0.757 s, the Neural Engine 0.899 → 1.134 s. Together 0.454 s per frame against 0.537:
about 15% more throughput. With 720p made 1080p, Faster already keeps the Neural Engine busy upscaling
during clean-up, so the gain there would mostly be taken from the upscaler.

1080p (padded to 1088x1920): the Neural Engine took 2.02 s per frame (the graphics chip 1.13 s); the first
load compiled for about 5 minutes. Both at once: 1.62 s and 2.66 s, together 1.00 s per frame against 1.13:
about 11% more throughput.

**Not built.** The gain is 11–15% of noise removal, only for videos already at the output size (otherwise the
Neural Engine is busy upscaling), with a 2–5 minute first compile for each new video size and slightly larger
differences than the graphics chip's. The two chips share memory, and this network moves a lot of data, so each
slows the other down. The converter was installed in a throwaway folder, never in the app's Python.
