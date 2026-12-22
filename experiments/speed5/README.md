# Noise removal on the M5/M6 matrix units

`win3.py` is the prototype of `_WINDOW_SOURCE` in restore_arch.py: one kernel per 8x8 window for the first convolution and the whole attention, a second for everything after the 3x3 convolutions. `netb.py CLIPDIR REPS win3` compares the whole network with 1.8.4 and with full precision.

M6 with 12 graphics cores, per frame: 720p 0.377 → 0.285 s, 1080p 0.787 → 0.599 s. Mean error against full precision 0.025 → 0.022 of a level.

Tried and not used:
- The same kernel at 128 channels: 23 ms per block against 20 ms for the usual way. At 256 the second kernel needs more than the 32 KB of shared memory.
- One kernel for the whole picture instead of tiles of 16 pixels: far slower.
- The upscaler's last steps in half precision: 84 → 59 ms and within 0.4 of a level, but a 720p export took as long as before. The Neural Engine needs about 0.48 s per frame and is now the limit there.
