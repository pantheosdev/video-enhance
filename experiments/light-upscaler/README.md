# realesr-general-x4v3 against x2plus and x4plus, 22 December 2026

Compact network from the Real-ESRGAN project (BSD-3-Clause), 1.2 million weights, 4.9 MB,
SHA-256 8dc7edb9ac80ccdc30c3a5dca6616509367f05fbc184ad95b731f05bece96292. In Faster since 1.13.0.
Real footage was shrunk, compressed (CRF 21), enlarged again and compared with the original, after the engine's own faithful step. Two frames from each of four clips.

| | current | lighter |
|---|---:|---:|
| 640x360 made 2x, ms on the graphics chip | 121 | 43 |
| 1280x720 made 2x | 468 | 168 |
| 640x360 made 4x | 467 | 43 |
| 1.5x: PSNR / SSIM / match of fine detail / amount of it | 33.14 / .9592 / .920 / 0.99 | 33.58 / .9637 / .928 / 1.10 |
| 3x: the same | 29.84 / .9269 / .825 / 0.98 | 29.85 / .9296 / .823 / 0.99 |

The lighter one always makes 4x and is shrunk to the size needed. It changes less from frame to frame in all 12 cases, dark noisy ones included.
At 1.5x it is about 10% too crisp. One face at 1.5x and 3x: 0.2 and 1.3 dB closer to the real one.

Built in as `Light` (esr_arch.py) and `LightUpscaler` (faster.py). Later measurements:
- For 2x the last layer averages each 2x2 pixels itself. At 1.5x on four real clips: 33.57 dB on average, against 33.38 by way of 4x and 32.95 with x2plus. Amount of fine detail 1.06.
- 1280x720 made 2x: 120 ms for the middle on the matrix units, 213 ms on the Neural Engine.
- Beside noise removal: 267 ms a frame alone, 396 beside the middle in one piece, 344 beside the middle in 8 strips (same numbers out). 8x4 tiles kept macOS's model compiler busy for more than ten minutes.
- Whole exports with Faster: 36 -> 9, 40 -> 14, 24 -> 14, 31 -> 26 s. See HANDOVER.md.
- Text and drawings are better at 1.5x. At 3x they are 0.4 dB worse, and very small letters suffer.
