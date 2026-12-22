# Noise removal in one pass, 21 December 2026

bench.py times the whole SCUNet as Faster runs it, with and without the one-pass kernels, against full precision (put the engine's folder in the first line).

| Frame | Before | One pass | Mean error before → after (of 255) |
|---|---|---|---|
| 1280×720 | 0.540 s | 0.376 s | 0.0217 → 0.0253 |
| 1920×1080 | 1.134 s | 0.788 s | 0.0215 → 0.0249 |

Extending it to the 128-channel level took three times as long. Whole exports with Faster, two runs each: 720p made 1080p 84 → 65 s, 1080p 120 → 82 s (3-second clips), 4K 66 → 54 s (1 second).
