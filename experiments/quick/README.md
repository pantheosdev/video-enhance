# Quicker noise removal for Faster mode, 20 December 2026

Apple M6, 12 graphics cores, 24 GB. SCUNet in half precision on the graphics chip, as installed.

## Where the time goes

One 768×768 square took 0.41 s: window attention 36%, convolutions 27%, linear layers 14%, layer norm 9%, GELU 9% (prof.py). No single step dominates. Running SCUNet on the Neural Engine was not retried: the 17 December lab (experiments/coreml) showed most of it falls back to the processor there.

## Two changes, both only with Faster

| Per frame, noise removal only | 720p | 1080p |
|---|---|---|
| Standard (768 squares) | 0.81 s | 1.78 s |
| Built-in attention routine | 0.73 s | 1.57 s |
| Built-in attention, whole frame | 0.59 s | 1.24 s |

The attention routine alone was about 4 times faster than the current code (sdpa.py). Against a full-precision run on the processor, the mean error stayed 0.0470 levels; the two half-precision versions differ by at most 0.14 levels (check_attn.py).

Whole frames need about 5.5 GB at 1080p, so they are used only on Macs with 16 GB or more and up to 1920×1088. Against known clean pictures with added noise and compression (quality.py), whole frames scored the same over the frame and slightly better where squares used to meet: 37.40 dB both, seams 37.03 → 37.05 dB (1080p); 38.12 → 38.14 dB, seams 37.82 → 37.95 dB (720p aerial).

## Whole exports, 3-second clips, default settings otherwise

| Clip | Standard | Faster before | Faster now |
|---|---|---|---|
| 1280×720 made 1920×1080 | 2m 44s | 1m 46s | 1m 26s |
| 1920×1080 | 2m 58s | 2m 58s (no effect) | 2m 10s |
| 3840×2160 | 3m 31s | 1m 18s | 1m 05s |

Faster exports against standard ones: 47.7 dB (720p), 48.4 dB (1080p), 44.2 dB (4K, the same as before). Standard exports were byte-identical to 1.8.0 at all three sizes.

The scripts expect the scratch clips they were written with and are kept as a record.
