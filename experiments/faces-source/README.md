# Face repair from the source, 20 December 2026

Test clips with a known true face: GarageBand's piano and guitar lessons (640×360 crops, eyes about 20 pixels apart) and three iMovie theme clips (larger faces, adults and children). Each was given mild noise and H.264 compression, then cleaned (SCUNet, full) and upscaled (Real-ESRGAN x4plus) to 1920×1080. Scores are in the face area only, against the true clip enlarged the same way.

## What makes faces look waxy

Noise removal. It wipes skin texture and fine lines that the noisy source still has, and the upscaler then makes the skin look plastic. The face repair took its input and its shapes from the cleaned frames, so it kept that look. Eye colour was already lost to compression in the source, so no step can bring it back honestly.

## Variants (bench2.py), PSNR over the face / at source size / colour error

| Clip | No repair | Repair before | Repair from the source |
|---|---|---|---|
| Piano | 28.79 / 30.24 / 3.33 | 29.29 / 30.73 / 3.21 | 29.66 / 31.08 / 3.13 |
| Guitar | 29.32 / 31.01 / 2.70 | 29.90 / 31.58 / 2.60 | 30.29 / 31.98 / 2.49 |
| Guitar 2 | 28.95 / 30.53 / 2.76 | 29.61 / 31.17 / 2.61 | 30.01 / 31.58 / 2.53 |
| Boat | 30.81 / 31.70 / 2.57 | 30.82 / 31.76 / 2.55 | 31.16 / 32.05 / 2.44 |
| Family | 32.06 / 33.04 / 2.45 | 31.96 / 33.21 / 2.37 | 32.34 / 33.60 / 2.21 |

The group-of-five clip had too few faces large enough to repair to score.

Tried and rejected:
- Lining up the previous frame's repair by motion before steadying: shimmer did not go down (bench.py).
- Using all of the repair (mix 1.0), or full repair from 20-pixel eyes: less accurate, more invented detail.
- Colour from the cleaned frame with brightness from the repair: worse than the repair's own colour.

## Whole exports (score_exports.py)

| Clip | No repair | Repair before | Repair from the source |
|---|---|---|---|
| Piano, face PSNR / shimmer | 27.19 / 6.80 | 27.56 / 6.56 | 27.81 / 6.41 |
| Family, face PSNR / shimmer | 25.32 / 8.49 | 25.31 / 8.58 | 25.33 / 8.56 |

The same time as before. Exports without Repair faces, and with Repair faces but noise removal off, are byte-identical.

The scripts expect the scratch clips they were written with and are kept as a record. The clips are not included.
