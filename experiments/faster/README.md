# Faster mode

An optional switch, off by default. While the graphics chip cleans a frame, the Neural Engine runs the middle of the 2× upscaler for the previous one. It is the **edge** split from ../coreml/split, with the 179 MB Python environment replaced by a small native helper (neural.swift). With the switch off, exports are byte-identical to before.

- `faster.py`: when it applies, the worker, and the order of work. Any failure falls back to the standard path for the rest of that video.
- `build.py DEST --model body.mlmodelc`: applies the engine changes to a copy, outside the installation.
- `faster_mode.py`: tests. `trial.sh` and `stop.py`: short exports, including a killed helper, Stop and resume.
- The compiled model comes from `../coreml/split/split_esr.py`. Its digests are written into faster.py.

## Time

| Export | Standard | Faster |
|---|---:|---:|
| 200 s, 4 to 24 fps, Full, faces | 38m37s | 31m16s |
| 3.3 s dark preview, Full, faces | 4m24s | 3m27s |
| 4 s dark preview, Light, faces | 5m14s | 4m05s |

One run each on this Mac. The 200-second standard time is from earlier the same day.

## Scope

8-bit 1280×720 → 1920×1080, Real-ESRGAN x2plus with the standard mix, noise removal Light or Full, Apple silicon, 16 GB or more.

## Faces

`../faces/facecheck.swift` finds every face in one movie with Apple's Vision framework and measures the same box in both. Shape is landmark movement as a percent of the distance between the eyes.

| Comparison | Faces | Shape median / 99% | Pixel mean | Pixel peak |
|---|---:|---:|---:|---:|
| Standard vs the same frames with ±1 level of random noise | 200 | 1.31 / 15.21 | 0.656 | 1 |
| Standard vs Faster, motion stage, ten windows | 200 | 0.87 / 7.18 | 0.182 | 22 |
| Standard vs Faster, 200-second export | 9,600 | 1.02 / 7.63 | 1.698 | 50 |
| Standard vs Faster, dark preview, Full | 198 | 3.25 / 12.58 | 1.532 | 35 |
| Standard vs Faster, dark preview, Light | 240 | 2.89 / 9.55 | 1.559 | 25 |

The landmark finder itself moves this much when the picture barely changes, so these shape figures are within its own jitter. The last three rows compare compressed movies, the first two compare frames before compression. The worst cases were also checked by eye. All of this is one conversation clip with two people, so it is not proof for every face.

## Dark-scene motion guides: not included

Distance from the real withheld frames, in the face area:

| Version | Normal | Dark |
|---|---:|---:|
| Standard | 3.671 | 1.136 |
| Faster | 3.667 | 1.135 |
| Faster with adaptive guide | 3.646 | 1.113 |
| Faster with pooled motion | 3.667 | 1.135 |

The adaptive guide was closer on 75 of 80 dark faces, by about 0.02 of 255 levels, which nobody can see. Over the whole moving area it made two of these four darkened windows worse, and earlier it made most of 12 further night clips worse. Darkness here is simulated.
