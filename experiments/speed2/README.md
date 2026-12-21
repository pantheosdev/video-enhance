# Speed, round 2, 20 December 2026

Everything here is part of **Faster** (off by default) unless it says the default changes. Default exports stayed byte-identical.

## 1. The Neural Engine for more sizes and the 4× upscaler

Faster used the Neural Engine only for 1280×720 video made 1920×1080 (Real-ESRGAN x2plus). The compiled model in `tools/faster/body.mlmodelc` keeps its program as text and its weights as numbered blocks, so other copies can be written without Apple's converter: x4plus has the same 23 middle blocks with other numbers, and another picture size is a different number in the program. `faster.py` (`make_variant`) writes them once into `tools/faster/sizes` and checks them by checksum. The helper (`neural.swift`) now takes the size; without one it does what it did before.

Middle of the upscaler, Neural Engine against the graphics chip (`ne_test.py`, 4 frames each):

| | Graphics chip, whole upscaler | Neural Engine, middle | Difference |
|---|---:|---:|---|
| x2plus, 1280×720 (as before) | 0.89 s | 0.42 s | mean 0.04, at most 2 levels |
| x4plus, 640×360 | 0.90 s | 0.43 s | mean 0.10, at most 4 levels |
| x2plus, 1920×1080 | 1.99 s | 1.04 s | mean 0.05, at most 4 levels |

1080p is not used: the shared worker that Faster needs keeps the original memory limit above 720p. Sizes need at least 128 pixels per side.

Exports of 3-second clips, made 1920×1080:

| Clip | Standard | Faster before | Faster now |
|---|---:|---:|---:|
| 640×360 (4× upscaler) | 1m 45s | 1m 43s | 52s |
| 854×480 (2× upscaler) | 1m 21s | 1m 15s | 45s |
| Piano lesson, 640×360 | 2m 13s | 2m 10s | 1m 03s |

The first 360p export included making the 4× copy and Core ML preparing it. Against the standard export: 47.6 dB (360p) and 47.4 dB (480p), the same as Faster before.

## 2. Faces

Profile of face repair on 119 frames of the guitar lesson (`timed.py` makes a copy that prints its parts): finding faces 9.8 s, the face model 32.6 s, pasting faces back 27.4 s (hidden behind the model).

- Face model (CodeFormer) at half precision: 0.20 → 0.09 s per face (`cf_bench.py`). Over 40 real faces the mean difference was 0.14 of a level; the largest were a few pixels at a hairline. Its codebook lookup needed one change to work at half precision (`codebook_feat`). Faster only.
- Face-parsing network at half precision: 119 → 49 ms (`parse_time.py`). Faster only.
- Pasting faces back on a band of rows around each face instead of the whole frame, and writing frames on their own thread. Byte-identical (2,000 random placements, 53 real frames, `paste_check.py`), so the default uses it too.

Face repair alone, guitar lesson: 46.3 s → 44.5 s by default (identical frames), 29.6 s with Faster.

Whole exports with Repair faces:

| Clip | Faster before | Faster now | Face score before / now |
|---|---:|---:|---|
| Piano | 3m 09s | 1m 35s | 28.98 / 28.99 dB |
| Guitar | 3m 02s | 1m 32s | 27.49 / 27.50 dB |
| Family | 3m 31s | 1m 47s | 26.17 / 26.17 dB |

Default exports with faces (piano, family) were byte-identical to the installed engine; piano's face step went from 54 to 51 s.

## Tried and dropped

- Face finding at half precision: 88 → 58 ms per frame, but eye and mouth points moved 1.5 pixels on average and up to 11 (`det_half.py`).
- Several faces through the face model at once: no faster on this Mac.
- Trimming columns as well as rows when pasting faces: up to 1 level different, so not identical.
- Cleaning only the parts of a frame that changed (`skip_test.py`): noise makes most of a frame change, so it saved 12–32% of the clean-up and cost up to 0.3 dB.

The scripts expect the scratch clips they were written with (set `CLIPS`) and are kept as a record. The clips are not included.
