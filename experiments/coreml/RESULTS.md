# MacBook acceleration results · 17 December 2026

Apple M6, 24 GB. The reference is the installed Video Enhance 1.5.2 GPU path. The 1.6 experiment uses the existing weights. The 16 stills include eight normally lit and eight dark, noisy frames. The full export test uses a separate 99-frame consecutive excerpt that overlaps the dark stills. See README.md for scope and reproduction.

## Real-ESRGAN x2plus

| Mode | Setup and placement inspection | Median, 16 warm frames | Mean absolute error against FP32 out of 255 | PSNR against FP32 |
|---|---:|---:|---:|---:|
| Existing Metal FP16 | 0.21 s | 907 ms | 0.0390 | 62.21 dB |
| Core ML with CPU and Neural Engine | 5.94 s | 436 ms | 0.0680 | 59.80 dB |
| Metal FP32 reference | 0.18 s | 2,170 ms | 0 | Exact |

The compute plan preferred the Neural Engine for all 1,025 nonconstant operations. The inference and packing step took 51.9% less time. On fitted 1080p frames the Neural Engine and existing GPU paths differed by 0.0796 levels per channel on average. At least one channel changed in 20.744% of pixels. At least 99.9% of channels were within one level and the maximum difference was seven. The existing path was closer to the same network run at full precision. Full precision measures numerical agreement and is not ground truth for lost detail.

## SCUNet crop experiment

On 384×288 crops the existing GPU took 90.4 ms per frame. Core ML with CPU and GPU selected took 73.5 ms, with 10.1 seconds of load and plan inspection. The maximum channel difference was one. Mean errors against FP32 were 0.01513 and 0.01478 respectively. With only CPU and Neural Engine allowed, the plan put most operations on CPU and the median rose to 2.65 seconds. The trial with all compute units allowed took 73.0 ms but setup with inspection took 97 seconds.

## Full 720p cleanup worker

The four geometry-specific conversions took about 126 seconds altogether. The existing GPU completed the 16-frame set in 13.71 and 13.96 seconds. Core ML on GPU took 64.17 seconds the first time and 26.22 seconds in a second process. The first run spent 35.69 seconds loading models and 16.33 seconds on its first inference. The warmer prediction median of 774 ms excludes image handling and startup. The crop speedup did not carry through to the complete worker on this test.

Both implementations reproduced their own results exactly. Between them, 2.376% of pixels changed with a maximum of one level and a mean error of 0.00802 per channel. Against the full precision network the errors were 0.01286 for Metal and 0.01255 for Core ML. Keep the existing cleanup backend. No long-run crossover was established.

## Complete 1080p dark preview

The reference took 4m 29s, with 1m 33s for upscaling. The serial Neural Engine export took 3m 53s, including 58s for upscaling. This saved 36 seconds overall (13.4%). The control also reproduced the previous installed test MP4 exactly. The test caught and excluded a CPU fallback during development and a separate CodeFormer dependency error in the isolated environment. Both issues were corrected before the timed run.

Both completed exports reported 193 repairs across 99 frames, preserving 158,400 decoded audio samples, their hash, stream properties, and all timestamps. Both flagged the same strong brightness lift at 2.77 seconds. Comparing the encoded exports gave SSIM 0.991495 and PSNR 47.52 dB. The mean RGB channel difference was 1.198 levels out of 255, the 99th percentile was six, and the peak was 61. The encoded comparison includes changes from face processing, downstream filters and video compression. It cannot isolate the source of the peak. The largest mean difference occurred on the last frame. Side-by-side inspection of the head areas there showed similar expressions and softness.

| Head region | Mean motion residual, GPU | Mean motion residual, Neural Engine | Usable flow coverage |
|---|---:|---:|---:|
| Left | 1.749 | 1.752 | 94.8% |
| Right | 2.031 | 2.028 | 92.4% |

These are small differences in two moving regions. This test cannot establish identical quality, identity preservation or the absence of flicker on other videos. Keep the installed GPU upscaler as the default.

## Parallel processing

Pipelining cleanup on the GPU with upscaling on the Neural Engine took 3m 14s on the same preview. It saved 39 seconds compared with sequential Neural Engine processing (16.7%) and 75 seconds compared with the existing GPU (27.9%). The combined cleanup and upscaling step took 103 seconds. Face repair took 77 seconds. The parallel and serial Neural Engine MP4s were byte-identical. All differences from the installed GPU export still apply.

## Complete 200-second benchmark

The pipeline finished in 33m 30s versus 41m 51s for the previous installed GPU reference. That is 8m 21s saved, or 20.0%. Peak sampled process RSS rose from 3,440.3 to 3,600.1 MiB (4.6%). Timing includes startup for the precompiled model. It excludes offline conversion and compilation. These are single runs with the same source and settings at different times.

All 20 parts ran with the pipeline. The 720p source has only four frames per second. Output was 1080p at 24 fps. All 4,800 output timestamps, decoded audio, 9,600,000 samples and stream properties matched. Both reports show repairs in 800 of 800 source frames, one face too small to repair and 18 tracking reconnections. These results do not predict speed on a 30 fps phone clip.

SSIM was 0.990916 and PSNR was 47.11 dB compared with the GPU file. Mean channel difference was 1.146 levels, 99% were within six and the maximum was 165. The peak occurred in an interpolated frame at zero-based index 2877, x 1314, y 664. Of the 26,823 channel differences above 32 levels, 20,767 occurred at offsets two through four of each six-frame group. Original-frame positions peaked at 62. Investigate whether interpolation amplifies upstream differences using paired lossless frames. The encoded comparison alone cannot establish that cause. Keep this backend experimental. Local evidence is in previews/hd/1.6/coreml/long.

## Repeat after the face detector and color-tag corrections

On the corrected 1.6 engine, the same 99-frame dark export took 4m 18s with the GPU, 3m 47s with sequential Neural Engine upscaling and 3m 09s with parallel processing. The parallel result matched the serial Neural Engine result byte for byte, and saved 26.7% compared with the GPU.

The full 200-second rerun took 32m 52s for parallel processing versus 42m 02s on the installed GPU. This saved 9m 10s (21.8%). Peak sampled RSS rose from 3,434.2 to 3,604.4 MiB. All 4,800 timestamps and 9,600,000 audio samples matched. There were 1,557 face repairs versus 1,558 on the GPU. Part 10 had 74 versus 75. SSIM was 0.990926 and PSNR 47.13 dB. The peak channel difference was still 165 levels. Separate lossless trials showed how in-between frame synthesis can amplify a six-level difference into a 99-level difference before encoding. Retain the installed GPU default. Local recordings and logs are under previews/hd/1.6/eyes/parallel.
