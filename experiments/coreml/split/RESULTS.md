# MacBook results · December 17, 2026

These are lab trials with the same Real-ESRGAN x2plus weights. The compiled split graph preferred the Neural Engine on 1,082 of 1,082 nonconstant operations. Placement describes the plan. It is not a utilization measurement. Torch 2.15 is newer than the version tested by coremltools 9.0. No model conversion packages were installed in the app environment.

## Fitted stills

These numbers are channel mean absolute errors out of 255 against full-precision Metal after the same 1080p detail protection. They cover eight normal and eight dark inputs.

| Path | Normal | Dark | Combined | Against shipping GPU |
|---|---:|---:|---:|---:|
| Current GPU | 0.05419 | 0.02382 | 0.03900 | 0 |
| Previous full Neural Engine graph | 0.08945 | 0.04656 | 0.06800 | 0.0796 |
| Keep 92 residual scaling operations separate | 0.08439 | 0.04211 | 0.06325 | 0.07568 |
| Split, half input and reconstruction | 0.05346 | 0.02449 | 0.03897 | 0.04102 |
| Split, float input only | 0.05015 | 0.02441 | 0.03728 | 0.04508 |
| Split, float input, first enlargement and output | 0.04772 | 0.02321 | 0.03547 | 0.04917 |

Disabling convolution-scale fusion prevented scaling weights before rounding to half in 69 convolutions. Using higher precision for the layers near image input and output gave a larger improvement. The final variant changed 13.33% of fitted pixels compared with the GPU. The maximum change was seven levels. Maximum change versus full precision was four. No equivalence follows from the improvement in the average.

## Local movement and face tests

Four targeted windows around 51.5, 74.0, 91.25 and 119.75 seconds of the prepared Paris source. All variants reported 47 face repairs in 24 frames. The table shows absolute channel errors against the full-precision upscaler processed with the same downstream models. Each motion comparison contains 20 generated and eight source positions.

| Path | Upscaled mean | After faces | Motion mean | Motion peak | Channels above 32 |
|---|---:|---:|---:|---:|---:|
| Current GPU | 0.06272 | 0.06967 | 0.09119 | 82 | 1,950 |
| Previous Neural Engine | 0.09113 | 0.09822 | 0.11917 | 144 | 1,870 |
| Split, half input and reconstruction | 0.06416 | 0.07113 | 0.09241 | 111 | 1,245 |
| Split, float input only | 0.06062 | 0.06773 | 0.08884 | 148 | 2,060 |
| Split, float input, first enlargement and output | 0.05878 | 0.06560 | 0.08922 | 108 | 2,932 |

Against the installed GPU instead, the final variant reduced the previous Neural Engine motion peak from 139 to 93 and the channels above 32 from 3,496 to 1,502. But individual peaks changed from 38 to 42 in the first window, 102 to 93 in the second, 139 to 78 in the third and 95 to 60 in the fourth. Against the full-precision upscaler its large-error count actually increased. The reference is a numerical comparison and cannot recover missing ground truth. Keep the GPU default.

## End-to-end dark preview and recovery

The 99-frame preview preserved the 158,400 audio samples, decoded audio hash, frame timestamps, 193 repairs and brightness warning. The +58.0 level warning occurred at 2.77 seconds with shadow lifting active. The first two scheduling trials took 3m58s and 4m00s. Isolating the Core ML call in a local process with one shared tensor brought the run down to 3m29s. All three split exports matched byte for byte. The earlier GPU and all-Neural-Engine-upscaling times were 4m18s and 3m09s respectively. The split result saved 19.0% against that GPU control. No new in-between frames were requested for this preview.

Compared with the GPU, the encoded split export measured SSIM 0.991511, PSNR 47.54 dB, mean channel difference 1.194 and maximum 46. The older Neural Engine export measured 0.991495, 47.52 dB, 1.198 and 61. The estimated motion residual near the left head rose from 1.749 to 1.754 and the right went from 2.030 to 2.028. These are small mixed changes. No claim of perceptual equivalence.

A two-part preview from 90 seconds used 4 seconds of input, stabilization, full cleanup, face repair, 1080p at 24 fps, and two-second parts. With and without overlapping encoding the final MP4s were identical. Removing the second saved part in the lab and resuming reused part one and recreated part two and the final file byte for byte.

## 200-second 4 to 24 fps export

| Measurement | Current GPU | Prior parallel Neural Engine | Split with concurrent encoding |
|---|---:|---:|---:|
| Elapsed | 42m02s | 32m52s | 33m50s |
| Time saved vs GPU | — | 21.8% | 19.5% |
| Peak sampled process group RSS | 3,434 MiB | 3,604 MiB | 3,372 MiB |
| Face repairs | 1,558 | 1,557 | 1,559 |
| SSIM vs GPU | 1 | 0.990926 | 0.990998 |
| PSNR vs GPU | Exact | 47.13 dB | 47.15 dB |
| Mean channel difference vs GPU | 0 | 1.1441 | 1.1407 |
| Maximum channel difference vs GPU | 0 | 165 | 142 |

Each timing is one run, with precompiled models and the same local Paris stress source. The GPU and prior Neural Engine controls came from earlier that day. All 20 parts passed, 19 overlap frames were reused and all 4,800 frame timestamps and 9,600,000 decoded audio samples matched. RSS excludes some device memory. The 58-second gap from the previously measured Neural Engine time does not account for experimental face rechecks.

The largest changes on the split export occurred on synthesized frames 1778 and 2877. The local review tool rated 1778 at 29.69 levels against the earlier maximum of 22.77 on frame 1239. Average PSNR and maximum channel difference alone would hide this regression.

Recounting both corrected 1.6 exports against the same GPU file yielded 27,923 channel differences over 32 on the split path across 1,017 frames versus 25,595 across 1,078 frames on the earlier Neural Engine path. Large errors became more concentrated. The older 26,823 figure was measured before the eye-spacing fix. The split output is still experimental.

## Follow-up on face decisions

Part 10 matched at 75 repairs, but part 13 increased to 76. At 128.25 seconds, source frame 513, measured eye spacing was 12.0145 pixels on the split path and 11.5102 on the GPU. A separate guard rechecked borderline detections on Metal using the same cleaned 720p anchor. On the two 41-frame windows this used three GPU rechecks altogether. Both plans then matched the GPU repair counts on every frame, with 75 repairs in each 40-frame committed section. The windows included one lookahead each and started with fresh tracking. No full export with this additional guard has been timed.

The uninstrumented patched face worker also ran the complete part 13 repair on Metal and confirmed 75 repairs in 40 frames. Local evidence is under previews/hd/1.6/precision. No replacement of the app or its default processing path.
