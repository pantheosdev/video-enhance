# Half-size clean-up for 4K, 20 December 2026

Faster mode on 4K cleans a half-size picture with SCUNet and takes brightness detail finer than that from the frame itself, where it stands out above the noise and the cleaned picture has structure. The shipped version is `clean_half` in restore.py (the `guide` variant in zoom.py).

Compared with clean originals, whole frame: PSNR / SSIM / SSIM on the 15% busiest areas.

| 3840×2160 test frame | Full | Half size | 
|---|---|---|
| Aerial video, noisy | 35.33 / 0.9687 / 0.9489 | 35.04 / 0.9681 / 0.9470 |
| Photos with faces, noisy | 36.30 / 0.9497 / 0.9750 | 35.64 / 0.9462 / 0.9716 |
| Photos with faces, dim and noisy | 42.15 / 0.9818 / 0.9559 | 43.73 / 0.9847 / 0.9562 |
| Photos with faces, lightly compressed | 37.74 / 0.9674 / 0.9862 | 36.56 / 0.9602 / 0.9831 |
| Aerial video, lightly compressed | 35.04 / 0.9705 / 0.9507 | 34.67 / 0.9672 / 0.9459 |

A frame took 1.9 s against 7.2 s on the M6. An 8-frame export took 28 s against 73 s. Brightness flicker on a still shot was 1.33 levels against 1.46.

At 1920×1080 the same method lost 0.4 to 1.7 dB, so it is not offered there. Very thin, faint lines soften at 4K too. Razor-sharp graphics such as screen recordings lose more than camera footage.

Noise was simulated, on one frame per clip. The scripts expect the clip folder they were written in and are kept as a record.
