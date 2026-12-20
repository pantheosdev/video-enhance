# Combine frames, 20 December 2026

Two neighbours on each side are aligned (unmoved, or with DIS optical flow where that matches better) and averaged with the frame before SCUNet. A neighbour's weight falls to nothing where it differs by more than the noise explains. The shipped version is combine.py. fuse.py is the first prototype.

Simulated night footage, after SCUNet, against the clean original. Six frames per clip. PSNR / SSIM / SSIM on the 15% busiest areas.

| Clip | One frame | Combined |
|---|---|---|
| Person at a piano, fair bit rate | 43.99 / 0.9246 / 0.9191 | 47.02 / 0.9619 / 0.9527 |
| Person with a guitar, fair bit rate | 45.83 / 0.9426 / 0.9171 | 47.24 / 0.9847 / 0.9621 |
| Aerial, moving camera, fair bit rate | 40.07 / 0.8500 / 0.7563 | 42.33 / 0.8968 / 0.8348 |
| Person at a piano, squeezed hard | 44.09 / 0.9445 / 0.9039 | 44.10 / 0.9468 / 0.9069 |
| Person with a guitar, squeezed hard | 48.26 / 0.9860 / 0.9537 | 47.83 / 0.9881 / 0.9566 |
| Aerial, squeezed hard | 39.67 / 0.8340 / 0.7229 | 39.83 / 0.8389 / 0.7316 |

The gain is large when the camera recorded the noise, and small when hard compression already wiped the detail. Frame-to-frame flicker, measured with the prototype, fell from 0.82 to 0.44 levels (piano) and 1.47 to 1.16 (guitar, where the clean original has 1.10).

Around a scene cut, a lamp switched on and a flash, the combined frames were never worse. Frames with a measured noise under 1 level are passed through untouched. It takes about 0.13 s per 720p frame on the M6.

Not tested on real night cameras. The noise here was simulated on daylight video.
