# Direct RIFE motion experiments on the MacBook, 17 December 2026

Only the worker change is installed. It keeps two inference workers and uses two readers and six writers for GPU jobs on macOS with at least eight logical CPUs, 24 GiB RAM, 1920×1080 input and at least 48 output frames. The shipped RIFE 4.6 graph and weights are unchanged. No second pass is needed.

## Motion accuracy

Four six-frame windows per backend gave 100 generated 1080p frames after excluding anchors, joins and padding. Each row compares the same graph on GPU and split upscaler inputs. Counts are individual RGB channel differences above 32 out of 255. A separate check used ten 13-frame windows of 720p conversation footage at sixfold interpolation, withholding ten actual frames each. Moving areas have a 9×9 mean grayscale endpoint difference above 12. Lower mean absolute error (MAE) is better. The last 40 withheld frames include simulated darkness and grain.

| Graph | Above 32 | Peak | Normal moving MAE | Dark moving MAE |
|---|---:|---:|---:|---:|
| Original | 1538 | 93 | 11.6258 | 5.6592 |
| pool | 453 | 61 | 11.6389 | 5.6575 |
| half | 1975 | 91 | 12.0918 | 5.6311 |
| poolhalf | 556 | 76 | 12.1062 | 5.6396 |
| mix25 | 1042 | 119 | 11.6245 | 5.6552 |
| mix50 | 2205 | 91 | 11.6223 | 5.6543 |
| stage2 | 1523 | 87 | 11.6236 | 5.6534 |
| stages | 354 | 61 | 11.6276 | 5.6627 |

Averaging at both early scales reduced disagreements by 77% but slightly increased error on withheld frames. The stage2 result was marginal and one window's peak rose from 42 to 87. This single sample cannot establish general improvements in fast motion. Keep these graphs experimental.

## Throughput

On the original graph with split input, 144 PNGs took 11.572 s with default workers, 8.328 s with 2:2:6 and 8.614 s with 2:4:4. Both trials had zero changed files. Different worker settings were used across graph experiments, so use only matched worker comparisons for speed.

The 200-second 720p to 1080p, 4 to 24 fps split benchmark took 1894.5 s versus 2030 s previously. Interpolation fell from 399 to 281 s. The whole MP4 matched the previous split file byte for byte. Peak sampled RSS was 3328 MiB. All 4800 timestamps and 9600000 audio samples matched the GPU baseline. The previous GPU run took 2522 s. The split run saved 24.9% against it but still differed in picture (SSIM 0.990998, PSNR 47.15 dB, peak RGB difference 142). These are individual runs. Do not attribute the combined gain to the shipping worker change.

## Reproduce the short checks

Use a fresh scratch directory on the installed Mac. Link the prepared split motion fixture as stress, containing gpu-motion/input and edge-motion/input. Keep the original sample at previews/hd/1.5/stress/sample.mp4 under the installation. See the [split setup](../../README.md). Run in zsh with Metal access.

```sh
export PYTHONPATH="$HOME/video-enhance"
py="$PYTHONPATH/venv/bin/python"
here="$PYTHONPATH/experiments/coreml/split/motion/direct"
variants=(pool half poolhalf mix25 mix50 stage2 stages)
"$py" "$here/variant.py" "${variants[@]}"
"$py" "$here/truth_inputs.py"
for script in run paired quality; do
  "$py" "$here/$script.py" control "${variants[@]}"
done
"$py" "$here/threads.py" 2:2:6 2:4:4
```

Local records are in previews/hd/1.6/direct. The identical prior split movie is retained under previews/hd/1.6/precision/long.
