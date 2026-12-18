# Independent motion guides for split Core ML inference

Experimental MacBook check, 17 December 2026. The app still uses standard GPU inference and standard RIFE 4.6.

## Method

Keep the same model weights. Estimate every flow and mask from the cleaned 720p source, independent of upscaling, face restoration and inference backend. Use the actual enhanced 1080p pictures in the last two warps and final blend. This breaks the feedback from small upscaler rounding differences into motion estimates. It cannot remove differences in the enhanced pixels or make the original motion estimates identical.

The lab sends two images to the existing binary by appending the guide underneath each picture. Only the top 1080 rows are video. The full guide is enlarged with Lanczos and edge padded to 1088 rows. Compact mode packs the 720p guide into a 480-row strip plus alignment, unpacks it with crops and concatenation, and enlarges it with bilinear interpolation on the GPU. This changes sampling as well as transfer cost. The bundled binary lacks a Reshape layer, so the lab avoids that operator. No model download, retraining, repeated upscaling or second motion pass is required for inference.

## Reproduction

Use a fresh scratch directory on the Mac with the local Core ML environment, compiled split body and stress fixture from the [split lab](../../README.md). The control folder holds the two original 144-frame outputs from the [direct motion study](../direct/README.md). Keep the raw sample local. Set the three paths and the Python interpreter below to existing absolute paths.

~~~sh
root="$HOME/video-enhance"
lab="$root/experiments/coreml"
here="$lab/split/motion/guide"
export PYTHONPATH="$root:$lab:$lab/split" PYTORCH_ENABLE_MPS_FALLBACK=1
export ENHANCE_LAB_MODEL="$split_work/body.mlmodelc"
v="$root/venv/bin/python"
ln -s "$split_work/stress" stress
ln -s "$direct_work/control" control
"$v" "$here/guide.py" test gpu identity
for engine in gpu edge; do
  "$v" "$here/guide.py" stress "$engine" clean
done
"$v" "$here/score.py" stress clean
"$v" "$here/../direct/truth_inputs.py"
mkdir held
(cd held && bash "$here/held.sh" ../truth)
bash "$here/sample.sh" "$coreml_python"
bash "$here/evaluate.sh"
~~~

The identity smoke test used the enhanced GPU frame as its own guide. All seven frames of the first interval matched the stock path exactly. The four stress windows compare 100 generated 1080p frames. All 24 real frames per path were unchanged. The standard GPU versus split result was MAE 0.10421, peak 93, with 1,538 channel differences above 32. Guiding both reduced these to 0.08061, 9 and zero. Comparing guided split directly with standard GPU instead gave 0.23328, 196 and 65,649. A backend agreement test alone would have missed that change.

## Withheld footage

Ten independent 13-frame windows from the Paris conversation sample give 30 anchor images and 100 withheld frames. The last four windows have simulated darkness and grain. Anchors alone went through face tracking separately on each backend, each reporting 57 repairs. The reference used all 130 real frames through the standard GPU pipeline with 247 repairs. Tracking resets between windows. The 30 anchors and all window joins and padding are excluded from scoring. RIFE still generates 180 frames in each timing trial. Each candidate must preserve its own 30 anchors exactly.

Moving areas are defined by the grayscale absolute difference of the cleaned endpoints averaged in a 9×9 neighborhood exceeding 12. We check these areas against both the real 720p frames after area resizing the prediction and the enhanced 1080p references. The latter include their own tracking and enhancement errors. Neither metric alone proves visual equivalence. Timing measures one run per mode including packing and RIFE, excluding scoring and earlier AI stages.

| Mode | Moving MAE against enhanced frames, normal / dark | Moving MAE against source frames, normal / dark | Dark channels above 32 vs enhanced | Seconds |
|---|---:|---:|---:|---:|
| Stock GPU | 10.9323 / 4.6320 | 13.2375 / 5.8714 | 203,025 | 10.66 |
| Stock split | 10.9310 / 4.6323 | 13.2364 / 5.8714 | 203,056 | 10.67 |
| Full guide split | 10.9135 / 4.6543 | 13.2163 / 5.8877 | 206,034 | 11.84 |
| Compact split | 10.9125 / 4.6571 | 13.2148 / 5.8885 | 205,597 | 11.20 |
| Adaptive compact split | 10.9125 / 4.6264 | 13.2148 / 5.8818 | 208,166 | 11.49 |
| Linear compact split | 10.9125 / 4.6431 | 13.2148 / 5.9234 | 218,029 | 11.36 |

Adaptive mode uses the 90th percentile of sampled cleaned luminance across the anchors of one shot. Gain is 100 divided by this value and clamped to [1,3]. A smooth shoulder keeps black and white fixed. Linear mode uses 180 with gain capped at six and clips the guide. Neither mode changes enhanced frame brightness directly. Reproduce these follow-ups after the commands above.

~~~sh
for mode in adaptive linear; do
  "$v" "$here/guide.py" held edge "$mode"
  "$v" "$here/score.py" held "$mode" edge
done
for engine in gpu edge; do
  "$v" "$here/guide.py" stress "$engine" adaptive
done
"$v" "$here/score.py" stress adaptive
~~~

The adaptive guide recovered average dark moving accuracy against the enhanced reference. Against camera frames, two dark windows improved and two regressed. Large errors on the enhanced dark frames increased by 2.53% vs GPU. Linear gain made this worse. These are exploratory tests on one source with simulated darkness. None establishes the required combination of speed and accuracy. No 200-second timing was attempted with a failing candidate. The 24.9% earlier result compares a different split configuration with the older GPU worker settings. Retain the standard GPU path.

On all 100 fast-motion stress positions, adaptive guides on both paths reduced peak disagreement from 93 to 8, with zero channel differences above 32 and MAE 0.08056. The guided split path versus the unmodified GPU path reached peak 195, MAE 0.23735 and 67,521 channel differences above 32. This measures a different motion solution, not a count of confirmed visual defects. The guided split trial took 9.30 seconds including packing. See previews/hd/1.6/guide locally for evidence.

## Night surveillance footage, 17 to 18 December

**Result: mixed. No candidate passes, and the app stays on the standard GPU path.** Every clip and mode is in [night/RESULTS.md](night/RESULTS.md).

### Corrections to the first attempt

- The figures first reported for "the bus" were averages over four clips.
- `clean` and `compact` ran the same compact graph, so their equal scores showed nothing. The true full guide had not been run.
- The installed GPU path was missing from the comparison.
- Those runs had no Metal access. RIFE silently used the processor and took about 50 s instead of 4 s. Its timings and pixels say nothing about the app. The kept fresh.log is renamed fresh-cpu-invalid.log in the evidence folder. night.py now stops if RIFE did not use the GPU.
- The crash was a wrong start argument asking for a fifth clip. The frame indexing for the four scored clips was correct.

dark.py and fresh.sh are kept as a record. Use night.py for scoring.

### Method

Each clip has 13 consecutive real frames. Frames 1, 7 and 13 are anchors, and the ten others are withheld. Scores compare each generated frame with the enhanced withheld frame, the source frame, and the installed path's output for the same moment. Anchors must come through unchanged. All modes use 2:2:6 workers and ran three times in rotation. Every repeat was pixel identical.

- Original four clips: a bus, headlights and two tram windows.
- Twelve further clips, chosen from source motion only before any candidate ran (inputs.py).
- The same twelve, darkened about 2.5 stops with grain. This darkness is simulated.

Clips where the moving-area error fell or rose against the installed path, out of 28:

| Mode | Better / worse vs enhanced | Better / worse vs source |
|---|---:|---:|
| Split, stock motion | 10 / 18 | 7 / 21 |
| Split, pool | 15 / 13 | 14 / 14 |
| Split, pool plus compact guide | 11 / 17 | 11 / 17 |
| Split, full guide | 11 / 17 | 10 / 18 |
| Split, compact guide | 12 / 16 | 12 / 16 |
| Split, adaptive guide | 13 / 15 | 14 / 14 |
| Split, linear guide | 7 / 21 | 8 / 20 |
| GPU, compact guide | 12 / 16 | 12 / 16 |

### Findings

- Split upscaling with stock motion stays closest to the app. Its moving-area error changed by at most 0.02 levels on errors of 4.5 to 24. It was still worse on most clips. On undarkened footage 1,916 channels differed by more than 32, with a peak of 117. The two largest cases are small lamps on passing trucks, placed slightly differently. Neither path put them exactly where the real frame did. The darkened set had no difference above 32.
- The guides improved all four original clips, then made 9 or 10 of the 12 further clips worse. The first four were not representative. The compact guide behaves almost the same on GPU and split input, so it is a different motion answer and not a repair of the split path.
- pool cut large errors by 13% on one truck clip (street@4863) but raised them on 9 of the 12 further clips. Apart from linear, it moves furthest from the app.
- The adaptive guide has a gain of 1 on all 16 undarkened clips, so there it is the compact guide. On darkened clips it split 6 to 6, and large errors rose 9.8% on street@4863.
- The linear guide is clearly worse.

### Limits

The clips come from two fixed cameras, some windows are close together, and the darkest set is simulated. The archive frames are small JPEGs (595×245 and 480×295) enlarged to 720p with black borders, so whole-frame averages look better than they should. No faces were tested here. Error against a withheld frame cannot fully describe how a clip looks in motion. Better or worse counts include very small changes.

### Repeat

prepare.sh needs the two CDnet archives, Metal access, ENHANCE_LAB_MODEL and the Core ML Python.

~~~sh
export PYTHONPATH="$HOME/video-enhance"
v="$PYTHONPATH/venv/bin/python"
bash "$here/night/prepare.sh" "$archives" more more "$coreml_python"
"$v" "$here/night/night.py" more --repeat 3
"$v" "$here/night/report.py" more
~~~

Evidence is in previews/hd/1.6/guide/night. All inputs and frames remain in /private/tmp/enhance-coreml.bAZqUgUk/guide/night, which macOS may clear.

## Where the 24.9% came from

The old comparison was 42m02s on the GPU against 31m34s split. The GPU run predates the 2:2:6 worker change. The installed engine was timed again on 18 December with those workers, on the same 200-second job:

| Stage | Installed GPU | Split lab run |
|---|---:|---:|
| Clean-up and upscale | 23m 11s | 15m 28s |
| Faces | 10m 38s | 10m 31s |
| In-between frames | 4m 38s | 4m 41s |
| Encoding | 1m 37s | 5s |
| Other | 48s | 50s |
| Wall time | 2451.2 s | 1894.5 s |

The raw gap is 22.7%. Another export overlapped roughly the first two minutes of the GPU run. Its first part took 2m42s against about 1m59s for the others. Removing about 43 s gives an estimate of 21.3%. So the matched gap is about 21 to 23%, not 24.9%. Roughly 92 s of it comes from overlapped encoding in the lab, which does not need the Neural Engine. These are single runs, hours apart. The GPU export matched its reference byte for byte.

This is a speed figure only. The split export still differs from the installed one, and no split variant passed the night check, so there is no validated speed gain at equal quality for dark footage.
