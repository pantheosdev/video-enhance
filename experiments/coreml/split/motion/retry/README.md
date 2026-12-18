# Fast movement and interpolation retries

This is an experiment using the four independent tracking windows from the split benchmark. It is disabled in the app. It requires the existing local 720p stress fixture. See the split README for generating the inputs. All tests keep the current enhancement models, frame rate, detail controls and face settings.

For each pair of real frames and its five generated frames, average small neighborhoods on a 320×180 copy, then find the largest absolute second difference over time in any color channel. A value above 110 flags a possible abrupt jump. The threshold is exploratory and was selected on this footage. Legitimate movement can also trigger it. The scanner never changes the image used for export. It skips intervals across the four window boundaries.

The trial first recomputes just the two endpoints of each flagged interval with the GPU upscaler on the actual cleaned input. The second run recomputes every source frame in the affected tracking windows. Both run the same face repair and RIFE interpolation again. The GPU reference is used only for verification. Each test uses separate scratch folders. The fallback is deliberately conservative because face size, smoothing and tracking depend on other frames. An arbitrary chunk boundary is not an independent track boundary.

## Reproduction

From a fresh temporary directory on this Mac, with fixture set to the completed split motion stress directory, run the following commands. The optional coverage scan assumes the two existing full exports have already passed the timeline and audio checks.

~~~sh
root="$HOME/video-enhance"
testdir="$root/experiments/coreml/split/motion/retry"
py="$root/venv/bin/python"
"$py" -m unittest discover -s "$testdir"
bash "$testdir/run.sh" "$fixture"
video="$root/previews/hd/1.6"
"$py" "$testdir/coverage.py" "$video/eyes/long/hd.mp4" "$video/precision/long/hd.mp4"
~~~

## Findings

The four six-frame windows cover fast movements around 51.5, 74, 91.25 and 119.75 seconds. Three transitions triggered retries in windows two and three. This scoring uses all 100 generated pictures inside the four windows. It excludes source frames and cross-window transitions. The earlier table in the parent report uses only the central pair in each window.

| Retry policy | GPU source frames recomputed | Mean absolute difference vs GPU | Peak vs GPU | Channel differences above 32 vs GPU |
|---|---:|---:|---:|---:|
| Original split | 0 | 0.10421 | 93 | 1,538 |
| Endpoints | 5 | 0.08398 | 128 | 1,993 |
| Whole tracking windows | 12 | 0.05218 | 60 | 120 |

The endpoints matched the GPU upscaler byte for byte. Subsequent face repair still differed because of adjacent frames. Whole-window retries matched all 50 generated pictures in the two flagged windows exactly. The remaining windows differed. Against the full-precision upscaler with identical downstream stages, whole-window retries lowered large differences from 2,932 to 2,445 but increased the average absolute difference from 0.08662 to 0.08810. Agreement with the GPU is not proof of perceptual equivalence.

The full 200-second comparison is a retrospective screen, excluding the repeated tail after the last source position. The detector flagged 53 of 799 transitions across 19 of 20 parts. It caught eight of 17 intervals with a generated channel difference of at least 75 and missed nine. These counts are specific to the two encoded videos. Reprocessing nearly all parts would defeat the speed objective. No full-length render with this retry policy was attempted. Keep the existing GPU default. The next experiment should address motion estimation directly before final synthesis.
