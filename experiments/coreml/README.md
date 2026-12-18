# Core ML trials for Video Enhance 1.6

These scripts test alternatives to the installed 1.5.2 GPU engine on Apple Silicon. The app does not import them. They use the same local model weights, with no frame skipping or changes to the strength controls. Different hardware and precision paths can produce different pixels. An experimental result must stay separate from resumable jobs in the app.

## Repeat locally

This lab expects the installed engine in ~/video-enhance, Python 3.12, the Paris stress sample under previews/hd/1.5/stress, the 1.5.2 model files, FFmpeg and macOS 15 or later. The runner checks the input hashes and stages copies of the engine. Use a fresh temporary directory, leave room for several GB of models and frames, and run the comparisons consecutively while the Mac is idle and plugged in. Never install conversion packages over the app's dependencies.

~~~sh
engine="$HOME/video-enhance"
lab="$engine/experiments/coreml"
work="$(mktemp -d /private/tmp/enhance-coreml.XXXXXXXX)"
"$engine/venv/bin/python" -m venv "$work/venv"
python="$work/venv/bin/python"
"$python" -m pip install coremltools==9.0 numpy==2.5.5
"$python" -m pip install --target "$work/converter" numpy==2.2.6
export ENHANCE_CONVERTER="$work/converter"
site=lib/python3.12/site-packages
printf '%s\n' "$engine/venv/$site" "$engine" > "$work/venv/$site/engine.pth"
cp "$engine/venv/$site/distutils-precedence.pth" "$work/venv/$site/z-setuptools.pth"
"$python" -c 'import face_repair, sys; face_repair.load_codeformer(sys.argv[1])' "$engine/tools/CodeFormer"
"$python" "$lab/test_lab.py" -v
"$python" "$lab/reproduce.py" prepare "$work/run"
for action in upscale cleanup tiles export parallel
do
    caffeinate -i "$python" "$lab/reproduce.py" "$action" "$work/run" || break
done
~~~

The converter warns that Torch 2.15 is newer than its tested range. SCUNet conversion needs an older NumPy for one of the conversion passes. Only its conversion processes use that directory. The setuptools startup file enables CodeFormer's distutils import on Python 3.12. Core ML may expose half-precision values in float32 storage. Reject unexpected geometry, nonfinite results and any float32 values that cannot be represented exactly as float16.

## What the runs measure

- **Upscaling** uses the x2plus network at 1280×720. One warmup precedes 16 measured frames from the normal and dark portions. The timed operation includes input transfer, prediction and conversion to BGR. It excludes the common fit to 1080p, which is included in the image comparison. Model setup includes inspection of the compute plan. The plan reports preferred devices. It cannot establish hardware utilization.
- **Cleanup** first measures fixed 384×288 crops. The separate tiles trial uses the actual 720p worker and four overlapping shapes, preserving its 768-pixel tile limit and 32-pixel margin. Timings include the worker, model loading and PNG reads and writes. Conversion and compilation are separate. The CPU and Neural Engine configuration can run entirely on CPU, so inspect the placement logs.
- **Export** compares the installed engine with an isolated Neural Engine upscaler on a 3.3-second excerpt at 49.8 seconds. It runs stabilization, full cleanup, automatic shadows, 1080p upscaling, detail protection, face repair and audio normalization at the source rate. This is real movement with simulated low light, noise and test audio. It excludes frame interpolation.
- **Parallel** uses a single additional worker for upscaling during cleanup. It accepts the controlled test settings only. Its cleanup timer includes the overlapping work. Compare total elapsed time. It verifies exact MP4 equality against serial Neural Engine processing.
- **Comparison** checks stream properties, timestamps, decoded audio, SSIM, PSNR and differences between consecutive frames. The temporal script measures movement-compensated brightness residuals near each head using the same optical flow estimates for both exports. Residuals include legitimate expression changes and compression noise. They do not independently measure perceived quality.

See RESULTS.md for the measured results. Keep generated models, local video and logs outside the source checkout.

## Longer test

After a successful exact serial and parallel comparison, run the following command. The existing benchmark input and reference files under previews/hd must match the installed benchmark hashes. The script reuses its 200-second renderer and timing checks, samples process memory, and compares both exports. Use --verify after the run directory argument to verify a completed run again.

~~~sh
caffeinate -i "$python" -u "$lab/long.py" "$work/run"
~~~

The current comparison requires the corrected GPU reference at previews/hd/1.6/eyes/long/hd.mp4. Older staged engines from before the detector correction use the original reference. The 1.6 rerun results are at the end of RESULTS.md.
