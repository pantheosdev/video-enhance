# Mixed Metal and Neural Engine trial

This code runs only in the isolated Core ML lab on Apple Silicon. The installed app continues to use Metal. The scope is 8-bit 1280×720, full SCUNet cleanup, Real-ESRGAN x2plus fitted to 1920×1080, original mix, and the same face repair and RIFE as the GPU reference. The two exports below use different frame rates. Comparing speed across them would be misleading.

## How it works

The Neural Engine handles the 23 residual-in-residual dense blocks and the body convolution. Disabling Core ML convolution-scale fusion retains all 92 residual multiplications. Metal runs the input and reconstruction layers. The **edge** variant keeps the input convolution, long skip addition, first enlargement convolution and output projection in float32. It uses half precision for the remaining Metal layers. The **metal** and **mixed** ablations use a half-precision reconstruction, with the input convolution in half and single precision respectively. These names are internal test arguments.

The ordered pipeline starts the next Core ML prediction in a separate local process before reconstructing the previous frame. A single memory-mapped tensor carries the model input and result. SCUNet and all Metal layers share one calling thread. One writer handles fitting and PNG compression. A matching boundary input can reuse both cleaned and upscaled bytes. Per-frame tone lists disable reuse. Quality comparisons use the original models, strengths and frame counts. The lab rejects unsupported combinations and keeps its checkpoint version separate. The compiled model must match the input weights used to construct the Metal layers.

## Reproduce

Use the environment from the parent README and a new folder. The lab environment must resolve the installed engine and dependencies. Set the paths to the corresponding absolute local directories. The variable run refers to the existing parent trial with inputs, full-mps, full-fp32, full-CPU_AND_NE and hd.mlmodelc. The prep variable refers to a work directory containing the full stabilized 200-second prep.mkv from the threshold experiment. Keep this test data out of Git.

~~~sh
lab="$HOME/video-enhance/experiments/coreml"
split="$lab/split"
export PATH="$work/venv/bin:$PATH" PYTORCH_ENABLE_MPS_FALLBACK=1
mkdir "$work/split"
cd "$work/split"
export ENHANCE_LAB_MODEL="$PWD/body.mlmodelc" FULL_MODEL="$run/hd.mlmodelc"
PYTHONPATH="$lab" python "$split/split_esr.py"
PYTHONPATH="$lab" python "$split/verify_inputs.py" body.mlmodelc "$run" edge
mkdir stress
cp "$split"/motion/*.{py,sh} stress/
cd stress
PYTHONPATH="$HOME/video-enhance" bash base.sh "$prep"
PYTHONPATH="$lab:$split" python runner.py old mixed metal edge
bash post.sh gpu old mixed metal edge
bash fp32.sh
python scores.py gpu old mixed metal edge
python scores.py fp32 gpu old mixed metal edge
cd ..
mkdir ordered
cd ordered
python "$split/stage.py" edge --overlap
PYTHONPATH="$PWD/pipeline-stage" python "$split/test_split.py"
PYTHONPATH="$PWD/pipeline-stage" python "$split/check_part.py"
caffeinate -i python -u "$split/benchmark.py"
python "$split/tails.py" "$HOME/video-enhance/previews/hd/1.6/eyes/long/hd.mp4" long/hd.mp4
~~~

For the timed dark preview create another empty directory and run the stage command there without `--overlap`, then `caffeinate -i bash "$split/preview.sh"`. The overlap option is for the long test. It permits one part to encode during the next cleanup and records the part only after verifying the count and computing the digest. Its encode timer measures time spent waiting for encoding, including the final drain. Compare total elapsed time. The script uses a distinct work version and reserves additional temporary space.

The motion test takes six frames around each previously flagged source pair, resets face tracking at each cut and evaluates only the central pair and its five generated pictures. It compares 24 upscaled frames, 24 face-stage frames and 28 motion-stage frames. The reported columns are reference, candidate, stage, mean absolute error per color channel, maximum error, count above 32 levels, PSNR and per-window maxima. Full precision here refers to the upscaler alone. RIFE, face restoration and final compression can amplify even small errors. The full-length run uses continuous tracking, 20 real chunks and the original audio. Never infer perceptual equivalence or identity preservation from a single average.

## Optional face detector recheck

In a newly staged, unused split folder, run `python "$split/recheck.py" pipeline-stage` before starting an export. This creates a separate lab checkpoint version. For detections within 0.10 source pixels of the existing repair size minimum, it uses the cleaned anchor to recompute that frame with the standard GPU upscaler for detection only. It keeps the regular threshold, tracking and rendering rules. A recheck includes all detections on that frame. It cannot recover a missing detection or guarantee matching tracks. Only the two targeted 41-frame windows have been checked. Timing and quality results for the long export predate this option.
