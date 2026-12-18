# Isolated one-frame repairs

This is a lab test only. The live engine stays unchanged. Use a fresh folder alongside the compiled hd.mlmodelc, venv and corrected/stage from the full-resolution Core ML trial. The latter is the ordinary stage from reproduce.py with the current eye-spacing correction, without the parallel patch. Use the same HD conversation stress source as the long run. Copy this directory's files into that fresh folder and run these commands from there.

~~~sh
export PYTORCH_ENABLE_MPS_FALLBACK=1
python="$HOME/video-enhance/venv/bin/python"
"$python" checks.py
"$python" instrument.py
bash run.sh
bash audit.sh
"$python" summary.py
bash gate.sh
"$python" evaluate.py
~~~

The capture stops at the first extraction and substitutes frames 360 through 400 from the prepared video. The final frame supplies lookahead. This tests a fresh track window and does not replay cached tracking from preceding chunks. The instrumentation writes detection plans to JSON in the working directory and intentionally refuses to overwrite earlier results.

On December 17 the difference was reproducible at 92.75 s. The GPU and Neural Engine upscales produced eye distances of 12.00197 and 11.99524 source pixels. The minimum is 12. Using a common detector input reduced both runs to 73 repairs, also removing another repair. Instead the candidate suppresses only an isolated crossing less than half a pixel above the minimum, between two adjacent ineligible detections on one track. It never enables an ineligible repair. Tests cover gaps, endpoints, sustained crossings and size limits.

The candidate produced 74 repairs in both runs versus 75 and 74. Relative to the original GPU repair, only frame 371 changed, affecting 17,820 pixels by at most 4 levels per channel. Counts do not establish identity or pixel equality across backends. No verified speed gain. Repeat with independent conversations, motion, low light and carried tracks before considering release.
