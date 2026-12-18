#!/bin/bash
# Run in a fresh staged directory with the isolated interpreter first in PATH.
set -eu -o pipefail
lab=$(cd "$(dirname "$0")/.." && pwd)
base="$HOME/video-enhance"
ref="$base/previews/hd/1.6/eyes/parallel/GPU.mp4"
test -f "$ref"
test ! -e preview.mp4
test ! -e preview.log
test -d "$ENHANCE_LAB_MODEL"
export PYTORCH_ENABLE_MPS_FALLBACK=1
python -c 'import sys,pathlib; assert sys.prefix!=sys.base_prefix and pathlib.Path(sys.prefix).resolve()!=(pathlib.Path.home()/"video-enhance/venv").resolve()'
/usr/bin/time -p python -u pipeline-stage/enhance.py --out "$PWD/preview.mp4" --preview --start 49.8 --preview-seconds 3.3 --res 1080 --model real --fps keep --faces --cleanup full --shadows auto --stabilize "$base/previews/hd/1.5/stress/sample.mp4" >preview.log 2>&1
grep 'Time taken' preview.log
grep -q 'Verified 99 pipelined frames' preview.log
grep -q 'Split Real-ESRGAN 2x via Metal and Core ML CPU_AND_NE' preview.log
if grep -qE 'processor|switching to' preview.log; then exit 1; fi
python "$lab/compare.py" "$ref" preview.mp4 |tee comparison.log
python "$lab/temporal.py" "$ref" preview.mp4 >temporal.log
grep 'motion_residual' temporal.log
