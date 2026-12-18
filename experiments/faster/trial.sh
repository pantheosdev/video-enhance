#!/bin/bash
# Short checks of the Faster trial. Usage: trial.sh TRIAL_FOLDER LAB_PREVIEW.mp4
set -u
T=$1; LAB=$2; E=$T/engine; P=$HOME/video-enhance
S=$P/previews/hd/1.5/stress/sample.mp4
O="--preview --start 49.8 --preview-seconds 3.3 --res 1080 --model real --fps keep --faces --cleanup full --shadows auto --stabilize"
mkdir $T/short; cd $T/short
go() { n=$1; shift; "$@" > $n.log 2>&1; echo "$n exit $? $(grep -o 'Time taken.*' $n.log | head -1) $(shasum $n.mp4 2>/dev/null | cut -c1-12)"; }
go standard $P/enhance.sh --out $PWD/standard.mp4 $O $S
go off $E/enhance.sh --out $PWD/off.mp4 $O $S
go faster $E/enhance.sh --faster --out $PWD/faster.mp4 $O $S
shasum $LAB | cut -c1-12
# Two-second parts: shared frames, then the helper dying after the first part
go parts $E/enhance.sh --faster --chunk-seconds 1 --out $PWD/parts.mp4 $O $S
( until grep -q "part 2/" broken.log 2>/dev/null; do sleep 0.2; done; sleep 2; pkill -f "$E/tools/faster/neural" ) &
go broken $E/enhance.sh --faster --chunk-seconds 1 --out $PWD/broken.mp4 $O $S
wait
# Stop during part 2, then run again
$E/enhance.sh --faster --chunk-seconds 1 --out $PWD/resumed.mp4 $O $S > stopped.log 2>&1 &
until grep -q "part 3/" stopped.log 2>/dev/null; do sleep 0.2; done; sleep 3; pkill -INT -f "$E/enhance.py.*resumed.mp4"; wait
tail -2 stopped.log; sleep 1; echo "helpers left: $(pgrep -f "$E/tools/faster/neural" | wc -l)"
go resumed $E/enhance.sh --faster --chunk-seconds 1 --out $PWD/resumed.mp4 $O $S
# A job it can't do
go small $E/enhance.sh --faster --out $PWD/small.mp4 --preview --preview-seconds 1 --res 720 $S
go smallstd $P/enhance.sh --out $PWD/smallstd.mp4 --preview --preview-seconds 1 --res 720 $S
grep -h "Faster mode" *.log | sort | uniq -c; grep -h "AI upscale" *.txt
