set -eu
here=$(cd "$(dirname "$0")" && pwd)
v="$HOME/video-enhance/venv/bin/python"
for pair in gpu-stock edge-stock edge-clean edge-compact; do
    engine=${pair%-*}
    mode=${pair#*-}
    "$v" "$here/guide.py" held "$engine" "$mode" >"$pair.log" 2>&1
    tail -1 "$pair.log"
done
for pair in gpu-stock edge-stock edge-clean edge-compact; do
    "$v" "$here/score.py" held "${pair#*-}" "${pair%-*}"
done
