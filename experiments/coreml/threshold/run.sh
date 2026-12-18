set -eu
root="$HOME/video-enhance"
py="$root/venv/bin/python"
export PYTORCH_ENABLE_MPS_FALLBACK=1
"$py" capture.py >prep.log 2>&1
"$py" "$root/restore.py" source clean --device mps --weights "$root/tools/restore/scunet_color_real_psnr.pth" >clean.log 2>&1
export ENHANCE_LAB_MODEL="$PWD/../hd.mlmodelc"
for mode in gpu ne;do
 script="$root/upscale_esr.py"
 if test "$mode" = ne; then py="$PWD/../venv/bin/python"; script="$PWD/../corrected/stage/upscale_esr.py";fi
 "$py" "$script" clean "$mode" --weights "$root/tools/backup/RealESRGAN_x2plus.pth" --scale 2 --device mps --require-gpu --fit 1920 1080 --mix 1.0 >"$mode.log" 2>&1
done
