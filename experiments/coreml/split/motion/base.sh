set -eu
root="$HOME/video-enhance"
py="$root/venv/bin/python"
export PYTORCH_ENABLE_MPS_FALLBACK=1
"$py" prepare.py "$1"
"$py" "$root/restore.py" source clean --device mps --weights "$root/tools/restore/scunet_color_real_psnr.pth" >clean.log 2>&1
"$py" "$root/upscale_esr.py" clean gpu --weights "$root/tools/backup/RealESRGAN_x2plus.pth" --scale 2 --device mps --require-gpu --fit 1920 1080 --mix 1.0 >gpu.log 2>&1
