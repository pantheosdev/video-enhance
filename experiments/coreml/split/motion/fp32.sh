set -eu
root="$HOME/video-enhance"
export PYTORCH_ENABLE_MPS_FALLBACK=1
"$root/venv/bin/python" "$root/upscale_esr.py" clean fp32 --weights "$root/tools/backup/RealESRGAN_x2plus.pth" --scale 2 --device mps --require-gpu --full-precision --fit 1920 1080 --mix 1.0 >fp32.log 2>&1
bash post.sh fp32
