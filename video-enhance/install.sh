#!/bin/bash
# One-time setup for the video enhancer on a Mac.
# Run it from Terminal:   bash install.sh
# It is safe to run again: finished steps are skipped.

set -u

INSTALL_DIR="${INSTALL_DIR:-$HOME/video-enhance}"
TOOLS="$INSTALL_DIR/tools"
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# Official downloads, pinned to exact versions, with their SHA-256 checksums
ESR_URL="https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.5.0/realesrgan-ncnn-vulkan-20220424-macos.zip"
ESR_SHA="e0ad05580abfeb25f8d8fb55aaf7bedf552c375b5b4d9bd3c8d59764d2cc333a"
RIFE_URL="https://github.com/nihui/rife-ncnn-vulkan/releases/download/20221029/rife-ncnn-vulkan-20221029-macos.zip"
RIFE_SHA="4a63a1f3c9c715773c57d2ee51df1b315ed20cd6c63103e45c483ecc4400b595"
# The newer RIFE 4.25 model, run by rife.py (11 MB, MIT). Without it the program above makes the frames.
RIFE_NEW_URL="https://raw.githubusercontent.com/TNTwise/rife-ncnn-vulkan/13338e38debe2e400b3eeecf6792312d01a692f9/models/rife-v4.25"
RIFE_NEW_PARAM="6ba231fb00e4ae82b120f938d9b2df91db32fbf322bd110f29450efaf61848d6"
RIFE_NEW_BIN="10de487a095e61cb2971c39e3b5e17005a70fba6201c77fb96e063f4423b583f"
CF_REPO="https://github.com/sczhou/CodeFormer.git"
CF_COMMIT="b33cc7d639d6545bfcccc7e0bc6ae51f24e79c2b"
CF_REL="https://github.com/sczhou/CodeFormer/releases/download/v0.1.0"
W_CODEFORMER="1009e537e0c2a07d4cabce6355f53cb66767cd4b4297ec7a4a64ca4b8a5684b7"
W_DETECT="6d1de9c2944f2ccddca5f5e010ea5ae64a39845a86311af6fdf30841b0a5a16d"
W_PARSE="3d558d8d0e42c20224f13cf5a29c79eba2d59913419f945545d8cf7b72920de2"
# Backup upscaler (PyTorch), used only if the main one can't reach the graphics chip
BACKUP_URL="https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.1/RealESRGAN_x2plus.pth"
W_BACKUP="49fafd45f8fd7aa8d31ab2a22d14d91b536c34494a5cfe31eb5d89c2fa266abb"
# The main upscaler's model for PyTorch (same network as the ncnn program, faster on the graphics chip)
X4_URL="https://github.com/xinntao/Real-ESRGAN/releases/download/v0.1.0/RealESRGAN_x4plus.pth"
W_X4="4fa0d38905f75ac06eb49a7951b426670021be3018265fd191d2125df9d682f1"
# The lighter upscaler that Faster uses
LIGHT_URL="https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.5.0/realesr-general-x4v3.pth"
W_LIGHT="8dc7edb9ac80ccdc30c3a5dca6616509367f05fbc184ad95b731f05bece96292"
# AI clean-up of compression and noise (SCUNet, Apache-2.0)
SCUNET_URL="https://github.com/cszn/KAIR/releases/download/v1.0/scunet_color_real_psnr.pth"
W_SCUNET="fa78899ba2caec9d235a900e91d96c689da71c42029230c2028b00f09f809c2e"
# Video upscaler that uses neighbouring frames (RealBasicVSR, Apache-2.0), from OpenMMLab's model store
VSR_URL="https://download.openmmlab.com/mmediting/restorers/real_basicvsr/realbasicvsr_c64b20_1x30x8_lr5e-5_150k_reds_20211104-52f77c2c.pth"
W_VSR="52f77c2c835aaa3fe675b3959b2f85010a6c6f63f77f7e279394646e55a4e376"

bold() { printf '\n\033[1m%s\033[0m\n' "$*"; }
ok()   { printf '   ✅ %s\n' "$*"; }
info() { printf '   %s\n' "$*"; }
die()  { printf '\n❌ %s\n' "$1" >&2; [ -n "${2:-}" ] && printf '   %s\n' "$2" >&2; exit 1; }

sha_of() { shasum -a 256 "$1" 2>/dev/null | awk '{print $1}'; }

# download URL FILE SHA  — skips if the file is already there and correct
download() {
  local url="$1" file="$2" sha="$3"
  if [ -f "$file" ] && [ "$(sha_of "$file")" = "$sha" ]; then
    ok "$(basename "$file") already downloaded"
    return 0
  fi
  info "Downloading $(basename "$file")…"
  curl -fL --retry 3 --retry-delay 3 --progress-bar -o "$file.part" "$url" \
    || die "Could not download $(basename "$file")." "Check the internet connection and run install.sh again."
  [ "$(sha_of "$file.part")" = "$sha" ] \
    || { rm -f "$file.part"; die "The download of $(basename "$file") was damaged or changed." "Run install.sh again. If it keeps failing, the file on GitHub may have changed."; }
  mv "$file.part" "$file"
  ok "$(basename "$file") downloaded and checked"
}

# Same as download, but a failure only skips this optional part
download_optional() {
  local url="$1" file="$2" sha="$3"
  if [ -f "$file" ] && [ "$(sha_of "$file")" = "$sha" ]; then
    ok "$(basename "$file") already downloaded"
    return 0
  fi
  info "Downloading $(basename "$file")…"
  if curl -fL --retry 3 --retry-delay 3 --progress-bar -o "$file.part" "$url" \
       && [ "$(sha_of "$file.part")" = "$sha" ]; then
    mv "$file.part" "$file"
    ok "$(basename "$file") downloaded and checked"
    return 0
  fi
  rm -f "$file.part"
  return 1
}

# ---------------------------------------------------------------------------
bold "Video enhancer setup"
info "Installs into: $INSTALL_DIR"

[ "$(uname -s)" = "Darwin" ] || die "This setup is for macOS only."
ARCH="$(uname -m)"
if [ "$ARCH" != "arm64" ]; then
  info "Note: this Mac has an Intel processor. Everything works, but face repair will be slow."
fi
for f in enhance.py face_repair.py upscale_torch.py restore.py restore_arch.py upscale_vsr.py vsr_arch.py upscale_esr.py esr_arch.py faithful.py faster.py neural_faces.py combine.py rebuild.py rife.py enhance.sh; do
  [ -f "$HERE/$f" ] || die "Can't find $f next to install.sh." "Keep all the files from the download together in one folder."
done
FREE_GB=$(df -g "$HOME" | awk 'NR==2 {print $4}')
if [ "${FREE_GB:-0}" -lt 6 ]; then
  die "Only ${FREE_GB} GB of free disk space." "The tools need about 3 GB, plus room to work on videos. Free up space and try again."
fi

# --- 1. Homebrew -------------------------------------------------------------
bold "Step 1 of 6: Homebrew (the Mac's free app installer for Terminal tools)"
if ! command -v brew >/dev/null 2>&1; then
  for b in /opt/homebrew/bin/brew /usr/local/bin/brew; do
    [ -x "$b" ] && eval "$("$b" shellenv)" && break
  done
fi
if ! command -v brew >/dev/null 2>&1; then
  info "Homebrew isn't installed yet. Its official installer will run now."
  info "It will ask for your Mac password (typing won't show on screen) and may ask you to press Return."
  printf '   Press Return to continue, or Control-C to stop… '
  read -r _
  BREW_SETUP="$(curl -fsSL https://raw.githubusercontent.com/Homebrew/install/HEAD/install.sh)" && [ -n "$BREW_SETUP" ] \
    || die "Homebrew could not be downloaded." "Check the internet connection and run install.sh again."
  /bin/bash -c "$BREW_SETUP" \
    || die "Homebrew didn't install." "Scroll up to see why, fix it, then run install.sh again."
  for b in /opt/homebrew/bin/brew /usr/local/bin/brew; do
    [ -x "$b" ] && eval "$("$b" shellenv)" && break
  done
  command -v brew >/dev/null 2>&1 || die "Homebrew was installed but Terminal can't find it yet." "Close Terminal, open it again, and run install.sh again."
  # Make brew available in new Terminal windows too (this is what Homebrew's own installer tells you to do)
  BREW_BIN="$(command -v brew)"
  if ! grep -qs 'brew shellenv' "$HOME/.zprofile"; then
    printf '\neval "$(%s shellenv)"\n' "$BREW_BIN" >> "$HOME/.zprofile"
  fi
fi
ok "Homebrew ready ($(brew --version | head -1))"
BREW_PREFIX="$(brew --prefix)"

# --- 2. ffmpeg, Python, git --------------------------------------------------
bold "Step 2 of 6: ffmpeg (video tool) and Python"
for pkg in ffmpeg python@3.12 git; do
  if [ "$pkg" = git ] && command -v git >/dev/null 2>&1; then
    ok "git already installed"
  elif brew list --versions "$pkg" >/dev/null 2>&1; then
    ok "$pkg already installed"
  else
    info "Installing $pkg (this can take a while)…"
    brew install "$pkg" || die "Could not install $pkg." "Run 'brew doctor' to see what's wrong, then run install.sh again."
    ok "$pkg installed"
  fi
done
PY="$BREW_PREFIX/opt/python@3.12/bin/python3.12"
[ -x "$PY" ] || die "Python 3.12 not found at $PY." "Run: brew reinstall python@3.12   then run install.sh again."
# Check the same optional HDR build preferred by enhance.py.
if [ -x "$BREW_PREFIX/opt/ffmpeg-full/bin/ffmpeg" ] && [ -x "$BREW_PREFIX/opt/ffmpeg-full/bin/ffprobe" ]; then
  export PATH="$BREW_PREFIX/opt/ffmpeg-full/bin:$PATH"
fi
command -v ffmpeg >/dev/null || die "ffmpeg isn't available." "Run: brew reinstall ffmpeg"
for flt in bwdif idet hqdn3d deband cas loudnorm afftdn volumedetect; do
  ffmpeg -hide_banner -filters 2>/dev/null | awk '{print $2}' | grep -qx "$flt" \
    || die "Your ffmpeg is missing the '$flt' filter." "Run: brew upgrade ffmpeg"
done
ok "ffmpeg has everything needed ($(ffmpeg -version | head -1 | awk '{print $3}'))"
FLT="$(ffmpeg -hide_banner -filters 2>/dev/null | awk '{print $2}')"
echo "$FLT" | grep -qx blockdetect || info "Note: this ffmpeg can't measure blockiness, so clean-up strength is judged from noise and bitrate only."
echo "$FLT" | grep -qx zscale || info "HDR exports will stop before processing. For HDR, run brew install ffmpeg-full and retry."
if ! echo "$FLT" | grep -qx vidstabdetect; then
  echo "$FLT" | grep -qx deshake && info "Note: --stabilize will use ffmpeg's basic steadying (vidstab isn't included in Homebrew's ffmpeg)." \
    || info "Note: --stabilize isn't available with this ffmpeg."
fi

mkdir -p "$TOOLS/downloads" || die "Can't create $TOOLS."

# --- 3. Real-ESRGAN (AI upscaler) --------------------------------------------
bold "Step 3 of 6: AI upscaler (Real-ESRGAN)"
download "$ESR_URL" "$TOOLS/downloads/realesrgan-macos.zip" "$ESR_SHA"
if [ ! -x "$TOOLS/realesrgan/realesrgan-ncnn-vulkan" ] || [ ! -f "$TOOLS/realesrgan/models/realesrgan-x4plus.param" ]; then
  rm -rf "$TOOLS/realesrgan" && mkdir -p "$TOOLS/realesrgan"
  unzip -q -o "$TOOLS/downloads/realesrgan-macos.zip" "realesrgan-ncnn-vulkan" "models/*" -d "$TOOLS/realesrgan" \
    || die "Could not unpack the upscaler."
fi
ok "Upscaler unpacked"

# --- 4. RIFE (smoother motion) -----------------------------------------------
bold "Step 4 of 6: AI motion smoothing (RIFE)"
download "$RIFE_URL" "$TOOLS/downloads/rife-macos.zip" "$RIFE_SHA"
if [ ! -x "$TOOLS/rife/rife-ncnn-vulkan" ] || [ ! -f "$TOOLS/rife/rife-v4.6/flownet.param" ]; then
  rm -rf "$TOOLS/rife" "$TOOLS/rife-unpack" && mkdir -p "$TOOLS/rife"
  unzip -q -o "$TOOLS/downloads/rife-macos.zip" "rife-ncnn-vulkan-20221029-macos/rife-ncnn-vulkan" \
    "rife-ncnn-vulkan-20221029-macos/rife-v4.6/*" "rife-ncnn-vulkan-20221029-macos/LICENSE" -d "$TOOLS/rife-unpack" \
    || die "Could not unpack the motion tool."
  mv "$TOOLS/rife-unpack/rife-ncnn-vulkan-20221029-macos/"* "$TOOLS/rife/" && rm -rf "$TOOLS/rife-unpack"
fi
ok "Motion tool unpacked"

mkdir -p "$TOOLS/rife/rife-v4.25"
if ! download_optional "$RIFE_NEW_URL/flownet.param" "$TOOLS/rife/rife-v4.25/flownet.param" "$RIFE_NEW_PARAM" \
   || ! download_optional "$RIFE_NEW_URL/flownet.bin" "$TOOLS/rife/rife-v4.25/flownet.bin" "$RIFE_NEW_BIN"; then
  info "Couldn't download the newer motion model. Everything works, with the older one."
  info "To try again later, run install.sh again."
fi

# These come from GitHub, not the App Store. Downloads made by curl normally have no
# "quarantine" flag, but clear it anyway so macOS doesn't block them.
chmod +x "$TOOLS/realesrgan/realesrgan-ncnn-vulkan" "$TOOLS/rife/rife-ncnn-vulkan"
xattr -dr com.apple.quarantine "$TOOLS/realesrgan" "$TOOLS/rife" 2>/dev/null || true

# --- 5. Face repair (CodeFormer) ----------------------------------------------
bold "Step 5 of 6: AI face repair, clean-up and video upscaler models"
CF="$TOOLS/CodeFormer"
if [ ! -d "$CF/.git" ]; then
  rm -rf "$CF"
  info "Downloading CodeFormer code…"
  git clone -q "$CF_REPO" "$CF" || die "Could not download CodeFormer." "Check the internet connection and run install.sh again."
fi
git -C "$CF" checkout -q "$CF_COMMIT" 2>/dev/null \
  || { git -C "$CF" fetch -q origin && git -C "$CF" checkout -q "$CF_COMMIT"; } \
  || die "Could not get the tested version of CodeFormer."
ok "CodeFormer code ready"
mkdir -p "$CF/weights/CodeFormer" "$CF/weights/facelib"
download "$CF_REL/codeformer.pth" "$CF/weights/CodeFormer/codeformer.pth" "$W_CODEFORMER"
download "$CF_REL/detection_Resnet50_Final.pth" "$CF/weights/facelib/detection_Resnet50_Final.pth" "$W_DETECT"
download "$CF_REL/parsing_parsenet.pth" "$CF/weights/facelib/parsing_parsenet.pth" "$W_PARSE"
mkdir -p "$TOOLS/backup"
download "$BACKUP_URL" "$TOOLS/backup/RealESRGAN_x2plus.pth" "$W_BACKUP"
mkdir -p "$TOOLS/restore"
download "$SCUNET_URL" "$TOOLS/restore/scunet_color_real_psnr.pth" "$W_SCUNET"
mkdir -p "$TOOLS/upscale"
if ! download_optional "$X4_URL" "$TOOLS/upscale/RealESRGAN_x4plus.pth" "$W_X4"; then
  info "Couldn't download the faster upscaler's model. Everything works, just slower."
  info "To try again later, run install.sh again."
fi
if ! download_optional "$LIGHT_URL" "$TOOLS/upscale/realesr-general-x4v3.pth" "$W_LIGHT"; then
  info "Couldn't download the lighter upscaler. Everything works; Faster will upscale more slowly."
  info "To try again later, run install.sh again."
fi
if ! download_optional "$VSR_URL" "$TOOLS/restore/RealBasicVSR_x4.pth" "$W_VSR"; then
  info "Couldn't download the video upscaler. Everything else works; the photo upscaler will be used."
  info "To try again later, run install.sh again."
fi

if [ "${1:-}" = "--rebuild" ]; then      # 10 GB, so only when asked for
  mkdir -p "$TOOLS/rebuild"
  for f in flash wan; do
    [ "$f" = wan ] && sha=638acb6a27c17ba87b2e66a1770f17e61a99ad87cfff6fa3d3e05c2d57f2eb98 || sha=7b8b8c99275fd5c4501b0589cc7b4c4506456a5df83160ef4e207e147b30f714
    download_optional "https://huggingface.co/kopper/RelayVSR/resolve/main/$f.safetensors" "$TOOLS/rebuild/$f.safetensors" "$sha" \
      || info "Couldn't download $f.safetensors, which Rebuild needs. Everything else works. To try again, run install.sh --rebuild."
  done
fi

# --- 6. Python packages and the scripts ---------------------------------------
bold "Step 6 of 6: Python packages (PyTorch for the Mac graphics chip) and the scripts"
VENV="$INSTALL_DIR/venv"
if [ ! -x "$VENV/bin/python" ]; then
  "$PY" -m venv "$VENV" || die "Could not create the Python environment."
fi
"$VENV/bin/python" -m pip install -q --upgrade pip || die "Could not update pip." "Check the internet connection and run install.sh again."
info "Installing PyTorch and helpers (a large download)…"
# First the exact versions the tests passed with, so two installs on different days get
# the same tool. If this Mac's Python can't use those (a much newer or older Python), the
# newest versions inside the tested ranges instead. No --upgrade: a rerun keeps what works.
PKGS=("torch>=2.2,<3" "torchvision>=0.17,<1" "numpy>=1.24,<3" "opencv-python-headless>=4.8,<5" "pillow>=10,<13"
      "pyyaml>=6,<7" "requests>=2.28,<3" "tqdm>=4.60,<5" "scipy>=1.10,<2" "einops>=0.6,<1")
TESTED=("torch==2.15.0" "torchvision==0.29.2" "numpy==2.5.5" "opencv-python-headless==4.14.0.94" "pillow==12.3.0"
        "pyyaml==6.0.4" "requests==2.34.2" "tqdm==4.70.1" "scipy==1.18.1" "einops==0.8.2")
if ! "$VENV/bin/python" -m pip install -q "${TESTED[@]}" 2>/dev/null; then
  info "The tested package versions don't fit this Mac's Python; using the newest ones that should work."
  "$VENV/bin/python" -m pip install -q "${PKGS[@]}" \
    || die "Could not install the Python packages." "Check the internet connection and run install.sh again."
fi
ok "Python packages installed"

FILES="enhance.py face_repair.py upscale_torch.py restore.py restore_arch.py upscale_vsr.py vsr_arch.py upscale_esr.py esr_arch.py faithful.py faster.py neural_faces.py combine.py rebuild.py rife.py enhance.sh README.md"
if [ "$HERE" != "$INSTALL_DIR" ]; then
  # Copy everything first, so a failed copy never leaves a mix of old and new files
  for f in $FILES; do
    if [ -f "$HERE/$f" ]; then
      cp "$HERE/$f" "$INSTALL_DIR/.$f.new" || die "Could not copy $f. The installed version was left as it was." "Free some space, check the folder's permissions, and run install.sh again."
    fi
  done
  for f in $FILES; do
    if [ -f "$INSTALL_DIR/.$f.new" ]; then
      mv -f "$INSTALL_DIR/.$f.new" "$INSTALL_DIR/$f" || die "Could not replace $f." "Run install.sh again."
    fi
  done
fi
if [ -f "$HERE/../THIRD-PARTY-NOTICES.md" ]; then
  cp "$HERE/../THIRD-PARTY-NOTICES.md" "$INSTALL_DIR/THIRD-PARTY-NOTICES.md"
fi
chmod +x "$INSTALL_DIR/enhance.sh" "$INSTALL_DIR/enhance.py"

# Two small helpers that use video tools built into macOS. Built here, so they need Apple's command line tools.
# Without them (or on an older macOS) everything works, in the standard way.
mkdir -p "$TOOLS/faster"
helper() {      # helper NAME MACOS
  local new="$TOOLS/faster/.$1.new"
  if [ -f "$HERE/apple/$1.swift" ] && xcrun --find swiftc >/dev/null 2>&1 \
       && xcrun swiftc -O -swift-version 5 -target "arm64-apple-macos$2" "$HERE/apple/$1.swift" -o "$new" >/dev/null 2>&1; then
    mv -f "$new" "$TOOLS/faster/$1" && return 0
  fi
  rm -f "$new"
  return 1
}
if [ "$ARCH" = "arm64" ]; then
  helper motion 15.4 && ok "Quicker in-between frames for Faster (macOS 15.4 or newer)" \
    || info "Faster will make in-between frames the standard way."
  helper steady 26.0 && ok "Less flicker with Combine frames (macOS 26 or newer)" \
    || info "Combine frames will work the standard way."
fi

# The 'enhance-video' command (a link in Homebrew's command folder, which is already on your PATH)
ln -sf "$INSTALL_DIR/enhance.sh" "$BREW_PREFIX/bin/enhance-video" 2>/dev/null \
  && ok "Command 'enhance-video' added" \
  || info "Couldn't add the 'enhance-video' command. You can still run: $INSTALL_DIR/enhance.sh"

# --- Self-test -----------------------------------------------------------------
bold "Checking that everything works…"
T="$(mktemp -d)"
trap 'rm -rf "$T"' EXIT
mkdir -p "$T/in" "$T/up" "$T/mid"
ffmpeg -v error -f lavfi -i testsrc2=s=64x48 -frames:v 2 "$T/in/%08d.png" || die "ffmpeg test failed."

ESR_BACKUP=0
if "$TOOLS/realesrgan/realesrgan-ncnn-vulkan" -i "$T/in" -o "$T/up" -n realesr-animevideov3-x2 -s 2 \
     -m "$TOOLS/realesrgan/models" -f png >"$T/esr.log" 2>&1 && [ -f "$T/up/00000002.png" ]; then
  ok "AI upscaler runs on this Mac"
elif grep -qiE "vkCreateInstance|invalid gpu|vkCreateDevice|no vulkan" "$T/esr.log"; then
  ESR_BACKUP=1
  info "The main AI upscaler can't reach the graphics chip here, so the backup upscaler will be used (slower)."
else
  tail -5 "$T/esr.log"
  die "The AI upscaler didn't run." "If macOS said it can't check the app for malware: open System Settings > Privacy & Security, click 'Open Anyway', then run install.sh again."
fi

if "$TOOLS/rife/rife-ncnn-vulkan" -i "$T/in" -o "$T/mid" -m "$TOOLS/rife/rife-v4.6" -n 4 -f %08d.png >"$T/rife.log" 2>&1 \
     && [ -f "$T/mid/00000004.png" ]; then
  ok "AI motion smoothing runs on this Mac"
else
  tail -5 "$T/rife.log"
  die "The motion tool didn't run." "If macOS said it can't check the app for malware: open System Settings > Privacy & Security, click 'Open Anyway', then run install.sh again."
fi

GPU="$("$VENV/bin/python" -c 'import torch; print("yes" if torch.backends.mps.is_available() else "no")' 2>/dev/null)" \
  || die "PyTorch didn't load." "Run install.sh again."
if [ "$GPU" = "yes" ]; then
  ok "Face repair can use the Mac's graphics chip"
else
  info "Face repair will use the processor (slower), because PyTorch can't see the graphics chip."
fi
"$VENV/bin/python" - "$CF" <<'PY' || die "Face repair didn't load." "Run install.sh again."
import os, sys, types
repo = sys.argv[1]
sys.path.insert(0, repo)
pkg = types.ModuleType("basicsr"); pkg.__path__ = [os.path.join(repo, "basicsr")]; sys.modules["basicsr"] = pkg
import basicsr.archs.codeformer_arch
from facelib.utils.face_restoration_helper import FaceRestoreHelper
PY
ok "Face repair loads"

rm -rf "$T/up" && mkdir -p "$T/up"
if "$VENV/bin/python" "$INSTALL_DIR/upscale_torch.py" "$T/in" "$T/up" \
     --weights "$TOOLS/backup/RealESRGAN_x2plus.pth" >"$T/backup.log" 2>&1 && [ -f "$T/up/00000002.png" ]; then
  ok "Backup upscaler runs"
elif [ "$ESR_BACKUP" = 1 ]; then
  tail -5 "$T/backup.log"
  die "Neither upscaler could run." "Run install.sh again. If it fails again, save the error lines above for troubleshooting."
else
  info "The backup upscaler didn't run, but it isn't needed on this Mac."
fi

rm -rf "$T/cl" && mkdir -p "$T/cl"
if "$VENV/bin/python" "$INSTALL_DIR/restore.py" "$T/in" "$T/cl" --weights "$TOOLS/restore/scunet_color_real_psnr.pth" \
     --tone '{"black":0.0,"white":0.5,"k":3,"sat":0.9,"chroma_blur":1.5}' >"$T/restore.log" 2>&1 \
     && [ -f "$T/cl/00000002.png" ]; then
  ok "AI clean-up runs"
else
  tail -5 "$T/restore.log"
  die "The AI clean-up didn't run." "Run install.sh again. If it fails again, save the error lines above for troubleshooting."
fi

if [ -f "$TOOLS/upscale/RealESRGAN_x4plus.pth" ]; then
  rm -rf "$T/x4" && mkdir -p "$T/x4"
  if PYTORCH_ENABLE_MPS_FALLBACK=1 "$VENV/bin/python" "$INSTALL_DIR/upscale_esr.py" "$T/in" "$T/x4" \
       --weights "$TOOLS/upscale/RealESRGAN_x4plus.pth" --device mps --require-gpu >"$T/x4.log" 2>&1 \
       && [ -f "$T/x4/00000002.png" ]; then
    ok "Faster upscaler runs on the graphics chip"
  else
    tail -3 "$T/x4.log"
    info "The faster upscaler can't use the graphics chip here, so the standard one will be used."
  fi
fi
rm -rf "$T/x2" && mkdir -p "$T/x2"
if PYTORCH_ENABLE_MPS_FALLBACK=1 "$VENV/bin/python" "$INSTALL_DIR/upscale_esr.py" "$T/in" "$T/x2" \
     --weights "$TOOLS/backup/RealESRGAN_x2plus.pth" --scale 2 --device mps --require-gpu >"$T/x2.log" 2>&1 \
     && [ -f "$T/x2/00000002.png" ]; then
  ok "2x upscaler runs on the graphics chip"
else
  tail -3 "$T/x2.log"
  info "The 2x upscaler can't use the graphics chip here, so the standard one will be used."
fi

if [ -f "$TOOLS/restore/RealBasicVSR_x4.pth" ]; then
  mkdir -p "$T/vin" "$T/vout"
  ffmpeg -v error -f lavfi -i testsrc2=s=96x64 -frames:v 3 "$T/vin/%08d.png" || die "ffmpeg test failed."
  if "$VENV/bin/python" "$INSTALL_DIR/upscale_vsr.py" "$T/vin" "$T/vout" \
       --weights "$TOOLS/restore/RealBasicVSR_x4.pth" >"$T/vsr.log" 2>&1 && [ -f "$T/vout/00000003.png" ]; then
    ok "Video upscaler runs"
  else
    tail -5 "$T/vsr.log"
    info "The video upscaler didn't run here, so the photo upscaler will be used instead."
  fi
fi

bold "All set ✅"
info "To try it, type:   enhance-video --preview "
info "then drag a video file onto this window and press Return."
info "Full instructions: $INSTALL_DIR/README.md"
