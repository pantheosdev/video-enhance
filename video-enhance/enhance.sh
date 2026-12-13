#!/bin/bash
# Starts the video enhancer. Usage:  enhance-video [options] video-file …
# Run with no file and it asks you to drag one in.

# Find the real folder of this script, even when started through the 'enhance-video' link
SOURCE="${BASH_SOURCE[0]}"
while [ -L "$SOURCE" ]; do
  DIR="$(cd -P "$(dirname "$SOURCE")" && pwd)"
  SOURCE="$(readlink "$SOURCE")"
  [[ "$SOURCE" != /* ]] && SOURCE="$DIR/$SOURCE"
done
DIR="$(cd -P "$(dirname "$SOURCE")" && pwd)"

# Make sure Homebrew's tools (ffmpeg) are found
for p in /opt/homebrew/bin /usr/local/bin; do
  [ -d "$p" ] && case ":$PATH:" in *":$p:"*) ;; *) PATH="$p:$PATH" ;; esac
done
export PATH

PY="$DIR/venv/bin/python"
if [ ! -x "$PY" ] || [ ! -f "$DIR/enhance.py" ]; then
  echo "❌ The video enhancer isn't fully installed yet."
  echo "   Run install.sh first (see README.md)."
  exit 1
fi

# No video given: ask for one
has_file=0
for a in "$@"; do case "$a" in -*) ;; *) [ -e "$a" ] && has_file=1 ;; esac; done   # an option value isn't a file
for a in "$@"; do case "$a" in -h|--help) has_file=1 ;; esac; done
if [ "$has_file" = 0 ]; then
  echo "Drag a video file onto this window, then press Return:"
  # 'read' without -r turns the backslashes macOS adds before spaces back into plain spaces
  read -e f
  f="${f%"${f##*[![:space:]]}"}"           # trim trailing spaces
  f="${f#\'}"; f="${f%\'}"; f="${f#\"}"; f="${f%\"}"
  [ -z "$f" ] && { echo "No file given."; exit 1; }
  set -- "$@" "$f"
fi

export PYTORCH_ENABLE_MPS_FALLBACK=1
# caffeinate keeps the Mac awake while it works (plug the Mac in for long videos)
if command -v caffeinate >/dev/null 2>&1; then
  exec caffeinate -i "$PY" "$DIR/enhance.py" "$@"
else
  exec "$PY" "$DIR/enhance.py" "$@"
fi
