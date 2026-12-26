#!/bin/sh
# run.sh <script.py> [args...]  : headless Blender, processor only, at most 8 threads
H="$(cd "$(dirname "$0")" && pwd)"
S="$1"; shift
exec nice -n 15 /Applications/Blender.app/Contents/MacOS/Blender --background --factory-startup --disable-autoexec --python-exit-code 1 --threads 8 --python "$H/$S" -- "$@"
