#!/bin/sh
# run.sh <script.py> [args] : one headless Blender, processor only, waits while the timing file exists
H="$(cd "$(dirname "$0")" && pwd)"
S="$1"; shift
while [ -e "$H/../../../engine10/quiet" ]; do sleep 30; done
exec nice -n 15 /Applications/Blender.app/Contents/MacOS/Blender --background --factory-startup --disable-autoexec --python-exit-code 1 --threads 8 --python "$H/$S" -- "$@"
