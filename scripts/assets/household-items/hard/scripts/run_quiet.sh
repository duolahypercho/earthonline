#!/bin/sh
# run.sh, but 4 threads at most and it waits while another session is timing the game.
H="$(cd "$(dirname "$0")" && pwd)"
S="$1"; shift
while [ -e "$H/../../../engine10/quiet" ]; do sleep 30; done
exec nice -n 15 /Applications/Blender.app/Contents/MacOS/Blender --background --factory-startup --disable-autoexec --python-exit-code 1 -t 4 --python "$H/$S" -- "$@"
