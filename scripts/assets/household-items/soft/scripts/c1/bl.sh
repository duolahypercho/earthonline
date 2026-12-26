#!/bin/sh
# bl.sh script.py [args]: one headless Blender, processor only, waits while another session is timing.
while [ -e "$(dirname "$0")/../../../../engine10/quiet" ]; do sleep 20; done
S="$1"; shift
exec nice -n 15 /Applications/Blender.app/Contents/MacOS/Blender -b --factory-startup --disable-autoexec --python-exit-code 1 -t 4 -P "$S" -- "$@"
