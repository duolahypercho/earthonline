#!/bin/sh
# bl.sh script.py [args]: one headless Blender, processor only.
S="$1"; shift
exec nice -n 15 "${BLENDER:-/Applications/Blender.app/Contents/MacOS/Blender}" -b --factory-startup --disable-autoexec --python-exit-code 1 -t 4 -P "$S" -- "$@"
