#!/bin/sh
# Run one item script in headless Blender, CPU only. Waits while the "quiet" file exists (someone is timing the game).
#   sh blender.sh build.py [item ...]      sh blender.sh check.py [--no-render] [item ...]
here=$(cd "$(dirname "$0")" && pwd)
root=${ITEMS_ROOT:-$(cd "$here/../.." && pwd)}
quiet=${ITEMS_QUIET:-$root/../engine10/quiet}
blender=${BLENDER:-$HOME/Library/Caches/earth-online-tools/Blender-4.5.3.app/Contents/MacOS/Blender}
while [ -e "$quiet" ]; do sleep 30; done
script=$1; shift
exec nice -n 15 "$blender" -b --factory-startup -t 6 --python-exit-code 1 --python "$here/$script" -- "$@"
