#!/bin/sh
# a copy of items/src-scripts/blender.sh with 4 threads; runs any script.  sh blender.sh script.py [args]
here=$(cd "$(dirname "$0")" && pwd)
root=$(cd "$here/../../.." && pwd)
quiet=${ITEMS_QUIET:-$root/../engine10/quiet}
blender=${BLENDER:-$HOME/Library/Caches/earth-online-tools/Blender-4.5.3.app/Contents/MacOS/Blender}
while [ -e "$quiet" ]; do sleep 30; done
script=$1; shift
exec nice -n 15 "$blender" -b --factory-startup -t 4 --python-exit-code 1 --python "$script" -- "$@"
