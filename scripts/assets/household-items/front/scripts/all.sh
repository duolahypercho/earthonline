#!/bin/sh
# builds every item, one Blender at a time, log in out/build.log
H="$(cd "$(dirname "$0")" && pwd)"
[ $# -eq 0 ] && set -- door gate rails small services coping door_plain door_glazed gate_b entry
for s in "$@"; do
  [ "$(df -g /System/Volumes/Data | awk 'NR==2{print $4}')" -ge 35 ] || { echo "disk below 35 GB"; exit 1; }
  sh "$H/run.sh" "$s.py" 2>&1 | grep -E 'BUILT|Error|error|Traceback|File "|line [0-9]|Assert|Warn'
done
