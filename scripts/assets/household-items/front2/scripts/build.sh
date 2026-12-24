#!/bin/sh
# builds the three doors, one Blender at a time (processor only)
H="$(cd "$(dirname "$0")" && pwd)"
for s in ${@:-door door_plain door_glazed}; do
  [ "$(df -g /System/Volumes/Data | awk 'NR==2{print $4}')" -ge 35 ] || { echo "disk below 35 GB"; exit 1; }
  sh "$H/blender.sh" "$s.py" 2>&1 | grep -E 'BUILT|Error|error|Traceback|File "|line [0-9]|Assert'
done
