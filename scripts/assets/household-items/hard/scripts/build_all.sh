#!/bin/sh
# build every item, one Blender at a time, no rendering
H="$(cd "$(dirname "$0")" && pwd)"
for s in plates.py cabinets.py sink.py range.py fridge.py blind.py extras.py more.py bath.py; do
    "$H/run.sh" "$s" 2>&1 | grep -E "Error|Trace|assert|line [0-9]"
    echo "done $s"
done
python3 -I "$H/verify.py"
