#!/bin/sh
# all.sh <script.py ...> -- <item ...> : build with each script, then render the named items, one Blender at a time
H="$(cd "$(dirname "$0")" && pwd)"
while [ "$1" != "--" ] && [ -n "$1" ]; do "$H/run.sh" "$1" 2>&1 | grep -E "BUILT|Error|Trace|line |assert"; shift; done
shift
for i in "$@"; do "$H/run.sh" render.py "$i" "$H/views/$i.json" 2>&1 | grep -E "Error|error|assert|Trace|line "; echo "rendered $i"; done
