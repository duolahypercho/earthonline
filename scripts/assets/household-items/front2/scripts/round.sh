#!/bin/sh
# build all, match the mean, build again, render old/new. usage: round.sh <tag>
H="$(cd "$(dirname "$0")" && pwd)"; cd "$H"
sh build.sh && sh blender.sh mean.py --write | grep -vE '^Blender' && sh build.sh && sh blender.sh mean.py | grep -vE '^Blender'
sh blender.sh look.py "$1" game 2>&1 | grep -E "Traceback|Error"
sh blender.sh look.py "$1" path 2>&1 | grep -E "Traceback|Error"
for m in game path; do for i in garage_door garage_door_plain garage_door_glazed; do for v in front angle; do python3 pair.py $1 $m $i $v; done; done; done
echo ROUND_DONE
