#!/bin/zsh
# From the part builders to checked game files:  tools/ship.sh [part ...]
# Rebuilds the named parts, turns every skin the right way out, makes the three detail levels and checks them.
set -e
cd ${0:a:h}/..
BL=(${BLENDER:-$HOME/Library/Caches/earth-online-tools/Blender-4.5.3.app/Contents/MacOS/Blender} -b --factory-startup --python-exit-code 1 --python)
show() { grep -E 'FAULT|Error|error:|ORIENT|DUMP|SEEN|triangles|LOD|contact|^inside' || true }
for p in $@; do echo "== build $p"; $BL build/$p.py 2>&1 | show | tail -4; done
echo "== orient"; $BL tools/orient.py 2>&1 | show | tail -12
echo "== dump"; $BL tools/dump.py 2>&1 | show
.venv/bin/python tools/winding.py
echo "== levels"; .venv/bin/python tools/game.py
