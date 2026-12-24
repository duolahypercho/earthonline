#!/bin/sh
cd "$(dirname "$0")/../.."
scripts/c1/bl.sh scripts/chair.py | grep -E 'size|Error|Trace|line '
scripts/c1/bl.sh scripts/export.py armchair_wood_leather_worn | grep -E 'level|BUILT|Error|Trace|line '
scripts/c1/bl.sh scripts/c1/chair_shot.py "$PWD/out/armchair_wood_leather_worn/armchair_wood_leather_worn.glb" "$PWD/renders/c1/chair_back.png" | grep -E 'Saved|Error|Trace|line '
