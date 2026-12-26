#!/bin/sh
cd "$(dirname "$0")/../.."
scripts/c1/bl.sh scripts/bed.py | grep -E 'atlas|mm per|bed size|blanket|nonmanifold|Error|Trace|line '
scripts/c1/bl.sh scripts/export.py bed_double_slept_in | grep -E 'level|BUILT|Error|Trace|line '
scripts/c1/bl.sh scripts/c1/bed_shot.py "$PWD/out/bed_double_slept_in/bed_double_slept_in.glb" "$PWD/renders/c1/bed" 48 | grep -E 'Error|Trace|line '
