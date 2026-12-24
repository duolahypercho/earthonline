#!/bin/sh
# throw and cushions, one Blender at a time
cd "$(dirname "$0")/.."
scripts/run_couch.sh r4 hessian_380 hessian_380
scripts/bl.sh scripts/throw.py | grep -E 'simulated|throw tris|mm per|Error|Trace|line|assert'
scripts/bl.sh scripts/pillows.py | grep -E '^cushion|Error|Trace|line'
for i in throw_blanket_dark_fringed cushion_loose_faded_print cushion_loose_green; do scripts/bl.sh scripts/export.py $i | grep -E 'level|BUILT|Error|Trace|line'; done
