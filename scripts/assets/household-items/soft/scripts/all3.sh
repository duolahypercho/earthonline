#!/bin/sh
# rebuild throw maps (kept drape), export every item, check
cd "$(dirname "$0")/.."
scripts/bl.sh scripts/throw.py compose | grep -E 'throw tris|mm per|Error|Trace|line|assert'
for i in couch_three_seat_worn throw_blanket_dark_fringed cushion_loose_faded_print cushion_loose_green; do scripts/bl.sh scripts/export.py $i | grep -E 'BUILT|Error|Trace|line'; done
scripts/bl.sh scripts/check.py | grep -E 'CHECK|DEPTH|RESULT|Error|Trace|line'
