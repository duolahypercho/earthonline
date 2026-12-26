#!/bin/sh
cd "$(dirname "$0")/.."
scripts/bl.sh scripts/flat.py | grep -E 'size|mm per|Error|Trace|line|assert'
for i in curtain_faded_gathered curtain_faded_drawn curtain_rod_long rug_worn_bordered couch_three_seat_worn; do scripts/bl.sh scripts/export.py $i | grep -E 'level|BUILT|Error|Trace|line'; done
scripts/bl.sh scripts/check.py | grep -E 'DEPTH|RESULT|Error|Trace|line'
scripts/bl.sh scripts/flatview.py renders/flat | grep -E 'Error|Trace|line'
