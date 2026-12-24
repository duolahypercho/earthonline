#!/bin/sh
cd "$(dirname "$0")/.."
scripts/bl.sh scripts/flat.py | grep -E 'size|Error|Trace|line|assert'
scripts/bl.sh scripts/chair.py | grep -E 'armchair|Error|Trace|line|assert'
for i in curtain_faded_gathered curtain_faded_drawn curtain_rod_long rug_worn_bordered armchair_wood_leather_worn; do scripts/bl.sh scripts/export.py $i | grep -E 'BUILT|Error|Trace|line'; done
scripts/bl.sh scripts/check.py | grep -E 'RESULT|Error|Trace|line'
scripts/bl.sh scripts/single.py armchair_wood_leather_worn renders/armchair | grep -E "Error|Trace|line"
