#!/bin/sh
cd "$(dirname "$0")/.."
for i in curtain_faded_gathered curtain_faded_drawn; do scripts/bl.sh scripts/export.py $i | grep -E 'BUILT|Error|Trace|line'; done
scripts/bl.sh scripts/flatview.py renders/flat2 | grep -E 'Error|Trace|line'
scripts/bl.sh scripts/flat.py rug | grep -E 'size|Error|Trace|line'
scripts/bl.sh scripts/chair.py | grep -E 'armchair|Error|Trace|line'
scripts/bl.sh scripts/throw.py compose | grep -E 'mm per|Error|Trace|line'
for i in rug_worn_bordered armchair_wood_leather_worn throw_blanket_dark_fringed; do scripts/bl.sh scripts/export.py $i | grep -E 'BUILT|Error|Trace|line'; done
scripts/bl.sh scripts/check.py | grep -E 'DEPTH|RESULT|Error|Trace|line'
scripts/bl.sh scripts/flatview.py renders/flat2 | grep -E 'Error|Trace|line'
scripts/bl.sh scripts/single.py armchair_wood_leather_worn renders/armchair2 | grep -E "Error|Trace|line"
scripts/bl.sh scripts/setview.py renders/set2 | grep -E 'Error|Trace|line'
echo ALLDONE
