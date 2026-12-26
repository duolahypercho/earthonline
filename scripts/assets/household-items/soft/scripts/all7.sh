#!/bin/sh
cd "$(dirname "$0")/.."
scripts/bl.sh scripts/flat.py rug | grep -E 'size|Error|Trace|line'
for i in curtain_faded_gathered curtain_faded_drawn rug_worn_bordered; do scripts/bl.sh scripts/export.py $i | grep -E 'BUILT|Error|Trace|line'; done
scripts/bl.sh scripts/check.py | grep -E 'DEPTH|RESULT|Error|Trace|line'
scripts/bl.sh scripts/flatview.py renders/flat3 | grep -E 'Error|Trace|line'
