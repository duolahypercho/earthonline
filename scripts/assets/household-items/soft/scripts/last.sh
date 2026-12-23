#!/bin/sh
cd "$(dirname "$0")/.."
scripts/bl.sh scripts/bed.py | grep -E 'bed size|nonmanifold|mm per|Error|Trace|line'
scripts/bl.sh scripts/export.py bed_double_slept_in | grep -E 'BUILT|Error|Trace|line'
scripts/bl.sh scripts/coat.py | grep -E 'coat size|Error|Trace|line'
scripts/bl.sh scripts/export.py coat_on_hook | grep -E 'BUILT|Error|Trace|line'
scripts/bl.sh scripts/check.py | grep -E 'BLANKET|DEPTH|LIMIT|RESULT|Error|Trace|line'
scripts/bl.sh scripts/single.py bed_double_slept_in renders/bed2 | grep -E 'Error|Trace|line:'
scripts/bl.sh scripts/single.py coat_on_hook renders/coat4 | grep -E 'Error|Trace|line:'
echo ALLDONE
