#!/bin/sh
cd "$(dirname "$0")/.."
scripts/bl.sh scripts/bed.py | grep -E 'atlas|mm per|bed size|Error|Trace|line'
scripts/bl.sh scripts/export.py bed_double_slept_in | grep -E 'level|BUILT|Error|Trace|line'
scripts/bl.sh scripts/single.py bed_double_slept_in renders/bed | grep -E 'Error|Trace|line:'
