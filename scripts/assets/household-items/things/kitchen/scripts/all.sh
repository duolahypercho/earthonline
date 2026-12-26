#!/bin/sh
# all.sh [round] : build and check every item, render each, make sheet.jpg.  One Blender at a time.
cd "$(dirname "$0")/.." || exit 1
BL=../../floor2/scripts/bl.sh
R=${1:-f}
ITEMS="things_counter_back toaster_two_slot things_sink_side things_beside_stove papers_magnets_panel things_cutting_board bin_swing_top mat_woven_small"
for i in $ITEMS; do
    sh $BL scripts/mk.py $i 2>&1 | grep -E '^BUILT|Error|line [0-9]'
done
for i in $ITEMS; do
    sh $BL scripts/look.py $i $R 64 2>&1 | grep -E '^LOOK|Error'
done
sh $BL scripts/sheet.py $R 2>&1 | grep -E '^SHEET|Error|line [0-9]'
