#!/bin/sh
# run_couch.sh ROUND BODY CUSHION: compose, export, render
cd "$(dirname "$0")/.."
scripts/bl.sh scripts/compose.py "$2" "$3" couch | grep -E 'fit|median|mm per|albedo|Error|Trace|line'
scripts/bl.sh scripts/export.py couch_three_seat_worn | grep -E 'BUILT|Error|Trace|line'
scripts/bl.sh scripts/render.py out/couch_three_seat_worn/couch_three_seat_worn.glb "renders/$1" 2.13 eye,arm,close,seat05 | grep -E 'SIZE|Error|Trace'
