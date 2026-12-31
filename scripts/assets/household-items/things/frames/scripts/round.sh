# sh round.sh <tag> : render the close views of built frames, one contact sheet in ../renders
set -e
here=$(cd "$(dirname "$0")" && pwd); cd "$here/.."
a=door_frame_081_a
J="$a:F:window:far $a:F:window:latch $a:F:window:strike $a:F:window:foot $a:F:window:head $a:F:window:hinge $a:B:window:latch $a:F:dim:latch"
sh scripts/blender.sh look.py $1 $J > renders/look.log 2>&1 || { tail -30 renders/look.log; exit 1; }
p=renders/$1_$a
sh scripts/blender.sh sheet.py renders/$1.jpg 640 640 4 ${p}_F_window_latch.png ${p}_F_window_foot.png ${p}_F_window_head.png ${p}_F_window_strike.png ${p}_F_window_far.png ${p}_F_window_hinge.png ${p}_B_window_latch.png ${p}_F_dim_latch.png >/dev/null
