# sh round.sh <tag> : build both doors, render both, make a near and a far contact sheet in ../renders
set -e
here=$(cd "$(dirname "$0")" && pwd); cd "$here/.."
sh scripts/blender.sh doors.py > renders/build.log 2>&1 || { tail -30 renders/build.log; exit 1; }
grep -E "BUILT|Error" renders/build.log
J=""
for i in room_door_32 room_door_28; do for f in k f; do for v in full knob foot; do J="$J ${i}:${f}:window:${v}"; done; done; done
J="$J room_door_32:k:dim:full room_door_32:k:dim:knob"
sh scripts/blender.sh look.py $1 $J > renders/look.log 2>&1 || { tail -30 renders/look.log; exit 1; }
r=renders/${1}_room_door
sh scripts/blender.sh sheet.py renders/${1}_far.jpg 640 1060 4 ${r}_32_k_window_full.png ${r}_32_f_window_full.png ${r}_32_k_dim_full.png ${r}_28_k_window_full.png >/dev/null
sh scripts/blender.sh sheet.py renders/${1}_near.jpg 800 800 3 ${r}_32_k_window_knob.png ${r}_32_f_window_knob.png ${r}_32_k_window_foot.png ${r}_28_k_window_knob.png ${r}_28_f_window_knob.png ${r}_28_k_window_foot.png >/dev/null
