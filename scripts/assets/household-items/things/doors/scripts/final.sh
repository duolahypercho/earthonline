# sh final.sh : build, render the comparison set, make out/sheets/doors.jpg
set -e
here=$(cd "$(dirname "$0")" && pwd); cd "$here/.."
sh scripts/blender.sh doors.py > renders/build.log 2>&1 || { tail -30 renders/build.log; exit 1; }
grep -E "BUILT|Error" renders/build.log
J=""
for n in 32 28; do
  i=room_door_$n
  for f in k f; do for l in window dim; do for v in full knob; do J="$J ${i}:${f}:${l}:${v}"; done; done; done
  J="$J slab${n}:k:window:full slab${n}:k:window:knob"
done
J="$J room_door_32:k:window:foot room_door_32:k:window:open room_door_32_lod1:k:window:full room_door_32_lod2:k:window:full"
sh scripts/blender.sh look.py final $J > renders/look.log 2>&1 || { tail -30 renders/look.log; exit 1; }
p=renders/final
args=""
for n in 32 28; do
  i=room_door_$n
  args="$args refs/ref03.jpg ${p}_slab${n}_k_window_full.png ${p}_${i}_k_window_full.png ${p}_${i}_k_dim_full.png ${p}_${i}_f_window_full.png ${p}_${i}_f_dim_full.png"
  args="$args refs/ref04.jpg ${p}_slab${n}_k_window_knob.png ${p}_${i}_k_window_knob.png ${p}_${i}_k_dim_knob.png ${p}_${i}_f_window_knob.png ${p}_${i}_f_dim_knob.png"
done
sh scripts/blender.sh sheet.py out/sheets/doors.jpg 540 860 6 $args >/dev/null
sh scripts/blender.sh sheet.py renders/final_extra.jpg 640 1060 4 ${p}_room_door_32_k_window_foot.png ${p}_room_door_32_k_window_open.png ${p}_room_door_32_lod1_k_window_full.png ${p}_room_door_32_lod2_k_window_full.png >/dev/null
