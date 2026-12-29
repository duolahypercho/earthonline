# sh final.sh <tag> : far and close renders of the built set, out/sheets/frames.jpg beside the reference photographs
set -e
here=$(cd "$(dirname "$0")" && pwd); cd "$here/.."
t=$1; a=door_frame_081_a; b=door_frame_081_b
J=""
for i in $a $b door_frame_071 door_frame_092 door_frame_100 door_frame_180; do J="$J $i:F:window:far"; done
J="$J $a:F:window:latch $b:F:window:latch door_frame_071:F:dim:latch $a:F:window:foot door_frame_100:F:window:foot door_frame_180:F:window:foot"
J="$J $a:F:window:head door_frame_092:F:window:head $a:F:window:strike $b:B:window:latch $b:F:window:open door_frame_100:F:window:latch"
sh scripts/blender.sh look.py $t $J > renders/look.log 2>&1 || { tail -30 renders/look.log; exit 1; }
p=renders/$t
c=../../refs/casing
sh scripts/blender.sh sheet.py out/sheets/frames.jpg 640 900 6 \
  ${p}_${a}_F_window_far.png ${p}_${b}_F_window_far.png ${p}_door_frame_071_F_window_far.png ${p}_door_frame_092_F_window_far.png ${p}_door_frame_100_F_window_far.png ${p}_door_frame_180_F_window_far.png \
  $c/habs-mills-hall-knob-trim.jpg ${p}_${a}_F_window_latch.png ${p}_${b}_F_window_latch.png ${p}_door_frame_071_F_dim_latch.png ${p}_door_frame_100_F_window_latch.png ${p}_${b}_B_window_latch.png \
  $c/elm-bluff-casing-plinth.jpg@0.55,0.55,1,1 ${p}_${a}_F_window_foot.png ${p}_door_frame_100_F_window_foot.png ${p}_door_frame_180_F_window_foot.png ${p}_${a}_F_window_strike.png ${p}_${b}_F_window_open.png \
  $c/elm-bluff-doorway-head.jpg@0.05,0.03,0.9,0.4 ${p}_${a}_F_window_head.png ${p}_door_frame_092_F_window_head.png >/dev/null
ls -l out/sheets/frames.jpg
