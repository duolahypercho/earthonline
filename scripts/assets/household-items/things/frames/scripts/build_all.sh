# sh build_all.sh : all six, one Blender after another, then the clearance run
here=$(cd "$(dirname "$0")" && pwd); cd "$here/.."
: > renders/build.log
for i in door_frame_081_a door_frame_081_b door_frame_071 door_frame_092 door_frame_100 door_frame_180; do
  sh scripts/blender.sh frames.py $i > renders/build_one.log 2>&1 || { tail -30 renders/build_one.log; exit 1; }
  grep -E "BUILT|Error" renders/build_one.log | tee -a renders/build.log
done
rm renders/build_one.log
sh scripts/blender.sh clear.py 2>&1 | grep -E "CLEAR|Error|Traceback" | tee -a renders/build.log
python3 -I scripts/post.py
python3 -I scripts/verify.py > renders/verify.log 2>&1
tail -3 renders/verify.log
