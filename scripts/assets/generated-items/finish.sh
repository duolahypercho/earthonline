#!/bin/zsh
# finish.sh ITEM TEXTURE_SIZE, run from the items work folder (or set ITEMS_ROOT): wait for the model,
# export it once, download it. Few checks: each one is a paid-tool call.
set -u
D=${0:a:h}; I=$1; sleep 360
for n in 1 2 3 4 5 6; do python3 $D/studio_job.py wait $I; r=$?; [ $r = 0 ] && break; [ $r = 1 ] && exit 1; sleep 240; done
[ $r = 0 ] || { echo "still not finished"; exit 3; }
python3 $D/studio_job.py export $I $2 || exit 1
for n in 1 2 3 4; do sleep 60; python3 $D/studio_job.py fetch $I && exit 0; done
exit 3
