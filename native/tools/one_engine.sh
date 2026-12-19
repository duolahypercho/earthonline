#!/bin/zsh
# Use the shared checkout's router while this branch predates it.
if [[ -f "${0:A:h:h:h}/.git" ]]; then
  common=$(git -C "${0:A:h}" rev-parse --path-format=absolute --git-common-dir) || exit 1
  shared="${common:h}/native/tools"
  if [[ -f "$shared/engine_session.py" && "$shared" != "${0:A:h}" ]]; then
    exec "$shared/one_engine.sh" "$@"
  fi
fi
# Start the one shared engine: a live game every session watches, edits, records and runs A/B
# jobs in (tools/earth_ab.py, the earth-performance MCP). Build first, from native/:
#   tools/engine_build.sh
# It runs in its own session, so closing the shell or the Claude session that started it does
# not end it. A supervisor restarts it on a new build (earth_restart) and puts the player and
# the edits back. Log: $EO_PERF_HOME/engine.log (the launch before: engine.log.1).
#   tools/one_engine.sh [--hidden] [extra eo-app switches]     (default: with its window, which
#                                                             comes up without taking the focus)
#   tools/one_engine.sh stop | log
#   EO_ENGINE_QUALITY=high|hyper|...  default high, with default settings, not the user's saved ones
#   tools/one_engine.sh status
#   tools/one_engine.sh bench [status | plan | pause | resume | install | update | uninstall | tick]
case "$1" in
  bench)
    shift
    (( $# )) || set -- status
    exec /usr/bin/python3 -I "${0:A:h}/bench_bot.py" "$@" ;;
  status)
    exec /usr/bin/python3 -I "${0:A:h}/earth_perf_mcp.py" --status \
      --home "${EO_PERF_HOME:-$HOME/.cache/earth-online/performance}" ;;
esac
SELF=${0:A}
NATIVE=${SELF:h:h}
HOME_DIR=${EO_PERF_HOME:-$HOME/.cache/earth-online/performance}
LOG=$HOME_DIR/engine.log
PIDFILE=$HOME_DIR/engine.pid
running() { [[ -r $PIDFILE ]] && kill -0 $(<$PIDFILE) 2>/dev/null && ps -o command= -p $(<$PIDFILE) | grep -q one_engine; }
case $1 in
  log) exec tail -n 40 $LOG ;;
  stop)
    running || { echo "not running"; exit 0; }
    group=$(<$PIDFILE)
    kill -TERM -- -$group
    # (the game takes a few seconds to close; a start before that is refused as a second game)
    for i in {1..120}; do pgrep -g $group > /dev/null || { echo "stopped"; exit 0; }; sleep 0.5; done
    echo "still closing after 60 s: pgrep -lg $group"; exit 1 ;;
esac
if [[ -z $EO_ONE_ENGINE_CHILD ]]; then
  running && { echo "the shared engine already runs (pid $(<$PIDFILE), log $LOG)"; exit 0; }
  mkdir -p -m 700 $HOME_DIR
  [[ -f $LOG ]] && mv -f $LOG $LOG.1
  EO_ONE_ENGINE_CHILD=1 /usr/bin/python3 -I -c 'import subprocess, sys
p = subprocess.Popen(sys.argv[2:], stdin=subprocess.DEVNULL, stdout=open(sys.argv[1], "w"), stderr=subprocess.STDOUT, start_new_session=True)
print(p.pid)' $LOG /bin/zsh $SELF "$@" > $PIDFILE
  echo "shared engine starting (pid $(<$PIDFILE)), log $LOG"
  exit 0
fi
RUN=${EO_RUN_WRAPPER:-$HOME/Code/earth/eo-critic/tools/run-eo.sh}
hidden=(); [[ $1 == --hidden ]] && { hidden=(--offscreen); shift; }; [[ $1 == --window ]] && shift
quality=${EO_ENGINE_QUALITY:-high}
for v in ${(k)parameters[(I)EO_*]}; do unset $v; done   # no stray switches from the caller's shell
[[ -f $HOME_DIR/engine-settings.json ]] || print '{}' > $HOME_DIR/engine-settings.json
cd $NATIVE || exit 1
EO_RUN_WRAPPER=$RUN EO_REPO_ROOT=${NATIVE:h} EO_LIVE_AB=1 EO_LIVE_GAME=1 EO_UI_SETTINGS=$HOME_DIR/engine-settings.json \
  /usr/bin/python3 -I tools/earth_perf_mcp.py --home $HOME_DIR $hidden --live-restart ${NATIVE:h} \
  --play --play-look --quality $quality --devlogs --no-audio "$@"
echo "shared engine ended with $? at $(date '+%F %T')"
