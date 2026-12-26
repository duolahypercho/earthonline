#!/bin/zsh
#   tools/one_engine.sh [--hidden] [--no-sync] [--resume] [extra eo-app switches]
#   tools/one_engine.sh --hidden --recover-source <accepted-worktree-file>
#   tools/one_engine.sh status | stop | log
# The default builds and watches one private integration worktree. --no-sync
# runs this checkout's existing tools/engine_build.sh build without a watcher.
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
exec /usr/bin/python3 -I "${0:A:h}/earth_perf/bootstrap.py" "$@"
