#!/bin/zsh
#   tools/one_engine.sh [--hidden] [--no-sync] [--resume] [extra eo-app switches]
#   tools/one_engine.sh status | health | profile BRANCH | stop | log
#   tools/one_engine.sh session [review [PATH ...] | join PATH | withdraw PATH | develop | promote SHA] [--expect TOKEN]
# The default builds and watches one private integration worktree. --no-sync
# runs this checkout's existing tools/engine_build.sh build without a watcher.
#   tools/one_engine.sh bench [status | plan | pause | resume | install | update | uninstall | tick]
#   tools/one_engine.sh bench proof --report <new-folder> -- --bench --check-max
#   tools/one_engine.sh work find QUERY | claim | list | renew | release | compose | template
#   tools/one_engine.sh tasks init | list | show | add | claim | progress | submit | accept | serve
case "$1" in
  tasks)
    shift
    exec /usr/bin/python3 -I "${0:A:h}/engine_tasks.py" "$@" ;;
  work)
    shift
    exec /usr/bin/python3 -I "${0:A:h}/engine_work.py" "$@" ;;
  session)
    shift
    exec /usr/bin/python3 -I "${0:A:h}/earth_sync.py" session "$@" ;;
  bench)
    shift
    (( $# )) || set -- status
    exec /usr/bin/python3 -I "${0:A:h}/bench_bot.py" "$@" ;;
  profile)
    (( $# == 2 )) || { print -u2 "Usage: tools/one_engine.sh profile BRANCH"; exit 2; }
    exec /usr/bin/python3 -I "${0:A:h}/earth_perf_mcp.py" "--profile=$2" \
      --home "${EO_PERF_HOME:-$HOME/.cache/earth-online/performance}" ;;
  status|health)
    exec /usr/bin/python3 -I "${0:A:h}/earth_perf_mcp.py" "--$1" \
      --home "${EO_PERF_HOME:-$HOME/.cache/earth-online/performance}" ;;
esac
exec /usr/bin/python3 -I "${0:A:h}/earth_perf/bootstrap.py" "$@"
