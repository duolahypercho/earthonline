#!/usr/bin/env python3
"""Inspect the shared game, or request a new round against its pinned checkout."""
import argparse
import json
import os
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from earth_perf import monitor, sessions, sync_client  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--home", type=Path, default=Path(os.environ.get(
        "EO_PERF_HOME", Path.home() / ".cache/earth-online/performance")))
    parser.add_argument("--repo", type=Path, default=Path(__file__).resolve().parents[2])
    parser.add_argument("action", choices=["watch", "status", "retry", "session"])
    parser.add_argument("operation", nargs="?", choices=["review", "develop", "join", "withdraw", "promote"])
    parser.add_argument("paths", nargs="*")
    parser.add_argument("--expect", help="token printed by tools/one_engine.sh session")
    args = parser.parse_args()
    home = args.home.expanduser().absolute()
    if args.action == "session":
        root = args.repo.resolve()
        if args.operation == "promote":
            from earth_perf import promotion
            if len(args.paths) != 1:
                parser.error("promote needs one verified commit SHA and --expect TOKEN")
            result = promotion.request(home, root, args.paths[0], args.expect)
        elif args.operation:
            result = sessions.change(home, root, args.operation, args.paths, args.expect)
        else:
            result = sessions.status(home, root)
        print(json.dumps(result, indent=2))
    elif args.action == "watch":
        monitor.watch(home, args.repo.resolve(), ["kit_street"], 2)
    else:
        call = sync_client.retry if args.action == "retry" else sync_client.status
        print(json.dumps(call(home), indent=2))


if __name__ == "__main__":
    os.umask(0o077)
    try:
        main()
    except (ValueError, OSError) as exc:
        sys.exit(f"earth_sync: {exc}")
