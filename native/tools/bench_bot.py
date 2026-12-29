#!/usr/bin/env python3
"""Compatibility entry point. Use tools/one_engine.sh bench from native/."""

import os
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from earth_perf.release import *  # noqa: E402,F403 - existing scripts import the public API here

if __name__ == "__main__":
    os.umask(0o077)
    if sys.argv[1:2] == ["proof"]:
        from earth_perf.proof import run
        sys.exit(run(sys.argv[2:]))
    sys.exit(main())
