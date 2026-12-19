"""The adapter can read the last revision even during a game restart."""
import json
import os

from . import revision_preview, worker


def status(home):
    return worker.status(home, _live_status(home))


def _live_status(home):
    preview = revision_preview.status(home)
    if preview is not None:
        return preview
    try:
        report = json.loads((home / "sync/status.json").read_text())
    except FileNotFoundError:
        return dict(state="offline", start="Run tools/one_engine.sh from native/")
    try:
        os.kill(report["watcher"], 0)
    except ProcessLookupError:
        report["state"] = "offline"
    try:
        current = json.loads((home / "hot/resident/current.json").read_text())
        if current.get("pid") == report.get("game_pid") and report["state"] != "offline":
            report["resident"] = current
    except (OSError, ValueError):
        pass
    return report


def retry(home):
    """Request another pass without changing the session inputs."""
    report = _live_status(home)
    if report["state"] == "revision preview":
        raise ValueError("Stop the frozen revision preview before retrying worktree integration")
    if report["state"] == "offline":
        raise ValueError("Start tools/one_engine.sh first")
    (home / "sync/retry").touch()
    return dict(state="requested", revision=report["revision"])
