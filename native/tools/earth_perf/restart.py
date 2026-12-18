"""Coordinated restarts. The watcher owns the build lock and A/B hold throughout.

The supervisor owns the process and its scene. A new PID alone doesn't mean
the saved scene was restored. Only a receipt for this exact request does.
"""
import json
import os
import subprocess
import time

from . import game, hot


class Deferred(ValueError):
    """The scene isn't resumable yet. Retry automatically when it is."""


def blocked(status):
    if status.get("restart_blocked"):
        return status["restart_blocked"]
    player = status.get("player") or {}
    if status.get("frozen") or status.get("recording"):
        return "Waiting for recording, pause or photo mode to end"
    if player.get("mode") != "OnFoot" or player.get("activated"):
        return "Waiting for a resumable on-foot scene"
    return None


def request(home, pid, reason):
    from .sync import save
    launch = game.launch_id(home) or {}
    if not launch.get("sync_restart") or launch.get("pid") != pid:
        raise ValueError(f"{reason}. The running host needs the managed restart supervisor.")
    token = os.urandom(16).hex()
    path = home / "sync/restart.request"
    result = home / "sync/restart.result"
    result.unlink(missing_ok=True)
    save(path, dict(token=token, launch=launch["launch"], reason=reason))
    deadline = time.monotonic() + 30
    while True:
        if result.is_file():
            reply = json.loads(result.read_text())
            if reply["token"] != token:
                raise ValueError("Wrong restart acknowledgement")
            if reply["state"] == "restored":
                return reply["restoration"]
            if reply["state"] == "deferred":
                raise Deferred(reply["error"])
            if reply["state"] == "recovered":
                raise game.RestoredPreviousBuild(reply["error"])
            raise ValueError(reply["error"])
        if time.monotonic() >= deadline:
            # Withdraw only if the supervisor hasn't claimed the request. Once
            # claimed, it owns rollback until it reports a restored frame.
            try:
                path.unlink()
            except FileNotFoundError:
                os.kill(launch["supervisor_pid"], 0)
            else:
                raise ValueError("Restart supervisor did not claim the request")
        time.sleep(0.2)


def serve(host):
    """One transaction at a time. Stop only after taking a fresh snapshot."""
    from . import sync
    home = host.home
    state = home / "sync"
    path = state / "restart.request"
    claimed = state / "restart.active"
    try:
        os.replace(path, claimed)
    except FileNotFoundError:
        return
    req = json.loads(claimed.read_text())
    result = dict(token=req["token"], state="failed")
    errors = (ValueError, OSError, subprocess.SubprocessError, KeyError)
    try:
        if (req["launch"] != host.launch or not (home / "ab/hold").is_file()
                or not (state / "transaction.json").is_file()
                or host.binary != state / "engine/native/target/release/eo-app"):
            raise ValueError("Stale restart or missing integration transaction")
        snap = host.save(automatic=True)
        try:
            restored = host.swap(req["reason"], snap)
            result.update(state="restored", restoration=restored)
        except errors as exc:
            # The new process may have booted and failed while restoring the scene.
            # Never take a second snapshot of that partial state.
            if host.proc.poll() is None:
                host.stop()
            tree = state / "engine"
            sync.recover(home, tree)
            built = hot.build(tree / "native")
            if built.returncode:
                raise ValueError("Previous build could not be restored: " + built.stderr[-1600:]) from exc
            host.start(resume=True)
            host.restore(snap)
            result.update(state="recovered", error=f"Restored previous game after restart failed: {exc}")
    except Deferred as exc:
        result.update(state="deferred", error=str(exc))
    except errors as exc:
        result.update(error=str(exc))
    finally:
        sync.save(state / "restart.result", result)
        claimed.unlink(missing_ok=True)
