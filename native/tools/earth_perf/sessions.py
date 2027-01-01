"""Read the caller's base and select the worktrees a shared review may admit."""
import hashlib
import json
from pathlib import Path

from . import ab, discovery, sync, sync_client, work as coordination


def selection(state):
    path = state / "worktrees.json"
    if path.is_symlink():
        raise ValueError("Refusing a redirected worktree list")
    return json.loads(path.read_text()) if path.exists() else {}


def version(state):
    pin = (sync.read_file(state / "baseline") or b"").decode().strip() or None
    revision = sync.digest(sync.read_file(state / "accepted.json")) or pin
    config = selection(state)
    token = hashlib.sha256(json.dumps([pin, revision, config], sort_keys=True).encode()).hexdigest()
    return dict(pin=pin, revision=revision, mode="review" if "review" in config else "development",
                review=config.get("review"), token=token)


def status(home, root):
    def git(*args):
        return discovery.git(root, *args).decode(errors="replace").strip()

    state = home / "sync"
    info = version(state)
    report = sync_client.live_status(home)
    verified = sync.read_file(state / "verified.json")
    head = git("rev-parse", "HEAD")
    base = git("merge-base", head, info["pin"]) if info["pin"] else None
    rows = discovery.git(root, "status", "--porcelain=v1", "-z", "--no-renames", "--untracked-files=all")
    work = [row for row in rows.decode(errors="replace").split("\0") if row]
    sessions = report.get("sessions", {})
    live = report["state"] not in ("offline", "revision preview", "restarting")
    return dict(**info, claims=coordination.summary(home, root), verified=json.loads(verified)["commit"] if verified else None,
                worktree=str(root), head=head, base=base, changes=work,
                behind=int(git("rev-list", "--count", f"{head}..{info['pin']}")) if base else None,
                state=report["state"], reported_at=report.get("updated"),
                last_accepted=sorted(k for k, v in sessions.items() if v.get("live_files")),
                active=sorted(k for k, v in sessions.items() if live and v.get("live_files")),
                unavailable=sorted(set(info["review"] or []) - sessions.keys()) if live else [],
                blocked={k: v["error"] for k, v in sessions.items() if v.get("error")},
                caller=sessions.get(str(root)), preview=report["revision"] if report["state"] == "revision preview" else None)


def change(home, repo, action, paths, expected):
    """Compare the whole selection and accepted revision under the writer lease."""
    state = home / "sync"
    if state.is_symlink() or not (state / "baseline").is_file():
        raise ValueError("Start the managed engine before selecting contributors")
    (home / "ab").mkdir(exist_ok=True)
    with ab.Lock(home):
        if version(state)["token"] != expected:
            raise ValueError("Stale session report. Run tools/one_engine.sh session again.")
        if any((state / name).exists() for name in ("revision-preview.json", "transaction.json", "promotion.json")):
            raise ValueError("The managed checkout is in a transaction")
        config = selection(state)
        roots = {str(Path(p).resolve()) for p in paths}
        registered = {name for name, _ in discovery.worktrees(repo)
                      if state not in Path(name).parents and discovery.eligible(Path(name))}
        if action != "withdraw" and roots - registered:
            raise ValueError(f"Expected registered developer worktrees: {sorted(roots - registered)}")
        excluded = set(config.get("exclude", []))
        if action == "review":
            if roots & excluded:
                raise ValueError(f"Excluded worktrees: {sorted(roots & excluded)}")
            config["review"] = sorted(roots)
        elif action == "develop" and not roots:
            config.pop("review", None)
        elif action in ("join", "withdraw") and roots:
            key = "review" if "review" in config else "include"
            current = set(config.get(key, []))
            join = action == "join"
            config[key] = sorted(current | roots if join else current - roots)
            if key == "include" or join:
                config["exclude"] = sorted(excluded - roots if join else excluded | roots)
        else:
            raise ValueError("Name a worktree to join or withdraw, or use develop without paths")
        sync.save(state / "worktrees.json", config)
        return version(state)
