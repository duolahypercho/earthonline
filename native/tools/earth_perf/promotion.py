"""Advance the shared host at a resumable frame, retaining the previous checkout."""
import json
import os
import re
import subprocess
import time

from . import ab, restart, revision_preview as checkout, sessions, sync


def guard(home, repo, candidate, expected):
    state = home / "sync"
    if state.is_symlink() or any((state / name).exists() for name in (
            "promotion.json", "transaction.json", "revision-preview.json", "restart.request")):
        raise ValueError("Finish or recover the current engine transaction first")
    version = sessions.version(state)
    if not version["pin"] or expected != version["token"]:
        raise ValueError("Stale session report. Run tools/one_engine.sh session again.")
    previous = checkout.full_commit(repo, version["pin"])
    checkout.verify_checkout(repo, state / "engine", previous)
    candidate = checkout.full_commit(repo, candidate)
    if checkout.git(repo, "rev-parse", "--verify", "refs/remotes/origin/main") != candidate:
        raise ValueError("The verified commit must match the fetched origin/main")
    if candidate == previous:
        raise ValueError("This revision is already pinned")
    checkout.git(repo, "merge-base", "--is-ancestor", previous, candidate)
    return previous


def folder(state, token):
    if not re.fullmatch(r"[a-f0-9]{32}", token):
        raise ValueError("Invalid promotion identifier")
    path = state / ("promotion-" + token)
    if state.is_symlink() or path.is_symlink():
        raise ValueError("Refusing a redirected promotion directory")
    return path


def prepare(home, repo, candidate, expected):
    """Build apart from the live game. The watcher may accept saves during this build."""
    state = home / "sync"
    previous = guard(home, repo, candidate, expected)
    token = os.urandom(16).hex()
    backup = folder(state, token)
    backup.mkdir(mode=0o700)
    new = backup / "candidate"
    checkout.git(repo, "worktree", "add", "--detach", "--quiet", str(new), candidate)
    checkout.verify_checkout(repo, new, candidate)
    checkout.seed_build_cache(state / "engine", new)
    if (repo / "external").is_dir():
        checkout.git(new, "check-ignore", "--quiet", "external")
        (new / "external").symlink_to(repo / "external", target_is_directory=True)
    env = {k: v for k, v in os.environ.items() if not k.startswith(("EO_", "GIT_"))
           and k not in ("CARGO_TARGET_DIR", "CARGO_BUILD_TARGET_DIR")}
    subprocess.run([new / "native/tools/engine_build.sh", "--locked"], cwd=new / "native",
                   env=dict(env, EO_RESIDENT_HOST="1"), check=True)
    return dict(token=token, previous=previous, candidate=candidate, expected=expected)


def request(home, repo, candidate, expected):
    """The launcher has one host. Its supervisor handles the scene, swap and rollback."""
    status, source = ab.engine(home)
    if source.resolve() != home / "sync/engine/native":
        raise ValueError("A promotion needs the managed game")
    plan = prepare(home, repo, candidate, expected)
    with ab.Lock(home):
        hold = home / "ab/hold"
        hold.touch(exist_ok=False)
        try:
            ab.idle(home)
            guard(home, repo, candidate, expected)
            return restart.request(home, status["pid"], "Verified main " + candidate, promotion=plan)
        finally:
            hold.unlink(missing_ok=True)


def activate(home, repo, plan):
    """Called by the supervisor after the old game exits. Journal before the first move."""
    state = home / "sync"
    tree = state / "engine"
    backup = folder(state, plan["token"])
    new = backup / "candidate"
    previous = guard(home, repo, plan["candidate"], plan["expected"])
    if previous != plan["previous"]:
        raise ValueError("Stale promotion plan")
    checkout.verify_checkout(repo, new, plan["candidate"])
    if checkout.git(new, "status", "--porcelain") or not (new / "native/target/release/eo-app").is_file():
        raise ValueError("The staged build is missing or has changed")
    hot = home / "hot"
    if hot.is_symlink() or (hot.exists() and not hot.is_dir()):
        raise ValueError("Unexpected live patch directory")
    files = {}
    for name in ("sync/baseline", "sync/accepted.json", "sync/verified.json", *checkout.STATE_FILES):
        path = home / name
        if path.is_symlink():
            raise ValueError(f"Redirected promotion state {path}")
        files[name] = path.read_bytes().hex() if path.is_file() else None
    record = dict(**plan, had_hot=hot.is_dir(), files=files)
    sync.save(backup / "before.json", record)
    sync.save(state / "promotion.json", record)
    if hot.is_dir():
        hot.rename(backup / "hot")
    checkout.git(repo, "worktree", "move", str(tree), str(backup / "previous"))
    checkout.git(repo, "worktree", "move", str(new), str(tree))
    checkout.verify_checkout(repo, tree, plan["candidate"])


def recover(home, repo):
    """Idempotent across interruption after either move or a partial metadata write."""
    state = home / "sync"
    journal = state / "promotion.json"
    if journal.is_symlink():
        raise ValueError("Refusing a redirected promotion journal")
    if not journal.is_file():
        return False
    record = json.loads(journal.read_text())
    backup = folder(state, record["token"])
    tree, saved = state / "engine", backup / "previous"
    if saved.exists():
        checkout.verify_checkout(repo, saved, record["previous"])
        if tree.exists():
            checkout.verify_checkout(repo, tree, record["candidate"])
            checkout.git(repo, "worktree", "move", str(tree), str(backup / "candidate"))
        checkout.git(repo, "worktree", "move", str(saved), str(tree))
    checkout.verify_checkout(repo, tree, record["previous"])
    hot = home / "hot"
    if hot.is_symlink() or (backup / "hot").is_symlink():
        raise ValueError("Unexpected live patch directory")
    if (backup / "hot").exists() or not record["had_hot"]:
        if hot.exists():
            hot.rename(backup / "failed-hot")
        if record["had_hot"]:
            (backup / "hot").rename(hot)
    for name in ("sync/baseline", "sync/accepted.json", "sync/verified.json", *checkout.STATE_FILES):
        value = record["files"][name]
        if value is None:
            (home / name).unlink(missing_ok=True)
        else:
            checkout.atomic_write(home / name, bytes.fromhex(value))
    journal.unlink()
    return True


def confirm(home, repo, plan, frame):
    """Publish only after restore has observed the requested scene and its first frame."""
    state = home / "sync"
    journal = state / "promotion.json"
    if json.loads(journal.read_text())["token"] != plan["token"] or not frame.get("launch"):
        raise ValueError("Wrong promotion receipt")
    candidate = plan["candidate"]
    checkout.verify_checkout(repo, state / "engine", candidate)
    if checkout.git(repo, "rev-parse", "refs/remotes/origin/main") != candidate:
        raise ValueError("The target moved while restoring the scene")
    ab.stale(home, set(), code=True, generation=True)
    (state / "accepted.json").unlink(missing_ok=True)
    sync.save(state / "verified.json", dict(commit=candidate, previous=plan["previous"],
              restored=frame, time=time.time(), backup=str(folder(state, plan["token"]))))
    checkout.atomic_write(state / "baseline", (candidate + "\n").encode())
    journal.unlink()
    return dict(frame, commit=candidate, previous=plan["previous"])
