"""Temporarily present an owner-selected full commit at the managed game path.

The normal watcher continues to admit its existing source-only overlays. A
preview has no watcher and never changes that watcher's baseline or accepted
files. The launcher owns both the engine lease and the game lifecycle.
"""

from contextlib import contextmanager
import ctypes
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys


STATE_FILES = ("engine-settings.json", "restart-snapshot.json")


def git(root, *args):
    return subprocess.check_output(["git", "-C", root, *args], text=True).strip()


def locations(home):
    state = home / "sync"
    return state / "engine", state / "engine-before-preview", state / "revision-preview.json"


def status(home):
    tree, _, journal = locations(home)
    if journal.is_symlink():
        raise ValueError("Refusing redirected managed revision preview")
    if not journal.is_file():
        return None
    record = json.loads(journal.read_text())
    return dict(state="revision preview", engine=str(tree), revision=record["candidate"],
                baseline=record["previous"], sessions={}, integration_paused=True)


def full_commit(repo, revision):
    if not re.fullmatch(r"[0-9a-f]{40}", revision):
        raise ValueError("A revision preview requires a full commit SHA")
    if git(repo, "rev-parse", "--verify", f"{revision}^{{commit}}") != revision:
        raise ValueError("A revision preview requires an exact commit")
    return revision


def verify_checkout(repo, tree, revision):
    if (tree.is_symlink() or (tree / ".git").is_symlink()
            or not (tree / ".git").is_file()
            or Path(git(tree, "rev-parse", "--show-toplevel")).resolve() != tree
            or git(tree, "rev-parse", "--abbrev-ref", "HEAD") != "HEAD"
            or git(tree, "rev-parse", "HEAD") != revision
            or git(tree, "rev-parse", "--path-format=absolute", "--git-common-dir")
            != git(repo, "rev-parse", "--path-format=absolute", "--git-common-dir")):
        raise ValueError(f"Unexpected managed worktree at {tree}")


def atomic_write(path, data):
    tmp = path.with_name(path.name + ".tmp")
    if tmp.is_symlink() or path.is_symlink():
        raise ValueError(f"Refusing redirected preview state {path}")
    with tmp.open("wb") as stream:
        stream.write(data)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(tmp, path)


def seed_build_cache(saved, tree):
    """Reuse the old Cargo cache with APFS copy-on-write, never a full copy."""
    if sys.platform != "darwin":
        return
    source = saved / "native/target"
    target = tree / "native/target"
    if not source.is_dir() or source.is_symlink() or os.path.lexists(target):
        return
    clone = ctypes.CDLL(None, use_errno=True).clonefile
    clone.argtypes = (ctypes.c_char_p, ctypes.c_char_p, ctypes.c_int)
    clone.restype = ctypes.c_int
    target.mkdir()
    for name in ("release", "hot-tool"):
        old = source / name
        new = target / name
        if old.is_dir() and not old.is_symlink():
            if clone(os.fsencode(old), os.fsencode(new), 0) != 0:
                # An unsupported or interrupted clone must not seed a build.
                if new.exists():
                    shutil.rmtree(new)


def restore(home, repo):
    """Recover a preview that exited, including after a killed supervisor."""
    tree, saved, journal = locations(home)
    if journal.is_symlink() or saved.is_symlink() or tree.is_symlink():
        raise ValueError("Refusing redirected managed revision preview")
    saved_hot = tree.parent / "hot-before-preview"
    if not journal.is_file():
        if saved.exists() or saved_hot.exists() or saved_hot.is_symlink():
            raise ValueError("A saved managed checkout requires its preview journal")
        return
    record = json.loads(journal.read_text())
    hot = home / "hot"
    if hot.is_symlink() or saved_hot.is_symlink():
        raise ValueError("Refusing redirected resident preview state")
    old = full_commit(repo, record["previous"])
    candidate = full_commit(repo, record["candidate"])
    if saved.exists():
        verify_checkout(repo, saved, old)
        if tree.exists():
            verify_checkout(repo, tree, candidate)
            # Only this disposable worktree was created for the preview.
            git(repo, "worktree", "remove", "--force", str(tree))
        git(repo, "worktree", "move", str(saved), str(tree))
    else:
        # A crash can occur after journalling but before moving the old tree,
        # or after moving it back while restoring the saved editor state.
        verify_checkout(repo, tree, old)
    if saved_hot.exists():
        if hot.exists():
            shutil.rmtree(hot)
        saved_hot.rename(hot)
    elif not record["had_hot"] and hot.exists():
        shutil.rmtree(hot)
    for name in STATE_FILES:
        value = record["state"][name]
        path = home / name
        if path.is_symlink():
            raise ValueError(f"Refusing redirected preview state {path}")
        if value is None:
            path.unlink(missing_ok=True)
        else:
            atomic_write(path, bytes.fromhex(value))
    journal.unlink()


@contextmanager
def admit(home, repo, revision):
    """Hold a full, detached commit at sync/engine for one supervised launch."""
    revision = full_commit(repo, revision)
    tree, saved, journal = locations(home)
    state = tree.parent
    if state.is_symlink() or not (state / "pause").is_file():
        raise ValueError("Pause automatic worktree integration before a revision preview")
    if any((state / name).exists() for name in ("transaction.json", "restart.active", "restart.request")):
        raise ValueError("Finish or recover the pending shared engine transaction first")
    if any((home / name).exists() for name in ("release.active", "release.ready", "release.recovery")):
        raise ValueError("A release window is pending or active")
    restore(home, repo)
    pin = state / "baseline"
    if pin.is_symlink() or not pin.is_file():
        raise ValueError("A revision preview requires an existing managed pin")
    previous = full_commit(repo, pin.read_text().strip())
    verify_checkout(repo, tree, previous)
    snapshots = {}
    for name in STATE_FILES:
        path = home / name
        if path.is_symlink() or (path.exists() and not path.is_file()):
            raise ValueError(f"Refusing redirected preview state {path}")
        snapshots[name] = path.read_bytes().hex() if path.is_file() else None
    hot = home / "hot"
    saved_hot = state / "hot-before-preview"
    if hot.is_symlink() or saved_hot.exists() or saved_hot.is_symlink():
        raise ValueError("Unexpected resident state for revision preview")
    had_hot = hot.is_dir()
    if hot.exists() and not had_hot:
        raise ValueError("Expected a resident state directory")
    atomic_write(journal, json.dumps({"previous": previous, "candidate": revision,
                                      "state": snapshots, "had_hot": had_hot}).encode())
    try:
        if had_hot:
            hot.rename(saved_hot)
        git(repo, "worktree", "move", str(tree), str(saved))
        git(repo, "worktree", "add", "--detach", "--quiet", str(tree), revision)
        verify_checkout(repo, tree, revision)
        seed_build_cache(saved, tree)
        if (repo / "external").is_dir():
            git(tree, "check-ignore", "--quiet", "external")
            (tree / "external").symlink_to(repo / "external", target_is_directory=True)
        yield tree
    finally:
        restore(home, repo)
