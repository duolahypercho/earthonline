"""Read live edits from this repository's registered Git worktrees.

The active set survives engine restarts. Probe dormant worktrees in rotation
so keeping old branches around doesn't add their entire diff to the game.
"""
from __future__ import annotations

import io
import json
import os
import stat
import subprocess
import time
from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class Snapshot:
    branch: str
    since: str
    files: dict[str, tuple[bytes | None, bytes | None]] = field(default_factory=dict)
    skipped: list[str] = field(default_factory=list)
    error: str = ""
    head: str = ""
    dirty: list[str] = field(default_factory=list)


SCOPE = ("native/eo-*", "native/Cargo.*", "native/assets", "native/vendor",
         "public/assets", "public/data", "scripts/world-data/sources")
RECENT = 15 * 60
DORMANT_INTERVAL = 20


def git(root, *args, data=None):
    proc = subprocess.run(["git", "--no-optional-locks", "-c", "core.fsmonitor=false",
                           "-C", str(root), *args], input=data, capture_output=True, timeout=30)
    if proc.returncode:
        raise ValueError(proc.stderr.decode(errors="replace").strip() or "Git scan failed")
    return proc.stdout


def worktrees(repo):
    for row in git(repo, "worktree", "list", "--porcelain", "-z").split(b"\0\0"):
        fields = dict(item.partition(" ")[::2] for item in os.fsdecode(row).split("\0"))
        if "worktree" in fields and "HEAD" in fields and "prunable" not in fields:
            yield fields["worktree"], (fields.get("branch", "detached").removeprefix("refs/heads/"), fields["HEAD"])


def eligible(root):
    return (root.name != "engine-live" and "bench-bot" not in root.parts
            and not root.name.startswith(".earth-release-"))


def supported(name):
    # A session cannot replace the code timing itself or change the job protocol.
    if name in ("native/eo-app/src/bench.rs", "native/eo-app/src/bench/lab.rs"):
        return False
    parts = name.split("/")
    if any(part in ("", ".", "..", ".git") for part in parts):
        return False
    return ((len(parts) >= 4 and parts[0] == "native" and parts[1].startswith("eo-")
             and parts[2] == "src" and name.endswith((".rs", ".wgsl")))
            or (name.startswith("public/assets/vehicles/") and name.endswith(".glb")))


def originals(repo, since, names):
    """Fetch all original blobs in one read, including absent paths and binary models."""
    names = list(names)
    if not names:
        return {}
    query = b"".join(os.fsencode(f"{since}:{name}") + b"\0" for name in names)
    stream = io.BytesIO(git(repo, "cat-file", "--batch", "-z", data=query))
    out = {}
    for name in names:
        header = stream.readline()
        if header.endswith(b" missing\n"):
            out[name] = None
        else:
            _, kind, size = header.split()
            if kind != b"blob":
                raise ValueError(f"Expected a file at {name}")
            out[name] = stream.read(int(size))
            if stream.read(1) != b"\n":
                raise ValueError("Incomplete git cat-file output")
    return out


def fingerprint(path):
    if path.resolve() != path:
        raise ValueError(f"Refusing symlink in {path}")
    try:
        info = path.lstat()
    except FileNotFoundError:
        return None
    if not stat.S_ISREG(info.st_mode):
        raise ValueError(f"Expected a regular file at {path}")
    return info.st_mtime_ns, info.st_ctime_ns, info.st_size, info.st_ino


class Discovery:
    def __init__(self, repo: Path, engine: Path, baseline: str, state: Path):
        self.repo = repo.resolve()
        self.engine = engine.resolve()
        self.state = state.resolve()
        self.baseline = baseline
        self.common = self._common(self.repo)
        state.mkdir(parents=True, exist_ok=True)
        self.config = state / "worktrees.json"
        self.members = state / "discovered.json"
        self.active = set(json.loads(self.members.read_text())) if self.members.exists() else set()
        self.heads = None
        self.probe = {}
        self.recent_heads = {}
        self.commits = {}
        self.cache = {}
        self.started = time.time()

    @staticmethod
    def _common(root):
        return Path(os.fsdecode(git(root, "rev-parse", "--path-format=absolute", "--git-common-dir").rstrip())).resolve()

    def _settings(self):
        self.selection = self.config.read_bytes() if self.config.exists() else None
        config = json.loads(self.selection) if self.selection is not None else {}
        if not isinstance(config, dict) or set(config) - {"include", "exclude", "review"}:
            raise ValueError("worktrees.json takes include, exclude and review lists of absolute paths")
        for key in ("include", "exclude", "review"):
            if key == "review" and key not in config:
                yield None
                continue
            paths = config.get(key, [])
            if not isinstance(paths, list) or any(not isinstance(p, str) or not Path(p).is_absolute() for p in paths):
                raise ValueError(f"worktrees.json {key} must list absolute paths")
            yield set(paths)

    def scan(self) -> dict[str, Snapshot]:
        include, exclude, review = self._settings()
        roots = {name: info for name, info in worktrees(self.repo)
                 if name not in exclude and Path(name) != self.engine and self.state not in Path(name).parents
                 and (review is None or name in review)
                 and eligible(Path(name))}
        active = self.active.intersection(roots) if review is None else set(roots)
        results = {}
        now = time.monotonic()
        for index, (name, info) in enumerate(roots.items()):
            root = Path(name)
            branch, head = info
            if branch == "main" or name in include or (self.heads is not None and self.heads.get(name) != info):
                active.add(name)
            if name not in active:
                # Spread the first sweep, then inspect each dormant checkout once per interval.
                delay = DORMANT_INTERVAL * index // len(roots) if len(roots) > 5 else 0
                due = self.probe.setdefault(name, now + delay)
                if due > now:
                    continue
                self.probe[name] = now + DORMANT_INTERVAL
            try:
                if (root.resolve() != root or (root / ".git").is_symlink() or not (root / ".git").exists()
                        or self._common(root) != self.common):
                    raise ValueError("Untrusted worktree path or foreign Git repository")
                dirty = self._dirty(root)
                if name not in active:
                    if not self._recent(root, head, dirty):
                        continue
                    active.add(name)
                results[name] = self._snapshot(root, branch, head, dirty)
            except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as exc:
                results[name] = Snapshot(branch, head, error=str(exc))
        self.heads = roots
        for mapping in (self.cache, self.commits, self.probe):
            for path in mapping.keys() - roots.keys():
                del mapping[path]
        if review is None and active != self.active:
            tmp = self.members.with_suffix(".tmp")
            tmp.write_text(json.dumps(sorted(active)))
            os.replace(tmp, self.members)
            self.active = active
        return results

    def _dirty(self, root):
        rows = git(root, "status", "-z", "--porcelain=v1", "--no-renames",
                   "--untracked-files=all", "--", *SCOPE)
        dirty = set()
        for row in os.fsdecode(rows).split("\0"):
            if row and "/tests/" not in row and "/examples/" not in row:
                if "U" in row[:2] or row[:2] in ("DD", "AA"):
                    raise ValueError(f"Unresolved Git conflict at {row[3:]}")
                dirty.add(row[3:])
        return dirty

    def _recent(self, root, head, dirty):
        cutoff = self.started - RECENT
        for name in dirty:
            path = root / name
            info = fingerprint(path)
            if (info[0] / 1e9 if info else self._deletion_time(path)) >= cutoff:
                return True
        if head not in self.recent_heads:
            stamp = git(self.repo, "log", "-1", "--format=%ct", f"{self.baseline}..{head}")
            self.recent_heads[head] = int(stamp.strip() or 0) >= cutoff
        return self.recent_heads[head]

    @staticmethod
    def _deletion_time(path):
        for folder in path.parents:
            if folder.exists():
                return folder.stat().st_mtime
        return 0

    def _snapshot(self, root, branch, head, dirty):
        key = str(root)
        if key not in self.commits or self.commits[key][:2] != (branch, head):
            since = git(self.repo, "merge-base", head, self.baseline).decode().strip()
            committed = set()
            if since != head:
                diff = git(self.repo, "diff", "--name-only", "-z", "--no-renames", "--no-ext-diff",
                           since, head, "--", *SCOPE)
                committed = {n for n in os.fsdecode(diff).split("\0") if n and "/tests/" not in n and "/examples/" not in n}
            self.commits[key] = branch, head, since, committed
        _, _, since, committed = self.commits[key]
        paths = sorted(dirty | committed)
        stamps = {n: fingerprint(root / n) for n in paths if supported(n)}
        skipped = [n for n in paths if not supported(n)]
        signature = (branch, head, stamps, skipped, sorted(dirty))
        if key in self.cache and self.cache[key][0] == signature:
            return self.cache[key][1]
        base = originals(self.repo, since, stamps)
        snap = Snapshot(branch, since, skipped=skipped, head=head, dirty=sorted(dirty))
        pinned = originals(self.repo, self.baseline, stamps) if since != self.baseline else base
        for name, stamp in stamps.items():
            path = root / name
            current = path.read_bytes() if stamp else None
            if fingerprint(path) != stamp:
                raise ValueError(f"{name} changed while reading")
            if base[name] != current and pinned[name] != current:
                snap.files[name] = base[name], current
        self.cache[key] = signature, snap
        return snap
