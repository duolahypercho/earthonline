# SPDX-License-Identifier: Apache-2.0
"""Offline checks for the standalone studio. Never install or launch an engine."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import subprocess
import sys

from studio_cue_contract import HOST, SOURCE

HERE = Path(__file__).resolve().parent
PORT = HERE / "integration"


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def git_id(data):
    return hashlib.sha1(b"blob " + str(len(data)).encode() + b"\0" + data).hexdigest()


def host_bytes(filename, repo):
    return subprocess.check_output(
        ["git", "-C", str(repo), "cat-file", "blob", f"{HOST}:{filename}"]
    )


def unix(path):
    return path.read_bytes().replace(b"\r\n", b"\n")


def check_patch(patch, changes, repo):
    """Check line counts and paths. With a host, reconstruct in memory only."""
    blocks = unix(HERE / patch).split(b"diff --git ")
    require(not blocks[0] and len(blocks) > 1, f"Invalid patch header in {patch}")
    found = set()
    for block in blocks[1:]:
        lines = block.splitlines(keepends=True)
        header = lines[0].decode().strip().split()
        path = header[0].removeprefix("a/")
        require(path in changes and path not in found and header == ["a/"+path, "b/"+path],
                f"Unexpected file in {patch}")
        entry = changes[path]
        expected = f"index {entry['base']}..{entry['result']} 100644\n--- a/{path}\n+++ b/{path}\n"
        require(entry.get("patch") == patch and b"".join(lines[1:4]) == expected.encode(),
                f"Wrong host revision for {path}")
        source = []
        if repo:
            original = host_bytes(path, repo)
            require(git_id(original) == entry["base"], f"Wrong host file for {path}")
            source = original.splitlines(keepends=True)
        new = []
        pos = 4
        cursor = 0
        require(len(lines) > pos, f"No hunks for {path}")
        while pos < len(lines):
            m = re.fullmatch(rb"@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@\n", lines[pos])
            require(m, f"Malformed hunk header in {path}")
            a, count, b, size = (int(x or 1) for x in m.groups())
            first = a-1 if count else a
            require(first >= cursor, f"Overlapping changes in {path}")
            if repo:
                new.extend(source[cursor:first])
                require(len(new) == (b-1 if size else b), f"Wrong target offset in {path}")
            before, after = [], []
            pos += 1
            while pos < len(lines) and not lines[pos].startswith(b"@@ "):
                line = lines[pos]
                pos += 1
                op = line[:1] if line != b"\n" else b" "
                value = line[1:] if line != b"\n" else line
                require(op in (b"-", b"+", b" "), f"Unexpected patch line in {path}")
                if op != b"+":
                    before.append(value)
                if op != b"-":
                    after.append(value)
            require(len(before) == count and len(after) == size, f"Truncated change in {path}")
            cursor = first+count
            if repo:
                require(before == source[first:cursor], f"Context mismatch in {path}")
                new.extend(after)
        if repo:
            new.extend(source[cursor:])
            require(git_id(b"".join(new)) == entry["result"], f"Wrong result for {path}")
        found.add(path)
    return found


def adapters(repo):
    manifest = json.loads(unix(PORT / "manifest.json"))
    require(manifest["host"] == HOST, "Host and cue contracts differ")
    changes = manifest["changes"]
    require(len(changes) == 17, "Unexpected integration scope")
    files = set()
    for path, entry in changes.items():
        require(re.fullmatch(r"native/eo-agents/src/(?:[a-z_]+/)*[a-z_]+\.rs", path)
                or path in ("sandbox/characters/portrait.rs", "sandbox/characters/stage.rs"),
                f"Unexpected destination {path}")
        if "source" in entry:
            expected = "integration/" + path.removeprefix("native/eo-agents/src/")
            require(entry["source"] == expected and git_id(unix(HERE/expected)) == entry["result"],
                    f"Source changed for {path}")
            files.add(path)
    require(len(files) == 5, "Expected five unlinked motion modules")
    for name in ("portrait", "fitted"):
        patch = "integration/" + name + ".patch"
        applied = check_patch(patch, changes, repo)
        require(not applied.intersection(files), "Duplicate adapter")
        files.update(applied)
    require(files == set(changes), "Incomplete adapter set")
    print("17 integration files checked" + (" against pinned host bytes in memory" if repo else " for structure"), flush=True)


def run(*args, data=None):
    subprocess.run([sys.executable, "-B", "-S", *args], cwd=HERE, input=data, check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host-repo", type=Path, help="Git repository containing the pinned character host commit")
    args = parser.parse_args()
    require(__debug__, "Enable Python assertions for the motion checks")
    adapters(args.host_repo)
    for path in sorted(HERE.glob("*.py")):
        if path.name.startswith(("studio", "test_motion_")):
            compile(unix(path), path.name, "exec")
    run("-m", "unittest", "discover", "-s", ".", "-p", "studio_*_checks.py")
    run("-m", "unittest", "discover", "-s", ".", "-p", "test_motion_*.py")
    for case in ("angle_checks", "cycle_checks", "phase", "timing", "upper_cases"):
        run("studio_" + case + ".py")
    for tool in ("studio_gaze.py", "studio_reading.py", "studio_eye_join.py"):
        run(tool, "--self-test")
    if args.host_repo:
        run("studio_story_checks.py", "--host", "-", data=host_bytes(SOURCE.as_posix(), args.host_repo))
    print("Offline studio checks passed. No character assets, game or renderer were started.")


if __name__ == "__main__":
    main()
