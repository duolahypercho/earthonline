"""Check contributor entry points against Cargo, npm and tracked paths."""

import json
import posixpath
import re
import subprocess
from pathlib import Path, PurePosixPath

ROOT = Path(__file__).resolve().parents[2]


def check():
    tracked = set(subprocess.check_output(
        ["git", "ls-files", "-z"], cwd=ROOT, text=True
    ).split("\0"))
    paths = tracked | {str(parent) for name in tracked for parent in PurePosixPath(name).parents}
    scripts = json.loads((ROOT / "package.json").read_text(encoding="utf-8"))["scripts"]
    cargo = json.loads(subprocess.check_output(
        ["cargo", "metadata", "--locked", "--no-deps", "--format-version", "1"],
        cwd=ROOT / "native",
    ))
    members = {p["name"] for p in cargo["packages"]}
    guide = (ROOT / "AGENTS.md").read_text(encoding="utf-8")
    owners = set()
    for line in guide.splitlines():
        if line.startswith("| `eo-"):
            owners.update(re.findall(r"`(eo-[\w-]+)`", line.split("|")[1]))
    for name in sorted(members - owners):
        yield f"AGENTS.md: missing owner row for {name}"
    for name in sorted(owners - members):
        yield f"AGENTS.md: unknown crate {name}"

    for name in sorted(tracked):
        if Path(name).name not in {"AGENTS.md", "CLAUDE.md", "README.md", "ASSET-STORE.md"}:
            continue
        if name.startswith("native/vendor/"):
            continue
        for number, line in enumerate((ROOT / name).read_text(encoding="utf-8").splitlines(), 1):
            for script in re.findall(r"\bnpm run ([\w:-]+)", line):
                if script not in scripts:
                    yield f"{name}:{number}: unknown npm script {script}"
            for link in re.findall(r"\]\(([^)\s]+)\)", line):
                path = link.split("#")[0]
                if not path or ":" in path:
                    continue
                target = posixpath.normpath(posixpath.join(posixpath.dirname(name), path))
                if target not in paths or not (ROOT / target).exists():
                    yield f"{name}:{number}: missing or untracked link target {target}"


if __name__ == "__main__":
    errors = list(check())
    if errors:
        raise SystemExit("\n".join(errors))
    print("Guide checks passed (crate ownership, npm scripts and local link paths).")
