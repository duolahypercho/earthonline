#!/usr/bin/env python3
"""Recreate the pinned experiment outside Git. Never patch the game checkout."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import tarfile
import tempfile
import zipfile

HERE = Path(__file__).resolve().parent
BASE = "8b3b300261e820a998c32022023f6cb2d0baa701"


def run(*args, cwd):
    return subprocess.run(args, check=True, cwd=cwd, stdout=subprocess.PIPE).stdout


def unpack(archive: Path, target: Path, kind: str):
    with archive.open("rb") as fd:
        digest = hashlib.file_digest(fd, "sha256").hexdigest()
    expected = archive.with_suffix(".zip.sha256")
    if expected.exists() and expected.read_text().split()[0] != digest:
        raise ValueError(f"Invalid checksum for {archive.name}")
    print(kind, digest, flush=True)
    with zipfile.ZipFile(archive) as z:
        manifest = kind + ".sha256.json"
        index = json.loads(z.read(manifest))
        if sorted(z.namelist()) != sorted([manifest, *index]):
            raise ValueError("Unexpected files in handoff")
        for key, info in index.items():
            path = (target / key).resolve()
            if not path.is_relative_to(target) or path == target or path.exists():
                raise ValueError(f"Unsafe or duplicate path {key}")
            path.parent.mkdir(parents=True, exist_ok=True)
            checksum = hashlib.sha256()
            with z.open(key) as src, path.open("xb") as out:
                while chunk := src.read(1 << 20):
                    checksum.update(chunk)
                    out.write(chunk)
            if checksum.hexdigest() != info["sha256"] or path.stat().st_size != info["size"]:
                raise ValueError(f"Corrupt file {key}")


def copy(src, dst):
    shutil.copytree(src, dst, dirs_exist_ok=True, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))


def restore(work: Path, repo: Path, opts):
    box = work / "street-sandbox"
    isolated = box / "creator"
    # The complete inherited worktree and the game's uncommitted files are never copied.
    subset = ["native", "scripts", "public", "LICENSE", "LICENSES", "NOTICE",
              "AGENTS.md", "NOW.md", "THIRD_PARTY_NOTICES.md"]
    available = run("git", "ls-tree", "--name-only", BASE, cwd=repo).decode().splitlines()
    with tempfile.TemporaryDirectory(dir=work) as tmp:
        source = Path(tmp) / "source.tar"
        run("git", "archive", "--format=tar", "-o", source, BASE,
            *[n for n in subset if n in available], cwd=repo)
        with tarfile.open(source) as tar:
            tar.extractall(isolated, filter="data")
    for crate in ("eo-street", "eo-streetscape", "eo-data"):
        copy(isolated / "native" / crate, box / "baseline" / crate)
    patches = sorted((HERE / "changes").rglob("*.patch"))
    run("git", "apply", "--check", *patches, cwd=isolated)
    run("git", "apply", *patches, cwd=isolated)
    copy(HERE / "added", isolated)
    if opts.state:
        unpack(opts.state, work, "State")
    if opts.scenes:
        # Keep the original scene receipts intact. They have host-specific Blender references.
        unpack(opts.scenes, work / "checkpoints", "Scenes")
    copy(HERE / "tools", box)
    copy(HERE / "gallery", work / "street-creator")
    (work / "street-creator/Play.command").chmod(0o755)
    for name in ("logs", "check", "render", "records"):
        (box / name).mkdir(exist_ok=True)
    for name in ("LICENSE", "LICENSES", "NOTICE", "THIRD_PARTY_NOTICES.md", "native", "scripts", "public"):
        src = isolated / name
        if src.exists() and not (box / name).exists():
            (box / name).symlink_to(Path("creator") / name, target_is_directory=src.is_dir())
    settings = json.dumps({"asset_root":str(repo)}, indent=2) + "\n"
    for folder in (box, isolated):
        (folder / "repo.local.json").write_text(settings)
    if opts.state:
        for n in range(1, 7):
            p = box / "check/osmFlow" / f"place_{n:02}"
            if json.loads((p / "cpu_verify.json").read_bytes())["verdict"] != "PASS":
                raise ValueError(f"Missing saved CPU pass at {p.name}")
            for name, digest in json.loads((p / "record_hashes.json").read_bytes()).items():
                if Path(name).name != name or hashlib.sha256((box / "records/osmFlow" / name).read_bytes()).hexdigest() != digest:
                    raise ValueError(f"Stale record {name}")
        print("Verified six saved CPU verdicts and every referenced input hash.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="New folder outside the repository")
    parser.add_argument("--state", type=Path, help="Owner's private state zip")
    parser.add_argument("--scenes", type=Path, help="Optional checkpoint zip")
    args = parser.parse_args()
    repo = Path(run("git", "rev-parse", "--show-toplevel", cwd=HERE).decode().strip()).resolve()
    dest = args.directory.expanduser().resolve()
    if dest.exists() or dest.is_relative_to(repo):
        parser.error("Use a new directory outside this checkout.")
    if args.scenes and not args.state:
        parser.error("Use --state with --scenes.")
    dest.parent.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory(dir=dest.parent) as temp:
        work = Path(temp).resolve() / "handoff"
        work.mkdir()
        restore(work, repo, args)
        work.rename(dest)
    print("Ready at", dest)


if __name__ == "__main__":
    main()
