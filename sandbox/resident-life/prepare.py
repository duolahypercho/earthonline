"""Verify the resident lab or reproduce it in a new, detached source directory."""
import argparse
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import re
import shutil
import subprocess
import sys
import tarfile

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
BASE = "83a244a607320fe98812d20a65ec43d4b9434c4a"


def require(ok, message):
    if not ok:
        raise ValueError(message)


def git_env():
    env = {k: v for k, v in os.environ.items() if k not in {
        "GIT_DIR", "GIT_COMMON_DIR", "GIT_INDEX_FILE", "GIT_WORK_TREE", "GIT_PREFIX"
    }}
    env.update(GIT_NO_LAZY_FETCH="1", GIT_TERMINAL_PROMPT="0")
    return env


def git_cmd(folder, *args):
    return ["git", "-c", "core.autocrlf=false", "-C", str(folder), *args]


def git(folder, *args, **kwargs):
    return subprocess.run(git_cmd(folder, *args), env=git_env(), check=True, **kwargs)


def child(folder, name):
    parts = PurePosixPath(name).parts
    require(parts and name == "/".join(parts) and not name.startswith("/")
            and "\\" not in name and ":" not in name
            and not any(p in (".", "..") or p.casefold() == ".git" for p in parts),
            f"Unsafe file name {name!r}")
    path = folder.joinpath(*parts)
    require(folder in path.resolve().parents and not path.is_symlink(),
            f"Unsafe target {path}")
    return path


def check_hash(file, expected):
    require(re.fullmatch(r"[0-9a-f]{64}", expected)
            and hashlib.sha256(file.read_bytes()).hexdigest() == expected,
            f"Source mismatch in {file}")


def verify_package(folder=HERE):
    contents = json.loads((folder / "inventory.json").read_bytes())
    require(contents["version"] == 1 and contents["base"] == BASE, "Unexpected source base")
    seen = set()
    new = set()
    modified = set()
    for item in contents["files"]:
        path = item["path"]
        require(path.startswith("native/") and path.casefold() not in seen,
                f"Duplicate or out-of-scope path {path}")
        seen.add(path.casefold())
        local = child(folder / "source", path)
        if item["before"] is None:
            check_hash(local, item["sha256"])
            new.add(path)
        else:
            modified.add(path)
    require({p.relative_to(folder / "source").as_posix()
             for p in (folder / "source").rglob("*") if p.is_file()} == new,
            "Unlisted or missing source file")
    patched = set()
    patches = set()
    for item in contents["patches"]:
        name = item["file"]
        require(re.fullmatch(r"edits/[\w-]+\.patch", name) and name not in patches,
                f"Unexpected adapter {name}")
        patches.add(name)
        patch = child(folder, name)
        check_hash(patch, item["sha256"])
        result = git(REPO, "apply", "--numstat", "-z", "-p0", "--unidiff-zero",
                     str(patch), stdout=subprocess.PIPE)
        for row in result.stdout.split(b"\0"):
            if not row:
                continue
            added, removed, path = row.decode("utf-8").split("\t")
            require(added.isdigit() and removed.isdigit() and path in modified
                    and path not in patched, f"Unexpected change to {path}")
            patched.add(path)
    require(patched == modified and {p.relative_to(folder).as_posix()
            for p in (folder / "edits").rglob("*") if p.is_file()} == patches,
            "Unlisted or missing adapter")
    print(f"Verified {len(new)} whole sources and {len(patches)} patches "
          f"for {len(modified)} existing files.")
    return contents


def check_base():
    try:
        git(REPO, "cat-file", "-e", BASE + "^{commit}")
    except subprocess.CalledProcessError as error:
        raise ValueError(f"Missing pinned base. Fetch it with git fetch origin {BASE}") from error
    # A partial clone may have the commit but still lack source blobs.
    info = git(REPO, "rev-list", "--objects", "--missing=print", "--no-object-names",
               BASE + "^{tree}", stdout=subprocess.PIPE)
    require(not any(s.startswith(b"?") for s in info.stdout.splitlines()),
            "The local clone lacks objects from the pinned revision. Use a full source clone.")


def export_base(output):
    # Stream only tracked content. No extra archive, worktree registration,
    # hooks, optional asset downloads, model calls or engine process.
    with subprocess.Popen(git_cmd(REPO, "archive", "--format=tar", BASE),
                          env=git_env(), stdout=subprocess.PIPE) as process:
        with tarfile.open(fileobj=process.stdout, mode="r|", bufsize=256 * 1024) as tar:
            for entry in tar:
                if entry.isdir():
                    continue
                require(entry.isfile(), f"Unsupported archive entry {entry.name}")
                path = child(output, entry.name)
                path.parent.mkdir(parents=True, exist_ok=True)
                with tar.extractfile(entry) as src, path.open("xb") as dst:
                    shutil.copyfileobj(src, dst)
                if entry.mode & 0o111 and os.name != "nt":
                    path.chmod(0o755)
        # Drain tar padding before closing the pipe, including on Windows.
        while process.stdout.read(65536):
            pass
        require(process.wait() == 0, "Unable to export the pinned source")


def verify_result(output, contents):
    for item in contents["files"]:
        check_hash(child(output, item["path"]), item["sha256"])
    print(f"Verified {len(contents['files'])} reconstructed files under {output}")


def prepare(output, contents):
    require(output != REPO and REPO not in output.parents,
            "Use a fresh folder outside this repository")
    require(not output.exists() and not output.is_symlink(), "Output already exists")
    require(not any((p / ".git").exists() for p in output.parents),
            "Output must be outside every working tree")
    check_base()
    output.mkdir(parents=True, exist_ok=False)
    export_base(output)
    for item in contents["files"]:
        dest = child(output, item["path"])
        if item["before"] is None:
            require(not dest.exists(), f"Source already exists at {dest}")
        else:
            check_hash(dest, item["before"])
    options = ["apply", "-p0", "--unidiff-zero"]
    patches = [str(child(HERE, item["file"])) for item in contents["patches"]]
    git(output, *options, "--check", *patches)
    git(output, *options, *patches)
    for item in contents["files"]:
        if item["before"] is None:
            dest = child(output, item["path"])
            dest.parent.mkdir(parents=True, exist_ok=True)
            with dest.open("xb") as stream:
                stream.write(child(HERE / "source", item["path"]).read_bytes())
    verify_result(output, contents)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    args = parser.add_mutually_exclusive_group()
    args.add_argument("--output", type=Path, help="Create a new isolated source directory")
    args.add_argument("--verify", type=Path, help="Check a previous export without writing")
    opts = parser.parse_args()
    contents = verify_package()
    if opts.output:
        require(not opts.output.is_symlink(), "Refusing a linked output")
        prepare(opts.output.resolve(), contents)
    elif opts.verify:
        verify_result(opts.verify.resolve(), contents)


if __name__ == "__main__":
    try:
        main()
    except (KeyError, OSError, TypeError, ValueError, tarfile.TarError,
            subprocess.CalledProcessError) as exc:
        sys.exit(f"Resident source verification failed. {exc}")
