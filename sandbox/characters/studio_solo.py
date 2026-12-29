# SPDX-License-Identifier: Apache-2.0
"""Serve only images from opened solo takes in this studio's private render folder."""
import hashlib
import re
from threading import Lock

from studio_group_index import BAD, MB, _json, _read, _require, _stat


_NAME = re.compile(r"studio-[0-9a-f]{12}")
_ACTOR = re.compile(r"[a-zA-Z0-9][a-zA-Z0-9_-]{0,62}")
_PNG = b"\x89PNG\r\n\x1a\n"


def _root(root):
    _require(root.is_absolute() and not root.as_posix().startswith("//"))
    for p in (*reversed(root.parents), root):
        _stat(p, directory=True)


def _check(root, take, folder):
    _require(_NAME.fullmatch(take) and folder.parent == root / take
             and _ACTOR.fullmatch(folder.name), "Unknown solo recording")
    _root(root)
    _stat(folder.parent, directory=True)
    _stat(folder, directory=True)


def saved(root, take, folder):
    _check(root, take, folder)
    review = _json(_read(folder.parent / "review.json", 32 * MB))
    _require(review["name"] == take and review["settings"].get("person_key", folder.name) == folder.name,
             "Solo recording and subject must match")
    return review


def history(root, people):
    """An incomplete pose record can still be viewed. Never guess among several subjects."""
    if not root.exists():
        return {}
    _root(root)
    actors = {p["name"] for p in people}
    takes = []
    for directory in root.glob("studio-*"):
        if not _NAME.fullmatch(directory.name):
            continue
        try:
            _stat(directory, directory=True)
            stamp = _stat(directory / "review.json").st_mtime_ns
            folders = []
            for folder in directory.iterdir():
                if not _ACTOR.fullmatch(folder.name) or not folder.is_dir():
                    continue
                _stat(folder, directory=True)
                if (folder / "frame-0000.png").is_file():
                    folders.append(folder)
            folder, = folders
            _require(folder.name in actors)
            images = sorted(folder.glob("frame-*.png"))
            _require(1 <= len(images) <= 120)
            for i, path in enumerate(images):
                _require(path.name == f"frame-{i:04}.png")
                _stat(path)
            takes.append((stamp, directory.name, folder, len(images)))
        except BAD:
            continue
    return {name: (folder, count) for _, name, folder, count in sorted(takes)}


def recording(folder, count, images=None):
    """Keep the original digest format. Retain the corresponding per-image hashes in memory."""
    h = hashlib.sha256(_read(folder.parent / "session.json", 16 * MB))
    hashes = []
    for i in range(count):
        for ext in ("json", "png"):
            raw = _read(folder / f"frame-{i:04}.{ext}", 34 * MB)
            digest = hashlib.sha256(raw).digest()
            h.update(digest)
            if ext == "png":
                hashes.append(digest)
    if images is not None:
        images.extend(hashes)
    return h.hexdigest()


def _image(folder, i):
    raw = _read(folder / f"frame-{i:04}.png", 34 * MB)
    _require(raw.startswith(_PNG), "Invalid studio image")
    return raw


class OpenImages:
    """A frame on disk must still match the bytes paired with the pose when opened."""

    def __init__(self):
        self._hashes = {}
        self._lock = Lock()

    def bind(self, root, name, folder, count, images):
        _check(root, name, folder)
        _require(1 <= count <= 120)
        if not images:
            # Old recordings may be missing a pose. They still have a
            # stable set of pictures for the duration of this session.
            images = [hashlib.sha256(_image(folder, i)).digest() for i in range(count)]
        _require(len(images) == count)
        proof = (folder, tuple(images))
        with self._lock:
            previous = self._hashes.setdefault(name, proof)
        _require(previous == proof, "Recording changed while open")

    def get(self, root, name, folder, number):
        _check(root, name, folder)
        _require(re.fullmatch(r"0|[1-9][0-9]{0,2}", number))
        i = int(number)
        with self._lock:
            source, hashes = self._hashes[name]
        _require(source == folder and i < len(hashes))
        raw = _image(folder, i)
        _require(hashlib.sha256(raw).digest() == hashes[i], "Displayed frame changed")
        return raw
