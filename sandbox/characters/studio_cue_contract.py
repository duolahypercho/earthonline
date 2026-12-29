# SPDX-License-Identifier: Apache-2.0
"""Offline selector contract for native/eo-sim/src/output.rs.

The named discriminants below come from the host revision. Only the exact
pre-integration file may omit both enums when a local copy is present.
"""
import hashlib
from pathlib import Path
import re
import sys


HOST = "3f365bd9a824209e4d96f626c8865579f1070050"
SOURCE = Path("native/eo-sim/src/output.rs")
# cfca5542316ca1e15ea61868279e33dab655925b, SHA-256 after CRLF to LF.
BASE_SHA256 = "f30289b702555c4525b145c67f5f7f161d34e1927434b50e55ea5c3570d89cc9"
CONTRACT = {
    "NpcActionCue": {
        "None": 0, "WallLean": 1, "SmokePuff": 2, "CoffeeSip": 3,
        "UnhousedSit": 4, "CartPush": 5, "BuskerPlay": 6, "AudienceClap": 7,
        "ShoveRecoil": 8, "PushBack": 9, "BrawlGuard": 10, "BrawlWindup": 11,
        "BrawlStrike": 12, "HandsUpSurrender": 13, "CrouchCover": 14,
        "CarDoorStruggle": 15, "CurbTumble": 16, "Dial911": 17,
        "FilmPhone": 18, "BrandishThreat": 19, "PanicCower": 20,
    },
    "NpcReactionKind": {
        "None": 0, "WarmGreet": 1, "BriefNod": 2, "IgnoreRushed": 3,
        "WarySidestep": 4, "CrossStreetAvoid": 5, "VerbalSnap": 6,
        "PauseInspectOrFilm": 7, "ConfrontOrFlee": 8, "RainShelter": 9,
    },
}


def verify(text):
    """Recognize the host's small explicit u8 syntax. Fail on unparsed rows."""
    src = re.sub(r"//[^\n]*", "", text)
    if "/*" in src or "*/" in src:
        raise ValueError("Review block comments before checking the cue declarations")
    for name, expected in CONTRACT.items():
        header = r"(?m)^#\[repr\(u8\)\]\s+pub enum " + name + r"\s*\{([^{}]*)\}\s*$"
        match = re.search(header, src)
        if not match or len(re.findall(r"\benum\s+" + name + r"\b", src)) != 1:
            raise ValueError(f"Expected exactly one complete public u8 enum {name}")
        rows = [line.strip() for line in match[1].splitlines() if line.strip()]
        if not rows or rows.pop(0) != "#[default]":
            raise ValueError(f"{name} needs the default variant first")
        actual = []
        for row in rows:
            pair = re.fullmatch(r"([A-Z]\w*)\s*=\s*(0|[1-9][0-9]*)\s*,", row)
            if not pair:
                raise ValueError(f"Malformed {name} entry {row!r}")
            actual.append((pair[1], int(pair[2])))
        if actual != list(expected.items()):
            raise ValueError(f"{name} names or values differ from {HOST}: {actual!r}")


def sources(here, host=None):
    """Return all checked host texts. An explicit host never uses the base exception."""
    result = []
    if host is not None:
        text = sys.stdin.read() if host == "-" else Path(host).read_text("utf8")
        verify(text)
        result.append(text)
    cwd = Path.cwd()
    paths = (here.parent.parent / SOURCE, cwd / SOURCE, cwd / SOURCE.relative_to("native"))
    for path in dict.fromkeys(paths):
        if not path.exists() and not path.parent.is_dir():
            continue
        raw = path.read_bytes().replace(b"\r\n", b"\n")
        if hashlib.sha256(raw).hexdigest() == BASE_SHA256:
            continue
        text = raw.decode("utf8")
        verify(text)
        result.append(text)
    return result
