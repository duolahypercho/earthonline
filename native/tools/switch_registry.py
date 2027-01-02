#!/usr/bin/env python3
"""The switch registry and its inert census (plan steps EN12 and QA12).

One table, generated from committed code, of every command-line switch the
game's crates name: its on and off forms, the crates and files that name it,
whether any line outside a parser reads it, the stream it belongs to, the
date and commit of the oldest line naming it, whether the play look turns it
on, and what each of eo-app's parsers says about each form.

    python3 native/tools/switch_registry.py scan              # sources only, no eo-app
    python3 native/tools/switch_registry.py build [--eo-app PATH]
    python3 native/tools/switch_registry.py check             # static: no eo-app (CI)
    python3 native/tools/switch_registry.py check --census [--eo-app PATH]
    python3 native/tools/switch_registry.py check --parser-tests

Use `--parser-tests` with build, check or inspect while a game is running.
It calls the same parser through a focused release test without a game launch.

`build` writes `native/tools/registry/switches.json` (the registry) and
`native/tools/registry/inert-census.md` (QA12's static census). It refuses
to run while a crate's sources have uncommitted changes, so the registry is
always made from code that a commit holds. A row's `added` and
`added_commit` are kept from the tracked registry once written (git blame
moves them later whenever the line is edited); a new switch takes them from
git blame. The registry stores no line numbers, so an edit that only moves
lines does not make it stale.

`check` rebuilds the registry from the working tree's sources with the
parser verdicts the tracked registry records, and fails when:
- a switch named in code is not in the registry, or a row names none;
- a row's forms, crates, files, reader, stream or status differ from a
  fresh scan (the status is recomputed from the recorded verdicts);
- a row has no `added` date, or (in a full clone) its `added_commit` is
  not a commit of the repository;
- the census page differs from a fresh build;
- with `--base REV`, a name joined a census list (refused, taken but read by
  nothing, read only by position, named in a README and refused) since the
  registry at REV, when both were written under the same `rule`.
With `--census` it also asks a built eo-app (`--switch-census`) about every
name and fails when a parser's verdict or a play-look default differs from
the recorded one. eo-app's test `switch_census_registry_matches_the_parsers`
does the same from inside the binary, so CI checks the verdicts too.

How a name is found and read (non-test code under `native/*/src` only; see `scan`):
- a string literal `"--name"` on a line outside a const list and a parser's
  no-op arm (`=> {}`) is a direct read;
- a bare name passed to a switch helper (`last_switch("lot-cars")`,
  `group_switch`, `on_unless_off`, any fn that builds `--{name}` or strips
  `--no-`, a wrapper that passes its `&str` on to one, and a closure such a
  helper fills: `gg3_ground_wgsl(&|n| gg3_ground(n))` then `on("x")`) is a
  direct read of the forms that helper reads;
- a name in a const list is what a parser accepts, never a read by itself.
  It reads through a carrier: the bit or field its row pairs it with
  (`("--no-baker-surf", BAKER_SURF)`, `|v| &mut v.crown_bake`) or the bit a
  `.iter().zip(BITS)` lines it up with, when a line outside every const list
  and every const definition names that carrier (`ALL = A | B` is no read);
- a `..SWITCHES` const is read by its module when a fn that looks for its entries (never
  `accepts`), or a fn of that file that calls it, is named in another file (`module_reads`);
- a helper defined only as a private fn reads in its own module alone, `module::helper(` is that
  module's fn, and a file's own fn of a helper's name is not the helper (`Helpers`);
- a list walked by `.iter().enumerate()` with no named carrier reads by
  position only (`read_by_index`): not proven either way.
A bare name is read from a `(name, CONST)` row or a `[&str; N]` list only in
a const whose name ends in `SWITCHES`. Code under `#[cfg(test)]` modules and
test files is left out. What the scan cannot see: a field written and never
read by its user; a bit a shader tests by its number is followed only as
`resolve_carriers` says (bit spaces collide). The dynamic half
(a matched on/off capture per switch) is where those show.

The census categories (QA12, static half):
- refused: every form is refused by every eo-app parser, so the code that
  reads it cannot be reached from eo-app's command line;
- accepted_unread: a parser takes it and nothing reads it (above): a switch
  wired to nothing;
- read_by_index: a parser takes it and only a positional walk reads it;
- documented_refused: a document names it as an eo-app switch and every
  parser refuses it.
The dynamic half of QA12 (a matched on/off capture per switch) runs through
the capture queue; this file only lists what to test first.
"""
from __future__ import annotations

import argparse
import datetime as _dt
import json
import os
import re
import subprocess
import sys
import tempfile
from collections import Counter, defaultdict
from pathlib import Path
from typing import Literal, Union

CensusSource = Union[Path, Literal["parser-tests"]]

ROOT = Path(__file__).resolve().parents[2]
NATIVE = ROOT / "native"
OUT_DIR = NATIVE / "tools" / "registry"
RUN_EO = Path(os.environ.get("EO_RUN_EO", str(Path.home() / "Code/earth/eo-critic/tools/run-eo.sh")))

LIT = re.compile(r'"(--[a-z0-9][a-z0-9-]*[a-z0-9])"')
# Switch helpers: functions that build `--name` / `--no-name` from a bare name. Found by
# reading the sources (a fn whose body builds "--{..}" or strips "--no-"), plus these.
HELPERS = ("last_switch_in", "last_switch", "group_switch", "opt_street_switch", "on_unless_off")
FN_DEF = re.compile(r"\bfn\s+([a-z_][a-z0-9_]*)\s*[(<]")
BUILDS_NAME = re.compile(r'format!\(\s*"--(?:no-)?\{|strip_prefix\(\s*"--(?:no-)?"\s*\)')
# names in code that are another program's arguments (git, run-eo.sh), not eo-app switches
OTHER_PROGRAM_NAMES = {"--porcelain", "--release"}
# names main.rs takes before any parser runs (each starts its own mode)
INTERCEPTS = {"--switch-census", "--audio-render", "--list-test-clips"}
# The scan's rule: a registry written under another rule cannot be compared name by name.
# 2: a const list's entry is not a read; it reads only through a carrier (round 3).
RULE = 2
# census lists that may only shrink between commits
RATCHET = ("refused", "accepted_unread", "read_by_index", "documented_refused")


FN_STR_PARAMS = re.compile(r"\b([a-z_][a-z0-9_]*)\s*:\s*&(?:'[a-z_]+\s+)?str\b")
FN_CLOSURE_PARAMS = re.compile(r"\b([a-z_][a-z0-9_]*)\s*:\s*(?:&\s*dyn|impl)\s+Fn\(\s*&str\s*\)\s*->\s*bool")


def _call_args(line: str, open_paren: int) -> str:
    """Slice inside the balanced `(...)` starting at `open_paren`."""
    depth = 0
    for i in range(open_paren, len(line)):
        c = line[i]
        if c == "(":
            depth += 1
        elif c == ")":
            depth -= 1
            if depth == 0:
                return line[open_paren + 1 : i]
    return line[open_paren + 1 :]


PRIVATE_FN = r"^\s*(?:(?:const|async|unsafe)\s+)*fn\s"


def visible_in(f: Path, homes: set[Path] | None) -> bool:
    """A private fn is called only in its own file and in the files of its child modules."""
    if homes is None:
        return True
    return any(f == h or (h.parent if h.name in ("mod.rs", "lib.rs", "main.rs") else h.with_suffix("")) in f.parents for h in homes)


def module_name(rel: str) -> str:
    p = Path(rel)
    return p.parent.name if p.name == "mod.rs" else p.stem


class Helpers:
    """Where each found helper is defined, to tell its calls from another fn's of the same name."""

    def __init__(self) -> None:
        self.found: dict[str, set[tuple[Path, bool]]] = defaultdict(set)  # name -> reading definitions: (file, private)
        self.other: dict[str, set[Path]] = defaultdict(set)  # name -> files with a definition that takes no name
        self.texts: dict[Path, str] = {}

    def is_call(self, name: str, before: str, file: Path) -> bool:
        """Whether `name(` after `before` in `file` can be the helper `name`: Rust needs a
        path to it or an import, and a private fn is out of reach of other modules."""
        if name in HELPERS:
            return True
        homes = {f for f, _ in self.found[name]}
        if homes and all(private for _, private in self.found[name]) and not visible_in(file, homes):
            return False
        seg = re.search(r"\b([A-Za-z_][A-Za-z0-9_]*)::$", before)
        if seg and seg.group(1) == "Self":
            return file in homes
        if seg and seg.group(1)[0].isupper():  # `Type::name(`: an impl of that type defines it
            of_type = re.compile(rf"\bimpl(?:<[^>]*>)?\s+(?:[\w:<>]+\s+for\s+)?{seg.group(1)}\b")
            return any(of_type.search(self.text(f)) for f in homes)
        if seg and seg.group(1) not in ("self", "super", "crate"):
            return any(module_name(f.as_posix()) == seg.group(1) for f in homes)
        if file in homes:
            return True
        if file in self.other[name]:
            return False  # the file's own fn of that name
        uses = " ".join(re.findall(r"^\s*(?:pub(?:\([^)]*\))?\s+)?use\s[^;]*;", self.text(file), re.M))
        if seg:  # `super::name(`, `crate::name(`
            return True
        for home in homes:
            module = module_name(home.as_posix())
            if re.search(rf"\b{module}::(?:{name}\b|\*|\{{[^}}]*\b{name}\b)", uses):
                return True
            if visible_in(file, {home}) and re.search(rf"\bsuper::(?:\*|{name}\b|\{{[^}}]*(?:\*|\b{name}\b))", uses):
                return True
        return False

    def text(self, f: Path) -> str:
        if f not in self.texts:
            self.texts[f] = f.read_text(errors="replace")
        return self.texts[f]


def helper_names(files: list[Path], scopes: "Helpers | None" = None) -> tuple[dict[str, tuple[str, ...]], dict[str, set[str]]]:
    """The switch helpers and the forms each reads: HELPERS (both forms), every fn whose
    body builds a switch name (`--no-` alone when it only builds that form) and takes a
    `&str` parameter, and every fn that passes one of its own `&str` parameters on to a
    helper (a wrapper such as `shore_ground(name)` over `shore_ground_in(args, name)`),
    to a fixed point.

    Also the closure parameters that read switches: a fn's `on: &dyn Fn(&str) -> bool`
    parameter, when some call of the fn passes a helper in (`gg3_ground_wgsl(&|n|
    gg3_ground(n))`); `on("name")` in its body then reads the helper's forms."""
    forms: dict[str, tuple[str, ...]] = {h: ("--", "--no-") for h in HELPERS}
    built: dict[str, set[str]] = defaultdict(set)
    bodies: list[tuple[str, list[str], list[str], list[str]]] = []  # (fn, &str params, Fn params, lines)
    body_files: list[Path] = []
    body_private: list[bool] = []
    known = Helpers() if scopes is None else scopes
    found = known.found
    for f in files:
        current = None
        for _, line in non_test_lines(f.read_text(errors="replace")):
            code = line.split("//", 1)[0]
            m = FN_DEF.search(code)
            if m:
                current = m.group(1)
                sig = code.split(m.group(1), 1)[1]
                body_files.append(f)
                body_private.append(bool(re.match(PRIVATE_FN, code)))
                bodies.append((current, FN_STR_PARAMS.findall(sig), FN_CLOSURE_PARAMS.findall(sig), []))
            if current:
                if bodies[-1][1]:  # only a fn taking `&str` can be a switch-name reader
                    for b in BUILDS_NAME.finditer(code):
                        built[current].add("--no-" if "no-" in b.group(0) else "--")
                        found[current].add((f, body_private[-1]))
                bodies[-1][3].append(code)
    for fn, kinds in built.items():
        if fn not in forms:
            forms[fn] = ("--", "--no-") if "--" in kinds else ("--no-",)
    for (fn, params, _, _), file in zip(bodies, body_files):
        if not params:
            known.other[fn].add(file)
    grew = True
    while grew:
        grew = False
        call = re.compile(r"(?<!\.)\b(" + "|".join(sorted(forms, key=len, reverse=True)) + r")\s*\(")
        for (fn, params, _, lines), file, private in zip(bodies, body_files, body_private):
            if not params or (file, private) in found[fn]:
                continue
            for line in lines:
                matched = False
                for m in call.finditer(line):
                    if m.group(1) == fn or re.search(r"\bfn\s+$", line[: m.start()]) or not known.is_call(m.group(1), line[: m.start()], file):
                        continue
                    args = _call_args(line, m.end() - 1)
                    if any(re.search(rf"\b{p}\b", args) for p in params):
                        forms.setdefault(fn, forms[m.group(1)])
                        found[fn].add((file, private))
                        grew = True
                        matched = True
                        break
                if matched:
                    break
    for (fn, _, _, _), file, private in zip(bodies, body_files, body_private):
        if (file, private) not in found[fn]:
            known.other[fn].add(file)
    closures: dict[str, set[str]] = defaultdict(set)
    takers = {fn: cps for fn, _, cps, _ in bodies if cps}
    if takers:
        taker_call = re.compile(r"(?<!\.)\b(" + "|".join(sorted(takers, key=len, reverse=True)) + r")\s*\(")
        helper_in = re.compile(r"\b(" + "|".join(sorted(forms, key=len, reverse=True)) + r")\b")
        for fn, _, _, lines in bodies:
            for line in lines:
                for m in taker_call.finditer(line):
                    if re.search(r"\bfn\s+$", line[: m.start()]):
                        continue  # the taker's own definition
                    args = _call_args(line, m.end() - 1)
                    h = helper_in.search(args)
                    if h:
                        for p in takers[m.group(1)]:
                            closures[m.group(1)].add(f"{p}\0" + "|".join(forms[h.group(1)]))
    return forms, closures


def helper_call_re(names: set[str]) -> re.Pattern:
    return re.compile(r"(?<!\.)\b(" + "|".join(sorted(names, key=len, reverse=True)) + r")\s*\(")
BARE = re.compile(r'"([a-z][a-z0-9-]*[a-z0-9])"')
NAME_BIT_ROW = re.compile(r'\(\s*"([a-z][a-z0-9-]*[a-z0-9])"\s*,\s*[A-Z_0-9]+\s*\)')
PREFIX_READ = re.compile(r'(?:strip_prefix|starts_with)\(\s*"(--[a-z0-9][a-z0-9-]*-)"\s*\)')
NOOP_ARM = re.compile(r"=>\s*\{\s*\}")
CONST_LIST = re.compile(r"\b(?:const|static)\s+([A-Z0-9_]+)\s*:\s*&?\[")

# The stream of a switch: by the words of its name first, then by its crate. A
# word matches a whole word of the name (`age` is not in `agent-density`), with
# an optional plural s; a pair of words matches two words in a row.
NAME_STREAMS = [
    ("VG", "tree leaf leaves lawn grass flora foliage crown canopy shrub plant sward arbor arbor2 turf hedge bark vegetation veg"),
    ("WA", "water ocean sea surf underwater kelp reef wave tide intertidal dive swim coastal bathymetry"),
    ("SK", "sky cloud fog aerosol cirrus haze weather rain wet drizzle cumulus moon star season daylight photo-date"),
    ("LI", "light lamp shade gi screen-gi shadow bounce probe glow emissive dark sun ambient occluder ao rt reflect reflection path-trace"),
    ("CA", "camera exposure tonemap tone bloom taa dof lens meter white-balance cine grade optics vignette colour color sharpen post"),
    ("CH", "npc crowd people person dog pigeon bird hero character skin hair cloth animal fauna beaver agent"),
    ("LF", "traffic signal crossing pedestrian-life street-life litter"),
    ("VH", "car vehicle wheel bicycle bike-ride boat rail train tram streetcar subway station ferry bus"),
    ("ST", "street kerb curb sidewalk crosswalk paving lane asphalt road pavement plaza driveway bikeway parking stall setts aggregate marking bridge-deck deck"),
    ("BU", "house garage kit facade wall roof stucco window glass building pane joinery interior room door porch market supermarket gas-station bridge tunnel pylon tower landmark"),
    ("AU", "audio sound sfx music radio"),
    ("GA", "map hud ui menu settings play fly-mode photo-mode prompt panel"),
    ("PF", "bench perf occlusion draw cull pace frame budget upload submit thread indirect lod cache streaming vsync quality tier"),
    ("TE", "terrain ground hill rock outcrop relief elevation farshore shore cliff sand beach"),
    ("SU", "pbr cc0 material texture decal patina grime age aged crack stain matte uv0"),
]
NAME_STREAM_RES = [
    (s, re.compile(r"(?:^|-)(?:" + "|".join(re.escape(w) for w in words.split()) + r")s?(?:-|$)")) for s, words in NAME_STREAMS
]
# crates that build their own program, not eo-app
OTHER_BINARIES = {"eo-server", "eo-hot"}
CRATE_STREAMS = {
    "eo-water": "WA", "eo-sky": "SK", "eo-farshore": "TE", "eo-hills": "TE", "eo-street": "ST",
    "eo-streetscape": "ST", "eo-structures": "BU", "eo-landmarks": "BU", "eo-props": "PR", "eo-kit": "BU",
    "eo-sim": "LF", "eo-agents": "CH", "eo-audio": "AU", "eo-net": "ON", "eo-server": "ON",
    "eo-player": "PH", "eo-look": "CA", "eo-ui": "GA", "eo-data": "DA", "eo-assets": "SU",
    "eo-render": "LI", "eo-app": "GA", "eo-builtin": "DA",
}


def git(*args: str, cwd: Path = ROOT) -> str:
    return subprocess.run(["git", *args], cwd=cwd, check=True, capture_output=True, text=True).stdout


def test_module_files(src_files: list[Path]) -> set[Path]:
    """Files declared as `#[cfg(test)] mod x;` (their own test modules)."""
    out: set[Path] = set()
    decl = re.compile(r"#\[cfg\(test\)\]\s*(?:#\[[^\]]*\]\s*)*(?:pub(?:\([^)]*\))?\s+)?mod\s+([a-z0-9_]+)\s*;")
    for f in src_files:
        try:
            text = f.read_text(errors="replace")
        except OSError:
            continue
        for m in decl.finditer(text):
            name = m.group(1)
            base = f.parent if f.name in ("mod.rs", "lib.rs", "main.rs") else f.parent / f.stem
            for cand in (base / f"{name}.rs", base / name / "mod.rs"):
                out.add(cand.resolve())
    return out


# A test can quote half a shader, including its opening brace. Mask literals
# and comments for the item boundaries, returning the original lines to scan.
_RUST_NON_CODE = re.compile(
    r'//[^\n]*|/\*|\b[bc]?r(?P<hash>#*)".*?"(?P=hash)|"(?:[^"\\]|\\.)*"'
    r"|'(?:[^'\\\n]|\\.)'", re.DOTALL)
_BLOCK_COMMENT = re.compile(r"/\*|\*/")


def rust_structure(text: str) -> str:
    chunks = []
    pos = 0
    while match := _RUST_NON_CODE.search(text, pos):
        chunks.append(text[pos:match.start()])
        pos = match.end()
        if match[0] == "/*":
            depth = 1
            while depth:
                token = _BLOCK_COMMENT.search(text, pos)
                if not token:
                    pos = len(text)
                    break
                depth += 1 if token[0] == "/*" else -1
                pos = token.end()
        chunks.append(" " + "\n" * text.count("\n", match.start(), pos))
    return "".join(chunks) + text[pos:]


def non_test_lines(text: str) -> list[tuple[int, str]]:
    """The file's lines outside `#[cfg(test)]` inline modules, with 1-based numbers."""
    lines = text.splitlines()
    if "#[cfg(test)]" not in text:
        return list(enumerate(lines, 1))
    code = rust_structure(text).split("\n")
    keep: list[tuple[int, str]] = []
    i = 0
    n = len(lines)
    while i < n:
        line = lines[i]
        if re.match(r"\s*#\[cfg\(test\)\]", code[i]):
            # The guarded item ends at a semicolon or the matching brace.
            j = i + 1
            while j < n and re.match(r"\s*#\[", code[j]):
                j += 1
            if j < n and re.search(r"\bmod\s+\w+\s*;", code[j]):
                i = j + 1
                continue
            depth = 0
            opened = False
            while j < n:
                depth += code[j].count("{") - code[j].count("}")
                if "{" in code[j]:
                    opened = True
                if opened and depth <= 0:
                    break
                if not opened and code[j].rstrip().endswith(";"):
                    break
                j += 1
            i = j + 1
            continue
        keep.append((i + 1, line))
        i += 1
    return keep


def rust_sources() -> list[Path]:
    files = []
    for crate in sorted(NATIVE.glob("eo-*")):
        src = crate / "src"
        if src.is_dir():
            files.extend(sorted(src.rglob("*.rs")))
    tests = test_module_files(files)
    return [f for f in files if f.resolve() not in tests and not f.name.endswith("_tests.rs") and "/tests/" not in str(f)]


TUPLE = re.compile(r"\(([^()]*)\)")
UPPER_IDENT = re.compile(r"\b([A-Z][A-Z0-9_]*[A-Z0-9])\b")
MUT_FIELD = re.compile(r"&mut\s+[a-z_][a-z0-9_]*\.([a-z_][a-z0-9_]*)")
CONST_DEF = re.compile(r"\b(?:const|static)\s+([A-Z][A-Z0-9_]*)\b")
FIELD_DECL = re.compile(r"^\s*(?:pub(?:\([^)]*\))?\s+)?([a-z_][a-z0-9_]*)\s*:\s*[A-Za-z&\[(]")


def _ident_list(text: str) -> list[str]:
    """The identifiers of a one-line const array `[A, B, C]`, in order."""
    body = text.split("=", 1)[-1]
    m = re.search(r"\[([^\]]*)\]", body)
    return UPPER_IDENT.findall(m.group(1)) if m else []


def scan(files: list[Path] | None = None, detail: dict | None = None) -> dict:
    """Every switch name in non-test code: name -> list of sites.

    A site's kind is `read` (a line outside a const list and a parser's no-op arm names
    it, or a switch helper reads it), `noop_arm`, `arg` (another program's argument) or
    `list` (an entry of a const list). A list entry is not a read by itself: a list is
    what a parser accepts. It reads only through a carrier: the bit constant or the field
    its row pairs it with (`("--no-baker-surf", BAKER_SURF)`, `|v| &mut v.crown_bake`),
    or the identifier a `.zip(BITS)` lines it up with; the carrier must be named on a
    line outside every const list and outside its own definition. A `..SWITCHES` list
    with no carrier also reads through its module (`via: "module"`, see `module_reads`). A list the code walks
    by position (`.iter().enumerate()`) without a named carrier gives `via: "index"`
    (read by position, not proven). `detail`, when given, receives the carrier table."""
    files = rust_sources() if files is None else files
    # A diagnostic can report an enabled feature even if its last call in
    # the game was deleted. It must never count as the missing consumer.
    files = [p for p in files if "switch_census" not in p.parts]
    helper_scopes = Helpers()
    helper_forms, closure_params = helper_names(files, helper_scopes)
    HELPER_CALL = helper_call_re(set(helper_forms))
    sites: dict[str, list[dict]] = defaultdict(list)
    prefixes: list[tuple[str, dict]] = []
    texts: dict[Path, list[tuple[int, str, str | None]]] = {}  # file -> (line no, code, open const list)
    list_defs: dict[tuple[str, str], str] = {}  # (file, const name) -> its definition text (one line)
    for f in files:
        try:
            rel = f.relative_to(ROOT).as_posix()
            crate = f.relative_to(NATIVE).parts[0]
        except ValueError:  # a file outside the tree (tests)
            rel, crate = f.as_posix(), f.parent.parent.name
        text = f.read_text(errors="replace")
        rows: list[tuple[int, str, str | None]] = []
        list_name: str | None = None
        depth = 0
        index = 0
        closure_call: re.Pattern | None = None  # `on("name")` in a fn whose `on` reads switches
        closure_forms: tuple[str, ...] = ()
        for no, line in non_test_lines(text):
            code = line.split("//", 1)[0] if not line.lstrip().startswith("//") else ""
            if not code.strip():
                continue
            fd = FN_DEF.search(code)
            if fd:
                closure_call = None
                for entry in closure_params.get(fd.group(1), ()):
                    param, fs = entry.split("\0")
                    closure_call = re.compile(rf"\b{param}\s*\(\s*\"([a-z][a-z0-9-]*[a-z0-9])\"\s*\)")
                    closure_forms = tuple(fs.split("|"))
            if closure_call:
                for m in closure_call.finditer(code):
                    for pre in closure_forms:
                        sites[f"{pre}{m.group(1)}"].append({"file": rel, "line": no, "crate": crate, "kind": "read"})
            opened_here = False
            if list_name is None:
                cl = CONST_LIST.search(code)
                if cl and "=" in code[cl.end():]:
                    list_name = cl.group(1)
                    index = 0
                    after = code[cl.end():].split("=", 1)[1]
                    depth = after.count("[") - after.count("]")
                    list_defs[(rel, list_name)] = code
                    opened_here = True
            elif not opened_here:
                depth += code.count("[") - code.count("]")
            in_list = list_name
            rows.append((no, code, in_list))
            switch_list = bool(in_list) and in_list.endswith("SWITCHES")
            if NOOP_ARM.search(code):
                kind = "noop_arm"
            elif re.search(r"\.args?\(|Command::new", code):
                kind = "arg"  # an argument eo-app passes to another program
            else:
                kind = "list" if in_list else "read"
            for m in PREFIX_READ.finditer(code):
                if m.group(1) in ("--no-",):  # a generic form reader (`shore_ground_in`), not a family
                    continue
                prefixes.append((m.group(1), {"file": rel, "line": no, "crate": crate}))
            if kind == "list":
                body = code.split("=", 1)[1] if opened_here else code
                struct_row = bool(switch_list and re.search(r'\bflag\s*:\s*"[a-z][a-z0-9-]*[a-z0-9]"', body))
                tuples = [] if struct_row else TUPLE.findall(body)
                chunks = tuples if tuples else [body]
                for chunk in chunks:
                    carriers = [c for c in UPPER_IDENT.findall(chunk)] + [f"." + m for m in MUT_FIELD.findall(chunk)]
                    # ("feature", crate::module::set, crate::module::get).
                    # Registering the callbacks alone cannot prove the game reads the value.
                    pair = re.search(r',\s*(\w+::\w+::)\w+,\s*\1(\w+)\s*$', chunk)
                    if switch_list and pair:
                        carriers.append(pair.group(1) + pair.group(2) + "()")
                    names = [m.group(1) for m in LIT.finditer(chunk)]
                    bare = []
                    struct_flag = re.search(r'\bflag\s*:\s*"([a-z][a-z0-9-]*[a-z0-9])"', chunk) if switch_list else None
                    if struct_flag:
                        bare = [struct_flag.group(1)]
                    elif switch_list and (tuples or re.search(r"SWITCHES\s*:\s*\[&str", list_defs[(rel, in_list)])):
                        bare = [b.group(1) for b in BARE.finditer(chunk) if not b.group(1).startswith("-")]
                        if tuples:
                            bare = bare[:1] if re.match(r'\s*"[a-z]', chunk) else []
                    if not tuples:
                        # a plain list: every literal is its own entry, in order
                        for n in names:
                            sites[n].append({"file": rel, "line": no, "crate": crate, "kind": "list", "list": in_list, "index": index, "carriers": []})
                            index += 1
                        for bn in bare:
                            for form in (f"--{bn}", f"--no-{bn}"):
                                sites[form].append({"file": rel, "line": no, "crate": crate, "kind": "list", "list": in_list, "index": index, "carriers": []})
                            index += 1
                        continue
                    for n in names:
                        sites[n].append({"file": rel, "line": no, "crate": crate, "kind": "list", "list": in_list, "index": index, "carriers": carriers})
                    for bn in bare:
                        for form in (f"--{bn}", f"--no-{bn}"):
                            sites[form].append({"file": rel, "line": no, "crate": crate, "kind": "list", "list": in_list, "index": index, "carriers": carriers})
                    if names or bare:
                        index += 1
            else:
                for m in LIT.finditer(code):
                    sites[m.group(1)].append({"file": rel, "line": no, "crate": crate, "kind": kind})
            for m in HELPER_CALL.finditer(code):
                if re.search(r"\bfn\s+$", code[: m.start()]) or not helper_scopes.is_call(m.group(1), code[: m.start()], f):
                    continue
                args = _call_args(code, m.end() - 1)
                for b in BARE.finditer(args):
                    for pre in helper_forms[m.group(1)]:
                        sites[f"{pre}{b.group(1)}"].append({"file": rel, "line": no, "crate": crate, "kind": "read"})
            # Rustfmt can put the whole array on the line after the '='.
            if in_list and depth <= 0 and not (opened_here and not after.strip()):
                list_name = None
        texts[f] = rows
        if f.parts[-3:] == ("eo-render", "src", "sky.rs"):
            sky_option_sites(sites, rows, rel)
    # a prefix reader (`a.strip_prefix("--map-palette-")`) reads every name under it
    for prefix, where in prefixes:
        for name in list(sites):
            if name.startswith(prefix) and name != prefix.rstrip("-"):
                sites[name].append({**where, "kind": "read"})
    wgsl = sorted({w for f in files for w in f.parent.glob("*.wgsl")})
    resolve_carriers(sites, texts, list_defs, detail, wgsl)
    return {k: v for k, v in sorted(sites.items())}


IMPL = re.compile(r"^\s*impl(?:<[^>]*>)?\s+(?:[A-Za-z0-9_:<>]+\s+for\s+)?([A-Z][A-Za-z0-9_]*)")
# lines that only say what a parser accepts: they pass a list on without reading its switch
PARSES = re.compile(r"\.contains\(|\.chain\(|\bfor\b.+\bin\b|^\s*(?:pub(?:\([^)]*\))?\s+)?use\s|=>\s*\{\s*\}")


def functions_of(rows: list[tuple[int, str, str | None]]) -> list[dict]:
    """The fns of a file: name, the type of the `impl` around it, and the body's lines."""
    out: list[dict] = []
    open_fns: list[tuple[int, dict]] = []  # (brace depth outside it, fn)
    impls: list[tuple[int, str]] = []
    depth = 0
    pending: dict | None = None
    for _, code, in_list in rows:
        bare = re.sub(r'"(?:\\.|[^"\\])*"', '""', code)
        bare = re.sub(r"'(?:\\.|[^'\\])'", "' '", bare)
        im = IMPL.match(bare)
        if im:
            impls.append((depth, im.group(1)))
        fd = FN_DEF.search(bare)
        if fd:
            pending = {"name": fd.group(1), "type": impls[-1][1] if impls else None, "lines": []}
        for c in (pending, *(fn for _, fn in open_fns)):
            if c is not None and not in_list:
                c["lines"].append(code)
        for ch in bare:
            if ch == "{":
                if pending is not None:
                    open_fns.append((depth, pending))
                    pending = None
                depth += 1
            elif ch == "}":
                depth -= 1
                while open_fns and open_fns[-1][0] >= depth:
                    out.append(open_fns.pop()[1])
                while impls and impls[-1][0] >= depth:
                    impls.pop()
            elif ch == ";" and pending is not None and "{" not in bare:
                pending = None  # a signature without a body
    out.extend(fn for _, fn in open_fns)
    return out


def module_reads(texts: dict, list_defs: dict) -> set[tuple[str, str]]:
    """The switch lists and named on/off pairs that their module reads.

    The pattern: `pub const SWITCHES: [&str; 2]`, `accepts()` for the parsers, and a fn
    that looks for the const's entries in the command line (`SWITCHES[0]`), reached by
    `on()`. It counts only when such a fn, or a fn of its file that calls it, is named on
    a line of another file: an `on()` nobody calls reads nothing. `accepts` never counts."""
    rels = {}
    for f in texts:
        try:
            rels[f.relative_to(ROOT).as_posix()] = f
        except ValueError:
            rels[f.as_posix()] = f
    fns = {rel: functions_of(texts[f]) for rel, f in rels.items()}
    code_of = {rel: [c for _, c, in_list in texts[f] if not in_list and not re.match(r"\s*(?:pub(?:\([^)]*\))?\s+)?use\s", c)] for rel, f in rels.items()}
    imports = {rel: " ".join(c for _, c, _ in texts[f] if re.match(r"\s*(?:pub(?:\([^)]*\))?\s+)?use\s", c)) for rel, f in rels.items()}

    # a name is looked for line by line only in the files that hold it at all
    joined = {rel: "\n".join(lines) for rel, lines in code_of.items()}

    def called_elsewhere(home: str, fn: dict) -> bool:
        name, module = re.escape(fn["name"]), re.escape(module_name(home))
        if fn["type"]:
            qualified = re.compile(rf"\b{re.escape(fn['type'])}::{name}\b")
        else:
            qualified = re.compile(rf"\b{module}::{name}\b")
        imported = re.compile(rf"\b{module}::(?:{name}\b|\*|\{{[^}}]*\b{name}\b)")
        bare = re.compile(rf"(?<![.:\w])(?<!\bfn ){name}\s*\(")
        for rel in code_of:
            if rel == home or fn["name"] not in joined[rel]:
                continue
            by_import = not fn["type"] and imported.search(imports[rel])
            if qualified.search(joined[rel]) or (by_import and bare.search(joined[rel])):
                return True
        return False

    bodies = {id(fn): "\n".join(fn["lines"]) for of_file in fns.values() for fn in of_file}

    def reaches_out(home: str, first: list[dict]) -> bool:
        chain = list(first)
        for fn in chain:  # grows while it is walked
            if called_elsewhere(home, fn):
                return True
            prefix = rf"(?:\bSelf::|\bself\.|\b{re.escape(fn['type'])}::)" if fn["type"] else r"(?<![.:\w])(?<!\bfn )"
            call = re.compile(prefix + re.escape(fn["name"]) + r"\s*\(")
            for other in fns[home]:
                if other["name"] != "accepts" and other not in chain and call.search(bodies[id(other)]):
                    chain.append(other)
        return False

    # A grouped parser can store whole switch pairs in a second array.
    # Count a pair only if a reachable function actually resolves the
    # matched index. Listing the pair or accepting both forms is insufficient.
    pair_tables = defaultdict(list)
    for (home, table), declaration in list_defs.items():
        if not re.search(r":\s*\[\s*\[&str;\s*2\]", declaration):
            continue
        for _, line, parent in texts[rels[home]]:
            if parent == table:
                for pair in re.findall(r"\b([A-Z][A-Z0-9_]*_SWITCHES)\b", line):
                    pair_tables[pair].append((home, table))
    def chooses(body: str, pair: str) -> bool:
        prefix = rf"\b{re.escape(pair)}"
        return bool(re.search(prefix + r"\.contains\(", body)
                    and re.search(r"==\s*" + prefix + r"\[0\]", body))

    unique = Counter(name for _, name in list_defs)
    read: set[tuple[str, str]] = set()
    for rel, name in list_defs:
        if not name.endswith("SWITCHES"):
            # A module can own several pairs. Require an actual choice
            # between the two forms, either here or in a local resolver.
            if not re.search(r":\s*\[\s*&str\s*;\s*2\s*\]", list_defs[(rel, name)]):
                continue

            readers = [fn for fn in fns[rel] if fn["name"] != "accepts" and chooses(bodies[id(fn)], name)]
            for helper in fns[rel]:
                body = bodies[id(helper)]
                param = re.search(r"\b(\w+)\s*:\s*(&?)\s*\[\s*&str\s*;\s*2\s*\]\s*,?\s*\)",
                                  body.partition("{")[0])
                if helper["name"] == "accepts" or not param or not chooses(body, param.group(1)):
                    continue
                # Rust accepts the pair by value or by reference. Match the
                # corresponding final argument inside this local call only.
                call = re.compile(rf"(?<![.:\w])(?:self::)?{re.escape(helper['name'])}\s*\(")
                arg = re.compile(rf",\s*{param.group(2)}\s*{re.escape(name)}\s*,?\s*$")
                readers.extend(fn for fn in fns[rel] if fn["name"] != "accepts" and any(
                    arg.search(_call_args(bodies[id(fn)], m.end() - 1))
                    for m in call.finditer(bodies[id(fn)])))
            if readers and reaches_out(rel, readers):
                read.add((rel, name))
            continue
        if unique[name] == 1:
            for home, table in pair_tables[name]:
                lookup = re.compile(rf"\b{table}\.iter\(\)\.position\(")
                value = re.compile(rf"\b{table}\[\w+\]\[0\]")
                readers = [fn for fn in fns[home] if fn["name"] != "accepts"
                           and lookup.search(bodies[id(fn)]) and value.search(bodies[id(fn)])]
                if readers and reaches_out(home, readers):
                    read.add((rel, name))
                    break
        own = re.compile(rf"\b{name}\b")
        away = re.compile(rf"\b{re.escape(module_name(rel))}::{name}\b")
        for home, of_file in fns.items():
            if name not in joined[home]:
                continue
            readers = [
                fn for fn in of_file
                if fn["name"] != "accepts"
                and (own.search(bodies[id(fn)]) if home == rel
                     else away.search(bodies[id(fn)]) and any(away.search(c) and not PARSES.search(c) for c in fn["lines"]))
            ]
            if readers and reaches_out(home, readers):
                read.add((rel, name))
                break
    return read


def sky_option_sites(sites: dict, rows: list, rel: str) -> None:
    """eo-app/build.rs emits both forms for every public bool in SkyOptions.

    A generated setter is registration. Require a consumer of the field in
    the renderer before crediting it as read, just as for a hand-written list.
    """
    inside = False
    for no, code, _ in rows:
        if not inside:
            inside = code.strip() == "pub struct SkyOptions {"
            continue
        if code.startswith("}"):
            return
        match = re.fullmatch(r"\s*pub (\w+)\s*:\s*bool,?\s*", code)
        if match:
            field = match.group(1)
            name = "contact-shadows" if field == "contact" else field.replace("_", "-")
            for prefix in ("--", "--no-"):
                sites[prefix + name].append({"file": rel, "line": no, "crate": "eo-render",
                    "kind": "list", "list": "SkyOptions", "carriers": ["." + field]})


def resolve_carriers(sites: dict, texts: dict, list_defs: dict, detail: dict | None, wgsl: list[Path] | None = None) -> None:
    """Mark each list site `via`: "carrier" (its bit or field is named where it acts),
    "index" (its list is walked by position, carrier not named), or None."""
    # one pass over the lines outside every const list: which constants and fields act
    used_const: set[str] = set()
    used_field: set[str] = set()
    sky_reads: set[str] = set()
    getters = {v[:-2] for ss in sites.values() for site in ss
               for v in site.get("carriers", []) if v.endswith("()")}
    called: set[str] = set()
    in_crate: dict[str, set[tuple[str, str]]] = defaultdict(set)
    for name in getters:
        crate, module, fn = name.split("::")
        in_crate[crate.replace("_", "-")].add((module, fn))
    walk_lines: list[tuple[Path, str]] = []
    for f, rows in texts.items():
        owner = next((part for part in f.parts if part in in_crate), None)
        if owner:
            source = "\n".join(code for _, code, table in rows if not table)
            for module, fn in in_crate[owner]:
                bare = f.stem == module and re.search(rf"(?<![.:\w])(?<!\bfn ){fn}\s*\(\s*\)", source)
                if bare or re.search(rf"\b{module}::{fn}\s*\(\s*\)", source):
                    called.add(f"{owner.replace('-', '_')}::{module}::{fn}()")
        for _, code, in_list in rows:
            if in_list:
                continue
            # a constant's own definition, or another constant built from it (`ALL = A | B`), is
            # not a read: a mask of every bit says nothing about any one switch
            if not CONST_DEF.search(re.sub(r'"(?:\\.|[^"\\])*"', '""', code)):
                used_const.update(UPPER_IDENT.findall(code))
            used_field.update(m.group(1) for m in re.finditer(r"\.([a-z_][a-z0-9_]*)\b(?!\s*[(:<])", code))
            if "eo-render" in f.parts:
                sky_reads.update(re.findall(r"\.([a-z_][a-z0-9_]*)\b(?!\s*(?:[(:]|=(?!=)))", code))
            if ".enumerate(" in code or ".zip(" in code:
                walk_lines.append((f, code))

    # lists walked by position: `LIST.iter().enumerate()`, `LIST.iter().zip(BITS)`
    by_name: dict[str, list[tuple[str, str]]] = defaultdict(list)
    for (rel, name) in list_defs:
        by_name[name].append((rel, name))
    walked: dict[tuple[str, str], list[str] | None] = {}
    use = re.compile(r"(?:\b([a-z_][a-z0-9_]*)::)?\b([A-Z][A-Z0-9_]*)\s*\.iter\(\)\s*\.(zip|enumerate)\(\s*(?:[a-z_:]*::)?([A-Z][A-Z0-9_]*)?")
    for f, code in walk_lines:
        for m in use.finditer(code):
            for rel, name in by_name.get(m.group(2), []):
                stem = Path(rel).stem
                if not (f.as_posix().endswith(rel) or m.group(1) == stem):
                    continue
                if m.group(3) == "zip" and m.group(4):
                    walked[(rel, name)] = next((_ident_list(t) for (r2, n2), t in list_defs.items() if n2 == m.group(4) and r2 == rel), None)
                else:
                    walked.setdefault((rel, name), None)

    # A bit a shader tests by its number: `wg_gg2(64u)`. Bit spaces collide (eo-water's
    # PPR_DASH and eo-render's FEAT_FOAM_LACE are both 8192), so a shader's test function counts
    # for a Rust file's bits only when it takes at least three bits and every one of them is the
    # value of a constant that file defines (`wg_gg2`'s 1..128 are eo-water switches.rs's parts;
    # `wv_feat` also takes 16384, which that file does not hold).
    const_value: dict[str, list[tuple[str, int]]] = defaultdict(list)
    space: dict[str, set[int]] = defaultdict(set)
    num_def = re.compile(r"\b(?:const|static)\s+([A-Z][A-Z0-9_]*)\s*:\s*[ui]\d+\s*=\s*(0x[0-9a-fA-F_]+|\d[\d_]*|1\s*<<\s*\d+)\s*;")
    for f, rows in texts.items():
        for _, code, _ in rows:
            m = num_def.search(code)
            if m:
                v = m.group(2).replace("_", "")
                v = 1 << int(v.split("<<")[1]) if "<<" in v else int(v, 0)
                const_value[m.group(1)].append((f.as_posix(), v))
                space[f.as_posix()].add(v)
    shader_tests: dict[str, set[int]] = defaultdict(set)
    for w in wgsl or []:
        for m in re.finditer(r"\b([a-z_][a-z0-9_]*)\(\s*(\d+)u\s*\)", w.read_text(errors="replace")):
            shader_tests[m.group(1)].add(int(m.group(2)))
    shader_tests = {k: v for k, v in shader_tests.items() if len(v) >= 3}

    def const_used(c: str) -> bool:
        if c in used_const:
            return True
        return any(v in args and args <= space[f] for f, v in const_value.get(c, []) for args in shader_tests.values())

    def field_used(fd: str) -> bool:
        return fd in used_field

    # Index constants in the same file (`pub const SOURCE_LIGHTING: usize = 4;` beside `LIGHT_SWITCHES`):
    # a struct-row switch table carries its row `i` through the `usize` constant equal to `i`.
    index_consts: dict[tuple[str, int], list[str]] = defaultdict(list)
    idx_def = re.compile(r"\b(?:pub\s+)?const\s+([A-Z][A-Z0-9_]*)\s*:\s*usize\s*=\s*(\d+)\s*;")
    for f, rows in texts.items():
        try:
            frel = f.relative_to(ROOT).as_posix()
        except ValueError:
            frel = f.as_posix()
        for _, code, in_list in rows:
            if in_list:
                continue
            im = idx_def.search(code)
            if im:
                index_consts[(frel, int(im.group(2)))].append(im.group(1))

    by_module = module_reads(texts, list_defs)

    for name, ss in sites.items():
        for s in ss:
            if s.get("kind") != "list":
                continue
            carriers = list(s.get("carriers") or [])
            key = (s["file"], s.get("list"))
            via = None
            if key in walked:
                bits = walked[key]
                if bits and s["index"] < len(bits):
                    carriers.append(bits[s["index"]])
                else:
                    via = "index"
            if not carriers and (s["file"], s["index"]) in index_consts:
                carriers.extend(index_consts[(s["file"], s["index"])])
            if s.get("list") == "SkyOptions":
                if carriers[0][1:] in sky_reads:
                    via = "carrier"
            elif any(c in called or (field_used(c[1:]) if c.startswith(".") else const_used(c)) for c in carriers):
                via = "carrier"
            if via is None and key in by_module:
                via = "module"
            s["via"] = via
            if detail is not None:
                detail.setdefault(name, []).append({"list": s.get("list"), "file": s["file"], "carriers": carriers, "via": via})


def feature_of(name: str) -> str:
    return name[len("--no-"):] if name.startswith("--no-") else name[2:]


def stream_of(feature: str, crates: list[str]) -> tuple[str, str]:
    for stream, pat in NAME_STREAM_RES:
        if pat.search(feature):
            return stream, "name"
    for c in crates:
        if c in CRATE_STREAMS:
            return CRATE_STREAMS[c], "crate"
    return "EN", "fallback"


def blame_dates(sites: dict[str, list[dict]]) -> dict[tuple[str, int], tuple[str, str]]:
    """(file, line) -> (author date, short commit) from git blame, one call per file."""
    by_file: dict[str, set[int]] = defaultdict(set)
    for ss in sites.values():
        for s in ss:
            by_file[s["file"]].add(s["line"])
    out: dict[tuple[str, int], tuple[str, str]] = {}
    for f, lines in by_file.items():
        args = ["blame", "--line-porcelain"]
        for ln in sorted(lines):
            args += ["-L", f"{ln},{ln}"]
        try:
            text = git(*args, "--", f)
        except subprocess.CalledProcessError:
            continue
        commit = None
        final_line = None
        for row in text.splitlines():
            m = re.match(r"^([0-9a-f]{40}) \d+ (\d+)", row)
            if m:
                commit, final_line = m.group(1), int(m.group(2))
            elif row.startswith("author-time ") and commit is not None:
                ts = int(row.split()[1])
                day = _dt.datetime.fromtimestamp(ts, _dt.timezone.utc).date().isoformat()
                out[(f, final_line)] = (day, commit[:8])
    return out


def check_editor_backend(launch: dict) -> None:
    """Check the native socket backend before comparing or writing the shared registry."""
    unix = os.name == "posix"
    for name, profile in launch["profiles"].items():
        if "--play" not in profile.get("arguments", ()):
            continue
        resolved = profile["resolved"]
        for key in ("live-editor", "hot-reload"):
            if resolved.get(key) is not unix:
                raise SystemExit(f"launch.profiles.{name}.resolved.{key} expected {unix}, got {resolved.get(key)!r}")
            # The checked-in registry uses the Unix values. Raw requests, including
            # inspect and the live game, always report the actual native values.
            resolved[key] = True


def run_census(eo_app: CensusSource, names: list[str]) -> dict:
    census = census_request(eo_app, "\n".join(names) + "\n")
    check_editor_backend(census["launch"])
    return census


def census_request(eo_app: CensusSource, request: str, *, cwd: Path | None = None) -> dict:
    with tempfile.TemporaryDirectory() as tmp:
        inp = Path(tmp) / "names.txt"
        out = Path(tmp) / "census.json"
        inp.write_text(request)
        # The same fresh profile on a developer host and a headless runner.
        env = {key: value for key, value in os.environ.items() if not key.startswith("EO_")}
        env.update(EO_UI_SETTINGS=str(Path(tmp) / "settings.json"), EO_RUN_CLASS="free")
        if eo_app == "parser-tests":
            env.update(EO_TEST_SWITCH_CENSUS=str(inp.resolve()), EO_TEST_SWITCH_CWD=str(Path.cwd()))
            cmd = ["cargo", "test", "--release", "-p", "eo-app", "--bin", "eo-app",
                   "switch_census::tests::offline_parser_census", "--", "--exact", "--test-threads=1"]
            r = subprocess.run(cmd, cwd=NATIVE, capture_output=True, text=True, env=env)
        else:
            cmd = [str(eo_app), "--switch-census", str(inp), str(out)]
            if RUN_EO.exists():
                cmd = [str(RUN_EO), *cmd]
            r = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True, env=env)
        if r.returncode != 0 or not out.exists():
            sys.exit(f"switch census failed ({r.returncode}): {r.stderr[-2000:]} {r.stdout[-2000:]}")
        return json.loads(out.read_text(encoding="utf-8"))


def check_package_profiles(binary: Path) -> None:
    """Compare each platform's extracted game with the same committed launch data."""
    expected = json.loads((OUT_DIR / "switches.json").read_text(encoding="utf-8"))["launch"]
    binary = binary.resolve()
    # An empty name list asks the game to resolve every fresh profile without
    # starting a renderer, a network connection or an optional service.
    actual = census_request(binary, "", cwd=binary.parent)["launch"]
    check_editor_backend(actual)

    def check(want, got, path):
        if isinstance(want, dict) and isinstance(got, dict):
            for key in sorted(want.keys() | got.keys()):
                if key not in want or key not in got:
                    raise SystemExit(f"packaged game has {'lost' if key in want else 'added'} {path}.{key}")
                check(want[key], got[key], f"{path}.{key}")
        elif type(want) is not type(got) or want != got:
            raise SystemExit(f"packaged game differs at {path}, expected {want!r}, got {got!r}")

    check(expected, actual, "launch")
    print(f"Verified {len(actual['profiles'])} launch profiles in {binary.name}")


def doc_names() -> dict[str, list[str]]:
    """Switch names the eo-app docs name: native/README.md and the root README."""
    out: dict[str, list[str]] = defaultdict(list)
    for doc in (NATIVE / "README.md", ROOT / "README.md"):
        if not doc.exists():
            continue
        for no, line in enumerate(doc.read_text(errors="replace").splitlines(), 1):
            for m in re.finditer(r"`(--[a-z0-9][a-z0-9-]*[a-z0-9])(?=[`\s])", line):
                out[m.group(1)].append(f"{doc.relative_to(ROOT).as_posix()}:{no}")
    return out


PARSERS = ("main", "main_play_look", "play", "net", "ui")


def accepted(c: dict | None) -> bool | None:
    if not c:
        return None
    if "skipped" in c:
        return True
    return any(c[k]["verdict"] in ("accepted", "error") for k in PARSERS if k in c)


def recorded_census(reg: dict) -> dict:
    """The census the tracked registry records, in `--switch-census`'s shape (for `check`)."""
    names, play_look = [], []
    for r in reg.get("switches", []):
        for n, v in (r.get("parser") or {}).items():
            if v is None:
                continue
            names.append({"name": n, "skipped": "ends the process"} if v == {} else {"name": n, **{k: {"verdict": x} for k, x in v.items()}})
            if n == r.get("on") and "argument" in r:
                names[-1]["argument"] = r["argument"]
        if r.get("play_look_default") is not None:
            play_look.append({"on": r["on"] or r["off"], "off": r["off"] or r["on"], "on_in_play_look": r["play_look_default"] == "on"})
    for d in reg.get("documented", []):
        if d.get("parser") is not None:
            names.append({"name": d["name"], **{k: {"verdict": x} for k, x in d["parser"].items()}})
    return {"names": names, "play_look_defaults": play_look, "launch": reg.get("launch")}


def uncommitted_sources() -> list[str]:
    """Crate sources with changes no commit holds (tracked or not)."""
    out = git("status", "--porcelain", "--", "native")
    return [ln[3:] for ln in out.splitlines() if re.match(r"native/eo-[^/]+/src/.*\.rs$", ln[3:])]


def build(eo_app: CensusSource | None, files: list[Path] | None = None, census: dict | None = None, old: dict | None = None) -> tuple[dict, str]:
    """The registry and the census page. `old` is the tracked registry: its rows keep their
    `added` and `added_commit`. With files given (tests), no git and no README is read."""
    sites = scan(files)
    docs = doc_names() if files is None else {}
    names = sorted(set(sites) | set(docs))
    if census is None and eo_app:
        census = run_census(eo_app, names)
    verdicts = {r["name"]: r for r in census["names"]} if census else {}
    play_look = {}
    if census:
        for row in census["play_look_defaults"]:
            play_look[row["on"]] = row["on_in_play_look"]
            play_look[row["off"]] = row["on_in_play_look"]
    kept = {r["feature"]: r for r in (old or {}).get("switches", []) if r.get("added") and (r.get("added_commit") or "0").strip("0")}

    feats: dict[str, dict] = {}
    for name in sorted(set(sites)):
        f = feature_of(name)
        feats.setdefault(f, {"feature": f, "on": None, "off": None, "sites": []})
        feats[f]["off" if name.startswith("--no-") else "on"] = name
        for s in sites[name]:
            feats[f]["sites"].append({**s, "form": name})
    new = [f for f in feats if f not in kept]
    if files is None and new:
        dates = blame_dates({f: feats[f]["sites"] for f in new})
    else:
        dates = {}

    rows = []
    census_rows = {"refused": [], "other_program": [], "accepted_unread": [], "read_by_index": [], "documented_refused": []}
    for f, row in sorted(feats.items()):
        crates = sorted({s["crate"] for s in row["sites"]})
        stream, by = stream_of(f, crates)
        forms = [n for n in (row["on"], row["off"]) if n]
        reads = [s for s in row["sites"] if s["kind"] == "read"]
        carried = [s for s in row["sites"] if s["kind"] == "list" and s.get("via") == "carrier"]
        by_module = [s for s in row["sites"] if s["kind"] == "list" and s.get("via") == "module"]
        indexed = [s for s in row["sites"] if s["kind"] == "list" and s.get("via") == "index"]
        read_by = "direct" if reads else "carrier" if carried else "module" if by_module else "index" if indexed else None
        acc = {n: accepted(verdicts.get(n)) for n in forms}
        if f in kept:
            added, added_commit = kept[f]["added"], kept[f].get("added_commit")
        else:
            when = [dates[(s["file"], s["line"])] for s in row["sites"] if (s["file"], s["line"]) in dates]
            when = [w for w in when if w[1] != "00000000"]  # git blame's mark for an uncommitted line
            added, added_commit = min(when) if when else (None, None)
        form = "both" if row["on"] and row["off"] else ("kill" if row["off"] else "opt-in")
        pl = next((play_look[n] for n in forms if n in play_look), None)
        entry = {
            "feature": f,
            "on": row["on"],
            "off": row["off"],
            "form": form,
            "stream": stream,
            "stream_by": by,
            "crates": crates,
            "files": sorted({s["file"] for s in row["sites"]}),
            "read": read_by in ("direct", "carrier", "module"),
            "read_by": read_by,
            "play_look_default": None if pl is None else ("on" if pl else "off"),
            "added": added,
            "added_commit": added_commit,
            "parser": {n: (None if not verdicts.get(n) else {k: verdicts[n][k]["verdict"] for k in PARSERS if k in verdicts[n]}) for n in forms},
        }
        if argument := verdicts.get(row["on"], {}).get("argument"):
            entry["argument"] = argument
        status = []
        if census:
            if all(v is False for v in acc.values()):
                if set(forms) <= INTERCEPTS:
                    status.append("mode")
                elif set(crates) <= OTHER_BINARIES or set(forms) <= OTHER_PROGRAM_NAMES or all(x["kind"] == "arg" for x in row["sites"]):
                    status.append("other_program")
                    census_rows["other_program"].append(entry)
                else:
                    status.append("refused")
                    census_rows["refused"].append(entry)
            elif read_by == "index":
                status.append("read_by_index")
                census_rows["read_by_index"].append(entry)
            elif read_by is None:
                status.append("accepted_unread")
                census_rows["accepted_unread"].append(entry)
        entry["status"] = status
        rows.append(entry)

    documented = []
    for name, where in sorted(docs.items()):
        if name in sites:
            continue
        v = verdicts.get(name)
        # the documents that name it, never their line numbers (any edit above would move them)
        documented.append({"name": name, "docs": sorted({w.split(":")[0] for w in where}), "parser": None if not v else {k: v[k]["verdict"] for k in PARSERS if k in v}})
    if census:
        for name, where in sorted(docs.items()):
            v = verdicts.get(name)
            if v and accepted(v) is False and name not in INTERCEPTS and name not in OTHER_PROGRAM_NAMES:
                census_rows["documented_refused"].append({"name": name, "docs": sorted({w.split(":")[0] for w in where}), "in_code": name in sites})

    reg = {
        "generated_by": "native/tools/switch_registry.py build",
        "census_ran": bool(census),
        "rule": RULE,
        "note": "Generated from committed code. added records the oldest non-test line when a row is first written. stream_by estimates a family by name or crate. play_look_default records the play-look rule alone. launch lists the arguments supplied, the defaults inserted and the settings read back from each fresh profile. An absent value is unknown. Only runtime observations establish a visible effect. documented lists names found only in guides.",
        "launch": census.get("launch") if census else None,
        "counts": {
            "features": len(rows),
            "names": sum(1 for r in rows for n in (r["on"], r["off"]) if n),
            "kill_only": sum(r["form"] == "kill" for r in rows),
            "opt_in_only": sum(r["form"] == "opt-in" for r in rows),
            "both_forms": sum(r["form"] == "both" for r in rows),
            "play_look_on": sum(r["play_look_default"] == "on" for r in rows),
            "refused": len(census_rows["refused"]),
            "other_program": len(census_rows["other_program"]),
            "accepted_unread": len(census_rows["accepted_unread"]),
            "read_by_index": len(census_rows["read_by_index"]),
            "documented_refused": len(census_rows["documented_refused"]),
        },
        "by_stream": {s: sum(r["stream"] == s for r in rows) for s in sorted({r["stream"] for r in rows})},
        "census": {k: sorted(e.get("feature") or e["name"] for e in census_rows[k]) for k in RATCHET},
        "switches": rows,
        "documented": documented,
    }
    return reg, census_md(reg, census_rows)


def census_md(reg: dict, c: dict) -> str:
    def first_file(e):
        return e["files"][0] if e["files"] else ""

    out = [
        "# Inert switch census (static, plan QA12)",
        "",
        "Generated by `native/tools/switch_registry.py build`; `check` fails when it is stale. Do not edit by hand.",
        "",
        f"{reg['counts']['features']} features, {reg['counts']['names']} names. "
        f"Refused by every eo-app parser: {len(c['refused'])} (and {len(c['other_program'])} that belong to another program). Taken but read by nothing: {len(c['accepted_unread'])}. "
        f"Read only by position in a list (not proven): {len(c['read_by_index'])}. "
        f"Named in a README and refused: {len(c['documented_refused'])}.",
        "",
        "A refused switch's code cannot be reached from eo-app's command line (it may serve another binary: the crates are listed). "
        "A switch taken and read by nothing changes nothing: no line outside a parser's no-op arm and the const lists names it, and no list row ties it to a bit or field that some line reads. "
        "A name in a const list is what a parser accepts, not a read. Each is to be checked by a matched on/off pair, the dynamic half of QA12. "
        "These lists only shrink: `check --base REV` fails when a name joins one (see `rule`).",
        "",
        "## Refused by every parser",
        "",
        "| Feature | Forms | Crates | First file |",
        "| --- | --- | --- | --- |",
    ]
    for e in c["refused"]:
        out.append(f"| {e['feature']} | {' '.join(n for n in (e['on'], e['off']) if n)} | {', '.join(e['crates'])} | `{first_file(e)}` |")
    out += ["", "## Another program's argument", "", "Names only `eo-server` or `eo-hot` reads, or eo-app passes to another program. Not eo-app switches.", "",
            "| Feature | Forms | First file |", "| --- | --- | --- |"]
    for e in c["other_program"]:
        out.append(f"| {e['feature']} | {' '.join(n for n in (e['on'], e['off']) if n)} | `{first_file(e)}` |")
    out += ["", "## Taken but read by nothing", "", "| Feature | Forms | First file |", "| --- | --- | --- |"]
    for e in c["accepted_unread"]:
        out.append(f"| {e['feature']} | {' '.join(n for n in (e['on'], e['off']) if n)} | `{first_file(e)}` |")
    out += ["", "## Read only by position in a list", "", "The list is walked by index (`.iter().enumerate()`) and no row names the bit it sets, so the read is not proven.", "",
            "| Feature | Forms | First file |", "| --- | --- | --- |"]
    for e in c["read_by_index"]:
        out.append(f"| {e['feature']} | {' '.join(n for n in (e['on'], e['off']) if n)} | `{first_file(e)}` |")
    out += ["", "## Named in a README and refused", "", "| Name | Where | In code |", "| --- | --- | --- |"]
    for e in c["documented_refused"]:
        out.append(f"| `{e['name']}` | {', '.join(e['docs'])} | {'yes' if e['in_code'] else 'no'} |")
    return "\n".join(out) + "\n"


def default_eo_app() -> Path:
    return NATIVE / "target" / "release" / "eo-app"


def is_shallow() -> bool:
    return git("rev-parse", "--is-shallow-repository").strip() == "true"


def commit_exists(c: str) -> bool:
    return subprocess.run(["git", "cat-file", "-e", f"{c}^{{commit}}"], cwd=ROOT, capture_output=True).returncode == 0


def compare(old: dict, reg: dict, old_md: str | None = None, md: str | None = None) -> list[str]:
    """What differs between the tracked registry and a fresh build, row by row."""
    errs = []
    if old.get("launch") != reg.get("launch"):
        errs.append("Launch profiles differ from the engine. Check settings and overrides before regenerating.")
    a = {r["feature"]: r for r in old.get("switches", [])}
    b = {r["feature"]: r for r in reg["switches"]}
    for f in sorted(set(b) - set(a)):
        errs.append(f"{f}: named in code ({', '.join(b[f]['files'][:2])}) and not in the registry")
    for f in sorted(set(a) - set(b)):
        errs.append(f"{f}: in the registry and named by no code")
    for f in sorted(set(a) & set(b)):
        if "argument" in a[f] and "argument" not in b[f]:
            errs.append(f"{f}: missing argument example")
        for k in b[f]:
            if a[f].get(k) != b[f][k]:
                errs.append(f"{f}: {k} recorded {a[f].get(k)!r}, now {b[f][k]!r}")
    for k in ("counts", "by_stream", "documented", "census", "rule"):
        if old.get(k) != reg.get(k):
            errs.append(f"{k} recorded {old.get(k)!r}, now {reg.get(k)!r}")
    if old_md is not None and old_md != md:
        errs.append("inert-census.md differs from a fresh build")
    return errs


def ratchet(old: dict, base: dict | None) -> tuple[list[str], str | None]:
    """Names that joined a census list since `base` (the registry at another commit)."""
    if base is None:
        return [], "no registry at the base commit: nothing to compare"
    if base.get("rule") != old.get("rule"):
        return [], f"the base registry was written under rule {base.get('rule')}, this one under {old.get('rule')}: the census lists are not compared"
    errs = []
    for k in RATCHET:
        grown = sorted(set(old.get("census", {}).get(k, [])) - set(base.get("census", {}).get(k, [])))
        for n in grown:
            errs.append(f"{n}: joined the census list {k} (it may only shrink; wire the switch to its code, or remove it)")
    return errs, None


def player_feature(row):
    """A public mode accepts the switch or a verified example with its value."""
    modes = ("play", "main_play_look", "net", "ui")
    argument = row.get("argument", {})
    return any(mode in argument.get("modes", ()) for mode in modes) or any(
               verdict.get(mode) == "accepted"
               for verdict in row["parser"].values() if verdict
               for mode in modes)


def launch_changes(base, current):
    """Show what changed, including profile overrides that leave the parser intact."""
    changed = defaultdict(set)
    before = {r["feature"]: r for r in base["switches"] if player_feature(r)}
    after = {r["feature"]: r for r in current["switches"] if player_feature(r)}
    for name in before.keys() ^ after.keys():
        changed[name].add("introduced" if name in after else "retired")
    for name in before.keys() & after.keys():
        if before[name].get("argument") != after[name].get("argument"):
            changed[name].add("argument")
        for key in ("play_look_default", "off", "on", "read"):
            if before[name][key] != after[name][key]:
                changed[name].add(key)
    old, new = base.get("launch"), current.get("launch")
    if old:
        if not new or old["profiles"].keys() - new["profiles"].keys():
            raise ValueError("A recorded launch profile disappeared")
        for key in ("prerequisites", "requires_any", "excluded_by", "implied_by", "mode_requirements", "aliases"):
            prior, latest = old.get(key, {}), new.get(key, {})
            for name in prior.keys() | latest.keys():
                if prior.get(name) != latest.get(name):
                    changed[name].add(key)
        # Older registries predate the distinction between storing a request
        # and having an active renderer or simulation consumer.
        a, b = old.get("inactive", {}), new.get("inactive", {})
        for name in a.keys() | b.keys():
            if a.get(name) != b.get(name):
                changed[name].add("inactive")
        for mode, a in old["profiles"].items():
            b = new["profiles"][mode]
            if (a["quality"], a["arguments"]) != (b["quality"], b["arguments"]):
                changed["quality"].add(mode)
            for name in a["resolved"].keys() | b["resolved"].keys():
                if a["resolved"].get(name) != b["resolved"].get(name):
                    changed[name].add(mode)
            for flag in set(a["inserted"]) ^ set(b["inserted"]):
                if flag.startswith("--"):
                    changed[feature_of(flag)].add(mode)
    return changed


def decisions(groups):
    """A review can cover related controls that share an owner and behavior test."""
    rows = {}
    for group in groups:
        entry = {k: v for k, v in group.items() if k != "features"}
        for name in group["features"]:
            if name in rows:
                raise ValueError(f"Duplicate shipping decision for {name}")
            rows[name] = entry
    return rows


def active_tests(source: Path) -> set[str]:
    """Skip examples, comments and ignored functions on either side of #[test]."""
    code = rust_structure(source.read_text())
    names = set()
    for attributes, name in re.findall(r"((?:#\[[^]]+\]\s*)+)fn\s+(\w+)\s*\(", code):
        if "#[test]" in attributes and not re.search(r"#\[ignore\b", attributes):
            names.add(name)
    return names


def review_errors(base, current, old_groups, groups, root=ROOT):
    if not base:
        return []
    old, new = decisions(old_groups), decisions(groups)
    errors = []
    rows = {r["feature"]: r for r in current["switches"]}
    changes = launch_changes(base, current)
    tests = {}
    # Recheck standing decisions too. A later patch can remove a behavior
    # test without changing a single switch or touching this registry.
    for name in sorted(changes.keys() | new.keys()):
        why = ", ".join(sorted(changes.get(name, ())))
        decision = new.get(name)
        if not decision or (why and old.get(name) == decision):
            errors.append(f"{name} ({why}) needs a current shipping decision and behavior test in decisions.json")
            continue
        status = decision.get("decision")
        if status not in ("normal", "conditional", "optional", "experimental", "retired"):
            errors.append(f"{name} has no shipping decision")
        absent = name not in rows or not player_feature(rows[name])
        if absent != (status == "retired") and name != "quality":
            errors.append(f"{name} retirement disagrees with the parser census")
        if status == "normal" and name != "quality":
            play = current.get("launch", {}).get("profiles", {}).get("play", {})
            if play.get("resolved", {}).get(name) is not True:
                errors.append(f"{name} needs a positive resolved value in fresh play to ship as normal")
        if status in ("experimental", "conditional", "retired") and not decision.get("condition", "").strip():
            errors.append(f"{name} needs its enabling condition or migration")
        owner = decision.get("owner", "")
        if not re.fullmatch(r"eo-[a-z0-9-]+", owner) or not (root / "native" / owner / "Cargo.toml").is_file():
            errors.append(f"{name} needs an owning crate")
        if status in ("normal", "conditional", "optional") and not rows.get(name, {}).get("read"):
            errors.append(f"{name} has no engine reader")
        if not decision.get("reason", "").strip():
            errors.append(f"{name} needs a reason for the change")
        path, _, test = decision.get("test", "").partition("#")
        source = (root / path).resolve()
        if source not in tests:
            valid = source.is_relative_to(root / "native") and source.suffix == ".rs" and source.is_file()
            tests[source] = active_tests(source) if valid else set()
        if test not in tests[source]:
            errors.append(f"{name} needs a Rust behavior test at native/...rs#function")
    for name in old.keys() - new.keys():
        errors.append(f"{name} lost its shipping decision")
    return errors


def registry_at(rev: str, out_dir: Path, file="switches.json") -> dict | None:
    rel = (out_dir / file).resolve().relative_to(ROOT).as_posix()
    r = subprocess.run(["git", "show", f"{rev}:{rel}"], cwd=ROOT, capture_output=True, text=True)
    return json.loads(r.stdout) if r.returncode == 0 else None


def check(out_dir: Path, eo_app: CensusSource | None) -> list[str]:
    old = json.loads((out_dir / "switches.json").read_text())
    census = run_census(eo_app, sorted({n for r in old["switches"] for n in (r["on"], r["off"]) if n} | {d["name"] for d in old.get("documented", [])})) if eo_app else recorded_census(old)
    reg, md = build(None, census=census, old=old)
    old_md = (out_dir / "inert-census.md").read_text() if (out_dir / "inert-census.md").exists() else ""
    errs = compare(old, reg, old_md, md)
    for r in old["switches"]:
        if not r.get("added"):
            errs.append(f"{r['feature']}: no added date (built from uncommitted code?)")
    if not is_shallow():
        for c in sorted({r["added_commit"] for r in old["switches"] if r.get("added_commit")}):
            if not commit_exists(c):
                errs.append(f"added_commit {c} is not a commit of this repository")
    return errs


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["scan", "build", "check", "inspect"])
    source = ap.add_mutually_exclusive_group()
    source.add_argument("--eo-app", type=Path, default=default_eo_app())
    source.add_argument("--parser-tests", action="store_true", help="use the release parser test with no game launch")
    ap.add_argument("--census", action="store_true", help="check: also ask a built eo-app about every name")
    ap.add_argument("--out", type=Path, default=OUT_DIR)
    ap.add_argument("--base", help="check: fail when a name joined a census list since this commit")
    words = sys.argv[1:] if argv is None else argv
    split = words.index("--") if "--" in words else len(words)
    a = ap.parse_args(words[:split])
    if a.parser_tests:
        if a.cmd == "scan":
            ap.error("scan uses source files only")
        a.census = True
        a.eo_app = "parser-tests"
    if a.cmd == "inspect":
        if split == len(words):
            ap.error("put the launch arguments after -- (example: inspect -- --play)")
        if not a.parser_tests and not a.eo_app.exists():
            sys.exit(f"no eo-app at {a.eo_app}: build it first (cargo build --release)")
        data = census_request(a.eo_app, json.dumps({"launch": words[split + 1:]}))
        if "resolved" not in data or "controls" not in data:
            sys.exit("this eo-app does not support a launch query, rebuild it first")
        print(json.dumps(data, indent=2))
        return 0
    if split < len(words):
        ap.error("only inspect accepts launch arguments")
    if a.cmd == "scan":
        sites = scan()
        print(json.dumps({"names": len(sites), "features": len({feature_of(n) for n in sites})}, indent=1))
        return 0
    if a.cmd == "check":
        if a.census and not a.parser_tests and not a.eo_app.exists():
            sys.exit(f"no eo-app at {a.eo_app}: build it first (cargo build --release)")
        errs = check(a.out, a.eo_app if a.census else None)
        if a.base:
            current = json.loads((a.out / "switches.json").read_text())
            baseline = registry_at(a.base, a.out)
            grown, note = ratchet(current, baseline)
            if note:
                print(f"census ratchet: {note}")
            errs += grown
            prior = registry_at(a.base, a.out, "decisions.json") or []
            reviews = a.out / "decisions.json"
            errs += review_errors(baseline, current, prior, json.loads(reviews.read_text()) if reviews.exists() else [])
        for e in errs[:60]:
            print(e, file=sys.stderr)
        if errs:
            print(f"registry stale: {len(errs)} differences; commit the code, then run switch_registry.py build", file=sys.stderr)
            return 1
        label = "release parser test" if a.parser_tests else "parser verdicts asked of eo-app" if a.census else "static; parser verdicts as recorded"
        print(f"registry fresh ({label})")
        return 0
    dirty = uncommitted_sources()
    if dirty:
        sys.exit(f"uncommitted crate sources ({len(dirty)}, first {dirty[0]}): commit them first, so the registry describes a commit")
    if not a.parser_tests and not a.eo_app.exists():
        sys.exit(f"no eo-app at {a.eo_app}: build it first (cargo build --release)")
    old_path = a.out / "switches.json"
    old = json.loads(old_path.read_text()) if old_path.exists() else None
    reg, md = build(a.eo_app, old=old)
    missing = [r["feature"] for r in reg["switches"] if not r["added"]]
    if missing:
        sys.exit(f"{len(missing)} switches with no committed line ({missing[:5]}): commit them first")
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "switches.json").write_text(json.dumps(reg, indent=1) + "\n")
    (a.out / "inert-census.md").write_text(md)
    print(json.dumps(reg["counts"], indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
