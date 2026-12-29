# SPDX-License-Identifier: Apache-2.0
"""Reproduce a five-person level walk or a continuous motion test on CPU."""
import argparse
import json
from pathlib import Path
import secrets

import studio
from studio_transition_checks import analyze
from studio_walk import digest, export, recipe, require, verify


def measure(directory, spec):
    tests = {}
    for i, actor in enumerate(spec["subjects"]):
        name = actor["name"]
        if spec.get("studio_transitions"):
            data = json.loads((directory / name / "transitions.json").read_bytes())
            key = actor["performance"]
            perf = data["performance"]
            require(data["subject"] == name and data["manifest"] == digest(Path(actor["actor"]) / "cast.json")
                    and data["fit"] == digest(Path(actor["fit"]) / "fit.json")
                    and perf["citizen_key"] == str(key["citizen_key"])
                    and perf["start_tick"] == key["start_tick"]
                    and perf["initial_stride_phase"] == key["stride_phase"], f"Wrong transition identity for {name}")
            tests[name] = analyze(data)
        else:
            r, frames = verify(directory, spec, i)
            require(r["lods"] is not None, "No reduced-mesh measurement. Rebuild the studio.")
            r["passed"] = (r["native_audit"]["passed"] and r["max_joint_stretch_mm"] <= 1
                           and r["tread"]["passed"] and r["lods"]["passed"])
            tests[name] = r
    return dict(passed=all(t["passed"] for t in tests.values()), actors=tests)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--transitions", action="store_true")
    parser.add_argument("--binary", type=Path, default=studio.BINARY)
    parser.add_argument("--directory", type=Path, help="Recheck a private CPU session without exporting again")
    args = parser.parse_args()
    spec = dict(recipe(), subjects=list(studio.PEOPLE))
    if args.transitions:
        spec.update(studio_transitions=True, shots=spec["shots"][:1])
    directory = args.directory or export(spec, args.binary.resolve())
    require(json.loads((directory / "session.json").read_bytes()) == spec, "Session does not match")
    result = measure(directory, spec)
    result["binary_sha256"] = (directory / "binary.sha256").read_text()
    audit = directory / ("gait-" + secrets.token_hex(4) + ".json")
    with audit.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
    print(audit, flush=True)
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
