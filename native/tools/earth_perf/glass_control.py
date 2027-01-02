"""Compare three fixed native glass captures.

From native run python3 -B -m tools.earth_perf.glass_control ON OFF GENERAL.
OFF disables glass reprojection. GENERAL disables glass by material only.
Exit 2 for invalid controls or receipts, 1 for incomplete evidence and 0
for complete submissions and closed-slab observations in every pose.
"""
import argparse
import json
from pathlib import Path
import re
import sys

from . import light_receipts as lights
from . import lumen_receipts as lumen
from .light_receipts import FRAMES, count, flag, require


# Request order is significant. Normalize only the two explicit switches.
ARMS = (("on", True, True), ("off", True, False), ("general", False, True))
MATERIAL = "glass-by-material"
REPROJECT = "glass-reproject"
LIMIT = 16_384  # glass_runs/submission.rs, maximum verified slots


def controls(run, ranked, reproject):
    args = run["controls"].copy()
    for key, enabled in ((MATERIAL, ranked), (REPROJECT, reproject)):
        options = ("--no-" + key, "--" + key)
        require([a for a in args if a in options] == [options[enabled]], f"Wrong or ambiguous {key} control")
        args[args.index(options[enabled])] = options[1]
    require(not run["reference"] and args.count("--msaa") == 1 and args[args.index("--msaa")+1] == "1"
        and all(flag(args, k) for k in (
        "devlogs", "sync-capture", "lumen-surface-cache", "rt-gi", "rt-reflect", "glass-rt",
        "lumen-reflections", "pbr-transmission", "optics-pbr", "virtual-geometry",
        "cluster-view", "nanite-pages", "nanite-lod", "nanite-city"))
        and flag(args, "shared-geometry") is not False, "Missing fixed clustered glass controls")
    return args, run["poses"], run["settings"], run["commit"]


def shot(run, index, ranked, reproject):
    data, pose = lumen.fixed_light(run, index, FRAMES)
    line = lights.fixed_command(run, data)
    require(flag(line, MATERIAL) is ranked and flag(line, REPROJECT) is reproject,
            "Wrong effective glass switches")
    # fixed_command checks the full requested suffix. Compare the prefix too,
    # including any launcher dependencies such as the local lamp shader.
    _, *view = lumen.surface_view(data, reproject, FRAMES, REPROJECT)
    return data, pose, (run["defaults"], view, run["exe_sha256"], pose["scene_frame"])


def submission(data, scene_frame, ranked, gaps):
    receipt = data["taa"]["lumen_evidence"]
    r = receipt["receivers"]["glass_submission"]
    require(r["shot_frame"] == FRAMES and count(r["shot_frame"]) and r["requested"] is ranked
            and r["clustered"] is True and type(r["after_water"]) is bool,
            "Wrong glass shot, switch or camera route")
    city = data["cluster_geometry"]
    pages = city["nanite_pages"]
    require(lumen.counts(city, "submitted_serial consumed_serial") == [scene_frame] * 2
            and lumen.counts(r, "submitted_serial") == [scene_frame]
            and city["shared_geometry"] is True
            and all(pages[k] is True for k in ("requested", "applied", "nanite_lod"))
            and pages["fallback"] is None, "Stale or unsupported cluster submission")
    opaque = all(lumen.counts(city, "visible triangles"))
    if "kit_visible" in city or "kit_triangles" in city:
        opaque |= all(lumen.counts(city, "kit_visible kit_triangles"))
    if not opaque:
        gaps.append("No visible opaque cluster work")
    require(r["state"] == "measured" and "reason" not in r and "age" not in r
            and lumen.counts(r, "draws scatters") == [1, int(ranked)],
            f"Missing or incomplete current glass submission ({r.get('reason') or r.get('fallback_reason') or r['state']})")
    c = r["commands"]
    listed, issued, triangles = lumen.counts(c, "listed issued triangles")
    require("age" not in c and lumen.counts(r, "listed") == [listed] and 0 < listed == issued <= LIMIT
            and triangles >= issued and all(isinstance(c[k], str) and re.fullmatch("[0-9a-f]{64}", c[k])
            and c[k] != lights.digest(b"") for k in ("set_sha256", "issued_sha256")),
            "Invalid submitted glass commands")
    if not ranked:
        require(r["owner"] == "cull_list" and r["fallback_reason"] == "glass_by_material_disabled"
                and "ordered" not in c and "order_limits" not in r
                and (r["bound"] is None or count(r["bound"]) and r["bound"] >= issued),
                "Expected the ordinary glass list without stale placement data")
        return r
    require(r["owner"] == "ordered_material" and r["fallback_reason"] is None and r["bound"] is None,
            f"Expected the material-ordered glass pass ({r['owner']}, {r.get('fallback_reason')})")
    order = c["ordered"]
    require(order["matches_ranked_order"] is True
            and lumen.counts(order, "placed unplaced duplicate_places") == [issued, 0, 0],
            "Missing, duplicate or out-of-order pane")
    calls, general, plain, sealed = lumen.counts(order, "calls general plain sealed")
    require(general + plain + sealed == issued and 0 < calls <= LIMIT
            and sum(n > 0 for n in (general, plain, sealed)) <= calls, "Invalid glass draw classes")
    if not general or not (plain or sealed):
        gaps.append("Missing general or specialized panes")
    split, crossed, left, _ = lumen.counts(r["order_limits"], "split crossed left pairs")
    if split or crossed or left:
        gaps.append("Unresolved pane ordering constraints")
    return r


def compare(on, off, general):
    runs = [lights.plan(Path(folder)) for folder in (on, off, general)]
    plans = [controls(run, ranked, reproject) for run, (_, ranked, reproject) in zip(runs, ARMS)]
    require(plans[0] == plans[1] == plans[2], "Unmatched glass camera, settings, build or controls")
    observations, previous = [], 0
    for index, spec in enumerate(runs[0]["poses"]):
        rows = [shot(run, index, ranked, reproject) for run, (_, ranked, reproject) in zip(runs, ARMS)]
        (active, a, view), (disabled, b, control), (ordinary, c, reference) = rows
        frame = a["scene_frame"]
        require(frame >= previous + FRAMES and view == control == reference,
                f"{spec['name']} mismatched camera, frame, executable or launch defaults")
        previous = frame
        # The off arm supplies the explicit legacy fallback. GENERAL is
        # compared with ON for command identity, never credited as OFF.
        lumen.glass_control(a, b, active, disabled)
        lumen.glass_control(c, b, ordinary, disabled)
        gaps = []
        records = {}
        for (role, ranked, _), (data, _, _) in zip(ARMS, rows):
            try:
                records[role] = submission(data, frame, ranked, gaps)
            except (ValueError, TypeError, KeyError) as exc:
                raise ValueError(f"{spec['name']} {role} glass submission failed ({exc})") from exc
        identity = [(r["after_water"], r["listed"], r["commands"]["triangles"], r["commands"]["set_sha256"])
                    for r in records.values()]
        require(identity[0] == identity[1] == identity[2], f"{spec['name']} glass command sets differ")
        require(records["on"]["commands"] == records["off"]["commands"]
                and records["on"]["order_limits"] == records["off"]["order_limits"],
                f"{spec['name']} ranked command order or class changed")
        # The GPU elects one sample per view. Matching commands cannot
        # establish transmission, nor guarantee the same elected pixel.
        pixels = {key: pose["tasks"]["P-L18"] for key, pose in zip(("on", "off", "general"), (a, b, c))}
        for role in ("on", "general"):
            if pixels[role]["state"] != "measured":
                gaps.append(f"{role} lacks a changed two-slab transmission and dominant mirror")
        observations.append(dict(name=spec["name"], scene_frame=frame, submissions=records,
                                 pixels=pixels, gaps=sorted(set(gaps))))
    return dict(state="incomplete" if any(p["gaps"] for p in observations) else "measured",
                commit=runs[0]["commit"], exe_sha256=runs[0]["exe_sha256"], observations=observations,
                scope="City command sets and ranked object order. Separate closed-pane samples do not establish "
                      "intra-object triangle order, mirror history acceptance or final pixel equality.")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for name, _, _ in ARMS:
        parser.add_argument(name, type=Path)
    args = parser.parse_args(argv)
    try:
        report = compare(args.on, args.off, args.general)
        print(json.dumps(report, indent=2, allow_nan=False))
        return int(report["state"] != "measured")
    except (OSError, ValueError, TypeError, KeyError, AttributeError, IndexError, OverflowError) as exc:
        print(f"Invalid glass control: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
