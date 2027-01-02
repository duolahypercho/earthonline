"""Check one lit-fog composite at actual glass and water receivers.

Run python3 -B -m tools.earth_perf.haze_pair GRID CONTROL SOFTWARE from native.
Pass the three fixed-light game directories. Exit 1 denotes missing coverage,
2 denotes inconsistent controls, stale captures or an invalid composite.
"""
import argparse
import json
from pathlib import Path
import sys

from . import light_receipts as lights
from . import lumen_receipts as lumen
from .light_receipts import FRAMES, count, flag, require

ARMS = ("grid", "control", "software")
OWNER = "lit_fog_sky_resolve"


def controls(run, arm):
    args = lumen.surface_args(run["controls"], arm != "control", "lumen-haze")
    software = [a for a in args if a in ("--software-rays-only", "--no-software-rays-only")]
    require(software == (["--software-rays-only"] if arm == "software" else []),
            "Wrong software-only control")
    if software:
        args.remove(software[0])
    require(not run["reference"] and all(flag(args, k) for k in (
            "devlogs", "sync-capture", "lumen-surface-cache", "rt-gi", "lumen", "rt-reflect",
            "glass-rt", "glass-reproject", "lumen-reflections", "lumen-hit-cache", "light-field",
            "one-light-cache", "bounce-by-ray", "ray-waves", "radiance-cache", "lumen-screen-probes",
            "surface-lighting")) and flag(args, "dynamic-res") is False
            and all(args.count(k) == 1 and args[args.index(k)+1] == "1" for k in ("--msaa", "--lit-fog")),
            "Missing native-resolution haze controls")
    return args, run["poses"], run["settings"], run["commit"]


def activity(arm, data, pose, record):
    """Current trace, current volume and actual fallback are separate observations."""
    src = data["taa"]["lumen_evidence"]
    gi = data["rt"]["gi"]
    require(src["regional"] is False and count(record["shot_frame"]) and record["shot_frame"] == FRAMES
            and count(record["sky_frame"]) and record["state"] == "recorded"
            and record["size"] == [data["width"], data["height"]], "Stale or missing receiver samples")
    status = record["haze"]
    if arm != "control":
        require(status["on"] is True and status["owner"] == OWNER and status["active"] is (arm == "grid"),
                "Unexpected haze owner or activation")
    if arm == "software":
        reason = status["fallback_reason"]
        skipped = reason == "fog_pass_skipped"
        require((skipped or reason == "no traced scene for this view")
                and lumen.counts(status, "frames_skipped" if skipped else "frames_without_grids")[0] > 0
                and status["frames"] == 0 and gi["live"] is False
                and lumen.counts(data["rt"]["shot"]["gi"], "traced_frames") == [0]
                and pose["state"] in ("no_surface_cache_or_gi", "gi_not_traced")
                and pose["submissions"]["rt_glass_trace"] != "submitted",
                "Missing query-disabled haze fallback")
        return 0 if skipped else 1
    volume = pose["tasks"]["P-L17"]
    require(pose["state"] == "recorded", "No current traced volume owner")
    if arm == "control":
        require(status is None and volume["state"] == "fallback" and volume["scope"] == "disabled",
                "Expected an explicit haze-off control")
        # Ordinary direct fog can still be drawn. With no lights it may skip.
        return None
    require(status["fallback_reason"] is None and lumen.counts(status, "frames")[0] > 0
            and volume["state"] == "measured" and volume["counters"]["owner"] == OWNER
            and volume["counters"]["lit_and_attenuated"] > 0, "No active integrated haze cells")
    return 1


def composite(row, uses, grid):
    before, scatter, after = [lumen.vector(row, k, 3) for k in ("before", "scatter", "after")]
    keep = row["keep"]
    require(count(row["uses"]) and row["uses"] <= 1 and (uses is None or row["uses"] == uses)
            and lumen.number(keep) and 0 <= keep <= 1 and (grid or keep == 1)
            and (row["uses"] or (keep == 1 and not any(scatter))), "Missing, repeated or stale fog use")
    distinct = False
    for c, light, out in zip(before, scatter, after):
        # Allow float32 fused multiply-add rounding. Exclude samples for which
        # repeating the operation would yield an indistinguishable output.
        epsilon = 2e-6 * max(abs(c * keep), abs(light), abs(out), 1e-8)
        require(abs(c * keep + light - out) <= epsilon, "Invalid single fog composite")
        distinct |= abs(out * keep + light - out) > 2 * epsilon
    return distinct and 0 < keep < 1 and max(scatter) > 0


def surface(row):
    hdr = lumen.vector(row, "hdr_rgb", 3)
    depth, through, dist = row["glass_depth"], row["glass_through"], row["distance"]
    require(all(lumen.number(x) for x in (depth, through, dist)) and type(row["sea_stop"]) is bool
            and count(row["water_writers"]) and (depth == through == 0 or depth > 0 and 0 < through < 1),
            "Invalid glass or water receiver")
    if row["water_rgb"] is not None:
        require(row["water_writers"] == 1, "Ambiguous water write")
        lumen.vector(row, "water_rgb", 3)
    if depth > 0:
        return "glass", depth
    if row["sea_stop"] and dist > 0 and row["water_writers"] == 1 and row["water_rgb"] == hdr:
        return "water", dist
    return None


def grid_samples(record, uses, grid):
    w, h = record["size"]
    require(all(count(x) and 0 < x <= 65535 for x in (w, h)), "Invalid receiver size")
    dx, dy = (w+63)//64, (h+35)//36
    expected = {(x, y) for y in range(dy//2, h, dy) for x in range(dx//2, w, dx)}
    receivers = {}
    for row in record["samples"]:
        p = tuple(lumen.vector(row, "pixel", 2))
        require(all(map(count, p)) and p in expected, "Missing, repeated or off-grid pixel")
        expected.remove(p)
        if uses is None:
            uses = row["uses"]
        distinct = composite(row, uses, grid)
        hit = surface(row)
        if hit:
            receivers[p] = hit, distinct, row
    require(not expected, "Incomplete receiver grid")
    return receivers, uses


def backing(data, pose, hits):
    size = [data["width"], data["height"]]
    kinds = {hit[0] for hit, _, _ in hits.values()}
    if "water" in kinds:
        r = data["taa"]["water_ppr"]
        require(r["shot_frame"] == FRAMES and r["scene_frame"] == pose["scene_frame"]
                and r["active_size"] == size and r["receiver_path"] == "copy"
                and all(r[k] is True for k in ("attached", "draw_called", "receiver_encoded", "sea_copy"))
                and r["fogged"] is False and r["receiver_skipped"] is False, "No submitted water copy")
    if "glass" in kinds:
        front = pose["depth_support"]["thin_sheet_front"]
        support = data["taa"]["lumen_evidence"]["receivers"]
        require(front["size"] == size and front["valid"] > 0
                and support["glass_layers"]["state"] == "measured" and support["glass_layers"]["size"] == size
                and all(pose["submissions"][k] == "submitted" for k in ("rt_glass_trace", "rt_reflection_trace"))
                and support["trace_submissions"]["ray_glass"] == "submitted"
                and data["rt"]["shot"]["reflect"]["glass_traced_last_frame"] is True,
                "No current traced glass front")


def shot(run, index, arm):
    data, pose = lumen.fixed_light(run, index, FRAMES)
    command = lights.fixed_command(run, data)
    require(flag(command, "lumen-haze") is (arm != "control")
            and bool(flag(command, "software-rays-only")) == (arm == "software"), "Wrong effective haze route")
    camera = {**data["resolved"], **data.get("resolved_framed", {})}
    coords = [*camera["eye"], camera["yaw_rad"], camera["pitch_rad"], camera["fov_y_deg"], data["time_of_day"]]
    require(len(coords) == 7 and all(map(lumen.number, coords)) and data["weather"] == data["input"]["weather"],
            "Invalid camera or changed weather")
    if arm != "software":
        lumen.surface_view(data, arm == "grid", FRAMES, "lumen-haze")
    record = data["taa"]["lumen_evidence"]["haze_receivers"]
    expected = activity(arm, data, pose, record)
    hits, uses = grid_samples(record, expected, arm == "grid")
    backing(data, pose, hits)
    view = (run["defaults"], run["exe_sha256"], pose["scene_frame"], coords, data["weather"], record["size"])
    summary = dict(sky_frame=record["sky_frame"], uses=uses, samples=len(record["samples"]),
                   fallback_reason=(record["haze"] or {}).get("fallback_reason", "disabled"),
                   water=sum(hit[0] == "water" for hit, _, _ in hits.values()), glass=0)
    summary["glass"] = len(hits) - summary["water"]
    return view, data["rt"]["gi"]["config"], hits, summary


def paired(on, off):
    hits = {"water": 0, "glass": 0}
    witnesses = {}
    for p, ((kind, depth), distinct, sample) in on.items():
        if not distinct or p not in off or off[p][0] != (kind, depth):
            continue
        control = off[p][2]
        hits[kind] += 1
        witnesses.setdefault(kind, dict(grid=sample, control=control))
    return hits, witnesses


def compare(grid, control, software):
    runs = [lights.plan(Path(folder)) for folder in (grid, control, software)]
    plans = [controls(run, arm) for run, arm in zip(runs, ARMS)]
    require(plans[0] == plans[1] == plans[2], "Different haze camera plan, controls, settings or commit")
    observations, previous, fog_water, glass = [], 0, 0, 0
    for index, spec in enumerate(runs[0]["poses"]):
        rows = [shot(run, index, arm) for run, arm in zip(runs, ARMS)]
        view = rows[0][0]
        frame = view[2]
        require(view == rows[1][0] == rows[2][0] and rows[0][1] == rows[1][1] and frame >= previous + FRAMES,
                f"{spec['name']} mismatched camera, frame, executable, launch defaults or GI")
        previous = frame
        hits, samples = paired(rows[0][2], rows[1][2])
        if spec["weather"] == "fog":
            fog_water += hits["water"]
        glass += hits["glass"]
        observations.append(dict(name=spec["name"], scene_frame=frame, paired=hits, witnesses=samples,
                                 arms={arm: row[3] for arm, row in zip(ARMS, rows)}))
    gaps = []
    if not fog_water:
        gaps.append("No matched visible water samples in fog")
    if not glass:
        gaps.append("No matched translucent glass samples")
    return dict(state="incomplete" if gaps else "measured", commit=runs[0]["commit"],
                exe_sha256=runs[0]["exe_sha256"], observations=observations, gaps=gaps,
                scope="Single lit-fog composite before temporal filtering, at paired native pixels. "
                      "Water requires a unique visible copy. Glass requires an inline front over opaque backing. "
                      "Software confirms fallback only. No claim about final colour or unsampled pixels.")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ARMS:
        parser.add_argument(name, type=Path)
    args = parser.parse_args(argv)
    try:
        report = compare(args.grid, args.control, args.software)
        print(json.dumps(report, indent=2, allow_nan=False))
        return int(report["state"] != "measured")
    except (OSError, ValueError, TypeError, KeyError, AttributeError, IndexError, OverflowError) as exc:
        print(f"Invalid haze comparison: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
