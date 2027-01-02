"""Compare native fixed-light runs with and without --grove-voxels.

Run python3 -m tools.earth_perf.grove_proof ON OFF from native for stills.
Use --clip ON OFF for changing camera, wind and velocity submissions.
Exit 2 for invalid records, 1 for incomplete coverage, 0 for observed submissions.
"""
import argparse
from collections import Counter
import json
import math
from pathlib import Path
import re
import sys

from . import light_receipts as lights
from .sun_reuse import launch
from .light_receipts import count, finite, flag, require

PASSES = ("camera", "c0", "virtual_page", "velocity")
SWITCHES = ("--no-grove-voxels", "--grove-voxels")


def ids(values):
    require(isinstance(values, list) and all(map(count, values))
            and len(values) == len(set(values)), "invalid or duplicate source")
    return set(values)


def register(grove, enabled, slots, owners):
    """Check both ownership partitions and bind every consumer to its resident pair."""
    voxel = grove["voxels"]
    require(voxel["requested"] is enabled and grove["parked"] is False
            and grove["worker_lost"] is False and count(grove["serial"])
            and grove["serial"] > 0 and all(count(grove[k]) for k in (
                "slots", "sources", "requested", "active_pairs", "original_fallback"))
            and set(grove["species"]) == set(voxel["species"]), "wrong grove route")
    totals = Counter()
    unique = Counter()
    used = set()
    assigned = set()
    observed = {}
    for species, base in grove["species"].items():
        row = voxel["species"][species]
        resident = ids([p["source"] for p in base["pairs"]])
        pairs = {p["source"]: p for p in base["pairs"]}
        packed = ids([p["source"] for p in row["pairs"]])
        triangles = ids(row["triangle_fallback_sources"])
        original = ids(row["original_fallback_sources"])
        stale = ids(row["stale_rejections"])
        require(packed.isdisjoint(triangles) and packed | triangles == resident
                and not original & resident and not used & (resident | original)
                and len(original) == base["original_fallback"]
                and base["requested"] == len(original | resident)
                and stale <= triangles and all(k.strip() and count(x) and x > 0
                                               for k, x in row["reasons"].items())
                and sum(row["reasons"].values()) == len(triangles), "overlapping or missing owners")
        require(len(stale) == row["reasons"].get("stale grove voxel packet", 0),
                "stale rejections disagree with fallback reasons")
        require(enabled or (not packed and len(triangles) == row["reasons"].get(
            "grove voxels unavailable", 0)), "voxel admission or wrong fallback while disabled")
        used.update(resident | original)
        for source in resident | original:
            require(source < grove["sources"] and owners.setdefault(source, species) == species,
                    "source identity changed")
        changes = 0
        replaced = []
        for p in pairs.values():
            source, slot, gen = p["source"], p["slot"], p["generation"]
            require(count(slot) and slot < grove["slots"] and slot not in assigned
                    and count(gen) and 0 < gen <= grove["serial"]
                    and all(type(p[k]) is bool for k in ("camera", "c0", "history"))
                    and (p["camera"] or p["c0"]), "invalid resident slot")
            require(all(entry[1] != gen or slot == other for other, entry in slots.items()),
                    "one generation allocated multiple slots")
            assigned.add(slot)
            previous_voxel = None
            if slot in slots:
                old, generation, last_seen, previous_voxel = slots[slot]
                # A new ticket clears the old ready pair on its allocation serial.
                require((old, generation) == (source, gen) or gen > last_seen, "stale slot")
                changes += int(old != source)
            if source in packed:
                if previous_voxel and previous_voxel[0] != source:
                    replaced.append(dict(slot=slot, previous_source=previous_voxel[0],
                                         previous_generation=previous_voxel[1],
                                         source=source, generation=gen))
                previous_voxel = source, gen
            slots[slot] = source, gen, grove["serial"], previous_voxel
        for p in row["pairs"]:
            q = pairs[p["source"]]
            require(all(type(p[k]) is type(q[k]) and p[k] == q[k]
                        for k in ("slot", "generation", "camera", "c0", "history"))
                    and all(count(p[k]) and p[k] > 0 for k in ("pages", "samples")),
                    "stale or empty voxel pair")
            shape = p["pages"], p["samples"]
            require(owners.setdefault(("packet", p["source"]), shape) == shape,
                    "same source changed voxel packet")
            totals["samples"] += p["samples"]
        reported = {}
        for lane in PASSES:
            source_key = lane + "_sources"
            all_drawn = ids(base[source_key])
            drawn = ids(row[source_key])
            key = "camera" if lane in ("camera", "velocity") else "c0"
            eligible = {i for i in resident if pairs[i][key] and (lane != "velocity" or pairs[i]["history"])}
            # Camera and C0 issue a whole set. Page culling may retain only
            # a subset. The velocity pass is skipped while the pose is still.
            require(all_drawn <= eligible and drawn == all_drawn & packed
                    and (lane == "virtual_page" or (lane == "velocity" and not grove["velocity_draws"])
                         or all_drawn == eligible), f"invalid {lane} owner")
            unique[lane] += len(all_drawn)
            reported[lane] = sorted(drawn)
            totals[lane + "_draws"] += len(drawn)
        totals.update(triangle_fallback=len(triangles), original_fallback=len(original),
                      stale_rejections=len(stale), slot_changes=changes, admitted=len(packed))
        observed[species] = dict(**reported, slots_changed=changes, voxel_replacements=replaced,
                                 control_velocity=sorted(ids(base["velocity_sources"]) & triangles),
                                 control_camera=sorted(ids(base["camera_sources"]) & triangles),
                                 control_c0=sorted(ids(base["c0_sources"]) & triangles),
                                 original=len(original), triangles=len(triangles),
                                 original_sources=sorted(original), triangle_sources=sorted(triangles),
                                 stale_sources=sorted(stale), reasons=row["reasons"], voxel_pairs=row["pairs"],
                                 shadow_only=sorted(i for i in reported["c0"] if not pairs[i]["camera"]))
    require(len(assigned) == grove["active_pairs"] and len(used) == grove["requested"]
            and totals["original_fallback"] == grove["original_fallback"]
            and count(voxel["prepared"]) and count(voxel["samples"])
            and totals["admitted"] <= voxel["prepared"] <= len(assigned)
            and (voxel["samples"] == totals["samples"] if voxel["prepared"] == totals["admitted"]
                 else voxel["samples"] >= totals["samples"] + voxel["prepared"] - totals["admitted"])
            and (enabled or voxel["prepared"] == voxel["samples"] == 0),
            "unbalanced grove coverage")
    fallback = voxel["fallback"]
    if not enabled:
        require(fallback == "grove voxels disabled", "wrong disabled fallback")
    elif not assigned or len(used) != totals["admitted"]:
        require(isinstance(fallback, str) and fallback.strip(), "unexplained fallback")
    else:
        require(fallback is None, "unexpected voxel fallback")
    for name in ("original_fallback", "triangle_fallback", "stale_rejections",
                 *(lane + "_draws" for lane in PASSES)):
        require(count(voxel[name]) and totals[name] == voxel[name], "wrong total " + name)
    # The per-source masks collapse repeated draws. Check independent issue counters
    # across both triangle and voxel owners. A caster can span several virtual pages.
    issued = {lane: grove.get(lane + "_draws") for lane in PASSES}
    for lane, draws in issued.items():
        multiple_pages = lane == "virtual_page" and unique[lane] > 0
        require(count(draws) and (draws >= unique[lane] if multiple_pages else draws == unique[lane]),
                f"wrong {lane} submission count")
    return dict(species=observed, counts=dict(totals), fallback=voxel["fallback"],
                serial=grove["serial"], issued=issued, prepared=voxel["prepared"])


def common(args, enabled, mode="--shots"):
    require([x for x in args if x in SWITCHES] == [SWITCHES[enabled]]
            and all(flag(args, k) for k in ("nanite-pages", "nanite-lod", "nanite-foliage",
                    "grove-trees", "nanite-groves", "sync-capture")), "missing grove control")
    result = [x for x in args if x not in SWITCHES]
    require(result.count(mode) == 1, "expected one camera plan")
    if mode == "--clip":
        require(all(flag(args, key) for key in (
            "cluster-view", "weather-fx", "foliage-velocity", "stable-car-shadows")),
            "missing motion or near sun control")
    else:
        result[result.index(mode)+1] = "<checked camera>"
    return result


def wind_snapshot(props, camera):
    wind = props["wind"]
    direction = wind["direction"]
    require(type(wind["active"]) is bool and finite(wind["clock_s"]) and 0 <= wind["clock_s"] <= 3600
            and finite(wind["amplitude"]) and wind["amplitude"] >= 0
            and finite(wind["speed_norm"]) and 0 <= wind["speed_norm"] <= 1
            and len(direction) == 2 and all(map(finite, direction))
            and abs(math.hypot(*direction)-1) < 0.01 and lights.xyz(wind["eye"])
            and wind["eye"] == camera[:3], "invalid or stale wind snapshot")
    return wind


def binary(report, commit):
    build = report["build"]
    require(build["commit"] == build["checkout_commit"] == commit
            and build["profile"] == "release" and build["checkout_changed_tracked_files"] == 0
            and re.fullmatch("[0-9a-f]{64}", build["exe_sha256"]), "invalid release build")
    return build["exe_sha256"]


def pair(on, off):
    runs = [lights.plan(Path(path)) for path in (on, off)]
    a, b = runs
    require(common(a["common"], True) == common(b["common"], False)
            and all(a[k] == b[k] for k in ("settings", "poses", "commit", "requested", "reference")),
            "unmatched capture inputs")
    previous = [0, 0]
    serials = [0, 0]
    generations = [{}, {}]
    owners = {}
    binaries = set()
    rows = []
    for i, spec in enumerate(a["poses"]):
        seen, images, keys = [], [], []
        for j, run in enumerate(runs):
            view, y = lights.pose(run, i)
            require(view["frame"] >= previous[j] + lights.FRAMES, "overlapping captures")
            previous[j] = view["frame"]
            shot = json.loads((run["folder"] / (spec["name"] + ".json")).read_bytes())
            binaries.add(binary(shot, run["commit"]))
            require(shot["command_line"][-2] == "--out", "missing output switch")
            props = shot["nanite_foliage"]["props"]
            wind = wind_snapshot(props, view["camera"])
            record = register(props["groves"], j == 0, generations[j], owners)
            require(record["serial"] > serials[j], "stale grove serial")
            serials[j] = record["serial"]
            seen.append(record)
            images.append(y)
            keys.append(([view[k] for k in ("camera", "weather", "size", "time_of_day")],
                         wind, common(shot["command_line"][1:-2], j == 0)))
        require(keys[0] == keys[1], "unmatched camera, wind or executable switches")
        first, second = images
        rows.append(dict(name=spec["name"], wind=wind, on=seen[0], off=seen[1],
                         scene_mean_abs_cd_m2=sum(abs(x-y) for x, y in zip(first, second)) / len(first)))
    require(len(binaries) == 1, "different binaries")
    return dict(commit=a["commit"], binary=binaries.pop(), poses=rows, **coverage(rows))


def coverage(rows):
    clocks = {}
    swaps = voxel_swaps = shadow = 0
    for row in rows:
        wind = row["wind"]
        for species, data in row["on"]["species"].items():
            swaps += data["slots_changed"]
            baseline = row["off"]["species"].get(species, {})
            shadow += len(set(data["shadow_only"]).intersection(baseline.get("control_c0", [])))
            shared = set(data["camera"]) & set(baseline.get("control_camera", []))
            shared_sun = set(data["c0"]) & set(baseline.get("control_c0", []))
            voxel_swaps += sum(p["source"] in (shared | shared_sun) for p in data["voxel_replacements"])
            if wind["active"] and wind["amplitude"] > 0 and wind["speed_norm"] > 0:
                for source in shared.intersection(data["velocity"], baseline.get("control_velocity", [])):
                    clocks.setdefault((species, source), set()).add(wind["clock_s"])
    moving = sorted({species for (species, _), times in clocks.items() if len(times) >= 2})
    missing = [k for k, ok in (("two species at multiple wind times", len(moving) >= 2),
                               ("voxel slot replacement", voxel_swaps), ("shadow-only draws", shadow)) if not ok]
    return dict(state="partial" if missing else "observed", gaps=missing,
                moving_species=moving, slot_changes=swaps, voxel_slot_changes=voxel_swaps, shadow_only=shadow,
                scope="Recorded submissions and whole-frame differences. No per-pixel species attribution.")


def clip_pair(on, off):
    """Read the two native motion runs using the shared camera and sun checks."""
    folders = [Path(on), Path(off)]
    plans = [lights.clip_plan(path) for path in folders]
    specs, requested, (commit, _, settings) = plans[0]
    controls = []
    for j, (other, vsm, (revision, args, layer)) in enumerate(plans):
        require((other, vsm, revision, layer) == (specs, requested, commit, settings),
                "unmatched clip plan, release or settings")
        controls.append(common(args, j == 0, "--clip"))
    require(controls[0] == controls[1], "unmatched clip controls")
    rows = []
    owners = {}
    slots = [{}, {}]
    serials = [0, 0]
    binaries = set()
    gaps = [set(), set()]
    moved = False
    for spec in specs:
        clips = []
        steps = []
        for j, folder in enumerate(folders):
            doc = json.loads((folder / (spec["name"] + ".json")).read_bytes())
            steps.append(lights.clip_sequence(spec, doc, commit, requested))
            binaries.add(binary(doc, commit))
            planned = json.loads((folder / "inputs.json").read_bytes())["args"]
            require(launch(doc["command_line"]) == launch(planned)
                    and doc["day_of_year"] == spec.get("day_of_year", doc["day_of_year"]),
                    "wrong rendered clip controls or day")
            clips.append(doc)
        require(len(binaries) == 1 and steps[0] == steps[1] and all(
            clips[0].get(k) == clips[1].get(k) for k in
            ("width", "height", "day_of_year", "sky_state_input", "world_time_s", "sun_clock", "weather")),
            "unmatched clip binary, weather or optics")
        step = steps[0]
        previous = [{}, {}]
        initial = None
        for n in range(len(clips[0]["frames"])):
            tick = n * step
            records, keys, images = [], [], []
            for j, doc in enumerate(clips):
                row = doc["frames"][n]
                view = lights.clip_frame(folders[j], spec, doc, row, n, tick)
                vsm = row["virtual_shadow_maps"]
                lights.clip_pages(vsm, requested, previous[j], max(0, tick-step+1), view, gaps[j])
                previous[j] = vsm
                props = row["nanite_foliage"]["props"]
                wind = wind_snapshot(props, view["camera"])
                record = register(props["groves"], j == 0, slots[j], owners)
                require(record["serial"] > serials[j]
                        and (not n or record["serial"] - serials[j] == step),
                        "stale or discontinuous grove serial")
                serials[j] = record["serial"]
                records.append(record)
                images.append(view["sha256"])
                keys.append((view["camera"], view["time_of_day"], view["lens"], wind))
            require(keys[0] == keys[1], "unmatched clip camera or wind")
            camera, _, _, wind = keys[0]
            if n == 0:
                initial = camera
            moved |= camera != initial
            rows.append(dict(name=spec["name"], sim_frame=tick, camera=camera,
                             wind=wind, on=records[0], off=records[1], image_sha256=images))
    result = coverage(rows)
    result["scope"] = "Submitted grove draws and matched camera PNG hashes. No per-pixel species attribution."
    if not moved:
        result["state"] = "partial"
        result["gaps"].append("moving camera")
    return dict(commit=commit, binary=binaries.pop(), poses=rows,
                shadow_page_gaps=dict(on=sorted(gaps[0]), off=sorted(gaps[1])), **result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--clip", action="store_true", help="compare moving grove captures")
    parser.add_argument("on")
    parser.add_argument("off")
    args = parser.parse_args()
    try:
        report = (clip_pair if args.clip else pair)(args.on, args.off)
        print(json.dumps(report, indent=2, allow_nan=False))
        return int(bool(report["gaps"]))
    except (KeyError, TypeError, ValueError, IndexError, OSError, EOFError, AttributeError) as error:
        print(f"Invalid grove pair: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
