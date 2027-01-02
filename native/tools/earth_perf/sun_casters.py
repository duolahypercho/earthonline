"""Check virtual shadow caster submissions in matched native release clips.

python3 -m tools.earth_perf.sun_casters CULLED FULL [--ordinary CASCADES]
    [--also WALK_CULLED WALK_FULL]
FULL disables only --posed-page-cull. CASCADES disables virtual shadow maps.
An observed result covers submitted commands, never per-pixel shadow coverage.
"""
import argparse
from collections import Counter
import json
from pathlib import Path

from . import sun_reuse as sun
from .light_receipts import count, flag, require, xyz


STATIC = ("terrain", "lod_near", "lod_far", "lod_reduced", "single_range")
REQUIRED = ("terrain", "lod_near", "lod_far", "cutout", "bounded_skinned")
POSED = ("--posed-page-cull", "--no-posed-page-cull")


def bits(mask):
    return bin(mask).count("1")


def check_mask(value, allowed, label):
    require(count(value) and not value & ~allowed, f"out-of-range {label} slot mask")
    return value


def classify(receipt, layout, posed, table):
    """Decode the completed ticket, whose slot assignment can differ from the current draw."""
    src = receipt["source_classes"]
    cells = src["slot_cells"]
    spans = sun.SPANS[layout]
    live = [cell for cell in cells if cell is not None]
    require(len(cells) == 8 and len(live) == len(set(live))
            and all(count(cell) and cell < 64*len(spans) for cell in live)
            and src["span_m"] == spans and xyz(src["eye"])
            and len(src["axes"]) == 2 and all(map(xyz, src["axes"]))
            and len(src["origin"]) == len(spans)
            and all(len(pair) == 2 and all(type(x) is int for x in pair) for pair in src["origin"]),
            "invalid caster source view")
    if table is not None:
        require(table.get("feedback_recorded") is True
                and all(src[k] == table[k] for k in ("eye", "axes", "origin", "span_m", "static_redraw_mask"))
                and sorted(table["cell_slots"]) == sorted([c, i] for i, c in enumerate(cells) if c is not None),
                "caster source differs from saved submission")

    mapped = sum(1 << i for i, cell in enumerate(cells) if cell is not None)
    redraw = check_mask(src["static_redraw_mask"], mapped, "redraw")
    overflow = check_mask(receipt["cascade_fallback"], redraw, "overflow")
    draws = receipt["redraw_commands"]
    require(all(n <= 0xffffffff for n in draws), "invalid GPU command count")
    nonempty = sum(1 << i for i, n in enumerate(draws) if n)
    check_mask(nonempty, redraw, "nonempty static")
    classes = {}

    def record(group, key, allowed):
        entry = group[key]
        candidates = check_mask(entry["candidates"], allowed, key)
        accepted = check_mask(entry["accepted"], candidates, key)
        rejected = check_mask(entry["rejected"], candidates, key)
        require(accepted == candidates & ~overflow and rejected == candidates & overflow,
                f"{key} disagrees with overflow fallback")
        classes[key] = dict(candidates=bits(candidates), accepted=bits(accepted), rejected=bits(rejected))
        return candidates

    covered = 0
    for key in STATIC:
        covered |= record(src["static"], key, nonempty)
    terrain = src["static"]["terrain"]
    require(covered == nonempty and count(receipt["terrain_candidates"]) and count(receipt["terrain_accepted"])
            and receipt["terrain_candidates"] == terrain["candidates"]
            and receipt["terrain_accepted"] == terrain["accepted"], "inconsistent static caster classes")

    inputs = {}
    for kind, group, special, other in (("prop", "indexed_props", "cutout", "opaque"),
                                        ("agent", "agents", "bounded_skinned", "unbounded")):
        evaluated = check_mask(src[kind + "_evaluated_mask"], mapped if posed else 0, kind)
        entry = src[group]
        if not evaluated:
            require(entry is None, f"unattributed {group} commands")
            continue
        source = check_mask(entry["c0_" + special + "_input"], evaluated, special)
        inputs[special] = bits(source)
        record(entry, special, source)
        record(entry, other, evaluated)

    # Overflow rejects a whole slot, including its posed half. Never count
    # the 512 commands written into a rejected slot as successful casters.
    rejected = sum(n for i, n in enumerate(draws) if overflow & (1 << i))
    return dict(slot_cells=cells, mapped_slots=len(live), redraw_slots=bits(redraw), over_cap_slots=bits(overflow),
                fallback_mask=overflow, commands_by_slot=draws, accepted_commands=sum(draws)-rejected,
                rejected_commands=rejected, c0_inputs=inputs, classes=classes)


def source_cells(src, counts):
    """Use sun.page_keys addressing with the delayed ticket's origin and slots."""
    require(set(src["static"]) == set(STATIC), "unknown or missing static caster classes")
    cells = []
    for slot, cell in enumerate(counts["slot_cells"]):
        if cell is None:
            continue
        level, local = divmod(cell, 64)
        x, y = src["origin"][level]
        bit = 1 << slot
        cells.append(dict(world_cell=[level, x + local % 8, y + local // 8], slot=slot,
                          redraw=bool(src["static_redraw_mask"] & bit), commands=counts["commands_by_slot"][slot],
                          overflow=bool(counts["fallback_mask"] & bit),
                          static=[k for k in STATIC if src["static"][k]["candidates"] & bit]))
    return cells


class Receipts:
    """Join an async result by owner/serial, once, to a saved source view when available."""

    def __init__(self, posed, *, include_cells=False):
        self.posed = posed
        self.include_cells = include_cells
        self.tables = {}
        self.last = None

    def __call__(self, row):
        vsm, tick = row["virtual_shadow_maps"], row["sim_frame"]
        if not vsm["active"]:
            return dict(state="inactive", reason=vsm["fallback_reason"])
        if "player" in row:
            live = row["posed_page_cull"]
            require(live["asked"] is self.posed and live["active"] is self.posed,
                    "unavailable or mismatched walk page lists")
        key = "clipmap_table" if vsm["layout"] == "clipmap" else "c0_table"
        table = vsm[key]
        self.tables[table["serial"]] = (tick, table)
        receipt = vsm.get("caster_feedback")
        if receipt is None:
            return dict(state="unavailable")
        # sun.inspect has verified the paired overflow receipt, age, owner,
        # serial ordering and >512 boundary against this draw's table.
        owner, serial = receipt["owner"], receipt["serial"]
        require(count(owner) and count(serial) and count(vsm["overflow_receipt"]["owner"])
                and count(vsm["caster_capacity_per_page"]) and count(vsm["capacity"]),
                "invalid caster submission identity")
        identity = dict(owner=owner, source_serial=serial, draw_serial=table["serial"],
                        age=vsm["feedback_age"], capacity_per_page=vsm["caster_capacity_per_page"])
        if self.last == serial:
            return dict(state="repeated", **identity)
        self.last = serial
        source_tick, source = self.tables.get(serial, (None, None))
        src = receipt["source_classes"]
        counts = classify(receipt, vsm["layout"], self.posed, source)
        if self.include_cells:
            counts["source_cells"] = source_cells(src, counts)
        return dict(state="recorded", source_sim_frame=source_tick, source_eye=src["eye"],
                    source_axes=src["axes"], **identity, **counts)


def inputs(folder, role):
    args = json.loads((folder / "inputs.json").read_bytes())["args"]
    require(flag(args, "rt-shadows") is False and sum(args.count(k) for k in POSED) == 1
            and flag(args, "posed-page-cull") is (role != "full"), f"wrong {role} raster control")
    modes = [mode for mode in sun.MODES if sun.route(args, mode)]
    require(len(modes) == 1 and (modes[0] == "ordinary") == (role == "ordinary"),
            f"wrong {role} shadow route")
    specs, plan, (commit, common, settings) = sun.inputs(folder, modes[0])
    return specs, modes[0], (commit, plan, [k for k in common if k not in POSED], settings)


def cell_differences(culled, full):
    """The full C0 posed lists have no per-cell masks. Static work must agree."""
    on, off = ({tuple(c["world_cell"]): c for c in r["source_cells"]} for r in (culled, full))
    issues = []
    for key in sorted(on.keys() | off.keys()):
        if key not in on or key not in off:
            changed = ["missing_culled" if key not in on else "missing_full"]
        else:
            changed = [k for k in ("redraw", "commands", "overflow", "static") if on[key][k] != off[key][k]]
        if changed:
            issues.append(dict(world_cell=key, differences=changed))
    return issues


def capture_lock(args, folders, name):
    if "--capture-lock" not in args:
        return None
    # virtual_depth uses this module's receipt decoder as well.
    from .virtual_depth import check_capture_lock

    def snapshot(folder):
        # Keep only the lock inputs between arms of large route captures.
        doc = json.loads((folder / (name + ".json")).read_bytes())
        keys = ("sim_frame", "uploads_pending", "streaming_settled", "camera_phase", "agent_pose", "sun_sim_time_s")
        return dict(agents=doc.get("agents"), settle_at_start=doc.get("settle_at_start"),
                    frames=[{k: row[k] for k in keys if k in row} for row in doc["frames"]])

    return check_capture_lock(args, [snapshot(folder) for folder in folders.values()])


def verify(culled, full, *, ordinary=None, also=()):
    """Each additional pair may use another route, on the same clean release."""
    evidence, gaps, totals = [], set(), Counter()
    revision = None
    release = {}
    seen = set()
    pairs = [(culled, full, ordinary)] + [(x, y, None) for x, y in also]
    for a, b, off in pairs:
        # A supplemental route may have different explicit flags and defaults.
        release.pop("defaults", None)
        folders = {"culled": Path(a), "full": Path(b)}
        if off:
            folders["ordinary"] = Path(off)
        specs, layout, profile = inputs(folders["culled"], "culled")
        if revision is None:
            revision = profile[0]
        require(revision == profile[0], "different release for additional caster controls")
        for role in list(folders)[1:]:
            _, mode, control = inputs(folders[role], role)
            require(profile == control and (role == "ordinary" or mode == layout),
                    f"unmatched {role} release, settings or inputs")
        identity = (layout, profile[1], tuple(profile[2]), profile[3])
        require(identity not in seen, "duplicate caster clip inputs")
        seen.add(identity)
        for spec in specs:
            name = spec["name"]
            runs = {}
            for role, folder in folders.items():
                try:
                    runs[role] = sun.inspect(folder, spec, revision, "ordinary" if role == "ordinary" else layout,
                                             release, walking="player" in spec,
                                             caster_check=Receipts(role == "culled", include_cells=True))
                except (OSError, ValueError, KeyError, TypeError, IndexError) as exc:
                    raise ValueError(f"{role}/{name}: {exc}") from exc
                run = runs[role]
                if role == "ordinary":
                    require(run["fallback_frames"] == {"disabled": len(run["frames"])},
                            "cascade control was not disabled")
                elif not run["events"]["active_frames"] or not run["depth_samples"]["mapped"]:
                    gaps.add(f"{name}:{role}:no_mapped_receivers")
                if "no_completed_feedback" in run["signals"]:
                    gaps.add(f"{name}:{role}:missing_feedback")

            lock = capture_lock(release["defaults"] + profile[2], folders, name)
            comparisons = {key: sun.compare(folders["culled"], runs["culled"], folders[key], run)
                           for key, run in runs.items() if key != "culled"}
            if any(c["mean_abs_rgb8"] is None for c in comparisons.values()):
                gaps.add("pixel_comparison_needs_pillow")
            paired, overflow_only, mismatches = [], [], []
            for view, control in zip(runs["culled"]["frames"], runs["full"]["frames"]):
                r, reference = view["casters"], control["casters"]
                if r["state"] != "recorded" or reference["state"] != "recorded":
                    continue
                # An async read can describe warm-up or a different point on the
                # route. Preserve its diagnostics without counting a comparison.
                source = ("age", "source_sim_frame", "source_eye", "source_axes")
                if (not (r["mapped_slots"] or reference["mapped_slots"])
                        or r["age"] > view["sim_frame"] or any(r[k] != reference[k] for k in source)):
                    continue
                tick = view["sim_frame"]
                differences = cell_differences(r, reference)
                if differences:
                    # A different static baseline cannot establish a posed-only change.
                    mismatches.append(dict(sim_frame=tick, cells=differences))
                    gaps.add(f"{name}:unmatched_caster_cells")
                    continue
                if r["over_cap_slots"] == r["mapped_slots"]:
                    overflow_only.append(tick)
                else:
                    paired.append(tick)
                totals["over_cap_slots"] += r["over_cap_slots"]
                for kind, values in r["classes"].items():
                    totals[kind] += values["accepted"]
            if not paired and not overflow_only:
                gaps.add(f"{name}:no_paired_caster_receipts")
            evidence.append(dict(name=name, mode=layout, paired_draws=paired, runs=runs, capture_lock=lock,
                                 overflow_only_draws=overflow_only, unmatched_draws=mismatches, comparisons=comparisons))

    gaps.update("no_" + key for key in (*REQUIRED, "over_cap_slots") if not totals[key])
    return dict(state="partial" if gaps else "observed", commit=revision, exe_sha256=release["exe_sha256"], gaps=sorted(gaps),
                clips=evidence, paired_slot_counts=totals, depth_and_alpha="unmeasured",
                scope="Counts are world cells with matching static classes, redraw, command counts and overflow. "
                      "Overflow-only draws count only toward fallback. "
                      "Warm-up, repeated and mismatched source views or ages are excluded. "
                      "Null source frame means an unsaved submission. "
                      "FULL retains the C0 posed lists. Ordinary cascades can have different terrain inputs. "
                      "Commands and whole-image differences cannot establish per-caster depth, alpha or motion.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("culled")
    parser.add_argument("full")
    parser.add_argument("--ordinary")
    parser.add_argument("--also", nargs=2, action="append", default=[], metavar=("CULLED", "FULL"))
    try:
        report = verify(**vars(parser.parse_args()))
    except (OSError, ValueError, KeyError, TypeError, IndexError, AttributeError) as exc:
        parser.error(str(exc))
    print(json.dumps(report, indent=2, allow_nan=False))
    return 0 if report["state"] == "observed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
