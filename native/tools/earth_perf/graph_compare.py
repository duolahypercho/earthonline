"""Compare saved cold --clip runs with graph groups, ordinary groups and no clusters.

From native, run python3 -B -m tools.earth_perf.graph_compare GRAPH CONTROL ORDINARY.
The first two runs must have --cluster-view --no-cluster-cache, differing only
in --nanite-lod. The third disables clustered geometry for a camera control.
"""
import argparse
from collections import defaultdict, namedtuple
import json
import math
from pathlib import Path
import re
import sys

from . import proof
from .light_receipts import clip_plan, clip_frame, clip_sequence, count, finite, flag, require, xyz
if __package__ == "earth_perf":
    from critic import cluster_feedback
else:
    from ..critic import cluster_feedback


PREFIX = "startup: cluster cut boundaries "
TOTALS = ("reduced_cuts", "parent_cuts", "source_open_edges", "changed_edges",
          "corner_and_centroid_samples", "cuts_over_bound")
ERROR = "max_sample_error_m"
TOGGLES = ("virtual-geometry", "shared-geometry", "nanite-pages", "nanite-lod",
           "nanite-city", "cluster-models", "cluster-geometry")


def summary(rows):
    rows = list(rows)
    return {**{k: sum(r[k] for r in rows) for k in TOTALS},
            ERROR: max((r[ERROR] for r in rows if r[ERROR] is not None), default=None)}


def measurements(row, label):
    m, bound = row["comparison"], row["bound_m"]
    require(finite(bound) and bound >= 0 and all(count(m[k]) for k in TOTALS),
            f"{label}: invalid error bound or cut counts")
    cuts, samples = m["reduced_cuts"], m["corner_and_centroid_samples"]
    require(m["parent_cuts"] <= cuts and m["cuts_over_bound"] <= cuts and samples % 4 == 0
            and (samples >= 4 * cuts and finite(m[ERROR]) and m[ERROR] >= 0
                 if cuts else m == summary([])), f"{label}: invalid triangle measurements")
    return m


def read_audit(folder, mode):
    audits = []
    with (folder / "result.log").open(errors="replace") as lines:
        for line in lines:
            require(not proof.renderer_error(line), f"{mode}: renderer failure")
            if line.startswith(PREFIX):
                audits.append(json.loads(line[len(PREFIX):]))
    if mode == "ordinary":
        require(not audits, "ordinary draw unexpectedly audited a cluster cook")
        return {}
    require(len(audits) == 1, f"{mode}: expected one fresh static boundary audit, got {len(audits)}")
    audit, objects, parents = audits[0], {}, set()
    require(audit["graph"] is (mode == "graph"), f"{mode}: wrong cook")
    for row in audit["objects"]:
        obj = row["object"]
        label = f"{mode} object {obj}"
        require(count(obj) and obj not in objects and re.fullmatch("[0-9a-f]{64}", row["source_sha256"])
                and count(row["source"]) and count(row["roots"]) and 0 < row["roots"] <= row["source"],
                f"{label}: invalid or duplicated source")
        objects[obj] = row
        m = measurements(row, label)
        first = row["first_parent"]
        require((first is not None) == (m["parent_cuts"] > 0), f"{label}: missing or stale parent")
        if first is not None:
            part = measurements(first, label)
            require(all(count(first[k]) for k in ("id", "source", "children", "cut"))
                    and first["id"] not in parents and 0 < first["cut"] < first["children"] <= first["source"] <= row["source"]
                    and 0 < first["bound_m"] <= row["bound_m"]
                    and part["reduced_cuts"] == part["parent_cuts"] == 1
                    and part["corner_and_centroid_samples"] == 4 * first["source"]
                    and all(part[k] <= m[k] for k in (*TOTALS, ERROR)),
                    f"{label}: inconsistent parent topology or samples")
            parents.add(first["id"])
    require(objects and summary(r["comparison"] for r in objects.values()) == audit["summary"],
            f"{mode}: startup totals disagree with object rows")
    return objects


Node = namedtuple("Node", "object parent source cut")


def topology(objects):
    """Decode the cold selector table. Children precede parents in both cooks."""
    nodes, groups = {}, defaultdict(list)
    for obj, mesh in objects.items():
        roots = source = 0
        parents, last = 0, -1
        table = mesh.get("nodes")
        require(table, f"object {obj}: missing cold cut topology")
        for i, link, original, cut in table:
            require(all(count(v) for v in (i, link, original, cut)) and last < i and i not in nodes
                    and (link == 0 or i < link - 1) and 0 < cut <= original,
                    f"object {obj}: invalid or duplicate cluster {i}")
            last = i
            nodes[i] = Node(obj, link - 1, original, cut)
            if link:
                groups[link - 1].append(i)
            else:
                roots += cut
                source += original
            if i in groups:
                parents += 1
                packet = [nodes[k] for k in groups[i]]
                children = sum(k.cut for k in packet)
                require(2 <= len(packet) <= 4 and all(k.object == obj for k in packet)
                        and sum(k.source for k in packet) == original and cut < children,
                        f"object {obj}: invalid sibling packet at {i}")
                if parents == 1:
                    first = mesh["first_parent"]
                    require(first and (first["id"], first["source"], first["cut"], first["children"])
                            == (i, original, cut, children), f"object {obj}: first parent packet mismatch")
        require(roots == mesh["roots"] and source == mesh["source"]
                and parents == mesh["comparison"]["parent_cuts"], f"object {obj}: incomplete cut topology")
    require(set(nodes) == set(range(len(nodes))) and groups.keys() <= nodes.keys()
            and all(node.parent < 0 or nodes[node.parent].object == node.object for node in nodes.values()),
            "missing cluster or cross-object parent")
    return nodes, groups


def verify_cut(c, static, tree, enabled):
    """Count only submitted descendants. Culling is legal but supplies no coverage."""
    nodes, groups = tree
    require(static.keys() == nodes.keys(), "static samples disagree with cold topology")
    runtime = c["nanite_pages"]["runtime"]
    graph = runtime["graph_partition"]
    require(sum(node.parent < 0 for node in nodes.values()) == graph["roots"], "wrong static root count")
    assembly = dict(pinned_triangles=0, resident_child_triangles=0, resident_leaf_detail_triangles=0,
                    miss_fallback_triangles=0)
    covered, active = {}, {}
    drawn = 0
    for i, node in nodes.items():
        row = static[i]
        level, reason = row.get("level"), row.get("reason")
        require(row["object"] == node.object, f"cluster {i}: wrong cold owner")
        routed = reason != "inactive object"
        require(active.setdefault(node.object, routed) == routed, f"cluster {i}: mixed inactive and active packet")
        parent_split = node.parent < 0 or static[node.parent].get("level") == "split"
        if not level:
            culled = reason in ("outside frustum", "below pixel threshold") or (reason == "backface cone" and i not in groups)
            blocked = reason in ("missing ancestor page", "ancestor level selected")
            require(not routed or culled or (blocked and not parent_split),
                    f"cluster {i}: missing member of active packet ({reason})")
            covered[i] = 0
            continue
        require(parent_split, f"cluster {i}: child drawn without split parent")
        if level == "split":
            require(i in groups, f"cluster {i}: split leaf")
            covered[i] = sum(covered[k] for k in groups[i])
            continue
        require((level == "pinned") == (node.cut == node.source)
                and (i not in groups or level in ("coarse", "fallback")), f"cluster {i}: invalid cut")
        covered[i] = node.source
        drawn += i in groups
        if level == "fine":
            assembly["resident_leaf_detail_triangles"] += node.source
        else:
            assembly["resident_child_triangles" if node.parent >= 0 else "pinned_triangles"] += node.cut
            if level == "fallback":
                assembly["miss_fallback_triangles"] += node.cut
    require(drawn <= c["groups_drawn"], "selected parents exceed actual draws")
    if enabled:
        # Only exact pinned patches can emit fewer faces than their cold cut.
        patches = runtime.get("tessellated_patches")
        if patches is not None:
            emitted = runtime["tessellated_triangles"]
            require(count(patches) and count(emitted) and patches <= emitted <= 4*patches
                    <= assembly["pinned_triangles"], "invalid adaptive patch counts")
            assembly["pinned_triangles"] -= 4*patches - emitted
        actual = runtime["static_assembly"]
        require(actual and actual["supplier"] in ("memory", "repacked_cache", "physical_cache")
                and all(count(actual[key]) and actual[key] == value for key, value in assembly.items()),
                "cold cut disagrees with assembled static triangles")
    return covered


def runtime(c, mode, objects, previous):
    enabled = mode == "graph"
    pages, roster = c["nanite_pages"], c["roster"]
    live = pages["runtime"]
    graph, feedback = live["graph_partition"], live["feedback"]
    require(c["cache_hit"] is pages["layout_cache_hit"] is False and c["shared_geometry"] is True
            and pages["requested"] is pages["applied"] is True and not pages["fallback"]
            and pages["nanite_lod"] is pages["nanite_groups"] is enabled,
            f"{mode}: stale, unsupported or incorrect page layout: {pages.get('fallback')}")
    require(roster["static_objects"] == len(objects) and roster["sample_stride"] == 1
            and count(roster["static_clusters"]) and 0 < roster["static_clusters"] <= c["clusters"],
            f"{mode}: incomplete static cluster roster")
    total = summary(r["comparison"] for r in objects.values())
    expected = "disabled" if not enabled else ("active" if total["parent_cuts"] else "no_merged_groups")
    require(graph["state"] == expected and graph["boundary_audit"] == total
            and graph["parents"] == total["parent_cuts"]
            and graph["source_triangles"] == sum(r["source"] for r in objects.values())
            and graph["root_triangles"] == sum(r["roots"] for r in objects.values())
            and graph["max_root_error_bound_m"] == max(r["bound_m"] for r in objects.values())
            and count(graph["roots"]) and len(objects) <= graph["roots"] <= roster["static_clusters"]
            and finite(graph["build_ms"]) and graph["build_ms"] >= 0,
            f"{mode}: frame graph disagrees with cold cook ({graph.get('state')})")
    serial = c["submitted_serial"]
    require(count(serial) and serial > previous and serial == c["consumed_serial"]
            == feedback["submitted_serial"] == feedback["consumed_serial"]
            and feedback["state"] != "skipped", f"{mode}: stale frame feedback")
    if enabled:
        require(feedback["state"] == "measured" and feedback["source_serial"] == serial
                and feedback["source_shading_active"] is True and roster["camera"] is True
                and not roster["camera_fallback"] and not live["fallback"] and live["overflow"] == 0,
                f"graph: inactive camera or traversal: {roster.get('camera_fallback') or live.get('fallback') or feedback['state']}")
    else:
        require(roster["camera"] is False and feedback["state"] in ("measured", "unmeasured", "unavailable")
                and (feedback["state"] == "unavailable" or feedback["source_serial"] == serial),
                "control: unexpected camera route or stale source serial")
    return serial


def selections(clip, frame, objects, enabled, history, tree):
    c = frame["cluster_geometry"]
    limit = c["roster"]["static_clusters"]
    # No cache lookup. Reuse the ordinary per-sample selection and bank checks.
    cluster_feedback.selections(c, None, None, set())
    visible, rejected = c.get("visible_samples", []), c.get("rejected_samples", [])
    require(len(visible) == c["visible"] + c["groups_refined"]
            and all("level" in r and "reason" not in r for r in visible)
            and all("level" not in r and r.get("reason") for r in rejected), "invalid sample classification")
    static = {}
    for row in visible + rejected:
        i = row["id"]
        require(count(i) and count(row["object"]), "bad sample identity")
        if i < limit:
            require(i not in static and row["object"] in objects, "unregistered or duplicate static sample")
            static[i] = row
    require(len(static) == limit and {r["object"] for r in static.values()} == objects.keys(),
            "incomplete visible and rejected static roster")
    scale = cluster_feedback.camera(clip, frame, clip["height"])
    covered = verify_cut(c, static, tree, enabled)
    missed = 0
    for obj, mesh in objects.items():
        parent = mesh["first_parent"]
        if not parent:
            continue
        row = static.get(parent["id"])
        require(row and row["object"] == obj, f"object {obj}: parent absent or owned by another mesh")
        level = row.get("level")
        if level is None:
            continue
        require(level in ("split", "coarse", "fallback") and xyz(row["min"]) and xyz(row["max"])
                and all(a <= b for a, b in zip(row["min"], row["max"])), "invalid parent decision")
        factor = scale(row["min"], row["max"], enabled)
        expected = 3.4028234663852886e38 if math.isinf(factor) else factor * parent["bound_m"]
        require(math.isclose(row["error_px"], expected, rel_tol=1e-4, abs_tol=1e-4),
                f"object {obj}: parent error does not project to this camera")
        history[obj].append(dict(frame=frame["frame"], serial=c["submitted_serial"],
                                 level=level, error_px=row["error_px"],
                                 covered_source_triangles=covered[parent["id"]]))
        missed += parent["cut"] if level == "fallback" else 0
    if missed and enabled:
        assembly = c["nanite_pages"]["runtime"]["static_assembly"]
        require(c["missing_pages"] > 0 and assembly
                and assembly["supplier"] in ("memory", "repacked_cache", "physical_cache")
                and assembly["miss_fallback_triangles"] >= missed,
                "parent fallback absent from assembled triangles")
    draws = {r["object"] for r in visible if r["id"] < limit and r["level"] != "split"}
    return draws, {i: r["object"] for i, r in static.items()}


def controls(args, mode):
    require(flag(args, "cluster-view") and flag(args, "cluster-cache") is False
            and flag(args, "model-lods") is False, f"{mode}: missing cold capture controls")
    for key in TOGGLES:
        if key == "cluster-geometry" and mode != "ordinary":
            continue
        expected = mode == "graph" if key == "nanite-lod" else mode != "ordinary"
        require(flag(args, key) is expected, f"{mode}: wrong {key} switch")


def run(folder, mode):
    specs, shadows, (commit, args, settings) = clip_plan(folder)
    require(len(specs) == 1, "expected one camera sequence per cold launch")
    spec = specs[0]
    clip = json.loads((folder / (spec["name"] + ".json")).read_bytes())
    step = clip_sequence(spec, clip, commit, shadows)
    controls(args, mode)
    argv = clip["command_line"]
    controls(argv, mode)
    require(argv.count("--clip") == 1, f"{mode}: missing captured clip switch")
    expanded = [arg for arg in argv if arg not in ("--virtual-shadow-maps", "--no-virtual-shadow-maps")]
    if expanded[-2:-1] == ["--out"]:
        expanded = expanded[:-2]
    expanded[expanded.index("--clip")+1] = args[args.index("--clip")+1]
    require(expanded[-len(args):] == args, f"{mode}: launch does not match recorded inputs")
    build = clip["build"]
    require(build["commit"] == commit and re.fullmatch("[0-9a-f]{64}", build["exe_sha256"])
            and clip["settle_at_start"]["settled"] is True, f"{mode}: stale release or unsettled start")
    objects = read_audit(folder, mode)
    tree = topology(objects)
    history = {obj: [] for obj, mesh in objects.items() if mesh["first_parent"]}
    cameras, images, visible = [], [], []
    previous, owners = 0, None
    if mode == "ordinary":
        require(clip.get("cluster_geometry") is None, "ordinary control still has cluster geometry")
    for n, frame in enumerate(clip["frames"]):
        view = clip_frame(folder, spec, clip, frame, n, n * step)
        images.append(view.pop("sha256"))
        cameras.append(view)
        c = frame.get("cluster_geometry")
        if mode == "ordinary":
            require(c is None, "ordinary control still has cluster samples")
            continue
        require(c, f"{mode}: missing frame {n} cluster diagnostics")
        cluster_feedback.counters(c, None, clip["frames"][n-1]["cluster_geometry"] if n else {}, set())
        previous = runtime(c, mode, objects, previous)
        draws, current = selections(clip, frame, objects, mode == "graph", history, tree)
        visible.append(draws)
        require(owners is None or current == owners, f"{mode}: static owners changed mid-clip")
        owners = current
    toggles = {prefix + name for prefix in ("--", "--no-") for name in TOGGLES}
    common = [a for a in args if a not in toggles]
    defaults = expanded[1:-len(args)]
    signature = (commit, build["exe_sha256"], common, settings, defaults, shadows, clip["width"], clip["height"],
                 clip["day_of_year"], clip["world_time_s"], cameras)
    return dict(signature=signature, objects=objects, history=history, visible=visible, images=images)


def compare(graph, control, ordinary, *, require_fallback=False):
    active, off, plain = run(graph, "graph"), run(control, "control"), run(ordinary, "ordinary")
    require(active["signature"] == off["signature"] == plain["signature"],
            "release, settings, clock, cameras or common switches differ")
    a, b = active["objects"], off["objects"]
    shared = a.keys() & b.keys()
    require(shared, "no common static mesh IDs")
    gaps, parents, crossings, misses = [], [], [], []
    for obj in sorted(shared):
        require(a[obj]["source_sha256"] == b[obj]["source_sha256"] and a[obj]["source"] == b[obj]["source"],
                f"object {obj}: different source hashes or triangle counts")
        if not a[obj]["first_parent"]:
            continue
        frames = [n for n, (left, right) in enumerate(zip(active["visible"], off["visible"]))
                  if obj in left and obj in right]
        decisions = active["history"][obj]
        levels = {row["level"] for row in decisions if row["frame"] in frames
                  and row["covered_source_triangles"] == a[obj]["first_parent"]["source"]}
        if {"coarse", "split"} <= levels:
            crossings.append(obj)
        if "fallback" in levels:
            misses.append(obj)
        parents.append(dict(graph=a[obj], control=b[obj], paired_draw_frames=frames,
                            graph_selections=decisions, control_selections=off["history"].get(obj, [])))
    unpaired = sorted(obj for obj in a.keys()-shared if a[obj]["first_parent"])
    if unpaired:
        gaps.append(f"graph parents missing identical control sources for {unpaired}")
    if not crossings:
        gaps.append("no matched first parent drawn coarse and fully split with corresponding control draws")
    if require_fallback and not misses:
        gaps.append("no matched graph parent drawn on a missing-page fallback")

    def totals(rows, mode):
        matched = [rows[obj] for obj in shared]
        cold = summary(r["comparison"] for r in rows.values())
        measured = summary(r["comparison"] for r in matched)
        if not measured["reduced_cuts"]:
            gaps.append(f"{mode}: no reduced cuts measured on shared sources")
        if not measured["source_open_edges"]:
            gaps.append(f"{mode}: no open boundary edges measured on shared sources")
        for key in ("changed_edges", "cuts_over_bound"):
            if cold[key]:
                gaps.append(f"{mode}: {cold[key]} {key}")
        failed = [obj for obj, r in rows.items() if any(
            item and item["comparison"][ERROR] is not None and item["comparison"][ERROR] > item["bound_m"]
            for item in (r, r["first_parent"]))]
        if failed:
            gaps.append(f"{mode}: sampled error exceeds declared bounds for {failed}")
        return dict(all_static=cold, unmatched=sorted(rows.keys()-shared), matched=measured,
                    matched_root_triangles=sum(r["roots"] for r in matched))

    results = dict(graph=totals(a, "graph"), control=totals(b, "control"))
    others = [dict(graph=a[obj], control=b[obj]) for obj in sorted(shared) if not a[obj]["first_parent"]]
    commit, exe = active["signature"][:2]
    return dict(state="incomplete" if gaps else "observed", gaps=gaps, commit=commit, exe_sha256=exe,
                matched_objects=len(shared), matched_source_triangles=sum(a[i]["source"] for i in shared),
                comparisons=results, matched_graph_parents=parents, other_matched_meshes=others,
                coarse_and_split=crossings,
                page_miss_fallback=misses, frames=len(active["images"]),
                image_sha256=dict(graph=active["images"], control=off["images"], ordinary=plain["images"]),
                scope="Static cold cooks only. Errors sample source corners and centroids. Changed oriented "
                      "edges test topology. A split requires full source coverage by its own descendants. "
                      "Pre-visibility assembly does not establish winning pixels or visual seams. "
                      "The ordinary route verifies camera coverage only and emits no source hashes.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for which in ("graph", "control", "ordinary"):
        parser.add_argument(which, type=Path)
    parser.add_argument("--require-fallback", action="store_true",
                        help="also require a measured missing-page draw on a matched graph parent")
    try:
        report = compare(**vars(parser.parse_args()))
        print(json.dumps(report, allow_nan=False, indent=2))
        return 2 if report["gaps"] else 0
    except (KeyError, TypeError, IndexError, ValueError, OSError, OverflowError) as error:
        print(f"graph comparison failed: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
