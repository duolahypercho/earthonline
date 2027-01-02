"""Focused receipt tests. No native executable or GPU required."""
import hashlib
import json
from pathlib import Path
import struct
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from earth_perf import graph_compare as g


def audit(graph):
    comparison = dict(reduced_cuts=1, parent_cuts=1, source_open_edges=5, changed_edges=0,
                      corner_and_centroid_samples=240, max_sample_error_m=.02, cuts_over_bound=0)
    parent = dict(id=2, source=60, children=60, cut=40 if graph else 50, bound_m=.1,
                  comparison=dict(comparison))
    row = dict(object=7, source_sha256="a"*64, source=60, roots=parent["cut"], bound_m=.1,
               comparison=comparison, first_parent=parent,
               nodes=[[0, 3, 30, 30], [1, 3, 30, 30], [2, 0, 60, parent["cut"]]])
    return dict(graph=graph, summary=dict(comparison), objects=[row])


def clusters(cook, idx, level):
    enabled = cook["graph"]
    missed = int(level == "fallback")
    serial = idx*30+1
    feedback = dict(state="measured" if enabled else "unavailable", source_shading_active=enabled,
                    submitted_serial=serial, consumed_serial=serial, source_serial=serial if enabled else None)
    cut = cook["objects"][0]["roots"]
    graph = dict(state="active" if enabled else "disabled", parents=1, roots=1, build_ms=3,
                 boundary_audit=dict(cook["summary"]), max_root_error_bound_m=.1,
                 source_triangles=60, root_triangles=cut)
    assembly = dict(supplier="memory", miss_fallback_triangles=cut*missed,
                    pinned_triangles=0 if level == "split" else cut,
                    resident_child_triangles=60 if level == "split" else 0, resident_leaf_detail_triangles=0)
    runtime = dict(graph_partition=graph, feedback=feedback, fallback=None, overflow=0,
                   static_assembly=assembly if enabled else None)
    pages = dict(layout_cache_hit=False, requested=True, applied=True, fallback=None,
                 nanite_lod=enabled, nanite_groups=enabled, runtime=runtime)
    roster = dict(camera=enabled, camera_fallback=None, static_objects=1,
                  static_clusters=3, cluster_capacity=3, sample_stride=1)
    visible = [dict(id=2, object=7, min=[0,0,0], max=[0,0,0], level=level,
                    error_px=.25 if idx == 1 else 5)]
    split = int(level == "split")
    rejected = []
    for i in range(2):
        if split:
            visible.append(dict(id=i, object=7, level="pinned", error_px=0))
        else:
            rejected.append(dict(id=i, object=7, reason="ancestor level selected" if not missed else "missing ancestor page"))
    return dict(nanite_pages=pages, roster=roster, submitted_serial=serial, consumed_serial=serial,
                cache_hit=False, shared_geometry=True, visible_samples=visible,
                clusters=3, visible=1+split, coarse=1+split, fine=0, fallback=missed, groups_drawn=1-split,
                groups_refined=split, source_triangles=60, triangles=60 if split else cut, missing_pages=missed,
                kit_visible=0, kit_fine=0, kit_triangles=0, kit_source_triangles=0, kit_parent_triangles=0,
                **({"rejected_samples": rejected} if rejected else {}))


def write(folder, mode):
    folder.mkdir()
    (folder / "capture").mkdir()
    (folder / "bend").mkdir()
    keys = [dict(t=n/2, eye=[0,0,z], look_at=[0,0,0]) for n, z in enumerate([1,20,1])]
    plan = dict(name="bend", seconds=1, keys=keys, fov=90, fps=2)
    raw = json.dumps([plan]).encode()
    (folder / "capture/clip.json").write_bytes(raw)
    commit = "c"*40
    args = ["--clip", "path.json", "--play-look", "--virtual-shadow-maps", "--cluster-view",
            "--no-cluster-cache", "--no-model-lods"]
    if mode == "ordinary":
        args += ["--no-virtual-geometry", "--no-shared-geometry", "--no-nanite-pages", "--no-nanite-lod",
                 "--no-nanite-city", "--no-cluster-models", "--no-cluster-geometry"]
    else:
        args += ["--virtual-geometry", "--shared-geometry", "--nanite-pages",
                 "--nanite-lod" if mode == "graph" else "--no-nanite-lod", "--nanite-city", "--cluster-models"]
    camera = dict(path="capture/clip.json", sha256=hashlib.sha256(raw).hexdigest())
    (folder / "inputs.json").write_text(json.dumps(dict(args=args, camera=camera, commits={"game":commit})))
    build = dict(profile="release", commit=commit, checkout_commit=commit, exe_sha256="1"*64,
                 checkout_changed_tracked_files=0)
    seq = dict(seconds=1, keys=keys, fov_deg=90, sim_fps=60, written_fps=2, written_frames=3)
    clip = dict(sequence=seq, mode="clip", name="bend", command_line=args, build=build,
                switches=dict(play_look=True), settle_at_start=dict(settled=True), day_of_year=265,
                world_time_s=120, width=100, height=100, time_of_day=13, weather="clear", frames=[])
    cold = audit(mode == "graph") if mode != "ordinary" else None
    png = b"\x89PNG\r\n\x1a\n"+struct.pack(">I4sII", 13, b"IHDR", 100, 100)+b"\0\0\0\0IEND\xaeB\x60\x82"
    for i, level in enumerate(["split", "coarse", "fallback"]):
        path = f"bend/{i:04}.png"
        (folder / path).write_bytes(png)
        frame = dict(frame=i, sim_frame=i*30, t_s=i/2, eye=keys[i]["eye"], pitch_rad=0, yaw_rad=0, file=path)
        if cold:
            frame["cluster_geometry"] = clusters(cold, i, level)
        clip["frames"].append(frame)
    (folder / "result.log").write_text(g.PREFIX+json.dumps(cold)+"\n" if cold else "")
    (folder / "bend.json").write_text(json.dumps(clip))


class GraphCompare(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.runs = [Path(folder.name) / name for name in ("graph", "control", "ordinary")]
        for path in self.runs:
            write(path, path.name)
        self.active, self.off, self.plain = self.runs

    def edit(self, run, change):
        path = run / "bend.json"
        clip = json.loads(path.read_bytes())
        change(clip)
        path.write_text(json.dumps(clip))

    def test_cold_parent_switch_and_page_miss_are_independent(self):
        report = g.compare(*self.runs, require_fallback=True)
        self.assertEqual(report["state"], "observed")
        self.assertEqual(report["coarse_and_split"], [7])
        self.assertEqual(report["page_miss_fallback"], [7])
        self.assertEqual(report["comparisons"]["control"]["matched_root_triangles"], 50)
        self.assertEqual(report["comparisons"]["graph"]["matched_root_triangles"], 40)
        self.edit(self.active, lambda c: c["frames"][2].update(cluster_geometry=clusters(audit(True), 2, "split")))
        self.assertEqual(g.compare(*self.runs)["page_miss_fallback"], [])
        self.assertEqual(g.compare(*self.runs, require_fallback=True)["state"], "incomplete")

    def test_no_split_cannot_pass_on_registration_or_misses(self):
        self.edit(self.active, lambda c: c["frames"][0].update(cluster_geometry=clusters(audit(True), 0, "fallback")))
        self.assertEqual(g.compare(*self.runs)["state"], "incomplete")

    def test_matching_id_cannot_hide_changed_source(self):
        cook = audit(False)
        cook["objects"][0]["source_sha256"] = "b"*64
        (self.off / "result.log").write_text(g.PREFIX+json.dumps(cook))
        with self.assertRaisesRegex(ValueError, "different source"):
            g.compare(*self.runs)

    def test_changed_edges_and_over_bound_are_reported(self):
        cook = audit(True)
        row = cook["objects"][0]
        for summary in [cook["summary"], row["comparison"], row["first_parent"]["comparison"]]:
            summary.update(changed_edges=4, cuts_over_bound=1, max_sample_error_m=.15)
        (self.active / "result.log").write_text(g.PREFIX+json.dumps(cook))
        def update(c):
            for f in c["frames"]:
                f["cluster_geometry"]["nanite_pages"]["runtime"]["graph_partition"]["boundary_audit"] = cook["summary"]
        self.edit(self.active, update)
        report = g.compare(*self.runs)
        self.assertEqual(report["state"], "incomplete")
        self.assertIn("graph: 4 changed_edges", report["gaps"])
        self.assertIn("graph: 1 cuts_over_bound", report["gaps"])

    def test_rejects_wrong_runtime_or_projections(self):
        for mutate, expected in [
            (lambda c: c.update(cache_hit=True), "stale"),
            (lambda c: c.update(consumed_serial=0), "stale"),
            (lambda c: c["nanite_pages"]["runtime"]["graph_partition"].update(root_triangles=61), "cold cook"),
            (lambda c: c["visible_samples"][0].update(error_px=2), "project"),
            (lambda c: c["visible_samples"][0].update(object=100), "static sample"),
        ]:
            with self.subTest(expected):
                def patch(clip):
                    c = clusters(audit(True), 0, "split")
                    mutate(c)
                    clip["frames"][0]["cluster_geometry"] = c
                self.edit(self.active, patch)
                with self.assertRaisesRegex(ValueError, expected):
                    g.compare(*self.runs)

    def test_unseen_mesh_does_not_prove_a_control_draw(self):
        def hide(clip):
            for frame in clip["frames"]:
                c = frame["cluster_geometry"]
                c.update(visible=0, coarse=0, groups_drawn=0, groups_refined=0, fallback=0, missing_pages=0,
                         triangles=0, source_triangles=0, rejected_samples=[
                             dict(id=i, object=7, reason="inactive object") for i in range(3)])
                del c["visible_samples"]
        self.edit(self.off, hide)
        report = g.compare(*self.runs)
        self.assertEqual(report["state"], "incomplete")
        self.assertEqual(report["matched_graph_parents"][0]["paired_draw_frames"], [])

    def test_fallback_requires_assembly(self):
        self.edit(self.active, lambda c: c["frames"][2]["cluster_geometry"]["nanite_pages"]["runtime"]
                  ["static_assembly"].update(miss_fallback_triangles=0))
        with self.assertRaisesRegex(ValueError, "assembled"):
            g.compare(*self.runs)

    def test_active_split_rejects_missing_members_even_if_another_child_draws(self):
        def remove(clip, reason):
            c = clusters(audit(True), 0, "split")
            child = c["visible_samples"].pop()
            c.update(visible=1, coarse=1, rejected_samples=[dict(id=child["id"], object=7, reason=reason)])
            c["nanite_pages"]["runtime"]["static_assembly"]["resident_child_triangles"] = 30
            clip["frames"][0]["cluster_geometry"] = c
        for reason in ("ancestor level selected", "missing ancestor page", "inactive object", "unknown"):
            with self.subTest(reason=reason):
                self.edit(self.active, lambda clip: remove(clip, reason))
                with self.assertRaisesRegex(ValueError, "packet"):
                    g.compare(*self.runs)
        # A real child can be culled. Its sibling alone cannot prove a full transition.
        for reason in ("outside frustum", "backface cone", "below pixel threshold"):
            with self.subTest(reason=reason):
                self.edit(self.active, lambda clip: remove(clip, reason))
                report = g.compare(*self.runs)
                self.assertEqual(report["state"], "incomplete")
                self.assertEqual(report["coarse_and_split"], [])
                first = report["matched_graph_parents"][0]["graph_selections"][0]
                self.assertEqual(first["covered_source_triangles"], 30)
                self.edit(self.active, lambda clip: clip["frames"][2].update(
                    cluster_geometry=clusters(audit(True), 2, "split")))
                self.assertEqual(g.compare(*self.runs)["state"], "observed")
                self.edit(self.active, lambda clip: clip["frames"][2].update(
                    cluster_geometry=clusters(audit(True), 2, "fallback")))

    def test_ancestor_and_child_cannot_both_draw(self):
        def overlap(clip):
            c = clip["frames"][1]["cluster_geometry"]
            c["rejected_samples"].pop(0)
            c["visible_samples"].append(dict(id=0, object=7, level="pinned", error_px=0))
            c.update(visible=2, coarse=2, triangles=70, source_triangles=90)
            c["nanite_pages"]["runtime"]["static_assembly"]["resident_child_triangles"] = 30
        self.edit(self.active, overlap)
        with self.assertRaisesRegex(ValueError, "without split parent"):
            g.compare(*self.runs)

    def test_unrelated_leaf_cannot_supply_a_completely_culled_split(self):
        cook = audit(True)
        row = cook["objects"][0]
        row.update(source=70, roots=50)
        row["nodes"].append([3, 0, 10, 10])
        tree = g.topology({7: row})
        c = clusters(cook, 0, "split")
        runtime = c["nanite_pages"]["runtime"]
        runtime["graph_partition"]["roots"] = 2
        runtime["static_assembly"].update(pinned_triangles=10, resident_child_triangles=0)
        static = {i: dict(object=7, reason="outside frustum") for i in (0, 1)}
        static.update({2: dict(object=7, level="split"), 3: dict(object=7, level="pinned")})
        self.assertEqual(g.verify_cut(c, static, tree, True), {0: 0, 1: 0, 2: 0, 3: 10})

    def test_nested_packets_follow_submitted_descendants_and_fallback(self):
        row = audit(True)["objects"][0]
        row.update(source=90, roots=50)
        row["comparison"]["parent_cuts"] = 2
        row["nodes"][2][1] = 5
        row["nodes"].extend([[3, 5, 30, 20], [4, 0, 90, 50]])
        tree = g.topology({7: row})
        c = clusters(audit(True), 0, "split")
        actual = c["nanite_pages"]["runtime"]["static_assembly"]
        actual.update(resident_leaf_detail_triangles=30)
        static = {i: dict(object=7, level=level) for i, level in
                  enumerate(("pinned", "pinned", "split", "fine", "split"))}
        self.assertEqual(g.verify_cut(c, static, tree, True)[4], 90)
        static[2]["level"] = "fallback"
        c["groups_drawn"] = 1
        actual.update(resident_child_triangles=40, miss_fallback_triangles=40)
        with self.assertRaisesRegex(ValueError, "without split parent"):
            g.verify_cut(c, static, tree, True)
        for i in (0, 1):
            static[i] = dict(object=7, reason="missing ancestor page")
        self.assertEqual(g.verify_cut(c, static, tree, True)[4], 90)

    def test_join_rejects_incomplete_tables_samples_and_wrong_assembly(self):
        for nodes in (None, [[0, 3, 30, 30], [2, 0, 60, 40]],
                      [[0, 3, 30, 30], [0, 3, 30, 30], [2, 0, 60, 40]],
                      [[0, 3, 30, 30], [1, 3, 29, 29], [2, 0, 60, 40]]):
            with self.subTest(nodes=nodes):
                cook = audit(True)
                cook["objects"][0]["nodes"] = nodes
                (self.active / "result.log").write_text(g.PREFIX+json.dumps(cook))
                with self.assertRaisesRegex(ValueError, "topology|packet|duplicate"):
                    g.compare(*self.runs)
        (self.active / "result.log").write_text(g.PREFIX+json.dumps(audit(True)))
        self.edit(self.active, lambda clip: clip["frames"][0]["cluster_geometry"]["nanite_pages"]["runtime"]
                  ["static_assembly"].update(resident_child_triangles=30, pinned_triangles=30))
        with self.assertRaisesRegex(ValueError, "assembled"):
            g.compare(*self.runs)
        self.edit(self.active, lambda clip: clip["frames"][0].update(cluster_geometry=clusters(audit(True), 0, "split")))
        self.edit(self.active, lambda clip: clip["frames"][1]["cluster_geometry"]["rejected_samples"].pop())
        with self.assertRaisesRegex(ValueError, "incomplete"):
            g.compare(*self.runs)

    def test_manifest_cannot_hide_changed_launch(self):
        self.edit(self.active, lambda c: c["command_line"].append("--underwater"))
        with self.assertRaisesRegex(ValueError, "recorded inputs"):
            g.compare(*self.runs)

    def test_control_must_have_graph_disabled_even_if_it_has_a_parent(self):
        self.edit(self.off, lambda c: c["frames"][0]["cluster_geometry"]["nanite_pages"]
                  ["runtime"]["graph_partition"].update(state="active"))
        with self.assertRaisesRegex(ValueError, "cold cook"):
            g.compare(*self.runs)

    def test_missing_or_reused_audit_fails(self):
        path = self.off / "result.log"
        audit_line = path.read_text()
        for text in ["", audit_line*2]:
            path.write_text(text)
            with self.assertRaisesRegex(ValueError, "one fresh"):
                g.compare(*self.runs)

    def test_ordinary_is_a_real_paired_camera(self):
        self.edit(self.plain, lambda c: c.update(world_time_s=50))
        with self.assertRaisesRegex(ValueError, "clock"):
            g.compare(*self.runs)
        self.edit(self.plain, lambda c: c["command_line"].append("--nanite-lod"))
        with self.assertRaisesRegex(ValueError, "nanite-lod"):
            g.compare(*self.runs)
        self.edit(self.plain, lambda c: c["command_line"].pop())
        (self.plain / "bend/0001.png").unlink()
        with self.assertRaises(FileNotFoundError):
            g.compare(*self.runs)
