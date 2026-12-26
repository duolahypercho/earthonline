"""Offline integration tests using the sandbox native reviewer."""
import gzip
import json
import tempfile
import unittest
from pathlib import Path

from osm_tiles import BOX, LOGS, geographic_trace, location, orientation, run, survey_ways


class Tiles(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # Reuse the current native serialization schema for a synthetic way.
        cls.sample = json.loads((BOX / "check/sixWalks/place_06/source.json").read_bytes())

    def setUp(self):
        LOGS.mkdir(parents=True, exist_ok=True)
        work = tempfile.TemporaryDirectory(dir=LOGS)
        self.addCleanup(work.cleanup)
        self.root = Path(work.name)
        self.out = self.root / "queue.json"
        self.survey = self.root / "survey.json"
        self.tags = {"highway": "primary", "oneway": "yes", "lanes": "1"}
        self.survey.write_text(json.dumps({"ways": {"9007199254740993": self.tags}}))

    def tile(self, name, direction="Forward", lanes=2, x=0):
        path = self.root / name / "source.json"
        path.parent.mkdir()
        source = {key: value if not isinstance(value, list) else []
                  for key, value in self.sample.items()}
        source["frame"] = dict(center_lat=-23, center_lon=179.9,
                               m_per_deg_lat=100000, m_per_deg_lon=80000, scale=2)
        source["ways"] = [dict(self.sample["ways"][0], id="9007199254740993",
                               highway="primary", name="", oneway=direction,
                               lanes=lanes, lanes_forward=None, lanes_backward=None,
                               points=[[x, 100], [x + 10, 50]])]
        path.write_text(json.dumps(source))
        return path

    def report(self, *tiles):
        run(tiles, self.survey, self.out)
        return json.loads(self.out.read_bytes())

    def test_duplicate_way_ids_keep_both_occurrences(self):
        a, b = self.tile("a"), self.tile("b", x=500)
        report = self.report(a, b, a)
        self.assertEqual(report["coverage"]["distinct_ways"], 1)
        self.assertEqual(report["coverage"]["occurrences"], 2)
        self.assertEqual(len(report["flags"]), 1)
        issue = report["flags"][0]
        self.assertEqual(issue["source_key"], "osm:way:9007199254740993")
        self.assertEqual(issue["kind"], "lane_count_conflict")
        self.assertEqual(len(issue["evidence"]), 2)
        self.assertEqual(issue["evidence"][0]["location"][0]["lat"], -23.001)
        self.assertEqual(issue["evidence"][1]["location"][0]["lon"], 179.90625)
        original = self.out.read_bytes()
        self.report(b, a)
        self.assertEqual(self.out.read_bytes(), original)

    def test_import_direction_disagreement_is_not_overwritten(self):
        a, b = self.tile("a"), self.tile("b", direction="Reverse")
        issues = {item["kind"]: item for item in self.report(a, b)["flags"]}
        self.assertEqual(len(issues["direction_conflict"]["evidence"]), 1)
        self.assertEqual(len(issues["tile_direction_disagreement"]["evidence"]), 2)
        self.assertEqual(issues["direction_conflict"]["evidence"][0]["model"]["oneway"], "Reverse")

    def test_conflicting_imports_and_raw_surveys(self):
        a, b = self.tile("a", lanes=1), self.tile("b", lanes=2)
        survey = self.root / "surveys"
        survey.mkdir()
        for name, lanes in (("a", "1"), ("b", "2")):
            (survey / (name + ".json")).write_text(json.dumps(
                {"ways": {"9007199254740993": dict(self.tags, lanes=lanes)}}))
        self.survey = survey
        issues = self.report(a, b)["flags"]
        self.assertEqual({i["kind"] for i in issues},
                         {"survey_disagreement", "tile_lane_disagreement"})
        self.assertTrue(all(len(i["evidence"]) == 2 for i in issues))

    def test_missing_resurvey_does_not_inherit_neighbor(self):
        a, b = self.tile("a"), self.tile("b")
        survey = self.root / "surveys"
        survey.mkdir()
        (survey / "a.json").write_bytes(self.survey.read_bytes())
        self.survey = survey
        report = self.report(a, b)
        self.assertEqual(report["coverage"]["missing_observations"], 1)
        issue = next(x for x in report["flags"] if x["kind"] == "missing_tags")
        self.assertIsNone(issue["evidence"][0]["tags"])
        self.assertIsNone(issue["evidence"][0]["basis"]["mapped_total"])

    def test_missing_lane_count_is_never_inferred(self):
        self.survey.write_text(json.dumps({"ways": {"9007199254740993": {"highway": "primary"}}}))
        issue = self.report(self.tile("a"))["flags"][0]
        self.assertEqual(issue["severity"], "estimate")
        self.assertEqual(issue["evidence"][0]["basis"]["direction"], "unspecified")
        self.assertIsNone(issue["evidence"][0]["basis"]["mapped_total"])
        self.survey.write_text(json.dumps({"ways": {"9007199254740993":
                                                     {"highway": "primary", "oneway": "yes"}}}))
        issue = self.report(self.root / "a")["flags"][0]
        self.assertEqual(issue["kind"], "oneway_width_only")
        self.assertIsNone(issue["evidence"][0]["basis"]["mapped_total"])

    def test_overpass_stream_and_compressed_xml(self):
        a = self.tile("a")
        self.survey.write_text(json.dumps({"elements": [
            {"type": "node", "id": 7, "tags": {"name": "x" * 70000}},
            {"type": "way", "id": 9007199254740993, "tags": self.tags},
            {"type": "relation", "id": 8}]}))
        first = self.report(a)["flags"][0]
        self.survey = self.root / "raw.osm.gz"
        with gzip.open(self.survey, "wt") as stream:
            stream.write('<osm version="0.6"><node id="7" lat="1" lon="1"/>'
                         '<way id="9007199254740993"><nd ref="7"/>'
                         '<tag k="highway" v="primary"/><tag k="oneway" v="yes"/>'
                         '<tag k="lanes" v="1"/></way></osm>')
        second = self.report(a)["flags"][0]
        self.assertEqual(first["id"], second["id"])
        self.assertEqual(first["evidence"][0]["tags"], second["evidence"][0]["tags"])

    def test_conflicting_source_tags_rejected_without_overwrite(self):
        a = self.tile("a")
        self.report(a)
        before = self.out.read_bytes()
        self.survey.write_text('{"ways":{"9007199254740993":{"lanes":"1"},'
                               '"9007199254740993":{"lanes":"2"}}}')
        with self.assertRaises(ValueError):
            self.report(a)
        self.assertEqual(self.out.read_bytes(), before)

    def test_incomplete_map_is_not_evidence_of_absence(self):
        self.survey.write_text('{"elements":[{"type":"way","id":17}')
        with self.assertRaises(ValueError):
            list(survey_ways(self.survey))

    def test_unambiguous_reversed_and_ordered_traces(self):
        a, b = self.tile("a"), self.tile("b")
        doc = json.loads(b.read_text())
        doc["ways"][0]["points"].reverse()
        b.write_text(json.dumps(doc))
        result = self.report(a, b)
        flag = next(f for f in result["flags"] if f["kind"] == "tile_trace_reversed")
        self.assertEqual(flag["severity"], "review")
        self.assertEqual(len(flag["evidence"]), 2)
        self.assertEqual(flag["evidence"][0]["trace_order"]["imported"],
                         flag["evidence"][1]["trace_order"]["imported"][::-1])
        self.assertEqual(result, self.report(b, a))
        self.assertNotIn("tile_trace_reversed", self.report(a)["coverage"]["by_kind"])

    def test_clipped_traces_need_two_distinct_anchors(self):
        frame = dict(center_lat=0., center_lon=0., m_per_deg_lat=110574., m_per_deg_lon=111320.)
        def trace(points):
            return geographic_trace(frame, points)
        whole = trace([[0, 0], [30, 0], [60, 0]])
        self.assertEqual(orientation(whole, trace([[42, 0], [8, 0]])), "reversed")
        self.assertEqual(orientation(whole, trace([[8, 0], [42, 0]])), "ordered")
        self.assertEqual(orientation(whole, trace([[80, 0], [40, 0]])), "reversed")
        self.assertIsNone(orientation(whole, trace([[80, 0], [60, 0]])))
        self.assertIsNone(orientation(whole, trace([[30, -5], [30, 5]])))
        self.assertIsNone(orientation(whole, trace([[0, 2], [60, 2]])))
        self.assertIsNone(orientation(whole, trace([[0, 0], [15, 0], [0, 0]])))
        self.assertIsNone(orientation(whole, []))

    def test_raw_xml_uses_original_node_order(self):
        a = self.tile("a")
        data = json.loads(a.read_text())
        trace = geographic_trace(data["frame"], data["ways"][0]["points"])
        self.survey = self.root / "map.osm.gz"
        with gzip.open(self.survey, "wt") as stream:
            stream.write('<osm version="0.6">')
            for i, (lat, lon) in enumerate(trace):
                stream.write(f'<node id="{i+1}" lat="{lat}" lon="{lon}"/>')
            stream.write('<way id="9007199254740993"><nd ref="2"/><nd ref="1"/>'
                         '<tag k="highway" v="primary"/><tag k="oneway" v="yes"/>'
                         '<tag k="lanes" v="2"/></way></osm>')
        result = self.report(a)
        self.assertEqual([f["kind"] for f in result["flags"]], ["source_trace_reversed"])
        evidence = result["flags"][0]["evidence"][0]
        self.assertEqual(evidence["trace_order"]["osm"], trace[::-1])
        self.assertEqual(evidence["model"]["oneway"], "Forward")

    def test_overpass_geometry_and_same_order(self):
        a = self.tile("a")
        data = json.loads(a.read_text())
        points = geographic_trace(data["frame"], data["ways"][0]["points"])
        geometry = [dict(lat=lat, lon=lon) for lat, lon in points]
        way = dict(type="way", id=9007199254740993, tags=dict(self.tags, lanes="2"))
        for order, expected in [(geometry, []), (geometry[::-1], ["source_trace_reversed"])]:
            self.survey.write_text(json.dumps({"elements": [dict(way, geometry=order)]}))
            self.assertEqual([f["kind"] for f in self.report(a)["flags"]], expected)

    def test_different_frames_and_dateline(self):
        a = geographic_trace(dict(center_lat=0., center_lon=179.9999,
            m_per_deg_lat=110574., m_per_deg_lon=111320.), [[0., 0.], [40., 0.]])
        b = geographic_trace(dict(center_lat=0., center_lon=-179.9999,
            m_per_deg_lat=110574., m_per_deg_lon=111320.), [[17.736, 0.], [-22.264, 0.]])
        self.assertEqual(orientation(a, b), "reversed")

    def test_overpass_nodes_without_inline_geometry(self):
        a = self.tile("a")
        data = json.loads(a.read_text())
        points = geographic_trace(data["frame"], data["ways"][0]["points"])
        nodes = [dict(type="node", id=i, lat=lat, lon=lon)
                 for i, (lat, lon) in enumerate(points, start=1)]
        way = dict(type="way", id=9007199254740993, tags=dict(self.tags, lanes="2"), nodes=[2, 1])
        self.survey.write_text(json.dumps({"elements": [way, *nodes]}))
        self.assertEqual([f["kind"] for f in self.report(a)["flags"]], ["source_trace_reversed"])
        self.survey.write_text(json.dumps({"elements": [way, nodes[0]]}))
        self.assertEqual(self.report(a)["flags"], [])

    def test_split_disagreement_requires_comparable_traces_and_complete_counts(self):
        a = self.tile("a", direction="Both", lanes=4)
        b = self.tile("b", direction="Both", lanes=4)
        self.survey.write_text(json.dumps({"ways": {"9007199254740993":
                                                     {"highway": "primary", "lanes": "4"}}}))
        for path, forward, backward in ((a, 3, 1), (b, 1, 3)):
            data = json.loads(path.read_text())
            data["ways"][0].update(lanes_forward=forward, lanes_backward=backward)
            path.write_text(json.dumps(data))
        self.assertEqual([f["kind"] for f in self.report(a, b)["flags"]],
                         ["tile_lane_split_disagreement"])
        data["ways"][0]["lanes_forward"] = None
        b.write_text(json.dumps(data))
        self.assertEqual(self.report(a, b)["flags"], [])
        data["ways"][0]["lanes_forward"] = 1
        data["ways"][0]["points"].reverse()
        b.write_text(json.dumps(data))
        self.assertEqual([f["kind"] for f in self.report(a, b)["flags"]], ["tile_trace_reversed"])

    def test_invalid_frame_has_no_invented_anchor(self):
        frame = dict(center_lat=0, center_lon=0, m_per_deg_lat=1, m_per_deg_lon=0)
        self.assertIsNone(location(frame, [[1, 2]]))
        self.assertIsNone(location(frame, []))


if __name__ == "__main__":
    unittest.main()
