"""Behavioral fixtures for OSM way order, lane counts, arcs and taper identity."""
import unittest

from review_transitions import audit, directions


def fixture(drop=False, reverse=False):
    ways = [
        dict(id="11", refs=["1", "2"], xy=[[-10, 0], [0, 0]],
             tags=dict(highway="primary", oneway="yes", lanes="2" if drop else "1")),
        dict(id="12", refs=["2", "3"], xy=[[0, 0], [10, 0]],
             tags=dict(highway="primary", oneway="yes", lanes="1" if drop else "2")),
    ]
    if reverse:
        ways[1]["refs"].reverse()
        ways[1]["xy"].reverse()
        ways[1]["tags"]["oneway"] = "-1"
    reference = dict(ways=ways, sha256="fixture", attribution="synthetic")
    records = dict(ways={w["id"]: w["tags"] for w in ways})
    corridors = [dict(id=i, source_way_ids=[way["id"]], roundabout=False)
                 for i, way in enumerate(ways)]
    legs = [dict(corridor_idx=0, at_start=False, out_dir=[-1, 0]),
            dict(corridor_idx=1, at_start=not reverse, out_dir=[1, 0])]
    network = dict(corridors=corridors,
                   clusters=[dict(id=9, center=[0, 0], kind="ThroughJoint", legs=legs,
                                  signalized=False)])
    incoming = [101, 102] if drop else [101]
    outgoing = [201] if drop else [201, 202]
    lanes = []
    for index, ids in enumerate((incoming, outgoing)):
        for lane_id in ids:
            lanes.append(dict(id=lane_id, corridor_id=index, kind="Travel", role="AllMovements",
                              direction=-1 if index and reverse else 1,
                              centerline_3d=[[0, 0, 0], [10, 0, 0]]))
    arcs = [dict(id=src + dst, from_lane_id=src, to_lane_id=dst,
                 junction_id=9, movement="Through", legal=True)
            for src in incoming for dst in outgoing]
    taper = dict(kind="Drop2To1" if drop else "Split1To2", from_lane_id=102 if drop else 101,
                 to_lane_ids=[101] if drop else outgoing, start_s=6, length_m=4)
    merges = [dict(id=33, dropping_lane_id=102, continuing_lane_id=101,
                   start_s=6, end_s=10)] if drop else []
    graph = dict(lanes=lanes, turn_arcs=arcs, tapers=[taper], merges=merges)
    return reference, records, network, graph


def check(data):
    return audit(*data, 120, [0, 0, 0])


def kinds(data):
    return [flag["kind"] for flag in check(data)["flags"]]


class TransitionReview(unittest.TestCase):
    def test_directions_require_explicit_counts(self):
        self.assertEqual(directions({"lanes": "2"}), {1: None, -1: None})
        self.assertEqual(directions({"lanes": "2", "oneway": "-1"}), {1: 0, -1: 2})
        self.assertEqual(directions({"lanes:forward": "1", "lanes:backward": "2"}),
                         {1: 1, -1: 2})

    def test_reverse_way_and_corridor(self):
        for drop in (False, True):
            for reverse in (False, True):
                result = check(fixture(drop, reverse))
                self.assertEqual(result["flags"], [])
                self.assertEqual(len(result["verified_examples"]), 1)
                example = result["verified_examples"][0]
                self.assertEqual(example["outgoing"]["direction"], "backward" if reverse else "forward")
                self.assertEqual(example["osm_node_ids"], ["2"])

    def test_missing_arc_and_wrong_junction(self):
        data = fixture()
        data[3]["turn_arcs"][0]["junction_id"] = 10
        self.assertEqual(kinds(data), ["missing_continuation"])

    def test_restricted_arc(self):
        data = fixture()
        data[3]["turn_arcs"][0]["legal"] = False
        self.assertEqual(kinds(data), [])
        self.assertEqual(check(data)["coverage"]["restricted_pairs"], 1)

    def test_missing_split_and_malformed_span(self):
        data = fixture()
        data[3]["tapers"][0]["to_lane_ids"] = [201, 203]
        self.assertEqual(kinds(data), ["missing_split_taper"])
        data = fixture()
        data[3]["tapers"][0]["length_m"] = 0
        self.assertEqual(kinds(data), ["invalid_split_taper"])

    def test_drop_requires_merge_and_same_stations(self):
        data = fixture(drop=True)
        data[3]["merges"].clear()
        self.assertEqual(kinds(data), ["missing_merge"])
        data = fixture(drop=True)
        data[3]["tapers"].clear()
        self.assertEqual(kinds(data), ["missing_drop_taper"])
        data = fixture(drop=True)
        data[3]["tapers"][0]["start_s"] = 5
        self.assertEqual(kinds(data), ["invalid_drop_taper"])

    def test_interior_source_node_is_a_branch(self):
        data = fixture()
        data[0]["ways"][1]["refs"].insert(0, "4")
        data[0]["ways"][1]["xy"].insert(0, [0, 10])
        data[3]["tapers"].clear()
        result = check(data)
        self.assertEqual(result["flags"], [])
        self.assertEqual(result["coverage"]["branch_nodes"], 1)
        self.assertEqual(result["verified_examples"], [])

    def test_built_intersection_is_review_only(self):
        data = fixture()
        joint = data[2]["clusters"][0]
        joint["kind"] = "Standard"
        joint["legs"].append(dict(corridor_idx=0, at_start=True, out_dir=[0, 1]))
        data[3]["tapers"].clear()
        self.assertEqual(kinds(data), ["transition_at_built_intersection"])

    def test_oneway_conflict(self):
        data = fixture()
        data[0]["ways"][1]["tags"]["oneway"] = "-1"
        self.assertEqual(kinds(data), ["forbidden_direction"])

    def test_unmatched_joint_is_visible(self):
        data = fixture()
        data[2]["clusters"].clear()
        self.assertEqual(kinds(data), ["unresolved_transition"])

    def test_merged_opposing_carriageway(self):
        data = fixture()
        data[2]["corridors"][0]["source_way_ids"].append("14")
        data[0]["ways"][1]["tags"]["oneway"] = "-1"
        self.assertEqual(kinds(data), [])

    def test_mismatched_record_tags(self):
        data = fixture()
        data[1]["ways"]["11"] = dict(highway="primary", lanes="3")
        with self.assertRaises(ValueError):
            check(data)


if __name__ == "__main__":
    unittest.main()
