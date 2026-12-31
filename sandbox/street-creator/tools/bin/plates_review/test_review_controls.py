"""Behavior checks for the read-only control review, with no fixture writes."""
import unittest

from review_controls import ROOT, audit, phase_conflicts, sign_groups, signal_nodes


class ControlReview(unittest.TestCase):
    def setUp(self):
        self.crossings = {
            1: dict(center=[0, 0], names={"MAIN STREET", "FIRST AVENUE"}, ways=["123", "456"]),
            2: dict(center=[0, 16], names={"MAIN STREET", "FIRST AVENUE"}, ways=["456", "789"]),
            3: dict(center=[0, 40], names={"MAIN STREET", "FIRST AVENUE"}, ways=["901"]),
        }
        self.nodes = {jid: [{"id": str(jid)}] for jid in self.crossings}
        self.sign = dict(asset_id="S1", sign_category="STOP", intersection="MAIN ST \\ FIRST AVE",
                         point=[3, 3], sign_support="IRON POST")

    def groups(self, *signs):
        return sign_groups({"survey_signs": signs}, self.crossings, {"props": []}, self.nodes)

    def test_split_crossing_keeps_both_candidates(self):
        groups = self.groups(self.sign)
        self.assertEqual(list(groups), [1])
        self.assertEqual([a["junction_id"] for a in groups[1][0]["alternatives"]], ["2"])
        self.assertEqual(groups[1][0]["sign_category"], "STOP")

    def test_isolated_access_and_unnamed_bike_control_are_separate(self):
        access = dict(self.sign, asset_id="S2", intersection="MAIN ST \\ ACCESS RD")
        bike = dict(self.sign, asset_id="S3", intersection=None, corner_side_facing="CENTER ISLAND")
        named_bike = dict(self.sign, asset_id="S4", loc_spec="BIKE LANE WESTBOUND")
        self.assertFalse(self.groups(access, bike, named_bike))

    def test_remote_corner_needs_signal_support(self):
        remote = dict(self.sign, point=[28, 3])
        self.assertFalse(self.groups(remote))
        observed = self.groups(dict(remote, sign_support="SIGNAL POLE"))
        self.assertEqual(observed[1][0]["survey_gap_m"], 28.16)

    def test_signal_node_is_assigned_once(self):
        plans = {key: {"center_xz": row["center"]} for key, row in self.crossings.items()}
        observations = {"osm": [
            dict(id="7", point=[0, 9], tags={"highway": "traffic_signals"}),
            dict(id="8", point=[0, 9], tags={"highway": "stop"}),
            dict(id="9", point=[0, 100], tags={"highway": "traffic_signals"}),
        ]}
        self.assertEqual(signal_nodes(observations, plans), {2: [observations["osm"][0]]})

    def test_shared_phase_requires_opposing_approaches_and_crossing_movements(self):
        approaches = [
            dict(name="Main Street", out_dir=[1, 0], ways={"123"}, lanes={10}),
            dict(name="Main Street", out_dir=[-1, 0], ways={"456"}, lanes={20}),
        ]
        heads = [dict(id=lane, kind="VehicleVertical3", phase_ids=[0], lane_ids=[lane])
                 for lane in (10, 20)]
        graph = dict(turn_arcs=[dict(id=lane, from_lane_id=lane, legal=True, junction_id=1)
                                for lane in (10, 20)],
                     conflicts=[dict(arc_a=10, arc_b=20)])
        plan = dict(junction_id=1, phases=[dict(id=0, vehicle_movements=[], protected_turns=[],
                                                permissive_turns=[10, 20])])

        def conflicts():
            return list(phase_conflicts(plan, approaches, heads, graph))

        self.assertEqual(conflicts()[0]["approach_way_ids"], ["123", "456"])
        heads[1]["phase_ids"] = [1]
        self.assertFalse(conflicts())
        heads[1]["phase_ids"] = [0]
        graph["conflicts"] = []
        self.assertFalse(conflicts())
        graph["conflicts"] = [dict(arc_a=10, arc_b=20)]
        approaches[1]["out_dir"] = [1, 0]
        self.assertFalse(conflicts())

    def test_inventory_is_bound_to_export(self):
        with self.assertRaisesRegex(ValueError, "Inventory does not match"):
            audit(ROOT / "check/sixWalks/place_02", ROOT / "records/unlost3/place_02.json")

    def test_retains_recent_replacement_and_excludes_separate_alley_stop(self):
        report = audit(ROOT / "check/sixWalks/place_02", ROOT / "records/sixWalks/place_02.json")
        flag = next(f for f in report["flags"] if f["kind"] == "signal_stop_inventory")
        self.assertEqual(flag["osm_node_ids"], ["65332836"])
        self.assertEqual(flag["status"], "review")
        self.assertEqual(flag["evidence"]["inventory_action"], "retain_pending_review")
        self.assertNotIn("S129353", flag["sign_ids"])
        plaque = next(s for s in flag["evidence"]["survey_signs"] if s["asset_id"] == "S124208")
        self.assertEqual(plaque["replacement_date"], "2026-01-13T17:10:00.000")

    def test_sloat_sign_scope_and_adjacent_signal_candidates(self):
        report = audit(ROOT / "check/sixWalks/place_06", ROOT / "records/sixWalks/place_06.json")
        flag = next(f for f in report["flags"] if "53162" in f["sign_ids"])
        self.assertEqual(flag["status"], "review")
        self.assertEqual(flag["osm_node_ids"], ["258924396", "258924399", "260327023"])
        self.assertNotIn("53164", flag["sign_ids"])
        self.assertEqual([s["asset_id"] for s in report["explicit_bicycle_controls"]], ["53164"])


if __name__ == "__main__":
    unittest.main()
