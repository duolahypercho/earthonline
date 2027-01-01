"""Comparisons preserve emitter response, page identity and frozen settings."""
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from earth_perf import radiosity_receipts as rr


def probe():
    return dict(page=5, source={"source": {"rt_key": "Static(10)"}, "slot": 6}, face=1, primitive=8,
                material=2, normal=120, flags=3, geometry=4, depth=.5, position_m=[1., 2., 3.], direct=[1.]*3,
                indirect=[.5]*3, integrated=True, changes=0, history="retained")


def clip():
    return [dict(view=dict(camera=[0]*5, time_of_day=14), frame=i, card_probes=dict(samples=[probe()]))
            for i in range(7)]


class CardProbe(unittest.TestCase):
    def test_returned_source_and_response_are_independent_of_steady_variance(self):
        a = clip()
        for row in a[3:]:
            row["card_probes"]["samples"][0].update(direct=[2.]*3, history="capture_changed")
        b = deepcopy(a)
        for row in b[3:]:
            row["card_probes"]["samples"][0]["indirect"] = [1.]*3
        a[4]["card_probes"]["samples"][0]["indirect"] = [.6]*3
        b[5]["card_probes"]["samples"][0]["source"]["source"]["rt_key"] = "Static(1)"
        report = rr.compare(a, b)
        self.assertEqual(report["classes"]["static"]["count"], 6)
        self.assertEqual(report["classes"]["returned"]["count"], 1)
        self.assertEqual(report["light_changes"][0]["response_ticks"], 1)
        self.assertEqual(report["steady"][0]["variance"], 0.)
        a[3]["card_probes"]["samples"][0]["history"] = "retained"
        with self.assertRaisesRegex(ValueError, "Changed light"):
            rr.compare(a, b)

    def test_invalid_history_or_missing_owner_never_establishes_a_match(self):
        tap = probe()
        radio = dict(filter=dict(effective=1., fallback=None), counts=dict(filter_changed=False),
                     probes=dict(frame=3, probe=[2,2], samples=[tap]))
        row = dict(lumen_evidence=dict(surface_cache=dict(radiosity=radio, frames=3, cards=6)))
        out = dict(state="recorded", submissions=dict(radiosity="submitted"))
        rr.attach(out, row, True)
        for bad in (dict(changes=2), dict(source={"source":{"model":6}}), dict(page=6), dict(direct=[None]*3)):
            tap.clear()
            tap.update(probe())
            tap.update(bad)
            with self.assertRaises(ValueError):
                rr.attach(out, row, True)
        tap.update(probe())
        radio["filter"]["effective"] = 0.
        with self.assertRaisesRegex(ValueError, "history"):
            rr.attach(out, row, False)
        radio["probes"]["frame"] = 2
        with self.assertRaisesRegex(ValueError, "Stale"):
            rr.attach(out, row, False)

    def test_pairs_only_the_same_card_surface_and_requires_selected_control(self):
        a = clip()[0]
        a.update(state="recorded", card_settings=dict(multiview=True, fallback=None), tasks={
            "P-L07":dict(counters=dict(multiview={}, pages=10, valid=17)), "P-L09":dict(counters={})})
        rr.verify_controls(a, {"lighting/cards.multiview":True})
        with self.assertRaisesRegex(ValueError, "Wrong card"):
            rr.verify_controls(a, {"lighting/cards.multiview":False})
        b = deepcopy(a)
        b["card_probes"]["samples"][0]["direct"] = [2.]*3
        row = rr.compare_capture([a], [b])["frames"][0]
        self.assertEqual((row["state"], row["different"]), ("matched", 1))
        b["card_probes"]["samples"][0]["position_m"][0] += .01
        b["tasks"]["P-L07"]["counters"]["pages"] += 1
        row = rr.compare_capture([a], [b])["frames"][0]
        self.assertEqual((row["state"], row["paired"]), ("page_count_changed", 0))

    def test_frozen_layer_compares_only_strength(self):
        with tempfile.TemporaryDirectory() as root:
            root = Path(root)
            dest = root / "capture/settings-layer.json"
            dest.parent.mkdir()

            def normalize(value, other):
                doc = dict(schema="eo-scoped-settings/1", at=dict(world={rr.KEY:value,"other":other}))
                dest.write_text(json.dumps(doc))
                meta = dict(path="capture/settings-layer.json", sha256=hashlib.sha256(dest.read_bytes()).hexdigest())
                flags, args = {}, ["--settings-layer", "route.json"]
                rr.layer(root, dict(layer=meta), args, flags)
                self.assertIs(flags[rr.KEY], bool(value))
                dest.write_text("{}")
                with self.assertRaisesRegex(ValueError, "Changed"):
                    rr.layer(root, dict(layer=meta), args, flags)
                return args
            self.assertEqual(normalize(1, 1), normalize(0, 1))
            self.assertNotEqual(normalize(1, 1), normalize(0, 2))
