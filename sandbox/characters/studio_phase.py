# SPDX-License-Identifier: Apache-2.0
"""Measure coordination inside uninterrupted alternating walking strides."""

import math
from statistics import median


def _component(values):
    """Angle and size of the once-per-stride component in degrees or mm."""
    n = len(values)
    mean = math.fsum(values)/n
    if not math.isfinite(mean):
        raise ValueError("Invalid stride channel")
    x = math.fsum((v-mean)*math.cos(math.tau*i/n) for i,v in enumerate(values))
    y = math.fsum((v-mean)*math.sin(math.tau*i/n) for i,v in enumerate(values))
    return math.atan2(y,x), 2*math.hypot(x,y)/n


def _delay(values, reference):
    """Positive means later. Leave a missing or tiny harmonic ungraded."""
    phase, size = _component(values)
    base, amplitude = _component(reference)
    if min(size, amplitude) < 0.05:
        return None
    return math.remainder(phase-base, math.tau)*len(values)/math.tau


def _summary(values):
    known = [v for v in values if v is not None]
    if not known:
        return dict(count=0)
    return dict(min=min(known), median=median(known), max=max(known), count=len(known))


def describe(frames, observed, hz):
    """Use one set of disjoint same-foot intervals, omitting the duplicate endpoint."""
    if not observed:
        return None
    rows = []
    start = frames[0]["tick"]
    for stride in observed["strides"][::2]:
        a, b = stride["start"], stride["end"]
        if a < start or b-start >= len(frames) or b-a < 4 or (rows and rows[-1]["end"] != a):
            raise ValueError("Non-contiguous measured strides")
        clip = frames[a-start:b-start]
        if any(f["tick"] != t for t,f in enumerate(clip,a)) or frames[b-start]["tick"] != b:
            raise ValueError("Missing stride samples")
        body = [f["body"] for f in clip]

        def channel(name):
            return [r[name] for r in body]

        def span(name):
            values = channel(name)
            return max(values)-min(values)

        metrics = {name+"_range": span(name) for name in (
            "hip_yaw", "hip_roll", "shoulder_yaw", "shoulder_roll", "relative_yaw",
            "head_roll", "head_yaw", "face_pitch", "hip_height_mm", "head_height_mm",
            "spine_lean", "left_knee", "right_knee", "left_elbow", "right_elbow")}
        for axis in ("yaw", "roll"):
            # Follow the hip and shoulder lines separately. Peak timing
            # alone is ambiguous when one side pauses near its limit.
            shoulders = channel("shoulder_"+axis)
            opposing = [-v for v in channel("hip_"+axis)]
            metrics["shoulder_vs_opposed_hip_"+axis+"_ticks"] = _delay(shoulders, opposing)
            metrics["head_vs_shoulder_"+axis+"_ticks"] = _delay(channel("head_"+axis), shoulders)
        if all("chest_yaw" in r and "chest_roll" in r for r in body):
            for axis in ("yaw", "roll"):
                metrics["chest_"+axis+"_range"] = span("chest_"+axis)
                delta = [math.remainder(r["shoulder_"+axis]-r["chest_"+axis],360.) for r in body]
                metrics["shoulder_vs_chest_"+axis+"_range"] = max(delta)-min(delta)
        for side, other in (("left","right"), ("right","left")):
            thigh = channel(other+"_thigh")
            wrist = [r[side+"_wrist_mm"] - r[side+"_shoulder_mm"] for r in body]
            for name, values in (("upper_arm", channel(side+"_arm")),
                                 ("forearm", channel(side+"_forearm")), ("wrist", wrist)):
                metrics[side+"_"+name+"_delay_ticks"] = _delay(values, thigh)
            forearm = channel(side+"_forearm")
            metrics[side+"_forearm_after_arm_ticks"] = _delay(forearm, channel(side+"_arm"))
            metrics[side+"_wrist_after_forearm_ticks"] = _delay(wrist, forearm)
            metrics[side+"_wrist_travel_mm"] = max(wrist)-min(wrist)
        rows.append(dict(start=a,end=b,metrics=metrics))
    if not rows:
        return None
    channels = sorted(set.intersection(*(set(r["metrics"]) for r in rows)))
    metrics = {name: _summary([r["metrics"][name] for r in rows]) for name in channels}
    # A freely walking chain with no measurable movement warrants a review.
    # Estimates and phase sign are never anatomical acceptance criteria.
    quiet = [k for k in channels if (k.endswith("_range") or k.endswith("_travel_mm"))
             and metrics[k].get("max", math.inf) < 1.e-4]
    return dict(hz=hz, cycles=len(rows), reference="opposite thigh, positive is later",
                comparisons="Named pairs use the second part as reference. Opposed hip reverses the hip line.",
                units="degrees except _mm and _ticks", start=rows[0]["start"],
                end=rows[-1]["end"], static_channels=quiet, summary=metrics)


if __name__ == "__main__":
    import unittest

    class Tests(unittest.TestCase):
        def test_phase_direction(self):
            ref = [math.sin(math.tau*i/60) for i in range(60)]
            for lag in (-4,0,1,3,8):
                sample = [37. + 4.*ref[(i-lag)%60] + 7.*ref[(2*i)%60] for i in range(60)]
                self.assertAlmostEqual(_delay(sample, ref), lag)
            self.assertIsNone(_delay([3.]*60,ref))
            self.assertIsNone(_delay([ref[2*i%60] for i in range(60)],ref))
            self.assertRaises(ValueError,_component,[0.,math.nan,1.])

        def test_disjoint_clocks(self):
            from collections import defaultdict
            f = []
            for tick in range(121):
                b = defaultdict(float)
                b["head_yaw"] = 1. if tick < 120 else 50.
                b["right_thigh"] = math.sin(math.tau*tick/60)
                b["left_arm"] = 8.*math.sin(math.tau*(tick-3)/60)
                b["left_forearm"] = math.sin(math.tau*(tick-5)/60)
                b["left_wrist_mm"] = 400.*math.sin(math.tau*(tick-6)/60)
                b["hip_roll"] = -b["right_thigh"]
                b["shoulder_roll"] = 2.*math.sin(math.tau*(tick+4)/60)
                b["head_roll"] = math.sin(math.tau*(tick+3)/60)
                f.append(dict(tick=15+tick, body=b))
            obs = dict(strides=[dict(start=a, end=a+60) for a in [15,45,75]])
            q = describe(f, obs, 60)
            self.assertEqual(q["cycles"],2)
            self.assertEqual(q["end"],135)
            self.assertIn("head_yaw_range", q["static_channels"])
            self.assertAlmostEqual(q["summary"]["left_upper_arm_delay_ticks"]["median"],3.)
            self.assertEqual(q["summary"]["right_forearm_delay_ticks"],dict(count=0))
            for field,ticks in (("left_forearm_after_arm_ticks",2.),("left_wrist_after_forearm_ticks",1.),
                                ("shoulder_vs_opposed_hip_roll_ticks",-4.),("head_vs_shoulder_roll_ticks",1.)):
                self.assertAlmostEqual(q["summary"][field]["median"], ticks)
            self.assertEqual(q["summary"]["head_vs_shoulder_yaw_ticks"],dict(count=0))
            f[10]["tick"] += 1
            self.assertRaises(ValueError,describe,f,obs,60)
            self.assertIsNone(describe([],None,60))

    unittest.main()
