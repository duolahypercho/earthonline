# SPDX-License-Identifier: Apache-2.0
"""Gate complete individual level-walk intervals at the native clock."""
import math

from studio_roll import _record


class LevelAudit:
    """The planted patch alone cannot detect a foot that teleports across a gap."""

    def __init__(self):
        self.count = 0
        self.previous = self.previous_delta = self.last_tick = None
        self.material = {}
        self.patches = None

    def sample(self, raw, interval):
        out = dict(issues=[], complete=False, loaded=[0, 0], displacement_mm={}, second_mm={})
        try:
            self.measure(raw, interval, out)
        except (ArithmeticError, KeyError, TypeError, ValueError, IndexError) as error:
            out["issues"].append(f"Level walk evidence incomplete. {error}")
            self.previous = self.previous_delta = self.patches = None
        self.count += 1
        self.last_tick = raw.get("tick")
        return out

    def measure(self, raw, interval, out):
        sole, tick = raw["sole"], raw["tick"]
        if type(tick) is not int or interval.get("end_tick") != tick:
            raise ValueError("Interval does not end on this frame")
        if len(sole["touching"]) != 2 or len(sole["low_m"]) != 2:
            raise ValueError("Missing a shoe")
        low = sole["low_m"]
        if not all(type(x) in (int, float) and math.isfinite(x) for x in low):
            raise ValueError("Invalid sole height")
        if abs(min(low)) >= .0001 or not any(sole["touching"]):
            out["issues"].append("Missing planted support or penetration at the 0.1 mm limit")
        for side, patch in enumerate(sole["touching"]):
            if bool(patch) != (low[side] <= 1.e-5):
                raise ValueError("Sole height and patch disagree")
            out["loaded"][side] = len(patch)
            if not patch:
                continue
            _record(raw, side)
            loaded = [position[1] for _, position in patch]
            if (min(loaded) <= -.0001 or max(loaded) > 1.e-5
                    or abs(min(loaded) - low[side]) > 1.e-5):
                raise ValueError("Loaded vertex outside the floor tolerance")
            for v, point, weight in sole["material"][side]:
                key = (sole["base_vertex"], side, v)
                binding = (tuple(point), weight)
                if self.material.setdefault(key, binding) != binding:
                    raise ValueError("Tread identity changed")
        if self.count == 0 and interval["contact_status"] != "start":
            raise ValueError("Missing initial contact")
        # Collect all frames in world space, including the swing and switches
        # between distinct heel/forefoot patches. Green removes the travel.
        origin = raw["track_origin_m"]
        points = {}
        expected = {48: "LeftLeg", 49: "LeftFoot", 50: "LeftToeBase",
                    52: "RightLeg", 53: "RightFoot", 54: "RightToeBase"}
        if len(raw["joints"]) != 55:
            raise ValueError("Expected all 55 fitted joints")
        for j, name in expected.items():
            joint = raw["joints"][j]
            if joint["name"] != name:
                raise ValueError("Unexpected lower-body landmark")
            xyz = tuple(a+b for a,b in zip(joint["xyz"],origin,strict=True))
            if len(xyz) != 3 or not all(math.isfinite(x) for x in xyz):
                raise ValueError("Invalid leg joint")
            points[j] = xyz
        if self.count and (tick != self.last_tick+1 or interval["contact_status"] != "native"):
            self.previous_delta = None
            self.previous = points
            self.patches = sole["touching"]
            out["reason"] = "Inspect adjacent ticks at 60 fps for a continuous walk check"
            return
        if self.previous is not None:
            delta = {}
            for j, xyz in points.items():
                name = raw["joints"][j]["name"]
                dx = tuple(1000*(a-b) for a,b in zip(xyz,self.previous[j]))
                step = math.hypot(*dx)
                out["displacement_mm"][name] = step
                delta[j] = dx
                if j in (49, 50, 53, 54) and step > 100.:
                    out["issues"].append(f"{name} moves {step:.2f} mm in a tick")
                if self.previous_delta is not None:
                    d2 = math.dist(dx, self.previous_delta[j])
                    out["second_mm"][name] = d2
                    # Keep the ankle and toe history through a contact
                    # gap, even if the material pivot resets on release.
                    limit = 30. if j in (48, 52) else 50.
                    if d2 > limit:
                        out["issues"].append(f"{name} second difference {d2:.2f} mm at {tick-1}")
            self.previous_delta = delta
            for side, patch in enumerate(sole["touching"]):
                if not (patch and self.patches[side]):
                    continue
                if interval["shared"][side]:
                    drift = interval["drift_mm"][side]
                else:
                    drift = (interval["roll"][side] or {}).get("least_mm")
                if drift is None or not math.isfinite(drift):
                    raise ValueError("Missing planted material displacement")
                if drift >= 1.:
                    out["issues"].append(f"Shoe displacement {drift:.3f} mm")
            if out["second_mm"]:
                snap = interval["peak_snap_deg_s2"]
                if (not isinstance(snap, dict) or snap.get("tick") != tick-1
                        or type(snap.get("index")) is not int or not 0 <= snap["index"] < 55
                        or snap.get("joint") != raw["joints"][snap["index"]]["name"]
                        or type(snap.get("value")) not in (int, float)
                        or not math.isfinite(snap["value"]) or snap["value"] < 0.):
                    raise ValueError("Missing native angular acceleration")
        elif self.count:
            out["issues"].append("Missing previous joint positions")
        self.patches = sole["touching"]
        self.previous = points
        out["complete"] = True
