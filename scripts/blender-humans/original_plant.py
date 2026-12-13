"""(--shared-skeleton) Plant the crowd walk's feet for the rehearsal.

The crowd's walk holds its stance foot about 24 mm above the floor, lets it
creep 1-2.5 mm a frame, and its shoe tip goes under the floor at toe-off.
From the clip itself, each foot's flat stance is found: the frames where its
ankle and toe joints are both nearly still on the ground. The rehearsal's
travel is fitted to those frames, so the clip's own stance foot stands as
still as it can. Through each stance the foot is held in one world pose, set
down on the floor, with short blends either side. The pelvis drops when a
leg cannot reach, each leg is solved again in its own bend plane, and
outside a stance the shoe is lifted out of the floor.
"""
import math

import numpy as np
from mathutils import Matrix

from original_rig import JOINT_NAMES

FEET = ((47, 48, 49, 50), (51, 52, 53, 54))  # thigh, calf, foot, toe
STILL = 0.15    # of the walking speed: a joint this slow is planted
RAMP = 0.08     # of a cycle, blended in before and out after a stance
SOLE = 0.002    # m: the planted sole, as high as in the bind
CLEAR = 0.001   # m: the shoe's lowest point everywhere else


def ease(t):
    t = min(1., max(0., t))
    return t * t * (3. - 2. * t)


class Plant:
    def __init__(self, body, joints, rest, motion, sample, point):
        self.rest, self.sample, self.point = rest, sample, point
        self.length = [b.length for b in joints]
        self.seconds = motion["seconds"][0]
        self.n = len(motion["walk"])
        self.clip = [sample("walk", k / self.n) for k in range(self.n)]
        self.shoes = [self._shoe(body, side) for side in (0, 1)]
        self.given = self.stride = motion["stride"]
        self.windows = self._windows()
        self.stride = self._fit()
        self.windows = self._windows()
        self.anchors = {}

    def travel(self, cycle):
        return Matrix.Translation(self.point(0., 0., (cycle - 1.) * self.stride))

    def _shoe(self, body, side):
        """Rest points carried by the foot and toe alone, with their weights."""
        _, _, foot, toe = FEET[side]
        f, t = (body.vertex_groups[JOINT_NAMES[j]].index for j in (foot, toe))
        co, wf, wt = [], [], []
        for v in body.data.vertices:
            w = {g.group: g.weight for g in v.groups}
            a, b = w.get(f, 0.), w.get(t, 0.)
            if a + b > 0.99:
                co.append(v.co[:])
                wf.append(a / (a + b))
                wt.append(b / (a + b))
        assert len(co) > 100, ("too few shoe points", side, len(co))
        return np.array(co), np.array(wf)[:, None], np.array(wt)[:, None]

    def lowest(self, side, foot, toe):
        co, wf, wt = self.shoes[side]
        a, b = np.array(foot), np.array(toe)
        p = wf * (co @ a[:3, :3].T + a[:3, 3]) + wt * (co @ b[:3, :3].T + b[:3, 3])
        return p[:, 2].min()

    def _joint(self, k, j):
        """Joint j at clip frame k (any integer), with the travel."""
        cycle = k / self.n
        return (self.travel(cycle) @ self.clip[k % self.n][j]) @ self.rest[j].translation

    def _windows(self):
        """Per foot, the longest run of frames (around the cycle) where both
        its ankle and toe joints move slower than STILL of the walk."""
        n, dt = self.n, self.seconds / self.n
        limit = STILL * self.stride / self.seconds
        out = []
        for _, _, foot, toe in FEET:
            still = []
            for k in range(n):
                fast = False
                for j in (foot, toe):
                    d = self._joint(k + 1, j) - self._joint(k - 1, j)
                    fast |= math.hypot(d.x, d.y) / (2. * dt) >= limit
                still.append(not fast)
            assert any(still) and not all(still), still
            best = (0, 0)
            for start in range(n):
                if still[start] and not still[start - 1]:
                    run = 0
                    while still[(start + run) % n]:
                        run += 1
                    best = max(best, (run, start), key=lambda r: r[0])
            run, start = best
            assert run >= n // 4, ("stance too short", run, n)
            out.append((start / n, (start + run - 1) / n))
        return out

    def _fit(self):
        """The stride that best holds the clip's stance feet still: the
        slope of their clip-space forward position over the cycle."""
        slopes, counts = [], []
        for side, (_, _, foot, _) in enumerate(FEET):
            s, e = self.windows[side]
            ks = range(round(s * self.n), round(e * self.n) + 1)
            c = np.array([k / self.n for k in ks])
            y = np.array([(self.clip[k % self.n][foot] @ self.rest[foot].translation).y for k in ks])
            slopes.append(np.polyfit(c, y, 1)[0])
            counts.append(len(ks))
        # Travel runs along -y in Blender; a still foot cancels it.
        return float(np.average(slopes, weights=counts))

    def _weight(self, side, cycle):
        s, e = self.windows[side]
        best = (0., 0)
        for k in range(math.floor(cycle) - 1, math.floor(cycle) + 2):
            a, b = s + k, e + k
            if a <= cycle <= b:
                w = 1.
            elif cycle < a:
                w = ease(1. - (a - cycle) / RAMP)
            else:
                w = ease(1. - (cycle - b) / RAMP)
            if w > best[0]:
                best = (w, k)
        return best

    def _anchor(self, side, k):
        """The foot and toe held through stance k: the clip's pose at the
        middle of the stance, set down on the floor."""
        if (side, k) not in self.anchors:
            s, e = self.windows[side]
            mid = 0.5 * (s + e) + k
            skin = [self.travel(mid) @ m for m in self.sample("walk", mid)]
            _, _, foot, toe = FEET[side]
            down = Matrix.Translation((0., 0., SOLE - self.lowest(side, skin[foot], skin[toe])))
            self.anchors[side, k] = (down @ skin[foot], down @ skin[toe])
        return self.anchors[side, k]

    def __call__(self, skin, cycle):
        rest, length = self.rest, self.length
        weights = [self._weight(side, cycle) for side in (0, 1)]
        drop = 0.
        for _ in range(6):
            moved = [Matrix.Translation((0., 0., -drop)) @ m for m in skin]
            targets = []
            for side, (_, _, foot, toe) in enumerate(FEET):
                w, k = weights[side]
                f, t = moved[foot], moved[toe]
                if w > 0.:
                    af, at = self._anchor(side, k)
                    f, t = f.lerp(af, w), t.lerp(at, w)
                low = self.lowest(side, f, t)
                if low < CLEAR:
                    lift = Matrix.Translation((0., 0., CLEAR - low))
                    f, t = lift @ f, lift @ t
                targets.append((f, t))
            need = 0.
            for side, (thigh, calf, foot, _) in enumerate(FEET):
                d = (moved[thigh] @ rest[thigh].translation) - (targets[side][0] @ rest[foot].translation)
                reach = length[thigh] + length[calf] - 0.0005
                h2 = d.x * d.x + d.y * d.y
                assert h2 < reach * reach, ("foot out of reach", cycle, side)
                need = max(need, d.z - math.sqrt(reach * reach - h2))
            if need <= 1e-7:
                break
            drop += need
        else:
            raise AssertionError(("pelvis drop did not settle", cycle, need))
        self.last_drop = drop
        for side, (thigh, calf, foot, toe) in enumerate(FEET):
            f, t = targets[side]
            hip = moved[thigh] @ rest[thigh].translation
            ankle = f @ rest[foot].translation
            was_knee = moved[calf] @ rest[calf].translation
            was_ankle = moved[foot] @ rest[foot].translation
            a, b = length[thigh], length[calf]
            axis = ankle - hip
            distance = axis.length
            along = (distance * distance + a * a - b * b) / (2. * distance)
            axis.normalize()
            pole = was_knee - hip
            normal = (pole - axis * axis.dot(pole)).normalized()
            knee = hip + axis * along + normal * math.sqrt(max(0., a * a - along * along))
            for j, head, old, new in ((thigh, hip, was_knee - hip, knee - hip),
                                      (calf, knee, was_ankle - was_knee, ankle - knee)):
                q = old.rotation_difference(new) @ moved[j].to_quaternion()
                m = q.to_matrix().to_4x4()
                m.translation = head - q @ rest[j].translation
                moved[j] = m
            moved[foot], moved[toe] = f, t
        return moved
