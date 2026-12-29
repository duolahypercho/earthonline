# SPDX-License-Identifier: Apache-2.0
"""Small material controls independent of meshes and installed libraries."""
import math
import unittest

from studio_interval import IntervalAudit
from studio_profile import _ground, _unfold, incline
import studio_roll


def axes(x, y, z):
    return [[1.,0.,0.], [0.,1.,0.], [0.,0.,1.], [x,y,z]]


def ridge(tick, x, u):
    # Vary the material fraction while a rigid edge remains over the same
    # crest. A repeated pair of vertex IDs alone does not prove a plant.
    move = (.5-u)*.25
    first, last = (.1+x,.01,move), (.10+x,.01,.25+move)
    edge = dict(ids=[0,1], bind=[[[.1,.01,0.],0.],[[.1,.01,.25],1.]],
                posed=[first,last], u=u, point=[.1+x,.01,.125], gap_m=0., cut=1)
    shoe = dict(mesh="lod1", material=[[],[]], touching=[[],[]], vertex_count=3,
                edge_contacts=[[edge],[]], foot_columns=[[axes(x,0.,move)]*2]*2)
    return dict(tick=tick, sole=shoe, track_origin_m=[0.,.01,.125])


def ramp(tick, z):
    dy = z*.34
    point = [.1,.0,.1+tick*.01]
    posed = [.1,dy,point[2]+z]
    shoe = dict(mesh="lod1", vertex_count=8, material=[[[tick,point,0.]],[]],
                touching=[[[tick,posed]],[]], foot_columns=[[axes(0.,dy,z)]*2]*2)
    return dict(tick=tick, sole=shoe, track_origin_m=[0.,0.,0.])


class Profile(unittest.TestCase):
    def test_knot_does_not_change_origin_or_lose_the_bend(self):
        height = _ground([0,85,0])
        self.assertEqual((height(-3.),height(.25),height(.5),height(2.)), (0.,.085,0.,0.))
        with self.assertRaises(ValueError):
            _ground([0,86])
        surface = _unfold([0,85,0])
        a = surface([0.,0.,-.025])
        b = surface([0.,0.,.625])
        self.assertAlmostEqual(math.dist(a,b), .15+2*math.hypot(.25,.085))

    def test_exact_point_and_changing_fraction(self):
        for proportions in ((.5,.5,.5), (.5,.4998,.4996)):
            audit = IntervalAudit()
            rows = [audit.sample(ridge(t,t*.00065,u)) for t,u in enumerate(proportions)]
            self.assertEqual(rows[1]["shared"][0], int(proportions[0]==proportions[1]))
            self.assertFalse(rows[1]["issues"])
            self.assertTrue(rows[2]["issues"])
            self.assertGreaterEqual(rows[2]["pivot"][0]["least_mm"], 1.29)

    def test_changing_fraction_does_not_hide_sliding_material(self):
        a = ridge(0,0.,.5)
        b = ridge(1,0.,.496)
        self.assertEqual(a["sole"]["edge_contacts"][0][0]["point"], b["sole"]["edge_contacts"][0][0]["point"])
        m = studio_roll.measure(a,b,0)
        self.assertAlmostEqual(m["least_mm"],1.,places=8)

    def test_unfold_uses_each_rigid_material_before_a_switch(self):
        a, b = ramp(0,0.), ramp(1,.00098)
        surface = _unfold([0,85])
        step = studio_roll.measure(a, b, 0)
        grade = studio_roll.measure(a, b, 0, surface)
        self.assertAlmostEqual(step["least_mm"],.98)
        self.assertAlmostEqual(grade["least_mm"],.98*math.hypot(1.,.34))
        self.assertTrue(step["least_mm"] < 1. < grade["least_mm"])
        h = IntervalAudit(surface=surface)
        h.sample(a)
        self.assertTrue(h.sample(b)["issues"])

    def test_incline_distinguishes_lift_from_sliding(self):
        for g in (.12, -.12, .34, -.34):
            project = incline(g)
            dx, dy, dz = project((0.,.0086,-.0086*g))
            self.assertAlmostEqual(dz,0.)
            self.assertAlmostEqual(dy,.0086*math.hypot(1.,g))
            x,y,z = project((0.,g*.00098,.00098))
            self.assertAlmostEqual(y,0.)
            self.assertAlmostEqual(z,.00098*math.hypot(1.,g))
            a = [.31,.17,.68]
            b = [.32,.16,.55]
            self.assertAlmostEqual(math.dist(a,b),math.dist(project(a),project(b)))
        a, b = ramp(0,0.), ramp(1,.00098)
        h = IntervalAudit(surface=incline(.34))
        h.sample(a)
        self.assertTrue(h.sample(b)["issues"])

    def test_corrupt_motion_evidence_cannot_pass_as_flight(self):
        row = ridge(0,0.,.5)
        row["sole"]["edge_contacts"][0][0]["posed"] = [[0.,0.,0.]]*2
        score = IntervalAudit().sample(row)
        self.assertEqual(score["contact_status"], "missing")
        self.assertTrue(score["issues"])


if __name__ == "__main__":
    unittest.main()
