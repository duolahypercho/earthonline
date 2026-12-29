# SPDX-License-Identifier: Apache-2.0
"""Offline unit tests for the indexed ground-profile edge witness decoder."""
from copy import deepcopy
import unittest

import studio_edges as edges


ORIGIN = (0., .01, .125)


def pose(p, w):
    return p[0] + .04*w, p[1]+ORIGIN[1], p[2]+ORIGIN[2]


def example():
    # ProfileEdges::record test in the native exporter, after ID ordering.
    row = dict(ids=[0, 1], bind=[[[.1, .01, 0.], 0.], [[.1, .01, .5], 1.]],
               u=.25, point=[.11, .01, .125], gap_m=0., cut=1,
               posed=[[.1,.01,0.], [.14,.01,.5]])
    return dict(vertex_count=3, edge_contacts=[[row], []])


class TestEdges(unittest.TestCase):
    def test_empty_or_legacy(self):
        self.assertEqual(edges.decode({}, 0, None, None), [])
        self.assertEqual(edges.decode(example(), 1, pose, ORIGIN), [])
        for raw in [None, False, [], [[]], [[], None], [None, []], [[0], []]]:
            with self.subTest(raw=raw), self.assertRaises(ValueError):
                edges.decode(dict(edge_contacts=raw), 0, pose, ORIGIN)

    def test_native_example(self):
        shoe = example()
        copy = deepcopy(shoe)
        key, material, point = edges.decode(shoe, 0, pose, ORIGIN)[0]
        self.assertEqual(key, ('edge', 0, 1, .25))
        self.assertEqual(material, (((.1, .01, 0.), 0.), ((.1, .01, .5), 1.), .25))
        self.assertEqual(point, (.11, .02, .25))
        self.assertEqual(len({(key, material, point)}), 1)
        self.assertEqual(shoe, copy)

    def test_material_is_reposed_before_interpolation(self):
        _, material, _ = edges.decode(example(), 0, pose, ORIGIN)[0]
        def other(p, w):
            return p[0]+p[2]*w, p[1], p[2]+.5
        x,y,z = edges.position(other, material)
        self.assertAlmostEqual(x, .225)
        self.assertAlmostEqual(y, .01)
        self.assertAlmostEqual(z, .625)
        self.assertNotAlmostEqual(x, other((.1, .01, .125), .25)[0])

    def test_zero_origin_reversed_depth_and_right_foot(self):
        # Vertex IDs are increasing even when their posed z decreases.
        row = dict(ids=[1,2], bind=[[[-.12,0.,.4],0.], [[-.1,0.,.1],1.]],
                   u=.5, point=[-.11,0.,.25], gap_m=-1e-5, cut=1,
                   posed=[[-.12,0.,.4], [-.1,0.,.1]])
        decode = edges.decode(dict(edge_contacts=[[], [row]]), 1, lambda p,w:p, (0.,0.,0.))
        self.assertEqual(decode[0][2], (-.11,0.,.25))

    def test_two_cuts_and_duplicate(self):
        shoe = example()
        orig = shoe['edge_contacts'][0][0]
        second = dict(orig, u=.75, point=[.13,.01,.375], cut=2)
        shoe['edge_contacts'][0].append(second)
        self.assertEqual(len(edges.decode(shoe, 0, pose, ORIGIN)), 2)
        for duplicate in (orig,dict(orig,u=.25000001)):
            with self.assertRaises(ValueError):
                edges.decode(dict(edge_contacts=[[orig,duplicate],[]]), 0, pose, ORIGIN)

    def test_strict_fields(self):
        bad = dict(ids=[[0,0],[1,0],[-1,0],[0,3],[0.,1],[False,1],None,[0,1,2]],
                   cut=[1.,False,0,2,-1,256],u=[0.,1.,True,None,float('nan'),.35],
                   point=[[.11,.01,.1251],[.11002,.01,.125],[.11,.01],[.11,False,.125]],
                   posed=[[], [[.1,.01,0.], [.14,.01,.4]],
                          [[.1,.01,.125],[.14,.01,.125]], [[.099,.01,0.],[.143,.01,.5]]],
                   gap_m=[True, float('nan'),float('inf'),-1.01e-5,1.01e-5],
                   bind=[[], [None,None], [[[.1,.01,0.],0.],[[.1,.01,.5],1.1]]])
        for k, values in bad.items():
            for value in values+[...]:
                shoe = example()
                row = shoe['edge_contacts'][0][0]
                if value is ...:
                    del row[k]
                else:
                    row[k] = value
                with self.subTest(k=k,value=value), self.assertRaises(ValueError):
                    edges.decode(shoe,0,pose,ORIGIN)

    def test_invalid_bind_even_if_pose_masks_change(self):
        for value in (-.1, float('inf'), float('nan'), True):
            shoe = example()
            shoe['edge_contacts'][0][0]['bind'][0][0][0] = value
            with self.assertRaises(ValueError):
                edges.decode(shoe,0,lambda p,w:pose((.1,p[1],p[2]),w),ORIGIN)
        shoe = example()
        shoe['edge_contacts'][0][0]['bind'][1][0][1] = .051
        with self.assertRaises(ValueError):
            edges.decode(shoe,0,lambda p,w:pose((p[0],.01,p[2]),w),ORIGIN)

    def test_parallel_reconstruction_uses_native_depth(self):
        shoe = example()
        row = shoe['edge_contacts'][0][0]
        row.update(u=.5, point=[.12,.01,.125],
                   posed=[[.1,.01,.125-1.e-8],[.14,.01,.125+1.e-8]])
        def near(p,w):
            return (p[0]+.04*w, .02, .25)
        self.assertEqual(len(edges.decode(shoe,0,near,ORIGIN)), 1)
        row["posed"][0][2] = row["posed"][1][2]
        with self.assertRaises(ValueError):
            edges.decode(shoe,0,near,ORIGIN)

    def test_aliasing(self):
        shoe = example()
        shoe['material'] = [[[0,[.1,.01,0.],.25]],[]]
        with self.assertRaises(ValueError):
            edges.decode(shoe,0,pose,ORIGIN)
        shoe['material'][0][0][2] = 0.
        self.assertEqual(len(edges.decode(shoe,0,pose,ORIGIN)), 1)

    def test_wrong_frame_or_bad_skin(self):
        for transform, origin in [(pose, (0.,0.,0.)), (pose,(0.,0.,float('inf'))),
                                  (lambda p,w:(.11,.02,.25),ORIGIN),
                                  (lambda p,w:(float('nan'),.02,.25),ORIGIN),
                                  (lambda p,w:p,ORIGIN)]:
            with self.subTest(origin=origin), self.assertRaises(ValueError):
                edges.decode(example(),0,transform,origin)


if __name__ == '__main__':
    unittest.main()
