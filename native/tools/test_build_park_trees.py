#!/usr/bin/env python3
"""A made-up town with its own height map, greens and species list, through
build-park-trees.py with no code of its own. Run with the builder's Python
packages: python test_build_park_trees.py
"""

import gzip
import importlib.util
import json
import struct
import tempfile
import unittest
import warnings
from pathlib import Path

import numpy as np
import rasterio
from affine import Affine

warnings.filterwarnings("ignore", category=PendingDeprecationWarning)
HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("build_park_trees", HERE / "build-park-trees.py")
builder = importlib.util.module_from_spec(spec)
spec.loader.exec_module(builder)

FRAME = {"lat": 45.0, "lon": 7.0, "metres_per_degree_lat": 111000.0, "metres_per_degree_lon": 78700.0}
# Crowns (x east, z south, height, radius) and what else stands in the green.
CROWNS = [(30, 30, 18, 6), (60, 30, 9, 4), (90, 40, 30, 7), (40, 80, 6, 3), (101, 80, 14, 5)]


def write_gzip(path, value):
    with gzip.open(path, "wt") as stream:
        json.dump(value, stream)


def ring(x0, z0, x1, z1):
    return [x0, z0, x1, z0, x1, z1, x0, z1]


class Town(unittest.TestCase):
    def build(self, root, heights_of, street=(), greens=None, extra=None, ground_of=None):
        metres = np.zeros((200, 200), dtype="float32")
        xs, zs = np.meshgrid(np.arange(200) + 0.5 - 40, np.arange(200) + 0.5 - 40)
        heights_of(metres, xs, zs)
        # The map in degrees, north up, over -40..160 m of the plan.
        transform = Affine(
            1 / FRAME["metres_per_degree_lon"], 0, FRAME["lon"] - 40 / FRAME["metres_per_degree_lon"],
            0, -1 / FRAME["metres_per_degree_lat"], FRAME["lat"] + 40 / FRAME["metres_per_degree_lat"],
        )
        with rasterio.open(root / "town.tif", "w", driver="GTiff", width=200, height=200, count=1,
                           dtype="float32", crs="EPSG:4326", transform=transform) as ds:
            ds.write(metres, 1)
        greens = greens or [{"id": "g1", "kind": "park", "polygon": ring(0, 0, 100, 100), "holes": []}]
        write_gzip(root / "greens.json.gz", {"greens": greens, "water": []})
        # one roof inside the green
        write_gzip(root / "houses.json.gz", {"detailBuildings": [{"points": ring(60, 60, 80, 76)}]})
        write_gzip(root / "street.json.gz", {"x": [x * 10 for x, _ in street], "z": [z * 10 for _, z in street]})
        city = {
            "city": "Testville", "frame": FRAME,
            "heights": {"path": "town.tif", "url": "made up", "credit": "made up"},
            "greens": "greens.json.gz", "greens_credit": "made up", "footprints": ["houses.json.gz"],
            "street_trees": ["street.json.gz"], "green_kinds": ["park", "garden"],
            "default": {"mix": {"willow": 1}}, "species": ["willow", "pine"],
            "parks": [{"name": "Testville Common", "greens": ["g1"], "mix": {"pine": 1}}],
        }
        city.update(extra or {})
        if ground_of:
            bare = np.zeros((200, 200), dtype="float32")
            ground_of(bare, xs, zs)
            with rasterio.open(root / "ground.tif", "w", driver="GTiff", width=200, height=200, count=1,
                               dtype="float32", crs="EPSG:4326", transform=transform) as ds:
                ds.write(bare, 1)
            city["ground"] = ["ground.tif"]
        out = root / "town-trees.bin.gz"
        builder.build(city, root, out)
        data = gzip.decompress(out.read_bytes())
        self.assertEqual(data[:4], b"EOHT")
        length = struct.unpack("<I", data[8:12])[0]
        header = json.loads(data[12 : 12 + length])
        trees = [struct.unpack("<5fHH", data[o : o + 24]) for o in range(12 + length, len(data), 24)]
        self.assertEqual(len(trees), header["trees"])
        return header, trees, (root / "town-trees.NOTICE.txt").read_text()

    @staticmethod
    def scene(metres, xs, zs):
        for x, z, h, r in CROWNS:
            d = np.hypot(xs - x, zs - z)
            np.maximum(metres, np.where(d <= r, h * np.sqrt(np.maximum(1 - 0.5 * (d / r) ** 2, 0)), 0), out=metres)
        # a flat roof, a 30 m mast and a 90 m fault: none is a tree
        metres[(xs > 60) & (xs < 80) & (zs > 60) & (zs < 76)] = 9
        metres[(np.abs(xs - 15) < 1) & (np.abs(zs - 65) < 1)] = 30
        metres[(np.abs(xs - 75) < 3) & (np.abs(zs - 10) < 3)] = 90

    def test_the_towns_crowns_are_found_and_nothing_else(self):
        with tempfile.TemporaryDirectory() as folder:
            header, trees, notice = self.build(Path(folder), self.scene)
            # (the crown at x 101 has its top outside the green)
            want = CROWNS[:4]
            self.assertEqual(len(trees), len(want), trees)
            for x, z, h, r in want:
                t = min(trees, key=lambda t: np.hypot(t[0] - x, t[1] - z))
                self.assertLess(np.hypot(t[0] - x, t[1] - z), 2.0, (x, z))
                self.assertLess(abs(t[2] - h), 1.0, (x, z, h, t))
                # its own area: within the 2 m grid's reading of the crown drawn
                self.assertLess(abs(t[3] - r), 1.3, (x, z, r, t))
                self.assertEqual(header["areas"][t[5]]["mix"], {"pine": 1})
            self.assertEqual(header["areas"][0]["mix"], {"willow": 1})
            self.assertIn("Testville", notice)

    def test_a_street_tree_and_a_surveyed_green_are_left_alone(self):
        with tempfile.TemporaryDirectory() as folder:
            _, trees, _ = self.build(Path(folder), self.scene, street=[(30, 30)])
            self.assertEqual(len(trees), 3)
            self.assertFalse(any(np.hypot(t[0] - 30, t[1] - 30) < 4 for t in trees))

    def test_a_crown_cut_by_the_edge_keeps_its_whole_area(self):
        def edge(metres, xs, zs):
            d = np.hypot(xs - 98, zs - 50)
            metres[d <= 6] = (12 - d)[d <= 6]

        with tempfile.TemporaryDirectory() as folder:
            _, trees, _ = self.build(Path(folder), edge)
            self.assertEqual(len(trees), 1)
            self.assertGreater(trees[0][3], 5.0)

    def test_a_tree_another_record_draws_is_left_to_it(self):
        with tempfile.TemporaryDirectory() as folder:
            record = {"surveyed_trees": [{"source": "the common's own planting list", "trees": [[31, 31, 4]]}]}
            _, trees, notice = self.build(Path(folder), self.scene, extra=record)
            self.assertEqual(len(trees), 3)
            self.assertFalse(any(np.hypot(t[0] - 30, t[1] - 30) < 4 for t in trees))
            self.assertIn("the common's own planting list", notice)

    def test_a_fault_in_the_map_does_not_make_giants(self):
        def ravine(metres, xs, zs):
            for i in range(5):
                for j in range(5):
                    d = np.hypot(xs - (10 + 12 * i), zs - (10 + 12 * j))
                    np.maximum(metres, np.where(d <= 5, 20 - d, 0), out=metres)
            # one stand read 40 m high over the wrong ground: 48-75 m
            d = np.hypot(xs - 85, zs - 30)
            np.maximum(metres, np.where(d <= 9, 75 - 2 * d, 0), out=metres)

        with tempfile.TemporaryDirectory() as folder:
            _, trees, notice = self.build(Path(folder), ravine)
            there = [t for t in trees if np.hypot(t[0] - 85, t[1] - 30) < 10]
            self.assertTrue(there, "the faulted stand keeps its place")
            self.assertLessEqual(max(t[2] for t in trees), builder.FAULT_FLOOR_M)
            self.assertIn("INFERRED heights", notice)

    def test_a_rock_face_is_not_a_row_of_small_trees(self):
        def lumps(metres, xs, zs):
            for x in (20, 40):
                d = np.hypot(xs - x, zs - 40)
                np.maximum(metres, np.where(d <= 3, 7 - d, 0), out=metres)

        def ledges(ground, xs, zs):
            # broken rock round x 20, an even slope elsewhere
            ground[:] = 0.4 * xs
            rock = np.abs(xs - 20) < 12
            ground[rock] += (6 * ((xs // 6 + zs // 6) % 2))[rock]

        with tempfile.TemporaryDirectory() as folder:
            _, trees, _ = self.build(Path(folder), lumps, ground_of=ledges)
            self.assertEqual([round(t[0] / 10) * 10 for t in trees], [40])
            _, trees, _ = self.build(Path(folder), lumps)
            self.assertEqual(len(trees), 2)

    def test_an_unknown_species_is_refused(self):
        with tempfile.TemporaryDirectory() as folder:
            city = {"frame": FRAME, "heights": {"path": "x.tif"}, "greens": "greens.json.gz", "green_kinds": ["park"],
                    "species": ["pine"], "default": {"mix": {"baobab": 1}}, "parks": []}
            write_gzip(Path(folder) / "greens.json.gz", {"greens": [{"id": "g", "kind": "park", "polygon": ring(0, 0, 9, 9), "holes": []}]})
            with self.assertRaises(Exception):
                builder.build(city, Path(folder), Path(folder) / "o.bin.gz")


if __name__ == "__main__":
    unittest.main(warnings=None)
