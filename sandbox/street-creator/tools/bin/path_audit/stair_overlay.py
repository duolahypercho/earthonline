"""Source-backed dry run for the short paired flights at the Powell frontage.

The output is a WalkExtension patch plus a required clipping footprint.
No exported street mesh, record, or original frontage is rewritten. The
source has no step counts and opposite inclines on both paired approaches.
Only the shared elevation ordering compatible with the existing walk is used.
"""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
import shapely as sp

from stair_sources import ROOT, fingerprint
from swept_vehicle import load_glb_meshes, read


def unit(p):
    return p / np.linalg.norm(p)


def triangles(poly):
    for region in sp.get_parts(poly):
        if region.geom_type != "Polygon" or region.area <= 1.e-8:
            continue
        for tri in sp.get_parts(sp.constrained_delaunay_triangles(region)):
            if tri.area > 1.e-8:
                yield np.asarray(tri.exterior.coords[:3])


def grade(faces):
    v = np.cross(faces[:, 1] - faces[:, 0], faces[:, 2] - faces[:, 0])
    return np.linalg.norm(v[:, :2], axis=1) / abs(v[:, 2])


def with_seams(region, boundary, floor):
    # Preserve all old contact breaks. Adjacent source triangles must
    # meet the same seam, including at a lateral change in slope.
    if region.is_empty or region.geom_type != "Polygon":
        return region
    ring = np.asarray(region.exterior.coords)
    out = []
    for a, b in zip(ring, ring[1:]):
        out.append(a)
        segment = sp.LineString([a, b])
        if segment.distance(boundary) > .00001:
            continue
        seq = []
        d = np.linalg.norm(b - a)
        polys = floor.polys[floor.index.query(segment, predicate="intersects")]
        for p in polys:
            for x in sp.get_coordinates(p.intersection(segment)):
                j = float(np.dot(x - a, b - a) / d)
                if .002 < j < d - .002 and sp.Point(x).distance(boundary) < .00001:
                    seq.append((j, x))
        for j, x in sorted(seq, key=lambda entry: entry[0]):
            if np.linalg.norm(x - out[-1]) > .002:
                out.append(x)
    return sp.Polygon(out, [ring.coords for ring in region.interiors])


class Floor:
    def __init__(self, faces):
        self.faces = np.asarray(faces)
        self.polys = sp.polygons(self.faces[:, :, :2])
        self.index = sp.STRtree(self.polys)

    def height(self, xy, tolerance=.001):
        pts = sp.points(np.asarray(xy).reshape(-1, 2))
        ids = self.index.nearest(pts)
        face = self.faces[ids]
        normal = np.cross(face[:, 1] - face[:, 0], face[:, 2] - face[:, 0])
        z = face[:, 0, 2] - np.sum((xy - face[:, 0, :2]) * normal[:, :2], axis=1) / normal[:, 2]
        return np.where(sp.distance(pts, self.polys[ids]) <= tolerance, z, np.nan)


class LandingPlan:
    def __init__(self, label, site, connector, upper=False):
        self.upper_flight = upper
        self.folder = ROOT / "check" / label / f"place_{site:02}"
        self.ref = ROOT / "logs" / f"reference_nodes_{site:02}.json"
        raw = json.loads(self.ref.read_bytes())
        source = next(x for x in read(ROOT / "records", "sources")
                      if x["source"] == "osm/SanFrancisco.osm.gz")
        if raw["sha256"] != source["sha256"]:
            raise ValueError("Unmatched source")
        self.refs = {r["id"]: r for r in raw["ways"]}
        self.links = {}
        for key in connector:
            way = self.refs[key]
            self.links[key] = np.asarray(way["xy"])
        self.origin = self.links["775338540"][-1]
        self.axis = unit(self.links["775338540"][0] - self.origin)
        self.frame = np.column_stack([self.axis, [-self.axis[1], self.axis[0]]])
        self.local = lambda p: (np.asarray(p) - self.origin) @ self.frame
        self.enu = lambda p: np.asarray(p) @ self.frame.T + self.origin
        self.rules_path = ROOT / "scripts/world-data/sources/california-street-standards.json"
        self.rules = {x["id"]: x["metricValue"] for x in read(self.rules_path.parent,
                       self.rules_path.stem)["entries"] if "metricValue" in x}
        self.land = self.rules["stair-landing-depth"]
        self.min_clear = self.rules["sidewalk-throughway-zone-sf"]["alleyOrAdaMin"]
        self.cheek = np.mean(self.rules["public-stair-circular-handrail"]["diameter"]) + .014
        self.width = self.min_clear + 2. * self.cheek + .01
        self.half = self.width / 2
        self.buildings = read(self.folder, "buildings")["buildings"]
        self.front = read(self.folder, "frontage")
        self.door = min((r for rows in self.front["entrances"].values() for r in rows
                         if r["kind"] == "door"), key=lambda r: np.linalg.norm(r["at"] - self.origin))
        self.wall = sp.union_all([sp.Polygon(self.local(b["footprint_xy"])) for b in self.buildings])
        self.floor = self.surface("street", {"sidewalk", "curb_ramp", "driveway_apron"})
        self.terrain = self.surface("terrain_skirt", {"terrain_skirt"})
        self.horizontal = []
        self.vertical = []
        self.rails = []
        self.areas = []
        self.landing_info = []
        self.flight_info = []
        self.zones = []

    def surface(self, stem, tags):
        selected = []
        for mesh in load_glb_meshes(self.folder / (stem + ".glb")).values():
            if mesh["tag"] not in tags:
                continue
            tri = mesh["pos"][mesh["tris"]].astype(float)
            xy = self.local(tri[:, :, :2])
            keep = np.all((np.max(xy, axis=1) > [-5, -10]) &
                          (np.min(xy, axis=1) < [9, 10]), axis=1)
            selected.extend(np.concatenate([xy[keep], tri[keep, :, 2:]], axis=2))
        rows = np.asarray(selected)
        return Floor(rows[sp.area(sp.polygons(rows[:, :, :2])) > 1.e-8])

    def surface_band(self, name, shape, height):
        shape = sp.difference(shape, self.wall)
        for xy in triangles(shape):
            z = height(xy) if callable(height) else np.full(3, height)
            row = np.column_stack([xy, z])
            if np.cross(row[1] - row[0], row[2] - row[0])[2] < 0:
                row = row[::-1]
            self.horizontal.append(row)
        self.areas.append(shape)
        self.zones.append((name, shape))

    def riser(self, a, b, bottom, top):
        low = np.column_stack([a, b, np.full(2, bottom)])
        high = np.column_stack([a, b, np.full(2, top)])
        self.vertical.extend([np.array([low[0], low[1], high[1]]),
                              np.array([low[0], high[1], high[0]])])

    def flight(self, ids, coords, slopes, direction, lane_centers, lateral):
        # Stations increase in the chosen ascending direction. The native
        # rail emitter expands each end by one standard landing length.
        edges = np.asarray(coords)
        heights = np.linspace(slopes[0], slopes[1], len(coords) + 1)
        depth = np.diff(edges)
        riser = np.diff(heights)
        assert depth.min() >= self.rules["stair-tread-depth"]
        assert self.rules["stair-riser-height"]["min"] <= riser.min()
        assert riser.max() <= self.rules["stair-riser-height"]["max"]
        assert np.ptp(depth) < 1.e-7
        assert np.max(abs(np.diff(riser))) < 1.e-7
        up = np.asarray(direction)
        across = np.array([-up[1], up[0]])
        for i, s in enumerate(edges):
            pos = s * up
            a, b = pos + np.asarray(lateral)[:, None] * across
            self.riser([a[0], b[0]], [a[1], b[1]], heights[i], heights[i + 1])
            if i < len(edges) - 1:
                end = edges[i + 1] * up
                self.surface_band("tread", sp.Polygon([a, b, end + lateral[1] * across,
                                                       end + lateral[0] * across]), heights[i + 1])
        for key, center in zip(ids, lane_centers):
            start = center * across
            n = len(edges)
            entry = dict(building="osm:" + key, origin=self.enu(start).tolist(),
                         direction=(up @ self.frame.T).tolist(), half_width_m=self.half,
                         edges=edges.tolist(), heights=heights.tolist(), flight_bands=[[0, n]])
            self.rails.append(entry)
            mapped = self.local(self.links[key])
            tagged = self.refs[key]["tags"].get("incline")
            self.flight_info.append(dict(
                way=key, tags=self.refs[key]["tags"], refs=self.refs[key]["refs"],
                edge_stations_m=edges.tolist(), heights_m=heights.tolist(),
                projected_axis_offset_m=float(np.abs(mapped @ across - center).max()),
                raw_direction_agrees=bool((mapped[-1] - mapped[0]) @ up > 0) if tagged == "up" else None,
                width_m=self.width, clear_m=self.width - 2. * self.cheek,
                tread_m=float(depth[0]), riser_m=float(riser[0])))

    def margins(self, names):
        mask = sp.union_all([p for name, p in self.zones if name in names])
        return mask

    def design(self):
        # The source contains a shared perpendicular connector at the
        # mid-landing and two rows of parallel steps. Place the rails over
        # the measured axes, shifting only the centerline where needed to
        # clear the facade and keep the mid-landing cross-route open.
        west = self.local(self.links["775338537"]).mean(axis=0)[0]
        east = self.local(self.links["775338536"]).mean(axis=0)[0]
        west = max(west, -2.355 + self.half + .025)
        edge = (west - self.half, east + self.half)
        door = self.local(self.door["at"])
        door_min = door[1] - self.door["width"] / 2.
        lower_z = float(self.floor.height(door[None, :], .002)[0])
        if not np.isfinite(lower_z):
            raise ValueError("Threshold not on old walk")
        middle_z = lower_z + .31
        upper_z = middle_z + .70
        north_top = door_min - self.land - .03
        north_start = north_top - .31
        south_start = 2.10 if self.upper_flight else 1.58
        south_end = 3.68
        cross_y = (north_start - 2.10) * .5
        x_min = edge[1] + self.land + .12
        x_max = x_min + .34
        south = np.linspace(south_start, south_end, 5)
        self.flight(["775338537", "775338536"], [-north_top, -north_start],
                    [lower_z, middle_z], [0., -1.], [west, east], edge)
        if self.upper_flight:
            self.flight(["775338533", "775338532"], south,
                        [middle_z, upper_z], [0., -1.], [west, east], edge)
        old = sp.union_all(self.floor.polys)
        connector = sp.box(edge[1], cross_y - self.half, x_min, cross_y + self.half)
        self.surface_band("middle", sp.box(edge[0], -south_start, edge[1], north_start), middle_z)
        self.surface_band("middle", connector, middle_z)
        mid_lobe = old.intersection(sp.box(0., -.95, 1.65, 1.0))
        self.surface_band("middle", mid_lobe.difference(sp.union_all(self.areas)), middle_z)
        lower = sp.box(edge[0], north_top, edge[1], 6.60)
        # Keep the complete U platform and its throughway cap. The
        # surrounding pavement's toe is separately built and tied to it.
        layout = read(self.folder, "layout")["trimmed_corridors"]
        meta = read(self.folder, "metadata")
        game = np.asarray(layout[109]["carriageway_polygon"])
        xy = (game - np.asarray(meta["origin_game_xyz"])[::2]) * [1, -1]
        existing = sp.Polygon(self.local(xy))
        own = sp.contains_xy(existing, *self.floor.faces[:, :, :2].mean(axis=1).T)
        cap = sp.union_all(self.floor.polys[own])
        terrace = sp.Polygon([[-3., north_top], [1., north_top], [1., 6.62],
                             [-3., 6.62]])
        lower = sp.union_all([lower, old.intersection(terrace), cap])
        self.surface_band("lower", lower, lower_z)
        upper = sp.box(edge[0], -6.08, edge[1], -south_end)
        upper = sp.union_all([upper, old.intersection(sp.box(-2.36, -6.08, edge[1], -south_end))])
        if self.upper_flight:
            self.surface_band("upper", upper, upper_z)
        side = -(cross_y)
        lower_road_z = float(self.floor.height(np.array([[4.68, cross_y]]))[0])
        self.flight(["775338542"], [-x_max, -x_min],
                    [lower_road_z, middle_z], [-1., 0.], [side],
                    [side - self.half, side + self.half])
        end = x_max + self.land
        self.surface_band("sidewalk_landing", sp.box(x_max, cross_y - self.half,
                         end, cross_y + self.half), lower_road_z)
        # Preserve the released sidewalk's exact seam at the outer end.
        seam = 4.72
        clip = sp.box(end, cross_y - self.half, seam, cross_y + self.half)
        line = sp.LineString([[seam, cross_y - self.half], [seam, cross_y + self.half]])
        points = [cross_y - self.half, cross_y + self.half]
        for row in self.floor.polys[self.floor.index.query(line, predicate="intersects")]:
            for p in sp.get_coordinates(row.intersection(line)):
                points.append(float(p[1]))
        points = np.unique(np.round(points, 7))
        for y0, y1 in zip(points, points[1:]):
            def blend(xy):
                z = self.floor.height(np.column_stack([np.full(3, seam), xy[:, 1]]))
                return lower_road_z + (z - lower_road_z) * (xy[:, 0] - end) / (seam - end)
            self.surface_band("sidewalk_tie", sp.box(end, y0, seam, y1), blend)
        assert all(np.isfinite(s).all() for s in self.horizontal)
        self.landing_info = dict(door_xy=self.door["at"], door_threshold_m=lower_z,
            door_opening_clearance_m=float(door_min - north_top - self.land + .08),
            middle_z_m=middle_z, upper_z_m=upper_z if self.upper_flight else None, sidewalk_z_m=lower_road_z,
            mid_clear_between_rails_m=float(north_start + south_start - (self.land - .08) * (2 if self.upper_flight else 1)),
            connector_axis_shift_m=float(abs(cross_y)), upper_apron_boundary_m=-6.08 if self.upper_flight else None,
            public_seam_m=seam)
        self.fit_returns()
    def fit_returns(self):
        # Preserve measured seams while grading the new standing areas.
        mask = sp.union_all(self.areas)
        old = sp.union_all(self.floor.polys)
        joins = mask.boundary.intersection(old.difference(mask).boundary)
        for name, shape in self.zones:
            if name not in {"upper", "lower", "sidewalk_tie"}:
                continue
            pre = Floor(self.horizontal)
            patch = []
            boundary = shape.boundary.intersection(joins)
            if name == "lower":
                col = self.local(self.door["at"])[1]
                bands = [sp.box(-4, p, 2, q) for p, q in [(0., col), (col, 7.20)]]
            elif name == "upper":
                bands = [sp.box(-4, p, 2, q) for p, q in [(-6.09, -4.90), (-4.90, -3.)]]
            else:
                bands = [shape]
            for band in bands:
                region = shape.intersection(band)
                # Insert seam breakpoints without importing tiny, steep
                # intersections of the old triangulation into a new floor.
                line = region.boundary.union(boundary.intersection(region.boundary))
                cells = [p for p in sp.get_parts(sp.polygonize(sp.get_parts(line)))
                         if region.covers(p.representative_point())]
                for part in cells:
                    part = with_seams(part, boundary, self.floor)
                    for xy in triangles(part):
                        if name == "lower":
                            z = np.full(3, self.landing_info["door_threshold_m"])
                            stations = np.clip((xy[:, 1] - col) / (7.19 - col), 0., 1.)
                            end_x = np.clip(xy[:, 0], -2.35, 1.)
                            end_z = self.floor.height(np.column_stack([end_x, np.full(3, 7.19)]), .015)
                            end_z = np.where(np.isfinite(end_z), end_z, 4.077)
                            z += stations * (end_z - z)
                        elif name == "upper":
                            z = np.full(3, self.landing_info["upper_z_m"])
                            stations = np.clip((-xy[:, 1] - 4.90) / (6.08 - 4.90), 0., 1.)
                            end_x = np.clip(xy[:, 0], -2.35, .04)
                            end_z = self.floor.height(np.column_stack([end_x, np.full(3, -6.08)]), .015)
                            z += stations * (end_z - z)
                        else:
                            z = pre.height(xy)
                        shared = sp.distance(sp.points(xy), boundary) < .000001
                        z[shared] = self.floor.height(xy[shared])
                        v = np.column_stack([xy, z])
                        if np.cross(v[1] - v[0], v[2] - v[0])[2] < 0:
                            v = v[::-1]
                        patch.append(v)
            keep = ~sp.contains_xy(shape, *pre.faces[:, :, :2].mean(axis=1).T)
            self.horizontal = list(pre.faces[keep]) + patch
        assert np.isfinite(np.asarray(self.horizontal)).all()

    def edge_support(self):
        # Original terrain must be clipped only under the new surface.
        # Subdivide the skirts at every terrain triangle break at the edge.
        # The retained sidewalk or building face requires no vertical return.
        outline = sp.union_all(self.areas)
        old = sp.union_all(self.floor.polys)
        keep = old.difference(outline)
        self.returns = []
        self.edge_info = dict(bare_edge_m=0., missing_support_m=0., highest_return_m=0.)
        for face in self.horizontal:
            for a, b in zip(face, np.roll(face, -1, axis=0)):
                edge = sp.LineString([a[:2], b[:2]])
                if edge.length < .001 or edge.distance(outline.boundary) > 1.e-6:
                    continue
                if sp.distance(edge.interpolate(.5, normalized=True), outline.boundary) > 1.e-6:
                    continue
                splits = [0., edge.length]
                ids = self.terrain.index.query(edge, predicate="intersects")
                for poly in self.terrain.polys[ids]:
                    for p in sp.get_coordinates(edge.intersection(poly)):
                        splits.append(edge.project(sp.Point(p)))
                for poly in [keep, self.wall]:
                    for p in sp.get_coordinates(edge.intersection(poly)):
                        splits.append(edge.project(sp.Point(p)))
                knots = [0.]
                for mark in sorted(splits):
                    if mark - knots[-1] > .002 and edge.length - mark > .002:
                        knots.append(mark)
                knots.append(edge.length)
                for s0, s1 in zip(knots, knots[1:]):
                    mid = edge.interpolate((s0 + s1) * .5)
                    if mid.distance(keep) < .0004 or mid.distance(self.wall) < .0004:
                        continue
                    self.edge_info["bare_edge_m"] += s1 - s0
                    r = np.array([s0, s1]) / edge.length
                    top = a + (b - a) * r[:, None]
                    bot = self.terrain.height(top[:, :2], .003)
                    if not np.isfinite(bot).all():
                        old_z = self.floor.height(top[:, :2], .002)
                        bot = np.where(np.isfinite(bot), bot, old_z)
                    if not np.isfinite(bot).all():
                        self.edge_info["missing_support_m"] += s1 - s0
                        continue
                    delta = top[:, 2] - bot
                    self.edge_info["highest_return_m"] = max(self.edge_info["highest_return_m"],
                                                               float(np.max(abs(delta))))
                    if delta[0] * delta[1] < 0:
                        frac = delta[0] / (delta[0] - delta[1])
                        knot = top[0] + (top[1] - top[0]) * frac
                        segments = [[top[0], knot, bot[0], knot[2]], [knot, top[1], knot[2], bot[1]]]
                    else:
                        segments = [[top[0], top[1], bot[0], bot[1]]]
                    for t0, t1, b0, b1 in segments:
                        q0, q1 = np.r_[t0[:2], b0], np.r_[t1[:2], b1]
                        for row in [np.array([q0, q1, t1]), np.array([q0, t1, t0])]:
                            if np.linalg.norm(np.cross(row[1] - row[0], row[2] - row[0])) < 1.e-8:
                                continue
                            self.returns.append(row if (t0[2] + t1[2]) > b0 + b1 else row[::-1])

    def route_check(self, patch):
        meta = read(self.folder, "metadata")
        network = read(self.folder, "network")["corridors"]
        layout = read(self.folder, "layout")["trimmed_corridors"]
        sections = read(self.folder, "sections")
        origin = np.asarray(meta["origin_game_xyz"])[::2]
        result = {}
        for i in [109, 112]:
            t, sec = layout[i], sections[i]
            xy = (np.asarray(t["centerline"]) - origin) * [1, -1]
            route = sp.LineString(self.local(xy))
            s = np.arange(.025, route.length, .05)
            at = lambda x: sp.get_coordinates(sp.line_interpolate_point(route, np.clip(x, 0, route.length)))
            p = at(s)
            heading = at(s + .04) - at(s - .04)
            side = np.column_stack([-heading[:, 1], heading[:, 0]]) / np.linalg.norm(heading, axis=1)[:, None]
            left, right = [sec[f"carriage_{k}_m"] * t[f"{k}_scale"] * .79 for k in ["left", "right"]]
            pts = np.stack([p + left * side, p, p - right * side], axis=1)
            a = self.floor.height(pts.reshape(-1, 2)).reshape(-1, 3)
            b = patch.height(pts.reshape(-1, 2)).reshape(-1, 3)
            def examine(v):
                cc = np.abs(v[:, 0] - v[:, 2]) * (100 / (left + right))
                return dict(supported=int(np.isfinite(v).all(axis=1).sum()),
                            max_crossfall_pct=float(np.nanmax(cc)),
                            endpoint_coverage=int(np.isfinite(v[:, 1]).sum()))
            result[i] = dict(way=network[i]["source_way_ids"], stations=len(s),
                             original=examine(a), overlay=examine(b))
        return result

    def check(self):
        patch = Floor(np.asarray(self.horizontal))
        mask = sp.union_all(patch.polys)
        area = float(sp.area(patch.polys).sum())
        assert area - mask.area < 1.e-6
        expected = sp.union_all(self.areas)
        assert mask.symmetric_difference(expected).area < 1.e-5
        blocked = mask.intersection(self.wall).area
        assert blocked < 1.e-5
        slope = grade(patch.faces)
        door = self.local(self.door["axis"])
        d = self.floor.height(door, .002)
        e = patch.height(door, .002)
        assert np.isfinite(e).all()
        old = sp.union_all(self.floor.polys)
        retained = old.difference(mask)
        seam_mask = sp.union_all(self.areas)
        edge = sp.get_coordinates(sp.segmentize(seam_mask.boundary, .015))
        is_joint = sp.distance(sp.points(edge), old.difference(seam_mask)) < .001
        close = edge[is_joint]
        gap = abs(self.floor.height(close) - patch.height(close))
        assert np.isfinite(gap).all()
        shared = mask.boundary.intersection(retained.boundary)
        dz = []
        for segment in sp.get_parts(shared):
            if segment.geom_type != "LineString" or segment.length < .001:
                continue
            pts = sp.get_coordinates(sp.line_interpolate_point(segment, np.linspace(0, segment.length, 21)))
            delta = self.floor.height(pts) - patch.height(pts)
            dz.extend(delta[np.isfinite(delta)])
        bottom_seam = [float(x) for x in dz]
        old_road = self.floor.polys[self.floor.index.query(mask, predicate="intersects")]
        old_area = float(sp.area(sp.intersection(old_road, mask)).sum())
        old_walk = sp.union_all(old_road)
        assert abs(old_area - old_walk.intersection(mask).area) < 1.e-3
        flight_samples = {}
        for plan, rail in zip(self.flight_info, self.rails):
            key = plan["way"]
            origin = self.local(rail["origin"])
            axis = np.asarray(rail["direction"]) @ self.frame
            side = np.array([-axis[1], axis[0]])
            stations = np.arange(rail["edges"][0] - self.land + .005, rail["edges"][-1] + self.land, .025)
            xy = origin + stations[:, None] * axis
            span = np.array([-.47, 0., .47]) * plan["clear_m"]
            pts = xy[:, None, :] + span[:, None] * side
            h = patch.height(pts.reshape(-1, 2)).reshape(-1, 3)
            assert np.isfinite(h).all()
            center = h[:, 1]
            step = np.diff(center)
            assert np.max(abs(step)) < .18
            peaks = step[step > .09]
            assert len(peaks) == len(rail["edges"])
            flight_samples[key] = dict(sample_count=len(stations), rise_count=len(peaks),
                                      peak_step_m=float(np.max(abs(step))),
                                      max_tread_crossfall_pct=float(np.max(abs(h[:, 0] - h[:, 2])) * 100 / (.94 * plan["clear_m"])))
        return dict(horizontal_triangles=len(patch.faces), riser_triangles=len(self.vertical),
                    return_triangles=len(self.returns),
                    gross_area_m2=area, footprint_area_m2=float(mask.area),
                    added_area_m2=float(mask.difference(old).area),
                    old_walk_to_clip_m2=old_area, building_overlap_m2=float(blocked),
                    uncut_walk_overlap_m2=float(mask.intersection(retained).area),
                    shared_boundary_m=float(shared.length),
                    old_walk_seam_samples=len(gap),
                    max_old_walk_seam_mm=float(max(np.max(gap, initial=0.), np.max(np.abs(bottom_seam), initial=0.)) * 1000.),
                    max_grade_pct=float(np.max(slope) * 100.),
                    max_grade_face_enu=self.enu_faces(patch.faces[[slope.argmax()]])[0],
                    door_old_m=d.tolist(),
                    door_new_m=e.tolist(), threshold_delta_mm=float((e[0] - d[0]) * 1000),
                    flight_samples=flight_samples)

    def enu_faces(self, faces):
        rows = np.asarray(faces)
        return np.concatenate([self.enu(rows[..., :2]), rows[..., 2:]], axis=-1).tolist()

    def export(self):
        self.edge_support()
        evidence = self.check()
        evidence["edge_support"] = self.edge_info
        evidence["routes"] = self.route_check(Floor(self.horizontal))
        outline = sp.union_all(self.areas)
        masks = [dict(outer=self.enu(np.asarray(part.exterior.coords[:-1])).tolist(),
                      holes=[self.enu(np.asarray(ring.coords[:-1])).tolist()
                             for ring in part.interiors]) for part in sp.get_parts(outline)]
        return dict(source_hashes={file.name: fingerprint(file) for file in (
                    self.ref, self.rules_path, self.folder / "street.glb", self.folder / "terrain_skirt.glb",
                    self.folder / "buildings.json", self.folder / "frontage.json")},
                    status="candidate only",
                    scope="full upper trial" if self.upper_flight else "109, 112 and sidewalk connector only",
                    unresolved_steps=["775338541"] if self.upper_flight else ["775338532", "775338533", "775338541"], frame=dict(origin=self.origin.tolist(), axis=self.axis.tolist()),
                    clip_polygons_enu=masks, flights=self.flight_info, landings=self.landing_info,
                    evidence=evidence, extension=dict(triangles=self.enu_faces(self.horizontal),
                    access_risers=self.enu_faces(self.vertical), access_returns=self.enu_faces(self.returns),
                    access_flights=self.rails))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("label")
    parser.add_argument("--upper", action="store_true")
    args = parser.parse_args()
    keys = ["775338532", "775338533", "775338536", "775338537", "775338540", "775338542"]
    plan = LandingPlan(args.label, 2, keys, upper=args.upper)
    plan.design()
    result = plan.export()
    suffix = "-upper" if args.upper else ""
    path = ROOT / "logs" / f"stair-overlay-{args.label}-02{suffix}.json"
    path.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(result["landings"])
    print(result["evidence"])
    print(path)
