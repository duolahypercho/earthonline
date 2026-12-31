#!/usr/bin/env python3
"""0%-GPU CPU Geometry & 1800-Frame Walk Verifier + 2D Top-Down Proof Map Generator.

Run via:
  uv run --offline --with numpy --with scipy --with pillow python cpu_verifier.py <export_dir>
  uv run --offline --with numpy --with scipy --with pillow python cpu_verifier.py --prove-catches-faults <clean_export_dir>
"""
import json
import math
import struct
import sys
import zlib
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

WALKABLE_SOLID = {
    "asphalt", "gutter", "junction_pad", "curb_top", "curb_top_red",
    "sidewalk", "curb_ramp", "verge", "grass", "driveway_apron",
    "parking_lot", "plaza", "bike_lane", "median",
}
ROAD_TAGS = {"asphalt", "junction_pad", "gutter", "bike_lane"}
WALK_TAGS = {"sidewalk", "curb_top", "curb_top_red", "curb_ramp", "plaza", "driveway_apron"}
MARKING_TAGS = {"marking_crosswalk", "marking_white", "marking_yellow"}
RAISED_NON_ROAD_TAGS = {"sidewalk", "curb_top", "curb_top_red", "median", "verge"}
PROP_ALLOWED_TAGS = {"sidewalk", "verge", "plaza"}

TAG_COLORS = {
    "asphalt": (74, 78, 84),
    "gutter": (110, 115, 122),
    "junction_pad": (68, 72, 78),
    "curb_face": (146, 148, 152),
    "curb_face_red": (186, 68, 62),
    "curb_top": (174, 174, 172),
    "curb_top_red": (196, 78, 72),
    "sidewalk": (205, 200, 190),
    "curb_ramp": (224, 190, 90),
    "marking_crosswalk": (245, 245, 240),
    "marking_white": (235, 235, 230),
    "marking_yellow": (228, 190, 64),
    "verge": (138, 134, 118),
    "grass": (118, 148, 102),
    "driveway_apron": (176, 170, 160),
    "parking_lot": (92, 96, 102),
    "retaining_wall": (145, 140, 136),
    "plaza": (210, 202, 188),
    "bike_lane": (88, 152, 116),
    "median": (136, 148, 126),
    "handrail": (52, 56, 62),
    "rail": (92, 98, 112),
}


def _tri_tri_overlap_2d(a, b):
    """Exact 2D convex triangle-triangle intersection area via Sutherland-Hodgman."""
    poly = [(float(a[0][0]), float(a[0][1])), (float(a[1][0]), float(a[1][1])), (float(a[2][0]), float(a[2][1]))]
    clip = [(float(b[0][0]), float(b[0][1])), (float(b[1][0]), float(b[1][1])), (float(b[2][0]), float(b[2][1]))]
    if (clip[1][0] - clip[0][0]) * (clip[2][1] - clip[0][1]) - (clip[2][0] - clip[0][0]) * (clip[1][1] - clip[0][1]) < 0.0:
        clip = [clip[0], clip[2], clip[1]]
    for i in range(3):
        cx1, cy1 = clip[i]
        cx2, cy2 = clip[(i + 1) % 3]
        ex, ey = cx2 - cx1, cy2 - cy1
        inp = poly
        poly = []
        if not inp:
            return 0.0
        s = inp[-1]
        s_in = ex * (s[1] - cy1) - ey * (s[0] - cx1) >= -1e-9
        for e in inp:
            e_in = ex * (e[1] - cy1) - ey * (e[0] - cx1) >= -1e-9
            if e_in:
                if not s_in:
                    dx, dy = e[0] - s[0], e[1] - s[1]
                    den = ex * dy - ey * dx
                    if abs(den) > 1e-12:
                        t = (ex * (cy1 - s[1]) - ey * (cx1 - s[0])) / den
                        poly.append((s[0] + t * dx, s[1] + t * dy))
                poly.append(e)
            elif s_in:
                dx, dy = e[0] - s[0], e[1] - s[1]
                den = ex * dy - ey * dx
                if abs(den) > 1e-12:
                    t = (ex * (cy1 - s[1]) - ey * (cx1 - s[0])) / den
                    poly.append((s[0] + t * dx, s[1] + t * dy))
            s, s_in = e, e_in
    if len(poly) < 3:
        return 0.0
    area2 = 0.0
    n_p = len(poly)
    for i in range(n_p):
        x1, y1 = poly[i]
        x2, y2 = poly[(i + 1) % n_p]
        area2 += x1 * y2 - x2 * y1
    return abs(area2) * 0.5


def _ear_clip_2d(poly):
    """Triangulate an arbitrary simple 2D polygon (convex or concave) into exact 2D triangles."""
    pts = []
    for p in poly:
        q = (float(p[0]), float(p[1]))
        if not pts or math.hypot(q[0] - pts[-1][0], q[1] - pts[-1][1]) > 1e-6:
            pts.append(q)
    if len(pts) >= 2 and math.hypot(pts[0][0] - pts[-1][0], pts[0][1] - pts[-1][1]) <= 1e-6:
        pts.pop()
    if len(pts) < 3:
        return []
    area2 = sum(pts[i][0] * pts[(i + 1) % len(pts)][1] - pts[(i + 1) % len(pts)][0] * pts[i][1] for i in range(len(pts)))
    if abs(area2) < 1e-8:
        return []
    if area2 < 0.0:
        pts.reverse()
    idxs = list(range(len(pts)))
    tris = []
    guard = 0
    max_guard = len(pts) * len(pts) + 20
    while len(idxs) > 3 and guard < max_guard:
        guard += 1
        ear_found = False
        m = len(idxs)
        for k in range(m):
            ia, ib, ic = idxs[(k - 1) % m], idxs[k], idxs[(k + 1) % m]
            a, b, cp = pts[ia], pts[ib], pts[ic]
            cr = (b[0] - a[0]) * (cp[1] - a[1]) - (b[1] - a[1]) * (cp[0] - a[0])
            if cr <= 1e-9:
                continue
            inside_any = False
            for j in idxs:
                if j in (ia, ib, ic):
                    continue
                p = pts[j]
                c1 = (b[0] - a[0]) * (p[1] - a[1]) - (b[1] - a[1]) * (p[0] - a[0])
                c2 = (cp[0] - b[0]) * (p[1] - b[1]) - (cp[1] - b[1]) * (p[0] - b[0])
                c3 = (a[0] - cp[0]) * (p[1] - cp[1]) - (a[1] - cp[1]) * (p[0] - cp[0])
                if c1 >= -1e-9 and c2 >= -1e-9 and c3 >= -1e-9:
                    inside_any = True
                    break
            if not inside_any:
                tris.append(((a[0], a[1]), (b[0], b[1]), (cp[0], cp[1])))
                idxs.pop(k)
                ear_found = True
                break
        if not ear_found:
            break
    if len(idxs) == 3:
        a, b, cp = pts[idxs[0]], pts[idxs[1]], pts[idxs[2]]
        tris.append(((a[0], a[1]), (b[0], b[1]), (cp[0], cp[1])))
    return tris


def load_glb_meshes(path: Path):
    """Parse glTF 2.0 .glb into dict of {node_name: {pos_blender, norm_blender, uv, indices, tag}}."""
    raw = path.read_bytes()
    magic, version, total_len = struct.unpack_from("<4sII", raw, 0)
    assert magic == b"glTF" and version == 2, f"Invalid glb: {path}"
    j_len, j_type = struct.unpack_from("<I4s", raw, 12)
    assert j_type == b"JSON"
    gltf = json.loads(raw[20:20 + j_len])
    b_off = 20 + j_len
    b_len, b_type = struct.unpack_from("<I4s", raw, b_off)
    assert b_type == b"BIN\x00"
    bin_data = raw[b_off + 8:b_off + 8 + b_len]

    comp_dtype = {5120: "i1", 5121: "u1", 5122: "<i2", 5123: "<u2", 5125: "<u4", 5126: "<f4"}
    type_cnt = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4}

    def read_acc(idx):
        acc = gltf["accessors"][idx]
        bv = gltf["bufferViews"][acc["bufferView"]]
        off = bv.get("byteOffset", 0) + acc.get("byteOffset", 0)
        dt = np.dtype(comp_dtype[acc["componentType"]])
        cnt = acc["count"]
        k = type_cnt[acc["type"]]
        arr = np.frombuffer(bin_data, dtype=dt, count=cnt * k, offset=off).copy()
        return arr.reshape((cnt, k)) if k > 1 else arr

    out = {}
    for node in gltf.get("nodes", []):
        if "mesh" not in node:
            continue
        mesh = gltf["meshes"][node["mesh"]]
        name = node.get("name", mesh.get("name", f"mesh_{node['mesh']}"))
        prim = mesh["primitives"][0]
        attrs = prim["attributes"]
        pos_g = read_acc(attrs["POSITION"]).astype(np.float64)
        # Exact glTF Y-up -> Blender Z-up: [x, -z, y]
        pos_b = np.stack([pos_g[:, 0], -pos_g[:, 2], pos_g[:, 1]], axis=1)
        nrm_g = read_acc(attrs["NORMAL"]).astype(np.float64) if "NORMAL" in attrs else np.zeros_like(pos_g)
        nrm_b = np.stack([nrm_g[:, 0], -nrm_g[:, 2], nrm_g[:, 1]], axis=1)
        uv = read_acc(attrs["TEXCOORD_0"]).astype(np.float64) if "TEXCOORD_0" in attrs else np.zeros((len(pos_g), 2))
        indices = read_acc(prim["indices"]).astype(np.int64).reshape(-1, 3)
        tag = name[len("street_"):] if name.startswith("street_") else name
        out[name] = {
            "tag": tag,
            "pos": pos_b,
            "norm": nrm_b,
            "uv": uv,
            "tris": indices,
        }
    return out


class CpuTriGrid:
    def __init__(self, cell_m=2.0):
        self.cell_m = cell_m
        self.tris = []
        self.tags = []
        self.cells = {}

    def add_mesh(self, pos, tris_idx, tag):
        if len(tris_idx) == 0:
            return
        pts = pos[tris_idx]  # (N, 3, 3)
        base = len(self.tags)
        self.tris.append(pts)
        self.tags.extend([tag] * len(pts))
        mn = pts[:, :, :2].min(axis=1)
        mx = pts[:, :, :2].max(axis=1)
        x0 = np.floor(mn[:, 0] / self.cell_m).astype(int)
        x1 = np.floor(mx[:, 0] / self.cell_m).astype(int)
        y0 = np.floor(mn[:, 1] / self.cell_m).astype(int)
        y1 = np.floor(mx[:, 1] / self.cell_m).astype(int)
        for i in range(len(pts)):
            ti = base + i
            for gy in range(y0[i], y1[i] + 1):
                for gx in range(x0[i], x1[i] + 1):
                    self.cells.setdefault((gx, gy), []).append(ti)

    def finalize(self):
        if self.tris:
            self.all_tris = np.concatenate(self.tris, axis=0)
        else:
            self.all_tris = np.zeros((0, 3, 3), dtype=np.float64)
        self.min_xy = self.all_tris[:, :, :2].min(axis=1) if len(self.all_tris) else np.zeros((0, 2))
        self.max_xy = self.all_tris[:, :, :2].max(axis=1) if len(self.all_tris) else np.zeros((0, 2))

    def hits_at(self, x, y, z_ceil=1e9):
        gx, gy = int(math.floor(x / self.cell_m)), int(math.floor(y / self.cell_m))
        cand = self.cells.get((gx, gy))
        if not cand:
            return []
        idx = np.asarray(cand, dtype=np.int64)
        mn = self.min_xy[idx]
        mx = self.max_xy[idx]
        m = (x >= mn[:, 0] - 1e-6) & (x <= mx[:, 0] + 1e-6) & (y >= mn[:, 1] - 1e-6) & (y <= mx[:, 1] + 1e-6)
        idx = idx[m]
        if len(idx) == 0:
            return []
        v = self.all_tris[idx]
        ax, ay, az = v[:, 0, 0], v[:, 0, 1], v[:, 0, 2]
        bx, by, bz = v[:, 1, 0], v[:, 1, 1], v[:, 1, 2]
        cx, cy, cz = v[:, 2, 0], v[:, 2, 1], v[:, 2, 2]
        denom = (by - cy) * (ax - cx) + (cx - bx) * (ay - cy)
        ok = np.abs(denom) > 1e-10
        denom_safe = np.where(ok, denom, 1.0)
        w0 = ((by - cy) * (x - cx) + (cx - bx) * (y - cy)) / denom_safe
        w1 = ((cy - ay) * (x - cx) + (ax - cx) * (y - cy)) / denom_safe
        w2 = 1.0 - w0 - w1
        eps = -1e-5
        hit = ok & (w0 >= eps) & (w1 >= eps) & (w2 >= eps)
        res = []
        for k in np.flatnonzero(hit):
            zh = float(w0[k] * az[k] + w1[k] * bz[k] + w2[k] * cz[k])
            if zh <= z_ceil:
                res.append((zh, self.tags[idx[k]]))
        res.sort(key=lambda r: r[0], reverse=True)
        return res


def point_in_poly_2d(px, py, poly):
    inside = False
    n = len(poly)
    for i in range(n):
        x1, y1 = poly[i]
        x2, y2 = poly[(i + 1) % n]
        if ((y1 > py) != (y2 > py)) and (px < (x2 - x1) * (py - y1) / ((y2 - y1) + 1e-15) + x1):
            inside = not inside
    return inside


def dist_point_to_poly_2d(px, py, poly):
    if point_in_poly_2d(px, py, poly):
        return 0.0
    best = 1e9
    n = len(poly)
    for i in range(n):
        x1, y1 = poly[i]
        x2, y2 = poly[(i + 1) % n]
        dx, dy = x2 - x1, y2 - y1
        l2 = dx * dx + dy * dy
        t = 0.0 if l2 < 1e-12 else max(0.0, min(1.0, ((px - x1) * dx + (py - y1) * dy) / l2))
        d = math.hypot(px - (x1 + t * dx), py - (y1 + t * dy))
        if d < best:
            best = d
    return best


def _o_connected_comps(pos, tris, quant=200):
    """5 mm quantized-vertex connected component clustering of 2D mesh triangles."""
    if len(tris) == 0:
        return []
    q = np.round(pos[:, :2] * quant).astype(np.int64)
    v2t = defaultdict(list)
    for ti, t in enumerate(tris):
        for vi in t:
            v2t[(int(q[vi, 0]), int(q[vi, 1]))].append(ti)
    vis = np.zeros(len(tris), dtype=bool)
    comps = []
    for i in range(len(tris)):
        if vis[i]:
            continue
        st = [i]
        vis[i] = True
        comp = []
        while st:
            cur = st.pop()
            comp.append(cur)
            for vi in tris[cur]:
                for nb in v2t[(int(q[vi, 0]), int(q[vi, 1]))]:
                    if not vis[nb]:
                        vis[nb] = True
                        st.append(nb)
        comps.append(comp)
    return comps


def _o_merge_meshes(street_meshes, keys):
    """Concatenate vertex positions and triangle indices across multiple mesh keys."""
    ps, ts = [], []
    off = 0
    for k in keys:
        m = street_meshes.get(k)
        if m is not None and len(m["tris"]) > 0:
            ps.append(m["pos"])
            ts.append(m["tris"] + off)
            off += len(m["pos"])
    if not ps:
        return np.zeros((0, 3), dtype=np.float64), np.zeros((0, 3), dtype=np.int64)
    return np.concatenate(ps, axis=0), np.concatenate(ts, axis=0)


def _o_extract_ribbon_caps(pos, tris, min_L=1.8, min_W=0.08, max_W=0.35, min_aspect=6.0, r_max=115.0):
    """Extract opposing end-cap tuples (mid_xy, outward_tangent, width_m, p_left, p_right) of elongated ribbons."""
    if len(tris) == 0:
        return []
    comps = _o_connected_comps(pos, tris, quant=200)
    ribs = []
    q500 = np.round(pos[:, :2] * 500).astype(np.int64)
    for c in comps:
        pts = pos[tris[c]]
        xy = pts[:, :, :2].reshape(-1, 2)
        ctr = xy.mean(axis=0)
        if math.hypot(float(ctr[0]), float(ctr[1])) > r_max:
            continue
        e1 = pts[:, 1, :2] - pts[:, 0, :2]
        e2 = pts[:, 2, :2] - pts[:, 0, :2]
        area = float(0.5 * np.abs(e1[:, 0] * e2[:, 1] - e1[:, 1] * e2[:, 0]).sum())
        if area < min_L * min_W * 0.6:
            continue
        ec = defaultdict(list)
        for ti in c:
            t = tris[ti]
            for k in range(3):
                a, b = int(t[k]), int(t[(k + 1) % 3])
                qa, qb = (int(q500[a, 0]), int(q500[a, 1])), (int(q500[b, 0]), int(q500[b, 1]))
                if qa == qb:
                    continue
                ek = (qa, qb) if qa < qb else (qb, qa)
                ec[ek].append((pos[a, :2], pos[b, :2]))
        bedges = [lst[0] for lst in ec.values() if len(lst) == 1]
        perim = sum(float(np.linalg.norm(b - a)) for a, b in bedges)
        if perim < 2.0 * (min_L + min_W) * 0.75:
            continue
        hp = 0.5 * perim
        disc = max(0.0, hp * hp - 4.0 * area)
        W = 0.5 * (hp - math.sqrt(disc))
        L = 0.5 * (hp + math.sqrt(disc))
        if not (min_W <= W <= max_W and L >= min_L and (L / max(W, 1e-4)) >= min_aspect):
            continue
        adj = defaultdict(list)
        vpos = {}
        for a, b in bedges:
            qa = (int(round(float(a[0]) * 500)), int(round(float(a[1]) * 500)))
            qb = (int(round(float(b[0]) * 500)), int(round(float(b[1]) * 500)))
            adj[qa].append(qb)
            adj[qb].append(qa)
            vpos[qa] = a
            vpos[qb] = b
        caps = []
        for a, b in bedges:
            el = float(np.linalg.norm(b - a))
            if not (0.55 * W <= el <= 1.55 * W and min_W * 0.75 <= el <= max_W * 1.25):
                continue
            qa = (int(round(float(a[0]) * 500)), int(round(float(a[1]) * 500)))
            qb = (int(round(float(b[0]) * 500)), int(round(float(b[1]) * 500)))
            if len(adj[qa]) != 2 or len(adj[qb]) != 2:
                continue
            na = [n for n in adj[qa] if n != qb][0]
            nb = [n for n in adj[qb] if n != qa][0]
            va = vpos[qa] - vpos[na]
            vb = vpos[qb] - vpos[nb]
            la, lb = float(np.linalg.norm(va)), float(np.linalg.norm(vb))
            if la < 0.05 or lb < 0.05:
                continue
            va /= la
            vb /= lb
            ecap = (b - a) / el
            if abs(float(np.dot(va, ecap))) < 0.35 and abs(float(np.dot(vb, ecap))) < 0.35 and float(np.dot(va, vb)) > 0.85:
                mid = 0.5 * (a + b)
                tang = 0.5 * (va + vb)
                tang /= max(float(np.linalg.norm(tang)), 1e-9)
                caps.append((mid, tang, el, a, b))
        if len(caps) == 2:
            ribs.append(caps)
    return ribs


def _o_extract_boundary_chains(pos, tris, quant=500):
    """Extract directed 2D boundary edge polylines (pts_xy, is_closed) from horizontal ribbon meshes."""
    if len(tris) == 0:
        return []
    q = np.round(pos[:, :2] * quant).astype(np.int64)
    ec = defaultdict(list)
    vxy = {}
    for t in tris:
        p = pos[t, :2]
        a2 = (p[1, 0] - p[0, 0]) * (p[2, 1] - p[0, 1]) - (p[2, 0] - p[0, 0]) * (p[1, 1] - p[0, 1])
        if abs(a2) < 1e-7:
            continue
        idx = (int(t[0]), int(t[1]), int(t[2])) if a2 > 0 else (int(t[0]), int(t[2]), int(t[1]))
        for k in range(3):
            a, b = idx[k], idx[(k + 1) % 3]
            qa, qb = (int(q[a, 0]), int(q[a, 1])), (int(q[b, 0]), int(q[b, 1]))
            if qa == qb:
                continue
            vxy[qa] = pos[a, :2]
            vxy[qb] = pos[b, :2]
            key = (qa, qb) if qa < qb else (qb, qa)
            ec[key].append((qa, qb))
    nxt = defaultdict(list)
    for lst in ec.values():
        if len(lst) == 1:
            a, b = lst[0]
            nxt[a].append(b)
    used = set()
    chains = []
    for start_pass in (0, 1):
        for u in list(nxt.keys()):
            for v in nxt[u]:
                if (u, v) in used:
                    continue
                if start_pass == 0 and len(nxt[u]) == 1:
                    continue
                chain = [u, v]
                used.add((u, v))
                cur = v
                while len(nxt[cur]) == 1:
                    w = nxt[cur][0]
                    if (cur, w) in used:
                        break
                    used.add((cur, w))
                    chain.append(w)
                    cur = w
                    if cur == u:
                        break
                chains.append((np.array([vxy[k] for k in chain], dtype=np.float64), cur == u))
    return chains


def _o_extract_curb_face_chains(pos, tris, quant=500):
    """Extract top horizontal 2D polylines from vertical curb_face meshes."""
    if len(tris) == 0:
        return []
    q = np.round(pos[:, :2] * quant).astype(np.int64)
    edge_max_z = {}
    edge_vxy = {}
    for t in tris:
        for k in range(3):
            a, b = int(t[k]), int(t[(k + 1) % 3])
            qa, qb = (int(q[a, 0]), int(q[a, 1])), (int(q[b, 0]), int(q[b, 1]))
            if qa == qb:
                continue
            d2 = math.hypot(float(pos[b, 0] - pos[a, 0]), float(pos[b, 1] - pos[a, 1]))
            dz = abs(float(pos[b, 2] - pos[a, 2]))
            if d2 < 0.02 or (dz / d2) > 0.45:
                continue
            ek = (qa, qb) if qa < qb else (qb, qa)
            zm = 0.5 * float(pos[a, 2] + pos[b, 2])
            if ek not in edge_max_z or zm > edge_max_z[ek]:
                edge_max_z[ek] = zm
                edge_vxy[ek] = (pos[a, :2], pos[b, :2])
    adj = defaultdict(list)
    vxy = {}
    for (qa, qb), (pa, pb) in edge_vxy.items():
        adj[qa].append(qb)
        adj[qb].append(qa)
        vxy[qa] = pa
        vxy[qb] = pb
    used = set()
    chains = []
    for sp in (0, 1):
        for u in list(adj.keys()):
            if sp == 0 and len(adj[u]) == 2:
                continue
            for v in adj[u]:
                ek = (u, v) if u < v else (v, u)
                if ek in used:
                    continue
                used.add(ek)
                ch = [u, v]
                prev, cur = u, v
                while len(adj[cur]) == 2:
                    nxt_v = adj[cur][0] if adj[cur][1] == prev else adj[cur][1]
                    ek2 = (cur, nxt_v) if cur < nxt_v else (nxt_v, cur)
                    if ek2 in used:
                        break
                    used.add(ek2)
                    ch.append(nxt_v)
                    prev, cur = cur, nxt_v
                    if cur == u:
                        break
                chains.append((np.array([vxy[k] for k in ch], dtype=np.float64), cur == u))
    return chains


def _o_check_chain_jogs(pts, is_closed, label, ramp_pts, drv_pts, r_max=95.0):
    """Curve-invariant abrupt lateral step/jog detector (>0.04m sideways jump across <1.5m longitudinal span)."""
    if len(pts) < 4:
        return []
    if is_closed and len(pts) > 3:
        if float(np.linalg.norm(pts[-1] - pts[0])) < 1e-4:
            pts = pts[:-1]
        n0 = len(pts)
        if n0 < 4:
            return []
        pad = min(n0, 25)
        wpts = np.concatenate([pts[-pad:], pts, pts[:pad]], axis=0)
        i_lo, i_hi = pad, pad + n0
    else:
        wpts = pts
        i_lo, i_hi = 1, len(pts) - 1
    diffs = np.diff(wpts, axis=0)
    lens = np.hypot(diffs[:, 0], diffs[:, 1])
    cum = np.concatenate([[0.0], np.cumsum(lens)])
    hits = []
    last_hit_s = -1e9
    for i in range(i_lo, i_hi):
        if cum[i] - last_hit_s < 1.2:
            continue
        pi = wpts[i]
        if pi[0] * pi[0] + pi[1] * pi[1] > r_max * r_max:
            continue
        j_back = i
        while j_back > 0 and (cum[i] - cum[j_back]) < 1.5:
            j_back -= 1
        if (cum[i] - cum[j_back]) < 1.4:
            continue
        v_in = pi - wpts[j_back]
        l_in = float(np.linalg.norm(v_in))
        if l_in < 1.35:
            continue
        u_in = v_in / l_in
        seg_in = wpts[j_back:i + 1] - wpts[j_back]
        if float(np.abs(seg_in[:, 0] * (-u_in[1]) + seg_in[:, 1] * u_in[0]).max()) > 0.025:
            continue
        best_jog = None
        for j_end in range(i + 1, min(len(wpts) - 1, i + 25)):
            if (cum[j_end] - cum[i]) > 4.0:
                break
            pe = wpts[j_end]
            delta = pe - pi
            ds = float(np.dot(delta, u_in))
            if ds < -0.25 or ds > 1.50:
                continue
            s_in = float(delta[0] * (-u_in[1]) + delta[1] * u_in[0])
            if abs(s_in) <= 0.042:
                continue
            j_fwd = j_end
            while j_fwd < len(wpts) - 1 and (cum[j_fwd] - cum[j_end]) < 1.5:
                j_fwd += 1
            if (cum[j_fwd] - cum[j_end]) < 1.4:
                continue
            v_out = wpts[j_fwd] - pe
            l_out = float(np.linalg.norm(v_out))
            if l_out < 1.35:
                continue
            u_out = v_out / l_out
            if float(np.dot(u_in, u_out)) < 0.985:
                continue
            seg_out = wpts[j_end:j_fwd + 1] - pe
            if float(np.abs(seg_out[:, 0] * (-u_out[1]) + seg_out[:, 1] * u_out[0]).max()) > 0.025:
                continue
            s_out = float(delta[0] * (-u_out[1]) + delta[1] * u_out[0])
            if s_in * s_out <= 0.0:
                continue
            u_avg = u_in + u_out
            u_avg /= max(float(np.linalg.norm(u_avg)), 1e-9)
            jog = min(abs(float(delta[0] * (-u_avg[1]) + delta[1] * u_avg[0])), abs(s_in), abs(s_out))
            if 0.042 < jog < 4.0 and (jog / max(abs(ds), 0.25)) >= 0.06:
                mid = 0.5 * (pi + pe)
                if label in ("gutter", "curb_top", "curb_face"):
                    if len(ramp_pts) and float(np.hypot(ramp_pts[:, 0] - mid[0], ramp_pts[:, 1] - mid[1]).min()) < 2.2:
                        continue
                    if len(drv_pts) and float(np.hypot(drv_pts[:, 0] - mid[0], drv_pts[:, 1] - mid[1]).min()) < 3.5:
                        continue
                if best_jog is None or jog > best_jog[0]:
                    best_jog = (jog, ds, mid)
        if best_jog is not None:
            hits.append(best_jog)
            last_hit_s = cum[i]
    return hits


def _o_comp_min_corner_deg(pos, tris, comp, quant=200):
    """Minimum interior boundary corner angle (deg) for a connected component."""
    q = np.round(pos[:, :2] * quant).astype(np.int64)
    ec = defaultdict(int)
    ed_pts = {}
    for ti in comp:
        t = tris[ti]
        for k in range(3):
            a, b = int(t[k]), int(t[(k + 1) % 3])
            qa, qb = (int(q[a, 0]), int(q[a, 1])), (int(q[b, 0]), int(q[b, 1]))
            if qa == qb:
                continue
            ek = (qa, qb) if qa < qb else (qb, qa)
            ec[ek] += 1
            ed_pts[ek] = (pos[a, :2], pos[b, :2])
    adj = defaultdict(list)
    for ek, cnt in ec.items():
        if cnt == 1:
            a, b = ed_pts[ek]
            qa = (int(round(float(a[0]) * quant)), int(round(float(a[1]) * quant)))
            qb = (int(round(float(b[0]) * quant)), int(round(float(b[1]) * quant)))
            adj[qa].append(b - a)
            adj[qb].append(a - b)
    min_ang = 180.0
    for vs in adj.values():
        if len(vs) == 2:
            la, lb = float(np.linalg.norm(vs[0])), float(np.linalg.norm(vs[1]))
            if la > 1e-4 and lb > 1e-4:
                cosv = max(-1.0, min(1.0, float(np.dot(vs[0], vs[1]) / (la * lb))))
                ang = math.degrees(math.acos(cosv))
                if ang < min_ang:
                    min_ang = ang
    return min_ang


def verify_export(
    export_dir: Path,
    write_proof_map: bool = True,
    override_street_meshes=None,
    override_skirt_meshes=None,
    override_frames=None,
    override_bldgs_doc=None,
    override_props_doc=None,
    override_audit_doc=None,
):
    export_dir = Path(export_dir)
    street_meshes = override_street_meshes if override_street_meshes is not None else load_glb_meshes(export_dir / "street.glb")
    skirt_meshes = override_skirt_meshes if override_skirt_meshes is not None else load_glb_meshes(export_dir / "terrain_skirt.glb")
    bldg_meshes = load_glb_meshes(export_dir / "buildings_proxy.glb")
    prop_meshes = load_glb_meshes(export_dir / "props_proxy.glb")

    cam_doc = json.loads((export_dir / "camera_path.json").read_text())
    frames = override_frames if override_frames is not None else cam_doc["frames"]
    bldgs_doc = override_bldgs_doc if override_bldgs_doc is not None else json.loads((export_dir / "buildings.json").read_text())
    props_doc = override_props_doc if override_props_doc is not None else json.loads((export_dir / "props.json").read_text())
    meta = json.loads((export_dir / "metadata.json").read_text())
    audit_path = export_dir / "audit_contracts.json"
    audit_doc = (
        override_audit_doc
        if override_audit_doc is not None
        else (json.loads(audit_path.read_text()) if audit_path.exists() else None)
    )
    junctions_path = export_dir / "junctions_audit.json"
    junctions_doc = json.loads(junctions_path.read_text()) if junctions_path.exists() else None

    # 1. Mesh integrity & triangle budget
    tri_street = sum(len(m["tris"]) for m in street_meshes.values())
    tri_skirt = sum(len(m["tris"]) for m in skirt_meshes.values())
    tri_bldg = sum(len(m["tris"]) for m in bldg_meshes.values())
    tri_prop = sum(len(m["tris"]) for m in prop_meshes.values())
    tri_total = tri_street + tri_skirt + tri_bldg + tri_prop

    bad_verts = 0
    bad_normals = 0
    bad_uvs = 0
    zero_uv_surfaces = []
    for name, m in street_meshes.items():
        if not np.isfinite(m["pos"]).all():
            bad_verts += 1
        nlens = np.linalg.norm(m["norm"], axis=1)
        if not np.isfinite(nlens).all() or (np.abs(nlens - 1.0) > 0.05).any():
            bad_normals += 1
        if not np.isfinite(m["uv"]).all():
            bad_uvs += 1
        if len(m["uv"]) > 12:
            uv_span = float(m["uv"].max(axis=0).sum() - m["uv"].min(axis=0).sum())
            if uv_span < 1e-4:
                zero_uv_surfaces.append(name)

    # 2. Build CPU raycast grid over walkable solid street triangles
    street_grid = CpuTriGrid(cell_m=2.0)
    for m in street_meshes.values():
        if m["tag"] in WALKABLE_SOLID:
            street_grid.add_mesh(m["pos"], m["tris"], m["tag"])
    street_grid.finalize()

    skirt_grid = CpuTriGrid(cell_m=4.0)
    for m in skirt_meshes.values():
        skirt_grid.add_mesh(m["pos"], m["tris"], "terrain_skirt")
    skirt_grid.finalize()

    # 3. Check coplanar overlapping faces across distinct walkable surface kinds on a 2 m grid inside 65 m
    coplanar_overlaps = 0
    sidewalk_over_road_overlaps = 0
    skirt_poking_above_street = 0
    overlap_pts = []
    for gy in range(-60, 61, 2):
        for gx in range(-60, 61, 2):
            if gx * gx + gy * gy > 62 * 62:
                continue
            hits = street_grid.hits_at(float(gx), float(gy))
            if len(hits) >= 2:
                # Check pairs of distinct surface kinds within 0.02 m (z-fighting) or walk over road within 0.35 m
                for a in range(len(hits)):
                    for b in range(a + 1, len(hits)):
                        za, ta = hits[a]
                        zb, tb = hits[b]
                        if ta == tb:
                            continue
                        dz = abs(za - zb)
                        if dz < 0.015:
                            coplanar_overlaps += 1
                            if len(overlap_pts) < 40:
                                overlap_pts.append((float(gx), float(gy), f"coplanar:{ta}/{tb}"))
                        if ((ta in WALK_TAGS and tb in ROAD_TAGS) or (tb in WALK_TAGS and ta in ROAD_TAGS)) and dz < 0.35:
                            # Confirm genuine 2D overlap (not a 0-width vertical curb seam line
                            # where x-1cm is pure gutter and x+1cm is pure curb_top).
                            real_ov = False
                            for ox, oy in ((0.02, 0.0), (-0.02, 0.0), (0.0, 0.02), (0.0, -0.02)):
                                nh = street_grid.hits_at(float(gx) + ox, float(gy) + oy)
                                has_w = any(t in WALK_TAGS for _, t in nh)
                                has_r = any(t in ROAD_TAGS for _, t in nh)
                                if has_w and has_r:
                                    for z1, t1 in nh:
                                        for z2, t2 in nh:
                                            if ((t1 in WALK_TAGS and t2 in ROAD_TAGS) or (t2 in WALK_TAGS and t1 in ROAD_TAGS)) and abs(z1 - z2) < 0.35:
                                                real_ov = True
                                                break
                                        if real_ov:
                                            break
                                if real_ov:
                                    break
                            if real_ov:
                                sidewalk_over_road_overlaps += 1
                                if len(overlap_pts) < 40:
                                    overlap_pts.append((float(gx), float(gy), f"walk_over_road:{ta}/{tb}"))
            if hits:
                top_street_z = hits[0][0]
                sh = skirt_grid.hits_at(float(gx), float(gy), top_street_z + 2.0)
                if sh and sh[0][0] > top_street_z + 0.03:
                    skirt_poking_above_street += 1

    # 3b. NEW HARD 0%-GPU CHECKS (upgraded after stage1_exam_1 blind critic audit!):
    #     (A) Submerged/clipped road paint (< 3 mm above carriageway) or paint on raised median/curb/sidewalk
    #     (B) Props (poles, signs, lamps, trees) in roadway/gutter/bike-lane, inside buildings, or < 1.2 m from crosswalk/ramp throat
    #     (C) Building footprints encroaching onto exported street/curb/sidewalk mesh
    #     (D) Protruding curb/retaining-wall wedges sticking above neighboring sidewalk/median, or back-of-sidewalk cliff drops
    walk_xy_arr = np.array([[fr["foot_xyz"][0], fr["foot_xyz"][1]] for fr in frames], dtype=np.float64)
    walk_min_xy = walk_xy_arr.min(axis=0) - 35.0
    walk_max_xy = walk_xy_arr.max(axis=0) + 35.0

    def near_walk_area(x, y):
        return (walk_min_xy[0] <= x <= walk_max_xy[0]) and (walk_min_xy[1] <= y <= walk_max_xy[1])

    marking_submerged = 0
    marking_on_raised = 0
    for m in street_meshes.values():
        if m["tag"] not in MARKING_TAGS or len(m["tris"]) == 0:
            continue
        pts = m["pos"][m["tris"]]  # (N, 3, 3)
        cents = pts.mean(axis=1)
        for ti in range(len(pts)):
            cx, cy, cz = float(cents[ti, 0]), float(cents[ti, 1]), float(cents[ti, 2])
            if not near_walk_area(cx, cy):
                continue
            # Check centroid against raised non-road surfaces (median/sidewalk/curb/verge)
            chits = street_grid.hits_at(cx, cy, cz + 0.35)
            raised_here = [zh for zh, tg in chits if tg in RAISED_NON_ROAD_TAGS and abs(zh - cz) < 0.25]
            road_here = [zh for zh, tg in chits if tg in ROAD_TAGS and abs(zh - cz) < 0.25]
            if raised_here and (not road_here or max(raised_here) > max(road_here) + 0.03):
                marking_on_raised += 1
                if len(overlap_pts) < 40:
                    overlap_pts.append((cx, cy, f"mark_on_raised:{m['tag']}"))
            # Check 3 vertices + centroid strictly >= 3 mm above underlying carriageway triangle!
            sub_hit = False
            for vx, vy, vz in (
                (cx, cy, cz),
                (float(pts[ti, 0, 0]), float(pts[ti, 0, 1]), float(pts[ti, 0, 2])),
                (float(pts[ti, 1, 0]), float(pts[ti, 1, 1]), float(pts[ti, 1, 2])),
                (float(pts[ti, 2, 0]), float(pts[ti, 2, 1]), float(pts[ti, 2, 2])),
            ):
                vhits = street_grid.hits_at(vx, vy, vz + 0.08)
                r_zs = [zh for zh, tg in vhits if tg in ROAD_TAGS and abs(zh - vz) < 0.08]
                if r_zs and (vz - max(r_zs)) < 0.003:
                    sub_hit = True
                    break
            if sub_hit:
                marking_submerged += 1
                if len(overlap_pts) < 40:
                    overlap_pts.append((cx, cy, f"mark_submerged:{m['tag']}"))

    # Collect ramp centers & walked crosswalk throat points for prop clearance check
    ramp_centers = []
    for m in street_meshes.values():
        if m["tag"] == "curb_ramp" and len(m["tris"]) > 0:
            pts = m["pos"][m["tris"]]
            c = pts[:, :, :2].mean(axis=1)
            for row in c:
                ramp_centers.append((float(row[0]), float(row[1])))
    cw_ev = cam_doc.get("walk_events_s", {})
    cw_s_f = max(0, min(len(frames) - 1, int(round(float(cw_ev.get("crosswalk_start_s", 20.0)) * 30.0))))
    cw_e_f = max(0, min(len(frames) - 1, int(round(float(cw_ev.get("crosswalk_end_s", 30.0)) * 30.0))))
    walk_cw_throats = [
        (frames[cw_s_f]["foot_xyz"][0], frames[cw_s_f]["foot_xyz"][1]),
        (frames[cw_e_f]["foot_xyz"][0], frames[cw_e_f]["foot_xyz"][1]),
    ]

    # 4. Full 1800-frame independent CPU raycast + Rule 5 anti-smoothing check + 0.7m x 1.8m capsule clearance!
    bldg_polys = []
    for b in bldgs_doc["buildings"]:
        poly = b["footprint_xy"]
        if len(poly) >= 3:
            xs = [p[0] for p in poly]
            ys = [p[1] for p in poly]
            bldg_polys.append((b["id"], poly, min(xs), max(xs), min(ys), max(ys), b["base_z_m"], b["base_z_m"] + b["height_m"]))

    # (C) Building-vs-ROW encroachment check (any building vertex/edge/interior overlapping exported street/curb/sidewalk!)
    bldg_encroaches_street = 0
    for bid, poly, x0, x1, y0, y1, bz0, bz1 in bldg_polys:
        if x1 < walk_min_xy[0] or x0 > walk_max_xy[0] or y1 < walk_min_xy[1] or y0 > walk_max_xy[1]:
            continue
        hit_this = False
        n_v = len(poly)
        for i in range(n_v):
            ax, ay = poly[i]
            bx, by = poly[(i + 1) % n_v]
            seg_l = math.hypot(bx - ax, by - ay)
            n_st = max(1, int(math.ceil(seg_l / 1.0)))
            for k in range(n_st):
                u = k / n_st
                sx, sy = ax + (bx - ax) * u, ay + (by - ay) * u
                shits = street_grid.hits_at(sx, sy, bz1)
                if shits and any(zh >= bz0 - 3.0 for zh, _ in shits):
                    bldg_encroaches_street += 1
                    hit_this = True
                    if len(overlap_pts) < 40:
                        overlap_pts.append((sx, sy, f"bldg_on_street:{bid}"))
                    break
            if hit_this:
                break
        if not hit_this:
            # Also sample interior 3 m grid
            gx0 = int(math.floor(x0 / 3.0)) * 3
            gy0 = int(math.floor(y0 / 3.0)) * 3
            for sy in range(gy0, int(math.ceil(y1)) + 1, 3):
                for sx in range(gx0, int(math.ceil(x1)) + 1, 3):
                    if point_in_poly_2d(float(sx), float(sy), poly):
                        shits = street_grid.hits_at(float(sx), float(sy), bz1)
                        if shits and any(zh >= bz0 - 3.0 for zh, _ in shits):
                            bldg_encroaches_street += 1
                            hit_this = True
                            if len(overlap_pts) < 40:
                                overlap_pts.append((float(sx), float(sy), f"bldg_on_street:{bid}"))
                            break
                if hit_this:
                    break

    # (B) Prop furniture-zone checks (roadway/gutter, inside building, or < 1.2 m from crosswalk/ramp throat)
    prop_posts = []
    prop_in_roadway = 0
    prop_in_building = 0
    prop_in_cw_throat = 0
    for pr in props_doc["props"]:
        px, py, pz = pr["pos_xyz"]
        pr_r = float(pr.get("radius_m", 0.1))
        pr_h = float(pr.get("height_m", 2.5))
        prop_posts.append((pr["id"], pr["kind"], px, py, pz, pr_r, pr_h))
        if not near_walk_area(px, py):
            continue
        # Center + 8 perimeter points at radius max(pr_r, 0.08) + 0.15 m must NOT hit roadway/gutter/ramp!
        phits = street_grid.hits_at(px, py, pz + 0.8)
        bad_road = False
        if not phits or phits[0][1] not in PROP_ALLOWED_TAGS:
            bad_road = True
        else:
            chk_r = max(pr_r, 0.08) + 0.15
            for ka in range(8):
                ang = ka * math.pi * 0.25
                rh = street_grid.hits_at(px + chk_r * math.cos(ang), py + chk_r * math.sin(ang), pz + 0.8)
                if rh and rh[0][1] in (ROAD_TAGS | {"curb_ramp", "driveway_apron", "parking_lot"}):
                    bad_road = True
                    break
        if bad_road:
            prop_in_roadway += 1
            if len(overlap_pts) < 40:
                overlap_pts.append((px, py, f"prop_road:{pr['id']}"))
        for bid, poly, x0, x1, y0, y1, bz0, bz1 in bldg_polys:
            if px < x0 - pr_r or px > x1 + pr_r or py < y0 - pr_r or py > y1 + pr_r:
                continue
            if dist_point_to_poly_2d(px, py, poly) < pr_r + 0.05:
                prop_in_building += 1
                if len(overlap_pts) < 40:
                    overlap_pts.append((px, py, f"prop_bldg:{pr['id']}"))
                break
        if any(math.hypot(px - rx, py - ry) < 1.20 for rx, ry in walk_cw_throats):
            prop_in_cw_throat += 1
            if len(overlap_pts) < 40:
                overlap_pts.append((px, py, f"prop_cw:{pr['id']}"))

    # (D) Protruding curb-face wedge check: compare EACH upper curb_face vertex (vx, vy, vz)
    #     against its OWN local adjacent sidewalk/curb_top (never centroid vs uphill vertex on hills!)
    protruding_curb_wedges = 0
    for m in street_meshes.values():
        if m["tag"] not in ("curb_face", "curb_face_red") or len(m["tris"]) == 0:
            continue
        pts = m["pos"][m["tris"]]
        zmins = pts[:, :, 2].min(axis=1)
        zmaxs = pts[:, :, 2].max(axis=1)
        for ti in range(len(pts)):
            if zmaxs[ti] - zmins[ti] < 0.04:
                continue
            top_vi = int(np.argmax(pts[ti, :, 2]))
            vx, vy, zt = float(pts[ti, top_vi, 0]), float(pts[ti, top_vi, 1]), float(pts[ti, top_vi, 2])
            if not near_walk_area(vx, vy):
                continue
            # Probe at (vx, vy) plus 0.06 m & 0.12 m around THAT EXACT upper vertex for adjacent
            # sidewalk/curb_top (so steep 30% hillside curbs match their exact top vertex while
            # genuinely protruding curb wedges sticking > 7 cm above all local walk/curb still fail!)
            sw_zs = []
            for zh, tg in street_grid.hits_at(vx, vy, zt + 0.5):
                if tg in ("sidewalk", "curb_top", "curb_top_red") and abs(zh - zt) < 0.45:
                    sw_zs.append(zh)
            for rad in (0.06, 0.12):
                for ka in range(8):
                    ang = ka * math.pi * 0.25
                    nh = street_grid.hits_at(vx + rad * math.cos(ang), vy + rad * math.sin(ang), zt + 0.5)
                    for zh, tg in nh:
                        if tg in ("sidewalk", "curb_top", "curb_top_red") and abs(zh - zt) < 0.45:
                            sw_zs.append(zh)
            if sw_zs and (zt - max(sw_zs)) > 0.07:
                protruding_curb_wedges += 1
                if len(overlap_pts) < 40:
                    overlap_pts.append((vx, vy, "curb_wedge"))

    # (E) Curb-seam hole check: detect missing curb_top/curb_face notches exposing dropped
    #     terrain_skirt/void right between gutter and sidewalk (e.g. exam 1 place_06 ramp hole
    #     or acute corner pit), restricted to patch interior (r <= 102 m, away from 120 m clip edge).
    curb_seam_holes = 0
    for m in street_meshes.values():
        if m["tag"] != "gutter" or len(m["tris"]) == 0:
            continue
        pts = m["pos"][m["tris"]]
        cents = pts.mean(axis=1)
        for ti in range(0, len(pts), 2):
            gx, gy, gz = float(cents[ti, 0]), float(cents[ti, 1]), float(cents[ti, 2])
            if (gx * gx + gy * gy) > 100.0 * 100.0:
                continue
            # Probe 0.45 m outward from gutter: if street mesh is missing AND underlying skirt
            # drops below gutter (> 12 cm pit) or is void while sidewalk/curb_top sits 1.05 m out,
            # flag it! (Does not falsely flag flush yard lawns behind an intact curb_top.)
            for ka in range(4):
                ang = ka * math.pi * 0.5
                dx, dy = math.cos(ang), math.sin(ang)
                hx, hy = gx + 0.45 * dx, gy + 0.45 * dy
                if not street_grid.hits_at(hx, hy, gz + 1.5):
                    mid_h = street_grid.hits_at(gx + 0.22 * dx, gy + 0.22 * dy, gz + 1.5)
                    if mid_h and mid_h[0][1] in ("curb_top", "curb_top_red", "sidewalk"):
                        continue
                    sh = skirt_grid.hits_at(hx, hy, gz + 1.5)
                    if sh and sh[0][0] >= gz - 0.12:
                        continue
                    far_h = street_grid.hits_at(gx + 1.05 * dx, gy + 1.05 * dy, gz + 1.5)
                    if far_h and far_h[0][1] in ("sidewalk", "curb_top", "curb_top_red"):
                        # Confirm real >= 8 cm curb-seam hole (not a 5..20 mm curved-chord sagitta
                        # where curb_top sits 2 cm away): require >= 2 of 4 +-4 cm neighbors missing too!
                        miss_nb = sum(
                            1 for ox, oy in ((0.04, 0.0), (-0.04, 0.0), (0.0, 0.04), (0.0, -0.04))
                            if not street_grid.hits_at(hx + ox, hy + oy, gz + 1.5)
                        )
                        if miss_nb >= 2:
                            curb_seam_holes += 1
                            if len(overlap_pts) < 40:
                                overlap_pts.append((hx, hy, "curb_seam_hole"))
                            break

    # (F) Top-down surface-over-ramp & surface-over-sidewalk occlusion gate (0% GPU):
    #     Catches ANY terrain_skirt, curb_top/red, curb_face, asphalt, gutter, junction_pad, verge,
    #     driveway_apron, or median triangle cutting ABOVE (or within 3 mm coplanar of) a curb_ramp
    #     or sidewalk triangle (e.g. Exam 2 place_06 terrain_skirt swallowing 50% of yellow ramp,
    #     and Exam 2 place_04 red curb needle spearing across yellow ramp!).
    # (G) Curb overhang / cantilevered sliver gate (0% GPU):
    #     Catches ANY curb_top / curb_top_red triangle hovering above road/gutter/ramp, or detached
    #     razor-thin red/grey curb slivers hovering over road/ramp edges.
    all_solid_grid = CpuTriGrid(cell_m=2.0)
    for m in street_meshes.values():
        if m["tag"] not in MARKING_TAGS:
            all_solid_grid.add_mesh(m["pos"], m["tris"], m["tag"])
    for m in skirt_meshes.values():
        all_solid_grid.add_mesh(m["pos"], m["tris"], "terrain_skirt")
    all_solid_grid.finalize()

    surface_over_ramp = 0
    surface_over_sidewalk = 0
    surface_over_gutter = 0
    curb_overhang_or_sliver = 0
    OCCLUDER_OVER_RAMP = {
        "terrain_skirt", "curb_top", "curb_top_red", "sidewalk", "asphalt", "gutter",
        "junction_pad", "verge", "driveway_apron", "median",
    }
    OCCLUDER_OVER_WALK = {
        "terrain_skirt", "asphalt", "gutter", "junction_pad", "verge", "median",
        "curb_top", "curb_top_red",
    }
    for m in street_meshes.values():
        tg_m = m["tag"]
        if tg_m not in ("curb_ramp", "sidewalk", "curb_top", "curb_top_red", "gutter") or len(m["tris"]) == 0:
            continue
        pts = m["pos"][m["tris"]]  # (N, 3, 3)
        cents = pts.mean(axis=1)
        for ti in range(len(pts)):
            cx, cy, cz = float(cents[ti, 0]), float(cents[ti, 1]), float(cents[ti, 2])
            if (cx * cx + cy * cy) > 100.0 * 100.0:
                continue
            t = pts[ti]
            # 10 interior-shrunk samples (5% inward from edges + quarter-points so exact shared
            # boundary edges never false-hit while ANY wedge crossing a ramp/walk IS caught!)
            samples = (
                cents[ti],
                t[0] * 0.95 + cents[ti] * 0.05,
                t[1] * 0.95 + cents[ti] * 0.05,
                t[2] * 0.95 + cents[ti] * 0.05,
                0.5 * (t[0] + t[1]) * 0.95 + cents[ti] * 0.05,
                0.5 * (t[1] + t[2]) * 0.95 + cents[ti] * 0.05,
                0.5 * (t[2] + t[0]) * 0.95 + cents[ti] * 0.05,
                t[0] * 0.55 + cents[ti] * 0.45,
                t[1] * 0.55 + cents[ti] * 0.45,
                t[2] * 0.55 + cents[ti] * 0.45,
            )
            if tg_m == "curb_ramp":
                hit_occ = False
                for sp in samples:
                    sx, sy, sz = float(sp[0]), float(sp[1]), float(sp[2])
                    for zh, htg in all_solid_grid.hits_at(sx, sy, sz + 0.65):
                        if htg == "terrain_skirt" and zh >= sz - 0.015 and zh <= sz + 0.60:
                            surface_over_ramp += 1
                            if len(overlap_pts) < 40:
                                overlap_pts.append((sx, sy, "over_ramp:terrain_skirt"))
                            hit_occ = True
                            break
                        if htg in OCCLUDER_OVER_RAMP and htg != "terrain_skirt" and zh >= sz - 0.002 and zh <= sz + 0.60:
                            # Ignore normal flush sidewalk/curb_top within 6 mm ONLY at exact back edge
                            if htg in ("sidewalk", "curb_top", "curb_top_red") and (zh - sz) < 0.006:
                                continue
                            # Ignore gutter/junction_pad within 6 mm at exact flush ramp bottom lip
                            if htg in ("gutter", "junction_pad", "asphalt") and (zh - sz) < 0.006:
                                continue
                            surface_over_ramp += 1
                            if len(overlap_pts) < 40:
                                overlap_pts.append((sx, sy, f"over_ramp:{htg}"))
                            hit_occ = True
                            break
                    if hit_occ:
                        break
            elif tg_m == "sidewalk":
                # Check centroid + 3 shrunk vertices + 3 edge midpoints for anything cutting above sidewalk
                hit_occ = False
                for sp in samples[:7]:
                    sx, sy, sz = float(sp[0]), float(sp[1]), float(sp[2])
                    for zh, htg in all_solid_grid.hits_at(sx, sy, sz + 0.65):
                        if htg == "terrain_skirt" and zh >= sz - 0.005 and zh <= sz + 0.60:
                            surface_over_sidewalk += 1
                            if len(overlap_pts) < 40:
                                overlap_pts.append((sx, sy, "over_walk:terrain_skirt"))
                            hit_occ = True
                            break
                        if htg in OCCLUDER_OVER_WALK and htg != "terrain_skirt" and zh >= sz + 0.008 and zh <= sz + 0.60:
                            surface_over_sidewalk += 1
                            if len(overlap_pts) < 40:
                                overlap_pts.append((sx, sy, f"over_walk:{htg}"))
                            hit_occ = True
                            break
                    if hit_occ:
                        break
            elif tg_m == "gutter":
                # Check 7 interior-shrunk samples for terrain_skirt poking through gutter
                hit_occ = False
                for sp in samples[:7]:
                    sx, sy, sz = float(sp[0]), float(sp[1]), float(sp[2])
                    for zh, htg in all_solid_grid.hits_at(sx, sy, sz + 0.65):
                        if htg == "terrain_skirt" and zh >= sz - 0.003 and zh <= sz + 0.60:
                            surface_over_gutter += 1
                            if len(overlap_pts) < 40:
                                overlap_pts.append((sx, sy, "over_gutter:terrain_skirt"))
                            hit_occ = True
                            break
                    if hit_occ:
                        break
            elif tg_m in ("curb_top", "curb_top_red"):
                # (G1) Cantilevered overhang: curb_top/red sitting strictly above road/gutter/ramp
                # (use 20%-shrunk corners so 1 mm vertex-weld quantization on flush vertical
                # ramp cheeks never false-fires while any >= 3 mm real overhang is caught!)
                g1_samples = (
                    cents[ti],
                    t[0] * 0.80 + cents[ti] * 0.20,
                    t[1] * 0.80 + cents[ti] * 0.20,
                    t[2] * 0.80 + cents[ti] * 0.20,
                )
                hit_ovh = False
                for sp in g1_samples:
                    sx, sy, sz = float(sp[0]), float(sp[1]), float(sp[2])
                    for zh, htg in all_solid_grid.hits_at(sx, sy, sz + 0.02):
                        if htg in (ROAD_TAGS | {"curb_ramp"}) and (sz - zh) > 0.010 and (sz - zh) < 0.45:
                            curb_overhang_or_sliver += 1
                            if len(overlap_pts) < 40:
                                overlap_pts.append((sx, sy, f"curb_overhang:{tg_m}/{htg}"))
                            hit_ovh = True
                            break
                    if hit_ovh:
                        break
                # (G2) Detached razor-thin curb_top_red needle sliver (e.g. > 0.55 m long, < 4.5 cm altitude)
                if not hit_ovh and tg_m == "curb_top_red":
                    e01 = math.hypot(float(t[1, 0] - t[0, 0]), float(t[1, 1] - t[0, 1]))
                    e12 = math.hypot(float(t[2, 0] - t[1, 0]), float(t[2, 1] - t[1, 1]))
                    e20 = math.hypot(float(t[0, 0] - t[2, 0]), float(t[0, 1] - t[2, 1]))
                    max_e = max(e01, e12, e20)
                    area2 = abs(
                        float(t[1, 0] - t[0, 0]) * float(t[2, 1] - t[0, 1])
                        - float(t[2, 0] - t[0, 0]) * float(t[1, 1] - t[0, 1])
                    )
                    alt = area2 / max(max_e, 1e-9)
                    if max_e > 0.55 and alt < 0.045:
                        # Only flag if near a ramp or overhanging/touching road (not an ordinary bevel inside wide curb)
                        near_rd = False
                        for ka in range(4):
                            ang = ka * math.pi * 0.5
                            nh = all_solid_grid.hits_at(cx + 0.20 * math.cos(ang), cy + 0.20 * math.sin(ang), cz + 0.1)
                            if any(htg in (ROAD_TAGS | {"curb_ramp"}) for _, htg in nh):
                                near_rd = True
                                break
                        if near_rd:
                            curb_overhang_or_sliver += 1
                            if len(overlap_pts) < 40:
                                overlap_pts.append((cx, cy, f"curb_sliver:{tg_m}"))

    # (H) Full-Patch Junction Audit across ALL ground >=3-leg junctions within r <= 100 m
    #     (primary AND secondary junctions, not just the walked corner!):
    #     H1: Unfilleted sharp pointed V-corners or straight-cut fallback fillets (`len <= 2`).
    #     H2: Orphaned/unpaired curb ramps (no crosswalk within 4.0 m AND no paired opposite ramp).
    unfilleted_sharp_corners = 0
    orphaned_curb_ramps = 0
    jaudit_path = export_dir / "junctions_audit.json"
    if jaudit_path.exists():
        jaudit = json.loads(jaudit_path.read_text())
        for j in jaudit.get("junctions", []):
            jcx, jcy = j.get("center_xy", [0.0, 0.0])
            if (jcx * jcx + jcy * jcy) > 100.0 * 100.0:
                continue
            for fl in j.get("fillets", []):
                chord_m = float(fl.get("chord_m", 0.0))
                turn_deg = float(fl.get("turn_angle_deg", 180.0))
                min_int_deg = float(fl.get("min_interior_angle_deg", 180.0))
                min_curve_deg = float(fl.get("min_curve_angle_deg", min_int_deg))
                is_straight = bool(fl.get("is_straight_fallback", False))
                sx, sy = fl.get("start_xy", [jcx, jcy])
                ex, ey = fl.get("end_xy", [jcx, jcy])
                mx, my = 0.5 * (sx + ex), 0.5 * (sy + ey)
                if (mx * mx + my * my) > 100.0 * 100.0:
                    continue
                # Audit EVERY real curb/sidewalk turning corner (20..160 deg) across the 100 m patch
                # (skip internal asphalt-to-asphalt seams where two touching junctions meet in open
                # roadway with zero adjacent sidewalk/curb_top/curb_ramp within 1.1 m):
                # 1) ANY straight-cut fallback (`n_pts <= 2`, e.g. owner #54 V-corners),
                # 2) ANY kinked fillet polyline (`min_curve_deg < 135 deg`), or
                # 3) ANY severe non-tangent kerb jam (`min_int_deg < 75 deg` on 35..145 deg turns).
                if 20.0 <= turn_deg <= 160.0 and (
                    is_straight
                    or (chord_m >= 0.80 and min_curve_deg < 135.0)
                    or (chord_m >= 0.80 and 65.0 <= turn_deg <= 145.0 and min_int_deg < 75.0)
                ):
                    near_walk = False
                    for rad in (0.0, 0.45, 1.05):
                        n_dir = 1 if rad == 0.0 else 8
                        for kd in range(n_dir):
                            ang = kd * math.pi * 0.25
                            nh = street_grid.hits_at(mx + rad * math.cos(ang), my + rad * math.sin(ang))
                            if any(htg in ("sidewalk", "curb_top", "curb_top_red", "curb_ramp") for _, htg in nh):
                                near_walk = True
                                break
                        if near_walk:
                            break
                    if near_walk:
                        unfilleted_sharp_corners += 1
                        if len(overlap_pts) < 40:
                            overlap_pts.append((mx, my, f"sharp_corner:{min_int_deg:.0f}deg"))

    # H2: Cluster ALL curb_ramp triangles across the full export (r <= 118 m) so ramps near the
    #     98 m audit circle still see their opposite-side partner at r = 100..115 m, then verify
    #     every ramp inside r <= 98 m has either a marked crosswalk OR a paired opposite ramp!
    ramp_clusters = []
    for m in street_meshes.values():
        if m["tag"] == "curb_ramp" and len(m["tris"]) > 0:
            cents = m["pos"][m["tris"]].mean(axis=1)
            for row in cents:
                rx, ry, rz = float(row[0]), float(row[1]), float(row[2])
                if (rx * rx + ry * ry) > 118.0 * 118.0:
                    continue
                placed = False
                for cl in ramp_clusters:
                    if math.hypot(rx - cl[0], ry - cl[1]) < 2.6:
                        n_old = cl[3]
                        cl[0] = (cl[0] * n_old + rx) / (n_old + 1)
                        cl[1] = (cl[1] * n_old + ry) / (n_old + 1)
                        cl[2] = (cl[2] * n_old + rz) / (n_old + 1)
                        cl[3] = n_old + 1
                        placed = True
                        break
                if not placed:
                    ramp_clusters.append([rx, ry, rz, 1])
    cw_mark_pts = []
    for m in street_meshes.values():
        if m["tag"] == "marking_crosswalk" and len(m["tris"]) > 0:
            cents = m["pos"][m["tris"]].mean(axis=1)
            for row in cents:
                cw_mark_pts.append((float(row[0]), float(row[1])))
    for ci, (rx, ry, rz, _) in enumerate(ramp_clusters):
        if (rx * rx + ry * ry) > 98.0 * 98.0:
            continue
        has_cw = any(math.hypot(rx - cx, ry - cy) <= 4.2 for cx, cy in cw_mark_pts)
        if has_cw:
            continue
        has_partner = False
        for cj, (ox, oy, oz, _) in enumerate(ramp_clusters):
            if cj == ci:
                continue
            d = math.hypot(ox - rx, oy - ry)
            if 2.2 <= d <= 36.0:
                mx, my = 0.5 * (rx + ox), 0.5 * (ry + oy)
                mh = street_grid.hits_at(mx, my, max(rz, oz) + 2.0)
                if mh and mh[0][1] in (ROAD_TAGS | {"median"}):
                    has_partner = True
                    break
        if not has_partner:
            orphaned_curb_ramps += 1
            if len(overlap_pts) < 40:
                overlap_pts.append((rx, ry, "orphan_curb_ramp"))

    # (I) Full-Patch Corridor Continuity, Dead-End Closure & Back-to-Back Sidewalk Crack Gate (0% GPU):
    #     I1: Chopped curbed street mouths inside r <= 92 m (gutter boundary edges >= 0.25 m facing
    #         empty void at 0.15 m & 0.35 m while flanked perpendicularly by curb_top/sidewalk/ramp) —
    #         catches BOTH severed mid-block streets/bridges AND raw open uncurbed dead-end alleys!
    #     I2: Longitudinal back-to-back sidewalk cracks (0.06..0.75 m empty void between adjacent
    #         ground sidewalks/curbs with |dz| < 0.35 m and total length >= 0.80 m inside r <= 92 m).
    #     I3: Severed forward walk-end sightline (0.5..35 m ahead of frame 1799 inside r <= 105 m
    #         crossing a >= 3.5 m unblocked void into resuming street geometry).
    def extract_boundary_edges(tag_set, max_r=92.0, min_len=0.25):
        ecnt = defaultdict(list)
        for m in street_meshes.values():
            if m["tag"] not in tag_set or len(m["tris"]) == 0:
                continue
            pos = m["pos"]
            tg = m["tag"]
            for t in m["tris"]:
                p = pos[t]
                a2 = (p[1, 0] - p[0, 0]) * (p[2, 1] - p[0, 1]) - (p[2, 0] - p[0, 0]) * (p[1, 1] - p[0, 1])
                if abs(a2) < 1e-6:
                    continue
                if a2 < 0.0:
                    p = p[[0, 2, 1]]
                for k in range(3):
                    a = p[k]
                    b = p[(k + 1) % 3]
                    qa = (int(round(float(a[0]) * 500.0)), int(round(float(a[1]) * 500.0)))
                    qb = (int(round(float(b[0]) * 500.0)), int(round(float(b[1]) * 500.0)))
                    if qa == qb:
                        continue
                    key = (qa, qb) if qa < qb else (qb, qa)
                    ecnt[key].append((a, b, tg))
        edges = []
        r2_lim = max_r * max_r
        for lst in ecnt.values():
            if len(lst) == 1:
                a, b, tg = lst[0]
                dx, dy = float(b[0] - a[0]), float(b[1] - a[1])
                seg_l = math.hypot(dx, dy)
                if seg_l < min_len:
                    continue
                mx = 0.5 * float(a[0] + b[0])
                my = 0.5 * float(a[1] + b[1])
                mz = 0.5 * float(a[2] + b[2])
                if (mx * mx + my * my) > r2_lim:
                    continue
                nx, ny = dy / seg_l, -dx / seg_l  # right normal of CCW edge = outward
                edges.append((a, b, mx, my, mz, nx, ny, dx / seg_l, dy / seg_l, seg_l, tg))
        return edges

    def pt_near_bldg(x, y, pad=0.20):
        for _bid, poly, x0, x1, y0, y1, _bz0, _bz1 in bldg_polys:
            if x < x0 - pad or x > x1 + pad or y < y0 - pad or y > y1 + pad:
                continue
            if dist_point_to_poly_2d(x, y, poly) <= pad:
                return True
        return False

    chopped_curbed_street_mouths = 0
    for a, b, mx, my, mz, nx, ny, tx, ty, seg_l, tg in extract_boundary_edges(ROAD_TAGS, max_r=92.0, min_len=0.25):
        if tg != "gutter":
            continue
        if street_grid.hits_at(mx + 0.15 * nx, my + 0.15 * ny, mz + 1.5):
            continue
        if street_grid.hits_at(mx + 0.35 * nx, my + 0.35 * ny, mz + 1.5):
            continue
        flanked = False
        for sgn, ep in ((-1.0, a), (1.0, b)):
            px = float(ep[0]) + sgn * 0.25 * tx - 0.25 * nx
            py = float(ep[1]) + sgn * 0.25 * ty - 0.25 * ny
            hs = street_grid.hits_at(px, py, mz + 1.5)
            if hs and hs[0][1] in ("curb_top", "curb_top_red", "sidewalk", "curb_ramp"):
                flanked = True
                break
        if flanked:
            chopped_curbed_street_mouths += 1
            if len(overlap_pts) < 40:
                overlap_pts.append((mx, my, "chopped_street_mouth"))

    sidewalk_back_crack_m = 0.0
    for a, b, mx, my, mz, nx, ny, tx, ty, seg_l, _tg in extract_boundary_edges(
        {"sidewalk", "curb_top", "curb_top_red"}, max_r=92.0, min_len=0.25
    ):
        if street_grid.hits_at(mx + 0.07 * nx, my + 0.07 * ny, mz + 1.0):
            continue
        def _probe_crack_gap(px0, py0):
            if street_grid.hits_at(px0 + 0.05 * nx, py0 + 0.05 * ny, mz + 1.0):
                return None
            for d_p in (0.14, 0.22, 0.32, 0.45, 0.60, 0.75):
                qx, qy = px0 + d_p * nx, py0 + d_p * ny
                if pt_near_bldg(qx, qy, pad=0.05):
                    return None
                hs = street_grid.hits_at(qx, qy, mz + 1.0)
                if not hs:
                    continue
                zh, htg = hs[0]
                if htg in ("sidewalk", "curb_top", "curb_top_red", "plaza") and abs(zh - mz) < 0.35:
                    return d_p
                return None
            return None
        d_mid = _probe_crack_gap(mx, my)
        if d_mid is None:
            continue
        # Require a true parallel back-to-back slit (both quarter-points open > 5 cm and still
        # bounded <= 0.75 m by opposite sidewalk!) rather than a diverging acute park-path V-fork
        # where one end meets the concrete fork vertex and the other opens into a wide park lawn.
        q1x, q1y = 0.75 * float(a[0]) + 0.25 * float(b[0]), 0.75 * float(a[1]) + 0.25 * float(b[1])
        q3x, q3y = 0.25 * float(a[0]) + 0.75 * float(b[0]), 0.25 * float(a[1]) + 0.75 * float(b[1])
        d_q1 = _probe_crack_gap(q1x, q1y)
        d_q3 = _probe_crack_gap(q3x, q3y)
        if d_q1 is not None and d_q3 is not None and abs(d_q3 - d_q1) <= 0.15 * max(seg_l, 0.3):
            sidewalk_back_crack_m += seg_l
            if len(overlap_pts) < 40:
                overlap_pts.append((mx, my, f"sidewalk_crack:{d_mid:.2f}m"))

    walk_end_severed_sightline = 0
    if len(frames) >= 60:
        p_prev = frames[-60]["foot_xyz"]
        p_end = frames[-1]["foot_xyz"]
        tdx = float(p_end[0] - p_prev[0])
        tdy = float(p_end[1] - p_prev[1])
        tlen = math.hypot(tdx, tdy)
        if tlen > 0.5:
            ux, uy = tdx / tlen, tdy / tlen
            lx, ly = -uy, ux
            ez0 = float(p_end[2])
            void_run = 0.0
            in_void = False
            crossed_road = False
            for step in range(1, 72):
                d = step * 0.5
                sx, sy = float(p_end[0]) + d * ux, float(p_end[1]) + d * uy
                if (sx * sx + sy * sy) > 105.0 * 105.0:
                    break
                if pt_near_bldg(sx, sy, pad=0.15):
                    break
                hs = street_grid.hits_at(sx, sy, ez0 + 6.0)
                if not hs:
                    void_run += 0.5
                    in_void = True
                else:
                    top_tag = hs[0][1]
                    if in_void and void_run >= 3.5:
                        # Distinguish a genuine severed mid-block street/bridge (where the parallel
                        # roadway +-3.0 m laterally is present before the void, severed inside the
                        # void, and resumes after the void!) from a curving sidewalk whose straight
                        # tangent simply exits the back of the walk into a private city block yard!
                        d_pre = max(0.0, d - void_run - 1.5)
                        d_mid = max(0.0, d - 0.5 * void_run)
                        d_post = d + 1.5
                        has_par_road = False
                        for sgn_l in (-1.0, 1.0):
                            h_pre = street_grid.hits_at(float(p_end[0]) + d_pre * ux + sgn_l * 3.0 * lx, float(p_end[1]) + d_pre * uy + sgn_l * 3.0 * ly, ez0 + 6.0)
                            h_mid = street_grid.hits_at(float(p_end[0]) + d_mid * ux + sgn_l * 3.0 * lx, float(p_end[1]) + d_mid * uy + sgn_l * 3.0 * ly, ez0 + 6.0)
                            h_post = street_grid.hits_at(float(p_end[0]) + d_post * ux + sgn_l * 3.0 * lx, float(p_end[1]) + d_post * uy + sgn_l * 3.0 * ly, ez0 + 6.0)
                            if (h_pre and h_pre[0][1] in ROAD_TAGS) and (not h_mid) and (h_post and h_post[0][1] in ROAD_TAGS):
                                has_par_road = True
                                break
                        if has_par_road:
                            walk_end_severed_sightline += 1
                            if len(overlap_pts) < 40:
                                overlap_pts.append((sx - 0.5 * void_run * ux, sy - 0.5 * void_run * uy, "walk_end_void"))
                        break
                    if top_tag in ROAD_TAGS:
                        crossed_road = True
                    elif crossed_road and top_tag in ("sidewalk", "curb_top", "curb_top_red", "plaza"):
                        # Ray cleanly crossed an intersection onto the far city block — empty interior
                        # lots behind that far sidewalk are normal parcels, not a severed bridge!
                        break
                    void_run = 0.0
                    in_void = False

    # (J) Marking Isolation & Depressed Driveway Curb-Cut Gate (0% GPU):
    #     J1: Stop bars must span approaching motor travel lanes ONLY (never overlap a curbside
    #         parking bay or intersect/graze a parking T-mark, and width >= 0.28 m).
    #     J2: Street parking stall T/L-marks must NEVER sit inside red daylighting zones or
    #         driveway apron throats.
    #     J3: Every carved driveway / parking-lot entrance must depress the curb face (< 6 cm)
    #         with zero uncut 15 cm raised curb wall blocking the entrance throat.
    stopbar_crosses_parking = 0
    parking_tick_in_no_park = 0
    driveway_blocked_by_curb = 0
    if audit_doc is not None:
        def seg_pt_dist(px, py, a, b):
            dx, dy = b[0] - a[0], b[1] - a[1]
            l2 = dx * dx + dy * dy
            t = 0.0 if l2 < 1e-12 else max(0.0, min(1.0, ((px - a[0]) * dx + (py - a[1]) * dy) / l2))
            return math.hypot(px - (a[0] + t * dx), py - (a[1] + t * dy))

        def segs_intersect_2d(a, b, c, d):
            def ccw(p, q, r):
                return (q[0] - p[0]) * (r[1] - p[1]) - (q[1] - p[1]) * (r[0] - p[0])
            d1, d2 = ccw(a, b, c), ccw(a, b, d)
            d3, d4 = ccw(c, d, a), ccw(c, d, b)
            return ((d1 > 0 and d2 < 0) or (d1 < 0 and d2 > 0)) and ((d3 > 0 and d4 < 0) or (d3 < 0 and d4 > 0))

        def seg_seg_dist(a, b, c, d):
            if segs_intersect_2d(a, b, c, d):
                return 0.0
            return min(
                seg_pt_dist(a[0], a[1], c, d),
                seg_pt_dist(b[0], b[1], c, d),
                seg_pt_dist(c[0], c[1], a, b),
                seg_pt_dist(d[0], d[1], a, b),
            )

        def seg_poly_min_dist(a, b, poly):
            if len(poly) < 3:
                return 1e9
            for k in range(5):
                u = k * 0.25
                px = a[0] + (b[0] - a[0]) * u
                py = a[1] + (b[1] - a[1]) * u
                if point_in_poly_2d(px, py, poly):
                    return 0.0
            best = 1e9
            n = len(poly)
            for i in range(n):
                best = min(best, seg_seg_dist(a, b, poly[i], poly[(i + 1) % n]))
            return best

        lot_polys = [l["polygon_xy"] for l in audit_doc.get("parking_lots", []) if len(l.get("polygon_xy", [])) >= 3]
        curb_bays = [
            b["polygon_xy"]
            for b in audit_doc.get("parking_bays", [])
            if b.get("kind") not in ("SurfaceLotStall", "AccessibleStall") and len(b.get("polygon_xy", [])) >= 3
        ]
        red_segs = []
        for rc in audit_doc.get("red_curbs", []):
            pts = rc.get("points_xy", [])
            for i in range(len(pts) - 1):
                red_segs.append((pts[i], pts[i + 1]))
        drv_aprons = [
            d["apron_polygon_xy"]
            for d in audit_doc.get("driveways", [])
            if len(d.get("apron_polygon_xy", [])) >= 3
        ]
        street_ticks = []
        for tk in audit_doc.get("parking_stall_ticks", []):
            pts = tk.get("points_xy", [])
            if len(pts) < 2:
                continue
            mid_t = [0.5 * (pts[0][0] + pts[-1][0]), 0.5 * (pts[0][1] + pts[-1][1])]
            if (mid_t[0] * mid_t[0] + mid_t[1] * mid_t[1]) > 105.0 * 105.0:
                continue
            if any(point_in_poly_2d(mid_t[0], mid_t[1], lp) for lp in lot_polys):
                continue
            for i in range(len(pts) - 1):
                street_ticks.append((pts[i], pts[i + 1]))

        # J1: StopBar isolation vs parking bays & parking ticks + rulebook thickness >= 0.28 m
        for sb in audit_doc.get("stop_bars", []):
            pts = sb.get("points_xy", [])
            if len(pts) < 2:
                continue
            a, b = pts[0], pts[-1]
            mx, my = 0.5 * (a[0] + b[0]), 0.5 * (a[1] + b[1])
            if (mx * mx + my * my) > 105.0 * 105.0:
                continue
            bad_sb = float(sb.get("width_m", 0.0)) < 0.28
            if not bad_sb:
                for bp in curb_bays:
                    if seg_poly_min_dist(a, b, bp) < 0.12:
                        bad_sb = True
                        break
            if not bad_sb:
                for ta, tb in street_ticks:
                    if seg_seg_dist(a, b, ta, tb) < 0.15:
                        bad_sb = True
                        break
            if bad_sb:
                stopbar_crosses_parking += 1
                if len(overlap_pts) < 40:
                    overlap_pts.append((mx, my, "stopbar_crosses_parking"))

        # J2: Street ParkingStallTick clearance from RedCurbPaint and DrivewayAprons
        for ta, tb in street_ticks:
            mx, my = 0.5 * (ta[0] + tb[0]), 0.5 * (ta[1] + tb[1])
            bad_tk = False
            for ra, rb in red_segs:
                if seg_seg_dist(ta, tb, ra, rb) < 0.32:
                    bad_tk = True
                    break
            if not bad_tk:
                for ap in drv_aprons:
                    if seg_poly_min_dist(ta, tb, ap) < 0.15:
                        bad_tk = True
                        break
            if bad_tk:
                parking_tick_in_no_park += 1
                if len(overlap_pts) < 40:
                    overlap_pts.append((mx, my, "parking_tick_in_nopark"))

        # J3: Carved driveway throat must NOT be blocked by an uncut >= 6 cm raised curb_face wall!
        # Measure the true vertical-edge height of each curb_face triangle (not max(z)-min(z),
        # which inflates a 2.5 cm dipped lip by longitudinal hillside grade across a 0.5 m span!).
        curb_face_tris = []
        for m in street_meshes.values():
            if m["tag"] in ("curb_face", "curb_face_red") and len(m["tris"]) > 0:
                pts_cf = m["pos"][m["tris"]]
                e01_xy = np.hypot(pts_cf[:, 1, 0] - pts_cf[:, 0, 0], pts_cf[:, 1, 1] - pts_cf[:, 0, 1])
                e12_xy = np.hypot(pts_cf[:, 2, 0] - pts_cf[:, 1, 0], pts_cf[:, 2, 1] - pts_cf[:, 1, 1])
                e20_xy = np.hypot(pts_cf[:, 0, 0] - pts_cf[:, 2, 0], pts_cf[:, 0, 1] - pts_cf[:, 2, 1])
                e01_z = np.abs(pts_cf[:, 1, 2] - pts_cf[:, 0, 2])
                e12_z = np.abs(pts_cf[:, 2, 2] - pts_cf[:, 1, 2])
                e20_z = np.abs(pts_cf[:, 0, 2] - pts_cf[:, 2, 2])
                hs = np.where(
                    e01_xy < 0.03,
                    e01_z,
                    np.where(e12_xy < 0.03, e12_z, np.where(e20_xy < 0.03, e20_z, 0.0)),
                )
                cs = pts_cf[:, :, :2].mean(axis=1)
                for idx_cf in np.flatnonzero(hs >= 0.06):
                    curb_face_tris.append((float(cs[idx_cf, 0]), float(cs[idx_cf, 1]), float(hs[idx_cf])))
        apron_cents = []
        for m in street_meshes.values():
            if m["tag"] == "driveway_apron" and len(m["tris"]) > 0:
                cs = m["pos"][m["tris"]][:, :, :2].mean(axis=1)
                for row in cs:
                    apron_cents.append((float(row[0]), float(row[1])))
        for drv in audit_doc.get("driveways", []):
            if not drv.get("carved", False):
                continue
            cx_d, cy_d = drv["curb_point_xy"]
            if (cx_d * cx_d + cy_d * cy_d) > 102.0 * 102.0:
                continue
            nx_d, ny_d = drv["outward_normal_xy"]
            nl = math.hypot(nx_d, ny_d)
            if nl < 1e-6:
                continue
            nx_d, ny_d = nx_d / nl, ny_d / nl
            tx_d, ty_d = -ny_d, nx_d
            half_throat = float(drv.get("width_m", 3.0)) * 0.42
            blocked_cf = False
            for fx_c, fy_c, h_c in curb_face_tris:
                rx, ry = fx_c - cx_d, fy_c - cy_d
                along = abs(rx * tx_d + ry * ty_d)
                across = abs(rx * nx_d + ry * ny_d)
                if along <= half_throat and across <= 0.22:
                    blocked_cf = True
                    break
            has_apron = any(math.hypot(ax - cx_d, ay - cy_d) <= max(2.2, half_throat + 1.2) for ax, ay in apron_cents)
            if blocked_cf or not has_apron:
                driveway_blocked_by_curb += 1
                if len(overlap_pts) < 40:
                    overlap_pts.append((cx_d, cy_d, "driveway_curb_blocked"))

    # Gate K (#79): 0%-GPU transverse carriageway coverage & gutter-vs-curb vertical chord check
    # (catches missing longitudinal road strips AND long unsubdivided flat road chords floating
    # above curved hillside curbs/sidewalks, e.g. Exam 3 place_06 NW 159 m chord!).
    road_transverse_voids = 0
    gutter_above_curb_chords = 0
    _gutter_samples = []
    for m in street_meshes.values():
        if m["tag"] == "gutter" and len(m["tris"]) > 0:
            gpts = m["pos"][m["tris"]]
            gcents = gpts.mean(axis=1)
            in_r = np.flatnonzero((gcents[:, 0] ** 2 + gcents[:, 1] ** 2) <= 72.0 * 72.0)
            if len(in_r) > 0:
                stride = max(1, len(in_r) // 160)
                for idx_g in in_r[::stride]:
                    _gutter_samples.append((
                        float(gcents[idx_g, 0]),
                        float(gcents[idx_g, 1]),
                        float(gcents[idx_g, 2]),
                    ))
    _dir8 = [(math.cos(k * math.pi / 4.0), math.sin(k * math.pi / 4.0)) for k in range(8)]
    _seen_void_cells = set()
    _seen_chord_cells = set()
    for gx_k, gy_k, gz_k in _gutter_samples:
        # Locate the CLOSEST adjacent curb_top across all 8 directions (so steep hillside streets
        # never pick a 0.68 m diagonally-downhill probe over the true 0.28 m perpendicular curb!).
        best_curb = None
        best_r = 999.0
        for r_step in (0.20, 0.32, 0.46, 0.62):
            for dx8, dy8 in _dir8:
                qx, qy = gx_k + dx8 * r_step, gy_k + dy8 * r_step
                hs = street_grid.hits_at(qx, qy, gz_k + 3.5)
                curb_hs = [zh for zh, tg in hs if tg in ("curb_top", "curb_top_red") and abs(zh - gz_k) < 3.5]
                if curb_hs:
                    cz_k = min(curb_hs, key=lambda z: abs(z - gz_k))
                    if r_step < best_r:
                        best_r = r_step
                        best_curb = (dx8, dy8, qx, qy, cz_k)
            if best_curb is not None:
                break
        if best_curb is None:
            continue
        cdx, cdy, cqx, cqy, cz_k = best_curb
        # K1: Sample gutter INVERT strictly 0.14 m inward from the perpendicular curb_top (never
        # falling back to a 0.68 m uphill gutter centroid on a 35% SF hill!). Gutter invert must
        # sit BELOW adjacent curb_top (normally -0.15 m), NEVER > +0.08 m above it!
        inv_hs = street_grid.hits_at(cqx - cdx * 0.14, cqy - cdy * 0.14, gz_k + 3.5)
        inv_gs = [zh for zh, tg in inv_hs if tg == "gutter" and abs(zh - gz_k) < 2.5]
        if inv_gs:
            gz_edge = min(inv_gs, key=lambda z: abs(z - gz_k))
            if (gz_edge - cz_k) > 0.08:
                ckey = (int(round(gx_k / 4.0)), int(round(gy_k / 4.0)))
                if ckey not in _seen_chord_cells:
                    _seen_chord_cells.add(ckey)
                    gutter_above_curb_chords += 1
                    if len(overlap_pts) < 40:
                        overlap_pts.append((gx_k, gy_k, "gutter_above_curb_chord"))
        # K2: Walk transversely INWARD across carriageway (-cdx, -cdy) in 0.25 m steps looking for
        # genuine interior longitudinal voids (>= 0.50 m wide, i.e. >= 2 consecutive missing probes)
        inx, iny = -cdx, -cdy
        in_road = False
        seen_inner_road = False
        cur_z = gz_k
        void_run = 0
        void_first_xy = None
        for step_i in range(1, 65):  # up to 16.0 m across carriageway
            sx_k = gx_k + inx * (step_i * 0.25)
            sy_k = gy_k + iny * (step_i * 0.25)
            hs = street_grid.hits_at(sx_k, sy_k, cur_z + 2.5)
            near_hs = [(zh, tg) for zh, tg in hs if abs(zh - cur_z) < 2.2]
            tags_here = {tg for _, tg in near_hs}
            if tags_here & ({"curb_top", "curb_top_red", "curb_face", "curb_face_red", "sidewalk", "median", "verge", "grass", "curb_ramp", "driveway_apron", "plaza"}):
                break
            if tags_here & ROAD_TAGS:
                road_zs = [zh for zh, tg in near_hs if tg in ROAD_TAGS]
                if road_zs:
                    cur_z = min(road_zs, key=lambda z: abs(z - cur_z))
                if in_road and void_run >= 2 and void_run <= 16 and void_first_xy is not None:
                    vkey = (int(round(void_first_xy[0] / 3.0)), int(round(void_first_xy[1] / 3.0)))
                    if vkey not in _seen_void_cells:
                        _seen_void_cells.add(vkey)
                        road_transverse_voids += 1
                        if len(overlap_pts) < 40:
                            overlap_pts.append((void_first_xy[0], void_first_xy[1], "road_transverse_void"))
                if "gutter" in tags_here and seen_inner_road and step_i >= 6:
                    # Reached the opposite curb gutter of this carriageway; stop so we don't cross
                    # a median/freeway separator into a completely separate parallel roadway!
                    break
                if tags_here & {"asphalt", "junction_pad", "bike_lane"}:
                    seen_inner_road = True
                in_road = True
                void_run = 0
                void_first_xy = None
            elif not near_hs:
                if in_road:
                    if void_run == 0:
                        void_first_xy = (sx_k, sy_k)
                    void_run += 1
                    if void_run > 16:
                        break
            else:
                # Non-road non-curb (e.g. marking over road)
                pass

    # Gate L (Exam 4 regression gate, 0% GPU):
    #   L1: Every marked crosswalk in the 120 m patch must have a carved curb_ramp on BOTH curbed
    #       ends AND must never have crosswalk stripes buried/diagonally-sliced by a corner sidewalk/curb.
    #   L2: Every carved curb_ramp must be paired with a marked crosswalk within 3.6 m (no orphaned
    #       mid-block / unmarked yellow curb ramps).
    #   L3: Retaining walls must never slice through sidewalks, footpaths, curbs, gutters, or roads.
    #   L4: Raw asphalt/junction_pad must never stab directly across a sidewalk without curb/gutter.
    #   L5: terrain_skirt triangles must stay short-edge (<= 4.5 m) and bounded in drop (dz <= 2.2 m)
    #       with zero 40-90 m ear-clipping sky fins or sheer folded vertical cliff cavities.
    crosswalk_missing_ramp_or_clipped = 0
    orphaned_curb_ramp_no_crosswalk = 0
    retaining_wall_intrudes_walk_or_road = 0
    asphalt_spike_across_sidewalk = 0
    terrain_skirt_long_chord_or_cliff = 0

    _cw_m = street_meshes.get("street_marking_crosswalk")
    _ramp_m = street_meshes.get("street_curb_ramp")
    _ramp_cents = (
        _ramp_m["pos"][_ramp_m["tris"]].mean(axis=1)
        if (_ramp_m is not None and len(_ramp_m["tris"]) > 0)
        else np.zeros((0, 3), dtype=np.float64)
    )
    _cw_all_cents = (
        _cw_m["pos"][_cw_m["tris"]].mean(axis=1)
        if (_cw_m is not None and len(_cw_m["tris"]) > 0)
        else np.zeros((0, 3), dtype=np.float64)
    )

    def _cluster_tris_2d(cents_xy, rad):
        n = len(cents_xy)
        if n == 0:
            return []
        parent = list(range(n))
        def find(x):
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x
        def union(a, b):
            ra, rb = find(a), find(b)
            if ra != rb:
                parent[ra] = rb
        cells = defaultdict(list)
        inv = 1.0 / rad
        r2 = rad * rad
        for i in range(n):
            gx = int(math.floor(float(cents_xy[i, 0]) * inv))
            gy = int(math.floor(float(cents_xy[i, 1]) * inv))
            for dx in (-1, 0, 1):
                for dy in (-1, 0, 1):
                    for j in cells.get((gx + dx, gy + dy), ()):
                        ddx = float(cents_xy[i, 0] - cents_xy[j, 0])
                        ddy = float(cents_xy[i, 1] - cents_xy[j, 1])
                        if ddx * ddx + ddy * ddy <= r2:
                            union(i, j)
            cells[(gx, gy)].append(i)
        comps = defaultdict(list)
        for i in range(n):
            comps[find(i)].append(i)
        return list(comps.values())

    # L1: Crosswalk 2-end ramp coverage + corner-sidewalk clipping check
    # Cluster whole crosswalks first (so no crosswalk straddling r=90m is sliced in half!),
    # then audit every crosswalk cluster whose centroid lies inside r <= 90 m.
    if _cw_m is not None and len(_cw_m["tris"]) > 0:
        _cw_pts_all = _cw_m["pos"][_cw_m["tris"]]
        if len(_cw_all_cents) > 0:
            for comp in _cluster_tris_2d(_cw_all_cents[:, :2], 2.4):
                if len(comp) < 4:
                    continue
                c_pts = _cw_pts_all[comp]  # (K, 3, 3)
                v_flat = c_pts.reshape(-1, 3)
                mean_xy = v_flat[:, :2].mean(axis=0)
                if float(mean_xy[0] ** 2 + mean_xy[1] ** 2) > 90.0 * 90.0:
                    continue
                dxy = v_flat[:, :2] - mean_xy
                cov = (dxy.T @ dxy) / max(len(dxy), 1)
                eigvals, eigvecs = np.linalg.eigh(cov)
                u_vec = eigvecs[:, 1]  # major axis along crosswalk
                p_vec = eigvecs[:, 0]  # minor axis along bar length
                u_proj = dxy @ u_vec
                p_proj = dxy @ p_vec
                u_min, u_max = float(u_proj.min()), float(u_proj.max())
                span_u = u_max - u_min
                if span_u < 2.2:
                    continue
                # Check if any crosswalk vertex is buried beneath raised sidewalk/curb_top
                buried_hit = False
                for vi in range(0, len(v_flat), max(1, len(v_flat) // 48)):
                    vx, vy, vz = float(v_flat[vi, 0]), float(v_flat[vi, 1]), float(v_flat[vi, 2])
                    for zh, tg in street_grid.hits_at(vx, vy, vz + 0.65):
                        if tg in ("sidewalk", "curb_top", "curb_top_red") and zh > vz + 0.015:
                            buried_hit = True
                            break
                    if buried_hit:
                        break
                # Check bar-length chopping at either end (diagonal sidewalk corner slicing stripes!)
                # Measure full p-span of EVERY triangle whose centroid sits in each slice so a gently
                # tilted full-length bar is never sliced in half by a vertex cutoff!
                tri_u = c_pts[:, :, :2].mean(axis=1) - mean_xy
                tri_u = tri_u @ u_vec
                mid_spans = []
                for frac in (0.30, 0.45, 0.55, 0.70):
                    uc = u_min + frac * span_u
                    sel_t = np.abs(tri_u - uc) <= 0.70
                    if np.count_nonzero(sel_t) >= 2:
                        sv = c_pts[sel_t].reshape(-1, 3)[:, :2] - mean_xy
                        sp = sv @ p_vec
                        mid_spans.append(float(sp.max() - sp.min()))
                med_bar_len = float(np.median(mid_spans)) if mid_spans else 0.0
                chopped_end = False
                if med_bar_len >= 1.5:
                    for u_e in (u_min + 0.55, u_max - 0.55):
                        sel_t = np.abs(tri_u - u_e) <= 0.70
                        if np.count_nonzero(sel_t) >= 2:
                            sv = c_pts[sel_t].reshape(-1, 3)[:, :2] - mean_xy
                            sp = sv @ p_vec
                            end_bar_len = float(sp.max() - sp.min())
                            if end_bar_len < 0.55 * med_bar_len:
                                chopped_end = True
                                break
                # Check BOTH curbed ends for a carved curb_ramp within 3.2 m
                missing_ramp = False
                for is_hi in (False, True):
                    sel_end = (u_proj >= u_max - 0.85) if is_hi else (u_proj <= u_min + 0.85)
                    end_v = v_flat[sel_end] if np.any(sel_end) else v_flat
                    ex, ey, ez = float(end_v[:, 0].mean()), float(end_v[:, 1].mean()), float(end_v[:, 2].mean())
                    out_u = u_vec if is_hi else -u_vec
                    curbed_end = False
                    for dp in (0.45, 0.90, 1.40, 1.95):
                        px_e = ex + float(out_u[0]) * dp
                        py_e = ey + float(out_u[1]) * dp
                        hs = street_grid.hits_at(px_e, py_e, ez + 1.5)
                        if hs and hs[0][1] in ("sidewalk", "curb_top", "curb_top_red", "curb_ramp") and abs(hs[0][0] - ez) < 0.75:
                            curbed_end = True
                            break
                    if curbed_end:
                        has_ramp = (
                            len(_ramp_cents) > 0
                            and float(np.hypot(_ramp_cents[:, 0] - ex, _ramp_cents[:, 1] - ey).min()) <= 3.3
                        )
                        if not has_ramp:
                            missing_ramp = True
                            if len(overlap_pts) < 40:
                                overlap_pts.append((ex, ey, "cw_missing_ramp"))
                            break
                if buried_hit or chopped_end or missing_ramp:
                    crosswalk_missing_ramp_or_clipped += 1
                    if len(overlap_pts) < 40:
                        overlap_pts.append((float(mean_xy[0]), float(mean_xy[1]), "cw_clipped_or_no_ramp"))

    # L2: Orphaned curb ramps with NO paired marked crosswalk within 3.8 m
    if len(_ramp_cents) > 0:
        _in_rmp = np.flatnonzero((_ramp_cents[:, 0] ** 2 + _ramp_cents[:, 1] ** 2) <= 90.0 * 90.0)
        if len(_in_rmp) > 0:
            _sub_r = _ramp_cents[_in_rmp]
            for comp in _cluster_tris_2d(_sub_r[:, :2], 1.8):
                rc_xy = _sub_r[comp, :2].mean(axis=0)
                if len(_cw_all_cents) == 0:
                    orphaned_curb_ramp_no_crosswalk += 1
                    if len(overlap_pts) < 40:
                        overlap_pts.append((float(rc_xy[0]), float(rc_xy[1]), "orphan_ramp_no_cw"))
                else:
                    d_cw = float(np.hypot(_cw_all_cents[:, 0] - rc_xy[0], _cw_all_cents[:, 1] - rc_xy[1]).min())
                    if d_cw > 3.8:
                        orphaned_curb_ramp_no_crosswalk += 1
                        if len(overlap_pts) < 40:
                            overlap_pts.append((float(rc_xy[0]), float(rc_xy[1]), f"orphan_ramp:{d_cw:.1f}m"))

    # L3: Retaining wall intruding into sidewalk, footpath, curb, gutter, or roadway
    _rw_m = street_meshes.get("street_retaining_wall")
    if _rw_m is not None and len(_rw_m["tris"]) > 0:
        _rw_pts = _rw_m["pos"][_rw_m["tris"]]
        _rw_c = _rw_pts.mean(axis=1)
        _rw_seen = set()
        for ti in np.flatnonzero((_rw_c[:, 0] ** 2 + _rw_c[:, 1] ** 2) <= 95.0 * 95.0):
            p = _rw_pts[ti]
            z_lo = float(p[:, 2].min())
            z_hi = float(p[:, 2].max())
            if z_hi - z_lo < 0.12:
                continue
            cx, cy = float(_rw_c[ti, 0]), float(_rw_c[ti, 1])
            # Horizontal tangent along wall segment
            e_vecs = [p[1, :2] - p[0, :2], p[2, :2] - p[1, :2], p[0, :2] - p[2, :2]]
            e_best = max(e_vecs, key=lambda v: float(v[0] * v[0] + v[1] * v[1]))
            el = math.hypot(float(e_best[0]), float(e_best[1]))
            if el < 0.05:
                continue
            nx_w, ny_w = -float(e_best[1]) / el, float(e_best[0]) / el
            # Skip low <= 0.32 m raised traffic-island / median / refuge-island perimeter curb rims
            # (mesh.rs `emit_raised_j_island` tags 15 cm raised island curb faces as retaining_wall
            # sitting strictly flush between road at z_lo and median/sidewalk top at z_hi).
            is_median_rim = (z_hi - z_lo) <= 0.48 and any(
                tg == "median" and (z_lo - 0.15) <= zh <= (z_hi + 0.25)
                for qx, qy in ((cx, cy), (cx + 0.22 * nx_w, cy + 0.22 * ny_w), (cx - 0.22 * nx_w, cy - 0.22 * ny_w))
                for zh, tg in street_grid.hits_at(qx, qy, z_hi + 0.35)
            )
            if not is_median_rim and (z_hi - z_lo) <= 0.45:
                cz_w = float(_rw_c[ti, 2])
                _hp = street_grid.hits_at(cx + 0.22 * nx_w, cy + 0.22 * ny_w, z_hi + 0.35)
                _hn = street_grid.hits_at(cx - 0.22 * nx_w, cy - 0.22 * ny_w, z_hi + 0.35)
                _hc = street_grid.hits_at(cx, cy, z_hi + 0.35)
                _sw_p = [zh for zh, tg in _hp if tg == "sidewalk" and abs(zh - cz_w) <= 0.20]
                _sw_n = [zh for zh, tg in _hn if tg == "sidewalk" and abs(zh - cz_w) <= 0.20]
                _rd_p = [zh for zh, tg in _hp if tg in ROAD_TAGS and abs(zh - cz_w) <= 0.20]
                _rd_n = [zh for zh, tg in _hn if tg in ROAD_TAGS and abs(zh - cz_w) <= 0.20]
                _sw_c = [zh for zh, tg in _hc if tg == "sidewalk" and abs(zh - cz_w) <= 0.20]
                _rd_c = [zh for zh, tg in _hc if tg in ROAD_TAGS and abs(zh - cz_w) <= 0.20]
                def _is_curb_riser(sws, rds):
                    return any(0.08 <= (sz - rz) <= 0.24 and abs(0.5 * (sz + rz) - cz_w) <= 0.12 for sz in sws for rz in rds)
                if (
                    (_is_curb_riser(_sw_p, _rd_n) and not _sw_n)
                    or (_is_curb_riser(_sw_n, _rd_p) and not _sw_p)
                    or (_is_curb_riser(_sw_c, _rd_c) and not (_sw_p and _sw_n))
                ):
                    is_median_rim = True
            if is_median_rim:
                continue
            intrudes = False
            for qx, qy in ((cx, cy), (float(p[0, 0]), float(p[0, 1])), (float(p[1, 0]), float(p[1, 1])), (float(p[2, 0]), float(p[2, 1]))):
                for zh, tg in street_grid.hits_at(qx, qy, z_hi + 0.65):
                    if tg in (ROAD_TAGS | {"curb_ramp", "curb_top", "curb_top_red"}) and (z_lo - 0.15) <= zh <= (z_hi + 0.45):
                        intrudes = True
                        break
                if intrudes:
                    break
            if not intrudes:
                # Check if sidewalk/footpath sits on BOTH sides of the wall (slicing through a walk!)
                h_pos = [zh for zh, tg in street_grid.hits_at(cx + 0.28 * nx_w, cy + 0.28 * ny_w, z_hi + 0.65)
                         if tg in WALK_TAGS and (z_lo - 0.20) <= zh <= (z_hi + 0.45)]
                h_neg = [zh for zh, tg in street_grid.hits_at(cx - 0.28 * nx_w, cy - 0.28 * ny_w, z_hi + 0.65)
                         if tg in WALK_TAGS and (z_lo - 0.20) <= zh <= (z_hi + 0.45)]
                if h_pos and h_neg:
                    intrudes = True
            if intrudes:
                rkey = (int(round(cx / 2.0)), int(round(cy / 2.0)))
                if rkey not in _rw_seen:
                    _rw_seen.add(rkey)
                    retaining_wall_intrudes_walk_or_road += 1
                    if len(overlap_pts) < 40:
                        overlap_pts.append((cx, cy, "retwall_in_walk_or_road"))

    # L4: Raw asphalt/junction_pad stabbing directly into a sidewalk/footpath without curb/gutter
    _spike_seen = set()
    for a, b, mx, my, mz, nx, ny, tx, ty, seg_l, tg in extract_boundary_edges(ROAD_TAGS, max_r=90.0, min_len=0.35):
        if tg not in ("junction_pad", "asphalt"):
            continue
        h_out1 = street_grid.hits_at(mx + 0.12 * nx, my + 0.12 * ny, mz + 0.85)
        h_out2 = street_grid.hits_at(mx + 0.65 * nx, my + 0.65 * ny, mz + 0.85)
        if not h_out1 or not h_out2:
            continue
        if h_out1[0][1] == "sidewalk" and h_out2[0][1] == "sidewalk" and abs(h_out1[0][0] - mz) < 0.09:
            # Verify no curb_top, curb_ramp, driveway_apron, or gutter transitions this edge
            near_trans = any(
                any(tg2 in ("curb_top", "curb_top_red", "curb_ramp", "driveway_apron", "gutter")
                    for _, tg2 in street_grid.hits_at(mx + off * nx, my + off * ny, mz + 0.85))
                for off in (-0.15, -0.05, 0.05, 0.15)
            )
            if not near_trans:
                skey = (int(round(mx / 2.0)), int(round(my / 2.0)))
                if skey not in _spike_seen:
                    _spike_seen.add(skey)
                    asphalt_spike_across_sidewalk += 1
                    if len(overlap_pts) < 40:
                        overlap_pts.append((mx, my, "asphalt_spike_into_sidewalk"))

    # L5: terrain_skirt long ear-clipping chords (> 4.5 m) or sheer vertical cliff cavities (dz > 2.2 m)
    _sk_seen = set()
    for m in skirt_meshes.values():
        if len(m["tris"]) == 0:
            continue
        spts = m["pos"][m["tris"]]
        sc = spts.mean(axis=1)
        in_sk = np.flatnonzero((sc[:, 0] ** 2 + sc[:, 1] ** 2) <= 102.0 * 102.0)
        if len(in_sk) == 0:
            continue
        sp = spts[in_sk]
        e01 = np.hypot(sp[:, 1, 0] - sp[:, 0, 0], sp[:, 1, 1] - sp[:, 0, 1])
        e12 = np.hypot(sp[:, 2, 0] - sp[:, 1, 0], sp[:, 2, 1] - sp[:, 1, 1])
        e20 = np.hypot(sp[:, 0, 0] - sp[:, 2, 0], sp[:, 0, 1] - sp[:, 2, 1])
        emax = np.maximum(np.maximum(e01, e12), e20)
        dzs = sp[:, :, 2].max(axis=1) - sp[:, :, 2].min(axis=1)
        bad_sk = np.flatnonzero((emax > 4.5) | (dzs > 2.2))
        for bi in bad_sk:
            cx, cy, cz = float(sc[in_sk[bi], 0]), float(sc[in_sk[bi], 1]), float(sc[in_sk[bi], 2])
            if emax[bi] <= 4.5:
                # Short 1.5m grid cell buried strictly underneath opaque street/bridge decks is invisible;
                # only flag exposed > 2.2 m vertical cliff faces visible outside/above the street mesh!
                hs_above = street_grid.hits_at(cx, cy, cz + 12.0)
                if hs_above and hs_above[0][0] >= cz + 0.05:
                    continue
            skey = (int(round(cx / 4.0)), int(round(cy / 4.0)))
            if skey not in _sk_seen:
                _sk_seen.add(skey)
                terrain_skirt_long_chord_or_cliff += 1
                if len(overlap_pts) < 40:
                    overlap_pts.append((cx, cy, f"skirt_chord_cliff:e={emax[bi]:.1f},dz={dzs[bi]:.1f}"))

    # Gate M (Exam 5 regression gate, 0% GPU):
    #   M1: Longitudinal road & crosswalk roller-coaster / vertical-curvature gate (r <= 95 m):
    #       FAIL on local sag/crest hump |z(s) - 0.5*(z(s-6m)+z(s+6m))| > 0.30 m or abrupt
    #       grade flip > 10% over 6 m along any ground corridor or crosswalk bar (plus warped
    #       crosswalks with 3 m buckle > 0.18 m or cross-slope > 25%).
    #   M2: Extended forward-sightline severed-roadway gate (0..50 m ahead of walk end inside
    #       r <= 105 m): FAIL if walk corridor & adjacent boulevard/roadway terminate into an
    #       un-capped / unblocked open void (no building wall, no perpendicular cross-street).
    #   M3: Median/sidewalk pole clearance tightening: FAIL if any walk frame passes within
    #       < 0.45 m lateral surface clearance of a sign, signal, lamp, or utility pole.
    #   M4: Corridor rail-pinning fan / stretched asphalt chord gate (r <= 95 m): FAIL if any
    #       street_asphalt triangle has horizontal edge > 12.0 m OR quantized vertex fan degree >= 14.
    #   M5: Oversized driveway apron runway gate (r <= 95 m): FAIL if street_driveway_apron max_edge > 12.0 m.
    #   M6: Colliding white pavement stencil / KEEP CLEAR self-overlap gate (r <= 95 m).
    #   N1: Hard zero-tolerance building-vs-building overlap gate (> 0.01 m^2 / > 1 cm overlap).
    #   N2: Hard recessed surface train/tram rail geometry gate (0 floating > 2 cm, 0 buried below
    #       asphalt, 0 piercing raised curbs/sidewalks or buildings).
    road_or_crosswalk_vertical_hump = 0
    forward_sightline_severed_road = 0
    asphalt_rail_pinning_fan = 0
    driveway_apron_oversized = 0
    marking_stencil_self_overlap = 0
    building_vs_building_overlap = 0
    rail_geometry_defect = 0
    longitudinal_lateral_step_jog = 0
    midblock_centerline_median_gap = 0
    detached_paint_or_bike_shard = 0
    _m1_seen = set()

    _m4_asp = street_meshes.get("street_asphalt")
    if _m4_asp is not None and len(_m4_asp["tris"]) > 0:
        _m4_pts = _m4_asp["pos"][_m4_asp["tris"]]
        _m4_c = _m4_pts.mean(axis=1)
        _m4_in = np.flatnonzero((_m4_c[:, 0] ** 2 + _m4_c[:, 1] ** 2) <= 95.0 * 95.0)
        if len(_m4_in) > 0:
            _p4 = _m4_pts[_m4_in]
            _e01 = np.hypot(_p4[:, 1, 0] - _p4[:, 0, 0], _p4[:, 1, 1] - _p4[:, 0, 1])
            _e12 = np.hypot(_p4[:, 2, 0] - _p4[:, 1, 0], _p4[:, 2, 1] - _p4[:, 1, 1])
            _e20 = np.hypot(_p4[:, 0, 0] - _p4[:, 2, 0], _p4[:, 0, 1] - _p4[:, 2, 1])
            _emax4 = np.maximum(np.maximum(_e01, _e12), _e20)
            _bad4 = np.flatnonzero(_emax4 > 12.0)
            _m4_seen = set()
            for bi4 in _bad4:
                cx4, cy4 = float(_m4_c[_m4_in[bi4], 0]), float(_m4_c[_m4_in[bi4], 1])
                k4 = (int(round(cx4 / 6.0)), int(round(cy4 / 6.0)))
                if k4 not in _m4_seen:
                    _m4_seen.add(k4)
                    asphalt_rail_pinning_fan += 1
                    if len(overlap_pts) < 40:
                        overlap_pts.append((cx4, cy4, f"m4_asphalt_fan:e={_emax4[bi4]:.1f}m"))
            # Also check quantized 5 mm vertex fan degree >= 14 among stretched (> 6.0 m) tris
            # (clean <= 4 m cul-de-sac/turnaround caps legitimately have radial degree 15..17; rail-pinning fans have > 6 m stretched chords!)
            _vdeg = Counter()
            for _tri4 in _p4[_emax4 > 6.0]:
                for _v4 in _tri4:
                    _vdeg[(int(round(float(_v4[0]) * 200.0)), int(round(float(_v4[1]) * 200.0)))] += 1
            for (qx4, qy4), deg4 in _vdeg.items():
                if deg4 >= 14:
                    vx4, vy4 = qx4 / 200.0, qy4 / 200.0
                    k4 = (int(round(vx4 / 6.0)), int(round(vy4 / 6.0)))
                    if k4 not in _m4_seen:
                        _m4_seen.add(k4)
                        asphalt_rail_pinning_fan += 1
                        if len(overlap_pts) < 40:
                            overlap_pts.append((vx4, vy4, f"m4_asphalt_fan:deg={deg4}"))

    # M5: Oversized driveway_apron runway (> 12.0 m edge inside r <= 95 m)
    _m5_da = street_meshes.get("street_driveway_apron")
    if _m5_da is not None and len(_m5_da["tris"]) > 0:
        _m5_pts = _m5_da["pos"][_m5_da["tris"]]
        _m5_c = _m5_pts.mean(axis=1)
        _m5_in = np.flatnonzero((_m5_c[:, 0] ** 2 + _m5_c[:, 1] ** 2) <= 95.0 * 95.0)
        if len(_m5_in) > 0:
            _p5 = _m5_pts[_m5_in]
            _e01 = np.hypot(_p5[:, 1, 0] - _p5[:, 0, 0], _p5[:, 1, 1] - _p5[:, 0, 1])
            _e12 = np.hypot(_p5[:, 2, 0] - _p5[:, 1, 0], _p5[:, 2, 1] - _p5[:, 1, 1])
            _e20 = np.hypot(_p5[:, 0, 0] - _p5[:, 2, 0], _p5[:, 0, 1] - _p5[:, 2, 1])
            _emax5 = np.maximum(np.maximum(_e01, _e12), _e20)
            _m5_seen = set()
            for bi5 in np.flatnonzero(_emax5 > 12.0):
                cx5, cy5 = float(_m5_c[_m5_in[bi5], 0]), float(_m5_c[_m5_in[bi5], 1])
                k5 = (int(round(cx5 / 6.0)), int(round(cy5 / 6.0)))
                if k5 not in _m5_seen:
                    _m5_seen.add(k5)
                    driveway_apron_oversized += 1
                    if len(overlap_pts) < 40:
                        overlap_pts.append((cx5, cy5, f"m5_apron_long:e={_emax5[bi5]:.1f}m"))

    # M6: Colliding white pavement stencils (e.g. doubled KEEP CLEAR / arrow collisions inside r <= 95 m)
    _m6_wm = street_meshes.get("street_marking_white")
    if _m6_wm is not None and len(_m6_wm["tris"]) > 0:
        _wpts = _m6_wm["pos"][_m6_wm["tris"]]
        _wc = _wpts.mean(axis=1)
        _wsel = np.flatnonzero((_wc[:, 0] ** 2 + _wc[:, 1] ** 2) <= 95.0 * 95.0)
        _wcells = defaultdict(list)
        for idx_w in _wsel:
            mn_w = _wpts[idx_w, :, :2].min(axis=0)
            mx_w = _wpts[idx_w, :, :2].max(axis=0)
            for gy_w in range(int(math.floor(float(mn_w[1]) * 0.5)), int(math.floor(float(mx_w[1]) * 0.5)) + 1):
                for gx_w in range(int(math.floor(float(mn_w[0]) * 0.5)), int(math.floor(float(mx_w[0]) * 0.5)) + 1):
                    _wcells[(gx_w, gy_w)].append(int(idx_w))
        _wchk = set()
        _wbkt = defaultdict(lambda: [0, 0.0])
        for wlst in _wcells.values():
            if len(wlst) < 2:
                continue
            for ii_w in range(len(wlst)):
                a_w = wlst[ii_w]
                amn_w = _wpts[a_w, :, :2].min(axis=0)
                amx_w = _wpts[a_w, :, :2].max(axis=0)
                za_w = float(_wc[a_w, 2])
                for jj_w in range(ii_w + 1, len(wlst)):
                    b_w = wlst[jj_w]
                    pk_w = (a_w, b_w) if a_w < b_w else (b_w, a_w)
                    if pk_w in _wchk:
                        continue
                    _wchk.add(pk_w)
                    if abs(za_w - float(_wc[b_w, 2])) > 0.25:
                        continue
                    bmn_w = _wpts[b_w, :, :2].min(axis=0)
                    bmx_w = _wpts[b_w, :, :2].max(axis=0)
                    if amx_w[0] <= bmn_w[0] + 1e-4 or bmx_w[0] <= amn_w[0] + 1e-4 or amx_w[1] <= bmn_w[1] + 1e-4 or bmx_w[1] <= amn_w[1] + 1e-4:
                        continue
                    ar_w = _tri_tri_overlap_2d(_wpts[a_w], _wpts[b_w])
                    if ar_w > 0.005:
                        bk_w = (int(round(float(_wc[a_w, 0]) / 4.0)) * 4, int(round(float(_wc[a_w, 1]) / 4.0)) * 4)
                        _wbkt[bk_w][0] += 1
                        _wbkt[bk_w][1] += ar_w
        for (bx_w, by_w), (cnt_w, tot_w) in _wbkt.items():
            if cnt_w >= 25 and tot_w >= 0.25:
                marking_stencil_self_overlap += 1
                if len(overlap_pts) < 40:
                    overlap_pts.append((float(bx_w), float(by_w), f"m6_stencil_ov:{cnt_w}/{tot_w:.2f}m2"))

    # Gate N1: Hard zero-tolerance building-vs-building overlap check (> 0.01 m^2 / > 1 cm overlap)
    _bldg_tris_n1 = []
    for bid_n, poly_n, x0_n, x1_n, y0_n, y1_n, bz0_n, bz1_n in bldg_polys:
        tris_n = _ear_clip_2d(poly_n)
        if tris_n:
            tbboxes = [
                (min(t[0][0], t[1][0], t[2][0]), max(t[0][0], t[1][0], t[2][0]),
                 min(t[0][1], t[1][1], t[2][1]), max(t[0][1], t[1][1], t[2][1]))
                for t in tris_n
            ]
            _bldg_tris_n1.append((bid_n, x0_n, x1_n, y0_n, y1_n, bz0_n, bz1_n, tris_n, tbboxes))
    for i_n in range(len(_bldg_tris_n1)):
        id1_n, x0a, x1a, y0a, y1a, z0a, z1a, ta_n, bba_n = _bldg_tris_n1[i_n]
        for j_n in range(i_n + 1, len(_bldg_tris_n1)):
            id2_n, x0b, x1b, y0b, y1b, z0b, z1b, tb_n, bbb_n = _bldg_tris_n1[j_n]
            if x1a <= x0b + 1e-4 or x1b <= x0a + 1e-4 or y1a <= y0b + 1e-4 or y1b <= y0a + 1e-4:
                continue
            if z1a <= z0b - 0.5 or z1b <= z0a - 0.5:
                continue
            ov_n1 = 0.0
            for t1_n, (tx0, tx1, ty0, ty1) in zip(ta_n, bba_n):
                for t2_n, (ux0, ux1, uy0, uy1) in zip(tb_n, bbb_n):
                    if tx1 <= ux0 or ux1 <= tx0 or ty1 <= uy0 or uy1 <= ty0:
                        continue
                    ov_n1 += _tri_tri_overlap_2d(t1_n, t2_n)
                    if ov_n1 > 0.01:
                        break
                if ov_n1 > 0.01:
                    break
            if ov_n1 > 0.01:
                building_vs_building_overlap += 1
                if len(overlap_pts) < 40:
                    ox_n = 0.5 * (max(x0a, x0b) + min(x1a, x1b))
                    oy_n = 0.5 * (max(y0a, y0b) + min(y1a, y1b))
                    overlap_pts.append((ox_n, oy_n, f"n1_bldg_ov:{id1_n}/{id2_n}"))

    # Gate N2: Hard recessed surface train/tram rail geometry check (SurfaceTag::Rail -> street_rail)
    # Evaluates dz = vz - road_z(vx, vy) per vertex so steep 30% SF hills never false-flag!
    _rail_seen_n2 = set()
    _rail_grid = CpuTriGrid(cell_m=2.0)
    for m_r in street_meshes.values():
        if m_r["tag"] != "rail" or len(m_r["tris"]) == 0:
            continue
        _rail_grid.add_mesh(m_r["pos"], m_r["tris"], "rail")
        rpts = m_r["pos"][m_r["tris"]]
        rc = rpts.mean(axis=1)
        in_rn2 = np.flatnonzero((rc[:, 0] ** 2 + rc[:, 1] ** 2) <= 95.0 * 95.0)
        for ti_r in in_rn2:
            tri_r = rpts[ti_r]
            cx_r, cy_r, cz_r = float(rc[ti_r, 0]), float(rc[ti_r, 1]), float(rc[ti_r, 2])
            z_top_r = float(tri_r[:, 2].max())
            z_bot_r = float(tri_r[:, 2].min())
            bad_r_kind = None
            # (a) Slope-invariant per-vertex comparison against directly underlying ROAD_TAGS
            v_dzs = []
            curb_pierce = False
            for vi_r in range(3):
                vx_r, vy_r, vz_r = float(tri_r[vi_r, 0]), float(tri_r[vi_r, 1]), float(tri_r[vi_r, 2])
                vh_r = street_grid.hits_at(vx_r, vy_r, vz_r + 0.65)
                rzs_v = [zh for zh, tg in vh_r if tg in ROAD_TAGS and abs(zh - vz_r) <= 0.60]
                if rzs_v:
                    v_dzs.append(vz_r - max(rzs_v))
                elif any(tg in ("curb_top", "curb_top_red", "sidewalk") and abs(zh - vz_r) <= 0.30 for zh, tg in vh_r):
                    curb_pierce = True
            if v_dzs:
                max_dz_v = max(v_dzs)
                if max_dz_v > 0.020:
                    bad_r_kind = f"n2_rail_float:{max_dz_v:+.3f}m"
                elif max_dz_v < -0.002:
                    bad_r_kind = f"n2_rail_buried:{max_dz_v:+.3f}m"
            elif curb_pierce:
                bad_r_kind = "n2_rail_pierces_curb"
            else:
                # Dedicated recessed rail slot or median trackbed: compare centroid against adjacent road/median
                adj_zs = []
                for rad_r in (0.35, 0.75):
                    for ox_r, oy_r in ((rad_r, 0.0), (-rad_r, 0.0), (0.0, rad_r), (0.0, -rad_r)):
                        ah = street_grid.hits_at(cx_r + ox_r, cy_r + oy_r, cz_r + 0.65)
                        for zh, tg in ah:
                            if tg in (ROAD_TAGS | {"median", "plaza", "grass", "verge"}) and abs(zh - cz_r) <= 0.60:
                                adj_zs.append(zh)
                    if adj_zs:
                        break
                if adj_zs:
                    adj_med = float(np.median(adj_zs))
                    if (cz_r - adj_med) > 0.025:
                        bad_r_kind = f"n2_rail_float_adj:{cz_r - adj_med:+.3f}m"
                    elif (cz_r - adj_med) < -0.12:
                        bad_r_kind = f"n2_rail_sunk_adj:{cz_r - adj_med:+.3f}m"
            # (b) Check building footprint piercing
            if bad_r_kind is None:
                for _bid_r, poly_r, x0_r, x1_r, y0_r, y1_r, bz0_r, bz1_r in bldg_polys:
                    if cx_r < x0_r or cx_r > x1_r or cy_r < y0_r or cy_r > y1_r:
                        continue
                    if z_top_r < bz0_r - 1.0 or z_bot_r > bz1_r:
                        continue
                    if point_in_poly_2d(cx_r, cy_r, poly_r):
                        bad_r_kind = "n2_rail_in_bldg"
                        break
            if bad_r_kind is not None:
                rkey_n2 = (bad_r_kind.split(":")[0], int(round(cx_r / 2.0)), int(round(cy_r / 2.0)))
                if rkey_n2 not in _rail_seen_n2:
                    _rail_seen_n2.add(rkey_n2)
                    rail_geometry_defect += 1
                    if len(overlap_pts) < 40:
                        overlap_pts.append((cx_r, cy_r, bad_r_kind))
    _rail_grid.finalize()

    # Gate O (P0 Owner Mandate #225 — zero lateral stair-step jogs, zero blank mid-block centerline/median
    #         gaps, zero detached pointy bike-lane/median/marking shards inside r <= 95 m):
    _o_mark_grid = CpuTriGrid(cell_m=2.0)
    for _mk_o in ("street_marking_crosswalk", "street_marking_yellow"):
        _mm_o = street_meshes.get(_mk_o)
        if _mm_o is not None and len(_mm_o["tris"]) > 0:
            _o_mark_grid.add_mesh(_mm_o["pos"], _mm_o["tris"], _mm_o["tag"])
    _o_mark_grid.finalize()

    _o_ramp_m = street_meshes.get("street_curb_ramp")
    _o_ramp_pts = (
        _o_ramp_m["pos"][_o_ramp_m["tris"]][:, :, :2].mean(axis=1)
        if (_o_ramp_m is not None and len(_o_ramp_m["tris"]) > 0)
        else np.zeros((0, 2), dtype=np.float64)
    )
    _o_drv_list = [
        d["curb_point_xy"]
        for d in (audit_doc.get("driveways", []) if audit_doc else [])
        if "curb_point_xy" in d
    ]
    _o_da_m = street_meshes.get("street_driveway_apron")
    if _o_da_m is not None and len(_o_da_m["tris"]) > 0:
        _o_drv_list.extend(_o_da_m["pos"][_o_da_m["tris"]][:, :, :2].mean(axis=1).tolist())
    _o_drv_pts = np.array(_o_drv_list, dtype=np.float64) if _o_drv_list else np.zeros((0, 2), dtype=np.float64)

    _o1_seen = set()

    def _record_o1(ox, oy, tag_lbl, jog_m):
        nonlocal longitudinal_lateral_step_jog
        okey = (tag_lbl, int(round(ox / 2.0)), int(round(oy / 2.0)))
        if okey not in _o1_seen:
            _o1_seen.add(okey)
            longitudinal_lateral_step_jog += 1
            if len(overlap_pts) < 40:
                overlap_pts.append((float(ox), float(oy), f"o1_{tag_lbl}_jog:{jog_m:.2f}m"))

    # O1a-1: Disconnected misaligned collinear longitudinal paint stripes (marking_white, marking_yellow)
    _o_yellow_ribs = []
    for _mn_o1, _lbl_o1 in (("street_marking_white", "marking_white"), ("street_marking_yellow", "marking_yellow")):
        _m_o1 = street_meshes.get(_mn_o1)
        if _m_o1 is None or len(_m_o1["tris"]) == 0:
            continue
        _ribs_o1 = _o_extract_ribbon_caps(_m_o1["pos"], _m_o1["tris"], min_L=1.8, min_W=0.08, max_W=0.35, min_aspect=6.0)
        if _mn_o1 == "street_marking_yellow":
            _o_yellow_ribs = _ribs_o1
        for i_r, caps_i in enumerate(_ribs_o1):
            for ei, ti, _wi, _ai, _bi in caps_i:
                if math.hypot(float(ei[0]), float(ei[1])) > 95.0:
                    continue
                best_m = None
                for j_r, caps_j in enumerate(_ribs_o1):
                    if i_r == j_r:
                        continue
                    for ej, tj, _wj, _aj, _bj in caps_j:
                        if float(np.dot(ti, -tj)) < 0.96:
                            continue
                        fwd = ti - tj
                        fwd /= max(float(np.linalg.norm(fwd)), 1e-9)
                        diff = ej - ei
                        along = float(np.dot(diff, fwd))
                        lat = abs(float(diff[0] * (-fwd[1]) + diff[1] * fwd[0]))
                        if -0.25 <= along <= 1.50 and lat < 0.90:
                            score = lat + 0.05 * abs(along)
                            if best_m is None or score < best_m[0]:
                                best_m = (score, lat, along, ei, ej, j_r)
                if best_m is not None and best_m[1] > 0.04 and i_r < best_m[5]:
                    mxy = 0.5 * (best_m[3] + best_m[4])
                    if not any(tg == "marking_crosswalk" for _, tg in _o_mark_grid.hits_at(float(mxy[0]), float(mxy[1]))):
                        _record_o1(float(mxy[0]), float(mxy[1]), _lbl_o1, best_m[1])

    # O1a-2: Disconnected misaligned collinear wider longitudinal ribbons (bike_lane, gutter, curb_top)
    for _lbl_w, _keys_w, _min_w, _max_w in (
        ("bike_lane", ["street_bike_lane"], 0.50, 4.50),
        ("gutter", ["street_gutter"], 0.20, 1.20),
        ("curb_top", ["street_curb_top", "street_curb_top_red"], 0.08, 0.45),
    ):
        _pw, _tw = _o_merge_meshes(street_meshes, _keys_w)
        if len(_tw) == 0:
            continue
        _wribs = _o_extract_ribbon_caps(_pw, _tw, min_L=2.0, min_W=_min_w, max_W=_max_w, min_aspect=2.0)
        for i_r, caps_i in enumerate(_wribs):
            for ei, ti, _wi, ai, bi in caps_i:
                if math.hypot(float(ei[0]), float(ei[1])) > 95.0:
                    continue
                best_m = None
                for j_r, caps_j in enumerate(_wribs):
                    if i_r == j_r:
                        continue
                    for ej, tj, _wj, aj, bj in caps_j:
                        if float(np.dot(ti, -tj)) < 0.96:
                            continue
                        fwd = ti - tj
                        fwd /= max(float(np.linalg.norm(fwd)), 1e-9)
                        diff = ej - ei
                        along = float(np.dot(diff, fwd))
                        lat_c = abs(float(diff[0] * (-fwd[1]) + diff[1] * fwd[0]))
                        if -0.25 <= along <= 1.50 and lat_c < 1.20:
                            # Also measure edge-to-edge lateral jump across matching sides
                            n_f = np.array([-fwd[1], fwd[0]], dtype=np.float64)
                            si = sorted([float(np.dot(ai, n_f)), float(np.dot(bi, n_f))])
                            sj = sorted([float(np.dot(aj, n_f)), float(np.dot(bj, n_f))])
                            edge_lat = max(abs(si[0] - sj[0]), abs(si[1] - sj[1]))
                            lat_eff = max(lat_c, edge_lat)
                            score = lat_c + 0.05 * abs(along)
                            if best_m is None or score < best_m[0]:
                                best_m = (score, lat_eff, lat_c, ei, ej, j_r)
                if best_m is not None and (best_m[2] > 0.04 or best_m[1] > 0.05) and i_r < best_m[5]:
                    mxy = 0.5 * (best_m[3] + best_m[4])
                    if any(tg == "marking_crosswalk" for _, tg in _o_mark_grid.hits_at(float(mxy[0]), float(mxy[1]))):
                        continue
                    if _lbl_w in ("gutter", "curb_top"):
                        if len(_o_ramp_pts) and float(np.hypot(_o_ramp_pts[:, 0] - mxy[0], _o_ramp_pts[:, 1] - mxy[1]).min()) < 2.2:
                            continue
                        if len(_o_drv_pts) and float(np.hypot(_o_drv_pts[:, 0] - mxy[0], _o_drv_pts[:, 1] - mxy[1]).min()) < 3.5:
                            continue
                    _record_o1(float(mxy[0]), float(mxy[1]), _lbl_w, best_m[1])

    # O1b: Connected ribbon boundary curve-invariant stair-step / lateral jog check
    for _lbl_b, _keys_b in (
        ("bike_lane", ["street_bike_lane"]),
        ("gutter", ["street_gutter"]),
        ("curb_top", ["street_curb_top", "street_curb_top_red"]),
        ("median", ["street_median"]),
        ("marking_white", ["street_marking_white"]),
        ("marking_yellow", ["street_marking_yellow"]),
    ):
        _pb, _tb = _o_merge_meshes(street_meshes, _keys_b)
        if len(_tb) == 0:
            continue
        for _pts_b, _cl_b in _o_extract_boundary_chains(_pb, _tb, quant=500):
            for _jog_b, _ds_b, _mid_b in _o_check_chain_jogs(_pts_b, _cl_b, _lbl_b, _o_ramp_pts, _o_drv_pts):
                _record_o1(float(_mid_b[0]), float(_mid_b[1]), _lbl_b, _jog_b)
    _pcf, _tcf = _o_merge_meshes(street_meshes, ["street_curb_face", "street_curb_face_red"])
    if len(_tcf) > 0:
        for _pts_cf, _cl_cf in _o_extract_curb_face_chains(_pcf, _tcf, quant=500):
            for _jog_cf, _ds_cf, _mid_cf in _o_check_chain_jogs(_pts_cf, _cl_cf, "curb_face", _o_ramp_pts, _o_drv_pts):
                _record_o1(float(_mid_cf[0]), float(_mid_cf[1]), "curb_face", _jog_cf)

    # Complement the geometric tests with a direct scan of the signed street contract.
    from contract_gaps import missing_geometry
    declared_yellow, declared_road = missing_geometry(
        export_dir, meta, frames, street_grid, _o_mark_grid, point_in_poly_2d)
    midblock_centerline_median_gap += len(declared_yellow)
    forward_sightline_severed_road += len(declared_road)
    overlap_pts.extend((declared_yellow + declared_road)[:max(0, 40-len(overlap_pts))])

    # O2: Mid-block centerline / median continuity gate (zero unexplained blank asphalt gaps!)
    _o2_segs = []
    for _rc_y in _o_yellow_ribs:
        _o2_segs.append([(_rc_y[0][0], _rc_y[0][1]), (_rc_y[1][0], _rc_y[1][1])])
    _o_med_m = street_meshes.get("street_median")
    if _o_med_m is not None and len(_o_med_m["tris"]) > 0:
        for _rc_m in _o_extract_ribbon_caps(_o_med_m["pos"], _o_med_m["tris"], min_L=2.5, min_W=0.30, max_W=6.0, min_aspect=1.5):
            _o2_segs.append([(_rc_m[0][0], _rc_m[0][1]), (_rc_m[1][0], _rc_m[1][1])])
    _j3_centers_o2 = [
        np.array(j["center_xy"], dtype=np.float64)
        for j in (junctions_doc.get("junctions", []) if junctions_doc else [])
        if j.get("leg_count", 0) >= 3 and "center_xy" in j
    ]
    _CURB_WALL_O2 = {"curb_top", "curb_top_red", "sidewalk", "verge", "curb_ramp"}

    def _curb_dist_o2(px, py, nx, ny, sgn):
        for dist_c in np.arange(1.0, 22.0, 0.5):
            hw = street_grid.hits_at(px + sgn * float(dist_c) * nx, py + sgn * float(dist_c) * ny)
            if any(tg in _CURB_WALL_O2 for _, tg in hw):
                return float(dist_c)
        return 999.0

    _seen_o2 = []
    for i_o2, ends_i in enumerate(_o2_segs):
        for ei, ti in ends_i:
            if math.hypot(float(ei[0]), float(ei[1])) > 95.0:
                continue
            nearest_o2 = None
            for j_o2, ends_j in enumerate(_o2_segs):
                if i_o2 == j_o2:
                    continue
                for ej, tj in ends_j:
                    if float(np.dot(ti, -tj)) < 0.94:
                        continue
                    fwd = ti - tj
                    fwd /= max(float(np.linalg.norm(fwd)), 1e-9)
                    diff = ej - ei
                    along = float(np.dot(diff, fwd))
                    lat = abs(float(diff[0] * (-fwd[1]) + diff[1] * fwd[0]))
                    if -0.25 <= along <= 25.0 and lat <= 1.8:
                        if nearest_o2 is None or along < nearest_o2[0]:
                            nearest_o2 = (along, lat, ej, tj, fwd, diff)
            if nearest_o2 is None:
                continue
            along, lat, ej, tj, fwd, diff = nearest_o2
            if along < 2.2 or math.hypot(float(ej[0]), float(ej[1])) > 95.0:
                continue
            mid_o2 = 0.5 * (ei + ej)
            if any(float(np.linalg.norm(mid_o2 - sm)) < 3.0 for sm in _seen_o2):
                continue
            # Exclude genuine >=3-leg intersections!
            near_j3 = False
            d2_o2 = max(float(np.dot(diff, diff)), 1e-9)
            for jc in _j3_centers_o2:
                u_s = max(0.0, min(1.0, float(np.dot(jc - ei, diff) / d2_o2)))
                if float(np.linalg.norm(jc - (ei + u_s * diff))) < 12.0:
                    near_j3 = True
                    break
            if near_j3:
                continue
            n_s = max(5, int(along / 0.5))
            nx_o2, ny_o2 = float(-fwd[1]), float(fwd[0])
            has_cw_o2 = False
            blank_cnt = 0
            road_cnt = 0
            for k_s in range(1, n_s):
                t_s = k_s / n_s
                px_s, py_s = float(ei[0] + t_s * diff[0]), float(ei[1] + t_s * diff[1])
                mh_s = _o_mark_grid.hits_at(px_s, py_s)
                if any(tg == "marking_crosswalk" for _, tg in mh_s):
                    has_cw_o2 = True
                    break
                sh_s = street_grid.hits_at(px_s, py_s)
                stags_s = {tg for _, tg in sh_s}
                if "asphalt" in stags_s or "junction_pad" in stags_s:
                    road_cnt += 1
                covered = ("median" in stags_s) or any(tg == "marking_yellow" for _, tg in mh_s)
                if not covered:
                    for loff in (-1.5, -1.0, -0.5, 0.5, 1.0, 1.5):
                        lx_s, ly_s = px_s + loff * nx_o2, py_s + loff * ny_o2
                        if any(tg == "median" for _, tg in street_grid.hits_at(lx_s, ly_s)) or any(
                            tg == "marking_yellow" for _, tg in _o_mark_grid.hits_at(lx_s, ly_s)
                        ):
                            covered = True
                            break
                if not covered:
                    blank_cnt += 1
            if has_cw_o2 or road_cnt < max(2, int(0.6 * (n_s - 1))):
                continue
            blank_len = along * (blank_cnt / max(n_s - 1, 1))
            if blank_len < 2.5:
                continue
            # Curb-width continuity proof: curbs stay continuous on BOTH sides across the gap (true mid-block!)
            ref_pos = max(_curb_dist_o2(float(ei[0]), float(ei[1]), nx_o2, ny_o2, +1.0),
                          _curb_dist_o2(float(ej[0]), float(ej[1]), nx_o2, ny_o2, +1.0))
            ref_neg = max(_curb_dist_o2(float(ei[0]), float(ei[1]), nx_o2, ny_o2, -1.0),
                          _curb_dist_o2(float(ej[0]), float(ej[1]), nx_o2, ny_o2, -1.0))
            midblock_o2 = (ref_pos < 20.0 and ref_neg < 20.0)
            if midblock_o2:
                for t_c in (0.25, 0.50, 0.75):
                    px_c, py_c = float(ei[0] + t_c * diff[0]), float(ei[1] + t_c * diff[1])
                    if (
                        _curb_dist_o2(px_c, py_c, nx_o2, ny_o2, +1.0) > ref_pos + 2.5
                        or _curb_dist_o2(px_c, py_c, nx_o2, ny_o2, -1.0) > ref_neg + 2.5
                    ):
                        midblock_o2 = False
                        break
            if midblock_o2:
                _seen_o2.append(mid_o2)
                midblock_centerline_median_gap += 1
                if len(overlap_pts) < 40:
                    overlap_pts.append((float(mid_o2[0]), float(mid_o2[1]), f"o2_midblock_gap:{blank_len:.1f}m"))

    # O3: Zero detached pointy paint / bike-lane / median shards inside r <= 95 m
    _o3_seen = set()
    for _mn_o3, _lbl_o3, _is_area_layer in (
        ("street_bike_lane", "bike_lane", True),
        ("street_median", "median", True),
        ("street_marking_white", "marking_white", False),
        ("street_marking_yellow", "marking_yellow", False),
    ):
        _m_o3 = street_meshes.get(_mn_o3)
        if _m_o3 is None or len(_m_o3["tris"]) == 0:
            continue
        _p3, _t3 = _m_o3["pos"], _m_o3["tris"]
        for _c3 in _o_connected_comps(_p3, _t3, quant=200):
            _pts3 = _p3[_t3[_c3]]
            _ctr3 = _pts3[:, :, :2].reshape(-1, 2).mean(axis=0)
            if math.hypot(float(_ctr3[0]), float(_ctr3[1])) > 95.0:
                continue
            _e1 = _pts3[:, 1, :2] - _pts3[:, 0, :2]
            _e2 = _pts3[:, 2, :2] - _pts3[:, 0, :2]
            _area3 = float(0.5 * np.abs(_e1[:, 0] * _e2[:, 1] - _e1[:, 1] * _e2[:, 0]).sum())
            _bad3 = False
            if _is_area_layer:
                if _area3 < 1.0:
                    _bad3 = True
                elif _area3 < 4.0 and _o_comp_min_corner_deg(_p3, _t3, _c3, quant=200) < 26.0:
                    _bad3 = True
            else:
                if _area3 < 1.5 and _o_comp_min_corner_deg(_p3, _t3, _c3, quant=200) < 25.0:
                    _bad3 = True
            if _bad3:
                _k3 = (_lbl_o3, int(round(float(_ctr3[0]) / 2.0)), int(round(float(_ctr3[1]) / 2.0)))
                if _k3 not in _o3_seen:
                    _o3_seen.add(_k3)
                    detached_paint_or_bike_shard += 1
                    if len(overlap_pts) < 40:
                        overlap_pts.append((float(_ctr3[0]), float(_ctr3[1]), f"o3_{_lbl_o3}_shard:{_area3:.2f}m2"))

    def _record_m1(mx_m, my_m, label):
        nonlocal road_or_crosswalk_vertical_hump
        mkey = (label.split(":")[0], int(round(mx_m / 4.0)), int(round(my_m / 4.0)))
        if mkey not in _m1_seen:
            _m1_seen.add(mkey)
            road_or_crosswalk_vertical_hump += 1
            if len(overlap_pts) < 40:
                overlap_pts.append((mx_m, my_m, label))

    # M1a: Centerline corridors (collinear straight segments inside r <= 95 m)
    if audit_doc is not None:
        for cl in audit_doc.get("centerlines", []):
            pts_cl = cl.get("points_xy", [])
            if len(pts_cl) < 2:
                continue
            s_l, x_l, y_l = [0.0], [float(pts_cl[0][0])], [float(pts_cl[0][1])]
            for i_cl in range(len(pts_cl) - 1):
                seg_l = math.hypot(pts_cl[i_cl + 1][0] - pts_cl[i_cl][0], pts_cl[i_cl + 1][1] - pts_cl[i_cl][1])
                if seg_l > 1e-6:
                    s_l.append(s_l[-1] + seg_l)
                    x_l.append(float(pts_cl[i_cl + 1][0]))
                    y_l.append(float(pts_cl[i_cl + 1][1]))
            if s_l[-1] < 12.0:
                continue
            su = np.arange(0.0, s_l[-1] + 1e-6, 1.0)
            xu = np.interp(su, s_l, x_l)
            yu = np.interp(su, s_l, y_l)
            zu = []
            for x_u, y_u in zip(xu, yu):
                if x_u * x_u + y_u * y_u > 95.0 * 95.0:
                    zu.append(None)
                    continue
                hs = street_grid.hits_at(float(x_u), float(y_u))
                rz = [zh for zh, tg in hs if tg in ROAD_TAGS]
                zu.append(max(rz) if rz else None)
            rev_run = 0
            for k in range(6, len(su) - 6):
                if any(zu[j] is None for j in range(k - 6, k + 7)):
                    rev_run = 0
                    continue
                if any(abs(zu[j + 1] - zu[j]) > 1.5 for j in range(k - 6, k + 6)):
                    rev_run = 0
                    continue
                v1x, v1y = float(xu[k] - xu[k - 6]), float(yu[k] - yu[k - 6])
                v2x, v2y = float(xu[k + 6] - xu[k]), float(yu[k + 6] - yu[k])
                l1, l2 = math.hypot(v1x, v1y), math.hypot(v2x, v2y)
                if l1 < 5.0 or l2 < 5.0 or (v1x * v2x + v1y * v2y) / (l1 * l2) < 0.90:
                    rev_run = 0
                    continue
                dev6 = abs(zu[k] - 0.5 * (zu[k - 6] + zu[k + 6]))
                g1 = (zu[k] - zu[k - 6]) / 6.0
                g2 = (zu[k + 6] - zu[k]) / 6.0
                flip6 = abs(g2 - g1)
                dev3 = abs(zu[k] - 0.5 * (zu[k - 3] + zu[k + 3]))
                is_rev = (g1 * g2 < 0.0) and (min(abs(g1), abs(g2)) >= 0.025)
                if is_rev and (dev6 > 0.30 or flip6 > 0.10):
                    rev_run += 1
                    if rev_run >= 2 or dev6 > 0.35:
                        _record_m1(float(xu[k]), float(yu[k]), f"m1_cl_hump:{dev6:.2f}m")
                else:
                    rev_run = 0
                if dev3 > 0.32:
                    _record_m1(float(xu[k]), float(yu[k]), f"m1_cl_kink:{dev3:.2f}m")

    # M1b: All ground road & junction_pad interiors on 2 m grid (catches one-way / alley / wide junctions)
    _road_z_m1 = {}
    for gy_m in range(-96, 97, 2):
        for gx_m in range(-96, 97, 2):
            if gx_m * gx_m + gy_m * gy_m > 96 * 96:
                continue
            hs = street_grid.hits_at(float(gx_m), float(gy_m))
            rz = [zh for zh, tg in hs if tg in ROAD_TAGS]
            if rz:
                _road_z_m1[(gx_m, gy_m)] = max(rz)
    for (gx_m, gy_m), _z0_m in _road_z_m1.items():
        if gx_m * gx_m + gy_m * gy_m > 95 * 95:
            continue
        for sx_m, sy_m, n_st_m, span_m in (
            (2, 0, 3, 6.0),
            (0, 2, 3, 6.0),
            (2, 2, 2, 2.0 * math.hypot(2.0, 2.0)),
            (2, -2, 2, 2.0 * math.hypot(2.0, 2.0)),
        ):
            pts_k = [(gx_m + kk * sx_m, gy_m + kk * sy_m) for kk in range(-n_st_m, n_st_m + 1)]
            if not all(pp in _road_z_m1 for pp in pts_k):
                continue
            zs_k = [_road_z_m1[pp] for pp in pts_k]
            if any(abs(zs_k[ii + 1] - zs_k[ii]) > 1.5 for ii in range(len(zs_k) - 1)):
                continue
            dev_m = abs(zs_k[n_st_m] - 0.5 * (zs_k[0] + zs_k[-1]))
            g1_m = (zs_k[n_st_m] - zs_k[0]) / span_m
            g2_m = (zs_k[-1] - zs_k[n_st_m]) / span_m
            flip_m = abs(g2_m - g1_m)
            is_rev_m = (g1_m * g2_m < 0.0) and (min(abs(g1_m), abs(g2_m)) >= 0.03)
            if is_rev_m and (dev_m > 0.30 or flip_m > 0.10):
                px_o, py_o = -sy_m, sx_m
                ends_int = (
                    (pts_k[0][0] + px_o, pts_k[0][1] + py_o) in _road_z_m1
                    and (pts_k[0][0] - px_o, pts_k[0][1] - py_o) in _road_z_m1
                    and (pts_k[-1][0] + px_o, pts_k[-1][1] + py_o) in _road_z_m1
                    and (pts_k[-1][0] - px_o, pts_k[-1][1] - py_o) in _road_z_m1
                )
                if ends_int:
                    _record_m1(float(gx_m), float(gy_m), f"m1_road_hump:{dev_m:.2f}m")

    # M1c: Crosswalk bars (r <= 95 m) — catches warped / mounded / plunging zebra crosswalks
    if _cw_m is not None and len(_cw_m["tris"]) > 0 and len(_cw_all_cents) > 0:
        _cw_pts_m1 = _cw_m["pos"][_cw_m["tris"]]
        for comp in _cluster_tris_2d(_cw_all_cents[:, :2], 2.4):
            if len(comp) < 4:
                continue
            c_pts = _cw_pts_m1[comp].reshape(-1, 3)
            mxy = c_pts[:, :2].mean(axis=0)
            if float(mxy[0] ** 2 + mxy[1] ** 2) > 95.0 * 95.0:
                continue
            dxy = c_pts[:, :2] - mxy
            _, eigvecs_m = np.linalg.eigh((dxy.T @ dxy) / max(len(dxy), 1))
            u_m = eigvecs_m[:, 1]
            up_m = dxy @ u_m
            umin_m, umax_m = float(up_m.min()), float(up_m.max())
            if (umax_m - umin_m) < 3.0:
                continue
            us_m = np.arange(umin_m, umax_m + 0.01, 1.0)
            zs_m = []
            for uv_m in us_m:
                sel_m = np.abs(up_m - uv_m) <= 0.8
                zs_m.append(float(np.median(c_pts[sel_m, 2])) if np.any(sel_m) else None)
            max_d6, max_f6, max_d3, max_gr2 = 0.0, 0.0, 0.0, 0.0
            for kk in range(len(us_m)):
                if kk >= 6 and kk + 6 < len(us_m) and zs_m[kk] is not None and zs_m[kk - 6] is not None and zs_m[kk + 6] is not None:
                    d6 = abs(zs_m[kk] - 0.5 * (zs_m[kk - 6] + zs_m[kk + 6]))
                    f6 = abs(((zs_m[kk + 6] - zs_m[kk]) / 6.0) - ((zs_m[kk] - zs_m[kk - 6]) / 6.0))
                    if d6 > max_d6:
                        max_d6 = d6
                    if f6 > max_f6:
                        max_f6 = f6
                if kk >= 3 and kk + 3 < len(us_m) and zs_m[kk] is not None and zs_m[kk - 3] is not None and zs_m[kk + 3] is not None:
                    d3 = abs(zs_m[kk] - 0.5 * (zs_m[kk - 3] + zs_m[kk + 3]))
                    if d3 > max_d3:
                        max_d3 = d3
                if kk >= 2 and zs_m[kk] is not None and zs_m[kk - 2] is not None:
                    gr2 = abs(zs_m[kk] - zs_m[kk - 2]) / 2.0
                    if gr2 > max_gr2:
                        max_gr2 = gr2
            # Gate M1c strictly on vertical curvature/buckle (d6/f6/d3), NOT linear steep SF hill grade (#132/#135)!
            if max_d6 > 0.30 or max_f6 > 0.10 or max_d3 > 0.18:
                _record_m1(float(mxy[0]), float(mxy[1]), f"m1_cw_warp:{max(max_d6, max_d3):.2f}m")

    # M2: Extended forward-sightline severed-roadway gate (0..50 m ahead of walk end inside r <= 105 m)
    if len(frames) >= 60:
        back_idx = max(0, len(frames) - (180 if len(frames) >= 180 else 60))
        p_back_m2 = frames[back_idx]["foot_xyz"]
        p_end_m2 = frames[-1]["foot_xyz"]
        tdx2 = float(p_end_m2[0] - p_back_m2[0])
        tdy2 = float(p_end_m2[1] - p_back_m2[1])
        tlen2 = math.hypot(tdx2, tdy2)
        if tlen2 > 0.5:
            ux2, uy2 = tdx2 / tlen2, tdy2 / tlen2
            lx2, ly2 = -uy2, ux2
            ez2 = float(p_end_m2[2])
            road_lats2 = []
            for lat_m in range(-10, 11):
                hs_l = street_grid.hits_at(float(p_end_m2[0]) + lat_m * lx2, float(p_end_m2[1]) + lat_m * ly2, ez2 + 4.0)
                if hs_l and hs_l[0][1] in ROAD_TAGS:
                    road_lats2.append(float(lat_m))
            adj_lat2 = 0.0
            if road_lats2:
                nearest_rl = min(road_lats2, key=lambda lv: abs(lv))
                adj_lat2 = nearest_rl + (2.0 if nearest_rl >= 0.0 else -2.0)
            cx2, cy2 = float(p_end_m2[0]), float(p_end_m2[1])
            void_run2 = 0.0
            crossed_perp_road = False
            for step2 in range(1, 66):
                nx2 = cx2 + ux2
                ny2 = cy2 + uy2
                if (nx2 * nx2 + ny2 * ny2) > 105.0 * 105.0:
                    break
                if pt_near_bldg(nx2, ny2, pad=1.5):
                    break
                h_w2 = street_grid.hits_at(nx2, ny2, ez2 + 12.0)
                if not h_w2:
                    for o2 in (-1.5, 1.5, -0.75, 0.75):
                        ht2 = street_grid.hits_at(nx2 + o2 * lx2, ny2 + o2 * ly2, ez2 + 12.0)
                        if ht2:
                            h_w2 = ht2
                            nx2 += 0.35 * o2 * lx2
                            ny2 += 0.35 * o2 * ly2
                            break
                h_r2 = None
                if road_lats2:
                    for o2 in (0.0, -1.5, 1.5):
                        ht2 = street_grid.hits_at(nx2 + (adj_lat2 + o2) * lx2, ny2 + (adj_lat2 + o2) * ly2, ez2 + 12.0)
                        if ht2 and ht2[0][1] in ROAD_TAGS:
                            h_r2 = ht2
                            break
                cx2, cy2 = nx2, ny2
                if h_w2 and h_w2[0][1] in ROAD_TAGS:
                    # Confirm genuine perpendicular cross-street extending >= 10 m laterally on at least one side
                    for sgn_p in (-1.0, 1.0):
                        if all(
                            (lambda hh: bool(hh) and hh[0][1] in ROAD_TAGS)(
                                street_grid.hits_at(cx2 + sgn_p * d_p * lx2, cy2 + sgn_p * d_p * ly2, ez2 + 12.0)
                            )
                            for d_p in (3.0, 6.0, 9.0, 12.0)
                        ):
                            crossed_perp_road = True
                            break
                elif crossed_perp_road and h_w2 and h_w2[0][1] in ("sidewalk", "curb_top", "curb_top_red", "plaza") and not h_r2:
                    # Legitimate T-junction terminating cleanly against the far block sidewalk
                    break
                if (not h_w2) and (not h_r2):
                    void_run2 += 1.0
                    # Fail on >= 3 m void inside 0..30 m ahead OR >= 5 m open dead-end void inside 0..50 m ahead (r <= 100 m)
                    if (step2 <= 30 and void_run2 >= 3.0) or (step2 <= 50 and void_run2 >= 5.0 and (cx2 * cx2 + cy2 * cy2) <= 100.0 * 100.0):
                        forward_sightline_severed_road += 1
                        if len(overlap_pts) < 40:
                            overlap_pts.append((cx2, cy2, f"m2_severed_fwd:{step2}m"))
                        break
                else:
                    void_run2 = 0.0

    capsule_r = 0.35  # 0.70 m diameter
    capsule_h = 1.80
    pole_min_clr_m = 0.45  # Gate M3 tightened lateral surface clearance from sign/signal/lamp/utility poles
    POLE_KINDS = {"sign", "signal_pole", "signal_mast_arm", "street_lamp", "lamp", "utility_pole", "pole"}
    prev_z = None
    ray_mismatch_frames = 0
    max_ray_mismatch_m = 0.0
    eye_height_err_frames = 0
    gap_frames = 0
    fall_frames = 0
    step_gt_4cm = 0
    step_gt_18cm = 0
    max_step_up = 0.0
    max_step_down = 0.0
    capsule_bldg_hits = 0
    capsule_prop_hits = 0
    pole_clearance_lt_45cm = 0
    min_pole_clearance_m = 999.0
    anomaly_markers = []

    for fr in frames:
        fidx = fr["frame"]
        ex, ey, ez = fr["eye_xyz"]
        fx, fy, fz = fr["foot_xyz"]
        if abs((ez - fz) - 1.60) > 0.002:
            eye_height_err_frames += 1

        ceil_z = (prev_z + 0.75) if prev_z is not None else 60.0
        hits = street_grid.hits_at(fx, fy, ceil_z)
        if not hits and len(_rail_grid.all_tris) > 0:
            hits = _rail_grid.hits_at(fx, fy, ceil_z)
        if hits:
            zh, tag = hits[0]
            err = abs(zh - fz)
            if err > max_ray_mismatch_m:
                max_ray_mismatch_m = err
            if err > 0.015:
                ray_mismatch_frames += 1
                if len(anomaly_markers) < 60:
                    anomaly_markers.append((fx, fy, "ray_mismatch", fidx, err))
            true_z = zh
        else:
            gap_frames += 1
            sh = skirt_grid.hits_at(fx, fy, ceil_z)
            true_z = sh[0][0] if sh else (prev_z - 1.5 if prev_z is not None else -1.5)
            if prev_z is not None and (prev_z - true_z) > 0.25:
                fall_frames += 1
            if len(anomaly_markers) < 60:
                anomaly_markers.append((fx, fy, "gap_hole", fidx, (prev_z - true_z) if prev_z is not None else 0.0))

        if prev_z is not None:
            dz = true_z - prev_z
            if dz > max_step_up:
                max_step_up = dz
            if dz < max_step_down:
                max_step_down = dz
            if abs(dz) > 0.045:
                step_gt_4cm += 1
                if len(anomaly_markers) < 60:
                    anomaly_markers.append((fx, fy, "curb_step_gt_4cm", fidx, dz))
            if abs(dz) > 0.18:
                step_gt_18cm += 1
                if len(anomaly_markers) < 60:
                    anomaly_markers.append((fx, fy, "ledge_step", fidx, dz))
        prev_z = true_z

        # 0.7 m x 1.8 m capsule clearance (skip doorway threshold first 1.5 s where walker steps out of doorway)
        if fidx >= 45:
            for bid, poly, x0, x1, y0, y1, bz0, bz1 in bldg_polys:
                if fx < x0 - capsule_r or fx > x1 + capsule_r or fy < y0 - capsule_r or fy > y1 + capsule_r:
                    continue
                if true_z + capsule_h < bz0 or true_z > bz1:
                    continue
                if dist_point_to_poly_2d(fx, fy, poly) < capsule_r:
                    capsule_bldg_hits += 1
                    if len(anomaly_markers) < 60:
                        anomaly_markers.append((fx, fy, f"bldg_snag:{bid}", fidx, 0.0))
                    break
            for pid, pkind, px, py, pz, pr_r, pr_h in prop_posts:
                if true_z + capsule_h < pz or true_z > pz + pr_h:
                    continue
                d_prop = math.hypot(fx - px, fy - py)
                if d_prop < (capsule_r + pr_r):
                    capsule_prop_hits += 1
                    if len(anomaly_markers) < 60:
                        anomaly_markers.append((fx, fy, f"prop_snag:{pid}", fidx, 0.0))
                    break
        # Gate M3: tightened lateral surface clearance (< 0.45 m) from sign/signal/lamp/utility poles on medians & sidewalks
        pole_tight_hit = False
        for pid, pkind, px, py, pz, pr_r, pr_h in prop_posts:
            if pkind not in POLE_KINDS:
                continue
            if true_z + capsule_h < pz or true_z > pz + pr_h:
                continue
            pole_clr = math.hypot(fx - px, fy - py) - pr_r
            if pole_clr < min_pole_clearance_m:
                min_pole_clearance_m = pole_clr
            if pole_clr < pole_min_clr_m and not pole_tight_hit:
                pole_tight_hit = True
                pole_clearance_lt_45cm += 1
                if len(anomaly_markers) < 60:
                    anomaly_markers.append((fx, fy, f"pole_tight:{pid}", fidx, pole_clr))

    # 5. Check Rule 6 "unfinished" metadata presence
    audit_str = json.dumps(meta.get("measurement_audit", {}))
    has_unfinished_tags = "unfinished" in audit_str

    # 6. Check 1:1 walk kinematics & crosswalk width
    cw_w = float(meta.get("crosswalk_walked", {}).get("width_m", 0.0))
    total_walk_m = sum(
        math.hypot(frames[i + 1]["foot_xyz"][0] - frames[i]["foot_xyz"][0],
                   frames[i + 1]["foot_xyz"][1] - frames[i]["foot_xyz"][1])
        for i in range(len(frames) - 1)
    )
    mean_speed = total_walk_m / max(cam_doc["duration_s"], 1e-6)

    failures = []
    from surface_folds import find_folds
    folded_pavement = find_folds(street_meshes)
    if folded_pavement:
        failures.append(f"folded_pavement:{len(folded_pavement)}")
        overlap_pts.extend(folded_pavement[:40])
    if tri_total >= 500_000:
        failures.append(f"triangle_budget_exceeded:{tri_total}")
    if bad_verts or bad_normals or bad_uvs:
        failures.append(f"mesh_integrity_bad:v={bad_verts},n={bad_normals},uv={bad_uvs}")
    if zero_uv_surfaces:
        failures.append(f"degenerate_uvs:{zero_uv_surfaces}")
    if len(frames) != 1800 or cam_doc["fps"] != 30:
        failures.append(f"walk_frames_wrong:{len(frames)}@{cam_doc['fps']}")
    if eye_height_err_frames > 0:
        failures.append(f"eye_height_not_1.6m:{eye_height_err_frames}")
    if ray_mismatch_frames > 0:
        failures.append(f"rule5_camera_ray_mismatch:{ray_mismatch_frames} (max {max_ray_mismatch_m:.3f}m)")
    if gap_frames > 0:
        failures.append(f"walk_gap_holes:{gap_frames} (falls={fall_frames})")
    if step_gt_4cm > 0:
        failures.append(f"walk_curb_steps_gt_4cm:{step_gt_4cm} (+{max_step_up:.3f}/-{abs(max_step_down):.3f}m)")
    if step_gt_18cm > 0:
        failures.append(f"walk_ledge_steps_gt_18cm:{step_gt_18cm} (+{max_step_up:.3f}/-{abs(max_step_down):.3f}m)")
    if marking_submerged > 0:
        failures.append(f"marking_submerged:{marking_submerged}")
    if marking_on_raised > 0:
        failures.append(f"marking_on_raised_surface:{marking_on_raised}")
    if prop_in_roadway > 0:
        failures.append(f"prop_in_roadway_or_gutter:{prop_in_roadway}")
    if prop_in_building > 0:
        failures.append(f"prop_inside_building:{prop_in_building}")
    if prop_in_cw_throat > 0:
        failures.append(f"prop_in_crosswalk_throat:{prop_in_cw_throat}")
    if bldg_encroaches_street > 0:
        failures.append(f"building_encroaches_street:{bldg_encroaches_street}")
    if protruding_curb_wedges > 0:
        failures.append(f"protruding_curb_wedges:{protruding_curb_wedges}")
    if curb_seam_holes > 0:
        failures.append(f"curb_seam_holes:{curb_seam_holes}")
    if surface_over_ramp > 0:
        failures.append(f"surface_over_curb_ramp:{surface_over_ramp}")
    if surface_over_sidewalk > 0:
        failures.append(f"surface_over_sidewalk:{surface_over_sidewalk}")
    if surface_over_gutter > 0:
        failures.append(f"surface_over_gutter:{surface_over_gutter}")
    if curb_overhang_or_sliver > 0:
        failures.append(f"curb_overhang_or_sliver:{curb_overhang_or_sliver}")
    if unfilleted_sharp_corners > 0:
        failures.append(f"unfilleted_sharp_junction_corners:{unfilleted_sharp_corners}")
    if orphaned_curb_ramps > 0:
        failures.append(f"orphaned_curb_ramps:{orphaned_curb_ramps}")
    if chopped_curbed_street_mouths > 0:
        failures.append(f"chopped_curbed_street_mouths:{chopped_curbed_street_mouths}")
    if sidewalk_back_crack_m >= 0.80:
        failures.append(f"sidewalk_back_cracks:{sidewalk_back_crack_m:.2f}m")
    if walk_end_severed_sightline > 0:
        failures.append(f"walk_end_severed_sightline:{walk_end_severed_sightline}")
    if stopbar_crosses_parking > 0:
        failures.append(f"stopbar_crosses_parking:{stopbar_crosses_parking}")
    if parking_tick_in_no_park > 0:
        failures.append(f"parking_tick_in_no_park_zone:{parking_tick_in_no_park}")
    if driveway_blocked_by_curb > 0:
        failures.append(f"driveway_blocked_by_raised_curb:{driveway_blocked_by_curb}")
    if road_transverse_voids > 0:
        failures.append(f"road_transverse_voids:{road_transverse_voids}")
    if gutter_above_curb_chords > 0:
        failures.append(f"gutter_above_curb_chords:{gutter_above_curb_chords}")
    if crosswalk_missing_ramp_or_clipped > 0:
        failures.append(f"crosswalk_missing_ramp_or_clipped:{crosswalk_missing_ramp_or_clipped}")
    if orphaned_curb_ramp_no_crosswalk > 0:
        failures.append(f"orphaned_curb_ramp_no_crosswalk:{orphaned_curb_ramp_no_crosswalk}")
    if retaining_wall_intrudes_walk_or_road > 0:
        failures.append(f"retaining_wall_intrudes_walk_or_road:{retaining_wall_intrudes_walk_or_road}")
    if asphalt_spike_across_sidewalk > 0:
        failures.append(f"asphalt_spike_across_sidewalk:{asphalt_spike_across_sidewalk}")
    if terrain_skirt_long_chord_or_cliff > 0:
        failures.append(f"terrain_skirt_long_chord_or_cliff:{terrain_skirt_long_chord_or_cliff}")
    if road_or_crosswalk_vertical_hump > 0:
        failures.append(f"road_or_crosswalk_vertical_hump:{road_or_crosswalk_vertical_hump}")
    if forward_sightline_severed_road > 0:
        failures.append(f"forward_sightline_severed_road:{forward_sightline_severed_road}")
    if asphalt_rail_pinning_fan > 0:
        failures.append(f"asphalt_rail_pinning_fan:{asphalt_rail_pinning_fan}")
    if driveway_apron_oversized > 0:
        failures.append(f"driveway_apron_oversized:{driveway_apron_oversized}")
    if marking_stencil_self_overlap > 0:
        failures.append(f"marking_stencil_self_overlap:{marking_stencil_self_overlap}")
    if building_vs_building_overlap > 0:
        failures.append(f"building_vs_building_overlap:{building_vs_building_overlap}")
    if rail_geometry_defect > 0:
        failures.append(f"rail_geometry_defect:{rail_geometry_defect}")
    if longitudinal_lateral_step_jog > 0:
        failures.append(f"longitudinal_lateral_step_jog:{longitudinal_lateral_step_jog}")
    if midblock_centerline_median_gap > 0:
        failures.append(f"midblock_centerline_median_gap:{midblock_centerline_median_gap}")
    if detached_paint_or_bike_shard > 0:
        failures.append(f"detached_paint_or_bike_shard:{detached_paint_or_bike_shard}")
    if pole_clearance_lt_45cm > 0:
        failures.append(f"pole_clearance_lt_45cm:{pole_clearance_lt_45cm} (min {min_pole_clearance_m:.3f}m)")
    if capsule_bldg_hits > 0:
        failures.append(f"capsule_building_snags:{capsule_bldg_hits}")
    if capsule_prop_hits > 0:
        failures.append(f"capsule_prop_snags:{capsule_prop_hits}")
    if sidewalk_over_road_overlaps > 0:
        failures.append(f"sidewalk_over_road_overlaps:{sidewalk_over_road_overlaps}")
    if skirt_poking_above_street > 0:
        failures.append(f"terrain_skirt_poking_above_street:{skirt_poking_above_street}")
    if not has_unfinished_tags:
        failures.append("rule6_missing_unfinished_metadata")
    if cw_w < 1.80:
        failures.append(f"crosswalk_too_narrow:{cw_w:.2f}m")

    report = {
        "export_dir": str(export_dir),
        "verdict": "PASS" if not failures else "FAIL",
        "failures": failures,
        "triangles": {
            "street": tri_street, "terrain_skirt": tri_skirt,
            "buildings_proxy": tri_bldg, "props_proxy": tri_prop,
            "total": tri_total, "under_500k": tri_total < 500_000,
        },
        "mesh_checks": {
            "bad_verts": bad_verts, "bad_normals": bad_normals, "bad_uvs": bad_uvs,
            "zero_uv_surfaces": zero_uv_surfaces,
            "coplanar_overlaps": coplanar_overlaps,
            "sidewalk_over_road_overlaps": sidewalk_over_road_overlaps,
            "skirt_poking_above_street": skirt_poking_above_street,
            "marking_submerged": marking_submerged,
            "marking_on_raised_surface": marking_on_raised,
            "prop_in_roadway": prop_in_roadway,
            "prop_in_building": prop_in_building,
            "prop_in_cw_throat": prop_in_cw_throat,
            "bldg_encroaches_street": bldg_encroaches_street,
            "protruding_curb_wedges": protruding_curb_wedges,
            "curb_seam_holes": curb_seam_holes,
            "surface_over_ramp": surface_over_ramp,
            "surface_over_sidewalk": surface_over_sidewalk,
            "surface_over_gutter": surface_over_gutter,
            "curb_overhang_or_sliver": curb_overhang_or_sliver,
            "unfilleted_sharp_corners": unfilleted_sharp_corners,
            "orphaned_curb_ramps": orphaned_curb_ramps,
            "chopped_curbed_street_mouths": chopped_curbed_street_mouths,
            "sidewalk_back_crack_m": round(sidewalk_back_crack_m, 2),
            "walk_end_severed_sightline": walk_end_severed_sightline,
            "stopbar_crosses_parking": stopbar_crosses_parking,
            "parking_tick_in_no_park": parking_tick_in_no_park,
            "driveway_blocked_by_curb": driveway_blocked_by_curb,
            "road_transverse_voids": road_transverse_voids,
            "gutter_above_curb_chords": gutter_above_curb_chords,
            "crosswalk_missing_ramp_or_clipped": crosswalk_missing_ramp_or_clipped,
            "orphaned_curb_ramp_no_crosswalk": orphaned_curb_ramp_no_crosswalk,
            "retaining_wall_intrudes_walk_or_road": retaining_wall_intrudes_walk_or_road,
            "asphalt_spike_across_sidewalk": asphalt_spike_across_sidewalk,
            "terrain_skirt_long_chord_or_cliff": terrain_skirt_long_chord_or_cliff,
            "road_or_crosswalk_vertical_hump": road_or_crosswalk_vertical_hump,
            "forward_sightline_severed_road": forward_sightline_severed_road,
            "asphalt_rail_pinning_fan": asphalt_rail_pinning_fan,
            "driveway_apron_oversized": driveway_apron_oversized,
            "marking_stencil_self_overlap": marking_stencil_self_overlap,
            "building_vs_building_overlap": building_vs_building_overlap,
            "rail_geometry_defect": rail_geometry_defect,
            "longitudinal_lateral_step_jog": longitudinal_lateral_step_jog,
            "midblock_centerline_median_gap": midblock_centerline_median_gap,
            "detached_paint_or_bike_shard": detached_paint_or_bike_shard,
        },
        "walk_checks": {
            "frame_count": len(frames),
            "total_walk_m": round(total_walk_m, 2),
            "mean_speed_mps": round(mean_speed, 3),
            "eye_height_err_frames": eye_height_err_frames,
            "ray_mismatch_frames": ray_mismatch_frames,
            "max_ray_mismatch_m": round(max_ray_mismatch_m, 4),
            "gap_frames": gap_frames,
            "fall_frames": fall_frames,
            "step_gt_4cm": step_gt_4cm,
            "step_gt_18cm": step_gt_18cm,
            "max_step_up_m": round(max_step_up, 4),
            "max_step_down_m": round(max_step_down, 4),
            "capsule_bldg_hits": capsule_bldg_hits,
            "capsule_prop_hits": capsule_prop_hits,
            "pole_clearance_lt_45cm": pole_clearance_lt_45cm,
            "min_pole_clearance_m": round(min_pole_clearance_m, 3) if min_pole_clearance_m < 900.0 else None,
            "crosswalk_width_m": round(cw_w, 2),
        },
        "rule6_has_unfinished_tags": has_unfinished_tags,
        "folded_pavement": len(folded_pavement),
        "geometry_findings": [[float(x), float(y), str(label)] for x,y,label in overlap_pts],
        "anomalies_sample": [
            {"x": round(a[0], 2), "y": round(a[1], 2), "kind": a[2], "frame": a[3], "val": round(a[4], 3)}
            for a in anomaly_markers[:20]
        ],
    }

    if write_proof_map:
        (export_dir / "cpu_verify.json").write_text(json.dumps(report, indent=2))
        render_proof_maps(export_dir, street_meshes, bldgs_doc, props_doc, frames, anomaly_markers, overlap_pts, report)
    return report


def render_proof_maps(export_dir: Path, street_meshes, bldgs_doc, props_doc, frames, anomalies, overlaps, report):
    """0%-GPU top-down SVG + PNG proof map showing street surfaces, buildings, walk path & anomalies."""
    W = 900
    R = 72.0  # zoom into central 144m x 144m covering full walk + surrounding blocks
    def to_px(x, y):
        return ((x + R) / (2 * R) * W, (R - y) / (2 * R) * W)

    # SVG (always works with zero deps)
    svg = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{W}" viewBox="0 0 {W} {W}">']
    svg.append(f'<rect width="{W}" height="{W}" fill="#202428"/>')
    draw_order = [
        "asphalt", "junction_pad", "gutter", "bike_lane", "parking_lot", "rail",
        "verge", "grass", "median", "sidewalk", "curb_top", "curb_top_red",
        "curb_ramp", "driveway_apron", "plaza", "marking_white", "marking_yellow", "marking_crosswalk",
    ]
    by_tag = {m["tag"]: m for m in street_meshes.values()}
    for tag in draw_order:
        m = by_tag.get(tag)
        if not m or len(m["tris"]) == 0:
            continue
        r, g, b = TAG_COLORS.get(tag, (140, 140, 140))
        col = f"#{r:02x}{g:02x}{b:02x}"
        pts = m["pos"][m["tris"]]
        # Keep every triangle whose 2D bounding box overlaps the proof-map window (NEVER centroid-only!)
        keep = (
            (pts[:, :, 0].max(axis=1) >= -(R + 8))
            & (pts[:, :, 0].min(axis=1) <= (R + 8))
            & (pts[:, :, 1].max(axis=1) >= -(R + 8))
            & (pts[:, :, 1].min(axis=1) <= (R + 8))
        )
        paths = []
        for t in pts[keep]:
            x0, y0 = to_px(t[0, 0], t[0, 1])
            x1, y1 = to_px(t[1, 0], t[1, 1])
            x2, y2 = to_px(t[2, 0], t[2, 1])
            paths.append(f"M{x0:.1f},{y0:.1f}L{x1:.1f},{y1:.1f}L{x2:.1f},{y2:.1f}Z")
        if paths:
            svg.append(f'<path d="{"".join(paths)}" fill="{col}" stroke="none"/>')

    # Buildings
    b_paths = []
    for b in bldgs_doc["buildings"]:
        poly = b["footprint_xy"]
        if len(poly) < 3:
            continue
        if all(abs(p[0]) > R + 15 or abs(p[1]) > R + 15 for p in poly):
            continue
        ps = " ".join(f"{to_px(p[0], p[1])[0]:.1f},{to_px(p[0], p[1])[1]:.1f}" for p in poly)
        b_paths.append(f'<polygon points="{ps}" fill="#505862" fill-opacity="0.72" stroke="#8a94a0" stroke-width="0.8"/>')
    svg.extend(b_paths)

    # Walk path
    wpts = " ".join(f"{to_px(fr['foot_xyz'][0], fr['foot_xyz'][1])[0]:.1f},{to_px(fr['foot_xyz'][0], fr['foot_xyz'][1])[1]:.1f}" for fr in frames[::4])
    svg.append(f'<polyline points="{wpts}" fill="none" stroke="#00e5ff" stroke-width="2.5"/>')
    sx, sy = to_px(frames[0]["foot_xyz"][0], frames[0]["foot_xyz"][1])
    ex, ey = to_px(frames[-1]["foot_xyz"][0], frames[-1]["foot_xyz"][1])
    svg.append(f'<circle cx="{sx:.1f}" cy="{sy:.1f}" r="5" fill="#22c55e" stroke="#fff" stroke-width="1.5"/>')
    svg.append(f'<circle cx="{ex:.1f}" cy="{ey:.1f}" r="5" fill="#f59e0b" stroke="#fff" stroke-width="1.5"/>')

    # Anomalies & overlaps
    for ax, ay, kind, fidx, val in anomalies:
        px, py = to_px(ax, ay)
        svg.append(f'<circle cx="{px:.1f}" cy="{py:.1f}" r="5.5" fill="none" stroke="#ff2a2a" stroke-width="2.2"/>')
    for ox, oy, okind in overlaps[:25]:
        px, py = to_px(ox, oy)
        svg.append(f'<rect x="{px-3:.1f}" y="{py-3:.1f}" width="6" height="6" fill="#ff00ff" fill-opacity="0.8"/>')

    hdr = f"{report['verdict']} | tris={report['triangles']['total']} | gaps={report['walk_checks']['gap_frames']} steps>18cm={report['walk_checks']['step_gt_18cm']} snags={report['walk_checks']['capsule_bldg_hits']+report['walk_checks']['capsule_prop_hits']}"
    svg.append(f'<rect x="8" y="8" width="660" height="26" fill="#000" fill-opacity="0.72" rx="4"/>')
    svg.append(f'<text x="16" y="25" fill="#fff" font-family="monospace" font-size="13">{hdr}</text>')
    svg.append("</svg>")
    (export_dir / "proof_map.svg").write_text("\n".join(svg))

    # Pure-NumPy zero-dependency 900x900 PNG rasterizer (0% GPU!)
    img = np.full((W, W, 3), (32, 36, 40), dtype=np.uint8)

    def fill_tri(p0, p1, p2, col):
        x0 = max(0, int(math.floor(min(p0[0], p1[0], p2[0]))))
        x1 = min(W - 1, int(math.ceil(max(p0[0], p1[0], p2[0]))))
        y0 = max(0, int(math.floor(min(p0[1], p1[1], p2[1]))))
        y1 = min(W - 1, int(math.ceil(max(p0[1], p1[1], p2[1]))))
        if x1 < x0 or y1 < y0:
            return
        d = (p1[1] - p2[1]) * (p0[0] - p2[0]) + (p2[0] - p1[0]) * (p0[1] - p2[1])
        if abs(d) < 1e-6:
            return
        xs = np.arange(x0, x1 + 1, dtype=np.float64)[None, :]
        ys = np.arange(y0, y1 + 1, dtype=np.float64)[:, None]
        u = ((p1[1] - p2[1]) * (xs - p2[0]) + (p2[0] - p1[0]) * (ys - p2[1])) / d
        v = ((p2[1] - p0[1]) * (xs - p2[0]) + (p0[0] - p2[0]) * (ys - p2[1])) / d
        m = (u >= -1e-6) & (v >= -1e-6) & (u + v <= 1.0 + 1e-6)
        img[y0:y1 + 1, x0:x1 + 1][m] = col

    def draw_disk(cx_p, cy_p, rad, col):
        x0 = max(0, int(cx_p - rad - 1))
        x1 = min(W - 1, int(cx_p + rad + 1))
        y0 = max(0, int(cy_p - rad - 1))
        y1 = min(W - 1, int(cy_p + rad + 1))
        if x1 < x0 or y1 < y0:
            return
        xs = np.arange(x0, x1 + 1)[None, :] - cx_p
        ys = np.arange(y0, y1 + 1)[:, None] - cy_p
        img[y0:y1 + 1, x0:x1 + 1][(xs * xs + ys * ys) <= rad * rad] = col

    def draw_seg(a, b, col, rad=1.5):
        n = max(1, int(math.hypot(b[0] - a[0], b[1] - a[1])))
        for k in range(n + 1):
            t = k / n
            draw_disk(a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t, rad, col)

    for tag in draw_order:
        m = by_tag.get(tag)
        if not m or len(m["tris"]) == 0:
            continue
        col = np.array(TAG_COLORS.get(tag, (140, 140, 140)), dtype=np.uint8)
        pts = m["pos"][m["tris"]]
        keep = (
            (pts[:, :, 0].max(axis=1) >= -(R + 8))
            & (pts[:, :, 0].min(axis=1) <= (R + 8))
            & (pts[:, :, 1].max(axis=1) >= -(R + 8))
            & (pts[:, :, 1].min(axis=1) <= (R + 8))
        )
        for t in pts[keep]:
            fill_tri(to_px(t[0, 0], t[0, 1]), to_px(t[1, 0], t[1, 1]), to_px(t[2, 0], t[2, 1]), col)

    b_col = np.array((86, 94, 104), dtype=np.uint8)
    for b in bldgs_doc["buildings"]:
        poly = b["footprint_xy"]
        if len(poly) >= 3 and not all(abs(p[0]) > R + 15 or abs(p[1]) > R + 15 for p in poly):
            p0 = to_px(poly[0][0], poly[0][1])
            for i in range(1, len(poly) - 1):
                fill_tri(p0, to_px(poly[i][0], poly[i][1]), to_px(poly[i + 1][0], poly[i + 1][1]), b_col)

    path_col = np.array((0, 229, 255), dtype=np.uint8)
    line_pts = [to_px(fr["foot_xyz"][0], fr["foot_xyz"][1]) for fr in frames[::3]]
    for i in range(len(line_pts) - 1):
        draw_seg(line_pts[i], line_pts[i + 1], path_col, rad=1.8)
    draw_disk(sx, sy, 5.0, np.array((34, 197, 94), dtype=np.uint8))
    draw_disk(ex, ey, 5.0, np.array((245, 158, 11), dtype=np.uint8))
    for ax, ay, *_ in anomalies:
        px, py = to_px(ax, ay)
        draw_disk(px, py, 6.0, np.array((255, 42, 42), dtype=np.uint8))

    write_rgb_png(export_dir / "proof_map.png", img)


def write_rgb_png(path: Path, img: np.ndarray):
    h, w, _ = img.shape
    raw = b"".join(b"\x00" + img[y].tobytes() for y in range(h))
    def chunk(tag, data):
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)
    ihdr = struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)
    png = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr) + chunk(b"IDAT", zlib.compress(raw, 6)) + chunk(b"IEND", b"")
    path.write_bytes(png)


def prove_catches_faults(clean_dir: Path):
    """Self-test proving the 0%-GPU CPU verifier catches every planted fault class."""
    clean_dir = Path(clean_dir)
    base_meshes = load_glb_meshes(clean_dir / "street.glb")
    cam_doc = json.loads((clean_dir / "camera_path.json").read_text())
    base_frames = cam_doc["frames"]
    sw_frames = [fr for fr in base_frames if fr.get("surface_tag") == "sidewalk"]
    mid_fr = sw_frames[len(sw_frames) // 3] if sw_frames else base_frames[450]
    mx, my = mid_fr["foot_xyz"][0], mid_fr["foot_xyz"][1]

    def clone_meshes(ms):
        return {k: {fk: (v.copy() if isinstance(v, np.ndarray) else v) for fk, v in d.items()} for k, d in ms.items()}

    results = {}

    # Fault 1: missing sidewalk hole on walk path
    m1 = clone_meshes(base_meshes)
    for k, d in m1.items():
        if d["tag"] in WALK_TAGS and len(d["tris"]):
            pts = d["pos"][d["tris"]]
            c = pts[:, :, :2].mean(axis=1)
            keep = np.hypot(c[:, 0] - mx, c[:, 1] - my) > 2.5
            d["tris"] = d["tris"][keep]
    r1 = verify_export(clean_dir, write_proof_map=False, override_street_meshes=m1)
    results["missing_sidewalk_hole"] = (r1["verdict"] == "FAIL", r1["failures"])

    # Fault 2: floating slab (+0.45 m vertical ledge on walk path)
    m2 = clone_meshes(base_meshes)
    for k, d in m2.items():
        if d["tag"] in WALK_TAGS and len(d["pos"]):
            sel = np.hypot(d["pos"][:, 0] - mx, d["pos"][:, 1] - my) < 2.2
            d["pos"][sel, 2] += 0.45
    r2 = verify_export(clean_dir, write_proof_map=False, override_street_meshes=m2)
    results["floating_slab_ledge"] = (r2["verdict"] == "FAIL", r2["failures"])

    # Fault 3: Rule 5 camera smoothing cheat (fake constant eye height ignoring terrain/curb)
    f3 = json.loads(json.dumps(base_frames))
    for fr in f3[300:600]:
        fr["foot_xyz"][2] += 0.30
        fr["eye_xyz"][2] += 0.30
    r3 = verify_export(clean_dir, write_proof_map=False, override_frames=f3)
    results["rule5_smoothed_camera_cheat"] = (r3["verdict"] == "FAIL", r3["failures"])

    # Fault 4: sidewalk overlapping asphalt (z-fighting / sidewalk-in-lane) inside the central 60m check grid
    m4 = clone_meshes(base_meshes)
    if "street_asphalt" in m4 and len(m4["street_asphalt"]["tris"]) > 5:
        a = m4["street_asphalt"]
        pts_a = a["pos"][a["tris"]]
        c_a = pts_a[:, :, :2].mean(axis=1)
        near_center = np.flatnonzero(np.hypot(c_a[:, 0], c_a[:, 1]) < 45.0)
        pick_a = near_center[:40] if len(near_center) else np.arange(min(40, len(a["tris"])))
        dup_tris = a["tris"][pick_a].copy()
        if "street_sidewalk" in m4:
            sw = m4["street_sidewalk"]
            off = len(sw["pos"])
            sw["pos"] = np.concatenate([sw["pos"], a["pos"]], axis=0)
            sw["norm"] = np.concatenate([sw["norm"], a["norm"]], axis=0)
            sw["uv"] = np.concatenate([sw["uv"], a["uv"]], axis=0)
            sw["tris"] = np.concatenate([sw["tris"], dup_tris + off], axis=0)
    r4 = verify_export(clean_dir, write_proof_map=False, override_street_meshes=m4)
    results["sidewalk_in_road_overlap"] = (
        r4["verdict"] == "FAIL" and any("overlap" in f for f in r4["failures"]),
        r4["failures"],
    )

    # Fault 5: submerged crosswalk/road paint (-0.02 m beneath asphalt)
    m5 = clone_meshes(base_meshes)
    for k, d in m5.items():
        if d["tag"] in MARKING_TAGS and len(d["pos"]):
            d["pos"][:, 2] -= 0.025
    r5 = verify_export(clean_dir, write_proof_map=False, override_street_meshes=m5)
    results["submerged_marking"] = (
        r5["verdict"] == "FAIL" and any("marking_submerged" in f for f in r5["failures"]),
        r5["failures"],
    )

    # Fault 6: pole/tree planted in roadway/gutter
    p6 = json.loads((clean_dir / "props.json").read_text())
    road_fr = next((fr for fr in base_frames if fr.get("surface_tag") in ("asphalt", "gutter")), base_frames[750])
    p6["props"].append({
        "id": "planted_gutter_pole", "kind": "signal_pole", "subtype": "test",
        "pos_xyz": list(road_fr["foot_xyz"]), "yaw_rad": 0.0,
        "height_m": 4.0, "radius_m": 0.11, "arm_length_m": 0.0,
        "plate_size_m": [0.0, 0.0], "measurement_status": "test",
    })
    r6 = verify_export(clean_dir, write_proof_map=False, override_props_doc=p6)
    results["prop_in_gutter"] = (
        r6["verdict"] == "FAIL" and any("prop_in_roadway_or_gutter" in f for f in r6["failures"]),
        r6["failures"],
    )

    # Fault 7: building encroaching onto sidewalk
    b7 = json.loads((clean_dir / "buildings.json").read_text())
    b7["buildings"].append({
        "id": "planted_encroach_bldg",
        "footprint_xy": [[mx - 2.0, my - 2.0], [mx + 2.0, my - 2.0], [mx + 2.0, my + 2.0], [mx - 2.0, my + 2.0]],
        "base_z_m": mid_fr["foot_xyz"][2] - 1.0,
        "height_m": 10.0, "height_status": "test", "floors": 3, "floors_status": "test", "use_type": "test",
    })
    r7 = verify_export(clean_dir, write_proof_map=False, override_bldgs_doc=b7)
    results["building_on_sidewalk"] = (
        r7["verdict"] == "FAIL" and any("building_encroaches_street" in f for f in r7["failures"]),
        r7["failures"],
    )

    # Fault 8: missing curb ramp (15 cm single-frame curb step)
    m8 = clone_meshes(base_meshes)
    cw_mid_fr = next((fr for fr in base_frames if fr.get("surface_tag") == "asphalt"), base_frames[750])
    cx8, cy8 = cw_mid_fr["foot_xyz"][0], cw_mid_fr["foot_xyz"][1]
    for k, d in m8.items():
        if d["tag"] in ROAD_TAGS and len(d["pos"]):
            sel = np.hypot(d["pos"][:, 0] - cx8, d["pos"][:, 1] - cy8) < 2.5
            d["pos"][sel, 2] -= 0.14
    r8 = verify_export(clean_dir, write_proof_map=False, override_street_meshes=m8)
    results["missing_curb_ramp_step"] = (
        r8["verdict"] == "FAIL" and any("walk_curb_steps_gt_4cm" in f or "rule5_camera_ray_mismatch" in f for f in r8["failures"]),
        r8["failures"],
    )

    # Fault 9: terrain_skirt wedge cutting above yellow curb_ramp (Exam 2 place_06 class!)
    sk_base = load_glb_meshes(clean_dir / "terrain_skirt.glb")
    sk9 = clone_meshes(sk_base)
    if "street_curb_ramp" in base_meshes and len(base_meshes["street_curb_ramp"]["tris"]) > 0 and "terrain_skirt" in sk9:
        cr_m = base_meshes["street_curb_ramp"]
        pts_cr = cr_m["pos"][cr_m["tris"]]
        c_cr = pts_cr.mean(axis=1)
        # Pick ramp nearest walk path
        wxy = np.array([[fr["foot_xyz"][0], fr["foot_xyz"][1]] for fr in base_frames])
        d_w = np.hypot(c_cr[:, 0] - wxy[:, 0].mean(), c_cr[:, 1] - wxy[:, 1].mean())
        ri = int(np.argmin(d_w))
        rc = c_cr[ri]
        skm = sk9["terrain_skirt"]
        off = len(skm["pos"])
        wedge_v = np.array([
            [rc[0] - 0.8, rc[1] - 0.8, rc[2] + 0.08],
            [rc[0] + 0.8, rc[1] - 0.8, rc[2] + 0.08],
            [rc[0], rc[1] + 0.8, rc[2] + 0.08],
        ], dtype=np.float64)
        skm["pos"] = np.concatenate([skm["pos"], wedge_v], axis=0)
        skm["norm"] = np.concatenate([skm["norm"], np.tile([0.0, 0.0, 1.0], (3, 1))], axis=0)
        skm["uv"] = np.concatenate([skm["uv"], np.zeros((3, 2))], axis=0)
        skm["tris"] = np.concatenate([skm["tris"], np.array([[off, off + 1, off + 2]], dtype=np.int64)], axis=0)
    r9 = verify_export(clean_dir, write_proof_map=False, override_skirt_meshes=sk9)
    results["skirt_wedge_over_ramp"] = (
        r9["verdict"] == "FAIL" and any("surface_over_curb_ramp" in f for f in r9["failures"]),
        r9["failures"],
    )

    # Fault 10: cantilevered red curb needle overhanging yellow curb_ramp/gutter (Exam 2 place_04 class!)
    m10 = clone_meshes(base_meshes)
    if "street_curb_ramp" in m10 and len(m10["street_curb_ramp"]["tris"]) > 0:
        cr_m = m10["street_curb_ramp"]
        pts_cr = cr_m["pos"][cr_m["tris"]]
        c_cr = pts_cr.mean(axis=1)
        wxy = np.array([[fr["foot_xyz"][0], fr["foot_xyz"][1]] for fr in base_frames])
        d_w = np.hypot(c_cr[:, 0] - wxy[:, 0].mean(), c_cr[:, 1] - wxy[:, 1].mean())
        ri = int(np.argmin(d_w))
        rc = c_cr[ri]
        needle_v = np.array([
            [rc[0] - 0.8, rc[1] - 0.02, rc[2] + 0.14],
            [rc[0] + 0.8, rc[1] - 0.02, rc[2] + 0.14],
            [rc[0] + 0.8, rc[1] + 0.03, rc[2] + 0.14],
        ], dtype=np.float64)
        if "street_curb_top_red" in m10:
            ctm = m10["street_curb_top_red"]
            off = len(ctm["pos"])
            ctm["pos"] = np.concatenate([ctm["pos"], needle_v], axis=0)
            ctm["norm"] = np.concatenate([ctm["norm"], np.tile([0.0, 0.0, 1.0], (3, 1))], axis=0)
            ctm["uv"] = np.concatenate([ctm["uv"], np.zeros((3, 2))], axis=0)
            ctm["tris"] = np.concatenate([ctm["tris"], np.array([[off, off + 1, off + 2]], dtype=np.int64)], axis=0)
        else:
            m10["street_curb_top_red"] = {
                "tag": "curb_top_red", "pos": needle_v,
                "norm": np.tile([0.0, 0.0, 1.0], (3, 1)), "uv": np.array([[0.0, 0.0], [1.6, 0.0], [1.6, 0.05]]),
                "tris": np.array([[0, 1, 2]], dtype=np.int64),
            }
    r10 = verify_export(clean_dir, write_proof_map=False, override_street_meshes=m10)
    results["curb_needle_over_ramp"] = (
        r10["verdict"] == "FAIL" and any("curb_overhang_or_sliver" in f or "surface_over_curb_ramp" in f for f in r10["failures"]),
        r10["failures"],
    )

    # Fault 11: severed mid-block curbed street void (Exam 3 place_04 24m missing bridge class!)
    # Pick an interior curbed gutter segment with continuing street >= 10 m on both sides, then
    # excise an 8 m mid-block gap across road+sidewalk so two genuine chopped mouths remain!
    m11 = clone_meshes(base_meshes)
    if "street_gutter" in m11 and len(m11["street_gutter"]["tris"]) > 0 and "street_asphalt" in m11:
        gm11 = m11["street_gutter"]
        gpos11 = gm11["pos"]
        gpts11 = gpos11[gm11["tris"]]
        am11 = m11["street_asphalt"]
        ac11 = am11["pos"][am11["tris"]][:, :, :2].mean(axis=1)
        # Pick a true mid-block curbed gutter edge (longest edge of a gutter triangle >= 1.5 m)
        # with asphalt on both forward (+10 m) and backward (-10 m) sides along its own street axis!
        best11 = None
        for t in gpts11:
            e_lens = [
                (float(math.hypot(t[(k + 1) % 3, 0] - t[k, 0], t[(k + 1) % 3, 1] - t[k, 1])), k)
                for k in range(3)
            ]
            elen, ek = max(e_lens)
            if elen < 1.2:
                continue
            p0 = t[ek, :2]
            p1 = t[(ek + 1) % 3, :2]
            mx, my = float(0.5 * (p0[0] + p1[0])), float(0.5 * (p0[1] + p1[1]))
            if math.hypot(mx, my) > 48.0:
                continue
            ux, uy = float((p1[0] - p0[0]) / elen), float((p1[1] - p0[1]) / elen)
            dx_a = ac11[:, 0] - mx
            dy_a = ac11[:, 1] - my
            al_a = dx_a * ux + dy_a * uy
            ac_a = np.abs(-dx_a * uy + dy_a * ux)
            near_mid = int(np.sum((np.abs(al_a) < 4.0) & (ac_a < 10.0)))
            fwd_a = int(np.sum((al_a > 8.5) & (al_a < 18.0) & (ac_a < 10.0)))
            bwd_a = int(np.sum((al_a < -8.5) & (al_a > -18.0) & (ac_a < 10.0)))
            score11 = min(fwd_a, bwd_a) + 0.25 * near_mid
            if fwd_a >= 6 and bwd_a >= 6 and near_mid >= 6:
                if best11 is None or score11 > best11[0]:
                    best11 = (score11, mx, my, ux, uy)
        if best11 is not None:
            _, cx11, cy11, ax_x, ax_y = best11
            # Center the cut laterally on the carriageway midpoint at `cx11, cy11`
            dx_a = ac11[:, 0] - cx11
            dy_a = ac11[:, 1] - cy11
            al_a = np.abs(dx_a * ax_x + dy_a * ax_y)
            ac_signed = -dx_a * ax_y + dy_a * ax_x
            band = (al_a < 4.0) & (np.abs(ac_signed) < 12.0)
            if np.any(band):
                lat_mid = float(np.median(ac_signed[band]))
                cx11 = cx11 - ax_y * lat_mid
                cy11 = cy11 + ax_x * lat_mid
            for k, d in m11.items():
                if d["tag"] in (ROAD_TAGS | WALK_TAGS) and len(d["tris"]) > 0:
                    pts_d = d["pos"][d["tris"]]
                    vx = pts_d[:, :, 0] - cx11
                    vy = pts_d[:, :, 1] - cy11
                    along_v = vx * ax_x + vy * ax_y
                    across_v = np.abs(-vx * ax_y + vy * ax_x)
                    # Drop EVERY road triangle that touches the `|along| < 7.5` cut band (so
                    # remaining gutter quads always terminate cleanly along their perpendicular
                    # transverse edge, never a diagonal split hypotenuse!), while keeping
                    # flanking sidewalk intact right up to the cut mouth (`|along| < 6.5`).
                    if d["tag"] in ROAD_TAGS:
                        in_band = (np.min(np.abs(along_v), axis=1) < 7.5) & (np.min(across_v, axis=1) < 14.0)
                    else:
                        in_band = (np.abs(along_v.mean(axis=1)) < 6.5) & (across_v.mean(axis=1) < 14.0)
                    d["tris"] = d["tris"][~in_band]
    r11 = verify_export(clean_dir, write_proof_map=False, override_street_meshes=m11)
    results["severed_midblock_street_void"] = (
        r11["verdict"] == "FAIL"
        and any(("chopped_curbed_street_mouths" in f or "road_transverse_voids" in f) for f in r11["failures"]),
        r11["failures"],
    )

    # Fault 12: narrow longitudinal crack between back-to-back sidewalks (Exam 3 place_04 class!)
    m12 = clone_meshes(base_meshes)
    if "street_sidewalk" in m12 and len(m12["street_sidewalk"]["tris"]) > 0:
        sw12 = m12["street_sidewalk"]
        # Find an outer sidewalk back-edge inside r <= 65 m and plant a parallel strip 0.25 m behind it
        grid12 = CpuTriGrid(cell_m=2.0)
        for m in m12.values():
            if m["tag"] in WALKABLE_SOLID:
                grid12.add_mesh(m["pos"], m["tris"], m["tag"])
        grid12.finalize()
        ecnt12 = defaultdict(list)
        pos12 = sw12["pos"]
        for t in sw12["tris"]:
            p = pos12[t]
            a2 = (p[1, 0] - p[0, 0]) * (p[2, 1] - p[0, 1]) - (p[2, 0] - p[0, 0]) * (p[1, 1] - p[0, 1])
            if abs(a2) < 1e-6:
                continue
            if a2 < 0.0:
                p = p[[0, 2, 1]]
            for k in range(3):
                a, b = p[k], p[(k + 1) % 3]
                qa = (int(round(float(a[0]) * 500)), int(round(float(a[1]) * 500)))
                qb = (int(round(float(b[0]) * 500)), int(round(float(b[1]) * 500)))
                if qa != qb:
                    ecnt12[(qa, qb) if qa < qb else (qb, qa)].append((a, b))
        for lst in ecnt12.values():
            if len(lst) == 1:
                a, b = lst[0]
                dx, dy = float(b[0] - a[0]), float(b[1] - a[1])
                seg_l = math.hypot(dx, dy)
                if seg_l < 1.2:
                    continue
                mx12, my12, mz12 = 0.5 * float(a[0] + b[0]), 0.5 * float(a[1] + b[1]), 0.5 * float(a[2] + b[2])
                if mx12 * mx12 + my12 * my12 > 65.0 * 65.0:
                    continue
                nx12, ny12 = dy / seg_l, -dx / seg_l
                if not grid12.hits_at(mx12 + 0.15 * nx12, my12 + 0.15 * ny12, mz12 + 1.0) and not grid12.hits_at(mx12 + 1.0 * nx12, my12 + 1.0 * ny12, mz12 + 1.0):
                    # Add a parallel sidewalk quad 0.25..1.50 m across the 0.25 m crack
                    q_v = np.array([
                        [a[0] + 0.25 * nx12, a[1] + 0.25 * ny12, a[2]],
                        [b[0] + 0.25 * nx12, b[1] + 0.25 * ny12, b[2]],
                        [b[0] + 1.50 * nx12, b[1] + 1.50 * ny12, b[2]],
                        [a[0] + 1.50 * nx12, a[1] + 1.50 * ny12, a[2]],
                    ], dtype=np.float64)
                    off = len(sw12["pos"])
                    sw12["pos"] = np.concatenate([sw12["pos"], q_v], axis=0)
                    sw12["norm"] = np.concatenate([sw12["norm"], np.tile([0.0, 0.0, 1.0], (4, 1))], axis=0)
                    sw12["uv"] = np.concatenate([sw12["uv"], np.array([[0.0, 0.0], [seg_l, 0.0], [seg_l, 1.25], [0.0, 1.25]])], axis=0)
                    sw12["tris"] = np.concatenate([sw12["tris"], np.array([[off, off + 1, off + 2], [off, off + 2, off + 3]], dtype=np.int64)], axis=0)
                    break
    r12 = verify_export(clean_dir, write_proof_map=False, override_street_meshes=m12)
    results["back_to_back_sidewalk_crack"] = (
        r12["verdict"] == "FAIL" and any("sidewalk_back_cracks" in f for f in r12["failures"]),
        r12["failures"],
    )

    # Fault 13: stop bar crossing directly over a parking lane / T-mark (#78.1a)
    base_audit = (
        json.loads((clean_dir / "audit_contracts.json").read_text())
        if (clean_dir / "audit_contracts.json").exists()
        else {
            "stop_bars": [], "parking_stall_ticks": [], "parking_bays": [],
            "red_curbs": [], "centerlines": [], "driveways": [], "parking_lots": [],
        }
    )
    a13 = json.loads(json.dumps(base_audit))
    a13["stop_bars"].append({"points_xy": [[0.0, 0.0], [6.0, 0.0]], "width_m": 0.45})
    a13["parking_stall_ticks"].append({"points_xy": [[5.0, -1.0], [5.0, 1.0]], "width_m": 0.12, "color_rgb": [242, 242, 242]})
    r13 = verify_export(clean_dir, write_proof_map=False, override_audit_doc=a13)
    results["stopbar_crossing_parking_lane"] = (
        r13["verdict"] == "FAIL" and any("stopbar_crosses_parking" in f for f in r13["failures"]),
        r13["failures"],
    )

    # Fault 14: parking T-mark inside red daylighting curb zone (#78.1b)
    a14 = json.loads(json.dumps(base_audit))
    a14["red_curbs"].append({"points_xy": [[10.0, 10.0], [16.0, 10.0]], "width_m": 0.15})
    a14["parking_stall_ticks"].append({"points_xy": [[12.0, 10.1], [12.0, 12.2]], "width_m": 0.12, "color_rgb": [242, 242, 242]})
    r14 = verify_export(clean_dir, write_proof_map=False, override_audit_doc=a14)
    results["parking_tick_in_red_daylighting"] = (
        r14["verdict"] == "FAIL" and any("parking_tick_in_no_park_zone" in f for f in r14["failures"]),
        r14["failures"],
    )

    # Fault 15: parking-lot/driveway entrance blocked by uncut 15 cm raised curb_face (#78.2)
    a15 = json.loads(json.dumps(base_audit))
    a15["driveways"].append({
        "id": "planted_blocked_drv", "carved": True, "width_m": 4.0, "wing_m": 0.5,
        "lip_height_m": 0.025, "apron_depth_m": 0.9,
        "curb_point_xy": [20.0, 20.0], "inner_point_xy": [20.0, 25.0],
        "outward_normal_xy": [0.0, 1.0],
        "apron_polygon_xy": [[18.0, 20.0], [22.0, 20.0], [22.0, 21.0], [18.0, 21.0]],
    })
    m15 = clone_meshes(base_meshes)
    wall_v = np.array([
        [18.5, 20.0, 0.0],
        [21.5, 20.0, 0.0],
        [21.5, 20.0, 0.152],
    ], dtype=np.float64)
    if "street_curb_face" in m15:
        cfm = m15["street_curb_face"]
        off = len(cfm["pos"])
        cfm["pos"] = np.concatenate([cfm["pos"], wall_v], axis=0)
        cfm["norm"] = np.concatenate([cfm["norm"], np.tile([0.0, -1.0, 0.0], (3, 1))], axis=0)
        cfm["uv"] = np.concatenate([cfm["uv"], np.zeros((3, 2))], axis=0)
        cfm["tris"] = np.concatenate([cfm["tris"], np.array([[off, off + 1, off + 2]], dtype=np.int64)], axis=0)
    else:
        m15["street_curb_face"] = {
            "tag": "curb_face", "pos": wall_v,
            "norm": np.tile([0.0, -1.0, 0.0], (3, 1)), "uv": np.array([[0.0, 0.0], [3.0, 0.0], [3.0, 0.15]]),
            "tris": np.array([[0, 1, 2]], dtype=np.int64),
        }
    r15 = verify_export(clean_dir, write_proof_map=False, override_street_meshes=m15, override_audit_doc=a15)
    results["driveway_blocked_by_uncut_curb"] = (
        r15["verdict"] == "FAIL" and any("driveway_blocked_by_raised_curb" in f for f in r15["failures"]),
        r15["failures"],
    )

    # Fault 16: missing longitudinal asphalt strip inside carriageway (#79 Gate K)
    # Punch interior 1.5 m radius asphalt voids strictly near carriageway centers (at least 1.8 m
    # away from gutters so asphalt & gutters stay intact on BOTH sides of every void!).
    m16 = clone_meshes(base_meshes)
    if "street_asphalt" in m16 and len(m16["street_asphalt"]["tris"]) > 0 and "street_gutter" in m16:
        am = m16["street_asphalt"]
        apts = am["pos"][am["tris"]]
        ac = apts[:, :, :2].mean(axis=1)
        gc16 = m16["street_gutter"]["pos"][m16["street_gutter"]["tris"]][:, :, :2].mean(axis=1)
        in_c = np.flatnonzero((ac[:, 0] ** 2 + ac[:, 1] ** 2) < 55.0 ** 2)
        if len(in_c) > 0 and len(gc16) > 0:
            # Find asphalt triangles sitting strictly in the interior of a curbed carriageway (2.0..7.0 m from gutter)
            cand16 = []
            for idx_a in in_c[::max(1, len(in_c) // 60)]:
                px, py = float(ac[idx_a, 0]), float(ac[idx_a, 1])
                dmin = float(np.hypot(gc16[:, 0] - px, gc16[:, 1] - py).min())
                if 1.8 <= dmin <= 7.0:
                    cand16.append((px, py))
            keep16 = np.ones(len(ac), dtype=bool)
            for px, py in cand16[::max(1, len(cand16) // 4)][:4]:
                keep16 &= np.hypot(ac[:, 0] - px, ac[:, 1] - py) > 1.45
            am["tris"] = am["tris"][keep16]
    r16 = verify_export(clean_dir, write_proof_map=False, override_street_meshes=m16)
    results["longitudinal_road_void_strip"] = (
        r16["verdict"] == "FAIL" and any("road_transverse_voids" in f for f in r16["failures"]),
        r16["failures"],
    )

    # Fault 17: floating hillside gutter/asphalt chord above curb_top (#79 Gate K)
    m17 = clone_meshes(base_meshes)
    if "street_gutter" in m17 and len(m17["street_gutter"]["pos"]) > 0:
        gm17 = m17["street_gutter"]
        sel17 = (gm17["pos"][:, 0] ** 2 + gm17["pos"][:, 1] ** 2) < 55.0 ** 2
        gm17["pos"][sel17, 2] += 0.45
    r17 = verify_export(clean_dir, write_proof_map=False, override_street_meshes=m17)
    results["floating_hillside_gutter_chord"] = (
        r17["verdict"] == "FAIL" and any("gutter_above_curb_chords" in f for f in r17["failures"]),
        r17["failures"],
    )

    # Fault 18: half-ramped crosswalk (turn curb ramps into solid sidewalk/curb so crosswalk terminates into solid curb — Exam 4 place_05 class!)
    m18 = clone_meshes(base_meshes)
    if "street_curb_ramp" in m18 and len(m18["street_curb_ramp"]["tris"]) > 0 and "street_sidewalk" in m18:
        rm18 = m18["street_curb_ramp"]
        sw18 = m18["street_sidewalk"]
        off = len(sw18["pos"])
        sw18["pos"] = np.concatenate([sw18["pos"], rm18["pos"]], axis=0)
        sw18["norm"] = np.concatenate([sw18["norm"], rm18["norm"]], axis=0)
        sw18["uv"] = np.concatenate([sw18["uv"], rm18["uv"]], axis=0)
        sw18["tris"] = np.concatenate([sw18["tris"], rm18["tris"] + off], axis=0)
        rm18["tris"] = rm18["tris"][:0]
    r18 = verify_export(clean_dir, write_proof_map=False, override_street_meshes=m18)
    results["half_ramped_crosswalk"] = (
        r18["verdict"] == "FAIL" and any("crosswalk_missing_ramp_or_clipped" in f for f in r18["failures"]),
        r18["failures"],
    )

    # Fault 19: orphaned mid-block yellow curb ramp with no crosswalk (Exam 4 place_02 class!)
    m19 = clone_meshes(base_meshes)
    if "street_curb_ramp" in m19:
        rm19 = m19["street_curb_ramp"]
        off = len(rm19["pos"])
        sw_mx, sw_my, sw_mz = float(mid_fr["foot_xyz"][0]), float(mid_fr["foot_xyz"][1]), float(mid_fr["foot_xyz"][2])
        ox, oy, oz = 35.0, -35.0, 0.0
        if "street_marking_crosswalk" in m19 and len(m19["street_marking_crosswalk"]["tris"]) > 0:
            cwc = m19["street_marking_crosswalk"]["pos"][m19["street_marking_crosswalk"]["tris"]].mean(axis=1)
            for cand_x, cand_y in ((sw_mx, sw_my), (40.0, 40.0), (-40.0, 40.0), (40.0, -40.0), (-40.0, -40.0)):
                if float(np.hypot(cwc[:, 0] - cand_x, cwc[:, 1] - cand_y).min()) > 8.0:
                    ox, oy = float(cand_x), float(cand_y)
                    break
        rv = np.array([[ox, oy, oz], [ox + 1.2, oy, oz], [ox + 1.2, oy + 1.2, oz + 0.15]], dtype=np.float64)
        rm19["pos"] = np.concatenate([rm19["pos"], rv], axis=0)
        rm19["norm"] = np.concatenate([rm19["norm"], np.tile([0.0, 0.0, 1.0], (3, 1))], axis=0)
        rm19["uv"] = np.concatenate([rm19["uv"], np.zeros((3, 2))], axis=0)
        rm19["tris"] = np.concatenate([rm19["tris"], np.array([[off, off + 1, off + 2]], dtype=np.int64)], axis=0)
    r19 = verify_export(clean_dir, write_proof_map=False, override_street_meshes=m19)
    results["orphaned_curb_ramp_no_cw"] = (
        r19["verdict"] == "FAIL" and any("orphaned_curb_ramp_no_crosswalk" in f for f in r19["failures"]),
        r19["failures"],
    )

    # Fault 20: retaining wall blade slicing straight across sidewalk (Exam 4 place_02 t=45.5s class!)
    m20 = clone_meshes(base_meshes)
    sw_mx, sw_my, mz20 = float(mid_fr["foot_xyz"][0]), float(mid_fr["foot_xyz"][1]), float(mid_fr["foot_xyz"][2])
    # Orient wall along the walk tangent right through the middle of the sidewalk so sidewalk sits on BOTH sides
    sw_idx20 = max(1, min(len(base_frames) - 2, int(mid_fr["frame"])))
    tdx20 = float(base_frames[sw_idx20 + 1]["foot_xyz"][0] - base_frames[sw_idx20 - 1]["foot_xyz"][0])
    tdy20 = float(base_frames[sw_idx20 + 1]["foot_xyz"][1] - base_frames[sw_idx20 - 1]["foot_xyz"][1])
    tl20 = math.hypot(tdx20, tdy20) or 1.0
    ux20, uy20 = tdx20 / tl20, tdy20 / tl20
    rw_v = np.array([
        [sw_mx - 1.0 * ux20, sw_my - 1.0 * uy20, mz20 - 0.3],
        [sw_mx + 1.0 * ux20, sw_my + 1.0 * uy20, mz20 - 0.3],
        [sw_mx + 1.0 * ux20, sw_my + 1.0 * uy20, mz20 + 0.6],
    ], dtype=np.float64)
    m20["street_retaining_wall"] = {
        "tag": "retaining_wall", "pos": rw_v,
        "norm": np.tile([-uy20, ux20, 0.0], (3, 1)),
        "uv": np.array([[0.0, 0.0], [2.0, 0.0], [2.0, 0.9]]),
        "tris": np.array([[0, 1, 2]], dtype=np.int64),
    }
    r20 = verify_export(clean_dir, write_proof_map=False, override_street_meshes=m20)
    results["retaining_wall_blade_in_sidewalk"] = (
        r20["verdict"] == "FAIL" and any("retaining_wall_intrudes_walk_or_road" in f for f in r20["failures"]),
        r20["failures"],
    )

    # Fault 21: raw asphalt/junction_pad spike stabbing directly into a sidewalk (Exam 4 place_02 t=17s class!)
    # Re-tag a contiguous cluster of real sloped sidewalk triangles near `(sw_mx, sw_my)` into
    # `street_junction_pad` so the planted asphalt spike matches any hillside grade to 0.000 m!
    m21 = clone_meshes(base_meshes)
    if "street_sidewalk" in m21 and len(m21["street_sidewalk"]["tris"]) > 0:
        sw21 = m21["street_sidewalk"]
        swc21 = sw21["pos"][sw21["tris"]].mean(axis=1)
        in_spike = np.hypot(swc21[:, 0] - sw_mx, swc21[:, 1] - sw_my) <= 1.25
        spike_tris = sw21["tris"][in_spike].copy()
        sw21["tris"] = sw21["tris"][~in_spike]
        jp21 = m21.get("street_junction_pad")
        if jp21 is not None and len(spike_tris) > 0:
            off = len(jp21["pos"])
            jp21["pos"] = np.concatenate([jp21["pos"], sw21["pos"]], axis=0)
            jp21["norm"] = np.concatenate([jp21["norm"], sw21["norm"]], axis=0)
            jp21["uv"] = np.concatenate([jp21["uv"], sw21["uv"]], axis=0)
            jp21["tris"] = np.concatenate([jp21["tris"], spike_tris + off], axis=0)
    r21 = verify_export(clean_dir, write_proof_map=False, override_street_meshes=m21)
    results["asphalt_spike_in_sidewalk"] = (
        r21["verdict"] == "FAIL" and any("asphalt_spike_across_sidewalk" in f for f in r21["failures"]),
        r21["failures"],
    )

    # Fault 22: long ear-clipping terrain_skirt sky-fin / 5m cliff chord (Exam 4 place_02 class!)
    sk22 = clone_meshes(sk_base)
    if "terrain_skirt" in sk22:
        skm22 = sk22["terrain_skirt"]
        off = len(skm22["pos"])
        fin_v = np.array([
            [0.0, 0.0, -5.0],
            [35.0, 0.0, 2.0],
            [0.0, 2.0, -5.0],
        ], dtype=np.float64)
        skm22["pos"] = np.concatenate([skm22["pos"], fin_v], axis=0)
        skm22["norm"] = np.concatenate([skm22["norm"], np.tile([0.0, 0.0, 1.0], (3, 1))], axis=0)
        skm22["uv"] = np.concatenate([skm22["uv"], np.zeros((3, 2))], axis=0)
        skm22["tris"] = np.concatenate([skm22["tris"], np.array([[off, off + 1, off + 2]], dtype=np.int64)], axis=0)
    r22 = verify_export(clean_dir, write_proof_map=False, override_skirt_meshes=sk22)
    results["terrain_skirt_sky_fin_cliff"] = (
        r22["verdict"] == "FAIL" and any("terrain_skirt_long_chord_or_cliff" in f for f in r22["failures"]),
        r22["failures"],
    )

    # Fault 23 (Gate M1): localized 0.85 m roller-coaster hump/mound on roadway & crosswalk (Exam 5 place_02 class!)
    m23 = clone_meshes(base_meshes)
    hx23, hy23 = 0.0, 0.0
    if "street_marking_crosswalk" in m23 and len(m23["street_marking_crosswalk"]["tris"]) > 0:
        cwc23 = m23["street_marking_crosswalk"]["pos"][m23["street_marking_crosswalk"]["tris"]].mean(axis=1)
        in23 = np.flatnonzero((cwc23[:, 0] ** 2 + cwc23[:, 1] ** 2) < 55.0 ** 2)
        if len(in23) > 0:
            hx23, hy23 = float(cwc23[in23[0], 0]), float(cwc23[in23[0], 1])
    for k, d in m23.items():
        if d["tag"] in (ROAD_TAGS | MARKING_TAGS) and len(d["pos"]) > 0:
            dist23 = np.hypot(d["pos"][:, 0] - hx23, d["pos"][:, 1] - hy23)
            hump23 = 0.85 * np.maximum(0.0, 1.0 - (dist23 / 5.5) ** 2)
            d["pos"][:, 2] += hump23
    r23 = verify_export(clean_dir, write_proof_map=False, override_street_meshes=m23)
    results["road_or_crosswalk_vertical_hump"] = (
        r23["verdict"] == "FAIL" and any("road_or_crosswalk_vertical_hump" in f for f in r23["failures"]),
        r23["failures"],
    )

    # Fault 24 (Gate M2): severed dead-end road & sidewalk void 12 m ahead of walk end (Exam 5 place_02 s06 class!)
    m24 = clone_meshes(base_meshes)
    p_b24 = base_frames[max(0, len(base_frames) - 180)]["foot_xyz"]
    p_e24 = base_frames[-1]["foot_xyz"]
    dx24, dy24 = float(p_e24[0] - p_b24[0]), float(p_e24[1] - p_b24[1])
    l24 = math.hypot(dx24, dy24) or 1.0
    ux24, uy24 = dx24 / l24, dy24 / l24
    for k, d in m24.items():
        if d["tag"] in WALKABLE_SOLID and len(d["tris"]) > 0:
            c24 = d["pos"][d["tris"]].mean(axis=1)
            rx24 = c24[:, 0] - float(p_e24[0])
            ry24 = c24[:, 1] - float(p_e24[1])
            along24 = rx24 * ux24 + ry24 * uy24
            across24 = np.abs(-rx24 * uy24 + ry24 * ux24)
            cut24 = (along24 >= 10.0) & (across24 <= 18.0)
            d["tris"] = d["tris"][~cut24]
    r24 = verify_export(clean_dir, write_proof_map=False, override_street_meshes=m24)
    results["forward_sightline_severed_road"] = (
        r24["verdict"] == "FAIL" and any("forward_sightline_severed_road" in f for f in r24["failures"]),
        r24["failures"],
    )

    # Fault 25 (Gate M3): tight median/sidewalk sign pole at 0.42 m lateral surface clearance (missed by 0.35 m capsule!)
    p25 = json.loads((clean_dir / "props.json").read_text())
    f25_idx = max(60, min(len(base_frames) - 60, 900))
    f25 = base_frames[f25_idx]
    f25_n = base_frames[f25_idx + 1]
    dx25 = float(f25_n["foot_xyz"][0] - f25["foot_xyz"][0])
    dy25 = float(f25_n["foot_xyz"][1] - f25["foot_xyz"][1])
    l25 = math.hypot(dx25, dy25) or 1.0
    nx25, ny25 = -dy25 / l25, dx25 / l25
    # Place pole shaft (r=0.04m) at c2c=0.46m -> surface clearance = 0.42m (< 0.45m M3, > 0.35m capsule!)
    p25["props"].append({
        "id": "planted_tight_pole_42cm", "kind": "sign", "subtype": "Stop",
        "pos_xyz": [
            float(f25["foot_xyz"][0]) + 0.46 * nx25,
            float(f25["foot_xyz"][1]) + 0.46 * ny25,
            float(f25["foot_xyz"][2]),
        ],
        "yaw_rad": 0.0, "height_m": 2.5, "radius_m": 0.04,
        "arm_length_m": 0.0, "plate_size_m": [0.76, 0.76], "measurement_status": "test",
    })
    r25 = verify_export(clean_dir, write_proof_map=False, override_props_doc=p25)
    results["tight_pole_clearance_lt_45cm"] = (
        r25["verdict"] == "FAIL" and any("pole_clearance_lt_45cm" in f for f in r25["failures"]),
        r25["failures"],
    )

    # Fault 26 (Gate M4): rail-pinned stretched asphalt fan triangle (> 12 m edge, stress-test P1 class!)
    m26 = clone_meshes(base_meshes)
    if "street_asphalt" in m26:
        am26 = m26["street_asphalt"]
        off = len(am26["pos"])
        fan_v = np.array([
            [0.0, 0.0, 0.0],
            [24.0, 0.0, 0.0],
            [24.0, 2.5, 0.0],
        ], dtype=np.float64)
        am26["pos"] = np.concatenate([am26["pos"], fan_v], axis=0)
        am26["norm"] = np.concatenate([am26["norm"], np.tile([0.0, 0.0, 1.0], (3, 1))], axis=0)
        am26["uv"] = np.concatenate([am26["uv"], np.zeros((3, 2))], axis=0)
        am26["tris"] = np.concatenate([am26["tris"], np.array([[off, off + 1, off + 2]], dtype=np.int64)], axis=0)
    r26 = verify_export(clean_dir, write_proof_map=False, override_street_meshes=m26)
    results["asphalt_rail_pinning_fan"] = (
        r26["verdict"] == "FAIL" and any("asphalt_rail_pinning_fan" in f for f in r26["failures"]),
        r26["failures"],
    )

    # Fault 27 (Gate M5): unbounded >12 m driveway_apron runway cutting across block (#133/#134!)
    m27 = clone_meshes(base_meshes)
    da_v27 = np.array([
        [0.0, 0.0, 0.0],
        [28.0, 0.0, 0.0],
        [28.0, 3.0, 0.0],
    ], dtype=np.float64)
    m27["street_driveway_apron"] = {
        "tag": "driveway_apron", "pos": da_v27,
        "norm": np.tile([0.0, 0.0, 1.0], (3, 1)),
        "uv": np.array([[0.0, 0.0], [28.0, 0.0], [28.0, 3.0]]),
        "tris": np.array([[0, 1, 2]], dtype=np.int64),
    }
    r27 = verify_export(clean_dir, write_proof_map=False, override_street_meshes=m27)
    results["oversized_driveway_apron"] = (
        r27["verdict"] == "FAIL" and any("driveway_apron_oversized" in f for f in r27["failures"]),
        r27["failures"],
    )

    # Fault 28 (Gate M6): colliding doubled white pavement stencil / KEEP CLEAR self-overlap (#131/#134!)
    m28 = clone_meshes(base_meshes)
    st_v28 = []
    st_t28 = []
    for k_s in range(10):
        # 10 overlapping 1.2 m x 0.25 m crossed quads centered at (12, 12) -> 45+ overlapping tri pairs > 0.4 m^2
        ox_s = 12.0 + (k_s % 3) * 0.12
        oy_s = 12.0 + (k_s // 3) * 0.08
        base_i = len(st_v28)
        st_v28.extend([
            [ox_s - 0.6, oy_s - 0.12, 0.05],
            [ox_s + 0.6, oy_s - 0.12, 0.05],
            [ox_s + 0.6, oy_s + 0.12, 0.05],
            [ox_s - 0.6, oy_s + 0.12, 0.05],
        ])
        st_t28.extend([[base_i, base_i + 1, base_i + 2], [base_i, base_i + 2, base_i + 3]])
    arr_v28 = np.array(st_v28, dtype=np.float64)
    arr_t28 = np.array(st_t28, dtype=np.int64)
    if "street_marking_white" in m28:
        wm28 = m28["street_marking_white"]
        off = len(wm28["pos"])
        wm28["pos"] = np.concatenate([wm28["pos"], arr_v28], axis=0)
        wm28["norm"] = np.concatenate([wm28["norm"], np.tile([0.0, 0.0, 1.0], (len(arr_v28), 1))], axis=0)
        wm28["uv"] = np.concatenate([wm28["uv"], np.zeros((len(arr_v28), 2))], axis=0)
        wm28["tris"] = np.concatenate([wm28["tris"], arr_t28 + off], axis=0)
    else:
        m28["street_marking_white"] = {
            "tag": "marking_white", "pos": arr_v28,
            "norm": np.tile([0.0, 0.0, 1.0], (len(arr_v28), 1)),
            "uv": np.zeros((len(arr_v28), 2)), "tris": arr_t28,
        }
    r28 = verify_export(clean_dir, write_proof_map=False, override_street_meshes=m28)
    results["colliding_white_marking_stencil"] = (
        r28["verdict"] == "FAIL" and any("marking_stencil_self_overlap" in f for f in r28["failures"]),
        r28["failures"],
    )

    # Fault 29 (Gate N1): duplicate / conflicting building overlapping by > 0.01 m^2 (#134!)
    b29 = json.loads((clean_dir / "buildings.json").read_text())
    b29["buildings"] = [
        {
            "id": "planted_bldg_a",
            "footprint_xy": [[80.0, 80.0], [90.0, 80.0], [90.0, 90.0], [80.0, 90.0]],
            "base_z_m": 0.0, "height_m": 12.0,
            "height_status": "test", "floors": 4, "floors_status": "test", "use_type": "test",
        },
        {
            "id": "planted_bldg_b_conflict",
            "footprint_xy": [[89.95, 80.0], [99.95, 80.0], [99.95, 90.0], [89.95, 90.0]],  # 5 cm x 10 m = 0.50 m^2 overlap!
            "base_z_m": 0.0, "height_m": 12.0,
            "height_status": "test", "floors": 4, "floors_status": "test", "use_type": "test",
        },
    ]
    r29 = verify_export(clean_dir, write_proof_map=False, override_bldgs_doc=b29)
    results["duplicate_or_conflicting_building"] = (
        r29["verdict"] == "FAIL" and any("building_vs_building_overlap" in f for f in r29["failures"]),
        r29["failures"],
    )

    # Fault 30 (Gate N2): floating (+0.08 m) & buried (-0.05 m) surface tram/train rails (#134!)
    # Anchor strictly on asphalt/junction_pad and follow local road Z per vertex so steep hills stay exact.
    m30a = clone_meshes(base_meshes)
    m30b = clone_meshes(base_meshes)
    rail_fr30 = next(
        (fr for fr in base_frames if fr.get("surface_tag") in ("asphalt", "junction_pad")),
        road_fr,
    )
    rx30, ry30, rz30 = float(rail_fr30["foot_xyz"][0]), float(rail_fr30["foot_xyz"][1]), float(rail_fr30["foot_xyz"][2])
    g30 = CpuTriGrid(cell_m=2.0)
    for m_g30 in base_meshes.values():
        if m_g30["tag"] in ROAD_TAGS:
            g30.add_mesh(m_g30["pos"], m_g30["tris"], m_g30["tag"])
    g30.finalize()
    corners30 = [
        (rx30 - 0.5, ry30 - 0.05),
        (rx30 + 0.5, ry30 - 0.05),
        (rx30 + 0.5, ry30 + 0.05),
        (rx30 - 0.5, ry30 + 0.05),
    ]
    base_zs30 = []
    for cx30, cy30 in corners30:
        hs30 = [zh for zh, _ in g30.hits_at(cx30, cy30) if abs(zh - rz30) <= 0.60]
        base_zs30.append(max(hs30) if hs30 else rz30)
    def _rail_mesh(z_off):
        rv = np.array(
            [[cx30, cy30, bz30 + z_off] for (cx30, cy30), bz30 in zip(corners30, base_zs30)],
            dtype=np.float64,
        )
        return {
            "tag": "rail", "pos": rv,
            "norm": np.tile([0.0, 0.0, 1.0], (4, 1)),
            "uv": np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 0.1], [0.0, 0.1]]),
            "tris": np.array([[0, 1, 2], [0, 2, 3]], dtype=np.int64),
        }
    m30a["street_rail"] = _rail_mesh(+0.08)   # floating 8 cm above asphalt!
    m30b["street_rail"] = _rail_mesh(-0.05)   # buried 5 cm below asphalt!
    r30a = verify_export(clean_dir, write_proof_map=False, override_street_meshes=m30a)
    r30b = verify_export(clean_dir, write_proof_map=False, override_street_meshes=m30b)
    results["floating_or_buried_rail"] = (
        r30a["verdict"] == "FAIL" and any("rail_geometry_defect" in f for f in r30a["failures"])
        and r30b["verdict"] == "FAIL" and any("rail_geometry_defect" in f for f in r30b["failures"]),
        list(set(r30a["failures"] + r30b["failures"])),
    )

    # Fault 31 (Gate O1): mid-block lateral stair-step jog on BOTH disconnected white bike-lane
    # border stripes (O1a, exact Exam 6 place_03 owner crop class!) AND connected bike_lane mesh (O1b)!
    m31a = clone_meshes(base_meshes)
    m31b = clone_meshes(base_meshes)
    # Plant two collinear 6.0 m x 0.15 m white stripes with a +0.15 m longitudinal gap and +0.20 m lateral jog
    def _quad_strip(x0, x1, y0, y1, z=0.05):
        vs = np.array([[x0, y0, z], [x1, y0, z], [x1, y1, z], [x0, y1, z]], dtype=np.float64)
        ts = np.array([[0, 1, 2], [0, 2, 3]], dtype=np.int64)
        return vs, ts
    v31_1, t31_1 = _quad_strip(0.0, 6.0, 0.0, 0.15, z=0.05)
    v31_2, t31_2 = _quad_strip(6.15, 12.15, 0.20, 0.35, z=0.05)  # +0.20 m sideways jog across 0.15 m!
    v31a = np.concatenate([v31_1, v31_2], axis=0)
    t31a = np.concatenate([t31_1, t31_2 + 4], axis=0)
    if "street_marking_white" in m31a:
        wm31 = m31a["street_marking_white"]
        off = len(wm31["pos"])
        wm31["pos"] = np.concatenate([wm31["pos"], v31a], axis=0)
        wm31["norm"] = np.concatenate([wm31["norm"], np.tile([0.0, 0.0, 1.0], (len(v31a), 1))], axis=0)
        wm31["uv"] = np.concatenate([wm31["uv"], np.zeros((len(v31a), 2))], axis=0)
        wm31["tris"] = np.concatenate([wm31["tris"], t31a + off], axis=0)
    else:
        m31a["street_marking_white"] = {
            "tag": "marking_white", "pos": v31a,
            "norm": np.tile([0.0, 0.0, 1.0], (len(v31a), 1)),
            "uv": np.zeros((len(v31a), 2)), "tris": t31a,
        }
    # Connected bike_lane ribbon with a +0.25 m stair-step jog across a 0.20 m longitudinal bridge quad
    v31b = np.array([
        [0.0, 0.0, 0.05], [5.0, 0.0, 0.05], [5.0, 1.8, 0.05], [0.0, 1.8, 0.05],
        [5.2, 0.25, 0.05], [10.2, 0.25, 0.05], [10.2, 2.05, 0.05], [5.2, 2.05, 0.05],
    ], dtype=np.float64)
    t31b = np.array([
        [0, 1, 2], [0, 2, 3],
        [1, 4, 7], [1, 7, 2],
        [4, 5, 6], [4, 6, 7],
    ], dtype=np.int64)
    m31b["street_bike_lane"] = {
        "tag": "bike_lane", "pos": v31b,
        "norm": np.tile([0.0, 0.0, 1.0], (len(v31b), 1)),
        "uv": np.zeros((len(v31b), 2)), "tris": t31b,
    }
    r31a = verify_export(clean_dir, write_proof_map=False, override_street_meshes=m31a)
    r31b = verify_export(clean_dir, write_proof_map=False, override_street_meshes=m31b)
    results["longitudinal_lateral_step_jog"] = (
        r31a["verdict"] == "FAIL" and any("longitudinal_lateral_step_jog" in f for f in r31a["failures"])
        and r31b["verdict"] == "FAIL" and any("longitudinal_lateral_step_jog" in f for f in r31b["failures"]),
        list(set(r31a["failures"] + r31b["failures"])),
    )

    # Fault 32 (Gate O2): unexplained 6.0 m mid-block blank asphalt gap chopped out of double-yellow centerline!
    m32 = clone_meshes(base_meshes)
    if "street_marking_yellow" in m32 and len(m32["street_marking_yellow"]["tris"]) > 0:
        ym32 = m32["street_marking_yellow"]
        yp32, yt32 = ym32["pos"], ym32["tris"]
        # Pick the longest straight mid-block yellow ribbon inside r <= 65 m and excise a 6.0 m middle band!
        ycomps32 = _o_connected_comps(yp32, yt32, quant=200)
        best_c32 = None
        for c32 in ycomps32:
            pts32 = yp32[yt32[c32]]
            xy32 = pts32[:, :, :2].reshape(-1, 2)
            ctr32 = xy32.mean(axis=0)
            if math.hypot(float(ctr32[0]), float(ctr32[1])) > 65.0:
                continue
            d32 = xy32 - ctr32
            _, ev32 = np.linalg.eigh((d32.T @ d32) / max(len(xy32), 1))
            u32 = ev32[:, 1]
            pu32 = d32 @ u32
            L32 = float(pu32.max() - pu32.min())
            if L32 >= 14.0 and (best_c32 is None or L32 > best_c32[0]):
                best_c32 = (L32, ctr32, u32)
        if best_c32 is not None:
            _, ctr32, u32 = best_c32
            # Drop all marking_yellow (and median) tris within 3.2 m longitudinally and 1.8 m laterally of ctr32
            for mk32 in ("street_marking_yellow", "street_median"):
                if mk32 in m32 and len(m32[mk32]["tris"]) > 0:
                    dm32 = m32[mk32]
                    tc32 = dm32["pos"][dm32["tris"]][:, :, :2].mean(axis=1)
                    rel32 = tc32 - ctr32
                    al32 = np.abs(rel32 @ u32)
                    ac32 = np.abs(rel32[:, 0] * (-u32[1]) + rel32[:, 1] * u32[0])
                    drop32 = (al32 < 3.2) & (ac32 < 2.0)
                    dm32["tris"] = dm32["tris"][~drop32]
    r32 = verify_export(clean_dir, write_proof_map=False, override_street_meshes=m32)
    results["midblock_centerline_median_gap"] = (
        r32["verdict"] == "FAIL" and any("midblock_centerline_median_gap" in f for f in r32["failures"]),
        r32["failures"],
    )

    # Fault 33 (Gate O3): detached pointy bike-lane sliver (< 1.0 m^2) AND acute marking needle spike (< 25 deg)!
    m33a = clone_meshes(base_meshes)
    m33b = clone_meshes(base_meshes)
    # 33a: detached 0.60 m^2 bike_lane sliver floating inside r <= 60 m
    sh33a_v = np.array([[20.0, 20.0, 0.05], [21.2, 20.0, 0.05], [21.2, 20.5, 0.05], [20.0, 20.5, 0.05]], dtype=np.float64)
    sh33a_t = np.array([[0, 1, 2], [0, 2, 3]], dtype=np.int64)
    if "street_bike_lane" in m33a:
        bl33 = m33a["street_bike_lane"]
        off = len(bl33["pos"])
        bl33["pos"] = np.concatenate([bl33["pos"], sh33a_v], axis=0)
        bl33["norm"] = np.concatenate([bl33["norm"], np.tile([0.0, 0.0, 1.0], (4, 1))], axis=0)
        bl33["uv"] = np.concatenate([bl33["uv"], np.zeros((4, 2))], axis=0)
        bl33["tris"] = np.concatenate([bl33["tris"], sh33a_t + off], axis=0)
    else:
        m33a["street_bike_lane"] = {
            "tag": "bike_lane", "pos": sh33a_v,
            "norm": np.tile([0.0, 0.0, 1.0], (4, 1)),
            "uv": np.zeros((4, 2)), "tris": sh33a_t,
        }
    # 33b: acute 11 deg pointy triangular marking_white shard (0.40 m^2)
    sh33b_v = np.array([[22.0, 22.0, 0.05], [24.0, 22.0, 0.05], [24.0, 22.4, 0.05]], dtype=np.float64)
    sh33b_t = np.array([[0, 1, 2]], dtype=np.int64)
    if "street_marking_white" in m33b:
        wm33 = m33b["street_marking_white"]
        off = len(wm33["pos"])
        wm33["pos"] = np.concatenate([wm33["pos"], sh33b_v], axis=0)
        wm33["norm"] = np.concatenate([wm33["norm"], np.tile([0.0, 0.0, 1.0], (3, 1))], axis=0)
        wm33["uv"] = np.concatenate([wm33["uv"], np.zeros((3, 2))], axis=0)
        wm33["tris"] = np.concatenate([wm33["tris"], sh33b_t + off], axis=0)
    else:
        m33b["street_marking_white"] = {
            "tag": "marking_white", "pos": sh33b_v,
            "norm": np.tile([0.0, 0.0, 1.0], (3, 1)),
            "uv": np.zeros((3, 2)), "tris": sh33b_t,
        }
    r33a = verify_export(clean_dir, write_proof_map=False, override_street_meshes=m33a)
    r33b = verify_export(clean_dir, write_proof_map=False, override_street_meshes=m33b)
    results["detached_paint_or_bike_shard"] = (
        r33a["verdict"] == "FAIL" and any("detached_paint_or_bike_shard" in f for f in r33a["failures"])
        and r33b["verdict"] == "FAIL" and any("detached_paint_or_bike_shard" in f for f in r33b["failures"]),
        list(set(r33a["failures"] + r33b["failures"])),
    )

    all_caught = all(ok for ok, _ in results.values())
    print(json.dumps({"selftest_all_caught": all_caught, "cases": {k: {"caught": v[0], "failures": v[1]} for k, v in results.items()}}, indent=2))
    if not all_caught:
        sys.exit(1)


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    if sys.argv[1] == "--prove-catches-faults":
        prove_catches_faults(Path(sys.argv[2]))
    else:
        rep = verify_export(Path(sys.argv[1]), write_proof_map=True)
        print(json.dumps(rep, indent=2))
