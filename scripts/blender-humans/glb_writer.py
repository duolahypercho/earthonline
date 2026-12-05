"""Deterministic glTF 2.0 (.glb) writer for Earth Online's Unified Digital-Human DNA pipeline.

Guarantees:
- Exact caller-specified primitive order (e.g., prim 0 = `dna_face_skin` matching `.eohair` tri_idx).
- Exact 56-node Rocketbox `Bip01` skeleton hierarchy with `world[j] * IBM[j] == I`.
- Clean `POSITION`, `NORMAL`, `TANGENT`, `TEXCOORD_0`, `JOINTS_0`, `WEIGHTS_0`, `COLOR_0`.
- Exact `extras.targetNames` morph target order (`0..67` ARKit/visemes + `DNA_ID_*` identities).
- Optional embedded PNG PBR textures (`baseColorTexture`, `normalTexture`, `metallicRoughnessTexture`).
"""

from __future__ import annotations

import json
import struct
from pathlib import Path
from typing import Any

import numpy as np

from common import BIP01_JOINTS, compute_bip01_world

GLB_MAGIC = 0x46546C67  # b"glTF"
GLB_VERSION = 2
CHUNK_JSON = 0x4E4F534A  # b"JSON"
CHUNK_BIN = 0x004E4942   # b"BIN\0"

ARRAY_BUFFER = 34962
ELEMENT_ARRAY_BUFFER = 34963

COMP_UBYTE = 5121
COMP_USHORT = 5123
COMP_UINT = 5125
COMP_FLOAT = 5126


class _BinBuilder:
    def __init__(self) -> None:
        self.buf = bytearray()
        self.buffer_views: list[dict[str, Any]] = []
        self.accessors: list[dict[str, Any]] = []

    def _align4(self) -> None:
        rem = len(self.buf) & 3
        if rem:
            self.buf.extend(b"\x00" * (4 - rem))

    def add_bytes(self, raw: bytes, target: int | None = None) -> int:
        self._align4()
        offset = len(self.buf)
        self.buf.extend(raw)
        bv: dict[str, Any] = {
            "buffer": 0,
            "byteOffset": offset,
            "byteLength": len(raw),
        }
        if target is not None:
            bv["target"] = target
        idx = len(self.buffer_views)
        self.buffer_views.append(bv)
        return idx

    def add_accessor(
        self,
        arr: np.ndarray,
        comp_type: int,
        acc_type: str,
        target: int | None = None,
        normalized: bool = False,
        include_bounds: bool = False,
    ) -> int:
        arr = np.ascontiguousarray(arr)
        bv_idx = self.add_bytes(arr.tobytes(), target=target)
        acc: dict[str, Any] = {
            "bufferView": bv_idx,
            "componentType": comp_type,
            "count": int(arr.shape[0]),
            "type": acc_type,
        }
        if normalized:
            acc["normalized"] = True
        if include_bounds and arr.shape[0] > 0:
            if arr.ndim == 1:
                acc["min"] = [float(np.min(arr))] if comp_type == COMP_FLOAT else [int(np.min(arr))]
                acc["max"] = [float(np.max(arr))] if comp_type == COMP_FLOAT else [int(np.max(arr))]
            else:
                mn = np.min(arr, axis=0)
                mx = np.max(arr, axis=0)
                if comp_type == COMP_FLOAT:
                    acc["min"] = [float(x) for x in mn]
                    acc["max"] = [float(x) for x in mx]
                else:
                    acc["min"] = [int(x) for x in mn]
                    acc["max"] = [int(x) for x in mx]
        idx = len(self.accessors)
        self.accessors.append(acc)
        return idx


def compute_mikkt_like_tangents(
    positions: np.ndarray,
    normals: np.ndarray,
    uvs: np.ndarray,
    indices: np.ndarray,
) -> np.ndarray:
    """Fast vectorized per-vertex orthonormal tangent + handedness sign (+1/-1)."""
    nv = positions.shape[0]
    tris = indices.reshape(-1, 3)
    p0 = positions[tris[:, 0]]
    p1 = positions[tris[:, 1]]
    p2 = positions[tris[:, 2]]
    uv0 = uvs[tris[:, 0]]
    uv1 = uvs[tris[:, 1]]
    uv2 = uvs[tris[:, 2]]

    e1 = p1 - p0
    e2 = p2 - p0
    du1 = uv1[:, 0] - uv0[:, 0]
    dv1 = uv1[:, 1] - uv0[:, 1]
    du2 = uv2[:, 0] - uv0[:, 0]
    dv2 = uv2[:, 1] - uv0[:, 1]

    det = du1 * dv2 - du2 * dv1
    valid = np.abs(det) > 1e-12
    inv_det = np.where(valid, 1.0 / np.where(valid, det, 1.0), 0.0)

    tan_t = (e1 * dv2[:, None] - e2 * dv1[:, None]) * inv_det[:, None]
    tan_b = (e2 * du1[:, None] - e1 * du2[:, None]) * inv_det[:, None]

    acc_t = np.zeros((nv, 3), dtype=np.float64)
    acc_b = np.zeros((nv, 3), dtype=np.float64)
    for k in range(3):
        np.add.at(acc_t, tris[:, k], tan_t)
        np.add.at(acc_b, tris[:, k], tan_b)

    n = normals.astype(np.float64)
    n_len = np.linalg.norm(n, axis=1, keepdims=True)
    n = np.where(n_len > 1e-8, n / np.maximum(n_len, 1e-8), np.array([0.0, 1.0, 0.0]))

    # Gram-Schmidt orthogonalize T against N.
    t_ortho = acc_t - n * np.sum(n * acc_t, axis=1, keepdims=True)
    t_len = np.linalg.norm(t_ortho, axis=1, keepdims=True)
    # Fallback perpendicular vector for degenerate UVs.
    up_ref = np.where(np.abs(n[:, 1:2]) < 0.9, np.array([0.0, 1.0, 0.0]), np.array([1.0, 0.0, 0.0]))
    fallback = np.cross(up_ref, n)
    fb_len = np.linalg.norm(fallback, axis=1, keepdims=True)
    fallback = fallback / np.maximum(fb_len, 1e-8)
    t_unit = np.where(t_len > 1e-8, t_ortho / np.maximum(t_len, 1e-8), fallback)

    cross_nt = np.cross(n, t_unit)
    handed = np.where(np.sum(cross_nt * acc_b, axis=1) < 0.0, -1.0, 1.0)
    out = np.empty((nv, 4), dtype=np.float32)
    out[:, :3] = t_unit.astype(np.float32)
    out[:, 3] = handed.astype(np.float32)
    return out


def write_skinned_glb(
    out_path: str | Path,
    bip01_nodes: list[dict[str, Any]],
    primitives: list[dict[str, Any]],
    morph_names: list[str] | None = None,
    mesh_name: str = "CanonicalHuman",
) -> dict[str, Any]:
    """Write a complete skinned glTF 2.0 `.glb` with exact primitive ordering, Bip01 rig,
    and optional morph targets & embedded PNG textures.

    Each entry in `primitives` is a dict:
      - `name`: material name (e.g. `"dna_face_skin"`)
      - `positions`: float32 (N, 3) in glTF Y-up metres
      - `normals`: float32 (N, 3)
      - `uvs`: float32 (N, 2) (glTF V-down: top=0, bottom=1!)
      - `indices`: uint32 (M*3,)
      - `joints`: uint8 (N, 4) indices into BIP01_JOINTS (0..54)
      - `weights`: float32 (N, 4) summing to 1.0
      - `colors`: uint8 (N, 4) RGBA8 normalized COLOR_0
      - `tangents`: optional float32 (N, 4); auto-computed if omitted
      - `morphs`: optional list of `(dp_f32 (N,3), dn_f32 (N,3) | None)` matching `morph_names`
      - `material`: optional dict:
          `base_color_factor` ([r,g,b,a]), `roughness` (f32), `metallic` (f32),
          `alpha_mode` ("OPAQUE"|"MASK"|"BLEND"), `alpha_cutoff` (f32), `double_sided` (bool),
          `base_png` (bytes), `normal_png` (bytes), `orm_png` (bytes)
    """
    bb = _BinBuilder()
    morph_names = morph_names or []

    # 1. Build glTF node hierarchy: exact 56 Bip01 nodes + 1 mesh node.
    node_idx_by_name: dict[str, int] = {}
    gltf_nodes: list[dict[str, Any]] = []
    for i, nd in enumerate(bip01_nodes):
        node_idx_by_name[nd["name"]] = i
        gnode: dict[str, Any] = {
            "name": nd["name"],
            "translation": [float(x) for x in nd["t"]],
            "rotation": [float(x) for x in nd["r"]],
        }
        s = nd["s"]
        if abs(s[0] - 1.0) > 1e-6 or abs(s[1] - 1.0) > 1e-6 or abs(s[2] - 1.0) > 1e-6:
            gnode["scale"] = [float(x) for x in s]
        gltf_nodes.append(gnode)

    root_nodes: list[int] = []
    for i, nd in enumerate(bip01_nodes):
        par = nd["parent"]
        if par is None:
            root_nodes.append(i)
        else:
            pidx = node_idx_by_name[par]
            gltf_nodes[pidx].setdefault("children", []).append(i)

    # Compute exact world matrices & inverseBindMatrices (column-major float32 in glTF!).
    world_mats = compute_bip01_world(bip01_nodes)
    joint_node_indices: list[int] = []
    ibms = np.zeros((len(BIP01_JOINTS), 16), dtype=np.float32)
    for k, jname in enumerate(BIP01_JOINTS):
        joint_node_indices.append(node_idx_by_name[jname])
        inv_w = np.linalg.inv(world_mats[jname])
        # glTF stores 4x4 matrices in column-major order.
        ibms[k] = inv_w.T.reshape(16).astype(np.float32)
    ibm_acc = bb.add_accessor(ibms, COMP_FLOAT, "MAT4")

    # 2. Materials, images, textures, samplers.
    images: list[dict[str, Any]] = []
    textures: list[dict[str, Any]] = []
    samplers: list[dict[str, Any]] = []
    materials: list[dict[str, Any]] = []

    def _add_png_tex(png_bytes: bytes) -> int:
        if not samplers:
            samplers.append({"magFilter": 9729, "minFilter": 9987, "wrapS": 10497, "wrapT": 10497})
        bv = bb.add_bytes(png_bytes)
        img_i = len(images)
        images.append({"bufferView": bv, "mimeType": "image/png"})
        tex_i = len(textures)
        textures.append({"sampler": 0, "source": img_i})
        return tex_i

    gltf_prims: list[dict[str, Any]] = []
    total_verts = 0
    total_tris = 0

    for pi, prim in enumerate(primitives):
        mat_cfg = prim.get("material") or {}
        pbr: dict[str, Any] = {
            "baseColorFactor": [float(x) for x in mat_cfg.get("base_color_factor", [1.0, 1.0, 1.0, 1.0])],
            "metallicFactor": float(mat_cfg.get("metallic", 0.0)),
            "roughnessFactor": float(mat_cfg.get("roughness", 0.55)),
        }
        if "base_png" in mat_cfg and mat_cfg["base_png"]:
            pbr["baseColorTexture"] = {"index": _add_png_tex(mat_cfg["base_png"])}
        if "orm_png" in mat_cfg and mat_cfg["orm_png"]:
            orm_tex = _add_png_tex(mat_cfg["orm_png"])
            pbr["metallicRoughnessTexture"] = {"index": orm_tex}
        gmat: dict[str, Any] = {
            "name": prim["name"],
            "pbrMetallicRoughness": pbr,
        }
        if "normal_png" in mat_cfg and mat_cfg["normal_png"]:
            gmat["normalTexture"] = {"index": _add_png_tex(mat_cfg["normal_png"]), "scale": 1.0}
        if "orm_png" in mat_cfg and mat_cfg["orm_png"]:
            gmat["occlusionTexture"] = {"index": pbr["metallicRoughnessTexture"]["index"], "strength": 1.0}
        alpha_mode = mat_cfg.get("alpha_mode", "OPAQUE")
        if alpha_mode != "OPAQUE":
            gmat["alphaMode"] = alpha_mode
            if alpha_mode == "MASK":
                gmat["alphaCutoff"] = float(mat_cfg.get("alpha_cutoff", 0.5))
        if mat_cfg.get("double_sided", False):
            gmat["doubleSided"] = True
        mat_idx = len(materials)
        materials.append(gmat)

        pos = np.ascontiguousarray(prim["positions"], dtype=np.float32)
        nrm = np.ascontiguousarray(prim["normals"], dtype=np.float32)
        uv = np.ascontiguousarray(prim["uvs"], dtype=np.float32)
        idx = np.ascontiguousarray(prim["indices"], dtype=np.uint32)
        jnt = np.ascontiguousarray(prim["joints"], dtype=np.uint8)
        wgt = np.ascontiguousarray(prim["weights"], dtype=np.float32)
        col = np.ascontiguousarray(prim["colors"], dtype=np.uint8)
        tan = prim.get("tangents")
        if tan is None:
            tan = compute_mikkt_like_tangents(pos, nrm, uv, idx)
        else:
            tan = np.ascontiguousarray(tan, dtype=np.float32)

        # Normalize vertex weights strictly to sum == 1.0.
        wsum = np.sum(wgt, axis=1, keepdims=True)
        bad = wsum[:, 0] < 1e-6
        if np.any(bad):
            jnt[bad] = np.array([0, 0, 0, 0], dtype=np.uint8)
            wgt[bad] = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
            wsum[bad] = 1.0
        wgt = (wgt / wsum).astype(np.float32)

        # Normalize normals strictly.
        nlen = np.linalg.norm(nrm, axis=1, keepdims=True)
        nrm = np.where(nlen > 1e-6, nrm / np.maximum(nlen, 1e-6), np.array([0.0, 1.0, 0.0], dtype=np.float32)).astype(np.float32)

        attrs: dict[str, int] = {
            "POSITION": bb.add_accessor(pos, COMP_FLOAT, "VEC3", target=ARRAY_BUFFER, include_bounds=True),
            "NORMAL": bb.add_accessor(nrm, COMP_FLOAT, "VEC3", target=ARRAY_BUFFER),
            "TANGENT": bb.add_accessor(tan, COMP_FLOAT, "VEC4", target=ARRAY_BUFFER),
            "TEXCOORD_0": bb.add_accessor(uv, COMP_FLOAT, "VEC2", target=ARRAY_BUFFER),
            "JOINTS_0": bb.add_accessor(jnt, COMP_UBYTE, "VEC4", target=ARRAY_BUFFER),
            "WEIGHTS_0": bb.add_accessor(wgt, COMP_FLOAT, "VEC4", target=ARRAY_BUFFER),
            "COLOR_0": bb.add_accessor(col, COMP_UBYTE, "VEC4", target=ARRAY_BUFFER, normalized=True),
        }

        if idx.size > 0 and int(np.max(idx)) < 65535:
            idx_acc = bb.add_accessor(idx.astype(np.uint16), COMP_USHORT, "SCALAR", target=ELEMENT_ARRAY_BUFFER)
        else:
            idx_acc = bb.add_accessor(idx, COMP_UINT, "SCALAR", target=ELEMENT_ARRAY_BUFFER)

        gprim: dict[str, Any] = {
            "attributes": attrs,
            "indices": idx_acc,
            "material": mat_idx,
            "mode": 4,
        }

        if morph_names:
            prim_morphs = prim.get("morphs")
            targets_json: list[dict[str, int]] = []
            nv = pos.shape[0]
            zero_v3 = np.zeros((nv, 3), dtype=np.float32)
            for mi in range(len(morph_names)):
                if prim_morphs is not None and mi < len(prim_morphs) and prim_morphs[mi] is not None:
                    dp, dn = prim_morphs[mi]
                    dp = np.ascontiguousarray(dp, dtype=np.float32)
                else:
                    dp, dn = zero_v3, None
                t_obj: dict[str, int] = {
                    "POSITION": bb.add_accessor(dp, COMP_FLOAT, "VEC3", target=ARRAY_BUFFER, include_bounds=True),
                }
                if dn is not None:
                    dn_arr = np.ascontiguousarray(dn, dtype=np.float32)
                    t_obj["NORMAL"] = bb.add_accessor(dn_arr, COMP_FLOAT, "VEC3", target=ARRAY_BUFFER)
                targets_json.append(t_obj)
            gprim["targets"] = targets_json

        gltf_prims.append(gprim)
        total_verts += int(pos.shape[0])
        total_tris += int(idx.size // 3)

    mesh_node_idx = len(gltf_nodes)
    gltf_nodes.append({"name": mesh_name, "mesh": 0, "skin": 0})
    root_nodes.append(mesh_node_idx)

    mesh_obj: dict[str, Any] = {
        "name": mesh_name,
        "primitives": gltf_prims,
    }
    if morph_names:
        mesh_obj["weights"] = [0.0] * len(morph_names)
        mesh_obj["extras"] = {"targetNames": list(morph_names)}

    bb._align4()
    bin_bytes = bytes(bb.buf)

    gltf: dict[str, Any] = {
        "asset": {
            "version": "2.0",
            "generator": "earth-online/scripts/blender-humans/glb_writer.py",
        },
        "scene": 0,
        "scenes": [{"name": "Scene", "nodes": root_nodes}],
        "nodes": gltf_nodes,
        "skins": [{
            "name": "Bip01Skin",
            "inverseBindMatrices": ibm_acc,
            "skeleton": node_idx_by_name["Bip01"],
            "joints": joint_node_indices,
        }],
        "meshes": [mesh_obj],
        "materials": materials,
        "accessors": bb.accessors,
        "bufferViews": bb.buffer_views,
        "buffers": [{"byteLength": len(bin_bytes)}],
    }
    if images:
        gltf["images"] = images
    if textures:
        gltf["textures"] = textures
    if samplers:
        gltf["samplers"] = samplers

    json_bytes = json.dumps(gltf, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
    pad_j = (4 - (len(json_bytes) & 3)) & 3
    json_bytes += b" " * pad_j

    total_len = 12 + 8 + len(json_bytes) + 8 + len(bin_bytes)
    header = struct.pack("<III", GLB_MAGIC, GLB_VERSION, total_len)
    j_hdr = struct.pack("<II", len(json_bytes), CHUNK_JSON)
    b_hdr = struct.pack("<II", len(bin_bytes), CHUNK_BIN)

    out_p = Path(out_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    with open(out_p, "wb") as f:
        f.write(header)
        f.write(j_hdr)
        f.write(json_bytes)
        f.write(b_hdr)
        f.write(bin_bytes)

    return {
        "path": str(out_p),
        "bytes": total_len,
        "vertices": total_verts,
        "triangles": total_tris,
        "primitives": len(gltf_prims),
        "morphs": len(morph_names),
    }
