"""Blender 5.3 Cycles physical SF late-afternoon sky + clouds, real SF urban horizon, camera replay, and photographic compositor.

Key Blender 5.3 verified properties:
- `ShaderNodeTexSky`: `sky_type = 'MULTIPLE_SCATTERING'` + procedural wispy SF marine-layer cirrus/stratocumulus clouds
- Real San Francisco urban continuation (`r = 114 m .. 620 m`) built strictly from the place's own `data_mode`
  (`city_records` -> lidar DEM + SF footprints + SF trees; `world_only` -> world DEM + MS ML buildings + OSM ways),
  completely eliminating flat grey world-end walls and horizon cliffs while keeping `street.glb` 100% untouched!
- `AgX` view transform + calibrated daylight exposure + subtle Blender 5.3 photographic compositor
  (micro-halation, natural lens softness, ~0.7% sensor grain, gentle optical vignette)
- Exact frame-by-frame replay of Stage 1 `camera_path.json` with LINEAR interpolation (Rule 5: ZERO smoothing!)
- Shared GPU / memory safety check (`engine10/quiet` + `eo-guard.py --status`)
"""

from __future__ import annotations

import gzip
import hashlib
import json
import math
import os
import re
import struct
import subprocess
import time
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

import bmesh
import bpy
import numpy as np
from mathutils import Euler, Vector

ENGINE10_QUIET = Path(os.environ.get("EO_STREET_QUIET", str(os.path.join(os.path.dirname(os.environ["EO_REPO_ROOT"]), "engine10", "quiet"))))
EO_GUARD = Path(os.environ.get("EO_STREET_GUARD", str(os.path.join(os.path.dirname(os.environ["EO_REPO_ROOT"]), "eo-critic", "tools", "eo-guard.py"))))
LOOK_REGION_PACK_PATH = Path(__file__).resolve().parents[1] / "config" / "region_pack.json"
REGION_PACK_PATH = Path(__file__).resolve().parents[2] / "config" / "region_pack.json"

# Process-wide caches so assembling multiple places never re-parses large gzipped city/world datasets
_HORIZON_CACHE: Dict[str, object] = {}


def _ancestor_pids() -> Set[int]:
    """Return this process PID plus its parent/ancestor PIDs so we never self-block."""
    pids = {os.getpid(), os.getppid()}
    try:
        out = subprocess.check_output(["ps", "-eo", "pid,ppid"], text=True, timeout=5)
        ppid_map = {}
        for line in out.splitlines()[1:]:
            parts = line.split()
            if len(parts) >= 2 and parts[0].isdigit() and parts[1].isdigit():
                ppid_map[int(parts[0])] = int(parts[1])
        cur = os.getppid()
        for _ in range(8):
            nxt = ppid_map.get(cur)
            if not nxt or nxt <= 1 or nxt in pids:
                break
            pids.add(nxt)
            cur = nxt
    except Exception:
        pass
    return pids


def find_active_gpu_processes() -> List[dict]:
    """Detect any OTHER live Blender Metal render or live `eo-app` GPU process on this host."""
    ignore_pids = _ancestor_pids()
    active: List[dict] = []
    try:
        out = subprocess.check_output(["ps", "-ewwo", "pid,pcpu,rss,args"], text=True, timeout=10)
    except Exception as e:
        return [{"pid": -1, "kind": "ps_error", "args": str(e)}]

    for line in out.splitlines()[1:]:
        parts = line.strip().split(None, 3)
        if len(parts) < 4 or not parts[0].isdigit():
            continue
        pid = int(parts[0])
        if pid in ignore_pids:
            continue
        pcpu, rss, cmd = parts[1], parts[2], parts[3]
        low = cmd.lower()
        if "blender-mcp" in low or "grep " in low:
            continue
        # Detect other Blender Stage 2 / Cycles GPU renders (ignore CPU-only, assemble-only, or bundled python3)
        is_blender_bin = ("/contents/macos/blender" in low) or bool(
            re.match(r"^(?:nice\s+-n\s+\d+\s+)?(?:\S*/)?blender(?:\s|$)", low)
        )
        if is_blender_bin:
            is_cpu_only = ("--device cpu" in low) or ("--cycles-device cpu" in low) or ("--mode assemble" in low)
            if not is_cpu_only:
                active.append({"pid": pid, "pcpu": pcpu, "rss_kb": rss, "kind": "blender_gpu", "args": cmd[:240]})
            continue
        # Detect live `build_treads.py` / `bake_treads.py` GPU baking orchestration
        if "build_treads.py" in low or "bake_treads.py" in low:
            active.append({"pid": pid, "pcpu": pcpu, "rss_kb": rss, "kind": "build_treads", "args": cmd[:240]})
            continue
        # Detect live `eo-app` game binary (exclude cargo build/test flags like `-p eo-app`)
        if re.search(r"(?:^|/)eo-app(?:\s|$)", cmd) and "-p eo-app" not in low and "cargo" not in low:
            active.append({"pid": pid, "pcpu": pcpu, "rss_kb": rss, "kind": "eo-app", "args": cmd[:240]})
    return active


def check_shared_gpu_safe(wait: bool = False, max_wait_s: int = 300, poll_s: float = 20.0) -> dict:
    """Section (d) Shared GPU Pre-Flight: check `engine10/quiet`, `eo-guard.py --status` == `state ok`
    AND `eo-app: 0 running`, and zero other active Blender GPU / `eo-app` / `build_treads` processes.
    Never kills another process."""
    t0 = time.time()
    while True:
        quiet_active = ENGINE10_QUIET.exists()
        guard_txt = ""
        guard_ok = True
        if EO_GUARD.is_file():
            try:
                out = subprocess.check_output(["python3", str(EO_GUARD), "--status"], text=True, timeout=10)
                guard_txt = out.strip()
                low = guard_txt.lower()
                if ("state ok" not in low) or ("eo-app: 0 running" not in low):
                    guard_ok = False
            except Exception as e:
                guard_txt = f"eo-guard check error: {e}"
                guard_ok = False
        active_procs = find_active_gpu_processes()
        if not quiet_active and guard_ok and not active_procs:
            return {
                "gpu_safe": True,
                "quiet_active": False,
                "guard_ok": True,
                "guard_status": guard_txt,
                "active_gpu_procs": [],
            }
        if not wait or (time.time() - t0) >= max_wait_s:
            return {
                "gpu_safe": False,
                "quiet_active": quiet_active,
                "guard_ok": guard_ok,
                "guard_status": guard_txt,
                "active_gpu_procs": active_procs,
            }
        time.sleep(poll_s)


def setup_sf_late_afternoon_world(
    scene: bpy.types.Scene,
    sun_elevation_deg: float = 32.5,
    sun_azimuth_deg: float = 244.0,
    air_density: float = 0.92,
    ozone_density: float = 1.45,
    altitude_m: float = 45.0,
    bg_strength: float = 0.96,
) -> bpy.types.World:
    """Configure Blender 5.3 physical MULTIPLE_SCATTERING Nishita sky with realistic SF marine-layer clouds."""
    world = scene.world
    if world is None:
        world = bpy.data.worlds.new("SF_Late_Afternoon_World")
        scene.world = world
    if not world.use_nodes:
        world.use_nodes = True
    nt = world.node_tree
    nt.nodes.clear()

    out = nt.nodes.new("ShaderNodeOutputWorld")
    out.location = (1280, 0)

    # Physical Nishita sky driving direct sun + clean sky lighting
    sky = nt.nodes.new("ShaderNodeTexSky")
    sky.location = (-600, 260)
    sky.sky_type = "MULTIPLE_SCATTERING"
    sky.sun_disc = True
    sky.sun_size = math.radians(0.68)
    sky.sun_intensity = 1.0
    sky.sun_elevation = math.radians(sun_elevation_deg)
    sky.sun_rotation = math.radians(sun_azimuth_deg)
    sky.altitude = altitude_m
    sky.air_density = air_density
    sky.ozone_density = ozone_density

    # ---- Procedural San Francisco marine-layer cirrus + broken coastal stratocumulus clouds ----
    tc = nt.nodes.new("ShaderNodeTexCoord")
    tc.location = (-1600, -260)
    sep = nt.nodes.new("ShaderNodeSeparateXYZ")
    sep.location = (-1360, -260)
    nt.links.new(tc.outputs["Generated"], sep.inputs["Vector"])

    # Project sky ray direction onto a curved virtual cloud dome: (x / (z + 0.16), y / (z + 0.16))
    z_clamped = nt.nodes.new("ShaderNodeMath")
    z_clamped.operation = "MAXIMUM"
    z_clamped.inputs[1].default_value = 0.015
    z_clamped.location = (-1140, -340)
    nt.links.new(sep.outputs["Z"], z_clamped.inputs[0])

    z_denom = nt.nodes.new("ShaderNodeMath")
    z_denom.operation = "ADD"
    z_denom.inputs[1].default_value = 0.16
    z_denom.location = (-940, -340)
    nt.links.new(z_clamped.outputs["Value"], z_denom.inputs[0])

    u_div = nt.nodes.new("ShaderNodeMath")
    u_div.operation = "DIVIDE"
    u_div.location = (-740, -180)
    nt.links.new(sep.outputs["X"], u_div.inputs[0])
    nt.links.new(z_denom.outputs["Value"], u_div.inputs[1])

    v_div = nt.nodes.new("ShaderNodeMath")
    v_div.operation = "DIVIDE"
    v_div.location = (-740, -360)
    nt.links.new(sep.outputs["Y"], v_div.inputs[0])
    nt.links.new(z_denom.outputs["Value"], v_div.inputs[1])

    comb = nt.nodes.new("ShaderNodeCombineXYZ")
    comb.location = (-520, -260)
    nt.links.new(u_div.outputs["Value"], comb.inputs["X"])
    nt.links.new(v_div.outputs["Value"], comb.inputs["Y"])
    comb.inputs["Z"].default_value = 0.0

    # Domain warp for organic Pacific wind-sheared cirrus & soft stratocumulus wisps
    mp_wind = nt.nodes.new("ShaderNodeMapping")
    mp_wind.inputs["Scale"].default_value = (0.32, 0.72, 1.0)
    mp_wind.inputs["Rotation"].default_value = (0.0, 0.0, 0.35)
    mp_wind.location = (-320, -260)
    nt.links.new(comb.outputs["Vector"], mp_wind.inputs["Vector"])

    n_warp = nt.nodes.new("ShaderNodeTexNoise")
    n_warp.inputs["Scale"].default_value = 0.55
    n_warp.inputs["Detail"].default_value = 5.0
    n_warp.inputs["Roughness"].default_value = 0.62
    n_warp.location = (-100, -480)
    nt.links.new(mp_wind.outputs["Vector"], n_warp.inputs["Vector"])

    warp_mix = nt.nodes.new("ShaderNodeMix")
    warp_mix.data_type = "VECTOR"
    warp_mix.inputs["Factor"].default_value = 0.28
    warp_mix.location = (120, -320)
    nt.links.new(mp_wind.outputs["Vector"], warp_mix.inputs["A"])
    nt.links.new(n_warp.outputs["Color"], warp_mix.inputs["B"])

    # Primary soft coastal stratocumulus layer
    n_cum = nt.nodes.new("ShaderNodeTexNoise")
    n_cum.inputs["Scale"].default_value = 0.68
    n_cum.inputs["Detail"].default_value = 9.0
    n_cum.inputs["Roughness"].default_value = 0.64
    n_cum.location = (320, -220)
    nt.links.new(warp_mix.outputs["Result"], n_cum.inputs["Vector"])

    # Secondary subtle soft cirrus wisps (gentle aspect so sky never shows streaky diagonal bands!)
    mp_cir = nt.nodes.new("ShaderNodeMapping")
    mp_cir.inputs["Scale"].default_value = (0.55, 1.15, 1.0)
    mp_cir.inputs["Rotation"].default_value = (0.0, 0.0, -0.22)
    mp_cir.location = (120, -540)
    nt.links.new(warp_mix.outputs["Result"], mp_cir.inputs["Vector"])

    n_cir = nt.nodes.new("ShaderNodeTexNoise")
    n_cir.inputs["Scale"].default_value = 0.95
    n_cir.inputs["Detail"].default_value = 8.0
    n_cir.inputs["Roughness"].default_value = 0.70
    n_cir.location = (320, -540)
    nt.links.new(mp_cir.outputs["Vector"], n_cir.inputs["Vector"])

    cum_mask = nt.nodes.new("ShaderNodeMapRange")
    cum_mask.clamp = True
    cum_mask.inputs["From Min"].default_value = 0.53
    cum_mask.inputs["From Max"].default_value = 0.72
    cum_mask.inputs["To Min"].default_value = 0.0
    cum_mask.inputs["To Max"].default_value = 0.46
    cum_mask.location = (540, -220)
    nt.links.new(n_cum.outputs["Fac"], cum_mask.inputs["Value"])

    cir_mask = nt.nodes.new("ShaderNodeMapRange")
    cir_mask.clamp = True
    cir_mask.inputs["From Min"].default_value = 0.56
    cir_mask.inputs["From Max"].default_value = 0.78
    cir_mask.inputs["To Min"].default_value = 0.0
    cir_mask.inputs["To Max"].default_value = 0.16
    cir_mask.location = (540, -480)
    nt.links.new(n_cir.outputs["Fac"], cir_mask.inputs["Value"])

    cloud_raw = nt.nodes.new("ShaderNodeMath")
    cloud_raw.operation = "MAXIMUM"
    cloud_raw.use_clamp = True
    cloud_raw.location = (740, -320)
    nt.links.new(cum_mask.outputs["Result"], cloud_raw.inputs[0])
    nt.links.new(cir_mask.outputs["Result"], cloud_raw.inputs[1])

    # Visible right down into the real eye-level SF sky strip (dz=0.015..0.095 -> 1..6 deg above horizon!)
    hor_fade = nt.nodes.new("ShaderNodeMapRange")
    hor_fade.clamp = True
    hor_fade.inputs["From Min"].default_value = 0.015
    hor_fade.inputs["From Max"].default_value = 0.095
    hor_fade.inputs["To Min"].default_value = 0.0
    hor_fade.inputs["To Max"].default_value = 1.0
    hor_fade.location = (540, -720)
    nt.links.new(sep.outputs["Z"], hor_fade.inputs["Value"])

    cloud_fac = nt.nodes.new("ShaderNodeMath")
    cloud_fac.operation = "MULTIPLY"
    cloud_fac.use_clamp = True
    cloud_fac.location = (920, -360)
    nt.links.new(cloud_raw.outputs["Value"], cloud_fac.inputs[0])
    nt.links.new(hor_fade.outputs["Result"], cloud_fac.inputs[1])

    # Derive sunlit cloud luminance directly from the Nishita sky's own physical radiance scale!
    # Sunlit marine cloud puffs (~1.85x sky white) vs cool shaded coastal cloud bellies (~0.86x sky)
    cloud_bright = nt.nodes.new("ShaderNodeHueSaturation")
    cloud_bright.inputs["Saturation"].default_value = 0.08
    cloud_bright.inputs["Value"].default_value = 1.85
    cloud_bright.location = (100, 120)
    nt.links.new(sky.outputs["Color"], cloud_bright.inputs["Color"])

    cloud_belly = nt.nodes.new("ShaderNodeHueSaturation")
    cloud_belly.inputs["Saturation"].default_value = 0.24
    cloud_belly.inputs["Value"].default_value = 0.86
    cloud_belly.location = (100, -40)
    nt.links.new(sky.outputs["Color"], cloud_belly.inputs["Color"])

    belly_fac = nt.nodes.new("ShaderNodeMapRange")
    belly_fac.clamp = True
    belly_fac.inputs["From Min"].default_value = 0.50
    belly_fac.inputs["From Max"].default_value = 0.68
    belly_fac.inputs["To Min"].default_value = 0.0
    belly_fac.inputs["To Max"].default_value = 0.48
    belly_fac.location = (320, 40)
    nt.links.new(n_cum.outputs["Fac"], belly_fac.inputs["Value"])

    cloud_col = nt.nodes.new("ShaderNodeMix")
    cloud_col.data_type = "RGBA"
    cloud_col.blend_type = "MIX"
    cloud_col.clamp_factor = True
    cloud_col.location = (540, 100)
    nt.links.new(belly_fac.outputs["Result"], cloud_col.inputs["Factor"])
    nt.links.new(cloud_bright.outputs["Color"], cloud_col.inputs["A"])
    nt.links.new(cloud_belly.outputs["Color"], cloud_col.inputs["B"])

    sky_with_clouds = nt.nodes.new("ShaderNodeMix")
    sky_with_clouds.data_type = "RGBA"
    sky_with_clouds.blend_type = "MIX"
    sky_with_clouds.clamp_factor = True
    sky_with_clouds.location = (760, 220)
    nt.links.new(cloud_fac.outputs["Value"], sky_with_clouds.inputs["Factor"])
    nt.links.new(sky.outputs["Color"], sky_with_clouds.inputs["A"])
    nt.links.new(cloud_col.outputs["Result"], sky_with_clouds.inputs["B"])

    # Soft coastal marine horizon haze band (dz=0.0..0.075): blends sky bottom cleanly into distant SF bay mist
    # while preserving real coastal blue sky & Top-to-Horizon saturation gradient above buildings (#137 M6_Sky!)
    marine_band = nt.nodes.new("ShaderNodeMapRange")
    marine_band.clamp = True
    marine_band.inputs["From Min"].default_value = 0.0
    marine_band.inputs["From Max"].default_value = 0.065
    marine_band.inputs["To Min"].default_value = 0.14
    marine_band.inputs["To Max"].default_value = 0.0
    marine_band.location = (540, -900)
    nt.links.new(sep.outputs["Z"], marine_band.inputs["Value"])

    marine_mist = nt.nodes.new("ShaderNodeMix")
    marine_mist.data_type = "RGBA"
    marine_mist.blend_type = "MIX"
    marine_mist.clamp_factor = True
    marine_mist.location = (860, 120)
    nt.links.new(marine_band.outputs["Result"], marine_mist.inputs["Factor"])
    nt.links.new(sky_with_clouds.outputs["Result"], marine_mist.inputs["A"])
    marine_mist.inputs["B"].default_value = (1.35, 1.56, 1.85, 1.0)

    # Photometry #228 M2/M4 final micro-nudge: desaturate ONLY the Cycles GI sky dome (`bg_lit`) via HueSaturation(Sat=0.58)
    # so even deep shadow pockets drop into real SF 1.05..1.18 while camera-visible `bg_vis` stays crisp California azure blue!
    gi_desat = nt.nodes.new("ShaderNodeHueSaturation")
    gi_desat.inputs["Saturation"].default_value = 0.58
    gi_desat.inputs["Value"].default_value = 1.0
    gi_desat.location = (740, 340)
    nt.links.new(sky.outputs["Color"], gi_desat.inputs["Color"])

    bg_lit = nt.nodes.new("ShaderNodeBackground")
    bg_lit.inputs["Strength"].default_value = bg_strength
    bg_lit.location = (960, 320)
    nt.links.new(gi_desat.outputs["Color"], bg_lit.inputs["Color"])

    bg_vis = nt.nodes.new("ShaderNodeBackground")
    bg_vis.inputs["Strength"].default_value = bg_strength
    bg_vis.location = (960, 120)
    nt.links.new(marine_mist.outputs["Result"], bg_vis.inputs["Color"])

    lp = nt.nodes.new("ShaderNodeLightPath")
    lp.location = (740, 460)
    vis_ray = nt.nodes.new("ShaderNodeMath")
    vis_ray.operation = "MAXIMUM"
    vis_ray.use_clamp = True
    vis_ray.location = (960, 480)
    nt.links.new(lp.outputs["Is Camera Ray"], vis_ray.inputs[0])
    nt.links.new(lp.outputs["Is Glossy Ray"], vis_ray.inputs[1])

    mix_bg = nt.nodes.new("ShaderNodeMixShader")
    mix_bg.location = (1120, 180)
    nt.links.new(vis_ray.outputs["Value"], mix_bg.inputs["Fac"])
    nt.links.new(bg_lit.outputs["Background"], mix_bg.inputs[1])
    nt.links.new(bg_vis.outputs["Background"], mix_bg.inputs[2])
    nt.links.new(mix_bg.outputs["Shader"], out.inputs["Surface"])
    return world


# ---------------------------------------------------------------------------
# REAL SAN FRANCISCO URBAN HORIZON (r = 114 m .. 620 m, strictly mode-isolated!)
# ---------------------------------------------------------------------------

_FALLBACK_REPO_ROOTS = (
    Path(os.environ["EO_REPO_ROOT"]),
)


def _resolve_pack_paths(pack: dict) -> dict:
    """Re-root any stale worktree paths in `region_pack.json` against live local earth-online clones."""
    def _fix(val):
        if isinstance(val, dict):
            return {k: _fix(v) for k, v in val.items()}
        if isinstance(val, list):
            return [_fix(v) for v in val]
        if isinstance(val, str) and "/public/" in val and not Path(val).exists():
            suffix = val.split("/public/", 1)[1]
            for root in _FALLBACK_REPO_ROOTS:
                cand = root / "public" / suffix
                if cand.exists():
                    return str(cand)
        return val
    return _fix(pack)


def _load_region_pack() -> Optional[dict]:
    if "pack" not in _HORIZON_CACHE:
        for cand in (LOOK_REGION_PACK_PATH, REGION_PACK_PATH):
            if cand.is_file():
                _HORIZON_CACHE["pack"] = _resolve_pack_paths(json.loads(cand.read_text()))
                break
        else:
            _HORIZON_CACHE["pack"] = None
    return _HORIZON_CACHE["pack"]


def _load_dem(pack: dict, data_mode: str) -> Tuple[float, float, float, np.ndarray]:
    key = f"dem_{data_mode}"
    if key in _HORIZON_CACHE:
        return _HORIZON_CACHE[key]
    if data_mode == "city_records":
        p = pack["city_records"]["elevation_eoel_gz"]
        b = gzip.open(p, "rb").read()
        assert b[:4] == b"EOEL"
        hlen = struct.unpack("<I", b[4:8])[0]
        meta = json.loads(b[8 : 8 + hlen])
        n = meta["width"] * meta["height"]
        raw = np.frombuffer(b, "<i2", n, 8 + hlen).reshape(meta["height"], meta["width"]).astype(np.int64)
        nd = raw == meta["nodata"]
        raw = np.where(nd, 0, raw)
        grid = np.cumsum(raw, axis=1) / 100.0
        grid[nd] = np.nan
        if np.isnan(grid).any():
            med = float(np.nanmedian(grid))
            grid = np.where(np.isnan(grid), med, grid)
        x0 = float(meta["originX"]) + float(meta["cellSize"]) * 0.5
        z0 = float(meta["originZ"]) + float(meta["cellSize"]) * 0.5
        cs = float(meta["cellSize"])
        res = (x0, z0, cs, grid)
    else:
        meta = json.loads(Path(pack["world_only"]["world_dem_meta_json"]).read_text())
        grid = np.fromfile(pack["world_only"]["world_dem_f32"], dtype="<f4").reshape(meta["h"], meta["w"]).astype(np.float64)
        med = float(np.nanmedian(grid))
        grid = np.where(np.isfinite(grid), grid, med)
        res = (float(meta["x0"]), float(meta["z0"]), float(meta["c"]), grid)
    _HORIZON_CACHE[key] = res
    return res


def _sample_dem(dem: Tuple[float, float, float, np.ndarray], cx: float, cz: float, z_ref: float, lx: np.ndarray, ly: np.ndarray) -> np.ndarray:
    x0, z0, cs, grid = dem
    gx = lx + cx
    gz = cz - ly
    fx = (gx - x0) / cs
    fz = (gz - z0) / cs
    i = np.clip(np.floor(fx).astype(np.int64), 0, grid.shape[1] - 2)
    j = np.clip(np.floor(fz).astype(np.int64), 0, grid.shape[0] - 2)
    u = np.clip(fx - i, 0.0, 1.0)
    v = np.clip(fz - j, 0.0, 1.0)
    val = (
        grid[j, i] * (1.0 - u) * (1.0 - v)
        + grid[j, i + 1] * u * (1.0 - v)
        + grid[j + 1, i] * (1.0 - u) * v
        + grid[j + 1, i + 1] * u * v
    )
    return val - z_ref


def _load_distant_buildings_source(pack: dict, data_mode: str) -> List[Tuple[float, float, float, List[Tuple[float, float]]]]:
    """Return cached list of `(gx_centroid, gz_centroid, height_m, ring_gxz)` strictly for `data_mode`."""
    key = f"bldgs_{data_mode}"
    if key in _HORIZON_CACHE:
        return _HORIZON_CACHE[key]

    proj = pack["projection"]
    out: List[Tuple[float, float, float, List[Tuple[float, float]]]] = []

    if data_mode == "city_records":
        cfg = pack["city_records"]
        sdx, sdz = pack["crs_shifts_xz_m"][cfg["city_footprints_shift"]]
        b_rec = json.load(gzip.open(cfg["building_records_gz"], "rt")).get("records", {})
        fp_raw = json.load(gzip.open(cfg["city_footprints_gz"], "rt")).get("detailBuildings", [])
        for b in fp_raw:
            pts = b.get("points", [])
            if len(pts) < 6:
                continue
            ring = [(float(pts[i]) + sdx, float(pts[i + 1]) + sdz) for i in range(0, len(pts), 2)]
            if len(ring) >= 2 and ring[0] == ring[-1]:
                ring = ring[:-1]
            if len(ring) < 3:
                continue
            gxc = sum(p[0] for p in ring) / len(ring)
            gzc = sum(p[1] for p in ring) / len(ring)
            bid = str(b.get("id", ""))
            rec = b_rec.get(bid, {})
            h_m = 9.5
            if isinstance(rec, dict) and isinstance(rec.get("lidar"), dict):
                lh = rec["lidar"]
                for k in ("heightM", "p90M", "height"):
                    if isinstance(lh.get(k), (int, float)) and lh[k] > 2.5:
                        h_m = float(max(3.5, min(140.0, lh[k])))
                        break
            elif isinstance(b.get("height"), (int, float)) and b["height"] > 2.5:
                h_m = float(max(3.5, min(140.0, b["height"])))
            out.append((gxc, gzc, h_m, ring))
    else:
        cfg = pack["world_only"]
        ms_raw = json.loads(Path(cfg["world_buildings_json"]).read_text())
        clon, clat = float(proj["center_lon"]), float(proj["center_lat"])
        mlon, mlat = float(proj["meters_per_deg_lon"]), float(proj["meters_per_deg_lat"])
        for h_est, ring_ll in ms_raw:
            if len(ring_ll) < 4:
                continue
            ring = [((float(p[0]) - clon) * mlon, (clat - float(p[1])) * mlat) for p in ring_ll]
            if len(ring) >= 2 and abs(ring[0][0] - ring[-1][0]) < 1e-4 and abs(ring[0][1] - ring[-1][1]) < 1e-4:
                ring = ring[:-1]
            if len(ring) < 3:
                continue
            gxc = sum(p[0] for p in ring) / len(ring)
            gzc = sum(p[1] for p in ring) / len(ring)
            h_m = float(max(4.5, min(90.0, h_est))) if isinstance(h_est, (int, float)) and h_est > 2.5 else 9.0
            out.append((gxc, gzc, h_m, ring))

    _HORIZON_CACHE[key] = out
    return out


def _load_distant_osm_ways(pack: dict) -> List[List[Tuple[float, float]]]:
    if "osm_ways" not in _HORIZON_CACHE:
        cfg = pack["world_only"]
        raw = json.loads(Path(cfg["osm_ways_json"]).read_text()).get("ways", [])
        ways = []
        for w in raw:
            hw = str((w.get("tags") or {}).get("highway", ""))
            if hw not in ("residential", "tertiary", "secondary", "primary", "unclassified"):
                continue
            pts = w.get("pts", [])
            if len(pts) >= 2:
                ways.append([(float(p[0]), float(p[1])) for p in pts])
        _HORIZON_CACHE["osm_ways"] = ways
    return _HORIZON_CACHE["osm_ways"]


def _load_city_trees_xz(pack: dict) -> Tuple[np.ndarray, np.ndarray]:
    if "city_trees_xz" not in _HORIZON_CACHE:
        cfg = pack["city_records"]
        tr = json.load(gzip.open(cfg["trees_gz"], "rt"))
        sc = float((tr.get("meta") or {}).get("xyScale") or 0.1)
        tx = np.asarray(tr["x"], dtype=np.float64) * sc
        tz = np.asarray(tr["z"], dtype=np.float64) * sc
        _HORIZON_CACHE["city_trees_xz"] = (tx, tz)
    return _HORIZON_CACHE["city_trees_xz"]


def apply_coastal_aerial_haze(
    nt: bpy.types.NodeTree,
    bsdf_out,
    out_node: bpy.types.Node,
    dist_start: float = 160.0,
    dist_end: float = 580.0,
    haze_min: float = 0.04,
    haze_max: float = 0.44,
    haze_color: Tuple[float, float, float] = (0.58, 0.67, 0.78),
    haze_strength: float = 1.50,
    loc_x: int = 980,
):
    """Apply physical Camera/Glossy-ray-only SF coastal aerial in-scattering haze.

    Gating on `Is Camera Ray | Is Glossy Ray` prevents distant horizon buildings/terrain from
    polluting scene GI diffuse bounce light while smoothly lifting distant silhouettes into pale
    cool-cream Pacific marine haze (eliminating both dark-charcoal cubes and horizon cliffs!).
    """
    cam = nt.nodes.new("ShaderNodeCameraData")
    cam.location = (loc_x - 640, -340)

    # Smooth eased aerial optical depth over [dist_start, dist_end]
    haze_lin = nt.nodes.new("ShaderNodeMapRange")
    haze_lin.interpolation_type = "SMOOTHSTEP"
    haze_lin.clamp = True
    haze_lin.inputs["From Min"].default_value = dist_start
    haze_lin.inputs["From Max"].default_value = dist_end
    haze_lin.inputs["To Min"].default_value = haze_min
    haze_lin.inputs["To Max"].default_value = haze_max
    haze_lin.location = (loc_x - 420, -340)
    nt.links.new(cam.outputs["View Z Depth"], haze_lin.inputs["Value"])

    # Gate strictly on Camera or Glossy rays so distant horizon NEVER emits GI light onto foreground streets!
    lp = nt.nodes.new("ShaderNodeLightPath")
    lp.location = (loc_x - 640, -560)
    vis = nt.nodes.new("ShaderNodeMath")
    vis.operation = "MAXIMUM"
    vis.use_clamp = True
    vis.location = (loc_x - 420, -560)
    nt.links.new(lp.outputs["Is Camera Ray"], vis.inputs[0])
    nt.links.new(lp.outputs["Is Glossy Ray"], vis.inputs[1])

    haze_fac = nt.nodes.new("ShaderNodeMath")
    haze_fac.operation = "MULTIPLY"
    haze_fac.use_clamp = True
    haze_fac.location = (loc_x - 180, -360)
    nt.links.new(haze_lin.outputs["Result"], haze_fac.inputs[0])
    nt.links.new(vis.outputs["Value"], haze_fac.inputs[1])

    em_haze = nt.nodes.new("ShaderNodeEmission")
    em_haze.inputs["Color"].default_value = (*haze_color, 1.0)
    em_haze.inputs["Strength"].default_value = haze_strength
    em_haze.location = (loc_x - 180, -180)

    mix_sh = nt.nodes.new("ShaderNodeMixShader")
    mix_sh.location = (loc_x + 80, 0)
    nt.links.new(haze_fac.outputs["Value"], mix_sh.inputs["Fac"])
    nt.links.new(bsdf_out, mix_sh.inputs[1])
    nt.links.new(em_haze.outputs["Emission"], mix_sh.inputs[2])
    nt.links.new(mix_sh.outputs["Shader"], out_node.inputs["Surface"])


def _build_distant_terrain_material(edge_radius=0., edge_material=None) -> bpy.types.Material:
    if edge_material is not None:
        mat = edge_material.copy()
        mat.name = "mat_distant_sf_terrain"
        nt=mat.node_tree
        out=next(n for n in nt.nodes if n.type=="OUTPUT_MATERIAL")
        earth=out.inputs["Surface"].links[0].from_socket
    else:
        mat = bpy.data.materials.new("mat_distant_sf_terrain")
        mat.use_nodes = True
        nt = mat.node_tree
        nt.nodes.clear()
        out = nt.nodes.new("ShaderNodeOutputMaterial")
    out.location = (1280, 0)
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.location = (760, 0)
    bsdf.inputs["Metallic"].default_value = 0.0
    bsdf.inputs["Roughness"].default_value = 0.94
    bsdf.inputs["Specular IOR Level"].default_value = 0.18

    geo = nt.nodes.new("ShaderNodeNewGeometry")
    geo.location = (-900, 120)

    # Rich SF coastal hillside patchwork: eucalyptus/chaparral olive-green, dry summer hillside grass, & urban streets
    n_urb = nt.nodes.new("ShaderNodeTexNoise")
    n_urb.inputs["Scale"].default_value = 0.022
    n_urb.inputs["Detail"].default_value = 7.0
    n_urb.inputs["Roughness"].default_value = 0.68
    n_urb.location = (-600, 260)
    nt.links.new(geo.outputs["Position"], n_urb.inputs["Vector"])

    n_chap = nt.nodes.new("ShaderNodeTexNoise")
    n_chap.inputs["Scale"].default_value = 0.14
    n_chap.inputs["Detail"].default_value = 9.0
    n_chap.inputs["Roughness"].default_value = 0.74
    n_chap.location = (-600, -260)
    nt.links.new(geo.outputs["Position"], n_chap.inputs["Vector"])

    n_grid = nt.nodes.new("ShaderNodeTexVoronoi")
    n_grid.distance = "MANHATTAN"
    n_grid.inputs["Scale"].default_value = 0.028
    n_grid.inputs["Randomness"].default_value = 0.22
    n_grid.location = (-600, -40)
    nt.links.new(geo.outputs["Position"], n_grid.inputs["Vector"])

    mix_g = nt.nodes.new("ShaderNodeMix")
    mix_g.data_type = "RGBA"
    mix_g.inputs["A"].default_value = (0.055, 0.078, 0.042, 1.0)  # deep coastal eucalyptus/chaparral olive
    mix_g.inputs["B"].default_value = (0.115, 0.105, 0.072, 1.0)  # dry California coastal hillside grass/earth
    mix_g.location = (-260, 220)
    nt.links.new(n_urb.outputs["Fac"], mix_g.inputs["Factor"])

    # Mix subtle urban roof/street-grid tonal breakup + chaparral clumping
    mix_u = nt.nodes.new("ShaderNodeMix")
    mix_u.data_type = "RGBA"
    mix_u.location = (0, 220)
    nt.links.new(mix_g.outputs["Result"], mix_u.inputs["A"])
    grid_fac = nt.nodes.new("ShaderNodeMapRange")
    grid_fac.clamp = True
    grid_fac.inputs["From Min"].default_value = 0.35
    grid_fac.inputs["From Max"].default_value = 0.90
    grid_fac.inputs["To Min"].default_value = 0.0
    grid_fac.inputs["To Max"].default_value = 0.32
    grid_fac.location = (-260, -40)
    nt.links.new(n_grid.outputs["Distance"], grid_fac.inputs["Value"])
    nt.links.new(grid_fac.outputs["Result"], mix_u.inputs["Factor"])
    mix_u.inputs["B"].default_value = (0.11, 0.112, 0.115, 1.0)

    # High-freq chaparral tonal modulation so hillsides never read as smooth clay!
    chap_mod = nt.nodes.new("ShaderNodeMapRange")
    chap_mod.clamp = True
    chap_mod.inputs["From Min"].default_value = 0.25
    chap_mod.inputs["From Max"].default_value = 0.78
    chap_mod.inputs["To Min"].default_value = 0.72
    chap_mod.inputs["To Max"].default_value = 1.24
    chap_mod.location = (-260, -260)
    nt.links.new(n_chap.outputs["Fac"], chap_mod.inputs["Value"])

    mix_mod = nt.nodes.new("ShaderNodeMix")
    mix_mod.data_type = "RGBA"
    mix_mod.blend_type = "MULTIPLY"
    mix_mod.inputs["Factor"].default_value = 1.0
    mix_mod.location = (280, 180)
    nt.links.new(mix_u.outputs["Result"], mix_mod.inputs["A"])
    nt.links.new(chap_mod.outputs["Result"], mix_mod.inputs["B"])
    nt.links.new(mix_mod.outputs["Result"], bsdf.inputs["Base Color"])

    bmp = nt.nodes.new("ShaderNodeBump")
    bmp.inputs["Strength"].default_value = 0.55
    bmp.inputs["Distance"].default_value = 0.80
    bmp.location = (440, -220)
    nt.links.new(n_chap.outputs["Fac"], bmp.inputs["Height"])
    nt.links.new(bmp.outputs["Normal"], bsdf.inputs["Normal"])

    apply_coastal_aerial_haze(
        nt, bsdf.outputs["BSDF"], out,
        dist_start=185.0, dist_end=620.0, haze_min=0.03, haze_max=0.45, haze_strength=1.55, loc_x=1040,
    )
    bsdf.name="Horizon ground"
    if edge_material is not None:
        # Extend the same scanned soil across the DEM seam, fading to the
        # lower-frequency regional cover outside the detailed patch.
        far=out.inputs["Surface"].links[0].from_socket
        xy=nt.nodes.new("ShaderNodeVectorMath")
        xy.operation="MULTIPLY"
        nt.links.new(geo.outputs["Position"],xy.inputs[0])
        xy.inputs[1].default_value=(1.,1.,0.)
        radial=nt.nodes.new("ShaderNodeVectorMath")
        radial.operation="LENGTH"
        nt.links.new(xy.outputs["Vector"],radial.inputs[0])
        fade=nt.nodes.new("ShaderNodeMapRange")
        fade.interpolation_type="SMOOTHERSTEP"
        fade.clamp=True
        nt.links.new(radial.outputs["Value"],fade.inputs[0])
        fade.inputs[1].default_value=edge_radius+2.
        fade.inputs[2].default_value=edge_radius+65.
        mix=nt.nodes.new("ShaderNodeMixShader")
        nt.links.new(fade.outputs[0],mix.inputs[0])
        nt.links.new(earth,mix.inputs[1])
        nt.links.new(far,mix.inputs[2])
        nt.links.new(mix.outputs[0],out.inputs["Surface"])
    return mat


def _shade_measured_sea(mesh, origin, bathymetry, outer_radius):
    """Switch only measured open water on the final, road-clipped mesh."""
    from modules.horizon_join import marine_faces

    vertices = np.empty((len(mesh.vertices), 3), np.float32)
    triangles = np.empty((len(mesh.polygons), 3), np.int32)
    materials = np.empty(len(mesh.polygons), np.int32)
    mesh.vertices.foreach_get("co", vertices.ravel())
    mesh.loops.foreach_get("vertex_index", triangles.ravel())
    mesh.polygons.foreach_get("material_index", materials)
    sea = marine_faces(vertices, triangles, materials, origin, bathymetry)
    count = int(sea.sum())
    if not count:
        return 0

    # Face data avoids interpolating the coastline across adjacent land and
    # keeps the material indices used by the native horizon export intact.
    mask = mesh.attributes.new("eo_measured_sea", "FLOAT", "FACE")
    mask.data.foreach_set("value", sea.astype(np.float32))
    mesh.update()

    nt = mesh.materials[0].node_tree
    out = next(n for n in nt.nodes if n.type == "OUTPUT_MATERIAL")
    ground = out.inputs["Surface"].links[0].from_socket
    flag = nt.nodes.new("ShaderNodeAttribute")
    flag.attribute_name = mask.name
    water = nt.nodes.new("ShaderNodeBsdfPrincipled")
    water.name = "Measured open water"
    water.inputs["Base Color"].default_value = (0.023, 0.079, 0.105, 1.0)
    water.inputs["IOR"].default_value = 1.333
    water.inputs["Roughness"].default_value = 0.26
    water.inputs["Specular IOR Level"].default_value = 0.5
    # Use the flat sea-plane normal even where the neighbouring shore slopes.
    normal = nt.nodes.new("ShaderNodeCombineXYZ")
    normal.inputs["Z"].default_value = 1.0
    normal.location = (820, -900)
    nt.links.new(normal.outputs["Vector"], water.inputs["Normal"])
    # The measured ocean patch ends before the optical horizon. Reveal
    # the existing sky progressively at that edge, only on the water path.
    # A radial distance also works in off-axis and elevated review views.
    geo = nt.nodes.new("ShaderNodeNewGeometry")
    planar = nt.nodes.new("ShaderNodeVectorMath")
    planar.operation = "MULTIPLY"
    planar.inputs[1].default_value = (1., 1., 0.)
    nt.links.new(geo.outputs["Position"], planar.inputs[0])
    radius = nt.nodes.new("ShaderNodeVectorMath")
    radius.operation = "LENGTH"
    nt.links.new(planar.outputs["Vector"], radius.inputs[0])
    fade = nt.nodes.new("ShaderNodeMapRange")
    fade.interpolation_type = "SMOOTHERSTEP"
    fade.clamp = True
    fade.inputs["From Min"].default_value = outer_radius * 0.68
    fade.inputs["From Max"].default_value = outer_radius * 0.999
    nt.links.new(radius.outputs["Value"], fade.inputs["Value"])
    sky = nt.nodes.new("ShaderNodeBsdfTransparent")
    horizon = nt.nodes.new("ShaderNodeMixShader")
    nt.links.new(fade.outputs["Result"], horizon.inputs[0])
    nt.links.new(water.outputs["BSDF"], horizon.inputs[1])
    nt.links.new(sky.outputs["BSDF"], horizon.inputs[2])
    geo.location = (250, -1500)
    planar.location = (495, -1500)
    radius.location = (730, -1500)
    fade.location = (970, -1500)
    sky.location = (1120, -1250)
    horizon.location = (1350, -925)
    selector = nt.nodes.new("ShaderNodeMixShader")
    nt.links.new(flag.outputs["Fac"], selector.inputs[0])
    nt.links.new(ground, selector.inputs[1])
    nt.links.new(horizon.outputs["Shader"], selector.inputs[2])
    nt.links.new(selector.outputs[0], out.inputs["Surface"])
    flag.location = (1050, -680)
    water.location = (1050, -900)
    selector.location = (1480, 0)
    out.location = (1710, 0)
    return count


def _build_distant_buildings_material() -> bpy.types.Material:
    """Distant SF neighborhood facade shader: pale warm stucco + glazed window-row bands + Camera-gated coastal haze!"""
    mat = bpy.data.materials.new("mat_distant_sf_buildings")
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()

    out = nt.nodes.new("ShaderNodeOutputMaterial")
    out.location = (1380, 0)
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.location = (780, 120)
    bsdf.inputs["Metallic"].default_value = 0.0
    bsdf.inputs["Specular IOR Level"].default_value = 0.34

    attr = nt.nodes.new("ShaderNodeAttribute")
    attr.attribute_name = "bldg_col"
    attr.location = (-960, 320)

    geo = nt.nodes.new("ShaderNodeNewGeometry")
    geo.location = (-1220, -180)
    sep_n = nt.nodes.new("ShaderNodeSeparateXYZ")
    sep_n.location = (-960, -340)
    nt.links.new(geo.outputs["Normal"], sep_n.inputs["Vector"])

    # Identify vertical walls vs roofs (abs(Normal.z) < 0.45)
    abs_nz = nt.nodes.new("ShaderNodeMath")
    abs_nz.operation = "ABSOLUTE"
    abs_nz.location = (-740, -340)
    nt.links.new(sep_n.outputs["Z"], abs_nz.inputs[0])

    is_wall = nt.nodes.new("ShaderNodeMath")
    is_wall.operation = "LESS_THAN"
    is_wall.inputs[1].default_value = 0.45
    is_wall.location = (-520, -340)
    nt.links.new(abs_nz.outputs["Value"], is_wall.inputs[0])

    # Subtle low-contrast SF horizontal window-row + cornice floor bands (softly architectural, NEVER stark 2D dots or blank cubes!)
    w_band = nt.nodes.new("ShaderNodeTexWave")
    w_band.wave_type = "BANDS"
    w_band.bands_direction = "Z"
    w_band.wave_profile = "SIN"
    w_band.inputs["Scale"].default_value = 0.22
    w_band.inputs["Distortion"].default_value = 0.12
    w_band.location = (-740, -80)
    nt.links.new(geo.outputs["Position"], w_band.inputs["Vector"])

    # Soft horizontal bay break along X+Y so floor strips read as subtle recessed glazed window rows
    w_bay = nt.nodes.new("ShaderNodeTexWave")
    w_bay.wave_type = "BANDS"
    w_bay.bands_direction = "DIAGONAL"
    w_bay.wave_profile = "SIN"
    w_bay.inputs["Scale"].default_value = 0.24
    w_bay.inputs["Distortion"].default_value = 0.16
    w_bay.location = (-740, 140)
    nt.links.new(geo.outputs["Position"], w_bay.inputs["Vector"])

    win_soft = nt.nodes.new("ShaderNodeMath")
    win_soft.operation = "MULTIPLY"
    win_soft.use_clamp = True
    win_soft.location = (-480, 20)
    nt.links.new(w_band.outputs["Fac"], win_soft.inputs[0])
    nt.links.new(w_bay.outputs["Fac"], win_soft.inputs[1])

    band_shade = nt.nodes.new("ShaderNodeMapRange")
    band_shade.clamp = True
    band_shade.inputs["From Min"].default_value = 0.22
    band_shade.inputs["From Max"].default_value = 0.85
    band_shade.inputs["To Min"].default_value = 1.05
    band_shade.inputs["To Max"].default_value = 0.68
    band_shade.location = (-240, 20)
    nt.links.new(win_soft.outputs["Value"], band_shade.inputs["Value"])

    band_wall = nt.nodes.new("ShaderNodeMix")
    band_wall.data_type = "FLOAT"
    band_wall.inputs["A"].default_value = 1.0
    band_wall.location = (0, -80)
    nt.links.new(is_wall.outputs["Value"], band_wall.inputs["Factor"])
    nt.links.new(band_shade.outputs["Result"], band_wall.inputs["B"])

    wall_mul = nt.nodes.new("ShaderNodeMix")
    wall_mul.data_type = "RGBA"
    wall_mul.blend_type = "MULTIPLY"
    wall_mul.inputs["Factor"].default_value = 1.0
    wall_mul.location = (360, 200)
    nt.links.new(attr.outputs["Color"], wall_mul.inputs["A"])
    nt.links.new(band_wall.outputs["Result"], wall_mul.inputs["B"])
    nt.links.new(wall_mul.outputs["Result"], bsdf.inputs["Base Color"])

    # Subtle sky-reflecting glass roughness on window bands (0.28) vs matte stucco piers/roofs (0.90)
    win_rough = nt.nodes.new("ShaderNodeMapRange")
    win_rough.clamp = True
    win_rough.inputs["From Min"].default_value = 0.45
    win_rough.inputs["From Max"].default_value = 0.85
    win_rough.inputs["To Min"].default_value = 0.90
    win_rough.inputs["To Max"].default_value = 0.28
    win_rough.location = (0, -260)
    nt.links.new(win_soft.outputs["Value"], win_rough.inputs["Value"])

    rough_wall = nt.nodes.new("ShaderNodeMix")
    rough_wall.data_type = "FLOAT"
    rough_wall.inputs["A"].default_value = 0.90
    rough_wall.location = (360, -180)
    nt.links.new(is_wall.outputs["Value"], rough_wall.inputs["Factor"])
    nt.links.new(win_rough.outputs["Result"], rough_wall.inputs["B"])
    nt.links.new(rough_wall.outputs["Result"], bsdf.inputs["Roughness"])

    # Camera/Glossy-gated physical coastal aerial perspective haze (delayed onset so mid-distance buildings keep real color!)
    apply_coastal_aerial_haze(
        nt, bsdf.outputs["BSDF"], out,
        dist_start=185.0, dist_end=580.0, haze_min=0.03, haze_max=0.45, haze_strength=1.55, loc_x=1120,
    )
    return mat


def _build_distant_canopy_material() -> bpy.types.Material:
    mat = bpy.data.materials.new("mat_distant_sf_canopy")
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()

    out = nt.nodes.new("ShaderNodeOutputMaterial")
    out.location = (1280, 0)
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.location = (680, 0)
    bsdf.inputs["Metallic"].default_value = 0.0
    bsdf.inputs["Roughness"].default_value = 0.88
    bsdf.inputs["Specular IOR Level"].default_value = 0.22

    geo = nt.nodes.new("ShaderNodeNewGeometry")
    geo.location = (-780, 80)
    n_leaf = nt.nodes.new("ShaderNodeTexNoise")
    n_leaf.inputs["Scale"].default_value = 0.65
    n_leaf.inputs["Detail"].default_value = 8.0
    n_leaf.inputs["Roughness"].default_value = 0.72
    n_leaf.location = (-500, 180)
    nt.links.new(geo.outputs["Position"], n_leaf.inputs["Vector"])

    # Dark coastal eucalyptus / Monterey cypress / olive foliage (matches real SF hills!)
    mix_c = nt.nodes.new("ShaderNodeMix")
    mix_c.data_type = "RGBA"
    mix_c.inputs["A"].default_value = (0.042, 0.068, 0.036, 1.0)
    mix_c.inputs["B"].default_value = (0.088, 0.118, 0.062, 1.0)
    mix_c.location = (-180, 180)
    nt.links.new(n_leaf.outputs["Fac"], mix_c.inputs["Factor"])
    nt.links.new(mix_c.outputs["Result"], bsdf.inputs["Base Color"])

    bmp = nt.nodes.new("ShaderNodeBump")
    bmp.inputs["Strength"].default_value = 0.65
    bmp.inputs["Distance"].default_value = 0.25
    bmp.location = (360, -200)
    nt.links.new(n_leaf.outputs["Fac"], bmp.inputs["Height"])
    nt.links.new(bmp.outputs["Normal"], bsdf.inputs["Normal"])

    # Unified Camera-gated coastal aerial haze so distant eucalyptus hills dissolve smoothly alongside buildings!
    apply_coastal_aerial_haze(
        nt, bsdf.outputs["BSDF"], out,
        dist_start=185.0, dist_end=580.0, haze_min=0.03, haze_max=0.45, haze_strength=1.55, loc_x=1020,
    )
    return mat


def _add_extruded_box_or_poly(
    bm: bmesh.types.BMesh,
    col_layer,
    ring_xy: List[Tuple[float, float]],
    z_bot: float,
    z_top: float,
    wall_rgba: Tuple[float, float, float, float],
    roof_rgba: Tuple[float, float, float, float],
    pitched: bool = False,
    facade_seed: int = 0,
    ground=None,
):
    """Append a watertight extruded distant building prism (optionally with hipped roof peak for SF rowhouse silhouettes!)."""
    area2 = 0.0
    n = len(ring_xy)
    for i in range(n):
        x0, y0 = ring_xy[i]
        x1, y1 = ring_xy[(i + 1) % n]
        area2 += x0 * y1 - x1 * y0
    if abs(area2) < 6.0:
        return
    if area2 < 0:
        ring_xy = list(reversed(ring_xy))

    # Keep original setbacks. Subsampling corners created diagonal walls
    # through pieces of the street that were clear in the source footprint.
    if ring_xy[0] == ring_xy[-1]:
        ring_xy = ring_xy[:-1]
    uv_layer = bm.loops.layers.uv.get("UVMap")
    if uv_layer is not None:
        from buildings_stage2 import elevation_uv
    def roof_uv(loop):
        if uv_layer is not None:
            loop[uv_layer].uv = (loop.vert.co.x-ring_xy[0][0],
                                 loop.vert.co.y-max_y-51.)
    max_y = max(p[1] for p in ring_xy)

    vb = [bm.verts.new(Vector((x, y, z_bot))) for x, y in ring_xy]
    vt = [bm.verts.new(Vector((x, y, z_top))) for x, y in ring_xy]
    m = len(ring_xy)
    for i in range(m):
        j = (i + 1) % m
        try:
            f = bm.faces.new([vb[i], vb[j], vt[j], vt[i]])
            for loop in f.loops:
                loop[col_layer] = wall_rgba
            if uv_layer is not None:
                coords = elevation_uv(math.dist(ring_xy[i], ring_xy[j]), z_bot, z_top,
                                      z_bot if ground is None else ground, facade_seed, i)
                for loop, uv in zip(f.loops, coords):
                    loop[uv_layer].uv = uv
        except ValueError:
            pass
    if pitched and m <= 8:
        cx_r = sum(x for x, _ in ring_xy) / m
        cy_r = sum(y for _, y in ring_xy) / m
        vp = bm.verts.new(Vector((cx_r, cy_r, z_top + 2.2)))
        for i in range(m):
            j = (i + 1) % m
            try:
                rf = bm.faces.new([vt[i], vt[j], vp])
                for loop in rf.loops:
                    loop[col_layer] = roof_rgba
                    roof_uv(loop)
            except ValueError:
                pass
    else:
        try:
            rf = bm.faces.new(vt)
            for loop in rf.loops:
                loop[col_layer] = roof_rgba
                roof_uv(loop)
        except ValueError:
            pass


def _point_in_ring_2d(px: float, py: float, ring: List[Tuple[float, float]]) -> bool:
    inside = False
    n = len(ring)
    if n < 3:
        return False
    x0, y0 = ring[-1]
    for x1, y1 in ring:
        if (y1 > py) != (y0 > py):
            x_int = (x0 - x1) * (py - y1) / ((y0 - y1) + 1e-12) + x1
            if px < x_int:
                inside = not inside
        x0, y0 = x1, y1
    return inside


def _ring_clear_of_rings_2d(
    ring_xy: List[Tuple[float, float]],
    existing_boxes: List[Tuple[float, float, float, float, List[Tuple[float, float]]]],
    margin: float = 3.0,
) -> bool:
    xs = [p[0] for p in ring_xy]
    ys = [p[1] for p in ring_xy]
    minx, maxx = min(xs) - margin, max(xs) + margin
    miny, maxy = min(ys) - margin, max(ys) + margin
    m = len(ring_xy)
    pts = list(ring_xy)
    for i in range(m):
        x0, y0 = ring_xy[i]
        x1, y1 = ring_xy[(i + 1) % m]
        pts.append((0.5 * (x0 + x1), 0.5 * (y0 + y1)))
    pts.append((sum(xs) / m, sum(ys) / m))
    m2 = margin * margin
    for bx0, bx1, by0, by1, ering in existing_boxes:
        if maxx < bx0 or minx > bx1 or maxy < by0 or miny > by1:
            continue
        for px, py in pts:
            if _point_in_ring_2d(px, py, ering):
                return False
            en = len(ering)
            for j in range(en):
                ax, ay = ering[j]
                cx2, cy2 = ering[(j + 1) % en]
                dx, dy = cx2 - ax, cy2 - ay
                l2 = dx * dx + dy * dy
                t = max(0.0, min(1.0, ((px - ax) * dx + (py - ay) * dy) / l2)) if l2 > 1e-9 else 0.0
                ex, ey = ax + t * dx, ay + t * dy
                if (px - ex) ** 2 + (py - ey) ** 2 < m2:
                    return False
        for ex, ey in ering:
            if _point_in_ring_2d(ex, ey, ring_xy):
                return False
    return True


def build_sf_urban_horizon(
    collection: bpy.types.Collection,
    export_dir: Optional[Path] = None,
    base_z: float = 0.0,
    existing_bldg_centers: Optional[List[Tuple[float, float]]] = None,
    skirt_objs: Optional[List[bpy.types.Object]] = None,
    existing_bldg_rings: Optional[List[List[Tuple[float, float]]]] = None,
    street_bvh=None,
    walk_xy: Optional[List[Tuple[float, float]]] = None,
    out_inner_footprints: Optional[List[dict]] = None,
    halo_bvh=None, soil_bvh=None, sidewalk_angle=None,
) -> dict:
    """Continue the native skirt using the selected region's measured DEM."""
    from modules import horizon_data, horizon_join

    pack = _load_region_pack()
    meta_path = (export_dir / "metadata.json") if export_dir is not None else None
    if pack is None or meta_path is None or not meta_path.is_file():
        return {"mode": "fallback_none", "distant_buildings": 0, "distant_trees": 0}

    meta = json.loads(meta_path.read_text())
    origin = meta.get("origin_game_xyz") or [0.0, 0.0, 0.0]
    cx, z_ref, cz = float(origin[0]), float(origin[1]), float(origin[2])
    data_mode = str(meta.get("data_mode", "city_records"))

    dem = _load_dem(pack, data_mode)
    # The EOEL centimetres are NAVD88. Convert only the city datum, once,
    # leaving the cached reader and the independently calibrated world DEM alone.
    if data_mode == "city_records":
        dem = (*dem[:3],dem[3]+horizon_join.NAVD88_TO_GAME_Y)

    # Detect actual outer radius of Stage 1 `terrain_skirt.glb` so Distant_SF_Terrain tucks cleanly beneath it (zero Z-fighting!)
    skirt_outer_r = 126.0
    if skirt_objs:
        max_sr = 0.0
        for so in skirt_objs:
            if so.type == "MESH" and so.data:
                mw = so.matrix_world
                for corner in so.bound_box:
                    wc = mw @ Vector(corner)
                    max_sr = max(max_sr, math.hypot(wc.x, wc.y))
        if max_sr > 114.0:
            skirt_outer_r = min(176.0, max_sr + 2.0)

    # Preserve the native halo and tuck the first DEM band underneath.
    halo_radius = meta.get("context_radius_m", 0.0) if halo_bvh is not None else 0.0
    halo_lots = []
    cover = horizon_data.city_cover(pack) if data_mode == "city_records" else None
    terrain = horizon_data.Terrain(dem, (cx, z_ref, cz), halo_radius or min(118.0, skirt_outer_r), _sample_dem, cover)

    use_joint = (halo_radius and sidewalk_angle is not None and data_mode in ("city_records", "world_only")
                 and (horizon_join.ROOT/"records/curbs"/(Path(export_dir).name+".blocks-0.geojson")).is_file())
    joining = {}
    canopy_selection = {}
    distant_surface = terrain
    if use_joint:
        # World-only terrain keeps its own elevation/footprint catalogue.
        # Its 10 m grid is distinct from the 8 m marine evidence grid.
        ocean = cover if cover is not None else horizon_data.city_cover(pack)
        bathymetry = None
        if ocean is not None:
            ocean_dem = dem if cover is not None else _load_dem(pack,"city_records")
            bathymetry = (*ocean_dem[:3],ocean.marine)
        raw,marine = horizon_join.surface_inputs(terrain,dem,origin,_sample_dem,bathymetry)
        distant_surface,joining = horizon_join.join(
            Path(export_dir),terrain,origin,halo_radius,raw,marine,world=data_mode=="world_only")
    def road_here(x,y):
        if halo_bvh is None or math.hypot(x,y)>halo_radius+14: return False
        return halo_bvh.ray_cast(Vector((x,y,300.)),Vector((0.,0.,-1.)),600.)[0] is not None
    def clear_parcel(points):
        if not halo_radius: return True
        if not _ring_clear_of_rings_2d(points,existing_boxes,margin=.18):return False
        for j,(x,y) in enumerate(points):
            ox,oy=points[j-1]
            steps=max(1,math.ceil(math.hypot(x-ox,y-oy)/.40))
            for k in range(steps):
                if road_here(ox+(x-ox)*k/steps,oy+(y-oy)*k/steps):
                    return False
        return True
    def soil_z(x, y, fallback):
        if soil_bvh and math.hypot(x, y) < halo_radius:
            hit = soil_bvh.ray_cast(Vector((x, y, 300.)), Vector((0., 0., -1.)), 600.)[0]
            if hit is not None:
                return hit.z
        mesh_z = terrain.height(x, y)
        return fallback if mesh_z is None else mesh_z
    mesh_t = bpy.data.meshes.new("Distant_SF_Terrain")
    mesh_t.from_pydata(terrain.vertices.reshape(-1, 3).tolist(), [], terrain.faces.tolist())
    # The annulus now shares scanned turf with the street. Project its
    # plan coordinates at metre scale across the closing radial seam.
    xy=np.asarray(terrain.vertices,dtype=np.float32).reshape(-1,3)[:,:2]
    uv=xy[terrain.faces.ravel()]
    if not np.all(np.isfinite(uv)):
        raise ValueError("Non-finite terrain UV")
    mesh_t.uv_layers.new(name="UVMap").data.foreach_set("uv",uv.ravel())
    mesh_t.polygons.foreach_set("use_smooth", np.ones(len(mesh_t.polygons), dtype=np.bool_))
    mesh_t.update()
    has_trail=any(o.name.startswith("halo_sidewalk") and
                  any(s.material and s.material.name.startswith(("mat_trail_compacted","mat_trail_gravel"))
                      for s in o.material_slots) for o in bpy.context.scene.objects)
    edge_material=bpy.data.materials.get("mat_terrain_skirt") if halo_radius and has_trail else None
    material = _build_distant_terrain_material(halo_radius, edge_material)
    if terrain.cover is not None:
        # Tone the existing terrain shader with measured cover, preserving
        # its surface detail and atmospheric falloff.
        colors = np.ones((terrain.cover.size, 4), dtype=np.float32)
        for code, rgb in ((10, (.57, .82, .56)), (30, (1.15, 1.08, .82)),
                          (50, (.91, .93, .97)), (80, (.45, .77, 1.30))):
            colors[terrain.cover.ravel() == code, :3] = rgb
        layer = mesh_t.color_attributes.new(name="eo_far_cover", type="FLOAT_COLOR", domain="POINT")
        layer.data.foreach_set("color", colors.ravel())
        nodes = material.node_tree
        base = nodes.nodes["Horizon ground"].inputs["Base Color"]
        prior = base.links[0].from_socket
        tint = nodes.nodes.new("ShaderNodeAttribute")
        tint.attribute_name = layer.name
        mix = nodes.nodes.new("ShaderNodeMixRGB")
        mix.blend_type = "MULTIPLY"
        mix.inputs[0].default_value = 1.0
        nodes.links.new(prior, mix.inputs[1])
        nodes.links.new(tint.outputs["Color"], mix.inputs[2])
        nodes.links.new(mix.outputs["Color"], base)
    mesh_t.materials.append(material)
    obj_t = bpy.data.objects.new("Distant_SF_Terrain", mesh_t)
    obj_t.visible_shadow = False
    collection.objects.link(obj_t)

    # ---- 2. Real Distant SF Buildings (118 m <= r <= 475 m, strictly outside 120 m patch!) ----
    # Authentic varied SF neighborhood architectural palette (warm ochre, terracotta, sage, Edwardian slate-blue, cream, brick!)
    sf_palettes = [
        (0.38, 0.31, 0.22, 1.0),  # warm SF ochre stucco
        (0.32, 0.19, 0.14, 1.0),  # muted terracotta / brick
        (0.22, 0.27, 0.22, 1.0),  # coastal sage Edwardian
        (0.20, 0.24, 0.30, 1.0),  # SF slate-blue Victorian
        (0.42, 0.39, 0.33, 1.0),  # warm cream stucco
        (0.26, 0.22, 0.20, 1.0),  # weathered brown shingle
        (0.35, 0.28, 0.25, 1.0),  # dusty coral-taupe
        (0.28, 0.30, 0.32, 1.0),  # cool fog slate
        (0.37, 0.34, 0.26, 1.0),  # pale golden sand
        (0.18, 0.20, 0.22, 1.0),  # charcoal-slate modern
    ]
    roof_col = (0.12, 0.125, 0.135, 1.0)

    src_bldgs = _load_distant_buildings_source(pack, data_mode)
    enable_inner = (street_bvh is not None) and (walk_xy is not None) and (len(walk_xy) > 0)
    r_min_scan = 48.0 if enable_inner else 119.0
    cands: List[Tuple[float, float, float, float, List[Tuple[float, float]]]] = []
    for gxc, gzc, h_m, ring in src_bldgs:
        lx = gxc - cx
        ly = cz - gzc
        r = math.hypot(lx, ly)
        if r_min_scan <= r <= 475.0:
            cands.append((r, lx, ly, h_m, ring))
    cands.sort(key=lambda t: t[0])
    # Keep up to 980 closest real SF horizon/inner-ring buildings for full 360-degree dense SF fabric
    cands = cands[:980]
    fill_file = Path(export_dir) / "horizon_fill.json"
    fill = json.loads(fill_file.read_bytes()) if fill_file.is_file() else {}
    if fill and fill["origin"] != origin:
        raise ValueError("Mismatched background coverage")
    # The primary scene retains ownership. Additional recorded outlines are
    # absent from the first data set and still undergo the same area cuts.
    primary_count = len(cands)
    for parcel in fill.get("buildings", []):
        ring = [(x + cx, cz - y) for x, y in parcel["ring"]]
        lx, ly = np.mean(np.asarray(parcel["ring"]),axis=0)
        cands.append((math.hypot(lx,ly),float(lx),float(ly),parcel["height_m"],ring))
    fitted_extra = []
    limits = {}
    fitted = None
    if halo_radius and cands:
        # Perimeter probes miss narrow sidewalk wedges and enclosed triangles.
        # Clip full footprint interiors against the same emitted triangles as the native scene.
        import subprocess
        root = Path(__file__).resolve().parents[3]
        rings = [[(px-cx, cz-pz) for px,pz in candidate[4]] for candidate in cands]
        cmd = [str(root/"qa-py/bin/python"),str(root/"bin/trim_context.py"),str(export_dir)]
        cut = json.loads(subprocess.check_output(cmd,input=json.dumps(rings),text=True))
        fitted = cut["rings"]
        limits = cut["counts"]

    # Hook seamlessly into @arch's distant SF skyline silhouette & shader helpers when available
    try:
        import buildings_stage2 as _bldg_s2
    except Exception:
        _bldg_s2 = None
    _add_arch_sil = getattr(_bldg_s2, "add_distant_sf_building_silhouette", None)
    _build_arch_mat = getattr(_bldg_s2, "build_distant_sf_buildings_material", None)

    bm_b = bmesh.new()
    uv_layer = bm_b.loops.layers.uv.new("UVMap")
    col_layer = bm_b.loops.layers.color.new("bldg_col")
    occ_pts: List[Tuple[float, float]] = list(existing_bldg_centers or [])

    existing_boxes: List[Tuple[float, float, float, float, List[Tuple[float, float]]]] = []
    for ering in (existing_bldg_rings or []):
        if len(ering) >= 3:
            exs = [p[0] for p in ering]
            eys = [p[1] for p in ering]
            existing_boxes.append((min(exs), max(exs), min(eys), max(eys), ering))
    walk_sub = walk_xy[::5] if walk_xy else []
    inner_added = 0

    for idx, (_r, lxc, lyc, h_m, ring_gxz) in enumerate(cands):
        ring_xy = fitted[idx] if fitted is not None else [(px - cx, cz - pz) for px, pz in ring_gxz]
        if not ring_xy or not clear_parcel(ring_xy):continue
        is_inner = any(math.hypot(x, y) < 116.5 for x, y in ring_xy)
        if is_inner:
            if not enable_inner:
                continue
            # Strict Gate N1 + walk + street_bvh + existing-building clearance guard for inner-ring SF footprints!
            if not _ring_clear_of_rings_2d(ring_xy, existing_boxes, margin=1.5):
                continue
            m_r = len(ring_xy)
            probe_pts = list(ring_xy)
            for i in range(m_r):
                x0, y0 = ring_xy[i]
                x1, y1 = ring_xy[(i + 1) % m_r]
                probe_pts.append((0.5 * (x0 + x1), 0.5 * (y0 + y1)))
                # Outward 0.6 m corner buffer probe from centroid
                vx, vy = x0 - lxc, y0 - lyc
                vl = math.hypot(vx, vy)
                if vl > 0.1:
                    probe_pts.append((x0 + 0.6 * vx / vl, y0 + 0.6 * vy / vl))
            probe_pts.append((lxc, lyc))
            # Check walk clearance (>= 12 m)
            if any((px - wx) ** 2 + (py - wy) ** 2 < 12.0 * 12.0 for px, py in probe_pts for wx, wy in walk_sub):
                continue
            # Check strict street.glb clearance (vertical raycast + 1.2 m 3D BVH clearance -> Gate N1 = 0/0!)
            z_probes = _sample_dem(
                dem, cx, cz, z_ref,
                np.array([p[0] for p in probe_pts]),
                np.array([p[1] for p in probe_pts]),
            )
            hits_street = False
            down_v = Vector((0.0, 0.0, -1.0))
            for (px, py), zp in zip(probe_pts, z_probes):
                hit_r = street_bvh.ray_cast(Vector((px, py, float(zp) + 25.0)), down_v, 60.0)
                if hit_r[0] is not None:
                    hits_street = True
                    break
                near_r = street_bvh.find_nearest(Vector((px, py, float(zp))), 1.2)
                if near_r[0] is not None:
                    hits_street = True
                    break
            if hits_street:
                continue
            z_g = float(np.min(z_probes))
            hv = int(hashlib.md5(f"inner_{round(lxc,1)}_{round(lyc,1)}".encode()).hexdigest()[:6], 16)
            wcol = sf_palettes[hv % len(sf_palettes)]
            if _add_arch_sil is not None:
                _add_arch_sil(bm_b, uv_layer, col_layer, ring_xy, z_g - 5.0, z_g + h_m, wcol, roof_col, hv)
            else:
                use_pitch = (h_m <= 14.0) and ((hv % 5) < 2)
                _add_extruded_box_or_poly(bm_b, col_layer, ring_xy, z_g - 5.0, z_g + h_m, wcol, roof_col, pitched=use_pitch)
            exs = [p[0] for p in ring_xy]
            eys = [p[1] for p in ring_xy]
            existing_boxes.append((min(exs), max(exs), min(eys), max(eys), ring_xy))
            occ_pts.append((lxc, lyc))
            inner_added += 1
            if out_inner_footprints is not None:
                out_inner_footprints.append({
                    "id": f"inner_sf_{inner_added:03d}",
                    "footprint_xy": [[round(x, 3), round(y, 3)] for x, y in ring_xy],
                    "base_z": round(z_g, 3),
                    "height_m": round(h_m, 2),
                })
            continue
        if existing_bldg_centers and any(
            abs(lxc - ex) < 13.5 and abs(lyc - ey) < 13.5 for ex, ey in existing_bldg_centers
        ):
            continue
        z_g = float(_sample_dem(dem, cx, cz, z_ref, np.array([lxc]), np.array([lyc]))[0])
        z_g=soil_z(lxc,lyc,z_g)
        halo_lots.append(ring_xy)
        if idx >= primary_count:
            fitted_extra.append(fill["buildings"][idx-primary_count]["id"])
        hv = int(hashlib.md5(f"{round(lxc,1)}_{round(lyc,1)}".encode()).hexdigest()[:6], 16)
        wcol = sf_palettes[hv % len(sf_palettes)]
        if _add_arch_sil is not None:
            _add_arch_sil(bm_b, uv_layer, col_layer, ring_xy, z_g - 5.0, z_g + h_m, wcol, roof_col, hv)
        else:
            use_pitch = (h_m <= 14.0) and ((hv % 5) < 2)
            _add_extruded_box_or_poly(bm_b, col_layer, ring_xy, z_g - 5.0, z_g + h_m, wcol, roof_col, pitched=use_pitch)
        occ_pts.append((lxc, lyc))

    # Beyond the near facade range only measured footprints that can rise
    # into view get a simple roof and walls. Never seed houses along roads.
    far_shells = 0
    far_lots = []
    for _, x, y, height, ring in terrain.silhouette_candidates(src_bldgs, cx, cz):
        xy = [(px - cx, cz - pz) for px, pz in ring]
        bases = [terrain.height(px, py) for px, py in xy]
        if any(z is None for z in bases):
            continue
        seed = int(hashlib.md5(f"{round(x,1)}_{round(y,1)}".encode()).hexdigest()[:6], 16)
        _add_extruded_box_or_poly(
            bm_b, col_layer, xy, min(bases) - 1.0, max(bases) + height,
            sf_palettes[seed % len(sf_palettes)], roof_col,
            facade_seed=seed, ground=min(bases),
        )
        occ_pts.append((x, y))
        far_shells += 1
        far_lots.append(xy)
    supp_count = 0
    mesh_b = bpy.data.meshes.new("Distant_SF_Buildings")
    bm_b.to_mesh(mesh_b)
    bm_b.free()
    mat_dist_bldg = _build_arch_mat("mat_distant_sf_buildings") if _build_arch_mat is not None else _build_distant_buildings_material()
    mesh_b.materials.append(mat_dist_bldg)
    obj_b = bpy.data.objects.new("Distant_SF_Buildings", mesh_b)
    collection.objects.link(obj_b)

    # Use recorded canopy locations only. Keep the existing instanced tree
    # library and its per-site cap. Reserve space for the distant ridge.
    covered = json.loads(bpy.context.scene.get("eo_canopy_xy", "[]"))
    near_cells = [(x, y) for x, y in covered if 123.0 <= math.hypot(x, y) < 225.0]
    city_cells = []
    cover_cells = []
    if data_mode == "city_records":
        tx, tz = _load_city_trees_xz(pack)
        x, y = tx - cx, cz - tz
        r = np.hypot(x, y)
        valid = (r >= 225.0) & (r < 800.0)
        city_cells = np.column_stack((x[valid], y[valid]))
        if cover is not None:
            cover_cells = cover.canopy(cx, cz, 225.0, 980.0)
    measured_lots = halo_lots+far_lots
    if use_joint and data_mode == "city_records":
        # Keep the exact original origins and surveyed height where supplied.
        # The visibility budget and exclusion tests run on actual lot outlines.
        canopy_rows = [(x,y,h) for x,y,h in fill.get("canopy", ())]
        tree_pts, canopy_selection = horizon_join.select(
            Path(export_dir),near_cells,city_cells,cover_cells,canopy_rows,
            list(existing_bldg_rings or [])+measured_lots)
        measured = {(x,y):h for x,y,h in tree_pts if h is not None}
    else:
        tree_pts = horizon_data.sparse_canopy(near_cells,240)
        tree_pts += horizon_data.sparse_canopy(city_cells,150)
        tree_pts += horizon_data.sparse_canopy(cover_cells,660-len(tree_pts))
        occupied = np.asarray(occ_pts, dtype=float).reshape(-1, 2)
        kept_trees = []
        for x,y in tree_pts:
            if len(occupied) and np.any((np.abs(occupied[:,0]-x)<6.5)&(np.abs(occupied[:,1]-y)<6.5)):
                continue
            if any((x-px)**2 + (y-py)**2 < 7.0**2 for px,py in kept_trees):
                continue
            kept_trees.append((x,y))
        measured = {}
        for x,y,height in fill.get("canopy", ()):
            if any((x-u)**2 + (y-v)**2 < 7.0**2 for u,v in kept_trees):
                continue
            kept_trees.append((x,y))
            measured[(x,y)] = height
            if len(kept_trees) >= 660:
                break
        tree_pts = [(x,y,measured.get((x,y))) for x,y in kept_trees]

    road_extension={}
    if sidewalk_angle is not None and halo_radius:
        from modules import distant_roads
        tree_pts,road_extension=distant_roads.project(Path(export_dir),obj_t,distant_surface,measured_lots,tree_pts,sidewalk_angle,cover,origin)
    if use_joint and data_mode == "world_only" and marine.any():
        from modules import coastal_material
        groups = [obj for obj in (skirt_objs or ()) if obj.type == "MESH" and obj.data]
        coast = coastal_material.apply(Path(export_dir), groups + [obj_t], origin,
                                      list(existing_bldg_rings or []) + measured_lots)
        joining["coastal_cover"] = coast
        print("Measured coastal cover", coast["face_counts"], flush=True)
        sea_count = _shade_measured_sea(obj_t.data, origin, bathymetry, float(terrain.radii[-1]))
        joining["marine_shaded_triangles"] = sea_count
        print(f"Measured marine material on {sea_count} terrain triangles", flush=True)
    far_ground = None
    if use_joint:
        from props_and_dressing import build_street_bvh
        far_ground = build_street_bvh([obj_t])
    placed_dist_trees = 0
    excluded_roots = []
    try:
        import sys as _sys
        import asset_catalog as _cat
        import trees_calibrated as _tcal

        ap_dir = str(_cat.PHOTOREAL_TREES_ADDON_PARENT)
        if ap_dir not in _sys.path:
            _sys.path.insert(0, ap_dir)
        from photoreal_trees import build as _pt_build, generate as _pt_gen

        proto_parent = bpy.data.collections.get("_STAGE2_PROTOTYPES")
        if proto_parent is None:
            proto_parent = bpy.data.collections.new("_STAGE2_PROTOTYPES")
            bpy.context.scene.collection.children.link(proto_parent)
            for lc_c in bpy.context.scene.view_layers[0].layer_collection.children:
                if lc_c.collection.name == proto_parent.name:
                    lc_c.exclude = True

        # Diversified 6-species SF distant hillside canopy (kills identical flat-top cypress clone rows!)
        dist_protos = []
        for prof_k, seed_k in (
            ("platanus", 17),
            ("ficus", 29),
            ("lophostemon", 37),
            ("gum", 23),
            ("pittosporum", 41),
            ("platanus", 53),
            ("gum", 61),
            ("cypress", 11),
        ):
            pname = f"proto_dist_tree_{prof_k}_{seed_k}"
            pcol = bpy.data.collections.get(pname)
            if pcol is None:
                pcol = bpy.data.collections.new(pname)
                proto_parent.children.link(pcol)
                tdata = _pt_gen.generate(_tcal.SF_TREE_PROFILES[prof_k]["pt_species"], {"seed": float(seed_k)})
                tobj = _pt_build.tree_object(f"dist_{prof_k}_{seed_k}", tdata)
                _tcal.apply_calibrated_sf_tree_materials(tobj, prof_k, pt_build_module=_pt_build)
                tobj.visible_shadow = False
                for uc in list(tobj.users_collection):
                    uc.objects.unlink(tobj)
                pcol.objects.link(tobj)
                bpy.context.view_layer.update()
                h_ref = max(tobj.dimensions.z, 1.0)
                pcol["ref_h"] = float(h_ref)
            dist_protos.append((pcol, float(pcol.get("ref_h", 10.0))))

        for ti, (tx_l, ty_l, th) in enumerate(tree_pts[:660]):
            z_g = float(_sample_dem(dem, cx, cz, z_ref, np.array([tx_l]), np.array([ty_l]))[0])
            if road_here(tx_l,ty_l): continue
            z_g=soil_z(tx_l,ty_l,z_g)
            if far_ground is not None and math.hypot(tx_l,ty_l)>=halo_radius:
                start = Vector((tx_l,ty_l,300.))
                root_hit = far_ground.ray_cast(start,Vector((0.,0.,-1.)),600.)[0]
                if root_hit is not None:
                    z_g = root_hit.z
                else:
                    root_hit = soil_bvh.ray_cast(start,Vector((0.,0.,-1.)),600.)[0] if soil_bvh else None
                    if root_hit is None:
                        excluded_roots.append([tx_l,ty_l])
                        continue
                    z_g = root_hit.z
            # A cover cell can straddle a trail. Check the root flare and
            # the first two metres of trunk lean, not just one point.
            if halo_bvh is not None and math.hypot(tx_l,ty_l) <= halo_radius + 1.0:
                near = halo_bvh.find_nearest(Vector((tx_l, ty_l, z_g)),1.5)[0]
                if near is not None and math.hypot(near.x - tx_l, near.y - ty_l) < .68:
                    excluded_roots.append([tx_l,ty_l])
                    continue
            hv = int(hashlib.md5(f"dt_{ti}_{round(tx_l,1)}_{round(ty_l,1)}".encode()).hexdigest()[:8], 16)
            pcol, h_ref = dist_protos[hv % len(dist_protos)]
            target_h = th if th is not None else 8.5 + ((hv >> 4) % 9) * 1.0
            sc_z = max(0.42, min(1.35, target_h / h_ref))
            aspect = 0.86 + ((hv >> 10) % 31) * 0.01  # 0.86..1.16 organic crown width variation
            lean_x = (((hv >> 16) % 11) - 5) * 0.008  # +/- 2.3 deg natural coastal wind lean
            lean_y = (((hv >> 20) % 11) - 5) * 0.008
            yaw = ((hv >> 24) % 360) * (math.pi / 180.0)
            inst = bpy.data.objects.new(f"dist_sf_tree_{ti:03d}", None)
            inst.instance_type = "COLLECTION"
            inst.instance_collection = pcol
            inst.location = Vector((tx_l, ty_l, z_g - 0.8))
            inst.rotation_euler = Euler((lean_x, lean_y, yaw))
            inst.scale = (sc_z * aspect, sc_z * (2.0 - aspect), sc_z)
            collection.objects.link(inst)
            placed_dist_trees += 1
    except Exception as e:
        print(f"[warn] distant photoreal_trees failed ({e}); skipping distant canopy")

    return {
        "mode": data_mode,
        "distant_buildings_real": len(cands),
        "supplemental_lots": fitted_extra,
        "canopy_peaks_used": len(measured),
        "far_silhouettes": far_shells,
        "far_surface_triangles": len(obj_t.data.polygons),
        "road_extension": road_extension,
        "ground_handoff": joining,
        "canopy_selection": canopy_selection,
        "far_radius_m": float(terrain.radii[-1]),
        "inner_ring_buildings_added": inner_added,
        "distant_buildings_osm_supp": supp_count,
        "distant_canopy_clusters": placed_dist_trees,
        "cover_cells_clear_of_walk": excluded_roots,
        "halo_lots":halo_lots,
        "context_clip":limits,
    }


def build_distant_horizon_ring(collection: bpy.types.Collection, base_z: float = 0.0, export_dir: Optional[Path] = None):
    """Backwards-compatible entry point delegating to true San Francisco urban horizon continuation."""
    return build_sf_urban_horizon(collection, export_dir=export_dir, base_z=base_z)


def setup_photographic_compositor(scene: bpy.types.Scene) -> dict:
    """Blender 5.3 subtle handheld camera optics finishing: micro-halation, natural softness, ~0.7% sensor grain, gentle vignette."""
    scene.use_nodes = True
    scene.render.use_compositing = True

    ng = bpy.data.node_groups.new("SF_Photographic_Optics", "CompositorNodeTree")
    scene.compositing_node_group = ng
    ng.interface.new_socket(name="Image", in_out="OUTPUT", socket_type="NodeSocketColor")

    rl = ng.nodes.new("CompositorNodeRLayers")
    rl.location = (-800, 120)

    # 1. Ultra-subtle natural highlight bloom / micro-halation on sunlit chrome & sky-building edges
    glare = ng.nodes.new("CompositorNodeGlare")
    glare.location = (-460, 160)
    for gmode in ("Fog Glow", "Bloom"):
        try:
            glare.inputs["Type"].default_value = gmode
            break
        except Exception:
            pass
    for qmode in ("High", "Medium"):
        try:
            glare.inputs["Quality"].default_value = qmode
            break
        except Exception:
            pass
    glare.inputs["Threshold"].default_value = 2.25
    glare.inputs["Strength"].default_value = 0.038
    glare.inputs["Size"].default_value = 0.50
    ng.links.new(rl.outputs["Image"], glare.inputs["Image"])

    # 2. Keep 1:1 native optical pixel sharpness (ZERO whole-frame Lensdist bilinear blur that destroys LapVar micro-texture!)
    # 3. Natural fine temporal CMOS sensor grain (~0.6% per-frame organic grain via 4D White Noise driven by #frame!)
    # Avoids frozen static screen-door noise across 60 s (1800-frame) walking videos!
    ic = ng.nodes.new("CompositorNodeImageCoordinates")
    ic.location = (-460, -240)
    ng.links.new(rl.outputs["Image"], ic.inputs["Image"])

    wn = ng.nodes.new("ShaderNodeTexWhiteNoise")
    wn.noise_dimensions = "4D"
    wn.location = (-180, -240)
    ng.links.new(ic.outputs[0], wn.inputs["Vector"])
    try:
        drv = wn.inputs["W"].driver_add("default_value").driver
        drv.expression = "frame * 0.137"
    except Exception:
        wn.inputs["W"].default_value = 0.137

    grain_mix = ng.nodes.new("ShaderNodeMix")
    grain_mix.data_type = "RGBA"
    grain_mix.blend_type = "SOFT_LIGHT"
    grain_mix.clamp_factor = True
    grain_mix.inputs["Factor"].default_value = 0.012
    grain_mix.location = (180, 140)
    ng.links.new(glare.outputs["Image"], grain_mix.inputs["A"])
    ng.links.new(wn.outputs["Color"], grain_mix.inputs["B"])

    # 4. Gentle natural optical vignette (corners ~94% brightness, completely imperceptible as a gimmick)
    emask = ng.nodes.new("CompositorNodeEllipseMask")
    emask.location = (-180, -520)
    emask.inputs["Size"].default_value = (0.94, 0.94)

    blur = ng.nodes.new("CompositorNodeBlur")
    blur.location = (80, -520)
    blur.inputs["Size"].default_value = (360.0, 360.0)
    ng.links.new(emask.outputs["Mask"], blur.inputs["Image"])

    vig_col = ng.nodes.new("ShaderNodeMix")
    vig_col.data_type = "RGBA"
    vig_col.blend_type = "MULTIPLY"
    vig_col.clamp_factor = True
    vig_col.inputs["Factor"].default_value = 0.065
    vig_col.location = (480, 120)
    ng.links.new(grain_mix.outputs["Result"], vig_col.inputs["A"])
    ng.links.new(blur.outputs["Image"], vig_col.inputs["B"])

    out = ng.nodes.new("NodeGroupOutput")
    out.location = (820, 120)
    ng.links.new(vig_col.outputs["Result"], out.inputs["Image"])

    return {"compositor": "SF_Photographic_Optics", "bloom": True, "grain": 0.012, "temporal_grain": True, "vignette": 0.065}


def setup_cycles_and_agx(
    scene: bpy.types.Scene,
    device: str = "METAL",
    samples: int = 64,
    adaptive_threshold: float = 0.03,
    exposure: float = -2.57,
    width: int = 1920,
    height: int = 1080,
    motion_blur: bool = False,
    shutter: float = 0.35,
    cpu_threads: Optional[int] = None,
):
    """Configure Cycles, AgX color management, OIDN albedo+normal denoiser, and persistent data."""
    scene.render.engine = "CYCLES"
    scene.render.resolution_x = width
    scene.render.resolution_y = height
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGB"
    scene.render.image_settings.color_depth = "8"
    scene.render.use_persistent_data = True
    scene.render.use_motion_blur = motion_blur
    scene.render.motion_blur_shutter = shutter

    # Color Management: AgX Base Contrast + calibrated exposure (#137: cures -0.6 EV dark midtones & dark canopy blobs!)
    # Note: Blender 5.3 OCIO looks are dynamic (bl_rna enum_items only shows 'NONE'), so assign with try/except.
    scene.view_settings.view_transform = "AgX"
    for desired in ("AgX - Base Contrast", "None"):
        try:
            scene.view_settings.look = desired
            break
        except Exception:
            continue
    scene.view_settings.exposure = exposure
    scene.view_settings.gamma = 1.055

    # Cycles quality + efficiency settings
    c = scene.cycles
    c.samples = samples
    c.use_adaptive_sampling = True
    c.adaptive_threshold = adaptive_threshold
    c.adaptive_min_samples = min(samples, max(4, samples // 3))
    c.use_animated_seed = False
    c.use_denoising = True
    c.denoiser = "OPENIMAGEDENOISE"
    c.denoising_input_passes = "RGB_ALBEDO_NORMAL"
    c.denoising_prefilter = "FAST" if samples <= 32 else "ACCURATE"
    c.use_light_tree = True
    c.max_bounces = 4 if samples <= 32 else 6
    c.diffuse_bounces = 2 if samples <= 32 else 3
    c.glossy_bounces = 2
    c.transmission_bounces = 4 if samples <= 32 else 6
    c.volume_bounces = 0
    c.transparent_max_bounces = 28 if samples <= 32 else 36  # Clean trees + automotive glass + markings!
    c.sample_clamp_direct = 0.0
    c.sample_clamp_indirect = 8.0

    # Select METAL GPU or CPU cleanly
    use_gpu = device.upper() == "METAL"
    if use_gpu:
        prefs = bpy.context.preferences.addons.get("cycles")
        if prefs is not None:
            cprefs = prefs.preferences
            cprefs.compute_device_type = "METAL"
            cprefs.get_devices()
            found_metal = False
            for d in cprefs.devices:
                if d.type == "METAL":
                    d.use = True
                    found_metal = True
                else:
                    d.use = False
            if found_metal:
                c.device = "GPU"
                c.denoising_use_gpu = True
            else:
                c.device = "CPU"
        else:
            c.device = "CPU"
    else:
        prefs = bpy.context.preferences.addons.get("cycles")
        if prefs is not None:
            try:
                prefs.preferences.compute_device_type = "NONE"
            except Exception:
                pass
        c.device = "CPU"
        c.denoising_use_gpu = False
        scene.render.threads_mode = "FIXED"
        default_thr = max(4, min(24, ((os.cpu_count() or 8) * 2) // 3))
        scene.render.threads = max(4, min(os.cpu_count() or 24, cpu_threads)) if cpu_threads else default_thr


def setup_exact_stage1_camera(
    scene: bpy.types.Scene,
    camera_path_json: dict,
    collection: bpy.types.Collection,
) -> Tuple[bpy.types.Object, int, int]:
    """Replay Stage 1 `camera_path.json` frame-by-frame with ZERO smoothing over steps/gaps."""
    frames = camera_path_json.get("frames") or []
    if not frames:
        raise ValueError("camera_path.json has empty `frames` array")

    fps = int(round(float(camera_path_json.get("fps", 30))))
    focal_mm = float(camera_path_json.get("focal_length_mm", 28.0))
    sensor_mm = float(camera_path_json.get("sensor_width_mm", 36.0))

    scene.render.fps = fps
    scene.render.fps_base = 1.0

    cam_data = bpy.data.cameras.new("Stage2_POV_Camera")
    cam_data.lens = focal_mm
    cam_data.sensor_width = sensor_mm
    cam_data.sensor_fit = "HORIZONTAL"
    cam_data.clip_start = 0.08
    cam_data.clip_end = 1600.0
    cam_data.dof.use_dof = False

    cam_obj = bpy.data.objects.new("Stage2_POV_Camera", cam_data)
    collection.objects.link(cam_obj)
    scene.camera = cam_obj

    raw_indices = [int(f.get("frame", i)) for i, f in enumerate(frames)]
    offset = 1 if min(raw_indices) == 0 else 0

    f_start = min(raw_indices) + offset
    f_end = max(raw_indices) + offset
    scene.frame_start = f_start
    scene.frame_end = f_end

    for i, f in enumerate(frames):
        fr = int(f.get("frame", i)) + offset
        eye = f["eye_xyz"]
        cam_obj.location = (float(eye[0]), float(eye[1]), float(eye[2]))
        if f.get("euler_xyz_rad") is not None:
            eu = f["euler_xyz_rad"]
            cam_obj.rotation_euler = Euler((float(eu[0]), float(eu[1]), float(eu[2])), "XYZ")
        elif f.get("look_dir") is not None:
            ld = Vector(f["look_dir"]).normalized()
            cam_obj.rotation_euler = ld.to_track_quat("-Z", "Y").to_euler("XYZ")
        else:
            yaw = float(f.get("yaw_rad", 0.0))
            pitch = float(f.get("pitch_rad", 0.0))
            cam_obj.rotation_euler = Euler((math.pi * 0.5 + pitch, 0.0, yaw - math.pi * 0.5), "XYZ")
        cam_obj.keyframe_insert(data_path="location", frame=fr)
        cam_obj.keyframe_insert(data_path="rotation_euler", frame=fr)

    # CRITICAL Rule 5 enforcement: set ALL camera f-curve keyframes to LINEAR interpolation
    if cam_obj.animation_data and cam_obj.animation_data.action:
        action = cam_obj.animation_data.action
        fcurves = []
        if hasattr(action, "fcurves") and action.fcurves:
            fcurves = list(action.fcurves)
        elif hasattr(action, "layers"):
            for layer in action.layers:
                for strip in layer.strips:
                    for bag in getattr(strip, "channelbags", []):
                        fcurves.extend(bag.fcurves)
        for fc in fcurves:
            for kp in fc.keyframe_points:
                kp.interpolation = "LINEAR"

    scene.frame_set(f_start)
    return cam_obj, f_start, f_end
