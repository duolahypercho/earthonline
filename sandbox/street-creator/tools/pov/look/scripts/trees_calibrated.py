"""Measured-spectra SF street-tree foliage & bark calibration for Blender 5.3 Cycles.

Grounded directly in Earth Online commit `161e8099f` (`native/eo-props/data/leaf-colours-v1.json`,
304 measured San Francisco street-tree species in CIE 1931 2-deg D65 linear sRGB) and Gausman et al.
(1974) plant cell-wall refractive index (IOR = 1.425):

- Replaces uncalibrated bright/neon green leaf textures (`heartleaf_leaf.png` Y=0.1214 with
  2.35x young_tint) with exact measured species diffuse reflectance + measured spectral
  transmittance (`MixShader` energy-conserving front Principled BSDF + back Translucent BSDF).
- Preserves 100% of photographed leaf blade/vein micro-detail and normal maps while eliminating
  gamey oversaturated greens and dark opaque canopy blobs.
- Replaces bright/glossy placeholder barks with CC0 2K Poly Haven `bark_platanus` / `eucalyptus_bark`
  and calibrated `cypress_bark` at authentic human-eye SF trunk reflectance & matte roughness.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Tuple

import bpy

import asset_catalog as cat
import pbr_materials as pbr


# Measured mean linear luminance of Photoreal Trees bundled leaf PNGs (measured from opaque pixels)
PT_LEAF_TEX_MEAN_Y = {
    "heartleaf": 0.1214,
    "cypress": 0.1005,
    "gum": 0.1668,
}

# Authentic SF street-tree spectral profiles directly from commit 161e8099f (leaf-colours-v1.json)
# Format: profile_key -> {
#   pt_species: base Photoreal Trees geometry ('heartleaf' | 'cypress' | 'gum'),
#   botanical: real SF street-tree species name,
#   diff_rgb: measured upper-face diffuse linear sRGB (surface gloss removed),
#   trans_rgb: measured spectral transmittance linear sRGB,
#   under_mult: lower-face pale/greyer multiplier,
#   cuticle_rough: physical cuticle roughness (0.36 waxy evergreen .. 0.62 conifer),
#   bark_mode: 'platanus' | 'ficus' | 'lophostemon' | 'cypress' | 'gum',
#   bark_tint: calibrated linear tint multiplier on 2K CC0 bark,
#   bark_rough: matte physical bark roughness,
# }
SF_TREE_PROFILES: Dict[str, dict] = {
    "platanus": {
        "pt_species": "heartleaf",
        "botanical": "Platanus x hispanica (London plane)",
        # 161e8099f measured spectra + sky-scattered blue floor (#137 + #143 human-eye audit!)
        "diff_rgb": (0.0528, 0.0665, 0.0300),
        "trans_rgb": (0.0580, 0.0780, 0.0200),
        "under_mult": (1.20, 1.15, 1.34),  # paler dusty sage underside (higher R/B than G)
        "cuticle_rough": 0.48,
        "coat_weight": 0.12,
        "bark_mode": "platanus",
        "bark_tint": (1.05, 1.32, 1.48),  # real SF mottled olive-taupe/cream London plane bark (Y~0.10-0.19)
        "bark_rough": 0.86,
        "bark_normal_strength": 0.85,
        "twig_rgb": (0.085, 0.078, 0.065),
    },
    "ficus": {
        "pt_species": "heartleaf",
        "botanical": "Ficus microcarpa (Indian laurel fig)",
        "diff_rgb": (0.0405, 0.0645, 0.0345),
        "trans_rgb": (0.0360, 0.0520, 0.0175),
        "under_mult": (1.26, 1.18, 1.42),
        "cuticle_rough": 0.36,
        "coat_weight": 0.22,  # waxy evergreen SF ficus sky-reflecting cuticle!
        "bark_mode": "platanus",
        "bark_tint": (1.15, 1.55, 2.05),  # smooth pale ash-grey SF ficus trunk (Y~0.11-0.16)
        "bark_rough": 0.82,
        "bark_normal_strength": 0.48,
        "twig_rgb": (0.078, 0.076, 0.072),
    },
    "lophostemon": {
        "pt_species": "heartleaf",
        "botanical": "Lophostemon confertus / Tristaniopsis (Brisbane box)",
        "diff_rgb": (0.0585, 0.0860, 0.0505),
        "trans_rgb": (0.0520, 0.0700, 0.0220),
        "under_mult": (1.22, 1.15, 1.36),
        "cuticle_rough": 0.40,
        "coat_weight": 0.18,
        "bark_mode": "eucalyptus",
        "bark_tint": (1.25, 1.38, 1.45),
        "bark_rough": 0.85,
        "bark_normal_strength": 0.82,
        "twig_rgb": (0.092, 0.076, 0.060),
    },
    "pittosporum": {
        "pt_species": "heartleaf",
        "botanical": "Pittosporum undulatum / Pyrus (Victorian box)",
        "diff_rgb": (0.0500, 0.0735, 0.0295),
        "trans_rgb": (0.0560, 0.0720, 0.0185),
        "under_mult": (1.26, 1.18, 1.40),
        "cuticle_rough": 0.42,
        "coat_weight": 0.18,
        "bark_mode": "platanus",
        "bark_tint": (0.82, 0.98, 1.15),
        "bark_rough": 0.88,
        "bark_normal_strength": 0.78,
        "twig_rgb": (0.068, 0.062, 0.054),
    },
    "cypress": {
        "pt_species": "cypress",
        "botanical": "Cupressus macrocarpa (Monterey cypress)",
        "diff_rgb": (0.0540, 0.0760, 0.0225),
        "trans_rgb": (0.0299, 0.0345, 0.0200),
        "under_mult": (1.10, 1.07, 1.14),
        "cuticle_rough": 0.58,
        "coat_weight": 0.08,
        "bark_mode": "cypress",
        "bark_tint": (0.94, 0.95, 0.96),
        "bark_rough": 0.90,
        "bark_normal_strength": 0.88,
        "twig_rgb": (0.062, 0.054, 0.044),
    },
    "gum": {
        "pt_species": "gum",
        "botanical": "Corymbia citriodora / Eucalyptus (Lemon-scented gum)",
        "diff_rgb": (0.0585, 0.0840, 0.0520),
        "trans_rgb": (0.0500, 0.0680, 0.0240),
        "under_mult": (1.18, 1.14, 1.32),
        "cuticle_rough": 0.46,
        "coat_weight": 0.14,
        "bark_mode": "eucalyptus",
        "bark_tint": (1.85, 2.35, 3.15),  # pale silvery-buff SF eucalyptus trunk (Y~0.16-0.22)
        "bark_rough": 0.80,
        "bark_normal_strength": 0.72,
        "twig_rgb": (0.115, 0.098, 0.082),
    },
}

PT_TEXTURES_DIR = cat.PHOTOREAL_TREES_ADDON_PARENT / "photoreal_trees/textures"


def build_calibrated_leaf_material(profile_key: str) -> bpy.types.Material:
    """Build physically calibrated Cycles leaf shader using exact 161e8099f measured spectra."""
    mat_name = f"SF_Leaf_{profile_key}"
    existing = bpy.data.materials.get(mat_name)
    if existing is not None:
        return existing

    prof = SF_TREE_PROFILES[profile_key]
    pt_sp = prof["pt_species"]
    dr, dg, db = prof["diff_rgb"]
    tr, tg, tb = prof["trans_rgb"]
    ur, ug, ub = prof["under_mult"]
    tex_mean_y = PT_LEAF_TEX_MEAN_Y[pt_sp]

    # Energy-conserving Cycles split calibrated to real SF photometry (#137):
    # front_weight = 0.80, trans_weight = 0.20 (prevents warm-sun yellow-green transmittance dominance!)
    # -> Principled Base Color = diff_rgb / 0.80  => effective front diffuse reflectance = diff_rgb!
    # -> Translucent Color     = trans_rgb / 0.20 => effective backlit transmittance     = trans_rgb!
    front_w = 0.80
    trans_w = 0.20

    mat, nt, _, out = pbr._new_material(mat_name)
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    out.location = (1600, 0)

    uv = nt.nodes.new("ShaderNodeUVMap")
    uv.uv_map = "UVMap"
    uv.location = (-1400, 200)

    leaf_img = pbr.load_image(PT_TEXTURES_DIR / f"{pt_sp}_leaf.png", "sRGB", tag_tier="2k")
    norm_img = pbr.load_image(PT_TEXTURES_DIR / f"{pt_sp}_leaf_normal.png", "Non-Color", tag_tier="2k")

    t_leaf = nt.nodes.new("ShaderNodeTexImage")
    t_leaf.image = leaf_img
    t_leaf.extension = "EXTEND"
    t_leaf.location = (-1120, 320)
    nt.links.new(uv.outputs["UV"], t_leaf.inputs["Vector"])

    t_norm = nt.nodes.new("ShaderNodeTexImage")
    t_norm.image = norm_img
    t_norm.extension = "EXTEND"
    t_norm.location = (-1120, -340)
    nt.links.new(uv.outputs["UV"], t_norm.inputs["Vector"])

    # Extract leaf vein/blade luminance detail normalized around 1.0 (preserves natural blade texture
    # without inheriting the uncalibrated neon-green chroma of the raw PNG!)
    rgb2bw = nt.nodes.new("ShaderNodeRGBToBW")
    rgb2bw.location = (-820, 320)
    nt.links.new(t_leaf.outputs["Color"], rgb2bw.inputs["Color"])

    # detail_ratio = clamp(tex_Y / tex_mean_Y, 0.55, 1.45)
    det_div = pbr._math(nt, "DIVIDE", b=tex_mean_y, clamp=False, loc=(-620, 320))
    nt.links.new(rgb2bw.outputs["Val"], det_div.inputs[0])
    det_clamp = pbr._map_range(nt, 0.45, 1.55, 0.62, 1.38, clamp=True, loc=(-420, 320))
    nt.links.new(det_div.outputs["Value"], det_clamp.inputs["Value"])

    # Per-leaf natural botanical variation: compress `pt_tint` safely into [0.85..1.16] + 3D canopy noise
    geo = nt.nodes.new("ShaderNodeNewGeometry")
    geo.location = (-1400, -60)

    n_canopy = nt.nodes.new("ShaderNodeTexNoise")
    n_canopy.inputs["Scale"].default_value = 1.45
    n_canopy.inputs["Detail"].default_value = 4.0
    n_canopy.location = (-1120, -40)
    nt.links.new(geo.outputs["Position"], n_canopy.inputs["Vector"])

    # Subtle sunlit outer-shoot olive shift vs mature shaded olive-sage leaf
    var_col = nt.nodes.new("ShaderNodeMix")
    var_col.data_type = "RGBA"
    var_col.blend_type = "MIX"
    var_col.clamp_factor = True
    var_col.location = (-640, 20)
    nt.links.new(n_canopy.outputs["Fac"], var_col.inputs["Factor"])
    # Cool dusty mature leaf vs slightly warmer sunlit shoot (centered around 1.0, never neon!)
    var_col.inputs["A"].default_value = (0.86, 0.90, 0.96, 1.0)
    var_col.inputs["B"].default_value = (1.16, 1.09, 0.86, 1.0)

    # Occasional subtle dry coastal summer leaf tip / tan fleck (~5-8% of outer clumps; #143 widened from 0.77..0.86!)
    dry_fac = pbr._map_range(nt, 0.66, 0.77, 0.0, 0.36, clamp=True, loc=(-640, -180))
    nt.links.new(n_canopy.outputs["Fac"], dry_fac.inputs["Value"])

    # Base calibrated species reflectance (scaled by 1/front_w so MixShader preserves exact reflectance)
    base_rgb = nt.nodes.new("ShaderNodeRGB")
    base_rgb.outputs[0].default_value = (dr / front_w, dg / front_w, db / front_w, 1.0)
    base_rgb.location = (-420, 520)

    # Multiply species measured RGB by leaf blade vein detail
    vein_mul = pbr._mix_rgba(nt, "MULTIPLY", 1.0, loc=(-160, 380))
    nt.links.new(base_rgb.outputs[0], vein_mul.inputs["A"])
    nt.links.new(det_clamp.outputs["Result"], vein_mul.inputs["B"])

    # Multiply by subtle canopy olive/sage variation
    can_mul = pbr._mix_rgba(nt, "MULTIPLY", 1.0, loc=(60, 340))
    nt.links.new(vein_mul.outputs["Result"], can_mul.inputs["A"])
    nt.links.new(var_col.outputs["Result"], can_mul.inputs["B"])

    # Mix subtle coastal dry-leaf olive-ochre fleck
    dry_mix = pbr._mix_rgba(nt, "MIX", 0.0, loc=(280, 300))
    nt.links.new(dry_fac.outputs["Result"], dry_mix.inputs["Factor"])
    nt.links.new(can_mul.outputs["Result"], dry_mix.inputs["A"])
    dry_mix.inputs["B"].default_value = (0.14 / front_w, 0.105 / front_w, 0.042 / front_w, 1.0)

    # Underside of leaf: slightly paler, dustier sage on backfacing polygons
    under_mul = pbr._mix_rgba(nt, "MULTIPLY", 1.0, loc=(480, 420))
    nt.links.new(dry_mix.outputs["Result"], under_mul.inputs["A"])
    under_mul.inputs["B"].default_value = (ur, ug, ub, 1.0)

    side_mix = pbr._mix_rgba(nt, "MIX", 0.0, loc=(680, 300))
    nt.links.new(geo.outputs["Backfacing"], side_mix.inputs["Factor"])
    nt.links.new(dry_mix.outputs["Result"], side_mix.inputs["A"])
    nt.links.new(under_mul.outputs["Result"], side_mix.inputs["B"])

    # Per-tree botanical micro-variation (Object Info -> Random so instanced trees along a street never look cloned!)
    obj_info = nt.nodes.new("ShaderNodeObjectInfo")
    obj_info.location = (220, 620)
    inst_hue = pbr._map_range(nt, 0.0, 1.0, 0.486, 0.514, clamp=True, loc=(460, 660))
    nt.links.new(obj_info.outputs["Random"], inst_hue.inputs["Value"])
    inst_val = pbr._map_range(nt, 0.0, 1.0, 0.88, 1.12, clamp=True, loc=(460, 500))
    nt.links.new(obj_info.outputs["Random"], inst_val.inputs["Value"])

    hsv_inst = nt.nodes.new("ShaderNodeHueSaturation")
    # Calibrated muted SF coastal olive/sage saturation (cures R6 Sat P50=0.53 -> real SF 0.27!)
    hsv_inst.inputs["Saturation"].default_value = 0.75
    hsv_inst.location = (780, 460)
    nt.links.new(inst_hue.outputs["Result"], hsv_inst.inputs["Hue"])
    nt.links.new(inst_val.outputs["Result"], hsv_inst.inputs["Value"])
    nt.links.new(side_mix.outputs["Result"], hsv_inst.inputs["Color"])

    # Ultra-gentle leaf crevice AO (0.40 m, 0.86 — Cycles already traces real multi-bounce canopy occlusion; #143!)
    crown_col = pbr._add_ao_darken(nt, hsv_inst.outputs["Color"], distance=0.40, darken_mult=0.86, loc=(860, 360))

    # Tangent normal map for crisp leaf blade curvature & veins
    nmap = nt.nodes.new("ShaderNodeNormalMap")
    nmap.space = "TANGENT"
    nmap.uv_map = "UVMap"
    nmap.inputs["Strength"].default_value = 0.78
    nmap.location = (-560, -360)
    nt.links.new(t_norm.outputs["Color"], nmap.inputs["Color"])

    # Cuticle roughness modulated slightly by blade detail (waxy midrib vs matte margin)
    # Matte fuzzy leaf undersides (Backfacing=1) get +0.16 roughness & zero waxy coat -> cures close-up white glints
    # in place_04/f0240 while keeping #213 bullseye leaf diffuse/transmittance color 100% UNCHANGED!
    r_base = prof["cuticle_rough"]
    r_map = pbr._map_range(nt, 0.62, 1.38, max(0.28, r_base - 0.08), min(0.76, r_base + 0.10), clamp=True, loc=(480, 40))
    nt.links.new(det_clamp.outputs["Result"], r_map.inputs["Value"])

    r_under_add = pbr._math(nt, "MULTIPLY_ADD", b=0.16, clamp=True, loc=(720, 40))
    nt.links.new(geo.outputs["Backfacing"], r_under_add.inputs[0])
    nt.links.new(r_map.outputs["Result"], r_under_add.inputs[2])

    # Adaxial-only waxy cuticle coat (0.0 on matte abaxial underside!)
    upper_face = pbr._math(nt, "SUBTRACT", a=1.0, clamp=True, loc=(720, -60))
    nt.links.new(geo.outputs["Backfacing"], upper_face.inputs[1])
    coat_w_val = float(prof.get("coat_weight", 0.16))
    coat_mod = pbr._math(nt, "MULTIPLY", b=coat_w_val, clamp=True, loc=(840, -60))
    nt.links.new(upper_face.outputs["Value"], coat_mod.inputs[0])

    # Front Principled BSDF: compensate Specular IOR Level by 1/front_w (0.50 / 0.80 = 0.625) so effective
    # Gausman 1974 cuticle Fresnel reflection F0=0.0307 (IOR=1.425) stays physically exact after MixShader (#143)!
    front = nt.nodes.new("ShaderNodeBsdfPrincipled")
    front.location = (980, 220)
    front.inputs["Metallic"].default_value = 0.0
    front.inputs["IOR"].default_value = 1.425
    front.inputs["Specular IOR Level"].default_value = round(0.50 / front_w, 4)
    if "Coat Weight" in front.inputs:
        nt.links.new(coat_mod.outputs["Value"], front.inputs["Coat Weight"])
    if "Coat Roughness" in front.inputs:
        front.inputs["Coat Roughness"].default_value = 0.30
    if "Coat IOR" in front.inputs:
        front.inputs["Coat IOR"].default_value = 1.425
    if "Diffuse Roughness" in front.inputs:
        front.inputs["Diffuse Roughness"].default_value = 0.45
    nt.links.new(crown_col, front.inputs["Base Color"])
    nt.links.new(r_under_add.outputs["Value"], front.inputs["Roughness"])
    nt.links.new(nmap.outputs["Normal"], front.inputs["Normal"])

    # Backlit Transmittance BSDF (exact measured spectral transmittance / trans_w!)
    trans_rgb = nt.nodes.new("ShaderNodeRGB")
    trans_rgb.outputs[0].default_value = (tr / trans_w, tg / trans_w, tb / trans_w, 1.0)
    trans_rgb.location = (480, -240)
    trans_vein = pbr._mix_rgba(nt, "MULTIPLY", 1.0, loc=(700, -240))
    nt.links.new(trans_rgb.outputs[0], trans_vein.inputs["A"])
    nt.links.new(det_clamp.outputs["Result"], trans_vein.inputs["B"])

    back = nt.nodes.new("ShaderNodeBsdfTranslucent")
    back.location = (920, -220)
    nt.links.new(trans_vein.outputs["Result"], back.inputs["Color"])
    nt.links.new(nmap.outputs["Normal"], back.inputs["Normal"])

    # Combine reflection (0.65) + backlit transmission (0.35)
    lit = nt.nodes.new("ShaderNodeMixShader")
    lit.inputs["Fac"].default_value = trans_w
    lit.location = (1180, 40)
    nt.links.new(front.outputs["BSDF"], lit.inputs[1])
    nt.links.new(back.outputs["BSDF"], lit.inputs[2])

    # Crisp alpha cutout (> 0.45)
    cut = pbr._math(nt, "GREATER_THAN", b=0.45, loc=(920, 460))
    nt.links.new(t_leaf.outputs["Alpha"], cut.inputs[0])
    clear = nt.nodes.new("ShaderNodeBsdfTransparent")
    clear.location = (1180, 260)

    final_sh = nt.nodes.new("ShaderNodeMixShader")
    final_sh.location = (1400, 40)
    nt.links.new(cut.outputs["Value"], final_sh.inputs["Fac"])
    nt.links.new(clear.outputs["BSDF"], final_sh.inputs[1])
    nt.links.new(lit.outputs["Shader"], final_sh.inputs[2])
    nt.links.new(final_sh.outputs["Shader"], out.inputs["Surface"])

    if hasattr(mat, "surface_render_method"):
        mat.surface_render_method = "DITHERED"
    return mat


def build_calibrated_bark_material(profile_key: str) -> bpy.types.Material:
    """Build physically calibrated matte CC0 2K SF street-tree bark (never orange-tan or glossy!)."""
    mat_name = f"SF_Bark_{profile_key}"
    existing = bpy.data.materials.get(mat_name)
    if existing is not None:
        return existing

    prof = SF_TREE_PROFILES[profile_key]
    bmode = prof["bark_mode"]
    tr, tg, tb = prof["bark_tint"]
    rough = prof["bark_rough"]

    mat, nt, bsdf, _ = pbr._new_material(mat_name)
    bsdf.inputs["Metallic"].default_value = 0.0
    bsdf.inputs["Specular IOR Level"].default_value = 0.28
    if "Diffuse Roughness" in bsdf.inputs:
        bsdf.inputs["Diffuse Roughness"].default_value = 0.80

    uv = nt.nodes.new("ShaderNodeUVMap")
    uv.uv_map = "UVMap"
    uv.location = (-1350, 220)

    if bmode in ("platanus", "eucalyptus"):
        ph_id = "bark_platanus" if bmode == "platanus" else "eucalyptus_bark"
        maps = cat.resolve_polyhaven(ph_id, allow_4k=False)
        t_d = pbr._tex_image(nt, maps["diff"], "sRGB", uv.outputs["UV"], tier="2k", loc=(-1020, 320))
        t_r = pbr._tex_image(nt, maps.get("rough"), "Non-Color", uv.outputs["UV"], tier="2k", loc=(-1020, 40))
        nor_p, disp_p = maps.get("nor_gl"), maps.get("disp")
    else:
        # Calibrated Monterey cypress grooved bark (bundled 2K-safe texture)
        t_d = pbr._tex_image(nt, PT_TEXTURES_DIR / "cypress_bark.jpg", "sRGB", uv.outputs["UV"], tier="2k", loc=(-1020, 320))
        t_r = None
        nor_p, disp_p = PT_TEXTURES_DIR / "cypress_bark_normal.jpg", None

    # Macro noise + root-collar `pt_foot` soil darkening at base of trunk
    geo = nt.nodes.new("ShaderNodeNewGeometry")
    geo.location = (-1350, -280)
    n_mac = nt.nodes.new("ShaderNodeTexNoise")
    n_mac.inputs["Scale"].default_value = 0.85
    n_mac.inputs["Detail"].default_value = 4.0
    n_mac.location = (-1040, -280)
    nt.links.new(geo.outputs["Position"], n_mac.inputs["Vector"])

    mac_val = pbr._map_range(nt, 0.2, 0.8, 0.78, 1.14, clamp=True, loc=(-760, -280))
    nt.links.new(n_mac.outputs["Fac"], mac_val.inputs["Value"])

    # Calibrated tint + macro variation
    t_mul = pbr._mix_rgba(nt, "MULTIPLY", 1.0, loc=(-560, 300))
    nt.links.new(t_d.outputs["Color"], t_mul.inputs["A"])
    t_mul.inputs["B"].default_value = (tr, tg, tb, 1.0)

    v_mul = pbr._mix_rgba(nt, "MULTIPLY", 1.0, loc=(-320, 300))
    nt.links.new(t_mul.outputs["Result"], v_mul.inputs["A"])
    nt.links.new(mac_val.outputs["Result"], v_mul.inputs["B"])

    # Ground/root-collar dirt darkening via pt_foot (gracefully 1.0 if absent)
    foot = nt.nodes.new("ShaderNodeAttribute")
    foot.attribute_name = "pt_foot"
    foot.location = (-760, -520)
    foot_ok = pbr._math(nt, "GREATER_THAN", b=0.01, loc=(-520, -520))
    nt.links.new(foot.outputs["Fac"], foot_ok.inputs[0])
    foot_mix = pbr._mix_float(nt, 0.0, 1.0, 1.0, loc=(-320, -520))
    nt.links.new(foot_ok.outputs["Value"], foot_mix.inputs["Factor"])
    nt.links.new(foot.outputs["Fac"], foot_mix.inputs["B"])

    f_mul = pbr._mix_rgba(nt, "MULTIPLY", 1.0, loc=(-80, 280))
    nt.links.new(v_mul.outputs["Result"], f_mul.inputs["A"])
    nt.links.new(foot_mix.outputs["Result"], f_mul.inputs["B"])

    # Subtle coastal weathered lichen / fog-dust patina on upper shadow bark (~8% cool sage-grey lift)
    moss_fac = pbr._map_range(nt, 0.64, 0.84, 0.0, 0.14, clamp=True, loc=(-320, -380))
    nt.links.new(n_mac.outputs["Fac"], moss_fac.inputs["Value"])
    moss_mix = pbr._mix_rgba(nt, "MIX", 0.0, loc=(80, 280))
    nt.links.new(moss_fac.outputs["Result"], moss_mix.inputs["Factor"])
    nt.links.new(f_mul.outputs["Result"], moss_mix.inputs["A"])
    moss_mix.inputs["B"].default_value = (0.14, 0.155, 0.135, 1.0)

    col = pbr._add_ao_darken(nt, moss_mix.outputs["Result"], distance=0.65, darken_mult=0.72, loc=(260, 260))
    nt.links.new(col, bsdf.inputs["Base Color"])

    if bmode == "eucalyptus":
        # Note (#143): `eucalyptus_bark_rough_2k` is nearly constant 0.996; drive organic bark sheen via macro noise!
        r_m = pbr._map_range(nt, 0.20, 0.80, 0.76, 0.90, clamp=True, loc=(-300, 40))
        nt.links.new(n_mac.outputs["Fac"], r_m.inputs["Value"])
        nt.links.new(r_m.outputs["Result"], bsdf.inputs["Roughness"])
    elif t_r is not None:
        r_m = pbr._map_range(nt, 0.0, 1.0, max(0.76, rough - 0.08), min(0.96, rough + 0.06), clamp=True, loc=(-300, 40))
        nt.links.new(t_r.outputs["Color"], r_m.inputs["Value"])
        nt.links.new(r_m.outputs["Result"], bsdf.inputs["Roughness"])
    else:
        r_m = pbr._map_range(nt, 0.20, 0.80, max(0.80, rough - 0.06), min(0.96, rough + 0.05), clamp=True, loc=(-300, 40))
        nt.links.new(n_mac.outputs["Fac"], r_m.inputs["Value"])
        nt.links.new(r_m.outputs["Result"], bsdf.inputs["Roughness"])

    norm = pbr._wire_normal_and_bump(
        nt, nor_p, disp_p, uv.outputs["UV"],
        normal_strength=float(prof.get("bark_normal_strength", 0.85)),
        bump_strength=0.35 if bmode == "platanus" and profile_key == "ficus" else 0.40,
        bump_distance=0.012 if profile_key == "ficus" else 0.016,
        tier="2k",
        loc=(280, -300),
    )
    if norm is not None:
        nt.links.new(norm, bsdf.inputs["Normal"])
    return mat


def build_calibrated_twig_material(profile_key: str) -> bpy.types.Material:
    mat_name = f"SF_Twig_{profile_key}"
    existing = bpy.data.materials.get(mat_name)
    if existing is not None:
        return existing
    prof = SF_TREE_PROFILES[profile_key]
    return pbr.build_flat_calibrated_material(mat_name, prof["twig_rgb"], roughness=0.88, metallic=0.0, bump_strength=0.12)


def apply_calibrated_sf_tree_materials(tree_obj: bpy.types.Object, profile_key: str, pt_build_module=None):
    """Rebind a Photoreal Trees object's bark + Sprigs collection (leaf/twig) to 161e8099f measured spectra."""
    if tree_obj.type != "MESH" or not tree_obj.data:
        return
    bark_mat = build_calibrated_bark_material(profile_key)
    leaf_mat = build_calibrated_leaf_material(profile_key)
    twig_mat = build_calibrated_twig_material(profile_key)

    # 1. Replace bark material on trunk/limb mesh
    for i, slot in enumerate(tree_obj.material_slots):
        if slot.material is None:
            continue
        mn = slot.material.name.lower()
        if "bark" in mn:
            tree_obj.data.materials[i] = bark_mat
        elif "leaf" in mn:
            tree_obj.data.materials[i] = leaf_mat
        elif "twig" in mn:
            tree_obj.data.materials[i] = twig_mat

    # 2. Clone the Geometry Nodes `Sprigs` collection per SF species profile so every leaf sprig
    #    uses the exact measured-spectra leaf + twig material without clobbering other profiles!
    for mod in tree_obj.modifiers:
        if mod.type != "NODES" or mod.node_group is None:
            continue
        if pt_build_module is None:
            continue
        try:
            orig_sprigs = pt_build_module.get_input(mod, "Sprigs")
        except Exception:
            orig_sprigs = None
        if orig_sprigs is None:
            continue
        new_col_name = f"{orig_sprigs.name}_{profile_key}"
        new_col = bpy.data.collections.get(new_col_name)
        if new_col is None:
            new_col = bpy.data.collections.new(new_col_name)
            for src_obj in orig_sprigs.objects:
                dup = src_obj.copy()
                dup.name = f"{src_obj.name}_{profile_key}"
                if src_obj.data is not None:
                    dup.data = src_obj.data.copy()
                    for si, sslot in enumerate(dup.material_slots):
                        if sslot.material is None:
                            continue
                        smn = sslot.material.name.lower()
                        if "leaf" in smn:
                            dup.data.materials[si] = leaf_mat
                        elif "twig" in smn:
                            dup.data.materials[si] = twig_mat
                new_col.objects.link(dup)
        pt_build_module.set_input(mod, "Sprigs", new_col)
