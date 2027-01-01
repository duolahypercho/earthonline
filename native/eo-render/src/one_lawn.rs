//! (`--one-lawn`, off by default; with `--clump-sward`) The mown lawn as one canopy from the
//! feet to the horizon.
//!
//! - **One colour.** The clump blades and the ground under and past them take their albedo from
//!   the same function of the place (one_lawn.wgsl `ol_turf`): the measured turf colour of
//!   data/lawn-care.json, its straw share by the lawn's use, the lawn field's patches round it.
//!   Blades vary round that with a mean of one. Soil shows only where the field finds wear.
//!   Near the eye, where single blades can be told apart, the ground between them is the 4K
//!   scan's floor (`ol_floor`); past 30 m it is the canopy's mean.
//! - **One light.** The blades take the sun and the sky by the leaf area above the point
//!   (lawn_blades_sward_light.rs: FAO-56 leaf area, Campbell's leaf angles, Beer-Lambert), each
//!   term's mean over the blades seen being 1, on the terrain's normal, with the ground's
//!   roughness; the hand-set root shading, occlusion and albedo of the clump shader are not used.
//!   The light through the leaves is given to blades and ground alike.
//! - **Nothing is darkened twice**: the canopy model and the measured canopy colour hold the
//!   lawn's own shade, so the clump blades cast into no sun map (trees and walls still shade
//!   blades and ground alike).
//! - **Cover without a ring.** Blades are mown to the lawn's height; tufts a square metre thin
//!   as 1 / d^2 past 5.5 m by a rank of their own, over both lattices of the cull, and the
//!   survivors widen by what was left out, up to three pixels. Past 30 m the tufts sink into the
//!   ground (to 44 m, where the cull ends).
//! - The blades cast into no map, so the cull takes the view's frustum, not the sun pages'.
//!
//! The paved edges' rim tufts, the wall feet, the trees' mulch and the wild grassland stay.
//! The lawn drawn by the clump cull is the mapped mown grass, so it takes the `park` row: the
//! terrain carries no finer use, and the other rows wait for that.
//!
//! Live: `grass/lawn.height_m`, `.cover`, `.dryness` (eo-assets data/settings.json), read at
//! the eye each frame. The draws get dryness and cover in the look uniform's `veil_tint.w`,
//! which no shader reads otherwise; the cull gets height and cover in `LbParams.cam.w`.
//!
//! Not covered: the screen-space ambient occlusion still falls on the blades over the canopy
//! model (look_light.wgsl has no way out of it from here); unmeasured without a capture.
//!
//! Off: no shader text, buffer or frame differs.

use std::sync::OnceLock;

pub mod detail;

pub const SWITCH: &str = "--one-lawn";
pub const NO_SWITCH: &str = "--no-one-lawn";
pub const RECORD: &str = "grass/lawn";
pub const HEIGHT: &str = "grass/lawn.height_m";
pub const COVER: &str = "grass/lawn.cover";
pub const DRYNESS: &str = "grass/lawn.dryness";

/// The field's mean dryness stress over 8 km of ground (2,000,000 points of `cs_field`), so
/// the noise round a use's cured share leaves its mean.
const STRESS_MEAN: f32 = 0.176;
/// Within this distance every cell holds its six tufts. INFERRED: at 5.5 m a 4 mm blade is
/// under a pixel wide at 1080 lines; with 6 m a 32:9 view looking 20 degrees down asked for
/// 114,963 tufts, over the cap (test `the_tufts_stay_under_the_cap`).
const NEAR_M: f32 = 5.5;

/// Whether the command line asks for it (the last of the pair wins).
pub fn asked<S: AsRef<str>>(args: &[S]) -> bool {
    args.iter().rev().find_map(|a| match a.as_ref() {
        SWITCH => Some(true),
        NO_SWITCH => Some(false),
        _ => None,
    }) == Some(true)
}

pub fn on() -> bool {
    static S: OnceLock<bool> = OnceLock::new();
    *S.get_or_init(|| asked(&std::env::args().collect::<Vec<_>>()))
}

/// One use's lawn (data/lawn-care.json).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Care {
    pub height_m: f32,
    pub cured: f32,
    pub wear: f32,
}

struct Table {
    uses: Vec<(String, Care)>,
    default: Care,
    green: [f32; 3],
    straw: [f32; 3],
}

fn table() -> &'static Table {
    static T: OnceLock<Table> = OnceLock::new();
    T.get_or_init(|| {
        let v: serde_json::Value = serde_json::from_str(include_str!("../data/lawn-care.json")).expect("data/lawn-care.json");
        let number = |at: &serde_json::Value| at["value"].as_f64().expect("data/lawn-care.json: a value") as f32;
        let uses: Vec<(String, Care)> = v["uses"]
            .as_array()
            .expect("data/lawn-care.json: uses")
            .iter()
            .map(|u| (u["use"].as_str().expect("a use").to_owned(), Care { height_m: number(&u["height_m"]), cured: number(&u["cured"]), wear: number(&u["wear"]) }))
            .collect();
        let default = v["default_use"].as_str().and_then(|d| uses.iter().find(|u| u.0 == d)).expect("data/lawn-care.json: default_use").1;
        let c = &v["colours"];
        let green: [f32; 3] = std::array::from_fn(|i| c["green"]["value"][i].as_f64().expect("a green") as f32);
        let luma = |c: [f32; 3]| 0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2];
        let (rg, bg) = (number(&c["straw_rg"]), number(&c["straw_bg"]));
        let g = luma(green) * number(&c["straw_over_green_luma"]) / luma([rg, 1.0, bg]);
        Table { uses, default, green, straw: [g * rg, g, g * bg] }
    })
}

/// The row of a mapped use; the table's default for one it does not hold.
pub fn care(of: &str) -> Care {
    let t = table();
    t.uses.iter().find(|u| u.0 == of).map_or(t.default, |u| u.1)
}

/// The row the drawn lawn takes (module doc).
pub fn drawn_care() -> Care {
    table().default
}

/// What the cull and the draws are told this frame.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Live {
    pub height_m: f32,
    pub cover: f32,
    pub dryness: f32,
}

impl Live {
    pub fn own() -> Self {
        let c = drawn_care();
        Self { height_m: c.height_m, cover: 1.0, dryness: c.cured }
    }

    /// `LbParams.cam.w` (one_lawn.wgsl `ol_height`, `ol_cover`).
    pub fn cull_lane(self) -> f32 {
        (self.cover * 100.0).round() + self.height_m.clamp(0.001, 0.999)
    }

    /// The look uniform's `veil_tint.w` (one_lawn.wgsl `ol_care`).
    pub fn look_lane(self) -> f32 {
        (self.cover * 100.0).round() + 0.5 * self.dryness.clamp(0.0, 1.0)
    }
}

/// The live numbers at (x, z) metres: the settings', the use's where nothing sets them.
pub fn live(x: f64, z: f64) -> Live {
    use crate::veg_family::catalog::plant_settings as plants;
    let own = Live::own();
    plants::with_settings(|s| {
        let here = plants::ground(s, x, z);
        let n = |id: &str, own: f32| plants::number(s, id, &here, own as f64) as f32;
        Live { height_m: n(HEIGHT, own.height_m), cover: n(COVER, own.cover), dryness: n(DRYNESS, own.dryness) }
    })
    .unwrap_or(own)
}

/// The existing scoped camera read also selects the close material, only at places
/// that ask for it. Keep culling, canopy cover and the default uniform unchanged.
pub fn look_lane_at(x: f64, z: f64) -> f32 {
    use crate::veg_family::catalog::plant_settings as plants;
    if !detail::on() {
        return live(x, z).look_lane();
    }
    let own = Live::own();
    plants::with_settings(|s| {
        let here = plants::ground(s, x, z);
        let lane = Live {
            cover: plants::number(s, COVER, &here, own.cover as f64) as f32,
            dryness: plants::number(s, DRYNESS, &here, own.dryness as f64) as f32,
            ..own
        };
        detail::pack(lane.look_lane(), plants::number(s, detail::STRENGTH, &here, 0.) as f32)
    }).unwrap_or_else(|| own.look_lane())
}

/// Say that the running renderer reads the record.
pub fn declare() {
    let mut s = eo_data::material_live::store();
    if s.add_settings().is_ok() {
        s.set_drawn(RECORD);
    }
}

/// The constants and functions (after clump_sward.wgsl).
pub fn wgsl() -> String {
    let t = table();
    let c = drawn_care();
    use crate::lawn_blades::{R0_FADE_START_M, R0_MAX_M, RING0_PITCH_M, RING1_PITCH_M};
    let cells = |pitch: f32| 1.0 / (pitch * pitch);
    let v = |c: [f32; 3]| format!("vec3<f32>({:?}, {:?}, {:?})", c[0], c[1], c[2]);
    format!(
        "\nconst OL_TUFTS_M2: f32 = {:?};\nconst OL_CELLS_M2: vec2<f32> = vec2<f32>({:?}, {:?});\nconst OL_R0_M: vec2<f32> = vec2<f32>({:?}, {:?});\nconst OL_GREEN: vec3<f32> = {};\nconst OL_STRAW: vec3<f32> = {};\nconst OL_CURE: f32 = {:?};\nconst OL_HEIGHT_M: f32 = {:?};\nconst OL_WEAR: f32 = {:?};\nconst OL_LAI_PER_M: f32 = {:?};\nconst OL_STRESS_MEAN: f32 = {STRESS_MEAN:?};\nconst OL_NEAR_M: f32 = {NEAR_M:?};\n{}{}{}",
        6.0 * cells(RING0_PITCH_M),
        cells(RING0_PITCH_M),
        cells(RING1_PITCH_M),
        R0_FADE_START_M,
        R0_MAX_M,
        v(t.green),
        v(t.straw),
        c.cured,
        c.height_m,
        c.wear,
        crate::lawn_blades::sward::light::LAI_PER_M as f32,
        crate::lawn_blades::sward::light::constants(),
        crate::wgsl!("lawn_blades_sward_light.wgsl"),
        crate::wgsl!("one_lawn.wgsl"),
    )
}

fn swap(src: &str, anchor: &str, with: &str) -> String {
    assert!(src.matches(anchor).count() == 1, "--one-lawn: the shader changed, `{anchor}` is not there once");
    src.replacen(anchor, with, 1)
}

/// Everything from `from` up to (not with) `to` replaced by `with`.
fn span(src: &str, from: &str, to: &str, with: &str) -> String {
    for a in [from, to] {
        assert!(src.matches(a).count() == 1, "--one-lawn: the shader changed, `{a}` is not there once");
    }
    let (head, rest) = src.split_once(from).expect("counted");
    let (_, tail) = rest.split_once(to).unwrap_or_else(|| panic!("--one-lawn: `{to}` comes before `{from}`"));
    format!("{head}{with}{to}{tail}")
}

/// The turf and straw blades' albedo, over the clump shader's (its rosettes, clover and wall
/// stalks keep their own colours, its wall feet their shade).
const BLADE_ALBEDO: &str = "    if (blade_kind < 1.5) {
        alb = ol_blade_albedo(fld, root.xz, kind_h, s3, ol_lane);
    }
";

/// The fragment's light, in place of every hand-set term.
const BLADE_LIGHT: &str = "    // (the canopy model holds the blades' shade on each other)
    lk_no_contact_shadow = true;
    let mu_sun = dot(n_terr, sun_l);
    let gc = ol_blade_light(t_v, dot(v, n_terr), mu_sun, in.edge_info.x, distance(in.world, frame.cam_pos.xyz));
    var s: Surface;
    s.albedo = in.leaf_alb;
    s.rough = ol_rough(in.edge_info.y);
    s.metal = 0.0;
    s.ao = gc.y;
    s.n = n_terr;
    s.alpha = 1.0;
    s.env = 0;

    let trans = look.key.xyz * (max(mu_sun, 0.0) * s_vis / LK_PI) * in.leaf_alb * ol_trans(v, sun_l) * gc.x;
    var m: Material;
    m.base = vec4<f32>(1.0);
    m.emissive = vec4<f32>(trans / max(lk_practical_gain(), 1e-4), 0.0);
    m.params = vec4<f32>(s.rough, 0.0, 1.0, 0.0);
    m.layer = 0;
    m.flags = 0u;
    m.rough_flatten = 0.0;
    m.thin_absorption = 0.0;
    lm_key_vis = gc.x;

";

/// What the blades leave in the scene colour's alpha, which nothing else in the frame reads
/// (opaque draws leave 1): exact in 16 bits.
pub const BLADE_ALPHA: f32 = 1.0 - 1.0 / 512.0;

/// The light field's scene colour (group 1; 7 to 9 are `--light-field-link-history`'s).
pub const FIELD_BINDING: u32 = 10;

/// The light field's feed (light_field.wgsl) with the blades' texels free of the screen's own
/// occlusion. The composite gives the ground between the blades the traced light whole; the
/// blades, drawn after it, took theirs times what the screen's rays found between blades, on top
/// of the canopy model's shade: in a tree's shadow they stood at a third of the ground's light.
/// What stands near still counts: the traced contact pass follows the feed.
pub fn field(source: &str) -> String {
    let s = swap(source, "    let src = textureLoad(lf_ao_in, hp, 0);\n", "    let src = ol_open(hp, textureLoad(lf_ao_in, hp, 0));\n");
    format!(
        "{s}
@group(1) @binding({FIELD_BINDING}) var ol_scene: texture_2d<f32>;
// (`--one-lawn`) lf.cam.w: 1 with the repair
fn ol_open(hp: vec2<i32>, src: vec4<f32>) -> vec4<f32> {{
    let last = vec2<i32>(lf.size.zw) - 1;
    var lawn = false;
    for (var k = 0; k < 4; k++) {{
        lawn = lawn || textureLoad(ol_scene, min(hp * 2 + vec2<i32>(k & 1, k >> 1), last), 0).a == {BLADE_ALPHA:?};
    }}
    return vec4<f32>(src.rgb, select(src.a, 1.0, lawn && lf.cam.w > 0.5));
}}
"
    )
}

/// The clump blades' draw source with the switch (the city's, not the surveyed cut's).
pub fn blades(src: &str) -> String {
    let s = swap(
        src,
        "    var h = tuft_h * crown_h * mix(0.78, 1.24, s2) * smooth_grow;",
        "    var h = tuft_h * mix(0.85, 1.15, s2) * smooth_grow;",
    );
    let s = swap(
        &s,
        "    var half_w = mix(0.0022, 0.0044, s3) * w_scale * cov_scale * smooth_grow;\n    half_w = max(half_w, dist * 0.00070);\n",
        "    var half_w = ol_half_w(s3, dist) * smooth_grow;\n",
    );
    // no dark thatch; straw leaves at the lawn's cured share
    let s = swap(&s, "    var blade_kind = 0.0;\n", "    let ol_lane = ol_care(look.veil_tint.w);\n    let ol_cured = ol_cure(fld, ol_lane.x);\n    var blade_kind = 0.0;\n");
    let s = swap(&s, "} else if (kind_h < thatch_cut) {", "} else if (false) {");
    let s = swap(&s, "} else if (kind_h < thatch_cut + straw_cut) {", "} else if (kind_h < ol_cured) {");
    let wall = "    if (wall_k > 0.02 && blade_kind < 0.5) {";
    let s = swap(&s, wall, &format!("{BLADE_ALBEDO}{wall}"));
    let s = swap(&s, "    out.edge_info = vec3<f32>(flush_edge_w, wall_k, f_stress);", "    out.edge_info = vec3<f32>(tuft_h, ol_cured, f_stress);");
    let s = span(&s, "    // Physical direct-vs-sky contrast gate", "    return look_light(s, m, v, in.world, n_terr, 0u);", BLADE_LIGHT);
    let s = swap(&s, "        discard;\n    }\n    return c;\n", &format!("        discard;\n    }}\n    return vec4<f32>(c.rgb, {BLADE_ALPHA:?});\n"));
    let source = format!("{s}{}", wgsl());
    if detail::on() { detail::blades(&source) } else { source }
}

/// The far lattice's further tufts (the near lattice has its own loop), before the root's own
/// emit: the rest of `ol_cell_count`, each where no paving is.
const FAR_TUFTS: &str = "    if (!is_ring0 && trunk_clear > 0.08) {
        var ol_pos: array<vec3<f32>, 5>;
        var ol_h: array<f32, 5>;
        var ol_seed: array<f32, 5>;
        var ol_extra = 0u;
        for (var k = 1u; k <= 5u; k = k + 1u) {
            let sh0 = lb_hash_cell(wx_i, wz_i, ring_salt ^ (0x9e3779b9u * (k + 12u)));
            let part = ol_present(ol_n, f32(k), sh0);
            if (part < 0.08) {
                continue;
            }
            let sh1 = lb_hash_cell(wx_i, wz_i, ring_salt ^ (0x85ebca6bu * (k + 13u)));
            let sh2 = lb_hash_cell(wx_i, wz_i, ring_salt ^ (0xc2b2ae35u * (k + 15u)));
            let sh3 = lb_hash_cell(wx_i, wz_i, ring_salt ^ (0x27d4eb2fu * (k + 17u)));
            let cu = fract(h0 + f32(k) * 0.75487766 + (sh1 - 0.5) * 0.20);
            let cv = fract(h1 + f32(k) * 0.56984029 + (sh3 - 0.5) * 0.20);
            let sx = (f32(wx_i) + 0.06 + 0.88 * cu) * pitch;
            let sz = (f32(wz_i) + 0.06 + 0.88 * cv) * pitch;
            let s_loc = vec2<f32>(sx, sz) - lb.grid_origin.xy - vec2<f32>(f32(cx_i), f32(cz_i)) * chunk_m;
            let smx = i32(floor(s_loc.x * mask_scale));
            let smz = i32(floor(s_loc.y * mask_scale));
            if (smx < 0 || smz < 0 || smx >= LB_MASK_SIDE_I || smz >= LB_MASK_SIDE_I || lb_mask_bit(chunk, smx, smz)) {
                continue;
            }
            var sy = y - (n.x * (sx - wx) + n.z * (sz - wz)) / max(n.y, 0.29);
            if (ov_slot != 0xffffffffu) {
                let s_ov = lb_ov_height(ov_slot, s_loc, chunk_m);
                if (s_ov.x > 0.5 && s_ov.z > sy + 0.004) {
                    sy = s_ov.z;
                }
            }
            ol_pos[ol_extra] = vec3<f32>(sx, sy, sz);
            ol_h[ol_extra] = ol_height(lb.cam.w) * mix(0.85, 1.15, sh3) * clamp(h_boost, 0.85, 1.25) * mulch_h_mul * wear_h_mul * edge_k * ring_fade * sqrt(part);
            ol_seed[ol_extra] = sh2;
            ol_extra = ol_extra + 1u;
        }
        let base_slot = atomicAdd(&lb_args[1], 1u + ol_extra);
        if (base_slot >= lb.grid_dims.z) {
            atomicMin(&lb_args[1], lb.grid_dims.z);
            return;
        }
        lb_tufts[base_slot] = lb_make_tuft(vec4<f32>(root, h), packed_n, out_lush, w_scale, h2);
        for (var e = 0u; e < ol_extra; e = e + 1u) {
            let s = base_slot + 1u + e;
            if (s >= lb.grid_dims.z) {
                atomicMin(&lb_args[1], lb.grid_dims.z);
                break;
            }
            lb_tufts[s] = lb_make_tuft(vec4<f32>(ol_pos[e], ol_h[e]), packed_n, out_lush, w_scale, ol_seed[e]);
        }
        return;
    }
";

/// The clump cull's source with the switch. Heights: the lawn's own, the wall feet keeping
/// their unmown height. Counts: `ol_cell_count` in place of the rings' own thinning and fades.
pub fn cull(src: &str) -> String {
    let each = [
        ("if (LB_LAWN_PHOTOREAL && dist > 11.0) {", "if (false) {"),
        ("ring_fade = 1.0 - smoothstep(lb.radii.x, lb.radii.y, dist);", "ring_fade = 1.0;"),
        ("if (h2 > keep_prob) {", "if (false) {"),
        ("thin_w_mul = clamp(1.0 / sqrt(max(keep_prob, 0.25)), 1.0, 1.38);", "thin_w_mul = 1.0;"),
        ("ring_fade = enter * exit;", "ring_fade = exit;"),
        ("wear_keep = mix(cs_keep_prob(cs_w, cs_shelter), pbr_keep, pbr0.valid * pbr_near);", "wear_keep = 1.0 - ol_open(cs_w, ol_cover(lb.cam.w)) * (1.0 - cs_shelter);"),
        ("wear_bare_cull = select(cs_w.bare * (1.0 - 0.65 * cs_shelter), 0.0, cs_pbr_active && dist < 16.0);", "wear_bare_cull = 0.0;"),
        ("wear_h_mul = select(cs_height_mul(cs_w, cs_shelter), macro_h * pbr_h, cs_pbr_active);", "wear_h_mul = mix(1.0, 0.75, ol_open(cs_w, ol_cover(lb.cam.w)));"),
        (
            "let base_h = mix(0.066, 0.116, h3) * h_boost * mulch_h_mul * wear_h_mul;",
            "let ol_n = ol_cell_count(is_ring0, dist);\n    let base_h = select(ol_height(lb.cam.w) * mix(0.85, 1.15, h3) * clamp(h_boost, 0.85, 1.25), mix(0.066, 0.116, h3) * h_boost, wall_foot) * mulch_h_mul * wear_h_mul;",
        ),
        (
            "let h = base_h * edge_k * ring_fade;\n    if (h < 0.014) {",
            "let h = base_h * edge_k * ring_fade * sqrt(ol_present(ol_n, 0.0, lb_hash_cell(wx_i, wz_i, ring_salt ^ 0x6f1bu)));\n    if (h < 0.003) {",
        ),
        ("let sub_max_d = max(select(11.8, select(16.2, 17.5, flush_edge), edge_rich), mix(11.8, 17.6, cg_hill));", "let sub_max_d = lb.radii.y;"),
        ("let in_gap = !cs_pbr_active && clump_f < 0.24 && cs_w_root.thin > 0.25;", "let in_gap = false;"),
        ("let in_deep_gap = !cs_pbr_active && clump_f < 0.14 && cs_w_root.thin > 0.40;", "let in_deep_gap = false;"),
        (
            "let sub_fade = 1.0 - smoothstep(f0 + j_dist, f1 + j_dist, dist);",
            "let sub_fade = ol_present(ol_n, f32(k), lb_hash_cell(wx_i, wz_i, ring_salt ^ (0x9e3779b9u * (k + 22u))));",
        ),
        ("} else if (wear_keep < 0.98) {", "} else if (false) {"),
        ("let sub_pbr_keep = mix(smoothstep(0.12, 0.44, spbr.grass_cover), 1.0, 0.35 * cs_pbr_shelter);", "let sub_pbr_keep = 1.0;"),
        ("sub_pbr_h = mix(0.62, 1.15, smoothstep(0.14, 0.72, spbr.grass_cover));", "sub_pbr_h = 1.0;"),
        (
            "let sh = mix(0.062, 0.112, sh3) * h_boost * mulch_h_mul * wear_h_mul * sub_pbr_h * edge_k * ring_fade * sqrt(sub_fade);\n            if (sh < 0.014) {",
            "let sh = select(ol_height(lb.cam.w) * mix(0.85, 1.15, sh3) * clamp(h_boost, 0.85, 1.25), mix(0.062, 0.112, sh3) * h_boost, wall_foot) * mulch_h_mul * wear_h_mul * sub_pbr_h * edge_k * ring_fade * sqrt(sub_fade);\n            if (sh < 0.003) {",
        ),
        (
            "let sh = mix(0.078, 0.148, sh3) * h_boost * mulch_h_mul * wear_h_mul * edge_k * ring_fade * sqrt(hill_fade);\n                if (sh < 0.018) {",
            "let sh = ol_height(lb.cam.w) * mix(0.85, 1.15, sh3) * clamp(h_boost, 0.85, 1.25) * mulch_h_mul * wear_h_mul * edge_k * ring_fade * sqrt(hill_fade);\n                if (sh < 0.003) {",
        ),
    ];
    let s = each.iter().fold(src.to_owned(), |s, (anchor, with)| swap(&s, anchor, with));
    let emit = "    let slot = atomicAdd(&lb_args[1], 1u);\n";
    let s = swap(&s, emit, &format!("{FAR_TUFTS}{emit}"));
    let source = format!("{s}{}", wgsl());
    if detail::fine() { detail::fine_cull(&source) } else { source }
}

/// The ground's lawn with the switch: the blades' own albedo and roughness, no painted
/// crevice shade, distance darkening or sky tint; the trees' mulch as before.
const GROUND: &str = "    let ol_lane = ol_care(look.veil_tint.w);
    let ol_a = ol_floor(ol_ground_albedo(f, p, fw, ol_lane), ol_scan, scan_ao, dist);
    let ol_k = mask * (1.0 - mulch_w);
    (*s).albedo = mix((*s).albedo, mix(ol_a, col, mulch_w), mask);
    (*s).rough = mix((*s).rough, mix(ol_rough(ol_cure(f, ol_lane.x)), target_rough, mulch_w), mask);
    (*s).ao = mix((*s).ao, mix(1.0, target_ao, mulch_w), mask);
    // (a little of the scan's relief, zero in the mean)
    (*s).n = normalize(mix((*s).n, normalize(mix(n, (*s).n, 0.35)), ol_k));
    ol_emit = look.key.xyz * (max(dot(n, sun_l), 0.0) * sh_vis / LK_PI) * ol_a * ol_trans(v, sun_l) * ol_k;
}
";

/// The city shader's source with the switch.
pub fn ground(src: &str) -> String {
    let s = swap(
        src,
        "    (*s).albedo = mix((*s).albedo, col, mask);\n    (*s).rough = mix((*s).rough, target_rough, mask);\n    (*s).ao = mix((*s).ao, target_ao, mask);\n}\n",
        GROUND,
    );
    let scan = "        scan_ao = clamp(p_ao, 0.26, 1.02);\n";
    let s = swap(&s, scan, &format!("{scan}        ol_scan = vec4<f32>(p_alb, 2.0 - clamp(self_cover, 0.0, 1.0));\n"));
    let call = "cs_apply_ground(&s, in.world, n, in.color, canopy, dpx, dpy, is_park, pre_lw);";
    let s = swap(&s, call, &format!("{call}\n        m.emissive = vec4<f32>(m.emissive.rgb + ol_emit / max(lk_practical_gain(), 1e-4), m.emissive.w);"));
    let source = format!("{s}\n// sf:TURF&CLUMP_SWARD+\nvar<private> ol_emit: vec3<f32>;\nvar<private> ol_scan: vec4<f32>;\n{}\n// sf:end\n", wgsl());
    if detail::on() { detail::ground(&source) } else { source }
}

#[cfg(test)]
#[path = "one_lawn_tests.rs"]
mod tests;
