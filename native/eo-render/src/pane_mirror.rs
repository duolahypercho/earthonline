//! What a pane one can see through mirrors (look.rs `BLEND_GLASS_RT_HOOK`): a bay window over a room
//! one can walk into, a shop front, a lobby. Four switches, all off by default, all live in the lab.
//!
//! `--pane-ray-on-line` (`--no-pane-ray-on-line`): a mirror ray that meets the window's own recess, a
//! soffit or a pier within 0.90 m starts again past it. It started again 0.68 m out from the glass,
//! off its own line, so the mirrored street jumped where such an edge begins: a level cut across the
//! bay, each tree there twice (25 to 48 pixels apart in the home's view 01). Now it goes on along its
//! own line until it is that far out, as the opaque panes' ray does (rt_reflect.wgsl `rr_glass_hit`).
//! As many rays as before.
//!
//! `--pane-leaves` (`--no-pane-leaves`; with `--glass-detail` and the traced leaf shadows): the ray
//! meets the trees' own leaves and the walls' relief, as the opaque panes' does (`rr_leaf_hit`), not
//! the trees' closed stand-ins. One ray more a pixel of such glass.
//!
//! `--pane-hit-light` (`--no-pane-hit-light`; with `--source-lighting`): what the ray meets is lit as
//! the same surface is where the eye sees it. It took 0.72 of the open sky wherever it stood and
//! nothing from the street, so a mirrored trunk or a wall in shade went black and flat. Now it takes
//! the ambient volume and the sunlit ground's light at its own place (`pm_irradiance`, look_light.wgsl's
//! terms). A leaf (`--pane-leaves`) takes light on both faces and passes some through (LOPEX93, as
//! props_draw.wgsl and draw.wgsl have it), and its sun is hidden by leaves and walls, not by the closed
//! stand-in it stands inside, which kept nearly every mirrored leaf in the dark. A window across the
//! street mirrors its own street: one ray and its sun more for such a window, none for a leaf.
//! The opaque panes (rt_reflect.wgsl) read the light cache at a hit and have such windows already: there
//! the switch gives the leaf this light, with the cache's in place of the volume's.
//!
//! `--pane-hit-scan` (`--no-pane-hit-scan`): a building's wall or roof in the pane wears the scan the
//! eye sees on it (cc0.wgsl), filtered to the ray's own footprint, not the small baked layer under it.
//! No ray more.
//!
//! `--no-pane-past-stand-ins` (`--pane-past-stand-ins`, on by default; with `--glass-detail`): the
//! mirror ray of every pane, see-through or not, passes over the closed stand-in of a tree whose own
//! leaves it looks for. `--glass-detail` said so, but only the trace of `--photoreal` did it
//! (rt_scene.wgsl `rt_solid_hit`): in the other one the ray met the smooth lobes of the stand-in
//! first wherever they stood before a leaf, a flat grey tree with patches of leaves in it.

//!
//! `--no-pane-leaf-depth` (`--pane-leaf-depth`, on with `--pane-leaves` and `--pane-hit-light`): a
//! mirrored leaf stands as deep in its crown as the leaf in the street does. Every tree's cards carry
//! the light their own crown leaves them, worked out from its leaf area (eo-props `crown_bake.rs`), and
//! the street darkens a leaf by its height as well (props_draw.wgsl `PR_CROWN_KL`). The ray's copy of the
//! cards had neither, and a leaf that lets half its light through hardly changes with its tilt: the
//! inside of every mirrored tree was one even tone. The light is packed at the start
//! ([`crate::rt_leaf::pack_shade`]); the lab toggle `pane_leaf_depth` takes it out of the shaders.

pub const SWITCHES: [&str; 12] = [
    "--pane-ray-on-line",
    "--no-pane-ray-on-line",
    "--pane-leaves",
    "--no-pane-leaves",
    "--pane-hit-light",
    "--no-pane-hit-light",
    "--pane-hit-scan",
    "--no-pane-hit-scan",
    "--pane-past-stand-ins",
    "--no-pane-past-stand-ins",
    "--pane-leaf-depth",
    "--no-pane-leaf-depth",
];

pub fn accepts(arg: &str) -> bool {
    SWITCHES.contains(&arg)
}

/// What a see-through pane's trace is made of.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct Parts {
    on_line: bool,
    leaves: bool,
    light: bool,
    scan: bool,
}

/// The last of the pair at `k` that `args` name: on, off, or neither.
fn named<S: AsRef<str>>(args: &[S], k: usize) -> Option<bool> {
    args.iter().rev().find_map(|a| SWITCHES[k..k + 2].iter().position(|s| *s == a.as_ref())).map(|at| at == 0)
}

/// The four switches of the see-through panes as `args` leave them.
fn asked<S: AsRef<str>>(args: &[S]) -> [bool; 4] {
    [0, 2, 4, 6].map(|k| named(args, k) == Some(true))
}

/// Whether a pane's mirror ray passes over the stand-ins of trees that have leaves.
pub(crate) fn past_stand_ins() -> bool {
    #[cfg(test)]
    if let Some(on) = PAST.with(|p| p.get()) {
        return on;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let on = *ON.get_or_init(|| named(&std::env::args().collect::<Vec<_>>(), 8) != Some(false));
    crate::lab::toggle_bool("pane_past_stand_ins", on)
}

/// Whether the traced cards carry their light from the crown: decided at the start, where they are packed.
pub(crate) fn leaf_depth_packed() -> bool {
    #[cfg(test)]
    if let Some(on) = DEPTH.with(|p| p.get()) {
        return on;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| depth_asked(&std::env::args().collect::<Vec<_>>()))
}

pub fn depth_asked<S: AsRef<str>>(args: &[S]) -> bool {
    let on = asked(args);
    named(args, 10).unwrap_or(on[1] && on[2])
}

fn leaf_depth() -> bool {
    leaf_depth_packed() && crate::lab::toggle_bool("pane_leaf_depth", true)
}

/// Whether a command line asks for the trees' own leaves.
pub fn leaves_requested<S: AsRef<str>>(args: &[S]) -> bool {
    asked(args)[1]
}

#[cfg(test)]
thread_local! {
    static FORCED: std::cell::Cell<Option<[bool; 4]>> = const { std::cell::Cell::new(None) };
    static PAST: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
    pub(crate) static DEPTH: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

/// `body` with [`past_stand_ins`] at `on`.
#[cfg(test)]
pub(crate) fn with_past<R>(on: bool, body: impl FnOnce() -> R) -> R {
    let before = PAST.with(|p| p.replace(Some(on)));
    let out = body();
    PAST.with(|p| p.set(before));
    out
}

/// `body` with the switches at `on` (in [`SWITCHES`]' order).
#[cfg(test)]
pub(crate) fn with<R>(on: [bool; 4], body: impl FnOnce() -> R) -> R {
    struct Restore(Option<[bool; 4]>);
    impl Drop for Restore {
        fn drop(&mut self) {
            FORCED.with(|f| f.set(self.0));
        }
    }
    let _restore = Restore(FORCED.with(|f| f.replace(Some(on))));
    body()
}

fn at_start() -> [bool; 4] {
    #[cfg(test)]
    if let Some(on) = FORCED.with(|f| f.get()) {
        return on;
    }
    static ON: std::sync::OnceLock<[bool; 4]> = std::sync::OnceLock::new();
    *ON.get_or_init(|| asked(&std::env::args().collect::<Vec<_>>()))
}

/// A ray past its recess is this far out of the wall (m), and follows its own line for at most
/// `ALONG_M`: only one so flat to the wall that this is not enough is moved out for the rest.
const OUT_M: f32 = 0.68;
const ALONG_M: f32 = 1.5;

/// The pane's trace as the switches stand, and the functions it calls. `scene` is the traced scene's
/// text that this pass alone compiles.
pub(crate) fn hook(text: String, scene: &str) -> (String, String) {
    let on = at_start();
    let f = crate::look::shader_features();
    let parts = Parts {
        on_line: crate::lab::toggle_bool("pane_ray_on_line", on[0]),
        leaves: crate::lab::toggle_bool("pane_leaves", on[1]) && f.glass_detail && f.rt_shadows && f.rt_leaf_shadows,
        light: crate::lab::toggle_bool("pane_hit_light", on[2]) && f.source_lighting,
        scan: crate::lab::toggle_bool("pane_hit_scan", on[3]),
    };
    written(text, scene, parts)
}

fn swap(text: &mut String, at: &str, to: &str, n: usize) {
    assert_eq!(text.matches(at).count(), n, "the see-through pane's trace: {at}");
    *text = text.replace(at, to);
}

fn written(mut text: String, scene: &str, parts: Parts) -> (String, String) {
    let Parts { on_line, leaves, light, scan } = parts;
    let mut scene = scene.to_string();
    let mut more = String::new();
    if on_line {
        swap(&mut text, "b_orig = world + ng * 0.68;", "b_orig = pm_past_recess(b_orig, b_dir, ng);", 1);
        more += &format!(
            "
// (`--pane-ray-on-line`) The ray from `o` past what it met: on its own line, so the picture runs on where the recess ends.
fn pm_past_recess(o: vec3f, d: vec3f, ng: vec3f) -> vec3f {{
    let out = max(dot(d, ng), 0.0);
    let along = min({OUT_M:?} / max(out, 0.02), {ALONG_M:?});
    return o + d * along + ng * max({OUT_M:?} - along * out, 0.0);
}}
"
        );
    }
    if leaves {
        swap(&mut text, "rt_hit(b_orig, b_dir, 0.04, 380.0)", "pm_hit(b_orig, b_dir)", 2);
        swap(&mut text, "            var b_rad: vec3<f32>;\n", "            let b_on_leaf = !lk_room_glass && pm_leaf(&b_hit, b_orig, b_dir);\n            var b_rad: vec3<f32>;\n", 1);
        if text.contains("if ((b_hit.flags & RT_HF_FOLIAGE) != 0u) {") {
            swap(&mut text, "if ((b_hit.flags & RT_HF_FOLIAGE) != 0u) {", "if (!b_on_leaf && (b_hit.flags & RT_HF_FOLIAGE) != 0u) {", 1);
        }
        more += leaf_search();
        more += "
// (`--pane-leaves`) The scene with the stand-ins of trees that have leaves passed over, then those leaves.
fn pm_hit(o: vec3f, d: vec3f) -> RtHit {
    rt_fine = RT_GLASS_DETAIL;
    let h = rt_hit(o, d, 0.04, 380.0);
    rt_fine = false;
    return h;
}
fn pm_leaf(h: ptr<function, RtHit>, o: vec3f, d: vec3f) -> bool {
    let leaf = rr_leaf_hit(o, d, min(select(380.0, (*h).t, (*h).hit), RR_LEAF_REACH));
    if (leaf.w <= 0.0) { return false; }
    var at: RtHit;
    at.hit = true;
    at.t = leaf.w;
    at.n = leaf.xyz;
    at.albedo = RR_LEAF_ALBEDO;
    at.flags = RT_HF_FOLIAGE;
    *h = at;
    return true;
}
";
    }
    if light {
        let lit = ["b_rad = rt_hit_light(b_hit, b_orig, b_dir, 0.72, 760.0, 1.0);", "b_rad = rt_hit_light(b_hit, b_orig, b_dir, 0.72, 760.0);"];
        let at = lit.into_iter().find(|l| text.contains(l)).expect("the see-through pane's trace: the hit's light");
        let to = if leaves {
            "if (b_on_leaf) { b_rad = pm_leaf_light(b_hit, b_orig, b_dir); } else { b_rad = pm_light(b_hit, b_orig, b_dir, env_s); }"
        } else {
            "b_rad = pm_light(b_hit, b_orig, b_dir, env_s);"
        };
        swap(&mut text, at, to, 1);
        more += &crate::look::sf_select(HIT_LIGHT);
        if leaves {
            more += &leaf_measure();
            more += VOLUME_LEAF;
            more += LEAF_LIGHT;
            if leaf_depth() {
                deepen(&mut more);
            }
        }
    }
    if scan {
        swap(&mut text, "            var b_orig = world + ng * b_bias;\n", "            var b_orig = world + ng * b_bias;\n            pm_cone = vec2f(b_vd, 1.0) * pm_pixel_angle(v, b_vd);\n", 1);
        swap(&mut scene, "r.albedo = rt_albedo(kind, m_hit, colour, hit_p, n, h.t);", "r.albedo = pm_albedo(mi, kind, m_hit, colour, hit_p, n, d, h.t);", 1);
        // the city's text comes here with its materials' table already under the virtual textures' name
        // (look.rs `city_shader_source_variant_ex`)
        let scans = crate::look::sf_select(HIT_SCAN);
        more += &if crate::virtual_texture::enabled() { scans.replace("cc0_mats", "vt_materials.entries") } else { scans };
    }
    if light && scan {
        crate::mirrored_windows::see_through(&mut scene, &mut more);
    }
    (text, scene + &more)
}

/// The opaque panes' pass (rt_reflect.wgsl, its features not yet selected) with the leaf's light.
pub(crate) fn opaque(body: String) -> String {
    let f = crate::look::shader_features();
    let on = crate::lab::toggle_bool("pane_hit_light", at_start()[2]);
    if on && f.source_lighting && f.glass_detail && f.dynamic_lighting && f.radiance_cache { opaque_leaf(body) } else { body }
}

fn opaque_leaf(mut body: String) -> String {
    let at = "        rad = rr_bounced_hit(hit, o, l, spec_hit);\n";
    swap(&mut body, at, "        if (on_leaf) { rad = pm_leaf_light(hit, o, l); } else { rad = rr_bounced_hit(hit, o, l, spec_hit); }\n", 1);
    body = body + &leaf_measure() + CACHE_LEAF + LEAF_LIGHT;
    if leaf_depth() {
        deepen(&mut body);
    }
    body
}

/// (`--pane-leaf-depth`) The leaf search and the leaf's light in `text`, with the crown's own light at the
/// card the ray met: its height in the tree, and the light its tree's leaves leave it over their mean.
fn deepen(text: &mut String) {
    let found = "    return vec4f(select(n, -n, dot(n, d) > 0.0), h.t);\n";
    swap(text, found, &format!("{LEAF_DEPTH}{found}"), 1);
    // the light cache's rays met the crown as a whole, so there the height keeps its mean
    for (at, to) in [
        ("near.rgb * known", "near.rgb * (known * exp(pm_crown.x - 1.0) / PM_CROWN_SKY)"),
        ("(rr.params.z * PM_CROWN_SKY * ", "(rr.params.z * exp(pm_crown.x - 1.0) * "),
        ("pm_irradiance(p, n) * PM_CROWN_SKY", "pm_irradiance(p, n) * exp(pm_crown.x - 1.0)"),
    ] {
        *text = text.replace(at, to);
    }
    swap(text, "return h.albedo * (faces[0]", "return h.albedo * pm_crown.y * (faces[0]", 1);
    *text += "\nvar<private> pm_crown: vec2f = vec2f(1.0);\n";
}

/// Reads what [`crate::rt_leaf::pack_shade`] packed; in the names of rt_reflect.wgsl `rr_leaf_hit`.
const LEAF_DEPTH: &str = "    let up = p[0].y + (p[1].y - p[0].y) * h.barycentrics.x + (p[2].y - p[0].y) * h.barycentrics.y;
    let low = rt_dyn[RT_LEAF_VERT_BASE_W + (rt_dyn[gb] + rt_dyn[ia]) * 4u + 3u];
    pm_crown = vec2f(saturate(up / max(bitcast<f32>(rt_dyn[gb + 2u]), 1.0)), f32(((low & 15u) << 4u) | ((low >> 16u) & 15u)) / 127.5);
";

/// draw.wgsl's measured leaf (`PL_LEAF_*`, there only with `--palm-leaf-light`) under this module's names.
fn leaf_measure() -> String {
    let draw = crate::wgsl!("draw.wgsl");
    ["T_OVER_R", "FWD_G", "FWD_SHARE"]
        .map(|name| {
            let at = draw.find(&format!("const PL_LEAF_{name}:")).expect("draw.wgsl: a leaf's measured light");
            format!("\n{}", draw[at..].lines().next().unwrap().replacen("PL_LEAF_", "PM_LEAF_", 1))
        })
        .concat()
}

/// (`--pane-hit-light`) The light on what the ray meets.
const HIT_LIGHT: &str = r#"
// (`--pane-hit-light`) The indirect light on a surface at `p` off the screen, by the terms look_light.wgsl
// gives one on it: the sky the ambient volume leaves it, what hides the rest, and the sunlit ground.
// The pane's own reading of the volume is put back as it was.
fn pm_irradiance(p: vec3f, n: vec3f) -> vec3f {
    let env_i = mix(look.ambient.w * look.env_class.x, 1.0, clamp(look.hemi_sky.w, 0.0, 1.0));
    var irr = rt_rig_irradiance(n) * 0.72;
    if (amb_on()) {
        let k_vg = amb_vg;
        let k_occ = amb_occ_m;
        let k_pl = amb_cached_pl;
        let k_w = vec2f(amb_cached_wn, amb_cached_wf);
        let k_valid = amb_cached_valid;
// sf:LIGHT_BALANCE+
        let k_lb = vec2f(amb_lb_keep, amb_lb_up);
// sf:SKY_TRANSPORT+
        let k_day = vec2f(amb_day_mask, amb_ground_keep);
        let k_kept = amb_day_kept;
        let k_sun = amb_sun_kept;
        amb_day_mask = 1.0; // (the open sky's own expansion, no probe's)
// sf:end
        let sky = amb_sample_ground(p, n, n);
        irr = amb_irradiance(sky, n, lk_sh(n) * env_i);
        if (AMB_SHADER_LEVELS > 0u && n.y < 0.985 && any(look.lx[0].yzw > vec3f(0.0))) {
            let open = amb_ground(p, n);
            if (open.w > 0.0) {
                let cloud = sky_cloud_transmittance(p);
                var back = amb_bounce(open, n, cloud);
// sf:SKY_TRANSPORT+
                back = amb_day_return(open, n, cloud, back);
// sf:end
                irr += back * select(1.0, EO_LIGHT_BOUNCE_GAIN * EO_FLOOR_BOUNCE_GAIN, EO_LIGHT_ENV_ACTIVE);
            }
        }
        amb_vg = k_vg;
        amb_occ_m = k_occ;
        amb_cached_pl = k_pl;
        amb_cached_wn = k_w.x;
        amb_cached_wf = k_w.y;
        amb_cached_valid = k_valid;
// sf:LIGHT_BALANCE+
        amb_lb_keep = k_lb.x;
        amb_lb_up = k_lb.y;
// sf:SKY_TRANSPORT+
        amb_day_mask = k_day.x;
        amb_ground_keep = k_day.y;
        amb_day_kept = k_kept;
        amb_sun_kept = k_sun;
// sf:end
    }
    return max(irr, vec3f(0.0));
}

// How far `p` is out of doors: a room's own light is in rt_hit_light_ex already.
fn pm_outdoors(p: vec3f) -> f32 {
    var closed = 0.0;
// sf:INTERIOR_VOLUMES_ALL+
    closed = rt_iv_eval(p).seal_sky;
// sf:INTERIOR_PBR+
    closed = max(closed, rt_in_interior_enclosure(p));
// sf:end
    return 1.0 - clamp(closed, 0.0, 1.0);
}

// What stands close round `p` leaves of the sky there. The ambient volume's cells are metres wide: it
// knows a street, not a porch, a stair or a recess, and gave a wall in one all of the open sky. Asked
// where the pane stands close to what it mirrors (`t`), so in such a place with it: three short rays,
// up over the surface and to either side of that.
const PM_NEAR_M: vec2f = vec2f(4.0, 6.0);
fn pm_near_sky(p: vec3f, n: vec3f, t: f32) -> f32 {
    let near = 1.0 - smoothstep(PM_NEAR_M.x, PM_NEAR_M.y, t);
    if (near <= 0.0) { return 1.0; }
    let o = p + n * 0.02;
    let side = normalize(cross(n, select(vec3f(0.0, 1.0, 0.0), vec3f(1.0, 0.0, 0.0), abs(n.y) > 0.9)));
    var seen = 0.0;
    for (var k = -1; k <= 1; k++) {
        let across = f32(k);
        let d = normalize(n + vec3f(0.0, 0.95 - 0.55 * abs(across), 0.0) + side * across);
        seen += rt_sun_visible(o, d, 8.0) / 3.0;
    }
    return mix(1.0, seen, near);
}

// What a hit sends back. Its sun, lamps and own light are rt_hit_light_ex's; its indirect light is
// `pm_irradiance`. A window on a facade mirrors its own street once, over the room behind it, with
// rt_reflect.wgsl `wg_window_hit`'s glass (F0 0.04 a face low down, 0.14 high up, a sealed unit).
// Water and the trees that have no leaves of their own keep the light they had.
fn pm_light(first: RtHit, o: vec3f, d: vec3f, env_s: f32) -> vec3f {
    var h = first;
    var from_p = o;
    var dir = d;
    var share = 1.0;
    var sum = vec3f(0.0);
    for (var k = 0u; k < 2u; k++) {
        let p = from_p + dir * h.t;
        let plain = (h.flags & (RT_HF_FOLIAGE | RT_HF_WATER)) == 0u;
        let pane = k == 0u && (h.flags & (RT_F_GLASS | RT_HF_FACADE)) == (RT_F_GLASS | RT_HF_FACADE);
// sf:RT_REFINE-
        var rad = rt_hit_light_ex(h, from_p, dir, select(0.72, 0.0, plain), 760.0, k == 0u && !pane);
// sf:RT_REFINE+
        var rad = rt_hit_light_ex(h, from_p, dir, select(0.72, 0.0, plain), 760.0, 1.0, k == 0u && !pane);
// sf:end
        if (plain) {
            rad += clamp(h.albedo, vec3f(0.0), vec3f(1.0)) / LK_PI * pm_irradiance(p, h.n) * pm_outdoors(p) * pm_near_sky(p, h.n, h.t);
        }
        if (!pane) {
            sum += rad * share;
            break;
        }
        let f0 = mix(0.04, 0.14, smoothstep(9.0, 24.0, p.y - (look.cam_pos.y - 1.7)));
        share = glass_igu(glass_schlick(f0, clamp(dot(h.n, -dir), 0.0, 1.0), 5.0));
        sum += rad * (1.0 - share);
        dir = reflect(dir, h.n);
        from_p = p + h.n * 0.06;
        let face = h.n;
        h = rt_hit(from_p, dir, 0.04, 150.0);
        if (!h.hit) {
            sum += aaa_building_env(dir, 0.06, p, face, false) * (env_s * share);
            break;
        }
    }
    return sum;
}
"#;

/// What lights a leaf from all round, and the clouds over its sun: by the ambient volume, which does
/// not hold the crown the leaf hangs in, and by the light cache, whose rays met that crown.
const VOLUME_LEAF: &str = "
fn pm_leaf_sky(p: vec3f, n: vec3f) -> vec3f { return pm_irradiance(p, n) * PM_CROWN_SKY; }
fn pm_leaf_cloud(p: vec3f) -> f32 { return sky_cloud_transmittance(p); }
";
const CACHE_LEAF: &str = "
fn pm_leaf_sky(p: vec3f, n: vec3f) -> vec3f {
    let near = rc_sample_irradiance(p, n, n);
    let known = clamp(near.a, 0.0, 1.0);
    return near.rgb * known + rt_rig_irradiance(n) * (rr.params.z * PM_CROWN_SKY * (1.0 - known));
}
fn pm_leaf_cloud(p: vec3f) -> f32 { return 1.0; }
";

/// (`--pane-hit-light` with `--pane-leaves`) The light on and through a leaf.
const LEAF_LIGHT: &str = "
// The sky a leaf keeps under the leaves above it, over a crown's depth: Monsi and Saeki's e^-(k L) with
// props_draw.wgsl's k 0.5 and leaf area index 2 (`PR_CROWN_KL` 1), its mean 1 - e^-1.
const PM_CROWN_SKY: f32 = 0.632;

// The sun at a leaf, by the test the street's own leaves take theirs from (`rt_sun_visibility_primary`):
// a wall or another leaf hides it, and the closed stand-in the leaf stands inside does not. A tree that
// has only its stand-in thins the sun as it does elsewhere.
fn pm_leaf_sun(p: vec3f, l: vec3f) -> f32 {
    let seen = rt_sun_visibility_primary(p, l, 0.006, 760.0);
    return seen.x * select(1.0, rt_crown_transmission(p), seen.z > 0.5);
}

// A leaf reflects R of the light on the face the ray sees and passes T of the light on the other
// (draw.wgsl `PL_LEAF_T_OVER_R`, LOPEX93), a share of the sun's in a forward lobe.
fn pm_leaf_light(h: RtHit, o: vec3f, d: vec3f) -> vec3f {
    let p = o + d * h.t;
    let l = look.key_dir.xyz;
    // on the face the ray sees, then on the other (one copy of the lookup in the shader)
    var faces: array<vec3f, 2>;
    for (var k = 0u; k < 2u; k++) {
        faces[k] = pm_leaf_sky(p, select(h.n, -h.n, k == 1u));
    }
    let nl = dot(h.n, l);
    if (look.sun.y > -0.04 && abs(nl) > 1e-3) {
        let sun = look.key.xyz * (abs(nl) * rt_solar_transmission() * pm_leaf_cloud(p) * pm_leaf_sun(p + h.n * (0.01 * sign(nl)), l));
        if (nl > 0.0) {
            faces[0] += sun;
        } else {
            let g = PM_LEAF_FWD_G;
            let lobe = (1.0 - g * g) / (4.0 * LK_PI * pow(max(1.0 + g * g - 2.0 * g * dot(d, l), 1e-4), 1.5));
            faces[1] += sun * (1.0 - PM_LEAF_FWD_SHARE + PM_LEAF_FWD_SHARE * lobe * LK_PI);
        }
    }
    return h.albedo * (faces[0] + PM_LEAF_T_OVER_R * faces[1]) / LK_PI;
}
";

/// (`--pane-hit-scan`) The scan a building's surface wears.
const HIT_SCAN: &str = r#"
// (`--pane-hit-scan`) The ray's width at the pane and its spread, metres and metres a metre.
var<private> pm_cone: vec2f;

// One pixel's angle, from the pane's own step a pixel with the part along the view taken out.
fn pm_pixel_angle(v: vec3f, far: f32) -> f32 {
    let x = length(cc0_drx - v * dot(cc0_drx, v));
    let y = length(cc0_dry - v * dot(cc0_dry, v));
    return max(min(x, y), 1e-5) / max(far, 0.05);
}

// The albedo cc0.wgsl `cc0_surface` gives a building's own surface: its scan in its place on the wall,
// in its tint and contrast. A ray does not know which building it met, so a finish that has a worn state
// as well shows its first. Any other surface as rt_albedo has it.
fn pm_albedo(mi: u32, kind: u32, m: RtMat, colour: u32, p: vec3f, n: vec3f, d: vec3f, t: f32) -> vec3f {
    var a = rt_albedo(kind, m, colour, p, n, t);
    if (kind == 5u && (m.flags & (RT_F_GLASS | RT_F_TEXTURED)) == RT_F_TEXTURED && cc0_on(CC0_RUN_WALLS)) {
        let e0 = cc0_mats[mi * 4u];
        let e1 = cc0_mats[mi * 4u + 1u];
        let mode = u32(e1.w + 0.5) & 15u;
        if (e0.x >= 0.0 && (mode == CC0_MODE_PAINTED || mode == CC0_MODE_NATURAL)) {
            let layer = i32(e0.x);
            let f = fa_frame(n);
            let inv = e0.zw * vec2f(1.0, -1.0);
            let wide = (pm_cone.x + pm_cone.y * t) / sqrt(max(abs(dot(n, d)), 0.05));
            let tap = cc0_sample_albedo(vec2f(dot(p, f.t), dot(p, f.b)) * inv, layer, vec2f(wide * inv.x, 0.0), vec2f(0.0, wide * inv.y)).rgb;
            let mean = cc0_lmean(layer);
            let painted = mode == CC0_MODE_PAINTED;
            let own = select(tap, vec3f(dot(tap, CC0_LUMA)), painted) * e1.rgb;
            let flat_tone = select(mean.rgb, vec3f(mean.w), painted) * e1.rgb;
            var c = max(mix(flat_tone, own, cc0_mats[mi * 4u + 3u].z), vec3f(0.0));
// sf:SCAN_COLOUR+
            c = mix(clamp(tap, vec3f(0.03), vec3f(0.85)), c, select(0.16, 0.34, painted));
// sf:end
            a = clamp(c * m.base.rgb * pow(unpack4x8unorm(colour).rgb, vec3f(2.2)), vec3f(0.0), vec3f(0.95));
        }
    }
    return a;
}
"#;

/// The opaque panes' search for a leaf (rt_reflect.wgsl), word for word.
fn leaf_search() -> &'static str {
    let pass = crate::wgsl!("rt_reflect.wgsl");
    let from = pass.find("const RR_LEAF_REACH").expect("rt_reflect.wgsl: the leaf search");
    let len = pass[from..].find("// sf:end").expect("rt_reflect.wgsl: its end");
    &pass[from..from + len]
}

#[cfg(test)]
#[path = "pane_mirror_tests.rs"]
mod tests;
