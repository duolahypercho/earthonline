//! The rear-yard fence's model (eo-props `yards.rs`, eo-app `--yard-detail`):
//! render model `props_lib2::YARD_FENCE`, a unit box (x across the fence
//! -0.5..0.5, y up 0..1, z along it -0.5..0.5) that an instance scales to the
//! fence's thickness, measured height and piece length, sheared along its
//! length by the ground's grade (the instance's `slope`, props_types.wgsl
//! `pr_local`). One mesh at every level: the boards are the shader's
//! (props_yards.wgsl `pr_fence`: the CC0 `Planks010` scan stood on end where
//! the scanned sets are on). Its tone and roughness are the kit's unpainted
//! cedar (`cedar-shingle` in eo-assets' kit-material-specs.json), the vertex
//! colour, so the fence reads as the same wood as the shingled houses.
//!
//! Drawn to `FENCE_FAR_M` (a 2 m fence seen at 45 degrees is a few pixels
//! tall there at 1536 px over 40 degrees) and casting into every sun cascade
//! (the shadow is most of what reads from above).

use crate::props_lib::*;
use crate::props_lib2::{Out, YARD_FENCE};

/// Past this the fence is not drawn (m; the props' dithered fade before it).
pub const FENCE_FAR_M: f32 = 1500.0;
/// Sun cascades a fence casts into (all three).
pub const FENCE_CASTS: u32 = 3;
/// The kit finish whose colour and roughness the fence takes.
pub const FENCE_FINISH: &str = "cedar-shingle";

/// Strip `// <tag>:on+` .. `// <tag>:end` blocks from WGSL when `keep` is false so
/// disabled yard/crown branches add zero IR to `pr_shade` (which stands near Apple
/// Metal's compiler limit alongside `--signal-light`).
fn select_tag(src: &str, tag: &str, keep: bool) -> String {
    let start = format!("// {tag}:on+");
    let end = format!("// {tag}:end");
    let mut out = String::with_capacity(src.len());
    let mut skip = false;
    for line in src.lines() {
        let t = line.trim();
        if t == start {
            skip = !keep;
            continue;
        }
        if t == end {
            skip = false;
            continue;
        }
        if !skip {
            out.push_str(line);
            out.push('\n');
        }
    }
    out
}

/// props_draw.wgsl with the fence's boards (props_yards.wgsl `pr_fence`) when
/// the yards are drawn (`--yard-detail`), and the crown-core leaf field when
/// `--tree-crowns` is on; without each switch its branches and helpers are
/// stripped out completely, so `pr_shade` keeps its IR budget under Apple Metal's
/// compiler limit.
pub fn draw_wgsl() -> String {
    let chain = if eo_props::underpass::enabled() { eo_props::underpass::ChainLink::bundled().ok() } else { None };
    draw_wgsl_with(eo_props::yards::enabled(), eo_props::yards::plants_enabled(), eo_props::yards::wood_enabled(), eo_props::eztree::tree_crowns_enabled(), chain.as_ref(), eo_props::survey_models::leaf_shapes::enabled())
}

/// Split `props_draw.wgsl` into lean opaque (`opaque = true`: keeps yards, chain-link, signals,
/// tactile pads, rocks; strips cutout-only `--leaf-shapes` and `--tree-crowns`) and lean cutout
/// (`opaque = false`: keeps `--leaf-shapes` and `--tree-crowns`; strips opaque-only yards,
/// chain-link, signals, tactile pads, rocks) modules so Apple Metal (`AGXMetalG17X`) compiles
/// `prop-opaque` / `prop-cutout` / `*-fade` with ample IR headroom under `--play-look`.
pub fn draw_wgsl_split(opaque: bool) -> String {
    let yd = opaque && eo_props::yards::enabled();
    let cr = !opaque && eo_props::eztree::tree_crowns_enabled();
    let lsh = !opaque && eo_props::survey_models::leaf_shapes::enabled();
    let chain = if opaque && eo_props::underpass::enabled() {
        eo_props::underpass::ChainLink::bundled().ok()
    } else {
        None
    };
    let base = draw_wgsl_with_ex(
        yd,
        eo_props::yards::plants_enabled(),
        eo_props::yards::wood_enabled(),
        cr,
        chain.as_ref(),
        lsh,
        opaque,
    );
    base
}

/// `chain`: the chain-link fabric's shading (`--underpass-dressing`, props_lib2
/// `chain_link_models`) with its sizes; None strips its `cl:` call out.
/// (Without the survey trees' drawn leaves: `draw_wgsl_with`.)
pub(crate) fn draw_wgsl_for(yd: bool, plants: bool, wood: bool, cr: bool, chain: Option<&eo_props::underpass::ChainLink>) -> String {
    draw_wgsl_with(yd, plants, wood, cr, chain, false)
}

/// (`--leaf-shapes`) The leaves a survey tree's close blade polygons draw
/// (props_leaf_shapes.wgsl) with the kinds' table, generated from eo-props
/// `survey_models::leaf_shapes::SHAPES`: lengths over the polygon's, angles in radians.
pub(crate) fn leaf_shapes_wgsl() -> String {
    leaf_shapes_wgsl_with(false)
}

/// `leaf_shapes_wgsl`, and with `relief` (`--leaf-relief`) the drawn leaves' relief: the `lr:`
/// blocks, props_leaf_relief.wgsl and its kinds' table from eo-props `leaf_relief::RELIEF`.
pub(crate) fn leaf_shapes_wgsl_with(relief: bool) -> String {
    use eo_props::survey_models::leaf_shapes::SHAPES;
    let row = |k: &eo_props::survey_models::leaf_shapes::LeafShape| {
        format!(
            "PrLshKind(vec4<f32>({:.5}, {:.5}, {:.5}, {:.5}), vec4<f32>({:.5}, {:.5}, {:.5}, {:.5}), vec4<f32>({:.5}, {:.5}, {:.5}, {:.5}), vec4<f32>({:.5}, {:.5}, {:.5}, 0.0), vec4<f32>({:.5}, {:.5}, {:.5}, {:.5}))",
            k.count, k.length, k.slender, k.angle.to_radians(),
            k.widest, k.taper, k.teeth, k.tooth,
            k.petiole, f32::from(u8::from(k.opposite)), k.woody, k.fold,
            k.gloss, k.veins, k.aspect,
            k.lobes[0].to_radians(), k.lobes[1], k.lobes[2].to_radians(), k.lobes[3],
        )
    };
    let mut table = format!("// generated by props_yards.rs leaf_shapes_wgsl (`--leaf-shapes`): eo-props SHAPES\nfn pr_lsh_kind(f: u32) -> PrLshKind {{\n    var k = {}; // {}\n    switch f {{\n", row(&SHAPES[0]), SHAPES[0].name);
    for (i, k) in SHAPES.iter().enumerate().skip(1) {
        table += &format!("        case {i}u: {{ k = {}; }} // {}\n", row(k), k.name);
    }
    table += "        default: {}\n    }\n    return k;\n}\n";
    let file = crate::props::marker_select(crate::wgsl!("props_leaf_shapes.wgsl"), "lr", relief);
    let own = if relief { leaf_relief_wgsl() } else { String::new() };
    format!("{file}\n{table}{own}")
}

/// (`--leaf-relief`) props_leaf_relief.wgsl and its kinds' table.
fn leaf_relief_wgsl() -> String {
    use eo_props::survey_models::leaf_relief::RELIEF;
    use eo_props::survey_models::leaf_shapes::SHAPES;
    let row = |r: &eo_props::survey_models::leaf_relief::LeafRelief| {
        format!(
            "PrLrKind(vec4<f32>({:.5}, {:.5}, {:.5}, {:.5}), vec4<f32>({:.5}, {:.5}, {:.5}, {:.5}), vec4<f32>({:.5}, {:.5}, {:.5}, 0.0))",
            r.vein, r.cup, r.wave, r.waves, r.gloss_upper, r.gloss_lower, r.hair, r.net, r.net_cell, r.yellow, r.marked,
        )
    };
    let mut table = format!("// generated by props_yards.rs leaf_relief_wgsl (`--leaf-relief`): eo-props RELIEF\nfn pr_lr_kind(f: u32) -> PrLrKind {{\n    var k = {}; // {}\n    switch f {{\n", row(&RELIEF[0]), SHAPES[0].name);
    for (i, r) in RELIEF.iter().enumerate().skip(1) {
        table += &format!("        case {i}u: {{ k = {}; }} // {}\n", row(r), SHAPES[i].name);
    }
    table += "        default: {}\n    }\n    return k;\n}\n";
    format!("{}\n{table}", crate::wgsl!("props_leaf_relief.wgsl"))
}

/// `draw_wgsl_for`, and with `lsh` (`--leaf-shapes`) the survey trees' drawn leaves: the
/// `lsh:` blocks of props_draw.wgsl and `leaf_shapes_wgsl`; without, both stripped out.
pub(crate) fn draw_wgsl_with(yd: bool, plants: bool, wood: bool, cr: bool, chain: Option<&eo_props::underpass::ChainLink>, lsh: bool) -> String {
    draw_wgsl_with_ex(yd, plants, wood, cr, chain, lsh, true)
}

fn draw_wgsl_with_ex(yd: bool, plants: bool, wood: bool, cr: bool, chain: Option<&eo_props::underpass::ChainLink>, lsh: bool, keep_opaque: bool) -> String {
    draw_wgsl_lit(yd, plants, wood, cr, chain, lsh, keep_opaque, eo_props::crown_light::enabled(), eo_props::survey_models::leaf_relief::enabled())
}

/// `draw_wgsl_with_ex` with the leaves lit by their place in the crown or not (`--leaf-light`),
/// and the drawn leaves with their relief or not (`--leaf-relief`).
#[allow(clippy::too_many_arguments)]
pub(crate) fn draw_wgsl_lit(yd: bool, plants: bool, wood: bool, cr: bool, chain: Option<&eo_props::underpass::ChainLink>, lsh: bool, keep_opaque: bool, lit: bool, relief: bool) -> String {
    let relief = relief && lsh;
    let base = select_tag(&select_tag(&select_tag(&select_tag(&select_tag(crate::shader_src::live_wgsl!("props_draw.wgsl"), "op", keep_opaque), "lsh", lsh), "yd", yd), "cr", cr), "cl", chain.is_some());
    // (`--no-leaf-venation`) the leaves' venation programs, or their blocks left out (props_leaf_vein.rs)
    let base = crate::props_leaf_vein::select(&base);
    let base = crate::props::marker_select(&base, "lr", relief);
    let base = if lsh { format!("{base}\n{}", leaf_shapes_wgsl_with(relief)) } else { base };
    let base = leaf_light_select_with(&base, lit, relief);
    let mut base = room_light_select(&base, room_light_active());
    if room_light_active() && crate::indoor_finish::wanted() {
        base = base.replacen("const PR_INDOOR_FINISH: bool = false;", "const PR_INDOOR_FINISH: bool = true;", 1);
    }
    let chain = chain.map(crate::props_lib2::chain_link_models::wgsl).unwrap_or_default();
    // (the weathering and the framing's timber come with the yards' plants, `--no-yard-plants` off.)
    let fence = if yd {
        format!("const PR_FENCE_AGED: bool = {plants};\nconst PR_YARD_WOOD: bool = {wood};\n{}", crate::fence_boards::select(crate::shader_src::live_wgsl!("props_yards.wgsl"), crate::fence_boards::wanted()))
    } else {
        String::new()
    };
    let crowns = if cr { CROWN_WGSL } else { "" };
    format!("{base}\n{fence}\n{crowns}\n{chain}")
}

/// (`--leaf-light`) The survey trees' leaves by their place in the crown: the `ll:` blocks of
/// props_draw.wgsl with props_leaf_lit.wgsl and leaf_light.wgsl; without, the text as it was.
pub(crate) fn leaf_light_select(base: &str, on: bool) -> String {
    leaf_light_select_with(base, on, false)
}

/// `leaf_light_select` with the drawn leaves' relief blocks (`lr:`) kept or stripped.
fn leaf_light_select_with(base: &str, on: bool, relief: bool) -> String {
    let base = crate::props::marker_select(base, "ll", on);
    let base = crate::props::marker_select(&base, "lr", relief);
    if !on {
        return base;
    }
    use crate::props_lib2::vegetation_models as vm;
    let first = crate::props_lib2::SURVEY_BASE;
    let end = first + eo_props::survey_models::model_count().unwrap_or(0) as u32;
    // the survey trees, then the hills' and parks', the yards' and the forked ones (woodland_light.rs)
    let trees = [(first, end), (vm::V_TREE, vm::V_TREE + vm::V_TREES), (vm::V_GARDEN_TREE, vm::V_GARDEN_TREE + vm::V_GARDEN_TREES), (vm::V_FORK, vm::V_FORK + vm::V_FORKS)]
        .map(|(a, b)| format!("(model >= {a}u && model < {b}u)"))
        .join(" || ");
    crate::crown_shade::source(crate::lamp_leaves::source(format!(
        "{base}\n// generated by props_yards.rs leaf_light_select (`--leaf-light`): the trees whose vertices may carry their place in the crown\nfn pr_ll_tree(model: u32) -> bool {{ return {trees}; }}\n{}{}",
        crate::props::marker_select(&crate::leaf_glow::source(&crate::crown_gaps::source(crate::shader_src::live_wgsl!("leaf_light.wgsl"))), "volume", crate::props_lib2::tree_volume::enabled()),
        crate::props::marker_select(&crate::tree_individual::source(crate::crown_form::source(crate::shader_src::live_wgsl!("props_leaf_lit.wgsl"))), "lr", relief)
    )))
}

/// (`--prop-room-light`, off by default) Set before the renderer composes its shaders.
static ROOM_LIGHT: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

#[cfg(test)]
thread_local! { static ROOM_LIGHT_TEST: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) }; }

pub fn set_room_light(on: bool) {
    ROOM_LIGHT.store(on, std::sync::atomic::Ordering::Relaxed);
}

/// Whether the props' shaders hold the registered rooms' light: the switch, in a world whose
/// shaders have rooms at all (`ShaderFeatures::interior_volumes_active`).
pub(crate) fn room_light_active() -> bool {
    #[cfg(test)]
    let on = ROOM_LIGHT_TEST.get().unwrap_or_else(|| ROOM_LIGHT.load(std::sync::atomic::Ordering::Relaxed));
    #[cfg(not(test))]
    let on = ROOM_LIGHT.load(std::sync::atomic::Ordering::Relaxed);
    on && crate::look::shader_features().interior_volumes_active()
}

/// (`--prop-room-light`) The draw text with its `// rl= ` directives (each replaces the line
/// under it) and `// rl+ ` directives (a line of its own) taken, and props_room_light.wgsl; off,
/// the directives are dropped and the text is the one before.
fn room_light_select(base: &str, on: bool) -> String {
    let mut out = String::with_capacity(base.len());
    let mut replaced = false;
    for line in base.lines() {
        let t = line.trim_start();
        let indent = &line[..line.len() - t.len()];
        let (new, replaces) = match (t.strip_prefix("// rl= "), t.strip_prefix("// rl+ ")) {
            (Some(new), _) => (Some(new), true),
            (_, Some(new)) => (Some(new), false),
            _ => {
                if !std::mem::take(&mut replaced) {
                    out.push_str(line);
                    out.push('\n');
                }
                continue;
            }
        };
        if let (true, Some(new)) = (on, new) {
            out.push_str(indent);
            out.push_str(new);
            out.push('\n');
            replaced = replaces;
        }
    }
    if on {
        out.push_str(crate::shader_src::live_wgsl!("props_room_light.wgsl"));
    }
    out
}

/// `pr_fence` without `--yard-detail`: kept for `props_yards::tests` signature check.
#[allow(dead_code)]
const FENCE_STUB_WGSL: &str = "fn pr_fence(s: ptr<function, Surface>, inst: PrInstance, local: vec3<f32>, dlx: vec3<f32>, dly: vec3<f32>) {}\nfn pr_yard_item(s: ptr<function, Surface>, inst: PrInstance, kind: f32, local: vec3<f32>, uv: vec2<f32>, dlx: vec3<f32>, dly: vec3<f32>) {}\n";

/// Crown cores (`--tree-crowns`; eo-props `eztree::crown_core`, props_lib2.rs `CrownCores`):
/// compiled in only under `--tree-crowns`, using analytic value-noise gradients so `pr_shade`
/// stays within Apple Metal's LLVM IR limit alongside `--signal-light`.
const CROWN_WGSL: &str = r#"
const PR_CROWN_CLUMP_M: f32 = 0.6;
const PR_CROWN_LEAF_M: f32 = 0.2;

fn pr_crown_noise_grad(p: vec3<f32>) -> vec4<f32> {
    let i = floor(p);
    let f = fract(p);
    let u = f * f * (3.0 - 2.0 * f);
    let du = 6.0 * f * (1.0 - f);
    let n000 = pr_crown_hash(i);
    let n100 = pr_crown_hash(i + vec3<f32>(1.0, 0.0, 0.0));
    let n010 = pr_crown_hash(i + vec3<f32>(0.0, 1.0, 0.0));
    let n110 = pr_crown_hash(i + vec3<f32>(1.0, 1.0, 0.0));
    let n001 = pr_crown_hash(i + vec3<f32>(0.0, 0.0, 1.0));
    let n101 = pr_crown_hash(i + vec3<f32>(1.0, 0.0, 1.0));
    let n011 = pr_crown_hash(i + vec3<f32>(0.0, 1.0, 1.0));
    let n111 = pr_crown_hash(i + vec3<f32>(1.0, 1.0, 1.0));
    let k1 = n100 - n000;
    let k2 = n010 - n000;
    let k3 = n001 - n000;
    let k4 = n000 - n100 - n010 + n110;
    let k5 = n000 - n010 - n001 + n011;
    let k6 = n000 - n100 - n001 + n101;
    let k7 = -n000 + n100 + n010 - n110 + n001 - n101 - n011 + n111;
    let val = n000 + k1 * u.x + k2 * u.y + k3 * u.z + k4 * u.x * u.y + k5 * u.y * u.z + k6 * u.z * u.x + k7 * u.x * u.y * u.z;
    let gx = du.x * (k1 + k4 * u.y + k6 * u.z + k7 * u.y * u.z);
    let gy = du.y * (k2 + k5 * u.z + k4 * u.x + k7 * u.z * u.x);
    let gz = du.z * (k3 + k6 * u.x + k5 * u.y + k7 * u.x * u.y);
    return vec4<f32>(val, gx, gy, gz);
}

fn pr_crown_edge(in: PrOut, inst: PrInstance, dlx: vec3<f32>, dly: vec3<f32>) -> bool {
    let v = normalize(frame.cam_pos.xyz - in.world);
    let rim = 1.0 - abs(dot(normalize(in.normal), v));
    let edge = smoothstep(0.45, 0.9, rim);
    if (edge <= 0.0) {
        return true;
    }
    let p = in.local * inst.scale;
    let fw = max(length(dlx * inst.scale), length(dly * inst.scale));
    let k = max(PR_CROWN_LEAF_M * 1.75, fw * 1.5);
    let q = pr_crown_noise(p / k) * 0.65 + pr_crown_noise(p / (k * 2.3) + vec3<f32>(7.1)) * 0.35;
    return q > edge * 0.62;
}

fn pr_crown_leaves(s: ptr<function, Surface>, p: vec3<f32>, px: vec3<f32>, py: vec3<f32>, dpx: vec3<f32>, dpy: vec3<f32>) {
    let fw = max(length(px), length(py));
    let k1 = 1.0 - smoothstep(PR_CROWN_CLUMP_M * 0.4, PR_CROWN_CLUMP_M * 1.2, fw);
    if (k1 <= 0.0) {
        return;
    }
    let k2 = 1.0 - smoothstep(PR_CROWN_LEAF_M * 0.4, PR_CROWN_LEAF_M * 1.2, fw);
    let cg = pr_crown_noise_grad(p / PR_CROWN_CLUMP_M);
    let c0 = cg.x;
    let leaf = 0.5 + (c0 - 0.5) * k1 + (pr_crown_noise(p / PR_CROWN_LEAF_M + vec3<f32>(31.7)) - 0.5) * 0.6 * k2;
    let hx = dot(cg.yzw, px / PR_CROWN_CLUMP_M) * 0.5 * k1;
    let hy = dot(cg.yzw, py / PR_CROWN_CLUMP_M) * 0.5 * k1;
    let n = (*s).n;
    let r1 = cross(dpy, n);
    let r2 = cross(n, dpx);
    let det = dot(dpx, r1);
    let nb = normalize(abs(det) * n - sign(det) * (hx * r1 + hy * r2));
    if (all(nb == nb) && abs(det) > 1e-12) {
        (*s).n = nb;
    }
    let gap = smoothstep(0.3, 0.15, leaf);
    (*s).albedo = (*s).albedo * (0.85 + 0.3 * leaf) * (1.0 - 0.4 * gap);
    (*s).ao = (*s).ao * (1.0 - 0.2 * gap);
}
"#;

/// The finish's sRGB colour and roughness (`kit-material-specs.json`).
pub fn fence_finish() -> anyhow::Result<([u8; 3], f32)> {
    let lib = eo_assets::kit::KitLibrary::load()?;
    let spec = lib.specs.get(FENCE_FINISH).ok_or_else(|| anyhow::anyhow!("kit-material-specs.json has no {FENCE_FINISH}"))?;
    let hex = spec.p["color"].as_str().ok_or_else(|| anyhow::anyhow!("{FENCE_FINISH} has no colour"))?;
    Ok((srgb_hex(hex), spec.rough as f32))
}

/// Add the fence's material, mesh and model (`YARD_FENCE`) to the library.
pub(crate) fn cook_fence(out: &mut Out) {
    let (colour, rough) = match fence_finish() {
        Ok(f) => f,
        Err(e) => {
            out.missing.push(format!("yard fence: {e:#}"));
            return;
        }
    };
    out.materials.push(PropMaterial { base: [1.0; 4], params: [rough, 0.0, 1.0, 0.0], ..Default::default() });
    let m = out.materials.len() as u32 - 1;
    out.b.cuboid([-0.5, 0.0, -0.5], [0.5, 1.0, 0.5], colour, m);
    // close the builder's geometry as one mesh (props_lib2 `Out::finish`).
    let base_vertex = out.v.len() as i32;
    out.v.append(&mut out.b.v);
    let first = out.i.len() as u32;
    let count = out.b.opaque.len() as u32;
    out.i.append(&mut out.b.opaque);
    let cut_first = out.i.len() as u32;
    let cut_count = out.b.cut.len() as u32;
    out.i.append(&mut out.b.cut);
    out.meshes.push(GpuPropMesh { first, count, cut_first, cut_count, base_vertex, ..Default::default() });
    let mesh = out.meshes.len() as u32 - 1;
    out.models[YARD_FENCE as usize] = GpuPropModel {
        meshes: [mesh, mesh, mesh, NONE],
        lod: [FENCE_FAR_M, FENCE_FAR_M, FENCE_FAR_M, FENCE_FAR_M],
        center: [0.0, 0.5, 0.0],
        radius: 0.75f32.sqrt(),
        cast: [FENCE_CASTS, 0, 0, 0],
    };
    out.sources.push(format!("yard fence: a unit box in the kit's {FENCE_FINISH} finish"));
}

#[cfg(test)]
mod tests {
    #[test]
    fn the_shaders_know_the_fence() {
        let types = crate::props::pr_types_src();
        assert!(types.contains(&format!("const PR_YARD_FENCE: u32 = {}u;", crate::props_lib2::YARD_FENCE)), "pr_types_src's PR_YARD_FENCE is not props_lib2::YARD_FENCE");
        assert!(types.contains("i.model == PR_YARD_FENCE"), "pr_local shears the fence by its grade");
        assert!(crate::wgsl!("props_draw.wgsl").contains("pr_fence(&s"), "props_draw.wgsl draws the boards");
    }

    #[test]
    fn the_shaders_know_the_yard_models() {
        // the paint and wood of the yards' objects and the houses' backs (props_yards.wgsl `pr_yard_item`)
        // over every yard model and no other, and a stub of it without the yards.
        let types = crate::props::pr_types_src();
        assert!(types.contains(&format!("const PR_YARD_ITEM_BASE: u32 = {}u;", crate::props_lib2::YARD_ITEM_BASE)));
        let end = crate::props_lib2::YARD_BACK_BASE + crate::props_lib2::yard_backs::COUNT;
        assert_eq!(end, crate::props_lib2::ground_plant_models::GROUND_PLANT_BASE, "the yard models are the library's last before the ground plants' slots");
        assert!(types.contains(&format!("const PR_YARD_ITEM_END: u32 = {end}u;")));
        assert!(crate::wgsl!("props_draw.wgsl").contains("pr_yard_item(&s, inst, m.params.w, in.local, in.uv, dlx, dly)"));
        assert!(super::FENCE_STUB_WGSL.contains("fn pr_yard_item(s: ptr<function, Surface>, inst: PrInstance, kind: f32, local: vec3<f32>, uv: vec2<f32>, dlx: vec3<f32>, dly: vec3<f32>) {}"));
        assert!(crate::wgsl!("props_yards.wgsl").contains("fn pr_yard_item(s: ptr<function, Surface>, inst: PrInstance, kind: f32, local: vec3<f32>, uv: vec2<f32>, dlx: vec3<f32>, dly: vec3<f32>) {"));
    }

    #[test]
    fn the_finish_is_the_kits_cedar() {
        let (c, r) = super::fence_finish().unwrap();
        assert_eq!(c, [0x6a, 0x56, 0x46]);
        assert!((r - 0.82).abs() < 1e-6);
    }

    /// (`--fence-boards-vary`) Without it the shader's text is the file's own, but for its blocks.
    #[test]
    fn the_fences_varied_boards_validate_and_strip_out() {
        use wgpu::naga;
        let draw = super::draw_wgsl_for(true, true, true, false, None);
        let own = crate::fence_boards::select(crate::wgsl!("props_yards.wgsl"), false);
        assert!(draw.contains(&own) && !draw.contains("pr_fence_joint"));
        let varied = draw.replace(&own, &crate::fence_boards::select(crate::wgsl!("props_yards.wgsl"), true));
        assert_eq!(varied.matches("pr_fence_joint(").count(), 3);
        let city = crate::look::props_city_source(crate::look::city_shader_source_variant_probes(crate::ambient::ShaderLevels::Plane, crate::look::ShadowLevels::Near, false));
        let src = format!("{city}\n{}\n{}", crate::props::pr_types_src(), crate::look::sf_select(&varied));
        let module = naga::front::wgsl::parse_str(&src).unwrap_or_else(|e| panic!("{}", e.emit_to_string(&src)));
        naga::valid::Validator::new(naga::valid::ValidationFlags::all(), naga::valid::Capabilities::all())
            .validate(&module)
            .unwrap_or_else(|e| panic!("{}", e.emit_to_string(&src)));
    }

    #[test]
    fn yard_and_crown_shader_paths_validate() {
        use wgpu::naga;
        let city = crate::look::props_city_source(crate::look::city_shader_source_variant_probes(
            crate::ambient::ShaderLevels::Plane,
            crate::look::ShadowLevels::Near,
            false,
        ));
        let types = crate::props::pr_types_src();
        let spec = eo_props::underpass::ChainLink::bundled().unwrap();
        for (yd, cr, cl) in [(false, false, false), (true, false, false), (false, true, false), (true, true, false), (false, false, true), (true, true, true)] {
            {
                let draw = crate::look::sf_select(&super::draw_wgsl_for(yd, true, true, cr, cl.then_some(&spec)));
                assert_eq!(draw.contains("pr_chain_fabric(&s"), cl, "cl={cl}: pr_chain_fabric presence");
                assert_eq!(draw.contains("pr_fence(&s"), yd, "yd={yd} cr={cr}: pr_fence presence");
                assert_eq!(draw.contains("pr_yard_item(&s"), yd, "yd={yd} cr={cr}: pr_yard_item presence");
                assert_eq!(draw.contains("pr_crown_leaves(&s"), cr, "yd={yd} cr={cr}: pr_crown_leaves presence");
                assert_eq!(draw.contains("pr_crown_edge("), cr, "yd={yd} cr={cr}: pr_crown_edge presence");
                let src = format!("{city}\n{types}\n{draw}");
                let module = naga::front::wgsl::parse_str(&src).unwrap_or_else(|e| panic!("yd={yd} cr={cr} cl={cl}: {}", e.emit_to_string(&src)));
                naga::valid::Validator::new(naga::valid::ValidationFlags::all(), naga::valid::Capabilities::all())
                    .validate(&module)
                    .unwrap_or_else(|e| panic!("yd={yd} cr={cr} cl={cl}: {}", e.emit_to_string(&src)));
            }
        }
    }
}

/// (`--prop-room-light`)
#[cfg(test)]
mod room_light_tests {
    use super::*;
    use crate::interior_volumes::{IV_PORTAL_FRONT, IV_SEAL_SKY, InteriorVolume};
    use crate::look::{ShaderFeatures, with_shader_features};

    fn features(interior: bool) -> ShaderFeatures {
        ShaderFeatures { interior_volumes: interior, enclosed_light: true, ..ShaderFeatures::NONE }
    }

    fn props_module(on: bool, f: ShaderFeatures) -> String {
        ROOM_LIGHT_TEST.set(Some(on));
        let src = with_shader_features(f, || {
            format!("{}\n{}\n{}", crate::look::props_city_base_source(), crate::props::pr_types_src(), crate::look::sf_select(&draw_wgsl()))
        });
        ROOM_LIGHT_TEST.set(None);
        src
    }

    fn validate(label: &str, src: &str) {
        let src = crate::props::signal_light_select(src);
        let module = wgpu::naga::front::wgsl::parse_str(&src).unwrap_or_else(|e| panic!("{label}: {}", e.emit_to_string(&src)));
        wgpu::naga::valid::Validator::new(wgpu::naga::valid::ValidationFlags::all(), wgpu::naga::valid::Capabilities::all())
            .validate(&module)
            .unwrap_or_else(|e| panic!("{label}: {}", e.emit_to_string(&src)));
    }

    /// Off the props' modules hold nothing of the rooms and no directive; on they validate with
    /// look_light's room code, the helper and every plant term taking the place's shares.
    #[test]
    fn prop_room_light_shader_validates_and_strips_out() {
        let play = ShaderFeatures { interior_volumes: true, cinematic: true, cinematic_shaders: true, game_cinematic: true, aaa_buildings: crate::look::AAA_ALL, nature: crate::look::NATURE_ALL, ..ShaderFeatures::ALL };
        for (label, f) in [("bare", features(true)), ("play look", play)] {
            let off = props_module(false, f);
            assert!(!off.contains("pr_room") && !off.contains("// rl") && !off.contains("fn iv_eval"), "{label}: off");
            assert!(off.contains("const SF_INTERIOR_VOLUMES: bool = false;"), "{label}: off folds the rooms out");
            validate(label, &off);
            let on = props_module(true, f);
            assert!(!on.contains("// rl"), "{label}: no directive left");
            assert!(on.contains("const SF_INTERIOR_VOLUMES: bool = true;") && on.contains("fn iv_eval("), "{label}");
            assert!(on.contains("pr_room_at(in.world);") && on.contains("let iv = iv_eval(world);"), "{label}");
            validate(label, &on);
        }
        // with `--leaf-light`'s leaf (props_leaf_lit.wgsl), its far face takes the room too
        ROOM_LIGHT_TEST.set(Some(true));
        let src = with_shader_features(play, || {
            format!("{}\n{}\n{}", crate::look::props_city_base_source(), crate::props::pr_types_src(), crate::look::sf_select(&draw_wgsl_lit(false, true, true, false, None, true, true, true, false)))
        });
        ROOM_LIGHT_TEST.set(None);
        assert!(src.contains("irr = pr_room_irr(irr, b.y);") && src.contains("fn pr_leaf_lit("));
        validate("leaf light", &src);
        // no rooms in the world: the switch changes no text
        assert_eq!(props_module(true, features(false)), props_module(false, features(false)));
    }

    /// The directives: off, the draw text is the file without their lines; on, the room takes the
    /// line under a `rl=` and every sun and sky term a plant adds past look_light has its share.
    #[test]
    fn prop_room_light_directives_reach_every_plant_term() {
        let file = format!("{}\n{}", crate::wgsl!("props_draw.wgsl"), crate::wgsl!("props_leaf_lit.wgsl"));
        let plain: String = file.lines().filter(|l| !l.trim_start().starts_with("// rl")).map(|l| format!("{l}\n")).collect();
        assert_eq!(room_light_select(&file, false), plain);
        let on = room_light_select(&file, true);
        for term in [
            "return pr_room_irr(irr, b.y) * ao;",
            "irr = pr_room_irr(irr, b.y);",
            "leaf_sh = lk_shadow(in.world, sh_n_lf) * pr_room_sun;",
            "lk_shadow(in.world, n) * pr_room_sun), ndl_f",
            "sky_vol_clouds_on(skyu.cirrus)) * pr_room_sun;",
            "sh_bias_n) * sky_cloud_transmittance(in.world) * pr_room_sun;",
            "sky_cloud_transmittance(in.world) * pr_room_sun);",
            "+ sky_trans * pr_room_sky;",
            "sky_wrap * (pr_room_sky * (1.0 - lk_fog_out))",
            "(fp_gnd + fp_mb + fp_sky_wrap + fp_sheen) * pr_room_sky",
        ] {
            assert_eq!(on.matches(term).count(), 1, "{term}");
        }
        // each replaced line is gone, not doubled
        assert_eq!(on.matches("return irr * ao;").count(), 0);
        assert_eq!(on.matches("leaf_sh = lk_shadow(").count(), 1);
    }

    /// (`--indoor-finish`) With the rooms in the props' modules, what stands in a room takes the
    /// indoor paint, never the rust and streaks of the street; without the switch no room is asked.
    #[test]
    fn prop_room_light_keeps_a_rooms_furniture_from_the_weather() {
        use crate::look::{AAA_ALL, ShaderFeatures, with_shader_features};
        let play = ShaderFeatures { interior_volumes: true, aaa_buildings: AAA_ALL, ..ShaderFeatures::ALL };
        for finish in [false, true] {
            crate::indoor_finish::FORCED.with(|s| s.set(Some(finish)));
            ROOM_LIGHT_TEST.set(Some(true));
            // (`--smooth-uv`) the block that ages an untextured prop
            let src = crate::pbr_pipeline::with_mask(crate::pbr_pipeline::BIT_SMOOTH_UV, || with_shader_features(play, || {
                format!("{}\n{}\n{}", crate::look::props_city_base_source(), crate::props::pr_types_src(), crate::look::sf_select(&draw_wgsl_lit(false, true, true, false, None, true, true, true, false)))
            }));
            ROOM_LIGHT_TEST.set(None);
            crate::indoor_finish::FORCED.with(|s| s.set(None));
            assert!(src.contains("if (gp_room) { gp_u = geom_indoor_pbr(") && src.contains("let gp_room = pr_indoors(inst.pos);"));
            assert_eq!(src.contains("const PR_INDOOR_FINISH: bool = true;"), finish);
            validate("indoor props", &src);
        }
    }

    /// The helper's room mix is look_light's own, line for line.
    #[test]
    fn prop_room_light_mixes_as_look_light_does() {
        let city = crate::wgsl!("look_light.wgsl");
        for line in [
            "iv_base = max(0.0, iv_ambient_floor_of(iv, world.y).w);",
            "iv_base = select(max(lk_luma(irr) * 0.18, 0.030 / max(look.key.w, 0.25)), iv_ambient_floor_of(iv, world.y).w, iv_ambient_floor_of(iv, world.y).w > 0.0);",
            "var iv_floor_col = mix(iv_ambient_floor_of(iv, world.y).rgb * 0.90, iv_ambient_floor_of(iv, world.y).rgb * 1.08, n.y * 0.5 + 0.5) * iv_base;",
            "irr = mix(irr, iv_floor_col, iv.seal_sky);",
        ] {
            assert!(city.contains(line), "look_light.wgsl moved: {line}");
        }
    }

    /// A house's volume (sky sealed, open to the front): deep inside none of the open sky, at the
    /// window part of it, out of doors all of it. The sun is the shadow maps' (share 1).
    #[test]
    fn prop_room_light_shares_deep_at_a_window_and_in_the_open() {
        with_shader_features(features(true), || {
            let room = InteriorVolume::from_basis([0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [6.0, 10.0], 0.0, 3.0, IV_SEAL_SKY)
                .unwrap()
                .with_portal(0.0, 6.0, IV_PORTAL_FRONT, 4.0);
            let share = |z: f32| {
                let (sun, sky) = room.eval_seals([3.0, 1.0, z]);
                (1.0 - sun, 1.0 - sky)
            };
            let (deep, window, open) = (share(8.0), share(1.0), share(-2.0));
            assert_eq!(open, (1.0, 1.0));
            assert!(deep.1 < 0.02, "deep: {}", deep.1);
            assert!(window.1 > 0.2 && window.1 < 0.8, "window: {}", window.1);
            assert_eq!((deep.0, window.0), (1.0, 1.0));
        });
    }
}
