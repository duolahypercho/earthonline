//! Socketed handheld props (`--npc-life`): loads the verified GLBs built by
//! `scripts/assets/build-handheld-props-v1.py` under `public/assets/props/handheld/`
//! (a procedural stand-in of the same origin and size when one is absent or refused)
//! and attaches per-frame `GpuAgent` instances to the `Bip01 L/R Hand` sockets of the
//! baked pose (`rig::left_hand` / `rig::right_hand`), or of a live pose a caller passes
//! (`LiveHands`). Also the companion dog's procedural body.

use crate::library::Library;
use crate::vehicles::{CookedBody, pack_normal};
use crate::{AGENT_PLAYER, AgentMaterial, AgentVertex, F_BLEND, GpuAgent, tag};
use anyhow::{Context, Result, anyhow, bail};
use eo_sim::output::HeldPropKind;
use glam::{Mat3, Mat4, Quat, Vec3};
use std::path::Path;

/// All non-None handheld prop kinds in canonical array order (index `0..HANDHELD_PROP_COUNT`).
pub const ALL_PROPS: [HeldPropKind; 7] = [
    HeldPropKind::GroceryBag,
    HeldPropKind::ShoppingBasket,
    HeldPropKind::ShoppingCart,
    HeldPropKind::CoffeeCup,
    HeldPropKind::Briefcase,
    HeldPropKind::Phone,
    HeldPropKind::Umbrella,
];

pub const HANDHELD_PROP_COUNT: usize = ALL_PROPS.len();

/// Map a `HeldPropKind` to its slot index `0..7` (`None` for `HeldPropKind::None`).
pub fn prop_slot(kind: HeldPropKind) -> Option<usize> {
    match kind {
        HeldPropKind::None => None,
        HeldPropKind::GroceryBag => Some(0),
        HeldPropKind::ShoppingBasket => Some(1),
        HeldPropKind::ShoppingCart => Some(2),
        HeldPropKind::CoffeeCup => Some(3),
        HeldPropKind::Briefcase => Some(4),
        HeldPropKind::Phone => Some(5),
        HeldPropKind::Umbrella => Some(6),
    }
}

/// The simulation supplies a grip point, using the nominal distances
/// from the support in cafe_life::CUP_HALF_M and Interactions::sync_bag.
/// The drawn base can differ slightly, e.g. the feet of a briefcase.
pub(crate) fn support_offset(kind: HeldPropKind, min_y: f32) -> f32 {
    let nominal = match kind {
        HeldPropKind::CoffeeCup => 0.075,
        HeldPropKind::Briefcase => 0.35,
        HeldPropKind::GroceryBag => 0.36,
        _ => return 0.,
    };
    -min_y - nominal
}

/// Adjust a local copy of the simulation targets before live IK and both
/// emission paths see them. The pickup spring starts at the same point as
/// the released cup. Carry sockets and unrelated fixture targets stay put.
pub(crate) fn supported_pose(
    lib: &Library, rich: &eo_sim::output::NpcRichState,
) -> Option<eo_sim::output::NpcRichState> {
    let offset = |kind| prop_slot(kind).map_or(0., |slot| lib.meta.support_offsets[slot]);
    let cup = if rich.held_prop != HeldPropKind::CoffeeCup && rich.set_down[1].is_finite() {
        offset(HeldPropKind::CoffeeCup)
    } else {
        0.
    };
    let bag = rich.interaction.and_then(|p| p.bag)
        .filter(|b| b.support.is_some()).map_or(0., |b| offset(b.kind));
    if cup == 0. && bag == 0. {
        return None;
    }
    let mut adjusted = *rich;
    adjusted.set_down[1] += cup;
    if let Some(pose) = &mut adjusted.interaction {
        for hand in [&mut pose.hand, &mut pose.carry].into_iter().flatten() {
            if hand.point == rich.set_down {
                hand.point[1] += cup;
            }
        }
        if let Some(b) = &mut pose.bag
            && let Some((floor, rest)) = &mut b.support
        {
            floor[1] += bag;
            b.hand.point[1] += bag * *rest;
        }
    }
    Some(adjusted)
}

/// Filename under `public/assets/props/handheld/` for each prop kind.
pub fn prop_glb_name(kind: HeldPropKind) -> Option<&'static str> {
    match kind {
        HeldPropKind::None => None,
        HeldPropKind::GroceryBag => Some("grocery-bag.glb"),
        HeldPropKind::ShoppingBasket => Some("shopping-basket.glb"),
        HeldPropKind::ShoppingCart => Some("shopping-cart.glb"),
        HeldPropKind::CoffeeCup => Some("coffee-cup.glb"),
        HeldPropKind::Briefcase => Some("briefcase.glb"),
        HeldPropKind::Phone => Some("smartphone.glb"),
        HeldPropKind::Umbrella => Some("umbrella.glb"),
    }
}

/// Model name stored in `Library::meta.model_names`.
pub fn prop_model_name(kind: HeldPropKind) -> &'static str {
    match kind {
        HeldPropKind::None => "prop-none",
        HeldPropKind::GroceryBag => "prop-grocery-bag",
        HeldPropKind::ShoppingBasket => "prop-shopping-basket",
        HeldPropKind::ShoppingCart => "prop-shopping-cart",
        HeldPropKind::CoffeeCup => "prop-coffee-cup",
        HeldPropKind::Briefcase => "prop-briefcase",
        HeldPropKind::Phone => "prop-smartphone",
        HeldPropKind::Umbrella => "prop-umbrella",
    }
}

/// A hand's frame in world space: the wrist, the fingers' direction, the palm
/// normal and the lateral axis (pinky to index), as `rig::right_hand` returns it.
#[derive(Clone, Copy, Debug)]
pub struct HandSocketWorld {
    pub wrist: Vec3,
    pub fingers: Vec3,
    pub palm_normal: Vec3,
    pub lateral: Vec3,
}

/// Both hands of a live (not baked) pose, for a caller that poses bodies itself.
/// `None` in `emit_handheld_prop` reads the baked pose's hands.
#[derive(Clone, Copy, Debug)]
pub struct LiveHands {
    pub left: HandSocketWorld,
    pub right: HandSocketWorld,
}

/// The bytes of a shipped GLB, refused unless its `<name>.provenance.json`
/// beside it exists and its `bytes` and `sha256` match.
pub fn read_verified_glb(glb_path: &Path) -> Result<Vec<u8>> {
    let bytes = std::fs::read(glb_path).with_context(|| format!("reading {}", glb_path.display()))?;
    let prov_path = glb_path.with_extension("provenance.json");
    let prov_text = std::fs::read_to_string(&prov_path).with_context(|| format!("reading {}", prov_path.display()))?;
    let prov: serde_json::Value = serde_json::from_str(&prov_text).with_context(|| format!("parsing {}", prov_path.display()))?;
    let want_bytes = prov.get("bytes").and_then(|v| v.as_u64()).ok_or_else(|| anyhow!("{}: no bytes", prov_path.display()))?;
    if bytes.len() as u64 != want_bytes {
        bail!("{}: {} bytes, provenance says {want_bytes}", glb_path.display(), bytes.len());
    }
    let want_sha = prov.get("sha256").and_then(|v| v.as_str()).ok_or_else(|| anyhow!("{}: no sha256", prov_path.display()))?;
    let got = eo_assets::glb::sha256_hex(&bytes);
    if got != want_sha {
        bail!("{}: SHA-256 {got} differs from provenance {want_sha}", glb_path.display());
    }
    Ok(bytes)
}

/// Load a handheld prop from `public/assets/props/handheld/<name>.glb` (SHA-256 verified
/// against its companion `*.provenance.json`), falling back to a procedural mesh with
/// the same origin and physical dimensions if absent or refused.
pub fn load_prop_body(repo_root: &Path, kind: HeldPropKind) -> CookedBody {
    load_prop_with_uv(repo_root, kind, false).0
}

/// Return whether the body came from a verified GLB. A procedural
/// replacement remains drawable, but has no measured contact contract.
pub(crate) fn load_prop_with_uv(repo_root: &Path, kind: HeldPropKind, carry: bool) -> (CookedBody, bool) {
    let uv = carry && matches!(kind, HeldPropKind::CoffeeCup | HeldPropKind::GroceryBag);
    if let Some(fname) = prop_glb_name(kind) {
        let path = repo_root.join("public/assets/props/handheld").join(fname);
        if path.is_file() {
            match read_verified_glb(&path).and_then(|bytes| cook_static_glb(&bytes, uv)) {
                Ok(body) => return (body, true),
                Err(e) => eprintln!("agents: handheld prop {} refused ({e:#}); using procedural fallback", path.display()),
            }
        }
    }
    (procedural_prop_body(kind), false)
}

/// The solver uses the upper sleeve radius from build-handheld-props-v1.py.
/// A replacement cup must have the same axis, height and contact envelope.
pub(crate) fn measured_sleeve(body: &CookedBody) -> bool {
    let Some(sleeve) = body.material_names.iter().position(|m| m == "cup-kraft-sleeve") else {
        return false;
    };
    let mut rims = [0; 2];
    for vertex in &body.vertices {
        if (vertex.tag & 0xffff) as usize != sleeve {
            continue;
        }
        let [x, y, z] = vertex.pos;
        let radius = x.hypot(z);
        if !(-0.0261..=0.0281).contains(&y) || !(0.0354..=0.0416).contains(&radius) {
            return false;
        }
        for (i, (height, r)) in [(-0.026, 0.0355), (0.028, 0.0415)].into_iter().enumerate() {
            if (y - height).abs() < 0.0001 && (radius - r).abs() < 0.0001 {
                rims[i] += 1;
            }
        }
    }
    rims.into_iter().all(|count| count >= 18)
}

// The raised paper loops in build-handheld-props-v1.py are centred
// 6 mm above the origin. The carton crosses the negative-Z loop even
// before a hand is added. Set the intact load 5 mm above the liner floor
// (-350 mm). Do this only on the matching verified bag, before appending
// the static body and computing its culling sphere.
pub(crate) fn seat_groceries(body: &mut CookedBody) -> bool {
    let contents = [
        "milk-carton", "milk-cap-blue", "baguette-crust", "leafy-greens",
        "produce-apple", "produce-orange",
    ];
    let materials = &body.material_names;
    let name = |v: &AgentVertex| {
        materials.get((v.tag & 0xffff) as usize).map(String::as_str).unwrap_or("")
    };
    let mut floor = f32::INFINITY;
    let mut packed = [false; 6];
    let mut loops = [false; 2];
    for v in &body.vertices {
        let [x, y, z] = v.pos;
        if let Some(i) = contents.iter().position(|&n| n == name(v)) {
            packed[i] = true;
            floor = floor.min(y);
        } else if name(v) == "kraft-crease" && (x.abs() - 0.025).abs() < 0.001
            && (y - 0.006).abs() < 0.001 && (z.abs() - 0.012).abs() < 0.001
        {
            loops[usize::from(z > 0.)] = true;
        }
    }
    let drop = floor + 0.345;
    if !packed.into_iter().all(|p| p) || loops != [true; 2] || !(0.16..0.17).contains(&drop) {
        return false;
    }
    // Two supporting planes keep even the long diagonal triangles clear
    // of the central 104 mm of the bag above -40 mm. The tips of the
    // bread and greens may project above the rim outside this space.
    for v in &body.vertices {
        let [x, y, z] = v.pos;
        let y = y - drop;
        let clear = match name(v) {
            "baguette-crust" => x >= 0.052 + (y + 0.040) * 0.25,
            "leafy-greens" => -x >= 0.052 + (y + 0.040),
            n if contents.contains(&n) => y <= -0.040,
            _ => continue,
        };
        if !clear || !(-0.346..0.04).contains(&y) || x.abs() > 0.15 || z.abs() > 0.09 {
            return false;
        }
    }
    for v in &mut body.vertices {
        if contents.contains(&name(v)) {
            v.pos[1] -= drop;
        }
    }
    finalize_bounds(body);
    true
}

/// Parse a verified static PBR prop GLB into a `CookedBody`.
pub fn load_prop_glb(path: &Path) -> Result<CookedBody> {
    let bytes = read_verified_glb(path)?;
    cook_static_glb(&bytes, false)
}

/// Convert an already hash-verified, rigid GLB to the shared agent buffers.
pub(crate) fn cook_static_glb(bytes: &[u8], use_uv0: bool) -> Result<CookedBody> {
    let gltf = gltf::Gltf::from_slice(bytes).map_err(|e| anyhow!("glTF parse: {e}"))?;
    let blob = gltf.blob.as_deref();
    let doc = &gltf.document;
    let scene = doc.default_scene().or_else(|| doc.scenes().next()).ok_or_else(|| anyhow!("no scene"))?;
    let mut out = CookedBody::default();
    let mut mat_map = std::collections::BTreeMap::<usize, u32>::new();
    let default_mat = AgentMaterial { base: [0.5, 0.5, 0.5, 1.0], params: [0.65, 0.0, 0.0, 0.0], layer: -1, ..Default::default() };
    let (mut mn, mut mx) = (Vec3::splat(f32::MAX), Vec3::splat(f32::MIN));
    let mut stack: Vec<(gltf::Node, Mat4)> = scene.nodes().map(|n| (n, Mat4::IDENTITY)).collect();
    while let Some((node, parent)) = stack.pop() {
        let world = parent * Mat4::from_cols_array_2d(&node.transform().matrix());
        for child in node.children() {
            stack.push((child, world));
        }
        let Some(mesh) = node.mesh() else { continue };
        let normal_m = Mat3::from_mat4(world).inverse().transpose();
        for p in mesh.primitives() {
            if p.mode() != gltf::mesh::Mode::Triangles {
                continue;
            }
            let reader = p.reader(|b| match b.source() {
                gltf::buffer::Source::Bin => blob,
                gltf::buffer::Source::Uri(_) => None,
            });
            let Some(pos_it) = reader.read_positions() else { continue };
            let positions: Vec<[f32; 3]> = pos_it.collect();
            let normals: Option<Vec<[f32; 3]>> = reader.read_normals().map(|n| n.collect());
            let local = match p.material().index() {
                Some(i) => *mat_map.entry(i).or_insert_with(|| {
                    let m = p.material();
                    let pbr = m.pbr_metallic_roughness();
                    let bc = pbr.base_color_factor();
                    let blend = m.alpha_mode() == gltf::material::AlphaMode::Blend;
                    let es = m.emissive_strength().unwrap_or(1.0);
                    let e = m.emissive_factor();
                    out.materials.push(AgentMaterial {
                        base: [bc[0], bc[1], bc[2], if blend { bc[3] } else { 1.0 }],
                        emissive: [e[0] * es, e[1] * es, e[2] * es, 0.0],
                        params: [pbr.roughness_factor(), pbr.metallic_factor(), 0.0, 0.0],
                        layer: -1,
                        flags: if blend { F_BLEND } else { 0 },
                        ..Default::default()
                    });
                    out.material_names.push(m.name().unwrap_or("prop").to_string());
                    out.materials.len() as u32 - 1
                }),
                None => *mat_map.entry(usize::MAX).or_insert_with(|| {
                    out.materials.push(default_mat);
                    out.material_names.push("prop-default".into());
                    out.materials.len() as u32 - 1
                }),
            };
            let blend = out.materials[local as usize].flags & F_BLEND != 0;
            let base = out.vertices.len() as u32;
            out.prims.push([node.index() as u32, p.index() as u32, base, positions.len() as u32]);
            let mut uv = if use_uv0 { reader.read_tex_coords(0).map(|coords| coords.into_f32()) } else { None };
            for (i, p3) in positions.iter().enumerate() {
                let wp = world.transform_point3(Vec3::from(*p3));
                mn = mn.min(wp);
                mx = mx.max(wp);
                let n = normals.as_ref().map(|n| normal_m * Vec3::from(n[i])).unwrap_or(Vec3::Y);
                out.vertices.push(AgentVertex {
                    pos: wp.to_array(),
                    normal: pack_normal(n),
                    uv: uv.as_mut().and_then(|v| v.next()).unwrap_or_default()
                        .map(|u| (u.clamp(0., 1.) * 65535.).round() as u16),
                    joints: [0; 4],
                    weights: [0; 4],
                    tag: tag(local, 0),
                });
            }
            let ix: Vec<u32> = match reader.read_indices() {
                Some(r) => r.into_u32().map(|i| i + base).collect(),
                None => (0..positions.len() as u32).map(|i| i + base).collect(),
            };
            out.triangles += ix.len() as u32 / 3;
            if blend { out.glass.extend(ix) } else { out.opaque.extend(ix) }
        }
    }
    if out.vertices.is_empty() {
        anyhow::bail!("prop GLB has no geometry");
    }
    out.min = mn.to_array();
    out.max = mx.to_array();
    Ok(out)
}

// ------------------------------------------------------------------ Procedural PBR Fallbacks

fn push_box(b: &mut CookedBody, lo: [f32; 3], hi: [f32; 3], m: u32) {
    let faces: [([f32; 3], [[f32; 3]; 4]); 6] = [
        ([1.0, 0.0, 0.0], [[hi[0], lo[1], lo[2]], [hi[0], hi[1], lo[2]], [hi[0], hi[1], hi[2]], [hi[0], lo[1], hi[2]]]),
        ([-1.0, 0.0, 0.0], [[lo[0], lo[1], hi[2]], [lo[0], hi[1], hi[2]], [lo[0], hi[1], lo[2]], [lo[0], lo[1], lo[2]]]),
        ([0.0, 1.0, 0.0], [[lo[0], hi[1], lo[2]], [lo[0], hi[1], hi[2]], [hi[0], hi[1], hi[2]], [hi[0], hi[1], lo[2]]]),
        ([0.0, -1.0, 0.0], [[lo[0], lo[1], hi[2]], [lo[0], lo[1], lo[2]], [hi[0], lo[1], lo[2]], [hi[0], lo[1], hi[2]]]),
        ([0.0, 0.0, 1.0], [[hi[0], lo[1], hi[2]], [hi[0], hi[1], hi[2]], [lo[0], hi[1], hi[2]], [lo[0], lo[1], hi[2]]]),
        ([0.0, 0.0, -1.0], [[lo[0], lo[1], lo[2]], [lo[0], hi[1], lo[2]], [hi[0], hi[1], lo[2]], [hi[0], lo[1], lo[2]]]),
    ];
    for (n, q) in faces {
        let base = b.vertices.len() as u32;
        for p in q {
            b.vertices.push(AgentVertex { pos: p, normal: pack_normal(Vec3::from(n)), tag: tag(m, 0), ..Default::default() });
        }
        b.opaque.extend_from_slice(&[base, base + 1, base + 2, base, base + 2, base + 3]);
        b.triangles += 2;
    }
}

fn push_cyl(b: &mut CookedBody, center: [f32; 3], r_bot: f32, r_top: f32, y0: f32, y1: f32, segs: u32, m: u32) {
    let base = b.vertices.len() as u32;
    for i in 0..segs {
        let a = std::f32::consts::TAU * i as f32 / segs as f32;
        let (sa, ca) = a.sin_cos();
        let n = Vec3::new(ca, 0.0, sa);
        b.vertices.push(AgentVertex { pos: [center[0] + r_bot * ca, center[1] + y0, center[2] + r_bot * sa], normal: pack_normal(n), tag: tag(m, 0), ..Default::default() });
        b.vertices.push(AgentVertex { pos: [center[0] + r_top * ca, center[1] + y1, center[2] + r_top * sa], normal: pack_normal(n), tag: tag(m, 0), ..Default::default() });
    }
    for i in 0..segs {
        let j = (i + 1) % segs;
        let (b0, t0, b1, t1) = (base + i * 2, base + i * 2 + 1, base + j * 2, base + j * 2 + 1);
        b.opaque.extend_from_slice(&[b0, t0, t1, b0, t1, b1]);
        b.triangles += 2;
    }
    // Top cap.
    let tc = b.vertices.len() as u32;
    b.vertices.push(AgentVertex { pos: [center[0], center[1] + y1, center[2]], normal: pack_normal(Vec3::Y), tag: tag(m, 0), ..Default::default() });
    for i in 0..segs {
        let j = (i + 1) % segs;
        b.opaque.extend_from_slice(&[tc, base + i * 2 + 1, base + j * 2 + 1]);
        b.triangles += 1;
    }
}

fn finalize_bounds(b: &mut CookedBody) {
    let (mut mn, mut mx) = ([f32::MAX; 3], [f32::MIN; 3]);
    for v in &b.vertices {
        for k in 0..3 {
            mn[k] = mn[k].min(v.pos[k]);
            mx[k] = mx[k].max(v.pos[k]);
        }
    }
    b.min = mn;
    b.max = mx;
}

fn mat(rgb: [f32; 3], rough: f32, metal: f32) -> AgentMaterial {
    AgentMaterial { base: [rgb[0], rgb[1], rgb[2], 1.0], params: [rough, metal, 0.0, 0.0], layer: -1, ..Default::default() }
}

/// The procedural stand-in for `kind`: the same origin and physical bounds as its GLB.
pub fn procedural_prop_body(kind: HeldPropKind) -> CookedBody {
    match kind {
        HeldPropKind::Phone => crate::rig::phone_body(),
        HeldPropKind::GroceryBag => {
            // Kraft paper bag with baguette & greens peeking out; origin = carry grip, hangs y in [-0.36, 0.18].
            let mut b = CookedBody {
                materials: vec![
                    mat([0.36, 0.22, 0.11], 0.88, 0.0), // kraft paper
                    mat([0.45, 0.25, 0.09], 0.78, 0.0), // baguette crust
                    mat([0.08, 0.24, 0.06], 0.65, 0.0), // leafy greens
                ],
                material_names: vec!["kraft".into(), "baguette".into(), "greens".into()],
                ..Default::default()
            };
            push_box(&mut b, [-0.15, -0.36, -0.09], [0.15, 0.02, 0.09], 0);
            push_cyl(&mut b, [-0.06, 0.0, 0.0], 0.032, 0.028, -0.02, 0.18, 8, 1);
            push_box(&mut b, [0.02, -0.02, -0.04], [0.11, 0.11, 0.04], 2);
            finalize_bounds(&mut b);
            b
        }
        HeldPropKind::ShoppingBasket => {
            // Plastic hand basket with handle at origin, body y in [-0.34, 0.0].
            let mut b = CookedBody {
                materials: vec![
                    mat([0.06, 0.22, 0.12], 0.55, 0.0), // market green basket
                    mat([0.12, 0.12, 0.13], 0.45, 0.2), // handle
                ],
                material_names: vec!["basket".into(), "handle".into()],
                ..Default::default()
            };
            push_box(&mut b, [-0.21, -0.34, -0.14], [0.21, -0.12, 0.14], 0);
            push_box(&mut b, [-0.18, -0.02, -0.015], [0.18, 0.015, 0.015], 1);
            push_box(&mut b, [-0.19, -0.12, -0.012], [-0.16, 0.0, 0.012], 1);
            push_box(&mut b, [0.16, -0.12, -0.012], [0.19, 0.0, 0.012], 1);
            finalize_bounds(&mut b);
            b
        }
        HeldPropKind::ShoppingCart => {
            // Rolling supermarket cart: origin = ground under rear handle, handle at y=0.96, body +Z to 0.92 m.
            let mut b = CookedBody {
                materials: vec![
                    mat([0.62, 0.64, 0.68], 0.28, 0.85), // chrome steel frame
                    mat([0.55, 0.04, 0.04], 0.48, 0.0),  // red handle bar
                    mat([0.03, 0.03, 0.03], 0.82, 0.0),  // rubber casters
                ],
                material_names: vec!["cart-steel".into(), "cart-handle".into(), "cart-wheel".into()],
                ..Default::default()
            };
            // Handlebar & rear uprights
            push_box(&mut b, [-0.26, 0.94, -0.02], [0.26, 0.98, 0.02], 1);
            push_box(&mut b, [-0.26, 0.14, 0.0], [-0.23, 0.95, 0.04], 0);
            push_box(&mut b, [0.23, 0.14, 0.0], [0.26, 0.95, 0.04], 0);
            // Lower tray & basket rails
            push_box(&mut b, [-0.25, 0.16, 0.05], [0.25, 0.20, 0.86], 0);
            push_box(&mut b, [-0.26, 0.52, 0.12], [0.26, 0.56, 0.90], 0);
            push_box(&mut b, [-0.27, 0.55, 0.12], [-0.24, 0.88, 0.90], 0);
            push_box(&mut b, [0.24, 0.55, 0.12], [0.27, 0.88, 0.90], 0);
            push_box(&mut b, [-0.26, 0.55, 0.88], [0.26, 0.88, 0.92], 0);
            // Four casters
            for &(x, z) in &[(-0.22, 0.08), (0.22, 0.08), (-0.22, 0.80), (0.22, 0.80)] {
                push_box(&mut b, [x - 0.025, 0.0, z - 0.05], [x + 0.025, 0.11, z + 0.05], 2);
            }
            finalize_bounds(&mut b);
            b
        }
        HeldPropKind::CoffeeCup => {
            // Takeout coffee cup + sleeve + lid; origin = sleeve mid, height 0.15 m.
            let mut b = CookedBody {
                materials: vec![
                    mat([0.82, 0.80, 0.76], 0.72, 0.0), // white paper cup
                    mat([0.38, 0.24, 0.13], 0.86, 0.0), // kraft sleeve
                    mat([0.04, 0.04, 0.04], 0.42, 0.0), // black sip lid
                ],
                material_names: vec!["cup".into(), "sleeve".into(), "lid".into()],
                ..Default::default()
            };
            push_cyl(&mut b, [0.0, 0.0, 0.0], 0.028, 0.040, -0.075, 0.058, 12, 0);
            push_cyl(&mut b, [0.0, 0.0, 0.0], 0.034, 0.038, -0.028, 0.028, 12, 1);
            push_cyl(&mut b, [0.0, 0.0, 0.0], 0.043, 0.041, 0.055, 0.075, 12, 2);
            finalize_bounds(&mut b);
            b
        }
        HeldPropKind::Briefcase => {
            // Leather work briefcase; origin = handle grip, body y in [-0.35, 0.0].
            let mut b = CookedBody {
                materials: vec![
                    mat([0.07, 0.045, 0.03], 0.46, 0.0), // dark espresso leather
                    mat([0.65, 0.56, 0.30], 0.25, 0.9),  // brass clasps
                ],
                material_names: vec!["leather".into(), "brass".into()],
                ..Default::default()
            };
            push_box(&mut b, [-0.05, -0.35, -0.21], [0.05, -0.05, 0.21], 0);
            push_box(&mut b, [-0.015, -0.05, -0.07], [0.015, 0.01, 0.07], 0);
            push_box(&mut b, [-0.054, -0.10, -0.12], [0.054, -0.07, -0.09], 1);
            push_box(&mut b, [-0.054, -0.10, 0.09], [0.054, -0.07, 0.12], 1);
            finalize_bounds(&mut b);
            b
        }
        HeldPropKind::Umbrella => {
            // Open rain umbrella; origin = handle grip, canopy y in [0.62, 0.86], r = 0.52 m.
            let mut b = CookedBody {
                materials: vec![
                    mat([0.04, 0.05, 0.08], 0.55, 0.0), // dark navy canopy
                    mat([0.12, 0.08, 0.05], 0.45, 0.1), // handle & shaft
                ],
                material_names: vec!["canopy".into(), "shaft".into()],
                ..Default::default()
            };
            push_cyl(&mut b, [0.0, 0.0, 0.0], 0.012, 0.008, -0.06, 0.86, 8, 1);
            // Multi-ring dome canopy
            push_cyl(&mut b, [0.0, 0.0, 0.0], 0.52, 0.34, 0.62, 0.77, 12, 0);
            push_cyl(&mut b, [0.0, 0.0, 0.0], 0.34, 0.03, 0.77, 0.86, 12, 0);
            finalize_bounds(&mut b);
            b
        }
        HeldPropKind::None => CookedBody::default(),
    }
}

// ------------------------------------------------------------------ Companion Dog Model

/// Clean procedural PBR companion dog (`prop-dog-companion`, golden retriever / shepherd proportions)
/// with paws standing at `y = 0`, facing `+Z`.
pub fn dog_companion_body() -> CookedBody {
    let mut b = CookedBody {
        materials: vec![
            mat([0.52, 0.34, 0.16], 0.86, 0.0), // warm golden-tan coat
            mat([0.28, 0.17, 0.09], 0.88, 0.0), // darker ears / saddle / tail tip
            mat([0.05, 0.05, 0.06], 0.40, 0.0), // nose & eyes
            mat([0.62, 0.08, 0.08], 0.55, 0.1), // red dog collar
        ],
        material_names: vec!["dog-coat".into(), "dog-trim".into(), "dog-nose".into(), "dog-collar".into()],
        ..Default::default()
    };
    // Torso & chest (length ~0.64 m, shoulder height ~0.50 m)
    push_box(&mut b, [-0.14, 0.28, -0.32], [0.14, 0.52, 0.24], 0);
    push_box(&mut b, [-0.13, 0.34, -0.18], [0.13, 0.53, 0.14], 1); // subtle saddle trim
    // Neck + collar
    push_box(&mut b, [-0.08, 0.44, 0.16], [0.08, 0.60, 0.31], 0);
    push_box(&mut b, [-0.09, 0.47, 0.15], [0.09, 0.53, 0.32], 3);
    // Head & snout facing +Z
    push_box(&mut b, [-0.09, 0.54, 0.22], [0.09, 0.70, 0.42], 0);
    push_box(&mut b, [-0.05, 0.55, 0.42], [0.05, 0.63, 0.54], 0);
    push_box(&mut b, [-0.025, 0.59, 0.53], [0.025, 0.63, 0.56], 2); // nose
    // Floppy ears
    push_box(&mut b, [-0.12, 0.51, 0.25], [-0.08, 0.68, 0.35], 1);
    push_box(&mut b, [0.08, 0.51, 0.25], [0.12, 0.68, 0.35], 1);
    // Four sturdy legs with paws resting cleanly at y = 0.0
    for &(lx, lz) in &[(-0.09, 0.15), (0.09, 0.15), (-0.09, -0.24), (0.09, -0.24)] {
        push_box(&mut b, [lx - 0.036, 0.0, lz - 0.04], [lx + 0.036, 0.31, lz + 0.04], 0);
    }
    // Upright wagging tail behind -Z
    push_box(&mut b, [-0.028, 0.46, -0.44], [0.028, 0.56, -0.31], 0);
    push_box(&mut b, [-0.024, 0.54, -0.50], [0.024, 0.68, -0.41], 1);
    finalize_bounds(&mut b);
    b
}

// ------------------------------------------------------------------ Socketed GpuAgent Placement

/// Emit a socketed `GpuAgent` instance for `kind` at `live`'s hands when a caller
/// poses the body itself, else at the baked pose's hands (`rig`).
pub fn emit_handheld_prop(
    lib: &Library,
    npc: &GpuAgent,
    kind: HeldPropKind,
    live: Option<&LiveHands>,
    ground_y: f32,
) -> Option<GpuAgent> {
    emit_with_grip(lib, npc, kind, live, ground_y, None)
}

pub(crate) fn grip_centre(hand: HandSocketWorld, scale: f32, radius: f32) -> Vec3 {
    hand.wrist
        + hand.fingers * (0.062 * scale)
        + hand.palm_normal * (radius.clamp(0.008, 0.12) + 0.006 * scale)
        - hand.lateral * (0.020 * scale)
}

/// Draw the owned bag once, from the final free hand or its reserved floor
/// spot. The active cup or phone retains its own socket and grip receipt.
pub(crate) fn emit_bag(
    lib: &Library,
    npc: &GpuAgent,
    live: Option<&LiveHands>,
    bag: eo_sim::interaction::BagTarget,
    origin: [f64; 2],
    hook: Option<(Vec3, Quat)>,
) -> Option<GpuAgent> {
    let slot = prop_slot(bag.kind)?;
    let model = *lib.meta.handheld_prop_models.get(slot).filter(|&&m| m != crate::NO_MESH)?;
    let local = |[x, y, z]: [f32; 3]| {
        Vec3::new((origin[0] + f64::from(x)) as f32, y, (origin[1] + f64::from(z)) as f32)
    };
    let left = bag.hand.left;
    let socket = live.map(|hands| if left { hands.left } else { hands.right }).or_else(|| {
        let (wrist, fingers, palm_normal, lateral) = if left {
            crate::rig::left_hand(lib, npc)?
        } else {
            crate::rig::right_hand(lib, npc)?
        };
        Some(HandSocketWorld { wrist, fingers, palm_normal, lateral })
    });
    let mut position = hook.map(|(point, _)| point).unwrap_or_else(|| {
        socket.map_or_else(|| local(bag.hand.point), |hand| {
            grip_centre(hand, npc.scale, bag.hand.radius_m)
        })
    });
    if let Some((point, rest)) = bag.support {
        let floor = local(point);
        position = position.lerp(floor, rest);
        position.y = position.y.max(floor.y);
    }
    let forward = Quat::from_array(npc.rot) * Vec3::Z;
    let yaw = Quat::from_rotation_y(forward.x.atan2(forward.z));
    let alignment = if bag.kind == HeldPropKind::GroceryBag {
        Quat::from_rotation_y(std::f32::consts::FRAC_PI_2)
    } else {
        Quat::IDENTITY
    };
    let rotation = hook.map_or(Quat::IDENTITY, |(_, rotation)| rotation);
    Some(GpuAgent {
        pos: position.to_array(),
        model,
        rot: (yaw * rotation * alignment).to_array(),
        color: 0x00ff_ffff | (npc.color & 0xff00_0000),
        flags: AGENT_PLAYER | (npc.flags & crate::AGENT_IN_BORE),
        scale: 1.,
        ..Default::default()
    })
}

/// (`--cafe-life`) The cup a person has put down (`NpcRichState::set_down`), upright, turned as they
/// face; `origin` is the region's, `color` the person's, for its fade.
pub(crate) fn set_down_cup(lib: &Library, rich: &eo_sim::output::NpcRichState, origin: [f64; 2], yaw: f32, color: u32) -> Option<GpuAgent> {
    if rich.interaction.is_some() && rich.held_prop == HeldPropKind::CoffeeCup {
        return None;
    }
    let [x, y, z] = rich.set_down;
    let model = *lib.meta.handheld_prop_models.get(prop_slot(HeldPropKind::CoffeeCup)?).filter(|&&m| m != crate::NO_MESH)?;
    (x.is_finite() && y.is_finite() && z.is_finite()).then(|| GpuAgent {
        pos: [(origin[0] + f64::from(x)) as f32, y, (origin[1] + f64::from(z)) as f32],
        model,
        rot: Quat::from_rotation_y(yaw).to_array(),
        color: 0x00ff_ffff | (color & 0xff00_0000),
        flags: AGENT_PLAYER,
        anim: 0.0,
        steer: 0.0,
        speed: 0.0,
        scale: 1.0,
        clip_phase: 0.0,
        clip: 0,
    })
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct GripContact {
    pub kind: HeldPropKind,
    pub position: Vec3,
    /// The baked arm on the live shoulder, and the live contribution.
    pub handoff: Option<(HandSocketWorld, f32)>,
    /// True once the published arm has completed its pickup/swap transition.
    pub transition_settled: bool,
    pub transition_candidate: Option<bool>,
    /// Which hand is constrained and the object's world orientation.
    pub object_frame: Option<(bool, Quat)>,
}

/// The actual socket and origin contribution used when emitting a handheld item.
#[derive(Clone, Copy, Debug)]
pub struct HandheldEmission {
    pub hand: &'static str,
    /// Wrist in owner-oriented metres at emission, before the app's obstacle clamp.
    pub wrist_owner_m: [f32; 3],
    /// Item transform in that same owner frame for checking subsequent root corrections.
    pub item_owner_m: [f32; 3],
    pub item_owner_rot: [f32; 4],
    pub grip_eligible: bool,
    /// The emitted origin's solved contribution (zero at the baked boundary).
    /// None means the ordinary hand socket was used.
    pub origin_weight: Option<f32>,
    /// The temporal arm blend is independent of the origin's live weight.
    pub transition_settled: Option<bool>,
    /// Some only for the fitted pickup search. False means rigid fallback.
    pub transition_candidate: Option<bool>,
}

/// A live grip is the prop origin solved against the final hand in the same
/// publication. Baked and filtered agents still use their own hand sockets.
pub(crate) fn emit_with_grip(
    lib: &Library,
    npc: &GpuAgent,
    kind: HeldPropKind,
    live: Option<&LiveHands>,
    ground_y: f32,
    solution: Option<GripContact>,
) -> Option<GpuAgent> {
    emit_with_grip_receipt(lib, npc, kind, live, ground_y, solution).map(|(prop, _)| prop)
}

/// The rolling cart has no hand socket and therefore no handheld receipt.
pub(crate) fn emit_with_grip_receipt(
    lib: &Library,
    npc: &GpuAgent,
    kind: HeldPropKind,
    live: Option<&LiveHands>,
    ground_y: f32,
    solution: Option<GripContact>,
) -> Option<(GpuAgent, Option<HandheldEmission>)> {
    let slot = prop_slot(kind)?;
    let model = *lib.meta.handheld_prop_models.get(slot).filter(|&&m| m != crate::NO_MESH)?;
    let npc_rot = Quat::from_array(npc.rot).normalize();
    let npc_fwd = {
        let f = npc_rot * Vec3::Z;
        Vec3::new(f.x, 0.0, f.z).normalize_or(Vec3::Z)
    };
    let yaw_rot = Quat::from_rotation_y(npc_fwd.x.atan2(npc_fwd.z));

    // Inherit per-instance alpha fade (bits 24..31 of `npc.color`) so props fade in/out in lockstep with their carrier.
    let prop_color = 0x00ff_ffff | (npc.color & 0xff00_0000);

    if kind == HeldPropKind::ShoppingCart {
        // Rolling cart sits directly on the floor ahead of the NPC's torso along walking heading.
        let pos = Vec3::new(npc.pos[0], ground_y, npc.pos[2]) + npc_fwd * (0.44 * npc.scale);
        return Some((GpuAgent {
            pos: pos.to_array(),
            model,
            rot: yaw_rot.to_array(),
            color: prop_color,
            flags: AGENT_PLAYER | (npc.flags & crate::AGENT_IN_BORE),
            anim: 0.0,
            steer: 0.0,
            speed: npc.speed,
            scale: 1.0,
            clip_phase: 0.0,
            clip: 0,
        }, None));
    }

    let left_socket = || -> Option<HandSocketWorld> {
        if let Some(hands) = live {
            Some(hands.left)
        } else {
            let (w, f, n, l) = crate::rig::left_hand(lib, npc)?;
            Some(HandSocketWorld { wrist: w, fingers: f, palm_normal: n, lateral: l })
        }
    };
    let baked_right = || -> Option<HandSocketWorld> {
        if let Some((w, f, n, l)) = crate::rig::right_hand(lib, npc) {
            return Some(HandSocketWorld { wrist: w, fingers: f, palm_normal: n, lateral: l });
        }
        // A single unfitted actor shares generator zero's verified bind,
        // but is deliberately outside the general population pool.
        // The fallback body still needs a socket when the measured grip
        // was refused, including when both GLBs are absent.
        if !lib.meta.carry_grip_requested
            || !matches!(kind, HeldPropKind::GroceryBag | HeldPropKind::CoffeeCup)
            || !lib.meta.metahuman_actor.as_ref()?.models.contains(&npc.model)
        {
            return None;
        }
        let bind = lib.meta.motion.group_bind.get(*lib.meta.motion.person_group.first()? as usize)?;
        let joint = |i: usize| crate::rig::point(lib, npc, i, Vec3::from(*bind.get(i)?));
        use crate::pose_pool::{J_R_HAND, J_R_FINGER1, J_R_FINGER2, J_R_FINGER4};
        let wrist = joint(J_R_HAND)?;
        let fingers = (joint(J_R_FINGER2)? - wrist).try_normalize()?;
        let palm_normal = (joint(J_R_FINGER1)? - joint(J_R_FINGER4)?).cross(fingers).try_normalize()?;
        Some(HandSocketWorld { wrist, fingers, palm_normal, lateral: fingers.cross(palm_normal) })
    };
    let right_socket = || live.map(|h| h.right).or_else(baked_right);

    let s = npc.scale;
    let contact = solution.filter(|g| g.kind == kind && live.is_some() && g.object_frame.is_some());
    let (hand, active_hand) = if let Some((right, _)) = contact.and_then(|g| g.object_frame) {
        if right { (right_socket()?, "right") } else { (left_socket()?, "left") }
    } else if kind == HeldPropKind::ShoppingBasket {
        (left_socket()?, "left")
    } else if kind == HeldPropKind::Phone {
        // Phone animations vary by take: some raise the left hand to the left ear,
        // others raise the right hand, and texting lifts both hands in front of the torso.
        // Place the phone in whichever hand is clearly raised higher (defaulting to right).
        match (left_socket(), right_socket()) {
            (Some(l), Some(r)) => {
                if l.wrist.y > r.wrist.y + 0.10 * s {
                    (l, "left")
                } else {
                    (r, "right")
                }
            }
            (None, Some(r)) => (r, "right"),
            (Some(l), None) => (l, "left"),
            (None, None) => return None,
        }
    } else {
        (right_socket()?, "right")
    };

    let grip = hand.wrist + hand.fingers * (0.055 * s) + hand.palm_normal * (0.022 * s);
    let side_yaw = yaw_rot * Quat::from_rotation_y(std::f32::consts::FRAC_PI_2);
    let hook_grip = hand.wrist + hand.fingers * (0.105 * s) + hand.palm_normal * (0.024 * s);
    let bag_grip = hand.wrist + hand.fingers * (0.056 * s) + hand.palm_normal * (0.022 * s);
    let measured_grip = matches!(kind, HeldPropKind::GroceryBag | HeldPropKind::CoffeeCup)
        && lib.meta.carry_grip[slot];
    let solved = solution.filter(|g| g.kind == kind && live.is_some() && measured_grip);
    // The arm already moved towards the baked pose. Blend the two grip
    // offsets on that one final wrist. Only the small difference between
    // the baked arm on the live shoulder and the crowd's row-sampled
    // socket remains to close at the cutover.
    let place = |offset: fn(HandSocketWorld, f32) -> Vec3| {
        let Some(contact) = solved else { return offset(hand, s) };
        let Some((end, weight)) = contact.handoff else { return contact.position };
        let residual = baked_right().map_or(Vec3::ZERO, |b| offset(b, s) - offset(end, s));
        offset(hand, s).lerp(contact.position, weight) + residual * (1. - weight)
    };
    let (pos, rot) = match kind {
        HeldPropKind::Briefcase => {
            // Briefcase long axis already runs along Z; seat handle directly inside hooked right fingers.
            (hook_grip, yaw_rot)
        }
        HeldPropKind::GroceryBag => {
            let fallback = if lib.meta.carry_grip[slot] {
                place(|h, s| h.wrist + h.fingers * (0.105 * s) + h.palm_normal * (0.024 * s) - Vec3::Y * 0.006)
            } else {
                bag_grip
            };
            (fallback, side_yaw)
        }
        HeldPropKind::ShoppingBasket => {
            // Rotate 90 deg so the basket's handle bar runs front-to-back along Z, seated cleanly inside
            // the hooked left fingers with zero wrist intersection.
            (hook_grip, side_yaw)
        }
        HeldPropKind::CoffeeCup => {
            // Seat the 4.1 cm radius kraft sleeve dead-center across the index/middle/ring finger grip
            // (2.0 cm down along `-lateral` from wrist center, 4.4 cm tangent to palm).
            (
                place(|h, s| h.wrist
                    + h.fingers * (0.062 * s)
                    + h.palm_normal * (0.044 * s)
                    - h.lateral * (0.020 * s)),
                yaw_rot,
            )
        }
        HeldPropKind::Umbrella => {
            // Vertical shaft held slightly pitched into the wind / forward.
            (grip, yaw_rot * Quat::from_rotation_x(0.08))
        }
        HeldPropKind::Phone => {
            // Seat the handset in portrait orientation against the palm with its
            // screen (+Z) facing out of the palm (toward the ear on a call, or
            // upward toward the eyes when texting). Ear-call and palm-up texting
            // grips cradle the handset along `hand.fingers`; only a vertical
            // horizontal-forearm grip (palm facing horizontally, thumb/index up)
            // aligns the handset along `hand.lateral`.
            let z = hand.palm_normal.normalize_or(Vec3::Z);
            let horizontal_edge_grip =
                z.y.abs() < 0.35 && hand.lateral.y.abs() > 0.75 && hand.fingers.y.abs() < 0.25;
            let along_fingers = !horizontal_edge_grip;
            let raw_y = if along_fingers { hand.fingers } else { hand.lateral };
            let y_up = if raw_y.y < -0.35 { -raw_y } else { raw_y };
            let y = (y_up - z * y_up.dot(z)).normalize_or(Vec3::Y);
            let x = y.cross(z).normalize_or(Vec3::X);
            let r = Quat::from_mat3(&Mat3::from_cols(x, y, z)).normalize();
            let phone_pos = if along_fingers {
                hand.wrist
                    + hand.fingers * (0.076 * s)
                    + z * (0.021 * s + crate::rig::PHONE_M[2] * 0.5)
            } else {
                hand.wrist
                    + hand.fingers * (0.060 * s)
                    + z * (0.021 * s + crate::rig::PHONE_M[2] * 0.5)
                    + y * (0.024 * s)
            };
            (phone_pos, r)
        }
        HeldPropKind::None | HeldPropKind::ShoppingCart => unreachable!(),
    };

    let (pos, rot) = contact.and_then(|g| g.object_frame.map(|(_, q)| (g.position, q))).unwrap_or((pos, rot));

    // These values come from the same branch as place() above. A selected
    // hand or a requested grip alone cannot establish the measured origin.
    let owner_origin = Vec3::from(npc.pos);
    let owner_inverse = npc_rot.inverse();
    let emission = HandheldEmission {
        hand: active_hand,
        wrist_owner_m: (owner_inverse * (hand.wrist - owner_origin)).to_array(),
        item_owner_m: (owner_inverse * (pos - owner_origin)).to_array(),
        item_owner_rot: (owner_inverse * rot).normalize().to_array(),
        grip_eligible: lib.meta.carry_grip_requested && measured_grip,
        origin_weight: solved.map(|g| g.handoff.map_or(1., |(_, weight)| weight)),
        transition_settled: solved.map(|g| g.transition_settled),
        transition_candidate: solved.and_then(|g| g.transition_candidate),
    };
    Some((GpuAgent {
        pos: pos.to_array(),
        model,
        rot: rot.to_array(),
        color: prop_color,
        flags: AGENT_PLAYER | (npc.flags & crate::AGENT_IN_BORE),
        anim: 0.0,
        steer: 0.0,
        speed: 0.0,
        scale: 1.0,
        clip_phase: 0.0,
        clip: 0,
    }, Some(emission)))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn shipped_glbs_load_verified_and_match_their_stand_ins() {
        let root = eo_data::DataPaths::discover().expect("data paths").repo_root;
        for kind in ALL_PROPS {
            let path = root.join("public/assets/props/handheld").join(prop_glb_name(kind).unwrap());
            let body = load_prop_glb(&path).unwrap_or_else(|e| panic!("{kind:?}: {e:#}"));
            assert!(body.triangles >= 12 && !body.vertices.is_empty(), "{kind:?}");
            let stand_in = procedural_prop_body(kind);
            for k in 0..3 {
                // the stand-in keeps the GLB's origin and size (within a few centimetres).
                assert!((body.min[k] - stand_in.min[k]).abs() < 0.12 && (body.max[k] - stand_in.max[k]).abs() < 0.12, "{kind:?} axis {k}: {:?}..{:?} vs {:?}..{:?}", body.min, body.max, stand_in.min, stand_in.max);
            }
        }
        // a file whose digest differs from its provenance is refused.
        let dir = std::env::temp_dir().join(format!("eo-props-refuse-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let src = root.join("public/assets/props/handheld");
        let mut bytes = std::fs::read(src.join("briefcase.glb")).unwrap();
        *bytes.last_mut().unwrap() ^= 0x20;
        std::fs::write(dir.join("briefcase.glb"), &bytes).unwrap();
        std::fs::copy(src.join("briefcase.provenance.json"), dir.join("briefcase.provenance.json")).unwrap();
        assert!(read_verified_glb(&dir.join("briefcase.glb")).is_err(), "a changed GLB is refused");
        std::fs::remove_file(dir.join("briefcase.provenance.json")).unwrap();
        assert!(read_verified_glb(&dir.join("briefcase.glb")).is_err(), "a GLB without provenance is refused");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn procedural_fallbacks_have_valid_geometry_and_bounds() {
        for kind in ALL_PROPS {
            let body = procedural_prop_body(kind);
            assert!(body.triangles >= 12, "{kind:?} triangles: {}", body.triangles);
            assert!(!body.vertices.is_empty());
            for k in 0..3 {
                assert!(body.max[k] > body.min[k], "{kind:?} axis {k} degenerate");
            }
        }
    }

    #[test]
    fn blender_smartphone_glb_is_detailed_and_tracks_raised_hand_and_fade() {
        let root = eo_data::DataPaths::discover().expect("data paths").repo_root;
        let path = root.join("public/assets/props/handheld/smartphone.glb");
        let body = load_prop_glb(&path).expect("Blender smartphone GLB loads verified");
        assert!(body.triangles >= 2000, "expected detailed Blender smartphone mesh, got {} tris", body.triangles);
        assert!(body.materials.len() >= 8, "expected multi-material smartphone PBR setup, got {}", body.materials.len());

        let mut lib = Library::default();
        lib.meta.handheld_prop_models = vec![crate::NO_MESH; HANDHELD_PROP_COUNT];
        lib.meta.handheld_prop_models[prop_slot(HeldPropKind::Phone).unwrap()] = 42;

        let npc = GpuAgent {
            pos: [0.0, 0.0, 0.0],
            model: 0,
            rot: Quat::IDENTITY.to_array(),
            color: 0x80ff_ffff, // ~50% fade alpha
            flags: 0,
            anim: 0.0,
            steer: 0.0,
            speed: 0.0,
            scale: 1.0,
            clip_phase: 0.0,
            clip: 0,
        };
        let hands_left_up = LiveHands {
            left: HandSocketWorld { wrist: Vec3::new(-0.15, 1.55, 0.12), fingers: Vec3::Y, palm_normal: Vec3::X, lateral: Vec3::Z },
            right: HandSocketWorld { wrist: Vec3::new(0.25, 0.85, 0.0), fingers: Vec3::NEG_Y, palm_normal: Vec3::NEG_X, lateral: Vec3::Z },
        };
        let p_left = emit_handheld_prop(&lib, &npc, HeldPropKind::Phone, Some(&hands_left_up), 0.0).unwrap();
        assert!(p_left.pos[1] > 1.45, "phone must attach to raised left hand (y={})", p_left.pos[1]);
        assert_eq!(p_left.color >> 24, 0x80, "phone prop must inherit carrier fade alpha");
        let left_up = Quat::from_array(p_left.rot) * Vec3::Y;
        let left_screen = Quat::from_array(p_left.rot) * Vec3::Z;
        assert!(left_up.y > 0.9, "ear-call phone must stand upright along raised fingers (up={left_up:?})");
        assert!(left_screen.x > 0.9, "ear-call screen must face palm normal toward ear (screen={left_screen:?})");

        let hands_right_up = LiveHands {
            left: HandSocketWorld { wrist: Vec3::new(-0.25, 0.85, 0.0), fingers: Vec3::NEG_Y, palm_normal: Vec3::X, lateral: Vec3::Z },
            right: HandSocketWorld { wrist: Vec3::new(0.15, 1.55, 0.12), fingers: Vec3::Y, palm_normal: Vec3::NEG_X, lateral: Vec3::Z },
        };
        let p_right = emit_handheld_prop(&lib, &npc, HeldPropKind::Phone, Some(&hands_right_up), 0.0).unwrap();
        assert!(p_right.pos[1] > 1.45 && p_right.pos[0] > 0.0, "phone must attach to raised right hand ({:?})", p_right.pos);
        let right_up = Quat::from_array(p_right.rot) * Vec3::Y;
        assert!(right_up.y > 0.9, "right-ear call phone must stand upright (up={right_up:?})");

        let hands_texting = LiveHands {
            left: HandSocketWorld { wrist: Vec3::new(-0.15, 1.05, 0.30), fingers: Vec3::X, palm_normal: Vec3::NEG_Z, lateral: Vec3::Y },
            right: HandSocketWorld { wrist: Vec3::new(0.15, 1.08, 0.30), fingers: Vec3::NEG_X, palm_normal: Vec3::NEG_Z, lateral: Vec3::Y },
        };
        let p_text = emit_handheld_prop(&lib, &npc, HeldPropKind::Phone, Some(&hands_texting), 0.0).unwrap();
        let text_up = Quat::from_array(p_text.rot) * Vec3::Y;
        assert!(text_up.y > 0.9, "horizontal-grip texting phone must stand upright along lateral axis (up={text_up:?})");

        // Real Rocketbox palm-up texting hand (fingers pointing forward +Z, palm facing up toward eyes).
        let hands_palm_text = LiveHands {
            left: HandSocketWorld { wrist: Vec3::new(0.20, 0.88, 0.02), fingers: Vec3::NEG_Y, palm_normal: Vec3::NEG_X, lateral: Vec3::Z },
            right: HandSocketWorld { wrist: Vec3::new(-0.13, 1.27, 0.13), fingers: Vec3::new(0.27, 0.17, 0.95).normalize(), palm_normal: Vec3::new(0.32, 0.91, -0.25).normalize(), lateral: Vec3::new(-0.84, 0.39, 0.38).normalize() },
        };
        let p_palm = emit_handheld_prop(&lib, &npc, HeldPropKind::Phone, Some(&hands_palm_text), 0.0).unwrap();
        let palm_long = Quat::from_array(p_palm.rot) * Vec3::Y;
        let palm_screen = Quat::from_array(p_palm.rot) * Vec3::Z;
        assert!(palm_long.z > 0.85, "palm-up texting phone must lie portrait along fingers (long={palm_long:?})");
        assert!(palm_screen.y > 0.85, "palm-up texting screen must face upward toward eyes (screen={palm_screen:?})");
    }
}
