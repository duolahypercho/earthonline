//! (`--muni-lrv4`) The textured light rail car, drawn in place of the plain
//! `muni` body. One GLB holds up to four levels of detail. It supplies shape,
//! UVs and names only: every colour, finish, pane and lamp follows from the
//! material's name, and whatever look the file still carries is not read. The
//! printed signs are one sheet beside it. TEXCOORD_0 is the baked cabin
//! visibility (and, once cooked, each pane's and sign's own square).
//! TEXCOORD_1 addresses the sheet.
use super::*;
use anyhow::Context;
use glam::{Mat3, Mat4, Vec3};
use std::f32::consts::{FRAC_PI_2, PI};
use eo_assets::material_extensions::{
    COOK_SOURCE, ExtensionMap, MapKind, MaterialExtensions, parse_glb,
};

pub const NAME: &str = "muni_lrv4";
/// The sheet's entry in the manifest.
pub const SIGNS: &str = "muni_lrv4_signs";
/// Beside the model. Its own file, so the plain fleet neither reads it nor
/// changes its cache key when it is absent.
const MANIFEST: &str = "public/assets/trains/muni_lrv4.provenance.json";

/// Metres in the car's frame: +Z runs towards the A cab, the railhead is y = 0.
pub const LENGTH: f64 = 22.86;
pub const FLOOR: f32 = 0.864;
/// Centres of the end trucks and of the two axles about each truck.
pub const TRUCK: f32 = 7.25;
pub const AXLE: f32 = 0.95;
pub const WHEEL_RADIUS: f32 = 0.33;
/// Centres of the double doorway beside the articulation and of the single
/// leaf behind the cab, at either end of the car.
pub const DOUBLE_DOOR: f32 = 3.16;
pub const SINGLE_DOOR: f32 = 9.12;
/// How far a leaf of the plain cars, the double and the single door slides.
/// `AG_RAIL_SLIDES` in agents_common.wgsl repeats it.
pub const SLIDES: [f32; 3] = [0.68, 0.60, 0.88];
/// Six of the saloon's seats in the A half (x, z, heading), at the feet's
/// origin: 0.32 m before the plane of the seat back, which puts the hips of
/// the seated clip on the pan. In order: the second blue row by the window,
/// the wall bench twice, the last blue row by the aisle, the red row beside
/// the door, the first blue row. The B half is the same turned half round.
/// All are clear of both doorways by a metre.
pub const SEATS: [[f32; 3]; 6] = [
    [-1.010, 5.905, 0.],
    [0.856, 4.809, -FRAC_PI_2],
    [0.856, 6.511, -FRAC_PI_2],
    [-0.574, 4.475, 0.],
    [1.010, 1.930, PI],
    [-1.010, 6.620, 0.],
];
/// How far a seated rider's origin goes below the floor. The pan is lower than
/// the seat the clip was made for; more than this would sink the shoes over
/// 10 mm into the floor.
pub const SEAT_DROP: f32 = 0.010;
/// Standing room in the aisle of the B half (x, z), beside free seats, and the
/// ride camera's place.
pub const STAND: [f32; 2] = [0., -5.30];
pub const EYE: f32 = 2.904;

/// Vertex parts 15 to 20 are door leaves: two for each entry of `SLIDES`, the
/// first towards +Z. Parts 21 to 26 are the wheelsets from the B end.
pub const DOOR_PART: u32 = 15;
pub const AXLE_PART: u32 = 21;

/// `normal[3]` of a vertex of the car says where the two bytes are that hold
/// what its 8-bit normal lost: in `joints`, or on the lettering, whose `joints`
/// and `weights` are its place on the sheet, in `uv`. Both codes are beyond
/// every code of a road car's refined normal (`vehicles::pack_normal_fine`,
/// at most 113) and a person's 0.
pub const NORMAL_IN_JOINTS: i8 = 127;
pub const NORMAL_IN_UV: i8 = 126;

/// The two components of an 8-bit normal that are not its largest (the lowest
/// axis is the largest on a tie).
fn smaller_axes(q: [f32; 3]) -> (usize, usize, usize) {
    let a = q.map(f32::abs);
    if a[0] >= a[1] && a[0] >= a[2] { (1, 2, 0) } else if a[1] >= a[2] { (0, 2, 1) } else { (0, 1, 2) }
}

/// What `q`, the 8-bit form of the unit normal `n`, lost of its two smaller
/// components, in 254ths of a step about 127.
fn normal_rest(q: [i8; 4], n: Vec3) -> [u8; 2] {
    let (i, j, _) = smaller_axes([q[0], q[1], q[2]].map(f32::from));
    [i, j].map(|k| (((n[k] * 127. - f32::from(q[k])) * 254.).round().clamp(-127., 127.) + 127.) as u8)
}

/// The normal that the shader reads (agents_draw.wgsl `ag_rail_normal`): the
/// largest component follows from unit length.
pub fn unpack_rail_normal(q: [i8; 4], rest: [u8; 2]) -> Vec3 {
    let q = [q[0], q[1], q[2]].map(f32::from);
    let (i, j, k) = smaller_axes(q);
    let mut n = [0.; 3];
    n[i] = (q[i] + (f32::from(rest[0]) - 127.) / 254.) / 127.;
    n[j] = (q[j] + (f32::from(rest[1]) - 127.) / 254.) / 127.;
    n[k] = (1. - n[i] * n[i] - n[j] * n[j]).max(0.).sqrt().copysign(q[k]);
    Vec3::from(n)
}

/// `params[2]` of a lamp. Beyond every door code, so no leaf motion applies.
const LEADING: f32 = 4.;
const TRAILING: f32 = -4.;
const MARKER: f32 = 5.;
/// `params[2]` of the box that shows the headsign's first letter alone.
const ROUTE: f32 = 6.;
/// `params[2]` of a wheelset's materials.
const TURNING: f32 = 7.;

/// The car's model in a library that was loaded with the switch on.
pub fn id(lib: &Library) -> Option<u32> {
    let mut names = lib.meta.model_names.iter();
    names.rposition(|n| n.strip_prefix("rail-") == Some(NAME)).map(|i| i as u32)
}

/// The surfaces the engine has a finish for. How each looks is one row, in
/// this order, of `AG_RAIL_LOOKS` in agents_draw.wgsl and of `PAINT`.
pub const LOOKS: [&str; 38] = [
    "shell", "red", "skirt", "mask", "insulator", "amber", "steel", "tread", "copper", "brass",
    "stainless", "seatframe", "gear", "gearlight", "resistor", "truck", "underframe", "spring",
    "rust", "dust", "roof", "rubber", "blacktrim", "bellows", "floor", "seat", "priority",
    "lining", "ceiling", "grip", "driverseat", "desk", "dash", "button", "hazard", "white",
    "decal", "reflector",
];

/// (`--car-surfaces`) The grain of the car's parts from the vehicles' surface library
/// (automotive/surfaces.rs): paint's orange peel, moulded and sheet materials,
/// brushed stainless. A part not named keeps its scan alone.
pub const SURFACES: [(&str, &str); 19] = [
    ("shell", "paint-orange-peel"), ("red", "paint-orange-peel"), ("skirt", "paint-orange-peel"),
    ("mask", "paint-orange-peel"), ("grip", "paint-orange-peel"), ("stainless", "aluminium-brushed"),
    ("seatframe", "aluminium-brushed"), ("floor", "vinyl-floor-speckle"), ("roof", "plastic-trim-coarse"),
    ("seat", "plastic-hard-grain"), ("priority", "plastic-hard-grain"), ("lining", "plastic-hard-grain"),
    ("ceiling", "plastic-hard-grain"), ("white", "plastic-hard-grain"), ("desk", "plastic-soft-grain"),
    ("dash", "plastic-soft-grain"), ("blacktrim", "plastic-soft-grain"), ("driverseat", "fabric-woven"),
    ("hazard", "rubber-ribbed"),
];

/// Colour (sRGB), roughness and metal of each of `LOOKS`. The shader draws from
/// its own rows. These are for the traced copy of the car, and a test holds the
/// two together.
pub const PAINT: [([u8; 3], f32, f32); 38] = [
    ([198, 201, 204], 0.34, 0.0), // shell
    ([196, 24, 34], 0.3, 0.0), // red
    ([124, 130, 136], 0.4, 0.0), // skirt
    ([18, 18, 20], 0.22, 0.0), // mask
    ([132, 60, 38], 0.35, 0.0), // insulator
    ([232, 140, 24], 0.3, 0.0), // amber
    ([150, 148, 144], 0.38, 1.0), // steel
    ([178, 176, 172], 0.22, 1.0), // tread
    ([170, 104, 66], 0.4, 1.0), // copper
    ([148, 126, 88], 0.56, 0.5), // brass
    ([188, 188, 186], 0.3, 1.0), // stainless
    ([172, 173, 172], 0.32, 1.0), // seatframe
    ([52, 54, 57], 0.6, 0.35), // gear
    ([150, 154, 158], 0.55, 0.45), // gearlight
    ([128, 123, 116], 0.65, 0.35), // resistor
    ([66, 66, 66], 0.62, 0.0), // truck
    ([48, 46, 44], 0.75, 0.0), // underframe
    ([34, 34, 36], 0.5, 0.0), // spring
    ([98, 68, 48], 0.85, 0.2), // rust
    ([104, 98, 88], 0.9, 0.0), // dust
    ([66, 68, 70], 0.8, 0.0), // roof
    ([20, 20, 21], 0.8, 0.0), // rubber
    ([24, 24, 26], 0.55, 0.0), // blacktrim
    ([26, 26, 28], 0.75, 0.0), // bellows
    ([58, 62, 68], 0.7, 0.0), // floor
    ([28, 72, 132], 0.42, 0.0), // seat
    ([176, 30, 38], 0.42, 0.0), // priority
    ([206, 207, 204], 0.45, 0.0), // lining
    ([222, 223, 220], 0.55, 0.0), // ceiling
    ([232, 178, 24], 0.38, 0.0), // grip
    ([38, 40, 44], 0.75, 0.0), // driverseat
    ([52, 55, 60], 0.6, 0.0), // desk
    ([103, 106, 108], 0.82, 0.0), // dash
    ([40, 42, 44], 0.45, 0.0), // button
    ([236, 196, 30], 0.5, 0.0), // hazard
    ([228, 228, 226], 0.5, 0.0), // white
    ([255, 255, 255], 0.42, 0.0), // decal
    ([214, 214, 214], 0.12, 1.0), // reflector
];

/// Panes: tint (sRGB) and opacity. `glass` and `cabglass` have the plain cars'
/// opacity, which the shader turns into laminated glass. Anything clearer keeps
/// its own.
pub const GLASS: [(&str, [u8; 3], f32); 5] = [
    ("glass", [58, 64, 66], 0.32),
    ("windscreen", [150, 162, 164], 0.22),
    ("cabglass", [44, 48, 52], 0.52),
    ("lens", [236, 238, 240], 0.14),
    ("partition", [170, 180, 180], 0.18),
];

/// Lamps: colour (linear) and strength. The shader makes the light of the head
/// and tail lamps itself, so for those two only the colour shows. `cabinlight`
/// is as strong as the plain cars', which has been seen in the game.
pub const LAMPS: [(&str, [f32; 3], f32); 7] = [
    ("headlamp", [1.0, 0.97, 0.90], 12.0),
    ("turnlamp", [1.0, 0.45, 0.04], 6.0),
    ("taillamp", [1.0, 0.02, 0.02], 3.0),
    ("markerlamp", [1.0, 0.45, 0.04], 4.0),
    ("cabinlight", [1.0, 0.97, 0.92], 2.1),
    ("doorlamp", [1.0, 0.05, 0.03], 2.0),
    ("buttonlamp", [0.1, 0.9, 0.25], 1.5),
];

/// The finish in agents_draw.wgsl `ag_rail_finish` for a material of the car.
/// None for a name nobody has given one, which would draw as flat grey.
fn finish(name: &str) -> Option<f32> {
    Some(match name {
        "headlamp" | "taillamp" | "markerlamp" => 6.,
        // The cars of this fleet carry no route map: both boards show the headsign.
        "destination" | "passenger_display" | "route_sign" => 13.,
        "door_notice" => 16.,
        // Glass by its alpha, and lamps that only glow or stay dark.
        "glass" | "cabglass" | "windscreen" | "lens" | "partition"
        | "cabinlight" | "buttonlamp" | "turnlamp" | "doorlamp" | "run_number" => 0.,
        _ => 100. + LOOKS.iter().position(|n| *n == name)? as f32,
    })
}

fn linear(colour: [u8; 3]) -> [f32; 3] {
    colour.map(|c| crate::srgb_to_linear(f32::from(c) / 255.))
}

/// A material made from its name alone, without the sheet.
fn dress(name: &str, leaf: f32, axle: bool) -> Result<crate::AgentMaterial> {
    let finish = finish(name)
        .with_context(|| format!("{name}: no such material, give it a row in LOOKS, PAINT and AG_RAIL_LOOKS"))?;
    let mut m = crate::AgentMaterial { layer: -1, ..Default::default() };
    let mut set = |colour: [f32; 3], alpha: f32, rough: f32, metal: f32| {
        m.base = [colour[0], colour[1], colour[2], alpha];
        m.params = [rough, metal, if axle { TURNING } else { leaf }, finish];
    };
    let glass = GLASS.iter().find(|g| g.0 == name);
    let lamp = LAMPS.iter().find(|l| l.0 == name);
    if let Some(&(_, tint, alpha)) = glass {
        set(linear(tint), alpha, 0.04, 0.);
    } else if let Some(&(_, colour, _)) = lamp {
        set(colour, 1., 0.5, 0.);
    } else if let Some(row) = LOOKS.iter().position(|n| *n == name) {
        let (colour, rough, metal) = PAINT[row];
        set(linear(colour), 1., rough, metal);
    } else if name == "door_notice" {
        // The paper of the printed notice (agents_draw.wgsl `ag_door_notice`).
        set([0.79, 0.77, 0.69], 1., 0.5, 0.);
    } else {
        // The dark face of a sign. The shader draws its lamps.
        set([0.006, 0.009, 0.012], 1., 0.5, 0.);
    }
    if glass.is_some() {
        m.flags = crate::F_BLEND | crate::F_GLASS | crate::F_THIN_GLASS;
        m.thin_absorption = 0.25;
    }
    if let Some(&(_, colour, strength)) = lamp {
        let light = colour.map(|c| c * strength);
        m.emissive = [light[0], light[1], light[2], 0.];
    }
    match name {
        "headlamp" => m.params[2] = LEADING,
        "taillamp" => m.params[2] = TRAILING,
        "markerlamp" => m.params[2] = MARKER,
        "route_sign" => m.params[2] = ROUTE,
        // Dark until the game tracks turns and the door warning.
        "turnlamp" | "doorlamp" => m.emissive = [0.; 4],
        _ => {}
    }
    Ok(m)
}

/// The printed signs, the one picture the car takes: 8-bit RGBA, clear where
/// there is no print.
fn signs(file: &[u8]) -> Result<ExtensionMap> {
    let mut reader = png::Decoder::new(std::io::Cursor::new(file)).read_info().context("the sign sheet")?;
    let mut rgba = vec![0; reader.output_buffer_size().context("the sign sheet is too large")?];
    let info = reader.next_frame(&mut rgba).context("the sign sheet")?;
    ensure!(info.color_type == png::ColorType::Rgba && info.bit_depth == png::BitDepth::Eight,
        "the sign sheet must be 8-bit RGBA, not {:?} {:?}", info.color_type, info.bit_depth);
    rgba.truncate(info.buffer_size());
    Ok(ExtensionMap {
        kind: MapKind::BaseColor,
        // The only pair a vertex carries (gltf_maps.wgsl `pbr_uv`).
        uv_set: 0,
        alpha_cutoff: 0.5,
        width: info.width,
        height: info.height,
        rgba: rgba.into(),
        offset: [0.; 2],
        scale: [1.; 2],
        rotation: 0.,
        normal_scale: 1.,
        // Clamped to the sheet's edge.
        wrap: [1; 2],
    })
}

/// Signs read towards the side their faces point, wherever they hang.
/// `optical_uvs` takes that side from the place of the board alone.
fn face_signs(body: &mut CookedBody) {
    for v in &mut body.vertices {
        let inside = match body.material_names[(v.tag & 0xffff) as usize].as_str() {
            "destination" | "route_sign" => false,
            "passenger_display" | "door_pos_door_notice" | "door_neg_door_notice" => true,
            _ => continue,
        };
        let k = if v.normal[0].unsigned_abs() > v.normal[2].unsigned_abs() { 0 } else { 2 };
        if (f32::from(v.normal[k]) * v.pos[k] < 0.) != inside {
            v.uv[0] = u16::MAX - v.uv[0];
        }
    }
}

fn nearest_axle(z: f32) -> u32 {
    let mut axles = (0..6).map(|i| (i, ((i / 2) as f32 - 1.) * TRUCK + if i % 2 == 0 { -AXLE } else { AXLE }));
    let first = axles.next().unwrap();
    axles.fold(first, |a, b| if (z - b.1).abs() < (z - a.1).abs() { b } else { a }).0
}

pub(super) fn cook(bytes: &[u8], sheet: &[u8]) -> Result<Library> {
    let sheet = signs(sheet)?;
    let mut body = crate::props::cook_static_glb(bytes, true)?;
    let gltf = parse_glb(bytes)?;
    let blob = gltf.blob.as_deref().unwrap_or_default();
    let doc = &gltf.document;

    // A node at the root of the scene named lod1, lod2 or lod3 (or starting so)
    // holds that level. Everything else is the full car.
    let mut level = vec![0; doc.nodes().count()];
    let scene = doc.default_scene().or_else(|| doc.scenes().next()).context("no scene")?;
    for root in scene.nodes() {
        let name = root.name().unwrap_or_default().to_ascii_lowercase();
        let Some(k) = (1..crate::LODS).find(|k| name.starts_with(&format!("lod{k}"))) else { continue };
        let mut nodes = vec![root];
        while let Some(node) = nodes.pop() {
            level[node.index()] = k;
            nodes.extend(node.children());
        }
    }

    let mut world = vec![Mat4::IDENTITY; level.len()];
    let mut nodes: Vec<_> = scene.nodes().map(|n| (n, Mat4::IDENTITY)).collect();
    while let Some((node, parent)) = nodes.pop() {
        world[node.index()] = parent * Mat4::from_cols_array_2d(&node.transform().matrix());
        nodes.extend(node.children().map(|child| (child, world[node.index()])));
    }

    // In the vertex fields a rigid body leaves free: the sheet's coordinates as
    // one pair of floats, and what the 8-bit normal lost.
    let mut vertex_level = vec![0; body.vertices.len()];
    let mut vertex_primitive = vec![0; body.vertices.len()];
    for (i, &[node, primitive, first, count]) in body.prims.iter().enumerate() {
        let run = first as usize..(first + count) as usize;
        vertex_level[run.clone()].fill(level[node as usize]);
        vertex_primitive[run.clone()].fill(i);
        let Some(v) = body.vertices[run.clone()].first() else { continue };
        let name = &body.material_names[(v.tag & 0xffff) as usize];
        let lettering = leaf_name(name).0 == "decal";
        let primitive = doc.nodes().nth(node as usize).and_then(|n| n.mesh())
            .and_then(|m| m.primitives().nth(primitive as usize)).context("cooked primitive")?;
        let reader = primitive.reader(|b| match b.source() {
            gltf::buffer::Source::Bin => Some(blob),
            gltf::buffer::Source::Uri(_) => None,
        });
        if lettering {
            let uv = reader.read_tex_coords(1).with_context(|| format!("{name}: the sign sheet needs TEXCOORD_1"))?;
            for (v, [s, t]) in body.vertices[run.clone()].iter_mut().zip(uv.into_f32()) {
                (v.joints, v.weights) = (s.to_le_bytes(), t.to_le_bytes());
            }
        }
        // The same transform and normalisation as `cook_static_glb`.
        let Some(normals) = reader.read_normals() else { continue };
        let turn = Mat3::from_mat4(world[node as usize]).inverse().transpose();
        for (v, n) in body.vertices[run].iter_mut().zip(normals) {
            let n = (turn * Vec3::from(n)).normalize_or_zero();
            if n == Vec3::ZERO { continue; }
            let rest = normal_rest(v.normal, n);
            if lettering {
                (v.uv, v.normal[3]) = (rest.map(u16::from), NORMAL_IN_UV);
            } else {
                (v.joints, v.normal[3]) = ([rest[0], rest[1], 0, 0], NORMAL_IN_JOINTS);
            }
        }
    }

    // Panes go to the glass pass by their name, whatever the file says, in the
    // order of the file's primitives.
    let mut triangles: Vec<[u32; 3]> = body.opaque.chunks_exact(3).chain(body.glass.chunks_exact(3))
        .map(|t| [t[0], t[1], t[2]]).collect();
    triangles.sort_by_key(|t| vertex_primitive[t[0] as usize]);
    (body.opaque, body.glass) = Default::default();
    for t in triangles {
        let name = &body.material_names[(body.vertices[t[0] as usize].tag & 0xffff) as usize];
        let name = leaf_name(name).0;
        if GLASS.iter().any(|g| g.0 == name) { &mut body.glass } else { &mut body.opaque }.extend(t);
    }

    // One index list per level over the shared vertices. Panes are welded by
    // place, so mark their edges level by level.
    let mut levels: [[Vec<u32>; 2]; crate::LODS] = Default::default();
    for (pass, list) in [std::mem::take(&mut body.opaque), std::mem::take(&mut body.glass)].iter().enumerate() {
        for tri in list.chunks_exact(3) {
            levels[vertex_level[tri[0] as usize]][pass].extend_from_slice(tri);
        }
    }
    for list in &mut levels {
        [body.opaque, body.glass] = std::mem::take(list);
        optical_uvs(&mut body, false);
        optical_uvs(&mut body, true);
        *list = [std::mem::take(&mut body.opaque), std::mem::take(&mut body.glass)];
    }
    face_signs(&mut body);
    ensure!(!levels[0][0].is_empty(), "no full-detail geometry outside the lod nodes");

    // The table the road vehicles use: two factor rows, the map, the parent.
    // Double and single doors share names but not their travel.
    let mut lib = Library::default();
    let mut table = vec![];
    let mut rows = BTreeMap::new();
    for v in &mut body.vertices {
        let local = (v.tag & 0xffff) as usize;
        let (name, side) = leaf_name(&body.material_names[local]);
        let (name, axle) = name.strip_prefix("axle_").map_or((name, false), |n| (n, true));
        let kind = if v.pos[2].abs() < 0.5 * (DOUBLE_DOOR + SINGLE_DOOR) { 2. } else { 3. };
        let leaf = side * kind;
        let part = if side != 0. {
            DOOR_PART + 2 * (kind as u32 - 1) + u32::from(side < 0.)
        } else if axle {
            AXLE_PART + nearest_axle(v.pos[2])
        } else {
            0
        };
        let row = if let Some(&row) = rows.get(&(local, leaf as i32)) { row } else {
            let mut parent = dress(name, leaf, axle)?;
            if name == "decal" {
                parent.emissive[3] = -(table.len() as f32 + 1.);
                let descriptors = lib.gltf_maps.descriptors(std::slice::from_ref(&sheet));
                let mut factors = MaterialExtensions::default().rows();
                factors[1].layer = -1 - descriptors.len() as i32;
                table.extend(factors.into_iter().chain(descriptors).map(bytemuck::cast::<_, crate::AgentMaterial>));
            }
            table.push(parent);
            let row = table.len() as u32 - 1;
            rows.insert((local, leaf as i32), row);
            row
        };
        v.tag = crate::tag(row, part);
    }
    ensure!(table.len() <= 65536, "material overflow");
    body.materials = table;

    let triangles = |[opaque, glass]: &[Vec<u32>; 2]| ((opaque.len() + glass.len()) / 3) as u32;
    body.triangles = triangles(&levels[0]);
    [body.opaque, body.glass] = std::mem::take(&mut levels[0]);
    lib.append_static_body(&body, NAME, 0.);
    for (slot, list) in levels.iter().enumerate().skip(1) {
        if triangles(list) == 0 {
            // A missing level draws the next finer one.
            lib.models[0].meshes[slot] = lib.models[0].meshes[slot - 1];
            continue;
        }
        let [opaque, glass] = list;
        lib.models[0].meshes[slot] = lib.meshes.len() as u32;
        lib.meshes.push(crate::GpuMesh {
            first_index: lib.indices.len() as u32,
            index_count: opaque.len() as u32,
            glass_first: (lib.indices.len() + opaque.len()) as u32,
            glass_count: glass.len() as u32,
            ..lib.meshes[0]
        });
        lib.indices.extend(opaque.iter().chain(glass));
        lib.meta.mesh_triangles.push(triangles(list));
    }
    Ok(lib)
}

/// The finish of a door leaf's material, and the side its leaf slides to.
fn leaf_name(name: &str) -> (&str, f32) {
    name.strip_prefix("door_pos_").map(|n| (n, 1.))
        .or_else(|| name.strip_prefix("door_neg_").map(|n| (n, -1.)))
        .unwrap_or((name, 0.))
}

/// Move the cooked table's links to the end of the host's rows and its map
/// layers behind the host's images. The plain rail rows (packed signs, the
/// passenger map) hold other data in these fields and never come here.
pub(super) fn rebase(materials: &mut [crate::AgentMaterial], rows: usize, images: usize) {
    for i in 0..materials.len() {
        let link = -materials[i].emissive[3];
        if link < 1. || i as f32 <= link { continue; }
        let factors = link as usize;
        for map in &mut materials[factors + 1..i] {
            map.params[0] += images as f32;
        }
        materials[i].emissive[3] -= rows as f32;
    }
}

/// Load the car behind the plain fleet and return its model.
pub fn install(lib: &mut Library, root: &Path, cache: Option<&Path>, rebuild: bool) -> Result<u32> {
    let start = Instant::now();
    let raw = std::fs::read(root.join(MANIFEST)).with_context(|| format!("--muni-lrv4: {MANIFEST}"))?;
    let manifest: Manifest = serde_json::from_slice(&raw)?;
    let asset = manifest.models.get(NAME).with_context(|| format!("{MANIFEST}: no {NAME}"))?;
    let bytes = crate::catalog::read_verified(root, asset)?;
    let asset = manifest.models.get(SIGNS).with_context(|| format!("{MANIFEST}: no {SIGNS}"))?;
    let sheet = crate::catalog::read_verified(root, asset)?;
    let sources = [
        raw.as_slice(),
        include_bytes!("lrv4.rs"),
        include_bytes!("../rail.rs"),
        include_bytes!("../props.rs"),
        include_bytes!("../library.rs"),
        COOK_SOURCE,
        eo_assets::extension_atlas::COOK_SOURCE,
    ];
    let (set, warm) = cooked(&sources, cache, rebuild, || cook(&bytes, &sheet))?;
    let id = lib.models.len() as u32;
    place(lib, set, |_| true)?;
    ensure!(self::id(lib) == Some(id), "{NAME}: model names out of step");
    let model = &lib.models[id as usize];
    eprintln!(
        "startup: {NAME} {} {:.1} ms, {} maps, triangles per level {:?}",
        if warm { "warm" } else { "cold" },
        start.elapsed().as_secs_f64() * 1e3,
        lib.gltf_maps.images.len(),
        model.meshes.map(|m| lib.meta.mesh_triangles[m as usize]),
    );
    Ok(id)
}

#[cfg(test)]
mod tests;
