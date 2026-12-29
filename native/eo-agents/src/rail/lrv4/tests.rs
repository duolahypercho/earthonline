use super::*;
use crate::{AgentMaterial, F_GLASS};
use eo_assets::material_extensions::ExtensionRow;
use glam::{Vec2, Vec3};
use serde_json::{Value, json};

/// One flat quad under a node: read from its front, `right` and `up` are the
/// half extents and the face points along `right` x `up`.
struct Quad {
    node: &'static str,
    material: &'static str,
    at: [f32; 3],
    right: [f32; 3],
    up: f32,
    uv1: bool,
}

fn quad(node: &'static str, material: &'static str, at: [f32; 3], right: [f32; 3]) -> Quad {
    Quad { node, material, at, right, up: 0.1, uv1: true }
}

/// Coordinates outside 0..1, which a clamped 16-bit pair would lose.
const UV1: [[f32; 2]; 4] = [[-0.25, 1.75], [0.5, 1.75], [0.5, 0.125], [-0.25, 0.125]];
/// The lettering's set, in the whole numbers from 0 to 65535 that the exporter
/// writes for 0..1: left, right, and bottom, top.
const PACKED: [[u16; 2]; 2] = [[0, 13107], [65535, 16384]];
const TEXEL: [u8; 4] = [200, 40, 60, 255];

fn png(colour: png::ColorType, texel: &[u8]) -> Vec<u8> {
    let mut file = vec![];
    let mut png = png::Encoder::new(&mut file, 1, 1);
    png.set_color(colour);
    png.set_depth(png::BitDepth::Eight);
    png.write_header().unwrap().write_image_data(texel).unwrap();
    file
}

/// A sign sheet of one texel.
fn sheet() -> Vec<u8> {
    png(png::ColorType::Rgba, &TEXEL)
}

fn load(file: &[u8]) -> Result<Library> {
    cook(file, &sheet())
}

/// A small car file with one mesh for each quad. `painted` gives every
/// material a look the engine must not follow: a wrong colour, roughness,
/// metal, glow and picture, and blending on all the wrong parts. Without it
/// the materials have their names alone.
fn glb(quads: &[Quad], painted: bool) -> Vec<u8> {
    let mut bin = vec![];
    let mut views = vec![];
    let mut view = |bytes: Vec<u8>| {
        bin.resize(bin.len().next_multiple_of(4), 0u8);
        views.push(json!({"buffer":0,"byteOffset":bin.len(),"byteLength":bytes.len()}));
        bin.extend(bytes);
        views.len() - 1
    };
    let images = [json!({"bufferView":view(png(png::ColorType::Rgba, &[9, 250, 9, 40])),"mimeType":"image/png"})];
    let mut names: Vec<&str> = vec![];
    let (mut accessors, mut meshes, mut nodes, mut roots) = (vec![], vec![], vec![], vec![]);
    for q in quads {
        let (at, right, up) = (Vec3::from(q.at), Vec3::from(q.right), Vec3::Y * q.up);
        let corners = [at - right - up, at + right - up, at + right + up, at - right + up];
        let n = right.cross(up).normalize();
        let floats = |v: Vec<f32>| v.iter().flat_map(|f| f.to_le_bytes()).collect::<Vec<u8>>();
        let first = accessors.len();
        let packed = q.material == "decal";
        let uv1 = if packed {
            let [[left, right], [bottom, top]] = PACKED;
            [left, bottom, right, bottom, right, top, left, top].iter().flat_map(|c| c.to_le_bytes()).collect()
        } else {
            floats(UV1.concat())
        };
        accessors.extend([
            json!({"bufferView":view(floats(corners.iter().flat_map(|p| p.to_array()).collect())),"componentType":5126,"count":4,"type":"VEC3",
                "min":corners.iter().copied().reduce(Vec3::min).unwrap().to_array(),"max":corners.iter().copied().reduce(Vec3::max).unwrap().to_array()}),
            json!({"bufferView":view(floats([n.to_array(); 4].concat())),"componentType":5126,"count":4,"type":"VEC3"}),
            json!({"bufferView":view(floats([0.25, 0.5].repeat(4))),"componentType":5126,"count":4,"type":"VEC2"}),
            json!({"bufferView":view(uv1),"componentType":if packed { 5123 } else { 5126 },"normalized":packed,"count":4,"type":"VEC2"}),
            json!({"bufferView":view([0u16, 1, 2, 0, 2, 3].iter().flat_map(|i| i.to_le_bytes()).collect()),"componentType":5123,"count":6,"type":"SCALAR"}),
        ]);
        let material = names.iter().position(|n| *n == q.material).unwrap_or_else(|| {
            names.push(q.material);
            names.len() - 1
        });
        let mut attributes = json!({"POSITION":first,"NORMAL":first + 1,"TEXCOORD_0":first + 2});
        if q.uv1 { attributes["TEXCOORD_1"] = json!(first + 3); }
        meshes.push(json!({"primitives":[{"attributes":attributes,"indices":first + 4,"material":material}]}));
        // Each named root holds its quads as children, as an exporter writes them.
        let root = nodes.iter().position(|n: &Value| n["name"] == q.node).unwrap_or_else(|| {
            nodes.push(json!({"name":q.node,"children":[]}));
            roots.push(nodes.len() - 1);
            nodes.len() - 1
        });
        let child = nodes.len();
        nodes[root]["children"].as_array_mut().unwrap().push(json!(child));
        nodes.push(json!({"name":format!("{}_{child}", q.material),"mesh":meshes.len() - 1}));
    }
    let materials: Vec<Value> = names.iter().map(|&name| {
        if !painted { return json!({"name":name}); }
        let picture = json!({"index":0,"texCoord":1});
        let mut m = json!({"name":name, "emissiveFactor":[0.2,1.,0.2], "normalTexture":picture, "occlusionTexture":picture,
            "pbrMetallicRoughness":{"baseColorFactor":[0.1,0.9,0.1,0.7],"roughnessFactor":0.99,"metallicFactor":0.6,
                "baseColorTexture":picture,"metallicRoughnessTexture":picture}});
        // Glass comes out opaque, everything else blended.
        if !GLASS.iter().any(|g| leaf_name(name).0 == g.0) { m["alphaMode"] = json!("BLEND"); }
        m
    }).collect();
    let doc = json!({
        "asset":{"version":"2.0"}, "scenes":[{"nodes":roots}], "nodes":nodes, "meshes":meshes,
        "buffers":[{"byteLength":bin.len()}], "bufferViews":views, "accessors":accessors,
        "materials":materials, "images":if painted { &images[..] } else { &[] },
        "textures":if painted { vec![json!({"source":0})] } else { vec![] },
    });
    gltf::binary::Glb {
        header: gltf::binary::Header { magic: *b"glTF", version: 2, length: 0 },
        json: serde_json::to_vec(&doc).unwrap().into(),
        bin: Some(bin.into()),
    }.to_vec().unwrap()
}

const Z: [f32; 3] = [0., 0., 0.2];
fn car_quads() -> Vec<Quad> {
    vec![
        quad("Body", "shell", [-1.3, 1.5, 5.], Z),
        quad("Body", "door_pos_shell", [1.3, 1.5, 3.5], Z),
        quad("Body", "door_neg_shell", [1.3, 1.5, 2.8], Z),
        quad("Body", "door_neg_shell", [1.3, 1.5, 9.1], Z),
        quad("Body", "door_pos_shell", [-1.3, 1.5, -9.1], Z),
        quad("Body", "axle_tread", [0.7, 0.33, 8.2], [0., 0., 0.2]),
        quad("Body", "axle_tread", [0.7, 0.33, -6.3], [0., 0., 0.2]),
        quad("Body", "glass", [-1.3, 2.1, 5.], Z),
        quad("Body", "partition", [0., 2.1, 9.3], [0.4, 0., 0.]),
        quad("Body", "headlamp", [0.48, 1.09, 10.8], [0.05, 0., 0.]),
        quad("Body", "taillamp", [0.48, 0.60, 10.8], [0.05, 0., 0.]),
        quad("Body", "floor", [0., 0.864, 1.], Z),
        quad("Body", "decal", [-1.31, 1.5, 6.], Z),
        quad("Body", "door_pos_decal", [1.31, 1.5, -5.], Z),
        quad("lod1", "shell", [-1.3, 1.5, 5.], Z),
        quad("lod1", "door_pos_shell", [1.3, 1.5, 3.5], Z),
        quad("LOD3_far", "shell", [-1.3, 1.5, 5.], Z),
    ]
}

/// A rebased or cooked parent's map rows, checked against the layout the
/// renderer reads (`PbrFeatures::for_table`, gltf_maps.wgsl).
fn descriptors(lib: &Library, material: usize) -> &[ExtensionRow] {
    let link = -lib.materials[material].emissive[3];
    assert!(link >= 1. && link.fract() == 0., "no maps on {material}");
    let rows: &[ExtensionRow] = bytemuck::cast_slice(&lib.materials);
    let second = link as usize;
    assert_eq!(second + (-rows[second].layer) as usize, material);
    &rows[second + 1..material]
}

fn drawn(lib: &Library, model: usize, slot: usize) -> Vec<crate::AgentVertex> {
    let m = lib.meshes[lib.models[model].meshes[slot] as usize];
    [(m.first_index, m.index_count), (m.glass_first, m.glass_count)].iter()
        .flat_map(|&(first, count)| &lib.indices[first as usize..(first + count) as usize])
        .map(|&i| lib.vertices[(m.base_vertex + i as i32) as usize])
        .collect()
}

/// The place on the maps that a mapped vertex carries.
fn map_uv(v: &crate::AgentVertex) -> Vec2 {
    Vec2::new(f32::from_le_bytes(v.joints), f32::from_le_bytes(v.weights))
}

fn at(vertices: &[crate::AgentVertex], z: f32, y: f32) -> crate::AgentVertex {
    *vertices.iter().find(|v| (v.pos[2] - z).abs() < 0.21 && (v.pos[1] - y).abs() < 0.11).expect("vertex")
}

#[test]
fn lrv4_the_sheet_reaches_the_lettering_and_levels_fall_back_to_the_next_finer_one() {
    let lib = load(&glb(&car_quads(), false)).unwrap();
    assert_eq!(lib.gltf_maps.images.len(), 1);
    assert_eq!((&*lib.gltf_maps.images[0].rgba, lib.gltf_maps.images[0].srgb), (&TEXEL[..], true));
    let full = drawn(&lib, 0, 0);
    let mapped: Vec<_> = full.iter().filter(|v| lib.materials[(v.tag & 0xffff) as usize].emissive[3] < 0.).collect();
    // The two pieces of lettering and no other part.
    assert_eq!(mapped.len(), 12);
    let fixed = at(&full, 6., 1.5);
    let row = (fixed.tag & 0xffff) as usize;
    let maps = descriptors(&lib, row);
    assert_eq!(maps.len(), 1);
    // Base colour, cut out by its alpha, clamped, on the pair a vertex carries.
    assert_eq!((maps[0].b[3], maps[0].c, maps[0].extra[0]), (MapKind::BaseColor as u32 as f32, [0., 1., 1., 0.], 0.5));
    assert_eq!((lib.materials[row].base, lib.materials[row].flags), ([1.; 4], 0));
    // The exporter's 16-bit coordinates come out as fractions of the sheet.
    for v in mapped.iter().filter(|v| (v.tag & 0xffff) as usize == row) {
        let want = Vec2::new(if v.pos[2] > 6. { 0.2 } else { 0. }, if v.pos[1] > 1.5 { 0.250004 } else { 1. });
        assert!(map_uv(v).distance(want) < 1e-5, "{} at {:?}, not {want}", map_uv(v), v.pos);
    }
    // Floats arrive whole, and UV0 keeps the bake.
    let leaf = mapped.iter().find(|v| v.pos[0] > 0.).unwrap();
    assert!(UV1.contains(&map_uv(leaf).to_array()), "{}", map_uv(leaf));
    // The lettering's spare normal bytes are in UV0, everything else's in joints.
    assert_eq!((leaf.tag >> 31, leaf.normal[3], leaf.uv), (0, NORMAL_IN_UV, [127, 127]));
    let shell = at(&full, 5., 1.5);
    assert_eq!((shell.normal[3], shell.joints, shell.uv), (NORMAL_IN_JOINTS, [127, 127, 0, 0], [16384, 32768]));

    let count = |slot| drawn(&lib, 0, slot).len() / 3;
    assert_eq!([0, 1, 2, 3].map(count), [28, 4, 4, 2]);
    assert_eq!(lib.models[0].meshes, [0, 1, 1, 2]);
    assert_eq!(lib.meta.mesh_triangles, [28, 4, 2]);
}

/// One quad of every name the engine knows, each at its own place along the car.
#[test]
fn lrv4_takes_every_look_from_the_engine_and_none_from_the_file() {
    let names: Vec<&str> = LOOKS.iter().copied().chain(GLASS.iter().map(|g| g.0)).chain(LAMPS.iter().map(|l| l.0))
        .chain(["destination", "passenger_display", "route_sign", "run_number", "door_notice", "door_pos_decal", "door_neg_glass"])
        .collect();
    let z = |i: usize| i as f32 * 0.5 - 14.;
    let quads: Vec<Quad> = names.iter().enumerate().map(|(i, &n)| quad("Body", n, [-1.3, 1.5, z(i)], Z)).collect();
    let file = glb(&quads, false);
    let lib = load(&file).unwrap();
    let full = drawn(&lib, 0, 0);
    let close = |a: [f32; 4], b: [f32; 3]| (0..3).all(|k| (a[k] - b[k]).abs() < 1e-5);
    let material = |i: usize| {
        let v = full.iter().find(|v| (v.pos[2] - z(i)).abs() < 0.21).unwrap();
        lib.materials[(v.tag & 0xffff) as usize]
    };
    for (i, &name) in names.iter().enumerate() {
        let m = material(i);
        let bare = leaf_name(name).0;
        assert_eq!(m.params[3], finish(bare).unwrap(), "{name}");
        let glass = GLASS.iter().find(|g| g.0 == bare);
        assert_eq!(m.flags & F_GLASS != 0, glass.is_some(), "{name}");
        assert_eq!(m.emissive[3] < 0., bare == "decal", "{name}");
        let lit: [f32; 3] = [m.emissive[0], m.emissive[1], m.emissive[2]];
        if let Some(&(_, tint, alpha)) = glass {
            assert!(close(m.base, linear(tint)) && m.base[3] == alpha && lit == [0.; 3], "{name}: {:?}", m.base);
        } else if let Some(&(_, colour, strength)) = LAMPS.iter().find(|l| l.0 == bare) {
            let strength = if matches!(bare, "turnlamp" | "doorlamp") { 0. } else { strength };
            assert!(close(m.base, colour) && lit == colour.map(|c| c * strength), "{name}: {lit:?}");
        } else {
            assert_eq!(lit, [0.; 3], "{name}");
            if let Some(row) = LOOKS.iter().position(|n| *n == bare) {
                let (colour, rough, metal) = PAINT[row];
                assert!(close(m.base, linear(colour)), "{name}: {:?}", m.base);
                assert_eq!(m.params[..2], [rough, metal], "{name}");
            }
        }
    }
    // A few by their numbers, so that a wrong table cannot agree with itself.
    let of = |name: &str| material(names.iter().position(|n| *n == name).unwrap());
    assert!(close(of("shell").base, [0.564712, 0.584078, 0.603827]));
    assert!(close(of("decal").base, [1.; 3]));
    assert_eq!((of("glass").base[3], of("cabglass").base[3], of("lens").base[3]), (0.32, 0.52, 0.14));
    assert!(close(of("cabinlight").emissive, [2.1, 2.037, 1.932]));
    assert!(close(of("markerlamp").emissive, [4., 1.8, 0.16]));
    assert!(close(of("destination").base, [0.006, 0.009, 0.012]));
    // Six panes are blended: the five kinds and the door's.
    assert_eq!(lib.meshes[lib.models[0].meshes[0] as usize].glass_count, 6 * 6);

    // A file that still has a look, and a wrong one, gives the same library.
    let painted_file = glb(&quads, true);
    assert_ne!(painted_file, file);
    let painted = load(&painted_file).unwrap();
    let bytes = |l: &Library| [
        bytemuck::cast_slice::<_, u8>(&l.materials).to_vec(), bytemuck::cast_slice(&l.vertices).to_vec(),
        bytemuck::cast_slice(&l.indices).to_vec(), bytemuck::cast_slice(&l.meshes).to_vec(), bytemuck::cast_slice(&l.models).to_vec(),
    ];
    assert_eq!(bytes(&painted), bytes(&lib));
    assert_eq!(painted.gltf_maps.images, lib.gltf_maps.images);
}

#[test]
fn lrv4_names_give_every_part_its_finish_and_motion() {
    let lib = load(&glb(&car_quads(), false)).unwrap();
    let full = drawn(&lib, 0, 0);
    let part = |z, y| {
        let v = at(&full, z, y);
        ((v.tag >> 16) & 255, lib.materials[(v.tag & 0xffff) as usize])
    };
    let look = |name| 100. + LOOKS.iter().position(|n| *n == name).unwrap() as f32;
    // Doors by the direction of their name, and by the doorway they stand in.
    for (z, code, leaf) in [(3.5, 17, 2.), (2.8, 18, -2.), (9.1, 20, -3.), (-9.1, 19, 3.)] {
        let (tag, m) = part(z, 1.5);
        assert_eq!((tag, m.params[2], m.params[3]), (code, leaf, look("shell")), "door at {z}");
        // agents_draw.wgsl builds the part back from the leaf code.
        assert_eq!(tag, (13. + 2. * leaf.abs()) as u32 + u32::from(leaf < 0.));
    }
    assert_eq!(part(8.2, 0.33).0, AXLE_PART + 5);
    assert_eq!(part(-6.3, 0.33).0, AXLE_PART + 1);
    for i in 0..6 {
        let z = ((i / 2) as f32 - 1.) * TRUCK + if i % 2 == 0 { -AXLE } else { AXLE };
        assert_eq!(nearest_axle(z), i);
    }
    assert_eq!(part(8.2, 0.33).1.params[2..], [TURNING, look("tread")]);
    let finish = |z, y| part(z, y).1;
    assert_eq!(finish(5., 1.5).params[2..], [0., look("shell")]);
    assert_eq!(finish(1., 0.864).params[2..], [0., look("floor")]);
    assert_eq!(finish(10.8, 1.09).params[2..], [4., 6.]);
    assert_eq!(finish(10.8, 0.60).params[2..], [-4., 6.]);
    // Saloon glass takes the plain cars' laminated finish, a clear screen its own tint.
    assert_eq!((finish(5., 2.1).base[3], finish(5., 2.1).flags & F_GLASS), (0.32, F_GLASS));
    assert_eq!(finish(9.3, 2.1).base[3], 0.18);
}

#[test]
fn lrv4_signs_read_from_their_own_front_wherever_they_hang() {
    // The two sides are not mirror images: right of the A half behind the
    // single door, left beside the double door, the B half turned half round.
    let mut quads = vec![];
    for (z, half) in [(7.69, 1.), (4.83, -1.)] {
        quads.push(quad("Body", "destination", [-1.27 * half, 2.52, z], [0., 0., 0.5 * half]));
        quads.push(quad("Body", "destination", [1.27 * half, 2.52, -z], [0., 0., -0.5 * half]));
    }
    quads.push(quad("Body", "destination", [0.1, 2.81, 10.9], [0.42, 0., 0.]));
    quads.push(quad("Body", "destination", [-0.1, 2.81, -10.9], [-0.42, 0., 0.]));
    // A hanging display is read from the saloon on whichever side it faces.
    for (z, right) in [(0.7, 0.3), (0.8, -0.3), (-0.7, 0.3), (-0.8, -0.3)] {
        quads.push(quad("Body", "passenger_display", [0., 2.6, z], [right, 0., 0.]));
    }
    let n = quads.len();
    // The box beside the front sign takes the route letter alone.
    quads.push(quad("Body", "route_sign", [-0.48, 2.81, 10.9], [0.07, 0., 0.]));
    let lib = load(&glb(&quads, false)).unwrap();
    assert_eq!(lib.vertices.len(), 4 * (n + 1));
    for (q, v) in quads.iter().zip(lib.vertices.chunks_exact(4).rev()) {
        assert!(Vec3::from(v[0].pos).distance(Vec3::from(q.at)) < 0.6, "quads out of order");
        assert_eq!([0, 1, 2, 3].map(|i| v[i].uv), [[0, 65535], [65535, 65535], [65535, 0], [0, 0]], "{} at {:?}", q.material, q.at);
        let m = lib.materials[(v[0].tag & 0xffff) as usize];
        assert_eq!((m.params[2..].to_vec(), m.emissive), (vec![if q.material == "route_sign" { ROUTE } else { 0. }, 13.], [0.; 4]));
    }
}

#[test]
fn lrv4_refuses_what_it_cannot_place() {
    let mut quads = car_quads();
    quads.iter_mut().find(|q| q.material == "decal").unwrap().uv1 = false;
    let error = load(&glb(&quads, false)).err().unwrap().to_string();
    assert!(error.contains("decal") && error.contains("TEXCOORD_1"), "{error}");
    // A surface with no finish would be flat grey, so it does not load.
    let error = load(&glb(&[quad("Body", "door_pos_velvet", [1.3, 1.5, 3.5], Z)], false)).err().unwrap().to_string();
    assert!(error.contains("velvet") && error.contains("AG_RAIL_LOOKS"), "{error}");
    // Without its own alpha the sheet would paint every sign face white.
    let opaque = png(png::ColorType::Rgb, &TEXEL[..3]);
    let error = cook(&glb(&car_quads(), false), &opaque).err().unwrap().to_string();
    assert!(error.contains("RGBA"), "{error}");
}

#[test]
fn lrv4_normals_come_back_within_a_hundredth_of_a_degree() {
    let angle = |a: Vec3, b: Vec3| a.normalize().cross(b.normalize()).length().atan2(a.normalize().dot(b.normalize())).to_degrees();
    let mut worst: f32 = 0.;
    let mut check = |n: Vec3| {
        let q = crate::vehicles::pack_normal(n);
        worst = worst.max(angle(unpack_rail_normal(q, normal_rest(q, n.normalize())), n));
    };
    for i in 0..200_000 {
        let y = 1. - (i as f32 + 0.5) / 100_000.;
        let (s, c) = (i as f32 * 2.399963).sin_cos();
        let r = (1. - y * y).sqrt();
        check(Vec3::new(r * c, y, r * s));
    }
    // The ties between the largest components, and the axes.
    for x in [-1., 0., 1.] {
        for y in [-1., 0., 1.] {
            for z in [-1., 0., 1.] {
                if Vec3::new(x, y, z) != Vec3::ZERO { check(Vec3::new(x, y, z).normalize()); }
            }
        }
    }
    assert!(worst < 0.005, "{worst}");
}

#[test]
fn lrv4_joins_a_host_with_maps_and_leaves_packed_rail_rows_alone() {
    let root = eo_data::DataPaths::discover().unwrap().repo_root;
    // A host with a mapped road vehicle material, the plain fleet with its
    // passenger map, and packed sign rows whose bits read as any number.
    let mut lib = load(&glb(&[quad("Body", "decal", [-1.3, 1.5, 5.], Z)], false)).unwrap();
    let ahead = lib.vertices.len();
    let plain = super::super::install(&mut lib, &root, None, false).unwrap();
    assert!(lib.vertices[ahead..].iter().all(|v| v.normal[3] == 0));
    for i in 0..40u32 {
        lib.materials.push(bytemuck::cast([(i.wrapping_mul(0x9e37_79b9)) | 0x8000_0000; 16]));
    }
    let before = lib.clone();
    super::super::place(&mut lib, load(&glb(&car_quads(), false)).unwrap(), |_| true).unwrap();

    let bytes = |m: &[AgentMaterial]| bytemuck::cast_slice::<_, u8>(m).to_vec();
    assert_eq!(bytes(&lib.materials[..before.materials.len()]), bytes(&before.materials));
    assert_eq!(lib.materials[plain[0].system_map as usize].base.map(f32::to_bits),
        before.materials[plain[0].system_map as usize].base.map(f32::to_bits));
    // The plain cars and the road vehicle keep their vertices.
    assert_eq!(bytemuck::cast_slice::<_, u8>(&lib.vertices[..before.vertices.len()]), bytemuck::cast_slice::<_, u8>(&before.vertices));
    assert_eq!(&lib.indices[..before.indices.len()], &before.indices[..]);
    assert_eq!(&lib.meshes[..before.meshes.len()], &before.meshes[..]);
    assert_eq!(&lib.models[..before.models.len()], &before.models[..]);
    assert_eq!(&lib.gltf_maps.images[..1], &before.gltf_maps.images[..]);

    let id = id(&lib).unwrap() as usize;
    assert_eq!(id, before.models.len());
    assert!(super::super::is_rolling_stock(&lib.models[id]));
    for slot in 0..4 {
        for v in drawn(&lib, id, slot) {
            let material = (v.tag & 0xffff) as usize;
            assert!(material >= before.materials.len());
            if lib.materials[material].emissive[3] < 0. {
                let layers: Vec<_> = descriptors(&lib, material).iter().map(|m| m.c[0]).collect();
                assert_eq!(layers, [1.]);
            }
        }
    }
}

#[test]
fn lrv4_installs_from_its_own_manifest_and_only_when_asked() {
    let root = std::env::temp_dir().join(format!("eo-lrv4-{}", std::process::id()));
    let folder = root.join("public/assets/trains");
    std::fs::create_dir_all(&folder).unwrap();
    let cache = root.join("cache");
    let open = |rebuild| {
        let mut lib = Library::default();
        install(&mut lib, &root, Some(&cache), rebuild).map(|model| (model, lib))
    };
    // Off never comes here. On without the asset names the switch and the file.
    let error = format!("{:#}", open(false).err().unwrap());
    assert!(error.contains("--muni-lrv4") && error.contains("muni_lrv4.provenance.json"), "{error}");

    let file = glb(&car_quads(), false);
    let sheet = sheet();
    std::fs::write(folder.join("muni_lrv4.glb"), &file).unwrap();
    let entry = |file: &[u8], name: &str| json!({
        "url": format!("/assets/trains/{name}"), "sha256": eo_assets::glb::sha256_hex(file), "bytes": file.len(),
    });
    let write = |models: Value| {
        std::fs::write(folder.join("muni_lrv4.provenance.json"), json!({"models": models}).to_string()).unwrap();
    };
    let both = json!({NAME: entry(&file, "muni_lrv4.glb"), SIGNS: entry(&sheet, "muni_lrv4_signs.png")});
    let refused = || format!("{:#}", open(false).err().expect("refused"));
    // No entry for the sheet, then no sheet.
    write(json!({NAME: entry(&file, "muni_lrv4.glb")}));
    assert!(refused().contains("muni_lrv4_signs"), "{}", refused());
    write(both);
    assert!(refused().contains("muni_lrv4_signs.png"), "{}", refused());
    std::fs::write(folder.join("muni_lrv4_signs.png"), &sheet).unwrap();

    let (model, cold) = open(false).unwrap();
    let (_, warm) = open(false).unwrap();
    assert_eq!((model, id(&cold)), (0, Some(0)));
    assert_eq!(cold.gltf_maps.images, warm.gltf_maps.images);
    assert_eq!(bytemuck::cast_slice::<_, u8>(&cold.materials), bytemuck::cast_slice::<_, u8>(&warm.materials));
    assert_eq!(bytemuck::cast_slice::<_, u8>(&cold.vertices), bytemuck::cast_slice::<_, u8>(&warm.vertices));
    assert_eq!((cold.models, cold.meshes), (warm.models, warm.meshes));

    // A changed file is refused even with a warm cache.
    let other = png(png::ColorType::Rgba, &[1, 2, 3, 255]);
    for wrong in [other.as_slice(), &sheet[..sheet.len() - 4]] {
        std::fs::write(folder.join("muni_lrv4_signs.png"), wrong).unwrap();
        assert!(refused().contains("muni_lrv4_signs.png"), "{}", refused());
    }
    std::fs::write(folder.join("muni_lrv4_signs.png"), &sheet).unwrap();
    std::fs::write(folder.join("muni_lrv4.glb"), &file[..file.len() - 4]).unwrap();
    assert!(refused().contains("muni_lrv4.glb"), "{}", refused());
    std::fs::remove_dir_all(root).unwrap();
}

/// Every vertex of lod0 and lod1 has a normal within 0.01 degrees of one the
/// file gives at that place. Prints the error by surface, and what the 8-bit
/// normal alone would be off by.
fn normals_match(file: &gltf::Gltf, blob: &[u8], lib: &Library, id: usize) {
    let angle = |a: Vec3, b: Vec3| a.normalize().cross(b.normalize()).length().atan2(a.normalize().dot(b.normalize())).to_degrees();
    let mut places = std::collections::HashMap::<[u32; 3], Vec<(Vec3, &str)>>::new();
    let mut nodes: Vec<_> = file.default_scene().unwrap().nodes().map(|n| (n, glam::Mat4::IDENTITY)).collect();
    while let Some((node, parent)) = nodes.pop() {
        let world = parent * glam::Mat4::from_cols_array_2d(&node.transform().matrix());
        nodes.extend(node.children().map(|child| (child, world)));
        let turn = glam::Mat3::from_mat4(world).inverse().transpose();
        for p in node.mesh().iter().flat_map(|m| m.primitives()) {
            let reader = p.reader(|_| Some(blob));
            let name = p.material().name().unwrap_or_default();
            for (at, n) in reader.read_positions().unwrap().zip(reader.read_normals().unwrap()) {
                let at = world.transform_point3(Vec3::from(at)).to_array().map(f32::to_bits);
                places.entry(at).or_default().push(((turn * Vec3::from(n)).normalize_or_zero(), leaf_name(name).0));
            }
        }
    }
    for slot in 0..2 {
        let mut errors = std::collections::BTreeMap::<&str, Vec<[f32; 2]>>::new();
        for v in drawn(lib, id, slot) {
            let rest = if v.normal[3] == NORMAL_IN_UV { v.uv.map(|c| c as u8) } else { [v.joints[0], v.joints[1]] };
            assert!(matches!(v.normal[3], NORMAL_IN_JOINTS | NORMAL_IN_UV), "level {slot}: no spare bytes at {:?}", v.pos);
            let fine = unpack_rail_normal(v.normal, rest);
            let coarse = Vec3::new(v.normal[0] as f32, v.normal[1] as f32, v.normal[2] as f32);
            let &(n, name) = places[&v.pos.map(f32::to_bits)].iter()
                .min_by(|a, b| angle(a.0, fine).total_cmp(&angle(b.0, fine))).unwrap();
            errors.entry(name).or_default().push([angle(n, coarse), angle(n, fine)]);
        }
        let (mut worst, mut coarsest) = (0f32, 0f32);
        for (name, list) in &errors {
            let of = |k: usize| {
                let mut e: Vec<f32> = list.iter().map(|e| e[k]).collect();
                e.sort_by(f32::total_cmp);
                (e[e.len() / 2], e[e.len() - 1])
            };
            worst = worst.max(of(1).1);
            coarsest = coarsest.max(of(0).1);
            if ["shell", "red", "mask", "windscreen", "cabglass", "glass"].contains(name) {
                println!("normals level {slot} {name}: 8-bit median {:.4} largest {:.4}, now median {:.4} largest {:.4} degrees ({} corners)",
                    of(0).0, of(0).1, of(1).0, of(1).1, list.len());
            }
        }
        println!("normals level {slot}: largest of every surface {coarsest:.4} in 8 bits, {worst:.4} now, in degrees");
        // The measure sees the rounding it is there to remove.
        assert!(coarsest > 0.1, "level {slot}: {coarsest}");
        assert!(worst < 0.01, "level {slot}: {worst} degrees");
    }
}

/// The car itself, once `tmp/metro-train/tools/install_glb.py` has put it there.
#[test]
fn lrv4_installed_file_meets_the_contract() {
    let root = eo_data::DataPaths::discover().unwrap().repo_root;
    if !root.join(MANIFEST).exists() {
        eprintln!("SKIP: {MANIFEST} is not installed");
        return;
    }
    let mut lib = Library::default();
    let id = install(&mut lib, &root, None, true).unwrap() as usize;
    // The first corner of each group of lettering, read here from the file's own bytes.
    let file = gltf::Gltf::open(root.join("public/assets/trains/muni_lrv4.glb")).unwrap();
    let (blob, full) = (file.blob.as_deref().unwrap(), drawn(&lib, id, 0));
    let corner = |a: gltf::Accessor| &blob[a.view().unwrap().offset() + a.offset()..];
    let sheet = &lib.gltf_maps.images;
    assert_eq!((sheet.len(), sheet[0].width, sheet[0].height), (1, 4096, 4096));
    let mut lettering = 0;
    for p in file.nodes().filter(|n| n.name().is_some_and(|n| n.starts_with("Decals"))).filter_map(|n| n.mesh()).flat_map(|m| m.primitives()) {
        let uv = p.get(&gltf::Semantic::TexCoords(1)).unwrap();
        assert_eq!((uv.data_type(), uv.normalized()), (gltf::accessor::DataType::U16, true));
        let place: [f32; 3] = bytemuck::pod_read_unaligned(&corner(p.get(&gltf::Semantic::Positions).unwrap())[..12]);
        let want: [u16; 2] = bytemuck::pod_read_unaligned(&corner(uv)[..4]);
        let (place, want) = (Vec3::from(place), Vec2::from(want.map(|c| c as f32 / 65535.)));
        assert!(full.iter().any(|v| Vec3::from(v.pos).distance(place) < 1e-4 && map_uv(v).distance(want) < 1e-5), "no lettering at {place} with {want}");
        println!("lettering at {place:.3}: {want:.4} on the sheet");
        lettering += 1;
    }
    assert!(lettering > 0, "no lettering in the file");
    normals_match(&file, blob, &lib, id);
    let mut before = usize::MAX;
    for slot in 0..4 {
        let car = drawn(&lib, id, slot);
        let count = car.len() / 3;
        assert!(count < before, "level {slot}: {count} triangles, {before} in the finer one");
        before = count;
        let mut parts = std::collections::BTreeMap::<u32, (Vec3, Vec3)>::new();
        for v in &car {
            let (p, part) = (Vec3::from(v.pos), (v.tag >> 16) & 255);
            let (low, high) = parts.entry(part).or_insert((p, p));
            (*low, *high) = (low.min(p), high.max(p));
            let z = p.z.abs();
            match part {
                17 | 18 => assert!((z - DOUBLE_DOOR).abs() < 0.9, "level {slot}: a double leaf at {p}"),
                19 | 20 => assert!((z - SINGLE_DOOR).abs() < 0.9, "level {slot}: a single leaf at {p}"),
                _ => {}
            }
        }
        println!("level {slot}: {count} triangles, parts {parts:.3?}");
        for (i, z) in [-TRUCK, 0., TRUCK].iter().flat_map(|t| [t - AXLE, t + AXLE]).enumerate() {
            let Some((low, high)) = parts.get(&(AXLE_PART + i as u32)) else {
                assert!(slot > 1, "level {slot}: no wheelset at {z}");
                continue;
            };
            let hub = (*low + *high) * 0.5;
            assert!(hub.distance(Vec3::new(hub.x, WHEEL_RADIUS, z)) < 0.03, "level {slot}: a wheelset turns about {hub}, not {z}");
        }
        // Without leaves of its own a far level keeps its doors shut at a stop.
        assert!(slot > 1 || (17..=20).all(|leaf| parts.contains_key(&leaf)), "level {slot}: a door leaf is missing");
        let (low, high) = parts.values().fold((Vec3::MAX, Vec3::MIN), |(a, b), (l, h)| (a.min(*l), b.max(*h)));
        assert!(low.y > -0.02 && high.y < 4.4 && high.x.max(-low.x) < 1.5 && high.z.max(-low.z) < 12., "{low} to {high}");
    }
}

/// (`--car-surfaces`) Each grained part of the light rail car names a part of the car and a
/// surface of the library.
#[test]
fn car_surface_names_parts_of_the_light_rail_car() {
    for (part, surface) in super::SURFACES {
        assert!(super::LOOKS.contains(&part), "{part}: no such part");
        assert!(crate::automotive::surfaces::layer_of(surface) != 0, "{part}: {surface} is not in the index");
    }
}


/// The game's fleet holds more meshes than its table of triangle counts: the car's own counts
/// still stand at its own meshes, and nothing reads past the table's end.
#[test]
fn the_car_keeps_its_counts_behind_a_fleet_with_a_short_table() {
    let root = eo_data::DataPaths::discover().unwrap().repo_root;
    let mut lib = Library::default();
    super::super::install(&mut lib, &root, None, true).unwrap();
    lib.meta.mesh_triangles.truncate(1);
    let id = install(&mut lib, &root, None, true).unwrap() as usize;
    assert_eq!(lib.meta.mesh_triangles.len(), lib.meshes.len());
    let mesh = lib.models[id].meshes[0];
    assert_eq!(lib.triangles(mesh), (lib.meshes[mesh as usize].index_count + lib.meshes[mesh as usize].glass_count) / 3);
}
