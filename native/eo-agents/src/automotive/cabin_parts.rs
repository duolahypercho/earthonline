//! The older bodies give their whole cabin one `VehicleInterior`. Each loose piece of it
//! is named by where it sits, so seats, floor, boot, headliner and console take their own
//! finish. Seat trim per body: `data/car-trim.json`. Body space: y up, z forward, metres.
use crate::vehicles::CookedBody;
use glam::Vec3;
use std::collections::HashMap;

#[derive(serde::Deserialize)]
struct Trim {
    leather: Vec<String>,
    black_headliner: Vec<String>,
    /// Per body, cabin finishes its class sells in another colour than its file names: the
    /// finish (or, for a slot with none, the slot) to the finish it takes.
    #[serde(default)]
    finishes: HashMap<String, HashMap<String, String>>,
}

fn trim() -> Trim {
    serde_json::from_str(include_str!("../../data/car-trim.json")).expect("car-trim.json")
}

const DASH: &str = "VehicleInterior";

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Part {
    Dash,
    Seat,
    Floor,
    Headliner,
    Console,
}

/// A piece's part from its box (`lo`, `hi`), the cabin's floor and roof and the front seats' z.
/// The sizes are those of the fleet's own loose pieces (a seat back 0.55 m wide, a bench 1.3 m).
pub(crate) fn part_of(lo: Vec3, hi: Vec3, floor: f32, roof: f32, seat_z: f32) -> Part {
    let (e, c) = (hi - lo, (lo + hi) * 0.5);
    let high = |k: f32| floor + k * (roof - floor);
    let (wide, off) = (e.x > 0.9, c.x.abs());
    let behind = seat_z - c.z;
    if wide && e.y < 0.2 && c.y > high(0.75) {
        Part::Headliner
    } else if (wide && e.y < 0.12 && lo.y < floor + 0.1) || (e.y < 0.04 && lo.y < floor + 0.2 && e.x > 0.25) {
        Part::Floor
    } else if wide && e.y < 0.1 && behind > 0.9 {
        Part::Floor // boot floor
    } else if wide && (0.35..1.4).contains(&behind) && e.z < 0.7 && c.y < high(0.65) {
        Part::Seat // rear bench
    } else if off < 0.06 && e.x < 0.35 && c.y < high(0.45) {
        Part::Console
    } else if behind.abs() < 0.45 && (0.08..0.6).contains(&off) && e.x < 0.7 && e.z < 0.7 {
        // cushion and back; bolsters; headrests
        let cushion = e.x > 0.25 && e.z > 0.2 && c.y < high(0.6);
        let back = e.x > 0.25 && e.y > 0.4;
        let bolster = e.x < 0.15 && e.y > 0.35;
        let headrest = e.x < 0.3 && e.y < 0.22 && c.y > high(0.7);
        if cushion || back || bolster || headrest { Part::Seat } else { Part::Dash }
    } else if behind > 1.4 && lo.y < high(0.45) {
        Part::Floor // boot sides
    } else {
        Part::Dash
    }
}

fn root(p: &mut [u32], mut a: u32) -> u32 {
    while p[a as usize] != a {
        p[a as usize] = p[p[a as usize] as usize];
        a = p[a as usize];
    }
    a
}

/// Keep only whole pieces of trim inside a selection. A strip that only
/// passes near a dial must keep its original finish, including the end
/// inside the dial's radius. Disconnected pieces can share a material.
pub(crate) fn whole_trim(body: &CookedBody, selected: impl Fn(&crate::AgentVertex) -> bool) -> Vec<usize> {
    let outside = body.vertices.len() as u32;
    let mut groups: Vec<u32> = body.vertices.iter().enumerate()
        .map(|(i, v)| if selected(v) { i as u32 } else { outside })
        .chain([outside]).collect();
    for face in body.opaque.chunks_exact(3).chain(body.glass.chunks_exact(3)) {
        let mut a = root(&mut groups, face[0]);
        for &i in &face[1..] {
            let b = root(&mut groups, i);
            // The outside sentinel is the largest index and stays a root.
            groups[a.min(b) as usize] = a.max(b);
            a = a.max(b);
        }
    }
    (0..body.vertices.len()).filter(|&i| root(&mut groups, i as u32) != outside).collect()
}

/// A body whose cabin names no floor or headliner: its one dark material, by index.
fn dash_of(body: &CookedBody) -> Option<usize> {
    let named = |p: &str| body.material_names.iter().any(|n| super::blender_slot(n).0 == p);
    if named("VehicleFloor") || named("VehicleHeadliner") {
        return None;
    }
    body.material_names.iter().position(|n| super::blender_slot(n) == (DASH, None) && super::without_words(n) == n)
}

pub(crate) fn one_material(body: &CookedBody) -> bool {
    dash_of(body).is_some()
}

/// Split body `id`'s one-material cabin in place. A body that already names a floor or a
/// headliner is left as it is. Return the source vertex of each appended
/// seam vertex in order, so both sides of the seam deform together.
pub(crate) fn split(id: &str, body: &mut CookedBody) -> Vec<u32> {
    let Some(dash) = dash_of(body) else {
        return vec![];
    };
    let (offsets, tris): (Vec<_>, Vec<_>) = body.opaque.chunks_exact(3).enumerate()
        .filter(|(_, t)| body.vertices[t[0] as usize].tag & 0xffff == dash as u32)
        .map(|(n, t)| (3 * n, [t[0], t[1], t[2]])).unzip();
    // Weld by position: a piece is what hangs together.
    let mut at = HashMap::new();
    let mut weld = |i: u32| {
        let q = body.vertices[i as usize].pos.map(|v| (v * 1e4).round() as i32);
        let next = at.len() as u32;
        *at.entry(q).or_insert(next)
    };
    let welded: Vec<[u32; 3]> = tris.iter().map(|t| t.map(&mut weld)).collect();
    let mut up: Vec<u32> = (0..at.len() as u32).collect();
    for t in &welded {
        let a = root(&mut up, t[0]);
        for &v in &t[1..] {
            let b = root(&mut up, v);
            up[b as usize] = a;
        }
    }
    let mut boxes: HashMap<u32, (Vec3, Vec3)> = HashMap::new();
    let (mut floor, mut roof) = (f32::MAX, f32::MIN);
    for (t, w) in tris.iter().zip(&welded) {
        let r = root(&mut up, w[0]);
        for &i in t {
            let p = Vec3::from(body.vertices[i as usize].pos);
            let b = boxes.entry(r).or_insert((p, p));
            *b = (b.0.min(p), b.1.max(p));
            (floor, roof) = (floor.min(p.y), roof.max(p.y));
        }
    }
    let seat_z = body.driver_seat.map_or(-0.2, |s| s[2]);
    let trim = trim();
    let leather = trim.leather.iter().any(|b| b == id);
    // A shell that is floor, walls and roof in one piece: its flat triangles at the floor and
    // under the roof are carpet and lining. A pickup's bed, behind the cab, is not.
    let back = eo_data::vehicle_profile::get(id).and_then(|p| p.looks.bed_behind_cab_m).map_or(f32::MIN, |behind| seat_z - behind);
    let shell = |t: &[u32; 3], body: &CookedBody| {
        let [a, b, c] = t.map(|i| Vec3::from(body.vertices[i as usize].pos));
        let (n, m) = ((b - a).cross(c - a), (a + b + c) / 3.0);
        if n.y.abs() < 0.7 * n.length() || m.z < back || m.z > seat_z + 0.9 {
            Part::Dash
        } else if m.y > floor + 0.75 * (roof - floor) {
            Part::Headliner
        } else if m.y < floor + 0.12 {
            Part::Floor
        } else {
            Part::Dash
        }
    };
    let parts: Vec<Part> = tris.iter().zip(&welded).map(|(t, w)| {
        let (lo, hi) = boxes[&root(&mut up, w[0])];
        match part_of(lo, hi, floor, roof, seat_z) {
            Part::Dash => shell(t, body),
            part => part,
        }
    }).collect();
    // Leave the dashboard's vertices in place. Where two finishes meet,
    // each side uses its own copy of the corner. Keep the original draw
    // order and index ranges for the wear masks and the glass pass.
    let held: std::collections::HashSet<u32> = tris.iter().zip(&parts).filter(|p| *p.1 == Part::Dash).flat_map(|p| *p.0).collect();
    let mut made: Vec<(Part, u32)> = vec![];
    let mut copies = HashMap::new();
    let mut sources = Vec::new();
    for ((t, offset), part) in tris.iter().zip(offsets).zip(parts) {
        let name = match part {
            Part::Dash => continue,
            Part::Seat if leather => "VehicleLeather",
            Part::Seat => "VehicleSeatFabric",
            Part::Floor => "VehicleFloor",
            Part::Headliner if trim.black_headliner.iter().any(|b| b == id) => "VehicleSuede@suede-black",
            Part::Headliner => "VehicleHeadliner",
            Part::Console => "VehicleInteriorTrim",
        };
        let index = made.iter().find(|m| m.0 == part).map(|m| m.1).unwrap_or_else(|| {
            let index = body.materials.len() as u32;
            body.materials.push(body.materials[dash]);
            body.material_names.push(name.into());
            if body.extensions.len() == index as usize {
                body.extensions.push(Default::default());
                body.extension_maps.push(vec![]);
            }
            made.push((part, index));
            index
        });
        for (&i, corner) in t.iter().zip(&mut body.opaque[offset..offset + 3]) {
            let mut vertex = body.vertices[i as usize];
            let current = vertex.tag & 0xffff;
            if current == index {
                continue;
            }
            vertex.tag = (vertex.tag & !0xffff) | index;
            if current == dash as u32 && !held.contains(&i) {
                body.vertices[i as usize] = vertex;
            } else {
                *corner = *copies.entry((i, index)).or_insert_with(|| {
                    let next = body.vertices.len() as u32;
                    body.vertices.push(vertex);
                    sources.push(i);
                    next
                });
            }
        }
    }
    // The leather trims' seat stripes are perforated hide, not the cloth slot's weave.
    if leather {
        for n in body.material_names.iter_mut().filter(|n| *n == "VehicleSeatInsert") {
            *n = "VehicleSeatInsert@perforated-hide".into();
        }
    }
    sources
}

/// Whether body `id` has finishes of its own in `car-trim.json`.
pub(crate) fn swaps_trim(id: &str) -> bool {
    trim().finishes.contains_key(id)
}

/// (`car-trim.json` `finishes`) Body `id`'s cabin takes the finishes its class sells: a work
/// van's grey plastics and cloth, say, where its file names a car's black ones.
pub(crate) fn swap_trim(id: &str, body: &mut CookedBody) {
    let Some(map) = trim().finishes.remove(id) else {
        return;
    };
    for name in &mut body.material_names {
        let (slot, finish) = super::blender_slot(name);
        if let Some(to) = map.get(finish.unwrap_or(slot)) {
            *name = format!("{slot}@{to}");
        }
    }
}

/// The slots of a cabin that are plain pigment: trim, hide, cloth, carpet, wood.
const PIGMENTS: [&str; 10] = [
    "VehicleInterior", "VehicleInteriorTrim", "VehicleLeather", "VehicleHeadliner", "VehicleFloor",
    "VehicleWood", "VehicleSuede", "VehicleBelt", "VehicleSeatFabric", "VehicleSeatInsert",
];

/// The slots whose parts `body`'s file tells apart by colour alone, with no finish named: its
/// exporter numbers them (`VehicleLeather:3`), and one standard colour would make cream seats,
/// pale pillars and a red stripe all the same black. Each with the colour most of it has.
pub(crate) fn own_colours(body: &CookedBody) -> Vec<(&'static str, [f32; 4])> {
    let mut used = vec![0usize; body.materials.len()];
    for t in body.opaque.chunks_exact(3) {
        used[(body.vertices[t[0] as usize].tag & 0xffff) as usize] += 1;
    }
    PIGMENTS.iter().filter_map(|&slot| {
        let of: Vec<usize> = (0..used.len()).filter(|&i| used[i] > 0 && body.material_names.get(i).is_some_and(|n| super::blender_slot(n) == (slot, None))).collect();
        let most = body.materials[*of.iter().max_by_key(|&&i| used[i])?].base;
        let differs = |i: &usize| (0..3).any(|k| (body.materials[*i].base[k] - most[k]).abs() > 0.02);
        of.iter().any(differs).then_some((slot, most))
    }).collect()
}

/// Those slots' parts take their finish in the file's own colour. A `far` level has one material a
/// slot, whose colour is any one of them: it takes the one most of the slot has near.
pub(crate) fn keep_colours(own: &[(&'static str, [f32; 4])], far: bool, body: &mut CookedBody) {
    for (name, m) in body.material_names.iter_mut().zip(&mut body.materials) {
        let Some((slot, most)) = own.iter().find(|o| super::blender_slot(name) == (o.0, None)) else {
            continue;
        };
        *name = format!("{slot}@{}", super::OWN_COLOUR);
        if far {
            m.base = *most;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A van's row names finishes that exist, by preset or by bare slot, and others are untouched.
    #[test]
    fn car_trim_swaps_a_bodys_cabin_finishes() {
        let t = trim();
        for (id, map) in &t.finishes {
            assert!(swaps_trim(id));
            for to in map.values() {
                assert!(crate::automotive::find(to).is_some(), "{id}: no finish {to}");
            }
        }
        let mut body = CookedBody { material_names: ["VehicleInterior@console", "VehicleSeatFabric", "VehicleLeather@leather"].map(String::from).to_vec(), ..Default::default() };
        swap_trim("deliveryVan", &mut body);
        assert_eq!(body.material_names, ["VehicleInterior@grey-plastic", "VehicleSeatFabric@seat-grey", "VehicleLeather@leather"]);
        swap_trim("sedan", &mut body);
        assert_eq!(body.material_names[0], "VehicleInterior@grey-plastic");
    }

    /// A sedan with cream seats and pale pillars keeps them, near and far; a body whose slots have
    /// one colour each keeps the standard finishes.
    #[test]
    fn car_cabin_colours_of_one_slot_are_the_files() {
        use crate::automotive::{Bindings, commercial_paint};
        let js = crate::catalog::AgentsJs::load().unwrap();
        let cook = |path: &str| {
            let glb = std::fs::read(format!("{}/../../public/assets/vehicles/{path}", env!("CARGO_MANIFEST_DIR"))).unwrap();
            crate::vehicles::cook_body_with(&glb, &crate::vehicles::LampColours::from_js(&js), false).unwrap()
        };
        let lods = [0, 1, 2].map(|l| Some(cook(&format!("fleet-v5/sedan-lod{l}.glb"))));
        let (out, _) = commercial_paint("sedan", &lods);
        let set = Bindings::default();
        let bound = |b: &CookedBody, i: usize| {
            let mut m = b.materials[i];
            set.bind(&b.material_names[i], &mut m);
            m.base
        };
        let near = lods[0].as_ref().unwrap();
        for name in ["VehicleInteriorTrim:7", "VehicleLeather:3"] {
            let i = near.material_names.iter().position(|n| n == name).unwrap();
            assert!(near.materials[i].base[0] > 0.3, "{name} is pale in the file");
            assert_eq!(bound(out[0].as_ref().unwrap(), i), near.materials[i].base, "{name}");
        }
        for level in &out[1..] {
            let b = level.as_ref().unwrap();
            for i in (0..b.material_names.len()).filter(|&i| b.material_names[i].starts_with("VehicleLeather")) {
                assert!((bound(b, i)[0] - 0.402).abs() < 0.01, "far seats {:?}", bound(b, i));
            }
        }
        assert_eq!(own_colours(&cook("studio-cars/sedanLuxe-lod0.glb")), vec![]);
    }

    #[test]
    fn car_cabin_shared_edges_keep_each_faces_finish_and_corner_data() {
        // One wall joins a carpet and a lining. Both sheets share vertices
        // with the wall and with the other triangle of their own finish.
        let vertices = [
            [-0.6, 0., 0.], [0.6, 0., 0.], [-0.6, 1., 0.], [0.6, 1., 0.],
            [-0.6, 0., -1.], [0.6, 0., -1.], [-0.6, 1., -1.], [0.6, 1., -1.],
        ].into_iter().enumerate().map(|(i, pos)| crate::AgentVertex {
            pos, uv: [i as u16, 65535], tag: 9 << 16, normal: [0, 127, 0, i as i8], ..Default::default()
        }).collect::<Vec<_>>();
        let corners = vec![0, 1, 2, 1, 3, 2, 0, 4, 1, 1, 4, 5, 2, 3, 6, 3, 7, 6];
        let mut body = CookedBody {
            vertices: vertices.clone(), opaque: corners.clone(),
            materials: vec![Default::default()], material_names: vec![DASH.into()],
            ..Default::default()
        };
        let seams = split("sedan", &mut body);
        assert_eq!(body.opaque.len(), corners.len());
        for (face, tri) in body.opaque.chunks_exact(3).enumerate() {
            for (j, &i) in tri.iter().enumerate() {
                let v = body.vertices[i as usize];
                let name = &body.material_names[(v.tag & 0xffff) as usize];
                assert_eq!(name, [DASH, "VehicleFloor", "VehicleHeadliner"][face / 2]);
                let old = &vertices[corners[face * 3 + j] as usize];
                let plain = crate::AgentVertex { tag: v.tag & !0xffff, ..v };
                assert_eq!(bytemuck::bytes_of(&plain), bytemuck::bytes_of(old));
            }
        }
        assert_eq!(body.vertices.len(), vertices.len() + 4);
        assert_eq!(seams.len(), 4);
        for (i, &src) in seams.iter().enumerate() {
            assert_eq!(body.vertices[vertices.len() + i].pos, vertices[src as usize].pos);
        }
        let before = body.opaque.clone();
        assert!(split("sedan", &mut body).is_empty());
        assert_eq!(body.opaque, before);
    }

    #[test]
    fn car_cabin_each_studio_hatch_triangle_keeps_one_finish() {
        let js = crate::catalog::AgentsJs::load().unwrap();
        let lamps = crate::vehicles::LampColours::from_js(&js);
        let bytes = std::fs::read(concat!(env!("CARGO_MANIFEST_DIR"),
            "/../../public/assets/vehicles/studio-cars/compactHatch-lod0.glb")).unwrap();
        let mut body = crate::vehicles::cook_body_opts(&bytes, &lamps, true, true).unwrap();
        let original = body.clone();
        let seams = split("compactHatch", &mut body);
        assert!(!seams.is_empty());
        assert_eq!(body.vertices.len(), original.vertices.len() + seams.len());
        assert_eq!(body.opaque.len(), original.opaque.len());
        assert_eq!(body.glass, original.glass);
        for (tri, old) in body.opaque.chunks_exact(3).zip(original.opaque.chunks_exact(3)) {
            let material = body.vertices[tri[0] as usize].tag & 0xffff;
            for (&i, &j) in tri.iter().zip(old) {
                let v = body.vertices[i as usize];
                let src = original.vertices[j as usize];
                assert_eq!(v.tag & 0xffff, material, "corners {old:?}");
                let restored = crate::AgentVertex { tag: (v.tag & !0xffff) | (src.tag & 0xffff), ..v };
                assert_eq!(bytemuck::bytes_of(&restored), bytemuck::bytes_of(&src));
            }
        }
    }

    #[test]
    fn car_cabin_pieces_are_named_by_place() {
        let p = |lo: [f32; 3], hi: [f32; 3]| part_of(lo.into(), hi.into(), 0.25, 1.41, -0.2);
        // compactHatch's own pieces
        assert_eq!(p([-0.64, 1.33, -1.5], [0.64, 1.41, 0.25]), Part::Headliner);
        assert_eq!(p([-0.72, 0.25, -1.33], [0.72, 0.31, 0.83]), Part::Floor);
        assert_eq!(p([0.09, 0.45, -0.44], [0.64, 1.17, -0.04]), Part::Seat);
        assert_eq!(p([0.10, 0.35, -0.09], [0.63, 0.49, 0.29]), Part::Seat);
        assert_eq!(p([0.25, 1.19, -0.43], [0.49, 1.34, -0.32]), Part::Seat);
        assert_eq!(p([-0.69, 0.47, -1.31], [0.69, 1.03, -0.94]), Part::Seat);
        assert_eq!(p([-0.56, 0.54, -1.97], [0.56, 0.56, -1.15]), Part::Floor);
        assert_eq!(p([-0.08, 0.29, -0.25], [0.08, 0.58, 0.61]), Part::Console);
        assert_eq!(p([-0.69, 0.59, 0.51], [0.69, 0.92, 0.79]), Part::Dash);
        assert_eq!(p([0.70, 0.27, -0.34], [0.75, 0.93, 0.71]), Part::Dash);
    }
}
