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
/// headliner is left as it is.
pub(crate) fn split(id: &str, body: &mut CookedBody) {
    let Some(dash) = dash_of(body) else {
        return;
    };
    let tris: Vec<[u32; 3]> = body.opaque.chunks_exact(3).filter(|t| body.vertices[t[0] as usize].tag & 0xffff == dash as u32).map(|t| [t[0], t[1], t[2]]).collect();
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
    let back = if id == "pickup" { seat_z - 1.3 } else { f32::MIN };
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
    // A vertex has one material: a triangle that shares one with the dash stays dash.
    let held: std::collections::HashSet<u32> = tris.iter().zip(&parts).filter(|p| *p.1 == Part::Dash).flat_map(|p| *p.0).collect();
    let mut made: Vec<(Part, u32)> = vec![];
    for (t, &part) in tris.iter().zip(&parts) {
        if t.iter().any(|i| held.contains(i)) {
            continue;
        }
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
        for &i in t {
            let tag = &mut body.vertices[i as usize].tag;
            *tag = (*tag & !0xffff) | index;
        }
    }
    // The leather trims' seat stripes are perforated hide, not the cloth slot's weave.
    if leather {
        for n in body.material_names.iter_mut().filter(|n| *n == "VehicleSeatInsert") {
            *n = "VehicleSeatInsert@perforated-hide".into();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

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
