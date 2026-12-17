//! The dents of CM11's evidence sheet (Docs/CAR-MATERIALS-PLAN.md section 11): for each body,
//! a front-corner hit into a fixed object at 4, 15 and 50 km/h, through `crash_marks` exactly
//! as the contact step will call it, and the cage's offsets for each.
//!
//!   cargo run --release -p eo-player --example crash_marks_sheet -- OUT.json sedan=PATH/sedan-lod0.cage.bin ...
//!
//! Each `body=cage` (or `set/body=cage`) names a fleet body (`TrafficModel::from_body`) and its LOD0 cage file
//! (`scripts/assets/enhance-vehicles/bake_cages.py`). The hit: the whole of the car's kinetic
//! energy at the speed (a fixed object takes none), over 0.5 m, its centre a quarter metre in
//! from the cage's left side at the front, 0.5 m above the road, pushing straight back.
//! Writes, per body and speed, the dent and the offset of every cage point.
use eo_player::crash_marks::{Contact, Crush, CrashMarks, SETTLE_S, cage_offsets, crush_class};
use eo_player::traffic_contact::TrafficModel;
use glam::DVec3;

const SPEEDS_KMH: [f64; 3] = [4.0, 15.0, 50.0];
const WIDTH_M: f64 = 0.5;
/// The hit's height above the road: the bumper beam (49 CFR 581.5 tests bumpers 16 to 20 in up).
const HEIGHT_M: f64 = 0.46;

fn cage_points(bytes: &[u8]) -> Vec<[f32; 3]> {
    assert_eq!(&bytes[..8], b"EOCAGE01", "not a cage file");
    let u = |o: usize| u32::from_le_bytes(bytes[o..o + 4].try_into().unwrap()) as usize;
    let (points, primitives) = (u(12), u(24));
    let start = 8 + 4 * 6 + 64 + primitives * 12;
    (0..points)
        .map(|i| {
            let f = |k: usize| f32::from_le_bytes(bytes[start + 12 * i + 4 * k..start + 12 * i + 4 * k + 4].try_into().unwrap());
            [f(0), f(1), f(2)]
        })
        .collect()
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let (out, bodies) = args.split_first().expect("OUT.json body=cage ...");
    let mut rows = vec![];
    for arg in bodies {
        let (body, path) = arg.split_once('=').expect("body=cage");
        let cage = cage_points(&std::fs::read(path).unwrap_or_else(|e| panic!("{path}: {e}")));
        // `set/body` names a body of another set (the studio cars): the model is the body's.
        let model = TrafficModel::from_body(body.rsplit('/').next().unwrap_or(body));
        let crush = Crush::for_model(model);
        let mass = model.reference().mass_kg;
        let left = cage.iter().map(|p| p[0] as f64).fold(f64::MIN, f64::max);
        let front = cage.iter().map(|p| p[2] as f64).fold(f64::MIN, f64::max);
        let point = DVec3::new(left - 0.5 * WIDTH_M, HEIGHT_M, front);
        for kmh in SPEEDS_KMH {
            let v = kmh / 3.6;
            let mut marks = CrashMarks::new(crush);
            marks.contact(&Contact { time_s: 0.0, point, inward: DVec3::NEG_Z, energy_j: 0.5 * mass * v * v, width_m: WIDTH_M });
            marks.settle(SETTLE_S);
            let dent = marks.dents().first().copied();
            let offsets = cage_offsets(&cage, marks.dents());
            let moved = offsets.iter().filter(|o| o.iter().any(|x| *x != 0.0)).count();
            println!(
                "{body:18} {kmh:>4} km/h: {} ({} cage points moved)",
                dent.map_or("no dent".to_string(), |d| format!("dent {:.3} m deep, footprint {:.2} m", d.depth_m, d.radius_m)),
                moved
            );
            rows.push(serde_json::json!({
                "body": body, "class": crush_class(model), "mass_kg": mass, "kmh": kmh, "energy_j": 0.5 * mass * v * v,
                "width_m": WIDTH_M, "point": point.to_array(), "inward": [0.0, 0.0, -1.0],
                "no_crush_energy_j": crush.no_crush_energy_j(WIDTH_M), "max_crush_m": crush.max_crush_m,
                "depth_m": dent.map(|d| d.depth_m), "radius_m": dent.map(|d| d.radius_m),
                "moved_points": moved, "offsets": offsets,
            }));
        }
    }
    std::fs::write(out, serde_json::to_string_pretty(&rows).unwrap()).unwrap();
}
