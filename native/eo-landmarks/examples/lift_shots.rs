//! Capture poses inside a station's parked lift car (`eo-app --shots`, with
//! `--subway`): the car a shaft parks behind its landing doors between rides
//! (the first lift with landing doors, at its bottom stop), seen from a
//! standing eye: the back corner, the doors and the car operating panel, the
//! floor and its sill, and the ceiling. Writes JSON to stdout.
//!
//!   cargo run --release -p eo-landmarks --example lift_shots > lift.shots.json

use serde_json::json;

fn main() -> anyhow::Result<()> {
    let paths = eo_data::DataPaths::discover()?;
    let elevation = eo_data::ElevationGrid::load(&paths)?;
    let dims = eo_landmarks::subway::dimensions()?;
    let mut shots = vec![];
    for s in eo_landmarks::subway::stations()? {
        let b = eo_landmarks::subway_deck::build(s, dims, &|x, z| elevation.sample(x, z).unwrap_or(0.0))?;
        let short = s.name.to_lowercase().replace(' ', "_");
        let Some(lift) = b.deck.lifts.iter().find(|l| l.landing_doors) else { continue };
        let (c, f, r) = lift.bottom.car();
        // a point in the car's frame: `x` to its right, `z` out of its doors, `y` over its floor
        let at = |x: f64, z: f64, y: f64| [c[0] + r[0] * x + f[0] * z, c[1] + y, c[2] + r[1] * x + f[1] * z];
        let shot = |name: &str, eye: [f64; 3], look: [f64; 3], fov: f64, what: &str| {
            json!({ "name": format!("{short}_{name}"), "eye": eye, "look_at": look, "fov": fov, "time_of_day": 13, "weather": "clear", "what": format!("{} lift {}: {what}", s.name, lift.id) })
        };
        shots.push(shot("lift_back", at(-0.15, 0.62, 1.6), at(0.35, -0.8, 1.05), 70.0, "from the doors, the back corner and the handrail"));
        shots.push(shot("lift_doors", at(-0.62, -0.55, 1.6), at(0.25, 0.8, 1.15), 70.0, "from the back corner, the doors and the car operating panel"));
        shots.push(shot("lift_floor", at(0.0, -0.72, 1.65), at(0.0, 0.85, 0.0), 55.0, "the floor and the sill at the doors"));
        shots.push(shot("lift_ceiling", at(0.2, 0.3, 1.55), at(-0.45, -0.6, 2.35), 70.0, "the ceiling and its lights"));
        shots.push(shot("lift_panel", at(-0.3, -0.25, 1.6), at(0.77, 0.73, 1.3), 40.0, "close on the car operating panel"));
    }
    println!("{}", serde_json::to_string_pretty(&shots)?);
    Ok(())
}
