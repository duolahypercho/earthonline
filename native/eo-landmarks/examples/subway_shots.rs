//! The underground stations' capture poses (`eo-app --shots`): the street
//! over an entrance, the top of its stair, the concourse and each platform,
//! from the station as `AccessSet::build` builds it on the city's ground
//! (`--subway`). Writes JSON to stdout.
//!
//!   cargo run --release -p eo-landmarks --example subway_shots > subway.shots.json

use serde_json::json;

fn main() -> anyhow::Result<()> {
    let paths = eo_data::DataPaths::discover()?;
    let elevation = eo_data::ElevationGrid::load(&paths)?;
    let k = eo_data::groundscale::scale();
    let dims = eo_landmarks::subway::dimensions()?;
    let mut shots = vec![];
    for s in eo_landmarks::subway::stations()? {
        let b = eo_landmarks::subway_deck::build(s, dims, &|x, z| elevation.sample(x, z).unwrap_or(0.0))?;
        let short = s.name.to_lowercase().replace(' ', "_");
        let (eye, at) = b.deck.deck_camera;
        let along = {
            let (dx, dz) = (at[0] - eye[0], at[2] - eye[2]);
            let l = dx.hypot(dz);
            [dx / l, dz / l]
        };
        let shot = |name: String, eye: [f64; 3], at: [f64; 3], what: String| json!({ "name": name, "eye": eye, "look_at": at, "fov": 60, "time_of_day": 13, "weather": "clear", "what": what });
        // the street over the middle entrance's stair, and the top of that stair looking down it
        if let Some(r) = b.ramps.iter().filter(|r| r.upper == 0).min_by(|a, c| {
            let d = |r: &eo_landmarks::subway_deck::Ramp| (r.line[0][0] - eye[0]).hypot(r.line[0][2] - eye[2]);
            d(a).total_cmp(&d(c))
        }) {
            let (top, bot) = (r.line[0], r.line[r.line.len() - 1]);
            let (dx, dz) = (bot[0] - top[0], bot[2] - top[2]);
            let l = dx.hypot(dz);
            let (ux, uz) = (dx / l, dz / l);
            shots.push(shot(format!("{short}_street"), [top[0] - ux * 7.0 + uz * 2.5, top[1] + 1.7, top[2] - uz * 7.0 - ux * 2.5], [top[0] + ux * 2.0, top[1] - 1.5, top[2] + uz * 2.0], format!("{}: the street over an entrance", s.name)));
            shots.push(shot(format!("{short}_stair_top"), [top[0] - ux * 0.5, top[1] + 1.7, top[2] - uz * 0.5], [bot[0], bot[1] + 1.2, bot[2]], format!("{}: down the stair from the street", s.name)));
        }
        // the concourse at the box's middle, along the box
        let c = s.outline_points().iter().fold([0.0, 0.0], |a, p| [a[0] + p[0], a[1] + p[1]]);
        let n = s.outline_points().len() as f64;
        let mid = [c[0] / n * k, c[1] / n * k];
        let y1 = b.level_y[&-1];
        shots.push(shot(format!("{short}_concourse"), [mid[0] - along[0] * 15.0, y1 + 1.7, mid[1] - along[1] * 15.0], [mid[0] + along[0] * 20.0, y1 + 1.5, mid[1] + along[1] * 20.0], format!("{}: the concourse", s.name)));
        // each platform from its middle, along it
        for (level, label) in [(-2, "muni_platform"), (-3, "bart_platform")] {
            let p = s.platforms_on(level).next().unwrap().points();
            let pc = p.iter().fold([0.0, 0.0], |a, q| [a[0] + q[0], a[1] + q[1]]);
            let pm = [pc[0] / p.len() as f64 * k, pc[1] / p.len() as f64 * k];
            let y = b.level_y[&level];
            shots.push(shot(format!("{short}_{label}"), [pm[0] - along[0] * 25.0, y + 1.7, pm[1] - along[1] * 25.0], [pm[0] + along[0] * 15.0, y + 1.4, pm[1] + along[1] * 15.0], format!("{}: the {} platform", s.name, label.replace('_', " "))));
        }
    }
    println!("{}", serde_json::to_string_pretty(&shots)?);
    Ok(())
}
