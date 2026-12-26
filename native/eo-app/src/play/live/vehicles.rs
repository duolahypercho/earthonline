//! How cars drive, in the live editor: `vehicle.<name>` holds the driving settings an edit
//! changed (eo-player `vehicle::settings`), null for none. An edit reaches every such car on
//! the road, the player's and the traffic's, at the next physics step.
use super::materials::{parse, save_records, values};
use super::*;
use eo_assets::material_record::Record;
use eo_player::vehicle::settings;

pub(super) const KEY: &str = "vehicle.";
/// The field that writes the edits to a checkout's table. It changes no scene value.
pub(super) const SAVE: &str = "vehicle.save";

fn id(key: &str) -> String {
    format!("vehicle/{}", &key[KEY.len()..])
}

fn key(id: &str) -> String {
    id.replacen('/', ".", 1)
}

pub(super) fn check(key: &str, value: &Value) -> Result<()> {
    settings::records().check(&id(key), &parse(value).with_context(|| key.to_owned())?)
}

pub(super) fn send(key: &str, value: &Value) {
    match parse(value).and_then(|f| settings::replace(&id(key), &f)) {
        Ok(_) => eprintln!("live vehicles: {key} = {value}, settings revision {}", settings::revision()),
        Err(e) => eprintln!("live vehicles: {key}: {e:#}"),
    }
}

fn describe(r: &Record, edits: &eo_assets::material_live::Fields, key: fn(&str) -> String) -> Value {
    let mut fields = values(r, edits, |_| "live");
    for (name, p) in &r.params {
        if let Some(n) = p.count {
            fields[name]["count"] = json!(n);
        }
        if let Some(note) = &p.note {
            fields[name]["is"] = json!(note);
        }
    }
    let mut out = json!({"field": key(&r.id), "values": fields});
    if let Some(used) = &r.uses {
        out["uses"] = json!(key(used));
        if r.id.starts_with("vehicle/") && r.id != settings::ALL {
            out["engine"] = json!(format!("its own while vehicle.all own_drive is 1; else {}'s, but for edits", key(used)));
        }
    }
    if let Some(note) = &r.note {
        out["is"] = json!(note);
    }
    out
}

/// The cars under `prefix`.
pub(super) fn page(prefix: &str, offset: usize) -> Result<Value> {
    page_of(&settings::records(), key, "vehicles", prefix, offset)
}

/// The records of `s` whose field (`key` of the id) starts with `prefix`, as `list`, a few at a
/// time: a car has some fifty values.
pub(super) fn page_of(s: &eo_assets::material_live::LiveRecords, key: fn(&str) -> String, list: &str, prefix: &str, offset: usize) -> Result<Value> {
    const PAGE: usize = 4;
    let all: Vec<&Record> = s.sets().flat_map(|(_, set)| &set.records).filter(|r| key(&r.id).starts_with(prefix)).collect();
    let start = offset.min(all.len());
    let end = (start + PAGE).min(all.len());
    let page: Vec<Value> = all[start..end].iter().map(|r| describe(r, &s.edits(&r.id), key)).collect();
    Ok(json!({list: page, "total": all.len(), "next": (end < all.len()).then_some(end)}))
}

/// What `earth_features` says.
pub(super) fn features() -> Value {
    let s = settings::records();
    let records = || s.sets().flat_map(|(_, set)| &set.records);
    let edited: serde_json::Map<String, Value> = records().filter(|r| !s.edits(&r.id).is_empty()).map(|r| (key(&r.id), json!(s.edits(&r.id)))).collect();
    json!({
        "vehicle.<name>": "object of driving settings to change, e.g. vehicle.sedan {\"power_hp\":300,\"tyre_grip\":1.1,\"gears\":[3.6,2.2,1.5,1.1,0.8]}. A null setting, or null for the car, goes back to the table's value (in vehicle.all, to the launch line's switches). Every such car on the road changes at the next physics step, moving or not.",
        "names": records().map(|r| key(&r.id)).collect::<Vec<_>>(),
        "list": "earth_assets with prefix vehicle.sedan gives that car's settings: value, bounds, unit and what each is",
        "shared": "a car that uses another follows its edits, except in the values that are its own",
        "cars": "earth_status player.cars lists the cars near the player, each with its id and what crashes did to it",
        super::cars::REPAIR: "\"player\", \"all\" or a car's id: takes its dents, scuffs, broken glass and lamps, lost power and pull away; a wreck drives on. The only change in an earth_apply, and undo does not bring the damage back",
        super::cars::REMOVE: "\"placed\": takes every car that earth_activate placed out of the game, with its dents and paint. Not while the player sits in the last one, or after they took another car. The only change in an earth_apply, and undo does not bring them back",
        "driving": "while driving, earth_status player.driving has the car's name, speed, engine speed, gear, and each wheel's load and slip",
        "save": {SAVE: {"worktree": "absolute path of a registered checkout"}, "how": "the only change in an earth_apply; writes each edited value into native/eo-player/data/vehicles.json of that checkout"},
        "revision": settings::revision(), "edited": edited, "unsaved": s.unsaved(),
    })
}

pub(super) fn save(host: &std::path::Path, managed: &std::path::Path, request: &Patch, preview: bool) -> Result<Value> {
    save_records(&mut settings::records(), SAVE, host, managed, request, preview)
}

/// What the car the player drives is doing.
pub(super) fn driving(player: &eo_player::Player, cw: &eo_player::world::CollisionWorld) -> Value {
    let eo_player::Mode::Driving(i) = player.mode else { return Value::Null };
    let Some(car) = player.vehicles.get(i) else { return Value::Null };
    let t = car.telemetry(cw);
    json!({
        "car": car.spec.car().map(|c| key(c.record())), "speed_kmh": round(t.speed_mps * 3.6, 10.0), "engine_rpm": t.engine_rpm.round(),
        "gear": if t.reverse { "R".to_owned() } else { (t.gear + 1).to_string() }, "shifting": t.shifting,
        "mass_kg": car.spec.mass_kg.round(), "throttle": round(car.controls.throttle, 100.0), "brake": round(car.controls.brake, 100.0),
        "crash": car.crash().map(|c| json!({"power_left": round(c.power, 100.0), "pulls_left_deg": round(c.pull_rad.to_degrees(), 10.0)})),
        "wheels": t.wheels.iter().zip(["front left", "front right", "rear left", "rear right"]).map(|(w, at)| json!({
            "at": at, "on_ground": w.on_ground, "load_n": w.load_n.round(), "steer_deg": round(w.steer_rad.to_degrees(), 10.0),
            "slip_angle_deg": round(w.slip_angle_rad.to_degrees(), 10.0), "slip_mps": round(w.slip_mps, 100.0), "spring_m": round(w.spring_m, 1000.0),
        })).collect::<Vec<_>>(),
    })
}

fn round(v: f64, steps: f64) -> f64 {
    (v * steps).round() / steps
}
