//! Blender menu data. The same validation controls both the editor and the vehicle cook.
use eo_agents::automotive::{Bindings, SLOTS, catalog};
use serde_json::{Map, Value, json};

fn main() -> anyhow::Result<()> {
    let mut args = std::env::args_os().skip(1);
    if let Some(flag) = args.next() {
        let (Some(id), Some(path), None) = (args.next(), args.next(), args.next()) else {
            anyhow::bail!("expected --check VEHICLE_ID FILE.glb");
        };
        anyhow::ensure!(flag == "--check", "expected --check VEHICLE_ID FILE.glb");
        let roles = eo_agents::library::local_coupe::workshop::validate_export(
            std::fs::read(path)?,
            &id.to_string_lossy(),
        )?;
        println!("{}", json!({"materials": roles}));
        return Ok(());
    }
    let mut slots = Map::new();
    for (slot, factory) in SLOTS {
        let options = catalog()
            .filter(|p| {
                Bindings::default()
                    .assign(&format!("{slot}={}", p.name))
                    .is_ok()
            })
            .map(|p| (p.name, p.color))
            .collect::<Vec<_>>();
        slots.insert(slot.into(), json!({"factory": factory, "options": options}));
    }
    println!("{}", Value::Object(slots));
    Ok(())
}
