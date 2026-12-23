//! Blender menu data. The same validation controls both the editor and the vehicle cook.
//! `--check` also reports the shape of the outer panels (`automotive::panel_quality`).
use eo_agents::automotive::{Bindings, SLOTS, catalog, panel_quality};
use serde_json::{Map, Value, json};

const USAGE: &str = "expected --check VEHICLE_ID FILE.glb [--panel-quality report|strict|off], \
    or --panels FILE.glb [--panel-quality report|strict]";

fn main() -> anyhow::Result<()> {
    let args = std::env::args_os().skip(1).collect::<Vec<_>>();
    if !args.is_empty() {
        return check(&args);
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

fn check(args: &[std::ffi::OsString]) -> anyhow::Result<()> {
    let text = args.iter().map(|a| a.to_string_lossy()).collect::<Vec<_>>();
    let text = text.iter().map(|a| a.as_ref()).collect::<Vec<_>>();
    let (id, path, rest) = match text[..] {
        ["--check", id, _, ref rest @ ..] => (Some(id), &args[2], rest),
        ["--panels", _, ref rest @ ..] => (None, &args[1], rest),
        _ => anyhow::bail!(USAGE),
    };
    let mode = match rest {
        [] => "report",
        ["--panel-quality", mode @ ("report" | "strict" | "off")] => mode,
        _ => anyhow::bail!(USAGE),
    };
    let bytes = std::fs::read(path)?;
    // Registration takes the bytes, so the shape is read first and reported after it passes.
    let shape = (mode != "off").then(|| panel_quality::read_glb(&bytes));
    let mut out = Map::new();
    if let Some(id) = id {
        let roles = eo_agents::library::local_coupe::workshop::validate_export(bytes, id)?;
        out.insert("materials".into(), json!(roles));
    }
    let mut failed = false;
    if let Some(shape) = shape {
        match shape.map(|s| panel_quality::measure(&s)) {
            Ok(report) => {
                eprint!("{}", report.text(12));
                // A mesh too coarse to show a bump has proved nothing, so strict refuses it too.
                failed = !report.clean();
                out.insert("panel_quality".into(), report.json());
            }
            // With nothing else to report, an unreadable file is an error.
            Err(e) if id.is_none() => return Err(e),
            // The shape section never decides registration on its own.
            Err(e) => {
                eprintln!("Panel shape not measured: {e:#}");
                failed = true;
                out.insert("panel_quality".into(), json!({"error": format!("{e:#}")}));
            }
        }
    }
    println!("{}", Value::Object(out));
    if failed && mode == "strict" {
        std::process::exit(2);
    }
    Ok(())
}
