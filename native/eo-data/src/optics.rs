//! Names used by the settings loader, live editor and renderer. Never serialize a
//! draw index: it changes when a tile streams or an agent leaves the frame.
use crate::material_record::Reach;
use crate::scoped::{Layer, Scope};
use anyhow::{Context, Result, bail, ensure};

pub const GLASS: [&str; 6] = [
    "home",
    "shop",
    "market",
    "office",
    "office_tinted",
    "office_mirror",
];
pub const RECORD: &str = "surface/optics";
pub const WINDOW: &str = "window/glass";

pub const PARTS: [&str; 9] = [
    "left",
    "right",
    "cabin",
    "windshield",
    "rear",
    "front-left",
    "front-right",
    "rear-left",
    "rear-right",
];

#[derive(Debug, Clone, PartialEq)]
pub enum Target<'a> {
    Window(u32),
    Surface { center: [f32; 3], half: [f32; 3] },
    Car { id: &'a str, part: u32 },
}

fn triple(s: &str) -> Result<[f32; 3]> {
    let mut fields = s.split(',');
    let mut xyz = [0.0f32; 3];
    for v in &mut xyz {
        *v = fields.next().context("expected x,y,z in metres")?.parse()?;
        ensure!(v.is_finite(), "coordinates must be finite");
    }
    ensure!(fields.next().is_none(), "expected only x,y,z");
    Ok(xyz)
}

pub fn target(id: &str) -> Result<Target<'_>> {
    let fields: Vec<_> = id.split('/').collect();
    Ok(match fields.as_slice() {
        ["window", key] => {
            let v: u32 = key.parse()?;
            ensure!(
                v != 0 && v.to_string() == *key,
                "expected a nonzero window key in decimal"
            );
            Target::Window(v)
        }
        ["surface", pos, size] => {
            let center = triple(pos)?;
            let half = triple(size)?;
            ensure!(
                half.into_iter().all(|h| h > 0.),
                "each half extent must be positive"
            );
            Target::Surface { center, half }
        }
        ["car", car, part] => {
            if *car != "player" {
                let n = u64::from_str_radix(car, 16)?;
                ensure!(
                    format!("{n:x}") == *car,
                    "use the lowercase car id from player.cars"
                );
            }
            let index = PARTS
                .iter()
                .position(|p| p == part)
                .with_context(|| format!("unknown glazing part, choose from {PARTS:?}"))?;
            Target::Car {
                id: car,
                part: index as u32 + 1,
            }
        }
        _ => bail!("expected window/<key>, surface/x,y,z/hx,hy,hz or car/<id>/<part>"),
    })
}

pub fn relevant(name: &str) -> bool {
    name.starts_with("window/glass.") || name.starts_with("surface/optics.")
}

/// A query and an edit use the same set of profile and part names.
pub fn check_scope(scope: &Scope<'_>, name: &str) -> Result<()> {
    if name.starts_with("surface/optics.") {
        ensure!(
            matches!(scope.of, Some((Reach::Object, _))),
            "surface/optics needs one object"
        );
    }
    match scope.of {
        Some((Reach::Material, id)) => ensure!(
            id.strip_prefix("glass/")
                .is_some_and(|k| GLASS.contains(&k)),
            "{id}: unknown window glass profile, choose glass/ followed by one of {GLASS:?}"
        ),
        Some((Reach::Object, id)) => {
            let t = target(id)?;
            ensure!(
                !matches!(t, Target::Car { .. }) || name.starts_with("surface/optics."),
                "{id}: use surface/optics for a car"
            );
        }
        Some((Reach::Asset, _)) => bail!("optics needs a material, object or place"),
        _ => {}
    }
    Ok(())
}

/// Run before any layer is installed, including saved layers and undo.
pub(crate) fn validate(layer: &Layer) -> Result<()> {
    let mut boxes = std::collections::HashSet::new();
    for (text, e) in &layer.at {
        if !e.values.keys().any(|name| relevant(name)) {
            continue;
        }
        let scope = Scope::parse(text)?;
        for name in e.values.keys().filter(|k| relevant(k)) {
            check_scope(&scope, name).with_context(|| format!("invalid optical target {text}"))?;
        }
        if let Some((Reach::Object, id)) = scope.of {
            let t = target(id)?;
            for field in ["tint", "reflect", "sides", "frost", "opacity"] {
                ensure!(
                    !(e.values.contains_key(&format!("{RECORD}.{field}"))
                        && e.values.contains_key(&format!("{WINDOW}.{field}"))),
                    "{text}: specify {field} in only one optical record"
                );
            }
            if let Some(crate::material_record::Value::Vector(uv)) =
                e.values.get("surface/optics.uv")
            {
                ensure!(
                    matches!(t, Target::Car { .. }),
                    "{text}: UV patches need a car pane or mirror"
                );
                ensure!(
                    uv.len() == 4 && (uv[0] as f32) < uv[2] as f32 && (uv[1] as f32) < uv[3] as f32,
                    "{text}: expected [u_min, v_min, u_max, v_max] with positive area"
                );
            }
            // Window and car names are already canonical map keys. Numeric box
            // aliases, including negative zero, must not bypass duplicate detection.
            if let Target::Surface { center, half } = t {
                let bits = |v: f32| if v == 0. { 0 } else { v.to_bits() };
                ensure!(
                    boxes.insert((center.map(bits), half.map(bits))),
                    "{text}: duplicate optical target"
                );
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::material_live::LiveRecords;

    #[test]
    fn optical_targets_are_validated_before_a_layer_changes() {
        let mut s = LiveRecords::default();
        s.add_settings().unwrap();
        let layer = |scope: &str| Layer {
            at: serde_json::from_value(serde_json::json!({(scope): {"window/glass.reflect":0.35}}))
                .unwrap(),
            ..Default::default()
        };
        for name in GLASS {
            s.set_layer(layer(&format!("material/glass/{name}@building/b1")))
                .unwrap();
        }
        let before = s.layer().clone();
        for bad in [
            "material/glass/offcie@building/b1",
            "material/glass/clear",
            "material/metal/chrome",
            "object/window/0",
            "object/window/01",
            "object/car/player/missing",
            "object/surface/1,2,NaN/1,1,1",
            "object/surface/1,2,3/1,0,1",
            "asset/a",
        ] {
            assert!(s.set_layer(layer(bad)).is_err(), "{bad}");
            assert_eq!(s.layer(), &before);
        }
        for value in ["both", "front", "back", "none", "outside"] {
            let own = Layer {
                at: serde_json::from_value(serde_json::json!({
                    "object/window/12345": {"window/glass.sides":value},
                    "object/car/player/left": {"surface/optics.sides":value}
                }))
                .unwrap(),
                ..Default::default()
            };
            assert_eq!(s.check_layer(own).is_ok(), value != "outside");
        }
        for (id, rect, ok) in [
            ("car/player/front-left", [0., 0., 0.25, 0.4], true),
            ("car/player/front-left", [0., 0., 0., 1.], false),
            ("car/player/front-left", [0., 0., 1.1, 1.], false),
            ("window/12345", [0., 0., 0.25, 0.4], false),
        ] {
            let own = Layer {
                at: serde_json::from_value(serde_json::json!({
                    (format!("object/{id}")):{"surface/optics.uv":rect,"surface/optics.opacity":1.0}
                }))
                .unwrap(),
                ..Default::default()
            };
            assert_eq!(s.check_layer(own).is_ok(), ok);
        }
        let mut many = Layer::default();
        for key in 1..=4096 {
            many.at.extend(layer(&format!("object/window/{key}")).at);
        }
        many.at.extend(layer("object/surface/0,0,0/1,1,1").at);
        s.check_layer(many.clone()).unwrap();
        let mut alias = many.clone();
        alias.at.extend(layer("object/surface/-0,0,0/1.0,1,1").at);
        assert!(s.check_layer(alias).is_err());
        many.at.extend(layer("object/car/player/right").at);
        assert!(s.check_layer(many).is_err());
    }
}
