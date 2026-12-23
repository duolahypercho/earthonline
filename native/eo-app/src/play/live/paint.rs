//! The cars' paint in the live editor: `paint.<body>` holds the colour and finish every car of
//! that body is drawn in, `paint.all` every car that is not in a livery (agents/live_paint.rs).
//! Nothing is compiled: a finish is a code on the drawn car.
use super::*;
use crate::agents::live_paint::{self, ALL, Paint};
use eo_agents::automotive::FINISHES;

pub(super) const KEY: &str = "paint.";
const VEHICLE: &str = "vehicle/";

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Edit {
    color: Option<String>,
    finish: Option<String>,
}

pub(super) fn finish_names() -> Vec<String> {
    FINISHES.iter().map(|f| f.to_ascii_lowercase()).collect()
}

/// A finish's name as an edit gives it.
pub(super) fn finish(name: &str) -> Result<u8> {
    live_paint::finish(name).with_context(|| format!("finish is one of {}", finish_names().join(", ")))
}

fn parse(value: &Value) -> Result<Option<Paint>> {
    if value.is_null() {
        return Ok(None);
    }
    let e: Edit = serde_json::from_value(value.clone()).context("give {\"color\":\"#RRGGBB\",\"finish\":\"metallic\"}, either or both")?;
    let rgb = e.color.map(|c| {
        let hex = c.strip_prefix('#').unwrap_or(&c);
        ensure!(hex.len() == 6 && hex.bytes().all(|b| b.is_ascii_hexdigit()), "color is \"#RRGGBB\"");
        Ok(eo_agents::hex_packed(hex) & 0x00ff_ffff)
    });
    Ok(Some(Paint { rgb: rgb.transpose()?, finish: e.finish.as_deref().map(finish).transpose()? }))
}

pub(super) fn check(key: &str, value: &Value, catalog: &editor::Catalog) -> Result<()> {
    let body = &key[KEY.len()..];
    ensure!(body == ALL || catalog.models.contains_key(&format!("{VEHICLE}{body}")), "no car body {body}, see vehicles in earth_features");
    parse(value).with_context(|| key.to_owned()).map(drop)
}

pub(super) fn send(key: &str, value: &Value) {
    match parse(value) {
        Ok(p) => {
            live_paint::set(&key[KEY.len()..], p);
            eprintln!("live paint: {key} = {value}, {} pipelines built since launch", eo_render::pipeline_threads::built());
        }
        Err(e) => eprintln!("live paint: {key}: {e:#}"),
    }
}

/// What `earth_features` says.
pub(super) fn features(catalog: &editor::Catalog) -> Value {
    json!({
        "paint.<body>": "every car of that body, driven, parked or in traffic: {\"color\":\"#RRGGBB\",\"finish\":\"metallic\"}, either or both; the other stays each car's own. null gives them their own paint back. No compile, session only.",
        "paint.all": "every car that is not in a livery (buses, taxis, police); a body's own edit wins over it",
        "finishes": finish_names(),
        "bodies": catalog.models.keys().filter_map(|k| k.strip_prefix(VEHICLE)).collect::<Vec<_>>(),
        "one car": "object.<id> takes color and finish too",
        "keeps": "a car tuned in the garage keeps its paint",
    })
}
