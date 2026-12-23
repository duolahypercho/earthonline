//! (`--real-windows`) What each kind of window glass lets through and mirrors, as data
//! (`data/glass-types.json`), read by the city's shader from `Look.lx` (`LX_GLASS`) every frame.
//!
//! A new value needs no shader compile and no restart: `glass_types` (lab.rs: an A/B job's
//! toggle, else `EO_LAB_GLASS_TYPES`) names a JSON file, read again whenever it is saved.
//! A file that does not parse is reported once and the last good one stays.

use anyhow::{Context, Result, ensure};
use serde_json::Value;
use std::sync::Mutex;
use std::time::SystemTime;

const TEXT: &str = include_str!("../data/glass-types.json");
/// The rows' order (rooms.wgsl `RW_GT_*`).
pub const TYPES: [&str; 6] = ["home", "shop", "market", "office", "office_tinted", "office_mirror"];
/// `Look.lx` rows: two a type, (tv a, tv b, reflect a, reflect b) and (dirt, tint r g b).
pub const ROWS: usize = 2 * TYPES.len();
pub type Rows = [[f32; 4]; ROWS];

/// `v[key]` as a number.
fn number(v: &Value, key: &str) -> Result<f32> {
    v[key].as_f64().map(|x| x as f32).with_context(|| format!("no number {key}"))
}

fn glass(g: &Value) -> Result<[[f32; 4]; 2]> {
    let product = |key: &str| -> Result<[f32; 2]> {
        let p = &g[key];
        let (tv, reflect) = (number(p, "tv")?, number(p, "reflect")?);
        ensure!(tv > 0.0 && reflect > 0.0 && tv + reflect <= 1.0, "tv {tv} and reflect {reflect} must be above 0 and add up to at most 1");
        ensure!(p["source"].as_str().is_some_and(|s| !s.trim().is_empty()), "a value has no source");
        Ok([tv, reflect])
    };
    let ([ta, ra], [tb, rb]) = (product("a")?, product("b")?);
    let dirt = number(g, "dirt")?;
    let tint = g["tint"].as_array().filter(|t| t.len() == 3).context("tint is three numbers")?;
    let tint: Vec<f32> = tint.iter().filter_map(Value::as_f64).map(|t| t as f32).collect();
    ensure!((0.0..=4.0).contains(&dirt) && tint.len() == 3 && tint.iter().all(|t| (0.0..=1.0).contains(t)), "dirt is 0 to 4, tint 0 to 1");
    Ok([[ta, tb, ra, rb], [dirt, tint[0], tint[1], tint[2]]])
}

pub fn parse(text: &str) -> Result<Rows> {
    let file: Value = serde_json::from_str(text)?;
    ensure!(file["schema"] == "eo-glass-types-v1", "unknown schema {}", file["schema"]);
    let mut rows = [[0.0; 4]; ROWS];
    for (i, name) in TYPES.iter().enumerate() {
        let g = file["types"].get(name).with_context(|| format!("no glass type {name}"))?;
        rows[2 * i..2 * i + 2].copy_from_slice(&glass(g).with_context(|| format!("glass type {name}"))?);
    }
    Ok(rows)
}

fn built_in() -> Rows {
    static R: std::sync::OnceLock<Rows> = std::sync::OnceLock::new();
    *R.get_or_init(|| parse(TEXT).expect("glass-types.json"))
}

/// This frame's rows.
pub fn rows() -> Rows {
    static LIVE: Mutex<Option<(String, Option<SystemTime>, Rows)>> = Mutex::new(None);
    let Some(path) = crate::lab::toggle("glass_types") else { return built_in() };
    let saved = std::fs::metadata(&path).and_then(|m| m.modified()).ok();
    let mut live = LIVE.lock().unwrap();
    if live.as_ref().is_none_or(|(p, s, _)| *p != path || *s != saved) {
        let rows = match std::fs::read_to_string(&path).map_err(Into::into).and_then(|t| parse(&t)) {
            Ok(rows) => {
                eprintln!("glass types: read {path}");
                rows
            }
            Err(e) => {
                eprintln!("glass types: {path} not used: {e:#}");
                live.as_ref().filter(|(p, ..)| *p == path).map_or_else(built_in, |l| l.2)
            }
        };
        *live = Some((path, saved, rows));
    }
    live.as_ref().unwrap().2
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_table_parses_and_its_kinds_differ_as_real_glass_does() {
        let r = built_in();
        let at = |n: &str| r[2 * TYPES.iter().position(|t| *t == n).unwrap()];
        assert!(at("market")[1] > at("shop")[1], "a market front is clearer than the least clear shop");
        assert!(at("shop")[1] > at("office")[0], "every shop lets in more than any office");
        assert!(at("office")[3] > 2.0 * at("shop")[3], "a coated office mirrors more");
    }

    #[test]
    fn impossible_glass_and_missing_sources_are_refused() {
        assert!(parse(&TEXT.replacen("0.89", "0.95", 1)).unwrap_err().to_string().contains("home"));
        assert!(parse(&TEXT.replacen("the same pane", " ", 1)).unwrap_err().root_cause().to_string().contains("no source"));
        assert!(parse(&TEXT.replacen("\"office\":", "\"offices\":", 1)).is_err());
    }
}
