//! (`--real-windows`) What each kind of window glass lets through and mirrors: the shared
//! material records `glass/<kind>` (`eo-assets/data/materials.json`), read by the city's
//! shader from `Look.lx` (`LX_GLASS`) every frame.
//!
//! A new value needs no shader compile and no restart: an edit to `material.glass/home` in
//! the running game shows in the next frame (eo-assets `material_live`). For an A/B,
//! `glass_types` (lab.rs: a job's toggle, else `EO_LAB_GLASS_TYPES`) names a copy of the
//! shared table, read again whenever it is saved. Values that cannot be drawn are reported
//! once and the last good ones stay. One building or place has glass of its own by the live
//! settings `window/glass` (glass_settings.rs).

use anyhow::{Context, Result, ensure};
use eo_assets::material_live::{LiveRecords, store};
use eo_assets::material_record::{Record, RecordSet, shared};
use std::sync::Mutex;
use std::time::SystemTime;

/// The rows' order (rooms.wgsl `RW_GT_*`).
pub const TYPES: [&str; 6] = ["home", "shop", "market", "office", "office_tinted", "office_mirror"];
/// `Look.lx` rows: two a type, (tv a, tv b, reflect a, reflect b) and (dirt, tint r g b).
pub const ROWS: usize = 2 * TYPES.len();
pub type Rows = [[f32; 4]; ROWS];

fn glass(r: &Record) -> Result<[[f32; 4]; 2]> {
    let number = |key: &str| -> Result<f32> { Ok(r.param(key)?.number()? as f32) };
    let optics = [number("tv_a")?, number("tv_b")?, number("reflect_a")?, number("reflect_b")?];
    ensure!(optics.iter().all(|v| *v > 0.0) && optics[0] + optics[2] <= 1.0 && optics[1] + optics[3] <= 1.0, "each product's tv and reflect must be above 0 and add up to at most 1");
    let dirt = number("dirt")?;
    let tint: Vec<f32> = r.param("tint")?.value.components()?.iter().map(|t| *t as f32).collect();
    ensure!((0.0..=4.0).contains(&dirt) && tint.len() == 3 && tint.iter().all(|t| (0.0..=1.0).contains(t)), "dirt is 0 to 4, tint three numbers from 0 to 1");
    Ok([optics, [dirt, tint[0], tint[1], tint[2]]])
}

fn rows_of<'a>(get: impl Fn(&str) -> Option<&'a Record>) -> Result<Rows> {
    let mut rows = [[0.0; 4]; ROWS];
    for (i, name) in TYPES.iter().enumerate() {
        let id = format!("glass/{name}");
        let r = get(&id).with_context(|| format!("no material record {id}"))?;
        rows[2 * i..2 * i + 2].copy_from_slice(&glass(r).with_context(|| id.clone())?);
    }
    Ok(rows)
}

pub fn parse(text: &str) -> Result<Rows> {
    let set = RecordSet::parse(text)?;
    rows_of(|id| set.get(id))
}

/// The table's rows as this run read it.
fn recorded() -> Rows {
    static R: std::sync::OnceLock<Rows> = std::sync::OnceLock::new();
    *R.get_or_init(|| shared().and_then(|set| rows_of(|id| set.get(id))).unwrap_or_else(|e| panic!("window glass: {e:#}")))
}

/// The shared records' rows as `s` has them now.
pub(crate) fn of(s: &LiveRecords) -> Rows {
    rows_of(|id| s.get(id)).unwrap_or_else(|_| recorded())
}

/// The shared records' rows as they are now, with what is set for all of the city over them
/// (`regional`: of the world).
fn edited(regional: bool) -> Rows {
    static LIVE: Mutex<Option<(u64, Rows)>> = Mutex::new(None);
    let mut live = LIVE.lock().unwrap();
    let mut s = store();
    if live.is_none() {
        s.add_shared().unwrap_or_else(|e| panic!("window glass: {e:#}"));
        TYPES.iter().for_each(|name| s.set_drawn(&format!("glass/{name}")));
        s.set_drawn(crate::glass_settings::RECORD);
    }
    let last = live.map_or_else(recorded, |(_, rows)| rows);
    if live.is_none_or(|(revision, _)| revision != s.revision()) {
        let rows = rows_of(|id| s.get(id)).unwrap_or_else(|e| {
            eprintln!("window glass: the edit is not used: {e:#}");
            last
        });
        *live = Some((s.revision(), rows));
    }
    crate::glass_settings::everywhere(&mut s, regional, &live.as_ref().unwrap().1)
}

/// This frame's rows.
pub fn rows(regional: bool) -> Rows {
    static FILE: Mutex<Option<(String, Option<SystemTime>, Rows)>> = Mutex::new(None);
    let Some(path) = crate::lab::toggle("glass_types") else { return edited(regional) };
    let saved = std::fs::metadata(&path).and_then(|m| m.modified()).ok();
    let mut live = FILE.lock().unwrap();
    if live.as_ref().is_none_or(|(p, s, _)| *p != path || *s != saved) {
        let rows = match std::fs::read_to_string(&path).map_err(Into::into).and_then(|t| parse(&t)) {
            Ok(rows) => {
                eprintln!("glass types: read {path}");
                rows
            }
            Err(e) => {
                eprintln!("glass types: {path} not used: {e:#}");
                live.as_ref().filter(|(p, ..)| *p == path).map_or_else(recorded, |l| l.2)
            }
        };
        *live = Some((path, saved, rows));
    }
    live.as_ref().unwrap().2
}

#[cfg(test)]
mod tests {
    use super::*;
    use eo_assets::material_live::Fields;
    use eo_assets::material_record::Value;

    fn text() -> String {
        std::fs::read_to_string(eo_data::native_dir().join(eo_assets::material_record::SHARED)).unwrap()
    }

    #[test]
    fn the_table_parses_and_its_kinds_differ_as_real_glass_does() {
        let r = recorded();
        let at = |n: &str| r[2 * TYPES.iter().position(|t| *t == n).unwrap()];
        assert!(at("market")[1] > at("shop")[1], "a market front is clearer than the least clear shop");
        assert!(at("shop")[1] > at("office")[0], "every shop lets in more than any office");
        assert!(at("office")[3] > 2.0 * at("shop")[3], "a coated office mirrors more");
    }

    #[test]
    fn a_pane_seen_at_a_slant_mirrors_more_and_never_makes_light() {
        let wgsl = include_str!("rooms.wgsl");
        let k = |name: &str| -> [f64; 4] {
            let at = wgsl.find(&format!("const {name}: vec4<f32> = vec4<f32>(")).expect(name);
            let v = &wgsl[at..][wgsl[at..].find("= vec4<f32>(").unwrap() + 12..];
            let v: Vec<f64> = v[..v.find(')').unwrap()].split(',').map(|x| x.trim().parse().unwrap()).collect();
            v.try_into().unwrap()
        };
        let at = |k: [f64; 4], c: f64| (1..=4).map(|i| k[i - 1] * c.powi(i as i32)).sum::<f64>();
        // each kind's lightest and heaviest product, on the curves `rw_glass_at` gives it
        for (kind, curves) in [("home", "AE"), ("shop", "AE"), ("market", "AA"), ("office", "FH"), ("office_tinted", "II"), ("office_mirror", "HH")] {
            let row = recorded()[2 * TYPES.iter().position(|t| *t == kind).unwrap()];
            for (i, c) in curves.chars().enumerate() {
                let (t, r) = (k(&format!("RW_T{c}")), k(&format!("RW_R{c}")));
                let (tv, r0) = (row[i] as f64, row[2 + i] as f64);
                let mut last = r0;
                for deg in 0..=88 {
                    let cos = (deg as f64).to_radians().cos();
                    let rise = (1.0 + at(r, cos) - at(t, cos)).clamp(0.0, 1.0);
                    let refl = r0 + (1.0 - r0) * rise;
                    let pass = tv * at(t, cos) / at(t, 1.0);
                    assert!(pass > 0.0 && pass + refl <= 1.02, "{kind} {c} at {deg}: {pass} + {refl}");
                    assert!(refl > last - 0.012, "{kind} {c} at {deg}: {refl} after {last}");
                    last = refl;
                }
                assert!(last > 0.8, "{kind} {c}: nearly edge-on a pane is a mirror, not {last}");
            }
        }
    }

    #[test]
    fn impossible_glass_and_missing_sources_are_refused() {
        let e = format!("{:#}", parse(&text().replacen("\"value\": 0.89", "\"value\": 0.95", 1)).unwrap_err());
        assert!(e.contains("glass/home"), "{e}");
        assert!(parse(&text().replacen("\"anti-reflective shop glass: SCHOTT AMIRAN\"", "\" \"", 1)).is_err());
        assert!(parse(&text().replacen("\"glass/office\"", "\"glass/offices\"", 1)).is_err());
    }

    /// An edit in the running game is in the next frame's rows, and taken back leaves the first ones.
    #[test]
    fn an_edit_to_a_shared_glass_is_in_the_next_rows() {
        let first = edited(false);
        assert_eq!(first, recorded());
        store().set("glass/shop", &Fields::from([("tv_b".to_owned(), Value::Number(0.7))])).unwrap();
        let mut want = first;
        want[2][1] = 0.7;
        assert_eq!(edited(false), want);
        // dirt past what is drawn, and a pane that would give more light than it gets
        for (field, value) in [("dirt", 9.0), ("tv_b", 0.99)] {
            assert!(store().set("glass/shop", &Fields::from([(field.to_owned(), Value::Number(value))])).is_err(), "{field}");
        }
        assert_eq!(edited(false), want, "a refused edit changes nothing");
        store().undo().unwrap();
        assert_eq!(edited(false), first);
        assert!(store().is_drawn("glass/home"));
    }
}
