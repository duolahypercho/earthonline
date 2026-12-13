//! The light-truth switches of plan steps LI0 and LI1 (`--true-dark`,
//! `--real-sun`, `--sun-year`), read from the command line once, and the
//! light ledger (`data/light-ledger.json`): every term in the code that adds
//! light with no source, lifts shade, or caps how dark a shadow may get.

use std::sync::OnceLock;

/// The light-truth switches (plan LI0, LI1), from the command line on first use.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LightTruth {
    /// `--real-sun`: the sun from the instant (`solar_position`) instead of
    /// the NOAA series on a common year. Off by default.
    pub real_sun: bool,
    /// `--sun-year Y`: the year the game's day of the year falls in under
    /// `--real-sun` (default: the wall clock's year). Captures pass it.
    pub sun_year: i32,
    /// `--true-dark` (plan LI0.2): every light-ledger row that has a gate
    /// is off at once (`data/light-ledger.json`): the frame with sourced
    /// light only. Off by default; off is today's frame.
    pub true_dark: bool,
    /// `--luminance-view` (plan LI0.5): the camera writes the scene's log2
    /// luminance, exposed by the hour's exposure, before the meter, the local
    /// exposure and the display curve (look_cine_camera.wgsl, `cam2.z` 2),
    /// over -16 .. +10 stops in red (coarse) and green (fine). Also on with
    /// the old `EO_CAM_DEBUG=2`. Off by default; a debug view, not a look.
    pub luminance_view: bool,
    /// `--one-lux-scale` (plan LI2.1, first slice): the frame's emitters (street
    /// lamps, props lamps, shop windows) take the daylight's lux per unit
    /// (eo-sky `photometry::lux_per_unit`, the clear noon calibration) while the
    /// sun is up, instead of the night rig's (`night::lamp_units_per_lux`, about
    /// 800 times as many units per lux, ledger row `lamp-night-scale`). Off by
    /// default; off is today's frame.
    pub one_lux_scale: bool,
    /// `--canopy-shade` (plan LI5.4 / V2a, first slice): the crowns' map over the
    /// ground (eo-render canopy.rs, `--canopy-light`'s code, which it turns on)
    /// with measured crown optics instead of the inferred leaf area, and the
    /// corridor's palms in it at the size their drawn fronds have. Off by
    /// default; off is today's frame.
    pub canopy_shade: bool,
    /// `--palm-leaf-light` (plan V2a / LI5, the corridor's date palms): a
    /// leaflet's reflectance held in a measured leaf's range and its light
    /// passed through as a measured leaf passes it (eo-render draw.wgsl
    /// `PL_LEAF_LUM`, `PL_LEAF_T_OVER_R`), the sun's and the sky's, in place of
    /// the inferred backlight term. Off by default; off is today's frame.
    pub palm_leaf_light: bool,
}

impl LightTruth {
    pub fn from_args(args: &[String]) -> Self {
        let has = |s: &str| args.iter().any(|a| a == s);
        let year = args
            .iter()
            .position(|a| a == "--sun-year")
            .and_then(|i| args.get(i + 1))
            .and_then(|y| y.parse::<i32>().ok())
            .unwrap_or_else(wall_clock_year);
        let env_view = std::env::var("EO_CAM_DEBUG").map(|v| v.trim() == "2").unwrap_or(false);
        Self {
            real_sun: has("--real-sun") && !has("--no-real-sun"),
            sun_year: year,
            true_dark: has("--true-dark") && !has("--no-true-dark"),
            luminance_view: (has("--luminance-view") || env_view) && !has("--no-luminance-view"),
            one_lux_scale: has("--one-lux-scale") && !has("--no-one-lux-scale"),
            canopy_shade: has("--canopy-shade") && !has("--no-canopy-shade"),
            palm_leaf_light: has("--palm-leaf-light") && !has("--no-palm-leaf-light"),
        }
    }
}

/// The wall clock's UTC year.
pub fn wall_clock_year() -> i32 {
    let s = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_secs_f64()).unwrap_or(0.0);
    let jd = 2440587.5 + s / 86400.0;
    (2000.0 + (jd - 2451545.0) / 365.2425).floor() as i32
}

static TRUTH: OnceLock<LightTruth> = OnceLock::new();

/// The process's light-truth switches (from `std::env::args` on first use).
pub fn light_truth() -> LightTruth {
    *TRUTH.get_or_init(|| LightTruth::from_args(&std::env::args().collect::<Vec<_>>()))
}

/// Pin the switches before anything reads them (a test, a tool); false when
/// the process already reads others.
pub fn pin_light_truth(t: LightTruth) -> bool {
    *TRUTH.get_or_init(|| t) == t
}


/// One row of the light ledger (`data/light-ledger.json`).
#[derive(Clone, Debug, PartialEq)]
pub struct LedgerRow {
    pub id: String,
    pub class: String,
    /// The file the row's marker lives in, from `native/`.
    pub file: Option<String>,
    pub status: String,
    /// How `--true-dark` turns it off: "shader", "cpu", or None (not gated yet).
    pub gate: Option<String>,
}

/// The light ledger's rows.
pub fn ledger() -> &'static [LedgerRow] {
    static L: OnceLock<Vec<LedgerRow>> = OnceLock::new();
    L.get_or_init(|| {
        let v: serde_json::Value = serde_json::from_str(include_str!("../data/light-ledger.json")).expect("light-ledger.json");
        let s = |r: &serde_json::Value, k: &str| r.get(k).and_then(|x| x.as_str()).map(str::to_string);
        v["rows"]
            .as_array()
            .expect("rows")
            .iter()
            .map(|r| LedgerRow { id: s(r, "id").expect("id"), class: s(r, "class").expect("class"), file: s(r, "file"), status: s(r, "status").expect("status"), gate: s(r, "gate") })
            .collect()
    })
}

/// (open rows `--true-dark` turns off, open rows): the switch's coverage.
pub fn true_dark_coverage() -> (usize, usize) {
    let open = ledger().iter().filter(|r| r.status == "open");
    let (mut gated, mut n) = (0, 0);
    for r in open {
        n += 1;
        gated += r.gate.is_some() as usize;
    }
    (gated, n)
}

/// One line for a run's log: what the light-truth switches are and cover.
pub fn report() -> String {
    let t = light_truth();
    let (g, n) = true_dark_coverage();
    format!(
        "light-truth: true_dark {} (ledger: {g} of {n} open rows gated), real_sun {} (year {}), luminance_view {}, one_lux_scale {}, canopy_shade {}, palm_leaf_light {}",
        if t.true_dark { "on" } else { "off" },
        if t.real_sun { "on" } else { "off" },
        t.sun_year,
        if t.luminance_view { "on" } else { "off" },
        if t.one_lux_scale { "on" } else { "off" },
        if t.canopy_shade { "on" } else { "off" },
        if t.palm_leaf_light { "on" } else { "off" }
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::{Path, PathBuf};

    fn sources(dir: &Path, out: &mut Vec<PathBuf>) {
        let Ok(rd) = std::fs::read_dir(dir) else { return };
        for e in rd.flatten() {
            let p = e.path();
            let name = p.file_name().and_then(|n| n.to_str()).unwrap_or("");
            if p.is_dir() {
                if name != "target" && name != "cache" && !name.starts_with('.') {
                    sources(&p, out);
                }
            } else if name.ends_with(".rs") || name.ends_with(".wgsl") {
                out.push(p);
            }
        }
    }

    /// Plan LI0.1: a marker with no row fails, and a row whose marker is
    /// missing from its file fails.
    #[test]
    fn every_marker_has_a_row_and_every_row_its_marker() {
        let native = Path::new(env!("CARGO_MANIFEST_DIR")).parent().unwrap().to_path_buf();
        let rows = ledger();
        let ids: std::collections::HashSet<&str> = rows.iter().map(|r| r.id.as_str()).collect();
        assert_eq!(ids.len(), rows.len(), "duplicate ledger ids");
        let mut files = Vec::new();
        sources(&native, &mut files);
        let tag = concat!("LIGHT-", "LEDGER(");
        let mut found: std::collections::HashMap<String, Vec<String>> = Default::default();
        for f in &files {
            let text = std::fs::read_to_string(f).unwrap_or_default();
            for (i, _) in text.match_indices(tag) {
                let rest = &text[i + tag.len()..];
                let id = &rest[..rest.find(')').expect("closed marker")];
                if id == "<id>" || id.is_empty() {
                    continue;
                }
                let rel = f.strip_prefix(&native).unwrap().to_string_lossy().to_string();
                assert!(ids.contains(id), "marker {id} in {rel} has no ledger row");
                found.entry(id.to_string()).or_default().push(rel);
            }
        }
        for r in rows {
            if let Some(file) = &r.file {
                let at = found.get(&r.id).cloned().unwrap_or_default();
                assert!(at.iter().any(|f| f == file), "ledger row {} has no marker in {file} (found in {at:?})", r.id);
            }
            assert!(matches!(r.status.as_str(), "open" | "deviation" | "retired"), "{}: status {}", r.id, r.status);
            assert!(matches!(r.gate.as_deref(), None | Some("shader") | Some("cpu")), "{}: gate {:?}", r.id, r.gate);
        }
        let (g, n) = true_dark_coverage();
        println!("light ledger: {} rows, {n} open, {g} gated by --true-dark, {} markers found", rows.len(), found.values().map(Vec::len).sum::<usize>());
    }

    #[test]
    fn the_switches_parse() {
        let a = |v: &[&str]| LightTruth::from_args(&v.iter().map(|s| s.to_string()).collect::<Vec<_>>());
        assert!(!a(&[]).true_dark && !a(&[]).real_sun);
        assert!(a(&["--true-dark"]).true_dark && !a(&["--true-dark", "--no-true-dark"]).true_dark);
        let r = a(&["--real-sun", "--sun-year", "2028"]);
        assert!(r.real_sun && r.sun_year == 2028);
        assert!(a(&["--luminance-view"]).luminance_view && !a(&["--luminance-view", "--no-luminance-view"]).luminance_view);
        assert!(!a(&[]).one_lux_scale && a(&["--one-lux-scale"]).one_lux_scale && !a(&["--one-lux-scale", "--no-one-lux-scale"]).one_lux_scale);
        assert!(!a(&[]).canopy_shade && a(&["--canopy-shade"]).canopy_shade && !a(&["--canopy-shade", "--no-canopy-shade"]).canopy_shade);
        assert!(!a(&[]).palm_leaf_light && a(&["--palm-leaf-light"]).palm_leaf_light && !a(&["--palm-leaf-light", "--no-palm-leaf-light"]).palm_leaf_light);
        assert!(!a(&["--no-palm-leaf-light", "--palm-leaf-light"]).palm_leaf_light, "the kill switch wins wherever it stands");
    }
}
