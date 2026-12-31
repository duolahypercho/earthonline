//! building surfaces as the JS game draws them, beyond the kit maps.
//!
//! * **Weathering** of the Blender-built buildings (kit/materials.js
//!   `weatheringGraph`, applied by blender/runtime.js to every non-glass kit
//!   material of an exterior: soot at the base, run-off under every storey
//!   line, grime, overpaint ghosts, mottle, base soiling) with the per-building
//!   scalars the shared program reads (`weatheringLiteralScalars` of the
//!   runtime's weathering object: base height, origin, storey bands, the
//!   module's own overrides).
//! * **Archetype ageing** of the kit buildings (kit/ageing-nodes.js
//!   `applyArchetypeAgeing`, `archetype-ageing-v3-worn-not-speckled`): the same
//!   graph driven per building by the packed appearance (eo-kit appearance.rs,
//!   building-appearance.js), plus paint fade, rust, splash-back, salt bloom and
//!   the `facade-detail-v1` relief and cavity. The contact terms (reveals,
//!   sill drips, chipped arrises) need the per-face facts the JS packs in the
//!   uv (kit/contact-uv.js); the kit mesh here has no uv, so they are not drawn.
//!
//! Every number is the JS's: `data/facade-oracle.json` is written by
//! the earlier browser version's exporter from the game's own modules, and the
//! WGSL constants below are generated from it.

use serde_json::Value;
use std::cell::Cell;
use std::collections::BTreeMap;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, Ordering};

/// Maximum anisotropic filtering clamp applied when `--aniso-16x` is active.
pub const ANISO_16X_CLAMP: u16 = 16;

static ANISO_16X: AtomicBool = AtomicBool::new(false);

thread_local! {
    static ANISO_16X_SCOPED: Cell<Option<bool>> = const { Cell::new(None) };
}

/// Set the process-wide `--aniso-16x` toggle before renderer samplers are created.
pub fn set_aniso_16x(on: bool) {
    ANISO_16X.store(on, Ordering::Relaxed);
}

/// Whether `--aniso-16x` is active on this thread (scoped override, else process global).
pub fn aniso_16x_enabled() -> bool {
    ANISO_16X_SCOPED.with(|s| s.get()).unwrap_or_else(|| ANISO_16X.load(Ordering::Relaxed))
}

/// Run `body` with `--aniso-16x` forced to `on` on this thread only (safe for parallel tests).
pub fn with_aniso_16x<R>(on: bool, body: impl FnOnce() -> R) -> R {
    let old = ANISO_16X_SCOPED.with(|s| s.replace(Some(on)));
    struct Restore(Option<bool>);
    impl Drop for Restore {
        fn drop(&mut self) {
            ANISO_16X_SCOPED.with(|s| s.set(self.0));
        }
    }
    let _restore = Restore(old);
    body()
}

/// Sampler anisotropy clamp: `16` when `--aniso-16x` is enabled, else the exact `legacy` clamp.
#[inline]
pub fn aniso_clamp(legacy: u16) -> u16 {
    if aniso_16x_enabled() { ANISO_16X_CLAMP } else { legacy }
}

/// The oracle the JS export wrote (tables, kit appearance sample, authored weathering).
pub fn oracle() -> &'static Value {
    static O: OnceLock<Value> = OnceLock::new();
    O.get_or_init(|| serde_json::from_str(include_str!("../data/facade-oracle.json")).expect("facade-oracle.json"))
}

fn tables() -> &'static Value {
    &oracle()["tables"]
}

/// Ageing classes (FINISH_AGEING_CLASS / finishAgeingClass), as material flag values.
pub const AGE_NONE: u32 = 0;
pub const AGE_RENDER: u32 = 1;
pub const AGE_PAINTED: u32 = 2;
pub const AGE_MASONRY: u32 = 3;
pub const AGE_METAL: u32 = 4;
pub const AGE_ROOF: u32 = 5;

/// Material flag bits (draw.wgsl mirrors them).
pub const FLAG_AGE_SHIFT: u32 = 8; // 3 bits: the ageing class
pub const FLAG_DETAIL_SHIFT: u32 = 11; // 5 bits: facade detail finish index + 1
pub const FLAG_KIT_WEATHER: u32 = 1 << 16; // a non-glass kit finish (authored weathering applies)
pub const FLAG_ATLAS: u32 = 1 << 17; // a finish drawn from the scanned facade atlas (two taps)

/// `finishAgeingClass(name)`.
pub fn age_class(name: &str) -> u32 {
    let cls = tables()["finishAgeingClass"][name].as_str().map(|s| s.to_string()).or_else(|| {
        if ["brick", "stone", "concrete", "ashlar"].iter().any(|k| name.contains(k)) {
            Some("masonry".into())
        } else if name.contains("stucco") || name.contains("plaster") {
            Some("render".into())
        } else {
            None
        }
    });
    match cls.as_deref() {
        Some("render") => AGE_RENDER,
        Some("painted") => AGE_PAINTED,
        Some("masonry") => AGE_MASONRY,
        Some("metal") => AGE_METAL,
        Some("roof") => AGE_ROOF,
        _ => AGE_NONE,
    }
}

/// The finishes `FACADE_DETAIL_FINISHES` names, in a fixed order (the WGSL table index).
pub fn detail_finishes() -> Vec<(String, Value)> {
    let mut v: Vec<(String, Value)> =
        tables()["detailFinishes"].as_object().map(|o| o.iter().map(|(k, v)| (k.clone(), v.clone())).collect()).unwrap_or_default();
    v.sort_by(|a, b| a.0.cmp(&b.0));
    v
}

/// Material flags for a kit finish (`name` the base kit material name).
pub fn material_flags(name: &str, glass: bool, atlas: bool) -> u32 {
    if glass {
        return 0;
    }
    let mut f = FLAG_KIT_WEATHER | (age_class(name) << FLAG_AGE_SHIFT);
    if let Some(i) = detail_finishes().iter().position(|(k, _)| k == name) {
        f |= ((i as u32) + 1) << FLAG_DETAIL_SHIFT;
    }
    if atlas {
        f |= FLAG_ATLAS;
    }
    f
}

/// The archetype ageing graph's WGSL constants (AGEING_WEATHERING rows,
/// AGEING_FIXED, AGEING_SURFACE, the literal base-soil scalars, the detail
/// atlas layout and per-finish spec), generated from the JS tables.
pub fn facade_constants_wgsl() -> String {
    let t = tables();
    let f = |v: f64| format!("{v:.6}");
    let mut s = String::from("\n// generated by facade.rs facade_constants_wgsl (data/facade-oracle.json, the JS tables)\n");
    let w = &t["ageingWeathering"];
    for (k, name) in [
        ("sootStrength", "AW_SOOT_STRENGTH"),
        ("sootHeight", "AW_SOOT_HEIGHT"),
        ("streakStrength", "AW_STREAK_STRENGTH"),
        ("streakDrop", "AW_STREAK_DROP"),
        ("bandStrength", "AW_BAND_STRENGTH"),
        ("bandDrop", "AW_BAND_DROP"),
        ("grimeStrength", "AW_GRIME_STRENGTH"),
        ("roughnessGain", "AW_ROUGHNESS_GAIN"),
        ("ghostStrength", "AW_GHOST_STRENGTH"),
        ("mottlePainted", "AW_MOTTLE_PAINTED"),
        ("mottleMasonry", "AW_MOTTLE_MASONRY"),
        ("mottleSheen", "AW_MOTTLE_SHEEN"),
        ("paintFade", "AW_PAINT_FADE"),
        ("rust", "AW_RUST"),
    ] {
        let row = &w[k];
        // driver: 0 wear, 1 paint, 2 max(wear, paint)
        let drv = match row["driver"].as_str() {
            Some("W") => 0,
            Some("P") => 1,
            _ => 2,
        };
        s.push_str(&format!("const {name}: vec3<f32> = vec3<f32>({}, {}, {drv}.0);\n", f(row["base"].as_f64().unwrap()), f(row["perUnit"].as_f64().unwrap())));
    }
    let fx = &t["ageingFixed"];
    for (k, name) in [("grimeMetres", "AF_GRIME_M"), ("patchMetres", "AF_PATCH_M"), ("patchTop", "AF_PATCH_TOP"), ("columnMetres", "AF_COLUMN_M")] {
        s.push_str(&format!("const {name}: f32 = {};\n", f(fx[k].as_f64().unwrap())));
    }
    let su = &t["ageingSurface"];
    for (k, name) in [
        ("splashTop", "AS_SPLASH_TOP"),
        ("splashTopWear", "AS_SPLASH_TOP_WEAR"),
        ("splashDark", "AS_SPLASH_DARK"),
        ("splashDarkWear", "AS_SPLASH_DARK_WEAR"),
        ("saltReach", "AS_SALT_REACH"),
        ("saltStrength", "AS_SALT_STRENGTH"),
    ] {
        s.push_str(&format!("const {name}: f32 = {};\n", f(su[k].as_f64().unwrap())));
    }
    let lit = &t["ageingLiteral"];
    for (k, name) in [
        ("baseSoilStrength", "AL_BASE_SOIL_STRENGTH"),
        ("baseSoilTop", "AL_BASE_SOIL_TOP"),
        ("baseSoilBottom", "AL_BASE_SOIL_BOTTOM"),
        ("baseSoilDampStrength", "AL_DAMP_STRENGTH"),
        ("baseSoilDampTop", "AL_DAMP_TOP"),
    ] {
        s.push_str(&format!("const {name}: f32 = {};\n", f(lit[k].as_f64().unwrap())));
    }
    // The ageing structure has damp only when the literal damp line is set
    // (WEATHERING_DEFAULTS.base.dampLineM > 0).
    let damp = t["weatheringDefaults"]["base"]["dampLineM"].as_f64().unwrap_or(0.0) > 0.0;
    s.push_str(&format!("const AL_DAMP_ON: bool = {damp};\n"));
    s.push_str(&format!("const AGE_BANDS: u32 = {}u;\n", t["ageingSettings"]["bands"].as_u64().unwrap_or(6).min(12)));
    s.push_str(&format!("const AGE_GHOSTS: bool = {};\n", t["ageingSettings"]["ghosts"].as_bool().unwrap_or(true)));
    s.push_str(&format!("const AGE_DETAIL: bool = {};\n", t["ageingSettings"]["detail"].as_bool().unwrap_or(true)));
    let pr = crate::probe::constants();
    s.push_str(&format!(
        "const FA_PROBE_LOG2: f32 = {};\nconst FA_PROBE_MAXLOD: f32 = {}.0;\nconst FA_CANYON_M: f32 = {};\nconst FA_GLAZING_FLOOR: f32 = {};\n",
        f((pr.face_size as f64).log2()),
        crate::probe::MIPS - 1,
        f(pr.canyon_m as f64),
        f(pr.glazing_floor as f64)
    ));
    let a = &t["detailAtlas"];
    s.push_str(&format!(
        "const FD_COLUMNS: f32 = {}.0;\nconst FD_ROWS: f32 = {}.0;\nconst FD_CELL_PX: f32 = {}.0;\nconst FD_PAD_PX: f32 = {}.0;\n",
        a["columns"].as_u64().unwrap(),
        a["rows"].as_u64().unwrap(),
        a["cellPx"].as_u64().unwrap(),
        a["padPx"].as_u64().unwrap()
    ));
    let fins = detail_finishes();
    let n = fins.len().max(1);
    let row = |v: &Value| {
        format!(
            "vec4<f32>({}, {}, {}, {})",
            f(v["cell"].as_f64().unwrap_or(0.0)),
            f(v["tileMetres"].as_f64().unwrap_or(1.0)),
            f(v["normal"].as_f64().unwrap_or(1.0)),
            f(v["cavity"].as_f64().unwrap_or(0.0))
        )
    };
    let row2 = |v: &Value| format!("vec2<f32>({}, {})", f(v["ao"].as_f64().unwrap_or(0.0)), if v["replaceNormal"].as_bool().unwrap_or(false) { "1.0" } else { "0.0" });
    s.push_str(&format!("const FD_SPEC: array<vec4<f32>, {n}> = array<vec4<f32>, {n}>({});\n", fins.iter().map(|(_, v)| row(v)).collect::<Vec<_>>().join(", ")));
    s.push_str(&format!("const FD_SPEC2: array<vec2<f32>, {n}> = array<vec2<f32>, {n}>({});\n", fins.iter().map(|(_, v)| row2(v)).collect::<Vec<_>>().join(", ")));
    // (`--facade-patina`) the finishes cast in units (precast and civic concrete, cast stone): bit (index + 1) of the detail finish
    let panels = fins.iter().enumerate().filter(|(_, (k, _))| PANEL_FINISHES.contains(&k.as_str())).fold(0u32, |m, (i, _)| m | (1 << (i + 1)));
    s.push_str(&format!("const FP_PANEL_FINISHES: u32 = {panels}u;\n"));
    // (`--drip-grime`) the patina's grime field at its mean where the run-off draws its own drip paths
    s.push_str(&format!("const FP_DRIP_GRIME: bool = {};\n", drip_grime_from_args()));
    s
}

/// (`--facade-patina`) The kit finishes cast as units apart (a precast panel, a cast-stone block),
/// each its own mix and cure, so a facade of them is a little patchy unit by unit (facade_age.wgsl `fw_apply`).
pub const PANEL_FINISHES: [&str; 3] = ["concrete-precast", "civic-concrete", "cast-stone"];

/// JS `Math.round`.
fn js_round(v: f64) -> f64 {
    (v + 0.5).floor()
}

/// The weathering object blender/runtime.js builds for a Blender building:
/// `{ baseY: round(baseY * 2) / 2, origin: [round(cx), round(cz)], bands:
/// levels[1..] at round((y + baseY) * 4) / 4 (12 at most), ...data.weathering }`
/// (`data.weathering === false` opts out: None). `centre` is the footprint
/// frame's centre in the authoring frame (z north).
pub fn authored_weathering(levels: &[f64], over: &Value, base_y: f64, centre: [f64; 2]) -> Option<Value> {
    if over.as_bool() == Some(false) {
        return None;
    }
    let mut o = serde_json::Map::new();
    o.insert("baseY".into(), Value::from(js_round(base_y * 2.0) / 2.0));
    o.insert("origin".into(), Value::from(vec![js_round(centre[0]), js_round(centre[1])]));
    let bands: Vec<f64> = levels.iter().skip(1).map(|y| js_round((y + base_y) * 4.0) / 4.0).take(12).collect();
    o.insert("bands".into(), Value::from(bands));
    if let Some(m) = over.as_object() {
        for (k, v) in m {
            o.insert(k.clone(), v.clone());
        }
    }
    Some(Value::Object(o))
}

/// `weatheringLiteralScalars(params)` (kit/materials.js `weatheringScalars` of
/// `resolveWeathering`) for the nested parameter forms the Blender modules
/// use (soot, streak, grime, patches, base, blocks strength, bands, baseY,
/// origin, axis, roughnessGain, bandStrength, bandDrop), plus the structure
/// flags of `sharedWeatheringPlan` (axis wall, patches, mottle, base, damp).
pub fn weathering_scalars(p: &Value) -> (BTreeMap<String, f64>, u32) {
    let d = &tables()["weatheringDefaults"];
    let num = |v: &Value| v.as_f64();
    let get = |group: &str, key: &str| -> f64 { num(&p[group][key]).or(num(&d[group][key])).unwrap_or(0.0) };
    let top = |key: &str| -> f64 { num(&p[key]).or(num(&d[key])).unwrap_or(0.0) };
    let base_y = num(&p["baseY"]).unwrap_or(0.0);
    let origin = [num(&p["origin"][0]).unwrap_or(0.0), num(&p["origin"][1]).unwrap_or(0.0)];
    let patches_strength = get("patches", "strength");
    let patches_metres = get("patches", "metres");
    let big = (if patches_metres > 0.0 { patches_metres } else { 1.3 }).max(0.2);
    let small = big * 0.61;
    let soil_strength = get("base", "strength");
    let soil_height = get("base", "height");
    let damp_share = get("base", "dampShare");
    let damp_line = get("base", "dampLineM");
    let blocks_strength = get("blocks", "strength");
    let grime_m = get("grime", "metres");
    let mut s = BTreeMap::new();
    let mut put = |k: &str, v: f64| {
        s.insert(k.to_string(), v);
    };
    put("baseY", base_y);
    put("originX", origin[0]);
    put("originZ", origin[1]);
    put("patchSeed", get("patches", "seed"));
    put("baseSoilStrength", soil_strength);
    put("baseSoilTop", base_y + (if soil_height != 0.0 { soil_height } else { 0.5 }).max(0.05));
    put("baseSoilBottom", base_y);
    put("baseSoilDampStrength", soil_strength * (if damp_share != 0.0 { damp_share } else { 0.5 }).clamp(0.0, 1.0));
    put("baseSoilDampTop", base_y + damp_line.max(0.01));
    put("columnMetres", get("streak", "columnMetres"));
    put("sootStrength", get("soot", "strength"));
    put("sootTop", base_y + get("soot", "height"));
    put("roughnessGain", top("roughnessGain"));
    put("grimeStrength", get("grime", "strength"));
    put("grimeAX", grime_m);
    put("grimeAY", grime_m * 1.31);
    put("grimeBX", grime_m * 1.73);
    put("grimeBY", grime_m * 2.11);
    put("streakDrop", get("streak", "drop"));
    put("streakStrength", get("streak", "strength"));
    put("bandStrength", top("bandStrength"));
    put("bandDrop", top("bandDrop"));
    put("ceiling", 1.0 + patches_strength.max(0.0) + blocks_strength.max(0.0));
    put("patchLight", patches_strength);
    put("patchDark", patches_strength * 0.85);
    put("patchBig", big);
    put("patchBigY", big * 0.78);
    put("patchSmall", small);
    put("patchSmallY", small * 0.86);
    put("patchReachTop", base_y + get("patches", "top") + 0.6);
    put("patchReachBottom", base_y + get("patches", "top") - 1.4);
    let mottle = get("patches", "mottle");
    put("mottle", mottle);
    put("mottleSheen", get("patches", "mottleSheenDelta"));
    put("mottleAX", big * 0.7);
    put("mottleAY", big * 0.7 * 0.82);
    put("mottleBX", big * 1.6);
    put("mottleBY", big * 1.6 * 0.9);
    let bands: Vec<f64> = p["bands"].as_array().map(|a| a.iter().filter_map(|v| v.as_f64()).take(12).collect()).unwrap_or_default();
    for i in 0..12 {
        put(&format!("band{i}"), bands.get(i).copied().unwrap_or(-1e5));
    }
    let mut flags = 0u32;
    if p["axis"].as_str() == Some("wall") {
        flags |= 1;
    }
    if patches_strength > 0.0 {
        flags |= 2;
    }
    if mottle > 0.0 {
        flags |= 4;
    }
    if soil_strength > 0.0 {
        flags |= 8;
        if damp_line > 0.0 {
            flags |= 16;
        }
    }
    (s, flags)
}

/// WEATHERING_SCALAR_KEYS without the bands, in the JS order (the GPU record layout).
pub const SCALAR_KEYS: [&str; 37] = [
    "baseY", "originX", "originZ", "patchSeed", "columnMetres", "sootStrength", "sootTop", "roughnessGain", "grimeStrength", "grimeAX",
    "grimeAY", "grimeBX", "grimeBY", "streakDrop", "streakStrength", "bandStrength", "bandDrop", "ceiling", "patchLight", "patchDark",
    "patchBig", "patchBigY", "patchSmall", "patchSmallY", "patchReachTop", "patchReachBottom", "mottle", "mottleSheen", "mottleAX",
    "mottleAY", "mottleBX", "mottleBY", "baseSoilStrength", "baseSoilTop", "baseSoilBottom", "baseSoilDampStrength", "baseSoilDampTop",
];

/// One authored building's GPU weathering record: the 37 scalars, the
/// structure flags at [37] (1 wall axis, 2 patches, 4 mottle, 8 base soil,
/// 16 damp, 32 on), the 12 bands at [38..50]. All zero = no weathering.
pub type WeatherRecord = [[f32; 4]; 13];

pub fn weather_record(p: Option<&Value>) -> WeatherRecord {
    let mut r = [[0f32; 4]; 13];
    let Some(p) = p else { return r };
    let (s, flags) = weathering_scalars(p);
    let mut flat = [0f32; 52];
    for (i, k) in SCALAR_KEYS.iter().enumerate() {
        flat[i] = s[*k] as f32;
    }
    flat[37] = (flags | 32) as f32;
    for i in 0..12 {
        flat[38 + i] = s[&format!("band{i}")] as f32;
    }
    for i in 0..13 {
        r[i] = [flat[i * 4], flat[i * 4 + 1], flat[i * 4 + 2], flat[i * 4 + 3]];
    }
    r
}

/// Runtime switches (draw.wgsl reads them from the frame uniform).
pub const RUN_AGE: u32 = 1; // kit archetype ageing and authored weathering
pub const RUN_DETAIL: u32 = 2; // facade-detail-v1 relief and cavity
pub const RUN_ATLAS2: u32 = 4; // the atlas finish's second tap
pub const RUN_PROBE: u32 = 8; // the scene probe as the specular environment (glass and glossy)
/// The probe's measured transfer drives the rig (keyFillBalance at the measured
/// yield) and its irradiance is the diffuse environment. OFF by default: the
/// JS's own frames on disk match the fallback yield, not a street-level
/// measured one (README "Facades", the agents-street numbers).
pub const RUN_PROBE_YIELD: u32 = 16;
/// the room behind kit glazing (rooms.wgsl, night-interiors.js).
pub const RUN_ROOMS: u32 = 32;
/// facade-test (off by default, `--facade-test shader`): the shader-only facade
/// drawn on the near envelope boxes (draw.wgsl `ft_facade`).
pub const RUN_FACADE_TEST: u32 = 256;
/// moving agents tested against the occlusion pyramid (camera view only).
pub const RUN_AGENT_HZB: u32 = 64;
/// no probe face on a frame with a middle/far cascade refresh or a large upload.
pub const RUN_PROBE_DEFER: u32 = 128;
/// the weathering level (`--grime 1|2`, weathering.wgsl `wx_level`) in two
/// bits of the switches from this shift: no bits (level 0) is the frame as before.
pub const RUN_GRIME_SHIFT: u32 = 9;
pub const RUN_GRIME_MASK: u32 = 3 << RUN_GRIME_SHIFT;

/// The switch bits of a weathering level (0 off, 1 high, 2 hyper; more is 2).
pub fn grime_bits(level: u8) -> u32 {
    (level.min(2) as u32) << RUN_GRIME_SHIFT
}

/// the street-life level (`--street-life 1|2`, street_life.wgsl `sl_level`):
/// litter, graffiti, posters. Two bits from this shift; none (level 0) is the
/// frame as before.
pub const RUN_STREET_LIFE_SHIFT: u32 = 11;
pub const RUN_STREET_LIFE_MASK: u32 = 3 << RUN_STREET_LIFE_SHIFT;

/// The switch bits of a street-life level (0 off, 1 high, 2 hyper; more is 2).
pub fn street_life_bits(level: u8) -> u32 {
    (level.min(2) as u32) << RUN_STREET_LIFE_SHIFT
}

/// The facade pass's GPU resources (bound in group 0 of the city pipelines).
pub struct FacadeGpu {
    /// Per LOD group: a kit building's packed appearance (`archetypeAge`), written with its tile.
    /// After them, which glass each group's windows have (glass_settings.rs).
    pub age_buf: wgpu::Buffer,
    glass: std::sync::Mutex<crate::glass_settings::BuildingGlass>,
    /// (`--tower-glass`) How many of the grids' changes the table's last rows have (tower_glass.rs).
    grids: std::sync::Mutex<usize>,
    /// (`--facade-sun`) ... and which mirrors of the sun, after them (facade_sun.rs).
    mirrors: std::sync::Mutex<crate::facade_sun::Map>,
    /// Per Blender building (the first LOD groups): its weathering record.
    pub weather_buf: wgpu::Buffer,
    pub weather_capacity: u32,
    /// facade-detail-v1 (1 x 1 with alpha 0 until loaded: the detail terms are identity).
    pub detail: std::sync::Mutex<wgpu::Texture>,
    /// The JS detail map's sampling: clamp, trilinear, anisotropy 4.
    pub detail_sampler: wgpu::Sampler,
    pub bytes: u64,
}

pub const WEATHER_RECORD_BYTES: u64 = 13 * 16;

impl FacadeGpu {
    pub fn new(d: &wgpu::Device, q: &wgpu::Queue, group_count: u32, authored_groups: u32) -> Self {
        let group_count = group_count.max(1);
        let age_bytes = u64::from(group_count + crate::glass_settings::tail_rows(group_count) + crate::tower_glass::rows()) * 16;
        let age_buf = d.create_buffer(&wgpu::BufferDescriptor {
            label: Some("facade-ages"),
            size: age_bytes,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let weather_capacity = authored_groups.max(1);
        let weather_buf = d.create_buffer(&wgpu::BufferDescriptor {
            label: Some("facade-weather"),
            size: weather_capacity as u64 * WEATHER_RECORD_BYTES,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let detail = Self::detail_texture(d, q, 1, 1, &[vec![0u8; 4]]);
        let detail_sampler = d.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("facade-detail-sampler"),
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            mipmap_filter: wgpu::MipmapFilterMode::Linear,
            anisotropy_clamp: if eo_assets::cc0::rough_mips() { 16 } else { aniso_clamp(4) },
            ..Default::default()
        });
        let glass = std::sync::Mutex::new(crate::glass_settings::BuildingGlass::new(group_count));
        Self { age_buf, glass, grids: Default::default(), mirrors: Default::default(), weather_buf, weather_capacity, detail: std::sync::Mutex::new(detail), detail_sampler, bytes: age_bytes + weather_capacity as u64 * WEATHER_RECORD_BYTES }
    }

    /// Once a frame: the glass a live setting gave some buildings (`region`: these, else the city's),
    /// and what tower_glass.rs and facade_sun.rs have new, `sun` the direction to it.
    pub(crate) fn update_glass(&self, q: &wgpu::Queue, region: Option<&std::sync::Arc<[crate::glass_settings::Owner]>>, eye: glam::Vec3, sun: glam::Vec3) {
        let write = |row: u64, rows: &[[f32; 4]]| q.write_buffer(&self.age_buf, row * 16, bytemuck::cast_slice(rows));
        let mut glass = self.glass.lock().unwrap();
        match region {
            Some(owners) => glass.region(owners, write),
            None => glass.city(write),
        }
        let first = self.age_buf.size() / 16 - u64::from(crate::tower_glass::rows());
        crate::tower_glass::flush(&mut self.grids.lock().unwrap(), |row, grid| {
            q.write_buffer(&self.age_buf, (first + row) * 16, bytemuck::cast_slice(grid));
        });
        if let Some(rows) = self.mirrors.lock().unwrap().update(eye, sun, region.map(|r| &r[..])) {
            q.write_buffer(&self.age_buf, self.age_buf.size() - 16 * rows.len() as u64, bytemuck::cast_slice(&rows));
        }
    }

    pub fn detail_texture(d: &wgpu::Device, q: &wgpu::Queue, w: u32, h: u32, levels: &[Vec<u8>]) -> wgpu::Texture {
        let tex = d.create_texture(&wgpu::TextureDescriptor {
            label: Some("facade-detail-v1"),
            size: wgpu::Extent3d { width: w, height: h, depth_or_array_layers: 1 },
            mip_level_count: levels.len().max(1) as u32,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8Unorm,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });
        for (l, data) in levels.iter().enumerate() {
            let (lw, lh) = ((w >> l).max(1), (h >> l).max(1));
            q.write_texture(
                wgpu::TexelCopyTextureInfo { texture: &tex, mip_level: l as u32, origin: wgpu::Origin3d::ZERO, aspect: wgpu::TextureAspect::All },
                data,
                wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(lw * 4), rows_per_image: Some(lh) },
                wgpu::Extent3d { width: lw, height: lh, depth_or_array_layers: 1 },
            );
        }
        tex
    }

    /// Write the Blender buildings' weathering records (`records[i]` for LOD group i).
    pub fn write_weather(&self, q: &wgpu::Queue, records: &[WeatherRecord]) {
        let n = records.len().min(self.weather_capacity as usize);
        if n > 0 {
            q.write_buffer(&self.weather_buf, 0, bytemuck::cast_slice(&records[..n]));
        }
    }
}

// ---- the facades track's opt-in switches (read from the command line, as
// `rooms::RoomFixes::from_args` and the far layer's switches are) ----

static PLAY_DEFAULTS: AtomicBool = AtomicBool::new(false);

/// Enable the facades track's switches by default for interactive play (`--play`),
/// while still allowing every `--no-<feature>` kill switch to turn any off.
pub fn set_play_defaults(on: bool) {
    PLAY_DEFAULTS.store(on, Ordering::Relaxed);
}

pub(crate) fn play_default() -> bool {
    PLAY_DEFAULTS.load(Ordering::Relaxed)
}

/// Whether `on` is set on `args`: the last of `on` and `off` given wins; neither, `default`.
/// What the last of `on` and `off` on `args` says; None: neither is given.
pub fn given_switch(args: &[String], on: &str, off: &str) -> Option<bool> {
    args.iter().rev().find(|a| *a == on || *a == off).map(|a| a == on)
}

pub(crate) fn last_switch_default(args: &[String], on: &str, off: &str, default: bool) -> bool {
    given_switch(args, on, off).unwrap_or(default)
}

/// Whether `on` is set on `args`: the last of `on` and `off` given wins; neither, off.
pub fn last_switch(args: &[String], on: &str, off: &str) -> bool {
    last_switch_default(args, on, off, false)
}

/// `--facade-glass` (`--no-facade-glass`; off by default): the kit glazing
/// drawn as a two-surface dielectric pane over its room (opaque, F0 0.04 a
/// surface, Schlick; each pane bowed and tilted on its own), with the rooms'
/// office depth, lit ceilings and window coverings (draw.wgsl, rooms.wgsl
/// behind `SF_FACADE_GLASS`). Off, the code is compiled out and the frame is
/// as before.
pub fn glass_from_args() -> bool {
    let args: Vec<String> = std::env::args().collect();
    last_switch_default(&args, "--facade-glass", "--no-facade-glass", play_default())
}

static FAR_FACADES_DEFAULT: AtomicBool = AtomicBool::new(false);

/// Set stored settings default for `--far-facades` (startup only, before pipelines build).
pub fn set_far_facades(on: bool) {
    FAR_FACADES_DEFAULT.store(on, Ordering::Relaxed);
}

/// `--far-facades` (`--no-far-facades`; off by default): the far layer's
/// facades and roofs (hlod_draw.wgsl behind `SF_FAR_FACADES`). Off, the code
/// is compiled out and the frame is as before. Remains opt-in even in play mode
/// because combining it with `--quality high` aborts Apple Metal's shader compiler
/// on `hlod-draw` (`XPC_ERROR_CONNECTION_INTERRUPTED`).
pub fn far_from_args() -> bool {
    far_in(&std::env::args().collect::<Vec<_>>())
}

/// Apply explicit far-layer switches over the user's stored preference.
pub fn far_in(args: &[String]) -> bool {
    last_switch_default(args, "--far-facades", "--no-far-facades", FAR_FACADES_DEFAULT.load(Ordering::Relaxed))
}

/// `--facade-weather` (`--no-facade-weather`; off by default): the kit walls'
/// run-off under each window (the near and mid rungs mark the wall pieces
/// below and above a window with their place across it and their distance
/// under the sill above, kit.rs `weather_marks`, cooked into their own cache
/// folder) and the soiled foot of every kit wall (draw.wgsl, facade_age.wgsl
/// `fw_apply` behind `SF_FACADE_WEATHER`). Off, the code is compiled out, the
/// kit packs and their cache key are as before and the frame is as before.
pub fn weather_from_args() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let args: Vec<String> = std::env::args().collect();
        last_switch_default(&args, "--facade-weather", "--no-facade-weather", play_default())
    })
}

/// `--canyon-glass` (`--no-canyon-glass`; off by default): the kit glass
/// reflects the street canyon it stands in, not the street-level probe's
/// lower street: the sky over the opposite roofline, the opposite facades
/// (sunlit or shaded by the shadow maps, lit by the ambient volume there,
/// with their storeys of windows and lit rooms by night) and the street, the
/// canyon's width and roofline taken from the ambient volume (rooms.wgsl
/// `cg_canyon`, look_light.wgsl behind `SF_CANYON_GLASS`). Off, the code is
/// compiled out and the frame is as before.
pub fn canyon_from_args() -> bool {
    let args: Vec<String> = std::env::args().collect();
    last_switch_default(&args, "--canyon-glass", "--no-canyon-glass", play_default())
}

/// `--far-relief` (`--no-far-relief`; off by default): the far layer's
/// construction depth. A district's flat roof sits under its parapet: the
/// parapet's cap and its inner faces where the eye sees them, and the shade
/// it casts down the roof from the key light (the district mesh's roof ring
/// carries its place in the footprint's oriented box, hlod_district.rs
/// `roof_frame_words`, cooked into its own district files); the plain
/// prism's stone front (with `--far-facades`) casts the sun's shadow from its
/// cornice, belt courses, sills and pilasters, its arcade is deep, its bays
/// grouped under pavilions (hlod_draw.wgsl behind `SF_FAR_RELIEF`). Compiled
/// in only with the switch (no runtime gate); off, the code is compiled out,
/// the district files and the frame are as before.
pub fn far_relief_from_args() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let args: Vec<String> = std::env::args().collect();
        last_switch(&args, "--far-relief", "--no-far-relief")
    })
}

/// `--facade-patina` (`--no-facade-patina`; off by default): the kit walls'
/// ageing laid on the building rather than on a lattice of blocks. The
/// ageing graph's soot, grime, overpaint ghosts and mottle are drawn on a
/// slowly warped field turned off the wall's axes (one lattice thresholded
/// reads as soft rectangles); the paint fades by its exposure (high on a
/// south or west wall); the scanned stain columns under the sills give way
/// to the run-off of each window (`--facade-weather`), which gains the
/// sill's broad wash under the window and the parapet's run-off down from
/// the roofline; metal rusts in its grooves, along its foot and in streaks
/// from its fixings (facade_age.wgsl, cc0.wgsl behind `SF_FACADE_PATINA`).
/// Compiled in only with the switch (no runtime gate); off, the code is
/// compiled out and the frame is as before.
pub fn patina_from_args() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let args: Vec<String> = std::env::args().collect();
        last_switch_default(&args, "--facade-patina", "--no-facade-patina", play_default())
    })
}

/// `--drip-grime` (`--no-drip-grime`; off by default, on in the play look with
/// the facades' defaults; it acts with `--facade-patina` and `--facade-weather`):
/// the kit walls' rain-carried grime only where the water runs. The patina's
/// grime field (two value noises stretched upright, on the wall's slow warp,
/// thresholded) drew meandering dark bands down every wall and pier, like wood
/// grain or marble, with no source above them; with the window run-off and the
/// parapet's streaks and plumes drawn on their own drip paths (`fw_apply`), the
/// field gives way to its mean (`FP_GRIME_MEAN`), so the wall's mean tone is kept
/// and its streaks are the ones that hang from a sill, a sill's ends or the
/// coping. Compiled in as a constant (`FP_DRIP_GRIME`); off, the branch is dead
/// and the frame is as before.
pub fn drip_grime_from_args() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let args: Vec<String> = std::env::args().collect();
        last_switch_default(&args, "--drip-grime", "--no-drip-grime", play_default())
    })
}

/// `--window-depth` (`--no-window-depth`; off by default): the reveal round
/// every kit pane. Each glass face of a kit window carries how deep it stands
/// in its reveal, behind its jambs and behind its head and sill (kit.rs
/// `glass_depths`: the normal's y byte, 4 bits an axis), and on the near rung
/// a ribbon behind piers and floor bands is cut into the openings they leave
/// (kit.rs `split_ribbons`), all cooked into its own kit cache folder. The
/// pane is shaded as glass in a hole in a wall: the sun reaches it only past
/// the jambs and the head (their hard-edged shadows across the pane and the
/// blinds behind it), the sky reaches the room behind it less near the
/// reveal, and it reflects the reveal (the head's soffit, the jambs, the
/// sill) where its reflected ray meets them before it clears the opening
/// (draw.wgsl, rooms.wgsl `wd_pane` behind `SF_WINDOW_DEPTH`; the key light's
/// share through look_light.wgsl `fr_sun_vis`). Compiled in only with the
/// switch (no runtime gate); off, the code is compiled out, the kit packs and
/// their cache key are as before and the frame is as before.
pub fn window_depth_from_args() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let args: Vec<String> = std::env::args().collect();
        last_switch_default(&args, "--window-depth", "--no-window-depth", play_default())
    })
}

/// `--far-city` (`--no-far-city`; off by default, also in the play look): the far
/// city's canyons and lit storeys. The far layer's roofs are rastered at load into a
/// height field over the city (hlod.rs `FC_*`, from each district's own meshes);
/// the far walls and roofs (cells and districts) read it for the sky their street
/// canyon leaves them, darker toward the foot of a wall, and for the shade the
/// roofs between them and the sun cast; a low building's lit windows by night
/// come in households along its storeys, each its own lamp and level; the play
/// camera's far plane reaches `camera::FAR_CITY_FAR_M` (hlod_draw.wgsl,
/// look_light.wgsl behind `SF_FAR_CITY`). Compiled in only with the switch (no
/// runtime gate); off, the code is compiled out, no field is made and the frame
/// is as before.
pub fn far_city_from_args() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let args: Vec<String> = std::env::args().collect();
        last_switch(&args, "--far-city", "--no-far-city")
    })
}

/// The facades track's runtime bits in the frame switches (`fa_run()`), high
/// enough to stay clear of the others: with a feature's code compiled in
/// (`ShaderFeatures`) it draws only with its bit set, so a renderer with every
/// feature compiled in (`ShaderFeatures::ALL`, the renderer's tests) and the
/// switch off draws the frame as before.
pub const RUN_FACADE_GLASS: u32 = 1 << 20;
pub const RUN_FAR_FACADES: u32 = 1 << 21;
pub const RUN_FACADE_WEATHER: u32 = 1 << 22;
/// (the last bit an f32 carries exactly, 2^23)
pub const RUN_CANYON_GLASS: u32 = 1 << 23;

/// `RUN_FACADE_GLASS`, `RUN_FAR_FACADES`, `RUN_FACADE_WEATHER` and `RUN_CANYON_GLASS` as the command line sets them (read once).
pub fn track_run_bits() -> u32 {
    static BITS: OnceLock<u32> = OnceLock::new();
    *BITS.get_or_init(|| {
        let glass = if glass_from_args() { RUN_FACADE_GLASS } else { 0 };
        let far = if far_from_args() { RUN_FAR_FACADES } else { 0 };
        let weather = if weather_from_args() { RUN_FACADE_WEATHER } else { 0 };
        let canyon = if canyon_from_args() { RUN_CANYON_GLASS } else { 0 };
        glass | far | weather | canyon
    })
}

#[cfg(test)]
mod switch_tests {
    use super::last_switch;

    #[test]
    fn the_last_of_a_switch_and_its_no_form_wins() {
        let a = |v: &[&str]| v.iter().map(|s| s.to_string()).collect::<Vec<_>>();
        assert!(!last_switch(&a(&[]), "--facade-glass", "--no-facade-glass"), "off by default");
        assert!(last_switch(&a(&["--bench", "--facade-glass"]), "--facade-glass", "--no-facade-glass"));
        assert!(!last_switch(&a(&["--facade-glass", "--no-facade-glass"]), "--facade-glass", "--no-facade-glass"));
        assert!(last_switch(&a(&["--no-facade-glass", "--facade-glass"]), "--facade-glass", "--no-facade-glass"));
        assert!(!last_switch(&a(&["--facade-glassy"]), "--facade-glass", "--no-facade-glass"), "exact names only");
        assert!(super::last_switch_default(&a(&[]), "--facade-glass", "--no-facade-glass", true), "play default turns it on");
        assert!(!super::last_switch_default(&a(&["--no-facade-glass"]), "--facade-glass", "--no-facade-glass", true), "explicit --no-* overrides play default");
    }

    #[test]
    fn the_track_bits_stay_clear_of_the_other_switches_and_exact_in_f32() {
        use super::*;
        let others = RUN_AGE | RUN_DETAIL | RUN_ATLAS2 | RUN_PROBE | RUN_PROBE_YIELD | RUN_ROOMS | RUN_FACADE_TEST | RUN_AGENT_HZB | RUN_PROBE_DEFER | RUN_GRIME_MASK | RUN_STREET_LIFE_MASK;
        for b in [RUN_FACADE_GLASS, RUN_FAR_FACADES, RUN_FACADE_WEATHER, RUN_CANYON_GLASS] {
            assert_eq!(b & others, 0);
            assert!(b < (1 << 24), "the frame carries the switches in an f32");
            assert_eq!((b as f32) as u32, b, "exact in an f32");
        }
        assert_eq!(RUN_FACADE_GLASS & RUN_FAR_FACADES, 0);
        assert_eq!((RUN_FACADE_GLASS | RUN_FAR_FACADES) & RUN_FACADE_WEATHER, 0);
        assert_eq!((RUN_FACADE_GLASS | RUN_FAR_FACADES | RUN_FACADE_WEATHER) & RUN_CANYON_GLASS, 0);
        // every switch bit together still round-trips through the frame's f32
        let all = others | RUN_FACADE_GLASS | RUN_FAR_FACADES | RUN_FACADE_WEATHER | RUN_CANYON_GLASS;
        assert_eq!((all as f32) as u32, all);
    }

    #[test]
    fn aniso_16x_clamp_preserves_legacy_when_off_and_upgrades_to_16_when_on() {
        use super::{ANISO_16X_CLAMP, aniso_16x_enabled, aniso_clamp, with_aniso_16x};
        assert_eq!(ANISO_16X_CLAMP, 16);
        let before = aniso_16x_enabled();
        with_aniso_16x(false, || {
            assert!(!aniso_16x_enabled());
            assert_eq!(aniso_clamp(4), 4);
            assert_eq!(aniso_clamp(8), 8);
            with_aniso_16x(true, || {
                assert!(aniso_16x_enabled());
                assert_eq!(aniso_clamp(4), 16);
                assert_eq!(aniso_clamp(8), 16);
            });
            assert!(!aniso_16x_enabled());
            assert_eq!(aniso_clamp(4), 4);
            assert_eq!(aniso_clamp(8), 8);
        });
        assert_eq!(aniso_16x_enabled(), before);
    }

    #[test]
    fn procedural_aa_analytic_helpers_are_sharp_near_and_converge_to_exact_mean_past_nyquist() {
        fn smoothstep(e0: f32, e1: f32, x: f32) -> f32 {
            let t = ((x - e0) / (e1 - e0)).clamp(0.0, 1.0);
            t * t * (3.0 - 2.0 * t)
        }
        fn fract(x: f32) -> f32 {
            x - x.floor()
        }
        fn aa_smooth_step(edge: f32, x: f32, fw: f32) -> f32 {
            ((x - edge) / fw.max(1e-4) + 0.5).clamp(0.0, 1.0)
        }
        fn aa_filtered_stripe(coord: f32, duty: f32, fw: f32) -> f32 {
            let d = duty.clamp(0.0, 1.0);
            if d <= 0.0 {
                return 0.0;
            }
            if d >= 1.0 {
                return 1.0;
            }
            let w = fw.max(1e-4);
            let u = fract(coord);
            let x0 = u - 0.5 * w;
            let x1 = u + 0.5 * w;
            let i0 = x0.floor() * d + fract(x0).min(d);
            let i1 = x1.floor() * d + fract(x1).min(d);
            let box_avg = ((i1 - i0) / w).clamp(0.0, 1.0);
            let s = smoothstep(0.75, 1.5, w);
            box_avg * (1.0 - s) + d * s
        }
        fn aa_filtered_line(coord: f32, line_w: f32, fw: f32) -> f32 {
            let d = line_w.clamp(0.0, 1.0);
            aa_filtered_stripe(coord + 0.5 * d, d, fw)
        }
        fn aa_filtered_grid(cx: f32, cy: f32, wx: f32, wy: f32, fwx: f32, fwy: f32) -> f32 {
            let lx = aa_filtered_line(cx, wx, fwx);
            let ly = aa_filtered_line(cy, wy, fwy);
            lx + ly - lx * ly
        }
        fn aa_filtered_sin(phase: f32, fw_phase: f32) -> f32 {
            let fw = fw_phase.clamp(0.0, 32.0);
            phase.sin() * (-0.125 * fw * fw).exp()
        }

        // 1. aa_smooth_step: sharp at small fw, 0.5 at edge, exact box span [0, 1].
        assert_eq!(aa_smooth_step(0.5, 0.49, 1e-3), 0.0);
        assert_eq!(aa_smooth_step(0.5, 0.51, 1e-3), 1.0);
        assert!((aa_smooth_step(0.5, 0.5, 0.25) - 0.5).abs() < 1e-6);
        let subpx_span = aa_smooth_step(0.0, 0.5, 2.0) - aa_smooth_step(1.0, 0.5, 2.0);
        assert!((subpx_span - 0.5).abs() < 1e-6, "sub-pixel stripe integrates to 1/fw");

        // 2. aa_filtered_stripe: sharp near, DC-conserving at all fw, exact duty past Nyquist.
        assert!((aa_filtered_stripe(0.15, 0.30, 1e-3) - 1.0).abs() < 1e-4);
        assert!(aa_filtered_stripe(0.65, 0.30, 1e-3).abs() < 1e-4);
        assert_eq!(aa_filtered_stripe(0.25, 0.0, 0.1), 0.0);
        assert_eq!(aa_filtered_stripe(0.25, 1.0, 0.1), 1.0);
        for duty in [0.05_f32, 0.22, 0.50, 0.80] {
            for fw in [0.01_f32, 0.25, 0.6, 1.0, 1.5, 4.0] {
                let n = 1000;
                let mean: f32 = (0..n).map(|i| aa_filtered_stripe(i as f32 / n as f32, duty, fw)).sum::<f32>() / n as f32;
                assert!((mean - duty).abs() < 2e-3, "DC conservation duty={duty} fw={fw}: mean={mean}");
            }
            for coord in [0.0_f32, 0.17, 0.5, 0.89, 5000.37, -123.45] {
                let far = aa_filtered_stripe(coord, duty, 1.5);
                assert!((far - duty).abs() < 1e-6, "exact Nyquist mean duty={duty} coord={coord}: {far}");
            }
        }

        // 3. aa_filtered_line: centered on integers, exact width past Nyquist.
        assert!((aa_filtered_line(0.0, 0.10, 1e-3) - 1.0).abs() < 1e-4);
        assert!((aa_filtered_line(3.0, 0.10, 1e-3) - 1.0).abs() < 1e-4);
        assert!((aa_filtered_line(-2.0, 0.10, 1e-3) - 1.0).abs() < 1e-4);
        assert!(aa_filtered_line(0.5, 0.10, 1e-3).abs() < 1e-4);
        assert!((aa_filtered_line(4321.13, 0.08, 2.0) - 0.08).abs() < 1e-6);

        // 4. aa_filtered_grid: sharp on grid lines, anisotropic grazing preserves perpendicular line,
        //    converges to exact 2D area union `wx + wy - wx * wy` past Nyquist.
        assert!((aa_filtered_grid(0.0, 0.5, 0.05, 0.05, 1e-3, 1e-3) - 1.0).abs() < 1e-4);
        assert!((aa_filtered_grid(0.5, 0.0, 0.05, 0.05, 1e-3, 1e-3) - 1.0).abs() < 1e-4);
        assert!(aa_filtered_grid(0.5, 0.5, 0.05, 0.05, 1e-3, 1e-3).abs() < 1e-4);
        // Grazing along X (fwx = 2.0) while Y remains sharp (fwy = 1e-3):
        assert!((aa_filtered_grid(0.37, 0.5, 0.06, 0.04, 2.0, 1e-3) - 0.06).abs() < 1e-4);
        assert!((aa_filtered_grid(0.37, 0.0, 0.06, 0.04, 2.0, 1e-3) - 1.0).abs() < 1e-4);
        // Both axes past Nyquist:
        let (wx, wy) = (0.06_f32, 0.04_f32);
        let expected_2d = wx + wy - wx * wy;
        assert!((aa_filtered_grid(0.23, 0.71, wx, wy, 2.0, 2.0) - expected_2d).abs() < 1e-6);

        // 5. aa_filtered_sin: matches sin near, damps cleanly past Nyquist, finite even at huge fw.
        let ph = 1.23_f32;
        assert!((aa_filtered_sin(ph, 1e-3) - ph.sin()).abs() < 1e-5);
        assert!(aa_filtered_sin(ph, std::f32::consts::TAU).abs() < 0.01);
        let huge = aa_filtered_sin(ph, 1e9);
        assert!(huge.is_finite() && huge.abs() < 1e-10);
    }

    #[test]
    fn procedural_aa_validates_all_touched_shaders_in_naga_and_msl_on_and_off() {
        use crate::look::{AAA_ALL, STREETSCAPE_LOOK, ShaderFeatures, with_shader_features};

        let validate_msl = |name: &str, src: &str| {
            let module = wgpu::naga::front::wgsl::parse_str(src)
                .unwrap_or_else(|e| panic!("{name}: {}", e.emit_to_string(src)));
            let info = wgpu::naga::valid::Validator::new(
                wgpu::naga::valid::ValidationFlags::all(),
                wgpu::naga::valid::Capabilities::all(),
            )
            .validate(&module)
            .unwrap_or_else(|e| panic!("{name}: {e:?}"));
            #[cfg(target_os = "macos")]
            {
                let opts = wgpu::naga::back::msl::Options { lang_version: (2, 4), ..Default::default() };
                wgpu::naga::back::msl::write_string(
                    &module,
                    &info,
                    &opts,
                    &wgpu::naga::back::msl::PipelineOptions::default(),
                )
                .unwrap_or_else(|e| panic!("{name} (msl): {e:?}"));
            }
            #[cfg(not(target_os = "macos"))]
            let _ = info;
        };

        // Workspace-isolated directive resolver: rewrites `PROCEDURAL_AA` / `PROCEDURAL_AA_ALL`
        // tokens to enabled so all 8 touched WGSL files can be validated with procedural AA ON
        // both before and after `look.rs` wires `ShaderFeatures::procedural_aa`.
        let enable_procaa_directives = |raw: &str| -> String {
            let mut out = String::with_capacity(raw.len());
            let mut skip_neg = false;
            for line in raw.split_inclusive('\n') {
                let trim = line.trim();
                if let Some(rest) = trim.strip_prefix("// sf:") {
                    skip_neg = false;
                    if rest == "PROCEDURAL_AA+" || rest == "PROCEDURAL_AA_ALL+" {
                        out.push_str("// sf:end\n");
                        continue;
                    }
                    if rest == "PROCEDURAL_AA-" || rest == "PROCEDURAL_AA_ALL-" {
                        skip_neg = true;
                        continue;
                    }
                    if rest.contains("PROCEDURAL_AA") {
                        let suffix = rest.chars().last().unwrap_or('+');
                        let body = &rest[..rest.len() - 1];
                        let rewritten_arms: Vec<String> = body
                            .split('|')
                            .filter_map(|arm| {
                                let terms: Vec<&str> = arm.split('&').collect();
                                if terms.iter().any(|t| *t == "!PROCEDURAL_AA" || *t == "!PROCEDURAL_AA_ALL") {
                                    return None;
                                }
                                let kept: Vec<&str> = terms
                                    .into_iter()
                                    .filter(|t| *t != "PROCEDURAL_AA" && *t != "PROCEDURAL_AA_ALL")
                                    .collect();
                                Some(kept.join("&"))
                            })
                            .collect();
                        if rewritten_arms.is_empty() {
                            skip_neg = true;
                        } else if rewritten_arms.iter().any(|a| a.is_empty()) {
                            out.push_str("// sf:end\n");
                        } else {
                            out.push_str(&format!("// sf:{}{suffix}\n", rewritten_arms.join("|")));
                        }
                        continue;
                    }
                }
                if !skip_neg {
                    out.push_str(line);
                }
            }
            out
        };

        // 1. Default `medium` (`ShaderFeatures::NONE`): every `aa_*` helper & block stripped cleanly.
        crate::optics_pbr::with_enabled(false, || {
            with_shader_features(ShaderFeatures::NONE, || {
                let common = crate::look::look_common_source();
                assert!(!common.contains("fn aa_filtered_stripe"), "look_common omits aa_* on medium");
                let city = crate::look::city_shader_source();
                assert!(!city.contains("aa_filtered_"), "city omits procedural AA on medium");
                assert!(!city.contains("aa_smooth_step"), "city omits aa_smooth_step on medium");
                validate_msl("city-medium-procaa-off", &city);

                let hr = crate::hybrid_rooms::draw_source();
                assert!(!hr.contains("aa_filtered_"), "hybrid_rooms omits procedural AA on medium");
                assert!(!hr.contains("hr_fw_lp"), "hybrid_rooms omits hr_fw_lp on medium");
                validate_msl("hybrid-rooms-medium-procaa-off", &hr);
            });
        });

        // 2. High/Hyper full feature set with procedural AA OFF, then spliced ON across all 8 WGSL files.
        let full_features = ShaderFeatures {
            aaa_buildings: AAA_ALL,
            photoreal: true,
            street: STREETSCAPE_LOOK,
            structure_weather: true,
            station: true,
            taau: true,
            taa_polish: true,
            ..ShaderFeatures::ALL
        };
        crate::optics_pbr::with_enabled(true, || {
            with_shader_features(full_features, || {
                let city_off = crate::look::city_shader_source();
                assert!(!city_off.contains("aa_filtered_"), "city_off omits procedural AA when off");
                validate_msl("city-full-procaa-off", &city_off);

                let mut city_on = city_off.clone();
                let draw_raw = crate::wgsl!("draw.wgsl");
                let draw_tail_idx = draw_raw
                    .find("fn street_surface(")
                    .expect("draw.wgsl contains street_surface");
                let chunks: [(&str, &str); 7] = [
                    ("look_common.wgsl", crate::wgsl!("look_common.wgsl")),
                    ("draw.wgsl", &draw_raw[draw_tail_idx..]),
                    ("far_box.wgsl", crate::wgsl!("far_box.wgsl")),
                    ("facade_age.wgsl", crate::wgsl!("facade_age.wgsl")),
                    ("street_pbr.wgsl", crate::wgsl!("street_pbr.wgsl")),
                    ("weathering.wgsl", crate::wgsl!("weathering.wgsl")),
                    ("structures.wgsl", crate::wgsl!("structures.wgsl")),
                ];
                let select = |name: &str, text: &str| {
                    let src = crate::look::sf_select(text);
                    if name == "look_common.wgsl" {
                        crate::transport::plan().specialize(src)
                    } else {
                        src
                    }
                };
                for (name, raw) in chunks {
                    let off_sel = select(name, raw);
                    let on_sel = select(name, &enable_procaa_directives(raw));
                    assert!(
                        city_on.contains(&off_sel),
                        "{name} sf_select chunk must match composed city_shader_source"
                    );
                    assert_ne!(off_sel, on_sel, "{name} must change when PROCEDURAL_AA is enabled");
                    city_on = city_on.replacen(&off_sel, &on_sel, 1);
                }
                for helper in [
                    "fn aa_smooth_step(",
                    "fn aa_filtered_stripe(",
                    "fn aa_filtered_line(",
                    "fn aa_filtered_grid(",
                    "fn aa_filtered_sin(",
                    "aa_smooth_step(",
                    "aa_filtered_stripe(",
                    "aa_filtered_line(",
                    "aa_filtered_grid(",
                    "aa_filtered_sin(",
                ] {
                    assert!(city_on.contains(helper), "city_on must use {helper}");
                }
                validate_msl("city-full-procaa-on", &city_on);

                // Also validate `hybrid_rooms_draw.wgsl` with `PROCEDURAL_AA_ALL` enabled on top of
                // `props_city_base_source()` with the `look_common.wgsl` helpers enabled.
                let hr_off = crate::hybrid_rooms::draw_source();
                assert!(!hr_off.contains("aa_filtered_"), "hybrid_rooms_off omits procedural AA");
                validate_msl("hybrid-rooms-full-procaa-off", &hr_off);

                let lc_off = select("look_common.wgsl", crate::wgsl!("look_common.wgsl"));
                let lc_on = select("look_common.wgsl", &enable_procaa_directives(crate::wgsl!("look_common.wgsl")));
                let hr_wgsl_off = crate::look::sf_select(crate::wgsl!("hybrid_rooms_draw.wgsl"));
                let hr_wgsl_on = crate::look::sf_select(&enable_procaa_directives(crate::wgsl!("hybrid_rooms_draw.wgsl")));
                assert!(hr_off.contains(&lc_off), "hybrid_rooms contains look_common chunk");
                assert!(hr_off.contains(&hr_wgsl_off), "hybrid_rooms contains hybrid_rooms_draw chunk");
                let hr_on = hr_off.replacen(&lc_off, &lc_on, 1).replacen(&hr_wgsl_off, &hr_wgsl_on, 1);
                assert!(hr_on.contains("hr_fw_lp") && hr_on.contains("aa_filtered_grid("));
                validate_msl("hybrid-rooms-full-procaa-on", &hr_on);
            });
        });
    }
}
