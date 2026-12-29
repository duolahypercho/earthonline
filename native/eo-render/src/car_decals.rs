//! (`--car-decals`, CM9's shader pass of Docs/CAR-MATERIALS-PLAN.md section 6.3) The
//! stickers and marks an SF car carries, in the car shader (car_decals.wgsl): the
//! registration stickers on the rear plate, an old SF permit, a toll tag, a service
//! reminder, clean-air decals, a bumper sticker, and the taxis' and vans' liveries.
//!
//! Off by default. Off, the agents' draw source is unchanged but for comment text
//! (agents_draw.wgsl's CAR_DECALS markers), and group 2's slots 12 to 14 hold 1 x 1
//! stand-ins.
//!
//! On:
//! - the records (eo-agents data/car-decals.json, `records::SHADER_SETS`) set the
//!   shader's constants, as CM2's finishes set theirs (car_records.rs `apply_other`);
//! - group 2's slot 14 holds a table made here from the library: per model, the slots
//!   its body carries stickers in, from its frames (data/car-decal-frames.json, matched
//!   to the body by its finest mesh's bounds), with each sticker's place on the frame
//!   from its record; then the atlas' cells, the fleet's car ages (CM3's car-age.json)
//!   and the digits' layout;
//! - slots 12 and 13 hold the sticker atlas (albedo sRGB, aux linear) from its 2048
//!   level, BC7 with its mips (5.6 MB each). They are made on the GPU at once, clear,
//!   and filled from a thread of their own: read and verify the pinned 4096 PNGs
//!   (`decals::atlas_state`), take them to 2048 (the albedo in linear light), box the
//!   mips and block-compress them, cached in `native/cache/car-decals/` by the PNG's
//!   digest. Until then, and when the atlas is not fetched, no sticker shows.
//!
//! A car's stickers are picked in the shader from its hash and the records' shares;
//! nothing per car is uploaded.

use anyhow::{Context, Result, bail, ensure};
use eo_agents::automotive::decals::{self, AtlasPin, AtlasState};
use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Mutex, mpsc};

static CAR_DECALS: AtomicBool = AtomicBool::new(false);

/// `--car-decals` / `--no-car-decals` (eo-app main.rs, play.rs, net.rs).
pub fn set_car_decals(on: bool) {
    CAR_DECALS.store(on, Ordering::Relaxed);
}

/// The switch: the resident lab's toggle `car_decals` for the side being drawn (`earth_ab
/// --toggle car_decals=1`), else the process's.
pub fn car_decals() -> bool {
    #[cfg(test)]
    if let Some(on) = SCOPED_ON.with(|s| s.get()) {
        return on;
    }
    crate::lab::toggle_bool("car_decals", CAR_DECALS.load(Ordering::Relaxed))
}

#[cfg(test)]
thread_local! {
    /// (tests) The switch on this thread alone.
    pub(crate) static SCOPED_ON: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

/// Whether the atlas and table are made: with the switch, or in the resident lab (whose
/// sides turn it on with the toggle). Without either, group 2 keeps its stand-ins.
fn loads() -> bool {
    CAR_DECALS.load(Ordering::Relaxed) || crate::lab::enabled()
}

static SHOW_ALL: AtomicBool = AtomicBool::new(false);

/// (tests, evidence) Every sticker a body has room for on every car, the plate's stacked
/// and month stickers too, a van's trade livery: the records' shares ignored. Read when
/// the agents' module is made.
pub fn set_show_all(on: bool) {
    SHOW_ALL.store(on, Ordering::Relaxed);
}

/// The table's width in texels (car_decals.wgsl `ag_decal_table`).
const TABLE_WIDTH: u32 = 160;
/// The slots a body can carry stickers in (car_decals.wgsl `AG_DECAL_*` slots).
const SLOTS: usize = 23;
/// The atlas level put on the GPU: 2048 (one step down its 4096 PNGs).
const TOP: usize = 2048;
/// The smallest mip kept: one BC7 block.
const MIN_MIP: usize = 4;
/// The cache's format: bump when the chain's making changes.
const CACHE_VERSION: &str = "bc7-2048-v1";

// the slots' flags (car_decals.wgsl)
const INSIDE: u32 = 1;
const FLAT: u32 = 2;
const TINT: u32 = 4;
/// The stored across axis is longer than a unit vector: the art is condensed along the panel.
const CONDENSED: u32 = 8;
const ON_PAINT: u32 = 16;
const ON_TRIM: u32 = 32;
const ON_GLASS: u32 = 64;
const ON_OTHER: u32 = 128;
const DIGITS_SHIFT: u32 = 8;
// the header's liveries
const IS_TAXI: u32 = 1;
const IS_VAN: u32 = 2;

/// The agents' draw source (agents_draw.wgsl after its own substitutions) with the switch:
/// its markers filled and car_decals.wgsl appended with its constants. Unchanged without it.
pub(crate) fn source(src: String) -> String {
    if !car_decals() {
        return src;
    }
    source_with(src, SHOW_ALL.load(Ordering::Relaxed))
}

/// `source` with the switch on (`all`: `set_show_all`'s view).
fn source_with(src: String, all: bool) -> String {
    source_with_state(src, all, crate::car_wear::active())
}

/// `source_with` with `cm3` saying whether CM3's car state (car_age.wgsl `ag_wear_state`)
/// is compiled into this module (`--car-wear` active): then the marker in car_decals.wgsl
/// takes each car's age and model year from it.
fn source_with_state(src: String, all: bool, cm3: bool) -> String {
    let markers = ["// CAR_DECALS_SURFACE", "rear /* CAR_DECALS_YEAR_BOX */ &&"];
    if let Some(m) = markers.iter().find(|m| !src.contains(*m)) {
        eprintln!("car decals: the agents' source has no `{m}`; no stickers");
        return src;
    }
    let layout = match Layout::of(&decals::atlas().expect("data/car-decals-atlas.json")) {
        Ok(l) => l,
        Err(e) => {
            eprintln!("car decals: {e:#}; no stickers");
            return src;
        }
    };
    let src = src
        .replacen("// CAR_DECALS_SURFACE", "ag_decal_surface(&g, &car, in, cd, ag_is_car && car_on);", 1)
        .replacen("rear /* CAR_DECALS_YEAR_BOX */ &&", "rear && ag_decal_plate(&c, &r, uv, duv, h) &&", 1);
    let mut code = crate::car_records::apply_other("car-decals.json", layout.consts(crate::shader_src::live_wgsl!("car_decals.wgsl")));
    if all {
        code = code.replacen("const AG_DECAL_ALL: bool = false;", "const AG_DECAL_ALL: bool = true;", 1);
    }
    if cm3 {
        let from = "    // CAR_DECAL_STATE\n    return ag_decal_state_drawn(h, snapshot);";
        let to = "    let st = ag_wear_state(a);\n    return vec2<f32>(st.age_years, st.model_year);";
        if code.contains(from) {
            code = code.replacen(from, to, 1);
        } else {
            eprintln!("car decals: car_decals.wgsl has no CM3 state marker; the fleet's age draw stays");
        }
    }
    format!("{src}\n{code}")
}

/// Group 2's slots 12 (the atlas' albedo), 13 (its aux) and 14 (the table), fragment only.
pub(crate) fn layout_entries() -> [wgpu::BindGroupLayoutEntry; 3] {
    let tex = |binding, sample_type| wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::FRAGMENT,
        ty: wgpu::BindingType::Texture { sample_type, view_dimension: wgpu::TextureViewDimension::D2, multisampled: false },
        count: None,
    };
    let filtered = wgpu::TextureSampleType::Float { filterable: true };
    [tex(12, filtered), tex(13, filtered), tex(14, wgpu::TextureSampleType::Uint)]
}

/// Where the shader's cells are in the atlas pin (the runs it indexes into).
struct Layout {
    year0: usize,
    year0_year: i32,
    years: usize,
    month0: usize,
    size: u32,
}

impl Layout {
    fn of(pin: &AtlasPin) -> Result<Self> {
        ensure!(pin.cells.len() <= 64, "{} cells; the table holds 64", pin.cells.len());
        let index = |name: &str| pin.cells.iter().position(|c| c.cell == name).with_context(|| format!("no cell {name}"));
        let years: Vec<(i32, usize)> = pin.cells.iter().enumerate().filter_map(|(i, c)| c.cell.strip_prefix("reg-year-").and_then(|y| y.parse().ok()).map(|y| (y, i))).collect();
        ensure!(!years.is_empty(), "no year sticker cells");
        for (k, &(y, i)) in years.iter().enumerate() {
            ensure!(y == years[0].0 + k as i32 && i == years[0].1 + k, "the year sticker cells are not one run of years");
        }
        let month0 = index("reg-month-jan")?;
        for (k, m) in ["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"].iter().enumerate() {
            ensure!(index(&format!("reg-month-{m}"))? == month0 + k, "the month cells are not jan..dec in a run");
        }
        Ok(Self { year0: years[0].1, year0_year: years[0].0, years: years.len(), month0, size: pin.size })
    }

    /// car_decals.wgsl with the atlas' layout in its constants.
    fn consts(&self, wgsl: &str) -> String {
        let mut s = wgsl.to_owned();
        for (from, to) in [
            ("const AG_DECAL_YEAR0: u32 = 0u;", format!("const AG_DECAL_YEAR0: u32 = {}u;", self.year0)),
            ("const AG_DECAL_YEAR0_YEAR: f32 = 2015.0;", format!("const AG_DECAL_YEAR0_YEAR: f32 = {}.0;", self.year0_year)),
            ("const AG_DECAL_YEARS: u32 = 13u;", format!("const AG_DECAL_YEARS: u32 = {}u;", self.years)),
            ("const AG_DECAL_MONTH0: u32 = 13u;", format!("const AG_DECAL_MONTH0: u32 = {}u;", self.month0)),
            ("const AG_DECAL_ATLAS: f32 = 4096.0;", format!("const AG_DECAL_ATLAS: f32 = {}.0;", self.size)),
        ] {
            assert!(s.contains(from), "car_decals.wgsl declares `{from}`");
            s = s.replacen(from, &to, 1);
        }
        s
    }
}

/// A slot of a body: where its sticker sits and what it may sit on.
struct SlotDef {
    /// The frames it may use, first that suits.
    frames: &'static [&'static str],
    /// The surfaces it needs (`decals::PLACES`' form).
    surfaces: &'static str,
    /// Its first cell, and how many follow it (one per variant).
    cell: &'static str,
    variants: u32,
    /// Its art's scale against the cell's real size.
    scale: f32,
    /// A number's digits (0: a picture).
    digits: u32,
    /// Its centre from the frame's origin, m along across and up (given the art's size).
    offset: fn(&Sizes, [f32; 2]) -> [f32; 2],
    /// Kept inside the body's length (a livery wider than the panel's room).
    clamp: bool,
    /// Made smaller where the frame's panel is smaller than its art (`Frame::size`), the art's
    /// blank border, m, apart: parcel_brands.py's `MARGIN`.
    fit: Option<f32>,
}

/// The records' numbers the slots' places use.
struct Sizes {
    toll_mirror: [f32; 2],
    scheme_h: f32,
    digit_h: f32,
    clean_small: f32,
    trunk_number_scale: f32,
}

const NONE: fn(&Sizes, [f32; 2]) -> [f32; 2] = |_, _| [0.0, 0.0];

/// The slots, in car_decals.wgsl's order (`AG_DECAL_*`).
fn slot_defs() -> [SlotDef; SLOTS] {
    let s = |frames, surfaces, cell, variants| SlotDef { frames, surfaces, cell, variants, scale: 1.0, digits: 0, offset: NONE, clamp: false, fit: None };
    [
        // an SF permit: the rear window's lower left (frames.py steps in from the corner)
        s(&["rear_window_left"], "glass", "permit-a-2019", 4),
        s(&["rear_bumper_left"], "paint|trim|other:VehicleMetalDark", "permit-a-2019", 4),
        // the toll tag beside the mirror toward the passenger (-across), its top under the glass's
        SlotDef { offset: |z, [_, h]| [-z.toll_mirror[0], z.toll_mirror[1] - h / 2.0], ..s(&["windscreen_top"], "glass", "toll-tag", 1) },
        // the reminder cling: its corner at the frame, in from the driver's top corner
        SlotDef { offset: |_, [w, h]| [-w / 2.0, -h / 2.0], ..s(&["windscreen_driver_top"], "glass", "service-reminder", 1) },
        // clean-air decals: the larger two behind the rear wheels, the smaller on the front bumper
        s(&["rear_quarter_left"], "paint|trim", "clean-air-2022", 4),
        s(&["rear_quarter_right"], "paint|trim", "clean-air-2022", 4),
        SlotDef { scale: 0.0, ..s(&["front_bumper_left"], "paint|trim", "clean-air-2022", 4) },
        SlotDef { scale: 0.0, ..s(&["front_bumper_right"], "paint|trim", "clean-air-2022", 4) },
        s(&["rear_bumper_left"], "paint|trim", "bumper-fog-city", 3),
        // a taxi: the words on the rear quarters, the scheme on the doors with its number above
        // it under the front windows (the pair centred on the door), and on the trunk lid (SF Transportation Code 1113(c))
        SlotDef { clamp: true, ..s(&["rear_quarter_left"], "paint", "taxi-words", 1) },
        SlotDef { clamp: true, ..s(&["rear_quarter_right"], "paint", "taxi-words", 1) },
        SlotDef { clamp: true, offset: |z, _| [0.0, -(NUMBER_GAP_M + z.digit_h) / 2.0], ..s(&["door_left"], "paint", "taxi-scheme", 1) },
        SlotDef { clamp: true, offset: |z, _| [0.0, -(NUMBER_GAP_M + z.digit_h) / 2.0], ..s(&["door_right"], "paint", "taxi-scheme", 1) },
        SlotDef { digits: 4, clamp: true, offset: |z, _| [0.0, (z.scheme_h + NUMBER_GAP_M) / 2.0], ..s(&["door_left"], "paint", "digits", 1) },
        SlotDef { digits: 4, clamp: true, offset: |z, _| [0.0, (z.scheme_h + NUMBER_GAP_M) / 2.0], ..s(&["door_right"], "paint", "digits", 1) },
        SlotDef { digits: 4, scale: -1.0, ..s(&["trunk"], "paint", "digits", 1) },
        // a van's trade or delivery livery on its sides
        SlotDef { clamp: true, ..s(&["side_left"], "paint", "trade-plumbing", 2) },
        SlotDef { clamp: true, ..s(&["side_right"], "paint", "trade-plumbing", 2) },
        SlotDef { clamp: true, ..s(&["side_left"], "paint", "delivery-word", 1) },
        SlotDef { clamp: true, ..s(&["side_right"], "paint", "delivery-word", 1) },
        // a parcel brand's (car/livery/parcel-brands): the load space's sides, and the rear door on
        // the car's left; the van's paint picks the variant. A side's lettering is about two fifths
        // of the van's length (36-49 % on real parcel vans in street photos), the rear one about
        // four fifths of its door (72 % there), inside the door's pressed panel
        SlotDef { clamp: true, fit: Some(0.045), ..s(&["cargo_left", "side_left"], "paint", "parcel-sloth-side", 3) },
        SlotDef { clamp: true, fit: Some(0.045), ..s(&["cargo_right", "side_right"], "paint", "parcel-sloth-side", 3) },
        SlotDef { scale: 1.12, fit: Some(0.028), ..s(&["rear_door_left"], "paint", "parcel-sloth-rear", 3) },
    ]
}

/// The gap between a taxi door's scheme and the number above it (estimate, measured in CM9:
/// a layout figure; the code sets the sizes, not the spacing).
const NUMBER_GAP_M: f32 = 0.04;

fn surface_bits(surfaces: &str) -> u32 {
    surfaces
        .split('|')
        .map(|s| match s {
            "paint" => ON_PAINT,
            "trim" => ON_TRIM,
            "glass" => ON_GLASS,
            _ => ON_OTHER,
        })
        .fold(0, |a, b| a | b)
}

fn f(x: f32) -> u32 {
    x.to_bits()
}

fn v3(a: [f32; 3]) -> glam::Vec3 {
    glam::Vec3::from(a)
}

/// The table (car_decals.wgsl `ag_decal_table`): row 0 the cells, the fleet's ages and the
/// digits' layout; row 1 + m model m's slots. Also a note per body left without frames.
pub fn table(lib: &eo_agents::library::Library) -> Result<(Vec<[u32; 4]>, u32, Vec<String>)> {
    let set = decals::records()?;
    let pin = decals::atlas()?;
    pin.check(&set)?;
    let frames = decals::frames()?;
    let rows = lib.models.len() as u32 + 1;
    let mut t = vec![[0u32; 4]; (TABLE_WIDTH * rows) as usize];
    let size = pin.size as f32;
    // row 0: each cell's rectangle (0..1) and its real size (m)
    for (i, c) in pin.cells.iter().enumerate() {
        let [x, y, w, h] = c.rect.map(|v| v as f32);
        t[i] = [f(x / size), f(y / size), f((x + w) / size), f((y + h) / size)];
        t[64 + i] = [f(c.size_mm[0] as f32 / 1000.0), f(c.size_mm[1] as f32 / 1000.0), 0, 0];
    }
    // the fleet's ages (years since first sold) at 64 quantiles, CM3's model years
    let wear = eo_agents::automotive::wear::WearData::compiled()?;
    for (i, a) in fleet_ages(&wear).iter().enumerate() {
        t[128 + i / 4][i % 4] = f(*a);
    }
    let digits = pin.cells.iter().find(|c| c.cell == "digits").context("no digits cell")?;
    let (pitch, first) = (digits.glyph_pitch_mm.context("digits: no pitch")?, digits.first_glyph_mm.context("digits: no first glyph")?);
    t[144] = [f(wear.snapshot_year as f32), f(pitch as f32 / 1000.0), f((first / digits.size_mm[0]) as f32), f((pitch / digits.size_mm[0]) as f32)];

    let num = |id: &str, name: &str| -> Result<f64> { set.get(id).with_context(|| format!("no {id}"))?.all().find(|p| p.1 == name).with_context(|| format!("{id}: no {name}"))?.2.number() };
    let vec2 = |id: &str, name: &str| -> Result<[f32; 2]> {
        let c = set.get(id).with_context(|| format!("no {id}"))?.all().find(|p| p.1 == name).with_context(|| format!("{id}: no {name}"))?.2.value.components()?;
        ensure!(c.len() == 2, "{id}.{name}: two numbers");
        Ok([c[0] as f32, c[1] as f32])
    };
    let cell = |name: &str| pin.cells.iter().position(|c| c.cell == name).with_context(|| format!("no cell {name}"));
    let digit_h = digits.size_mm[1] as f32 / 1000.0;
    let sizes = Sizes {
        toll_mirror: vec2("car/decal/toll-tag", "mirror_offset")?,
        scheme_h: pin.cells[cell("taxi-scheme")?].size_mm[1] as f32 / 1000.0,
        digit_h,
        clean_small: vec2("car/decal/clean-air", "size_small")?[0] / vec2("car/decal/clean-air", "size_large")?[0],
        // the trunk's number at least its length (1113(c)(1)(B)), its digits as high again
        trunk_number_scale: (num("car/livery/taxi-marks", "trunk_number_length")? as f32 / (4.0 * pitch as f32 / 1000.0)).max(1.0),
    };
    let defs = slot_defs();
    let mut notes = vec![];
    for (id, &model) in &lib.meta.vehicle_models {
        // an imported car's own (eo-agents `masks::kit`), else the fleet's list
        let kit = lib.meta.vehicle_lods.get(id).and_then(|l| l.first()).and_then(|l| eo_agents::automotive::masks::kit::of_url(&l.url).transpose());
        let kit = kit.and_then(|k| k.map_err(|e| notes.push(format!("{id}: its kit: {e:#}"))).ok()).and_then(|k| k.frames);
        let body = match kit.as_ref().map_or_else(|| body_frames(lib, &frames, id, model), Ok) {
            Ok(b) => b,
            Err(why) => {
                notes.push(format!("{id}: no frames: {why}; its plate's stickers alone"));
                continue;
            }
        };
        let row = (model as usize + 1) * TABLE_WIDTH as usize;
        let mut have = 0u32;
        for (s, def) in defs.iter().enumerate() {
            let Some(fr) = def.frames.iter().filter_map(|n| body.frames.get(*n)).find(|fr| fr.suits(def.surfaces)) else { continue };
            let first = cell(def.cell)?;
            ensure!(first + def.variants as usize <= pin.cells.len(), "{}: its variants pass the cells", def.cell);
            let c = &pin.cells[first];
            // (0: the clean-air set's smaller pair; below 0: the trunk's number)
            let scale = if def.scale == 0.0 {
                sizes.clean_small
            } else if def.scale < 0.0 {
                sizes.trunk_number_scale
            } else {
                def.scale
            };
            let scale = match (fr.size, def.fit) {
                (Some([w, h]), Some(border)) => scale.min(w / (c.size_mm[0] as f32 / 1000.0 - 2.0 * border)).min(h / (c.size_mm[1] as f32 / 1000.0 - 2.0 * border)),
                _ => scale,
            };
            let w = if def.digits != 0 { def.digits as f32 * pitch as f32 / 1000.0 } else { c.size_mm[0] as f32 / 1000.0 } * scale;
            let h = c.size_mm[1] as f32 / 1000.0 * scale;
            let (mut across, up, normal) = (v3(fr.across).normalize(), v3(fr.up).normalize(), v3(fr.normal).normalize());
            let [ox, oy] = (def.offset)(&sizes, [w, h]);
            let centre = v3(fr.origin) + across * ox + up * oy;
            let mut condensed = false;
            if def.clamp {
                let (fitted, c) = fit_across(centre, across, w, body);
                across = fitted;
                condensed = c;
            }
            let flags = surface_bits(def.surfaces)
                | if fr.inside { INSIDE } else { 0 }
                | if normal.y.abs() > 10f32.to_radians().sin() { FLAT } else { 0 }
                | if c.tint { TINT } else { 0 }
                | if condensed { CONDENSED } else { 0 }
                | (def.digits << DIGITS_SHIFT);
            let at = row + 1 + 4 * s;
            t[at] = [f(centre.x), f(centre.y), f(centre.z), flags];
            t[at + 1] = [f(across.x), f(across.y), f(across.z), first as u32];
            t[at + 2] = [f(up.x), f(up.y), f(up.z), def.variants];
            t[at + 3] = [f(normal.x), f(normal.y), f(normal.z), f(scale)];
            have |= 1 << s;
        }
        let liveries = if id.starts_with("taxi") { IS_TAXI } else { 0 } | if id == "deliveryVan" { IS_VAN } else { 0 };
        t[row] = [have, liveries, 0, 0];
    }
    Ok((t, rows, notes))
}

/// Keep a clamped decal inside the body's length around its frame's centre. A frame turned
/// off the body's side has `across` with a sideways component; sliding the centre along it
/// (the old clamp) moved the art off the panel. Keep the centre on its surface and lengthen
/// the stored across axis instead, condensing the art along the panel until its half-length
/// fits inside both ends of the body (15 cm in; if the centre is nearer an end than that,
/// to the body's own end). Returns the axis and whether it was condensed. A frame whose art
/// already fits is returned unchanged, so straight frames' table entries stay byte-identical.
fn fit_across(c: glam::Vec3, across: glam::Vec3, w: f32, body: &decals::BodyFrames) -> (glam::Vec3, bool) {
    let az = across.z.abs();
    if az < 1e-3 {
        return (across, false);
    }
    let reach = 0.5 * w * az;
    let mut room = (c.z - (body.bounds[0][2] + 0.15)).min((body.bounds[1][2] - 0.15) - c.z);
    if room <= 0.0 {
        room = (c.z - body.bounds[0][2]).min(body.bounds[1][2] - c.z);
    }
    if room >= reach || room <= 0.0 {
        return (across, false);
    }
    (across * (reach / room), true)
}

/// The frames of model `model` (body `id`): the frames' body of that name (fleet-v3's or
/// fleet-v4's) whose bounds are its finest mesh's (height, front and back within 3 cm);
/// else why not.
fn body_frames<'a>(lib: &eo_agents::library::Library, frames: &'a decals::Frames, id: &str, model: u32) -> Result<&'a decals::BodyFrames, String> {
    let gone = || format!("model {model} has no finest mesh");
    let m = lib.models.get(model as usize).ok_or_else(gone)?;
    let mesh = lib.meshes.get(*m.meshes.first().ok_or_else(gone)? as usize).ok_or_else(gone)?;
    let (mut lo, mut hi) = (glam::Vec3::splat(f32::INFINITY), glam::Vec3::splat(f32::NEG_INFINITY));
    for range in [mesh.first_index..mesh.first_index + mesh.index_count, mesh.glass_first..mesh.glass_first + mesh.glass_count] {
        for &i in lib.indices.get(range.start as usize..range.end as usize).ok_or_else(gone)? {
            let p = v3(lib.vertices.get((mesh.base_vertex + i as i32) as usize).ok_or_else(gone)?.pos);
            lo = lo.min(p);
            hi = hi.max(p);
        }
    }
    let stem = format!("/{id}-lod0.glb");
    let best = frames
        .bodies
        .iter()
        .filter(|(url, _)| url.ends_with(&stem))
        .map(|(url, b)| (url, b, (b.bounds[1][1] - hi.y).abs().max((b.bounds[0][2] - lo.z).abs()).max((b.bounds[1][2] - hi.z).abs())))
        .min_by(|a, b| a.2.total_cmp(&b.2));
    match best {
        Some((_, b, e)) if e < 0.03 => Ok(b),
        Some((url, _, e)) => Err(format!("its body (y to {:.2}, z {:.2} to {:.2}) is {e:.2} m off {url}'s", hi.y, lo.z, hi.z)),
        None => Err("no frames are made for it (data/car-decal-frames.json)".into()),
    }
}

/// Years since first sold at 64 quantiles (0, 1/63, .. 1) of the fleet CM3's car-age.json
/// gives: a model year by its share, sold evenly through its sale window (`CarState`'s draw).
fn fleet_ages(w: &eo_agents::automotive::wear::WearData) -> [f32; 64] {
    let spans: Vec<(f64, f64, f64)> = w
        .year_shares
        .iter()
        .enumerate()
        .map(|(k, &s)| {
            let year = f64::from(w.first_year) + k as f64;
            let start = year - w.sale_before;
            let end = (year + w.sale_after).min(w.snapshot_year).max(start);
            ((w.snapshot_year - end).max(0.0), (w.snapshot_year - start).max(0.0), s)
        })
        .collect();
    let total: f64 = spans.iter().map(|s| s.2).sum();
    let cdf = |a: f64| spans.iter().map(|&(lo, hi, s)| s * if hi > lo { ((a - lo) / (hi - lo)).clamp(0.0, 1.0) } else if a >= lo { 1.0 } else { 0.0 }).sum::<f64>() / total;
    let top = spans.iter().map(|s| s.1).fold(0.0, f64::max);
    std::array::from_fn(|i| {
        let q = i as f64 / 63.0;
        let (mut a, mut b) = (0.0, top);
        for _ in 0..50 {
            let m = 0.5 * (a + b);
            if cdf(m) < q { a = m } else { b = m }
        }
        (0.5 * (a + b)) as f32
    })
}

/// The atlas made ready on its thread: each file's chain from 2048.
struct Chains {
    albedo: Vec<Vec<u8>>,
    aux: Vec<Vec<u8>>,
}

#[derive(Default)]
struct State {
    job: Option<mpsc::Receiver<Result<Chains>>>,
    filled: bool,
    note: Option<String>,
}

/// The stickers' GPU side, beside `AgentsGpu`'s.
pub(crate) struct DecalsGpu {
    views: [wgpu::TextureView; 3],
    textures: Option<[wgpu::Texture; 2]>,
    bc: bool,
    bytes: u64,
    state: Mutex<State>,
}

fn atlas_texture(d: &wgpu::Device, label: &str, format: wgpu::TextureFormat) -> wgpu::Texture {
    d.create_texture(&wgpu::TextureDescriptor {
        label: Some(label),
        size: wgpu::Extent3d { width: TOP as u32, height: TOP as u32, depth_or_array_layers: 1 },
        mip_level_count: levels(),
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format,
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
        view_formats: &[],
    })
}

fn levels() -> u32 {
    (TOP / MIN_MIP).trailing_zeros() + 1
}

impl DecalsGpu {
    /// Off: 1 x 1 stand-ins. On: the table, and the atlas' textures, clear until their
    /// thread fills them (`update`).
    pub(crate) fn new(d: &wgpu::Device, q: &wgpu::Queue, lib: &eo_agents::library::Library) -> Self {
        let stand_in = |label, format| {
            d.create_texture(&wgpu::TextureDescriptor {
                label: Some(label),
                size: wgpu::Extent3d { width: 1, height: 1, depth_or_array_layers: 1 },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format,
                usage: wgpu::TextureUsages::TEXTURE_BINDING,
                view_formats: &[],
            })
            .create_view(&Default::default())
        };
        let off = |note: Option<String>| Self {
            views: [
                stand_in("car-decals-albedo-stand-in", wgpu::TextureFormat::Rgba8UnormSrgb),
                stand_in("car-decals-aux-stand-in", wgpu::TextureFormat::Rgba8Unorm),
                stand_in("car-decals-table-stand-in", wgpu::TextureFormat::Rgba32Uint),
            ],
            textures: None,
            bc: false,
            bytes: 0,
            state: Mutex::new(State { filled: true, note, ..Default::default() }),
        };
        if !loads() {
            return off(None);
        }
        let (texels, rows, notes) = match table(lib) {
            Ok(t) => t,
            Err(e) => {
                eprintln!("car decals: no stickers: {e:#}");
                return off(Some(format!("{e:#}")));
            }
        };
        for n in &notes {
            eprintln!("car decals: {n}");
        }
        let table = d.create_texture(&wgpu::TextureDescriptor {
            label: Some("car-decals-table"),
            size: wgpu::Extent3d { width: TABLE_WIDTH, height: rows, depth_or_array_layers: 1 },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba32Uint,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });
        q.write_texture(
            table.as_image_copy(),
            bytemuck::cast_slice(&texels),
            wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(TABLE_WIDTH * 16), rows_per_image: Some(rows) },
            wgpu::Extent3d { width: TABLE_WIDTH, height: rows, depth_or_array_layers: 1 },
        );
        let bc = d.features().contains(wgpu::Features::TEXTURE_COMPRESSION_BC);
        let (fa, fx) = if bc {
            (wgpu::TextureFormat::Bc7RgbaUnormSrgb, wgpu::TextureFormat::Bc7RgbaUnorm)
        } else {
            (wgpu::TextureFormat::Rgba8UnormSrgb, wgpu::TextureFormat::Rgba8Unorm)
        };
        let albedo = atlas_texture(d, "car-decals-albedo", fa);
        let aux = atlas_texture(d, "car-decals-aux", fx);
        // clear (no coverage) until the atlas is in
        let clear = clear_chain(bc);
        for t in [&albedo, &aux] {
            write_chain(q, t, &clear, bc);
        }
        let chain: u64 = clear.iter().map(|l| l.len() as u64).sum();
        let bytes = 2 * chain + texels.len() as u64 * 16;
        let views = [albedo.create_view(&Default::default()), aux.create_view(&Default::default()), table.create_view(&Default::default())];
        let (tx, rx) = mpsc::channel();
        std::thread::Builder::new()
            .name("car-decals".into())
            .spawn(move || {
                let _ = tx.send(cook(bc));
            })
            .expect("car decals thread");
        eprintln!("car decals: table {} rows, atlas {:.1} MB on the GPU once in", rows, bytes as f64 / 1e6);
        Self { views, textures: Some([albedo, aux]), bc, bytes, state: Mutex::new(State { job: Some(rx), ..Default::default() }) }
    }

    /// Group 2's slots 12, 13 and 14.
    pub(crate) fn views(&self) -> &[wgpu::TextureView; 3] {
        &self.views
    }

    /// (`AgentsGpu::update`) The atlas onto the GPU once its thread has it.
    pub(crate) fn update(&self, queue: &wgpu::Queue) {
        let mut s = self.state.lock().unwrap();
        if s.filled {
            return;
        }
        let Some(rx) = &s.job else { return };
        let Ok(r) = rx.try_recv() else { return };
        self.fill(queue, &mut s, r);
    }

    /// (tests and captures) Wait for the atlas and put it on the GPU now; the note if it
    /// is not drawn.
    pub(crate) fn preload(&self, queue: &wgpu::Queue) -> Option<String> {
        let mut s = self.state.lock().unwrap();
        if !s.filled
            && let Some(rx) = s.job.take()
        {
            let r = rx.recv().unwrap_or_else(|_| Err(anyhow::anyhow!("the atlas thread ended")));
            self.fill(queue, &mut s, r);
        }
        s.note.clone()
    }

    fn fill(&self, queue: &wgpu::Queue, s: &mut State, r: Result<Chains>) {
        s.filled = true;
        s.job = None;
        match (r, &self.textures) {
            (Ok(c), Some([albedo, aux])) => {
                write_chain(queue, albedo, &c.albedo, self.bc);
                write_chain(queue, aux, &c.aux, self.bc);
                eprintln!("car decals: the atlas is on the GPU, {:.1} MB", self.bytes as f64 / 1e6);
            }
            (Err(e), _) => {
                eprintln!("car decals: no stickers: {e:#}");
                s.note = Some(format!("{e:#}"));
            }
            _ => {}
        }
    }

    /// The bytes on the GPU (the atlas from 2048 and the table), and whether the atlas is in.
    pub(crate) fn loaded(&self) -> (u64, bool) {
        let s = self.state.lock().unwrap();
        (self.bytes, s.filled && s.note.is_none() && self.textures.is_some())
    }
}

/// Each level from 2048 down to one block, clear.
fn clear_chain(bc: bool) -> Vec<Vec<u8>> {
    let block = if bc { eo_assets::bc::bc7_rgba(&[0u8; 64], 4, 4) } else { vec![0u8; 64] };
    (0..levels() as usize)
        .map(|m| {
            let side = TOP >> m;
            block.repeat((side / 4) * (side / 4))
        })
        .collect()
}

fn write_chain(q: &wgpu::Queue, t: &wgpu::Texture, levels: &[Vec<u8>], bc: bool) {
    for (mip, bytes) in levels.iter().enumerate() {
        let side = (TOP >> mip) as u32;
        let (row, rows) = if bc { (side / 4 * 16, side / 4) } else { (side * 4, side) };
        q.write_texture(
            wgpu::TexelCopyTextureInfo { texture: t, mip_level: mip as u32, origin: wgpu::Origin3d::ZERO, aspect: wgpu::TextureAspect::All },
            bytes,
            wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(row), rows_per_image: Some(rows) },
            wgpu::Extent3d { width: side, height: side, depth_or_array_layers: 1 },
        );
    }
}

/// The atlas from its pinned PNGs: each to 2048 (the albedo's colour in linear light),
/// its mips by a 2 x 2 box, BC7 (or RGBA8 without block compression), cached by digest.
fn cook(bc: bool) -> Result<Chains> {
    let pin = decals::atlas()?;
    let repo = eo_data::DataPaths::discover()?.repo_root;
    let root = decals::atlas_root(&repo);
    let (albedo, aux) = match decals::atlas_state(&pin, root.as_deref())? {
        AtlasState::Ready(a, x) => (a, x),
        AtlasState::NotFetched(note) => bail!("{note}"),
    };
    let one = |path: &Path, key: &str, srgb: bool| -> Result<Vec<Vec<u8>>> {
        let sha = &pin.files[key].sha256;
        let cache = eo_assets::default_cache_dir().join("car-decals").join(format!("{sha}-{CACHE_VERSION}-{}.bin", if bc { "bc7" } else { "rgba8" }));
        if let Some(l) = read_cache(&cache, bc) {
            return Ok(l);
        }
        let rgba = decode(&std::fs::read(path)?, pin.size).with_context(|| path.display().to_string())?;
        let mut level = down(&rgba, pin.size as usize, srgb);
        let mut side = pin.size as usize / 2;
        while side > TOP {
            level = down(&level, side, srgb);
            side /= 2;
        }
        let mut out = vec![];
        loop {
            out.push(if bc { crate::car_wear::bc7_strips(&level, side) } else { level.clone() });
            if side / 2 < MIN_MIP {
                break;
            }
            level = down(&level, side, srgb);
            side /= 2;
        }
        write_cache(&cache, &out);
        Ok(out)
    };
    Ok(Chains { albedo: one(&albedo, "albedo", true)?, aux: one(&aux, "aux", false)? })
}

fn decode(png: &[u8], size: u32) -> Result<Vec<u8>> {
    let mut dec = png::Decoder::new(std::io::Cursor::new(png));
    dec.set_transformations(png::Transformations::EXPAND);
    let mut reader = dec.read_info()?;
    let mut buf = vec![0; reader.output_buffer_size().context("PNG size")?];
    let info = reader.next_frame(&mut buf)?;
    ensure!((info.width, info.height, info.color_type) == (size, size, png::ColorType::Rgba), "not {size} x {size} RGBA");
    buf.truncate(info.buffer_size());
    Ok(buf)
}

/// Half a level by a 2 x 2 box; with `srgb` the colour averaged in linear light.
fn down(level: &[u8], side: usize, srgb: bool) -> Vec<u8> {
    let lin: Vec<f32> = (0..256).map(|b| {
        let s = b as f32 / 255.0;
        if s <= 0.04045 { s / 12.92 } else { ((s + 0.055) / 1.055).powf(2.4) }
    }).collect();
    let enc = |l: f32| -> u8 {
        let s = if l <= 0.0031308 { l * 12.92 } else { 1.055 * l.powf(1.0 / 2.4) - 0.055 };
        (s * 255.0 + 0.5).clamp(0.0, 255.0) as u8
    };
    let h = side / 2;
    let mut next = vec![0u8; h * h * 4];
    for y in 0..h {
        for x in 0..h {
            for c in 0..4 {
                let at = |dx: usize, dy: usize| level[((2 * y + dy) * side + 2 * x + dx) * 4 + c];
                let px = [at(0, 0), at(1, 0), at(0, 1), at(1, 1)];
                next[(y * h + x) * 4 + c] = if srgb && c < 3 {
                    enc(px.iter().map(|&b| lin[b as usize]).sum::<f32>() / 4.0)
                } else {
                    ((px.iter().map(|&b| b as u32).sum::<u32>() + 2) / 4) as u8
                };
            }
        }
    }
    next
}

fn read_cache(path: &Path, bc: bool) -> Option<Vec<Vec<u8>>> {
    let bytes = std::fs::read(path).ok()?;
    let mut out = vec![];
    let mut at = 0;
    for m in 0..levels() as usize {
        let side = TOP >> m;
        let n = if bc { (side / 4) * (side / 4) * 16 } else { side * side * 4 };
        out.push(bytes.get(at..at + n)?.to_vec());
        at += n;
    }
    (at == bytes.len()).then_some(out)
}

fn write_cache(path: &Path, levels: &[Vec<u8>]) {
    let tmp = path.with_extension("tmp");
    let ok = path.parent().is_some_and(|p| std::fs::create_dir_all(p).is_ok()) && std::fs::write(&tmp, levels.concat()).is_ok() && std::fs::rename(&tmp, path).is_ok();
    if !ok {
        eprintln!("car decals: could not cache {}", path.display());
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The records hold car_decals.wgsl's values (setting them leaves it byte for byte),
    /// and every constant the set names is declared there once.
    #[test]
    fn car_decals_records_set_the_stickers_constants() {
        let wgsl = crate::wgsl!("car_decals.wgsl");
        assert_eq!(crate::car_records::apply_other("car-decals.json", wgsl.to_owned()), wgsl, "the records hold the shader's values");
        let set = decals::records().unwrap();
        for (name, r, _) in set.shader_constants() {
            assert_eq!(wgsl.matches(&format!("\nconst {name}:")).count(), 1, "{}: {name} declared once in car_decals.wgsl", r.id);
        }
    }

    /// The atlas pin's runs are the shader's: its constants as written are the pin's.
    #[test]
    fn car_decals_layout_is_the_pins() {
        let pin = decals::atlas().unwrap();
        let l = Layout::of(&pin).unwrap();
        let wgsl = crate::wgsl!("car_decals.wgsl");
        assert_eq!(l.consts(wgsl), wgsl, "car_decals.wgsl's layout constants are the pin's");
        assert!(pin.cells.len() <= 64);
    }

    /// An angled frame keeps its centre on the surface and condenses along the panel to
    /// fit inside the body's ends; a straight frame that already fits is unchanged.
    #[test]
    fn car_decals_clamp_condenses_angled_frames_in_place() {
        let body = decals::BodyFrames {
            glb_sha256: String::new(),
            bounds: [[-1.1427, 0.0, -2.46], [1.1427, 1.698, 2.4654]],
            driver_seat_x: None,
            frames: Default::default(),
        };
        // the taxi's rear quarter left: a 17 degree frame near the tail
        let across = glam::Vec3::new(-0.2996, 0.0, -0.9541).normalize();
        let centre = glam::Vec3::new(0.8773, 0.7131, -2.066);
        let w = 0.9274424;
        let (fitted, condensed) = fit_across(centre, across, w, &body);
        assert!(condensed, "the words are longer than the room around the frame");
        assert!((fitted.normalize() - across).length() < 1e-6, "across keeps its direction");
        let room = (centre.z - (body.bounds[0][2] + 0.15)).min((body.bounds[1][2] - 0.15) - centre.z);
        let half_z = 0.5 * w * across.z.abs() / fitted.length();
        assert!((half_z - room).abs() < 1e-6, "fits the room symmetrically: {half_z} vs {room}");
        assert!(fitted.z.abs() > across.z.abs(), "condensed across the panel: {fitted}");

        // a straight side frame whose art fits: the round trip is unchanged (same pixels)
        let straight = glam::Vec3::new(0.0, 0.0, -1.0);
        let (same, squeezed) = fit_across(glam::Vec3::new(1.0, 0.7, -0.5), straight, 0.9274424, &body);
        assert!(!squeezed);
        assert_eq!(same, straight);
    }

    /// The fleet's ages rise from new cars to the oldest, and the median is near the SF
    /// fleet's (CM3's model years).
    #[test]
    fn car_decals_fleet_ages_rise() {
        let w = eo_agents::automotive::wear::WearData::compiled().unwrap();
        let a = fleet_ages(&w);
        assert!(a.windows(2).all(|p| p[1] >= p[0]), "{a:?}");
        assert!(a[0] < 0.5 && a[63] > 40.0, "{} .. {}", a[0], a[63]);
        assert!((4.0..14.0).contains(&a[32]), "median {}", a[32]);
    }

    /// With the switch, the cars' module (their own, traced, traced with the maps, and the
    /// G-buffer receiver's) carries the stickers' code at both markers and validates; without
    /// it, it is the same text.
    #[test]
    fn car_decals_modules_validate() {
        let f = crate::look::ShaderFeatures { car_rt: true, ..crate::look::ShaderFeatures::ALL };
        crate::look::with_shader_features(f, || {
            let cars = format!(
                "{}\n{}\n{}\n{}\n{}\n{}\n{}",
                crate::agents::agents_city_source(),
                crate::agents::people_shading_wgsl(),
                crate::agents::car_wgsl(),
                crate::wgsl!("agents_types.wgsl"),
                crate::wgsl!("agents_common.wgsl"),
                crate::look::sf_select(crate::wgsl!("agents_draw.wgsl")),
                crate::look::sf_select(crate::wgsl!("sky_velocity.wgsl")),
            )
            .replacen("const AG_PIPE: u32 = 0u;", "const AG_PIPE: u32 = 1u;", 1);
            assert_eq!(source(cars.clone()), cars, "off (the default): the same text");
            // the hole rule: no discard in the stickers' code (agents.rs `ag_holes`)
            assert!(!crate::wgsl!("car_decals.wgsl").lines().any(|l| l.trim_start().starts_with("discard")), "no discard in car_decals.wgsl");
            // no array indexed per pixel: compiled in, one cost the agents' pipelines about
            // 9 ms at kit_street whether it ran or not
            assert!(
                !crate::wgsl!("car_decals.wgsl").lines().any(|l| l.contains("array<") && !l.contains("texture_2d")),
                "no array in car_decals.wgsl"
            );
            let validate = |label: &str, src: &str| {
                let module = wgpu::naga::front::wgsl::parse_str(src).unwrap_or_else(|e| panic!("{label}: {}", e.emit_to_string(src)));
                wgpu::naga::valid::Validator::new(wgpu::naga::valid::ValidationFlags::all(), wgpu::naga::valid::Capabilities::all())
                    .validate(&module)
                    .unwrap_or_else(|e| panic!("{label}: {e:?}"));
            };
            for all in [false, true] {
                let on = source_with_state(cars.clone(), all, false);
                assert_eq!(on.matches("ag_decal_surface(&g, &car, in, cd, ag_is_car && car_on);").count(), 1);
                assert_eq!(on.matches("rear && ag_decal_plate(&c, &r, uv, duv, h) &&").count(), 1);
                assert!(on.contains("return ag_decal_state_drawn(h, snapshot);"));
                assert!(!on.contains("ag_wear_state(a)"), "off CM3: the fleet's age draw");
                validate(&format!("own (all {all})"), &on);
                validate(&format!("receiver (all {all})"), &crate::rt_composite::receiver_source(&on, "AgOut", "ag_shade(in)"));
                validate(&format!("traced (all {all})"), &crate::agents::car_rt_source(&on).expect("every splice point"));
                validate(&format!("traced maps (all {all})"), &crate::agents::car_rt_maps_source(&on).expect("every splice point"));
                // with CM3's car state compiled in (its function is appended after the
                // stickers' code): the marker takes the car's age and model year
                let cm3 = source_with_state(cars.clone(), all, true);
                assert!(cm3.contains("let st = ag_wear_state(a);"));
                assert!(!cm3.contains("return ag_decal_state_drawn(h, snapshot);"));
                let stub = "struct AgWearState { age_years: f32, model_year: f32 }\nfn ag_wear_state(a: AgAgent) -> AgWearState { return AgWearState(0.0, 2005.0); }\n";
                validate(&format!("own with CM3 (all {all})"), &format!("{cm3}\n{stub}"));
            }
        });
    }

    #[test]
    fn car_decals_chain_reads_back() {
        let chain = clear_chain(false);
        assert_eq!(chain.len(), levels() as usize);
        let dir = std::env::temp_dir().join(format!("car-decals-chain-{}", std::process::id()));
        let path = dir.join("x.bin");
        write_cache(&path, &chain);
        assert_eq!(read_cache(&path, false), Some(chain));
        let _ = std::fs::remove_dir_all(dir);
    }
}
