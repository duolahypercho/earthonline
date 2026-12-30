//! The stickers and marks an SF car carries (Docs/CAR-MATERIALS-PLAN.md, step CM9; decision
//! 5: drawn, generic, no real numbers, behind `--car-decals`, on in the play look since 2026-12-25).
//!
//! Three tracked files, read here:
//! - `data/car-decals.json`: the records (`eo_assets::material_record`, CM2's shape): each
//!   sticker's size, place, colours, how common it is and how it ages, every number sourced;
//! - `data/car-decals-atlas.json`: the pin of the 4096 x 4096 sticker atlas
//!   (`scripts/assets/car-decals/build_atlas.py`, drawn from the SVGs `make_art.py` writes
//!   from the records), with every cell's rectangle; the atlas itself lives in the folder
//!   `EO_CAR_DECALS_ROOT` names, else `external/car-decals/` (`eo_data::external::CAR_DECALS`),
//!   filled from the asset store by `build_atlas.py --fetch`;
//! - `data/car-decal-frames.json`: per fleet body, the frames where stickers go
//!   (`scripts/assets/car-decals/frames.py`, found in the GLBs).
//!
//! Nothing draws them yet: the shader pass comes after CM2 (the plan's CM9 work list). A body
//! whose atlas is not fetched gets no stickers, with a note; a fetched atlas that is not the
//! pinned one is refused.
use anyhow::{Context, Result, bail, ensure};
use eo_assets::material_record::{Param, Record, RecordSet, Value, hex};
use serde::Deserialize;
use std::collections::BTreeMap;
use std::path::{Component, Path, PathBuf};

pub const CAR_DECALS: &str = include_str!("../../data/car-decals.json");
pub const CAR_DECALS_ATLAS: &str = include_str!("../../data/car-decals-atlas.json");
pub const CAR_DECAL_FRAMES: &str = include_str!("../../data/car-decal-frames.json");

/// The year stickers' colours in the order the state rotates them (CHP HPM 82.5 ch. 2 section 7.b).
pub const ROTATION: [&str; 5] = ["blue", "yellow", "red", "green", "orange"];

/// The plate every fleet body carries: 12 x 6 in (CHP HPM 82.5 ch. 2 section 6.a), metres.
pub const PLATE_M: [f64; 2] = [0.3048, 0.1524];

/// The sticker records, parsed and checked.
pub fn records() -> Result<RecordSet> {
    RecordSet::parse(CAR_DECALS).context("data/car-decals.json")
}

fn record<'a>(set: &'a RecordSet, id: &str) -> Result<&'a Record> {
    set.get(id).with_context(|| format!("car-decals: no record {id}"))
}

fn group<'a>(r: &'a Record, group: &str, name: &str) -> Result<&'a Param> {
    let g = match group {
        "params" => &r.params,
        "age" => &r.age,
        _ => &r.wet,
    };
    g.get(name).with_context(|| format!("{}: no {group}.{name}", r.id))
}

fn number(r: &Record, g: &str, name: &str) -> Result<f64> {
    group(r, g, name)?.number().with_context(|| format!("{}.{g}.{name}", r.id))
}

fn vector<const N: usize>(r: &Record, name: &str) -> Result<[f64; N]> {
    match &group(r, "params", name)?.value {
        Value::Vector(v) if v.len() == N => Ok(std::array::from_fn(|i| v[i])),
        v => bail!("{}.params.{name}: {N} numbers, not {v:?}", r.id),
    }
}

fn colour(r: &Record, name: &str) -> Result<[u8; 3]> {
    hex(group(r, "params", name)?.colour().with_context(|| format!("{}.params.{name}", r.id))?)
}

/// The registration stickers on the rear plate, in the plate's own coordinates
/// (u across as read, v up; vehicles.rs gives every plate them under `--car-materials`).
#[derive(Clone, Debug, PartialEq)]
pub struct Registration {
    /// The year whose sticker is the rotation's first colour.
    pub base_year: i32,
    /// sRGB as photographed, in `ROTATION` order.
    pub colours: [[u8; 3]; 5],
    /// u0, v0, u1, v1.
    pub year_rect: [f64; 4],
    pub month_rect: [f64; 4],
    pub year_size: [f64; 2],
    pub month_size: [f64; 2],
}

impl Registration {
    pub fn from_records(set: &RecordSet) -> Result<Self> {
        let y = record(set, "car/decal/registration-year")?;
        let m = record(set, "car/decal/registration-month")?;
        let mut colours = [[0; 3]; 5];
        for (c, name) in colours.iter_mut().zip(ROTATION) {
            *c = colour(y, name)?;
        }
        Ok(Self {
            base_year: number(y, "params", "rotation_base_year")? as i32,
            colours,
            year_rect: vector(y, "plate_rect")?,
            month_rect: vector(m, "plate_rect")?,
            year_size: vector(y, "size")?,
            month_size: vector(m, "size")?,
        })
    }

    /// The colour of the sticker for `year` (the year it runs out).
    pub fn year_colour(&self, year: i32) -> [u8; 3] {
        self.colours[(year - self.base_year).rem_euclid(5) as usize]
    }
}

/// Where a sticker faces the sun.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Exposure {
    /// A face within 10 degrees of vertical (the film data sheet's case).
    Vertical,
    /// A roof, hood, trunk lid or sloped rear glass.
    Flat,
    /// Inside the laminated windscreen.
    BehindGlass,
}

/// How a sticker's ink and edge age with years on the car (car/decal/film).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Ageing {
    pub life: f64,
    pub life_blue: f64,
    pub chroma_at_life: f64,
    pub lift_rate: f64,
    pub flat_life_factor: f64,
    pub behind_glass_factor: f64,
}

/// A sticker's state: the share of its inks' chroma left, and the share of its edge band
/// (the atlas' aux G) lifted.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Wear {
    pub chroma: f64,
    pub lift: f64,
}

impl Ageing {
    pub fn from_records(set: &RecordSet) -> Result<Self> {
        let f = record(set, "car/decal/film")?;
        Ok(Self {
            life: number(f, "age", "life_colour")?,
            life_blue: number(f, "age", "life_blue")?,
            chroma_at_life: number(f, "age", "chroma_at_life")?,
            lift_rate: number(f, "age", "lift_rate")?,
            flat_life_factor: number(f, "age", "flat_life_factor")?,
            behind_glass_factor: number(f, "age", "behind_glass_factor")?,
        })
    }

    /// The life of an ink where it faces the sun; `fast` for the inks the data sheet gives a
    /// shorter life (brilliant blue; the atlas' aux B above a quarter).
    pub fn life_of(&self, exposure: Exposure, fast: bool) -> f64 {
        let base = if fast { self.life_blue } else { self.life };
        base * match exposure {
            Exposure::Vertical => 1.0,
            Exposure::Flat => self.flat_life_factor,
            Exposure::BehindGlass => self.behind_glass_factor,
        }
    }

    /// After `years` on the car (CM3's car state will give it; a plain number for now): chroma
    /// falls exponentially to `chroma_at_life` at the ink's life, and the edge starts to lift
    /// only after it.
    pub fn wear(&self, years: f64, exposure: Exposure, fast: bool) -> Wear {
        let life = self.life_of(exposure, fast);
        let t = years.max(0.0);
        Wear { chroma: self.chroma_at_life.powf(t / life), lift: ((t - life).max(0.0) * self.lift_rate).min(1.0) }
    }
}

// ------------------------------------------------------------------ atlas

#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct AtlasPin {
    pub generated_by: String,
    pub root: String,
    pub root_env: String,
    pub store: String,
    pub size: u32,
    pub grid: u32,
    pub gutter: u32,
    pub packing: BTreeMap<String, String>,
    pub files: BTreeMap<String, AtlasFile>,
    pub cells: Vec<Cell>,
}

#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct AtlasFile {
    /// Under the atlas folder.
    pub path: String,
    pub sha256: String,
    pub bytes: u64,
}

impl AtlasFile {
    fn asset(&self) -> eo_assets::AssetRef {
        eo_assets::AssetRef { url: self.path.clone(), sha256: self.sha256.clone(), bytes: self.bytes, storey: None }
    }

    /// The file under the atlas folder `root` (None for a path that would leave it).
    pub fn at(&self, root: &Path) -> Option<PathBuf> {
        let p = Path::new(&self.path);
        p.components().all(|c| matches!(c, Component::Normal(_))).then(|| root.join(p))
    }
}

#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Cell {
    pub cell: String,
    /// The record whose sizes and colours it was drawn from.
    pub record: String,
    /// x, y, width, height in texels from the top left.
    pub rect: [u32; 4],
    /// The sticker's real width and height.
    pub size_mm: [f64; 2],
    /// Texels per millimetre.
    pub density: f64,
    /// White art the shader multiplies by the car's tint.
    pub tint: bool,
    /// (digits) the distance from one digit to the next, and the first one's left edge.
    #[serde(default)]
    pub glyph_pitch_mm: Option<f64>,
    #[serde(default)]
    pub first_glyph_mm: Option<f64>,
}

/// The atlas pin.
pub fn atlas() -> Result<AtlasPin> {
    serde_json::from_str(CAR_DECALS_ATLAS).context("data/car-decals-atlas.json")
}

impl AtlasPin {
    pub fn cell(&self, name: &str) -> Option<&Cell> {
        self.cells.iter().find(|c| c.cell == name)
    }

    /// The pin's own rules: both files listed; each cell inside the atlas, on the grid with
    /// its gutter clear of every other cell's, the size its millimetres give at its density,
    /// drawn from a record of the set; every record of the set drawn.
    pub fn check(&self, set: &RecordSet) -> Result<()> {
        ensure!(self.size == 4096, "the sticker atlas is 4096 x 4096 (AGENTS.md), not {}", self.size);
        for k in ["albedo", "aux"] {
            let f = self.files.get(k).with_context(|| format!("the pin lists no {k} file"))?;
            ensure!(f.sha256.len() == 64 && f.bytes > 0, "{k}: {f:?}");
        }
        let (g, grid) = (self.gutter as i64, self.grid as i64);
        let mut boxes: Vec<(&str, [i64; 4])> = vec![];
        for c in &self.cells {
            let [x, y, w, h] = c.rect.map(i64::from);
            ensure!(w > 0 && h > 0, "{}: an empty cell", c.cell);
            ensure!(x - g >= 0 && y - g >= 0 && x + w + g <= self.size as i64 && y + h + g <= self.size as i64, "{}: the cell and its gutter leave the atlas", c.cell);
            ensure!((x - g) % grid == 0 && (y - g) % grid == 0, "{}: the padded cell is off the {grid}-texel grid", c.cell);
            for (i, want) in [(w, c.size_mm[0]), (h, c.size_mm[1])] {
                ensure!(i == (want * c.density).ceil() as i64, "{}: {i} texels for {want} mm at {} texels/mm", c.cell, c.density);
            }
            ensure!(set.get(&c.record).is_some(), "{}: no record {}", c.cell, c.record);
            boxes.push((c.cell.as_str(), [x - g, y - g, x + w + g, y + h + g]));
        }
        for (i, (a, p)) in boxes.iter().enumerate() {
            for (b, q) in &boxes[i + 1..] {
                ensure!(p[2] <= q[0] || q[2] <= p[0] || p[3] <= q[1] || q[3] <= p[1], "{a} and {b} overlap with their gutters");
            }
        }
        for r in &set.records {
            ensure!(self.cells.iter().any(|c| c.record == r.id) || r.id == "car/decal/film", "{}: no cell drawn from it", r.id);
        }
        Ok(())
    }
}

/// The atlas folder this run: the folder `EO_CAR_DECALS_ROOT` names, else
/// `<repo_root>/external/car-decals`; None under `--no-external` without the variable.
pub fn atlas_root(repo_root: &Path) -> Option<PathBuf> {
    let set = eo_data::external::CAR_DECALS;
    let repo = eo_data::external::default_enabled().then_some(repo_root);
    set.resolve(std::env::var_os(set.env), repo)
}

/// Whether the atlas can be drawn from.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum AtlasState {
    /// Neither file is in the folder (or there is no folder): no stickers, with this note.
    NotFetched(String),
    /// Both files are the pinned ones: (albedo, aux).
    Ready(PathBuf, PathBuf),
}

/// Check the atlas in `root` against the pin: absent is a note, present and wrong (bytes,
/// digest, one file without the other, not a 4096 x 4096 RGBA PNG) is refused.
pub fn atlas_state(pin: &AtlasPin, root: Option<&Path>) -> Result<AtlasState> {
    let not = |why: &str| Ok(AtlasState::NotFetched(format!("car decals not fetched ({why}): {}", pin.store)));
    let Some(root) = root else { return not("no atlas folder") };
    let mut found = vec![];
    for k in ["albedo", "aux"] {
        let f = &pin.files[k];
        let p = f.at(root).with_context(|| format!("{} leaves the atlas folder", f.path))?;
        if p.exists() {
            let bytes = eo_assets::glb::read_verified(&p, &f.asset()).with_context(|| format!("car decal atlas {k} refused"))?;
            let info = png::Decoder::new(std::io::Cursor::new(&bytes)).read_info().with_context(|| format!("{}: not a PNG", p.display()))?.info().clone();
            ensure!(
                (info.width, info.height, info.color_type, info.bit_depth) == (pin.size, pin.size, png::ColorType::Rgba, png::BitDepth::Eight),
                "{}: {} x {} {:?} {:?}, not {} x {} RGBA 8-bit; refused",
                p.display(), info.width, info.height, info.color_type, info.bit_depth, pin.size, pin.size
            );
            found.push(p);
        }
    }
    match found.len() {
        0 => not(&format!("nothing in {}", root.display())),
        2 => Ok(AtlasState::Ready(found[0].clone(), found[1].clone())),
        _ => bail!("car decal atlas: one of the two pinned files is in {}, not both; refused", root.display()),
    }
}

// ------------------------------------------------------------------ frames

#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Frames {
    pub generated_by: String,
    pub about: String,
    /// By the finest GLB's URL.
    pub bodies: BTreeMap<String, BodyFrames>,
    /// Body-space corrections by the digest of each source GLB, including coarse levels.
    plate_fits: BTreeMap<String, Vec<PlateFit>>,
}

#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct PlateFit {
    pub node: usize,
    pub primitive: usize,
    pub transform: [[f32; 3]; 4],
}

impl PlateFit {
    /// The same registered mount places the visible plate and its rest
    /// surface for deformation. The source GLB and the cage stay in file order.
    pub(crate) fn matrix(&self) -> Result<glam::Mat4> {
        let [x, y, z, t] = self.transform.map(glam::Vec3::from);
        let basis = glam::Mat3::from_cols(x, y, z);
        ensure!(basis.is_finite() && t.is_finite() && basis.determinant() > 0.,
            "invalid plate fit on node {} primitive {}", self.node, self.primitive);
        Ok(glam::Mat4::from_cols(x.extend(0.), y.extend(0.), z.extend(0.), t.extend(1.)))
    }
}

pub(crate) fn plate_fits(bytes: &[u8]) -> Result<&'static [PlateFit]> {
    use std::sync::LazyLock;
    static FITS: LazyLock<Result<BTreeMap<String, Vec<PlateFit>>>> =
        LazyLock::new(|| frames().map(|f| f.plate_fits));
    let fits = FITS.as_ref().map_err(|e| anyhow::anyhow!("{e:#}"))?;
    Ok(fits.get(&eo_assets::glb::sha256_hex(bytes)).map_or(&[], Vec::as_slice))
}

#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct BodyFrames {
    pub glb_sha256: String,
    pub bounds: [[f32; 3]; 2],
    pub driver_seat_x: Option<f32>,
    pub frames: BTreeMap<String, Frame>,
}

/// A place on a body, in its GLB's body space (+y up, +z forward, +x the car's left).
#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Frame {
    pub origin: [f32; 3],
    /// up x normal: the right hand of someone outside looking at the surface.
    pub across: [f32; 3],
    pub up: [f32; 3],
    /// Outward.
    pub normal: [f32; 3],
    /// The material kind the origin lies on (`kind_of`).
    pub on: String,
    /// Art read from the cabin (mirrored seen from outside).
    #[serde(default)]
    pub inside: bool,
    /// (rear_plate) the plate face's width and height; (a van's load space) its clear panel's.
    #[serde(default)]
    pub size: Option<[f32; 2]>,
}

/// The frames.
pub fn frames() -> Result<Frames> {
    serde_json::from_str(CAR_DECAL_FRAMES).context("data/car-decal-frames.json")
}

/// The frames each sticker may use, with the surface it needs (a frame on anything else is
/// skipped for that sticker).
pub const PLACES: [(&str, &[&str], &str); 11] = [
    ("car/decal/registration-year", &["rear_plate"], "plate"),
    ("car/decal/registration-month", &["rear_plate"], "plate"),
    ("car/decal/parking-permit", &["rear_window_left", "rear_bumper_left"], "glass|paint|trim|other:VehicleMetalDark"),
    ("car/decal/toll-tag", &["windscreen_top"], "glass"),
    ("car/decal/service-reminder", &["windscreen_driver_top"], "glass"),
    ("car/decal/clean-air", &["rear_quarter_left", "rear_quarter_right", "front_bumper_left", "front_bumper_right"], "paint|trim"),
    ("car/livery/taxi-marks", &["door_left", "door_right", "rear_quarter_left", "rear_quarter_right", "trunk"], "paint"),
    ("car/livery/trade-van", &["side_left", "side_right"], "paint"),
    ("car/livery/delivery-van", &["side_left", "side_right"], "paint"),
    ("car/livery/parcel-brands", &["cargo_left", "cargo_right", "side_left", "side_right", "rear_door_left"], "paint"),
    ("car/livery/carrier-marks", &["door_left", "door_right", "side_left", "side_right"], "paint|other:VehicleBoxPanel"),
];

/// The material kind of a GLB material name, as frames.py names it.
pub fn kind_of(material: &str) -> String {
    let m = material.split('@').next().unwrap_or("");
    match m {
        "VehicleGlass" | "VehicleGlassTint" | "VehicleWindshield" => "glass".into(),
        "VehicleWindshieldInner" => "glass-inner".into(),
        "VehiclePlate" => "plate".into(),
        _ if m.starts_with("VehiclePaint") || m.starts_with("VehicleLivery") || m == "VehicleBody" => "paint".into(),
        _ if m.starts_with("VehicleTrim") => "trim".into(),
        _ => format!("other:{m}"),
    }
}

impl Frame {
    /// Whether a sticker needing one of `surfaces` (`glass|paint`) may sit here.
    pub fn suits(&self, surfaces: &str) -> bool {
        surfaces.split('|').any(|s| s == self.on)
    }
}
