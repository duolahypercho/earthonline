//! Inferred small life, near-field lawn sward, woodland groundcover, and park
//! furniture on dry ground in Golden Gate Park. Survey inputs describe the
//! habitat and mapped path margins; individual placements are deterministic.
use crate::park_ground_cover::GroundCoverField;
use crate::park_margins::Margins;
use crate::plaza::{Bounds, footprint_bounds};
use crate::vegetation::{Kind, Plant, PlantDetail, TIP_NONE, field, hash};
use crate::waterfront::{point_in_ring, ring_distance};
use flate2::read::GzDecoder;
use serde::Deserialize;
use std::io::Read;
use std::sync::OnceLock;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum Form {
    BentGrass,
    Daisy,
    Plantain,
    Clover,
    Paper,
    Cup,
    LawnSward,
    WoodlandIvy,
    FallenLog,
    LeafLitter,
    MossyRoots,
    Cock,
    Hen,
    ParkBench,
    ParkLamp,
    ParkBollard,
}

pub const FORMS: [Form; 16] = [
    Form::BentGrass,
    Form::Daisy,
    Form::Plantain,
    Form::Clover,
    Form::Paper,
    Form::Cup,
    Form::LawnSward,
    Form::WoodlandIvy,
    Form::FallenLog,
    Form::LeafLitter,
    Form::MossyRoots,
    Form::Cock,
    Form::Hen,
    Form::ParkBench,
    Form::ParkLamp,
    Form::ParkBollard,
];

impl Form {
    pub fn is_plant(self) -> bool {
        matches!(
            self,
            Self::BentGrass
                | Self::Daisy
                | Self::Plantain
                | Self::Clover
                | Self::LawnSward
                | Self::WoodlandIvy
        )
    }

    pub fn name(self) -> &'static str {
        match self {
            Self::BentGrass => "grass tussocks",
            Self::Daisy => "English daisy patches",
            Self::Plantain => "broadleaf plantains",
            Self::Clover => "white clover patches",
            Self::Paper => "folded paper scraps",
            Self::Cup => "discarded paper cups",
            Self::LawnSward => "3D lawn sward patches",
            Self::WoodlandIvy => "woodland ivy groundcover patches",
            Self::FallenLog => "mossy fallen woodland logs",
            Self::LeafLitter => "fallen eucalyptus leaf and bark litter",
            Self::MossyRoots => "mossy woodland root flares",
            Self::Cock => "male Brewer's blackbirds",
            Self::Hen => "female Brewer's blackbirds",
            Self::ParkBench => "Golden Gate Park timber benches",
            Self::ParkLamp => "Golden Gate Park lampposts",
            Self::ParkBollard => "Golden Gate Park bollards",
        }
    }
}

#[derive(Deserialize)]
struct BedSurvey {
    ring: Vec<[f64; 2]>,
}

#[derive(Deserialize)]
struct StairSurvey {
    low: [[f64; 2]; 2],
    high: [[f64; 2]; 2],
}

#[derive(Deserialize)]
struct GardenSurvey {
    beds: Vec<BedSurvey>,
    stairs: StairSurvey,
}

struct GardenExclusions {
    overall: Bounds,
    beds: Vec<(Bounds, Vec<[f64; 2]>)>,
    stairs: Bounds,
}

impl GardenExclusions {
    fn load() -> Option<Self> {
        let root = eo_data::DataPaths::discover().ok()?.repo_root;
        let mut bytes = Vec::new();
        GzDecoder::new(
            std::fs::File::open(root.join("public/data/sf/conservatory-garden.bin.gz")).ok()?,
        )
        .take(1 << 20)
        .read_to_end(&mut bytes)
        .ok()?;
        if !bytes.starts_with(b"EOG1") {
            return None;
        }
        let survey: GardenSurvey = serde_json::from_slice(&bytes[4..]).ok()?;
        let mut beds = Vec::with_capacity(survey.beds.len());
        let mut overall = Bounds {
            min_x: f64::INFINITY,
            min_z: f64::INFINITY,
            max_x: f64::NEG_INFINITY,
            max_z: f64::NEG_INFINITY,
        };
        for bed in survey.beds {
            if bed.ring.len() < 3 {
                continue;
            }
            let b = footprint_bounds(&bed.ring);
            overall.min_x = overall.min_x.min(b.min_x);
            overall.min_z = overall.min_z.min(b.min_z);
            overall.max_x = overall.max_x.max(b.max_x);
            overall.max_z = overall.max_z.max(b.max_z);
            beds.push((b, bed.ring));
        }
        let stair_pts = [
            survey.stairs.low[0],
            survey.stairs.low[1],
            survey.stairs.high[0],
            survey.stairs.high[1],
        ];
        let stairs = footprint_bounds(&stair_pts);
        overall.min_x = overall.min_x.min(stairs.min_x);
        overall.min_z = overall.min_z.min(stairs.min_z);
        overall.max_x = overall.max_x.max(stairs.max_x);
        overall.max_z = overall.max_z.max(stairs.max_z);
        Some(Self {
            overall,
            beds,
            stairs,
        })
    }

    fn contains_scaled(&self, x: f64, z: f64, pad_surveyed: f64) -> bool {
        let inv = 1.0 / eo_data::groundscale::scale().max(1e-6);
        let (sx, sz) = (x * inv, z * inv);
        let o = self.overall;
        if sx < o.min_x - pad_surveyed - 4.0
            || sx > o.max_x + pad_surveyed + 4.0
            || sz < o.min_z - pad_surveyed - 4.0
            || sz > o.max_z + pad_surveyed + 4.0
        {
            return false;
        }
        let st = self.stairs;
        if sx >= st.min_x - pad_surveyed - 2.5
            && sx <= st.max_x + pad_surveyed + 2.5
            && sz >= st.min_z - pad_surveyed - 5.5
            && sz <= st.max_z + pad_surveyed + 2.5
        {
            return true;
        }
        // Keep the Conservatory building apron & entry vestibule clear of placed props.
        if sx >= -3640.0 - pad_surveyed
            && sx <= -3544.0 + pad_surveyed
            && sz >= 596.0 - pad_surveyed
            && sz <= 627.0 + pad_surveyed
        {
            return true;
        }
        self.beds.iter().any(|(b, ring)| {
            sx >= b.min_x - pad_surveyed
                && sx <= b.max_x + pad_surveyed
                && sz >= b.min_z - pad_surveyed
                && sz <= b.max_z + pad_surveyed
                && (point_in_ring(ring, sx, sz) || ring_distance(ring, sx, sz) <= pad_surveyed)
        })
    }
}

fn garden_exclusions() -> Option<&'static GardenExclusions> {
    static CACHE: OnceLock<Option<GardenExclusions>> = OnceLock::new();
    CACHE.get_or_init(GardenExclusions::load).as_ref()
}

fn margin_px(margins: &Margins, u: i64, v: i64) -> Option<[u8; 4]> {
    if u < 0 || v < 0 || u >= i64::from(margins.width) || v >= i64::from(margins.height) {
        return None;
    }
    let i = 4 * (v as usize * margins.width as usize + u as usize);
    Some([
        margins.rgba[i],
        margins.rgba[i + 1],
        margins.rgba[i + 2],
        margins.rgba[i + 3],
    ])
}

fn margin_at(margins: &Margins, x: f64, z: f64) -> Option<[u8; 4]> {
    let u = ((x - margins.origin[0]) / margins.cell).floor() as i64;
    let v = ((z - margins.origin[1]) / margins.cell).floor() as i64;
    margin_px(margins, u, v)
}

fn trail_clearance_m(pixel0: u8) -> f64 {
    if pixel0 == 255 {
        Margins::TRAIL_RANGE + 1.0
    } else {
        (f64::from(pixel0) - 128.0) / 127.0 * Margins::TRAIL_RANGE
    }
}

fn slope_grad(ground: &dyn Fn(f64, f64) -> f64, x: f64, z: f64, radius: f64) -> [f64; 2] {
    [
        (ground(x + radius, z) - ground(x - radius, z)) / (2.0 * radius),
        (ground(x, z + radius) - ground(x, z - radius)) / (2.0 * radius),
    ]
}

fn in_conservatory_valley(x: f64, z: f64) -> bool {
    let inv = 1.0 / eo_data::groundscale::scale().max(1e-6);
    let (sx, sz) = (x * inv, z * inv);
    (-3710.0..=-3470.0).contains(&sx) && (575.0..=735.0).contains(&sz)
}

fn in_polo_fields(x: f64, z: f64) -> bool {
    let inv = 1.0 / eo_data::groundscale::scale().max(1e-6);
    let (sx, sz) = (x * inv, z * inv);
    (-6760.0..=-6200.0).contains(&sx) && (915.0..=1185.0).contains(&sz)
}

fn in_woodland_focus_zone(x: f64, z: f64) -> bool {
    let inv = 1.0 / eo_data::groundscale::scale().max(1e-6);
    let (sx, sz) = (x * inv, z * inv);
    // Strawberry Hill / Blue Heron Lake slopes and North Lake woodland banks.
    ((-5240.0..=-4760.0).contains(&sx) && (920.0..=1250.0).contains(&sz))
        || ((-7430.0..=-7130.0).contains(&sx) && (805.0..=1055.0).contains(&sz))
}

fn in_furniture_focus_zone(x: f64, z: f64) -> bool {
    let inv = 1.0 / eo_data::groundscale::scale().max(1e-6);
    let (sx, sz) = (x * inv, z * inv);
    // Conservatory Valley, Blue Heron Lake / Strawberry Hill, North Lake, and Polo Fields approaches.
    ((-3710.0..=-3480.0).contains(&sx) && (590.0..=720.0).contains(&sz))
        || ((-5200.0..=-4840.0).contains(&sx) && (960.0..=1230.0).contains(&sz))
        || ((-7410.0..=-7160.0).contains(&sx) && (815.0..=1040.0).contains(&sz))
        || ((-6680.0..=-6280.0).contains(&sx) && (935.0..=1140.0).contains(&sz))
}

/// A woodland ivy patch's tint from its two draws (0..1). With `--ivy-albedo` (its
/// leaves the ground-plants table's ivy colours) the North Lake bank's ivy tint
/// (park/north_bank.rs, its `WoodlandIvy`: shade 0.82-1.06 x [0.94, 1.04, 0.92]), on
/// average about [0.88, 0.98, 0.86]: a little under 1, not centred on it. Off, the
/// 0.58-0.86 shade drawn before (on average about [0.68, 0.69, 0.62]), which darkened the
/// patch a second time over the renderer's own shadow and occlusion. The tint is the
/// whole model's, so with `--ivy-albedo` the patch's runners and fernlets, which keep
/// their old mesh colours, come out about 1.3-1.4x brighter too, as the North Lake bank
/// already draws them.
fn ivy_tint(detail: PlantDetail, shade: f64, warm: f64) -> [f32; 3] {
    if detail.ivy_albedo {
        let shade = (0.82 + 0.24 * shade) as f32;
        [shade * 0.94, shade * 1.04, shade * 0.92]
    } else {
        let shade = (0.58 + 0.28 * shade) as f32;
        let warm = (0.90 + 0.10 * warm) as f32;
        [shade * warm, shade * 0.96, shade * 0.86]
    }
}

// ---- (`--turf-sward`) the park's surveyed open lawn as the sward's lawn map ----------------

/// With `--turf-sward`, Golden Gate Park's surveyed open lawn joins the sward's lawn map
/// ([`SwardMap`], eo-landmarks `GroundCover::sward_lawn_at`, eo-render `lawn_blades.rs`) and the
/// park's 3D lawn mats ([`Form::LawnSward`]) give way to it; this switch restores the sward of
/// before (the mapped lawns only: OSM `landuse=grass`, gardens and tended parks, so the park,
/// whose mapped grass is 2.3 % of its area, got no blades) and the mats.
pub const NO_SWARD_PARK_MAP_SWITCH: &str = "--no-sward-park-map";

static TURF_SWARD: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
static SWARD_MAP: OnceLock<SwardMap> = OnceLock::new();

/// eo-app tells whether the mown sward draws (`--turf-sward`), before it builds the park.
pub fn set_turf_sward(on: bool) {
    TURF_SWARD.store(on, std::sync::atomic::Ordering::Relaxed);
}

/// Whether the park's open lawn feeds the sward's lawn map: `--turf-sward` (as eo-app told
/// [`set_turf_sward`]) and not [`NO_SWARD_PARK_MAP_SWITCH`].
pub fn sward_park_map() -> bool {
    static OFF: OnceLock<bool> = OnceLock::new();
    TURF_SWARD.load(std::sync::atomic::Ordering::Relaxed)
        && !*OFF.get_or_init(|| std::env::args().any(|a| a == NO_SWARD_PARK_MAP_SWITCH))
}

/// The park's lawn map, once the park build installed it ([`place`] with [`sward_park_map`]).
pub fn sward_map() -> Option<&'static SwardMap> {
    SWARD_MAP.get()
}

/// The open-lawn thresholds the park's lawn mats were placed with (the 4 m survey,
/// `golden-gate-park-ground.bin.gz`: overhead cover from the canopy polygons and the LiDAR
/// surface heights, open-ground greenness from the May 2022 NAIP red and near infrared).
pub const OPEN_LAWN_CANOPY_MAX: f32 = 0.34;
pub const OPEN_LAWN_GREEN_MIN: f32 = 0.30;
/// The least trail clearance byte (`Margins` red: 128 + 127 d / `Margins::TRAIL_RANGE`):
/// about 0.33 m clear of a trail's edge.
pub const OPEN_LAWN_TRAIL_BYTE: u8 = 142;

/// The park's open-lawn test, the one its lawn mats were placed with: clear of the trails
/// (`pixel[0]`), off the lake banks' reach (`pixel[1]` 255) and the upper running surface, not
/// in a Conservatory bed, and under open sky on green or mown ground by the survey.
pub fn open_lawn(pixel: [u8; 4], sample: Option<crate::park_ground_cover::GroundSample>, in_bed: bool) -> bool {
    let on_upper_track = pixel[1] == 255 && pixel[3] != 255;
    if on_upper_track || pixel[0] < OPEN_LAWN_TRAIL_BYTE || pixel[1] != 255 || in_bed {
        return false;
    }
    let mown = pixel[2] == 0 && pixel[3] == 255;
    sample.is_some_and(|s| s.canopy < OPEN_LAWN_CANOPY_MAX && (mown || s.green.unwrap_or(0.0) >= OPEN_LAWN_GREEN_MIN))
}

/// Golden Gate Park's open lawn ([`open_lawn`]) on a grid of two margin cells (2 m at 1.0x,
/// 2.5 m at 1.25x: the sward's vertex step), for the sward's lawn map.
#[derive(Clone, Debug)]
pub struct SwardMap {
    origin: [f64; 2],
    cell: f64,
    width: u32,
    height: u32,
    bits: Vec<u64>,
    lawn: usize,
    digest: u64,
}

impl SwardMap {
    /// The map of `margins`'s extent, each cell's test at its centre: `pixel` its margin
    /// pixel, `sample` the survey there, `in_bed` a Conservatory bed, `dry` the park's dry
    /// ground (asked only of cells that pass the rest).
    pub fn build(
        margins: &Margins,
        sample: &dyn Fn(f64, f64) -> Option<crate::park_ground_cover::GroundSample>,
        in_bed: &dyn Fn(f64, f64) -> bool,
        dry: &dyn Fn(f64, f64) -> bool,
    ) -> Self {
        let cell = 2.0 * margins.cell;
        let (width, height) = (margins.width.div_ceil(2), margins.height.div_ceil(2));
        let mut bits = vec![0u64; (width as usize * height as usize).div_ceil(64)];
        let mut lawn = 0;
        for v in 0..height {
            for u in 0..width {
                let x = margins.origin[0] + (f64::from(u) + 0.5) * cell;
                let z = margins.origin[1] + (f64::from(v) + 0.5) * cell;
                let Some(pixel) = margin_at(margins, x, z) else { continue };
                if open_lawn(pixel, sample(x, z), in_bed(x, z)) && dry(x, z) {
                    let i = v as usize * width as usize + u as usize;
                    bits[i / 64] |= 1 << (i % 64);
                    lawn += 1;
                }
            }
        }
        let digest = {
            use std::hash::{Hash, Hasher};
            let mut h = std::collections::hash_map::DefaultHasher::new();
            (margins.origin.map(f64::to_bits), cell.to_bits(), width, height, &bits).hash(&mut h);
            h.finish()
        };
        Self { origin: margins.origin, cell, width, height, bits, lawn, digest }
    }

    /// Whether (x, z) is on the park's open lawn.
    pub fn at(&self, x: f64, z: f64) -> bool {
        let u = ((x - self.origin[0]) / self.cell).floor();
        let v = ((z - self.origin[1]) / self.cell).floor();
        if u < 0.0 || v < 0.0 || u >= f64::from(self.width) || v >= f64::from(self.height) {
            return false;
        }
        let i = v as usize * self.width as usize + u as usize;
        self.bits[i / 64] >> (i % 64) & 1 == 1
    }

    /// The open-lawn cells and their area (m2).
    pub fn lawn_cells(&self) -> (usize, f64) {
        (self.lawn, self.lawn as f64 * self.cell * self.cell)
    }

    /// A digest of the map (the lawn blades' cache key).
    pub fn digest(&self) -> u64 {
        self.digest
    }
}

pub fn place(
    margins: &Margins,
    cover: &GroundCoverField,
    ground: &dyn Fn(f64, f64) -> f64,
    dry: &dyn Fn(f64, f64) -> bool,
    mut emit: impl FnMut(Plant),
) -> [usize; FORMS.len()] {
    let detail = crate::vegetation::plant_detail();
    let mut counts = [0; FORMS.len()];
    let garden = garden_exclusions();
    let scale = eo_data::groundscale::scale();
    let mut furniture_sites: Vec<(f64, f64, Form)> = Vec::new();
    // (`--turf-sward`, unless `--no-sward-park-map`) the open lawn the mats are placed on
    // becomes the sward's lawn map, and the sward draws it in their place.
    let sward_map = sward_park_map();
    if sward_map {
        let t = std::time::Instant::now();
        let map = SwardMap::build(
            margins,
            &|x, z| cover.sample(x, z),
            &|x, z| garden.is_some_and(|g| g.contains_scaled(x, z, 0.52)),
            dry,
        );
        let (cells, area) = map.lawn_cells();
        eprintln!(
            "park verge: sward park map: {cells} open-lawn cells, {:.2} km2, in place of the lawn mats ({:.0} ms)",
            area * 1e-6,
            t.elapsed().as_secs_f64() * 1e3
        );
        let _ = SWARD_MAP.set(map);
    }

    for (i, pixel) in margins.rgba.chunks_exact(4).enumerate() {
        // Reject the separately encoded upper running surface (pixel[3] != 255 when pixel[1] == 255).
        let on_upper_track = pixel[1] == 255 && pixel[3] != 255;
        if on_upper_track || pixel[0] < 138 {
            continue;
        }
        let (u, v) = (
            (i % margins.width as usize) as i64,
            (i / margins.width as usize) as i64,
        );
        let r = |k| hash(u, v, k);
        let mown = pixel[1] == 255 && pixel[2] == 0 && pixel[3] == 255;
        let on_shoulder = (151..255).contains(&pixel[0]) && pixel[1] == 255 && pixel[3] == 255;
        let cell_x = margins.origin[0] + (u as f64 + 0.5) * margins.cell;
        let cell_z = margins.origin[1] + (v as f64 + 0.5) * margins.cell;

        // 1. Original dry path-shoulder verge flora, litter, and foraging blackbirds.
        if on_shoulder {
            let colony = hash(u / 6, v / 6, 9312);
            let choice = r(9313);
            let form = if choice < 0.0003 && pixel[0] < 205 {
                if r(9314) < 0.78 {
                    Some(Form::Paper)
                } else {
                    Some(Form::Cup)
                }
            } else if (0.001..0.0018).contains(&choice) && pixel[0] >= 183 {
                if r(9315) < 0.52 {
                    Some(Form::Cock)
                } else {
                    Some(Form::Hen)
                }
            } else if choice < 0.06 + 0.45 * colony * colony {
                let species = hash(u / 4, v / 4, 9316);
                if species < 0.25 && colony > 0.42 {
                    Some(Form::Daisy)
                } else if species < 0.52 && colony > 0.32 {
                    Some(Form::Clover)
                } else if species > 0.76 && pixel[0] < 217 {
                    Some(Form::Plantain)
                } else {
                    Some(Form::BentGrass)
                }
            } else {
                None
            };
            if let Some(form) = form {
                let count = if matches!(form, Form::Daisy | Form::Clover) {
                    1 + (3.0 * r(9317)) as usize
                } else {
                    1
                };
                let cx = margins.origin[0] + (u as f64 + 0.21 + 0.58 * r(9318)) * margins.cell;
                let cz = margins.origin[1] + (v as f64 + 0.21 + 0.58 * r(9319)) * margins.cell;
                for n in 0..count {
                    let noise = |salt| r(salt + 43 * n as u32);
                    let angle = noise(9320) * std::f64::consts::TAU;
                    let spread = if n == 0 {
                        0.0
                    } else {
                        0.11 + 0.33 * noise(9321)
                    };
                    let (x, z) = (cx + spread * angle.cos(), cz + spread * angle.sin());
                    if garden.is_some_and(|g| g.contains_scaled(x, z, 0.30)) {
                        continue;
                    }
                    let Some(s) = cover.sample(x, z) else {
                        continue;
                    };
                    let green = s.green.unwrap_or(0.);
                    let bird = matches!(form, Form::Cock | Form::Hen);
                    if s.canopy > (if bird { 0.35 } else { 0.65 })
                        || (!mown && green < if form.is_plant() || bird { 0.20 } else { 0.08 })
                        || !dry(x, z)
                    {
                        continue;
                    }
                    let grad = slope_grad(ground, x, z, 0.14);
                    if grad[0].hypot(grad[1]) > if bird { 0.22 } else { 0.55 } {
                        continue;
                    }
                    let size = if bird {
                        0.96 + 0.08 * noise(9323)
                    } else {
                        0.82 + 0.40 * noise(9323)
                    } as f32;
                    let tone = (0.86 + 0.24 * noise(9324)) as f32;
                    let height = if mown && form.is_plant() {
                        size * 0.72
                    } else {
                        size
                    };
                    emit(Plant {
                        kind: Kind::Verge(form),
                        pos: [x, ground(x, z), z],
                        yaw: std::f64::consts::TAU * noise(9325),
                        scale: [size, height, size],
                        rank: noise(9326) as f32,
                        tint: [tone, tone, tone],
                        grad: grad.map(|g| g as f32),
                        tip: TIP_NONE,
                    });
                    counts[form as usize] += 1;
                }
            }
        }

        // 2. Dense near-field 3D lawn sward on Conservatory Valley lawns, Polo Fields,
        // and open mown park turf. Rendered via bespoke velvety `lawn_sward` mesh
        // with smooth GPU distance thinning (22..66 m) in props_draw.wgsl.
        let in_hero_lawn = in_conservatory_valley(cell_x, cell_z) || in_polo_fields(cell_x, cell_z);
        let lawn_slot = if in_hero_lawn {
            // ~2.5 m pitch with ~3.8 m patch diameter for seamless Conservatory & Polo lawns.
            u.rem_euclid(2) == 0 && v.rem_euclid(2) == 0
        } else if pixel[0] < 236 {
            // ~3.75 m pitch along walkable pathside turf strips.
            u.rem_euclid(3) == 0 && v.rem_euclid(3) == 0
        } else {
            // ~5.0 m pitch with wide overlapping mats across interior meadows.
            u.rem_euclid(4) == 0 && v.rem_euclid(4) == 0
        };
        if lawn_slot && pixel[0] >= 142 && pixel[1] == 255 {
            let x = margins.origin[0] + (u as f64 + 0.18 + 0.64 * r(9401)) * margins.cell;
            let z = margins.origin[1] + (v as f64 + 0.18 + 0.64 * r(9402)) * margins.cell;
            let clear_m = trail_clearance_m(pixel[0]);
            // Scale patch diameter gracefully near paved path & flowerbed borders so zero blades cross onto asphalt or soil beds.
            let near_bed = garden.is_some_and(|g| g.contains_scaled(x, z, 1.50));
            let in_bed = garden.is_some_and(|g| g.contains_scaled(x, z, 0.52));
            if !in_bed && dry(x, z) {
                if let Some(s) = cover.sample(x, z) {
                    let green = s.green.unwrap_or(0.0);
                    let open_lawn = s.canopy < 0.34 && (mown || green >= 0.30);
                    if open_lawn {
                        let grad = slope_grad(ground, x, z, 0.35);
                        if grad[0].hypot(grad[1]) < 0.42 {
                            // Smooth multi-scale natural turf mottle & subtle mowing variation.
                            let patch = field(x / scale, z / scale, 11.0, 9411) as f32;
                            let micro = field(x / scale, z / scale, 3.2, 9412) as f32;
                            let lush = (0.50 + 0.50 * green.clamp(0.0, 1.0)).clamp(0.50, 1.0);
                            let val = (0.90 + 0.18 * patch + 0.08 * (micro - 0.5)) * (0.88 + 0.18 * lush);
                            let warm = (0.5 - micro) * 0.10;
                            // Calibrated 1:1 to low-profile feathery lawn_sward & park_materials turf albedo.
                            let tint = [
                                (0.98 * val * (1.0 + warm)).clamp(0.76, 1.28),
                                (1.04 * val).clamp(0.82, 1.36),
                                (0.92 * val * (1.0 - warm * 0.7)).clamp(0.70, 1.22),
                            ];
                            let edge_fit = ((clear_m / 1.60).clamp(0.46, 1.0)
                                * if near_bed { 0.62 } else { 1.0 }) as f32;
                            let base_spread = if in_hero_lawn {
                                (1.18 + 0.30 * r(9403)) as f32
                            } else if pixel[0] < 236 {
                                (1.36 + 0.34 * r(9403)) as f32
                            } else {
                                (1.60 + 0.38 * r(9403)) as f32
                            };
                            let spread = (base_spread * edge_fit).max(0.48);
                            let height = (0.82 + 0.30 * r(9404) * (0.80 + 0.40 * f64::from(patch))) as f32;
                            // (with the sward's park map the sward is this lawn: no mat over it)
                            if !sward_map {
                                emit(Plant {
                                    kind: Kind::Verge(Form::LawnSward),
                                    pos: [x, ground(x, z), z],
                                    yaw: std::f64::consts::TAU * r(9405),
                                    scale: [spread, height, spread],
                                    rank: r(9406) as f32,
                                    tint,
                                    grad: grad.map(|g| g.clamp(-0.6, 0.6) as f32),
                                    tip: TIP_NONE,
                                });
                                counts[Form::LawnSward as usize] += 1;
                            }

                            // Occasional white clover & English daisy flecks inside sunlit lawns.
                            let forb_colony = field(x / scale, z / scale, 5.5, 9421);
                            if forb_colony > 0.60 && r(9422) < if in_hero_lawn { 0.20 } else { 0.08 } {
                                let forb = if r(9423) < 0.58 {
                                    Form::Clover
                                } else {
                                    Form::Daisy
                                };
                                let fx = x + (r(9424) - 0.5) * 0.85;
                                let fz = z + (r(9425) - 0.5) * 0.85;
                                if !garden.is_some_and(|g| g.contains_scaled(fx, fz, 0.45)) && dry(fx, fz) {
                                    let fsize = (0.82 + 0.38 * r(9426)) as f32;
                                    let ftone = (0.90 + 0.20 * r(9427)) as f32;
                                    emit(Plant {
                                        kind: Kind::Verge(forb),
                                        pos: [fx, ground(fx, fz), fz],
                                        yaw: std::f64::consts::TAU * r(9428),
                                        scale: [fsize, fsize * 0.85, fsize],
                                        rank: r(9429) as f32,
                                        tint: [ftone, ftone, ftone],
                                        grad: grad.map(|g| g as f32),
                                        tip: TIP_NONE,
                                    });
                                    counts[forb as usize] += 1;
                                }
                            }
                        }
                    }
                }
            }
        }

        // 3. Woodland coastal ivy / sorrel groundcover, weathered fallen eucalyptus logs,
        // and mossy surface root flares on shaded & sunlit wooded slopes (Strawberry Hill,
        // Blue Heron Lake woods, North Lake banks) and shaded woodland trail margins.
        // Path clearance gates (`pixel[0] >= 168 / 184 / 194`) guarantee zero encroachment.
        let in_wood_focus = in_woodland_focus_zone(cell_x, cell_z);
        let wood_slot = if in_wood_focus {
            (u + v).rem_euclid(2) == 0
        } else {
            u.rem_euclid(5) == 0 && v.rem_euclid(5) == 0
        };
        if wood_slot && pixel[0] >= 168 {
            let x = margins.origin[0] + (u as f64 + 0.15 + 0.70 * r(9501)) * margins.cell;
            let z = margins.origin[1] + (v as f64 + 0.15 + 0.70 * r(9502)) * margins.cell;
            if !garden.is_some_and(|g| g.contains_scaled(x, z, 0.90)) && dry(x, z) {
                if let Some(s) = cover.sample(x, z) {
                    let bank_near = pixel[1] < 190;
                    let grad = slope_grad(ground, x, z, 0.45);
                    let slope = grad[0].hypot(grad[1]);
                    let wooded_site = if in_wood_focus {
                        !mown && (s.canopy >= 0.06 || slope >= 0.11 || bank_near)
                    } else {
                        s.canopy >= 0.28 || (bank_near && s.canopy >= 0.16)
                    };
                    if wooded_site && slope < 0.95 {
                        let drift = field(x / scale, z / scale, 10.5, 9511);
                        if pixel[0] >= 184 {
                            let base_ivy = if in_wood_focus {
                                0.56 + 0.36 * f64::from(s.canopy).max(0.34)
                            } else {
                                0.24 + 0.56 * f64::from(s.canopy)
                            };
                            let ivy_prob = (base_ivy + if bank_near { 0.16 } else { 0.0 })
                                * (0.46 + 0.82 * drift);
                            if r(9503) < ivy_prob {
                                let spread = if in_wood_focus {
                                    (1.04 + 0.44 * r(9504)) as f32
                                } else {
                                    (1.08 + 0.48 * r(9504)) as f32
                                };
                                let height = (0.82 + 0.42 * r(9505)) as f32;
                                emit(Plant {
                                    kind: Kind::Verge(Form::WoodlandIvy),
                                    pos: [x, ground(x, z) - 0.025, z],
                                    yaw: std::f64::consts::TAU * r(9508),
                                    scale: [spread, height, spread],
                                    rank: r(9509) as f32,
                                    tint: ivy_tint(detail, r(9506), r(9507)),
                                    grad: grad.map(|g| g.clamp(-0.95, 0.95) as f32),
                                    tip: TIP_NONE,
                                });
                                counts[Form::WoodlandIvy as usize] += 1;
                            }
                        }
                        // Decoupled weathered mossy fallen eucalyptus/cypress logs nestled among ferns & ivy.
                        if pixel[0] >= 194
                            && (if in_wood_focus {
                                u.rem_euclid(2) == 0 && (s.canopy >= 0.12 || slope >= 0.14)
                            } else {
                                s.canopy >= 0.44
                            })
                            && (0.06..0.72).contains(&slope)
                            && r(9520) < if in_wood_focus { 0.16 } else { 0.045 }
                        {
                            let lx = x + (r(9526) - 0.5) * 0.85;
                            let lz = z + (r(9527) - 0.5) * 0.85;
                            if dry(lx, lz) && !garden.is_some_and(|g| g.contains_scaled(lx, lz, 1.10)) {
                                let lgrad = slope_grad(ground, lx, lz, 0.45);
                                let lslope = lgrad[0].hypot(lgrad[1]);
                                let len = (1.02 + 0.58 * r(9521)) as f32;
                                let girth = (0.94 + 0.40 * r(9522)) as f32;
                                let tone = (0.88 + 0.22 * r(9523)) as f32;
                                let yaw = if lslope > 0.18 {
                                    lgrad[1].atan2(-lgrad[0]) + (r(9524) - 0.5) * 0.85
                                } else {
                                    std::f64::consts::TAU * r(9524)
                                };
                                emit(Plant {
                                    kind: Kind::Verge(Form::FallenLog),
                                    pos: [lx, ground(lx, lz) - 0.040, lz],
                                    yaw,
                                    scale: [girth, girth, len],
                                    rank: r(9525) as f32,
                                    tint: [tone, tone, tone],
                                    grad: lgrad.map(|g| g.clamp(-0.65, 0.65) as f32),
                                    tip: TIP_NONE,
                                });
                                counts[Form::FallenLog as usize] += 1;
                            }
                        }
                        // Gnarled mossy eucalyptus/cypress root flares along shaded trail verges & hillside woods.
                        let near_trail_verge = (168..=194).contains(&pixel[0]);
                        let root_prob = if in_wood_focus {
                            if near_trail_verge { 0.16 } else { 0.10 }
                        } else {
                            0.045
                        };
                        if (s.canopy >= 0.10 || slope >= 0.12) && r(9540) < root_prob {
                            let rx = x + (r(9541) - 0.5) * 0.65;
                            let rz = z + (r(9542) - 0.5) * 0.65;
                            if dry(rx, rz) && !garden.is_some_and(|g| g.contains_scaled(rx, rz, 0.95)) {
                                let rgrad = slope_grad(ground, rx, rz, 0.35);
                                let spread = (0.92 + 0.48 * r(9543)) as f32;
                                let rh = (0.90 + 0.38 * r(9544)) as f32;
                                let tone = (0.86 + 0.22 * r(9545)) as f32;
                                emit(Plant {
                                    kind: Kind::Verge(Form::MossyRoots),
                                    pos: [rx, ground(rx, rz) - 0.030, rz],
                                    yaw: std::f64::consts::TAU * r(9546),
                                    scale: [spread, rh, spread],
                                    rank: r(9547) as f32,
                                    tint: [tone, tone, tone],
                                    grad: rgrad.map(|g| g.clamp(-0.85, 0.85) as f32),
                                    tip: TIP_NONE,
                                });
                                counts[Form::MossyRoots as usize] += 1;
                            }
                        }
                    }
                }
            }
        }

        // 4. Authentic Golden Gate Park pathside furniture (timber-slat benches,
        // dark-green fluted Victorian lampposts, and park bollards) strictly clear
        // of walkable pavement and aligned neatly to the mapped path edge.
        if (170..=214).contains(&pixel[0])
            && pixel[1] >= 120
            && !mown
            && u.rem_euclid(2) == 0
            && v.rem_euclid(2) == 0
        {
            let focus = in_furniture_focus_zone(cell_x, cell_z);
            let roll = r(9601);
            let want = if roll < if focus { 0.042 } else { 0.008 } {
                Some(Form::ParkBench)
            } else if roll < if focus { 0.078 } else { 0.015 } {
                Some(Form::ParkLamp)
            } else if roll < if focus { 0.118 } else { 0.022 } {
                Some(Form::ParkBollard)
            } else {
                None
            };
            if let Some(form) = want {
                let x = margins.origin[0] + (u as f64 + 0.35 + 0.30 * r(9602)) * margins.cell;
                let z = margins.origin[1] + (v as f64 + 0.35 + 0.30 * r(9603)) * margins.cell;
                if garden.is_some_and(|g| g.contains_scaled(x, z, 1.35)) || !dry(x, z) {
                    continue;
                }
                let grad = slope_grad(ground, x, z, 0.55);
                let max_slope = match form {
                    Form::ParkBench => 0.22,
                    Form::ParkLamp => 0.34,
                    _ => 0.38,
                };
                if grad[0].hypot(grad[1]) > max_slope {
                    continue;
                }
                // Compute outward path gradient so benches face directly toward the mapped path.
                let px_l = margin_px(margins, u - 1, v).map_or(pixel[0], |p| p[0]);
                let px_r = margin_px(margins, u + 1, v).map_or(pixel[0], |p| p[0]);
                let px_u = margin_px(margins, u, v - 1).map_or(pixel[0], |p| p[0]);
                let px_d = margin_px(margins, u, v + 1).map_or(pixel[0], |p| p[0]);
                let dx = f64::from(px_l) - f64::from(px_r);
                let dz = f64::from(px_u) - f64::from(px_d);
                if dx.hypot(dz) < 4.0 {
                    continue;
                }
                let yaw = dx.atan2(dz);
                let (sy, cy) = yaw.sin_cos();
                let (side_x, side_z) = (cy, -sy);
                // Verify all footprint corners stay strictly off walkable pavement and on dry ground.
                let (half_w, half_d, min_clear) = match form {
                    Form::ParkBench => (1.10, 0.55, 0.72),
                    Form::ParkLamp => (0.42, 0.42, 0.68),
                    _ => (0.28, 0.28, 0.55),
                };
                let clear = [
                    (0.0, 0.0),
                    (-half_w, -half_d),
                    (half_w, -half_d),
                    (-half_w, half_d),
                    (half_w, half_d),
                ]
                .into_iter()
                .all(|(lx, lz)| {
                    let cx = x + side_x * lx + sy * lz;
                    let cz = z + side_z * lx + cy * lz;
                    dry(cx, cz)
                        && !garden.is_some_and(|g| g.contains_scaled(cx, cz, 0.85))
                        && margin_at(margins, cx, cz).is_some_and(|p| {
                            p[1] >= 80
                                && !(p[1] == 255 && p[3] != 255)
                                && trail_clearance_m(p[0]) >= min_clear
                        })
                });
                if !clear {
                    continue;
                }
                let min_same = match form {
                    Form::ParkBench => if focus { 18.0 } else { 36.0 },
                    Form::ParkLamp => if focus { 22.0 } else { 42.0 },
                    _ => if focus { 13.0 } else { 28.0 },
                } * scale;
                let min_any = 5.5 * scale;
                if furniture_sites.iter().any(|&(fx, fz, fkind)| {
                    let d = (fx - x).hypot(fz - z);
                    d < min_any || (fkind == form && d < min_same)
                }) {
                    continue;
                }
                let tone = (0.94 + 0.12 * r(9604)) as f32;
                let sc = match form {
                    Form::ParkBench => [1.0, 1.0, 1.0],
                    Form::ParkLamp => [1.0, (0.96 + 0.08 * r(9605)) as f32, 1.0],
                    _ => [1.0, (0.95 + 0.10 * r(9605)) as f32, 1.0],
                };
                // Seat slightly below local minimum corner height so legs/plinths never float.
                let seat_y = if form == Form::ParkBench {
                    ground(x, z)
                        .min(ground(x - side_x * 0.85, z - side_z * 0.85))
                        .min(ground(x + side_x * 0.85, z + side_z * 0.85))
                        - 0.015
                } else {
                    ground(x, z) - 0.02
                };
                emit(Plant {
                    kind: Kind::Verge(form),
                    pos: [x, seat_y, z],
                    yaw,
                    scale: sc,
                    rank: r(9606) as f32,
                    tint: [tone, tone, tone],
                    grad: [0.0; 2],
                    tip: TIP_NONE,
                });
                furniture_sites.push((x, z, form));
                counts[form as usize] += 1;
            }
        }
        // 5. Subtle wind-drifted fallen eucalyptus leaves, curled bark ribbons, and fine twigs
        // along shaded park path shoulders (pixel[0] 146..=192 hugs the dry verge just outside
        // blocks_planting pavement bounds) and Conservatory Valley promenade/step edges.
        if (146..=192).contains(&pixel[0]) && pixel[1] >= 20 {
            let in_cons = in_conservatory_valley(cell_x, cell_z);
            let in_wood_focus = in_woodland_focus_zone(cell_x, cell_z);
            let litter_slot = if in_cons || in_wood_focus {
                (u + v).rem_euclid(2) == 0
            } else {
                u.rem_euclid(2) == 0 && v.rem_euclid(2) == 0
            };
            if litter_slot {
                let x = margins.origin[0] + (u as f64 + 0.22 + 0.56 * r(9701)) * margins.cell;
                let z = margins.origin[1] + (v as f64 + 0.22 + 0.56 * r(9702)) * margins.cell;
                // Keep clear of flowerbed soil interiors and Conservatory stair treads while allowing
                // wind-drifted scatter right along path edges and the outer flanks of the steps.
                let blocked_by_garden = garden.is_some_and(|g| {
                    let inv = 1.0 / scale.max(1e-6);
                    let (sx, sz) = (x * inv, z * inv);
                    let on_stairs = sx >= g.stairs.min_x - 0.25
                        && sx <= g.stairs.max_x + 0.25
                        && sz >= g.stairs.min_z - 0.35
                        && sz <= g.stairs.max_z + 0.25;
                    let in_bed = g.beds.iter().any(|(b, ring)| {
                        sx >= b.min_x - 0.35
                            && sx <= b.max_x + 0.35
                            && sz >= b.min_z - 0.35
                            && sz <= b.max_z + 0.35
                            && (point_in_ring(ring, sx, sz) || ring_distance(ring, sx, sz) <= 0.35)
                    });
                    on_stairs || in_bed
                });
                if !blocked_by_garden && dry(x, z) {
                    if let Some(s) = cover.sample(x, z) {
                        let wind_drift = field(x / scale, z / scale, 6.5, 9711);
                        let near_shoulder = (146..=174).contains(&pixel[0]);
                        let prob = if in_cons && near_shoulder {
                            // Subtle wind-collected eucalyptus leaves & bark flecks along Conservatory path edges & step flanks.
                            (0.24 + 0.30 * wind_drift) * if s.canopy > 0.08 { 1.30 } else { 0.92 }
                        } else if in_wood_focus && near_shoulder {
                            // Shaded Blue Heron Lake / Strawberry Hill & North Lake trail dirt shoulders.
                            0.34 + 0.44 * f64::from(s.canopy).max(0.30) * wind_drift
                        } else if s.canopy >= 0.16 {
                            (0.08 + 0.24 * f64::from(s.canopy) * wind_drift)
                                * if near_shoulder { 1.45 } else { 0.72 }
                        } else {
                            0.0
                        };
                        if prob > 0.0 && r(9703) < prob {
                            let grad = slope_grad(ground, x, z, 0.28);
                            if grad[0].hypot(grad[1]) < 0.48 {
                                let clear_m = trail_clearance_m(pixel[0]);
                                let verge_lift = crate::park::PAVEMENT_LIFT_M
                                    * (1.0 - (clear_m / 0.65).clamp(0.0, 1.0));
                                let spread = (0.76 + 0.50 * r(9704)) as f32;
                                let tone = (0.88 + 0.24 * r(9705)) as f32;
                                let warm = (0.94 + 0.14 * r(9706)) as f32;
                                emit(Plant {
                                    kind: Kind::Verge(Form::LeafLitter),
                                    pos: [x, ground(x, z) + verge_lift + 0.008, z],
                                    yaw: std::f64::consts::TAU * r(9707),
                                    scale: [spread, 1.0, spread],
                                    rank: r(9708) as f32,
                                    tint: [tone * warm, tone, tone * (1.06 - 0.10 * warm)],
                                    grad: grad.map(|g| g.clamp(-0.6, 0.6) as f32),
                                    tip: TIP_NONE,
                                });
                                counts[Form::LeafLitter as usize] += 1;
                            }
                        }
                    }
                }
            }
        }
    }
    counts
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn form_indices_preserve_blackbird_pair_and_plumb_furniture_partition() {
        assert_eq!(Form::Cock as u8 + 1, Form::Hen as u8);
        for (idx, &form) in FORMS.iter().enumerate() {
            assert_eq!(form as usize, idx);
        }
        assert_eq!(Form::LawnSward as u32, 6);
        assert_eq!(Form::LeafLitter as u32, 9);
        assert_eq!(Form::MossyRoots as u32, 10);
        assert!((Form::LawnSward as u8) < Form::Cock as u8);
        assert!((Form::WoodlandIvy as u8) < Form::Cock as u8);
        assert!((Form::FallenLog as u8) < Form::Cock as u8);
        assert!((Form::LeafLitter as u8) < Form::Cock as u8);
        assert!((Form::MossyRoots as u8) < Form::Cock as u8);
        assert!((Form::ParkBench as u8) > Form::Hen as u8);
        assert!((Form::ParkLamp as u8) > Form::Hen as u8);
        assert!((Form::ParkBollard as u8) > Form::Hen as u8);
        assert!(Form::LawnSward.is_plant());
        assert!(Form::WoodlandIvy.is_plant());
        assert!(!Form::FallenLog.is_plant());
        assert!(!Form::LeafLitter.is_plant());
        assert!(!Form::MossyRoots.is_plant());
        assert!(!Form::ParkBench.is_plant());
        assert!(!Form::ParkLamp.is_plant());
        assert!(!Form::ParkBollard.is_plant());
    }

    #[test]
    fn ivy_tint_off_is_the_old_shade_and_on_is_the_north_lake_banks() {
        let mut mean = [0.0f32; 3];
        let n = 21;
        for i in 0..n {
            for j in 0..n {
                let (s, w) = (i as f64 / (n - 1) as f64, j as f64 / (n - 1) as f64);
                // off: exactly the tint the planting drew before (written the old way)
                let shade = (0.58 + 0.28 * s) as f32;
                let warm = (0.90 + 0.10 * w) as f32;
                assert_eq!(ivy_tint(PlantDetail::NONE, s, w), [shade * warm, shade * 0.96, shade * 0.86]);
                assert_eq!(ivy_tint(PlantDetail { ivy_albedo: false, ..PlantDetail::ALL }, s, w), ivy_tint(PlantDetail::NONE, s, w));
                // on: the North Lake bank's ivy tint (park/north_bank.rs, written its way)
                let shade = (0.82 + 0.24 * s) as f32;
                let on = ivy_tint(PlantDetail::ALL, s, w);
                assert_eq!(on, [shade * 0.94, shade * 1.04, shade * 0.92]);
                for k in 0..3 {
                    mean[k] += on[k] / (n * n) as f32;
                }
            }
        }
        // its mean: 0.94 x [0.94, 1.04, 0.92], under 1 in every channel
        let want = [0.94 * 0.94, 0.94 * 1.04, 0.94 * 0.92];
        assert!(mean.iter().zip(want).all(|(m, w)| (m - w).abs() < 1e-3), "{mean:?}");
        assert!(mean.iter().all(|&m| m < 1.0), "{mean:?}");
    }

    #[test]
    fn conservatory_garden_exclusions_load_and_reject_bed_interiors() {
        let ex = GardenExclusions::load().expect("conservatory garden exclusions");
        assert!(!ex.beds.is_empty());
        // Center of the eastern scarlet-sage nectar bed (way 1168986301).
        let [x, z] = eo_data::groundscale::plan([-3551.1, 673.2]);
        assert!(ex.contains_scaled(x, z, 0.25));
        // Open lawn well west of the beds.
        let [lx, lz] = eo_data::groundscale::plan([-3650.0, 665.0]);
        assert!(!ex.contains_scaled(lx, lz, 0.25));
    }

    #[test]
    fn the_sward_map_is_the_lawn_mats_open_lawn_test() {
        use crate::park_ground_cover::GroundSample;
        let s = |canopy, green| Some(GroundSample { canopy, green });
        let clear = [255, 255, 255, 255];
        // the survey's thresholds
        assert!(open_lawn(clear, s(0.0, Some(0.30)), false));
        assert!(!open_lawn(clear, s(0.0, Some(0.29)), false), "too little green");
        assert!(!open_lawn(clear, s(0.34, Some(0.9)), false), "under the crowns");
        assert!(!open_lawn(clear, s(0.0, None), false), "unobserved ground (closed canopy, shadow, off the park)");
        assert!(!open_lawn(clear, None, false), "off the survey");
        // a mown shoulder needs no green; the margins and beds keep it off trails, banks and beds
        assert!(open_lawn([255, 255, 0, 255], s(0.0, None), false), "mown shoulder");
        assert!(!open_lawn([141, 255, 255, 255], s(0.0, Some(0.9)), false), "within a trail's clearance");
        assert!(open_lawn([142, 255, 255, 255], s(0.0, Some(0.9)), false));
        assert!(!open_lawn([255, 254, 255, 255], s(0.0, Some(0.9)), false), "within a lake bank's reach");
        assert!(!open_lawn([255, 255, 255, 254], s(0.0, Some(0.9)), false), "the upper running surface");
        assert!(!open_lawn(clear, s(0.0, Some(0.9)), true), "a Conservatory bed");

        // the map: two margin cells a cell, each tested at its centre, `dry` asked last
        let mut margins = Margins::new(Bounds { min_x: 0.0, max_x: 40.0, min_z: 0.0, max_z: 20.0 });
        margins.rgba.fill(255);
        let lawn = |x: f64, _z: f64| s(0.1, Some(if x < 20.0 { 0.8 } else { 0.1 }));
        let map = SwardMap::build(&margins, &lawn, &|_, _| false, &|x, _| x > 2.0);
        assert_eq!(map.cell, 2.0 * margins.cell);
        assert!(map.at(10.0, 10.0) && !map.at(30.0, 10.0), "green west, cured east");
        assert!(!map.at(1.0, 10.0), "not dry");
        assert!(!map.at(10.0, 1.0e4) && !map.at(-1.0e4, 10.0), "off the map");
        let (cells, area) = map.lawn_cells();
        assert!(cells > 0 && (area - cells as f64 * map.cell * map.cell).abs() < 1e-9);
        // every lawn cell agrees with the test at its centre, and the digest follows the cells
        for v in 0..map.height {
            for u in 0..map.width {
                let (x, z) = (map.origin[0] + (f64::from(u) + 0.5) * map.cell, map.origin[1] + (f64::from(v) + 0.5) * map.cell);
                let want = open_lawn(margin_at(&margins, x, z).unwrap(), lawn(x, z), false) && x > 2.0;
                assert_eq!(map.at(x, z), want, "({x}, {z})");
            }
        }
        let other = SwardMap::build(&margins, &lawn, &|_, _| false, &|x, _| x > 4.0);
        assert_ne!(map.digest(), other.digest());
        assert_eq!(map.digest(), SwardMap::build(&margins, &lawn, &|_, _| false, &|x, _| x > 2.0).digest());
    }

    #[test]
    fn the_sward_park_map_waits_for_the_sward() {
        // (nothing in this crate's tests tells it the sward draws)
        assert!(!sward_park_map());
        assert!(sward_map().is_none());
    }
}
