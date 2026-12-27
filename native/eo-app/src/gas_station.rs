//! (`--gas-station`; on in the play look) The hand-built
//! fuel station on 19th Avenue: its canopy, pump islands, dispensers, shop, interior
//! and price pylon, in place of the two building records the city data carries there.
//!
//! The model is `public/assets/buildings/gas-station/gas-station.glb`
//! (`gas-station.provenance.json`), built by `scripts/blender-buildings/gas-station/`
//! and hash-verified at load. It stands on the canopy record's own outline
//! (`267730627`), turned so the model's +Z runs from the street into the lot; the
//! shop record (`267730623`) checks that turn, so the model cannot be laid on the
//! lot the wrong way round.
//!
//! With the switch on the assessor footprint `ds16949` is claimed as well and left
//! out (`main.rs`, `play.rs`): the aerial shows open ground under it, and it would
//! otherwise stand inside the shop and across the rear forecourt.
//!
//! Every exterior surface is a kit finish name, so `eo_render::cc0::kit_class()`
//! routes it through the shared 4K CC0 scans; the light emitters and screens are
//! `gas-*` factor materials, and the glass is blended factor glass so the modelled
//! interior shows through.

use anyhow::{Context, Result, ensure};
use eo_assets::glb::{AlphaMode, CookedModel};
use eo_assets::kit::{BakedMaps, HIGH_RES};
use eo_assets::{AssetRef, KitLibrary};
use eo_player::world::DeckPart;
use eo_render::authored::{
    F_ALPHA_MASK, F_BLEND, F_GLASS, F_NO_ROOF_CLAMP, F_UV0_EMISSIVE, F_UV0_MAPS, F_UV0_SIGN, F_WET_SURFACE,
    GpuMaterial, MaterialTable,
};
use eo_render::scene::{BLEND_BIT, GpuObject, ObjectKind, Scene, Vertex};
use glam::{DVec2, DVec3, Mat3, Vec3};
use serde::Deserialize;
use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};

/// The fuel canopy's record in the city data (`sf-city.json.gz`).
pub const CANOPY_ID: &str = "267730627";
/// The convenience store's record beside it.
pub const SHOP_ID: &str = "267730623";

/// An assessor footprint (`sf-footprints.json.gz`) that puts a 3.9 m building across the
/// station's rear forecourt and through the store's southern third. OpenStreetMap has no
/// building there, the aerial shows open pavement, and the footprint overlaps the store's
/// own outline by 98 m2, so with the station on it is claimed and left out: the lot is
/// open ground there. A wrong footprint is not a building the station should stand inside.
pub const PHANTOM_FOOTPRINT: &str = "ds16949";

/// True when `id` names the assessor footprint the station leaves out with the switch on.
pub fn is_phantom(id: &str) -> bool {
    id.trim_start_matches("sf-building-") == PHANTOM_FOOTPRINT
}

const DIR: &str = "public/assets/buildings/gas-station";
const PROVENANCE_FILE: &str = "gas-station.provenance.json";

/// The forecourt slab stands this far over the drawn ground, so it never z-fights
/// the terrain carpet under it.
const SLAB_LIFT_M: f64 = 0.02;

/// How far the shop record's centre may sit from where the model puts it, in
/// metres. The record is a five-sided outline and the model lays a box on it.
const SHOP_FIT_TOLERANCE_M: f64 = 0.75;

/// True when `id` names one of the two records this station draws.
pub fn owns(id: &str) -> bool {
    let id = id.trim_start_matches("sf-building-");
    id == CANOPY_ID || id == SHOP_ID
}

/// The kit finishes the station adds in memory for this run (`main.rs`, with
/// `--gas-station`), so the generated `kit-material-specs.json` stays untouched;
/// `eo_render::cc0::kit_class` routes each to its verified 4K ambientCG scan.
pub const SOLAR_PANEL_FINISH: &str = "solar-panel";
pub const BRUSHED_STAINLESS_FINISH: &str = "brushed-stainless";
pub const DIAMOND_PLATE_FINISH: &str = "diamond-plate";
pub const ENAMEL_METAL_FINISH: &str = "enamel-metal";
pub const MOLDED_RUBBER_FINISH: &str = "molded-rubber";
pub const WASH_CLOTH_FINISH: &str = "wash-cloth";
pub const FORECOURT_ASPHALT_FINISH: &str = "forecourt-asphalt";
pub const WET_CONCRETE_FINISH: &str = "wet-concrete";
pub const WET_WASH_TILE_FINISH: &str = "wet-wash-tile";

/// Add the station's own kit finishes to the library before any material resolves.
pub fn extend_kit(kit: &mut KitLibrary) -> Result<()> {
    let entries: &[(&str, f64, f64, f64, &str)] = &[
        (SOLAR_PANEL_FINISH, 2.0, 0.16, 0.12, "#0c1832"),
        (BRUSHED_STAINLESS_FINISH, 0.8, 0.24, 0.94, "#c8ced4"),
        (DIAMOND_PLATE_FINISH, 0.6, 0.34, 0.88, "#9ea4aa"),
        (ENAMEL_METAL_FINISH, 1.2, 0.34, 0.06, "#f2f1ed"),
        (MOLDED_RUBBER_FINISH, 0.45, 0.78, 0.0, "#202226"),
        (WASH_CLOTH_FINISH, 0.35, 0.88, 0.0, "#d4d8dc"),
        (FORECOURT_ASPHALT_FINISH, 1.5, 0.82, 0.0, "#464b52"),
        (WET_CONCRETE_FINISH, 1.8, 0.14, 0.0, "#8a9299"),
        (WET_WASH_TILE_FINISH, 1.2, 0.12, 0.0, "#648894"),
    ];
    for &(name, mpt, rough, metal, color) in entries {
        let spec: eo_assets::kit::KitSpec = serde_json::from_value(serde_json::json!({
            "kind": "flat",
            "metresPerTile": mpt,
            "height": 0.0005,
            "rough": rough,
            "metal": metal,
            "p": { "color": color }
        }))
        .with_context(|| format!("the station's {name} kit finish"))?;
        kit.specs.insert(name.to_string(), spec);
    }
    Ok(())
}

// ------------------------------------------------------------------ manifest

#[derive(Clone, Debug, Deserialize)]
struct GlbRef {
    #[serde(flatten)]
    asset: AssetRef,
}

#[derive(Clone, Debug, Deserialize)]
struct Placement {
    #[serde(rename = "canopyCentreModel")]
    canopy_centre_model: [f64; 2],
    #[serde(rename = "shopCentreModel")]
    shop_centre_model: [f64; 2],
}

#[derive(Clone, Debug, Deserialize)]
struct Frame {
    lot_m: [f64; 2],
    #[serde(rename = "shopCeilingM", default)]
    shop_ceiling_m: Option<f64>,
}

#[derive(Clone, Debug, Deserialize)]
struct CollisionBox {
    name: String,
    lo: [f64; 3],
    hi: [f64; 3],
}

#[derive(Clone, Debug, Deserialize)]
struct PracticalLightManifest {
    kind: String,
    pos: [f64; 3],
    colour: [f32; 3],
    power_w: f64,
}

#[derive(Clone, Debug, Deserialize)]
struct GasTextureSpec {
    material: String,
    albedo: AssetRef,
    #[serde(default)]
    normal: Option<AssetRef>,
    #[serde(default)]
    orm: Option<AssetRef>,
    #[serde(default)]
    normal_strength: Option<f32>,
    #[serde(default)]
    backlit: bool,
    #[serde(default)]
    glass: bool,
}

impl GasTextureSpec {
    fn is_outdoor_sign(&self) -> bool {
        matches!(
            self.material.as_str(),
            "gas-uv-pump-decals" | "gas-uv-pump-valance" | "gas-uv-pylon" |
            "gas-uv-shop-posters" | "gas-uv-shop-posters-lit" |
            "gas-uv-wash-fascia" | "gas-uv-wash-menu" | "gas-uv-wash-signs"
        )
    }
}

#[derive(Clone, Debug, Deserialize)]
struct Manifest {
    glb: GlbRef,
    placement: Placement,
    frame: Frame,
    collision: Vec<CollisionBox>,
    #[serde(rename = "practicalLights", default)]
    practical_lights: Vec<PracticalLightManifest>,
    #[serde(default)]
    textures: Vec<GasTextureSpec>,
}

// --------------------------------------------------------------------- frame

/// The lot's frame in the world: the model's origin, `along` (the model's +X,
/// along the street) and `into` (the model's +Z, from the street into the lot).
#[derive(Clone, Copy, Debug)]
pub struct LotFrame {
    pub origin: DVec2,
    pub along: DVec2,
    pub into: DVec2,
}

/// The smallest-area oriented box of a ring: its axis `a`, the perpendicular
/// `b = (-a.z, a.x)`, the extents along each, and the centre.
fn oriented_box(ring: &[[f64; 2]]) -> Option<(DVec2, DVec2, f64, f64, DVec2)> {
    let n = ring.len();
    let mut best: Option<(f64, DVec2, DVec2, f64, f64, DVec2)> = None;
    for i in 0..n {
        let p = DVec2::new(ring[i][0], ring[i][1]);
        let q = DVec2::new(ring[(i + 1) % n][0], ring[(i + 1) % n][1]);
        let d = q - p;
        if d.length() < 1e-6 {
            continue;
        }
        let a = d / d.length();
        let b = DVec2::new(-a.y, a.x);
        let (mut lo_a, mut hi_a, mut lo_b, mut hi_b) = (f64::INFINITY, f64::NEG_INFINITY, f64::INFINITY, f64::NEG_INFINITY);
        for r in ring {
            let v = DVec2::new(r[0], r[1]) - p;
            let (ua, ub) = (v.dot(a), v.dot(b));
            lo_a = lo_a.min(ua);
            hi_a = hi_a.max(ua);
            lo_b = lo_b.min(ub);
            hi_b = hi_b.max(ub);
        }
        let (ea, eb) = (hi_a - lo_a, hi_b - lo_b);
        let centre = p + a * ((lo_a + hi_a) * 0.5) + b * ((lo_b + hi_b) * 0.5);
        if best.is_none_or(|b| ea * eb < b.0) {
            best = Some((ea * eb, a, b, ea, eb, centre));
        }
    }
    best.map(|(_, a, b, ea, eb, c)| (a, b, ea, eb, c))
}

fn ring_of(b: &eo_data::Building) -> Vec<[f64; 2]> {
    b.ring.iter().map(|p| [p[0] as f64, p[1] as f64]).collect()
}

/// The lot's frame from the two records: the canopy's own outline, turned so the
/// model's +Z points at the shop.
fn lot_frame(canopy: &eo_data::Building, shop: &eo_data::Building, placement: &Placement) -> Result<LotFrame> {
    let canopy_ring = ring_of(canopy);
    ensure!(canopy_ring.len() >= 3, "the fuel canopy record {CANOPY_ID} has no usable outline");
    let (a, b, _ea, _eb, centre) = oriented_box(&canopy_ring)
        .ok_or_else(|| anyhow::anyhow!("the fuel canopy record {CANOPY_ID} has a degenerate outline"))?;
    let shop_ring = ring_of(shop);
    let shop_centre = oriented_box(&shop_ring)
        .map(|(_, _, _, _, c)| c)
        .ok_or_else(|| anyhow::anyhow!("the shop record {SHOP_ID} has a degenerate outline"))?;
    let to_shop = shop_centre - centre;
    // the into-lot axis is the box axis that points at the shop
    let mut into = if to_shop.dot(b).abs() >= to_shop.dot(a).abs() { b } else { a };
    if into.dot(to_shop) < 0.0 {
        into = -into;
    }
    // along is the other axis, signed so that (along, up, into) is right-handed:
    // into = along x up = (-along.z, along.x)
    let along = DVec2::new(into.y, -into.x);
    let origin = centre - along * placement.canopy_centre_model[0] - into * placement.canopy_centre_model[1];

    // The turn must put the model's shop where the shop record is.
    let model_shop = origin + along * placement.shop_centre_model[0] + into * placement.shop_centre_model[1];
    let off = (model_shop - shop_centre).length();
    ensure!(
        off <= SHOP_FIT_TOLERANCE_M,
        "the station's shop lands {off:.2} m from the shop record {SHOP_ID} (the model was fitted to another lot, or the record moved); rebuild it"
    );
    Ok(LotFrame { origin, along, into })
}

// ---------------------------------------------------------------- GasStation

/// Opt-in 4K (4096x4096) UV0 PBR texture set for `--gas-station` hero assets,
/// cooked to BC7/BC5 and uploaded onto the CC0 4K GPU texture arrays by `cc0_runtime`.
#[derive(Clone, Debug)]
pub struct GasUv4kSpec {
    pub material_key: String,
    pub root: PathBuf,
    pub albedo: AssetRef,
    pub normal: Option<AssetRef>,
    pub orm: Option<AssetRef>,
    pub fallback_rough_u8: u8,
    pub fallback_metal_u8: u8,
    pub has_alpha: bool,
}

impl GasUv4kSpec {
    /// Stable digest tag identifying all source files for the BC7/BC5 disk cache.
    pub fn digest_tag(&self) -> String {
        format!(
            "{}|{}|{}|{}|{}",
            self.albedo.sha256,
            self.normal.as_ref().map(|a| a.sha256.as_str()).unwrap_or("-"),
            self.orm.as_ref().map(|a| a.sha256.as_str()).unwrap_or("-"),
            self.fallback_rough_u8,
            self.fallback_metal_u8,
        )
    }
}

/// The loaded, verified station: its model in the lot's frame, its materials, and
/// its collision.
pub struct GasStation {
    frame: LotFrame,
    lot_m: [f64; 2],
    base_y: f64,
    /// The ground plane's rise per metre along the model's +X and +Z: the lot's
    /// slab and everything on it follow it, so the forecourt meets the sidewalk
    /// along its whole front instead of stepping over it.
    slope: DVec2,
    model: CookedModel,
    model_uv: Option<Vec<[f32; 2]>>,
    materials: Vec<u32>,
    texture_maps: Vec<BakedMaps>,
    uv4k_specs: Vec<GasUv4kSpec>,
    has_alpha_mask: bool,
    /// The station's own emitters (the canopy's downlights, the shop's troffers) in
    /// world space, for the renderer's light gather.
    pub lights: Vec<crate::supermarket::PracticalLight>,
    /// The lot's walkable slab and its solids, in world metres.
    pub collision: DeckPart,
    /// The entrance in the model's frame: its centre line along the street and the
    /// shop's front wall, for cameras and tests.
    entrance: (f64, f64),
    /// The drive-through car wash passage in the model's frame: (south portal X,
    /// north portal X, lane centre Z), when the manifest describes one.
    car_wash: Option<(f64, f64, f64)>,
    /// The Lincoln Way driveway clear span `[z_lo, z_hi]` in the model's frame
    /// between the price pylon pad and the concrete planter block.
    lincoln_entry_z: Option<[f64; 2]>,
    /// The shop's footprint in the model's frame (x0, x1, z0, z1) and its ceiling.
    shop: ([f64; 4], f64),
    /// Model X at the two jambs and lintel height above the slab, in metres.
    shop_door: Option<[f64; 3]>,
}

/// The entrance's centre line and the shop's front wall in the model's frame,
/// read from the collision boxes the two front walls and the lintel describe.
fn entrance_of(boxes: &[CollisionBox]) -> (f64, f64) {
    let left = boxes.iter().find(|b| b.name == "shop-front-left");
    let right = boxes.iter().find(|b| b.name == "shop-front-right");
    match (left, right) {
        (Some(l), Some(r)) => ((l.hi[0] + r.lo[0]) * 0.5, l.lo[2]),
        _ => (0.0, 0.0),
    }
}

/// The drive-through car wash's (south portal X, north portal X, lane centre Z)
/// in the model's frame, read from its south and north portal piers.
fn car_wash_of(boxes: &[CollisionBox]) -> Option<(f64, f64, f64)> {
    let sw = boxes.iter().find(|b| b.name == "carwash-south-pier-w")?;
    let se = boxes.iter().find(|b| b.name == "carwash-south-pier-e")?;
    let nw = boxes.iter().find(|b| b.name == "carwash-north-pier-w")?;
    Some((sw.lo[0], nw.hi[0], (sw.hi[2] + se.lo[2]) * 0.5))
}

/// The Lincoln Way commercial driveway opening `[z_lo, z_hi]` in the model's frame,
/// bounded by the price pylon concrete pad on the west and the concrete planter block
/// on the east (matching the real 19th Ave & Lincoln Way entry).
fn lincoln_entry_of(boxes: &[CollisionBox]) -> Option<[f64; 2]> {
    let pylon = boxes.iter().find(|b| b.name == "pylon")?;
    let planter = boxes.iter().find(|b| b.name == "planter")?;
    (planter.lo[2] > pylon.hi[2] + 1.0).then_some([pylon.hi[2], planter.lo[2]])
}

/// Surveyed commercial driveway cuts for `eo_street::set_site_driveways` before
/// `plan::build_plan` runs (strictly opt-in to `--gas-station`). Width comes from
/// SF Better Streets Plan `driveway-width-sf-bsp.industrialTwoWayMax` via `CaStandards`.
pub fn surveyed_driveways(
    canopy: &eo_data::Building,
    shop: &eo_data::Building,
    root: &Path,
) -> Result<Vec<eo_street::SiteDriveway>> {
    let path = root.join(DIR).join(PROVENANCE_FILE);
    let manifest: Manifest = serde_json::from_slice(
        &std::fs::read(&path).with_context(|| format!("reading {}", path.display()))?,
    )
    .with_context(|| format!("parsing {PROVENANCE_FILE}"))?;
    let frame = lot_frame(canopy, shop, &manifest.placement)?;
    let Some([z_lo, z_hi]) = lincoln_entry_of(&manifest.collision) else {
        return Ok(Vec::new());
    };
    let ca = eo_data::CaStandards::bundled()
        .context("loading California street standards for gas station driveway")?;
    let std_width = ca.metric_key("driveway-width-sf-bsp", "industrialTwoWayMax")?;
    let bus_pad_w = ca.metric("travel-lane-width-state-highway-urban-low-speed-min")?;
    // The real 19th Ave & Lincoln Way fuel-station entry spans the full surveyed clear
    // opening between the corner price pylon pad and the east concrete planter pier
    // (~10.5 m / 34.5 ft, wider than the 24 ft cap for new curb cuts).
    let clear_gap = z_hi - z_lo;
    let width_m = (clear_gap - 0.22).max(std_width).min(clear_gap);
    let z_mid = (z_lo + z_hi) * 0.5;
    let [lot_w, _lot_d] = manifest.frame.lot_m;
    let corner = |x: f64, z: f64| {
        let p = frame.origin + frame.along * x + frame.into * z;
        [p.x, p.y]
    };
    let frontage_hi_z = manifest
        .collision
        .iter()
        .find(|b| b.name == "carwash-north-pier-w")
        .map(|b| (b.lo[2] - 0.45).max(z_hi))
        .unwrap_or(z_hi);
    eprintln!(
        "gas station: Lincoln Way driveway cut {:.2} m wide (surveyed two-way entry) at Z = {:.2} m ({:.2}..{:.2} m), bus pad {:.2} m",
        width_m, z_mid, z_lo, z_hi, bus_pad_w
    );
    Ok(vec![eo_street::SiteDriveway {
        centre: corner(lot_w, z_mid),
        normal: [frame.along.x, frame.along.y],
        width_m,
        frontage_range: Some([corner(lot_w, 0.0), corner(lot_w, frontage_hi_z)]),
        site_edge_lift_m: SLAB_LIFT_M,
        bus_zone: Some(([corner(lot_w, z_hi), corner(lot_w, frontage_hi_z)], bus_pad_w)),
    }])
}

/// Least-squares plane `y = c + a*x + b*z` through `(x, z, y)` samples.
fn fit_plane(samples: &[(f64, f64, f64)]) -> Option<(f64, f64, f64)> {
    let (mut sxx, mut sxz, mut sx, mut sxy, mut sz, mut szz, mut szy, mut sy, mut n) = (0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0);
    for &(x, z, y) in samples {
        sxx += x * x;
        sxz += x * z;
        sx += x;
        sxy += x * y;
        sz += z;
        szz += z * z;
        szy += z * y;
        sy += y;
        n += 1.0;
    }
    // normal equations: [sxx sxz sx; sxz szz sz; sx sz n] [a b c]^T = [sxy szy sy]^T
    let det = sxx * (szz * n - sz * sz) - sxz * (sxz * n - sz * sx) + sx * (sxz * sz - szz * sx);
    if det.abs() < 1e-9 {
        return None;
    }
    let a = (sxy * (szz * n - sz * sz) - sxz * (szy * n - sz * sy) + sx * (szy * sz - szz * sy)) / det;
    let b = (sxx * (szy * n - sz * sy) - sxy * (sxz * n - sz * sx) + sx * (sxz * sy - szy * sx)) / det;
    let c = (sxx * (szz * sy - sz * szy) - sxz * (sxz * sy - sz * sxy) + sx * (sxz * szy - szz * sxy)) / det;
    Some((a, b, c))
}

/// The model's local point in world space for a frame and ground plane, before a
/// station exists to hold them.
fn point_of(frame: &LotFrame, base_y: f64, slope: DVec2, x: f64, y: f64, z: f64) -> DVec3 {
    let p = frame.origin + frame.along * x + frame.into * z;
    DVec3::new(p.x, base_y + y + slope.x * x + slope.y * z, p.y)
}

fn shop_door_of(boxes: &[CollisionBox]) -> Option<[f64; 3]> {
    let lintel = boxes.iter().find(|b| b.name == "shop-front-lintel")?;
    // build_gas_station.py widens this collision gap 3 cm at each end of
    // params.py DOOR_X. Remove the walking clearance to recover the model's jambs.
    let left = lintel.lo[0] + 0.03;
    let right = lintel.hi[0] - 0.03;
    (left < right && lintel.lo[1] > 0.0).then_some([left, right, lintel.lo[1]])
}

fn station_lights(manifest: &Manifest, frame: &LotFrame, base_y: f64, slope: DVec2) -> Vec<crate::supermarket::PracticalLight> {
    manifest
        .practical_lights
        .iter()
        .map(|l| crate::supermarket::PracticalLight {
            position: point_of(frame, base_y, slope, l.pos[0], l.pos[1], l.pos[2]).as_vec3(),
            color: l.colour,
            // Keep zero watts through loading. The renderer applies the
            // fixture calibration when it registers the source.
            intensity: l.power_w as f32 / 55.0,
            radius_m: match l.kind.as_str() {
                "shop-troffer" => 8.0,
                "carwash-light" => 7.5,
                _ => 10.5,
            },
            kind: match l.kind.as_str() {
                "shop-troffer" => "troffer_z".into(),
                "carwash-light" => "carwash_light".into(),
                _ => "canopy_downlight".into(),
            },
        })
        .collect()
}

/// The shop's footprint in the model's frame, from its four wall boxes.
fn shop_of(boxes: &[CollisionBox]) -> [f64; 4] {
    let get = |name: &str| boxes.iter().find(|b| b.name == name);
    let (l, r, f, b) = (get("shop-wall-left"), get("shop-wall-right"), get("shop-front-left"), get("shop-wall-rear"));
    match (l, r, f, b) {
        (Some(l), Some(r), Some(f), Some(b)) => [l.lo[0], r.hi[0], f.lo[2], b.hi[2]],
        _ => [0.0, 0.0, 0.0, 0.0],
    }
}

impl GasStation {
    /// Load and verify the station's GLB and manifest, and lay it on the lot the
    /// canopy and shop records describe, at the drawn ground's height.
    pub fn load(
        canopy: &eo_data::Building,
        shop: &eo_data::Building,
        ground: &dyn Fn(f64, f64) -> f64,
        root: &Path,
        kit: &KitLibrary,
        materials: &mut MaterialTable,
    ) -> Result<Self> {
        let path = root.join(DIR).join(PROVENANCE_FILE);
        let manifest: Manifest = serde_json::from_slice(
            &std::fs::read(&path).with_context(|| format!("reading {}", path.display()))?,
        )
        .with_context(|| format!("parsing {PROVENANCE_FILE}"))?;

        let raw = eo_assets::glb::read_verified(&manifest.glb.asset.path(root), &manifest.glb.asset)
            .context("verifying gas-station.glb against its provenance")?;
        let (model, model_uv) = if manifest.textures.is_empty() {
            (eo_assets::glb::cook_glb(&raw).context("cooking gas-station.glb")?, None)
        } else {
            let (m, uv) = eo_assets::glb::cook_glb_with_uv0(&raw)
                .context("cooking gas-station.glb with UV0")?;
            (m, Some(uv))
        };
        ensure!(model.triangles() > 0, "gas-station.glb draws nothing");

        let frame = lot_frame(canopy, shop, &manifest.placement)?;

        // The lot's slab follows the ground plane under it: the terrain here rises
        // about a metre into the lot, and a level slab would step over the sidewalk
        // at one end and float at the other. Every street layer and terrain triangle
        // inside the lot — including the lot-internal OSM service ribbons that would
        // otherwise fight the concrete slab and sever the car-wash drive-through — is
        // cut cleanly at the property lines (`eo_street::set_site_openings`), leaving
        // the public sidewalks and driveway aprons outside the lot intact; the model's
        // foundation skirt covers what the cut leaves open around the slab.
        let [lot_w, lot_d] = manifest.frame.lot_m;
        let mut samples: Vec<(f64, f64, f64)> = Vec::with_capacity(49);
        for j in 0..=6 {
            for i in 0..=6 {
                let (x, z) = (lot_w * i as f64 / 6.0, lot_d * j as f64 / 6.0);
                let p = frame.origin + frame.along * x + frame.into * z;
                samples.push((x, z, ground(p.x, p.y)));
            }
        }
        ensure!(samples.iter().all(|s| s.2.is_finite()), "the station's lot has no ground height");
        let (a, b, c) = fit_plane(&samples).ok_or_else(|| anyhow::anyhow!("the station's lot has no ground plane"))?;
        let worst = samples.iter().map(|&(x, z, y)| (y - (c + a * x + b * z)).abs()).fold(0.0, f64::max);
        let base_y = c + SLAB_LIFT_M;
        eprintln!(
            "gas station: ground plane under the lot rises {:.3} m/m along the street and {:.3} m/m into it ({:.2} deg and {:.2} deg); the slab follows it, worst residual {:.2} m, slab at {:.2} m at the street corner",
            a,
            b,
            a.atan().to_degrees(),
            b.atan().to_degrees(),
            worst,
            base_y
        );
        let corner = |x: f64, z: f64| {
            let p = frame.origin + frame.along * x + frame.into * z;
            [p.x, p.y]
        };
        eo_street::set_site_openings(vec![vec![
            corner(0.0, 0.0),
            corner(lot_w, 0.0),
            corner(lot_w, lot_d),
            corner(0.0, lot_d),
        ]]);

        let mut texture_maps = Vec::new();
        let mut uv4k_specs = Vec::new();
        let (resolved, has_alpha_mask) = resolve_materials(
            kit,
            materials,
            &model,
            &manifest.textures,
            root,
            &mut texture_maps,
            &mut uv4k_specs,
        )?;
        if let Some(uv) = model_uv.as_deref() {
            validate_uv0(&model, uv, &resolved, materials)?;
        }
        let lights = station_lights(&manifest, &frame, base_y, DVec2::new(a, b));

        let mut station = Self {
            frame,
            lot_m: [lot_w, lot_d],
            base_y,
            slope: DVec2::new(a, b),
            model,
            model_uv,
            materials: resolved,
            texture_maps,
            uv4k_specs,
            has_alpha_mask,
            lights,
            collision: DeckPart { name: "Fogline fuel station (19th Avenue)".into(), building_floor: false, ..Default::default() },
            entrance: entrance_of(&manifest.collision),
            car_wash: car_wash_of(&manifest.collision),
            lincoln_entry_z: lincoln_entry_of(&manifest.collision),
            shop: (shop_of(&manifest.collision), manifest.frame.shop_ceiling_m.unwrap_or(2.75)),
            shop_door: shop_door_of(&manifest.collision),
        };
        // the forecourt slab, walkable, facing up
        let q = [[0.0, 0.0, 0.0], [0.0, 0.0, lot_d], [lot_w, 0.0, lot_d], [lot_w, 0.0, 0.0]];
        let pts = q.map(|p| station.point(p[0], p[1], p[2]).to_array());
        for tri in [[0, 1, 2], [0, 2, 3]] {
            station.collision.walk.push(tri.map(|i| pts[i]));
        }
        for b in &manifest.collision {
            ensure!(
                b.lo.iter().zip(&b.hi).all(|(l, h)| l.is_finite() && h.is_finite() && h > l),
                "collision box '{}' is not a box",
                b.name
            );
            for tri in box_triangles(b.lo, b.hi) {
                station.collision.barrier.push(tri.map(|p| station.point(p[0], p[1], p[2]).to_array()));
            }
        }
        eprintln!(
            "gas station: {} triangles, {} materials, {} UV0 layers ({} 4K), {} collision boxes",
            station.model.triangles(),
            station.model.materials.len(),
            station.texture_maps.len(),
            station.uv4k_specs.len(),
            manifest.collision.len()
        );
        Ok(station)
    }

    /// The model's local point (metres, +Y up) in world space, on the lot's ground plane.
    pub fn point(&self, x: f64, y: f64, z: f64) -> DVec3 {
        let p = self.frame.origin + self.frame.along * x + self.frame.into * z;
        DVec3::new(p.x, self.base_y + y + self.slope.x * x + self.slope.y * z, p.y)
    }

    /// World height of the station's forecourt slab at world `(wx, wz)` (for flushing vehicles).
    pub fn slab_y_world(&self, wx: f64, wz: f64) -> f64 {
        let d = DVec2::new(wx, wz) - self.frame.origin;
        let lx = d.dot(self.frame.along);
        let lz = d.dot(self.frame.into);
        self.base_y + self.slope.x * lx + self.slope.y * lz
    }

    /// (`--gas-station`) Five static everyday vehicles parked cleanly in the station's fueling
    /// lanes and EV stall, reusing the existing vehicle library (`PropsRuntime::parked_agents`)
    /// so the forecourt reads as an active San Francisco corner without any extra meshes.
    pub fn parked_vehicles(&self) -> Vec<eo_props::ParkedCar> {
        let yaw_n = self.frame.along.x.atan2(self.frame.along.y);
        let yaw_s = (-self.frame.along.x).atan2(-self.frame.along.y);
        // (local_x, local_z, yaw, vehicle_spec, paint_0xrrggbb)
        // Clear of pump islands (Z 4.05..5.35 & 12.05..13.35), wheel stops, bollards & wash bore.
        let layout: &[(f64, f64, f64, &str, u32)] = &[
            (19.25, 2.35, yaw_n, "sedan", 0xe4e6e8),              // Pump 6 (west outer, pearl white)
            (26.25, 2.35, yaw_n, "compactHatch", 0x3b434d),       // Pump 8 (west outer, dark gunmetal)
            (20.05, 7.08, yaw_s, "compactSuv", 0x8c949c),         // Pump 5 (west inner, satin silver)
            (25.90, 10.32, yaw_n, "sedanLuxe", 0x223244),         // Pump 4 (east inner, midnight navy)
            (12.80, 28.05, yaw_n, "compactHatchCross", 0x465d73), // South EV bay 2 (steel blue)
        ];
        layout
            .iter()
            .enumerate()
            .map(|(i, &(lx, lz, yaw, spec, paint))| {
                let p = self.point(lx, 0.0, lz);
                eo_props::ParkedCar {
                    stall_id: 0x6761_735f_0000_0000u64 | (i as u64 + 1),
                    spec: spec.into(),
                    pos: [p.x, p.y, p.z],
                    yaw,
                    paint,
                    entry: eo_props::lots::LOT_ENTRY,
                    side: 1,
                    station: lx,
                }
            })
            .collect()
    }

    /// The lot's frame in the world.
    pub fn frame(&self) -> LotFrame {
        self.frame
    }

    /// The height of the forecourt slab in world metres.
    pub fn base_y(&self) -> f64 {
        self.base_y
    }

    /// The model's triangles.
    pub fn triangles(&self) -> u64 {
        self.model.triangles()
    }

    /// The entrance in the model's frame: (centre line along the street, shop front wall).
    pub fn entrance(&self) -> (f64, f64) {
        self.entrance
    }

    /// The drive-through car wash passage in the model's frame:
    /// (south portal X, north portal X, lane centre Z).
    pub fn car_wash_passage(&self) -> Option<(f64, f64, f64)> {
        self.car_wash
    }

    /// Take the station's loaded 512x512 UV0 PBR texture layers for GPU texture array upload.
    pub fn take_texture_maps(&mut self) -> Vec<BakedMaps> {
        std::mem::take(&mut self.texture_maps)
    }

    /// The station's opt-in 4K (4096x4096) UV0 PBR texture specs for BC7/BC5 GPU upload.
    pub fn uv4k_specs(&self) -> &[GasUv4kSpec] {
        &self.uv4k_specs
    }

    /// Rebase the station's UV0 PBR materials onto their slot in the kit texture array
    /// (`first_layer` sits after the kit bake, optional shore rock, market, and park AAA maps,
    /// before 21 Beaver Street house maps so end-of-array house indices stay exact).
    pub fn bind_texture_layers(table: &mut MaterialTable, first_layer: usize) {
        let offset = first_layer as i32;
        for (name, material) in table.names.iter().zip(&mut table.gpu) {
            if name.starts_with("gas-station-uv/") && material.layer >= 0 {
                material.layer += offset;
            }
        }
    }

    /// True when any UV0 station material uses alpha-cutout (`F_ALPHA_MASK`), so the renderer
    /// enables `ShaderFeatures::park_aaa` for discard in `draw.wgsl`.
    pub fn uses_alpha_mask(&self) -> bool {
        self.has_alpha_mask
    }

    /// The clipped station property polygon in world XZ metres (matching `set_site_openings`).
    pub fn lot_ring_xz(&self) -> [[f64; 2]; 4] {
        self.lot_ring_xz_padded(0.0)
    }

    /// The station property polygon in world XZ metres, expanded outward by `pad_m` on all four sides.
    pub fn lot_ring_xz_padded(&self, pad_m: f64) -> [[f64; 2]; 4] {
        let [w, d] = self.lot_m;
        let corner = |x: f64, z: f64| {
            let p = self.frame.origin + self.frame.along * x + self.frame.into * z;
            [p.x, p.y]
        };
        [
            corner(-pad_m, -pad_m),
            corner(w + pad_m, -pad_m),
            corner(w + pad_m, d + pad_m),
            corner(-pad_m, d + pad_m),
        ]
    }

    /// World XZ rings where city street props, signal cabinets, mailboxes and poles must not
    /// stand: the station lot itself plus the Lincoln Way commercial driveway apron throat
    /// (between pylon pad and planter block) and car-wash exit throat.
    pub fn prop_exclusion_rings_xz(&self) -> Vec<[[f64; 2]; 4]> {
        let [w, _d] = self.lot_m;
        let rect = |x0: f64, x1: f64, z0: f64, z1: f64| {
            let corner = |x: f64, z: f64| {
                let p = self.frame.origin + self.frame.along * x + self.frame.into * z;
                [p.x, p.y]
            };
            [corner(x0, z0), corner(x1, z0), corner(x1, z1), corner(x0, z1)]
        };
        let mut rings = vec![self.lot_ring_xz()];
        if let Some([z0, z1]) = self.lincoln_entry_z {
            // Span from the north property line across the setback, sidewalk and curb lip,
            // clearing intruding cabinets/mailboxes/poles across the wide ~10.5 m driveway
            // opening and planter edge while preserving 19th Ave corner signal poles west of the pylon.
            rings.push(rect(w - 0.10, w + 5.80, z0 - 0.15, z1 + 1.60));
        }
        if let Some((_, _, cw_z)) = self.car_wash {
            rings.push(rect(w - 0.10, w + 5.80, cw_z - 2.35, cw_z + 2.35));
        }
        rings
    }

    /// The shop's interior as the renderer's enclosure expects it: the outdoor sky
    /// sealed out of the sales floor, so its troffers light it.
    ///
    /// The shader's enclosure box is a fixed 24 m square (`look_light.wgsl`
    /// `lk_sm_enclosure`); the basis handed to it is scaled so that square is the
    /// shop's own footprint.
    pub fn shop_enclosure(&self) -> Option<eo_render::look::InteriorEnclosure> {
        let [x0, x1, z0, z1] = self.shop.0;
        if x1 <= x0 || z1 <= z0 {
            return None;
        }
        let origin = self.point(x0, 0.0, z0);
        let across = self.frame.along * ((x1 - x0) / 24.0);
        let back = self.frame.into * ((z1 - z0) / 24.0);
        let mid = self.point((x0 + x1) * 0.5, 0.0, (z0 + z1) * 0.5);
        eo_render::look::InteriorEnclosure::from_basis([origin.x, origin.z], [across.x, across.y], [back.x, back.y], mid.y + 0.03, mid.y + self.shop.1)
    }

    /// The shop's door (`[left, right, front z]`, `lintel`) and every glass triangle of the
    /// model, in the world; `with_openings` keeps those in the shop's walls.
    fn shop_openings(&self, [left, right, front]: [f64; 3], lintel: f64) -> Vec<Vec<[f64; 3]>> {
        let at = |x: f64, y: f64, z: f64| self.point(x, y, z).to_array();
        let mut out = vec![vec![at(left, 0.05, front), at(right, 0.05, front), at(left, lintel, front), at(right, lintel, front)]];
        for part in self.model.parts.iter().filter(|p| self.model.materials[p.material as usize].name.contains("glass")) {
            let first = part.first_index as usize;
            for t in self.model.indices[first..first + part.index_count as usize].chunks_exact(3) {
                out.push(t.iter().map(|&i| {
                    let p = self.model.positions[i as usize];
                    at(p[0].into(), p[1].into(), p[2].into())
                }).collect());
            }
        }
        out
    }

    /// The shop in metres, without the legacy market's scaled basis or side glazing.
    pub(crate) fn shop_volume(&self) -> Option<eo_render::interior_volumes::InteriorVolume> {
        use eo_render::interior_volumes::{IV_PORTAL_FRONT, IV_SEAL_SKY, IV_SEAL_SUN, IV_TUBE_SPEC, InteriorVolume};
        let [x0, x1, z0, z1] = self.shop.0;
        let [left, right, lintel] = self.shop_door?;
        if left < x0 || right > x1 || lintel > self.shop.1 {
            return None;
        }
        let origin = self.point(x0, 0.0, z0);
        // The lot follows grade. Horizontal Y bounds must contain the slab
        // and all ceiling fixtures at both ends of the building.
        let ys = [(x0, z0), (x1, z0), (x0, z1), (x1, z1)].map(|(x, z)| self.point(x, 0.0, z).y);
        let floor = ys.into_iter().fold(f64::INFINITY, f64::min) + 0.03;
        let ceiling = ys.into_iter().fold(f64::NEG_INFINITY, f64::max) + self.shop.1;
        if eo_render::room_base::asked() {
            return eo_render::room_base::RoomSpec {
                origin: [origin.x, origin.z],
                across: self.frame.along.to_array(),
                back: self.frame.into.to_array(),
                size: [x1 - x0, z1 - z0],
                floor,
                top: ceiling,
                open: IV_PORTAL_FRONT,
                doorway: [left - x0, right - x0],
                reach: lintel,
                tubes: true,
                ..Default::default()
            }
            // the doorway, and the model's own glass in the shop's walls
            .with_openings(&self.shop_openings([left, right, z0], lintel))
            .volume(None);
        }
        let volume = InteriorVolume::from_basis(
            [origin.x, origin.z], self.frame.along.to_array(), self.frame.into.to_array(),
            [x1 - x0, z1 - z0], floor, ceiling, IV_SEAL_SUN | IV_SEAL_SKY | IV_TUBE_SPEC,
        )?;
        // The kernel represents openings by lateral span and depth falloff.
        // Use one opening height of daylight reach through the glazed front.
        Some(volume.with_portal((left - x0) as f32, (right - x0) as f32, IV_PORTAL_FRONT, lintel as f32))
    }

    /// Append the station to `scene`; returns the range of objects it added.
    pub fn append(&self, scene: &mut Scene, materials: &MaterialTable) -> (usize, usize) {
        let base = scene.vertices.len();
        let first = scene.indices.len();
        let start_objects = scene.objects.len();

        let rot = Mat3::from_cols(
            Vec3::new(self.frame.along.x as f32, 0.0, self.frame.along.y as f32),
            Vec3::Y,
            Vec3::new(self.frame.into.x as f32, 0.0, self.frame.into.y as f32),
        );
        let uv = self.model_uv.as_deref().or_else(|| (!self.model.uv0.is_empty()).then_some(self.model.uv0.as_slice()).or_else(|| (!self.model.uv1.is_empty()).then_some(self.model.uv1.as_slice())));
        // Pack f16x2 UV0 into Vertex.color only for mapped parts;
        // 4K CC0 kit finishes and untextured glass/emissive parts keep 0xffff_ffff so vertex tinting stays untouched.
        let mut uv_vertex_mask = Vec::new();
        if let Some(uvs) = uv {
            debug_assert_eq!(uvs.len(), self.model.positions.len());
            uv_vertex_mask.resize(self.model.positions.len(), false);
            for part in &self.model.parts {
                let mat_idx = self.materials[part.material as usize] as usize;
                if materials.gpu[mat_idx].flags & F_UV0_MAPS != 0 || materials.uses_gltf_uv0(mat_idx) {
                    let start = part.first_index as usize;
                    let end = start + part.index_count as usize;
                    for &vi in &self.model.indices[start..end] {
                        if let Some(slot) = uv_vertex_mask.get_mut(vi as usize) {
                            *slot = true;
                        }
                    }
                }
            }
        }
        for (vi, (&pos, &n)) in self.model.positions.iter().zip(&self.model.normals).enumerate() {
            // the shear (x, y + a x + b z, z) moves normals by its inverse transpose
            let m = eo_assets::glb::unpack_normal(n);
            let sheared = Vec3::new(m.x - self.slope.x as f32 * m.y, m.y, m.z - self.slope.y as f32 * m.y).normalize_or_zero();
            let normal = eo_assets::glb::pack_normal(rot * sheared);
            let color = match uv {
                Some(_) if uv_vertex_mask[vi] && !self.model.uv1.is_empty() => materials.packed_gltf_uv(&self.model, vi),
                Some(uvs) if uv_vertex_mask[vi] => pack_uv0_f16(uvs[vi]),
                _ => 0xffff_ffff,
            };
            scene.vertices.push(Vertex {
                pos: self.point(pos[0] as f64, pos[1] as f64, pos[2] as f64).as_vec3().to_array(),
                color,
                normal,
            });
        }
        scene.indices.extend_from_slice(&self.model.indices);

        for part in &self.model.parts {
            let (lo, hi) = self.bounds(part.min, part.max);
            let mut obj = GpuObject::new(
                ObjectKind::Model,
                lo,
                hi,
                first as u32 + part.first_index,
                part.index_count,
                base as i32,
            );
            obj.material = self.materials[part.material as usize];
            if materials.gpu[obj.material as usize].is_blend() {
                obj.kind |= BLEND_BIT;
            }
            scene.objects.push(obj);
        }

        scene.stats.objects += scene.objects.len() - start_objects;
        scene.stats.vertices += scene.vertices.len() - base;
        scene.stats.indices += scene.indices.len() - first;
        scene.stats.triangles += self.model.triangles();
        (start_objects, scene.objects.len())
    }

    fn bounds(&self, min: [f32; 3], max: [f32; 3]) -> ([f32; 3], [f32; 3]) {
        let mut lo = Vec3::splat(f32::INFINITY);
        let mut hi = -lo;
        for x in [min[0], max[0]] {
            for y in [min[1], max[1]] {
                for z in [min[2], max[2]] {
                    let p = self.point(x as f64, y as f64, z as f64).as_vec3();
                    lo = lo.min(p);
                    hi = hi.max(p);
                }
            }
        }
        (lo.to_array(), hi.to_array())
    }
}

#[derive(Clone, Debug, Eq, Hash, PartialEq)]
enum OrmCacheKey {
    Asset(String, String),
    Scalar(u8, u8),
}

type GasTextureCacheKey = ((String, String), Option<(String, String)>, OrmCacheKey);

fn pack_uv0_f16(uv: [f32; 2]) -> u32 {
    let u = u32::from(eo_farshore::half::f16::from_f32(uv[0]).to_bits());
    let v = u32::from(eo_farshore::half::f16::from_f32(uv[1]).to_bits());
    u | (v << 16)
}

/// Decode a hash-verified PNG (RGB8/RGBA8) or baseline JPEG (RGB8) asset into `(res, rgba8)`.
/// Supports `512x512` (standard UV0 sheets) and `4096x4096` (4K hero prop & aging sheets).
pub fn decode_rgba_asset(root: &Path, asset: &AssetRef) -> Result<(usize, Vec<u8>)> {
    let bytes = eo_assets::glb::read_verified(&asset.path(root), asset)?;
    let is_jpeg = bytes.len() >= 2 && bytes[0] == 0xFF && bytes[1] == 0xD8;
    if is_jpeg {
        let (w, h, rgb) = eo_assets::jpeg::decode_rgb(&bytes)
            .with_context(|| format!("decoding baseline JPEG for {}", asset.url))?;
        ensure!(
            w == h && matches!(w, HIGH_RES | 1024 | 2048 | 4096),
            "gas-station JPEG {} must be square 512..4096 (got {}x{})",
            asset.url,
            w,
            h
        );
        let mut rgba = Vec::with_capacity(w * h * 4);
        for px in rgb.chunks_exact(3) {
            rgba.extend_from_slice(&[px[0], px[1], px[2], 255]);
        }
        return Ok((w, rgba));
    }
    let mut reader = png::Decoder::new(std::io::Cursor::new(bytes))
        .read_info()
        .with_context(|| format!("decoding PNG header for {}", asset.url))?;
    let info = reader.info();
    let w = info.width as usize;
    let h = info.height as usize;
    ensure!(
        w == h
            && matches!(w, HIGH_RES | 1024 | 2048 | 4096)
            && info.bit_depth == png::BitDepth::Eight
            && matches!(info.color_type, png::ColorType::Rgba | png::ColorType::Rgb),
        "gas-station PNG {} must be square 512..4096 8-bit RGB/RGBA (got {}x{} {:?} {:?})",
        asset.url,
        w,
        h,
        info.color_type,
        info.bit_depth
    );
    let color_type = info.color_type;
    let bpp = match color_type {
        png::ColorType::Rgba => 4,
        png::ColorType::Rgb => 3,
        _ => unreachable!(),
    };
    let mut raw = vec![0u8; w * h * bpp];
    let out = reader
        .next_frame(&mut raw)
        .with_context(|| format!("decoding PNG pixels for {}", asset.url))?;
    let src = &raw[..out.buffer_size()];
    match color_type {
        png::ColorType::Rgba => Ok((w, src.to_vec())),
        png::ColorType::Rgb => {
            let mut rgba = Vec::with_capacity(w * h * 4);
            for px in src.chunks_exact(3) {
                rgba.extend_from_slice(&[px[0], px[1], px[2], 255]);
            }
            Ok((w, rgba))
        }
        _ => unreachable!(),
    }
}

fn downsample_rgba_to_512(src_res: usize, src: &[u8]) -> Vec<u8> {
    if src_res == HIGH_RES {
        return src.to_vec();
    }
    let step = (src_res / HIGH_RES).max(1);
    let area = (step * step) as u32;
    let mut out = vec![0u8; HIGH_RES * HIGH_RES * 4];
    for y in 0..HIGH_RES {
        for x in 0..HIGH_RES {
            let mut sum = [0u32; 4];
            for dy in 0..step {
                let sy = y * step + dy;
                for dx in 0..step {
                    let i = (sy * src_res + (x * step + dx)) * 4;
                    for c in 0..4 {
                        sum[c] += src[i + c] as u32;
                    }
                }
            }
            let o = (y * HIGH_RES + x) * 4;
            for c in 0..4 {
                out[o + c] = ((sum[c] + area / 2) / area).min(255) as u8;
            }
        }
    }
    out
}

pub fn flat_normal_map_of(res: usize) -> Vec<u8> {
    let mut out = Vec::with_capacity(res * res * 4);
    for _ in 0..(res * res) {
        out.extend_from_slice(&[128, 128, 255, 255]);
    }
    out
}

pub fn scalar_orm_map_of(res: usize, rough_u8: u8, metal_u8: u8) -> Vec<u8> {
    let mut out = Vec::with_capacity(res * res * 4);
    for _ in 0..(res * res) {
        out.extend_from_slice(&[255, rough_u8, metal_u8, 255]);
    }
    out
}

fn validate_uv0(
    model: &CookedModel,
    uv: &[[f32; 2]],
    resolved: &[u32],
    table: &MaterialTable,
) -> Result<()> {
    ensure!(
        uv.len() == model.positions.len(),
        "gas-station.glb UV0 count {} != vertex count {}",
        uv.len(),
        model.positions.len()
    );
    for part in &model.parts {
        let mat_idx = resolved[part.material as usize] as usize;
        if table.gpu[mat_idx].flags & F_UV0_MAPS == 0 {
            continue;
        }
        let start = part.first_index as usize;
        let end = start + part.index_count as usize;
        for &vi in &model.indices[start..end] {
            let [u, v] = uv[vi as usize];
            ensure!(
                u.is_finite() && v.is_finite() && u.abs() < 65504.0 && v.abs() < 65504.0,
                "gas-station.glb vertex {vi} has out-of-f16-range UV0 [{u}, {v}]"
            );
        }
    }
    Ok(())
}

/// Resolve every GLB material in `gas-station.glb`:
/// - `textures` entries resolve to `gas-station-uv/<name>` with `F_UV0_MAPS` (plus optional
///   `F_UV0_EMISSIVE`, `F_ALPHA_MASK`, `F_BLEND`, `F_GLASS`) on hash-verified 512x512 PNG maps.
/// - Blended non-kit materials resolve to dark clearcoat glazing (`F_BLEND | F_GLASS`) so
///   storefront & car-wash windows carry crisp Fresnel reflections without milky diffuse haze.
/// - Kit finishes resolve through the shared 4K CC0 pipeline; wet car-wash finishes (`wet-concrete`,
///   `wet-wash-tile`) take `F_WET_SURFACE` and horizontal machined/enamel finishes take
///   `F_NO_ROOF_CLAMP` so they bypass the dry tar-roof roughness clamp.
fn resolve_materials(
    kit: &KitLibrary,
    table: &mut MaterialTable,
    model: &CookedModel,
    tex_specs: &[GasTextureSpec],
    root: &Path,
    texture_maps: &mut Vec<BakedMaps>,
    uv4k_specs: &mut Vec<GasUv4kSpec>,
) -> Result<(Vec<u32>, bool)> {
    table.register_gltf_uvs(model)?;
    let mut spec_by_mat: HashMap<&str, &GasTextureSpec> = HashMap::with_capacity(tex_specs.len());
    let model_mat_names: HashSet<&str> = model.materials.iter().map(|m| m.name.as_str()).collect();
    for spec in tex_specs {
        if let Some(ns) = spec.normal_strength {
            ensure!(
                ns.is_finite() && ns >= 0.0,
                "gas-station texture '{}' has invalid normal_strength {ns}",
                spec.material
            );
        }
        ensure!(
            spec_by_mat.insert(spec.material.as_str(), spec).is_none(),
            "gas-station manifest has duplicate texture spec for '{}'",
            spec.material
        );
        ensure!(
            model_mat_names.contains(spec.material.as_str()),
            "gas-station texture spec references unknown material '{}' (GLB has: {:?})",
            spec.material,
            model.materials.iter().map(|m| m.name.as_str()).collect::<Vec<_>>()
        );
    }

    let mut texture_cache: HashMap<GasTextureCacheKey, usize> = HashMap::new();
    let mut resolved = Vec::with_capacity(model.materials.len());
    let mut has_alpha_mask = false;

    for mat in &model.materials {
        if let Some(spec) = spec_by_mat.get(mat.name.as_str()) {
            let rough_u8 = (mat.roughness.clamp(0.0, 1.0) * 255.0).round() as u8;
            let metal_u8 = (mat.metallic.clamp(0.0, 1.0) * 255.0).round() as u8;
            let cache_key: GasTextureCacheKey = (
                (spec.albedo.url.clone(), spec.albedo.sha256.to_ascii_lowercase()),
                spec.normal.as_ref().map(|a| (a.url.clone(), a.sha256.to_ascii_lowercase())),
                match &spec.orm {
                    Some(a) => OrmCacheKey::Asset(a.url.clone(), a.sha256.to_ascii_lowercase()),
                    None => OrmCacheKey::Scalar(rough_u8, metal_u8),
                },
            );
            let key = format!("gas-station-uv/{}", mat.name);
            let relative_idx = if let Some(&idx) = texture_cache.get(&cache_key) {
                idx
            } else {
                let (alb_res, alb_full) = decode_rgba_asset(root, &spec.albedo)
                    .with_context(|| format!("loading albedo for gas-station '{}'", mat.name))?;
                let normal_512 = match &spec.normal {
                    Some(a) => {
                        let (nr, nf) = decode_rgba_asset(root, a)
                            .with_context(|| format!("loading normal for gas-station '{}'", mat.name))?;
                        downsample_rgba_to_512(nr, &nf)
                    }
                    None => flat_normal_map_of(HIGH_RES),
                };
                let orm_512 = match &spec.orm {
                    Some(a) => {
                        let (or_, of) = decode_rgba_asset(root, a)
                            .with_context(|| format!("loading ORM for gas-station '{}'", mat.name))?;
                        downsample_rgba_to_512(or_, &of)
                    }
                    None => scalar_orm_map_of(HIGH_RES, rough_u8, metal_u8),
                };
                if alb_res > HIGH_RES {
                    uv4k_specs.push(GasUv4kSpec {
                        material_key: key.clone(),
                        root: root.to_path_buf(),
                        albedo: spec.albedo.clone(),
                        normal: spec.normal.clone(),
                        orm: spec.orm.clone(),
                        fallback_rough_u8: rough_u8,
                        fallback_metal_u8: metal_u8,
                        has_alpha: mat.alpha_mode != AlphaMode::Opaque,
                    });
                }
                let albedo = downsample_rgba_to_512(alb_res, &alb_full);
                let idx = texture_maps.len();
                texture_maps.push(BakedMaps {
                    res: HIGH_RES,
                    metres_per_tile: 1.0,
                    albedo,
                    normal: normal_512,
                    orm: orm_512,
                });
                texture_cache.insert(cache_key, idx);
                idx
            };

            let mut flags = F_UV0_MAPS;
            if spec.is_outdoor_sign() {
                flags |= F_UV0_SIGN;
            }
            let alpha = match mat.alpha_mode {
                AlphaMode::Mask => {
                    flags |= F_ALPHA_MASK;
                    has_alpha_mask = true;
                    mat.alpha_cutoff.clamp(0.05, 0.95)
                }
                AlphaMode::Blend => {
                    flags |= F_BLEND;
                    if spec.glass {
                        flags |= F_GLASS;
                    }
                    mat.base_color[3]
                }
                AlphaMode::Opaque => 1.0,
            };
            let has_emissive = mat.emissive.iter().any(|&c| c > 1e-4);
            let backlit = spec.backlit || has_emissive;
            if backlit {
                flags |= F_UV0_EMISSIVE;
            }
            let emissive_rgb = if has_emissive {
                let s = mat.emissive_strength;
                [mat.emissive[0] * s, mat.emissive[1] * s, mat.emissive[2] * s]
            } else if spec.backlit {
                [1.2, 1.2, 1.2]
            } else {
                [0.0, 0.0, 0.0]
            };
            let normal_strength = spec
                .normal_strength
                .unwrap_or(if spec.normal.is_some() { 1.0 } else { 0.0 });
            let gpu = GpuMaterial {
                base: [mat.base_color[0], mat.base_color[1], mat.base_color[2], alpha],
                emissive: [emissive_rgb[0], emissive_rgb[1], emissive_rgb[2], 0.0],
                params: [mat.roughness, mat.metallic, normal_strength, 1.0],
                layer: relative_idx as i32,
                flags,
                rough_flatten: 0.0,
                thin_absorption: 0.0,
            };
            resolved.push(table.gltf(&key, gpu, mat));
        } else if kit.kit_name(&mat.name).is_none() && mat.alpha_mode == AlphaMode::Blend {
            let s = mat.emissive_strength;
            let is_frosted = mat.name.contains("frosted");
            let is_dark = mat.name.contains("dark");
            let is_register = mat.name.contains("register");
            let base = if is_frosted {
                mat.base_color
            } else {
                // Dark low-diffuse glass tint so Fresnel & clearcoat reflections dominate
                // without chalky milky daylight haze.
                [
                    mat.base_color[0].min(0.11),
                    mat.base_color[1].min(0.13),
                    mat.base_color[2].min(0.15),
                    mat.base_color[3].clamp(0.14, 0.72),
                ]
            };
            let clearcoat = if is_frosted {
                0.0
            } else if is_dark {
                0.95
            } else if is_register {
                0.55
            } else {
                0.90
            };
            let rough = if is_frosted {
                mat.roughness.max(0.28)
            } else {
                mat.roughness.clamp(0.03, 0.08)
            };
            let gpu = GpuMaterial {
                base,
                emissive: [mat.emissive[0] * s, mat.emissive[1] * s, mat.emissive[2] * s, clearcoat],
                params: [rough, 0.0, 0.0, 0.0],
                layer: -1,
                flags: F_BLEND | F_GLASS,
                rough_flatten: 0.0,
                thin_absorption: 0.0,
            };
            let key = format!(
                "gas-station-glass/{}|{:?}|{}|{}|{:?}|{}",
                mat.name, mat.base_color, mat.metallic, mat.roughness, mat.emissive, mat.emissive_strength
            );
            resolved.push(table.gltf(&key, gpu, mat));
        } else {
            let idx = table.resolve(kit, mat);
            if let Some(base_kit) = kit.kit_name(&mat.name) {
                match base_kit {
                    WET_CONCRETE_FINISH | WET_WASH_TILE_FINISH => {
                        table.gpu[idx as usize].flags |= F_WET_SURFACE;
                    }
                    ENAMEL_METAL_FINISH
                    | BRUSHED_STAINLESS_FINISH
                    | DIAMOND_PLATE_FINISH
                    | SOLAR_PANEL_FINISH => {
                        table.gpu[idx as usize].flags |= F_NO_ROOF_CLAMP;
                    }
                    _ => {}
                }
            }
            resolved.push(idx);
        }
    }
    Ok((resolved, has_alpha_mask))
}

/// The twelve triangles of an axis-aligned box, outward-facing.
fn box_triangles(lo: [f64; 3], hi: [f64; 3]) -> Vec<[[f64; 3]; 3]> {
    let [x0, y0, z0] = lo;
    let [x1, y1, z1] = hi;
    let c = [
        [x0, y0, z0], [x1, y0, z0], [x1, y1, z0], [x0, y1, z0],
        [x0, y0, z1], [x1, y0, z1], [x1, y1, z1], [x0, y1, z1],
    ];
    const FACES: [[usize; 4]; 6] = [
        [0, 3, 2, 1], [4, 5, 6, 7], [0, 1, 5, 4], [3, 7, 6, 2], [0, 4, 7, 3], [1, 2, 6, 5],
    ];
    let mut out = Vec::with_capacity(12);
    for f in FACES {
        for tri in [[0, 1, 2], [0, 2, 3]] {
            out.push(tri.map(|i| c[f[i]]));
        }
    }
    out
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    /// Shipped placement inputs on a rotated, sloping lot, without baking
    /// textures or publishing street openings to other tests.
    pub(crate) fn lighting_fixture() -> GasStation {
        let m = manifest();
        let frame = LotFrame { origin: DVec2::new(100., -250.), along: -DVec2::Y, into: DVec2::X };
        let slope = DVec2::new(0.01, 0.02);
        let base_y = 43.0;
        GasStation {
            frame, lot_m: m.frame.lot_m, base_y, slope,
            model: CookedModel::default(), model_uv: None, materials: vec![],
            texture_maps: vec![], uv4k_specs: vec![], has_alpha_mask: false,
            lights: station_lights(&m, &frame, base_y, slope),
            collision: DeckPart::default(), entrance: entrance_of(&m.collision),
            car_wash: car_wash_of(&m.collision), lincoln_entry_z: lincoln_entry_of(&m.collision),
            shop: (shop_of(&m.collision), m.frame.shop_ceiling_m.unwrap()),
            shop_door: shop_door_of(&m.collision),
        }
    }

    fn repo_root() -> std::path::PathBuf {
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")
    }

    fn manifest() -> Manifest {
        let path = repo_root().join(DIR).join(PROVENANCE_FILE);
        serde_json::from_slice(&std::fs::read(&path).unwrap_or_else(|e| panic!("{}: {e}", path.display()))).unwrap()
    }

    #[test]
    fn the_shipped_model_matches_its_manifest_digest() {
        let m = manifest();
        let raw = eo_assets::glb::read_verified(&m.glb.asset.path(&repo_root()), &m.glb.asset).expect("gas-station.glb verifies");
        let model = eo_assets::glb::cook_glb(&raw).expect("gas-station.glb cooks");
        assert!(model.triangles() > 100_000, "the station should be a detailed model, got {} triangles", model.triangles());
        assert!(!model.materials.is_empty());
        for mat in &model.materials {
            assert!(mat.roughness.is_finite() && mat.metallic.is_finite(), "{} has a non-finite factor", mat.name);
        }
    }

    #[test]
    fn every_exterior_material_is_a_kit_finish_or_a_factor_material() {
        let m = manifest();
        let root = repo_root();
        let raw = eo_assets::glb::read_verified(&m.glb.asset.path(&root), &m.glb.asset).unwrap();
        let (model, uv) = eo_assets::glb::cook_glb_with_uv0(&raw).unwrap();
        let mut kit = KitLibrary::load().expect("kit library");
        extend_kit(&mut kit).expect("the station's kit finish");
        let mut table = MaterialTable::default();
        let mut maps = Vec::new();
        let mut uv4k = Vec::new();
        let (resolved, _) = resolve_materials(&kit, &mut table, &model, &m.textures, &root, &mut maps, &mut uv4k)
            .expect("resolve gas-station materials");
        validate_uv0(&model, &uv, &resolved, &table).expect("valid UV0 coordinates");
        assert!(uv4k.len() >= 3, "expected 4K UV0 prop & aging sheets, got {}", uv4k.len());
        assert_eq!(resolved.len(), model.materials.len());
        let kit_named = model.materials.iter().filter(|m| kit.kit_name(&m.name).is_some()).count();
        assert!(kit_named >= 10, "the station's surfaces should be kit finishes, got {kit_named}");
        for (mat, &i) in model.materials.iter().zip(&resolved) {
            let gpu = &table.gpu[i as usize];
            match mat.name.as_str() {
                "gas-uv-wash-signs" | "gas-uv-pylon" => assert_ne!(gpu.flags & F_UV0_SIGN, 0, "{}", mat.name),
                "gas-uv-pump-lcd" | "gas-uv-forecourt-wear" | "gas-uv-props-service" => {
                    assert_eq!(gpu.flags & F_UV0_SIGN, 0, "{}", mat.name);
                }
                _ => {}
            }
            if mat.alpha_mode == AlphaMode::Blend {
                assert!(gpu.is_blend(), "{} should be blended", mat.name);
            }
            if let Some(base_kit) = kit.kit_name(&mat.name) {
                if matches!(base_kit, WET_CONCRETE_FINISH | WET_WASH_TILE_FINISH) {
                    assert_ne!(gpu.flags & F_WET_SURFACE, 0, "{} should have F_WET_SURFACE", mat.name);
                }
                if matches!(
                    base_kit,
                    ENAMEL_METAL_FINISH | BRUSHED_STAINLESS_FINISH | DIAMOND_PLATE_FINISH | SOLAR_PANEL_FINISH
                ) {
                    assert_ne!(gpu.flags & F_NO_ROOF_CLAMP, 0, "{} should have F_NO_ROOF_CLAMP", mat.name);
                }
            }
        }
        // Rebase check: UV0 layers shift by `first_layer`, leaving non-UV0 layers untouched.
        let before: Vec<i32> = table.gpu.iter().map(|g| g.layer).collect();
        GasStation::bind_texture_layers(&mut table, 42);
        for ((name, gpu), old_layer) in table.names.iter().zip(&table.gpu).zip(before) {
            if name.starts_with("gas-station-uv/") && old_layer >= 0 {
                assert_eq!(gpu.layer, old_layer + 42, "{name}");
            } else {
                assert_eq!(gpu.layer, old_layer, "{name}");
            }
        }
    }

    #[test]
    fn the_collision_boxes_stand_inside_the_lot() {
        let m = manifest();
        let [w, d] = m.frame.lot_m;
        assert!(w > 20.0 && d > 20.0);
        assert!(!m.collision.is_empty());
        for b in &m.collision {
            assert!(b.lo[0] >= -1e-6 && b.hi[0] <= w + 1e-6, "{} leaves the lot in x", b.name);
            assert!(b.lo[2] >= -1e-6 && b.hi[2] <= d + 1e-6, "{} leaves the lot in z", b.name);
            assert!(b.lo[1] >= -1e-6 && b.hi[1] > b.lo[1], "{} is not above the slab", b.name);
        }
        assert!(m.collision.iter().any(|b| b.name == "shop-wall-rear"));
        assert!(m.collision.iter().any(|b| b.name.starts_with("dispenser-")));
    }

    #[test]
    fn the_shop_can_be_walked_into() {
        let m = manifest();
        // the doorway: the span between the two front-wall boxes, at walking height
        let front: Vec<&CollisionBox> = m.collision.iter().filter(|b| b.name.starts_with("shop-front-")).collect();
        assert_eq!(front.len(), 3, "two front walls and a lintel");
        let left = front.iter().find(|b| b.name == "shop-front-left").unwrap();
        let right = front.iter().find(|b| b.name == "shop-front-right").unwrap();
        let lintel = front.iter().find(|b| b.name == "shop-front-lintel").unwrap();
        let (x0, x1) = (left.hi[0], right.lo[0]);
        assert!(x1 - x0 > 1.7, "the entrance is {x1} - {x0} wide");
        assert!(lintel.lo[1] > 2.0, "the lintel hangs at {}", lintel.lo[1]);
        // nothing else stands in the doorway below the lintel
        for b in &m.collision {
            let in_span = b.lo[0] < x1 && b.hi[0] > x0 && b.lo[1] < 2.0;
            let at_front = b.hi[2] > left.lo[2] - 0.05 && b.lo[2] < left.hi[2] + 1.2;
            assert!(!(in_span && at_front), "{} blocks the entrance", b.name);
        }
        // and the shop has fixtures to walk between
        assert!(m.collision.iter().filter(|b| b.name.starts_with("gondola-")).count() >= 3);
        assert!(m.collision.iter().any(|b| b.name == "counter"));
    }

    #[test]
    fn the_car_wash_drive_thru_is_clear_from_south_to_north() {
        let m = manifest();
        let [w, _] = m.frame.lot_m;
        let sw = m.collision.iter().find(|b| b.name == "carwash-south-pier-w").expect("south west pier");
        let se = m.collision.iter().find(|b| b.name == "carwash-south-pier-e").expect("south east pier");
        let sl = m.collision.iter().find(|b| b.name == "carwash-south-lintel").expect("south lintel");
        let nw = m.collision.iter().find(|b| b.name == "carwash-north-pier-w").expect("north west pier");
        let ne = m.collision.iter().find(|b| b.name == "carwash-north-pier-e").expect("north east pier");
        let nl = m.collision.iter().find(|b| b.name == "carwash-north-lintel").expect("north lintel");
        let (z0, z1) = (sw.hi[2], se.lo[2]);
        assert!(z1 - z0 >= 3.6, "south portal is only {:.2} m wide", z1 - z0);
        assert!((nw.hi[2] - z0).abs() < 1e-3 && (ne.lo[2] - z1).abs() < 1e-3, "north portal misaligns with south");
        assert!(sl.lo[1] >= 2.9 && nl.lo[1] >= 2.9, "portal lintels hang below 2.9 m");
        // No collision box may intrude into the 3.4 m x 2.8 m drivable envelope from south queuing through the north exit.
        let (lane_z0, lane_z1) = (z0 + 0.15, z1 - 0.15);
        for b in &m.collision {
            let in_x = b.hi[0] > 4.0 && b.lo[0] < w;
            let in_z = b.hi[2] > lane_z0 && b.lo[2] < lane_z1;
            let in_y = b.lo[1] < 2.85;
            assert!(!(in_x && in_z && in_y), "{} blocks the drive-thru car wash lane", b.name);
        }
    }

    #[test]
    fn the_lincoln_way_driveway_entry_matches_sf_two_way_standard_and_clears_pylon_and_planter() {
        let m = manifest();
        let [w, _] = m.frame.lot_m;
        let [z_lo, z_hi] = lincoln_entry_of(&m.collision).expect("pylon and planter bounds");
        let ca = eo_data::CaStandards::bundled().unwrap();
        let std_width = ca.metric_key("driveway-width-sf-bsp", "industrialTwoWayMax").unwrap();
        assert!(
            z_hi - z_lo >= std_width,
            "clear opening ({:.2} m) between pylon ({:.2}) and planter ({:.2}) must fit SF BSP industrialTwoWayMax ({:.2} m)",
            z_hi - z_lo,
            z_lo,
            z_hi,
            std_width
        );
        // Nothing on the lot stands inside the Lincoln Way entry throat north of the canopy islands.
        let z_mid = (z_lo + z_hi) * 0.5;
        let throat_lo = z_mid - std_width * 0.5 + 0.05;
        let throat_hi = z_mid + std_width * 0.5 - 0.05;
        for b in &m.collision {
            let in_x = b.hi[0] > 32.0 && b.lo[0] < w;
            let in_z = b.hi[2] > throat_lo && b.lo[2] < throat_hi;
            let in_y = b.lo[1] < 3.0;
            assert!(!(in_x && in_z && in_y), "{} blocks the Lincoln Way driveway entry", b.name);
        }
    }

    #[test]
    fn the_frame_turns_the_model_toward_the_shop() {
        // a canopy 16 m along the street and 12 m deep, and a shop 20 m behind it
        let canopy = [[0.0, -8.0], [0.0, 8.0], [12.0, 8.0], [12.0, -8.0]];
        let shop = [[20.0, -6.0], [20.0, 6.0], [36.0, 6.0], [36.0, -6.0]];
        let _placement = Placement { canopy_centre_model: [15.1, 7.065], shop_centre_model: [20.495, 28.31] };
        let (a, b, _, _, centre) = oriented_box(&canopy).unwrap();
        assert!((centre - DVec2::new(6.0, 0.0)).length() < 1e-9);
        let to_shop = DVec2::new(28.0, 0.0) - centre;
        let mut into = if to_shop.dot(b).abs() >= to_shop.dot(a).abs() { b } else { a };
        if into.dot(to_shop) < 0.0 {
            into = -into;
        }
        let along = DVec2::new(into.y, -into.x);
        assert!(into.dot(to_shop) > 0.0, "the model's +Z must point at the shop");
        // (along, up, into) is right-handed: into = along x up
        assert!((DVec2::new(-along.y, along.x) - into).length() < 1e-9);
        let _ = shop;
    }

    #[test]
    fn a_box_is_twelve_outward_triangles() {
        let tris = box_triangles([0.0, 0.0, 0.0], [1.0, 2.0, 3.0]);
        assert_eq!(tris.len(), 12);
        for t in &tris {
            let (a, b, c) = (DVec3::from_array(t[0]), DVec3::from_array(t[1]), DVec3::from_array(t[2]));
            let n = (b - a).cross(c - b);
            let mid = (a + b + c) / 3.0 - DVec3::new(0.5, 1.0, 1.5);
            assert!(n.dot(mid) > 0.0, "a face points into the box");
        }
    }
}
