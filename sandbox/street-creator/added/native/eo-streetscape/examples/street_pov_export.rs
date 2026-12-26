//! Headless 120 m street patch exporter for Stage 1 (shapes) & Stage 2 (look) POV evaluation.
//!
//! Zero city or street names in builder/export logic: every place is pure data + rulebook.
//! Exports standard glTF 2.0 `.glb` meshes (`street.glb`, `terrain_skirt.glb`,
//! `buildings_proxy.glb`, `props_proxy.glb`) plus Blender Z-up metric JSONs
//! (`camera_path.json`, `buildings.json`, `props.json`, `surface_legend.json`,
//! `metadata.json`, `walk_telemetry.json`).

use anyhow::{Context, Result, bail};
use eo_data::standards::Rulebook;
use eo_streetscape::contract::MarkingKind;
use eo_streetscape::geom2d::{
    P2, add, dist, distance_to_ring_boundary, ensure_positive_winding,
    normalize, point_in_polygon, polygon_area, right_normal, scale,
    sub, triangulate_polygon,
};
use eo_streetscape::heights::{ElevationSampler, GridElevationSampler};
use eo_streetscape::ingest::{
    GlobalFrame, LotStallAngle, SourceDriveThrough, SourceDriveway, SourceLot,
    SourceNetwork, SourceWay,
};
use eo_streetscape::validate::validate_world;
use eo_streetscape::{StreetscapeBuildOptions, StreetscapeWorld, SurfaceKind, sem_flags};
use glam::Vec3;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, HashMap};
use std::f64::consts::PI;
use std::path::{Path, PathBuf};

// ---------------------------------------------------------------------------
// World-only DEM sampler (Copernicus GLO-30 cleaned grid, zero city data)
// ---------------------------------------------------------------------------

struct WorldDem {
    x0: f64,
    z0: f64,
    c: f64,
    w: usize,
    h: usize,
    y: Vec<f32>,
}

impl WorldDem {
    fn load(world_dir: &Path) -> Result<Self> {
        let meta: serde_json::Value =
            serde_json::from_slice(&std::fs::read(world_dir.join("dem-world.json"))?)?;
        let raw = std::fs::read(world_dir.join("dem-world.f32"))?;
        let y: Vec<f32> = raw
            .chunks_exact(4)
            .map(|b| f32::from_le_bytes(b.try_into().unwrap()))
            .collect();
        let w = meta["w"].as_u64().context("dem w")? as usize;
        let h = meta["h"].as_u64().context("dem h")? as usize;
        if y.len() < w * h {
            bail!("dem-world.f32 truncated: {} < {}", y.len(), w * h);
        }
        Ok(Self {
            x0: meta["x0"].as_f64().context("dem x0")?,
            z0: meta["z0"].as_f64().context("dem z0")?,
            c: meta["c"].as_f64().context("dem c")?,
            w,
            h,
            y,
        })
    }

    fn bounds_xz(&self) -> ([f64; 2], [f64; 2]) {
        (
            [self.x0, self.z0],
            [
                self.x0 + (self.w.saturating_sub(1)) as f64 * self.c,
                self.z0 + (self.h.saturating_sub(1)) as f64 * self.c,
            ],
        )
    }
}

impl ElevationSampler for WorldDem {
    fn sample_ground(&self, x: f64, z: f64) -> f64 {
        let fx = ((x - self.x0) / self.c).clamp(0.0, self.w as f64 - 1.001);
        let fz = ((z - self.z0) / self.c).clamp(0.0, self.h as f64 - 1.001);
        let i = fx as usize;
        let j = fz as usize;
        let u = fx - i as f64;
        let v = fz - j as f64;
        let g = |ii: usize, jj: usize| self.y[jj * self.w + ii] as f64;
        (g(i, j) * (1.0 - u) + g(i + 1, j) * u) * (1.0 - v)
            + (g(i, j + 1) * (1.0 - u) + g(i + 1, j + 1) * u) * v
    }
}

// ---------------------------------------------------------------------------
// Deterministic RNG (SplitMix64) for post-freeze random place drawing
// ---------------------------------------------------------------------------

struct Rng64(u64);

impl Rng64 {
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e3779b97f4a7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
        z ^ (z >> 31)
    }

    fn shuffle<T>(&mut self, slice: &mut [T]) {
        for i in (1..slice.len()).rev() {
            let j = (self.next_u64() as usize) % (i + 1);
            slice.swap(i, j);
        }
    }
}

// ---------------------------------------------------------------------------
// Surface-tag legend (21 canonical tags shared with Stage 2 @look)
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
enum SurfaceTag {
    Asphalt,
    Gutter,
    JunctionPad,
    CurbFace,
    CurbFaceRed,
    CurbTop,
    CurbTopRed,
    Sidewalk,
    CurbRamp,
    MarkingCrosswalk,
    MarkingWhite,
    MarkingYellow,
    Verge,
    Grass,
    DrivewayApron,
    ParkingLot,
    RetainingWall,
    Plaza,
    BikeLane,
    Median,
    Handrail,
    Rail,
}

#[path = "street_pov/furniture.rs"]
mod furniture;
#[path = "street_pov/wheel_stops.rs"]
mod wheel_stops;
#[path = "street_pov/mast_inventory.rs"]
mod mast_inventory;
#[path = "street_pov/halo_support.rs"]
mod halo_support;
#[path = "street_pov/crossing_support.rs"]
mod crossing_support;
#[path = "street_pov/level.rs"]
mod level;
#[path = "street_pov/wall.rs"]
mod wall;

// A traffic island can support a sign only when its inventory places
// every plate there. A nearby median never substitutes for a sidewalk.
fn sign_support_surface(tag: SurfaceTag, plates: &[serde_json::Value]) -> bool {
    match tag {
        SurfaceTag::Sidewalk | SurfaceTag::Verge | SurfaceTag::Plaza => true,
        SurfaceTag::Median => !plates.is_empty() && plates.iter().all(|p| {
            p["record"] == "SFMTA" && p["corner"].as_str().is_some_and(|s| {
                s.split(',').next().is_some_and(|v| v.trim() == "CENTER ISLAND")
            })
        }),
        _ => false,
    }
}

#[test]
fn inventoried_island_requires_actual_median_or_pedestrian_ground() {
    use SurfaceTag::*;
    let island = serde_json::json!({"record":"SFMTA", "corner":"CENTER ISLAND, WESTBOUND TRAFFIC"});
    let kerb = serde_json::json!({"record":"SFMTA", "corner":"SOUTH SIDE"});
    assert!(sign_support_surface(Median, std::slice::from_ref(&island)));
    assert!(sign_support_surface(Sidewalk, std::slice::from_ref(&kerb)));
    for other in [Asphalt, Gutter, JunctionPad] {
        assert!(!sign_support_surface(other, std::slice::from_ref(&island)));
    }
    assert!(!sign_support_surface(Median, &[]));
    assert!(!sign_support_surface(Median, &[island, kerb]));
}

impl SurfaceTag {
    const ALL: [Self; 22] = [
        Self::Asphalt,
        Self::Gutter,
        Self::JunctionPad,
        Self::CurbFace,
        Self::CurbFaceRed,
        Self::CurbTop,
        Self::CurbTopRed,
        Self::Sidewalk,
        Self::CurbRamp,
        Self::MarkingCrosswalk,
        Self::MarkingWhite,
        Self::MarkingYellow,
        Self::Verge,
        Self::Grass,
        Self::DrivewayApron,
        Self::ParkingLot,
        Self::RetainingWall,
        Self::Plaza,
        Self::BikeLane,
        Self::Median,
        Self::Handrail,
        Self::Rail,
    ];

    fn key(self) -> &'static str {
        match self {
            Self::Asphalt => "asphalt",
            Self::Gutter => "gutter",
            Self::JunctionPad => "junction_pad",
            Self::CurbFace => "curb_face",
            Self::CurbFaceRed => "curb_face_red",
            Self::CurbTop => "curb_top",
            Self::CurbTopRed => "curb_top_red",
            Self::Sidewalk => "sidewalk",
            Self::CurbRamp => "curb_ramp",
            Self::MarkingCrosswalk => "marking_crosswalk",
            Self::MarkingWhite => "marking_white",
            Self::MarkingYellow => "marking_yellow",
            Self::Verge => "verge",
            Self::Grass => "grass",
            Self::DrivewayApron => "driveway_apron",
            Self::ParkingLot => "parking_lot",
            Self::RetainingWall => "retaining_wall",
            Self::Plaza => "plaza",
            Self::BikeLane => "bike_lane",
            Self::Median => "median",
            Self::Handrail => "handrail",
            Self::Rail => "rail",
        }
    }

    fn mat_name(self) -> String {
        format!("mat_{}", self.key())
    }

    fn node_name(self) -> String {
        format!("street_{}", self.key())
    }

    /// Distinct, calibrated Stage 1 flat-colour palette (sRGB 0..255) so every
    /// geometric element (curb face vs curb top vs gutter vs ramp vs crosswalk)
    /// reads unmistakably in shapes-only critique.
    fn srgb(self) -> [u8; 3] {
        match self {
            Self::Asphalt => [74, 78, 84],
            Self::Gutter => [110, 115, 122],
            Self::JunctionPad => [68, 72, 78],
            Self::CurbFace => [146, 148, 152],
            Self::CurbFaceRed => [186, 68, 62],
            Self::CurbTop => [174, 174, 172],
            Self::CurbTopRed => [196, 78, 72],
            Self::Sidewalk => [198, 194, 186],
            Self::CurbRamp => [216, 186, 98],
            Self::MarkingCrosswalk => [236, 236, 232],
            Self::MarkingWhite => [228, 228, 224],
            Self::MarkingYellow => [222, 184, 64],
            Self::Verge => [138, 134, 118],
            Self::Grass => [118, 142, 102],
            Self::DrivewayApron => [176, 170, 160],
            Self::ParkingLot => [88, 92, 98],
            Self::RetainingWall => [152, 150, 146],
            Self::Plaza => [204, 196, 182],
            Self::BikeLane => [88, 146, 112],
            Self::Median => [136, 144, 126],
            Self::Handrail => [52, 56, 62],
            Self::Rail => [104, 112, 122],
        }
    }

    fn is_walkable_solid(self) -> bool {
        !matches!(
            self,
            Self::CurbFace
                | Self::CurbFaceRed
                | Self::RetainingWall
                | Self::Handrail
                | Self::Rail
                | Self::MarkingCrosswalk
                | Self::MarkingWhite
                | Self::MarkingYellow
        )
    }

    fn is_pedestrian_walk(self) -> bool {
        matches!(
            self,
            Self::Sidewalk | Self::CurbTop | Self::CurbTopRed | Self::CurbRamp | Self::Plaza | Self::DrivewayApron
        )
    }

    fn is_motor_road(self) -> bool {
        matches!(
            self,
            Self::Asphalt
                | Self::Gutter
                | Self::JunctionPad
                | Self::BikeLane
                | Self::Rail
                | Self::MarkingCrosswalk
                | Self::MarkingWhite
                | Self::MarkingYellow
        )
    }
}

fn is_narrow_median(
    grid: &SpatialTriGrid,
    p: [f64; 2],
    dir: [f64; 2],
    z_hint: f64,
    origin: [f64; 3],
    buildings: &[ExportBuilding],
) -> bool {
    let lat = [-dir[1], dir[0]];
    let mut road_pos = false;
    let mut road_neg = false;
    let mut bldg_pos = false;
    let mut bldg_neg = false;
    for &d in &[1.1_f64, 2.2, 3.5, 5.0, 6.8, 8.5] {
        if !road_pos && !bldg_pos {
            let q = [p[0] + lat[0] * d, p[1] + lat[1] * d];
            if is_point_inside_any_building(blender_xy_to_game_xz(q, origin), buildings, 0.25) {
                bldg_pos = true;
            } else if let Some((hz, tg)) = grid.raycast_down(q[0], q[1], z_hint + 1.5) {
                if tg.is_motor_road() && (hz - z_hint).abs() < 1.2 {
                    road_pos = true;
                }
            }
        }
        if !road_neg && !bldg_neg {
            let q = [p[0] - lat[0] * d, p[1] - lat[1] * d];
            if is_point_inside_any_building(blender_xy_to_game_xz(q, origin), buildings, 0.25) {
                bldg_neg = true;
            } else if let Some((hz, tg)) = grid.raycast_down(q[0], q[1], z_hint + 1.5) {
                if tg.is_motor_road() && (hz - z_hint).abs() < 1.2 {
                    road_neg = true;
                }
            }
        }
        if road_pos && road_neg {
            return true;
        }
    }
    false
}

fn srgb_u8_to_linear(c: u8) -> f32 {
    let s = c as f32 / 255.0;
    if s <= 0.04045 {
        s / 12.92
    } else {
        ((s + 0.055) / 1.055).powf(2.4)
    }
}

fn classify_surface_tag(kind: SurfaceKind, flags: u32, gutter_dist_m: f32, rgba: u32) -> SurfaceTag {
    let r = (rgba & 0xFF) as u8;
    let g = ((rgba >> 8) & 0xFF) as u8;
    let b = ((rgba >> 16) & 0xFF) as u8;
    let is_red = (flags & sem_flags::RED_CURB) != 0
        || (flags & sem_flags::CURB_COLOR_MASK) == sem_flags::CURB_COLOR_RED;
    match kind {
        SurfaceKind::Asphalt => SurfaceTag::Asphalt,
        SurfaceKind::Gutter => SurfaceTag::Gutter,
        SurfaceKind::JunctionPad => SurfaceTag::JunctionPad,
        SurfaceKind::CurbFace => {
            if is_red {
                SurfaceTag::CurbFaceRed
            } else {
                SurfaceTag::CurbFace
            }
        }
        SurfaceKind::CurbTop => {
            if is_red {
                SurfaceTag::CurbTopRed
            } else {
                SurfaceTag::CurbTop
            }
        }
        SurfaceKind::Sidewalk => SurfaceTag::Sidewalk,
        SurfaceKind::CurbRamp => SurfaceTag::CurbRamp,
        SurfaceKind::Marking => {
            if (flags & sem_flags::CROSSWALK) != 0 {
                SurfaceTag::MarkingCrosswalk
            } else if r > 175 && g > 135 && b < 115 {
                SurfaceTag::MarkingYellow
            } else {
                SurfaceTag::MarkingWhite
            }
        }
        SurfaceKind::Verge => SurfaceTag::Verge,
        SurfaceKind::Grass => SurfaceTag::Grass,
        SurfaceKind::DrivewayApron => SurfaceTag::DrivewayApron,
        SurfaceKind::ParkingLot => SurfaceTag::ParkingLot,
        SurfaceKind::RetainingWall => {
            // Raised junction refuge/splitter island curb rims (`mesh.rs:emit_raised_j_island`)
            // carry `SurfaceKind::RetainingWall` internally to avoid colliding with road-edge
            // curb checks, while stamping `NO_PARK_ZONE` + `gutter_dist_m == 0.0` (distinct from
            // real retaining walls, stair cheeks, and garage cheeks which use `flags == 0` or
            // `gutter_dist_m < 0.0`). Export them under their true physical tag `CurbFace`.
            if (flags & sem_flags::NO_PARK_ZONE) != 0 && gutter_dist_m >= 0.0 {
                SurfaceTag::CurbFace
            } else {
                SurfaceTag::RetainingWall
            }
        }
        SurfaceKind::Plaza => SurfaceTag::Plaza,
        SurfaceKind::BikeLane => SurfaceTag::BikeLane,
        SurfaceKind::Median => SurfaceTag::Median,
        SurfaceKind::Handrail => SurfaceTag::Handrail,
        SurfaceKind::Rail => SurfaceTag::Rail,
    }
}

// ---------------------------------------------------------------------------
// Minimal zero-dependency glTF 2.0 `.glb` writer (exact Y-up -> Blender Z-up)
// ---------------------------------------------------------------------------

#[derive(Clone, Debug)]
struct GlbMeshBucket {
    node_name: String,
    mat_name: String,
    base_color_srgb: [u8; 3],
    positions: Vec<[f32; 3]>,
    normals: Vec<[f32; 3]>,
    uvs: Vec<[f32; 2]>,
    colors: Vec<[u8; 4]>,
    sem_wear: Option<Vec<[f32; 4]>>,
    indices: Vec<u32>,
}

impl GlbMeshBucket {
    fn new(node_name: String, mat_name: String, base_color_srgb: [u8; 3], with_wear: bool) -> Self {
        Self {
            node_name,
            mat_name,
            base_color_srgb,
            positions: Vec::new(),
            normals: Vec::new(),
            uvs: Vec::new(),
            colors: Vec::new(),
            sem_wear: with_wear.then(Vec::new),
            indices: Vec::new(),
        }
    }

    fn push_tri(
        &mut self,
        p: [[f32; 3]; 3],
        n: [[f32; 3]; 3],
        uv: [[f32; 2]; 3],
        col: [[u8; 4]; 3],
        wear: Option<[[f32; 4]; 3]>,
    ) {
        let base = self.positions.len() as u32;
        for k in 0..3 {
            let pp = p[k];
            let mut nn = Vec3::from_array(n[k]);
            if !nn.is_finite() || nn.length_squared() < 1e-8 {
                let e1 = Vec3::from_array(p[1]) - Vec3::from_array(p[0]);
                let e2 = Vec3::from_array(p[2]) - Vec3::from_array(p[0]);
                nn = e1.cross(e2);
                nn = if nn.length_squared() > 1e-12 {
                    nn.normalize()
                } else {
                    Vec3::Y
                };
            } else {
                nn = nn.normalize();
            }
            let mut u = uv[k];
            if !u[0].is_finite() {
                u[0] = 0.0;
            }
            if !u[1].is_finite() {
                u[1] = 0.0;
            }
            self.positions.push(pp);
            self.normals.push(nn.to_array());
            self.uvs.push(u);
            self.colors.push(col[k]);
            if let Some(ref mut wv) = self.sem_wear {
                let ww = wear.map(|a| a[k]).unwrap_or([-2.0, -1.0, -1.0, 0.0]);
                wv.push(ww);
            }
        }
        self.indices.extend_from_slice(&[base, base + 1, base + 2]);
    }

    fn tri_count(&self) -> usize {
        self.indices.len() / 3
    }
}

fn write_glb(path: &Path, buckets: &[GlbMeshBucket]) -> Result<()> {
    let mut bin: Vec<u8> = Vec::new();
    let mut buffer_views: Vec<serde_json::Value> = Vec::new();
    let mut accessors: Vec<serde_json::Value> = Vec::new();
    let mut materials: Vec<serde_json::Value> = Vec::new();
    let mut mat_index: HashMap<String, usize> = HashMap::new();
    let mut meshes: Vec<serde_json::Value> = Vec::new();
    let mut nodes: Vec<serde_json::Value> = Vec::new();

    let pad4 = |buf: &mut Vec<u8>| {
        while buf.len() % 4 != 0 {
            buf.push(0);
        }
    };

    for b in buckets {
        if b.indices.is_empty() {
            continue;
        }
        let mi = if let Some(&existing) = mat_index.get(&b.mat_name) {
            existing
        } else {
            let idx = materials.len();
            let [r, g, bl] = b.base_color_srgb;
            materials.push(serde_json::json!({
                "name": b.mat_name,
                "pbrMetallicRoughness": {
                    "baseColorFactor": [
                        srgb_u8_to_linear(r),
                        srgb_u8_to_linear(g),
                        srgb_u8_to_linear(bl),
                        1.0
                    ],
                    "metallicFactor": 0.0,
                    "roughnessFactor": 0.92
                },
                "doubleSided": false
            }));
            mat_index.insert(b.mat_name.clone(), idx);
            idx
        };

        let mut push_view = |bytes: &[u8], target: Option<u32>| -> usize {
            pad4(&mut bin);
            let offset = bin.len();
            bin.extend_from_slice(bytes);
            let idx = buffer_views.len();
            let mut obj = serde_json::json!({
                "buffer": 0,
                "byteOffset": offset,
                "byteLength": bytes.len()
            });
            if let Some(t) = target {
                obj["target"] = serde_json::json!(t);
            }
            buffer_views.push(obj);
            idx
        };

        // POSITION
        let mut mn = [f32::INFINITY; 3];
        let mut mx = [f32::NEG_INFINITY; 3];
        for p in &b.positions {
            for k in 0..3 {
                mn[k] = mn[k].min(p[k]);
                mx[k] = mx[k].max(p[k]);
            }
        }
        let pos_bv = push_view(bytemuck::cast_slice(&b.positions), Some(34962));
        let pos_acc = accessors.len();
        accessors.push(serde_json::json!({
            "bufferView": pos_bv,
            "componentType": 5126,
            "count": b.positions.len(),
            "type": "VEC3",
            "min": mn,
            "max": mx
        }));

        // NORMAL
        let nrm_bv = push_view(bytemuck::cast_slice(&b.normals), Some(34962));
        let nrm_acc = accessors.len();
        accessors.push(serde_json::json!({
            "bufferView": nrm_bv,
            "componentType": 5126,
            "count": b.normals.len(),
            "type": "VEC3"
        }));

        // TEXCOORD_0
        let uv_bv = push_view(bytemuck::cast_slice(&b.uvs), Some(34962));
        let uv_acc = accessors.len();
        accessors.push(serde_json::json!({
            "bufferView": uv_bv,
            "componentType": 5126,
            "count": b.uvs.len(),
            "type": "VEC2"
        }));

        // COLOR_0 (normalized UNSIGNED_BYTE VEC4)
        let col_bv = push_view(bytemuck::cast_slice(&b.colors), Some(34962));
        let col_acc = accessors.len();
        accessors.push(serde_json::json!({
            "bufferView": col_bv,
            "componentType": 5121,
            "normalized": true,
            "count": b.colors.len(),
            "type": "VEC4"
        }));

        let mut attrs = serde_json::json!({
            "POSITION": pos_acc,
            "NORMAL": nrm_acc,
            "TEXCOORD_0": uv_acc,
            "COLOR_0": col_acc
        });

        if let Some(ref wv) = b.sem_wear {
            let w_bv = push_view(bytemuck::cast_slice(wv), Some(34962));
            let w_acc = accessors.len();
            accessors.push(serde_json::json!({
                "bufferView": w_bv,
                "componentType": 5126,
                "count": wv.len(),
                "type": "VEC4"
            }));
            attrs["_SEM_WEAR"] = serde_json::json!(w_acc);
        }

        // INDICES
        let idx_bv = push_view(bytemuck::cast_slice(&b.indices), Some(34963));
        let idx_acc = accessors.len();
        accessors.push(serde_json::json!({
            "bufferView": idx_bv,
            "componentType": 5125,
            "count": b.indices.len(),
            "type": "SCALAR"
        }));

        let mesh_idx = meshes.len();
        meshes.push(serde_json::json!({
            "name": b.node_name,
            "primitives": [{
                "attributes": attrs,
                "indices": idx_acc,
                "material": mi,
                "mode": 4
            }]
        }));
        nodes.push(serde_json::json!({
            "name": b.node_name,
            "mesh": mesh_idx
        }));
    }

    pad4(&mut bin);
    let root_nodes: Vec<usize> = (0..nodes.len()).collect();
    let gltf = serde_json::json!({
        "asset": { "version": "2.0", "generator": "eo-streetscape street_pov_export" },
        "scene": 0,
        "scenes": [{ "nodes": root_nodes }],
        "nodes": nodes,
        "meshes": meshes,
        "materials": materials,
        "buffers": [{ "byteLength": bin.len() }],
        "bufferViews": buffer_views,
        "accessors": accessors
    });
    let mut json_bytes = serde_json::to_vec(&gltf)?;
    while json_bytes.len() % 4 != 0 {
        json_bytes.push(b' ');
    }
    let total_len = 12 + 8 + json_bytes.len() + 8 + bin.len();
    let mut out = Vec::with_capacity(total_len);
    out.extend_from_slice(b"glTF");
    out.extend_from_slice(&2u32.to_le_bytes());
    out.extend_from_slice(&(total_len as u32).to_le_bytes());
    out.extend_from_slice(&(json_bytes.len() as u32).to_le_bytes());
    out.extend_from_slice(b"JSON");
    out.extend_from_slice(&json_bytes);
    out.extend_from_slice(&(bin.len() as u32).to_le_bytes());
    out.extend_from_slice(b"BIN\0");
    out.extend_from_slice(&bin);
    std::fs::write(path, out).with_context(|| format!("writing {}", path.display()))
}

// ---------------------------------------------------------------------------
// World-only OSM & MS-Buildings loaders (ZERO city records read)
// ---------------------------------------------------------------------------

#[derive(Deserialize)]
struct RawOsmFile {
    ways: Vec<RawOsmWay>,
    ctrl: Vec<serde_json::Value>,
}

#[derive(Deserialize)]
struct RawOsmWay {
    id: String,
    tags: HashMap<String, String>,
    pts: Vec<[f64; 2]>,
}

fn is_offstreet_service_way(tags: &HashMap<String, String>) -> bool {
    if tags.get("highway").map(|s| s.as_str()) != Some("service") {
        return false;
    }
    matches!(
        tags.get("service").map(|s| s.as_str()),
        Some("parking_aisle" | "driveway" | "drive-through" | "drive_through" | "emergency_access" | "parking")
    )
}

fn osm_way_to_source(w: &RawOsmWay) -> Option<SourceWay> {
    let hw = w.tags.get("highway")?;
    if w.pts.len() < 2 || is_offstreet_service_way(&w.tags) {
        return None;
    }
    let mut s = SourceWay::simple(
        &w.id,
        w.tags.get("name").map_or("", |v| v.as_str()),
        hw,
        w.pts.clone(),
    );
    // Absence of a parking tag is unknown. In particular it cannot justify
    // widening both sides of a one-way carriageway at a divided-road merge.
    s.apply_osm_tags(&w.tags);
    Some(s)
}

#[derive(Clone, Debug)]
struct ExportBuilding {
    id: String,
    ring_game: Vec<P2>,
    height_m: f64,
    height_status: String,
    floors: Option<u32>,
    floors_status: String,
    use_type: String,
}

fn load_world_ms_buildings(
    world_dir: &Path,
    frame: &GlobalFrame,
    center: P2,
    radius_m: f64,
) -> Result<Vec<ExportBuilding>> {
    let raw: Vec<(Option<f64>, Vec<[f64; 2]>)> =
        serde_json::from_slice(&std::fs::read(world_dir.join("ms-buildings.json"))?)?;
    let mut out = Vec::new();
    for (idx, (h_opt, lonlat)) in raw.into_iter().enumerate() {
        if lonlat.len() < 3 {
            continue;
        }
        let mut ring: Vec<P2> = lonlat
            .iter()
            .map(|&[lon, lat]| frame.project(lat, lon))
            .collect();
        if ring.len() >= 2 && dist(ring[0], *ring.last().unwrap()) < 1e-4 {
            ring.pop();
        }
        if ring.len() < 3 {
            continue;
        }
        if !ring.iter().any(|&p| dist(p, center) <= radius_m) {
            continue;
        }
        ensure_positive_winding(&mut ring);
        let area = polygon_area(&ring);
        if area < 8.0 {
            continue;
        }
        let (height_m, height_status) = match h_opt {
            Some(h) if h.is_finite() && h >= 2.5 => (h.clamp(2.5, 280.0), "measured_ml".to_string()),
            _ => (6.5, "unfinished".to_string()),
        };
        let floors = if height_status != "unfinished" {
            Some(((height_m / 3.2).round() as u32).max(1))
        } else {
            None
        };
        out.push(ExportBuilding {
            id: format!("ms_{idx}"),
            ring_game: ring,
            height_m,
            height_status,
            floors,
            floors_status: "unfinished".to_string(),
            use_type: "unknown".to_string(),
        });
    }
    Ok(out)
}

// ---------------------------------------------------------------------------
// 3D Triangle Raycaster (Blender Z-up local metres) for exact Rule 5 feet!
// ---------------------------------------------------------------------------

#[derive(Clone, Debug)]
struct WalkTri {
    v: [[f64; 3]; 3], // Blender Z-up local [X_east, Y_north, Z_up]
    tag: SurfaceTag,
    min_xy: [f64; 2],
    max_xy: [f64; 2],
}

struct SpatialTriGrid {
    cell_m: f64,
    tris: Vec<WalkTri>,
    cells: HashMap<(i32, i32), Vec<usize>>,
}

impl SpatialTriGrid {
    fn build(tris: Vec<WalkTri>, cell_m: f64) -> Self {
        let mut cells: HashMap<(i32, i32), Vec<usize>> = HashMap::new();
        for (i, t) in tris.iter().enumerate() {
            let x0 = (t.min_xy[0] / cell_m).floor() as i32;
            let x1 = (t.max_xy[0] / cell_m).floor() as i32;
            let y0 = (t.min_xy[1] / cell_m).floor() as i32;
            let y1 = (t.max_xy[1] / cell_m).floor() as i32;
            for gy in y0..=y1 {
                for gx in x0..=x1 {
                    cells.entry((gx, gy)).or_default().push(i);
                }
            }
        }
        Self { cell_m, tris, cells }
    }

    /// Exact downward vertical raycast at Blender XY `(x, y)` from `z_max_ceil` downward.
    /// Returns highest `(z_hit, SurfaceTag)` strictly below `z_max_ceil`. ZERO smoothing.
    fn raycast_down(&self, x: f64, y: f64, z_max_ceil: f64) -> Option<(f64, SurfaceTag)> {
        let gx = (x / self.cell_m).floor() as i32;
        let gy = (y / self.cell_m).floor() as i32;
        let list = self.cells.get(&(gx, gy))?;
        let mut best: Option<(f64, SurfaceTag)> = None;
        for &ti in list {
            let t = &self.tris[ti];
            if x < t.min_xy[0] - 1e-6
                || x > t.max_xy[0] + 1e-6
                || y < t.min_xy[1] - 1e-6
                || y > t.max_xy[1] + 1e-6
            {
                continue;
            }
            if let Some(zh) = tri_z_at_xy(&t.v, x, y) {
                if zh <= z_max_ceil {
                    if best.is_none_or(|(bz, _)| zh > bz) {
                        best = Some((zh, t.tag));
                    }
                }
            }
        }
        best
    }
}

fn tri_z_at_xy(v: &[[f64; 3]; 3], x: f64, y: f64) -> Option<f64> {
    let (ax, ay, az) = (v[0][0], v[0][1], v[0][2]);
    let (bx, by, bz) = (v[1][0], v[1][1], v[1][2]);
    let (cx, cy, cz) = (v[2][0], v[2][1], v[2][2]);
    let denom = (by - cy) * (ax - cx) + (cx - bx) * (ay - cy);
    if denom.abs() < 1e-10 {
        return None;
    }
    let w0 = ((by - cy) * (x - cx) + (cx - bx) * (y - cy)) / denom;
    let w1 = ((cy - ay) * (x - cx) + (ax - cx) * (y - cy)) / denom;
    let w2 = 1.0 - w0 - w1;
    let eps = -1e-5;
    if w0 >= eps && w1 >= eps && w2 >= eps {
        Some(w0 * az + w1 * bz + w2 * cz)
    } else {
        None
    }
}

#[inline]
fn game_xz_to_blender_xy(p: P2, origin: [f64; 3]) -> [f64; 2] {
    [p[0] - origin[0], -(p[1] - origin[2])]
}

#[inline]
fn blender_xy_to_game_xz(p: [f64; 2], origin: [f64; 3]) -> P2 {
    [p[0] + origin[0], origin[2] - p[1]]
}

// ---------------------------------------------------------------------------
// Geometry helpers for proxy buildings & posts
// ---------------------------------------------------------------------------

fn append_building_box(
    bucket: &mut GlbMeshBucket,
    ring_game: &[P2],
    base_y_game: f64,
    top_y_game: f64,
    origin: [f64; 3],
) {
    let mut ring = ring_game.to_vec();
    ensure_positive_winding(&mut ring);
    if ring.len() < 3 || top_y_game <= base_y_game + 0.5 {
        return;
    }
    let col = [176, 174, 170, 255];
    let h = (top_y_game - base_y_game) as f32;
    let yb = (base_y_game - origin[1]) as f32;
    let yt = (top_y_game - origin[1]) as f32;

    // Walls (positive winding in game XZ means right_normal points OUTWARD)
    let mut perim_s = 0.0_f32;
    for i in 0..ring.len() {
        let a = ring[i];
        let b = ring[(i + 1) % ring.len()];
        let seg_l = dist(a, b);
        if seg_l < 0.05 {
            continue;
        }
        let d = normalize(sub(b, a));
        let out_n = right_normal(d);
        let n = [out_n[0] as f32, 0.0, out_n[1] as f32];
        let ax = (a[0] - origin[0]) as f32;
        let az = (a[1] - origin[2]) as f32;
        let bx = (b[0] - origin[0]) as f32;
        let bz = (b[1] - origin[2]) as f32;
        let p0 = [ax, yb, az];
        let p1 = [bx, yb, bz];
        let p2 = [bx, yt, bz];
        let p3 = [ax, yt, az];
        // Verify outward winding `(p1-p0) x (p2-p0)` matches `n`
        let e1 = Vec3::from_array(p1) - Vec3::from_array(p0);
        let e2 = Vec3::from_array(p2) - Vec3::from_array(p0);
        let cn = e1.cross(e2);
        let u0 = perim_s;
        let u1 = perim_s + seg_l as f32;
        if cn.dot(Vec3::from_array(n)) >= 0.0 {
            bucket.push_tri([p0, p1, p2], [n; 3], [[u0, 0.0], [u1, 0.0], [u1, h]], [col; 3], None);
            bucket.push_tri([p0, p2, p3], [n; 3], [[u0, 0.0], [u1, h], [u0, h]], [col; 3], None);
        } else {
            bucket.push_tri([p0, p2, p1], [n; 3], [[u0, 0.0], [u1, h], [u1, 0.0]], [col; 3], None);
            bucket.push_tri([p0, p3, p2], [n; 3], [[u0, 0.0], [u0, h], [u1, h]], [col; 3], None);
        }
        perim_s = u1;
    }

    // Flat roof
    let (rv, rt) = triangulate_polygon(&ring, &[]);
    let n_up = [0.0_f32, 1.0, 0.0];
    for tri in rt {
        let mut pts = tri.map(|vi| {
            let p = rv[vi];
            [(p[0] - origin[0]) as f32, yt, (p[1] - origin[2]) as f32]
        });
        let mut uvs = tri.map(|vi| {
            let p = rv[vi];
            [(p[0] - origin[0]) as f32, (p[1] - origin[2]) as f32]
        });
        let e1 = Vec3::from_array(pts[1]) - Vec3::from_array(pts[0]);
        let e2 = Vec3::from_array(pts[2]) - Vec3::from_array(pts[0]);
        if e1.cross(e2).y < 0.0 {
            pts.swap(1, 2);
            uvs.swap(1, 2);
        }
        bucket.push_tri(pts, [n_up; 3], uvs, [col; 3], None);
    }
}

fn append_cylinder_post(
    bucket: &mut GlbMeshBucket,
    base_gltf: [f32; 3],
    radius: f32,
    height: f32,
    sides: usize,
    col: [u8; 4],
) {
    let [cx, y0, cz] = base_gltf;
    let y1 = y0 + height;
    for i in 0..sides {
        let a0 = (i as f32) * std::f32::consts::TAU / (sides as f32);
        let a1 = ((i + 1) as f32) * std::f32::consts::TAU / (sides as f32);
        let (c0, s0) = (a0.cos(), a0.sin());
        let (c1, s1) = (a1.cos(), a1.sin());
        let p0 = [cx + radius * c0, y0, cz + radius * s0];
        let p1 = [cx + radius * c1, y0, cz + radius * s1];
        let p2 = [cx + radius * c1, y1, cz + radius * s1];
        let p3 = [cx + radius * c0, y1, cz + radius * s0];
        let n0 = [c0, 0.0, s0];
        let n1 = [c1, 0.0, s1];
        let u0 = (i as f32) / (sides as f32) * std::f32::consts::TAU * radius;
        let u1 = ((i + 1) as f32) / (sides as f32) * std::f32::consts::TAU * radius;
        // Outward winding in right-handed Y-up: check normal dot
        let e1 = Vec3::from_array(p1) - Vec3::from_array(p0);
        let e2 = Vec3::from_array(p2) - Vec3::from_array(p0);
        let n_avg = Vec3::new(c0 + c1, 0.0, s0 + s1);
        if e1.cross(e2).dot(n_avg) >= 0.0 {
            bucket.push_tri([p0, p1, p2], [n0, n1, n1], [[u0, 0.0], [u1, 0.0], [u1, height]], [col; 3], None);
            bucket.push_tri([p0, p2, p3], [n0, n1, n0], [[u0, 0.0], [u1, height], [u0, height]], [col; 3], None);
        } else {
            bucket.push_tri([p0, p2, p1], [n0, n1, n1], [[u0, 0.0], [u1, height], [u1, 0.0]], [col; 3], None);
            bucket.push_tri([p0, p3, p2], [n0, n0, n1], [[u0, 0.0], [u0, height], [u1, height]], [col; 3], None);
        }
        // Top cap
        let pc = [cx, y1, cz];
        let nu = [0.0, 1.0, 0.0];
        let mut cap = [pc, p3, p2];
        let ce = (Vec3::from_array(cap[1]) - Vec3::from_array(cap[0]))
            .cross(Vec3::from_array(cap[2]) - Vec3::from_array(cap[0]));
        if ce.y < 0.0 {
            cap.swap(1, 2);
        }
        bucket.push_tri(cap, [nu; 3], [[0.0, 0.0], [radius, 0.0], [0.0, radius]], [col; 3], None);
    }
}

fn append_oriented_box(
    bucket: &mut GlbMeshBucket,
    center_gltf: [f32; 3],
    half_extents: [f32; 3], // [hx_along_yaw, hy_up, hz_perp]
    yaw_game_rad: f32,
    col: [u8; 4],
) {
    let (cy, sy) = (yaw_game_rad.cos(), yaw_game_rad.sin());
    let local_to_world = |lx: f32, ly: f32, lz: f32| -> [f32; 3] {
        [
            center_gltf[0] + lx * cy - lz * sy,
            center_gltf[1] + ly,
            center_gltf[2] + lx * sy + lz * cy,
        ]
    };
    let [hx, hy, hz] = half_extents;
    let corners = [
        local_to_world(-hx, -hy, -hz),
        local_to_world(hx, -hy, -hz),
        local_to_world(hx, -hy, hz),
        local_to_world(-hx, -hy, hz),
        local_to_world(-hx, hy, -hz),
        local_to_world(hx, hy, -hz),
        local_to_world(hx, hy, hz),
        local_to_world(-hx, hy, hz),
    ];
    let faces: [([usize; 4], [f32; 3]); 6] = [
        ([0, 3, 2, 1], [0.0, -1.0, 0.0]),
        ([4, 5, 6, 7], [0.0, 1.0, 0.0]),
        ([0, 1, 5, 4], [sy, 0.0, -cy]),
        ([2, 3, 7, 6], [-sy, 0.0, cy]),
        ([1, 2, 6, 5], [cy, 0.0, sy]),
        ([3, 0, 4, 7], [-cy, 0.0, -sy]),
    ];
    for (f, n) in faces {
        let p = [corners[f[0]], corners[f[1]], corners[f[2]], corners[f[3]]];
        let e1 = Vec3::from_array(p[1]) - Vec3::from_array(p[0]);
        let e2 = Vec3::from_array(p[2]) - Vec3::from_array(p[0]);
        if e1.cross(e2).dot(Vec3::from_array(n)) >= 0.0 {
            bucket.push_tri([p[0], p[1], p[2]], [n; 3], [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0]], [col; 3], None);
            bucket.push_tri([p[0], p[2], p[3]], [n; 3], [[0.0, 0.0], [1.0, 1.0], [0.0, 1.0]], [col; 3], None);
        } else {
            bucket.push_tri([p[0], p[2], p[1]], [n; 3], [[0.0, 0.0], [1.0, 1.0], [1.0, 0.0]], [col; 3], None);
            bucket.push_tri([p[0], p[3], p[2]], [n; 3], [[0.0, 0.0], [0.0, 1.0], [1.0, 1.0]], [col; 3], None);
        }
    }
}

// ---------------------------------------------------------------------------
// Walk Path Planner: doorway -> sidewalk -> corner -> crosswalk -> far sidewalk
// ---------------------------------------------------------------------------

struct PlannedWalk {
    waypoints_xy: Vec<[f64; 2]>, // Blender Z-up XY metres
    doorway_xy: [f64; 2],
    doorway_out_xy: [f64; 2],
    doorway_building_id: Option<String>,
    corner_s: f64,
    crosswalk_start_s: f64,
    crosswalk_end_s: f64,
    crosswalk_width_m: f64,
    crosswalk_length_m: f64,
}

fn is_point_blocked_by_prop(xy: [f64; 2], prop_obstacles: &[([f64; 2], f64)], capsule_r: f64) -> bool {
    prop_obstacles.iter().any(|&(p, r)| {
        (xy[0] - p[0]).hypot(xy[1] - p[1]) < (capsule_r + r + 0.24)
    })
}

fn is_point_inside_any_building(p_game: P2, buildings: &[ExportBuilding], pad: f64) -> bool {
    for b in buildings {
        if point_in_polygon(p_game, &b.ring_game)
            || (pad > 0.0 && distance_to_ring_boundary(p_game, &b.ring_game) < pad)
        {
            return true;
        }
    }
    false
}

/// Find the closest walkable pedestrian-sidewalk point on the real exported street mesh
/// near `target_xy` within `search_r`, staying clear of buildings.
fn snap_to_pedestrian_mesh(
    grid: &SpatialTriGrid,
    target_xy: [f64; 2],
    z_hint: f64,
    origin: [f64; 3],
    buildings: &[ExportBuilding],
    prop_obstacles: &[([f64; 2], f64)],
    search_r: f64,
) -> Option<[f64; 2]> {
    let check = |xy: [f64; 2]| -> bool {
        let gxz = blender_xy_to_game_xz(xy, origin);
        if is_point_inside_any_building(gxz, buildings, 0.45)
            || is_point_blocked_by_prop(xy, prop_obstacles, 0.35)
        {
            return false;
        }
        grid.raycast_down(xy[0], xy[1], z_hint + 3.0)
            .is_some_and(|(_, tag)| tag.is_pedestrian_walk())
    };
    if check(target_xy) {
        return Some(target_xy);
    }
    let steps = 12;
    for ri in 1..=8 {
        let r = search_r * (ri as f64 / 8.0);
        for k in 0..steps {
            let a = (k as f64) * 2.0 * PI / (steps as f64);
            let cand = [target_xy[0] + r * a.cos(), target_xy[1] + r * a.sin()];
            if check(cand) {
                return Some(cand);
            }
        }
    }
    None
}

/// Trace a continuous polyline along a sidewalk polygon edge / corridor sidewalk offset,
/// verifying every 1.0 m step lands on real walkable pedestrian mesh triangles and avoids buildings.
fn trace_sidewalk_run(
    start_xy: [f64; 2],
    initial_dir_xy: [f64; 2],
    desired_len_m: f64,
    grid: &SpatialTriGrid,
    origin: [f64; 3],
    buildings: &[ExportBuilding],
    prop_obstacles: &[([f64; 2], f64)],
    z_ref: &mut f64,
) -> Vec<[f64; 2]> {
    let mut pts = vec![start_xy];
    let mut cur = start_xy;
    let mut dir = normalize(initial_dir_xy);
    let mut traveled = 0.0;
    let step_m = 1.0;

    let is_walk = |xy: [f64; 2], zc: f64| -> Option<(f64, SurfaceTag)> {
        let gxz = blender_xy_to_game_xz(xy, origin);
        if is_point_inside_any_building(gxz, buildings, 0.45)
            || is_point_blocked_by_prop(xy, prop_obstacles, 0.42)
        {
            return None;
        }
        let (zh, tag) = grid.raycast_down(xy[0], xy[1], zc + 1.5)?;
        if tag.is_pedestrian_walk() && (zh - zc).abs() < 1.2 {
            Some((zh, tag))
        } else {
            None
        }
    };

    // Steering angles in preference order (prefer straight, then slight bend, then corner turn!)
    let cand_angles_deg: [f64; 17] = [
        0.0, 6.0, -6.0, 14.0, -14.0, 24.0, -24.0, 38.0, -38.0, 55.0, -55.0, 72.0, -72.0, 88.0,
        -88.0, 105.0, -105.0,
    ];

    while traveled < desired_len_m {
        // Also score lateral centering (prefer points whose ±0.45 m flanks are flat Sidewalk,
        // and avoid stepping sideways across depressed corner CurbRamp cheek walls!)
        let mut best: Option<(f64, [f64; 2], [f64; 2], f64)> = None;
        for &ang_deg in &cand_angles_deg {
            let a = ang_deg.to_radians();
            let (ca, sa) = (a.cos(), a.sin());
            let ndir = [dir[0] * ca - dir[1] * sa, dir[0] * sa + dir[1] * ca];
            let nxt = [cur[0] + ndir[0] * step_m, cur[1] + ndir[1] * step_m];
            // Avoid tight U-turns back onto already visited points
            if pts.len() >= 4
                && pts[..pts.len() - 3]
                    .iter()
                    .any(|&p| (p[0] - nxt[0]).hypot(p[1] - nxt[1]) < 2.5)
            {
                continue;
            }
            if let Some((zh, ntag)) = is_walk(nxt, *z_ref) {
                let lat = [-ndir[1], ndir[0]];
                let mut margin_score = 0.0;
                for &d_lat in &[0.45, -0.45, 0.85, -0.85] {
                    let probe = [nxt[0] + lat[0] * d_lat, nxt[1] + lat[1] * d_lat];
                    if let Some((_, ptag)) = is_walk(probe, zh) {
                        margin_score += if ptag == SurfaceTag::Sidewalk { 1.0 } else { 0.35 };
                    }
                }
                // 4 m forward lookahead so the walker steers gently around trees/poles well
                // in advance instead of walking up to a tree trunk and yanking into a sharp `~` S-curve!
                let mut ahead_clear = 0usize;
                let mut look_z = zh;
                for lk in 2..=4 {
                    let lp = [cur[0] + ndir[0] * (lk as f64), cur[1] + ndir[1] * (lk as f64)];
                    if let Some((lz, ltag)) = is_walk(lp, look_z) {
                        if ltag == SurfaceTag::Sidewalk || ltag == SurfaceTag::DrivewayApron || ltag == SurfaceTag::Plaza {
                            ahead_clear += 1;
                            look_z = lz;
                        } else {
                            break;
                        }
                    } else {
                        break;
                    }
                }
                // Check intermediate 0.1 m micro-steps between `cur` and `nxt` so we don't step
                // sideways across a depressed curb-ramp cheek wall (`|dz| > 3.5 cm`)!
                let mut max_micro_dz = 0.0_f64;
                let mut micro_off_walk = 0usize;
                let mut prev_mz = *z_ref;
                for mk in 1..=10 {
                    let u = mk as f64 * 0.1;
                    let mx = cur[0] + (nxt[0] - cur[0]) * u;
                    let my = cur[1] + (nxt[1] - cur[1]) * u;
                    if let Some((mz, mtag)) = grid.raycast_down(mx, my, prev_mz + 0.75) {
                        max_micro_dz = max_micro_dz.max((mz - prev_mz).abs());
                        if !mtag.is_pedestrian_walk() {
                            micro_off_walk += 1;
                        }
                        prev_mz = mz;
                    } else {
                        max_micro_dz = 1.0;
                        break;
                    }
                }
                if max_micro_dz > 0.065 {
                    continue;
                }
                let ramp_pen = if ntag == SurfaceTag::CurbRamp { 4.5 } else { 0.0 };
                let curb_top_pen = if matches!(ntag, SurfaceTag::CurbTop | SurfaceTag::CurbTopRed) {
                    5.0
                } else {
                    0.0
                };
                let median_pen = if is_narrow_median(grid, nxt, ndir, zh, origin, buildings) {
                    14.0
                } else {
                    0.0
                };
                let step_pen = if max_micro_dz > 0.036 {
                    45.0 + 140.0 * max_micro_dz
                } else {
                    0.0
                };
                let off_walk_pen = (micro_off_walk as f64) * 3.5;
                let turn_penalty = ang_deg.abs() * 0.075;
                let score = margin_score * 0.65 + (ahead_clear as f64) * 1.15
                    - turn_penalty
                    - ramp_pen
                    - curb_top_pen
                    - median_pen
                    - step_pen
                    - off_walk_pen;
                if best.is_none_or(|(bs, _, _, _)| score > bs) {
                    best = Some((score, nxt, ndir, zh));
                }
                if ang_deg.abs() <= 6.0
                    && ahead_clear >= 3
                    && margin_score >= 3.0
                    && ramp_pen == 0.0
                    && curb_top_pen == 0.0
                    && median_pen == 0.0
                    && step_pen == 0.0
                    && micro_off_walk == 0
                {
                    break;
                }
            }
        }
        let Some((_, nxt, ndir, zh)) = best else {
            break;
        };
        cur = nxt;
        dir = ndir;
        *z_ref = zh;
        traveled += step_m;
        pts.push(cur);
    }
    pts
}

#[path = "street_pov/walk_band.rs"]
mod walk_band;
#[path = "street_pov/returns.rs"]
mod returns;

fn plan_60s_walk(
    world: &StreetscapeWorld,
    grid: &SpatialTriGrid,
    origin: [f64; 3],
    buildings: &[ExportBuilding],
    prop_obstacles: &[([f64; 2], f64)],
) -> Result<PlannedWalk> {
    let center_game = [origin[0], origin[2]];

    // 1. Gather candidate crossing lines near patch center (within 55 m):
    //    First prefer real S7 PedCrosswalkBands; fall back to ground junction leg mouths
    //    (e.g. narrow alleys with unmarked crossings).
    struct CrossingCand {
        end_a_xy: [f64; 2],
        end_b_xy: [f64; 2],
        mid_pts: Vec<[f64; 2]>,
        cw_dir_xy: [f64; 2],
        street_dir_xy: [f64; 2],
        width_m: f64,
        length_m: f64,
        dist_center: f64,
        is_marked: bool,
    }
    let mut cands: Vec<CrossingCand> = Vec::new();
    for cw in &world.contract.pedestrian_graph.crosswalks {
        if cw.level_id != 0 {
            continue;
        }
        let mid_g = [
            0.5 * (cw.center_line[0][0] + cw.center_line[1][0]),
            0.5 * (cw.center_line[0][1] + cw.center_line[1][1]),
        ];
        let dc = dist(mid_g, center_game);
        if dc > 86.0 {
            continue;
        }
        let ea = game_xz_to_blender_xy(cw.center_line[0], origin);
        let eb = game_xz_to_blender_xy(cw.center_line[1], origin);
        let span = (eb[0] - ea[0]).hypot(eb[1] - ea[1]);
        if span < 3.0 || span > 34.0 {
            continue;
        }
        let cw_dir = [(eb[0] - ea[0]) / span, (eb[1] - ea[1]) / span];
        let st_dir = [-cw_dir[1], cw_dir[0]];
        cands.push(CrossingCand {
            end_a_xy: ea,
            end_b_xy: eb,
            mid_pts: Vec::new(),
            cw_dir_xy: cw_dir,
            street_dir_xy: st_dir,
            width_m: cw.width_m,
            length_m: span,
            dist_center: dc,
            is_marked: true,
        });
    }
    // Synthesize straight-through and cut-through divided-boulevard crossings whenever two marked
    // crosswalks align across a center median/refuge island (0.3..11.0 m gap, <=4.0 m lateral
    // offset), so the pedestrian crosses BOTH halves onto real building-side outer sidewalks
    // instead of walking down a narrow center traffic median or stepping over a median island.
    let n_marked = cands.len();
    let mut combined_cands: Vec<CrossingCand> = Vec::new();
    for i in 0..n_marked {
        for j in (i + 1)..n_marked {
            let ci = &cands[i];
            let cj = &cands[j];
            for &(a0, a1, dir_a) in &[
                (ci.end_a_xy, ci.end_b_xy, ci.cw_dir_xy),
                (ci.end_b_xy, ci.end_a_xy, [-ci.cw_dir_xy[0], -ci.cw_dir_xy[1]]),
            ] {
                let st_a = [-dir_a[1], dir_a[0]];
                for &(b0, b1, dir_b) in &[
                    (cj.end_a_xy, cj.end_b_xy, cj.cw_dir_xy),
                    (cj.end_b_xy, cj.end_a_xy, [-cj.cw_dir_xy[0], -cj.cw_dir_xy[1]]),
                ] {
                    if dir_a[0] * dir_b[0] + dir_a[1] * dir_b[1] < 0.85 {
                        continue;
                    }
                    let vx = b0[0] - a1[0];
                    let vy = b0[1] - a1[1];
                    let fwd = vx * dir_a[0] + vy * dir_a[1];
                    let lat = (vx * st_a[0] + vy * st_a[1]).abs();
                    if !(0.3..=11.0).contains(&fwd) || lat > 4.0 {
                        continue;
                    }
                    let span = (b1[0] - a0[0]).hypot(b1[1] - a0[1]);
                    if !(8.0..=46.0).contains(&span) {
                        continue;
                    }
                    let cw_dir = [(b1[0] - a0[0]) / span, (b1[1] - a0[1]) / span];
                    let st_dir = [-cw_dir[1], cw_dir[0]];
                    let w_min = ci.width_m.min(cj.width_m);
                    let dc_avg = 0.5 * (ci.dist_center + cj.dist_center);
                    // 1) Direct straight-through (aligned median cut-through)
                    combined_cands.push(CrossingCand {
                        end_a_xy: a0,
                        end_b_xy: b1,
                        mid_pts: Vec::new(),
                        cw_dir_xy: cw_dir,
                        street_dir_xy: st_dir,
                        width_m: w_min,
                        length_m: span,
                        dist_center: dc_avg,
                        is_marked: true,
                    });
                    // 2) Narrow flush cut-through via either crosswalk's median ramp throat
                    if fwd <= 3.0 {
                        let via_a = [a1[0] + dir_a[0] * (0.5 * fwd), a1[1] + dir_a[1] * (0.5 * fwd)];
                        let via_b = [b0[0] - dir_b[0] * (0.5 * fwd), b0[1] - dir_b[1] * (0.5 * fwd)];
                        for via in [via_a, via_b] {
                            combined_cands.push(CrossingCand {
                                end_a_xy: a0,
                                end_b_xy: b1,
                                mid_pts: vec![via],
                                cw_dir_xy: cw_dir,
                                street_dir_xy: st_dir,
                                width_m: w_min,
                                length_m: span,
                                dist_center: dc_avg,
                                is_marked: true,
                            });
                        }
                    }
                    // 3) Wide raised refuge median Z-crossing (up ramp a1 -> across flat median top -> down ramp b0)
                    if fwd >= 2.2 {
                        let d_in = (0.5 * fwd).clamp(1.2, 2.2);
                        let m1 = [a1[0] + dir_a[0] * d_in, a1[1] + dir_a[1] * d_in];
                        let m2 = [b0[0] - dir_b[0] * d_in, b0[1] - dir_b[1] * d_in];
                        combined_cands.push(CrossingCand {
                            end_a_xy: a0,
                            end_b_xy: b1,
                            mid_pts: vec![m1, m2],
                            cw_dir_xy: cw_dir,
                            street_dir_xy: st_dir,
                            width_m: w_min,
                            length_m: span,
                            dist_center: dc_avg,
                            is_marked: true,
                        });
                    }
                }
            }
        }
    }
    cands.extend(combined_cands);
    for j in &world.junctions.junctions {
        if j.level_id != 0 || j.leg_mouths.len() < 3 || dist(j.center, center_game) > 85.0 {
            continue;
        }
        for m in &j.leg_mouths {
            let ea = game_xz_to_blender_xy(m.left_pt, origin);
            let eb = game_xz_to_blender_xy(m.right_pt, origin);
            let span = (eb[0] - ea[0]).hypot(eb[1] - ea[1]);
            if span < 3.0 || span > 34.0 {
                continue;
            }
            let cw_dir = [(eb[0] - ea[0]) / span, (eb[1] - ea[1]) / span];
            let st_dir = [-cw_dir[1], cw_dir[0]];
            cands.push(CrossingCand {
                end_a_xy: ea,
                end_b_xy: eb,
                mid_pts: Vec::new(),
                cw_dir_xy: cw_dir,
                street_dir_xy: st_dir,
                width_m: 3.0,
                length_m: span,
                dist_center: dist(j.center, center_game),
                is_marked: false,
            });
        }
    }
    cands.sort_by(|a, b| {
        b.is_marked
            .cmp(&a.is_marked)
            .then_with(|| a.dist_center.total_cmp(&b.dist_center))
    });

    // Try every candidate crossing (both directions A->B and B->A, and both corner approach sides)
    // to find the richest unbroken ~84 m walk (doorway -> sidewalk -> corner -> crosswalk -> far sidewalk)!
    let mut walks: Vec<(bool, f64, PlannedWalk, Option<[P2; 2]>)> = Vec::new();
    // A close-up inspection of a measured single-lane road should take
    // the walker across that road, even beside a more prominent avenue.
    let inspected:Vec<_> = world.contract.pedestrian_graph.crosswalks.iter()
        .filter(|band| world.network.corridors[band.corridor_idx].measured_single_lane.is_some())
        .map(|band| band.center_line.map(|p|game_xz_to_blender_xy(p, origin)))
        .collect();

    for cand in cands.iter().take(96) {
        let rev_mids: Vec<[f64; 2]> = cand.mid_pts.iter().copied().rev().collect();
        for &(from_xy, to_xy, cw_dir, mids_ref) in &[
            (cand.end_a_xy, cand.end_b_xy, cand.cw_dir_xy, cand.mid_pts.as_slice()),
            (
                cand.end_b_xy,
                cand.end_a_xy,
                [-cand.cw_dir_xy[0], -cand.cw_dir_xy[1]],
                rev_mids.as_slice(),
            ),
        ] {
            // Locate the exact ADA curb-ramp / flush crossing throat at BOTH ends of this crosswalk
            // by sweeping lateral offsets across the crosswalk apron (`cand.street_dir_xy`) so the
            // pedestrian enters & exits cleanly down the carved yellow ADA curb ramps (`|dz| <= 3.5 cm`)!
            let z0 = grid
                .raycast_down(from_xy[0], from_xy[1], 40.0)
                .map(|(z, _)| z)
                .unwrap_or(0.0);
            let z1 = grid
                .raycast_down(to_xy[0], to_xy[1], 40.0)
                .map(|(z, _)| z)
                .unwrap_or(z0);
            // Search the available ramp aprons first. After both feet are
            // aligned in the cuts, walk_band limits the crossing itself.
            let max_lat = (cand.width_m * 0.48 + 0.40).min(1.85);
            let mut best_pair: Option<(f64, [f64; 2], [f64; 2], f64)> = None;
            let lat_offs = [
                0.0_f64, -0.30, 0.30, -0.60, 0.60, -0.90, 0.90, -1.20, 1.20, -1.50, 1.50,
            ];
            // Pick best ramp-aligned lateral offset independently at end A and end B, anchored
            // strictly on the flat `Sidewalk` landing BEHIND the ramp's back edge `p2..p3`
            // (probing 1.4..3.2 m back so `pre_a`/`post_b` NEVER land inside a 2.0-2.4 m deep
            // curb ramp and force a sideways 5 cm step over a cheek wall!).
            let find_flat_landing = |edge_pt: [f64; 2], out_dir: [f64; 2], z_hint: f64| -> Option<[f64; 2]> {
                for &d_back in &[1.55_f64, 1.85, 2.15, 2.45, 2.75, 3.10, 1.30, 1.05] {
                    let p = [edge_pt[0] + out_dir[0] * d_back, edge_pt[1] + out_dir[1] * d_back];
                    let gxz = blender_xy_to_game_xz(p, origin);
                    if is_point_inside_any_building(gxz, buildings, 0.45)
                        || is_point_blocked_by_prop(p, prop_obstacles, 0.42)
                    {
                        continue;
                    }
                    if let Some((hz, tg)) = grid.raycast_down(p[0], p[1], z_hint + 2.5) {
                        if matches!(tg, SurfaceTag::Sidewalk | SurfaceTag::Plaza)
                            && (hz - z_hint).abs() < 1.5
                        {
                            return Some(p);
                        }
                    }
                }
                let fallback = [edge_pt[0] + out_dir[0] * 2.10, edge_pt[1] + out_dir[1] * 2.10];
                snap_to_pedestrian_mesh(grid, fallback, z_hint, origin, buildings, prop_obstacles, 1.6)
            };
            let mut cand_a: Vec<(f64, [f64; 2])> = Vec::new();
            let mut cand_b: Vec<(f64, [f64; 2])> = Vec::new();
            for &lo in &lat_offs {
                if lo.abs() > max_lat {
                    continue;
                }
                let fa = [
                    from_xy[0] + cand.street_dir_xy[0] * lo,
                    from_xy[1] + cand.street_dir_xy[1] * lo,
                ];
                if let Some(pa) = find_flat_landing(fa, [-cw_dir[0], -cw_dir[1]], z0) {
                    // Check step profile from pa -> fa + 0.65*cw_dir
                    let mut ms = 0.0_f64;
                    let mut hit_ramp = false;
                    let mut pz: Option<f64> = None;
                    let target = [fa[0] + cw_dir[0] * 0.65, fa[1] + cw_dir[1] * 0.65];
                    let n_st = (((target[0] - pa[0]).hypot(target[1] - pa[1])) / 0.05).ceil().max(20.0) as usize;
                    for k in 0..=n_st {
                        let u = k as f64 / n_st as f64;
                        let px = pa[0] + (target[0] - pa[0]) * u;
                        let py = pa[1] + (target[1] - pa[1]) * u;
                        if let Some((hz, tg)) = grid.raycast_down(px, py, z0 + 2.5) {
                            if tg == SurfaceTag::CurbRamp {
                                hit_ramp = true;
                            }
                            if let Some(p) = pz {
                                ms = ms.max((hz - p).abs());
                            }
                            pz = Some(hz);
                        } else {
                            ms = 9.0;
                            break;
                        }
                    }
                    let sc = (if hit_ramp { -1.0 } else { 0.0 }) + ms * 15.0 + lo.abs() * 0.04;
                    cand_a.push((sc, pa));
                }
                let fb = [
                    to_xy[0] + cand.street_dir_xy[0] * lo,
                    to_xy[1] + cand.street_dir_xy[1] * lo,
                ];
                if let Some(pb) = find_flat_landing(fb, cw_dir, z1) {
                    let mut ms = 0.0_f64;
                    let mut hit_ramp = false;
                    let mut pz: Option<f64> = None;
                    let start = [fb[0] - cw_dir[0] * 0.65, fb[1] - cw_dir[1] * 0.65];
                    let n_st = (((pb[0] - start[0]).hypot(pb[1] - start[1])) / 0.05).ceil().max(20.0) as usize;
                    for k in 0..=n_st {
                        let u = k as f64 / n_st as f64;
                        let px = start[0] + (pb[0] - start[0]) * u;
                        let py = start[1] + (pb[1] - start[1]) * u;
                        if let Some((hz, tg)) = grid.raycast_down(px, py, z1 + 2.5) {
                            if tg == SurfaceTag::CurbRamp {
                                hit_ramp = true;
                            }
                            if let Some(p) = pz {
                                ms = ms.max((hz - p).abs());
                            }
                            pz = Some(hz);
                        } else {
                            ms = 9.0;
                            break;
                        }
                    }
                    let sc = (if hit_ramp { -1.0 } else { 0.0 }) + ms * 15.0 + lo.abs() * 0.04;
                    cand_b.push((sc, pb));
                }
            }
            cand_a.sort_by(|x, y| x.0.total_cmp(&y.0));
            cand_b.sort_by(|x, y| x.0.total_cmp(&y.0));

            for &(_, pa) in cand_a.iter().take(4) {
                for &(_, pb) in cand_b.iter().take(4) {
                    let mut chain: Vec<[f64; 2]> = Vec::with_capacity(2 + mids_ref.len());
                    chain.push(pa);
                    chain.extend_from_slice(mids_ref);
                    chain.push(pb);
                    let cdist = polyline_len_2d(&chain);
                    let mut ok = true;
                    let mut mstep = 0.0_f64;
                    let mut prev_z: Option<f64> = None;
                    'seg_chk: for w in chain.windows(2) {
                        let seg_l = (w[1][0] - w[0][0]).hypot(w[1][1] - w[0][1]);
                        let n_chk = (seg_l / 0.05).ceil().max(1.0) as usize;
                        for k in 0..=n_chk {
                            let u = k as f64 / n_chk as f64;
                            let px = w[0][0] + (w[1][0] - w[0][0]) * u;
                            let py = w[0][1] + (w[1][1] - w[0][1]) * u;
                            let ceil = prev_z.map(|z| z + 0.75).unwrap_or(z0.max(z1) + 3.0);
                            let Some((hz, _)) = grid.raycast_down(px, py, ceil) else {
                                ok = false;
                                break 'seg_chk;
                            };
                            if is_point_blocked_by_prop([px, py], prop_obstacles, 0.42) {
                                ok = false;
                                break 'seg_chk;
                            }
                            if let Some(pz) = prev_z {
                                mstep = mstep.max((hz - pz).abs());
                            }
                            prev_z = Some(hz);
                        }
                    }
                    if ok && best_pair.as_ref().is_none_or(|b| mstep < b.0) {
                        best_pair = Some((mstep, pa, pb, cdist));
                    }
                }
            }
            let Some((cw_max_step, pre_a, post_b, cw_dist)) = best_pair else {
                continue;
            };
            // Never step off an un-ramped raw 15 cm vertical curb on an unmarked leg mouth!
            if !cand.is_marked && cw_max_step > 0.042 {
                continue;
            }
            let z_pre_a = grid
                .raycast_down(pre_a[0], pre_a[1], z0 + 2.5)
                .map(|(z, _)| z)
                .unwrap_or(z0);
            let z_post_b = grid
                .raycast_down(post_b[0], post_b[1], z1 + 2.5)
                .map(|(z, _)| z)
                .unwrap_or(z1);

            // Try both lateral sidewalk directions away from corner A (plus continuing straight back
            // along `-cw_dir` for narrow T-alleys) to create a real corner turn into the crosswalk!
            for &away_a in &[
                cand.street_dir_xy,
                [-cand.street_dir_xy[0], -cand.street_dir_xy[1]],
                [-cw_dir[0], -cw_dir[1]],
            ] {
                let mut za = z_pre_a;
                let run_a_rev = trace_sidewalk_run(
                    pre_a,
                    away_a,
                    48.0,
                    grid,
                    origin,
                    buildings,
                    prop_obstacles,
                    &mut za,
                );
                if run_a_rev.len() < 10 {
                    continue;
                }
                // Try both continuing directions on far side B (continuing across or turning along far sidewalk)
                for &away_b in &[
                    cand.street_dir_xy,
                    [-cand.street_dir_xy[0], -cand.street_dir_xy[1]],
                    cw_dir,
                ] {
                    let mut zb = z_post_b;
                    let run_b = trace_sidewalk_run(
                        post_b,
                        away_b,
                        52.0,
                        grid,
                        origin,
                        buildings,
                        prop_obstacles,
                        &mut zb,
                    );
                    if run_b.len() < 10 {
                        continue;
                    }

                    // Build forward path: doorway -> run_a (reversed) -> pre_a -> post_b -> run_b
                    let run_a: Vec<[f64; 2]> = run_a_rev.iter().copied().rev().collect();
                    // Find a real building doorway near the start of `run_a` (within 6 m)
                    let mut doorway_xy = run_a[0];
                    let mut doorway_out_xy = normalize([
                        run_a[1][0] - run_a[0][0],
                        run_a[1][1] - run_a[0][1],
                    ]);
                    let mut doorway_bldg_id: Option<String> = None;
                    let mut has_real_doorway = false;
                    let mut best_door_d = 6.0_f64;
                    let start_game = blender_xy_to_game_xz(run_a[0], origin);
                    for b in buildings {
                        for i in 0..b.ring_game.len() {
                            let a = b.ring_game[i];
                            let c = b.ring_game[(i + 1) % b.ring_game.len()];
                            let e = sub(c, a);
                            let el2 = e[0] * e[0] + e[1] * e[1];
                            if el2 < 4.0 {
                                continue;
                            }
                            let t = (((start_game[0] - a[0]) * e[0]
                                + (start_game[1] - a[1]) * e[1])
                                / el2)
                                .clamp(0.15, 0.85);
                            let q = [a[0] + e[0] * t, a[1] + e[1] * t];
                            let d_q = dist(q, start_game);
                            if d_q < best_door_d && d_q >= 0.9 {
                                let out_g = normalize(sub(start_game, q));
                                // Step 0.75 m in front of building facade wall so camera starts cleanly at doorway threshold!
                                let thresh_g = add(q, scale(out_g, 0.75));
                                let thresh_xy = game_xz_to_blender_xy(thresh_g, origin);
                                if grid
                                    .raycast_down(thresh_xy[0], thresh_xy[1], za + 2.0)
                                    .is_some_and(|(_, tg)| tg.is_pedestrian_walk())
                                {
                                    best_door_d = d_q;
                                    doorway_xy = thresh_xy;
                                    doorway_out_xy = normalize([
                                        run_a[0][0] - thresh_xy[0],
                                        run_a[0][1] - thresh_xy[1],
                                    ]);
                                    doorway_bldg_id = Some(b.id.clone());
                                    has_real_doorway = true;
                                }
                            }
                        }
                    }

                    // Assemble path & trim/balance to exact ~84.0 m target (60 s @ 1.4 m/s)
                    let mut full: Vec<[f64; 2]> = Vec::new();
                    if has_real_doorway
                        && (doorway_xy[0] - run_a[0][0]).hypot(doorway_xy[1] - run_a[0][1]) > 0.5
                    {
                        full.push(doorway_xy);
                    }
                    let pre_len = polyline_len_2d(&run_a);
                    let post_len = polyline_len_2d(&run_b);
                    let target_total = 84.0_f64;
                    let want_pre = ((target_total - cw_dist) * 0.48).max(8.0);
                    let target_pre = want_pre.min(pre_len);
                    let want_post = (target_total - cw_dist - target_pre).max(8.0);
                    let target_post = want_post.min(post_len);

                    // Slice `run_a` from the end backwards by `target_pre`
                    let trimmed_a = slice_from_end_2d(&run_a, target_pre);
                    let trimmed_b = slice_from_start_2d(&run_b, target_post);
                    if full.is_empty() {
                        doorway_xy = trimmed_a[0];
                        if trimmed_a.len() >= 2 {
                            doorway_out_xy = normalize([
                                trimmed_a[1][0] - trimmed_a[0][0],
                                trimmed_a[1][1] - trimmed_a[0][1],
                            ]);
                        }
                    } else if (full[0][0] - trimmed_a[0][0]).hypot(full[0][1] - trimmed_a[0][1])
                        > 5.0
                    {
                        // Re-anchor doorway near trimmed_a[0]
                        full.clear();
                        doorway_xy = trimmed_a[0];
                        has_real_doorway = false;
                        doorway_bldg_id = None;
                        let st_g = blender_xy_to_game_xz(trimmed_a[0], origin);
                        let mut bd = 5.5_f64;
                        for b in buildings {
                            for i in 0..b.ring_game.len() {
                                let a = b.ring_game[i];
                                let c = b.ring_game[(i + 1) % b.ring_game.len()];
                                let e = sub(c, a);
                                let el2 = e[0] * e[0] + e[1] * e[1];
                                if el2 < 4.0 {
                                    continue;
                                }
                                let t = (((st_g[0] - a[0]) * e[0] + (st_g[1] - a[1]) * e[1]) / el2)
                                    .clamp(0.15, 0.85);
                                let q = [a[0] + e[0] * t, a[1] + e[1] * t];
                                let dq = dist(q, st_g);
                                if dq < bd && dq >= 0.9 {
                                    let out_g = normalize(sub(st_g, q));
                                    let th_xy =
                                        game_xz_to_blender_xy(add(q, scale(out_g, 0.75)), origin);
                                    if grid
                                        .raycast_down(th_xy[0], th_xy[1], za + 2.0)
                                        .is_some_and(|(_, tg)| tg.is_pedestrian_walk())
                                    {
                                        bd = dq;
                                        doorway_xy = th_xy;
                                        doorway_out_xy = normalize([
                                            trimmed_a[0][0] - th_xy[0],
                                            trimmed_a[0][1] - th_xy[1],
                                        ]);
                                        doorway_bldg_id = Some(b.id.clone());
                                        has_real_doorway = true;
                                    }
                                }
                            }
                        }
                        if has_real_doorway {
                            full.push(doorway_xy);
                        }
                    }

                    if !full.is_empty() && trimmed_a.len() >= 3 {
                        // Connect doorway cleanly forward onto `trimmed_a` without a sharp
                        // perpendicular kink or backtrack right after the threshold!
                        let dw = full[0];
                        let fwd = normalize([
                            trimmed_a[2][0] - trimmed_a[0][0],
                            trimmed_a[2][1] - trimmed_a[0][1],
                        ]);
                        let mut start_idx = 0usize;
                        while start_idx + 2 < trimmed_a.len() {
                            let v = [trimmed_a[start_idx][0] - dw[0], trimmed_a[start_idx][1] - dw[1]];
                            let proj = v[0] * fwd[0] + v[1] * fwd[1];
                            let d_dw = v[0].hypot(v[1]);
                            if proj < 0.8 || d_dw < 1.2 {
                                start_idx += 1;
                            } else {
                                break;
                            }
                        }
                        let join_pt = trimmed_a[start_idx];
                        let d_join = (join_pt[0] - dw[0]).hypot(join_pt[1] - dw[1]);
                        let mut join_ok = true;
                        let n_chk = (d_join / 0.35).ceil().max(2.0) as usize;
                        for k in 0..=n_chk {
                            let u = k as f64 / n_chk as f64;
                            let px = dw[0] + (join_pt[0] - dw[0]) * u;
                            let py = dw[1] + (join_pt[1] - dw[1]) * u;
                            let gxz = blender_xy_to_game_xz([px, py], origin);
                            if is_point_inside_any_building(gxz, buildings, 0.35)
                                || is_point_blocked_by_prop([px, py], prop_obstacles, 0.36)
                                || !grid
                                    .raycast_down(px, py, za + 2.0)
                                    .is_some_and(|(_, tg)| tg.is_pedestrian_walk())
                            {
                                join_ok = false;
                                break;
                            }
                        }
                        if join_ok {
                            if d_join > 1.6 {
                                let n_sub = (d_join / 1.0).ceil() as usize;
                                for k in 1..n_sub {
                                    let u = k as f64 / n_sub as f64;
                                    full.push([
                                        dw[0] + (join_pt[0] - dw[0]) * u,
                                        dw[1] + (join_pt[1] - dw[1]) * u,
                                    ]);
                                }
                            }
                            full.extend_from_slice(&trimmed_a[start_idx..]);
                        } else {
                            full.clear();
                            doorway_xy = trimmed_a[0];
                            has_real_doorway = false;
                            doorway_bldg_id = None;
                            if trimmed_a.len() >= 2 {
                                doorway_out_xy = normalize([
                                    trimmed_a[1][0] - trimmed_a[0][0],
                                    trimmed_a[1][1] - trimmed_a[0][1],
                                ]);
                            }
                            full.extend_from_slice(&trimmed_a);
                        }
                    } else {
                        full.extend_from_slice(&trimmed_a);
                    }
                    let cw_idx_start = full.len().saturating_sub(1);
                    let cw_start_s = polyline_len_2d(&full);
                    // Subdivide crossing chain (`pre_a -> mids -> post_b`) into ~1 m steps
                    let mut cw_chain: Vec<[f64; 2]> = Vec::with_capacity(2 + mids_ref.len());
                    cw_chain.push(pre_a);
                    cw_chain.extend_from_slice(mids_ref);
                    cw_chain.push(post_b);
                    for w in cw_chain.windows(2) {
                        let seg_l = (w[1][0] - w[0][0]).hypot(w[1][1] - w[0][1]);
                        let n_cw = (seg_l / 1.0).ceil().max(1.0) as usize;
                        for k in 1..=n_cw {
                            let u = k as f64 / n_cw as f64;
                            full.push([
                                w[0][0] + (w[1][0] - w[0][0]) * u,
                                w[0][1] + (w[1][1] - w[0][1]) * u,
                            ]);
                        }
                    }
                    let cw_idx_end = full.len().saturating_sub(1);
                    let cw_end_s = polyline_len_2d(&full);
                    if trimmed_b.len() > 1 {
                        full.extend_from_slice(&trimmed_b[1..]);
                    }
                    // Smooth horizontal path gently ONLY in XY (NEVER in Z! Z comes 100% from exact frame raycast!),
                    // PINNING the entire crossing + ramp landing vertices so smoothing NEVER drags
                    // the corner turn diagonally across a curb-ramp cheek wall!
                    let pin_lo = cw_idx_start.saturating_sub(1);
                    let pin_hi = (cw_idx_end + 1).min(full.len().saturating_sub(1));
                    let smooth_xy = smooth_polyline_xy_pinned(&full, 4, pin_lo, pin_hi);
                    let eval_route_step = |pts: &[[f64; 2]]| -> (bool, f64, usize, usize, usize) {
                        for &p in pts.iter().skip(2) {
                            if is_point_blocked_by_prop(p, prop_obstacles, 0.42) {
                                return (false, 9.9, 999, 999, 999);
                            }
                        }
                        let mut c = vec![0.0_f64];
                        for w in pts.windows(2) {
                            c.push(c.last().unwrap() + (w[1][0] - w[0][0]).hypot(w[1][1] - w[0][1]));
                        }
                        let rl = *c.last().unwrap_or(&84.0);
                        let cw_s0_here = c.get(cw_idx_start).copied().unwrap_or(cw_start_s);
                        let cw_s1_here = c.get(cw_idx_end).copied().unwrap_or(cw_end_s);
                        let mut pz: Option<f64> = None;
                        let mut ms = 0.0_f64;
                        let mut road_intrude = 0usize;
                        let mut median_hits = 0usize;
                        let mut curb_top_hits = 0usize;
                        // Check EVERY exact frame position (`0..1800`) used in final camera export
                        // so zero gap frames and zero curb-step surprises can ever slip through!
                        let ns = 1799usize;
                        for k in 0..=ns {
                            let s_k = rl * (k as f64 / ns as f64);
                            let (p, dir_k) = sample_polyline_2d(pts, &c, s_k);
                            if k > 2 && k % 2 == 0 && is_point_blocked_by_prop(p, prop_obstacles, 0.40) {
                                return (false, 9.9, 999, 999, 999);
                            }
                            let ceil = pz.map(|z| z + 0.75).unwrap_or(60.0);
                            if let Some((hz, tag)) = grid.raycast_down(p[0], p[1], ceil) {
                                // Outside the crosswalk band, forbid roadway intrusion so XY smoothing
                                // NEVER drags the walker off the sidewalk into intersection asphalt!
                                let in_cw_band = s_k >= cw_s0_here - 1.0 && s_k <= cw_s1_here + 1.0;
                                if !in_cw_band {
                                    if !tag.is_pedestrian_walk() {
                                        road_intrude += 1;
                                    }
                                    if matches!(tag, SurfaceTag::CurbTop | SurfaceTag::CurbTopRed) {
                                        curb_top_hits += 1;
                                    }
                                    if k % 22 == 0 && is_narrow_median(grid, p, dir_k, hz, origin, buildings) {
                                        median_hits += 1;
                                    }
                                }
                                if let Some(prev) = pz {
                                    ms = ms.max((hz - prev).abs());
                                }
                                pz = Some(hz);
                            } else {
                                return (false, 9.9, 999, 999, 999);
                            }
                        }
                        (true, ms, road_intrude, median_hits, curb_top_hits)
                    };
                    let (sm_ok, sm_step, sm_road, sm_med, sm_ctop) = eval_route_step(&smooth_xy);
                    let (raw_ok, raw_step, raw_road, raw_med, raw_ctop) = eval_route_step(&full);
                    let (chosen_xy, route_max_step, route_road_hits, route_median_hits, route_curb_top_hits) = if sm_ok
                        && sm_road == 0
                        && sm_step <= raw_step + 0.004
                        && sm_step <= 0.040
                    {
                        (smooth_xy, sm_step.max(cw_max_step), sm_road, sm_med, sm_ctop)
                    } else if raw_ok && raw_road == 0 {
                        (full, raw_step.max(cw_max_step), raw_road, raw_med, raw_ctop)
                    } else if sm_ok && sm_road <= raw_road && sm_road <= 4 {
                        (smooth_xy, sm_step.max(cw_max_step), sm_road, sm_med, sm_ctop)
                    } else if raw_ok && raw_road <= 4 {
                        (full, raw_step.max(cw_max_step), raw_road, raw_med, raw_ctop)
                    } else {
                        continue;
                    };
                    let final_l = polyline_len_2d(&chosen_xy);
                    let speed_err = (final_l - 84.0).abs();
                    let ramp_bonus = if route_max_step <= 0.038 {
                        140.0
                    } else if route_max_step <= 0.055 {
                        -80.0
                    } else {
                        -600.0 - 800.0 * route_max_step
                    };
                    let outer_sidewalk_bonus =
                        if route_median_hits == 0 && route_curb_top_hits <= 15 {
                            20.0
                        } else {
                            0.0
                        };
                    let end_disp_from_cw = chosen_xy
                        .last()
                        .map(|p| (p[0] - post_b[0]).hypot(p[1] - post_b[1]))
                        .unwrap_or(0.0);
                    let start_disp_from_cw = chosen_xy
                        .first()
                        .map(|p| (p[0] - pre_a[0]).hypot(p[1] - pre_a[1]))
                        .unwrap_or(0.0);
                    let block_walk_bonus = if end_disp_from_cw >= 16.0 && start_disp_from_cw >= 14.0 {
                        18.0
                    } else if end_disp_from_cw < 8.0 {
                        -25.0
                    } else {
                        0.0
                    };
                    // Extended forward-sightline check (0..62 m directly ahead of walk end inside
                    // r <= 108 m): heavily penalize routes whose sidewalk & adjacent carriageway
                    // terminate into an open un-built dead-end void within 54 m ahead!
                    let end_sightline_pen = if chosen_xy.len() >= 4 {
                        let ep = *chosen_xy.last().unwrap();
                        let ep_back = chosen_xy[chosen_xy.len().saturating_sub(6.min(chosen_xy.len() - 1))];
                        let ed = normalize([ep[0] - ep_back[0], ep[1] - ep_back[1]]);
                        let elat = [-ed[1], ed[0]];
                        // Detect nearest adjacent motor-road lateral offset at walk end
                        let mut adj_lat: Option<f64> = None;
                        for lat_i in -10..=10 {
                            let lv = lat_i as f64;
                            let q = [ep[0] + elat[0] * lv, ep[1] + elat[1] * lv];
                            if grid.raycast_down(q[0], q[1], 60.0).is_some_and(|(_, tg)| tg.is_motor_road()) {
                                if adj_lat.is_none_or(|best| lv.abs() < best.abs()) {
                                    adj_lat = Some(lv);
                                }
                            }
                        }
                        let road_lat = adj_lat.map(|lv| lv + if lv >= 0.0 { 2.0 } else { -2.0 });
                        let mut void_run = 0.0_f64;
                        let mut first_void_d = 999.0_f64;
                        let mut blocked_by_bldg = false;
                        for step_i in 1..=31 {
                            let d = (step_i as f64) * 2.0;
                            let q = [ep[0] + ed[0] * d, ep[1] + ed[1] * d];
                            if q[0].hypot(q[1]) > 108.0 {
                                break;
                            }
                            if is_point_inside_any_building(blender_xy_to_game_xz(q, origin), buildings, 1.5) {
                                blocked_by_bldg = true;
                                break;
                            }
                            let hit_walk = grid.raycast_down(q[0], q[1], 60.0).is_some()
                                || grid.raycast_down(q[0] + elat[0] * 1.5, q[1] + elat[1] * 1.5, 60.0).is_some()
                                || grid.raycast_down(q[0] - elat[0] * 1.5, q[1] - elat[1] * 1.5, 60.0).is_some();
                            let hit_road = road_lat.is_some_and(|rl| {
                                let rq = [q[0] + elat[0] * rl, q[1] + elat[1] * rl];
                                grid.raycast_down(rq[0], rq[1], 60.0).is_some_and(|(_, tg)| tg.is_motor_road())
                                    || grid.raycast_down(rq[0] + elat[0] * 1.5, rq[1] + elat[1] * 1.5, 60.0).is_some_and(|(_, tg)| tg.is_motor_road())
                                    || grid.raycast_down(rq[0] - elat[0] * 1.5, rq[1] - elat[1] * 1.5, 60.0).is_some_and(|(_, tg)| tg.is_motor_road())
                            });
                            if !hit_walk && !hit_road {
                                if void_run == 0.0 {
                                    first_void_d = d;
                                }
                                void_run += 2.0;
                            } else {
                                void_run = 0.0;
                            }
                        }
                        if !blocked_by_bldg && void_run >= 6.0 && first_void_d < 54.0 {
                            -450.0
                        } else {
                            0.0
                        }
                    } else {
                        0.0
                    };
                    let max_walk_r = chosen_xy
                        .iter()
                        .map(|p| p[0].hypot(p[1]))
                        .fold(0.0_f64, f64::max);
                    let rim_pen = (max_walk_r - 76.0).max(0.0) * 1.2;
                    let score = ramp_bonus
                        + outer_sidewalk_bonus
                        + block_walk_bonus
                        + end_sightline_pen
                        - rim_pen
                        - (route_road_hits as f64) * 35.0
                        - (route_median_hits as f64) * 12.0
                        - (route_curb_top_hits as f64) * 0.45
                        + (if cand.is_marked { 20.0 } else { 0.0 })
                        + (if has_real_doorway { 12.0 } else { 0.0 })
                        - speed_err * 0.8
                        - cand.dist_center * 0.30;
                    {
                        let surveyed=inspected.iter().any(|endpoints|
                            endpoints.iter().any(|&p| dist(cand.end_a_xy,p)<0.01)
                            && endpoints.iter().any(|&p| dist(cand.end_b_xy,p)<0.01));
                        walks.push((
                            surveyed, score,
                            PlannedWalk {
                                waypoints_xy: chosen_xy,
                                doorway_xy,
                                doorway_out_xy,
                                doorway_building_id: doorway_bldg_id,
                                corner_s: (cw_start_s - 4.0).max(4.0),
                                crosswalk_start_s: cw_start_s,
                                crosswalk_end_s: cw_end_s,
                                crosswalk_width_m: cand.width_m,
                                crosswalk_length_m: cand.length_m,
                            },
                            (cand.is_marked && mids_ref.is_empty()).then_some([from_xy, to_xy]),
                        ));
                    }
                }
            }
        }
    }

    // A valid centreline can still run an adult's shoulders off a curb
    // or through the side wall of a depressed crossing. Check the final
    // rounded walk in score order, including the turn onto each landing.
    walks.sort_by(|a,b| b.0.cmp(&a.0).then(b.1.total_cmp(&a.1)));
    let sides=returns::raised_sides(grid);
    let half_width=0.5 * Rulebook::bundled(&world.rulebook_id)?.sidewalk_throughway_min()?;
    for (_,_,mut walk, band) in walks {
        center_curb_cuts(&mut walk, grid, &sides, half_width);
        if walk_band::align(&mut walk, band) && supported_walk(&walk, grid, prop_obstacles) {
            return Ok(walk);
        }
    }
    bail!("could not find a supported 60 s walk on the exported street mesh");
}

fn supported_walk(walk: &PlannedWalk, grid: &SpatialTriGrid, obstacles: &[(P2, f64)]) -> bool {
    let pts = &walk.waypoints_xy;
    let mut cum = vec![0.0_f64];
    for pair in pts.windows(2) {
        cum.push(*cum.last().unwrap() + dist(pair[0],pair[1]));
    }
    let length = *cum.last().unwrap();
    if !length.is_finite() || length<=0. { return false; }
    const COUNT: usize = 1800;
    let points: Vec<_> = (0..COUNT).map(|frame|
        sample_polyline_2d(pts,&cum,length*(frame as f64 / (COUNT-1) as f64)).0
    ).collect();
    let mut prior = None::<f64>;
    for (i,&p) in points.iter().enumerate() {
        if obstacles.iter().any(|&(o, radius)| dist(p,o) - radius < 0.45) { return false; }
        let Some((z,_)) = grid.raycast_down(p[0],p[1],prior.map(|v| v+0.75).unwrap_or(60.)) else {return false;};
        if prior.is_some_and(|y| (z-y).abs()>=0.075) {return false;}
        prior=Some(z);
        let [x,y] = normalize(sub(points[(i+1).min(COUNT-1)],points[i.saturating_sub(1)]));
        for width in [-0.36,-0.31,0.31,0.36] {
            if !matches!(grid.raycast_down(p[0]-y*width,p[1]+x*width,z+0.40),
                Some((v,_)) if (z-v).abs()<0.075) {return false;}
        }
    }
    true
}

/// Centre the selected route in its curb cuts. The candidate search chooses the
/// junction and its banks. The midline below uses both ramp edges, so a low
/// centreline step alone cannot steer a shoulder against a cheek wall.
fn center_curb_cuts(walk: &mut PlannedWalk, grid: &SpatialTriGrid, sides:&[returns::Edge], half_width:f64) {
    let pts = &walk.waypoints_xy;
    let mut cum = vec![0.0];
    for pair in pts.windows(2) {
        cum.push(*cum.last().unwrap() + dist(pair[0],pair[1]));
    }
    let len = *cum.last().unwrap();
    let sample = |s| sample_polyline_2d(pts,&cum,s);
    let mut runs: Vec<Vec<(f64,P2)>> = vec![];
    let n = (len/0.05).ceil() as usize;
    for k in 0..=n {
        let s = len*k as f64/n as f64;
        if s < walk.crosswalk_start_s-2.0 || s > walk.crosswalk_end_s+2.0 { continue; }
        let (p,dir) = sample(s);
        let Some((height,SurfaceTag::CurbRamp)) = grid.raycast_down(p[0],p[1],60.) else {continue};
        let normal = [-dir[1],dir[0]];
        let side = |sign:f64| {
            for k in 1..=85 {
                let step = 0.02*k as f64;
                let q = add(p,scale(normal,sign*step));
                if !matches!(grid.raycast_down(q[0],q[1],height+0.55), Some((z,SurfaceTag::CurbRamp)) if (height-z).abs()<0.085) {
                    return step-0.01;
                }
            }
            1.70
        };
        let (left,right) = (side(1.),side(-1.));
        if left+right < 0.90 { continue; }
        if runs.last().is_none_or(|r| s-r.last().unwrap().0 > 0.30) { runs.push(vec![]); }
        runs.last_mut().unwrap().push((s,scale(normal,0.5*(left-right))));
    }
    let mut spans = Vec::new();
    for run in runs {
        if run.len() < 6 {continue;}
        let (lo,hi) = (run[0].0,run.last().unwrap().0);
        let offset = [0,1].map(|axis| {
            let mut shifts: Vec<f64> = run.iter().map(|(_,d)| d[axis]).collect();
            shifts.sort_by(f64::total_cmp);
            shifts[shifts.len()/2]
        });
        if offset[0].hypot(offset[1]) < 0.035 { continue; }
        spans.push((lo,hi,offset));
    }
    // Also catch ordinary sidewalk turns where an empty shoulder would
    // run above a low gutter. A long ramp is handled by its own span above.
    let mut margins: Vec<Vec<(f64,P2)>> = vec![];
    for k in 0..=n {
        let s=len*k as f64/n as f64;
        if spans.iter().any(|(lo,hi,_)| s>=lo-0.75 && s<=hi+0.75) { continue; }
        let (p,dir)=sample(s);
        let Some((z,SurfaceTag::Sidewalk))=grid.raycast_down(p[0],p[1],60.) else {continue};
        let side=[-dir[1],dir[0]];
        let supported=|d:f64| {
            let q=add(p,scale(side,d));
            grid.raycast_down(q[0],q[1],z+0.6).is_some_and(|(height,_)|(height-z).abs()<0.073)
        };
        for sign in [-1.,1.] {
            if supported(sign*0.36) { continue; }
            let mut inset=0.02;
            while inset<0.50 && !supported(sign*(0.48-inset)) {inset+=0.02;}
            if !supported(-sign*(0.40+inset)) {continue;}
            if margins.last().is_none_or(|r| s-r.last().unwrap().0>0.35) {margins.push(vec![]);}
            margins.last_mut().unwrap().push((s,scale(side,-sign*inset)));
        }
    }
    for r in margins {
        if r.len()<2 {continue;}
        let mean=scale(r.iter().fold([0.,0.],|a,t|add(a,t.1)),1./r.len() as f64);
        let peak=r.iter().map(|v| v.1[0].hypot(v.1[1])).fold(0.,f64::max);
        if mean[0].hypot(mean[1])>0.05 {
            spans.push((r[0].0,r.last().unwrap().0,scale(normalize(mean),peak)));
        }
    }
    spans.extend(returns::behind(sides,walk,&cum,half_width));
    if spans.is_empty(){return;}
    let corrected = |s:f64| {
        spans.iter().fold(sample(s).0, |p,&(lo,hi,delta)|
            add(p,scale(delta,smooth_bump(s,lo-2.85,lo-0.15,hi+0.15,hi+2.85))))
    };
    let mut stations = cum.clone();
    for (lo,hi,_) in &spans {
        let mut v = lo-2.85;
        while v < hi+2.85 { if v>0. && v<len {stations.push(v);} v+=0.11; }
    }
    stations.extend([walk.corner_s,walk.crosswalk_start_s,walk.crosswalk_end_s]);
    stations.sort_by(f64::total_cmp);
    stations.dedup_by(|a,b| (*a-*b).abs() < 1.0e-6);
    let points:Vec<P2> = stations.iter().map(|&s|corrected(s)).collect();
    let remap = |s| polyline_len_2d(&points[..=stations.partition_point(|v| *v<s-1.0e-6).min(points.len()-1)]);
    walk.corner_s=remap(walk.corner_s);
    walk.crosswalk_start_s=remap(walk.crosswalk_start_s);
    walk.crosswalk_end_s=remap(walk.crosswalk_end_s);
    walk.waypoints_xy=points;
}

fn polyline_len_2d(pts: &[[f64; 2]]) -> f64 {
    pts.windows(2)
        .map(|w| (w[1][0] - w[0][0]).hypot(w[1][1] - w[0][1]))
        .sum()
}

fn slice_from_start_2d(pts: &[[f64; 2]], want_len: f64) -> Vec<[f64; 2]> {
    if pts.len() < 2 {
        return pts.to_vec();
    }
    let mut out = vec![pts[0]];
    let mut acc = 0.0;
    for w in pts.windows(2) {
        let l = (w[1][0] - w[0][0]).hypot(w[1][1] - w[0][1]);
        if acc + l >= want_len {
            let f = ((want_len - acc) / l.max(1e-9)).clamp(0.0, 1.0);
            out.push([w[0][0] + (w[1][0] - w[0][0]) * f, w[0][1] + (w[1][1] - w[0][1]) * f]);
            break;
        }
        acc += l;
        out.push(w[1]);
    }
    out
}

fn slice_from_end_2d(pts: &[[f64; 2]], want_len: f64) -> Vec<[f64; 2]> {
    let rev: Vec<[f64; 2]> = pts.iter().copied().rev().collect();
    let mut s = slice_from_start_2d(&rev, want_len);
    s.reverse();
    s
}

fn smooth_polyline_xy_pinned(
    pts: &[[f64; 2]],
    iters: usize,
    pin_lo: usize,
    pin_hi: usize,
) -> Vec<[f64; 2]> {
    let mut cur = pts.to_vec();
    if cur.len() < 3 {
        return cur;
    }
    for _ in 0..iters {
        let mut nxt = cur.clone();
        for i in 1..cur.len() - 1 {
            if i >= pin_lo && i <= pin_hi {
                continue;
            }
            nxt[i] = [
                0.22 * cur[i - 1][0] + 0.56 * cur[i][0] + 0.22 * cur[i + 1][0],
                0.22 * cur[i - 1][1] + 0.56 * cur[i][1] + 0.22 * cur[i + 1][1],
            ];
        }
        cur = nxt;
    }
    cur
}

fn sample_polyline_2d(pts: &[[f64; 2]], cum: &[f64], s: f64) -> ([f64; 2], [f64; 2]) {
    if pts.len() < 2 {
        return (pts.first().copied().unwrap_or([0.0, 0.0]), [1.0, 0.0]);
    }
    let total = *cum.last().unwrap_or(&0.0);
    let sc = s.clamp(0.0, total);
    let hi = cum.partition_point(|&v| v < sc).clamp(1, pts.len() - 1);
    let lo = hi - 1;
    let span = (cum[hi] - cum[lo]).max(1e-9);
    let t = ((sc - cum[lo]) / span).clamp(0.0, 1.0);
    let p = [
        pts[lo][0] + (pts[hi][0] - pts[lo][0]) * t,
        pts[lo][1] + (pts[hi][1] - pts[lo][1]) * t,
    ];
    let d = normalize([pts[hi][0] - pts[lo][0], pts[hi][1] - pts[lo][1]]);
    (p, d)
}

fn smooth_bump(t: f64, t0: f64, t1: f64, t2: f64, t3: f64) -> f64 {
    if t <= t0 || t >= t3 {
        0.0
    } else if t < t1 {
        let u = (t - t0) / (t1 - t0).max(1e-6);
        0.5 - 0.5 * (PI * u).cos()
    } else if t <= t2 {
        1.0
    } else {
        let u = (t - t2) / (t3 - t2).max(1e-6);
        0.5 + 0.5 * (PI * u).cos()
    }
}

// ---------------------------------------------------------------------------
// Isolated Post-Export Canary Saboteur (ONLY used for canary_01, NEVER real builder!)
// ---------------------------------------------------------------------------

#[derive(Clone, Debug, Serialize)]
struct CanaryRecord {
    defect_kind: String,
    center_xy: [f64; 2],
    radius_m: f64,
    walk_t_approx_s: f64,
    description: String,
}

fn apply_isolated_canary_defect(
    defect_kind: &str,
    walk: &PlannedWalk,
    buckets: &mut BTreeMap<SurfaceTag, GlbMeshBucket>,
    terrain_bucket: &mut GlbMeshBucket,
) -> Result<CanaryRecord> {
    let cum = {
        let mut c = vec![0.0_f64];
        for w in walk.waypoints_xy.windows(2) {
            c.push(c.last().unwrap() + (w[1][0] - w[0][0]).hypot(w[1][1] - w[0][1]));
        }
        c
    };
    let total = *cum.last().unwrap_or(&84.0);
    // Place defect right on the sidewalk ~15 s into the walk (well before corner, cleanly visible and walked over!)
    let target_s = (walk.crosswalk_start_s * 0.52).clamp(12.0, (total * 0.35).max(12.0));
    let (center_xy, _dir) = sample_polyline_2d(&walk.waypoints_xy, &cum, target_s);
    let radius_m = 2.6_f64;
    let t_approx = 60.0 * (target_s / total.max(1.0));

    match defect_kind {
        "missing_sidewalk_gap" => {
            // Remove every sidewalk/curb triangle whose centroid falls inside the 2.6 m radius gap
            // AND drop the underlying terrain_skirt vertices inside that radius by 1.35 m so a real
            // unmistakable missing-sidewalk hole + cliff drop occurs right under the walker's feet!
            for tag in [
                SurfaceTag::Sidewalk,
                SurfaceTag::CurbTop,
                SurfaceTag::CurbTopRed,
                SurfaceTag::CurbFace,
                SurfaceTag::CurbFaceRed,
                SurfaceTag::DrivewayApron,
            ] {
                if let Some(b) = buckets.get_mut(&tag) {
                    let mut new_idx = Vec::with_capacity(b.indices.len());
                    for tri in b.indices.chunks_exact(3) {
                        let p0 = b.positions[tri[0] as usize];
                        let p1 = b.positions[tri[1] as usize];
                        let p2 = b.positions[tri[2] as usize];
                        // glTF (x, y, z) -> Blender XY is (x, -z)
                        let mx = ((p0[0] + p1[0] + p2[0]) / 3.0) as f64;
                        let my = -((p0[2] + p1[2] + p2[2]) / 3.0) as f64;
                        if (mx - center_xy[0]).hypot(my - center_xy[1]) > radius_m {
                            new_idx.extend_from_slice(tri);
                        }
                    }
                    b.indices = new_idx;
                }
            }
            for p in &mut terrain_bucket.positions {
                let bx = p[0] as f64;
                let by = -(p[2] as f64);
                let d = (bx - center_xy[0]).hypot(by - center_xy[1]);
                if d < radius_m + 1.5 {
                    p[1] -= 1.35;
                }
            }
            Ok(CanaryRecord {
                defect_kind: defect_kind.to_string(),
                center_xy,
                radius_m,
                walk_t_approx_s: t_approx,
                description: format!(
                    "Missing sidewalk & curb section (r={radius_m:.1}m) leaving an open 1.35m drop hole across the walk path at t~{t_approx:.1}s"
                ),
            })
        }
        "floating_slab" => {
            // Lift sidewalk triangles within radius_m upward by +0.42 m creating a floating slab & sheer ledge!
            for tag in [SurfaceTag::Sidewalk, SurfaceTag::CurbTop, SurfaceTag::CurbTopRed] {
                if let Some(b) = buckets.get_mut(&tag) {
                    for p in &mut b.positions {
                        let bx = p[0] as f64;
                        let by = -(p[2] as f64);
                        if (bx - center_xy[0]).hypot(by - center_xy[1]) <= radius_m {
                            p[1] += 0.42;
                        }
                    }
                }
            }
            Ok(CanaryRecord {
                defect_kind: defect_kind.to_string(),
                center_xy,
                radius_m,
                walk_t_approx_s: t_approx,
                description: format!(
                    "Floating raised sidewalk slab (+0.42m vertical step/ledge, r={radius_m:.1}m) on walk path at t~{t_approx:.1}s"
                ),
            })
        }
        other => bail!("unknown --canary-defect: {other}"),
    }
}

// ---------------------------------------------------------------------------
// Export JSON output structs
// ---------------------------------------------------------------------------

#[derive(Serialize)]
struct CameraFrameOut {
    frame: usize,
    t_s: f64,
    eye_xyz: [f64; 3],
    foot_xyz: [f64; 3],
    look_dir: [f64; 3],
    euler_xyz_rad: [f64; 3],
    yaw_rad: f64,
    pitch_rad: f64,
    surface_tag: String,
    hit_ok: bool,
    step_dz_m: f64,
}

#[derive(Serialize)]
struct WalkTelemetryOut {
    frame_count: usize,
    duration_s: f64,
    total_distance_m: f64,
    mean_speed_mps: f64,
    eye_height_m: f64,
    hit_frames: usize,
    gap_frames: usize,
    fall_frames: usize,
    step_events_gt_8cm: usize,
    step_events_gt_18cm: usize,
    max_step_up_m: f64,
    max_step_down_m: f64,
    min_foot_z_m: f64,
    max_foot_z_m: f64,
    elevation_span_m: f64,
    surface_frame_counts: BTreeMap<String, usize>,
    anomalies: Vec<serde_json::Value>,
}

#[derive(Serialize, Deserialize, Clone)]
struct DrawnPlace {
    slot_id: String,
    mode: String,
    category: String,
    cx: f64,
    cz: f64,
    slope_pct: f64,
    leg_count: usize,
    min_leg_width_hint: String,
    is_canary: bool,
}

// ---------------------------------------------------------------------------
// Subcommand 1: draw-places (post-freeze stratified random draw, Rule 3!)
// ---------------------------------------------------------------------------

fn cmd_draw_places(seed: u64, world_dir: &Path, out_path: &Path) -> Result<()> {
    let paths = eo_data::DataPaths::discover()?;
    let elev = eo_data::ElevationGrid::load(&paths)?;
    let sim = eo_data::sim_source::SimSource::load(&paths)?;
    let city = eo_data::City::load(&paths)?;
    let world_dem = WorldDem::load(world_dir)?;
    let osm_raw: RawOsmFile =
        serde_json::from_slice(&std::fs::read(world_dir.join("osm-ways.json"))?)?;
    let frame = GlobalFrame::at_lat_lon(37.778, -122.4194, eo_data::groundscale::scale());
    let ms_raw: Vec<(Option<f64>, Vec<[f64; 2]>)> =
        serde_json::from_slice(&std::fs::read(world_dir.join("ms-buildings.json"))?)?;

    // Build spatial 100m building density grid for city and world separately
    let mut city_bldg_cells: HashMap<(i32, i32), usize> = HashMap::new();
    for b in &city.buildings {
        if let Some(&p) = b.ring.first() {
            *city_bldg_cells
                .entry(((p[0] as f64 / 100.0).floor() as i32, (p[1] as f64 / 100.0).floor() as i32))
                .or_default() += 1;
        }
    }
    let mut world_bldg_cells: HashMap<(i32, i32), usize> = HashMap::new();
    for (_, ring) in &ms_raw {
        if let Some(&[lon, lat]) = ring.first() {
            let p = frame.project(lat, lon);
            *world_bldg_cells
                .entry(((p[0] / 100.0).floor() as i32, (p[1] / 100.0).floor() as i32))
                .or_default() += 1;
        }
    }
    let bldg_density = |cells: &HashMap<(i32, i32), usize>, p: P2| -> usize {
        let gx = (p[0] / 100.0).floor() as i32;
        let gy = (p[1] / 100.0).floor() as i32;
        let mut s = 0;
        for dy in -1..=1 {
            for dx in -1..=1 {
                s += cells.get(&(gx + dx, gy + dy)).copied().unwrap_or(0);
            }
        }
        s
    };

    let (w_mn, w_mx) = world_dem.bounds_xz();
    let in_safe_box = |p: P2| -> bool {
        p[0] > w_mn[0] + 400.0
            && p[0] < w_mx[0] - 400.0
            && p[1] > w_mn[1] + 400.0
            && p[1] < w_mx[1] - 400.0
    };

    #[derive(Clone)]
    struct JNode {
        pos: P2,
        slope_pct: f64,
        legs: usize,
        has_alley: bool,
        is_large: bool,
        is_street_intersection: bool,
        has_curbed_street: bool,
    }

    let collect_nodes = |ways: &[(String, Vec<P2>, u32, bool, bool, bool, bool)],
                         sampler: &dyn ElevationSampler,
                         bcells: &HashMap<(i32, i32), usize>|
     -> Vec<JNode> {
        // Spatial index of grade-separated `eo-structures` bridge/tunnel vertices (omitted from
        // standalone `eo-streetscape` Stage 1 exports at line 3125 so ground streets don't clip
        // at un-bridged overpass portals).
        let mut struct_cells: HashMap<(i32, i32), Vec<P2>> = HashMap::new();
        for (_, pts, _, br, tu, _, _) in ways {
            if (*br || *tu) && pts.len() >= 2 {
                for &pt in pts {
                    let gx = (pt[0] / 100.0).floor() as i32;
                    let gz = (pt[1] / 100.0).floor() as i32;
                    struct_cells.entry((gx, gz)).or_default().push(pt);
                }
            }
        }
        let near_grade_sep = |p: P2| -> bool {
            let gx = (p[0] / 100.0).floor() as i32;
            let gz = (p[1] / 100.0).floor() as i32;
            for dz in -1..=1 {
                for dx in -1..=1 {
                    if let Some(pts) = struct_cells.get(&(gx + dx, gz + dz)) {
                        if pts.iter().any(|&q| dist(p, q) < 105.0) {
                            return true;
                        }
                    }
                }
            }
            false
        };
        // Snap endpoints into 2 m bins
        let mut bins: HashMap<(i32, i32), Vec<(P2, &str, u32, bool, bool, f64)>> = HashMap::new();
        for (hw, pts, lanes, br, tu, has_name, no_sidewalk) in ways {
            if *br || *tu || pts.len() < 2 {
                continue;
            }
            if matches!(
                hw.as_str(),
                "motorway" | "motorway_link" | "footway" | "path" | "steps" | "cycleway" | "track"
            ) {
                continue;
            }
            let way_len: f64 = pts.windows(2).map(|w| dist(w[0], w[1])).sum();
            for &ep in &[pts[0], *pts.last().unwrap()] {
                let k = ((ep[0] / 2.0).round() as i32, (ep[1] / 2.0).round() as i32);
                bins.entry(k)
                    .or_default()
                    .push((ep, hw.as_str(), *lanes, *has_name, *no_sidewalk, way_len));
            }
        }
        let mut out = Vec::new();
        for list in bins.values() {
            if list.len() < 3 {
                continue;
            }
            let cx = list.iter().map(|x| x.0[0]).sum::<f64>() / list.len() as f64;
            let cz = list.iter().map(|x| x.0[1]).sum::<f64>() / list.len() as f64;
            let pos = [cx, cz];
            if !in_safe_box(pos) || bldg_density(bcells, pos) < 25 || near_grade_sep(pos) {
                continue;
            }
            let public_legs = list
                .iter()
                .filter(|x| {
                    !x.4 && matches!(
                        x.1,
                        "residential" | "tertiary" | "secondary" | "primary" | "unclassified" | "trunk"
                    )
                })
                .count();
            let real_alley_legs = list
                .iter()
                .filter(|x| x.1 == "living_street" || (x.1 == "service" && (x.3 || x.5 >= 35.0)))
                .count();
            let has_curbed = public_legs >= 2;
            let is_street_intersection = public_legs >= 3;
            let has_alley = public_legs >= 2 && real_alley_legs >= 1;
            if !is_street_intersection && !has_alley {
                continue;
            }
            let total_lanes: u32 = list.iter().map(|x| x.2.max(1)).sum();
            let has_arterial = list
                .iter()
                .any(|x| matches!(x.1, "primary" | "secondary" | "trunk"));
            let is_large = is_street_intersection && list.len() >= 4 && has_arterial && total_lanes >= 8;

            // Compute 60 m max directional slope
            let y0 = sampler.sample_ground(cx, cz);
            if !y0.is_finite() || y0 < 1.5 {
                continue;
            }
            let mut max_slope = 0.0_f64;
            for k in 0..8 {
                let a = (k as f64) * PI / 4.0;
                let y1 = sampler.sample_ground(cx + 30.0 * a.cos(), cz + 30.0 * a.sin());
                let y2 = sampler.sample_ground(cx - 30.0 * a.cos(), cz - 30.0 * a.sin());
                if y1.is_finite() && y2.is_finite() {
                    max_slope = max_slope.max(((y1 - y2) / 60.0).abs() * 100.0);
                }
            }
            if max_slope > 28.0 {
                continue;
            }
            out.push(JNode {
                pos,
                slope_pct: max_slope,
                legs: list.len(),
                has_alley,
                is_large,
                is_street_intersection,
                has_curbed_street: has_curbed,
            });
        }
        // Sort deterministically by quantized position before shuffling
        out.sort_by(|a, b| {
            a.pos[0]
                .total_cmp(&b.pos[0])
                .then_with(|| a.pos[1].total_cmp(&b.pos[1]))
        });
        out
    };

    let city_ways: Vec<(String, Vec<P2>, u32, bool, bool, bool, bool)> = sim
        .roads
        .iter()
        .map(|r| {
            let no_sw = r.sidewalk.eq_ignore_ascii_case("no")
                || r.sidewalk.eq_ignore_ascii_case("none");
            (
                r.highway.clone(),
                r.points.clone(),
                r.lanes.unwrap_or(2),
                r.bridge,
                r.tunnel,
                !r.name.trim().is_empty(),
                no_sw,
            )
        })
        .collect();
    let world_ways: Vec<(String, Vec<P2>, u32, bool, bool, bool, bool)> = osm_raw
        .ways
        .iter()
        .filter_map(|w| {
            if is_offstreet_service_way(&w.tags) {
                return None;
            }
            let hw = w.tags.get("highway")?.clone();
            let lanes = w
                .tags
                .get("lanes")
                .and_then(|s| s.parse::<u32>().ok())
                .unwrap_or(2);
            let br = w.tags.get("bridge").is_some_and(|v| v != "no");
            let tu = w.tags.get("tunnel").is_some_and(|v| v != "no");
            let has_name = w.tags.get("name").is_some_and(|s| !s.trim().is_empty());
            let no_sw = w
                .tags
                .get("sidewalk")
                .is_some_and(|v| v.eq_ignore_ascii_case("no") || v.eq_ignore_ascii_case("none"));
            Some((hw, w.pts.clone(), lanes, br, tu, has_name, no_sw))
        })
        .collect();

    let city_nodes = collect_nodes(&city_ways, &GridElevationSampler(&elev), &city_bldg_cells);
    let world_nodes = collect_nodes(&world_ways, &world_dem, &world_bldg_cells);
    println!(
        "Candidate pools: city={} (hills={}, alleys={}, large={}), world={} (hills={}, alleys={}, large={})",
        city_nodes.len(),
        city_nodes.iter().filter(|n| n.slope_pct >= 8.0 && n.slope_pct <= 22.0).count(),
        city_nodes.iter().filter(|n| n.has_alley).count(),
        city_nodes.iter().filter(|n| n.is_large).count(),
        world_nodes.len(),
        world_nodes.iter().filter(|n| n.slope_pct >= 8.0 && n.slope_pct <= 22.0).count(),
        world_nodes.iter().filter(|n| n.has_alley).count(),
        world_nodes.iter().filter(|n| n.is_large).count(),
    );

    let mut rng = Rng64(seed);
    let mut picked: Vec<DrawnPlace> = Vec::new();
    let far_enough = |picked: &[DrawnPlace], p: P2| -> bool {
        picked
            .iter()
            .all(|d| (d.cx - p[0]).hypot(d.cz - p[1]) >= 600.0)
    };

    let mut draw_from = |slot_id: &str,
                         mode: &str,
                         category: &str,
                         is_canary: bool,
                         pool: Vec<JNode>|
     -> Result<()> {
        let mut p = pool;
        rng.shuffle(&mut p);
        let chosen = p
            .into_iter()
            .find(|n| n.has_curbed_street && far_enough(&picked, n.pos))
            .with_context(|| format!("no candidate left for {slot_id} ({mode}/{category})"))?;
        picked.push(DrawnPlace {
            slot_id: slot_id.to_string(),
            mode: mode.to_string(),
            category: category.to_string(),
            cx: (chosen.pos[0] * 100.0).round() / 100.0,
            cz: (chosen.pos[1] * 100.0).round() / 100.0,
            slope_pct: (chosen.slope_pct * 10.0).round() / 10.0,
            leg_count: chosen.legs,
            min_leg_width_hint: if chosen.has_alley {
                "alley_incident".into()
            } else if chosen.is_large {
                "arterial_multi_lane".into()
            } else {
                "standard_urban".into()
            },
            is_canary,
        });
        Ok(())
    };

    // 3 city_records places: hill, alley, ordinary urban
    draw_from(
        "place_01",
        "city_records",
        "hill",
        false,
        city_nodes
            .iter()
            .filter(|n| n.is_street_intersection && n.slope_pct >= 8.0 && n.slope_pct <= 22.0)
            .cloned()
            .collect(),
    )?;
    draw_from(
        "place_02",
        "city_records",
        "alley",
        false,
        city_nodes
            .iter()
            .filter(|n| n.has_alley && n.legs >= 3)
            .cloned()
            .collect(),
    )?;
    draw_from(
        "place_03",
        "city_records",
        "ordinary",
        false,
        city_nodes
            .iter()
            .filter(|n| n.is_street_intersection)
            .cloned()
            .collect(),
    )?;

    // 3 world_only places (city records hidden!): large_junction, ordinary, ordinary
    draw_from(
        "place_04",
        "world_only",
        "large_junction",
        false,
        world_nodes.iter().filter(|n| n.is_large).cloned().collect(),
    )?;
    draw_from(
        "place_05",
        "world_only",
        "ordinary",
        false,
        world_nodes
            .iter()
            .filter(|n| n.is_street_intersection)
            .cloned()
            .collect(),
    )?;
    draw_from(
        "place_06",
        "world_only",
        "ordinary",
        false,
        world_nodes
            .iter()
            .filter(|n| n.is_street_intersection)
            .cloned()
            .collect(),
    )?;

    // 7th isolated canary spot
    draw_from(
        "canary_01",
        "city_records",
        "canary_isolated",
        true,
        city_nodes
            .iter()
            .filter(|n| n.is_street_intersection)
            .cloned()
            .collect(),
    )?;

    if let Some(parent) = out_path.parent() {
        std::fs::create_dir_all(parent)?;
    }
    let doc = serde_json::json!({
        "seed": seed,
        "places": picked
    });
    std::fs::write(out_path, serde_json::to_vec_pretty(&doc)?)?;
    println!("Wrote {} drawn places to {}", picked.len(), out_path.display());
    Ok(())
}

// ---------------------------------------------------------------------------
// Subcommand 2: export-place (full 120 m patch + walk + telemetry)
// ---------------------------------------------------------------------------

#[path = "street_pov/osm_turns.rs"]
mod osm_turns;

struct ExportArgs {
    osm_turns: Option<PathBuf>,
    observations: Option<PathBuf>,
    mode: String,
    cx: f64,
    cz: f64,
    radius_m: f64,
    halo_m: f64,
    world_dir: PathBuf,
    out_dir: PathBuf,
    category: String,
    builder_commit: String,
    builder_diff_sha: String,
    freeze_ts: String,
    canary_defect: Option<String>,
}

#[path = "street_pov/bicycle_stops.rs"]
mod bicycle_stops;
#[path = "street_pov/mast_fit.rs"]
mod mast_fit;
#[path = "street_pov/service.rs"]
mod service;
#[path = "street_pov/alley.rs"]
mod alley;
#[path = "street_pov/arm_fit.rs"]
mod arm_fit;
#[path = "street_pov/aisles.rs"]
mod aisles;
#[path = "street_pov/shared_path.rs"]
mod shared_path;
#[path = "street_pov/observations.rs"]
mod observations;
#[path = "street_pov/lane_counts.rs"]
mod lane_counts;
#[path = "street_pov/passage.rs"]
mod passage;
#[path = "street_pov/lot_grade.rs"]
mod lot_grade;
#[path = "street_pov/trail_shoulder.rs"]
mod trail_shoulder;
#[path = "street_pov/trail_surfaces.rs"]
mod trail_surfaces;

fn cmd_export_place(args: ExportArgs) -> Result<()> {
    std::fs::create_dir_all(&args.out_dir)?;
    let center = [args.cx, args.cz];
    let observations = observations::Observations::load(args.observations.as_deref(), center)?;
    let osm_turns = args.osm_turns.as_deref().map(osm_turns::Policy::read).transpose()?;
    let mut passage_legs = Vec::new();
    let scale = eo_data::groundscale::scale();
    let frame = GlobalFrame::at_lat_lon(37.778, -122.4194, scale);

    // 1. Load STRICTLY either city_records OR world_only data (never mix!)
    let (mut world, ground_at_center, terrain_grid_fn_data, buildings, raw_trees, raw_lamps, measurement_audit): (
        StreetscapeWorld,
        f64,
        Box<dyn ElevationSampler>,
        Vec<ExportBuilding>,
        Vec<([f64; 2], f64, f64, String, String)>, // (pos_xz, height_m, trunk_r_m, species, status)
        Vec<[f64; 2]>,
        serde_json::Value,
    ) = if args.mode == "city_records" || args.mode == "city" {
        let paths = eo_data::DataPaths::discover()?;
        let elev = eo_data::ElevationGrid::load(&paths)?;
        let bundle = eo_data::sf_surveys::SfSurveyBundle::load(&paths)?;
        let city = eo_data::City::load(&paths)?;
        let (_, brecs) = eo_data::building_record::load(
            &paths.sf(eo_data::building_record::FILE),
            None,
        )?;
        let tree_sizes = eo_data::tree_sizes::TreeSizes::load(&paths).ok();

        let mut src = SourceNetwork::from_sf_bundle("patch", &bundle, Some(&city), Some((center, args.halo_m)));
        let rb = Rulebook::bundled(&src.rulebook_id)?;
        lane_counts::apply(
            args.observations.as_deref(), &observations.ways, &mut src, &args.out_dir,
        )?;
        observations.apply(&mut src);
        wall::load(args.observations.as_deref(),center,&mut src)?;
        observations.restore_paths(&mut src)?;
        arm_fit::apply(args.observations.as_deref(), &mut src, &observations.ways)?;
        aisles::apply(args.observations.as_deref(), &mut src, &observations.ways)?;
        shared_path::apply(args.observations.as_deref(), &mut src, &observations.ways)?;
        if let Some(policy) = &osm_turns { policy.install(&mut src)?; }
        std::fs::write(args.out_dir.join("source.json"),serde_json::to_vec(&src)?)?;
        if args.observations.is_some() {
            let evidence = eo_streetscape::osm_basis::assess_tile(&src.ways, &observations.ways);
            std::fs::write(args.out_dir.join("osm_review.json"),serde_json::to_vec(&evidence)?)?;
        }
        let opts = StreetscapeBuildOptions {
            real_paving: true,
            auto_merge_gaps: true,
            procedural_signs: true,
            ..Default::default()
        };
        let mut smooth_elev = eo_streetscape::heights::SmoothStreetElevation::build(
            &GridElevationSampler(&elev),
            center,
            args.halo_m + 60.0,
        );
        let g0 = smooth_elev.sample_ground(center[0], center[1]);
        level::apply(args.observations.as_deref(), &mut smooth_elev, &args.out_dir)?;
        let world = StreetscapeWorld::build_with_build_options(
            &src,
            &rb,
            &smooth_elev,
            opts,
        )?;
        std::fs::write(args.out_dir.join("elevation.json"), serde_json::to_vec(&smooth_elev)?)?;

        let mut bldgs = Vec::new();
        let mut measured_h = 0usize;
        let mut unmeasured_h = 0usize;
        for b in &city.buildings {
            if b.ring.len() < 3 {
                continue;
            }
            let ring: Vec<P2> = b.ring.iter().map(|p| [p[0] as f64, p[1] as f64]).collect();
            if !ring.iter().any(|&p| dist(p, center) <= args.radius_m) {
                continue;
            }
            let rec = brecs.get(&b.id);
            let lidar_h = rec.and_then(|r| r.lidar_height());
            let (h_m, h_stat) = if let Some(lh) = lidar_h {
                measured_h += 1;
                (lh.clamp(2.5, 320.0), "measured_lidar".to_string())
            } else if b.height > 2.5 {
                unmeasured_h += 1;
                (b.height as f64, "unfinished".to_string())
            } else {
                unmeasured_h += 1;
                (6.5, "unfinished".to_string())
            };
            let (floors, f_stat) = if let Some(st) = rec.and_then(|r| r.assessor.storeys).filter(|&s| s >= 1.0) {
                (Some(st.round() as u32), "measured".to_string())
            } else {
                (None, "unfinished".to_string())
            };
            let use_type = rec
                .and_then(|r| r.use_.use_.clone())
                .unwrap_or_else(|| "unknown".to_string());
            bldgs.push(ExportBuilding {
                id: b.id.clone(),
                ring_game: ring,
                height_m: h_m,
                height_status: h_stat,
                floors,
                floors_status: f_stat,
                use_type,
            });
        }

        let mut trees = Vec::new();
        if let Some(ts) = tree_sizes {
            for t in &ts.trees {
                let px = t.x * scale;
                let pz = t.z * scale;
                if (px - center[0]).hypot(pz - center[1]) > args.radius_m {
                    continue;
                }
                let blocked_by_access = world.access.driveways.iter().any(|d| {
                    (d.apron_polygon.len() >= 3
                        && (point_in_polygon([px, pz], &d.apron_polygon)
                            || distance_to_ring_boundary([px, pz], &d.apron_polygon) < 0.45))
                        || (d.pad_polygon.len() >= 3 && point_in_polygon([px, pz], &d.pad_polygon))
                }) || world.access.parking_lots.iter().any(|lot| {
                    lot.polygon.len() >= 3 && point_in_polygon([px, pz], &lot.polygon)
                });
                if blocked_by_access {
                    continue;
                }
                let sp = ts
                    .species
                    .get(t.species as usize)
                    .cloned()
                    .unwrap_or_else(|| "unknown".to_string());
                let dbh_m = t.dbh_in.map(|d| (d * 0.0254).clamp(0.08, 0.90));
                let trunk_r = dbh_m.map(|d| d * 0.5).unwrap_or(0.16);
                let h = t
                    .dbh_in
                    .map(|d| (3.5 + d * 0.35).clamp(3.0, 18.0))
                    .unwrap_or(6.5);
                let stat = if t.dbh_in.is_some() { "measured" } else { "unfinished" };
                trees.push(([px, pz], h, trunk_r, sp, stat.to_string()));
            }
        }

        let audit = serde_json::json!({
            "ground_elevation": { "status": "measured", "source": "lidar_elevation_grid_8m" },
            "road_network": { "status": "measured", "source": "osm_plus_city_surveys" },
            "carriageway_widths": { "status": "unfinished", "reason": "rulebook_and_lane_tags_not_city_curb_lines" },
            "sidewalk_widths": { "status": "unfinished", "reason": "rulebook_fallback_where_unmeasured" },
            "building_footprints": { "status": "measured", "count": bldgs.len() },
            "building_heights": { "measured_lidar": measured_h, "unfinished": unmeasured_h },
            "trees": { "status": "measured", "count": trees.len() },
            "signal_pole_heights": { "status": "unfinished", "reason": "rulebook_statutory_heights_not_measured_per_pole" },
            "street_lamps": { "status": "unfinished", "reason": "not_in_survey_bundle" }
        });

        (
            world,
            g0,
            Box::new(smooth_elev),
            bldgs,
            trees,
            Vec::new(),
            audit,
        )
    } else {
        // WORLD-ONLY MODE: CITY RECORDS COMPLETELY HIDDEN!
        let world_dem = WorldDem::load(&args.world_dir)?;
        let osm_raw: RawOsmFile =
            serde_json::from_slice(&std::fs::read(args.world_dir.join("osm-ways.json"))?)?;
        let (lat, lon) = frame.unproject(center);
        let rb_id = Rulebook::resolve_for_lat_lon(lat, lon);
        let mut src = SourceNetwork::empty("world_patch", rb_id, frame);
        let near_halo = |p: &[f64; 2]| (p[0] - center[0]).hypot(p[1] - center[1]) <= args.halo_m;
        let mut tagged_lanes = 0usize;
        let mut untagged_lanes = 0usize;
        let mut tagged_width = 0usize;
        let mut untagged_width = 0usize;
        let mut raw_driveways: Vec<&RawOsmWay> = Vec::new();
        let mut raw_aisles: Vec<&RawOsmWay> = Vec::new();
        let mut raw_drivethrus: Vec<&RawOsmWay> = Vec::new();
        for w in &osm_raw.ways {
            if !w.pts.iter().any(near_halo) {
                continue;
            }
            if let Some(leg) = passage::Leg::from_way(w) {
                passage_legs.push(leg);
            }
            if is_offstreet_service_way(&w.tags) {
                if w.pts.len() >= 2 {
                    match w.tags.get("service").map(|s| s.as_str()) {
                        Some("driveway") => raw_driveways.push(w),
                        Some("parking_aisle" | "parking") => raw_aisles.push(w),
                        Some("drive-through" | "drive_through") => raw_drivethrus.push(w),
                        _ => {}
                    }
                }
                continue;
            }
            // Ingest surface tram / light-rail / rail tracks from OSM `railway` or `embedded_rails`!
            if w.pts.len() >= 2
                && !w.tags.get("tunnel").is_some_and(|v| v != "no")
                && !w.tags.get("bridge").is_some_and(|v| v != "no")
                && w.tags.get("layer").and_then(|s| s.parse::<i32>().ok()).unwrap_or(0) == 0
            {
                let rw_kind = w.tags.get("railway").and_then(|v| match v.as_str() {
                    "tram" => Some(eo_streetscape::ingest::RailwayKind::Tram),
                    "light_rail" => Some(eo_streetscape::ingest::RailwayKind::LightRail),
                    "rail" => Some(eo_streetscape::ingest::RailwayKind::HeavyRail),
                    _ => None,
                }).or_else(|| {
                    w.tags.get("embedded_rails").and_then(|v| match v.as_str() {
                        "tram" | "yes" => Some(eo_streetscape::ingest::RailwayKind::Tram),
                        "light_rail" => Some(eo_streetscape::ingest::RailwayKind::LightRail),
                        "rail" => Some(eo_streetscape::ingest::RailwayKind::HeavyRail),
                        _ => None,
                    })
                });
                if let Some(rk) = rw_kind {
                    src.rail_tracks.push(eo_streetscape::ingest::SourceRailTrack {
                        gauge_m: w.tags.get("gauge").and_then(|s| s.parse::<f64>().ok()).map(|mm|mm/1000.0),
                        id: format!("osm-rail-{}", w.id),
                        railway: rk,
                        points: w.pts.clone(),
                        level_id: 0,
                    });
                }
            }
            if let Some(sw) = osm_way_to_source(w) {
                if sw.lanes.is_some() || sw.lanes_forward.is_some() || sw.lanes_backward.is_some() {
                    tagged_lanes += 1;
                } else {
                    untagged_lanes += 1;
                }
                if sw.width_m.is_some() {
                    tagged_width += 1;
                } else {
                    untagged_width += 1;
                }
                src.ways.push(sw);
            }
        }
        let mut lamps = Vec::new();
        for c in &osm_raw.ctrl {
            let kind = c[0].as_str().unwrap_or("");
            let x = c[1].as_f64().unwrap_or(f64::NAN);
            let z = c[2].as_f64().unwrap_or(f64::NAN);
            if !x.is_finite() || !z.is_finite() {
                continue;
            }
            if (x - center[0]).hypot(z - center[1]) <= args.halo_m {
                use eo_streetscape::ingest::{ControlNodeKind, SourceControlNode};
                if kind == "traffic_signals" {
                    src.signals.push([x,z]);
                } else if kind == "crossing" {
                    src.crossings.push([x,z]);
                } else if kind == "stop" || kind == "give_way" {
                    src.stops.push(SourceControlNode {
                        id: format!("osm-{kind}-{x}-{z}"),
                        pos: [x,z],
                        kind: if kind=="stop" {ControlNodeKind::Stop} else {ControlNodeKind::Yield},
                        all_way:false, way_ids:Vec::new(), toward:None,
                    });
                }
            }
            if (x - center[0]).hypot(z - center[1]) <= args.radius_m && kind == "street_lamp" {
                lamps.push([x, z]);
            }
        }

        let bldgs = load_world_ms_buildings(&args.world_dir, &frame, center, args.radius_m)?;
        for b in &bldgs {
            src.buildings.push(b.ring_game.clone());
        }

        // Route OSM off-street `service=driveway`, `service=drive-through`, and
        // `service=parking_aisle` ways into S5 (`src.driveways`, `src.drive_throughs`, `src.lots`)
        // so off-street parking lots & dipped driveway curb cuts are carved across sidewalks
        // without creating phantom public streets!
        let dist_to_public_street = |pt: P2| -> Option<(f64, P2)> {
            let mut best: Option<(f64, P2)> = None;
            for sw in &src.ways {
                if sw.bridge
                    || sw.tunnel
                    || !matches!(
                        sw.highway.as_str(),
                        "residential" | "tertiary" | "secondary" | "primary" | "unclassified" | "living_street"
                    )
                    || sw.points.len() < 2
                {
                    continue;
                }
                if let Some((_, _, d, q)) = eo_streetscape::geom2d::project_point_to_polyline(pt, &sw.points) {
                    if best.is_none_or(|b| d < b.0) {
                        best = Some((d, q));
                    }
                }
            }
            best
        };
        for dw in &raw_driveways {
            let p0 = dw.pts[0];
            let p1 = *dw.pts.last().unwrap();
            let d0 = dist_to_public_street(p0).map(|x| x.0).unwrap_or(f64::INFINITY);
            let d1 = dist_to_public_street(p1).map(|x| x.0).unwrap_or(f64::INFINITY);
            let (curb_pt, inner_pt, d_st) = if d0 <= d1 { (p0, p1, d0) } else { (p1, p0, d1) };
            if d_st <= 16.0 && dist(curb_pt, inner_pt) >= 1.5 {
                let parsed_w = dw
                    .tags
                    .get("width")
                    .and_then(|v| v.split_whitespace().next())
                    .and_then(|s| s.parse::<f64>().ok())
                    .filter(|w| w.is_finite() && *w >= 2.0 && *w <= 12.0);
                src.driveways.push(SourceDriveway {
                    id: format!("osm-drv-{}", dw.id),
                    curb_point: curb_pt,
                    inner_point: inner_pt,
                    width_m: parsed_w,
                });
            }
        }
        for dt in &raw_drivethrus {
            let p0 = dt.pts[0];
            let p1 = *dt.pts.last().unwrap();
            src.drive_throughs.push(SourceDriveThrough {
                id: format!("osm-dt-{}", dt.id),
                entry_pos: p0,
                exit_pos: Some(p1),
                points: dt.pts.clone(),
                host_way_id: None,
                maxheight_m: None,
            });
        }
        // Cluster nearby `service=parking_aisle` polylines into paved off-street `SourceLot`s!
        if !raw_aisles.is_empty() {
            let mut visited = vec![false; raw_aisles.len()];
            let mut bldg_clips: Vec<((P2, P2), Vec<P2>)> = Vec::new();
            for ring in &src.buildings {
                if ring.len() < 3 {
                    continue;
                }
                let mut r = ring.clone();
                ensure_positive_winding(&mut r);
                for sh in eo_streetscape::geom2d::poly_offset(&r, 0.35) {
                    if sh.outer.len() >= 3 {
                        bldg_clips.push((eo_streetscape::geom2d::bbox(&sh.outer), sh.outer));
                    }
                }
            }
            for start in 0..raw_aisles.len() {
                if visited[start] {
                    continue;
                }
                let mut stack = vec![start];
                visited[start] = true;
                let mut cluster_idx = Vec::new();
                while let Some(u) = stack.pop() {
                    cluster_idx.push(u);
                    for v in 0..raw_aisles.len() {
                        if visited[v] {
                            continue;
                        }
                        let close = raw_aisles[u].pts.iter().any(|&a| {
                            raw_aisles[v].pts.iter().any(|&b| dist(a, b) <= 16.0)
                        });
                        if close {
                            visited[v] = true;
                            stack.push(v);
                        }
                    }
                }
                let mut stroked: Vec<Vec<P2>> = Vec::new();
                let mut aisles_pts: Vec<Vec<P2>> = Vec::new();
                let mut street_mouths: Vec<(f64, P2, P2)> = Vec::new();
                for &ai in &cluster_idx {
                    let aw = raw_aisles[ai];
                    aisles_pts.push(aw.pts.clone());
                    for sh in eo_streetscape::geom2d::poly_stroke_round(&aw.pts, 13.5, 0.35) {
                        if sh.outer.len() >= 3 && polygon_area(&sh.outer) >= 12.0 {
                            stroked.push(sh.outer);
                        }
                    }
                    let p0 = aw.pts[0];
                    let p1 = *aw.pts.last().unwrap();
                    for (ep, other) in [(p0, p1), (p1, p0)] {
                        if let Some((d, _)) = dist_to_public_street(ep) {
                            if d <= 18.0 {
                                street_mouths.push((d, ep, other));
                            }
                        }
                    }
                }
                if stroked.is_empty() {
                    continue;
                }
                let unioned = eo_streetscape::geom2d::poly_union(&stroked);
                for (ui, ush) in unioned.into_iter().enumerate() {
                    let ubb = eo_streetscape::geom2d::bbox(&ush.outer);
                    let local_b: Vec<Vec<P2>> = bldg_clips
                        .iter()
                        .filter(|(bbb, _)| eo_streetscape::geom2d::bboxes_overlap(ubb, *bbb, 0.1))
                        .map(|(_, p)| p.clone())
                        .collect();
                    let lot_pieces: Vec<Vec<P2>> = if local_b.is_empty() {
                        vec![ush.outer]
                    } else {
                        eo_streetscape::geom2d::poly_difference(&ush.outer, &local_b)
                            .into_iter()
                            .filter(|s| s.outer.len() >= 3 && polygon_area(&s.outer) >= 45.0)
                            .map(|s| s.outer)
                            .collect()
                    };
                    let Some(lot_poly) = lot_pieces
                        .into_iter()
                        .max_by(|a, b| polygon_area(a).total_cmp(&polygon_area(b)))
                    else {
                        continue;
                    };
                    if polygon_area(&lot_poly) < 45.0 {
                        continue;
                    }
                    street_mouths.sort_by(|a, b| a.0.total_cmp(&b.0));
                    let entry_point = street_mouths
                        .first()
                        .map(|m| m.1)
                        .unwrap_or_else(|| {
                            lot_poly
                                .iter()
                                .copied()
                                .min_by(|&a, &b| {
                                    let da = dist_to_public_street(a).map(|x| x.0).unwrap_or(f64::INFINITY);
                                    let db = dist_to_public_street(b).map(|x| x.0).unwrap_or(f64::INFINITY);
                                    da.total_cmp(&db)
                                })
                                .unwrap_or(lot_poly[0])
                        });
                    let lot_id = format!("osm-lot-{start}-{ui}");
                    let lot_centroid = eo_streetscape::geom2d::polygon_centroid(&lot_poly);
                    let mut used_mouths: Vec<P2> = Vec::new();
                    for (mi, &(_, mp, _)) in street_mouths.iter().enumerate() {
                        if used_mouths.iter().any(|&um| dist(um, mp) < 8.0) {
                            continue;
                        }
                        used_mouths.push(mp);
                        if !src.driveways.iter().any(|d| dist(d.curb_point, mp) < 6.0) {
                            let to_c = sub(lot_centroid, mp);
                            let d_c = to_c[0].hypot(to_c[1]);
                            let capped_inner = if d_c > 7.0 {
                                add(mp, eo_streetscape::geom2d::scale(to_c, 7.0 / d_c))
                            } else {
                                lot_centroid
                            };
                            src.driveways.push(SourceDriveway {
                                id: format!("osm-lot-mouth-{lot_id}:{mi}"),
                                curb_point: mp,
                                inner_point: capped_inner,
                                width_m: None,
                            });
                        }
                    }
                    src.lots.push(SourceLot {
                        id: lot_id,
                        polygon: lot_poly,
                        stall_angle: LotStallAngle::Deg90,
                        entry_point,
                        aisles: aisles_pts.clone(),
                    });
                }
            }
        }

        let rb = Rulebook::bundled(rb_id)?;
        observations.apply(&mut src);
        wall::load(args.observations.as_deref(),center,&mut src)?;
        observations.restore_paths(&mut src)?;
        arm_fit::apply(args.observations.as_deref(), &mut src, &observations.ways)?;
        aisles::apply(args.observations.as_deref(), &mut src, &observations.ways)?;
        shared_path::apply(args.observations.as_deref(), &mut src, &observations.ways)?;
        if let Some(policy) = &osm_turns { policy.install(&mut src)?; }
        std::fs::write(args.out_dir.join("source.json"),serde_json::to_vec(&src)?)?;
        if args.observations.is_some() {
            let evidence = eo_streetscape::osm_basis::assess_tile(&src.ways, &observations.ways);
            std::fs::write(args.out_dir.join("osm_review.json"),serde_json::to_vec(&evidence)?)?;
        }
        let opts = StreetscapeBuildOptions {
            real_paving: true,
            auto_merge_gaps: true,
            procedural_signs: true,
            ..Default::default()
        };
        let mut smooth_elev = eo_streetscape::heights::SmoothStreetElevation::build(
            &world_dem,
            center,
            args.halo_m + 60.0,
        );
        let g0 = smooth_elev.sample_ground(center[0], center[1]);
        level::apply(args.observations.as_deref(), &mut smooth_elev, &args.out_dir)?;
        let world = StreetscapeWorld::build_with_build_options(&src, &rb, &smooth_elev, opts)?;
        std::fs::write(args.out_dir.join("elevation.json"), serde_json::to_vec(&smooth_elev)?)?;
        let measured_ml = bldgs.iter().filter(|b| b.height_status == "measured_ml").count();
        let unfinished_h = bldgs.len() - measured_ml;
        let audit = serde_json::json!({
            "rulebook_resolution": { "status": "geographic_lat_lon_bbox", "rulebook_id": rb_id },
            "ground_elevation": { "status": "unfinished", "source": "copernicus_glo30_30m_world_dem", "reason": "coarse_30m_world_dem_no_lidar" },
            "road_network": { "status": "osm_tag", "source": "raw_osm_ways_only" },
            "carriageway_widths": { "status": "unfinished", "osm_tagged": tagged_width, "unmeasured_rulebook_fallback": untagged_width },
            "lane_counts": { "status": "unfinished", "osm_tagged": tagged_lanes, "unmeasured_rulebook_fallback": untagged_lanes },
            "sidewalk_widths": { "status": "unfinished", "reason": "world_only_regional_rulebook_defaults" },
            "parking_lots": { "status": "unfinished", "count": src.lots.len(), "reason": "synthesized_from_osm_parking_aisles_unmeasured_stall_geometry" },
            "driveways": { "status": "unfinished", "count": src.driveways.len(), "reason": "from_osm_service_driveways_and_lot_mouths_unmeasured_apron_width" },
            "building_footprints": { "status": "measured_ml", "source": "microsoft_ml_global_buildings", "count": bldgs.len() },
            "building_heights": { "status": "unfinished", "ml_estimated": measured_ml, "unfinished": unfinished_h },
            "trees": { "status": "unfinished", "reason": "world_only_rulebook_placement" },
            "signal_pole_heights": { "status": "unfinished", "reason": "world_only_rulebook_statutory_heights" },
            "street_lamps": { "status": if lamps.is_empty() { "unfinished" } else { "osm_tag" }, "count": lamps.len() }
        });
        (world, g0, Box::new(smooth_elev), bldgs, Vec::new(), lamps, audit)
    };

    let val_rep = validate_world(&world);
    let save = |name: &str, data: Vec<u8>| std::fs::write(args.out_dir.join(name),data);
    save("validation.json",serde_json::to_vec_pretty(&val_rep)?)?;
    save("network.json",serde_json::to_vec(&world.network)?)?;
    save("sections.json",serde_json::to_vec(&world.sections)?)?;
    save("layout.json",serde_json::to_vec(&world.junctions)?)?;
    observations.check_turns(&world.contract)?;
    if let Some(policy) = &osm_turns { policy.verify(&world.network, &world.contract)?; }
    save("structures.json",serde_json::to_vec(&world.handoff)?)?;
    let origin = [center[0], ground_at_center + world.heights.road_lift_m, center[1]];

    // 2. Collect street triangles clipped to 120 m radius into surface-tag buckets
    let mut street_buckets: BTreeMap<SurfaceTag, GlbMeshBucket> = BTreeMap::new();
    for tag in SurfaceTag::ALL {
        street_buckets.insert(
            tag,
            GlbMeshBucket::new(tag.node_name(), tag.mat_name(), tag.srgb(), true),
        );
    }

    // The native halo supplies visual continuity beyond the playable cut.
    // Keep it independent of the 120 m walking, signal and capture contract.
    let context_radius_m = (args.halo_m-15.).max(args.radius_m);
    let mut context_buckets=street_buckets.clone();
    for b in context_buckets.values_mut(){
        b.node_name = b.node_name.replacen("street_", "halo_",1);
    }

    let walks=args.observations.as_ref()
        .map(|path|path.with_extension("frontage.json"))
        .filter(|p|p.is_file());
    let mut extension:eo_streetscape::mesh::WalkExtension=match walks{
        Some(file)=>serde_json::from_slice(&std::fs::read(file)?)?,
        None=>Default::default(),
    };
    world.meshes.fit_retained_banks(&extension.retained,origin);
    let mut trails = trail_surfaces::TrailSurfaces::from_world(&world);
    let clear_walks=extension.clearance();
    // The nominal crop is measured on the track axis. One of the two
    // running heads can lie farther out. Keep both terminal profiles and
    // their supporting road faces, using the existing halo margin.
    let boundary_rail = world.meshes.tiles.values().flat_map(|tile| {
        tile.surface_kinds.iter().zip(tile.indices.chunks_exact(3)).filter_map(|(kind, tri)| {
            if *kind != SurfaceKind::Rail { return None; }
            let pts = [tri[0], tri[1], tri[2]].map(|i| {
                let p = tile.positions[i as usize];
                [p[0] as f64, p[2] as f64]
            });
            let nearest = pts.iter().map(|&p| dist(p, center)).fold(f64::INFINITY, f64::min);
            (nearest > context_radius_m && nearest <= (context_radius_m + 1.5).min(args.halo_m))
                .then(|| eo_streetscape::geom2d::bbox(&pts))
        })
    }).collect::<Vec<_>>();
    let emit_ground = |meshes:&eo_streetscape::mesh::MeshWorld,
        street_buckets:&mut BTreeMap<SurfaceTag,GlbMeshBucket>,
        context_buckets:&mut BTreeMap<SurfaceTag,GlbMeshBucket>,
        trails:&mut trail_surfaces::TrailSurfaces<'_>, replace_walk:bool| {
    for tile in meshes.tiles.values() {
        for (ti, &sk) in tile.surface_kinds.iter().enumerate() {
            if replace_walk && sk != SurfaceKind::Sidewalk { continue; }
            let i0 = tile.indices[ti * 3] as usize;
            let i1 = tile.indices[ti * 3 + 1] as usize;
            let i2 = tile.indices[ti * 3 + 2] as usize;
            let p0 = tile.positions[i0];
            let p1 = tile.positions[i1];
            let p2 = tile.positions[i2];
            // Keep any triangle with at least one vertex inside `radius_m` so long straight
            // corridor/gutter quads spanning the clip boundary never lose one diagonal half!
            let in_patch = [p0, p1, p2].iter().any(|p| {
                (p[0] as f64 - center[0]).hypot(p[2] as f64 - center[1]) <= args.radius_m
            });
            if !in_patch && ![p0,p1,p2].iter().any(|p|
                (p[0] as f64 - center[0]).hypot(p[2] as f64 - center[1]) <= context_radius_m) {
                if boundary_rail.is_empty() || !matches!(sk,
                    SurfaceKind::Rail | SurfaceKind::Asphalt | SurfaceKind::JunctionPad |
                    SurfaceKind::Gutter | SurfaceKind::BikeLane) {
                    continue;
                }
                let points = [p0,p1,p2].map(|p| [p[0] as f64, p[2] as f64]);
                let bounds = eo_streetscape::geom2d::bbox(&points);
                if !boundary_rail.iter().any(|&rail| {
                    eo_streetscape::geom2d::bboxes_overlap(bounds, rail, 0.001)
                }) {
                    continue;
                }
            }
            let sem0 = tile.semantics[i0];
            // Grade-separated bridge/freeway/tunnel decks belong to `eo-structures` (vertical
            // profiles); exporting un-profiled `ELEVATED`/`UNDERGROUND` tags from `eo-streetscape`
            // alone flattens them onto the DEM through ground sidewalks!
            if (sem0.flags & (sem_flags::ELEVATED | sem_flags::UNDERGROUND)) != 0 {
                continue;
            }
            let col0 = tile.colors[i0];
            let tag = classify_surface_tag(sk, sem0.flags, sem0.gutter_dist_m, col0);
            if tag==SurfaceTag::RetainingWall && clear_walks.cuts([p0,p1,p2],origin){continue;}
            let bucket = if in_patch { street_buckets.get_mut(&tag) } else { context_buckets.get_mut(&tag) }.unwrap();
            if tag == SurfaceTag::Sidewalk {
                trails.record(in_patch, bucket.tri_count(), sem0.material_id, [p0, p1, p2]);
            }

            let idxs = [i0, i1, i2];
            let pts = idxs.map(|i| {
                let p = tile.positions[i];
                [
                    (p[0] as f64 - origin[0]) as f32,
                    (p[1] as f64 - origin[1]) as f32,
                    (p[2] as f64 - origin[2]) as f32,
                ]
            });
            let nrms = idxs.map(|i| tile.normals[i]);
            let uvs = idxs.map(|i| tile.semantics[i].uv);
            let cols = idxs.map(|i| {
                let c = tile.colors[i];
                [
                    (c & 0xFF) as u8,
                    ((c >> 8) & 0xFF) as u8,
                    ((c >> 16) & 0xFF) as u8,
                    255u8,
                ]
            });
            let wears = idxs.map(|i| {
                let s = tile.semantics[i];
                [
                    s.wheel_path_coord,
                    s.stop_line_dist_m,
                    s.gutter_dist_m,
                    (s.wear_seed & 0xFFFF) as f32 / 65535.0,
                ]
            });
            bucket.push_tri(pts, nrms, uvs, cols, Some(wears));
        }
    }

    };
    emit_ground(&world.meshes,&mut street_buckets,&mut context_buckets,&mut trails,false);
    // 3. Build initial SpatialTriGrid on clean exported street mesh FIRST so both
    //    terrain_skirt (zero poking through streets!) and walk planning query exact street triangles!
    let build_walk_grid = |buckets: &BTreeMap<SurfaceTag, GlbMeshBucket>| -> SpatialTriGrid {
        let mut tris = Vec::new();
        for (&tag, b) in buckets {
            if !tag.is_walkable_solid() {
                continue;
            }
            for tri in b.indices.chunks_exact(3) {
                let p = [tri[0], tri[1], tri[2]].map(|vi| {
                    let v = b.positions[vi as usize];
                    // glTF (x, y, z) -> Blender Z-up (x, -z, y)
                    [v[0] as f64, -(v[2] as f64), v[1] as f64]
                });
                let min_xy = [
                    p[0][0].min(p[1][0]).min(p[2][0]),
                    p[0][1].min(p[1][1]).min(p[2][1]),
                ];
                let max_xy = [
                    p[0][0].max(p[1][0]).max(p[2][0]),
                    p[0][1].max(p[1][1]).max(p[2][1]),
                ];
                tris.push(WalkTri { v: p, tag, min_xy, max_xy });
            }
        }
        SpatialTriGrid::build(tris, 2.0)
    };

    // Validate the native rail against both halves of the exported ground.
    // The native mesh already fits the entire profile to the road. In particular,
    // a tile-clipped UV between profile rows must not be quantized to a new height.
    let clean_grid = build_walk_grid(&street_buckets);
    let halo_grid = build_walk_grid(&context_buckets);
    for buckets in [&mut street_buckets, &mut context_buckets] {
        let Some(raw_rail) = buckets.get(&SurfaceTag::Rail) else { continue; };
        if raw_rail.indices.is_empty() { continue; }
        let mut clean_rail = GlbMeshBucket::new(
            raw_rail.node_name.clone(),
            raw_rail.mat_name.clone(),
            raw_rail.base_color_srgb,
            raw_rail.sem_wear.is_some(),
        );
        for tri in raw_rail.indices.chunks_exact(3) {
            let idxs = [tri[0] as usize, tri[1] as usize, tri[2] as usize];
            let pts = idxs.map(|i| raw_rail.positions[i]);
            let supported = pts.iter().all(|p| {
                let (x, y, z) = (p[0] as f64, -(p[2] as f64), p[1] as f64);
                let sample = |x, y| {
                    [&clean_grid, &halo_grid].into_iter()
                        .filter_map(|grid| grid.raycast_down(x, y, z + 1.5))
                        .max_by(|a, b| a.0.total_cmp(&b.0))
                };
                let road = |tag| matches!(tag, SurfaceTag::Asphalt | SurfaceTag::JunctionPad |
                    SurfaceTag::Gutter | SurfaceTag::BikeLane);
                let rz = match sample(x, y) {
                    Some((height, tag)) if road(tag) => Some(height),
                    Some(_) => None,
                    // A native rail may bridge a millimetre weld seam. Require
                    // real carriageway triangles on both sides of the seam.
                    None => [(0.002, 0.), (0., 0.002)].into_iter().find_map(|(dx, dy)| {
                        let (a, first) = sample(x - dx, y - dy)?;
                        let (b, second) = sample(x + dx, y + dy)?;
                        (road(first) && road(second) && (a - b).abs() <= 0.010)
                            .then_some((a + b) * 0.5)
                    }),
                };
                rz.is_some_and(|height| (-0.001..=0.020).contains(&(z - height)))
            });
            if supported {
                clean_rail.push_tri(
                    pts,
                    idxs.map(|i| raw_rail.normals[i]),
                    idxs.map(|i| raw_rail.uvs[i]),
                    idxs.map(|i| raw_rail.colors[i]),
                    raw_rail.sem_wear.as_ref().map(|arr| idxs.map(|i| arr[i])),
                );
            }
        }
        buckets.insert(SurfaceTag::Rail, clean_rail);
    }

    // 3a. General Building-vs-ROW Clearance (both city_records and world_only!):
    //     Clip every building footprint strictly outside the exported ground street right-of-way
    //     (carriageways, junctions, curbs, sidewalks, and verges + 0.30 m clearance) so NO
    //     building ever encroaches onto a sidewalk, curb, gutter, or travel lane!
    let buildings: Vec<ExportBuilding> = {
        let mut row_clips: Vec<((P2, P2), Vec<P2>)> = Vec::new();
        let push_expanded = |clips: &mut Vec<((P2, P2), Vec<P2>)>, poly: &[P2], pad_m: f64| {
            if poly.len() < 3 {
                return;
            }
            let bb = eo_streetscape::geom2d::bbox(poly);
            if bb.1[0] < center[0] - args.radius_m - 30.0
                || bb.0[0] > center[0] + args.radius_m + 30.0
                || bb.1[1] < center[1] - args.radius_m - 30.0
                || bb.0[1] > center[1] + args.radius_m + 30.0
            {
                return;
            }
            let off = eo_streetscape::geom2d::poly_offset(poly, pad_m);
            if off.is_empty() {
                clips.push((bb, poly.to_vec()));
            } else {
                for sh in off {
                    if sh.outer.len() >= 3 {
                        clips.push((eo_streetscape::geom2d::bbox(&sh.outer), sh.outer));
                    }
                }
            }
        };
        for tc in &world.junctions.trimmed_corridors {
            if tc.level_id != 0 {
                continue;
            }
            for poly in tc.all_carriageway_polygons() {
                push_expanded(&mut row_clips, poly, 0.30);
            }
        }
        for j in &world.junctions.junctions {
            if j.level_id == 0 && j.polygon.len() >= 3 {
                push_expanded(&mut row_clips, &j.polygon, 0.30);
            }
        }
        // A sidewalk is an annulus round a buildable block. Dropping
        // the hole when subtracting its outer ring clears the entire block.
        // Use the actual street triangles, and expand only their boundary
        // edges. This also covers open edges, trails and carved ramps.
        let mut edges = BTreeMap::new();
        // A lot may straddle the camera-patch boundary. Give its entire
        // footprint the same right-of-way cut, including background tiles.
        for (&tag,bucket) in street_buckets.iter().chain(context_buckets.iter()) {
            if !tag.is_walkable_solid() {continue;}
            for tri in bucket.indices.chunks_exact(3) {
                let pts = [0,1,2].map(|k| {
                    let v = bucket.positions[tri[k] as usize];
                    [origin[0]+v[0] as f64,origin[2]+v[2] as f64]
                });
                if polygon_area(&pts).abs()<1e-7 {continue;}
                row_clips.push((eo_streetscape::geom2d::bbox(&pts),pts.to_vec()));
                for k in 0..3 {
                    let span = [pts[k],pts[(k+1)%3]];
                    let mut key = span.map(|p|p.map(|v|(v*1000.).round() as i64));
                    key.sort();
                    edges.entry(key).and_modify(|v|*v=None).or_insert(Some(span));
                }
            }
        }
        for [a,b] in edges.into_values().flatten() {
            if dist(a,b)<0.001 {continue;}
            let t=eo_streetscape::geom2d::scale(normalize(sub(b,a)),0.30);
            let n=right_normal(t);
            let ring=vec![add(sub(a,t),n),sub(sub(a,t),n),sub(add(b,t),n),add(add(b,t),n)];
            row_clips.push((eo_streetscape::geom2d::bbox(&ring),ring));
        }
        for lot in &world.access.parking_lots {
            if !lot.clipped_shapes.is_empty() {
                for (outer, _) in &lot.clipped_shapes {
                    push_expanded(&mut row_clips, outer, 0.25);
                }
            } else if lot.polygon.len() >= 3 {
                push_expanded(&mut row_clips, &lot.polygon, 0.25);
            }
        }
        for drv in &world.access.driveways {
            if drv.apron_polygon.len() >= 3 {
                push_expanded(&mut row_clips, &drv.apron_polygon, 0.25);
            }
            if drv.pad_polygon.len() >= 3 {
                push_expanded(&mut row_clips, &drv.pad_polygon, 0.25);
            }
        }

        let mut cleaned = Vec::with_capacity(buildings.len());
        for b in buildings {
            let mut ring = b.ring_game.clone();
            ensure_positive_winding(&mut ring);
            let bbb = eo_streetscape::geom2d::bbox(&ring);
            let local_clips: Vec<Vec<P2>> = row_clips
                .iter()
                .filter(|(rbb, _)| eo_streetscape::geom2d::bboxes_overlap(bbb, *rbb, 0.1))
                .map(|(_, p)| p.clone())
                .collect();
            let residuals = if local_clips.is_empty() {
                vec![ring]
            } else {
                eo_streetscape::geom2d::poly_difference(&ring, &local_clips)
                    .into_iter()
                    .filter(|sh| sh.outer.len() >= 3 && polygon_area(&sh.outer) >= 10.0)
                    .map(|sh| sh.outer)
                    .collect()
            };
            for (ri, mut rpoly) in residuals.into_iter().enumerate() {
                ensure_positive_winding(&mut rpoly);
                // Final guard: reject any residual polygon whose 1.0 m edge samples or 3.0 m
                // interior grid still hit street.glb!
                let mut hits_street = false;
                for i in 0..rpoly.len() {
                    let a = rpoly[i];
                    let c = rpoly[(i + 1) % rpoly.len()];
                    let seg_l = dist(a, c);
                    let n_st = (seg_l / 0.5).ceil().max(1.0) as usize;
                    for k in 0..n_st {
                        let u = k as f64 / n_st as f64;
                        let pt = [a[0] + (c[0] - a[0]) * u, a[1] + (c[1] - a[1]) * u];
                        let bxy = game_xz_to_blender_xy(pt, origin);
                        if clean_grid.raycast_down(bxy[0], bxy[1], 80.0).is_some() {
                            hits_street = true;
                            break;
                        }
                    }
                    if hits_street {
                        break;
                    }
                }
                if !hits_street {
                    let rbb = eo_streetscape::geom2d::bbox(&rpoly);
                    let gx0 = (rbb.0[0] / 1.5).floor() as i32;
                    let gx1 = (rbb.1[0] / 1.5).ceil() as i32;
                    let gz0 = (rbb.0[1] / 1.5).floor() as i32;
                    let gz1 = (rbb.1[1] / 1.5).ceil() as i32;
                    'int_chk: for gz in gz0..=gz1 {
                        for gx in gx0..=gx1 {
                            let pt = [gx as f64 * 1.5, gz as f64 * 1.5];
                            if point_in_polygon(pt, &rpoly) {
                                let bxy = game_xz_to_blender_xy(pt, origin);
                                if clean_grid.raycast_down(bxy[0], bxy[1], 80.0).is_some() {
                                    hits_street = true;
                                    break 'int_chk;
                                }
                            }
                        }
                    }
                }
                if hits_street {
                    continue;
                }
                let mut nb = b.clone();
                if ri > 0 {
                    nb.id = format!("{}_{ri}", b.id);
                }
                nb.ring_game = rpoly;
                cleaned.push(nb);
            }
        }
        // Gate N1 — Deterministic building-vs-building deduplication & lot-line overlap resolution:
        // Guarantee ZERO duplicated or conflicting building footprints (overlap <= 0.000 m² / <= 1 cm)
        // across BOTH `city_records` and `world_only` modes using exact 64-bit `i_overlay` booleans!
        cleaned.sort_by(|a, b| {
            let ma = a.height_status == "measured_lidar" || a.height_status == "measured_ml";
            let mb = b.height_status == "measured_lidar" || b.height_status == "measured_ml";
            mb.cmp(&ma)
                .then_with(|| polygon_area(&b.ring_game).total_cmp(&polygon_area(&a.ring_game)))
                .then_with(|| a.id.cmp(&b.id))
        });
        let mut deduped: Vec<ExportBuilding> = Vec::with_capacity(cleaned.len());
        let mut kept_expanded: Vec<((P2, P2), Vec<P2>)> = Vec::with_capacity(cleaned.len());
        let push_kept_ring = |kept: &mut Vec<((P2, P2), Vec<P2>)>, ring: &[P2]| {
            let off = eo_streetscape::geom2d::poly_offset(ring, 0.015);
            if off.is_empty() {
                kept.push((eo_streetscape::geom2d::bbox(ring), ring.to_vec()));
            } else {
                for sh in off {
                    if sh.outer.len() >= 3 {
                        kept.push((eo_streetscape::geom2d::bbox(&sh.outer), sh.outer));
                    }
                }
            }
        };
        for b in cleaned {
            let mut ring = b.ring_game.clone();
            ensure_positive_winding(&mut ring);
            let bbb = eo_streetscape::geom2d::bbox(&ring);
            let local_kept: Vec<Vec<P2>> = kept_expanded
                .iter()
                .filter(|(kbb, _)| eo_streetscape::geom2d::bboxes_overlap(bbb, *kbb, 0.05))
                .map(|(_, p)| p.clone())
                .collect();
            if local_kept.is_empty() {
                let mut b=b;
                b.ring_game = lot_grade::trim_noses(&ring);
                push_kept_ring(&mut kept_expanded, &b.ring_game);
                deduped.push(b);
                continue;
            }
            let raw_diff = eo_streetscape::geom2d::poly_difference(&ring, &local_kept);
            // If subtracting an inner building created a polygon with holes, slit cleanly through
            // each hole's centroid (0.02 m wide) so simple outer rings never overlap inner buildings.
            let mut simple_outers: Vec<Vec<P2>> = Vec::new();
            for sh in raw_diff {
                if sh.holes.is_empty() {
                    simple_outers.push(sh.outer);
                } else {
                    let sbb = eo_streetscape::geom2d::bbox(&sh.outer);
                    let mut slit_clips = local_kept.clone();
                    for h in &sh.holes {
                        if h.is_empty() {
                            continue;
                        }
                        let hx = h.iter().map(|p| p[0]).sum::<f64>() / h.len() as f64;
                        let mut slit = vec![
                            [hx - 0.01, sbb.0[1] - 1.0],
                            [hx + 0.01, sbb.0[1] - 1.0],
                            [hx + 0.01, sbb.1[1] + 1.0],
                            [hx - 0.01, sbb.1[1] + 1.0],
                        ];
                        ensure_positive_winding(&mut slit);
                        slit_clips.push(slit);
                    }
                    for sub_sh in eo_streetscape::geom2d::poly_difference(&sh.outer, &slit_clips) {
                        if sub_sh.holes.is_empty() && sub_sh.outer.len() >= 3 {
                            simple_outers.push(sub_sh.outer);
                        }
                    }
                }
            }
            for (di, mut outer) in simple_outers.into_iter().enumerate() {
                ensure_positive_winding(&mut outer);
                let area = polygon_area(&outer);
                if outer.len() < 3 || area < 8.0 {
                    continue;
                }
                let perim: f64 = (0..outer.len())
                    .map(|k| dist(outer[k], outer[(k + 1) % outer.len()]))
                    .sum();
                // Reject paper-thin overlap slivers along shared lot lines (`4*A/P < 1.4 m`).
                if perim <= 1e-6 || (4.0 * area / perim) < 1.4 {
                    continue;
                }
                let mut nb = b.clone();
                if di > 0 {
                    nb.id = format!("{}_d{di}", b.id);
                }
                nb.ring_game = lot_grade::planar_runs(&lot_grade::trim_noses(&outer));
                push_kept_ring(&mut kept_expanded, &nb.ring_game);
                deduped.push(nb);
            }
        }
        deduped
    };

    // Intersect the frontage cook with the final setback *once*. Re-running
    // footprint clipping on the extended public walk would move walls again.
    // Fit the stairs only after the original ROW has determined the walls.
    // Even the cut edge alone can affect the clearance envelope of a lot.
    if !extension.walk_cuts.is_empty() {
        drop(trails);
        world.meshes.replace_walk_ground(&extension.walk_cuts,origin)?;
        trails=trail_surfaces::TrailSurfaces::from_world(&world);
        for buckets in [&mut street_buckets,&mut context_buckets] {
            let walk=buckets.get_mut(&SurfaceTag::Sidewalk).unwrap();
            *walk=GlbMeshBucket::new(walk.node_name.clone(),walk.mat_name.clone(),
                walk.base_color_srgb,walk.sem_wear.is_some());
        }
        emit_ground(&world.meshes,&mut street_buckets,&mut context_buckets,&mut trails,true);
    }
    extension.fit_wall_edges(&buildings.iter().map(|b| {
        b.ring_game.iter().map(|&v| game_xz_to_blender_xy(v, origin)).collect()
    }).collect::<Vec<_>>())?;
    let measured_stops = wheel_stops::registered(&observations)?;
    for post in &observations.posts {
        let xy = game_xz_to_blender_xy(post.point, origin);
        let paired_island = wheel_stops::is_registered_post(&post.plates, &measured_stops);
        furniture::island_base(&mut extension, &clean_grid, xy, &post.plates, paired_island)
            .with_context(|| format!("base for {}", post.id))?;
    }
    save("frontage.json",serde_json::to_vec(&extension)?)?;
    let stair_rules=Rulebook::bundled(&world.rulebook_id)?.stair_standards()?;
    for tile in extension.export_batches(origin,&stair_rules)?.tiles.values(){
        for (ids,&kind) in tile.indices.chunks_exact(3).zip(&tile.surface_kinds){
            let tag=match kind {
                SurfaceKind::CurbFace => SurfaceTag::CurbFace,
                SurfaceKind::Handrail => SurfaceTag::Handrail,
                SurfaceKind::RetainingWall => SurfaceTag::RetainingWall,
                SurfaceKind::Sidewalk => SurfaceTag::Sidewalk,
                _ => anyhow::bail!("unknown approach surface {kind:?}"),
            };
            let bucket=street_buckets.get_mut(&tag).unwrap();
            let vi=[ids[0] as usize,ids[1] as usize,ids[2] as usize];
            let pos=vi.map(|i|{
                let p=tile.positions[i];
                [(p[0] as f64-origin[0])as f32,(p[1]as f64-origin[1])as f32,(p[2]as f64-origin[2])as f32]
            });
            let normals=vi.map(|i|tile.normals[i]);
            if tag == SurfaceTag::Sidewalk &&
                matches!(eo_streetscape::paving_material::unpack_material_id(tile.semantics[vi[0]].material_id),
                    Some((eo_streetscape::paving_material::PavingMaterial::ConcreteCommercial,_))) {
                trails.triangles.entry("street_sidewalk").or_default()
                    .entry("precast").or_default().push(bucket.tri_count());
            }
            let uv=vi.map(|i|tile.semantics[i].uv);
            let color=vi.map(|i|{let c=tile.colors[i];[c as u8,(c>>8)as u8,(c>>16)as u8,255u8]});
            bucket.push_tri(pos,normals,uv,color,Some([[-2.,-1.,-1.,0.];3]));
        }
    }
    save("trail_surfaces.json", serde_json::to_vec(&trails.triangles)?)?;
    let building_grade = |b: &ExportBuilding| {
        let mean = b.ring_game.iter().map(|p| terrain_grid_fn_data.sample_ground(p[0], p[1]))
            .sum::<f64>() / b.ring_game.len().max(1) as f64;
        mean + world.heights.road_lift_m + world.heights.curb_height_m
    };
    let passages = if passage_legs.is_empty() {
        Vec::new()
    } else {
        let ground = build_walk_grid(&street_buckets);
        let context = build_walk_grid(&context_buckets);
        passage::build(
            &passage_legs, &world, &buildings, |b| building_grade(b) + b.height_m - origin[1],
            origin, [&ground, &context], &street_buckets, &context_buckets,
        )
    };
    passage::emit(&passages, args.radius_m, &mut street_buckets, &mut context_buckets);
    let mut all_tris=build_walk_grid(&street_buckets).tris;
    all_tris.extend(build_walk_grid(&context_buckets).tris);
    let collar_grid=SpatialTriGrid::build(all_tris,2.0);
    // 3b. Build watertight, strictly short-edge terrain_skirt.glb:
    //     ONE unified 1.5 m regular DEM grid covering the full 120 m disc (max edge <= 2.12 m,
    //     making 40-90 m ear-clipping sky fins and sheer folded cliff cavities mathematically
    //     impossible!), smoothly blended to exact sidewalk back-edges over 3.5 m, relaxed strictly
    //     below every street/sidewalk/ramp/gutter triangle, plus a compact <=1.0 m subdivided
    //     0.25 m back-edge sidewalk fascia closing curved corner undersides.
    let mut terrain_bucket = GlbMeshBucket::new(
        "terrain_skirt".into(),
        "mat_terrain_skirt".into(),
        [134, 132, 126],
        false,
    );
    let sk_col = [134, 132, 126, 255];
    let n_tri_up = |a: [f32; 3], b: [f32; 3], c: [f32; 3]| -> [f32; 3] {
        let n = (Vec3::from_array(b) - Vec3::from_array(a))
            .cross(Vec3::from_array(c) - Vec3::from_array(a));
        let n = if n.y < 0.0 { -n } else { n };
        if n.length_squared() > 1e-12 {
            n.normalize().to_array()
        } else {
            [0.0, 1.0, 0.0]
        }
    };

    // Helper: compute max poke of a terrain_skirt triangle (in game XZ + Y) above `collar_grid`
    // across 10 strictly-interior barycentric samples (never exact back-edge boundary verts so
    // flush lot borders stay crisp without creating dark trenches along the back of sidewalks!).
    let tri_max_poke_above_street = |p0: P2, y0: f64, p1: P2, y1: f64, p2: P2, y2: f64| -> f64 {
        let weights: [(f64, f64, f64); 10] = [
            (1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0),
            (0.92, 0.04, 0.04),
            (0.04, 0.92, 0.04),
            (0.04, 0.04, 0.92),
            (0.48, 0.48, 0.04),
            (0.04, 0.48, 0.48),
            (0.48, 0.04, 0.48),
            (0.60, 0.20, 0.20),
            (0.20, 0.60, 0.20),
            (0.20, 0.20, 0.60),
        ];
        let mut max_poke = 0.0_f64;
        for &(w0, w1, w2) in &weights {
            let px = w0 * p0[0] + w1 * p1[0] + w2 * p2[0];
            let pz = w0 * p0[1] + w1 * p1[1] + w2 * p2[1];
            let py = w0 * y0 + w1 * y1 + w2 * y2;
            let bxy = game_xz_to_blender_xy([px, pz], origin);
            if let Some((sz, stag)) = collar_grid.raycast_down(bxy[0], bxy[1], 80.0) {
                let sy = sz + origin[1];
                let clearance = if stag == SurfaceTag::CurbRamp {
                    0.038
                } else if stag == SurfaceTag::Sidewalk {
                    0.022
                } else {
                    0.04
                };
                if (py - sy).abs() < 1.8 {
                    let poke = py - (sy - clearance);
                    if poke > max_poke {
                        max_poke = poke;
                    }
                }
            }
        }
        max_poke
    };

    // Exact reverse-check sample set from EVERY emitted `CurbRamp`, `Sidewalk`, `Gutter`,
    // `Asphalt`, `JunctionPad`, `BikeLane`, and `DrivewayApron` triangle in `street_buckets`:
    // keeps lot borders visually flush (-1.2 cm, ZERO dark back-of-sidewalk trench!) while
    // guaranteeing ZERO terrain_skirt triangles ever poke above ANY sidewalk, ramp, OR gutter!
    let mut walk_ramp_samples: Vec<(P2, f64, f64)> = Vec::new();
    for &(stag, clr, n_samp) in &[
        (SurfaceTag::CurbRamp, 0.038_f64, 10usize),
        (SurfaceTag::Sidewalk, 0.022_f64, 7usize),
        (SurfaceTag::Gutter, 0.045_f64, 7usize),
        (SurfaceTag::DrivewayApron, 0.038_f64, 7usize),
        (SurfaceTag::Asphalt, 0.055_f64, 4usize),
        (SurfaceTag::JunctionPad, 0.055_f64, 4usize),
        (SurfaceTag::BikeLane, 0.045_f64, 4usize),
    ] {
        if let Some(b) = street_buckets.get(&stag) {
            for tri in b.indices.chunks_exact(3) {
                let p0 = b.positions[tri[0] as usize];
                let p1 = b.positions[tri[1] as usize];
                let p2 = b.positions[tri[2] as usize];
                let g0 = [p0[0] as f64 + origin[0], p0[1] as f64 + origin[1], p0[2] as f64 + origin[2]];
                let g1 = [p1[0] as f64 + origin[0], p1[1] as f64 + origin[1], p1[2] as f64 + origin[2]];
                let g2 = [p2[0] as f64 + origin[0], p2[1] as f64 + origin[1], p2[2] as f64 + origin[2]];
                let c = [(g0[0] + g1[0] + g2[0]) / 3.0, (g0[1] + g1[1] + g2[1]) / 3.0, (g0[2] + g1[2] + g2[2]) / 3.0];
                let samp_pts: [[f64; 3]; 10] = [
                    c,
                    [g0[0] * 0.95 + c[0] * 0.05, g0[1] * 0.95 + c[1] * 0.05, g0[2] * 0.95 + c[2] * 0.05],
                    [g1[0] * 0.95 + c[0] * 0.05, g1[1] * 0.95 + c[1] * 0.05, g1[2] * 0.95 + c[2] * 0.05],
                    [g2[0] * 0.95 + c[0] * 0.05, g2[1] * 0.95 + c[1] * 0.05, g2[2] * 0.95 + c[2] * 0.05],
                    [0.5 * (g0[0] + g1[0]) * 0.95 + c[0] * 0.05, 0.5 * (g0[1] + g1[1]) * 0.95 + c[1] * 0.05, 0.5 * (g0[2] + g1[2]) * 0.95 + c[2] * 0.05],
                    [0.5 * (g1[0] + g2[0]) * 0.95 + c[0] * 0.05, 0.5 * (g1[1] + g2[1]) * 0.95 + c[1] * 0.05, 0.5 * (g1[2] + g2[2]) * 0.95 + c[2] * 0.05],
                    [0.5 * (g2[0] + g0[0]) * 0.95 + c[0] * 0.05, 0.5 * (g2[1] + g0[1]) * 0.95 + c[1] * 0.05, 0.5 * (g2[2] + g0[2]) * 0.95 + c[2] * 0.05],
                    [g0[0] * 0.55 + c[0] * 0.45, g0[1] * 0.55 + c[1] * 0.45, g0[2] * 0.55 + c[2] * 0.45],
                    [g1[0] * 0.55 + c[0] * 0.45, g1[1] * 0.55 + c[1] * 0.45, g1[2] * 0.55 + c[2] * 0.45],
                    [g2[0] * 0.55 + c[0] * 0.45, g2[1] * 0.55 + c[1] * 0.45, g2[2] * 0.55 + c[2] * 0.45],
                ];
                for sp in &samp_pts[..n_samp] {
                    walk_ramp_samples.push(([sp[0], sp[2]], sp[1], clr));
                }
            }
        }
    }
    let tri_bary_y_2d = |p: P2, a: P2, ya: f64, b: P2, yb: f64, c: P2, yc: f64| -> Option<f64> {
        let v0x = b[0] - a[0];
        let v0y = b[1] - a[1];
        let v1x = c[0] - a[0];
        let v1y = c[1] - a[1];
        let den = v0x * v1y - v1x * v0y;
        if den.abs() < 1e-12 {
            return None;
        }
        let dx = p[0] - a[0];
        let dy = p[1] - a[1];
        let u = (dx * v1y - dy * v1x) / den;
        let v = (v0x * dy - v0y * dx) / den;
        if u >= -3e-4 && v >= -3e-4 && (u + v) <= 1.0 + 3e-4 {
            Some(ya + u * (yb - ya) + v * (yc - ya))
        } else {
            None
        }
    };

    // Unified 1.5 m regular DEM grid covering the full 120 m disc (max horiz edge <= 2.12 m!):
    // smoothly welds to exact sidewalk back-edges over 3.5 m, grades steep hillsides cleanly
    // without folded vertical cliff cavities or sky-fins, and stays strictly depressed below
    // EVERY street/sidewalk/ramp/gutter triangle!
    let step_m = 1.5_f64;
    let half_n = (context_radius_m / step_m).ceil() as i32;
    let dim = (2 * half_n + 1) as usize;
    let mut grid_y = vec![0.0_f64; dim * dim];
    let mut grid_under_street = vec![false; dim * dim];
    let mut grid_near_walk = vec![false; dim * dim];
    for j in 0..dim {
        for i in 0..dim {
            let x = center[0] + (i as i32 - half_n) as f64 * step_m;
            let z = center[1] + (j as i32 - half_n) as f64 * step_m;
            let g = terrain_grid_fn_data.sample_ground(x, z) + world.heights.road_lift_m;
            let dem_y = g + world.heights.curb_height_m - world.heights.gutter_depth_m - 0.015;
            let bxy = game_xz_to_blender_xy([x, z], origin);
            // Ignore elevated viaduct/overpass decks (> 1.8 m above ground DEM) so the ground
            // terrain skirt stays smoothly on the ground under bridges instead of leaping into air!
            let direct_hit = collar_grid
                .raycast_down(bxy[0], bxy[1], 80.0)
                .filter(|&(sz, _)| (sz + origin[1] - g).abs() <= 1.8);
            grid_under_street[j * dim + i] = direct_hit.is_some();
            let mut best_walk_d = f64::INFINITY;
            let mut best_walk_y = f64::INFINITY;
            let mut best_road_d = f64::INFINITY;
            let mut best_road_y = f64::INFINITY;
            for oy in [-3.6_f64, -2.4, -1.2, 0.0, 1.2, 2.4, 3.6] {
                for ox in [-3.6_f64, -2.4, -1.2, 0.0, 1.2, 2.4, 3.6] {
                    let d = ox.hypot(oy);
                    if d > 3.8 {
                        continue;
                    }
                    if let Some((sz, stag)) = collar_grid.raycast_down(bxy[0] + ox, bxy[1] + oy, 80.0) {
                        let wy = sz + origin[1];
                        if (wy - g).abs() > 1.8 {
                            continue;
                        }
                        if matches!(
                            stag,
                            SurfaceTag::Sidewalk
                                | SurfaceTag::CurbTop
                                | SurfaceTag::CurbTopRed
                                | SurfaceTag::CurbRamp
                                | SurfaceTag::DrivewayApron
                                | SurfaceTag::Verge
                        ) {
                            if d < best_walk_d {
                                best_walk_d = d;
                                best_walk_y = wy;
                            }
                        } else if d < best_road_d {
                            best_road_d = d;
                            best_road_y = wy;
                        }
                    }
                }
            }
            let y = if let Some((sz, stag)) = direct_hit {
                let wy = sz + origin[1];
                if matches!(
                    stag,
                    SurfaceTag::Sidewalk
                        | SurfaceTag::CurbTop
                        | SurfaceTag::CurbTopRed
                        | SurfaceTag::DrivewayApron
                        | SurfaceTag::Verge
                ) {
                    wy - 0.035
                } else if stag == SurfaceTag::CurbRamp {
                    wy - 0.055
                } else {
                    wy - 0.22
                }
            } else if best_walk_y.is_finite() {
                if best_walk_d <= 1.8 {
                    grid_near_walk[j * dim + i] = true;
                }
                let t = (best_walk_d / 3.8).clamp(0.0, 1.0);
                let s = t * t * (3.0 - 2.0 * t);
                (1.0 - s) * (best_walk_y - 0.015) + s * dem_y
            } else if best_road_y.is_finite() {
                let t = (best_road_d / 3.8).clamp(0.0, 1.0);
                let s = t * t * (3.0 - 2.0 * t);
                (1.0 - s) * (best_road_y - 0.22) + s * dem_y
            } else {
                dem_y
            };
            grid_y[j * dim + i] = y;
        }
    }
    // 4-pass anchored Laplacian smoothing + 6-pass max-slope clamp (|dz| <= 1.15 * step_m) strictly
    // over off-street terrain vertices so steep cut/fill hillsides & raw LiDAR cliff spikes grade
    // smoothly with ZERO sheer vertical cliff cavities or trenches, keeping sidewalk back-edges flush!
    let grid_y_anchor = grid_y.clone();
    for _ in 0..4 {
        let prev_y = grid_y.clone();
        for j in 1..(dim - 1) {
            for i in 1..(dim - 1) {
                let idx = j * dim + i;
                if grid_under_street[idx] {
                    continue;
                }
                let anchor_w = if grid_near_walk[idx] { 2.5 } else { 0.8 };
                let mut sum = grid_y_anchor[idx] * anchor_w + prev_y[idx] * 1.5;
                let mut w = anchor_w + 1.5;
                for (ni, nj) in [(i - 1, j), (i + 1, j), (i, j - 1), (i, j + 1)] {
                    let nidx = nj * dim + ni;
                    if !grid_under_street[nidx] {
                        sum += prev_y[nidx];
                        w += 1.0;
                    }
                }
                grid_y[idx] = sum / w;
            }
        }
    }
    let max_cell_dz = step_m * 1.10; // <= 1.65 m per 1.5 m edge -> guaranteed < 2.2 m cell dz
    for _ in 0..8 {
        let prev_y = grid_y.clone();
        let mut changed = false;
        for j in 1..(dim - 1) {
            for i in 1..(dim - 1) {
                let idx = j * dim + i;
                if grid_under_street[idx] {
                    continue;
                }
                let mut lo = f64::NEG_INFINITY;
                let mut hi = f64::INFINITY;
                for (ni, nj) in [(i - 1, j), (i + 1, j), (i, j - 1), (i, j + 1)] {
                    let ny = prev_y[nj * dim + ni];
                    lo = lo.max(ny - max_cell_dz);
                    hi = hi.min(ny + max_cell_dz);
                }
                if lo <= hi {
                    let ny = prev_y[idx].clamp(lo, hi);
                    if (ny - prev_y[idx]).abs() > 1e-4 {
                        grid_y[idx] = ny;
                        changed = true;
                    }
                } else {
                    let ny = 0.5 * (lo + hi);
                    if (ny - prev_y[idx]).abs() > 1e-4 {
                        grid_y[idx] = ny;
                        changed = true;
                    }
                }
            }
        }
        if !changed {
            break;
        }
    }
    // Watertight Part B relaxation: accumulate MAX drop per vertex per pass (never summing 80
    // samples onto one vertex into a 30 m sinkhole!), tilting under-street vertices first (capped
    // to <= 0.75 m below pre-relax height) before gently lowering exterior lot vertices on passes 4..7.
    let g_xz = |ii: usize, jj: usize| -> P2 {
        [
            center[0] + (ii as i32 - half_n) as f64 * step_m,
            center[1] + (jj as i32 - half_n) as f64 * step_m,
        ]
    };
    let grid_y_pre_relax = grid_y.clone();
    let record_part_b_drop = |a: usize, b: usize, c: usize, poke: f64, allow_outside: bool, gy: &[f64], max_drop: &mut [f64]| {
        let under = [grid_under_street[a], grid_under_street[b], grid_under_street[c]];
        if !allow_outside && (under[0] || under[1] || under[2]) {
            let d = (poke * 1.15 + 0.004).min(0.35);
            for (&vi, &is_u) in [a, b, c].iter().zip(under.iter()) {
                if is_u {
                    let room = (gy[vi] - (grid_y_pre_relax[vi] - 0.75)).max(0.0);
                    let eff = d.min(room);
                    if eff > max_drop[vi] {
                        max_drop[vi] = eff;
                    }
                }
            }
        } else {
            let d = poke + 0.004;
            for vi in [a, b, c] {
                if d > max_drop[vi] {
                    max_drop[vi] = d;
                }
            }
        }
    };
    for pass in 0..10 {
        let mut max_drop = vec![0.0_f64; dim * dim];
        let allow_out = pass >= 4;
        for j in 0..dim - 1 {
            for i in 0..dim - 1 {
                let cx_q = (i as i32 - half_n) as f64 * step_m + step_m * 0.5;
                let cz_q = (j as i32 - half_n) as f64 * step_m + step_m * 0.5;
                if cx_q.hypot(cz_q) > context_radius_m + 1.0 {
                    continue;
                }
                let id00 = j * dim + i;
                let id10 = j * dim + (i + 1);
                let id11 = (j + 1) * dim + (i + 1);
                let id01 = (j + 1) * dim + i;
                for (a, b, c) in [(id00, id01, id11), (id00, id11, id10)] {
                    let pa = g_xz(a % dim, a / dim);
                    let pb = g_xz(b % dim, b / dim);
                    let pc = g_xz(c % dim, c / dim);
                    let poke = tri_max_poke_above_street(pa, grid_y[a], pb, grid_y[b], pc, grid_y[c]);
                    if poke > 1e-4 {
                        record_part_b_drop(a, b, c, poke, allow_out, &grid_y, &mut max_drop);
                    }
                }
            }
        }
        let mut changed = false;
        for idx in 0..grid_y.len() {
            if max_drop[idx] > 1e-6 {
                grid_y[idx] -= max_drop[idx];
                changed = true;
            }
        }
        if !changed && allow_out {
            break;
        }
    }
    // Exact O(1) reverse check: verify EVERY Sidewalk, CurbRamp, Gutter, Asphalt, JunctionPad,
    // BikeLane, and DrivewayApron sample against its exact Part B cell triangle!
    for pass in 0..10 {
        let mut max_drop = vec![0.0_f64; dim * dim];
        let allow_out = pass >= 4;
        for &(sp, sy, clr) in &walk_ramp_samples {
            let fi = ((sp[0] - center[0]) / step_m + half_n as f64).floor() as isize;
            let fj = ((sp[1] - center[1]) / step_m + half_n as f64).floor() as isize;
            for dj in -1..=1isize {
                let jj = fj + dj;
                if jj < 0 || jj >= (dim as isize - 1) {
                    continue;
                }
                for di in -1..=1isize {
                    let ii = fi + di;
                    if ii < 0 || ii >= (dim as isize - 1) {
                        continue;
                    }
                    let (i, j) = (ii as usize, jj as usize);
                    let id00 = j * dim + i;
                    let id10 = j * dim + (i + 1);
                    let id11 = (j + 1) * dim + (i + 1);
                    let id01 = (j + 1) * dim + i;
                    for (a, b, c) in [(id00, id01, id11), (id00, id11, id10)] {
                        let pa = g_xz(a % dim, a / dim);
                        let pb = g_xz(b % dim, b / dim);
                        let pc = g_xz(c % dim, c / dim);
                        if let Some(ysk) = tri_bary_y_2d(sp, pa, grid_y[a], pb, grid_y[b], pc, grid_y[c]) {
                            if (ysk - sy).abs() < 1.8 {
                                let poke = ysk - (sy - clr);
                                if poke > 1e-4 {
                                    record_part_b_drop(a, b, c, poke, allow_out, &grid_y, &mut max_drop);
                                }
                            }
                        }
                    }
                }
            }
        }
        let mut changed = false;
        for idx in 0..grid_y.len() {
            if max_drop[idx] > 1e-6 {
                grid_y[idx] -= max_drop[idx];
                changed = true;
            }
        }
        if !changed && allow_out {
            break;
        }
    }
    trail_shoulder::fit(trail_shoulder::Grid {
        dim, step_m, datum:origin[1], y:&mut grid_y, occupied:&grid_under_street
    }, &trails.triangles, &street_buckets, &context_buckets);
    // Post-relaxation downward cliff-cap across ALL terrain vertices (strictly monotonic downward,
    // so under-street vertices can NEVER move up into any road/sidewalk, while stacked hillside
    // terraces never leave sheer > 1.85 m vertical skirt walls between upper and lower roads!).
    let cliff_cap_ortho = step_m * 0.68; // <= 1.02 m per 1.5 m orthogonal edge
    let cliff_cap_diag = 1.85; // <= 1.85 m across quad diagonal (< 2.20 m gate!)
    for _ in 0..48 {
        let mut changed = false;
        for j in 1..(dim - 1) {
            for i in 1..(dim - 1) {
                let idx = j * dim + i;
                let min_ortho = grid_y[j * dim + (i - 1)]
                    .min(grid_y[j * dim + (i + 1)])
                    .min(grid_y[(j - 1) * dim + i])
                    .min(grid_y[(j + 1) * dim + i]);
                let min_diag = grid_y[(j - 1) * dim + (i - 1)]
                    .min(grid_y[(j + 1) * dim + (i + 1)]);
                let cap_y = (min_ortho + cliff_cap_ortho).min(min_diag + cliff_cap_diag);
                if grid_y[idx] > cap_y + 1e-4 {
                    grid_y[idx] = cap_y;
                    changed = true;
                }
            }
        }
        if !changed {
            break;
        }
    }
    // Exact piecewise-linear height lookup matching Part B's emitted triangulation
    let eval_part_b_y = |p: P2| -> f64 {
        let fx = (p[0] - center[0]) / step_m + half_n as f64;
        let fz = (p[1] - center[1]) / step_m + half_n as f64;
        let i = (fx.floor() as isize).clamp(0, dim as isize - 2) as usize;
        let j = (fz.floor() as isize).clamp(0, dim as isize - 2) as usize;
        let u = (fx - i as f64).clamp(0.0, 1.0);
        let v = (fz - j as f64).clamp(0.0, 1.0);
        let y00 = grid_y[j * dim + i];
        let y10 = grid_y[j * dim + (i + 1)];
        let y11 = grid_y[(j + 1) * dim + (i + 1)];
        let y01 = grid_y[(j + 1) * dim + i];
        // Diagonal splits quad along (0,0)-(1,1): (00,01,11) has v >= u; (00,11,10) has u > v
        if v >= u {
            y00 + u * (y11 - y01) + v * (y01 - y00)
        } else {
            y00 + u * (y10 - y00) + v * (y11 - y10)
        }
    };
    for j in 0..dim - 1 {
        for i in 0..dim - 1 {
            let cx_q = (i as i32 - half_n) as f64 * step_m + step_m * 0.5;
            let cz_q = (j as i32 - half_n) as f64 * step_m + step_m * 0.5;
            if cx_q.hypot(cz_q) > context_radius_m + 1.0 {
                continue;
            }
            let pt = |ii: usize, jj: usize| -> [f32; 3] {
                let lx = ((ii as i32 - half_n) as f64 * step_m) as f32;
                let lz = ((jj as i32 - half_n) as f64 * step_m) as f32;
                let ly = (grid_y[jj * dim + ii] - origin[1]) as f32;
                [lx, ly, lz]
            };
            let p00 = pt(i, j);
            let p10 = pt(i + 1, j);
            let p11 = pt(i + 1, j + 1);
            let p01 = pt(i, j + 1);
            if lot_grade::cut_cell(&collar_grid, [p00,p01,p11,p10], |p| eval_part_b_y([origin[0]+p[0],origin[2]-p[1]])-origin[1], &mut terrain_bucket, sk_col) {
                continue;
            }
            let u00 = [p00[0], p00[2]];
            let u10 = [p10[0], p10[2]];
            let u11 = [p11[0], p11[2]];
            let u01 = [p01[0], p01[2]];
            let n1 = n_tri_up(p00, p01, p11);
            let n2 = n_tri_up(p00, p11, p10);
            terrain_bucket.push_tri([p00, p01, p11], [n1; 3], [u00, u01, u11], [sk_col; 3], None);
            terrain_bucket.push_tri([p00, p11, p10], [n2; 3], [u00, u11, u10], [sk_col; 3], None);
        }
    }

    // Tie the *emitted* exposed boundary of every sidewalk and free-standing
    // path to the corresponding terrain grid. The theoretical block perimeter
    // misses trails, ramps and clipped edges. Never skirt across a road.
    {
        let mut boundary = BTreeMap::new();
        let quant = |v: [f32; 3]| v.map(|x| (x * 1000.0).round() as i32);
        let core = street_buckets.get(&SurfaceTag::Sidewalk);
        let halo = context_buckets.get(&SurfaceTag::Sidewalk);
        // Include the context boundary of natural trails. Count shared
        // core/context edges once per side so that interior cuts cancel.
        let exposed: std::collections::BTreeSet<_> = trails.triangles.get("halo_sidewalk")
            .into_iter().flat_map(|groups| groups.iter())
            .filter(|(kind,_)| matches!(**kind,"compacted"|"gravel"))
            .flat_map(|(_,ids)|ids.iter().copied()).collect();
        for (is_halo,walk) in [(false,core),(true,halo)] {
          let Some(walk)=walk else { continue };
          for (ti,t) in walk.indices.chunks_exact(3).enumerate() {
            if is_halo && !exposed.contains(&ti) {continue;}
            for k in 0..3 {
                let a = walk.positions[t[k] as usize];
                let b = walk.positions[t[(k + 1) % 3] as usize];
                let c = walk.positions[t[(k + 2) % 3] as usize];
                let mut key = [quant(a),quant(b)];
                key.sort();
                boundary.entry(key).and_modify(|v| *v = None).or_insert(Some((a,b,c)));
            }
          }
        }
        for (a,b,c) in boundary.into_values().flatten() {
            let d = Vec3::from_array(b) - Vec3::from_array(a);
            let len = d.x.hypot(d.z);
            if len < 0.002 {continue;}
            let mut n = Vec3::new(-d.z/len,0.0,d.x/len);
            if n.dot(Vec3::from_array(c)-Vec3::from_array(a)) > 0.0 { n = -n; }
            let steps = (len / 0.65).ceil() as usize;
            let at = |i| Vec3::from_array(a) + d * (i as f32 / steps as f32);
            let foot = |p: Vec3| {
                let y = eval_part_b_y([origin[0]+p.x as f64,origin[2]+p.z as f64])-origin[1];
                Vec3::new(p.x, (y as f32 - 0.10).min(p.y-0.04), p.z)
            };
            for i in 0..steps {
                let p=at(i);
                let q=at(i+1);
                let probe = (p+q)*0.5 + n*0.02;
                if collar_grid.raycast_down(probe.x as f64,-(probe.z as f64),probe.y as f64 + 0.3).is_some() {continue;}
                let r=foot(q);
                let s=foot(p);
                let w=len/steps as f32;
                let u=[[0.,0.],[w,0.],[w,q.y-r.y],[0.,p.y-s.y]];
                for mut tri in [[0,1,2],[0,2,3]] {
                    if d.cross(r-p).dot(n)<0.0 { tri.swap(1,2); }
                    terrain_bucket.push_tri(tri.map(|k| [p,q,r,s][k].to_array()),[n.to_array();3],tri.map(|k|u[k]),[sk_col;3],None);
                }
            }
        }
    }
    let halo_surfaces:Vec<_>=context_buckets.into_values().filter(|m|!m.indices.is_empty()).collect();
    let context_triangles:usize=halo_surfaces.iter().map(|m|m.tri_count()).sum();
    if context_triangles>0 {
        write_glb(&args.out_dir.join("horizon.glb"), &halo_surfaces)?;
    }
    drop(halo_surfaces);
    // Collect prop post obstacles BEFORE planning the walk so the pedestrian steers cleanly
    // around every sign post, signal pole, street lamp, and tree trunk (0 capsule snags!).
    let mut prop_obstacles: Vec<([f64; 2], f64)> = Vec::new();
    if observations.inventory_version.is_some() {
        // Plan against the same supports the scenery builder emits. Speed
        // signs borne by an existing mast do not have a second post.
        for support in &observations.posts {
            if !support.plates.iter().any(|p| p["support"] == "OVERHEAD MAST ARM") {
                prop_obstacles.push((game_xz_to_blender_xy(support.point,origin),0.08));
            }
        }
    } else {
        for s in &world.contract.signs {
            let pxz = [s.pos_3d[0], s.pos_3d[2]];
            if dist(pxz, center) <= args.radius_m {
                prop_obstacles.push((game_xz_to_blender_xy(pxz, origin), 0.08));
            }
        }
    }
    for sh in &world.contract.signal_heads {
        let pxz = [sh.pole_pos_3d[0], sh.pole_pos_3d[2]];
        if dist(pxz, center) <= args.radius_m {
            prop_obstacles.push((game_xz_to_blender_xy(pxz, origin), 0.14));
        }
    }
    for lp in &raw_lamps {
        prop_obstacles.push((game_xz_to_blender_xy(*lp, origin), 0.12));
    }
    if !raw_trees.is_empty() {
        for (pxz, _, tr, _, _) in &raw_trees {
            if dist(*pxz, center) <= args.radius_m {
                prop_obstacles.push((game_xz_to_blender_xy(*pxz, origin), (*tr).clamp(0.10, 0.35)));
            }
        }
    } else {
        for tr in &world.access.trees {
            if dist(tr.pos, center) <= args.radius_m {
                prop_obstacles.push((game_xz_to_blender_xy(tr.pos, origin), 0.18));
            }
        }
    }
    let planned_walk = plan_60s_walk(&world, &clean_grid, origin, &buildings, &prop_obstacles)?;

    // 5. If this is the isolated canary export, apply the post-export defect NOW (never touching real builder!)
    let canary_record = if let Some(ref defect_kind) = args.canary_defect {
        Some(apply_isolated_canary_defect(
            defect_kind,
            &planned_walk,
            &mut street_buckets,
            &mut terrain_bucket,
        )?)
    } else {
        None
    };

    // 6. Rebuild final raycast grids on the ACTUAL exported street.glb + terrain_skirt.glb!
    let final_street_grid = build_walk_grid(&street_buckets);
    let final_terrain_grid = {
        let mut tris = Vec::new();
        for tri in terrain_bucket.indices.chunks_exact(3) {
            let p = [tri[0], tri[1], tri[2]].map(|vi| {
                let v = terrain_bucket.positions[vi as usize];
                [v[0] as f64, -(v[2] as f64), v[1] as f64]
            });
            let min_xy = [
                p[0][0].min(p[1][0]).min(p[2][0]),
                p[0][1].min(p[1][1]).min(p[2][1]),
            ];
            let max_xy = [
                p[0][0].max(p[1][0]).max(p[2][0]),
                p[0][1].max(p[1][1]).max(p[2][1]),
            ];
            tris.push(WalkTri {
                v: p,
                tag: SurfaceTag::Verge,
                min_xy,
                max_xy,
            });
        }
        SpatialTriGrid::build(tris, 2.0)
    };

    // 7. Build buildings_proxy.glb + buildings.json
    let mut bldg_buckets: Vec<GlbMeshBucket> = Vec::new();
    let mut bldgs_json: Vec<serde_json::Value> = Vec::new();
    for b in &buildings {
        let mut min_g = f64::INFINITY;
        for &p in &b.ring_game {
            let g = terrain_grid_fn_data.sample_ground(p[0], p[1]);
            min_g = min_g.min(g);
        }
        let base_y_game = min_g + world.heights.road_lift_m - 2.0;
        let front_walk_y_game = building_grade(b);
        let top_y_game = front_walk_y_game + b.height_m;

        let mut bucket = GlbMeshBucket::new(
            format!("bldg_{}", b.id),
            "mat_building_proxy".into(),
            [176, 174, 170],
            false,
        );
        append_building_box(&mut bucket, &b.ring_game, base_y_game, top_y_game, origin);
        if bucket.tri_count() == 0 {
            continue;
        }
        bldg_buckets.push(bucket);

        let footprint_xy: Vec<[f64; 2]> = b
            .ring_game
            .iter()
            .map(|&p| game_xz_to_blender_xy(p, origin))
            .collect();
        let is_start = planned_walk
            .doorway_building_id
            .as_deref()
            .is_some_and(|id| id == b.id);
        let doorway_val = if is_start {
            let dz = final_street_grid
                .raycast_down(planned_walk.doorway_xy[0], planned_walk.doorway_xy[1], 40.0)
                .map(|(z, _)| z)
                .unwrap_or(front_walk_y_game - origin[1]);
            serde_json::json!({
                "pos_xyz": [planned_walk.doorway_xy[0], planned_walk.doorway_xy[1], dz],
                "outward_xy": planned_walk.doorway_out_xy,
                "is_walk_start": true
            })
        } else {
            serde_json::Value::Null
        };

        bldgs_json.push(serde_json::json!({
            "id": b.id,
            "footprint_xy": footprint_xy,
            "base_z_m": front_walk_y_game - origin[1],
            "height_m": b.height_m,
            "height_status": b.height_status,
            "floors": b.floors,
            "floors_status": b.floors_status,
            "use_type": b.use_type,
            "approaches": extension.entrances.get(&b.id),
            "doorway": doorway_val
        }));
    }

    // 8. Build props_proxy.glb + props.json (signs, signals, lamps, trees + parking bays)
    let mut prop_sign_b = GlbMeshBucket::new("props_signs".into(), "mat_prop_sign".into(), [120, 128, 138], false);
    let mut prop_sig_b = GlbMeshBucket::new("props_signals".into(), "mat_prop_signal".into(), [96, 102, 110], false);
    let mut prop_lamp_b = GlbMeshBucket::new("props_lamps".into(), "mat_prop_lamp".into(), [112, 118, 124], false);
    let mut prop_tree_b = GlbMeshBucket::new("props_trees".into(), "mat_prop_tree".into(), [116, 106, 94], false);
    let mut props_json: Vec<serde_json::Value> = Vec::new();

    let ground_prop_z = |p_xz: P2| -> f64 {
        let bxy = game_xz_to_blender_xy(p_xz, origin);
        final_street_grid
            .raycast_down(bxy[0], bxy[1], 50.0)
            .map(|(z, _)| z)
            .or_else(|| final_terrain_grid.raycast_down(bxy[0], bxy[1], 50.0).map(|(z, _)| z))
            .unwrap_or(
                terrain_grid_fn_data.sample_ground(p_xz[0], p_xz[1]) + world.heights.road_lift_m
                    - origin[1],
            )
    };

    // Strict sidewalk furniture-zone validator/snapper for EVERY exported prop (signs, signals,
    // street lamps, and survey/rulebook trees): guarantees ZERO props in roadway/gutter/bike-lane,
    // ZERO props inside building footprints, ZERO props in crosswalk/ramp mouths, and ZERO walk snags!
    let cw_zones_exp: Vec<(&[P2], [P2; 2], (P2, P2))> = world
        .contract
        .pedestrian_graph
        .crosswalks
        .iter()
        .filter(|cw| cw.level_id == 0 && cw.polygon_2d.len() >= 3)
        .map(|cw| {
            (
                cw.polygon_2d.as_slice(),
                cw.center_line,
                eo_streetscape::geom2d::bbox(&cw.polygon_2d),
            )
        })
        .collect();
    let ramp_zones_exp: Vec<(&[P2], P2, (P2, P2))> = world
        .contract
        .pedestrian_graph
        .curb_ramps
        .iter()
        .filter(|r| r.level_id == 0 && r.polygon.len() >= 3)
        .map(|r| (r.polygon.as_slice(), r.kerb_point, eo_streetscape::geom2d::bbox(&r.polygon)))
        .collect();
    let bldg_bbs_exp: Vec<((P2, P2), &[P2])> = buildings
        .iter()
        .map(|b| (eo_streetscape::geom2d::bbox(&b.ring_game), b.ring_game.as_slice()))
        .collect();
    let walk_pts_dense: Vec<[f64; 2]> = {
        let mut pts = Vec::new();
        for w in planned_walk.waypoints_xy.windows(2) {
            let l = (w[1][0] - w[0][0]).hypot(w[1][1] - w[0][1]);
            let st = (l / 0.35).ceil().max(1.0) as usize;
            for k in 0..=st {
                let u = k as f64 / st as f64;
                pts.push([w[0][0] + (w[1][0] - w[0][0]) * u, w[0][1] + (w[1][1] - w[0][1]) * u]);
            }
        }
        pts
    };
    // Exact walked crosswalk throat points (both marked AND unmarked CVC §275 crossings!) so
    // furniture-zone props stay >= 1.50 m clear of BOTH departure and arrival throats!
    let walk_cw_throats_xy: [[f64; 2]; 2] = {
        let mut cum_w = vec![0.0_f64];
        for w in planned_walk.waypoints_xy.windows(2) {
            cum_w.push(cum_w.last().unwrap() + (w[1][0] - w[0][0]).hypot(w[1][1] - w[0][1]));
        }
        let (ta, _) = sample_polyline_2d(&planned_walk.waypoints_xy, &cum_w, planned_walk.crosswalk_start_s);
        let (tb, _) = sample_polyline_2d(&planned_walk.waypoints_xy, &cum_w, planned_walk.crosswalk_end_s);
        [ta, tb]
    };

    let is_valid_prop_xz = |p_xz: P2, prop_r: f64, min_cw_clear: f64| -> Option<(f64, [f64; 2])> {
        let bxy = game_xz_to_blender_xy(p_xz, origin);
        let (cz, ctag) = final_street_grid.raycast_down(bxy[0], bxy[1], 50.0)?;
        if !matches!(ctag, SurfaceTag::Sidewalk | SurfaceTag::Verge) {
            return None;
        }
        // Check full 8-point clearance ring (prop_r + 0.42 m) stays strictly on Sidewalk/Verge
        // (never encroaching into gutter, asphalt, curb face, curb ramp, or driveway throat!)
        let ring_r = prop_r + 0.42;
        for k in 0..8 {
            let a = (k as f64) * PI * 0.25;
            let qx = bxy[0] + ring_r * a.cos();
            let qy = bxy[1] + ring_r * a.sin();
            if let Some((_, qtag)) = final_street_grid.raycast_down(qx, qy, cz + 0.65) {
                if !matches!(qtag, SurfaceTag::Sidewalk | SurfaceTag::Verge) {
                    return None;
                }
            }
        }
        // Strictly outside every building footprint (+ prop_r + 0.35 m)
        let pbb = (p_xz, p_xz);
        let bpad = prop_r + 0.35;
        for &(bbb, bring) in &bldg_bbs_exp {
            if !eo_streetscape::geom2d::bboxes_overlap(pbb, bbb, bpad + 0.1) {
                continue;
            }
            if point_in_polygon(p_xz, bring)
                || eo_streetscape::geom2d::distance_to_ring_boundary(p_xz, bring) < bpad
            {
                return None;
            }
        }
        // Strictly clear of every crosswalk & curb ramp mouth (>= min_cw_clear)
        for &(cwpoly, cl, cwbb) in &cw_zones_exp {
            if !eo_streetscape::geom2d::bboxes_overlap(pbb, cwbb, min_cw_clear + 0.2) {
                continue;
            }
            if point_in_polygon(p_xz, cwpoly)
                || eo_streetscape::geom2d::distance_to_ring_boundary(p_xz, cwpoly) < min_cw_clear
                || dist(p_xz, cl[0]) < min_cw_clear
                || dist(p_xz, cl[1]) < min_cw_clear
            {
                return None;
            }
        }
        for &(rpoly, kpt, rbb) in &ramp_zones_exp {
            if !eo_streetscape::geom2d::bboxes_overlap(pbb, rbb, min_cw_clear + 0.2) {
                continue;
            }
            if point_in_polygon(p_xz, rpoly)
                || eo_streetscape::geom2d::distance_to_ring_boundary(p_xz, rpoly) < (min_cw_clear * 0.85)
                || dist(p_xz, kpt) < min_cw_clear
            {
                return None;
            }
        }
        // Strictly clear of BOTH walked crosswalk throats (>= 1.50 m, marked or unmarked CVC §275!)
        if walk_cw_throats_xy
            .iter()
            .any(|&tp| (tp[0] - bxy[0]).hypot(tp[1] - bxy[1]) < min_cw_clear.max(1.50))
        {
            return None;
        }
        // Strictly clear of the camera walk centerline (0 capsule snags!)
        let min_walk_d = prop_r + 0.48;
        if walk_pts_dense
            .iter()
            .any(|&wp| (wp[0] - bxy[0]).hypot(wp[1] - bxy[1]) < min_walk_d)
        {
            return None;
        }
        Some((cz, bxy))
    };

    let validate_or_snap_prop = |raw_xz: P2, prop_r: f64, min_cw_clear: f64| -> Option<(P2, f64, [f64; 2])> {
        if let Some((z, bxy)) = is_valid_prop_xz(raw_xz, prop_r, min_cw_clear) {
            return Some((raw_xz, z, bxy));
        }
        for &rad in &[0.35_f64, 0.65, 1.0, 1.45, 2.0, 2.7, 3.5] {
            for k in 0..16 {
                let a = (k as f64) * std::f64::consts::TAU / 16.0;
                let cand = [raw_xz[0] + rad * a.cos(), raw_xz[1] + rad * a.sin()];
                if let Some((z, bxy)) = is_valid_prop_xz(cand, prop_r, min_cw_clear) {
                    return Some((cand, z, bxy));
                }
            }
        }
        None
    };

    let crossing_seats = crossing_support::load(
        args.observations.as_deref(), &observations, &world.contract, origin, &final_street_grid,
        &collar_grid, args.radius_m, context_radius_m,
    )?;
    // Do not double place procedural sign posts on a surveyed block.
    // The traffic contract stays available for comparison.
    if observations.inventory_version.is_some() {
        let halo_supports = halo_support::load(
            args.observations.as_deref(), &observations.posts, &observations.survey_signs, origin,
        )?;
        for p in &observations.posts {
            let bxy=game_xz_to_blender_xy(p.point, origin);
            let (bz,tag) = if let Some(&surface) = crossing_seats.signs.get(&p.id) {
                if halo_supports.contains_key(&p.id) {bail!("two support records for {}",p.id);}
                surface
            } else if let Some(seat) = halo_supports.get(&p.id) {
                halo_support::grounded(
                    seat, bxy, &final_street_grid, &collar_grid, args.radius_m, context_radius_m,
                ).with_context(||format!("invalid halo support under {}",p.id))?
            } else {
                final_street_grid.raycast_down(bxy[0], bxy[1], 80.0)
                    .with_context(||format!("no support under {}",p.id))?
            };
            if !matches!(tag,SurfaceTag::Sidewalk|SurfaceTag::Verge|SurfaceTag::Plaza) {
                bail!("invalid support under {}: {:?}",p.id,tag);
            }
            let base=[bxy[0] as f32, bz as f32, -bxy[1] as f32];
            let overhead = p.plates[0]["support"] == "OVERHEAD MAST ARM";
            if !overhead && p.ped_attachment.is_none() {
                append_cylinder_post(&mut prop_sign_b,base,0.034,p.height_m as f32,8,[120,128,138,255]);
            }
            let mut first=None;
            for plate in &p.plates {
                let [fx,fy]:[f64;2]=serde_json::from_value(plate["face"].clone())?;
                let [w,h]:[f64;2]=serde_json::from_value(plate["size"].clone())?;
                let z=plate["center_m"].as_f64().context("unmounted plate")?;
                first.get_or_insert((fy.atan2(fx),[w,h]));
                if overhead { continue; }
                let offset=p.ped_attachment.as_ref().map_or(0.05, |a|a.face_offset_m);
                append_oriented_box(
                    &mut prop_sign_b,
                    [base[0]+(offset*fx) as f32,base[1]+z as f32,base[2]-(offset*fy) as f32],
                    [0.01,(h*0.5) as f32,(w*0.5) as f32],(-fy).atan2(fx) as f32,[148,152,158,255],
                );
            }
            let (yaw,size)=first.context("empty support")?;
            props_json.push(serde_json::json!({
                "id":p.id,"kind":"sign","subtype":p.plates[0]["category"],
                "pos_xyz":[bxy[0],bxy[1],bz],"yaw_rad":yaw,"height_m":p.height_m,
                "radius_m":0.034,"arm_length_m":0.0,"plate_size_m":size,"plates":p.panels(&observations.survey_signs)?,
                "source_xz":p.anchor,"placed_xz":p.point,"offset_m":p.offset_m,
                "measurement_status":"recorded_plate_inferred_support"
            }));
            if let Some(a)=&p.ped_attachment {
                let r=props_json.last_mut().unwrap();
                r["ped_attachment"]=serde_json::to_value(a)?;
                r["radius_m"]=serde_json::json!(crossing_support::PED_RADIUS);
            }
        }
    } else {
    for (i, s) in world.contract.signs.iter().enumerate() {
        let raw_xz = [s.pos_3d[0], s.pos_3d[2]];
        if dist(raw_xz, center) > args.radius_m {
            continue;
        }
        let Some((_, bz, bxy)) = validate_or_snap_prop(raw_xz, 0.04, 1.35) else {
            continue;
        };
        let post_h = (s.bottom_height_m + s.plate_height_m * 0.5).clamp(2.2, 3.6);
        let gltf_base = [bxy[0] as f32, bz as f32, -(bxy[1] as f32)];
        append_cylinder_post(&mut prop_sign_b, gltf_base, 0.04, post_h as f32, 8, [120, 128, 138, 255]);
        append_oriented_box(
            &mut prop_sign_b,
            [gltf_base[0], gltf_base[1] + (s.bottom_height_m + s.plate_height_m * 0.5) as f32, gltf_base[2]],
            [0.02, (s.plate_height_m * 0.5) as f32, (s.plate_width_m * 0.5) as f32],
            s.face_yaw_rad as f32,
            [148, 152, 158, 255],
        );
        props_json.push(serde_json::json!({
            "id": format!("sign_{i}"),
            "kind": "sign",
            "subtype": format!("{:?}", s.kind),
            "pos_xyz": [bxy[0], bxy[1], bz],
            "yaw_rad": -s.face_yaw_rad,
            "height_m": post_h,
            "radius_m": 0.04,
            "arm_length_m": 0.0,
            "plate_size_m": [s.plate_width_m, s.plate_height_m],
            "measurement_status": "rulebook_unfinished"
        }));
    }

    }
    // A curb snap moves the support, but the contract retains the heads' original
    // lane positions. Recover the rigid arm axis from those two head positions
    // and their offsets, independently of how far the post was moved.
    // A countdown cannot be placed through another post or a tree trunk.
    // Reserve the full blade widths as well as the shafts. Project surveyed
    // and generated furniture through the same foot/curb clearance filter.
    let mut walk_keepout = Vec::<(P2,f64)>::new();
    for support in &observations.posts {
        if support.plates[0]["support"]=="OVERHEAD MAST ARM" || support.ped_attachment.is_some() {continue;}
        let width = support.plates.iter().filter_map(|p|p["size"][0].as_f64()).fold(0.,f64::max);
        walk_keepout.push((game_xz_to_blender_xy(support.point,origin),0.5*width + 0.086));
    }
    for &p in &raw_lamps {
        if dist(p,center)<=args.radius_m {
            if let Some((_,_,xy))=validate_or_snap_prop(p,0.09,1.35) {walk_keepout.push((xy,0.10));}
        }
    }
    let mut has_trees=false;
    for &(p,_,r,_,_) in &raw_trees {
        if dist(p,center)<=args.radius_m {
            let radius=r.clamp(0.10,0.35);
            if let Some((_,_,xy))=validate_or_snap_prop(p,radius,1.50) {
                walk_keepout.push((xy,radius));
                has_trees=true;
            }
        }
    }
    if !has_trees {
        for tree in &world.access.trees {
            if dist(tree.pos,center)<=args.radius_m {
                if let Some((_,_,xy))=validate_or_snap_prop(tree.pos,0.16,1.50) {walk_keepout.push((xy,0.16));}
            }
        }
    }
    let rulebook = Rulebook::bundled(&world.contract.rulebook_id)?;
    mast_fit::fit(&mut world.contract.signal_heads, origin, &walk_pts_dense, &rulebook, &final_street_grid,
        &walk_keepout, &is_valid_prop_xz)?;
    save("contract.json",serde_json::to_vec(&world.contract)?)?;
    let ped_kind=eo_data::street_contract::SignalHeadKind::PedCountdown;
    for head in &world.contract.signal_heads {
        let p=[head.pole_pos_3d[0],head.pole_pos_3d[2]];
        if head.kind!=ped_kind && dist(p,center)<=args.radius_m {
            if let Some((_,_,xy))=validate_or_snap_prop(p,0.11,1.50) {walk_keepout.push((xy,0.3));}
        }
    }
    let mut drawn_posts = std::collections::BTreeSet::new();
    for (i, sh) in world.contract.signal_heads.iter().enumerate() {
        let raw_xz = [sh.pole_pos_3d[0], sh.pole_pos_3d[2]];
        let surveyed=crossing_seats.signals.get(&i);
        let (mut bz,mut bxy)=if let Some(&support)=surveyed {
            if dist(game_xz_to_blender_xy(raw_xz,origin),support.1)>0.0001 {bail!("moved registered pole {i}");}
            if dist(raw_xz, center) <= args.radius_m {
                let (h, xy) = is_valid_prop_xz(raw_xz,0.11,1.50)
                    .with_context(||format!("blocked registered signal {i}"))?;
                if (support.0-h).abs() > 0.0001 || dist(xy,support.1) > 0.0001 {
                    bail!("wrong seat on registered signal {i}");
                }
            }
            support
        } else {
            if dist(raw_xz, center) > args.radius_m {continue;}
            let Some((_, z, xy)) = validate_or_snap_prop(raw_xz, 0.11, 1.50) else {continue;};
            (z,xy)
        };
        let mut crosswalk_id = None;
        if sh.kind == ped_kind {
            let band=world.contract.pedestrian_graph.crosswalks.iter().find(|c|
                eo_streetscape::contract::pedestrian_display(sh.id,c.id)).context("unassigned pedestrian signal")?;
            crosswalk_id=Some(band.id);
            let [a,b]=band.center_line.map(|p|game_xz_to_blender_xy(p,origin));
            let (near,far)=if dist(bxy,a)<=dist(bxy,b) {(a,b)} else {(b,a)};
            let clear=|at:P2| dist(at,near)<dist(at,far) && walk_keepout.iter()
                .all(|&(xy,r)|dist(at,xy)>r+0.33);
            if !clear(bxy) {
                if surveyed.is_some() {bail!("blocked registered countdown {i}");}
                let mut best=None;
                let mut score=f64::INFINITY;
                for step in 1..=18 {
                    let radius=step as f64*0.2;
                    if radius>score {break;}
                    for k in 0..32 {
                        let angle=k as f64*std::f64::consts::TAU/32.;
                        let p=[raw_xz[0]+radius*angle.cos(),raw_xz[1]+radius*angle.sin()];
                        if let Some((height,at))=is_valid_prop_xz(p,0.11,1.50) {
                            let cost=radius+0.1*dist(at,near);
                            if clear(at) && cost<score {
                                score=cost;
                                best=Some((height,at));
                            }
                        }
                    }
                }
                (bz,bxy)=best.with_context(||format!("no free position for countdown {i}"))?;
            }
            walk_keepout.push((bxy,0.30));
        }
        let is_mast = sh.arm_length_m > 0.8;
        let pole_h = if is_mast { 6.5 } else { 3.8 };
        let partner = world.contract.signal_heads.iter().find(|other| {
            other.junction_id == sh.junction_id
                && other.pole_pos_3d == sh.pole_pos_3d
                && other.face_yaw_rad == sh.face_yaw_rad
                && other.arm_length_m > 0.8
                && (other.arm_length_m - sh.arm_length_m).abs() > 1e-6
        });
        let delta = if is_mast {
            if let Some(other) = partner {
                let separation = other.arm_length_m - sh.arm_length_m;
                let axis = [0, 2].map(|k| (other.head_pos_3d[k] - sh.head_pos_3d[k]) / separation);
                if (axis[0].hypot(axis[1]) - 1.).abs() > 1e-5 {
                    bail!("signal {i} head separation disagrees with its arm offsets");
                }
                axis.map(|component| component * sh.arm_length_m)
            } else {
                [sh.head_pos_3d[0] - raw_xz[0], sh.head_pos_3d[2] - raw_xz[1]]
            }
        } else {
            [sh.head_pos_3d[0] - raw_xz[0], sh.head_pos_3d[2] - raw_xz[1]]
        };
        let head_offset_xyz = [delta[0], -delta[1], sh.head_pos_3d[1] - sh.pole_pos_3d[1]];
        let head_xyz = [bxy[0] + head_offset_xyz[0], bxy[1] + head_offset_xyz[1], bz + head_offset_xyz[2]];
        let gltf_base = [bxy[0] as f32, bz as f32, -(bxy[1] as f32)];
        let seat = [bxy[0], bxy[1], bz].map(f64::to_bits);
        let shaft_radius = if surveyed.is_some() {crossing_support::PED_RADIUS} else {0.11};
        if drawn_posts.insert(seat) {
            append_cylinder_post(&mut prop_sig_b, gltf_base, shaft_radius as f32, pole_h as f32, 8, [96, 102, 110, 255]);
        }
        if is_mast && partner.is_none_or(|other| sh.arm_length_m > other.arm_length_m) {
            let dx = delta[0] as f32;
            let dz = delta[1] as f32;
            let arm_l = dx.hypot(dz);
            let arm_yaw = dz.atan2(dx);
            append_oriented_box(
                &mut prop_sig_b,
                [gltf_base[0] + dx * 0.5, gltf_base[1] + head_offset_xyz[2] as f32 + 0.35, gltf_base[2] + dz * 0.5],
                [arm_l * 0.5, 0.08, 0.08],
                arm_yaw,
                [96, 102, 110, 255],
            );
        }
        props_json.push(serde_json::json!({
            "id": format!("signal_{i}"),
            "kind": if is_mast { "signal_mast_arm" } else { "signal_pole" },
            "subtype": format!("{:?}", sh.kind),
            "pos_xyz": [bxy[0], bxy[1], bz],
            "head_xyz": head_xyz,
            "head_offset_xyz": head_offset_xyz,
            "yaw_rad": -sh.face_yaw_rad,
            "height_m": pole_h,
            "radius_m": shaft_radius,
            "arm_length_m": sh.arm_length_m,
            "plate_size_m": [0.35, 0.95],
            "measurement_status": "rulebook_unfinished"
        }));
        if let Some(id) = crosswalk_id {
            props_json.last_mut().unwrap()["crosswalk_id"]=serde_json::json!(id);
        }
    }

    if observations.inventory_version.is_some() {
        mast_inventory::attach(&mut props_json, &world.contract, origin, &mut prop_sign_b)?;
    }
    for (i, lp) in raw_lamps.iter().enumerate() {
        let Some((_, bz, bxy)) = validate_or_snap_prop(*lp, 0.09, 1.35) else {
            continue;
        };
        let gltf_base = [bxy[0] as f32, bz as f32, -(bxy[1] as f32)];
        append_cylinder_post(&mut prop_lamp_b, gltf_base, 0.09, 7.5, 8, [112, 118, 124, 255]);
        props_json.push(serde_json::json!({
            "id": format!("lamp_{i}"),
            "kind": "street_lamp",
            "subtype": "osm_street_lamp",
            "pos_xyz": [bxy[0], bxy[1], bz],
            "yaw_rad": 0.0,
            "height_m": 7.5,
            "radius_m": 0.09,
            "arm_length_m": 0.0,
            "plate_size_m": [0.0, 0.0],
            "measurement_status": "osm_tag"
        }));
    }

    // Trees: use surveyed city trees when available, else S6 access trees (strictly in sidewalk furniture zone!)
    let mut placed_tree_pts: Vec<P2> = Vec::new();
    for (i, (pxz, h, tr, sp, stat)) in raw_trees.iter().enumerate() {
        if dist(*pxz, center) > args.radius_m {
            continue;
        }
        let r_clamp = (*tr).clamp(0.10, 0.35);
        let Some((snapped_xz, bz, bxy)) = validate_or_snap_prop(*pxz, r_clamp, 1.50) else {
            continue;
        };
        let gltf_base = [bxy[0] as f32, bz as f32, -(bxy[1] as f32)];
        // Simple clean trunk post (contract: "simple posts for signs/lights/trees")
        let trunk_h = (h * 0.45).clamp(2.2, 4.2);
        append_cylinder_post(&mut prop_tree_b, gltf_base, r_clamp as f32, trunk_h as f32, 8, [116, 106, 94, 255]);
        placed_tree_pts.push(snapped_xz);
        props_json.push(serde_json::json!({
            "id": format!("tree_{i}"),
            "kind": "tree",
            "subtype": sp,
            "pos_xyz": [bxy[0], bxy[1], bz],
            "yaw_rad": 0.0,
            "height_m": h,
            "radius_m": r_clamp,
            "arm_length_m": 0.0,
            "plate_size_m": [0.0, 0.0],
            "measurement_status": stat
        }));
    }
    if placed_tree_pts.is_empty() {
        for (i, tr) in world.access.trees.iter().enumerate() {
            if dist(tr.pos, center) > args.radius_m {
                continue;
            }
            let Some((_, bz, bxy)) = validate_or_snap_prop(tr.pos, 0.16, 1.50) else {
                continue;
            };
            let gltf_base = [bxy[0] as f32, bz as f32, -(bxy[1] as f32)];
            append_cylinder_post(&mut prop_tree_b, gltf_base, 0.16, 3.0, 8, [116, 106, 94, 255]);
            props_json.push(serde_json::json!({
                "id": format!("tree_rule_{i}"),
                "kind": "tree",
                "subtype": "rulebook_street_tree",
                "pos_xyz": [bxy[0], bxy[1], bz],
                "yaw_rad": 0.0,
                "height_m": 6.5,
                "radius_m": 0.16,
                "arm_length_m": 0.0,
                "plate_size_m": [0.0, 0.0],
                "measurement_status": "rulebook_unfinished"
            }));
        }
    }

    let mut parking_bays_json: Vec<serde_json::Value> = Vec::new();
    for (i, bay) in world.contract.parking_map.bays.iter().enumerate() {
        let pxz = [bay.origin_3d[0], bay.origin_3d[2]];
        if dist(pxz, center) > args.radius_m {
            continue;
        }
        let bz = ground_prop_z(pxz);
        let bxy = game_xz_to_blender_xy(pxz, origin);
        let poly_xy: Vec<[f64; 2]> = bay
            .polygon_2d
            .iter()
            .map(|&p| game_xz_to_blender_xy(p, origin))
            .collect();
        parking_bays_json.push(serde_json::json!({
            "id": format!("bay_{i}"),
            "kind": format!("{:?}", bay.kind),
            "pos_xyz": [bxy[0], bxy[1], bz],
            "yaw_rad": -bay.heading_rad,
            "length_m": bay.length_m,
            "width_m": bay.width_m,
            "polygon_xy": poly_xy
        }));
    }

    // 9. Sample EXACT 1800-frame camera_path.json with Rule 5 EVERY-FRAME MESH RAYCAST (ZERO SMOOTHING!)
    let fps = 30usize;
    let frame_count = 1800usize;
    let duration_s = frame_count as f64 / fps as f64;
    let eye_height_m = 1.60_f64;
    let cum = {
        let mut c = vec![0.0_f64];
        for w in planned_walk.waypoints_xy.windows(2) {
            c.push(c.last().unwrap() + (w[1][0] - w[0][0]).hypot(w[1][1] - w[0][1]));
        }
        c
    };
    let total_dist = *cum.last().unwrap_or(&84.0);
    let t_cw_start = duration_s * (planned_walk.crosswalk_start_s / total_dist.max(1.0));
    let t_cw_end = duration_s * (planned_walk.crosswalk_end_s / total_dist.max(1.0));
    let t_corner = (t_cw_start - 4.0).max(8.0);

    let mut frames_out: Vec<CameraFrameOut> = Vec::with_capacity(frame_count);
    let mut prev_foot_z: Option<f64> = None;
    let mut prev_yaw: Option<f64> = None;
    let mut hit_frames = 0usize;
    let mut gap_frames = 0usize;
    let mut fall_frames = 0usize;
    let mut step_gt_8 = 0usize;
    let mut step_gt_18 = 0usize;
    let mut max_step_up = 0.0_f64;
    let mut max_step_down = 0.0_f64;
    let mut min_foot_z = f64::INFINITY;
    let mut max_foot_z = f64::NEG_INFINITY;
    let mut surf_counts: BTreeMap<String, usize> = BTreeMap::new();
    let mut anomalies: Vec<serde_json::Value> = Vec::new();

    for f in 0..frame_count {
        let t_s = f as f64 / fps as f64;
        let u = f as f64 / (frame_count - 1) as f64;
        let s = u * total_dist;
        let (pos_xy, dir_now) = sample_polyline_2d(&planned_walk.waypoints_xy, &cum, s);
        let (look_pt_xy, _) =
            sample_polyline_2d(&planned_walk.waypoints_xy, &cum, (s + 3.0).min(total_dist));
        let raw_fwd = [look_pt_xy[0] - pos_xy[0], look_pt_xy[1] - pos_xy[1]];
        let fwd_xy = if raw_fwd[0].hypot(raw_fwd[1]) > 0.1 {
            normalize(raw_fwd)
        } else {
            dir_now
        };
        let raw_yaw = fwd_xy[1].atan2(fwd_xy[0]);
        let walk_yaw = if let Some(py) = prev_yaw {
            let mut dy = raw_yaw - py;
            while dy > PI {
                dy -= 2.0 * PI;
            }
            while dy < -PI {
                dy += 2.0 * PI;
            }
            py + dy * 0.12
        } else {
            raw_yaw
        };
        prev_yaw = Some(walk_yaw);

        // Rule 4 head-look script: look down at kerb, along street, up at buildings!
        let mut pitch_deg = -4.0;
        let mut yaw_off_deg = 0.0;
        // 1) Look up at buildings along first block (~6..14s)
        let b_up1 = smooth_bump(t_s, 6.0, 8.0, 11.5, 14.0);
        pitch_deg += 14.0 * b_up1;
        yaw_off_deg += 16.0 * b_up1;
        // 2) Look down at sidewalk & kerb approaching corner & ramp (keep corner & far street in frame!)
        let b_kerb = smooth_bump(t_s, (t_corner - 2.0).max(14.0), t_corner, t_cw_start + 1.0, t_cw_start + 3.0);
        pitch_deg -= 7.0 * b_kerb;
        // 3) Look left then right along cross-street right before stepping into crosswalk
        let b_left = smooth_bump(t_s, (t_cw_start - 3.5).max(15.0), (t_cw_start - 2.6).max(15.5), (t_cw_start - 1.9).max(16.0), (t_cw_start - 1.2).max(16.5));
        let b_right = smooth_bump(t_s, (t_cw_start - 1.4).max(16.2), (t_cw_start - 0.6).max(16.8), t_cw_start + 0.1, t_cw_start + 0.9);
        yaw_off_deg += 32.0 * b_left - 32.0 * b_right;
        // 4) Crossing crosswalk: look down toward far curb/ramp as approaching far side
        let b_cw_far = smooth_bump(t_s, (t_cw_end - 3.5).max(t_cw_start + 1.0), (t_cw_end - 1.8).max(t_cw_start + 2.0), t_cw_end + 0.5, t_cw_end + 2.2);
        pitch_deg -= 6.0 * b_cw_far;
        // 5) Far sidewalk: look up at buildings (~t_cw_end+4 .. +12s)
        let b_up2 = smooth_bump(t_s, (t_cw_end + 3.0).min(46.0), (t_cw_end + 5.0).min(48.0), (t_cw_end + 8.5).min(51.0), (t_cw_end + 10.5).min(53.0));
        pitch_deg += 14.0 * b_up2;
        yaw_off_deg -= 14.0 * b_up2;
        // 6) Final kerb glance (~53..57.5s) then down street
        let b_end_kerb = smooth_bump(t_s, 53.0, 54.3, 56.2, 57.6);
        pitch_deg -= 9.0 * b_end_kerb;

        let yaw_rad = walk_yaw + yaw_off_deg.to_radians();
        let pitch_rad = pitch_deg.to_radians();
        let look_dir = [
            pitch_rad.cos() * yaw_rad.cos(),
            pitch_rad.cos() * yaw_rad.sin(),
            pitch_rad.sin(),
        ];
        let euler_xyz_rad = [PI * 0.5 + pitch_rad, 0.0, yaw_rad - PI * 0.5];

        // EXACT RULE 5 RAYCAST: hit ACTUAL exported street.glb mesh with ZERO smoothing!
        let ceil_z = prev_foot_z.map(|z| z + 0.75).unwrap_or(60.0);
        let (foot_z, surface_tag, hit_ok) =
            if let Some((zh, tag)) = final_street_grid.raycast_down(pos_xy[0], pos_xy[1], ceil_z) {
                hit_frames += 1;
                (zh, tag.key().to_string(), true)
            } else {
                // Missing street surface / real hole! Drop honestly to whatever lies below!
                gap_frames += 1;
                let z_drop = final_terrain_grid
                    .raycast_down(pos_xy[0], pos_xy[1], ceil_z)
                    .map(|(z, _)| z)
                    .unwrap_or_else(|| prev_foot_z.unwrap_or(0.0) - 1.5);
                if prev_foot_z.is_some_and(|pz| pz - z_drop > 0.25) {
                    fall_frames += 1;
                }
                (z_drop, "GAP_NO_STREET_MESH".to_string(), false)
            };

        let step_dz = prev_foot_z.map(|pz| foot_z - pz).unwrap_or(0.0);
        if step_dz > max_step_up {
            max_step_up = step_dz;
        }
        if step_dz < max_step_down {
            max_step_down = step_dz;
        }
        if step_dz.abs() > 0.08 {
            step_gt_8 += 1;
        }
        if step_dz.abs() > 0.18 || !hit_ok {
            if step_dz.abs() > 0.18 {
                step_gt_18 += 1;
            }
            if anomalies.len() < 64 {
                anomalies.push(serde_json::json!({
                    "frame": f,
                    "t_s": (t_s * 100.0).round() / 100.0,
                    "xy": [pos_xy[0], pos_xy[1]],
                    "foot_z": foot_z,
                    "step_dz_m": step_dz,
                    "hit_ok": hit_ok,
                    "surface_tag": surface_tag
                }));
            }
        }
        min_foot_z = min_foot_z.min(foot_z);
        max_foot_z = max_foot_z.max(foot_z);
        *surf_counts.entry(surface_tag.clone()).or_default() += 1;
        prev_foot_z = Some(foot_z);

        frames_out.push(CameraFrameOut {
            frame: f,
            t_s: (t_s * 10000.0).round() / 10000.0,
            eye_xyz: [pos_xy[0], pos_xy[1], foot_z + eye_height_m],
            foot_xyz: [pos_xy[0], pos_xy[1], foot_z],
            look_dir,
            euler_xyz_rad,
            yaw_rad,
            pitch_rad,
            surface_tag,
            hit_ok,
            step_dz_m: step_dz,
        });
    }

    // 10. Write all GLBs & JSONs!
    let street_vec: Vec<GlbMeshBucket> = street_buckets.into_values().collect();
    let street_tris: usize = street_vec.iter().map(|b| b.tri_count()).sum();
    let street_verts: usize = street_vec.iter().map(|b| b.positions.len()).sum();
    let terrain_tris = terrain_bucket.tri_count();
    let bldg_tris: usize = bldg_buckets.iter().map(|b| b.tri_count()).sum();
    let prop_vec = vec![prop_sign_b, prop_sig_b, prop_lamp_b, prop_tree_b];
    let prop_tris: usize = prop_vec.iter().map(|b| b.tri_count()).sum();
    let total_tris = street_tris + terrain_tris + bldg_tris + prop_tris;

    write_glb(&args.out_dir.join("street.glb"), &street_vec)?;
    write_glb(&args.out_dir.join("terrain_skirt.glb"), &[terrain_bucket])?;
    write_glb(&args.out_dir.join("buildings_proxy.glb"), &bldg_buckets)?;
    write_glb(&args.out_dir.join("props_proxy.glb"), &prop_vec)?;

    let cam_json = serde_json::json!({
        "version": 1,
        "fps": fps,
        "frame_count": frame_count,
        "duration_s": duration_s,
        "eye_height_m": eye_height_m,
        "focal_length_mm": 28.0,
        "sensor_width_mm": 36.0,
        "coord_frame": "blender_z_up_m",
        "walk_events_s": {
            "corner_s": duration_s * (planned_walk.corner_s / total_dist.max(1.0)),
            "crosswalk_start_s": t_cw_start,
            "crosswalk_end_s": t_cw_end
        },
        "frames": frames_out
    });
    std::fs::write(
        args.out_dir.join("camera_path.json"),
        serde_json::to_vec(&cam_json)?,
    )?;

    let mut building_data = serde_json::json!({
        "coord_frame": "blender_z_up_m",
        "buildings": bldgs_json
    });
    if !passages.is_empty() {
        building_data["building_passages"] = serde_json::to_value(&passages)?;
    }
    std::fs::write(args.out_dir.join("buildings.json"), serde_json::to_vec_pretty(&building_data)?)?;

    // A 10 m tree-cover pixel represents habitat, not a surveyed trunk.
    // Keep it separate from point assets. Dressing must still raycast the bare
    // earth surface and keep all access paths, buildings and roads clear.
    let mut tree_cells = Vec::new();
    if args.observations.is_some() {
        let paths = eo_data::DataPaths::discover()?;
        if paths.sf("sf-land-cover.bin.gz").exists() {
            let land = eo_data::LandCover::load(&paths)?;
            let step = 10.0;
            let count = (args.halo_m/step).ceil() as i32;
            for i in -count..=count {
                for j in -count..=count {
                    let dx = i as f64 * step;
                    let dy = j as f64 * step;
                    if dx.hypot(dy) <= args.halo_m
                        && land.class_at(center[0]+dx, center[1]-dy) == eo_data::veg_cells::WORLDCOVER_TREE {
                        tree_cells.push([dx,dy]);
                    }
                }
            }
        }
    }
    let mut inventory_props = serde_json::json!({
            "coord_frame": "blender_z_up_m",
            "props": props_json,
            "inventory_version":observations.inventory_version,
            "other_inventory_hardware":observations.hardware,
            "tree_cover_cells_xy":tree_cells,
            "parking_bays": parking_bays_json
        });
    if !measured_stops.is_empty() {
        inventory_props["wheel_stops"] = serde_json::to_value(
            wheel_stops::place(&measured_stops, &final_street_grid, origin)?
        )?;
    }
    std::fs::write(args.out_dir.join("props.json"), serde_json::to_vec_pretty(&inventory_props)?)?;

    let legend_rows: Vec<serde_json::Value> = SurfaceTag::ALL
        .iter()
        .map(|&t| {
            serde_json::json!({
                "tag": t.key(),
                "node_name": t.node_name(),
                "material_name": t.mat_name(),
                "stage1_srgb": t.srgb(),
                "walkable_solid": t.is_walkable_solid()
            })
        })
        .collect();
    std::fs::write(
        args.out_dir.join("surface_legend.json"),
        serde_json::to_vec_pretty(&serde_json::json!({
            "version": 1,
            "surfaces": legend_rows
        }))?,
    )?;

    // Lightweight contract audit JSON (kept strictly inside builder/exports, NEVER copied into
    // blind critic inbox!) so 0%-GPU cpu_verifier Gate J can verify stop-bar lane isolation,
    // red-daylighting / driveway parking-tick clearance, centerline alignment, and depressed curb cuts.
    let in_audit_r = |p: P2| (p[0] - center[0]).hypot(p[1] - center[1]) <= args.radius_m + 5.0;
    let mut sb_json = Vec::new();
    let mut tick_json = Vec::new();
    let mut red_json = Vec::new();
    let mut cl_json = Vec::new();
    for m in &world.contract.markings {
        if m.level_id != 0 || m.points.len() < 2 || !m.points.iter().any(|&p| in_audit_r(p)) {
            continue;
        }
        let pts_xy: Vec<[f64; 2]> = m
            .points
            .iter()
            .map(|&p| game_xz_to_blender_xy(p, origin))
            .collect();
        match m.kind {
            MarkingKind::StopBar => {
                sb_json.push(serde_json::json!({ "points_xy": pts_xy, "width_m": m.width_m }));
            }
            MarkingKind::ParkingStallTick => {
                tick_json.push(serde_json::json!({ "points_xy": pts_xy, "width_m": m.width_m, "color_rgb": m.color_rgb }));
            }
            MarkingKind::RedCurbPaint => {
                red_json.push(serde_json::json!({ "points_xy": pts_xy, "width_m": m.width_m }));
            }
            MarkingKind::CenterLineDouble | MarkingKind::CenterLineSingle => {
                cl_json.push(serde_json::json!({ "points_xy": pts_xy, "width_m": m.width_m, "color_rgb": m.color_rgb }));
            }
            _ => {}
        }
    }
    let drv_json: Vec<serde_json::Value> = world
        .access
        .driveways
        .iter()
        .filter(|d| in_audit_r(d.curb_point))
        .map(|d| {
            serde_json::json!({
                "id": d.source_id,
                "carved": d.carved,
                "width_m": d.width_m,
                "wing_m": d.wing_m,
                "lip_height_m": d.lip_height_m,
                "apron_depth_m": d.apron_depth_m,
                "curb_point_xy": game_xz_to_blender_xy(d.curb_point, origin),
                "inner_point_xy": game_xz_to_blender_xy(d.inner_point, origin),
                "outward_normal_xy": [d.outward_normal[0], -d.outward_normal[1]],
                "apron_polygon_xy": d.apron_polygon.iter().map(|&p| game_xz_to_blender_xy(p, origin)).collect::<Vec<_>>(),
            })
        })
        .collect();
    let lots_json: Vec<serde_json::Value> = world
        .access
        .parking_lots
        .iter()
        .filter(|l| l.polygon.iter().any(|&p| in_audit_r(p)))
        .map(|l| {
            serde_json::json!({
                "id": l.source_id,
                "stall_count": l.stalls.len(),
                "has_entry_driveway": l.entry_driveway_id.is_some(),
                "polygon_xy": l.polygon.iter().map(|&p| game_xz_to_blender_xy(p, origin)).collect::<Vec<_>>(),
            })
        })
        .collect();
    let bays_audit_json: Vec<serde_json::Value> = world
        .contract
        .parking_map
        .bays
        .iter()
        .filter(|b| b.level_id == 0 && b.polygon_2d.iter().any(|&p| in_audit_r(p)))
        .map(|b| {
            serde_json::json!({
                "kind": format!("{:?}", b.kind),
                "polygon_xy": b.polygon_2d.iter().map(|&p| game_xz_to_blender_xy(p, origin)).collect::<Vec<_>>(),
            })
        })
        .collect();
    std::fs::write(
        args.out_dir.join("audit_contracts.json"),
        serde_json::to_vec(&serde_json::json!({
            "coord_frame": "blender_z_up_m",
            "rulebook_id": world.contract.rulebook_id,
            "stop_bars": sb_json,
            "parking_stall_ticks": tick_json,
            "parking_bays": bays_audit_json,
            "red_curbs": red_json,
            "centerlines": cl_json,
            "driveways": drv_json,
            "parking_lots": lots_json
        }))?,
    )?;

    let telemetry = WalkTelemetryOut {
        frame_count,
        duration_s,
        total_distance_m: (total_dist * 100.0).round() / 100.0,
        mean_speed_mps: ((total_dist / duration_s) * 1000.0).round() / 1000.0,
        eye_height_m,
        hit_frames,
        gap_frames,
        fall_frames,
        step_events_gt_8cm: step_gt_8,
        step_events_gt_18cm: step_gt_18,
        max_step_up_m: (max_step_up * 10000.0).round() / 10000.0,
        max_step_down_m: (max_step_down * 10000.0).round() / 10000.0,
        min_foot_z_m: (min_foot_z * 1000.0).round() / 1000.0,
        max_foot_z_m: (max_foot_z * 1000.0).round() / 1000.0,
        elevation_span_m: ((max_foot_z - min_foot_z) * 1000.0).round() / 1000.0,
        surface_frame_counts: surf_counts,
        anomalies,
    };
    std::fs::write(
        args.out_dir.join("walk_telemetry.json"),
        serde_json::to_vec_pretty(&telemetry)?,
    )?;

    let meta = serde_json::json!({
        "version": 1,
        "builder_commit": args.builder_commit,
        "builder_diff_sha256": args.builder_diff_sha,
        "freeze_timestamp": args.freeze_ts,
        "data_mode": args.mode,
        "place_category": args.category,
        "rulebook_id": world.rulebook_id,
        "warning_depth_m": Rulebook::bundled(&world.rulebook_id)?.detectable_warning_depth()?,
        "origin_game_xyz": origin,
        "radius_m": args.radius_m,
        "halo_m": args.halo_m,
        "context_radius_m": context_radius_m,
        "context_triangles": context_triangles,
        "triangles": {
            "street": street_tris,
            "terrain_skirt": terrain_tris,
            "buildings_proxy": bldg_tris,
            "props_proxy": prop_tris,
            "total": total_tris
        },
        "street_vertices": street_verts,
        "crosswalk_walked": {
            "width_m": planned_walk.crosswalk_width_m,
            "length_m": planned_walk.crosswalk_length_m
        },
        "validator": {
            "total_errors": val_rep.total_errors(),
            "surface_overlaps": val_rep.surface_overlaps,
            "holes": val_rep.holes,
            "sidewalk_in_lane": val_rep.sidewalk_in_lane,
            "broken_kerbs": val_rep.broken_kerbs,
            "exterior_walk_gaps": val_rep.exterior_walk_gaps,
            "unwelded_seams": val_rep.unwelded_seams,
            "inverted_quads": val_rep.inverted_quads
        },
        "measurement_audit": measurement_audit,
        "canary_defect": canary_record
    });
    std::fs::write(
        args.out_dir.join("metadata.json"),
        serde_json::to_vec_pretty(&meta)?,
    )?;

    // Export full-patch ground junction audit metadata (`r <= 105 m`) so `cpu_verifier.py` Gate H
    // audits EVERY primary and secondary junction in the patch for sharp/unfilleted corners,
    // straight-cut fallbacks, and paired ramp/crossing alignment!
    let mut j_audit_list: Vec<serde_json::Value> = Vec::new();
    for j in &world.junctions.junctions {
        if j.level_id != 0 || j.leg_mouths.len() < 3 {
            continue;
        }
        if dist(j.center, center) > (args.radius_m - 15.0).max(95.0) {
            continue;
        }
        let jc_xy = game_xz_to_blender_xy(j.center, origin);
        let mut fillets_json: Vec<serde_json::Value> = Vec::new();
        for f in &j.corner_fillets {
            if f.leg_a >= j.leg_mouths.len() || f.leg_b >= j.leg_mouths.len() || f.kerb_points.len() < 2 {
                continue;
            }
            let ma = &j.leg_mouths[f.leg_a];
            let mb = &j.leg_mouths[f.leg_b];
            let mut da_ang = eo_streetscape::geom2d::cross(ma.out_dir, mb.out_dir)
                .atan2(eo_streetscape::geom2d::dot(ma.out_dir, mb.out_dir));
            if da_ang <= 0.0 {
                da_ang += 2.0 * PI;
            }
            let turn_angle_deg = da_ang.to_degrees();
            let pts_xy: Vec<[f64; 2]> = f
                .kerb_points
                .iter()
                .map(|&p| game_xz_to_blender_xy(p, origin))
                .collect();
            let chord_m = dist(f.kerb_points[0], *f.kerb_points.last().unwrap());
            // Compute sharpest interior angle along kerb polyline (including entry from leg A & exit to leg B)
            let mut min_vert_deg = 180.0_f64;
            let entry_dir = [-ma.out_dir[0], -ma.out_dir[1]];
            let exit_dir = mb.out_dir;
            let seg_dir = |p: P2, q: P2| -> Option<P2> {
                let d = dist(p, q);
                if d > 1e-3 { Some([(q[0] - p[0]) / d, (q[1] - p[1]) / d]) } else { None }
            };
            let mut min_curve_deg = 180.0_f64;
            if dist(f.kerb_points[0], ma.right_pt) <= 0.15 {
                if let Some(d0) = seg_dir(f.kerb_points[0], f.kerb_points[1]) {
                    let dp = (-(entry_dir[0] * d0[0] + entry_dir[1] * d0[1])).clamp(-1.0, 1.0);
                    min_vert_deg = min_vert_deg.min(dp.acos().to_degrees());
                }
            }
            if dist(*f.kerb_points.last().unwrap(), mb.left_pt) <= 0.15 {
                if let Some(dl) = seg_dir(f.kerb_points[f.kerb_points.len() - 2], *f.kerb_points.last().unwrap()) {
                    let dp = (-(dl[0] * exit_dir[0] + dl[1] * exit_dir[1])).clamp(-1.0, 1.0);
                    min_vert_deg = min_vert_deg.min(dp.acos().to_degrees());
                }
            }
            for w in f.kerb_points.windows(3) {
                if let (Some(d1), Some(d2)) = (seg_dir(w[0], w[1]), seg_dir(w[1], w[2])) {
                    let dp = (-(d1[0] * d2[0] + d1[1] * d2[1])).clamp(-1.0, 1.0);
                    let ang = dp.acos().to_degrees();
                    min_vert_deg = min_vert_deg.min(ang);
                    min_curve_deg = min_curve_deg.min(ang);
                }
            }
            fillets_json.push(serde_json::json!({
                "leg_a": f.leg_a,
                "leg_b": f.leg_b,
                "n_pts": f.kerb_points.len(),
                "radius_m": (f.radius_m * 100.0).round() / 100.0,
                "chord_m": (chord_m * 100.0).round() / 100.0,
                "turn_angle_deg": (turn_angle_deg * 10.0).round() / 10.0,
                "min_interior_angle_deg": (min_vert_deg * 10.0).round() / 10.0,
                "min_curve_angle_deg": (min_curve_deg * 10.0).round() / 10.0,
                "is_straight_fallback": f.kerb_points.len() <= 2 && chord_m >= 0.45 && turn_angle_deg < 155.0 && min_vert_deg < 135.0,
                "start_xy": pts_xy[0],
                "end_xy": pts_xy[pts_xy.len() - 1],
            }));
        }
        j_audit_list.push(serde_json::json!({
            "cluster_id": j.cluster_id,
            "center_xy": jc_xy,
            "leg_count": j.leg_mouths.len(),
            "fillets": fillets_json,
        }));
    }
    std::fs::write(
        args.out_dir.join("junctions_audit.json"),
        serde_json::to_vec_pretty(&serde_json::json!({ "junctions": j_audit_list }))?,
    )?;

    println!(
        "Exported {} ({}) -> total_tris={} (street={}, skirt={}, bldgs={}, props={}), walk={:.1}m, hits={}/{}, gaps={}, max_step=+{:.3}/-{:.3}m, val_err={}",
        args.out_dir.display(),
        args.mode,
        total_tris,
        street_tris,
        terrain_tris,
        bldg_tris,
        prop_tris,
        total_dist,
        hit_frames,
        frame_count,
        gap_frames,
        max_step_up,
        max_step_down.abs(),
        val_rep.total_errors()
    );
    Ok(())
}

// ---------------------------------------------------------------------------
// CLI entry point
// ---------------------------------------------------------------------------

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.is_empty() {
        bail!("usage: street_pov_export <draw-places|export-place> [options]");
    }
    let get_opt = |flag: &str| -> Option<String> {
        args.windows(2)
            .find(|w| w[0] == flag)
            .map(|w| w[1].clone())
    };
    match args[0].as_str() {
        "draw-places" => {
            let seed: u64 = get_opt("--seed")
                .context("--seed required")?
                .parse()?;
            let world_dir = PathBuf::from(
                get_opt("--world-data")
                    .or_else(|| std::env::var("EO_WORLD_DATA").ok()).context("--world-data or EO_WORLD_DATA required")?,
            );
            let out_path = PathBuf::from(get_opt("--out").context("--out required")?);
            cmd_draw_places(seed, &world_dir, &out_path)
        }
        "export-place" => {
            let mode = get_opt("--mode").context("--mode required")?;
            let cx: f64 = get_opt("--cx").context("--cx required")?.parse()?;
            let cz: f64 = get_opt("--cz").context("--cz required")?.parse()?;
            let radius_m: f64 = get_opt("--radius").map_or(Ok(120.0), |v| v.parse())?;
            let halo_m: f64 = get_opt("--halo").map_or(Ok(260.0), |v| v.parse())?;
            let world_dir = PathBuf::from(
                get_opt("--world-data")
                    .or_else(|| std::env::var("EO_WORLD_DATA").ok()).context("--world-data or EO_WORLD_DATA required")?,
            );
            let out_dir = PathBuf::from(get_opt("--out").context("--out required")?);
            let category = get_opt("--category").unwrap_or_else(|| "ordinary".into());
            let builder_commit = get_opt("--builder-commit").unwrap_or_else(|| "unfrozen".into());
            let builder_diff_sha = get_opt("--builder-diff-sha").unwrap_or_else(|| "unfrozen".into());
            let freeze_ts = get_opt("--freeze-ts").unwrap_or_else(|| "unfrozen".into());
            let canary_defect = get_opt("--canary-defect");
            cmd_export_place(ExportArgs {
                observations: get_opt("--observations").map(PathBuf::from),
                osm_turns: get_opt("--osm-turns").map(PathBuf::from),
                mode,
                cx,
                cz,
                radius_m,
                halo_m,
                world_dir,
                out_dir,
                category,
                builder_commit,
                builder_diff_sha,
                freeze_ts,
                canary_defect,
            })
        }
        other => bail!("unknown subcommand: {other}"),
    }
}
