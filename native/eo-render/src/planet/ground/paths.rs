//! Surveyed ground finishes in one package-local metric frame. A grid on
//! the cut gives the fragment one short list. The triangles, contact height
//! and trace scene stay identical to the walked terrain.

use super::{Scene, cc0};
use eo_data::planet::LocalFrame;
use glam::Vec2;
use wgpu::util::DeviceExt;

mod splines;
mod strips;
mod trace;
pub(in crate::planet) use trace::{TraceFinishTail, TraceFinishUpload, published_means};
pub(crate) use trace::trace_query_shader;

const SIDE: usize = 64;
const MAX_PER_CELL: usize = 64;
const MAX_REFS: usize = 65536;
const MAX_SEGMENTS: usize = 4096;
const SCANS: [&str; 4] = [
    "clean_asphalt",
    "concrete_floor_worn_001",
    "patterned_concrete_pavers",
    "gravel_floor_03",
];

#[repr(u32)]
#[derive(Clone, Copy, Debug)]
pub enum PathFinish {
    Asphalt,
    Concrete,
    Pavers,
    Gravel,
}

/// Local coordinates in the source survey, east and south, in metres.
pub struct SurveyedPath<'a> {
    pub key: u64,
    pub points: &'a [[f64; 2]],
    pub width_m: f64,
    pub finish: PathFinish,
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct Stroke {
    ends: [f32; 4],
    data: [f32; 4],
}

// Way ID, closed metric outline, supporting OSM centreline IDs, inferred finish.
type Asphalt<'a> = (u64, &'a [[f64; 2]], &'a [u64], bool);

// A closed outline explicitly tagged as asphalt surface parking by the
// package loader. The way itself is the source. It has no road evidence.
type Parking<'a> = (u64, &'a [[f64; 2]]);

// Multipolygon relation, member way, inner role and closed metric outline.
type Exclusion<'a> = (u64, u64, bool, &'a [[f64; 2]]);

/// Explicit grass ways and conservative exclusions within one hash-pinned
/// survey. All coordinates are source-frame east/south metres. An uncertain
/// path radius masks turf only; it supplies no pavement or collision.
pub struct SurveyedTurf<'a> {
    pub source_sha256: &'a str,
    pub bounds: &'a [[f64; 2]],
    pub areas: Vec<(u64, &'a [[f64; 2]])>,
    pub exclusions: Vec<(u64, &'a [[f64; 2]])>,
    pub uncertain_paths: Vec<(u64, &'a [[f64; 2]], f64)>,
}

struct TurfAdmission {
    source_sha256: [u8; 64],
    bounds: [[f64; 2]; 5],
    areas: Vec<u64>,
    exclusions: Vec<u64>,
    uncertain_paths: Vec<u64>,
    ordinary_grid: Option<Vec<u8>>,
}

// A small, cut-owned spatial index into the exact stitched terrain
// triangles, grouped by the existing path cells. An unsupported or overly
// dense cut keeps the surveyed PBR and allocates no geometry on the GPU.
const PER_BIN: usize = 96;
const FACE_REFS: usize = 32_768;
type Face = [[f32; 4]; 3];

pub(in crate::planet) struct Support {
    pub bytes: Box<[u8]>,
    pub height: [f32; 2],
    pub axes: [[f32; 4]; 2],
    pub bounds: [Vec2; 2],
}

fn blade_bins(
    rows: impl Iterator<Item = Face>, axes: [[f32; 4]; 2],
    grid: [f32; 4], bounds: [Vec2; 2],
) -> Option<Support> {
    let project = |[x,y,z,h]: [f32; 4]| {
        let p = glam::Vec4::new(x,y,z,1.);
        Vec2::from_array(axes.map(|axis| p.dot(glam::Vec4::from_array(axis)))) / (1. + h/6371000.)
    };
    let bin = |p: Vec2| ((p - Vec2::new(grid[0],grid[1]))*grid[2])
        .clamp(Vec2::ZERO, Vec2::splat((SIDE-1) as f32)).as_uvec2();
    let mut min_y = f32::INFINITY;
    let mut max_y = f32::NEG_INFINITY;
    let mut lists: Vec<Vec<Face>> = vec![vec![]; SIDE*SIDE];
    let mut count = 0;
    for face in rows {
        // Reject the far side of the globe, which has the same tangent
        // projection. This near field only supports local, dry detail.
        if !face.iter().flatten().all(|p| p.is_finite()) { return None; }
        if face.iter().any(|p| p[1].abs() > 32_768.) || face.iter().all(|p| p[3] <= super::DRY_M) { continue; }
        let [a,b,c] = face.map(project);
        let lo = a.min(b).min(c) - Vec2::splat(0.02);
        let hi = a.max(b).max(c) + Vec2::splat(0.02);
        if lo.cmpgt(bounds[1]).any() || hi.cmplt(bounds[0]).any() { continue; }
        for p in face {
            min_y = min_y.min(p[1]);
            max_y = max_y.max(p[1]);
        }
        let first = bin(lo.max(bounds[0]));
        let last = bin(hi.min(bounds[1]));
        for z in first.y..=last.y {
            for x in first.x..=last.x {
                let list = &mut lists[z as usize*SIDE + x as usize];
                if list.len() >= PER_BIN || count >= FACE_REFS { return None; }
                list.push(face);
                count += 1;
            }
        }
    }
    if count == 0 { return None; }
    let mut bytes = Vec::with_capacity(SIDE*SIDE*8 + count*size_of::<Face>());
    let mut start = 0u32;
    for list in &lists {
        let n = list.len() as u32;
        bytes.extend_from_slice(bytemuck::bytes_of(&[start,n]));
        start += n;
    }
    for list in lists { bytes.extend_from_slice(bytemuck::cast_slice(&list)); }
    Some(Support { bytes: bytes.into_boxed_slice(), height: [min_y,max_y], axes, bounds })
}

fn turf_bounds(turf: &SurveyedTurf<'_>) -> [Vec2; 2] {
    let mut lo = Vec2::splat(f32::INFINITY);
    let mut hi = Vec2::splat(f32::NEG_INFINITY);
    for &(_,ring) in &turf.areas {
        for &p in ring {
            let v = Vec2::from_array(p.map(|x| x as f32));
            lo = lo.min(v);
            hi = hi.max(v);
        }
    }
    [lo, hi]
}

impl Paths {
    pub(super) fn blade_region(&self) -> Option<([[f32; 4]; 2], [Vec2; 2])> {
        if self.turf.as_ref()?.areas.is_empty() || self.bytes.len() < 48 { return None; }
        Some((bytemuck::pod_read_unaligned(&self.bytes[..32]), self.blade_bounds?))
    }
}

// Uploaded only for the first supported, traced view close to an admitted
// lawn. No terrain pass on the regional worker and no delayed pack data.
pub(super) fn terrain_support(scene: &Scene) -> Option<Support> {
    let surface = scene.surface.as_ref()?;
    let paths = surface.paths.as_ref()?;
    let (axes, bounds) = paths.blade_region()?;
    let grid = bytemuck::pod_read_unaligned(&paths.bytes[32..48]);
    let n = eo_data::planet::INTERVALS;
    let count = surface.terrain / (n+1).pow(2) * n*n*6;
    // Scene::new writes terrain first, followed by legacy exteriors and
    // the separate indexed buildings. Never root on an exterior roof.
    let rows = scene.indices.get(..count)?.chunks_exact(3).map(|tri| {
        std::array::from_fn(|i| {
            let k = tri[i] as usize;
            if k >= surface.terrain { return [f32::NAN; 4]; }
            let [x,y,z] = scene.vertices[k].pos;
            [x,y,z,surface.mask[k]]
        })
    });
    blade_bins(rows,axes,grid,bounds)
}

pub(in crate::planet) fn blade_shader() -> Option<String> {
    let city = crate::lawn_blades::cull_plain_wgsl();
    // Share the city's PBR classifier, species, pigment packing, and
    // LbTuft ABI. Its SF chunk mask, palms and urban cull never dispatch.
    let (functions,_) = city.split_once("fn lb_unpack_snorm8(")?;
    let needle = "let p = pos_h.xz;";
    let phase = "let w = cs_pbr_blend_w(xz, tile_m, off);";
    if functions.matches(needle).count() != 1 || functions.matches(phase).count() != 1 { return None; }
    // Match the near chart used by cc0_sward_chart_tap. The entire blade
    // radius is within the first 16 m, before the far macro octave.
    let octave = r#"var w = 0.0;
    if (lb.ring1.x > 0.5) { w = cs_pbr_blend_w(xz, tile_m, off); }
    if (w <= 0.001) {
        return vec4f(textureSampleLevel(lb_pbr_albedo, lb_pbr_samp, uv1, layer, lod).rgb,
                     textureSampleLevel(lb_pbr_rhm, lb_pbr_samp, uv1, layer, lod).x);
    }
    if (w >= 0.999) {
        return vec4f(textureSampleLevel(lb_pbr_albedo, lb_pbr_samp, uv2, layer, lod).rgb,
                     textureSampleLevel(lb_pbr_rhm, lb_pbr_samp, uv2, layer, lod).x);
    }"#;
    let mut code = format!("const TURF_DRY_M: f32 = {};\nvar<private> turf_uv: vec2f;\n",super::DRY_M);
    code.push_str(&functions.replace(needle,"let p = turf_uv;")
        .replace(phase, octave)
        .replace("const LB_CORRIDOR_GRASS: bool = true;", "const LB_CORRIDOR_GRASS: bool = false;")
        .replace("if (w_slope_g > 0.01 && !lb_is_median(p)) {", "if (false) {"));
    code.push_str(&query_shader());
    code.push_str(crate::wgsl!("paths_table.wgsl"));
    code.push_str(&crate::look::sf_select(crate::wgsl!("regional_roots.wgsl")));
    Some(code)
}

#[cfg(test)]
#[test]
fn regional_blades_bins_keep_real_stitched_faces_and_decline_overload() {
    let axes = [[1.,0.,0.,0.],[0.,0.,1.,0.]];
    let grid = [0.,0.,0.125,1.];
    let bounds = [Vec2::ZERO,Vec2::splat(24.)];
    let make = |a: Vec<Face>| blade_bins(a.into_iter(),axes,grid,bounds);
    let face = [[1.,5.,1.,411.],[14.,6.,1.,412.],[1.,7.,9.,413.]];
    let sea = face.map(|[x,y,z,_]| [x,y,z,0.]);
    let roof = face.map(|[x,y,z,_]| [x,y,z,-1.]);
    assert!(make(vec![sea,roof]).is_none());
    assert!(make(vec![face;PER_BIN+1]).is_none());
    assert!(make(vec![face.map(|mut p| { p[0] += 50.; p })]).is_none());
    assert!(make(vec![face.map(|mut p| { p[0] = f32::NAN; p })]).is_none());
    let bins = make(vec![sea,face,roof]).unwrap();
    assert_eq!(bins.height,[5.,7.]);
    assert_eq!(bins.bytes.len(),8*SIDE*SIDE + 4*size_of::<Face>());
    for (row,i) in [0,1,SIDE,SIDE+1].into_iter().enumerate() {
        assert_eq!(bytemuck::pod_read_unaligned::<[u32;2]>(&bins.bytes[i*8..i*8+8]),[row as u32,1]);
        let start = 8*SIDE*SIDE + row*size_of::<Face>();
        assert_eq!(bytemuck::pod_read_unaligned::<Face>(&bins.bytes[start..start+size_of::<Face>()]),face);
    }
}

#[cfg(test)]
#[test]
fn regional_blades_octaves_match_near_raster_even_when_tiling_is_off() {
    // Run both actual octave selectors. Distinct synthetic plates isolate
    // the chart choice from filtering, BC precision, wear and colour grading.
    let sf = crate::look::ShaderFeatures {
        clump_sward: true, nature: crate::look::NATURE_TURF,
        ..crate::look::ShaderFeatures::NONE
    };
    let roots = crate::look::with_shader_features(sf, || blade_shader().unwrap());
    let mut src = String::from(r#"
struct Params { ring1: vec4f }
var<private> lb: Params;
const lb_pbr_albedo = 0u;
const lb_pbr_rhm = 1u;
const lb_pbr_samp = 0u;
const CC0_RUN_TILING = 64u;
fn cc0_on(bit: u32) -> bool { return bit == CC0_RUN_TILING && lb.ring1.x > 0.5; }
fn cs_pbr_blend_w(p: vec2f, tile: f32, off: f32) -> f32 { return p.x; }
fn cs_pbr_oct_uv(p: vec2f, tile: f32, ang: f32, off: vec2f) -> vec2f {
    return vec2f(select(0.6, 0.9, tile > 1.1));
}
fn sample_plate(tex: u32, smp: u32, uv: vec2f, l: i32, lod: f32) -> vec4f {
    return vec4f(uv.x);
}
struct Cc0Tap { alb: vec4f, n: vec2f, rough: f32, ao: f32 }
fn cc0_clump_sward_oct(p: vec2f, du: vec2f, dv: vec2f, l: i32, tile: f32, ang: f32, off: vec2f) -> Cc0Tap {
    let v = cs_pbr_oct_uv(p, tile, ang, off).x;
    return Cc0Tap(vec4f(v), vec2f(0.), v, 1.);
}
"#);
    src.push_str(&super::section(&roots, "fn cs_pbr_tap_cull(", "fn cs_sample_pbr_at(")
        .replace("textureSampleLevel(", "sample_plate("));
    src.push_str(super::section(crate::wgsl!("../../cc0.wgsl"),
        "fn cc0_sward_chart_tap(", "fn cc0_sward_material("));
    src.push_str(r#"
@group(0) @binding(0) var<storage, read_write> values: array<vec4f>;
@compute @workgroup_size(1)
fn furnace(@builtin(global_invocation_id) id: vec3u) {
    var phases = array<f32,5>(0., 0.0005, 0.25, 0.9995, 1.);
    let p = vec2f(phases[id.x], 0.);
    for (var i = 0u; i < 2u; i++) {
        lb.ring1 = vec4f(f32(i));
        let ground = cc0_sward_chart_tap(p, vec2f(0.), vec2f(0.), 0, 1., 0., 8.);
        let blade = cs_pbr_tap_cull(p, 0, 1., 0., 1.);
        values[id.x * 2u + i] = vec4f(blade.x, blade.w, ground.alb.x, ground.rough);
    }
}
"#);
    let Some(rows) = crate::metal_energy_tests::read_grid(src, 5, 1) else { return };
    assert_eq!(rows.len(), 5);
    for (row, active) in rows.iter().zip([0.6, 0.6, 0.675, 0.9, 0.9]) {
        for (&got, want) in row.iter().zip([0.6; 4].into_iter().chain([active; 4])) {
            assert!((got - want).abs() < 1e-5, "octave mismatch {row:?}, tiled {active}");
        }
    }
}

#[cfg(test)]
#[test]
fn regional_blades_root_shader_validates_both_species_inputs() {
    use wgpu::naga;
    for natural_grass in [false,true] {
        let sf = crate::look::ShaderFeatures {
            clump_sward:true, natural_grass, nature:crate::look::NATURE_TURF,
            ..crate::look::ShaderFeatures::NONE
        };
        crate::look::with_shader_features(sf,|| {
            let src = blade_shader().unwrap();
            let module = naga::front::wgsl::parse_str(&src).unwrap_or_else(|e| panic!("{}",e.emit_to_string(&src)));
            let info = naga::valid::Validator::new(naga::valid::ValidationFlags::all(),naga::valid::Capabilities::all())
                .validate(&module).unwrap_or_else(|e| panic!("{}",e.emit_to_string(&src)));
            assert_eq!(module.entry_points.len(),1);
            let main = info.get_entry_point(0);
            let mut used = module.global_variables.iter().filter_map(|(h,v)| {
                if main[h].is_empty() { return None; }
                v.binding.as_ref().map(|b|(b.group,b.binding))
            }).collect::<Vec<_>>();
            used.sort_unstable();
            assert_eq!(used, [0,4,5,10,11,12,13,14].map(|b|(0,b)));
        });
    }
}

pub(super) struct Paths {
    bytes: Vec<u8>,
    ways: Vec<u64>,
    // One reference per accepted linear segment into the existing grid.
    // Keep source order through cell duplication and exclude area masks.
    controls: Vec<strips::Control>,
    splines: splines::Report,
    asphalt: Vec<u64>,
    parking: Vec<u64>,
    inferred: Vec<u64>,
    masks: Vec<(u64, u64, bool)>,
    sources: Vec<u64>,
    offsets: Vec<u32>,
    segments: usize,
    finishes: u32,
    linear_finishes: u32,
    turf: Option<TurfAdmission>,
    blade_bounds: Option<[Vec2; 2]>,
}

fn projection(from: LocalFrame, survey: LocalFrame) -> [[f32; 4]; 2] {
    let origin = survey.local(from.world([0.; 3]));
    let cols = [[1., 0., 0.], [0., 1., 0.], [0., 0., 1.]].map(|v| survey.local(from.world(v)));
    [0, 2].map(|i| {
        let [x, y, z] = cols.map(|p| (p[i] - origin[i]) as f32);
        [x, y, z, origin[i] as f32]
    })
}

// A filtered boundary must be an exterior edge, or an exact pair that
// cancels. Check both directions for containment, T-junctions and split
// boundaries. Within the 4 km frame one millimetre exceeds f32 rounding
// on both endpoints, so ambiguous near-matches also decline the overlay.
fn outside(a: &[[f64; 2]], b: &[[f64; 2]]) -> bool {
    use glam::DVec2;
    for edge in a.windows(2) {
        let p = DVec2::from_array(edge[0]);
        let q = DVec2::from_array(edge[1]);
        let mid = (p + q) * 0.5;
        let mut shared = false;
        let mut inside = false;
        for other in b.windows(2) {
            let c = DVec2::from_array(other[0]);
            let d = DVec2::from_array(other[1]);
            if (p == c && q == d) || (p == d && q == c) {
                shared = true;
                continue;
            }
            let cd = d - c;
            if p != c && p != d {
                let t = ((p - c).dot(cd) / cd.length_squared()).clamp(0., 1.);
                if p.distance_squared(c + cd * t) < 1e-6 {
                    return false;
                }
            }
            let pq = q - p;
            if pq.perp_dot(c - p) * pq.perp_dot(d - p) < 0.
                && cd.perp_dot(p - c) * cd.perp_dot(q - c) < 0.
            {
                return false;
            }
            if (c.y > mid.y) != (d.y > mid.y) && c.x + cd.x * (mid.y - c.y) / cd.y > mid.x {
                inside = !inside;
            }
        }
        // With crossings and non-endpoint contacts ruled out, an unmatched
        // edge's open interval lies entirely on the same side.
        if !shared && inside {
            return false;
        }
    }
    true
}

// The parking survey admits simple, isolated ways only. Unlike adjoining
// road outlines they cannot own a common endpoint, edge or interior.
fn isolated(a: &[[f64; 2]], b: &[[f64; 2]]) -> bool {
    !a.iter().any(|p| b.contains(p)) && outside(a, b) && outside(b, a)
}

fn simple_lot(ring: &[[f64; 2]]) -> bool {
    use glam::DVec2;
    if !(4..=256).contains(&ring.len())
        || ring.first() != ring.last()
        || ring.iter().flatten().any(|v| !v.is_finite() || v.abs() > 4096.)
    {
        return false;
    }
    let count = ring.len() - 1;
    for (i, edge) in ring.windows(2).enumerate() {
        let p = DVec2::from_array(edge[0]);
        let q = DVec2::from_array(edge[1]);
        let pq = q - p;
        if pq.length_squared() < 1e-6 {
            return false;
        }
        for (j, other) in ring.windows(2).enumerate() {
            if i == j || i == (j + 1) % count {
                continue;
            }
            // Every vertex must clear every nonincident edge, including
            // a reversal along a neighbouring segment. One millimetre is
            // larger than the f32 endpoint uncertainty over this chart.
            let c = DVec2::from_array(other[0]);
            let d = DVec2::from_array(other[1]);
            let cd = d - c;
            if cd.length_squared() < 1e-6 {
                return false;
            }
            let t = ((p - c).dot(cd) / cd.length_squared()).clamp(0., 1.);
            if p.distance_squared(c + cd * t) < 1e-6
                || (pq.perp_dot(c - p) * pq.perp_dot(d - p) < 0.
                    && cd.perp_dot(p - c) * cd.perp_dot(q - c) < 0.)
            {
                return false;
            }
        }
    }
    true
}

impl Paths {
    #[cfg(test)]
    fn new(frame: LocalFrame, survey: LocalFrame, paths: Vec<SurveyedPath<'_>>) -> Option<Self> {
        Self::with_areas(frame, survey, &paths, &[])
    }

    #[cfg(test)]
    fn with_areas(
        frame: LocalFrame,
        survey: LocalFrame,
        paths: &[SurveyedPath<'_>],
        areas: &[Asphalt<'_>],
    ) -> Option<Self> {
        Self::with_masks(frame, survey, paths, areas, &[])
    }

    fn with_masks(
        frame: LocalFrame,
        survey: LocalFrame,
        paths: &[SurveyedPath<'_>],
        areas: &[Asphalt<'_>],
        exclusions: &[Exclusion<'_>],
    ) -> Option<Self> {
        if !areas.is_empty()
            && let Some(grid) = Self::pack(frame, survey, paths, areas, exclusions, &[], None)
        {
            return Some(grid);
        }
        // An invalid or over-budget outline cannot evict measured paths.
        Self::pack(frame, survey, paths, &[], &[], &[], None)
    }

    fn with_parking(
        frame: LocalFrame,
        survey: LocalFrame,
        paths: &[SurveyedPath<'_>],
        areas: &[Asphalt<'_>],
        exclusions: &[Exclusion<'_>],
        parking: &[Parking<'_>],
    ) -> Option<Self> {
        // Adding a distant outline can change cell size and occupancy.
        // Establish baseline admission independently. Neither a failed
        // road survey nor a rejected lot may displace an existing finish.
        let base = Self::with_masks(frame, survey, paths, areas, exclusions);
        if parking.is_empty()
            || areas.len() + parking.len() > 32
            || (!paths.is_empty() && base.is_none())
            || base.as_ref().map_or(0, |p| p.asphalt.len()) != areas.len()
            || base.as_ref().map_or(0, |p| p.masks.len()) != exclusions.len()
        {
            return base;
        }
        Self::pack(frame, survey, paths, areas, exclusions, parking, None).or(base)
    }

    fn with_turf(
        frame: LocalFrame,
        survey: LocalFrame,
        paths: &[SurveyedPath<'_>],
        areas: &[Asphalt<'_>],
        exclusions: &[Exclusion<'_>],
        parking: &[Parking<'_>],
        turf: &SurveyedTurf<'_>,
    ) -> Option<Self> {
        let base = Self::with_parking(frame, survey, paths, areas, exclusions, parking);
        if turf.areas.is_empty()
            || (!paths.is_empty() && base.is_none())
            || base.as_ref().map_or(0, |p| p.asphalt.len()) != areas.len()
            || base.as_ref().map_or(0, |p| p.masks.len()) != exclusions.len()
            || base.as_ref().map_or(0, |p| p.parking.len()) != parking.len()
        {
            return base;
        }
        // Optional turf can consume spare grid capacity but never displace
        // an already admitted line, road, parking or asphalt-exclusion row.
        let Some(mut extended) = Self::pack(frame, survey, paths, areas, exclusions, parking, Some(turf)) else {
            return base;
        };
        // An optional extended RT tail can exceed the device binding or
        // cut budget. Retain the original bounded grid, with its exact
        // ordinary spans, for a V1 trace fallback.
        extended.turf.as_mut()?.ordinary_grid = base.map(|grid| grid.bytes);
        Some(extended)
    }

    pub(in crate::planet) fn has_turf(&self) -> bool {
        self.turf.is_some()
    }

    fn ordinary_trace_grid(&self) -> Option<&[u8]> {
        self.turf.as_ref()?.ordinary_grid.as_deref()
    }

    fn pack(
        frame: LocalFrame,
        survey: LocalFrame,
        paths: &[SurveyedPath<'_>],
        areas: &[Asphalt<'_>],
        exclusions: &[Exclusion<'_>],
        parking: &[Parking<'_>],
        turf: Option<&SurveyedTurf<'_>>,
    ) -> Option<Self> {
        if (paths.is_empty() && areas.is_empty() && parking.is_empty() && turf.is_none())
            || paths.len() + areas.len() + exclusions.len() + parking.len() > MAX_SEGMENTS
        {
            return None;
        }
        // Do not carry a projected local map across the globe or the antipode.
        let anchor = survey.local(frame.world([0.; 3]));
        if anchor
            .into_iter()
            .any(|v| !v.is_finite() || v.abs() > 8192.)
        {
            return None;
        }
        let mut lo = Vec2::splat(f32::INFINITY);
        let mut hi = Vec2::splat(f32::NEG_INFINITY);
        let mut strokes = Vec::new();
        let mut ways = Vec::new();
        let mut controls = Vec::new();
        let mut finishes = 0;
        for path in paths {
            if !(0.1..=32.).contains(&path.width_m)
                || path.points.len() < 2
                || path.points.len() - 1 > MAX_SEGMENTS - strokes.len()
                || ways.last() == Some(&path.key)
            {
                return None;
            }
            let before = strokes.len();
            for (segment, pair) in path.points.windows(2).enumerate() {
                let a = Vec2::from_array(pair[0].map(|v| v as f32));
                let b = Vec2::from_array(pair[1].map(|v| v as f32));
                if !a.is_finite() || !b.is_finite() || a.abs().max(b.abs()).max_element() > 4096. {
                    return None;
                }
                let d = b - a;
                let l2 = d.length_squared();
                if l2 < 0.0001 {
                    continue;
                }
                controls.push(strips::Control {
                    way: ways.len() as u16, segment: segment as u16, cell: 0, row: 0,
                });
                let radius = path.width_m as f32 * 0.5;
                let pad = Vec2::splat(radius + 1.);
                let min = a.min(b) - pad;
                let max = a.max(b) + pad;
                lo = lo.min(min);
                hi = hi.max(max);
                strokes.push((
                    min,
                    max,
                    Stroke {
                        ends: [a.x, a.y, d.x, d.y],
                        data: [radius, l2.recip(), path.finish as u32 as f32, 0.],
                    },
                ));
            }
            if strokes.len() > before {
                ways.push(path.key);
                finishes |= 1 << path.finish as u32;
            }
        }
        let linear_finishes = finishes;
        let segments = strokes.len();
        let mut asphalt = Vec::new();
        let mut inferred = Vec::new();
        let mut sources = Vec::new();
        let mut offsets = Vec::new();
        let mut edges = std::collections::BTreeMap::new();
        let mut remaining = MAX_SEGMENTS - segments;
        for (i, &(key, ring, evidence, infer)) in areas.iter().enumerate() {
            if key == 0
                || asphalt.last().is_some_and(|&prev| prev >= key)
                || ways.binary_search(&key).is_ok()
                || ring.len() < 4
                || ring.first() != ring.last()
                || evidence.is_empty()
                || evidence.len() > MAX_SEGMENTS - sources.len()
                || evidence[0] == 0
                || !evidence.windows(2).all(|w| w[0] < w[1])
            {
                return None;
            }
            remaining = remaining.checked_sub(ring.len() - 1)?;
            let twice_area = ring
                .windows(2)
                .map(|p| p[0][0] * p[1][1] - p[1][0] * p[0][1])
                .sum::<f64>();
            if !twice_area.is_finite() || twice_area.abs() < 1e-6 {
                return None;
            }
            if areas[..i]
                .iter()
                .any(|&(_, prev, _, _)| !outside(ring, prev) || !outside(prev, ring))
            {
                return None;
            }
            // Normalise winding, then cancel shared edges before filtering.
            // Adjacent outlines must never show a strip of bare soil.
            for pair in ring.windows(2) {
                let to_key =
                    |p: [f64; 2]| p.map(|c| if c == 0. { 0 } else { (c as f32).to_bits() });
                let a = to_key(pair[0]);
                let b = to_key(pair[1]);
                let winding = if twice_area > 0. { 1 } else { -1 };
                let direction = if a < b { winding } else { -winding };
                if let Some(prev) = edges.insert((a.min(b), a.max(b)), direction) {
                    if prev != -direction {
                        return None;
                    }
                    edges.insert((a.min(b), a.max(b)), 0);
                }
            }
            asphalt.push(key);
            if infer {
                inferred.push(key);
            }
            sources.extend_from_slice(evidence);
            offsets.push(sources.len() as u32);
            finishes |= 1 << PathFinish::Asphalt as u32;
        }
        let mut boundaries = Vec::new();
        for ((start, end), winding) in edges {
            if winding != 0 {
                boundaries.push((
                    Vec2::from_array(start.map(f32::from_bits)),
                    Vec2::from_array(end.map(f32::from_bits)),
                    winding as f32,
                    0.,
                ));
            }
        }
        // Keep the exclusion winding independent of the asphalt winding.
        // A cutout can extend beyond the road and never creates pavement.
        let mut masks = Vec::new();
        let mut relation = None;
        for &(id, way, inner, ring) in exclusions {
            if id == 0
                || way == 0
                || ring.len() < 4
                || ring.first() != ring.last()
                || (inner && relation != Some(id))
            {
                return None;
            }
            remaining = remaining.checked_sub(ring.len() - 1)?;
            let twice_area = ring
                .windows(2)
                .map(|p| p[0][0] * p[1][1] - p[1][0] * p[0][1])
                .sum::<f64>();
            if !twice_area.is_finite() || twice_area.abs() < 1e-6 {
                return None;
            }
            relation = Some(id);
            masks.push((id, way, inner));
            let winding = if (twice_area > 0.) != inner { 1. } else { -1. };
            for edge in ring.windows(2) {
                boundaries.push((
                    Vec2::from_array(edge[0].map(|v| v as f32)),
                    Vec2::from_array(edge[1].map(|v| v as f32)),
                    winding,
                    1.,
                ));
            }
        }
        // Base rings have already been bounded. Append only disjoint
        // pavement. The shader can now use the identical winding, linear
        // path priority, physical atlas and exclusion test for both uses.
        let mut lots = Vec::with_capacity(parking.len());
        for (i, &(key, ring)) in parking.iter().enumerate() {
            if key == 0
                || lots.last().is_some_and(|&prev| prev >= key)
                || paths.iter().any(|p| p.key == key)
                || asphalt.binary_search(&key).is_ok()
                || sources.contains(&key)
                || masks.iter().any(|&(_, way, _)| way == key)
                || !simple_lot(ring)
            {
                return None;
            }
            remaining = remaining.checked_sub(ring.len() - 1)?;
            if areas.iter().any(|&(_, other, _, _)| !isolated(ring, other))
                || exclusions.iter().any(|&(_, _, _, other)| !isolated(ring, other))
                || parking[..i].iter().any(|&(_, other)| !isolated(ring, other))
            {
                return None;
            }
            let twice_area = ring
                .windows(2)
                .map(|p| p[0][0] * p[1][1] - p[1][0] * p[0][1])
                .sum::<f64>();
            if twice_area.abs() < 1e-6 {
                return None;
            }
            let winding = twice_area.signum() as f32;
            for edge in ring.windows(2) {
                boundaries.push((
                    Vec2::from_array(edge[0].map(|v| v as f32)),
                    Vec2::from_array(edge[1].map(|v| v as f32)),
                    winding,
                    0.,
                ));
            }
            lots.push(key);
            finishes |= 1 << PathFinish::Asphalt as u32;
        }
        let turf = if let Some(turf) = turf {
            let hash: [u8; 64] = turf.source_sha256.as_bytes().try_into().ok()?;
            let bounds: [[f64; 2]; 5] = turf.bounds.try_into().ok()?;
            if !hash.iter().all(|b| b.is_ascii_hexdigit())
                || turf.areas.is_empty()
                || turf.areas.len() + turf.exclusions.len() + turf.uncertain_paths.len() > 32
                || !simple_lot(turf.bounds)
            {
                return None;
            }
            // Area classes 0/1 are the existing asphalt and its masks.
            // Separate 2/3/4 are positive turf, veto rings and survey clip.
            let mut ring = |outline: &[[f64; 2]], class: f32| {
                if !simple_lot(outline) { return None; }
                remaining = remaining.checked_sub(outline.len() - 1)?;
                let winding = outline.windows(2)
                    .map(|p| p[0][0] * p[1][1] - p[1][0] * p[0][1]).sum::<f64>();
                if !winding.is_finite() || winding.abs() < 1e-6 { return None; }
                for edge in outline.windows(2) {
                    boundaries.push((Vec2::from_array(edge[0].map(|x| x as f32)),
                                     Vec2::from_array(edge[1].map(|x| x as f32)),
                                     winding.signum() as f32, class));
                }
                Some(())
            };
            ring(turf.bounds, 4.)?;
            let mut ids = Vec::new();
            let mut vetoes = Vec::new();
            for (outlines, class, keys) in [(&turf.areas, 2., &mut ids), (&turf.exclusions, 3., &mut vetoes)] {
                for &(key, outline) in outlines {
                    if key == 0 || keys.last().is_some_and(|&previous| previous >= key) { return None; }
                    ring(outline, class)?;
                    keys.push(key);
                }
            }
            if ids.iter().any(|k| vetoes.binary_search(k).is_ok()) { return None; }
            let mut unknown = Vec::new();
            for &(key, points, radius) in &turf.uncertain_paths {
                if key == 0 || unknown.last().is_some_and(|&previous| previous >= key)
                    || points.len() < 2 || !(0.05..=16.).contains(&radius)
                    || ids.binary_search(&key).is_ok() || vetoes.binary_search(&key).is_ok()
                {
                    return None;
                }
                remaining = remaining.checked_sub(points.len() - 1)?;
                for pair in points.windows(2) {
                    let a = Vec2::from_array(pair[0].map(|x| x as f32));
                    let b = Vec2::from_array(pair[1].map(|x| x as f32));
                    let d = b - a;
                    let l2 = d.length_squared();
                    if !a.is_finite() || !b.is_finite() || a.abs().max(b.abs()).max_element() > 4096.
                        || l2 < 1e-6
                    {
                        return None;
                    }
                    let pad = Vec2::splat(radius as f32 + 1.);
                    let min = a.min(b) - pad;
                    let max = a.max(b) + pad;
                    lo = lo.min(min);
                    hi = hi.max(max);
                    strokes.push((min, max, Stroke {
                        ends: [a.x, a.y, d.x, d.y],
                        data: [radius as f32, l2.recip(), -1., 0.],
                    }));
                }
                unknown.push(key);
            }
            Some(TurfAdmission { source_sha256: hash, bounds, areas: ids,
                                 exclusions: vetoes, uncertain_paths: unknown, ordinary_grid: None })
        } else { None };
        for (a, b, winding, mask) in boundaries {
            let l2 = (b - a).length_squared();
            if !a.is_finite()
                || !b.is_finite()
                || a.abs().max(b.abs()).max_element() > 4096.
                || l2 < 1e-6
            {
                return None;
            }
            let min = a.min(b) - Vec2::ONE;
            let max = a.max(b) + Vec2::ONE;
            lo = lo.min(min);
            hi = hi.max(max);
            strokes.push((
                min,
                max,
                Stroke {
                    ends: [a.x, a.y, b.x, b.y],
                    data: [0., l2.recip(), mask, winding],
                },
            ));
        }
        if strokes.is_empty() {
            return None;
        }
        let step = ((hi - lo).max_element() / SIDE as f32).ceil().max(8.);
        let cell = |v: Vec2| {
            ((v - lo) / step)
                .min(Vec2::splat((SIDE - 1) as f32))
                .as_uvec2()
        };
        let mut lists = vec![Vec::new(); SIDE * SIDE];
        let mut total = 0;
        for (i, &(min, max, stroke)) in strokes.iter().enumerate() {
            let mut a = cell(min);
            if let Some(control) = controls.get_mut(i) {
                let k = a.y as usize * SIDE + a.x as usize;
                control.cell = k as u16;
                control.row = lists[k].len() as u16;
            }
            // Any cell to the west may cross this edge on its ray to +X.
            if stroke.data[3] != 0. {
                a.x = 0;
            }
            let b = cell(max);
            for y in a.y..=b.y {
                for x in a.x..=b.x {
                    let list = &mut lists[y as usize * SIDE + x as usize];
                    if list.len() == MAX_PER_CELL || total == MAX_REFS {
                        return None;
                    }
                    list.push(stroke);
                    total += 1;
                }
            }
        }
        let mut bytes = Vec::with_capacity(48 + 8 * lists.len() + size_of::<Stroke>() * total);
        bytes.extend_from_slice(bytemuck::bytes_of(&projection(frame, survey)));
        bytes.extend_from_slice(bytemuck::bytes_of(&[lo.x, lo.y, step.recip(), if turf.is_some() { 1. } else { 0. }]));
        let mut start = 0u32;
        for list in &lists {
            let count = list.len() as u32;
            bytes.extend_from_slice(bytemuck::bytes_of(&[start, count]));
            start += count;
        }
        for list in lists {
            bytes.extend_from_slice(bytemuck::cast_slice(&list));
        }
        Some(Self {
            bytes,
            ways,
            controls,
            splines: Default::default(),
            segments,
            asphalt,
            parking: lots,
            inferred,
            masks,
            sources,
            offsets,
            finishes,
            linear_finishes,
            turf,
            blade_bounds: None,
        })
    }

    pub(super) fn bytes(&self) -> usize {
        self.bytes.len()
            + size_of_val(&self.ways[..])
            + size_of_val(&self.controls[..])
            + self.splines.bytes()
            + size_of_val(&self.asphalt[..])
            + size_of_val(&self.parking[..])
            + size_of_val(&self.inferred[..])
            + size_of_val(&self.masks[..])
            + size_of_val(&self.sources[..])
            + size_of_val(&self.offsets[..])
            + self.turf.as_ref().map_or(0, |t| size_of::<TurfAdmission>()
                + size_of_val(&t.areas[..]) + size_of_val(&t.exclusions[..])
                + size_of_val(&t.uncertain_paths[..])
                + t.ordinary_grid.as_ref().map_or(0, Vec::len))
    }

    pub(super) fn upload(&self, d: &wgpu::Device) -> Option<Bindings> {
        let limits = d.limits();
        if limits.max_storage_buffers_per_shader_stage < 18
            || limits.max_bind_groups < 3
            || limits.max_uniform_buffers_per_shader_stage < 6
            || u64::from(limits.max_storage_buffer_binding_size) < self.bytes.len() as u64
        {
            return None;
        }
        let label = Some("regional surveyed paths");
        let layout = d.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label,
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
            ],
        });
        let buffer = d.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label,
            contents: &self.bytes,
            usage: wgpu::BufferUsages::STORAGE,
        });
        let fallback = Bindings::group(d, &layout, &buffer, [-1; 4]);
        Some(Bindings {
            layout,
            buffer,
            fallback,
            candidates: Default::default(),
            ready: Default::default(),
            bound: Default::default(),
        })
    }

    pub(super) fn status(&self, r: &crate::Renderer, bound: [i32; 4]) -> serde_json::Value {
        let sources = SCANS
            .iter()
            .enumerate()
            .filter(|(i, _)| self.finishes & (1 << i) != 0)
            .map(|(i, name)| {
                let layer = cc0::layer_of(name);
                serde_json::json!({
                    "name": name, "layer": layer,
                    "linear": self.linear_finishes & (1 << i) != 0,
                    "last_bound": layer.is_some_and(|id| bound[i] >= 0 && bound[i] as u32 == id),
                    "backing": layer.map(|id| r.cc0.material_layer_status(id).json()),
                })
            })
            .collect::<Vec<_>>();
        serde_json::json!({
            "ways": self.ways, "segments": self.segments,
            "splines": self.splines.status(bound),
            "asphalt_areas": self.asphalt,
            "asphalt_parking": self.parking,
            "asphalt_exclusion_rings": self.masks,
            "asphalt_inferred_from_centrelines": self.inferred,
            "asphalt_centreline_ids": self.sources,
            "asphalt_centreline_ends": self.offsets,
            "turf_grid": self.turf.as_ref().map(|t| serde_json::json!({
                "source_sha256": std::str::from_utf8(&t.source_sha256).ok(),
                "survey_bounds_xz_m": t.bounds,
                "areas": t.areas, "exclusions": t.exclusions,
                "uncertain_paths": t.uncertain_paths,
                "ordinary_fallback_grid_bytes": t.ordinary_grid.as_ref().map_or(0, Vec::len),
                "scope": "Positive grass way mask within the map bounds. Grid admission alone is not texture readiness or visible turf."
            })),
            "grid_bytes": self.bytes.len(), "scans": sources,
        })
    }
}

pub(in crate::planet) struct Bindings {
    pub(in crate::planet) layout: wgpu::BindGroupLayout,
    buffer: wgpu::Buffer,
    fallback: wgpu::BindGroup,
    candidates: std::sync::OnceLock<[Option<u32>; 4]>,
    ready: std::sync::OnceLock<(wgpu::BindGroup, [i32; 4])>,
    bound: std::sync::atomic::AtomicBool,
}

// finish() enables the table before publish_material_layer_status() installs
// the immutable receipt vector. A single ready receipt witnesses publication.
// Resolve *all* IDs after that witness, never cache a partially observed row.
fn after_publication<T>(
    candidates: &[Option<u32>; 4],
    mut status: impl FnMut(u32) -> cc0::LayerStatus,
    build: impl FnOnce() -> T,
) -> Option<T> {
    candidates.iter().flatten().any(|&id| usable(status(id))).then(build)
}

fn usable(row: cc0::LayerStatus) -> bool {
    row.ready() && !matches!(row.source, cc0::LayerSource::Neutral | cc0::LayerSource::Unavailable)
}

fn resolve_ids(logical: [Option<u32>; 4], mut status: impl FnMut(u32) -> cc0::LayerStatus) -> [i32; 4] {
    logical.map(|layer| layer.filter(|&id| usable(status(id))).map_or(-1, |id| id as i32))
}

impl Bindings {
    fn group(
        d: &wgpu::Device,
        layout: &wgpu::BindGroupLayout,
        buffer: &wgpu::Buffer,
        ids: [i32; 4],
    ) -> wgpu::BindGroup {
        let label = Some("published regional path layers");
        let layers = d.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label,
            contents: bytemuck::bytes_of(&ids),
            usage: wgpu::BufferUsages::UNIFORM,
        });
        d.create_bind_group(&wgpu::BindGroupDescriptor {
            label,
            layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: layers.as_entire_binding(),
                },
            ],
        })
    }

    pub(in crate::planet) fn query_buffer(&self) -> &wgpu::Buffer {
        &self.buffer
    }

    pub(in crate::planet) fn layer_ids(renderer: &crate::Renderer) -> [i32; 4] {
        if !renderer.cc0.is_on() {
            return [-1; 4];
        }
        resolve_ids(SCANS.map(cc0::layer_of), |id| renderer.cc0.material_layer_status(id))
    }

    pub(super) fn gpu_bytes(&self) -> u64 {
        self.query_buffer().size() + 16 + 16 * u64::from(self.ready.get().is_some())
    }

    pub(super) fn last_bound_ids(&self) -> [i32; 4] {
        if self.bound.load(std::sync::atomic::Ordering::Acquire) {
            return self.ready.get().map_or([-1; 4], |(_, ids)| *ids);
        }
        [-1; 4]
    }

    pub(super) fn bind(&self, pass: &mut wgpu::RenderPass<'_>, renderer: &crate::Renderer) {
        let installed = if !renderer.cc0.is_on() {
            None
        } else {
            self.ready.get().or_else(|| {
                // If all sources stay missing, only recheck four receipts.
                // Keep the existing fallback without any new GPU allocation.
                after_publication(
                    self.candidates.get_or_init(|| SCANS.map(cc0::layer_of)),
                    |id| renderer.cc0.material_layer_status(id),
                    || self.ready.get_or_init(|| {
                        let ids = Self::layer_ids(renderer);
                        (Self::group(&renderer.look.device, &self.layout, self.query_buffer(), ids), ids)
                    }),
                )
            })
        };
        pass.set_bind_group(2, installed.map_or(&self.fallback, |(group, _)| group), &[]);
        self.bound.store(installed.is_some(), std::sync::atomic::Ordering::Release);
    }
}

impl Scene {
    /// A cut either publishes a complete bounded grid or keeps its ordinary
    /// ground intact. No second walk or ray surface is introduced.
    pub fn with_surveyed_paths(self, survey: LocalFrame, paths: Vec<SurveyedPath<'_>>) -> Self {
        self.with_surveyed_finishes(survey, paths, Vec::new())
    }

    /// Area tuples are ordered by OSM way ID and carry a closed east/south
    /// outline, the supporting asphalt centreline IDs and a boolean that
    /// distinguishes a centreline inference from a tagged polygon.
    pub fn with_surveyed_finishes(
        self,
        survey: LocalFrame,
        paths: Vec<SurveyedPath<'_>>,
        areas: Vec<(u64, &[[f64; 2]], &[u64], bool)>,
    ) -> Self {
        self.with_surveyed_finishes_and_masks(survey, paths, areas, Vec::new())
    }

    /// Masks are validated by the regional loader. Each relation starts
    /// with an outer member followed by its disjoint inner rings.
    pub fn with_surveyed_finishes_and_masks(
        self,
        survey: LocalFrame,
        paths: Vec<SurveyedPath<'_>>,
        areas: Vec<(u64, &[[f64; 2]], &[u64], bool)>,
        masks: Vec<(u64, u64, bool, &[[f64; 2]])>,
    ) -> Self {
        self.with_surveyed_finishes_masks_and_parking(survey, paths, areas, masks, Vec::new())
    }

    /// Parking comes last in the grid budget. The caller certifies explicit
    /// on-grade asphalt parking ways in strictly increasing ID order, with
    /// closed east/south rings in the same metre survey as the road outlines.
    pub fn with_surveyed_finishes_masks_and_parking(
        self,
        survey: LocalFrame,
        paths: Vec<SurveyedPath<'_>>,
        areas: Vec<(u64, &[[f64; 2]], &[u64], bool)>,
        masks: Vec<(u64, u64, bool, &[[f64; 2]])>,
        parking: Vec<(u64, &[[f64; 2]])>,
    ) -> Self {
        self.with_surveyed_ground(survey, paths, areas, masks, parking, None, Some(false))
    }

    /// Optional positive turf on the same terrain and survey chart; no
    /// blade roots beyond its positive coverage. The caller supplies an authenticated source and a
    /// conservative extent. Existing surveyed material priorities prevail.
    pub fn with_surveyed_turf(
        self,
        survey: LocalFrame,
        paths: Vec<SurveyedPath<'_>>,
        areas: Vec<Asphalt<'_>>,
        masks: Vec<Exclusion<'_>>,
        parking: Vec<Parking<'_>>,
        turf: SurveyedTurf<'_>,
    ) -> Self {
        self.with_surveyed_ground(survey, paths, areas, masks, parking, Some(turf), Some(false))
    }

    /// Cook the selected centreline once for both the ordinary and clustered
    /// terrain. An unavailable setting or an over-budget fit keeps the survey.
    #[allow(clippy::too_many_arguments)]
    pub fn with_surveyed_ground(
        mut self,
        survey: LocalFrame,
        mut paths: Vec<SurveyedPath<'_>>,
        areas: Vec<Asphalt<'_>>,
        masks: Vec<Exclusion<'_>>,
        parking: Vec<Parking<'_>>,
        turf: Option<SurveyedTurf<'_>>,
        splines: Option<bool>,
    ) -> Self {
        if let Some(surface) = &mut self.surface {
            paths.sort_unstable_by_key(|p| p.key);
            surface.paths_requested = paths.len();
            let pack = |lines: &[SurveyedPath<'_>]| match &turf {
                Some(grass) => Paths::with_turf(self.frame, survey, lines, &areas, &masks, &parking, grass),
                None => Paths::with_parking(self.frame, survey, lines, &areas, &masks, &parking),
            };
            surface.paths = splines::cook(&paths, splines, pack, |grid| {
                grid.asphalt.len() == areas.len() && grid.masks.len() == masks.len()
                    && grid.parking.len() == parking.len() && grid.has_turf() == turf.is_some()
            });
            if let Some(grass) = &turf && let Some(grid) = surface.paths.as_mut().filter(|p| p.has_turf()) {
                grid.blade_bounds = Some(turf_bounds(grass));
            }
        }
        self.refresh_path_clusters();
        self
    }

    pub fn surveyed_turf_ways(&self) -> &[u64] {
        self.surface.as_ref().and_then(|s| s.paths.as_ref())
            .and_then(|p| p.turf.as_ref()).map_or(&[], |t| t.areas.as_slice())
    }

    /// Accepted parking ways, independent of backing readiness and visibility.
    pub fn surveyed_asphalt_parking(&self) -> &[u64] {
        self.surface
            .as_ref()
            .and_then(|s| s.paths.as_ref())
            .map_or(&[], |p| p.parking.as_slice())
    }

    pub fn surveyed_asphalt_areas(&self) -> &[u64] {
        self.surface
            .as_ref()
            .and_then(|s| s.paths.as_ref())
            .map_or(&[], |p| p.asphalt.as_slice())
    }

    pub fn surveyed_paths(&self) -> &[u64] {
        self.surface
            .as_ref()
            .and_then(|s| s.paths.as_ref())
            .map_or(&[], |p| p.ways.as_slice())
    }
}

/// Bind the same read-only grid as ground_paths. Callers supply their own
/// binding declarations and the active IDs. No textures or feedback here.
pub(super) fn query_shader() -> String {
    let cells = SIDE * SIDE;
    let mut src = format!("\nconst PATH_SIDE = {SIDE}u;\nconst PATH_CELLS = {cells}u;\nconst PATH_MAX_PER_CELL = {MAX_PER_CELL}u;\nconst PATH_MAX_REFS = {MAX_REFS}u;\n");
    src.push_str(crate::wgsl!("paths_query.wgsl"));
    src
}

pub(super) fn shader(turf: bool) -> String {
    let mut src = query_shader();
    src.push_str(crate::wgsl!("paths_table.wgsl"));
    let (prefix, rest) = crate::wgsl!("paths.wgsl")
        .split_once("// SURVEYED_TURF_BEGIN").expect("path material hook");
    let (grass, suffix) = rest.split_once("// SURVEYED_TURF_END").expect("turf boundary");
    src.push_str(prefix);
    if turf { src.push_str(grass); }
    src.push_str(suffix);
    src
}

pub(super) const FINISH: &str = r#"
        if (!early) {
            let path = path_sample(v.eye_ray + look.cam_pos.xyz, transpose(basis) * dx, transpose(basis) * dy, v.height_m, distance_m);
            if (path.cover > 0.) {
                let w = weight * path.cover;
                let top = normalize(n0 + (path.slope - n0 * dot(n0, path.slope)));
                n = normalize(mix(n, top, w));
                albedo = mix(albedo, path.albedo, w);
                rough = mix(rough, path.rough, w);
                ao = mix(ao, path.ao, w);
            }
        }
"#;

#[cfg(test)]
mod tests {
    use super::*;
    use eo_data::planet::GeoPos;

    fn frame(lon: f64) -> LocalFrame {
        LocalFrame::at(GeoPos::new(-35.278, lon, 0.).unwrap())
    }

    fn line(key: u64, points: &[[f64; 2]]) -> SurveyedPath<'_> {
        SurveyedPath {
            key,
            points,
            width_m: 2.,
            finish: PathFinish::Concrete,
        }
    }

    fn sample(paths: &Paths, point: Vec2) -> f32 {
        let bytes = paths.bytes.as_slice();
        let [x, y, inverse, _]: [f32; 4] = bytemuck::pod_read_unaligned(&bytes[32..48]);
        let cell = ((point - Vec2::new(x, y)) * inverse).floor();
        if cell.min_element() < 0. || cell.max_element() >= SIDE as f32 {
            return f32::NEG_INFINITY;
        }
        let offset = 48 + (cell.y as usize * SIDE + cell.x as usize) * 8;
        let [index, count]: [u32; 2] = bytemuck::pod_read_unaligned(&bytes[offset..offset + 8]);
        (index..index + count)
            .map(|idx| {
                let at = 48 + 8 * SIDE * SIDE + idx as usize * 32;
                let s: Stroke = bytemuck::pod_read_unaligned(&bytes[at..at + 32]);
                if s.data[3] != 0. {
                    return f32::NEG_INFINITY;
                }
                let [x, y, dx, dy] = s.ends;
                let d = Vec2::new(dx, dy);
                let p = point - Vec2::new(x, y);
                s.data[0] - (p - d * (p.dot(d) * s.data[1]).clamp(0., 1.)).length()
            })
            .fold(f32::NEG_INFINITY, f32::max)
    }

    #[test]
    fn surveyed_asphalt_rejects_overlaps_and_partial_shared_edges() {
        let f = frame(149.1);
        let square = [[0., 0.], [10., 0.], [10., 10.], [0., 10.], [0., 0.]];
        let pts = [[-2., 2.], [12., 2.]];
        let original = Paths::new(f, f, vec![line(1, &pts)]).unwrap();
        let check = |other: &[[f64; 2]]| {
            let areas: &[Asphalt<'_>] = &[(4, &square, &[14], true), (5, other, &[15], true)];
            let grid = Paths::with_areas(f, f, &[line(1, &pts)], areas).unwrap();
            assert!(grid.asphalt.is_empty());
            assert_eq!(grid.bytes, original.bytes);
        };
        // True crossings with all vertices outside, containment and duplicate.
        check(&[[-1., 3.], [11., 3.], [11., 6.], [-1., 6.], [-1., 3.]]);
        check(&[[1., 1.], [2., 1.], [2., 2.], [1., 2.], [1., 1.]]);
        check(&square);
        // A partial side, an extra subdivision, a T contact and a chord
        // through the interior whose endpoints both coincide with corners.
        check(&[[10., 0.], [15., 0.], [15., 4.], [10., 4.], [10., 0.]]);
        check(&[
            [10., 0.],
            [15., 0.],
            [15., 10.],
            [10., 10.],
            [10., 6.],
            [10., 0.],
        ]);
        check(&[[10., 5.], [15., 0.], [15., 10.], [10., 5.]]);
        check(&[[0., 0.], [10., 10.], [0., 10.], [0., 0.]]);
        let next = [[10., 0.], [15., 0.], [15., 10.], [10., 10.], [10., 0.]];
        let adjacent: &[Asphalt<'_>] = &[(4, &square, &[14], true), (5, &next, &[15], false)];
        let grid = Paths::with_areas(f, f, &[], adjacent).unwrap();
        assert_eq!(grid.asphalt, [4, 5]);
        assert_eq!(grid.inferred, [4]);
    }

    #[test]
    fn surveyed_asphalt_subtracts_multipolygons_without_filling_exterior() {
        let f = frame(149.1);
        let area = [[0., 0.], [40., 0.], [40., 40.], [0., 40.], [0., 0.]];
        let outer = [[10., 5.], [50., 5.], [50., 35.], [10., 35.], [10., 5.]];
        let hole = [[20., 15.], [30., 15.], [30., 25.], [20., 25.], [20., 15.]];
        let areas: &[Asphalt<'_>] = &[(4, &area, &[14], false)];
        let masks: &[Exclusion<'_>] = &[(15, 5, false, &outer), (15, 6, true, &hole)];
        let pts = [[0., 20.], [54., 20.]];
        let paths = [line(1, &pts)];
        let grid = Paths::with_masks(f, f, &paths, areas, masks).unwrap();
        assert_eq!(grid.masks, [(15, 5, false), (15, 6, true)]);
        let covered = |x: f32| {
            let bytes = &grid.bytes;
            let [ox, oy, inv, _]: [f32; 4] = bytemuck::pod_read_unaligned(&bytes[32..48]);
            let cell = ((Vec2::new(x, 20.) - Vec2::new(ox, oy)) * inv)
                .floor()
                .as_uvec2();
            let addr = 48 + 8 * (cell.y as usize * SIDE + cell.x as usize);
            let [start, count]: [u32; 2] = bytemuck::pod_read_unaligned(&bytes[addr..addr + 8]);
            let mut winding = [0.; 2];
            for i in start..start + count {
                let at = 48 + 8 * SIDE * SIDE + i as usize * 32;
                let s: Stroke = bytemuck::pod_read_unaligned(&bytes[at..at + 32]);
                let [a, b, c, d] = s.ends;
                if s.data[3] != 0.
                    && (b > 20.) != (d > 20.)
                    && a + (c - a) * (20. - b) / (d - b) > x
                {
                    winding[s.data[2] as usize] += s.data[3] * (d - b).signum();
                }
            }
            winding[0] != 0. && winding[1] == 0.
        };
        assert_eq!(
            [5., 15., 25., 35., 45.].map(covered),
            [true, false, true, false, false]
        );
        assert!(sample(&grid, Vec2::new(15., 20.)) > 0.99);
        let baseline = Paths::new(f, f, vec![line(1, &pts)]).unwrap();
        for invalid in [&masks[1..], &[(15, 5, false, &outer[..4])][..]] {
            let without = Paths::with_masks(f, f, &paths, areas, invalid).unwrap();
            assert!(without.asphalt.is_empty() && without.masks.is_empty());
            assert_eq!(without.bytes, baseline.bytes);
        }
    }

    #[test]
    fn surveyed_asphalt_closes_concave_rings_across_cells_and_preserves_paths() {
        let f = frame(149.1);
        let area = [
            [0., 0.],
            [40., 0.],
            [40., 20.],
            [20., 20.],
            [20., 40.],
            [0., 40.],
            [0., 0.],
        ];
        // Opposite source winding. The shared boundary at x=40 disappears.
        let next = [[40., 0.], [40., 20.], [60., 20.], [60., 0.], [40., 0.]];
        let pts = [[0., 10.], [65., 10.]];
        let rings: &[Asphalt<'_>] = &[(4, &area, &[45], true), (5, &next, &[45, 46], true)];
        let grid = Paths::with_areas(frame(149.102), f, &[line(1, &pts)], rings).unwrap();
        assert_eq!(grid.ways, [1]);
        assert_eq!(grid.asphalt, [4, 5]);
        assert_eq!(grid.segments, 1);
        assert_eq!(grid.sources, [45, 45, 46]);
        assert_eq!(grid.offsets, [1, 3]);
        assert!(sample(&grid, Vec2::new(62., 10.)) > 0.99);
        let cover = |p: Vec2| {
            let bytes = grid.bytes.as_slice();
            let [x, y, inv, _]: [f32; 4] = bytemuck::pod_read_unaligned(&bytes[32..48]);
            let cell = ((p - Vec2::new(x, y)) * inv).floor().as_uvec2();
            let start = 48 + 8 * (cell.y as usize * SIDE + cell.x as usize);
            let [first, n]: [u32; 2] = bytemuck::pod_read_unaligned(&bytes[start..start + 8]);
            let mut winding = 0;
            for i in first..first + n {
                let at = 48 + 8 * SIDE * SIDE + i as usize * 32;
                let s: Stroke = bytemuck::pod_read_unaligned(&bytes[at..at + 32]);
                if s.data[3] == 0. {
                    continue;
                }
                let [ax, ay, bx, by] = s.ends;
                assert!(ax != 40. || bx != 40.);
                if (ay > p.y) != (by > p.y) && ax + (bx - ax) * (p.y - ay) / (by - ay) > p.x {
                    winding += s.data[3] as i32 * if by > ay { 1 } else { -1 };
                }
            }
            winding != 0
        };
        for x in 1..60 {
            assert!(cover(Vec2::new(x as f32, 8.)));
            assert_eq!(cover(Vec2::new(x as f32, 25.)), x < 20);
        }
        let unclosed: &[Asphalt<'_>] = &[(4, &area[..6], &[45], true)];
        let old = Paths::with_areas(f, f, &[line(1, &pts)], unclosed).unwrap();
        assert_eq!(
            old.bytes,
            Paths::new(f, f, vec![line(1, &pts)]).unwrap().bytes
        );
        let busy = (0..MAX_PER_CELL)
            .map(|i| line(i as u64 + 100, &pts))
            .collect::<Vec<_>>();
        let full = Paths::with_areas(f, f, &busy, rings).unwrap();
        assert!(full.asphalt.is_empty());
        assert_eq!(full.ways.len(), MAX_PER_CELL);
    }

    #[test]
    fn surveyed_parking_waits_for_receipts_and_preserves_missing_layers() {
        let candidates = [Some(0), Some(3), None, Some(7)];
        let missing = cc0::LayerStatus::default();
        let neutral = cc0::LayerStatus { source: cc0::LayerSource::Neutral, resolution: None };
        let ready = cc0::LayerStatus::stream_tail(4096);
        let installed = std::sync::OnceLock::new();
        for unavailable in [missing, neutral] {
            assert!(after_publication(&candidates, |_| unavailable,
                || installed.get_or_init(|| resolve_ids(candidates, |_| unavailable))).is_none());
            assert!(installed.get().is_none());
        }
        let rows = |id| if id == 3 { ready } else { missing };
        let ids = after_publication(&candidates, rows, || installed.get_or_init(|| resolve_ids(candidates, rows)));
        assert_eq!(ids.copied(), Some([-1, 3, -1, -1]));
        // A publish between the first two lookups must include the first
        // layer, too. The witness pass cannot supply a partially cached row.
        let ids = after_publication(&candidates, rows, || resolve_ids(candidates, |_| ready));
        assert_eq!(ids, Some([0, 3, -1, 7]));
    }

    #[test]
    fn surveyed_parking_distinguishes_linear_sources_from_area_finishes() {
        let f = frame(149.1);
        let lot = [[0., 0.], [0., 20.], [20., 20.], [20., 0.], [0., 0.]];
        let pts = [[-3., 1.], [-3., 19.]];
        let grid = Paths::with_parking(f, f, &[line(1, &pts)], &[], &[], &[(7, &lot)]).unwrap();
        assert_eq!(grid.ways, [1]);
        assert_eq!(grid.parking, [7]);
        assert_eq!(grid.linear_finishes, 1 << PathFinish::Concrete as u32);
        assert_eq!(grid.finishes, grid.linear_finishes | (1 << PathFinish::Asphalt as u32));
    }

    #[test]
    fn surveyed_parking_keeps_explicit_identity_across_cells_without_road_evidence() {
        let f = frame(149.1);
        let next = frame(149.102);
        let lot = [
            [0., 0.], [0., 40.], [20., 40.], [20., 20.],
            [40., 20.], [40., 0.], [0., 0.],
        ];
        let parking: &[Parking<'_>] = &[(7, &lot)];
        let grid = Paths::with_parking(next, f, &[], &[], &[], parking).unwrap();
        assert_eq!(grid.parking, [7]);
        assert!(grid.asphalt.is_empty() && grid.inferred.is_empty());
        assert!(grid.sources.is_empty() && grid.offsets.is_empty());
        assert_eq!(grid.finishes, 1 << PathFinish::Asphalt as u32);
        assert!(grid.bytes.len() <= 48 + 8 * SIDE * SIDE + size_of::<Stroke>() * MAX_REFS);

        // Exercise the packed cell spans and the same half-open ray test as
        // the shader. A vertex tie at y=20 must not fill the concavity.
        let covered = |x: f32, y: f32| {
            let bytes = &grid.bytes;
            let [ox, oy, inv, _]: [f32; 4] = bytemuck::pod_read_unaligned(&bytes[32..48]);
            let cell = ((Vec2::new(x, y) - Vec2::new(ox, oy)) * inv).floor().as_uvec2();
            let addr = 48 + 8 * (cell.y as usize * SIDE + cell.x as usize);
            let [start, count]: [u32; 2] = bytemuck::pod_read_unaligned(&bytes[addr..addr + 8]);
            let mut winding = 0.;
            for i in start..start + count {
                let at = 48 + 8 * SIDE * SIDE + i as usize * 32;
                let s: Stroke = bytemuck::pod_read_unaligned(&bytes[at..at + 32]);
                let [a, b, c, d] = s.ends;
                assert_eq!(s.data[2], 0.);
                if (b > y) != (d > y) && a + (c - a) * (y - b) / (d - b) > x {
                    winding += s.data[3] * (d - b).signum();
                }
            }
            winding != 0.
        };
        for x in 1..48 {
            assert_eq!(covered(x as f32, 8.), x < 40);
            assert_eq!(covered(x as f32, 20.), x < 20);
            assert_eq!(covered(x as f32, 31.), x < 20);
        }
    }

    #[test]
    fn surveyed_parking_declines_ambiguous_rings_without_evicting_base() {
        let f = frame(149.1);
        let road = [[0., 0.], [10., 0.], [10., 10.], [0., 10.], [0., 0.]];
        let mask = [[3., 4.], [14., 4.], [14., 6.], [3., 6.], [3., 4.]];
        let lot = [[20., 0.], [30., 0.], [30., 10.], [20., 10.], [20., 0.]];
        let pts = [[0., 1.], [40., 1.]];
        let paths = [line(1, &pts)];
        let roads: &[Asphalt<'_>] = &[(2, &road, &[3], true)];
        let masks: &[Exclusion<'_>] = &[(50, 4, false, &mask)];
        let base = Paths::with_masks(f, f, &paths, roads, masks).unwrap();
        let combine = |lots: &[Parking<'_>]| {
            Paths::with_parking(f, f, &paths, roads, masks, lots).unwrap()
        };
        let both = combine(&[(5, &lot)]);
        assert_eq!(both.parking, [5]);
        assert_eq!(both.asphalt, [2]);
        assert_eq!(both.sources, [3]);
        assert_eq!(both.offsets, [1]);
        assert_eq!(both.masks, base.masks);
        assert!(sample(&both, Vec2::new(25., 1.)) > 0.99);
        let decline = |lots: &[Parking<'_>]| {
            let grid = combine(lots);
            assert_eq!(grid.bytes, base.bytes);
            assert_eq!(grid.ways, base.ways);
            assert_eq!(grid.sources, base.sources);
            assert_eq!(grid.masks, base.masks);
            assert!(grid.parking.is_empty());
        };
        for key in 0..=4 {
            decline(&[(key, &lot)]);
        }
        let separated = [[50., 1.], [55., 1.], [50., 5.], [50., 1.]];
        decline(&[(5, &lot), (5, &separated)]);
        decline(&[(6, &lot), (5, &separated)]);
        decline(&[(5, &lot), (6, &lot)]);
        decline(&[(5, &lot), (6, &[[21., 1.], [24., 1.], [21., 4.], [21., 1.]])]);
        decline(&[(5, &road)]);
        decline(&[(5, &[[10., 0.], [17., 0.], [10., 10.], [10., 0.]])]);
        decline(&[(5, &[[11., 5.], [12., 5.], [12., 9.], [11., 5.]])]);
        decline(&[(5, &lot[..4])]);
        // Nonzero signed area with a true crossing, reversal and a sub-mm edge.
        decline(&[(5, &[[20., 0.], [31., 10.], [20., 10.], [29., 0.], [20., 0.]])]);
        decline(&[(5, &[[20., 0.], [30., 0.], [24., 0.], [24., 5.], [20., 0.]])]);
        for bad in [20.0001, f64::NAN, f64::INFINITY, 4097.] {
            decline(&[(5, &[[20., 0.], [bad, 0.], [20., 7.], [20., 0.]])]);
        }
    }

    #[test]
    fn surveyed_parking_declines_overflow_without_repacking_roads() {
        let f = frame(149.1);
        let pts = [[0., 2.], [40., 2.]];
        let paths = (0..MAX_PER_CELL - 4)
            .map(|i| line(i as u64 + 100, &pts))
            .collect::<Vec<_>>();
        let road = [[0., 0.], [6., 0.], [6., 4.], [0., 4.], [0., 0.]];
        let lot = [[12., 0.], [18., 0.], [18., 4.], [12., 4.], [12., 0.]];
        let roads: &[Asphalt<'_>] = &[(1, &road, &[2], true)];
        let base = Paths::with_masks(f, f, &paths, roads, &[]).unwrap();
        assert_eq!(base.asphalt, [1]);
        let lots: &[Parking<'_>] = &[(3, &lot)];
        let grid = Paths::with_parking(f, f, &paths, roads, &[], lots).unwrap();
        assert_eq!(grid.bytes, base.bytes);
        assert_eq!(grid.asphalt, [1]);
        assert!(grid.parking.is_empty());
    }

    #[test]
    fn surveyed_parking_query_is_read_only_without_material_bindings() {
        use wgpu::naga;
        let shader = query_shader() + crate::wgsl!("paths_table.wgsl") + r#"
@group(0) @binding(0) var<storage, read> ground_paths: GroundPaths;
@group(0) @binding(1) var<storage, read_write> result: array<vec4f>;
@compute @workgroup_size(1) fn probe(@builtin(global_invocation_id) i: vec3u) {
    let table = PathTable(0u, 0u);
    let p = path_uv_m(table, vec3f(i), 17.);
    let hit = path_mask(table, p, 0.01, vec4i(3, 4, 5, -1));
    result[i.x] = vec4f(f32(hit.layer), hit.line, hit.asphalt, select(0., 1., hit.use_asphalt));
}
"#;
        let module = naga::front::wgsl::parse_str(&shader).unwrap();
        let info = naga::valid::Validator::new(
            naga::valid::ValidationFlags::all(),
            naga::valid::Capabilities::all(),
        ).validate(&module).unwrap();
        let (grid, _) = module.global_variables.iter().find(|(_, var)| {
            var.binding.is_some_and(|b| b.binding == 0)
        }).unwrap();
        use naga::valid::GlobalUse;
        let access = info.get_entry_point(0)[grid];
        assert!(access.contains(GlobalUse::READ));
        assert!(!access.contains(GlobalUse::WRITE));
    }

    #[test]
    fn surveyed_paths_keep_metric_width_across_cells_and_rebase() {
        let source = frame(149.1186);
        let next = frame(149.1260);
        let pts = [[-20., 0.], [-20., 0.], [90., 0.], [90., -30.]];
        let paths = Paths::new(next, source, vec![line(1, &pts)]).unwrap();
        assert_eq!(paths.ways, [1]);
        assert_eq!(paths.segments, 2);
        for x in -20..=90 {
            let local = next.local(source.world([x as f64, 0., 0.]));
            let p = glam::Vec3::from_array(local.map(|c| c as f32)).extend(1.);
            let q = Vec2::from_array([0, 16].map(|i| {
                let row: [f32; 4] = bytemuck::pod_read_unaligned(&paths.bytes[i..i + 16]);
                glam::Vec4::from_array(row).dot(p)
            }));
            assert!((q - Vec2::new(x as f32, 0.)).length() < 0.001);
            assert!(sample(&paths, q) > 0.999);
            assert!(sample(&paths, q + Vec2::Y * 1.04) < 0.);
            assert!(sample(&paths, q + Vec2::Y * 0.96) > 0.);
        }
        assert!(sample(&paths, Vec2::new(90., -31.05)) < 0.);
    }

    #[test]
    fn surveyed_paths_decline_invalid_or_overloaded_cuts_atomically() {
        let f = frame(149.1);
        let p = [[1., 0.], [10., 0.]];
        assert!(Paths::new(f, f, vec![line(1, &p), line(1, &p)]).is_none());
        assert!(Paths::new(f, frame(-31.), vec![line(1, &p)]).is_none());
        assert!(
            Paths::new(
                f,
                f,
                vec![line(1, &p), line(2, &[[0., f64::NAN], [1., 2.]])]
            )
            .is_none()
        );
        let coincident = |n| (0..n).map(|i| line(i as u64 + 1, &p)).collect();
        assert!(Paths::new(f, f, coincident(MAX_PER_CELL)).is_some());
        assert!(Paths::new(f, f, coincident(MAX_PER_CELL + 1)).is_none());
    }
}


#[cfg(test)]
#[test]
fn surveyed_turf_keeps_existing_masks_and_uses_only_positive_survey_coverage() {
    let f = LocalFrame::at(eo_data::planet::GeoPos::new(-35.278, 149.1, 0.).unwrap());
    let bounds = [[-4.,-4.],[4.,-4.],[4.,4.],[-4.,4.],[-4.,-4.]];
    let grass = [[-8., -8.],[8.,-8.],[8.,8.],[-8.,8.],[-8.,-8.]];
    let veto = [[-2.,-2.],[-1.,-2.],[-1.,-1.],[-2.,-1.],[-2.,-2.]];
    let line = [[-4.,0.],[4.,0.]];
    let uncertain = [[2.,-4.],[2.,4.]];
    let paths = [SurveyedPath { key: 3, points: &line, width_m: 1., finish: PathFinish::Concrete }];
    let turf = SurveyedTurf { source_sha256: "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
        bounds: &bounds, areas: vec![(5,&grass)], exclusions: vec![(6,&veto)],
        uncertain_paths: vec![(7,&uncertain,0.5)] };
    let grid = Paths::with_turf(f, f, &paths, &[], &[], &[], &turf).unwrap();
    assert!(grid.has_turf());
    assert_eq!(grid.ways, [3]);
    assert_eq!(grid.ordinary_trace_grid().unwrap(), Paths::with_parking(f, f, &paths, &[], &[], &[]).unwrap().bytes.as_slice());
    let admitted = grid.turf.as_ref().unwrap();
    assert_eq!(admitted.bounds, bounds);
    assert_eq!(admitted.areas, [5]);
    assert_eq!(admitted.exclusions, [6]);
    assert_eq!(admitted.uncertain_paths, [7]);

    // A malformed optional source leaves the exact ordinary table.
    let bad = SurveyedTurf { source_sha256: "bad", ..turf };
    let fallback = Paths::with_turf(f, f, &paths, &[], &[], &[], &bad).unwrap();
    let base = Paths::with_parking(f, f, &paths, &[], &[], &[]).unwrap();
    assert!(!fallback.has_turf());
    assert_eq!(fallback.bytes, base.bytes);
}


#[cfg(test)]
#[test]
fn surveyed_turf_gpu_reads_packed_coverage_and_paving_precedence() {
    let f = LocalFrame::at(eo_data::planet::GeoPos::new(-35.278, 149.1, 0.).unwrap());
    let bounds = [[-4.,-4.],[4.,-4.],[4.,4.],[-4.,4.],[-4.,-4.]];
    let grass = [[-8., -8.],[8.,-8.],[8.,8.],[-8.,8.],[-8.,-8.]];
    let veto = [[-2.,-2.],[-1.,-2.],[-1.,-1.],[-2.,-1.],[-2.,-2.]];
    let line = [[-4.,0.],[4.,0.]];
    let uncertain = [[2.,-4.],[2.,4.]];
    let lot = [[0.,-3.],[1.,-3.],[1.,-2.],[0.,-2.],[0.,-3.]];
    let paths = [SurveyedPath { key: 3, points: &line, width_m: 1., finish: PathFinish::Concrete }];
    let turf = SurveyedTurf { source_sha256: "bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb",
        bounds: &bounds, areas: vec![(5,&grass)], exclusions: vec![(6,&veto)],
        uncertain_paths: vec![(7,&uncertain,0.5)] };
    let grid = Paths::with_turf(f, f, &paths, &[], &[], &[(8,&lot)], &turf).unwrap();
    assert!(grid.has_turf());
    assert_eq!(grid.parking, [8]);
    let cases = [[-3.,2.],[0.,0.],[-1.5,-1.5],[2.,3.],[5.,3.],[-4.,2.],
                 [-3.995,2.],[-3.,-3.],[1.42,3.],[1.5,3.],[0.5,-2.5]];
    let mut src = query_shader();
    // The test passes the actual packed rows of each selected cell to the
    // same shader accessors. This tests the CPU/GPU class encoding too.
    let packed: [f32; 4] = bytemuck::pod_read_unaligned(&grid.bytes[32..48]);
    let fmt4 = |v: [f32; 4]| format!("vec4f({:.9e},{:.9e},{:.9e},{:.9e})", v[0],v[1],v[2],v[3]);
    let origin = Vec2::new(packed[0],packed[1]);
    let ranges_start = 48 + SIDE*SIDE*8;
    let mut ranges = Vec::new();
    let mut cell_ids = Vec::new();
    let mut rows = Vec::new();
    for point in cases {
        let q = ((Vec2::from_array(point) - origin) * packed[2]).floor().as_uvec2();
        assert!(q.x < SIDE as u32 && q.y < SIDE as u32);
        let cell = q.y as usize * SIDE + q.x as usize;
        cell_ids.push(format!("{cell}u"));
        let at = 48 + cell*8;
        let [start, count]: [u32; 2] = bytemuck::pod_read_unaligned(&grid.bytes[at..at+8]);
        ranges.push(format!("vec2u({}u,{count}u)", rows.len()));
        for i in start..start+count {
            let at = ranges_start + i as usize * size_of::<Stroke>();
            let row: Stroke = bytemuck::pod_read_unaligned(&grid.bytes[at..at+size_of::<Stroke>()]);
            rows.push(format!("GroundStroke({},{})", fmt4(row.ends),fmt4(row.data)));
        }
    }
    assert!(!rows.is_empty());
    src.push_str(&format!("\nconst CASES = array<vec2f, {}>({});\nconst RANGES = array<vec2u, {}>({});\nconst ROWS = array<GroundStroke, {}>({});\nfn path_grid(table: PathTable) -> vec4f {{ return {}; }}\n",
        cases.len(), cases.iter().map(|p|format!("vec2f({:.9e},{:.9e})",p[0],p[1])).collect::<Vec<_>>().join(","),
        ranges.len(), ranges.join(","), rows.len(), rows.join(","), fmt4(packed)));
    src.push_str(&format!("\nconst CELL_IDS = array<u32, {}>({});\n", cell_ids.len(), cell_ids.join(",")));
    src.push_str(r#"
var<private> test_case: u32;
var<private> cell_matches: bool;
fn path_east(table: PathTable) -> vec4f { return vec4f(1.,0.,0.,0.); }
fn path_south(table: PathTable) -> vec4f { return vec4f(0.,0.,1.,0.); }
fn path_cell(table: PathTable, cell: u32) -> vec2u {
    cell_matches = cell == CELL_IDS[test_case];
    return select(vec2u(0u), RANGES[test_case], cell_matches);
}
fn path_stroke(table: PathTable, row: u32) -> GroundStroke { return ROWS[row]; }
@group(0) @binding(0) var<storage, read_write> results: array<vec4f>;
@compute @workgroup_size(1)
fn furnace(@builtin(global_invocation_id) id: vec3u) {
    test_case = id.x;
    let p = CASES[id.x];
    let table = PathTable(0u,0u);
    let path = path_mask(table,p,0.01,vec4i(3,4,5,6));
    let turf = path_turf_cover(table,p,0.01);
    results[id.x * 2u] = vec4f(turf,path.line,path.asphalt,f32(path.layer));
    let wide = path_turf_cover(table,p,1.);
    results[id.x * 2u + 1u] = vec4f(wide,select(0.,1.,cell_matches),0.,0.);
}
"#);
    let Some(samples) = crate::metal_energy_tests::read_grid(src, cases.len() as u32, 1) else { return };
    for i in [0,7,8] { assert!(samples[i][0] > 0.999, "grass {i}: {:?}", samples[i]); }
    for i in [1,2,3,4,5,9,10] { assert!(samples[i][0] < 1e-4, "veto {i}: {:?}", samples[i]); }
    assert!((0.45..0.55).contains(&samples[6][0]), "inward scope fade: {:?}",samples[6]);
    assert!(samples.iter().all(|sample| sample[5] == 1.), "shader cell must address the CPU-packed range");
    assert!((0.01..0.03).contains(&samples[8][4]), "wide uncertainty fade: {:?}",samples[8]);
    assert!(samples[1][1] > 0.999, "existing linear finish: {:?}",samples[1]);
    assert!(samples[10][2] > 0.999, "existing parking finish: {:?}",samples[10]);
}


#[cfg(test)]
mod turf_v16_cpu {
    use super::*;
    use eo_data::planet::GeoPos;
    use serde_json::Value;
    use std::collections::BTreeMap;

    type Ring = (u64, Vec<[f64; 2]>);
    type Line = (u64, Vec<[f64; 2]>, f64, u32);
    type Road = (u64, Vec<[f64; 2]>, Vec<u64>, bool);
    type Mask = (u64, u64, bool, Vec<[f64; 2]>);
    type Unknown = (u64, Vec<[f64; 2]>, f64);

    #[derive(Clone, Copy, Default, Debug, PartialEq, Eq)]
    struct Coverage {
        grass: bool,
        scope: bool,
        veto: bool,
        uncertain: bool,
        line: bool,
        asphalt: bool,
    }

    impl Coverage {
        fn turf(self) -> bool {
            self.grass && self.scope && !self.veto && !self.uncertain && !self.line && !self.asphalt
        }
    }

    // Independent source metric oracle. The renderer's packed rows are
    // f32; source outlines and query projection remain f64 here.
    fn segment_distance(p: [f64; 2], a: [f64; 2], b: [f64; 2]) -> f64 {
        let p = glam::DVec2::from_array(p);
        let a = glam::DVec2::from_array(a);
        let d = glam::DVec2::from_array(b) - a;
        let t = ((p - a).dot(d) / d.length_squared().max(1e-16)).clamp(0., 1.);
        p.distance(a + d * t)
    }

    fn crossing(p: [f64; 2], a: [f64; 2], b: [f64; 2]) -> i32 {
        if (a[1] > p[1]) == (b[1] > p[1]) { return 0; }
        let x = a[0] + (p[1] - a[1]) * (b[0] - a[0]) / (b[1] - a[1]);
        if x <= p[0] { 0 } else if b[1] > a[1] { 1 } else { -1 }
    }

    fn ring(p: [f64; 2], pts: &[[f64; 2]], margin: &mut f64) -> bool {
        let mut crossings = 0;
        for edge in pts.windows(2) {
            *margin = (*margin).min(segment_distance(p, edge[0], edge[1]));
            crossings += crossing(p, edge[0], edge[1]);
        }
        crossings != 0
    }

    fn line(p: [f64; 2], pts: &[[f64; 2]], radius: f64, min_segment_sq: f64, margin: &mut f64) -> bool {
        let mut covered = false;
        for e in pts.windows(2) {
            if glam::DVec2::from_array(e[0]).distance_squared(glam::DVec2::from_array(e[1])) < min_segment_sq {
                continue;
            }
            let d = segment_distance(p, e[0], e[1]) - radius;
            *margin = (*margin).min(d.abs());
            covered |= d < 0.;
        }
        covered
    }

    // Private CPU interpretation of the actual packed cell rows, separate
    // from the source oracle above and the existing GPU query test.
    struct Cells {
        grid: [f32; 4],
        spans: Vec<[u32; 2]>,
        rows: Vec<Stroke>,
        max_span: usize,
    }

    impl Cells {
        fn read(bytes: &[u8], turf: bool) -> Self {
            let header_bytes = 48 + 8*SIDE*SIDE;
            assert!(bytes.len() >= header_bytes);
            assert_eq!((bytes.len()-header_bytes)%size_of::<Stroke>(),0);
            let grid: [f32; 4] = bytemuck::pod_read_unaligned(&bytes[32..48]);
            assert_eq!(grid[3], if turf { 1. } else { 0. });
            assert!(grid.iter().all(|x| x.is_finite()) && grid[2]>0.);
            let spans = bytes[48..header_bytes].chunks_exact(8)
                .map(bytemuck::pod_read_unaligned::<[u32;2]>).collect::<Vec<_>>();
            let rows = bytes[header_bytes..].chunks_exact(size_of::<Stroke>())
                .map(bytemuck::pod_read_unaligned::<Stroke>).collect::<Vec<_>>();
            let mut end = 0usize;
            let mut max_span = 0;
            for [start,count] in &spans {
                assert_eq!(*start as usize,end);
                assert!(*count as usize<=MAX_PER_CELL);
                max_span = max_span.max(*count as usize);
                end += *count as usize;
                assert!(end<=rows.len());
            }
            assert_eq!(end,rows.len());
            assert!(end<=MAX_REFS);
            for s in &rows {
                assert!(s.ends.iter().chain(&s.data).all(|x|x.is_finite()));
                assert!(s.data[1]>0. && s.data[2].fract()==0.);
                if s.data[3]==0. {
                    assert!((0. ..=3.).contains(&s.data[2]) || (turf && s.data[2]==-1.));
                } else {
                    let max_class = if turf {4.} else {1.};
                    assert!((0. ..=max_class).contains(&s.data[2]));
                }
            }
            Self { grid,spans,rows,max_span }
        }

        fn query(&self,p:[f64;2])->Coverage {
            let q = ((Vec2::new(p[0] as f32,p[1] as f32)-Vec2::new(self.grid[0],self.grid[1]))*self.grid[2]).floor();
            if q.min_element()<0. || q.max_element()>=SIDE as f32 { return Default::default(); }
            let q=q.as_uvec2();
            let [start,count]=self.spans[q.y as usize*SIDE+q.x as usize];
            let mut winding=[0.;5];
            let mut flags=Coverage::default();
            for s in &self.rows[start as usize..(start+count) as usize] {
                let a=[s.ends[0] as f64,s.ends[1] as f64];
                let mut b=[s.ends[2] as f64,s.ends[3] as f64];
                if s.data[3]==0. {
                    b[0]+=a[0];b[1]+=a[1];
                    let hit=segment_distance(p,a,b)<s.data[0] as f64;
                    if s.data[2]==-1. { flags.uncertain|=hit; } else { flags.line|=hit; }
                } else {
                    winding[s.data[2] as usize]+=crossing(p,a,b) as f32*s.data[3];
                }
            }
            flags.asphalt=winding[0]!=0. && winding[1]==0.;
            flags.grass=winding[2]!=0.; flags.veto=winding[3]!=0.; flags.scope=winding[4]!=0.;
            flags
        }
    }

    #[test]
    fn regional_turf_v16_combined_grid_retains_all_surveyed_finishes() {
        let Some(packet)=std::env::var_os("EO_PLANET_TURF_CPU_PACKET") else {
            eprintln!("SKIP optional combined regional grass CPU packet (run pinned_regional_grass_source_ids_bounds_and_uncertainty first)");
            return;
        };
        let path=std::path::PathBuf::from(packet);
        assert!(std::fs::metadata(&path).unwrap().len()<=1<<20);
        let packet:Value=serde_json::from_slice(&std::fs::read(path).unwrap()).unwrap();
        assert_eq!(packet["schema"],1);
        let fixtures=packet["fixtures"].as_array().unwrap();
        assert_eq!(fixtures.len(),2);
        let expected=[
            ("EO_PLANET_CANBERRA","2ee9e536937aa65b2747466864701f06652ce3da8f5f93f5a126fd882bbb5a81",
             "cc3b056e9246c6b49c3b877e234ae4e309d8b9b96f321b40d2f87d18f796c57f",&[673882179u64][..],&[763515221u64][..],&[545136852u64,701074061][..]),
            ("EO_PLANET_BERLIN","5d42c9c27fe59b2f3d7ac6b798ea1ec3627396b9ed59740d7d947739c69cdb2a",
             "b3269376308f8469e8f85a8aa146696d5abc80a400fd669ed8ee944d6b631eea",&[171829341u64,1051153674,1051153675,1091249698][..],&[][..],&[27530600u64,27530706,1051153677,1080016705,1080016706][..]),
        ];
        for (packet,(var,revision,source,grass_keys,unknown_keys,rejected_keys)) in fixtures.iter().zip(expected) {
            assert_eq!(packet["env"],var);
            assert_eq!(packet["package_sha256"],revision);
            assert_eq!(packet["source_sha256"],source);
            let fixture=std::path::PathBuf::from(std::env::var_os(var).expect(var));
            let manifest_bytes=std::fs::read(&fixture).unwrap();
            assert_eq!(eo_assets::glb::sha256_hex(&manifest_bytes),revision);
            let manifest:Value=serde_json::from_slice(&manifest_bytes).unwrap();
            assert_eq!(manifest["osm"]["sha256"],source);
            assert_eq!(packet["origin_ll"],serde_json::json!([manifest["osm"]["lat"],manifest["osm"]["lon"]]));
            assert_eq!(packet["profile"],manifest["osm"]["profile"]);
            assert_eq!(eo_assets::glb::sha256_hex(&std::fs::read(fixture.with_extension("json")).unwrap()),source);
            let origin:[f64;2]=serde_json::from_value(packet["origin_ll"].clone()).unwrap();
            let bounds:Vec<[f64;2]>=serde_json::from_value(packet["bounds"].clone()).unwrap();
            let paths:Vec<Line>=serde_json::from_value(packet["paths"].clone()).unwrap();
            let roads:Vec<Road>=serde_json::from_value(packet["roads"].clone()).unwrap();
            let masks:Vec<Mask>=serde_json::from_value(packet["masks"].clone()).unwrap();
            let parking:Vec<Ring>=serde_json::from_value(packet["parking"].clone()).unwrap();
            let grasses:Vec<Ring>=serde_json::from_value(packet["turf"].clone()).unwrap();
            let vetoes:Vec<Ring>=serde_json::from_value(packet["exclusions"].clone()).unwrap();
            let unknowns:Vec<Unknown>=serde_json::from_value(packet["unknown"].clone()).unwrap();
            let rejected:Vec<(u64,String)>=serde_json::from_value(packet["rejected"].clone()).unwrap();
            assert_eq!(rejected.iter().map(|(id,_)|*id).collect::<Vec<_>>(),rejected_keys);
            assert!(rejected.iter().all(|(_,reason)|!reason.is_empty()));
            let frame=LocalFrame::at(GeoPos::new(origin[0],origin[1],0.).unwrap());
            let lines=paths.iter().map(|(key,pts,width,finish)| SurveyedPath {
                key:*key,points:pts,width_m:*width,finish:match *finish {
                    0=>PathFinish::Asphalt,1=>PathFinish::Concrete,2=>PathFinish::Pavers,3=>PathFinish::Gravel,
                    _=>panic!("unexpected finish {finish}") },
            }).collect::<Vec<_>>();
            let areas=roads.iter().map(|(k,r,s,i)|(*k,r.as_slice(),s.as_slice(),*i)).collect::<Vec<_>>();
            let road_masks=masks.iter().map(|(r,k,i,p)|(*r,*k,*i,p.as_slice())).collect::<Vec<_>>();
            let lots=parking.iter().map(|(k,r)|(*k,r.as_slice())).collect::<Vec<_>>();
            let turf=SurveyedTurf {
                source_sha256:source,bounds:&bounds,
                areas:grasses.iter().map(|(k,p)|(*k,p.as_slice())).collect(),
                exclusions:vetoes.iter().map(|(k,p)|(*k,p.as_slice())).collect(),
                uncertain_paths:unknowns.iter().map(|(k,p,r)|(*k,p.as_slice(),*r)).collect(),
            };
            let base=Paths::with_parking(frame,frame,&lines,&areas,&road_masks,&lots).unwrap();
            let combined=Paths::with_turf(frame,frame,&lines,&areas,&road_masks,&lots,&turf).unwrap();
            let accepted=combined.turf.as_ref().expect("actual grass and ordinary grid must fit together");
            assert_eq!(accepted.source_sha256.as_slice(),source.as_bytes());
            assert_eq!(accepted.bounds.as_slice(),bounds.as_slice());
            assert_eq!(accepted.areas.as_slice(),grass_keys);
            assert_eq!(accepted.uncertain_paths.as_slice(),unknown_keys);
            assert_eq!(combined.ordinary_trace_grid().unwrap(),base.bytes.as_slice());
            assert_eq!(combined.ways,base.ways);
            assert_eq!(combined.asphalt,base.asphalt);
            assert_eq!(combined.masks,base.masks);
            assert_eq!(combined.parking,base.parking);
            assert_eq!(combined.sources,base.sources);
            assert_eq!(combined.finishes,base.finishes);
            assert_eq!(base.ways,lines.iter().map(|p|p.key).collect::<Vec<_>>());
            assert_eq!(base.asphalt,areas.iter().map(|a|a.0).collect::<Vec<_>>());
            assert_eq!(base.masks,road_masks.iter().map(|a|(a.0,a.1,a.2)).collect::<Vec<_>>());
            assert!(base.parking.is_empty() && lots.is_empty());
            if var=="EO_PLANET_BERLIN" { assert_eq!(base.asphalt,[375901772]); }
            let old=Cells::read(&base.bytes,false);
            let grid=Cells::read(&combined.bytes,true);

            // Grid rows are in survey metres, invariant under a local
            // frame rebase. Only the two projection vectors may change.
            let rebase=LocalFrame::at(frame.world([30.,0.,-20.]).geodetic().unwrap());
            let moved=Paths::with_turf(rebase,frame,&lines,&areas,&road_masks,&lots,&turf).unwrap();
            assert_eq!(&moved.bytes[32..],&combined.bytes[32..]);
            let lo= bounds.iter().fold([f64::INFINITY;2],|a,p| [a[0].min(p[0]),a[1].min(p[1])]);
            let hi= bounds.iter().fold([f64::NEG_INFINITY;2],|a,p| [a[0].max(p[0]),a[1].max(p[1])]);
            let first=lo.map(|x|((x-1.)*2.).floor() as i32);
            let end=hi.map(|x|((x+1.)*2.).ceil() as i32);
            assert!(i64::from(end[0]-first[0])*i64::from(end[1]-first[1])<=200_000);
            let mut counts=[0usize;8]; // safe, boundary, turf, outside, uncertain, veto, paved line, asphalt
            let mut witnesses=BTreeMap::<u64,(usize,[f64;2])>::new();
            for x in first[0]..end[0] {
                for z in first[1]..end[1] {
                    let p=[(f64::from(x)+0.5)*0.5,(f64::from(z)+0.5)*0.5];
                    let mut margin=f64::INFINITY;
                    let mut source_flags=Coverage::default();
                    let mut source_ways=Vec::new();
                    for (key,r) in &grasses {
                        if ring(p,r,&mut margin) { source_flags.grass=true;source_ways.push(*key); }
                    }
                    source_flags.scope=ring(p,&bounds,&mut margin);
                    for (_,r) in &vetoes { source_flags.veto|=ring(p,r,&mut margin); }
                    for (_,r,radius) in &unknowns { source_flags.uncertain|=line(p,r,*radius,0.000001,&mut margin); }
                    for (_,r,w,_) in &paths { source_flags.line|=line(p,r,*w*0.5,0.0001,&mut margin); }
                    for (_,r,_,_) in &roads { source_flags.asphalt|=ring(p,r,&mut margin); }
                    for (_,r) in &parking { source_flags.asphalt|=ring(p,r,&mut margin); }
                    let mut exclusion=0;
                    for (_,_,inner,r) in &masks {
                        if ring(p,r,&mut margin) { exclusion+=if *inner {-1} else {1}; }
                    }
                    source_flags.asphalt &= exclusion==0;

                    // One-centimetre shared query AA plus a conservative
                    // centimetre for CPU/f32 endpoint and tie handling.
                    if margin<=0.02 { counts[1]+=1;continue; }
                    counts[0]+=1;
                    let actual=grid.query(p);
                    let before=old.query(p);
                    assert_eq!(actual,source_flags,"{var} source/packed cell at {p:?}");
                    assert_eq!((actual.line,actual.asphalt),(before.line,before.asphalt),"{var} ordinary mask at {p:?}");
                    if !actual.grass || !actual.scope { counts[3]+=1; }
                    if actual.uncertain { counts[4]+=1; }
                    if actual.veto { counts[5]+=1; }
                    if actual.line { counts[6]+=1; }
                    if actual.asphalt { counts[7]+=1; }
                    if actual.turf() {
                        counts[2]+=1;
                        assert!(source_flags.turf());
                        for key in source_ways {
                            witnesses.entry(key).and_modify(|v|v.0+=1).or_insert((1,p));
                        }
                    }
                }
            }
            assert!(counts[0]>0 && counts[3]>0 && counts[2]>0);
            assert_eq!(witnesses.keys().copied().collect::<Vec<_>>(),grass_keys);
            eprintln!("{var}: ordinary {} refs/max {}, combined {} refs/max {}, headroom refs {} rows {}, ordinary bytes {}, combined bytes {}, safe {} boundary {} turf {} outside {} uncertainty {} veto {} line {} asphalt {}, positive per way and witness {:?}",old.rows.len(),old.max_span,grid.rows.len(),grid.max_span,MAX_REFS-grid.rows.len(),MAX_PER_CELL-grid.max_span,base.bytes.len(),combined.bytes.len(),counts[0],counts[1],counts[2],counts[3],counts[4],counts[5],counts[6],counts[7],witnesses);
        }
    }
}
