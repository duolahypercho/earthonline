//! (`--reflected-city`, off by default; `--no-reflected-city`) The far city in a reflection.
//! A mirror ray saw real buildings only where the detailed traced scene is, 420 m round the eye and
//! 380 m along the ray; past it every building was a soft lump of the 9 m height field, in one of two
//! made-up colours. The far boxes of all buildings are in the vertex buffer already, with their
//! storeys, bays and glass (far_box.rs), so the traced scene keeps them out to `FAR_M`, on a bit of
//! the instance mask that no other ray looks for: shadows, near bounces and near reflections stay as
//! they were. A mirror ray and a native world probe can then ask for distant walls on a miss.
//!
//! With `--real-windows` a reflected window, and the far box on the screen, take the measured glass
//! (glass_types.rs) in place of their fixed reflectances.

use crate::rt_scene::{RtGeom, RtKey};
use crate::scene::GpuObject;
use glam::Vec3;
use std::collections::HashMap;
use std::sync::OnceLock;

/// The switch, and the form that takes it out again.
pub const SWITCHES: [&str; 2] = ["--reflected-city", "--no-reflected-city"];

/// How far round the eye the far boxes are traced, metres: a 100 m tower is 4 degrees high there.
pub const FAR_M: f32 = 1500.0;
/// The far city starts this much inside the detailed scene's edge, so no tile is in neither while the eye moves.
const OVERLAP_M: f32 = 16.0;
/// The far city's own bit of the instance mask (rt_scene.rs `RT_MASK_SCENE` without it).
pub(crate) const MASK: u8 = 0x20;
// Both far visibility and sunlight must have a static bit when the
// moving-geometry guard is enabled. Keep this invariant at the producer.
const _: () = {
    assert!(MASK.is_power_of_two());
    assert!(MASK & crate::rt_gi::lumen::motion_guard::MOVING == 0);
    assert!(MASK & crate::rt_scene::RT_MASK_SCENE as u8 == MASK);
    assert!(MASK & crate::rt_scene::RT_MASK_LEAF_CARDS as u8 == 0);
};

/// Whether `args` turn it on (neither switch: off; the last of the two wins).
fn on_in(args: &[String]) -> bool {
    args.iter().rev().find(|a| SWITCHES.contains(&a.as_str())).is_some_and(|a| a == SWITCHES[0])
}

/// The command line alone: what the shaders and the traced scene are built with.
pub fn at_start() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| on_in(&std::env::args().collect::<Vec<_>>()))
}

/// `--reflected-city`, or a live A/B job's `reflected_city` (lab.rs) in a game started with it.
pub fn on() -> bool {
    at_start() && crate::lab::toggle_bool("reflected_city", true)
}

/// far_box.wgsl's part.
pub fn wgsl_constants() -> String {
    format!("const FB_MEASURED: bool = {};\n", on() && crate::rooms::real_windows())
}

/// The uniform's row (rt_reflect.wgsl `RtRefl`): on, where the far city starts and ends round the eye.
pub(crate) fn uniform(regional: bool, scene_radius_m: f32) -> [f32; 4] {
    if on() && !regional { [1.0, scene_radius_m - OVERLAP_M, FAR_M, 0.0] } else { [0.0; 4] }
}

/// An instance's mask without the far city's bit.
pub(crate) fn detailed(mask: u8) -> u8 {
    if at_start() { mask & !MASK } else { mask }
}

/// A tracing module's text with the masks apart.
pub(crate) fn masks(scene: String) -> String {
    if at_start() { apart(scene) } else { scene }
}

fn apart(scene: String) -> String {
    const WHOLE: &str = "const RT_MASK_SCENE: u32 = 127u;";
    assert_eq!(scene.matches(WHOLE).count(), 1, "the traced scene's mask");
    scene.replace(WHOLE, &format!("const RT_MASK_SCENE: u32 = {}u;\nconst RT_MASK_FAR_CITY: u32 = {MASK}u;", 0x7f & !MASK))
}

/// rt_reflect.wgsl with the far city, or as it is.
pub(crate) fn shader(body: String) -> String {
    if at_start() { compiled(body, crate::rooms::real_windows()) } else { body }
}

fn far_query() -> &'static str {
    crate::wgsl!("lumen/far_field.wgsl").split_once("// fc:probe").unwrap().0
}

/// Apply the distant environment before the existing enclosure and water response.
pub(crate) fn probe_source(mut source: String) -> String {
    let end = "        var sky_rad = rt_sky_radiance(d);\n// sf:end\n";
    let pos = source.find(end).expect("native probe sky") + end.len();
    source.insert_str(pos, "        sky_rad = fc_environment(o, d, sky_rad);\n");
    source.push_str(crate::wgsl!("lumen/far_field.wgsl"));
    source
}

#[cfg(test)]
#[path = "lumen/far_field_tests.rs"]
mod far_field_tests;

fn compiled(mut body: String, measured: bool) -> String {
    let mut swap = |at: &str, to: &str| {
        assert_eq!(body.matches(at).count(), 1, "the reflection's text: {at}");
        body = body.replace(at, to);
    };
    swap("        far = rr_skyline_far_hit(world, l, rr.fwd.w * 0.78);\n",
        "        city = fc_city(world, o, l, rough, env_i);\n        far = fc_beyond(world, l, rough, city.a);\n");
    swap("    var far = vec3f(0.);\n", "    var city = vec4f(0., 0., 0., -1.);\n    var far = vec3f(0.);\n");
    swap("    if (far.x > 0.01 && far.z < sea_d) {\n",
        "    if (city.a > 0. && city.a < sea_d) {\n        rad = city.rgb;\n        t = min(city.a, rr.fwd.w);\n    }\n    if (far.x > 0.01 && far.z < sea_d) {\n");
    swap("    n = lk_pane_unpack(gn.xyz);\n// sf:end\n", "    n = lk_pane_unpack(gn.xyz);\n// sf:end\n    n = normalize(n + fc_tilt);\n");
    swap("rr_glass_hit(world, n, o, l, vd, rr.fwd.w);", "rr_glass_hit(world, n, o, l, vd, fc_reach());");
    swap("let result = rr_glass_mirror(gn,", "let result = fc_glass(px, gn,");
    swap("textureStore(rr_out_a, px, rr_glass_mirror(gn,", "textureStore(rr_out_a, px, fc_glass(px, gn,");
    if measured {
        swap("    let f0 = mix(0.04, 0.14, smoothstep(9.0, 24.0, y_g));\n    let r1 = glass_schlick(f0, nv, 5.0);\n    let fr = glass_igu(r1);\n",
            "    var fr = fc_window_r(y_g, nv);\n    if (!fc_on()) { fr = glass_igu(glass_schlick(mix(0.04, 0.14, smoothstep(9.0, 24.0, y_g)), nv, 5.0)); } // (switched off live)\n");
    }
    for part in [far_query(), crate::wgsl!("reflected_city.wgsl"), helpers(crate::wgsl!("far_box.wgsl"))] {
        body.push('\n');
        body.push_str(part);
    }
    body.push('\n');
    for line in crate::wgsl!("rooms.wgsl").lines().filter(|l| ["const RW_T", "const RW_R", "const RW_GT_"].iter().any(|k| l.starts_with(k)) && !l.contains("ROOM")) {
        body.push_str(line);
        body.push('\n');
    }
    body
}

/// far_box.wgsl's constants and functions of numbers alone, which need nothing of the city's shader.
fn helpers(far_box: &str) -> &str {
    far_box.split("// A facade box's vertex (alpha byte").next().unwrap()
}

/// What a facade's box says of itself (far_box.rs): its two words, its foot and its top.
type Row = [u32; 4];

struct Tile {
    key: RtKey,
    min: Vec3,
    max: Vec3,
}

impl Tile {
    fn distance(&self, p: Vec3) -> f32 {
        (self.min - p).max(p - self.max).max(Vec3::ZERO).length()
    }
}

/// Instrument the last acceleration structure. A resident tile does not imply
/// that a probe or reflection actually hit it.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct Residency {
    pub enabled: bool,
    pub regional: bool,
    pub live: bool,
    pub requested: usize,
    pub pending: usize,
    pub eligible: usize,
    pub installed: usize,
    pub over_capacity: usize,
}

impl Residency {
    pub fn report(&self) -> serde_json::Value {
        let fallback = if self.regional { Some("regional_view") }
            else if !self.enabled { Some("reflected_city_disabled") }
            else if !self.live { Some("acceleration_structure_unavailable") }
            else if self.requested == 0 { Some("no_far_tiles_in_range") }
            else if self.over_capacity > 0 { Some("instance_limit") }
            else if self.pending > 0 { Some("building_far_geometry") }
            else if self.eligible == 0 { Some("covered_by_near_geometry") }
            else if self.installed == 0 { Some("waiting_for_scene_update") }
            else { None };
        serde_json::json!({
            "available": self.enabled && !self.regional && self.live && self.installed > 0,
            "requested": self.requested, "pending": self.pending, "eligible": self.eligible,
            "installed": self.installed, "over_capacity": self.over_capacity,
            "fallback_reason": fallback,
        })
    }
}

/// The far boxes the traced scene can hold, with their facades.
#[derive(Default)]
pub(crate) struct FarCity {
    tiles: Vec<Tile>,
    rows: HashMap<RtKey, Vec<Row>>,
    /// Those round `at`, nearest first.
    near: Vec<(f32, RtKey)>,
    at: Option<(Vec3, f32)>,
    /// The instances of the last structure built, after all others.
    pub shown: Vec<RtKey>,
}

impl FarCity {
    pub fn new(objects: &[GpuObject], cells: &[(RtKey, Vec<RtGeom>, Vec3, Vec3)]) -> Self {
        let of: HashMap<(u32, u32), &GpuObject> = objects.iter().filter(|o| o.base_vertex >= 0).map(|o| ((o.base_vertex as u32, o.first_index), o)).collect();
        let row = |g: &RtGeom| of.get(&(g.base_vertex, g.first_index)).map_or([0; 4], |o| {
            // (only a kit building's box has the facade's words there)
            let words = if o.lod_role == crate::scene::LOD_KIT_BOX { [o.far_first_index, o.far_index_count] } else { [0; 2] };
            [words[0], words[1], o.min[1].to_bits(), o.max[1].to_bits()]
        });
        Self {
            tiles: cells.iter().map(|&(key, _, min, max)| Tile { key, min, max }).collect(),
            rows: cells.iter().map(|(k, g, ..)| (*k, g.iter().map(row).collect())).collect(),
            ..Default::default()
        }
    }

    /// The tiles from the detailed scene's edge to `FAR_M`, nearest first.
    pub fn wanted(&mut self, eye: Vec3, scene_radius_m: f32) -> Vec<(f32, RtKey)> {
        if self.at.is_none_or(|(at, radius)| radius != scene_radius_m || at.distance(eye) > OVERLAP_M / 2.0) {
            self.at = Some((eye, scene_radius_m));
            self.near = self.tiles.iter().map(|t| (t.distance(eye), t.key)).filter(|t| t.0 > scene_radius_m - OVERLAP_M && t.0 < FAR_M).collect();
            self.near.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
        }
        self.near.clone()
    }

    /// How far a built structure is kept: a far box as long as it is wanted.
    pub fn keep_m(&self, key: RtKey, drop_radius_m: f32) -> f32 {
        if self.rows.contains_key(&key) { drop_radius_m.max(FAR_M + 2.0 * OVERLAP_M) } else { drop_radius_m }
    }

    /// A structure's entries of the geometry table: a far box's facades after them, and how far on in
    /// the bits of `kind` above the object's own (rt_scene.wgsl reads the low byte and bit 31).
    pub fn entries(&self, key: RtKey, mut geos: Vec<[u32; 4]>) -> Vec<[u32; 4]> {
        if let Some(rows) = self.rows.get(&key).filter(|r| r.len() == geos.len()) {
            let n = geos.len() as u32;
            geos.iter_mut().for_each(|g| g[3] |= n << 8);
            geos.extend(rows);
        }
        geos
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::scene::{LOD_KIT_BOX, ObjectKind};

    #[test]
    fn the_switch_is_opt_in_and_the_last_one_wins() {
        let a = |s: &[&str]| on_in(&s.iter().map(|x| x.to_string()).collect::<Vec<_>>());
        assert!(!a(&[]) && a(&["--reflected-city"]) && !a(&["--reflected-city", "--no-reflected-city"]));
    }

    /// The masks: detailed instances and far boxes are on bits of their own, whichever way the statics
    /// split off the moving bodies, and the leaf cards keep theirs.
    #[test]
    fn no_other_ray_meets_the_far_city() {
        let scene = 0x7f & !MASK;
        assert_eq!(MASK & scene, 0);
        assert_eq!(u32::from(MASK) & crate::rt_scene::RT_MASK_LEAF_CARDS, 0);
        for split in [false, true] {
            let near = crate::rt_gi::lumen::motion_guard::static_mask(split) & !MASK;
            assert!(near & scene != 0 && near & MASK == 0);
        }
        assert_eq!(MASK & crate::rt_gi::lumen::motion_guard::MOVING, 0);
    }

    fn city() -> FarCity {
        let mut b = GpuObject::new(ObjectKind::Building, [500.0, 2.0, 0.0], [520.0, 42.0, 20.0], 12, 6, 0);
        b.lod_role = LOD_KIT_BOX;
        (b.far_first_index, b.far_index_count) = (7, 9);
        let g = RtGeom { base_vertex: 0, vertex_count: 4, first_index: 12, index_count: 6, material: 3, kind: 0 };
        let near = (RtKey::FarBox(0, 0), vec![g], Vec3::ZERO, Vec3::splat(100.0));
        let far = (RtKey::FarBox(3, 0), vec![g], Vec3::new(500.0, 2.0, 0.0), Vec3::new(520.0, 42.0, 20.0));
        let gone = (RtKey::FarBox(20, 0), vec![g], Vec3::new(2560.0, 0.0, 0.0), Vec3::new(2600.0, 9.0, 20.0));
        FarCity::new(&[b], &[near, far, gone])
    }

    #[test]
    fn far_tile_selection_responds_to_detail_radius_without_camera_motion() {
        let mut scene = city();
        let eye = Vec3::new(0., 1.7, 5.);
        assert_eq!(scene.wanted(eye, 420.).len(), 1);
        assert!(scene.wanted(eye, 600.).is_empty());
        assert_eq!(scene.wanted(eye, 420.).len(), 1);
    }

    #[test]
    fn far_tile_telemetry_distinguishes_partial_coverage_from_inactive() {
        let mut r = Residency { enabled: true, requested: 6, pending: 1, eligible: 4,
            installed: 3, over_capacity: 1, live: true, ..Default::default() };
        assert_eq!(r.report()["available"], true);
        assert_eq!(r.report()["fallback_reason"], "instance_limit");
        r.over_capacity = 0;
        assert_eq!(r.report()["fallback_reason"], "building_far_geometry");
        r.live = false;
        assert_eq!(r.report()["available"], false);
        r.live = true;
        r.regional = true;
        assert_eq!(r.report()["available"], false);
        assert_eq!(r.report()["fallback_reason"], "regional_view");
    }

    #[test]
    fn a_far_tile_is_wanted_between_the_scene_and_the_far_edge() {
        let mut c = city();
        let keys = |c: &mut FarCity, x: f32| c.wanted(Vec3::new(x, 1.7, 5.0), 420.0).iter().map(|w| w.1).collect::<Vec<_>>();
        assert_eq!(keys(&mut c, 0.0), [RtKey::FarBox(3, 0)]);
        assert_eq!(keys(&mut c, 2000.0), [RtKey::FarBox(20, 0), RtKey::FarBox(3, 0)]);
        assert!(c.keep_m(RtKey::FarBox(3, 0), 640.0) > FAR_M);
        assert_eq!(c.keep_m(RtKey::Kit(1, 0), 640.0), 640.0);
    }

    #[test]
    fn a_far_boxs_facade_follows_its_geometry() {
        let c = city();
        let e = c.entries(RtKey::FarBox(3, 0), vec![[0, 12, 3, 0]]);
        assert_eq!(e.len(), 2);
        assert_eq!((e[0][3] & 255, e[0][3] >> 8), (0, 1));
        assert_eq!(e[1], [7, 9, 2f32.to_bits(), 42f32.to_bits()]);
        assert_eq!(c.entries(RtKey::Kit(1, 0), vec![[1, 2, 3, 5]]), [[1, 2, 3, 5]], "others as they were");
    }

    /// Every anchor is in the reflection's text, and the whole of it is a valid module with the glass
    /// features it is played with, and with the plain ones.
    #[test]
    fn the_reflection_validates_with_the_far_city() {
        let base = crate::look::ShaderFeatures { rt_reflect: true, unified_reflect: true, glass_rt: true, ..crate::look::ShaderFeatures::NONE };
        let glass = crate::look::ShaderFeatures { traced_windows: true, glass_detail: true, photoreal: true, adaptive_glass: true, ..base };
        for (features, measured) in [(base, false), (glass, false), (glass, true), (crate::look::ShaderFeatures { pane_grid: true, ..glass }, true)] {
            crate::look::with_shader_features(features, || {
                let text = apart(crate::rt_scene::module_source(&compiled(crate::wgsl!("rt_reflect.wgsl").to_string(), measured)));
                assert!(text.contains("fn fc_city(") && text.contains("fn fb_pulse(") && text.contains("const RW_RI:"));
                crate::cache_visibility_test::validate(&text);
            });
        }
    }
}
