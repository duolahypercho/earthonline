//! Unified PBR Materials & Geometry Pipeline switches (Priorities 2–8).
//!
//! Every feature is opt-in on default `medium` (`0.000 ms` — every `// sf:*` block is
//! stripped before Naga/Metal compilation) and carries its own `--<feature>` / `--no-<feature>`
//! kill switch where last-given wins and off restores the exact baseline output.
//!
//! Priority 1 (`--rough-mips` / `--no-rough-mips`) lives in `eo_assets::cc0`.

use std::cell::Cell;
use std::sync::atomic::{AtomicU32, Ordering};

pub const BIT_KIT_WALL_DATUM: u32 = 1 << 31;
pub const BIT_VIRTUAL_TEXTURES: u32 = 1 << 23;
pub const BIT_REBUILD_VT: u32 = 1 << 24;
pub const BIT_PERIODIC_ROAD_DETAIL: u32 = 1 << 25;
pub const BIT_VT_SPLIT_FEEDBACK: u32 = 1 << 26;
pub const BIT_VT_CITY: u32 = 1 << 27;
pub const BIT_RT_WARDROBE: u32 = 1 << 30;
pub const BIT_VT_EXPANDED_SOURCES: u32 = 1 << 29;
pub const BIT_METAHUMAN_TRACE_POSE: u32 = 1 << 28;
pub const BIT_MATERIAL_PARALLAX: u32 = 1 << 22;
pub const BIT_STANDING_WATER: u32 = 1 << 21;
pub const BIT_WET_OPTICS: u32 = 1 << 20;
pub const BIT_PUDDLE_SHORE: u32 = 1 << 19;
pub const BIT_CLEAN_PUDDLES: u32 = 1 << 18;
pub const BIT_ONE_BRDF: u32 = 1 << 0;
pub const BIT_SCAN_COLOUR: u32 = 1 << 1;
pub const BIT_HEX_TILING: u32 = 1 << 2;
pub const BIT_DETAIL_LAYER: u32 = 1 << 3;
pub const BIT_AGE_MODEL: u32 = 1 << 4;
pub const BIT_TEXTURE_STREAM: u32 = 1 << 5;
pub const BIT_FAR_SURFACE: u32 = 1 << 6;
pub const BIT_SURFACE_RELIEF: u32 = 1 << 7;
pub const BIT_DECALS_BY_CAUSE: u32 = 1 << 8;
pub const BIT_CLUSTER_HZB: u32 = 1 << 9;
pub const BIT_SCREEN_CULL: u32 = 1 << 10;
pub const BIT_AUTO_LOD: u32 = 1 << 11;
pub const BIT_TRIM_SHEETS: u32 = 1 << 12;
pub const BIT_EDGE_BEVEL: u32 = 1 << 13;
pub const BIT_EDGE_ROUND: u32 = 1 << 14;
pub const BIT_ORGANIC_WARP: u32 = 1 << 15;
pub const BIT_SMOOTH_UV: u32 = 1 << 16;
pub const BIT_TAG_MATERIALS: u32 = 1 << 17;

/// Default VRAM budget (MB) for the 4K high-res CC0 mip pool when `--texture-stream` is on.
pub const DEFAULT_TEXTURE_POOL_MB: u32 = 768;

/// Every on/off switch owned by this module (paired with its bit for `switch_registry.py`).
pub const SWITCH_BITS: [(&str, &str, u32); 31] = [
    ("--kit-wall-datum", "--no-kit-wall-datum", BIT_KIT_WALL_DATUM),
    ("--rt-wardrobe", "--no-rt-wardrobe", BIT_RT_WARDROBE),
    ("--vt-expanded-sources", "--no-vt-expanded-sources", BIT_VT_EXPANDED_SOURCES),
    ("--metahuman-trace-pose", "--no-metahuman-trace-pose", BIT_METAHUMAN_TRACE_POSE),
    ("--periodic-road-detail", "--no-periodic-road-detail", BIT_PERIODIC_ROAD_DETAIL),
    ("--virtual-texturing-city", "--no-virtual-texturing-city", BIT_VT_CITY),
    ("--vt-split-feedback", "--no-vt-split-feedback", BIT_VT_SPLIT_FEEDBACK),
    ("--virtual-texturing", "--no-virtual-texturing", BIT_VIRTUAL_TEXTURES),
    ("--material-parallax", "--no-material-parallax", BIT_MATERIAL_PARALLAX),
    ("--standing-water", "--no-standing-water", BIT_STANDING_WATER),
    ("--wet-optics", "--no-wet-optics", BIT_WET_OPTICS),
    ("--puddle-shore", "--no-puddle-shore", BIT_PUDDLE_SHORE),
    ("--clean-puddles", "--no-clean-puddles", BIT_CLEAN_PUDDLES),
    ("--one-brdf", "--no-one-brdf", BIT_ONE_BRDF),
    ("--scan-colour", "--no-scan-colour", BIT_SCAN_COLOUR),
    ("--hex-tiling", "--no-hex-tiling", BIT_HEX_TILING),
    ("--detail-layer", "--no-detail-layer", BIT_DETAIL_LAYER),
    ("--age-model", "--no-age-model", BIT_AGE_MODEL),
    ("--texture-stream", "--no-texture-stream", BIT_TEXTURE_STREAM),
    ("--far-surface", "--no-far-surface", BIT_FAR_SURFACE),
    ("--surface-relief", "--no-surface-relief", BIT_SURFACE_RELIEF),
    ("--decals-by-cause", "--no-decals-by-cause", BIT_DECALS_BY_CAUSE),
    ("--cluster-hzb", "--no-cluster-hzb", BIT_CLUSTER_HZB),
    ("--screen-cull", "--no-screen-cull", BIT_SCREEN_CULL),
    ("--auto-lod", "--no-auto-lod", BIT_AUTO_LOD),
    ("--trim-sheets", "--no-trim-sheets", BIT_TRIM_SHEETS),
    ("--edge-bevel", "--no-edge-bevel", BIT_EDGE_BEVEL),
    ("--edge-round", "--no-edge-round", BIT_EDGE_ROUND),
    ("--organic-warp", "--no-organic-warp", BIT_ORGANIC_WARP),
    ("--smooth-uv", "--no-smooth-uv", BIT_SMOOTH_UV),
    ("--tag-materials", "--no-tag-materials", BIT_TAG_MATERIALS),
];

/// Switches promoted to default ON in `--play` and `--play-look` (with `--no-<feature>` kill switches).
/// Keeps `--scan-colour` (alters SF surveyed paint/sidewalk palette), `--texture-stream` (caps 4K pool
/// for low-VRAM GPUs), and `--cluster-hzb` (startup meshlet cook) explicitly opt-in.
pub const PLAY_DEFAULT_SWITCH_BITS: [(&str, &str, u32); 15] = [
    ("--one-brdf", "--no-one-brdf", BIT_ONE_BRDF),
    ("--hex-tiling", "--no-hex-tiling", BIT_HEX_TILING),
    ("--detail-layer", "--no-detail-layer", BIT_DETAIL_LAYER),
    ("--age-model", "--no-age-model", BIT_AGE_MODEL),
    ("--far-surface", "--no-far-surface", BIT_FAR_SURFACE),
    ("--surface-relief", "--no-surface-relief", BIT_SURFACE_RELIEF),
    ("--decals-by-cause", "--no-decals-by-cause", BIT_DECALS_BY_CAUSE),
    ("--screen-cull", "--no-screen-cull", BIT_SCREEN_CULL),
    ("--auto-lod", "--no-auto-lod", BIT_AUTO_LOD),
    ("--trim-sheets", "--no-trim-sheets", BIT_TRIM_SHEETS),
    ("--edge-bevel", "--no-edge-bevel", BIT_EDGE_BEVEL),
    ("--edge-round", "--no-edge-round", BIT_EDGE_ROUND),
    ("--organic-warp", "--no-organic-warp", BIT_ORGANIC_WARP),
    ("--smooth-uv", "--no-smooth-uv", BIT_SMOOTH_UV),
    ("--tag-materials", "--no-tag-materials", BIT_TAG_MATERIALS),
];

/// Bitmask of every `PLAY_DEFAULT_SWITCH_BITS` feature enabled by default in `--play` and `--play-look`.
pub const PLAY_DEFAULT_MASK: u32 = BIT_ONE_BRDF
    | BIT_HEX_TILING
    | BIT_DETAIL_LAYER
    | BIT_AGE_MODEL
    | BIT_FAR_SURFACE
    | BIT_SURFACE_RELIEF
    | BIT_DECALS_BY_CAUSE
    | BIT_SCREEN_CULL
    | BIT_AUTO_LOD
    | BIT_TRIM_SHEETS
    | BIT_EDGE_BEVEL
    | BIT_EDGE_ROUND
    | BIT_ORGANIC_WARP
    | BIT_SMOOTH_UV
    | BIT_TAG_MATERIALS;

/// Flat switch list accepted by `eo-app` parsers (`main.rs`, `play.rs`, `ui.rs`, `net.rs`).
pub const SWITCHES: [&str; 66] = [
    "--kit-wall-datum", "--no-kit-wall-datum",
    "--rt-wardrobe", "--no-rt-wardrobe",
    "--vt-expanded-sources", "--no-vt-expanded-sources",
    "--metahuman-trace-pose", "--no-metahuman-trace-pose",
    "--periodic-road-detail", "--no-periodic-road-detail",
    "--virtual-texturing-city", "--no-virtual-texturing-city",
    "--vt-split-feedback", "--no-vt-split-feedback",
    "--virtual-texturing", "--no-virtual-texturing",
    "--virtual-texturing-cache", "--no-virtual-texturing-cache",
    "--material-parallax", "--no-material-parallax",
    "--standing-water", "--no-standing-water",
    "--wet-optics", "--no-wet-optics",
    "--puddle-shore", "--no-puddle-shore",
    "--clean-puddles", "--no-clean-puddles",
    "--one-brdf", "--no-one-brdf",
    "--scan-colour", "--no-scan-colour",
    "--hex-tiling", "--no-hex-tiling",
    "--detail-layer", "--no-detail-layer",
    "--age-model", "--no-age-model",
    "--texture-stream", "--no-texture-stream",
    "--far-surface", "--no-far-surface",
    "--surface-relief", "--no-surface-relief",
    "--decals-by-cause", "--no-decals-by-cause",
    "--cluster-hzb", "--no-cluster-hzb",
    "--screen-cull", "--no-screen-cull",
    "--auto-lod", "--no-auto-lod",
    "--trim-sheets", "--no-trim-sheets",
    "--edge-bevel", "--no-edge-bevel",
    "--edge-round", "--no-edge-round",
    "--organic-warp", "--no-organic-warp",
    "--smooth-uv", "--no-smooth-uv",
    "--tag-materials", "--no-tag-materials",
    "--wall-condition", "--no-wall-condition", // no mask bit: eo-kit condition.rs reads it
];

/// Value switch for the `--texture-stream` 4K pool VRAM budget in megabytes.
pub const TEXTURE_POOL_MB_SWITCH: &str = "--texture-pool-mb";

static MASK: AtomicU32 = AtomicU32::new(0);
static POOL_MB: AtomicU32 = AtomicU32::new(DEFAULT_TEXTURE_POOL_MB);

thread_local! {
    static SCOPED: Cell<Option<u32>> = const { Cell::new(None) };
}

/// Active bitmask on this thread (scoped override if set, else process global).
pub fn mask() -> u32 {
    SCOPED.with(|s| s.get()).unwrap_or_else(|| MASK.load(Ordering::Relaxed))
}

fn sync_geometry_crates(m: u32) {
    let bevel = (m & BIT_EDGE_BEVEL) != 0;
    let smooth_uv = (m & BIT_SMOOTH_UV) != 0;
    let tag_mats = (m & BIT_TAG_MATERIALS) != 0;
    eo_kit::mesh::set_edge_bevel(bevel);
    eo_street::mesh::set_edge_bevel(bevel);
    eo_street::inlets::set_material_inlets(m & BIT_WET_OPTICS != 0);
    eo_assets::glb::set_weighted_normals(bevel);
    eo_assets::mesh_polish::set_subdivide_curved(bevel);
    eo_assets::mesh_polish::set_auto_uv(smooth_uv || tag_mats);
    eo_assets::mesh_polish::set_bake_curvature(bevel || smooth_uv || tag_mats);
}

/// Set the full process-wide bitmask.
pub fn set_mask(m: u32) {
    MASK.store(m, Ordering::Relaxed);
    sync_geometry_crates(m);
}

/// Snapshot the process-wide `(mask, pool_mb)` for tests.
pub fn snapshot() -> (u32, u32) {
    (MASK.load(Ordering::Relaxed), POOL_MB.load(Ordering::Relaxed))
}

/// Restore a `(mask, pool_mb)` snapshot.
pub fn restore(state: (u32, u32)) {
    MASK.store(state.0, Ordering::Relaxed);
    POOL_MB.store(state.1, Ordering::Relaxed);
    sync_geometry_crates(state.0);
}

/// Parse all module switches from a raw command line (last-given wins per feature).
pub fn mask_from_args<S: AsRef<str>>(args: &[S]) -> u32 {
    let mut m = 0u32;
    for a in args {
        let s = a.as_ref();
        // The existing opt-in material group includes relief. A later
        // individual switch can still toggle it in isolation.
        match s {
            "--advanced-pbr" => m |= BIT_MATERIAL_PARALLAX,
            "--no-advanced-pbr" => m &= !BIT_MATERIAL_PARALLAX,
            "--no-virtual-texturing-cache" => m |= BIT_REBUILD_VT,
            "--virtual-texturing-cache" => m &= !BIT_REBUILD_VT,
            _ => {}
        }
        for &(on, off, bit) in &SWITCH_BITS {
            if s == on {
                m |= bit;
            } else if s == off {
                m &= !bit;
            }
        }
    }
    m
}

/// Parse `--texture-pool-mb <MB>` from raw arguments (defaults to `DEFAULT_TEXTURE_POOL_MB`).
pub fn pool_mb_from_args<S: AsRef<str>>(args: &[S]) -> u32 {
    let mut out = DEFAULT_TEXTURE_POOL_MB;
    let mut i = 0;
    while i < args.len() {
        if args[i].as_ref() == TEXTURE_POOL_MB_SWITCH {
            if let Some(v) = args.get(i + 1).and_then(|s| s.as_ref().parse::<u32>().ok()) {
                out = v.clamp(128, 4096);
            }
            i += 2;
        } else {
            i += 1;
        }
    }
    out
}

/// Apply all switches from raw arguments before pipelines or asset workers start.
pub fn set_from_args<S: AsRef<str>>(args: &[S]) {
    let m = mask_from_args(args);
    MASK.store(m, Ordering::Relaxed);
    POOL_MB.store(pool_mb_from_args(args), Ordering::Relaxed);
    sync_geometry_crates(m);
}

/// Run `body` with `m` active on this thread only (safe for parallel tests).
pub fn with_mask<R>(m: u32, body: impl FnOnce() -> R) -> R {
    let old = SCOPED.with(|s| s.replace(Some(m)));
    struct Restore(Option<u32>);
    impl Drop for Restore {
        fn drop(&mut self) {
            SCOPED.with(|s| s.set(self.0));
        }
    }
    let _r = Restore(old);
    body()
}

/// Current `--texture-pool-mb` budget (megabytes).
pub fn texture_pool_mb() -> u32 {
    POOL_MB.load(Ordering::Relaxed)
}

/// Set `--texture-pool-mb` directly.
pub fn set_texture_pool_mb(mb: u32) {
    POOL_MB.store(mb.clamp(128, 4096), Ordering::Relaxed);
}

#[inline]
fn has(bit: u32) -> bool {
    (mask() & bit) != 0
}

pub fn material_parallax() -> bool {
    crate::lab::toggle_bool("material_parallax", has(BIT_MATERIAL_PARALLAX))
}
pub fn standing_water() -> bool { has(BIT_STANDING_WATER) }
pub fn wet_optics() -> bool { has(BIT_WET_OPTICS) }
pub fn puddle_shore() -> bool { has(BIT_PUDDLE_SHORE) }
pub fn clean_puddles() -> bool { has(BIT_CLEAN_PUDDLES) }
pub fn one_brdf() -> bool { has(BIT_ONE_BRDF) }
pub fn scan_colour() -> bool { has(BIT_SCAN_COLOUR) }
pub fn hex_tiling() -> bool { has(BIT_HEX_TILING) }
pub fn detail_layer() -> bool { has(BIT_DETAIL_LAYER) }
pub fn periodic_road_detail() -> bool { detail_layer() && has(BIT_PERIODIC_ROAD_DETAIL) }
pub fn kit_wall_datum() -> bool { has(BIT_KIT_WALL_DATUM) && (age_model() || trim_sheets() || decals_by_cause()) }
pub fn age_model() -> bool { has(BIT_AGE_MODEL) }
pub fn texture_stream() -> bool { has(BIT_TEXTURE_STREAM) }
pub fn virtual_texturing() -> bool { has(BIT_VIRTUAL_TEXTURES) }
pub fn rt_wardrobe() -> bool { has(BIT_RT_WARDROBE) }
pub fn metahuman_trace_pose() -> bool { has(BIT_METAHUMAN_TRACE_POSE) }
pub fn vt_city() -> bool { has(BIT_VT_CITY) }
pub fn vt_expanded_sources() -> bool { has(BIT_VT_EXPANDED_SOURCES) }
pub fn vt_split_feedback() -> bool { has(BIT_VT_SPLIT_FEEDBACK) }
pub fn rebuild_vt() -> bool { has(BIT_REBUILD_VT) }
pub fn far_surface() -> bool { has(BIT_FAR_SURFACE) }
pub fn surface_relief() -> bool { has(BIT_SURFACE_RELIEF) }
pub fn decals_by_cause() -> bool { has(BIT_DECALS_BY_CAUSE) }
pub fn cluster_hzb() -> bool { has(BIT_CLUSTER_HZB) }
pub fn screen_cull() -> bool { has(BIT_SCREEN_CULL) }
pub fn auto_lod() -> bool { has(BIT_AUTO_LOD) }
pub fn trim_sheets() -> bool { has(BIT_TRIM_SHEETS) }
pub fn edge_bevel() -> bool { has(BIT_EDGE_BEVEL) }
pub fn edge_round() -> bool { has(BIT_EDGE_ROUND) }
pub fn organic_warp() -> bool { has(BIT_ORGANIC_WARP) }
pub fn smooth_uv() -> bool { has(BIT_SMOOTH_UV) }
pub fn tag_materials() -> bool { has(BIT_TAG_MATERIALS) }

/// JSON summary for shot/bench manifests.
pub fn report_json() -> serde_json::Value {
    serde_json::json!({
        "rough_mips": eo_assets::cc0::rough_mips(),
        "wet_optics": wet_optics(),
        "puddle_shore": puddle_shore(),
        "clean_puddles": clean_puddles(),
        "one_brdf": one_brdf(),
        "scan_colour": scan_colour(),
        "hex_tiling": hex_tiling(),
        "detail_layer": detail_layer(),
        "periodic_road_detail": periodic_road_detail(),
        "seamless_detail": crate::seamless_detail::on(),
        "kit_wall_datum": kit_wall_datum(),
        "age_model": age_model(),
        "texture_stream": texture_stream(),
        "virtual_texturing": virtual_texturing(),
        "vt_city_requested": vt_city(),
        "vt_expanded_sources_requested": vt_expanded_sources(),
        "rt_wardrobe_requested": rt_wardrobe(),
        "metahuman_trace_pose_requested": metahuman_trace_pose(),
        "vt_split_feedback_requested": vt_split_feedback(),
        "texture_pool_mb": texture_pool_mb(),
        "far_surface": far_surface(),
        "surface_relief": surface_relief(),
        "material_parallax": material_parallax(),
        "decals_by_cause": decals_by_cause(),
        "cluster_hzb": cluster_hzb(),
        "screen_cull": screen_cull(),
        "auto_lod": auto_lod(),
        "trim_sheets": trim_sheets(),
        "edge_bevel": edge_bevel(),
        "edge_round": edge_round(),
        "organic_warp": organic_warp(),
        "smooth_uv": smooth_uv(),
        "tag_materials": tag_materials(),
    })
}

#[cfg(test)]
#[path = "parallax_tests.rs"]
mod parallax_tests;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn switches_default_off_and_last_given_wins() {
        assert_eq!(mask_from_args::<&str>(&[]), 0);
        assert_eq!(mask_from_args(&["--vt-expanded-sources"]), BIT_VT_EXPANDED_SOURCES);
        assert_eq!(mask_from_args(&["--virtual-texturing-city", "--vt-expanded-sources",
            "--no-vt-expanded-sources"]), BIT_VT_CITY);
        assert_eq!(mask_from_args(&["--standing-water", "--no-standing-water"]), 0);
        assert_eq!(mask_from_args(&["--no-standing-water", "--standing-water"]), BIT_STANDING_WATER);
        assert_eq!(mask_from_args(&["--clean-puddles", "--no-clean-puddles"]), 0);
        assert_eq!(mask_from_args(&["--no-clean-puddles", "--clean-puddles"]), BIT_CLEAN_PUDDLES);
        let m = mask_from_args(&["--one-brdf", "--hex-tiling", "--no-one-brdf", "--trim-sheets"]);
        assert_eq!(m & BIT_ONE_BRDF, 0);
        assert_ne!(m & BIT_HEX_TILING, 0);
        assert_ne!(m & BIT_TRIM_SHEETS, 0);
        assert_eq!(pool_mb_from_args(&["--texture-pool-mb", "512"]), 512);
        assert_eq!(pool_mb_from_args::<&str>(&[]), DEFAULT_TEXTURE_POOL_MB);
    }

    #[test]
    fn periodic_road_detail_is_opt_in_and_requires_detail() {
        let on = "--periodic-road-detail";
        let off = "--no-periodic-road-detail";
        assert_eq!(PLAY_DEFAULT_MASK & BIT_PERIODIC_ROAD_DETAIL, 0);
        assert!(SWITCHES.contains(&on) && SWITCHES.contains(&off));
        with_mask(mask_from_args(&[on]), || assert!(!periodic_road_detail()));
        with_mask(mask_from_args(&["--detail-layer", on, off]), || assert!(!periodic_road_detail()));
        with_mask(mask_from_args(&["--detail-layer", off, on]), || assert!(periodic_road_detail()));
    }

    #[test]
    fn with_mask_is_thread_scoped_and_restores() {
        let before = mask();
        with_mask(BIT_ONE_BRDF | BIT_AGE_MODEL, || {
            assert!(one_brdf());
            assert!(age_model());
            assert!(!hex_tiling());
            with_mask(0, || assert!(!one_brdf()));
            assert!(one_brdf());
        });
        assert_eq!(mask(), before);
    }

    fn validate(name: &str, src: &str) {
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
    }

    #[test]
    fn kit_wall_datum_city_variants() {
        use crate::look::{self, ShaderFeatures};
        let on = "--kit-wall-datum";
        let off = "--no-kit-wall-datum";
        let bit = BIT_KIT_WALL_DATUM;
        assert_eq!(bit & PLAY_DEFAULT_MASK, 0);
        assert_eq!(mask_from_args(&[off, on]), bit);
        assert_eq!(mask_from_args(&[on, off]), 0);
        assert!(!with_mask(bit, kit_wall_datum));
        let features = ShaderFeatures { facade_patina: true, ..ShaderFeatures::ALL };
        look::with_shader_features(features, || {
            let city = |mask| with_mask(mask, || look::city_shader_source_class(look::CITY_GENERAL));
            let base = PLAY_DEFAULT_MASK | BIT_VIRTUAL_TEXTURES;
            assert_eq!(city(base), city(base | mask_from_args(&[on, off])));
            assert_ne!(city(base), city(base | bit));
            for mask in [BIT_AGE_MODEL, BIT_TRIM_SHEETS, BIT_DECALS_BY_CAUSE, base] {
                assert!(with_mask(mask | bit, kit_wall_datum));
                validate("kit-wall-datum", &city(mask | bit));
            }
            let opening = ShaderFeatures { pcg_opening_trim: true, ..features };
            for mask in [0, bit, (base | bit) & !BIT_TRIM_SHEETS] {
                let off = city(mask);
                let requested = look::with_shader_features(opening, || city(mask));
                assert_eq!(off, requested, "trim cannot run without trim sheets");
                validate("pcg-opening-trim-no-sheets", &requested);
            }
            for mask in [BIT_TRIM_SHEETS, BIT_TRIM_SHEETS | bit, base | bit | BIT_TRIM_SHEETS] {
                let rest = city(mask);
                let actual = look::with_shader_features(opening, || city(mask));
                assert_ne!(actual, rest);
                validate("pcg-opening-trim", &actual);
            }
        });
    }

    #[test]
    fn material_parallax_draw_paths_validate_in_naga_and_msl() {
        use crate::look::{self, ShaderFeatures};
        let opt = mask_from_args(&["--material-parallax"]);
        assert_eq!(opt, BIT_MATERIAL_PARALLAX);
        assert_eq!(mask_from_args(&["--material-parallax", "--no-material-parallax"]), 0);
        assert_eq!(PLAY_DEFAULT_MASK & opt, 0);
        assert_eq!(mask_from_args(&["--advanced-pbr"]), opt);
        assert_eq!(mask_from_args(&["--advanced-pbr", "--no-material-parallax"]), 0);
        assert_eq!(mask_from_args(&["--advanced-pbr", "--no-advanced-pbr"]), 0);
        for (features, mask) in [
            (ShaderFeatures::NONE, opt),
            (ShaderFeatures { pbr: crate::brdf::PbrFeatures(crate::brdf::PbrFeatures::ALL | crate::brdf::PbrFeatures::MAPS), ..ShaderFeatures::ALL }, opt | PLAY_DEFAULT_MASK),
            (ShaderFeatures::ALL, opt | PLAY_DEFAULT_MASK | BIT_TEXTURE_STREAM),
        ] {
            with_mask(mask, || look::with_shader_features(features, || {
                validate("parallax-city", &look::city_shader_source());
                for class in [look::CITY_LANDMARK, look::CITY_STREET, look::CITY_GENERAL, look::CITY_SPECIAL, look::CITY_GLASS] {
                    validate("parallax-split", &look::city_shader_source_class(class));
                }
                validate("parallax-props", &crate::props::prop_draw_source());
                validate("parallax-agents", &crate::agents::compact_agent_source(false, true));
            }));
        }
    }

    #[test]
    fn one_brdf_and_scan_colour_validate_in_naga_and_msl() {
        with_mask(BIT_STANDING_WATER | BIT_WET_OPTICS | BIT_CLEAN_PUDDLES | BIT_PUDDLE_SHORE | BIT_ONE_BRDF, || {
            crate::look::with_shader_features(crate::look::ShaderFeatures::ALL, || {
                validate("standing-water", &crate::look::city_shader_source_class(crate::look::CITY_STREET));
            });
        });
        with_mask(BIT_WET_OPTICS | BIT_CLEAN_PUDDLES | BIT_PUDDLE_SHORE | BIT_ONE_BRDF, || {
            crate::look::with_shader_features(crate::look::ShaderFeatures::ALL, || {
                validate("wet-optics", &crate::look::city_shader_source_class(crate::look::CITY_STREET));
            });
        });
        with_mask(BIT_CLEAN_PUDDLES | BIT_PUDDLE_SHORE | BIT_ONE_BRDF, || {
            crate::look::with_shader_features(crate::look::ShaderFeatures::ALL, || {
                validate("puddle-shore", &crate::look::city_shader_source_class(crate::look::CITY_STREET));
            });
        });
        with_mask(BIT_CLEAN_PUDDLES | BIT_ONE_BRDF, || {
            crate::look::with_shader_features(crate::look::ShaderFeatures::ALL, || {
                validate("clean-puddles", &crate::look::city_shader_source_class(crate::look::CITY_STREET));
            });
        });
        with_mask(0, || {
            crate::look::with_shader_features(crate::look::ShaderFeatures::NONE, || {
                let city = crate::look::city_shader_source();
                assert!(city.contains("const SF_ONE_BRDF: bool = false;"));
                assert!(!city.contains("brdf_thin_film_fresnel(brdf_vh"), "ONE_BRDF block must be stripped on medium");
                validate("city-medium-off", &city);
            });
        });
        let play_sf = crate::look::ShaderFeatures {
            street_pbr: true,
            photoreal: true,
            photo_tonemap: true,
            ..crate::look::ShaderFeatures::ALL
        };
        with_mask(
            BIT_ONE_BRDF | BIT_SCAN_COLOUR | BIT_HEX_TILING | BIT_DETAIL_LAYER | BIT_AGE_MODEL
                | BIT_TEXTURE_STREAM | BIT_FAR_SURFACE | BIT_SURFACE_RELIEF | BIT_DECALS_BY_CAUSE
                | BIT_TRIM_SHEETS | BIT_EDGE_BEVEL | BIT_EDGE_ROUND | BIT_ORGANIC_WARP | BIT_SMOOTH_UV,
            || {
                crate::look::with_shader_features(play_sf, || {
                    let city = crate::look::city_shader_source();
                    assert!(city.contains("const SF_ONE_BRDF: bool = true;"));
                    assert!(city.contains("brdf_thin_film_fresnel(brdf_vh"));
                    assert!(city.contains("const SF_SCAN_COLOUR: bool = true;"));
                    assert!(city.contains("fn cc0_hex_tap("));
                    assert!(city.contains("fn cc0_apply_detail("));
                    assert!(city.contains("fn age_apply("));
                    assert!(city.contains("fn far_surface_apply("));
                    assert!(city.contains("fn cc0_pom_self_shadow("));
                    assert!(city.contains("fn trim_sheet_apply_wall("));
                    assert!(city.contains("fn geom_edge_round("));
                    assert!(city.contains("fn geom_organic_warp("));
                    assert!(city.contains("fn cc0_biplanar_smooth("));
                    assert!(city.contains("let tail_slice = layer >> 6;"));
                    validate("city-p2-p8-geom-on", &city);
                let street = crate::look::city_shader_source_class(crate::look::CITY_STREET);
                assert!(street.contains("sc_true * sc_warm"), "SCAN_COLOUR must stay active in CITY_STREET");
                validate("city-street-one-brdf", &street);
                let general = crate::look::city_shader_source_class(crate::look::CITY_GENERAL);
                assert!(general.contains("fn trim_sheet_apply_wall("), "TRIM_SHEETS must stay active in CITY_GENERAL");
                validate("city-general-one-brdf", &general);
                let landmark = crate::look::city_shader_source_class(crate::look::CITY_LANDMARK);
                assert!(landmark.contains("fn trim_sheet_apply_wall("), "TRIM_SHEETS must stay active in CITY_LANDMARK");
                assert!(landmark.contains("fn age_apply("), "AGE_MODEL must stay active in CITY_LANDMARK");
                validate("city-landmark-p2-p8", &landmark);
                let glass = crate::look::city_shader_source_class(crate::look::CITY_GLASS);
                assert!(glass.contains("brdf_thin_film_fresnel(nv"), "ONE_BRDF thin-film must stay active in CITY_GLASS");
                assert!(glass.contains("fn geom_organic_warp("), "ORGANIC_WARP glass oil-canning must stay active in CITY_GLASS");
                validate("city-glass-one-brdf", &glass);
                let props = crate::props::prop_draw_source();
                assert!(props.contains("const SF_ONE_BRDF: bool = false;"));
                assert!(props.contains("fn geom_edge_round("), "EDGE_ROUND_ALL must stay active in props");
                validate("props-geom-polish", &props);
                let far = crate::look::city_shader_source_far();
                assert!(far.contains("const SF_ONE_BRDF: bool = false;"));
                assert!(far.contains("fn far_surface_apply("), "FAR_SURFACE must remain active in far layer");
                validate("far-one-brdf-stripped", &far);
                validate("farshore-one-brdf", &crate::farshore::shader_source_for_tests());
            });
        });
    }
}
