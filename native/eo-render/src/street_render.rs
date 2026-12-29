//! The street render fixes of 2026-12-09 (the owner's "extremely blurry PBR",
//! "the mirror or windows doesn't work for it", "far strips under my feet"),
//! each behind its own kill switch that restores the previous output exactly:
//!
//! * `--no-rt-near-streets`: the streamed near street packs (cambered
//!   carriageway, kerb faces, walks, paint, crosswalks, banks and the street
//!   ground overlay) join the traced scene as they become resident and leave
//!   it when evicted (street.rs, rt_scene.rs `RtKey::Street`); a tile's flat
//!   far strips (`RtKey::StreetFar`) are no longer traced where its near pack
//!   is. Off: the traced scene holds the far strips alone, as before.
//! * `--no-street-asphalt-4k`: the carriageway's base scan is the 4K CC0
//!   `asphalt_04` (Poly Haven; weathered grey dense-graded asphalt with its
//!   aggregate exposed) at its own measured size, read twice and switched
//!   under a slow field so its repeat never tiles, normalised to the street
//!   material's calibrated mean; its aggregate tap is the same set at a few of
//!   its repeats, in place of the earlier 2K asphalt at 3 m and its aggregate
//!   stretched over 18 m (draw.wgsl `street_surface`). The base and aggregate
//!   need `asphalt_04` loaded (the play look's set A, cc0.rs
//!   `SET_A_PLAY_LOOK`; `--no-asphalt-cracks` unloads it and they fall back to
//!   the 2K scan), and so do the fresh patches (the same set turned and
//!   rescaled, as the 2K scan's were). Its fine contrast is delivered at the
//!   2K scan's (`CC0_ASPHALT_BASE_CONTRAST`, measured on both maps), as its
//!   tone is at the material's mean. `worn_asphalt` and `clean_asphalt` were
//!   tried and rejected: a leaf-strewn brown path, and a featureless new
//!   surface (a fifth of the 2K scan's fine contrast), both measured smoother
//!   than the 2K scan in the road 5-40 m ahead.
//! * `--no-street-sharp`: every street sampler at 16x anisotropy (was 8x on
//!   the street scans' sampler), and the TAAU mip bias (`--render-scale` < 1)
//!   on every street, paint and bank texture read and footprint fade, not
//!   only the 2K scans'; and the details lying on the road (street_pbr.wgsl
//!   `sp_street`: wheel streaks, grit) fade by the footprint's geometric mean,
//!   as the aggregate does, not its long axis (which erased them some 10 m
//!   ahead of a walker's eye).
//! * `--no-street-bank-pbr`: street banks and retaining faces shaded with the
//!   shared 4K CC0 concrete / gravel sets by their slope at every quality
//!   tier (was: only with the AAA detail compiled in, else flat vertex
//!   colour), out to the street scans' own reach; and the street ground
//!   overlay (a near pack's kind-1 part, drawn as the terrain is) keeps its
//!   4K ground scans (cc0.wgsl `cc0_ground`: soil, grass, gravel or concrete
//!   by its tone) to the AAA reach at every tier (was 130-190 m without the
//!   AAA detail) and reads them with the street's TAAU bias.
//! * `--no-street-near-zone`: street tiles within `NEAR_ZONE_M` of the camera
//!   are requested whatever the view cone says, and cooked first (nearest
//!   first, before any tile the view ranks), so the player never stands on
//!   far strips while turning or crossing a tile edge. It asks for at most
//!   the four tiles round the camera, which the view would ask for within a
//!   frame or two anyway: no more packs are cooked at start-up.
//! * `--no-smooth-carriageway`: the carriageway's normals smoothed across its
//!   camber strips and junction fans (street.rs `smooth_carriageway`) in every
//!   mode, not only with a literal `--street-pbr` on the command line.
//! * `--no-street-scan-cracks`: the cracks of the 2K asphalt scan
//!   (`polyhaven-asphalt-02`, the base the 4K `asphalt_04` replaced; the 4K set
//!   has none) laid back over the 4K base where they lay, as a coverage the scan
//!   carries in its albedo alpha (eo-assets street_maps.rs `crack_coverage`,
//!   cooked at load and cached). Up close a crack's own texels replace the
//!   base's terms; past the mask's footprint its share of each pixel is drawn
//!   at the cracks' measured mean tone, roughness and occlusion, so the cracks
//!   thin with distance as a photograph's do instead of vanishing ten metres
//!   ahead. Read twice (the second turned and offset) under the base's own
//!   slow field, so the scan's 3 m repeat never lays one crack down a whole
//!   block. Needs the 4K base (`--no-street-asphalt-4k` off, set A's
//!   `asphalt_04` loaded); off, the scan's alpha is opaque and the shader as
//!   before.
//!
//! * `--street-asphalt-detail` (opt-in; `--no-street-asphalt-detail` restores
//!   the default): use the existing asphalt grain for the primary road base and
//!   its repairs. Needs the 4K base, `--asphalt-cracks` and `--detail-layer`.
//!   Independent of `--periodic-road-detail`, which changes how the grain is cooked.
//!
//! Every switch is read from the process's arguments once (any mode: the
//! shots, `--play`, `--ui`, `--connect`); eo-app's argument parsers accept
//! `SWITCHES` and `ASPHALT_DETAIL_SWITCHES` and leave them to this module.

use std::sync::OnceLock;

/// The kill switches of this module (each restores the earlier output).
pub const SWITCHES: &[&str] = &[
    "--no-rt-near-streets",
    "--no-street-asphalt-4k",
    "--no-street-sharp",
    "--no-street-bank-pbr",
    "--no-street-near-zone",
    "--no-smooth-carriageway",
    "--no-street-scan-cracks",
];

/// Independent of the default-on fixes above. Last explicit form wins.
pub const ASPHALT_DETAIL_SWITCHES: &[&str] = &["--street-asphalt-detail", "--no-street-asphalt-detail"];

pub const PAVING_FEEDBACK_SWITCHES: &[&str] = &["--vt-paving-feedback", "--no-vt-paving-feedback"];

pub fn accepts(arg: &str) -> bool {
    SWITCHES.contains(&arg) || ASPHALT_DETAIL_SWITCHES.contains(&arg)
        || PAVING_FEEDBACK_SWITCHES.contains(&arg)
}

/// Shader requests before device, view and material availability are known.
pub fn options_in(args: &[String]) -> impl Iterator<Item = (&'static str, bool)> + '_ {
    SWITCHES.iter().map(|&flag| {
        let key = flag.strip_prefix("--no-").expect("street exclusion");
        (key, !args.iter().any(|arg| arg == flag))
    }).chain([
        ("street-asphalt-detail", asphalt_detail_requested(args.iter())),
        ("vt-paving-feedback", paving_request(args.iter())),
    ])
}

fn asphalt_detail_requested<S: AsRef<str>>(args: impl Iterator<Item = S>) -> bool {
    args.fold(false, |on, arg| match arg.as_ref() {
        "--street-asphalt-detail" => true,
        "--no-street-asphalt-detail" => false,
        _ => on,
    })
}

fn paving_request<S: AsRef<str>>(args: impl Iterator<Item = S>) -> bool {
    args.fold(false, |on, arg| match arg.as_ref() {
        "--vt-paving-feedback" => true,
        "--no-vt-paving-feedback" => false,
        _ => on,
    })
}

#[cfg(test)]
thread_local! {
    static PAVING_OVERRIDE: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

#[cfg(test)]
pub(crate) fn with_paving_feedback<R>(enabled: bool, body: impl FnOnce() -> R) -> R {
    struct Restore(Option<bool>);
    impl Drop for Restore {
        fn drop(&mut self) {
            PAVING_OVERRIDE.with(|state| state.set(self.0));
        }
    }
    let _restore = Restore(PAVING_OVERRIDE.with(|state| state.replace(Some(enabled))));
    body()
}

fn paving_feedback() -> bool {
    #[cfg(test)]
    if let Some(value) = PAVING_OVERRIDE.with(|v| v.get()) {
        return value;
    }
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| paving_request(std::env::args()))
}

thread_local! {
    static GRAIN_OVERRIDE: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

/// Specialize city shader variants on this thread without changing the launch selection.
#[doc(hidden)]
pub fn with_asphalt_detail<R>(enabled: bool, body: impl FnOnce() -> R) -> R {
    struct Restore(Option<bool>);
    impl Drop for Restore {
        fn drop(&mut self) {
            GRAIN_OVERRIDE.with(|state| state.set(self.0));
        }
    }
    let _restore = Restore(GRAIN_OVERRIDE.with(|state| state.replace(Some(enabled))));
    body()
}

fn asphalt_detail() -> bool {
    if let Some(on) = GRAIN_OVERRIDE.with(|state| state.get()) {
        return on;
    }
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| asphalt_detail_requested(std::env::args()))
}

/// The radius (m, camera to a street tile's rectangle) inside which the near
/// pack is requested whatever the view (`--no-street-near-zone`): half a
/// street tile. It covers the tile the player stands in and the neighbours
/// within a carriageway and a block face of them, so turning round or
/// stepping across a tile edge never meets a pending pack, and the street
/// behind the camera that windows in front of it reflect is resident. At most
/// four tiles (a 128 m tile and three neighbours) sit within it.
pub const NEAR_ZONE_M: f32 = 64.0;

/// (`--no-street-scan-cracks`) The crack mask's footprint on the 2K asphalt scan (m): at 1.2 cm
/// boxes the scan's dark binder between its chips averages to its mean and only its cracks
/// (1-5 cm wide) stay dark. Measured on its diffuse map in linear light (3 m tile, 1.46 mm
/// texels, 8-texel boxes): 1.55 % of its area under half its mean, 2.28 % under 0.58, the crack
/// lines and a few binder specks; at the texel itself 18.9 % is under half (binder).
pub const SCAN_CRACK_MASK_M: f64 = 0.012;
/// (`--no-street-scan-cracks`) The mask's ramp, luminance over the scan's mean at that footprint:
/// all crack under the first, none over the second (the mask then covers 1.53 % of the scan; its
/// coverage-weighted mean tone at the mask's footprint is 0.368, 0.373, 0.347 of the scan's mean,
/// per channel, draw.wgsl `ST_CRACK_TONE`; per texel 0.286, 0.293, 0.269).
pub const SCAN_CRACK_RATIO: [f32; 2] = [0.40, 0.58];

/// The crack mask to cook into the asphalt scan's alpha this run (`--no-street-scan-cracks`: none,
/// the maps and their cache key as before), for a scan tiled every `tile_m` metres.
pub fn scan_crack_mask(tile_m: f64) -> Option<eo_assets::street_maps::CrackMask> {
    scan_cracks().then(|| eo_assets::street_maps::CrackMask { size_tiles: SCAN_CRACK_MASK_M / tile_m, ratio: SCAN_CRACK_RATIO })
}

/// The street samplers' anisotropy with `--no-street-sharp` off (the CC0 sets' own, cc0.rs).
pub const STREET_ANISOTROPY: u16 = 16;
/// The street scans' sampler's earlier anisotropy (`--no-street-sharp`: the JS
/// port's `configureSurfaceTexture`).
pub const STREET_ANISOTROPY_BEFORE: u16 = 8;

fn off(name: &str) -> bool {
    std::env::args().any(|a| a == name)
}

macro_rules! switch {
    ($fn:ident, $flag:literal) => {
        #[doc = concat!("On unless `", $flag, "` is on the command line.")]
        pub fn $fn() -> bool {
            static ON: OnceLock<bool> = OnceLock::new();
            *ON.get_or_init(|| !off($flag))
        }
    };
}

switch!(rt_near_streets, "--no-rt-near-streets");
switch!(asphalt_4k, "--no-street-asphalt-4k");
switch!(sharp, "--no-street-sharp");
switch!(bank_pbr, "--no-street-bank-pbr");
switch!(near_zone, "--no-street-near-zone");
switch!(smooth_carriageway, "--no-smooth-carriageway");
switch!(scan_cracks, "--no-street-scan-cracks");

thread_local! {
    /// (tests) the shader fixes forced off on this thread, to validate their `--no-` forms
    /// without touching the other tests' shaders.
    static SHADER_OFF: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// The shader blocks' names (look.rs `sf_select_full`) and whether each is on in a shader built now.
pub fn shader_feature(name: &str) -> Option<bool> {
    let on = match name {
        "STREET_ASPHALT_4K" => asphalt_4k(),
        "STREET_ASPHALT_DETAIL" => asphalt_detail(),
        "VT_PAVING_FEEDBACK" => paving_feedback(),
        "STREET_SHARP" => sharp(),
        "STREET_BANK_PBR" => bank_pbr(),
        "STREET_SCAN_CRACKS" => scan_cracks(),
        _ => return None,
    };
    Some(on && !SHADER_OFF.with(|c| c.get()))
}

/// Runs `body` with this module's shader blocks off on this thread (their `--no-` forms).
#[cfg(test)]
pub(crate) fn with_shader_fixes_off<R>(body: impl FnOnce() -> R) -> R {
    SHADER_OFF.with(|c| c.set(true));
    let r = body();
    SHADER_OFF.with(|c| c.set(false));
    r
}

/// The street scans' sampler's anisotropy this run.
pub fn street_anisotropy() -> u16 {
    if sharp() { STREET_ANISOTROPY } else { STREET_ANISOTROPY_BEFORE }
}

/// One line for the log: which fixes this run draws.
pub fn describe() -> String {
    format!(
        "street render: rt near streets {}, 4K asphalt base {}, sharp sampling {}, bank pbr {}, near zone {} ({} m), smooth carriageway {}, scan cracks {}, asphalt grain requested {}",
        on_off(rt_near_streets()),
        on_off(asphalt_4k()),
        on_off(sharp()),
        on_off(bank_pbr()),
        on_off(near_zone()),
        NEAR_ZONE_M,
        on_off(smooth_carriageway()),
        on_off(scan_cracks()),
        on_off(asphalt_detail()),
    )
}

fn on_off(b: bool) -> &'static str {
    if b { "on" } else { "off" }
}

#[cfg(test)]
mod tests {
    #[test]
    fn paving_feedback_changes_only_on_explicit_request() {
        let on = "--vt-paving-feedback";
        let off = "--no-vt-paving-feedback";
        assert!(super::accepts(on) && super::accepts(off));
        assert!(!super::paving_request(["--play", "--virtual-texturing", "--street-pbr"].into_iter()));
        assert!(!super::paving_request([on, "--vt-split-feedback", off].into_iter()));
        assert!(super::paving_request([off, on, "--no-street-asphalt-detail"].into_iter()));
    }

    #[test]
    fn asphalt_grain_requires_its_own_opt_in_and_restores_independently() {
        let on = "--street-asphalt-detail";
        let off = "--no-street-asphalt-detail";
        let base = ["--play-look", "--asphalt-cracks", "--detail-layer", "--periodic-road-detail"];
        let requested = |extra: &[&str]| super::asphalt_detail_requested(extra.iter().copied());
        assert!(super::accepts(on) && super::accepts(off));
        assert!(!requested(&base));
        assert!(!requested(&[on, off]));
        assert!(requested(&[off, on, "--no-periodic-road-detail"]));
        assert!(requested(&[on]));
    }

    #[test]
    fn every_switch_is_a_no_form() {
        for s in super::SWITCHES {
            assert!(s.starts_with("--no-"), "{s}");
        }
    }

    /// The city shader validates (naga) with the shader fixes on and with their `--no-` forms,
    /// and the on form holds the 4K asphalt base, the sharp gradient and the bank's reach.
    #[test]
    fn street_render_shaders_validate_on_and_off() {
        let validate = |label: &str, src: &str| {
            let module = wgpu::naga::front::wgsl::parse_str(src).unwrap_or_else(|e| panic!("{label}: {}", e.emit_to_string(src)));
            wgpu::naga::valid::Validator::new(wgpu::naga::valid::ValidationFlags::all(), wgpu::naga::valid::Capabilities::all())
                .validate(&module)
                .unwrap_or_else(|e| panic!("{label}: {}", e.emit_to_string(src)));
        };
        // with TAAU compiled in (`--render-scale` < 1), where the street's gradient scale reads its bias
        let taau = crate::look::ShaderFeatures { taau: true, ..crate::look::shader_features() };
        let city = || crate::look::with_shader_features(taau, crate::look::city_shader_source);
        let on = city();
        validate("street render on", &on);
        // (the 4K base and aggregate need set A's `asphalt_04`: tests/cc0_set_a.rs checks them)
        assert!(on.contains("fn cc0_asphalt_scan("), "the 4K asphalt's terms");
        assert!(on.contains("    gs = taau_grad_scale();\n    return gs;"), "the street takes the TAAU bias");
        assert!(on.contains("ST_SCAN_CUTOFF_M * CC0_VERGE_FADE_START"), "the banks reach the scan cutoff");
        assert!(on.contains("cc0_street_ground = cc0_plain && objects[in.object].lod_role == ST_LOD_STREET_NEAR;"), "the street ground is known");
        assert!(on.contains("aaa_near, SF_AAA_DETAIL || cc0_street_ground)"), "the street ground keeps its scans");
        assert!(on.contains(&format!("const ST_LOD_STREET_NEAR: u32 = {}u;", crate::scene::LOD_STREET_NEAR)));
        let off = super::with_shader_fixes_off(city);
        validate("street render off", &off);
        assert!(!off.contains("cc0_street_asphalt_base(&f"));
        assert!(!off.contains("fn cc0_asphalt_scan("));
        assert!(!off.contains("    gs = taau_grad_scale();\n    return gs;"));
        assert!(off.contains("smoothstep(140.0, 260.0, dist)"));
        assert!(!off.contains("cc0_street_ground"));
        assert!(off.contains("aaa_near, SF_AAA_DETAIL);"));
    }

    /// `--no-street-scan-cracks` takes the scan's cracks out of the shader (its block) and the
    /// cook out of the street maps (no mask: their cache key and alpha as before).
    #[test]
    fn scan_cracks_follow_their_switch() {
        assert_eq!(super::shader_feature("STREET_SCAN_CRACKS"), Some(true));
        assert_eq!(super::with_shader_fixes_off(|| super::shader_feature("STREET_SCAN_CRACKS")), Some(false));
        let m = super::scan_crack_mask(3.0).expect("on by default");
        assert!((m.size_tiles - super::SCAN_CRACK_MASK_M / 3.0).abs() < 1e-12);
        assert!(m.ratio[0] < m.ratio[1] && m.ratio[1] < 1.0, "a ramp under the scan's mean");
        assert!(super::SWITCHES.contains(&"--no-street-scan-cracks"));
        // the shader's footprint is the cook's
        let wgsl = include_str!("draw.wgsl");
        assert!(wgsl.contains(&format!("const ST_CRACK_MASK_M: f32 = {};", super::SCAN_CRACK_MASK_M)), "draw.wgsl ST_CRACK_MASK_M != SCAN_CRACK_MASK_M");
        assert!(wgsl.contains(&format!("const ST_CRACK_STEP: f32 = 1.0 / {:.1};", eo_assets::street_maps::CRACK_ALPHA_SPAN)), "draw.wgsl ST_CRACK_STEP != 1 / CRACK_ALPHA_SPAN");
    }

    #[test]
    fn the_street_sampler_is_sharper_than_before() {
        assert!(super::STREET_ANISOTROPY > super::STREET_ANISOTROPY_BEFORE);
        assert!(super::NEAR_ZONE_M > 0.0 && super::NEAR_ZONE_M <= eo_street::STREET_TILE_M as f32);
    }
}
