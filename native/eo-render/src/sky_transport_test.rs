//! The reference wall sees .90 diffuse sky plus .10 from the street.
//! Of the street contribution, .08 comes from direct sun, .02 from sky.
use super::*;
use crate::cache_visibility_test::validate;

/// One WGSL function's text.
fn function<'a>(src: &'a str, name: &str) -> &'a str {
    let at = src.find(name).unwrap();
    let len = src[at..].find("\n}").unwrap() + 2;
    &src[at..at + len]
}

/// ambient.wgsl's daylight block alone, in a shader that reads `levels` of the
/// volume, with `body` as its compute entry.
fn module(levels: u32, body: &str) -> String {
    let f = ShaderFeatures {
        sky_transport: true,
        ..ShaderFeatures::NONE
    };
    let ambient = with_shader_features(f, || sf_select(crate::wgsl!("ambient.wgsl")));
    let mut src = String::from(
        r#"
struct Rig { hemi_sky: vec4f, sh: array<vec4f,9>, lx: array<vec4f,24> }
var<private> look: Rig;
struct AmbGround { g: vec4f, w: f32 }
fn lk_smooth(e0: f32, e1: f32, x: f32) -> f32 {
    let t = clamp((x - e0) / (e1 - e0), 0., 1.);
    return t * t * (3. - 2. * t);
}
// The occluder light runs: `amb_day_environment`'s street sky is read.
fn amb_ol_on() -> bool { return true; }
@group(0) @binding(0) var<storage,read_write> meter: array<vec4f>;
"#,
    );
    src.push_str(&format!(
        "const AMB_SHADER_LEVELS: u32 = {levels}u;\nconst OL_LID_R0: f32 = {:?};\nconst OL_LID_R1: f32 = {:?};\n",
        eo_look::occluder::LID_R0,
        eo_look::occluder::LID_R1
    ));
    for name in ["fn amb_vis(", "fn amb_lid_share(", "fn amb_soffit_exitance("] {
        src.push_str(function(&ambient, name));
        src.push('\n');
    }
    let start = ambient.find("var<private> amb_day_mask").unwrap();
    let end = ambient
        .find("// look_light's indirect diffuse irradiance")
        .unwrap();
    src.push_str(&ambient[start..end]);
    src.push_str(body);
    src
}

/// The Full path on a grey wall, over daylight weights 0, .5 and 1.
const FURNACE: &str = r#"
@compute @workgroup_size(1)
fn furnace(@builtin(global_invocation_id) id: vec3u) {
    let i = id.x;
    look.hemi_sky.w = f32(id.y) * .5;
    look.sh[4].w = .2; look.sh[5].w = .2; look.sh[6].w = .2;
    look.sh[7].w = .16; look.sh[8].w = .16; look.lx[23].w = .16;
    // The street's sun exitance, here at the daylight's own albedo.
    look.lx[0] = vec4f(0., .16, .16, .16);
    look.lx[17].w = select(.0, 1., i == 11u);
    let probe = select(0., .5 * f32(i), i < 3u);
    amb_day_mask = 1. - probe;
    amb_day_open = vec3f(1.);
    let vs = select(.5, 0., i <= 2u || (i >= 6u && i <= 8u));
    let vg = select(1., 0., i >= 5u && i <= 8u);
    let env = amb_day_environment(vec3f(mix(1., 3., probe)), .5, vs, vg, vs + .5 * vg);
    let coverage = select(select(1., .5, i == 9u), 0., i < 3u);
    let sunlit = i == 3u || i == 7u || i == 8u || i == 10u || i == 11u;
    let share = select(0., .5, sunlit);
    let a = AmbGround(vec4f(share, 0., -share, 0.), coverage);
    let cloud = select(1., 0., i == 8u || i == 10u);
    let delta = amb_day_return(a, vec3f(1., 0., 0.), cloud, vec3f(0.));
    let index = 2u * (12u * id.y + i);
    meter[index] = vec4f(env + delta, 1.);
    meter[index+1u] = vec4f(env, 1.);
}
"#;

/// The Plane path on the same wall at `PLANE_SAMPLES`, without the daylight and
/// with it, beside the Full path on the same visibility.
const PLANE: &str = r#"
@compute @workgroup_size(1)
fn furnace(@builtin(global_invocation_id) id: vec3u) {
    let i = id.x;
    look.hemi_sky.w = f32(id.y);
    look.sh[4].w = .2; look.sh[5].w = .2; look.sh[6].w = .2;
    look.sh[7].w = .16; look.sh[8].w = .16;
    // The street's sun exitance (`Day::street_sun`, grey()).
    look.lx[0] = vec4f(0., .24, .24, .24);
    look.lx[19] = vec4f(.3);
    look.lx[20] = vec4f(.1);
    look.lx[23] = vec4f(.6, .6, .6, .16);
    let lid = i == 1u || i == 3u;
    let c = select(select(vec4f(.5, 0., .5, 0.), vec4f(.1, 0., .3, 0.), i == 2u), vec4f(.2, 0., -.1, 0.), lid);
    let cloud = select(1., 0., i == 3u);
    let n = vec3f(1., 0., 0.);
    let t = .5;
    let vs = min(amb_vis(c, n), t);
    // amb_irradiance lights the blocked sky by the stand-in before the daylight terms.
    let stand_in = look.lx[23].xyz * (t - vs);
    let plane_env = amb_day_plane(c, vec3f(1.), t, vs, 1.);
    let plane_back = amb_day_plane_return(c, n, cloud);
    // The Full path, its level reading the open share the plane takes from the street's sky.
    let vg = clamp(c.x + c.z, 0., 1.);
    let occluder = mix(look.lx[23].xyz, amb_soffit_exitance(vg), amb_lid_share(c));
    let share = .5 * vg;
    let a = AmbGround(vec4f(share, 0., -share, 0.), 1.);
    let wall_env = amb_day_environment(vec3f(1.), t, vs, vg, vs + .5 * vg);
    let wall_back = amb_day_return(a, n, cloud, vec3f(0.));
    let index = 2u * (4u * id.y + i);
    meter[index] = vec4f(stand_in + plane_env + plane_back, 1.);
    meter[index+1u] = vec4f(occluder * (t - vs) + wall_env + wall_back, 1.);
}
"#;

/// The Full path on a grey underside and on a wall with its sky hidden, over a
/// street that sees half the sky, the levels reading the open ground's share
/// from none to all of the lower hemisphere in `UNDERSIDE_STEPS` steps.
const UNDERSIDE: &str = r#"
@compute @workgroup_size(1)
fn furnace(@builtin(global_invocation_id) id: vec3u) {
    let i = id.x;
    let wall = id.y == 1u;
    look.hemi_sky.w = 1.;
    look.sh[4].w = .2; look.sh[5].w = .2; look.sh[6].w = .2;
    look.sh[7].w = .16; look.sh[8].w = .16; look.lx[23].w = .16;
    look.lx[0] = vec4f(0., .24, .24, .24);
    amb_day_mask = 1.;
    let n = select(vec3f(0., -1., 0.), vec3f(1., 0., 0.), wall);
    let t = .5 * n.y + .5;
    let lower = 1. - t;
    let env = amb_day_environment(select(vec3f(.2), vec3f(1.), wall), t, 0., .5, .5 * lower);
    let a = AmbGround(vec4f(.25 * f32(i) * lower, 0., 0., 0.), 1.);
    let back = amb_day_return(a, n, 1., vec3f(0.));
    let index = 2u * (5u * id.y + i);
    meter[index] = vec4f(env + back, 1.);
    meter[index+1u] = vec4f(env, 1.);
}
"#;
const UNDERSIDE_STEPS: u32 = 5;

/// The agents' module over the city part `city`, as agents.rs composes it.
fn agents_source(city: &str) -> String {
    format!(
        "{}\n{}\n{}\n{}\n{}\n{}\n{}",
        city,
        "const SF_PEOPLE_SHADING: bool = true;\nconst SF_PEOPLE_BOUNCE: bool = true;\nconst SF_PEOPLE_LAMPS: bool = true;",
        crate::agents::car_wgsl(),
        crate::wgsl!("agents_types.wgsl"),
        crate::wgsl!("agents_common.wgsl"),
        sf_select(crate::wgsl!("agents_draw.wgsl")),
        sf_select(crate::wgsl!("sky_velocity.wgsl")),
    )
}

/// CPU reference of ambient.wgsl's daylight terms at full daylight weight under
/// an open probe mask. The GPU charts hold the shader to the same numbers.
#[derive(Clone, Copy)]
struct Day {
    /// The daylight's ground on a down-facing surface and its solar part
    /// (`sh[4..9].w`, `lx[23].w`).
    ground: [f64; 3],
    solar: [f64; 3],
    /// The street's sunlit exitance, the ground bounce's (`lx[0].yzw`): what
    /// returns over the open share in place of `solar`.
    street_sun: [f64; 3],
    /// A deck's underside over an open street, its sky part alone, and the
    /// Plane stand-in for what hides the sky (`lx[19]`, `lx[20]`, `lx[23]`).
    deck: [f64; 3],
    deck_sky: [f64; 3],
    stand_in: [f64; 3],
}

/// A surface: the environment on it, its upper hemisphere's share, the sky it
/// sees and the street's own sky.
#[derive(Clone, Copy)]
struct Face {
    env: [f64; 3],
    t: f64,
    vs: f64,
    vg: f64,
}

impl Day {
    /// The ground's light counted on a face whose lower hemisphere holds `share`
    /// of open ground: `amb_day_kept` with `amb_day_measured`, which is what a
    /// person's foot sample replaces.
    fn ground_light(&self, f: Face, share: f64, cloud: f64) -> [f64; 3] {
        [0, 1, 2].map(|c| {
            let below = f.env[c].min(self.ground[c] * (1. - f.t));
            let kept = below * f.vg;
            let sun_kept = kept * self.solar[c] / self.ground[c].max(1e-8);
            let sky = (self.ground[c] - self.solar[c]).max(0.);
            kept + share * (self.street_sun[c] * cloud + sky * (1. - f.vg)) - sun_kept
        })
    }

    /// The daylight on the face, with `occluder` lighting the sky it does not see.
    fn light(&self, f: Face, occluder: [f64; 3], share: f64, cloud: f64) -> [f64; 3] {
        let ground = self.ground_light(f, share, cloud);
        [0, 1, 2].map(|c| {
            let below = f.env[c].min(self.ground[c] * (1. - f.t));
            occluder[c] * (f.t - f.vs) + (f.env[c] - below) * f.vs / f.t.max(1e-6) + ground[c]
        })
    }

    /// `amb_soffit_exitance`.
    fn soffit(&self, vg: f64) -> [f64; 3] {
        [0, 1, 2].map(|c| vg * (self.deck[c] + (1. - vg) * self.deck_sky[c]))
    }

    /// What hides the sky on the Plane path: the stand-in, and under a lid the
    /// deck's underside by the lid's share.
    fn plane_occluder(&self, vg: f64, lid: f64) -> [f64; 3] {
        let soffit = self.soffit(vg);
        [0, 1, 2].map(|c| self.stand_in[c] + (soffit[c] - self.stand_in[c]) * lid)
    }

    /// The default on a face: the stand-in over the hidden sky and the rig's
    /// share of the whole environment, `1 - t + vs` (ambient.wgsl without the switch).
    fn default_light(&self, f: Face) -> [f64; 3] {
        [0, 1, 2].map(|c| self.stand_in[c] * (f.t - f.vs) + f.env[c] * (1. - f.t + f.vs))
    }

    /// The Plane path: `amb_irradiance`'s stand-in with `amb_day_plane` and
    /// `amb_day_plane_return`. Outside a lid the default; under one the deck's
    /// underside over the hidden sky and the street's sky for the open share;
    /// between them by the lid's share.
    fn plane(&self, f: Face, lid: f64, cloud: f64) -> [f64; 3] {
        let default = self.default_light(f);
        let under = self.light(f, self.soffit(f.vg), (1. - f.t) * f.vg, cloud);
        [0, 1, 2].map(|c| default[c] * (1. - lid) + under[c] * lid)
    }

    /// `amb_day_return`'s share over known ground, from the share the levels
    /// read: never less on an underside than the street's sky under it (with
    /// the occluder light, which reads that sky).
    fn return_share(measured: f64, n_y: f64, vg: f64) -> f64 {
        measured.max((-n_y).max(0.) * vg)
    }
}

/// The charts' grey daylight and the environment on their wall; the street
/// half again as bright as the daylight's ground in the sun.
fn grey() -> (Day, [f64; 3]) {
    let day = Day {
        ground: [0.2; 3],
        solar: [0.16; 3],
        street_sun: [0.24; 3],
        deck: [0.3; 3],
        deck_sky: [0.1; 3],
        stand_in: [0.6; 3],
    };
    (day, [1.; 3])
}

/// The plane chart's visibilities `(a0, ay)` and cloud transmittance: open,
/// under a lid, between walls, and under the lid in a cloud's shadow.
const PLANE_SAMPLES: [(f64, f64, f64); 4] = [
    (0.5, 0.5, 1.),
    (0.2, -0.1, 1.),
    (0.1, 0.3, 1.),
    (0.2, -0.1, 0.),
];

/// A wall with the plane's visibility `(a0, ay)`, and the lid's share there.
fn plane_face(env: [f64; 3], a0: f64, ay: f64) -> (Face, f64) {
    let face = Face {
        env,
        t: 0.5,
        vs: a0.min(0.5),
        vg: (a0 + ay).clamp(0., 1.),
    };
    (face, eo_look::occluder::lid_share(a0, a0 + ay))
}

fn luminance(c: [f64; 3]) -> f64 {
    0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2]
}

/// The shade cards' clear daylight (day 265, 13 h): its own light, and the
/// terms the shader reads from it.
fn clear_day() -> (eo_look::phys::Daylight, Day) {
    let day = eo_look::phys::Daylight::new(eo_look::sun::sun_at(265., 13.).dir(), 1., 1.);
    let [ground, solar] = ground_daylight(&day, [1.; 3]).map(|rgb| rgb.map(f64::from));
    let up = day.face_split([0., 1., 0.]);
    let street = up.sky.map(|v| eo_look::bounce::LOBE_SKY_ALBEDO * v);
    let down = day.face_split([0., -1., 0.]).ground;
    let reference = Day {
        ground,
        solar,
        // eo-look `bounce::sun_exitance`: the key's envelope is 1 at this sun.
        street_sun: up.sun.map(|v| eo_look::bounce::GROUND_ALBEDO * v),
        deck: [0, 1, 2].map(|c| {
            eo_look::occluder::DECK_ALBEDO * (street[c] + eo_look::bounce::GROUND_ALBEDO * up.sun[c])
        }),
        deck_sky: street.map(|v| eo_look::occluder::DECK_ALBEDO * v),
        stand_in: down.map(|v| 0.6 * v),
    };
    (day, reference)
}

/// The sky and the open ground under a round deck whose rim stands `rim_deg`
/// over the horizon, from a point `height` times as far above the ground as
/// below the deck. Returns the sky's share on an up-facing surface and on a
/// wall (ambient.wgsl's `a0 + ay` and `a0`), and the open ground's share on
/// that wall: the bands under the rim and beyond its foot.
fn under_deck(rim_deg: f64, height: f64) -> (f64, f64, f64) {
    let band = |a: f64| (a + a.sin() * a.cos()) / std::f64::consts::PI;
    let rim = rim_deg.to_radians();
    let foot = (height * rim.tan()).atan();
    (rim.sin().powi(2), band(rim), band(foot))
}

#[test]
fn sky_transport_assembles_and_preserves_legacy_paths() {
    validate(&module(2, FURNACE));
    validate(&module(0, PLANE));
    validate(&module(2, UNDERSIDE));
    for (sky_transport, enclosed_light, light_balance) in [
        (false, false, false),
        (true, false, false),
        (true, true, true),
    ] {
        let features = ShaderFeatures {
            sky_transport,
            enclosed_light,
            light_balance,
            interior_volumes: enclosed_light,
            occluder_light: true,
            ..ShaderFeatures::ALL
        };
        with_shader_features(features, || {
            for src in [
                city_shader_source(),
                city_shader_source_class(CITY_STREET),
                city_shader_source_class(CITY_LANDMARK),
                city_shader_source_far(),
                city_shader_source_blend(),
                props_city_base_source(),
                crate::props::prop_draw_source(),
            ] {
                assert_eq!(src.contains("fn amb_day_environment("), sky_transport);
                // (look_light.wgsl) as a nested `select` the mask stops Apple's compiler on the
                // far layer: `sky_transport_gpu_far_module_builds` below, on a device
                assert!(!src.contains("amb_day_mask = select("), "the probes' mask is a select again");
                validate(&src);
            }
        });
    }
}

#[test]
fn sky_transport_assembles_in_the_agents_shaders() {
    use crate::ambient::ShaderLevels;
    let play = ShaderFeatures {
        interior_volumes: true,
        station: true,
        supermarket: true,
        interior_pbr: true,
        landmark_access: true,
        player_contact: true,
        car_materials: true,
        car_reflections: true,
        car_lamps: true,
        car_finish: true,
        car_signals: true,
        structures: true,
        tunnels: true,
        cinematic: true,
        aaa_buildings: AAA_ALL,
        ..ShaderFeatures::ALL
    };
    for base in [ShaderFeatures::ALL, play] {
        let features = ShaderFeatures {
            sky_transport: true,
            ..base
        };
        // agents.rs `agents_city_source_for` builds the city part without the rooms' features.
        let rooms_out = ShaderFeatures {
            station: false,
            supermarket: false,
            interior_pbr: false,
            ..features
        };
        with_shader_features(features, || {
            let city = |ambient: ShaderLevels, shadows: ShadowLevels| {
                with_shader_features(rooms_out, || {
                    city_shader_source_variant_probes(ambient, shadows, false)
                })
            };
            // The agents read the levels with the occluder light looked up first.
            let full = city(ShaderLevels::Full, ShadowLevels::Full)
                .replacen("const AMB_OL_STREET: bool = true;", "const AMB_OL_STREET: bool = false;", 1)
                .replacen("const AMB_OL_PRE: bool = false;", "const AMB_OL_PRE: bool = true;", 1);
            // Under the play look's compiler guard they read the plane alone.
            let plane = city(ShaderLevels::Plane, ShadowLevels::Near)
                .replacen("const LK_SHADOW_SOFT: bool = true;", "const LK_SHADOW_SOFT: bool = false;", 1)
                .replacen("const SF_OCCLUDER_LIGHT: bool = true;", "const SF_OCCLUDER_LIGHT: bool = false;", 1)
                .replacen("const GL_ENCLOSURE: bool = true;", "const GL_ENCLOSURE: bool = false;", 1)
                .replacen("const GL_ENCLOSURE_EYE: bool = false;", "const GL_ENCLOSURE_EYE: bool = true;", 1);
            assert!(plane.contains("const SF_OCCLUDER_LIGHT: bool = false;"));
            for city in [full, plane] {
                let src = agents_source(&city);
                // The module holds the people's foot sample, where the daylight's ground is replaced.
                assert!(src.contains("amb_day_return(ground, n, trans, reflected)"));
                validate(&src);
            }
        });
    }
}

#[test]
fn sky_transport_matches_daylight_ground_and_preserves_garage() {
    let day = eo_look::phys::Daylight::new(eo_look::sun::sun_direction(13.).dir(), 1., 1.);
    let grade = [0.83, 0.9, 0.97];
    let parts = ground_daylight(&day, grade);
    let mut u = <LookUniform as bytemuck::Zeroable>::zeroed();
    u.lx[17][3] = 0.75;
    u.sh[3][3] = 1.25;
    write_ground_daylight(&mut u, parts);
    assert_eq!((u.lx[17][3], u.sh[3][3]), (0.75, 1.25));
    let ground = day.face_split([1., 0., 0.]).ground;
    let sun = [u.sh[7][3], u.sh[8][3], u.lx[23][3]];
    for i in 0..3 {
        assert_eq!(u.sh[i + 4][3], parts[0][i]);
        assert!(sun[i] > 0. && sun[i] < parts[0][i]);
        // Midpoint SH quadrature of a Lambertian hemisphere is approximate.
        assert!((0.5 * f64::from(parts[0][i]) - grade[i] * ground[i]).abs() < 0.003);
    }
}

#[test]
fn sky_transport_reference_matches_the_hand_integrated_plane_wall() {
    let (day, env) = grey();
    // Open: the whole environment. Under the lid: .0117 from the deck, .36 of sky,
    // .01 of ground kept and .0058 returned (the street's sun and the open share's
    // sky over .05 of open ground, .0138, less the SH's sun kept, .008). Between
    // walls, no lid: the default, .24 from the stand-in and .6 of the environment.
    // A cloud takes the street's .012 of sun from the lid's.
    let expected = [1., 0.3875, 0.84, 0.3755];
    for ((a0, ay, cloud), want) in PLANE_SAMPLES.into_iter().zip(expected) {
        let (face, lid) = plane_face(env, a0, ay);
        for value in day.plane(face, lid, cloud) {
            assert!(
                (value - want).abs() < 1e-12,
                "visibility ({a0}, {ay}) cloud {cloud}: {value} expected {want}"
            );
        }
    }
}

#[test]
fn sky_transport_counts_the_daylight_once_on_every_class() {
    let (day, reference) = clear_day();
    let sum = |a: [f64; 3], b: [f64; 3]| [0, 1, 2].map(|c| a[c] + b[c]);
    let near = |got: [f64; 3], want: [f64; 3], what: &str| {
        for c in 0..3 {
            // The SH's ground on a tilted face is a quadrature of the Lambertian hemisphere.
            assert!(
                (got[c] - want[c]).abs() < 0.01 * want[c] + 0.004,
                "{what}: {got:?} expected {want:?}"
            );
        }
    };
    let same = |plane: [f64; 3], wall: [f64; 3], what: &str| {
        for c in 0..3 {
            assert!(
                (plane[c] - wall[c]).abs() < 1e-12,
                "{what}: plane {plane:?} wall {wall:?}"
            );
        }
    };
    // The street's sunlit ground in place of the daylight's own over `share` of open ground.
    let street = |share: f64| [0, 1, 2].map(|c| share * (reference.street_sun[c] - reference.solar[c]));
    // Open sky over open ground, on two walls, a tilted roof and an overhang.
    for n in [[1., 0., 0.], [0., 0., -1.], [0., 0.8, 0.6], [0.6, -0.8, 0.]] {
        let split = day.face_split(n);
        let t = 0.5 * n[1] + 0.5;
        let face = Face {
            env: sum(split.sky, split.ground),
            t,
            vs: t,
            vg: 1.,
        };
        // The daylight's own sky and its sky-lit ground and the street in the sun, once, with
        // the stand-in out of play.
        let wall = reference.light(face, [0.; 3], 1. - t, 1.);
        near(wall, sum(sum(split.sky, split.ground), street(1. - t)), "open wall");
        // The Plane path keeps the default outside a lid, which in the open is the daylight's
        // own sum: no street is measured there.
        same(reference.plane(face, 0., 1.), reference.default_light(face), "open plane");
        near(wall, sum(reference.plane(face, 0., 1.), street(1. - t)), "open plane");
        // A foot sample that measures the open sunlit ground replaces the street counted here.
        near(reference.ground_light(face, 1. - t, 1.), sum(split.ground, street(1. - t)), "the ground a foot sample replaces");
    }
    // An open soffit takes the ground alone, the street's in the sun.
    let below = day.face_split([0., -1., 0.]);
    let soffit = Face {
        env: sum(below.sky, below.ground),
        t: 0.,
        vs: 0.,
        vg: 1.,
    };
    near(reference.light(soffit, [0.; 3], 1., 1.), sum(below.ground, street(1.)), "open soffit");
    same(reference.plane(soffit, 0., 1.), reference.default_light(soffit), "open soffit");
    near(reference.light(soffit, [0.; 3], 1., 1.), sum(reference.plane(soffit, 0., 1.), street(1.)), "open soffit");

    // One wall, with the sky or the street hidden in turn.
    let split = day.face_split([1., 0., 0.]);
    let up = day.face_split([0., 1., 0.]);
    let face = |vs: f64, vg: f64| Face {
        env: sum(split.sky, split.ground),
        t: 0.5,
        vs,
        vg,
    };
    near(reference.light(face(0.5, 0.), [0.; 3], 0., 1.), split.sky, "street covered");
    near(reference.light(face(0., 1.), [0.; 3], 0.5, 1.), sum(split.ground, street(0.5)), "sky hidden");
    assert_eq!(reference.light(face(0., 0.), [0.; 3], 0., 1.), [0.; 3], "sealed");
    // In a cloud's shadow the open street returns the sky's light alone.
    let shaded = [0, 1, 2].map(|c| split.sky[c] + split.ground[c] * up.sky[c] / (up.sun[c] + up.sky[c]));
    near(reference.light(face(0.5, 1.), [0.; 3], 0.5, 0.), shaded, "cloud shadow");
    // Outside a lid the Plane path keeps the default, which no cloud's shadow reaches
    // (no ground is measured there); under a lid it is the Full path's.
    same(reference.plane(face(0.5, 1.), 0., 0.), reference.default_light(face(0.5, 1.)), "plane, cloud shadow");
    same(reference.plane(face(0.5, 1.), 1., 0.), reference.light(face(0.5, 1.), reference.soffit(1.), 0.5, 0.), "lid, cloud shadow");
}

#[test]
fn sky_transport_plane_follows_the_wall_under_a_deck() {
    let (day, reference) = clear_day();
    let split = day.face_split([1., 0., 0.]);
    let env = [0, 1, 2].map(|c| split.sky[c] + split.ground[c]);
    // A receiver 1 m and 1.5 m up under a 6 m deck, from deep under it toward its edge,
    // with the luminance error the plane may show against the level's own ground share.
    for (rim, bound) in [(10., 0.25), (20., 0.12), (30., 0.2)] {
        for height in [0.2, 1. / 3.] {
            let (up, side, ground) = under_deck(rim, height);
            let lid = eo_look::occluder::lid_share(side, up);
            assert_eq!(lid, 1., "a rim at {rim} degrees is a lid");
            let face = Face {
                env,
                t: 0.5,
                vs: side,
                vg: up,
            };
            let soffit = reference.soffit(up);
            let plane = reference.plane(face, lid, 1.);
            // The sky, the ground under the street's sky and the deck's underside are one
            // model: where the level reads the share the plane assumes, the classes agree.
            let assumed = reference.light(face, soffit, 0.5 * up, 1.);
            // The shadow of a cloud takes the sun of that share.
            let shaded = reference.plane(face, lid, 0.);
            for c in 0..3 {
                assert!((plane[c] - assumed[c]).abs() < 1e-12, "{plane:?} {assumed:?}");
                assert!((plane[c] - shaded[c] - 0.5 * up * reference.street_sun[c]).abs() < 1e-12);
            }
            // The level's own measure of the open ground beyond the deck's edge: the plane
            // holds none, so its error is the whole difference.
            let wall = reference.light(face, soffit, ground, 1.);
            let error = luminance(plane) / luminance(wall) - 1.;
            eprintln!("sky transport deck rim {rim} height {height:.2}: plane over wall {error:+.3}");
            assert!(error.abs() < bound, "rim {rim} height {height}: {error}");
        }
    }
}

#[test]
fn sky_transport_plane_keeps_the_default_ground_outside_a_lid() {
    let (day, reference) = clear_day();
    // Streets from narrow to wide: walls close the sky's sides and leave its top, so no lid.
    for (a0, ay) in [(0.1, 0.3), (0.15, 0.4), (0.3, 0.5)] {
        let up: f64 = a0 + ay;
        assert_eq!(eo_look::occluder::lid_share(a0, up), 0., "({a0}, {ay}) is no lid");
        // A leaf's underside, a twig facing down and out, a trunk, a leaf facing up and out.
        for n in [[0., -1., 0.], [0.6, -0.8, 0.], [1., 0., 0.], [0.6, 0.8, 0.]] {
            let split = day.face_split(n);
            let t: f64 = 0.5 * n[1] + 0.5;
            // ambient.wgsl `amb_vis` on the plane's visibility, within the open sky's share.
            let vs = (a0 + ay * n[1]).clamp(0., 1.).min(t);
            let face = Face {
                env: [0, 1, 2].map(|c| split.sky[c] + split.ground[c]),
                t,
                vs,
                vg: up,
            };
            let on = reference.plane(face, 0., 1.);
            // The wall's reading of the same visibility, which the plane took in build b38:
            // the sky by its visible share and the ground at the plane's own sky facing up,
            // the sun returned at the daylight's own albedo as it was then.
            let b38 = Day { street_sun: reference.solar, ..reference };
            let wall = b38.light(face, reference.stand_in, (1. - t) * up, 1.);
            // The default: the stand-in, and the environment less the hidden sky's share of it.
            let off = [0, 1, 2].map(|c| reference.stand_in[c] * (t - vs) + face.env[c] * (1. - t + vs));
            for c in 0..3 {
                // No measure says a tree's ground is darker: no change from the default.
                assert_eq!(on[c], off[c], "({a0}, {ay}) {n:?}: {on:?} the default {off:?}");
                // Over b38's reading by `(1 - t) ((env - ground) (1 - vs / t) + (1 - up)
                // (ground - up K))`, K the sky-lit ground: the ground the street's sky hid
                // outweighs the first term, negative only on a face whose sky is dimmer
                // than the ground, at every street here.
                assert!(on[c] > wall[c], "({a0}, {ay}) {n:?}: {on:?} under b38's {wall:?}");
            }
            eprintln!(
                "sky transport plane ({a0}, {ay}) n {n:?}: over the default {:+.3}, over the wall's reading {:+.3}",
                luminance(on) / luminance(off) - 1.,
                luminance(on) / luminance(wall) - 1.
            );
        }
    }
}

#[test]
fn sky_transport_underside_keeps_the_lobe_under_the_streets_sky() {
    let (day, reference) = clear_day();
    let below = day.face_split([0., -1., 0.]);
    let sky_lit = [0, 1, 2].map(|c| (reference.ground[c] - reference.solar[c]).max(0.));
    // A wall's share is the levels' own; a face tilted down takes the street's sky by -n.y.
    assert_eq!(Day::return_share(0.1, 0., 0.5), 0.1);
    assert_eq!(Day::return_share(0.1, 0.4, 0.5), 0.1);
    assert_eq!(Day::return_share(0.1, -0.8, 0.5), 0.4);
    for vg in [0.25, 0.5, 0.75] {
        let face = Face {
            env: [0, 1, 2].map(|c| below.sky[c] + below.ground[c]),
            t: 0.,
            vs: 0.,
            vg,
        };
        // The levels read none of the open ground, half the street's sky, all of it, and more.
        for measured in [0., 0.5 * vg, vg, 1.] {
            let share = Day::return_share(measured, -1., vg);
            assert_eq!(share, measured.max(vg));
            let light = reference.light(face, [0.; 3], share, 1.);
            for c in 0..3 {
                // The sky-lit ground under the street's sky, and the street's sun and the
                // whole sky over the share returned.
                let want = sky_lit[c] * vg + share * (reference.street_sun[c] + sky_lit[c] * (1. - vg));
                assert!(
                    (light[c] - want).abs() < 0.01 * want + 0.004,
                    "street sky {vg} share {measured}: {light:?} expected {want}"
                );
                // Never under the lobe the default keeps there: what leaves is its second sun.
                assert!(
                    light[c] > 0.985 * reference.ground[c] * vg - 0.004,
                    "street sky {vg} share {measured}: {light:?}"
                );
            }
        }
    }
}

#[test]
fn sky_transport_gpu_visibility_and_probe_coverage() {
    let Some(rows) = crate::metal_energy_tests::read_grid(module(2, FURNACE), 12, 3) else {
        return;
    };
    // Hand-integrated references, including the old combined visibility as control.
    let off = [0.5, 1., 1.5, 1., 1., 0.5, 0., 0., 0., 1., 1., 1.];
    let on = [0.1, 0.8, 1.5, 1., 0.92, 0.9, 0., 0.1, 0.02, 0.96, 0.92, 1.];
    for (index, row) in rows.iter().enumerate() {
        let i = index % 12;
        let weight = (index / 12) as f32 * 0.5;
        let expected = off[i] + weight * (on[i] - off[i]);
        for value in &row[..3] {
            assert!(
                (value - expected).abs() < 2e-6,
                "sample {i} at {weight}: {row:?} expected {expected}"
            );
        }
    }
    eprintln!(
        "sky transport linear wall probes {:?} {:?} {:?}",
        rows[24], rows[25], rows[26]
    );
}

#[test]
#[ignore = "GPU readback: holds the shader's Plane path to the CPU reference above"]
fn sky_transport_gpu_plane_matches_the_reference_and_the_wall() {
    let Some(rows) = crate::metal_energy_tests::read_grid(module(0, PLANE), 4, 2) else {
        return;
    };
    let (day, env) = grey();
    // Without the daylight the stand-in and the rig's whole environment stay.
    let legacy = [1., 0.88, 0.84, 0.88];
    for (i, (a0, ay, cloud)) in PLANE_SAMPLES.into_iter().enumerate() {
        let (face, lid) = plane_face(env, a0, ay);
        let want = day.plane(face, lid, cloud)[0] as f32;
        // The wall's level reads the street's sky as its open share: the plane's own light
        // in the open and under the lid, and between walls under the default the plane keeps.
        let wall = day.light(face, day.plane_occluder(face.vg, lid), 0.5 * face.vg, cloud)[0] as f32;
        assert_eq!(wall < want - 0.05, i == 2, "sample {i}: wall {wall} plane {want}");
        let (off, on) = (rows[i], rows[4 + i]);
        for c in 0..3 {
            assert!(
                (off[c] - legacy[i]).abs() < 5e-6,
                "sample {i} without daylight: {off:?}"
            );
            assert!(
                (on[c] - want).abs() < 5e-6,
                "sample {i} plane: {on:?} expected {want}"
            );
            assert!(
                (on[4 + c] - wall).abs() < 5e-6,
                "sample {i} wall: {on:?} expected {wall}"
            );
        }
    }
}

#[test]
fn sky_transport_gpu_underside_keeps_the_lobe() {
    let (day, _) = grey();
    // Hand-integrated: the sky-lit ground under half the sky (.02 and .01), the street's sun
    // and the open share's whole sky (.26) over the share returned. The underside's is never
    // under the street's sky (.5), so it holds .15 where the levels read less; the wall's is theirs.
    let hand = [[0.15, 0.15, 0.15, 0.215, 0.28], [0.01, 0.0425, 0.075, 0.1075, 0.14]];
    let faces = [(-1., [0.2; 3]), (0., [1.; 3])];
    let mut reference = [[0.; 5]; 2];
    for (view, (n_y, env)) in faces.into_iter().enumerate() {
        let t = 0.5 * n_y + 0.5;
        let face = Face {
            env,
            t,
            vs: 0.,
            vg: 0.5,
        };
        for step in 0..5 {
            let measured = 0.25 * step as f64 * (1. - t);
            let share = Day::return_share(measured, n_y, 0.5);
            assert_eq!(share > measured, n_y < 0. && step < 2, "view {view} step {step}");
            let light = day.light(face, [0.; 3], share, 1.)[0];
            assert!(
                (light - hand[view][step]).abs() < 1e-12,
                "view {view} step {step}: {light} expected {}",
                hand[view][step]
            );
            // Never under the lobe the default keeps under the street's sky (.2 x .5 on the underside).
            assert!(n_y == 0. || light >= 0.1);
            reference[view][step] = light as f32;
        }
    }
    let Some(rows) = crate::metal_energy_tests::read_grid(module(2, UNDERSIDE), UNDERSIDE_STEPS, 2) else {
        return;
    };
    for (index, row) in rows.iter().enumerate() {
        let want = reference[index / 5][index % 5];
        for value in &row[..3] {
            assert!(
                (value - want).abs() < 2e-6,
                "view {} step {}: {row:?} expected {want}",
                index / 5,
                index % 5
            );
        }
    }
}

/// The play look's shader features as build b37's day captures ran them (their
/// sidecars' `switches`), without the daylight separation.
fn play_features() -> ShaderFeatures {
    let lighting = LightingOptions {
        cascade_blend: true,
        far_shadows: 1,
        ambient_volume: 1,
        light_shadows: 1,
        headlight_shadows: 2,
        lit_fog: 1,
        smooth_time: true,
        ground_bounce: true,
        rt_reflect: true,
        ..LightingOptions::OFF
    };
    ShaderFeatures {
        lx_bits: lighting.mask(),
        rt_reflect: true,
        blender_camera: false,
        player_contact: false,
        probe_sky: false,
        camera_bits: 7679 & (crate::cine_post::CAM_BITS_ALL | crate::cine_post::CAM_BIT_SHADE_EXPOSURE),
        facade_patina: true,
        window_depth: true,
        street_pbr: true,
        street: STREET_WEAR | STREET_GLARE | STREET_AGGREGATE | PLAZA_SETTS | WALK_RELIEF | MATTE_WHEEL_PATHS | AGED_AGGREGATE | ROAD_WEAR | PAVEMENT_AGE,
        car_finish: true,
        nature: NATURE_ALL,
        aaa_buildings: 959 & AAA_ALL,
        supermarket: true,
        park_aaa: true,
        uv0_maps: true,
        rt_refine: true,
        unified_reflect: true,
        window_sunlight: true,
        glass_rt: true,
        hybrid_rooms: true,
        taa_polish: true,
        taau: true,
        rcas: true,
        auto_exposure_v2: true,
        dof: true,
        motion_blur: true,
        bloom_karis: true,
        station: true,
        escalators: true,
        cinematic_shaders: true,
        night_light: true,
        window_glass: true,
        interior_volumes: true,
        far_haze: true,
        far_filter: true,
        lake_gusts: false,
        photo_tonemap: true,
        station_patina: true,
        ..ShaderFeatures::ALL
    }
}

/// A device, or a line saying that the test did not run.
fn gpu(what: &str) -> Option<crate::GpuContext> {
    let options = crate::GpuOptions::default();
    match crate::GpuContext::new(crate::GpuContext::create_instance(&options), None, options) {
        Ok(ctx) => Some(ctx),
        Err(e) => {
            eprintln!("SKIP {what}: needs a GPU and found none ({e})");
            None
        }
    }
}

/// The far layer's draw module as hlod.rs `HlodGpu::new` assembles it.
fn far_module(features: ShaderFeatures) -> String {
    with_shader_features(features, || {
        format!(
            "{}\n{}{}",
            city_shader_source_far(),
            crate::hlod::far_constants_wgsl(&crate::hlod::HlodOptions::default()),
            crate::hlod::draw_wgsl()
        )
    })
}

/// Builds the far layer's draw pipeline from `src` with hlod.rs's vertex, depth
/// and colour states and the layout the module implies. Returns the device's
/// error and the seconds the build took.
fn build_far(device: &wgpu::Device, src: &str) -> (Option<String>, f64) {
    let internal = device.push_error_scope(wgpu::ErrorFilter::Internal);
    let validation = device.push_error_scope(wgpu::ErrorFilter::Validation);
    let start = std::time::Instant::now();
    let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("hlod_draw.wgsl"),
        source: wgpu::ShaderSource::Wgsl(src.into()),
    });
    let attributes = [
        wgpu::VertexAttribute { format: wgpu::VertexFormat::Float32x3, offset: 0, shader_location: 0 },
        wgpu::VertexAttribute { format: wgpu::VertexFormat::Uint32, offset: 12, shader_location: 1 },
        wgpu::VertexAttribute { format: wgpu::VertexFormat::Uint32, offset: 16, shader_location: 2 },
        wgpu::VertexAttribute { format: wgpu::VertexFormat::Uint32, offset: 20, shader_location: 3 },
        wgpu::VertexAttribute { format: wgpu::VertexFormat::Uint32, offset: 24, shader_location: 4 },
    ];
    let _pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some("hlod-draw"),
        layout: None,
        vertex: wgpu::VertexState {
            module: &module,
            entry_point: Some("hlod_vs"),
            compilation_options: Default::default(),
            buffers: &[Some(wgpu::VertexBufferLayout {
                array_stride: std::mem::size_of::<crate::hlod_bake::HlodVertex>() as u64,
                step_mode: wgpu::VertexStepMode::Vertex,
                attributes: &attributes,
            })],
        },
        primitive: wgpu::PrimitiveState {
            topology: wgpu::PrimitiveTopology::TriangleList,
            cull_mode: None,
            ..Default::default()
        },
        depth_stencil: Some(wgpu::DepthStencilState {
            format: crate::DEPTH_FORMAT,
            depth_write_enabled: Some(true),
            depth_compare: Some(wgpu::CompareFunction::Greater),
            stencil: Default::default(),
            bias: Default::default(),
        }),
        multisample: wgpu::MultisampleState::default(),
        fragment: Some(wgpu::FragmentState {
            module: &module,
            entry_point: Some("hlod_fs"),
            compilation_options: Default::default(),
            targets: &[Some(wgpu::ColorTargetState {
                format: HDR_FORMAT,
                blend: None,
                write_mask: wgpu::ColorWrites::ALL,
            })],
        }),
        multiview_mask: None,
        cache: None,
    });
    device.poll(wgpu::PollType::wait_indefinitely()).ok();
    let errors = [pollster::block_on(validation.pop()), pollster::block_on(internal.pop())];
    let error = errors.into_iter().flatten().next().map(|e| e.to_string());
    (error, start.elapsed().as_secs_f64())
}

/// (`--sky-transport`) The far layer's draw module compiles on the device with
/// the daylight separation, in the play look's features and in `ALL`: the
/// pipeline alone (hlod.rs's states, the layout the module implies), in seconds
/// where the renderer's own start takes most of a minute.
#[test]
#[ignore = "GPU: compiles the far layer's draw module"]
fn sky_transport_gpu_far_module_builds() {
    let Some(ctx) = gpu("sky transport far module") else {
        return;
    };
    let mut failed = vec![];
    for (name, base) in [("play look", play_features()), ("every feature", ShaderFeatures::ALL)] {
        let (error, seconds) = build_far(&ctx.device, &far_module(ShaderFeatures { sky_transport: true, ..base }));
        let verdict = error.as_deref().map_or("built".to_string(), |e| format!("FAILED: {}", e.replace('\n', " ")));
        eprintln!("sky transport far module, {name}: {seconds:.1} s: {verdict}");
        if error.is_some() {
            failed.push(name);
        }
    }
    assert!(failed.is_empty(), "the far layer's draw module does not compile with the daylight separation: {failed:?}");
}

/// (`--sky-transport`) A renderer and its far layer build every pipeline with
/// the daylight separation compiled in, as the app builds them: the renderer's
/// own on the worker threads (a failure there panics with Metal's message),
/// then `attach_hlod` (`hlod-draw`, the plane-only module at the limit of
/// Apple's shader compiler) and the far trees one at a time.
#[test]
#[ignore = "GPU: builds a renderer's pipelines and the far layer's"]
fn sky_transport_gpu_far_pipeline_builds() {
    use crate::scene::{GpuObject, ObjectKind, Vertex};
    let Some(ctx) = gpu("sky transport far pipeline") else {
        return;
    };
    let features = ShaderFeatures { sky_transport: true, ..play_features() };
    let (mut vertices, mut indices) = (vec![], vec![]);
    for k in 0..8 {
        let pos = [if k & 1 != 0 { 20.0 } else { -20.0 }, if k & 2 != 0 { 0.0 } else { -1.0 }, if k & 4 != 0 { 20.0 } else { -20.0 }];
        vertices.push(Vertex { pos, normal: 0, color: 0xff80_8080 });
    }
    for f in [[0, 1, 3, 2], [4, 6, 7, 5], [0, 4, 5, 1], [2, 3, 7, 6], [0, 2, 6, 4], [1, 5, 7, 3]] {
        indices.extend_from_slice(&[f[0], f[1], f[2], f[0], f[2], f[3]]);
    }
    let objects = [GpuObject::new(ObjectKind::Terrain, [-20.0, -1.0, -20.0], [20.0, 0.0, 20.0], 0, 36, 0)];
    let start = std::time::Instant::now();
    let renderer = with_shader_features(features, || {
        crate::pipeline_threads::defer(|| crate::Renderer::from_parts(&ctx, &vertices, &indices, &objects, wgpu::TextureFormat::Rgba8UnormSrgb, 1))
    })
    .unwrap();
    eprintln!("sky transport far pipeline: renderer: {:.1} s: built", start.elapsed().as_secs_f64());
    let options = crate::hlod::HlodOptions { pages: 1, vertices: 1 << 10, indices: 1 << 10, ..Default::default() };
    let layer: &dyn Fn() = &|| drop(renderer.attach_hlod(&ctx, &options));
    let trees: &dyn Fn() = &|| drop(renderer.attach_far_trees(&ctx));
    let mut failed = vec![];
    for (name, attach) in [("far layer", layer), ("far trees", trees)] {
        let internal = ctx.device.push_error_scope(wgpu::ErrorFilter::Internal);
        let validation = ctx.device.push_error_scope(wgpu::ErrorFilter::Validation);
        let start = std::time::Instant::now();
        with_shader_features(features, attach);
        ctx.device.poll(wgpu::PollType::wait_indefinitely()).ok();
        let errors = [pollster::block_on(validation.pop()), pollster::block_on(internal.pop())];
        let error = errors.into_iter().flatten().next().map(|e| e.to_string().replace('\n', " "));
        let verdict = error.as_deref().map_or("built".to_string(), |e| format!("FAILED: {e}"));
        eprintln!("sky transport far pipeline: {name}: {:.1} s: {verdict}", start.elapsed().as_secs_f64());
        if error.is_some() {
            failed.push(name);
        }
    }
    assert!(renderer.hlod.get().is_some() && renderer.hlod_trees.get().is_some(), "the far layer does not attach on this device");
    assert!(failed.is_empty(), "pipelines that do not build with the daylight separation: {failed:?}");
}
