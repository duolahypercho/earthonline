use super::*;
use crate::city_bins::traced_near::tests::play;
use crate::interior_volumes::{IV_MICRO_AO, IV_PARALLAX_PROBE};
use crate::look::{InteriorEnclosure, ShaderFeatures, with_shader_features};

const BOTH: u32 = IV_SEAL_SUN | IV_SEAL_SKY;

#[test]
fn sealed_rooms_follow_the_last_switch() {
    assert!(!requested(["eo-app"].into_iter()));
    assert!(requested(["--no-sealed-rooms", "--sealed-rooms"].into_iter()));
    assert!(!requested(["--sealed-rooms", "--no-sealed-rooms"].into_iter()));
}

fn room(origin: [f64; 2], turn: f64, size: [f64; 2], y: [f64; 2], flags: u32) -> InteriorVolume {
    let (sin, cos) = turn.sin_cos();
    InteriorVolume::from_basis(origin, [cos, sin], [-sin, cos], size, y[0], y[1], flags).unwrap()
}

/// The CPU's mirror of `iv_eval`: the (sun, sky) seal at `p`.
fn seals(volumes: &[InteriorVolume], enclosed: bool, p: [f32; 3]) -> (f32, f32) {
    let (mut best, mut out) = (0.0, (0.0, 0.0));
    for v in volumes {
        let w = v.weight_for(p, enclosed);
        if w > best {
            best = w;
            let (sun, sky) = shares(v);
            out = (w * sun, w * sky);
            if w >= 0.999 {
                break;
            }
        }
    }
    out
}

/// A market with a door and a glass side, a station's three boxes, an open shop front, a sealed
/// room under a street well's glass canopy, and turned rooms.
fn scenes() -> Vec<(&'static str, Vec<InteriorVolume>)> {
    let market = InteriorVolume::from_enclosure(InteriorEnclosure::from_basis([0.0; 2], [1.0, 0.0], [0.0, 1.0], 0.0, 4.5).unwrap());
    let station = [[-3.4, 1.5], [-9.8, -4.0], [-15.2, -9.3]]
        .map(|y| room([0.0, 0.0], 0.0, [24.0, 60.0], y, BOTH | IV_MICRO_AO | IV_PARALLAX_PROBE).with_portal_fade(2.4));
    let shop = room([0.0, 0.0], 0.0, [8.0, 10.0], [0.0, 3.5], BOTH).with_portal(0.0, 0.0, IV_PORTAL_FRONT, 6.0).with_portal_fade(0.6);
    let canopy = room([4.0, -2.0], 0.0, [8.0, 8.0], [-1.0, 4.0], BOTH).with_translucent_roof(0.7, 0.8);
    let hall = room([0.0, 0.0], 0.0, [20.0, 20.0], [-3.0, 3.0], BOTH);
    let turned = room([3.0, -2.0], 0.7, [12.0, 9.0], [1.0, 4.0], BOTH);
    let garage = room([-20.0, 5.0], -1.1, [30.0, 18.0], [-3.0, 0.0], BOTH).with_roof_sides(1.0, 1.0, IV_PORTAL_LEFT);
    vec![
        ("market", vec![market.for_lighting(true)]),
        ("station", station.to_vec()),
        ("shop front", vec![shop]),
        ("canopy over a hall", vec![canopy, hall]),
        ("turned", vec![turned]),
        ("garage", vec![garage.for_lighting(true)]),
    ]
}

#[test]
fn a_box_proven_sealed_is_sealed_at_every_point() {
    let mut seed = 0x2545_f491_4f6c_dd1du64;
    let mut any = move || {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        (seed >> 40) as f32 / (1u32 << 24) as f32
    };
    for (name, volumes) in scenes() {
        for enclosed in [false, true] {
            // the ground the scene's volumes cover, and a few metres round it
            let (mut lo, mut hi) = ([f32::INFINITY; 3], [f32::NEG_INFINITY; 3]);
            for v in &volumes {
                for a in 0..3 {
                    lo[a] = lo[a].min(v.probe_box_min[a] - 2.0);
                    hi[a] = hi[a].max(v.probe_box_max[a] + 2.0);
                }
            }
            let (mut proven, mut tried) = (0, 0);
            while tried < 3000 {
                tried += 1;
                let size = [any() * any() * 4.0, any() * any() * 3.0, any() * any() * 4.0];
                let min: [f32; 3] = std::array::from_fn(|a| lo[a] + any() * (hi[a] - lo[a]));
                let max: [f32; 3] = std::array::from_fn(|a| min[a] + size[a]);
                if !sealed(&volumes, enclosed, min, max) {
                    continue;
                }
                proven += 1;
                for k in 0..2000u32 {
                    // the corners, then points at random
                    let p: [f32; 3] = std::array::from_fn(|a| {
                        if k < 8 { [min[a], max[a]][(k >> a & 1) as usize] } else { min[a] + any() * size[a] }
                    });
                    let (sun, sky) = seals(&volumes, enclosed, p);
                    assert!(sun >= 0.999 && sky >= 0.999, "{name}, enclosed {enclosed}: {p:?} in {min:?}..{max:?} has {sun} {sky}");
                }
            }
            println!("{name}, enclosed {enclosed}: {proven} of {tried} boxes proven");
            assert!(proven > 20 || (name == "shop front" && !enclosed), "{name}: the proof takes nearly nothing ({proven})");
        }
    }
}

#[test]
fn doors_fronts_wells_and_a_changed_volume_end_the_seal() {
    let scenes = scenes();
    let get = |name: &str| &scenes.iter().find(|(n, _)| *n == name).unwrap().1[..];
    let cube = |x: f32, y: f32, z: f32| ([x - 0.25, y - 0.25, z - 0.25], [x + 0.25, y + 0.25, z + 0.25]);
    let is = |volumes: &[InteriorVolume], (min, max): ([f32; 3], [f32; 3])| sealed(volumes, true, min, max);
    let market = get("market");
    assert!(is(market, cube(12.0, 2.0, 12.0)), "deep inside");
    assert!(!is(market, cube(12.0, 2.0, 0.3)), "in the door");
    assert!(!is(market, cube(0.3, 2.0, 12.0)), "at the glass side");
    assert!(!is(market, cube(12.0, 2.0, -1.0)), "outside");
    assert!(!is(market, ([12.0, 2.0, 1.0], [13.0, 3.0, 12.0])), "from the door inward");
    assert!(!is(market, ([23.0, 2.0, 12.0], [25.0, 3.0, 13.0])), "through a wall");
    assert!(is(get("station"), cube(12.0, -7.0, 30.0)), "on a platform");
    assert!(!is(get("station"), ([12.0, -5.0, 30.0], [13.0, -1.0, 31.0])), "from one level into the slab");
    assert!(!is(get("station"), cube(12.0, 1.8, 30.0)), "over the roof");
    assert!(is(get("shop front"), cube(4.0, 1.5, 9.0)), "at the back of the shop");
    assert!(!is(get("shop front"), cube(4.0, 1.5, 1.0)), "at its open front");
    // the stairs to the street: the canopy's volume comes first and lets light in
    assert!(!is(get("canopy over a hall"), cube(8.0, 0.0, 2.0)), "under the canopy");
    assert!(is(get("canopy over a hall"), cube(16.0, 0.0, 16.0)), "away from it");
    // taken away, moved, or no longer sealing
    let at = cube(12.0, -7.0, 30.0);
    let mut station = get("station").to_vec();
    station.remove(1);
    assert!(!is(&station, at), "its level removed");
    let mut station = get("station").to_vec();
    station[1].origin_extent[0] += 100.0;
    assert!(!is(&station, at), "its level moved");
    let mut station = get("station").to_vec();
    station[1].y_bounds_flags[2] = IV_SEAL_SKY as f32;
    assert!(!is(&station, at), "the sun let in");
    assert!(!is(&[], at), "no volumes");
    assert!(!is(get("station"), cube(f32::NAN, -7.0, 30.0)), "no box");
}

fn check(name: &str, src: &str) {
    let out = source(src).unwrap_or_else(|| panic!("{name}: the anchors"));
    assert_ne!(src, out);
    crate::cache_visibility_test::validate(&out);
    if let Some(both) = crate::lamp_kinds::source(&out) {
        crate::cache_visibility_test::validate(&both);
    }
}

#[test]
fn the_sealed_glass_shader_is_valid() {
    for (name, features) in [
        ("play", play()),
        ("without interior paint", ShaderFeatures { interior_pbr: false, ..play() }),
        ("plain traced", ShaderFeatures { rt_gi: true, rt_reflect: true, interior_volumes: true, ..ShaderFeatures::NONE }),
    ] {
        let features = ShaderFeatures { glass_rt: true, interior_volumes: true, ..features };
        with_shader_features(features, || {
            let glass = crate::live_game::CityRecipe::blend_rt_source(features, false);
            check(name, &crate::glass_runs::source(&glass));
        });
    }
    // `--one-brdf` writes the key's test into the text, and the rewrite takes it too
    let features = ShaderFeatures { glass_rt: true, interior_volumes: true, ..play() };
    crate::pbr_pipeline::with_mask(crate::pbr_pipeline::mask() | crate::pbr_pipeline::BIT_ONE_BRDF, || {
        with_shader_features(features, || {
            let glass = crate::glass_runs::source(&crate::live_game::CityRecipe::blend_rt_source(features, false));
            assert!(glass.contains("if (any(key > vec3<f32>(0.0))) {"), "no key test in the text");
            assert!(source(&glass).is_some_and(|s| s.contains("if (iv_sun_open && any(key > vec3<f32>(0.0))) {")));
            check("one brdf", &glass);
        });
    });
    // without interior volumes there is nothing to seal, and no second shader
    let features = ShaderFeatures { glass_rt: true, interior_volumes: false, supermarket: false, ..play() };
    with_shader_features(features, || assert!(source(&crate::live_game::CityRecipe::blend_rt_source(features, false)).is_none()));
}
