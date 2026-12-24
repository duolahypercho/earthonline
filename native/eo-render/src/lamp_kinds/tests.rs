use super::*;
use crate::city_bins::signature::{self, Known};
use crate::city_bins::traced_near::tests::{list_source, play};
use crate::look::{self, ShaderFeatures, with_shader_features};
use crate::shop_lights::{GpuShopLight, INTERIOR_SHADOW_FLAG, INTERIOR_TUBE_Y_KIND};

#[test]
fn lamp_kinds_follow_the_last_switch() {
    assert!(!requested(["eo-app"].into_iter()));
    assert!(requested(["--no-lamp-kinds", "--lamp-kinds"].into_iter()));
    assert!(!requested(["--lamp-kinds", "--no-lamp-kinds"].into_iter()));
}

fn tube(pos: [f32; 3], kind: u32) -> GpuShopLight {
    GpuShopLight { pos, range: 8.0, colour: [1.0; 3], candela: 100.0, dir: [0.0, -1.0, 0.0], area: 0.6, open: 0.0, span: 24.0, security: 1.0, kind }
}

/// A noon in the market: no lamp lit, the tunnels' pool on, tubes about.
fn noon() -> Sources {
    Sources {
        lamps: (38_000, 0.0),
        agents: (true, 1300, 0.0),
        props: (0.0, 0.03),
        tunnel_lamps: false,
        shops: (103_000, 0.0),
        eye: [0.0, 2.0, 0.0],
        interior_reach: 160.0,
    }
}

#[test]
fn the_tube_loop_is_taken_only_while_nothing_else_can_be_listed() {
    let mut records = Records::default();
    assert!(!records.replace(&[tube([3.0, 4.0, 0.0], INTERIOR_TUBE_Y_KIND)], true));
    assert!(tubes_only(&noon(), &records));
    // a tube written over (a flicker) leaves the count of such frames, another kind ends it
    assert!(!records.write(0, &[tube([3.0, 4.0, 0.0], INTERIOR_TUBE_Y_KIND)], true));
    assert!(records.write(1, &[tube([900.0, 4.0, 0.0], INTERIOR_TUBE_Y_KIND | INTERIOR_SHADOW_FLAG)], true));
    assert!(tubes_only(&noon(), &records), "it is out of reach");
    // each other source of the list alone takes it away
    let others: [(&str, fn(&mut Sources)); 8] = [
        ("street lamps lit", |s| s.lamps.1 = 1.0),
        ("cars' lamps on", |s| s.agents.2 = 1.0),
        ("props lamps lit", |s| s.props.0 = 1.0),
        ("a bore's lamp resident", |s| s.tunnel_lamps = true),
        ("windows and signs lit", |s| s.shops.1 = 1.0),
        ("no shop records", |s| s.shops.0 = 0),
        ("the tube out of reach", |s| s.eye = [500.0, 2.0, 0.0]),
        ("the eye far above", |s| s.eye = [0.0, 400.0, 0.0]),
    ];
    for (name, change) in others {
        let mut s = noon();
        change(&mut s);
        assert!(!tubes_only(&s, &records), "{name}");
    }
    // sources that cannot list anything do not count
    let mut s = noon();
    (s.lamps, s.agents, s.tunnel_lamps) = ((0, 1.0), (false, 1300, 1.0), false);
    assert!(tubes_only(&s, &records));
    // a garage luminaire in reach, a tube with a shadow map in reach: not tubes alone
    for (name, other) in [
        ("garage", tube([10.0, 40.0, 0.0], crate::garage_lights::ENTRY_KIND)),
        ("shadowed", tube([10.0, 4.0, 0.0], INTERIOR_TUBE_Y_KIND | INTERIOR_SHADOW_FLAG)),
    ] {
        records.write(1, &[other], true);
        assert!(!tubes_only(&noon(), &records), "{name}");
        records.write(1, &[tube([900.0, 4.0, 0.0], other.kind)], true);
        assert!(tubes_only(&noon(), &records), "{name}, far");
    }
    // a deck piece is no lamp of the loop's; a window is out while windows are unlit
    records.write(1, &[tube([1.0, 3.0, 0.0], crate::garage_lights::DECK_ENTRY_KIND), tube([1.0, 3.0, 0.0], 2)], true);
    assert!(tubes_only(&noon(), &records));
    // the only tube written over: nothing to take the loop for
    records.write(0, &[tube([3.0, 4.0, 0.0], 2)], true);
    assert!(!tubes_only(&noon(), &records));
}

/// What the edit of a shader must hold, and that naga takes it.
fn check(name: &str, src: &str) {
    let has_loop = src.contains("\nfn sky_local_lights_ao(");
    let out = source(src);
    assert_eq!(out.is_some(), has_loop, "{name}: the loop's anchors");
    let Some(out) = out else { return };
    let body = |s: &str| {
        let head = s.find("\nfn sky_local_lights_ao(").unwrap();
        s[head..head + s[head..].find("\n}\n").unwrap()].to_string()
    };
    let (was, is) = (body(src), body(&out));
    let reads = |s: &str, what: &str| s.matches(what).count();
    // the deck's test alone still reads a kind, and no cone's sign or tile is read
    assert_eq!(reads(&is, "li.kind"), reads(&is, "li.kind == GL_DECK_KIND"), "{name}: {is}");
    for gone in ["li.cos_outer >= 0.0", "li.cos_outer < 0.0", "li.pad >= 1.0"] {
        assert_eq!(reads(&is, gone), 0, "{name}: {gone}");
    }
    assert!(reads(&was, "li.kind") > 3, "{name}");
    // nothing outside the loop's function moved
    assert_eq!(src.replacen(&was, "", 1), out.replacen(&is, "", 1), "{name}");
    crate::cache_visibility_test::validate(&out);
}

/// The feature sets whose text the loop's reads differ between.
fn sets() -> [(&'static str, ShaderFeatures); 5] {
    [
        ("play", play()),
        ("without source lighting", ShaderFeatures { source_lighting: false, ..play() }),
        ("without garage lights", ShaderFeatures { garage_lights: false, ..play() }),
        ("without interiors", ShaderFeatures { supermarket: false, interior_volumes: false, interior_pbr: false, ..play() }),
        ("plain traced", ShaderFeatures { rt_gi: true, rt_reflect: true, ..ShaderFeatures::NONE }),
    ]
}

#[test]
fn the_tube_loop_edits_every_shader_that_can_take_it() {
    for (name, features) in sets() {
        with_shader_features(features, || {
            let materials = [crate::GpuMaterial::vertex_colour()];
            for (list, class, free) in [("general", look::CITY_GENERAL, false), ("general-free", look::CITY_GENERAL, true), ("landmark", look::CITY_LANDMARK, false)] {
                let whole = list_source(class, free);
                check(&format!("{name}, {list}"), &signature::source(&whole, Known { kind: 4, record: 0, folds: 0 }, &materials));
            }
        });
        let glass = crate::live_game::CityRecipe::blend_rt_source(ShaderFeatures { glass_rt: true, ..features }, false);
        check(&format!("{name}, plain glass"), &crate::glass_runs::source(&glass));
    }
}
