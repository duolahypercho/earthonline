use super::*;

#[test]
fn gi_contact_evidence_rejects_duplicate_receivers_and_stale_normals() {
    let mut w = [0u32; WORDS];
    let valid = |w: &[u32]| validate(bytemuck::cast_slice(w), [2, 1]).is_ok();
    assert!(report(bytemuck::cast_slice(&w)).is_null());
    w[..6].copy_from_slice(&[3, 1, 0, 1, 0, 1]);
    assert!(valid(&w));
    assert!(validate(bytemuck::cast_slice(&w), [1, 2]).is_err());
    w[5] += 1;
    assert!(!valid(&w));
    w[5] -= 1;
    w[17] = 1;
    assert!(!valid(&w));
    w[17] = 0;
    w[11] = 1;
    assert!(!valid(&w));
    // A 1080p receiver count exceeds a single 16.16 word at full coverage.
    w[0] = 100_002;
    w[5] = 100_000;
    w[10] = 100_000u32 << 16;
    let bytes = bytemuck::cast_slice(&w);
    validate(bytes, [100_001, 1]).unwrap();
    assert_eq!(report(bytes)["mean_residual"], 1.0);
}

// Run the real receiver correction with controlled samples. A flat receiver,
// a covered one and one rejected by the donor stencil must never be shaded.
#[test]
fn gi_contact_evidence_measures_one_bend_and_preserves_the_shaded_pixel_gpu() {
    let body = crate::wgsl!("../../gi_contact.wgsl");
    let mut source = super::super::math();
    source.push_str(&body[..body.find("fn gc_tap(").unwrap()]);
    source.push_str(
        r#"
struct Recorded {
    counts: array<atomic<u32>,136>,
    settings: vec4u,
    brightness: vec4f,
};
@group(0) @binding(0) var<storage,read_write> lc: Recorded;
fn lc_observe(i:u32) {
    if (lc.settings.y != 0u) { atomicAdd(&lc.counts[i], 1u); }
}
fn lk_luma(v:vec3f)->f32 { return dot(v,vec3f(.2126,.7152,.0722)); }
fn gc_tap(p:vec2i, c:vec3f, n:vec3f)->vec4f {
    // A half-height horizon on the positive X side of the last two receivers.
    return select(vec4f(0.), vec4f(1.,0.,0.,.5), c.x >= 3. && p.x > 10);
}
"#,
    );
    source.push_str(&body[body.find("fn gc_contact(").unwrap()..]);
    source.push_str(
        r#"
struct Inputs { reason:u32, jitter:vec2f };
struct Integral { irradiance:vec3f, open:f32, angular:vec2f };
fn receiver(route:u32)->f32 {
    let pixel = vec2i(10,12);
    let c = vec3f(f32(route), 0., 0.);
    let n = vec3f(0., 1., 0.);
    let rt = Inputs(0u,vec2f(1.));
    let stencil = Inputs(select(0u, 3u, route==0u),vec2f(0.));
    if (stencil.reason > 2u) { return -1.; }
"#,
    );
    source.push_str(&super::super::correction(
        "gc_weight = select(1.,0.,route==1u);
         gc_bins.w = select(0.,1.,route==3u);
         var result = Integral(vec3f(1.),1.,vec2f(1.));",
        "",
        true,
    ));
    source.push_str(
        r#"
    return result.irradiance.r;
}
@compute @workgroup_size(1)
fn furnace(@builtin(global_invocation_id) id:vec3u) {
    if (id.x != 0u) { return; }
    let quiet = receiver(4u);
    lc.settings.y = 1u;
    let rejected = receiver(0u);
    let missing = receiver(1u);
    let clear = receiver(2u);
    let covered = receiver(3u);
    let corner = receiver(4u);
    lc.brightness = vec4f(quiet, corner, covered, clear);
}
"#,
    );
    instrument(&mut source);
    let Some(rows) = crate::metal_energy_tests::read_grid(source, 18, 1) else {
        return;
    };
    let data = &bytemuck::cast_slice::<_, u8>(&rows)[464..544];
    validate(data, [4, 1]).unwrap();
    let sample = report(data);
    for field in [
        "stencil_fallback",
        "ineligible",
        "clear",
        "already_covered",
        "corrected",
        "bent",
        "darkened",
        "bounce_fallback",
    ] {
        assert_eq!(sample[field], 1, "{field}: {sample}");
    }
    assert_eq!(sample["receivers"], 5);
    let pair = &sample["bent_sample"];
    assert_eq!(pair["pixel"], json!([10, 12]));
    assert_eq!(pair["normal"][1], 1.);
    assert!(pair["bent_normal"][0].as_f64().unwrap() < -0.1);
    assert!(sample["mean_bend_deg"].as_f64().unwrap() > 8.);
    let loss = (3. / 8.) * 0.5 * (1. - crate::room_contact_shade::BOUNCE);
    assert!((sample["mean_relative_luma_loss"].as_f64().unwrap() - f64::from(loss)).abs() < 1e-4);
    assert_eq!(&rows[17][4..], &[1. - loss, 1. - loss, 1., 1.]);
}

// Use the real four-axis sampler and receiver with a tiny synthetic G-buffer.
// X and Z each have one opaque, facing wall in the final route. In the
// controls one wall is transparent, reversed or below the contact horizon.
#[test]
fn gi_contact_corner_tracks_two_horizons_and_preserves_covered_light_gpu() {
    let mut source = super::super::math();
    source.push_str(crate::wgsl!("../../gi_contact.wgsl"));
    source.push_str(
        r#"
struct Recorded {
    counts: array<atomic<u32>,160>,
    settings: vec4u,
    brightness: vec4f,
    guard: vec4u,
    // lc:records
};
@group(0) @binding(0) var<storage,read_write> lc: Recorded;
fn lc_observe(i:u32) {
    if (lc.settings.y != 0u) { atomicAdd(&lc.counts[i], 1u); }
}
fn lk_luma(v:vec3f)->f32 { return dot(v,vec3f(.2126,.7152,.0722)); }
struct Inputs { size:vec4u, jitter:vec2f, reason:u32 };
var<private> rt: Inputs;
var<private> route: u32;
fn rt_pos(p: vec2i) -> vec4f {
    if (p.x > 10 && p.y == 12) { return vec4f(.04,.04,0.,1.); }
    if (p.y > 12 && p.x == 10) { return vec4f(0.,select(.04,0.,route==4u),.04,1.); }
    return vec4f(0.);
}
fn fixture_normal(p: vec2i) -> vec4f {
    if (p.x > 10) { return vec4f(0.,.5,.5,1.); }
    return vec4f(.5,.5,select(0.,1.,route==2u),select(1.,.375,route==3u));
}
fn receiver(which:u32)->f32 {
    route = which;
    let pixel = vec2i(10,12);
    let c = vec3f(0.);
    let n = vec3f(0., 1., 0.);
    let stencil = rt;
    if (stencil.reason > 2u) { return -1.; }
"#,
    );
    source.push_str(&super::super::correction(
        "gc_weight = 1.;
         gc_bins.w = select(0.,1.,route==1u);
         var result = Integral(vec3f(2.),1.,vec2f(1.));",
        "",
        true,
    ));
    source.push_str(
        r#"
    return result.irradiance.r;
}
struct Integral { irradiance:vec3f, open:f32, angular:vec2f };
@compute @workgroup_size(1)
fn furnace(@builtin(global_invocation_id) id:vec3u) {
    if (id.x != 0u) { return; }
    rt = Inputs(vec4u(32u),vec2f(1.),0u);
    let quiet = receiver(0u);
    lc.settings.y = 1u;
    let covered = receiver(1u);
    let reversed = receiver(2u);
    let transparent = receiver(3u);
    let flat = receiver(4u);
    let corner = receiver(5u);
    lc.brightness = vec4f(quiet, covered, flat, corner);
}
"#,
    );
    instrument(&mut source);
    crate::rt_waves::swap(
        &mut source,
        "textureLoad(rt_gb_n, p, 0)",
        "fixture_normal(p)",
    );

    // No visibility bank, one whole bank of dummy records, and a truncated
    // tail. An absent observation must never write into the retained hits.
    for rows in [23, 39, 38] {
        let Some(read) = crate::metal_energy_tests::read_grid(source.clone(), rows, 1) else {
            return;
        };
        let bytes = bytemuck::cast_slice::<_, u8>(&read);
        let totals = &bytes[464..544];
        validate(totals, [5, 0]).unwrap();
        assert_eq!(report(totals)["corrected"], 4);
        let [quiet, covered, flat, corner]: [f32; 4] = read[20][4..].try_into().unwrap();
        assert_eq!(quiet, corner);
        assert_eq!(covered, 2.);
        assert!(corner < flat && flat < covered);
        if rows == 38 {
            assert!(bytes[672..].iter().all(|&x| x == 0));
            continue;
        }
        let (prefix, extra) = bytes.split_at(bytes.len() - corner::BYTES as usize);
        assert!(prefix[672..].iter().all(|&x| x == 0));
        corner::validate(totals, extra).unwrap();
        let data = corner::report(extra);
        for key in ["corrected", "bent", "already_covered", "bent_and_darkened"] {
            assert_eq!(data[key], 1, "{data}");
        }
        let sample = &data["sample"];
        assert_eq!(sample["pixel"], json!([10, 12]));
        assert_eq!(
            sample["blocker_normals"],
            json!([[-1., 0., 0.], [0., 0., -1.]])
        );
        assert!(sample["bent_normal"][0].as_f64().unwrap() < 0.);
        assert!(sample["bent_normal"][2].as_f64().unwrap() < 0.);
        assert!((sample["before_luma"].as_f64().unwrap() - 2.).abs() < 1e-5);
        assert!((sample["after_luma"].as_f64().unwrap() - f64::from(corner)).abs() < 1e-5);
    }
}

#[test]
fn gi_contact_corner_rejects_stale_and_mismatched_geometry() {
    let mut parent = [0u32; WORDS];
    parent[4..8].fill(1);
    let valid = |w: &[u32]| {
        corner::validate(bytemuck::cast_slice(&parent), bytemuck::cast_slice(w)).is_ok()
    };
    assert!(valid(&[0; 12]));
    let sample = [
        1,
        1,
        1,
        1,
        12 << 16 | 8,
        0x7f00,
        0x7d16,
        0x81,
        0x810000,
        0x40004000,
        2f32.to_bits(),
        1.5f32.to_bits(),
    ];
    assert!(valid(&sample));
    assert!(!valid(&sample[..11]));
    for (slot, word) in [
        (0, 2),
        (1, 0),
        (2, 2),
        (3, 0),
        (6, sample[5]),
        (7, sample[8]),
        (8, sample[5]),
        (9, 0x80004000),
        (10, f32::NAN.to_bits()),
        (11, 2f32.to_bits()),
    ] {
        let mut invalid = sample;
        invalid[slot] = word;
        assert!(!valid(&invalid), "invalid word {slot}");
    }
}
