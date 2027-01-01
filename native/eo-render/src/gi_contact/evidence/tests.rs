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
