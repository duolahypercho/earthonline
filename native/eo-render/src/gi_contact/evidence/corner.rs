//! Optional contact observations live after the entire card pool.
//! Capture, visibility, radiosity and all 160 original counters stay put.
use super::{WORDS, counts, normal};
use anyhow::{Result, ensure};
use glam::Vec3;
use serde_json::{Value, json};

pub(crate) const BYTES: u64 = 12 * 4;

pub(super) fn instrument(source: &mut String) {
    use crate::rt_waves::swap;
    if !source.contains("// lc:records") {
        return;
    }
    // Include the existing fixed texel region in non-radiosity gathers.
    // The variable tail begins after it or after the radiosity arrays.
    if source.contains("texels: array<LcTexel>,") {
        swap(
            source,
            "texels: array<LcTexel>,",
            "texels: array<LcTexel,76800>,",
        );
    }
    swap(source, "// lc:records", "corner_tail: array<atomic<u32>>,");
    swap(
        source,
        "if (other.w <= 0. || textureLoad(rt_gb_n, p, 0).a < .25) { return vec4f(0.); }",
        "if (other.w <= 0.) { return vec4f(0.); }
    let surface_normal = textureLoad(rt_gb_n, p, 0);
    if (surface_normal.a < .25) { return vec4f(0.); }",
    );
    swap(
        source,
        "    return vec4f(tangent * inverseSqrt(max(dot(tangent,tangent),1e-8)), gc_height(delta,n));",
        "    let height = gc_height(delta,n);
    gc_corner_tap(delta, n, height, surface_normal);
    return vec4f(tangent * inverseSqrt(max(dot(tangent,tangent),1e-8)), height);",
    );
    swap(
        source,
        "    var samples: array<vec4f,8>;",
        "    gc_corner_begin();
    var samples: array<vec4f,8>;",
    );
    swap(
        source,
        "    let refine = smoothstep(0., .0625, coarse - covered);",
        "    gc_corner_collect = false;
    let refine = smoothstep(0., .0625, coarse - covered);",
    );
    swap(
        source,
        "lc_observe(select(119u, 120u, local.w > 0.));",
        "lc_observe(select(119u, 120u, local.w > 0.)); if (local.w > 0.) { gc_corner_covered(); }",
    );
    swap(
        source,
        "    gc_sum(126u, residual);",
        "    gc_corner_result(pixel, n, bent, residual, a, b, loss, tilt);
    gc_sum(126u, residual);",
    );
    source.push_str(crate::wgsl!("corner.wgsl"));
}

pub(crate) fn validate(contact: &[u8], data: &[u8]) -> Result<()> {
    ensure!(
        data.len() == BYTES as usize && contact.len() == WORDS * 4,
        "Incomplete GI corner evidence"
    );
    let totals = counts(contact);
    let w: [u32; 12] = bytemuck::pod_read_unaligned(data);
    ensure!(
        w[0] <= totals[5]
            && w[1] <= totals[6]
            && w[2] <= totals[4]
            && w[3] <= totals[7]
            && w[3] <= w[1]
            && w[1] <= w[0],
        "Corner corrections exceed contact decisions"
    );
    if w[3] == 0 {
        ensure!(w[4..].iter().all(|&x| x == 0), "Stale GI corner sample");
        return Ok(());
    }
    let [n, bent, a, b] = [5, 6, 7, 8].map(|i| Vec3::from_array(normal(w[i])));
    let before = f32::from_bits(w[10]);
    let after = f32::from_bits(w[11]);
    let loss = (w[9] >> 16) as f32 / 65535.;
    ensure!(
        [n, bent, a, b]
            .iter()
            .all(|v| (v.length() - 1.).abs() <= 0.01)
            && w[5] != w[6]
            && n.dot(bent) >= -0.02
            && n.dot(a).abs() <= 0.52
            && n.dot(b).abs() <= 0.52
            && a.dot(b).abs() <= 0.52
            && n.dot(a.cross(b)).abs() >= 0.47,
        "Invalid corner geometry or bent normal"
    );
    ensure!(
        before.is_finite()
            && before > after
            && after >= 0.
            && w[9] & 65535 != 0
            && loss > 0.
            && ((before - after) / before.max(1e-8) - loss).abs() < 2. / 65535.,
        "Invalid GI corner irradiance pair"
    );
    Ok(())
}

pub(crate) fn report(data: &[u8]) -> Value {
    let w: [u32; 12] = bytemuck::pod_read_unaligned(data);
    json!({
        "schema":"eo-gi-contact-corners/1",
        "corrected":w[0],"bent":w[1],"already_covered":w[2],"bent_and_darkened":w[3],
        "sample":(w[3] > 0).then(||json!({
            "pixel":[w[4] & 65535, w[4] >> 16],
            "normal":normal(w[5]),"bent_normal":normal(w[6]),
            "blocker_normals":[normal(w[7]),normal(w[8])],
            "residual":f64::from(w[9] & 65535) / 65535.,
            "relative_luma_loss":f64::from(w[9] >> 16) / 65535.,
            "before_luma":f32::from_bits(w[10]),"after_luma":f32::from_bits(w[11])
        })),
        "scope":"Two nearby opaque horizon faces within 30 degrees of perpendicular to the receiver and each other. One bent, darker correction resolved by the packed sample. Irradiance before and after the same correction, before temporal filtering."
    })
}
