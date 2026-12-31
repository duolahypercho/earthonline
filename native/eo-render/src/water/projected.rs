//! Instrument the existing 1x sea replay only. Keep the mask in A.
//! RGB stores exact integers: 1024 + route bits, then first projected
//! source XY + 1. The facet source supplies range only.
use anyhow::{Result, ensure};
use serde_json::{Value, json};

pub(super) struct Pipeline {
    pub pipe: wgpu::RenderPipeline,
    pub hashes: [String; 3],
}

pub(super) fn requested() -> bool {
    super::receiver_mask::requested()
        && std::env::var_os("EO_LAB_WATER_PPR_HITS").as_deref() == Some(std::ffi::OsStr::new("1"))
}

// No new binding. Per-fragment state is ORed only for samples admitted
// to a positive-weight mix. A later override remains separately visible.
const STATE: &str = r#"
var<private> wp_route: u32;
var<private> wp_uv: vec2i;
var<private> wp_colour: u32;
var<private> wp_direct: u32;
var<private> wp_direct_uv: vec2i;
var<private> wp_anchor: vec2i;
var<private> wp_anchor_flags: u32;
var<private> wp_facet: u32;
var<private> wp_sample: vec2i;

// Recheck the current opaque depth at the projected source and the
// facet depth-test texel. Exclude sky and the separate far-depth form
// using the criterion from pp_world. Colour can still come from valid history.
fn wp_close(q: vec2i) -> bool {
    let dims = w_active_dims();
    if (any(q < vec2i(0)) || any(q >= dims)) { return false; }
    let d = textureLoad(w_depth, q, 0);
    if (!(d > 0. && d <= 1.)) { return false; }
    let uv = (vec2f(q) + .5) / vec2f(dims);
    let h = wu.inv_view_proj * vec4f(uv.x*2.-1., 1.-uv.y*2., d, 1.);
    if (!(h.w > 0.)) { return false; }
    let p = h.xyz / h.w;
    let vd = dot(p - wu.cam.xyz, wu.fwd.xyz);
    return vd > 0. && 1e-9/d <= vd*1.001 && p.y > wu.grid.z;
}

fn wp_projected(q: vec2i, source: vec2i) -> u32 {
    // A lookup filled from an adjacent scanline is legitimate coverage,
    // but not a direct projected texel at the requested location.
    return select(16u, 0u, wp_close(source)) | select(0u, 512u, w_ppr_src(q).x < 0);
}
"#;

// Work on a copy of the same fully specialized source supplied to the
// production module. Unknown overlays or missing hooks cannot be certified.
pub(super) fn source(base: &str) -> Option<String> {
    let mut src = base.to_owned();
    let mut insert = |anchor: &str, code: &str| -> Option<()> {
        let (i, _) = src.match_indices(anchor).next()?;
        if src[i + anchor.len()..].contains(anchor) { return None; }
        src.insert_str(i, &format!("{code}\n"));
        Some(())
    };
    insert("fn w_ppr_colour(", STATE)?;
    insert("return w_mirror_history(pu);", "wp_colour = 8u;")?;
    insert("return textureSampleLevel(w_scene, w_clamp, w_scene_uv(uv), 0.0).rgb;", "wp_colour = 4u;")?;
    // Four-tap projection. Every admitted kernel weight is positive.
    insert("let t0 = length(w_px_world(s0) - world);", "wp_direct |= wp_projected(vec2i(frag), s0);")?;
    insert("col = col + tap * W_PPR_SMEAR_WEIGHTS[k];", r#"
            if ((wp_direct & 12u) == 0u) { wp_direct_uv = sk; }
            wp_direct |= wp_colour | wp_projected(vec2i(floor(uk * dims)), sk);"#)?;
    insert("refl = mix(s.sky, scene, pr.w);", r#"
            wp_route |= 2u | wp_direct;
            wp_uv = wp_direct_uv;"#)?;
    // Facet route. The flat projection supplies distance. Test the same
    // depth texel as w_scene_depth only after the facet passes its gate.
    insert("let s0 = w_ppr_src3(vec2<i32>(frag.xy));", "wp_anchor = vec2i(-1);")?;
    insert("                t0 = length(w_px_world(s0) - world);", r#"
                wp_anchor = s0;
                wp_anchor_flags = wp_projected(vec2i(frag.xy), s0);"#)?;
    insert("let tap = w_ppr_colour(uvq);", r#"
    wp_sample = vec2i(clamp(uvq,vec2f(0.),vec2f(.99999)) * vec2f(w_active_dims()));"#)?;
    insert("acc_ppr_w = acc_ppr_w + tap.w * ppr_fade * wk * fk;", r#"
                    if (tap.w * ppr_fade * wk * fk > 0.) {
                        wp_facet |= wp_anchor_flags | wp_colour | select(16u, 0u, wp_close(wp_sample));
                    }"#)?;
    insert("sky0 = acc / acc_f;", r#"
            if (wp_facet != 0u) {
                wp_route |= 1u | wp_facet;
                wp_uv = wp_anchor;
            }"#)?;
    insert("sky = mix(sky, min(hcol, sky * 2.0), hid);", "if (hid > 0.) { wp_route |= 64u; }")?;
    insert("if (night_floor_on) {", "if (night_floor_on) { wp_route |= 64u; }")?;
    insert("refl = mix(s.sky, scene, w);", "wp_route |= 128u;")?;
    insert("refl = mix(refl, base + max(refl - base,", "wp_route |= 64u;")?;
    // This pair of branches exists only in the liquid specialization.
    let far = ["refl = mix(refl, fscene, far.z * (1.0 - pr.w));","refl = mix(refl, fscene, far.z);"];
    if base.contains("if (pr.w < 0.2") || base.contains(far[0]) || base.contains(far[1]) {
        for anchor in far { insert(anchor, "wp_route |= 32u;")?; }
    }
    let output = "return vec4<f32>(out, 1.0);";
    if src.matches(output).count() != 1 { return None; }
    Some(src.replacen(output, r#"
    if (!(s.refl_k > 0.)) { wp_route |= 256u; }
    let src_px = select(vec2i(0), wp_uv + vec2i(1), (wp_route & 3u) != 0u);
    return vec4f(f32(1024u + wp_route), vec2f(src_px), 1.);"#, 1))
}

// Rgba16Float exactly represents every integer used here (0..=2047).
fn number(lane: &[u8]) -> Result<u32> {
    let bits = u16::from_le_bytes([lane[0], lane[1]]);
    if bits == 0 { return Ok(0); }
    let exp = bits >> 10;
    ensure!((15..=25).contains(&exp), "water witness lane outside integer range");
    let scale = 1u32 << (25 - exp);
    let significand = 1024 + u32::from(bits & 1023);
    ensure!(significand % scale == 0, "fractional water witness lane");
    Ok(significand / scale)
}

pub(super) fn describe(bytes: &[u8], size: [u32; 2], count: usize, active: bool) -> Result<Value> {
    let [w, h] = size;
    ensure!(w > 0 && h > 0 && w <= 1920 && h <= 1080 && bytes.len() == (w*h*8) as usize,
            "invalid water witness extent");
    let mut histogram = [0usize; 1024];
    // 4 x 3 screen regions, three colour-source classes and two routes.
    let mut examples = [None; 72];
    let mut accepted = 0;
    let mut classes = [0usize; 3];
    let mut total = 0;
    for (index, p) in bytes.chunks_exact(8).enumerate() {
        let alpha = u16::from_le_bytes([p[6], p[7]]);
        if alpha == 0xbc00 {
            ensure!(p[..6]==[0;6], "invalid water witness clear");
            continue;
        }
        ensure!(alpha == 0x3c00, "invalid water witness receiver");
        let code = number(p)?;
        ensure!(code >= 1024, "missing water witness marker");
        let bits = code - 1024;
        histogram[bits as usize] += 1;
        total += 1;
        let (u,v) = (number(&p[2..])?, number(&p[4..])?);
        if bits & 3 == 0 {
            ensure!(u == 0 && v == 0 && bits & (12|16|512) == 0, "stale projected source");
            continue;
        }
        ensure!(active && bits & 12 != 0 && (1..=w).contains(&u) && (1..=h).contains(&v),
            "water witness source absent, invalid or PPR disabled");
        accepted += 1;
        // Conservative subset, exclude fill, uncertain depth, any far/hidden
        // mix, mirror replacement, disabled reflection and stacked routes.
        if bits & !15 != 0 || bits & 3 == 3 { continue; }
        let class = ((bits >> 2) - 1) as usize;
        classes[class] += 1;
        let (x,y) = (index as u32 % w, index as u32 / w);
        let bin = (y*3/h*4 + x*4/w) as usize + 12*(class + 3*((bits & 3) as usize - 1));
        examples[bin].get_or_insert([x,y,u-1,v-1,bits]);
    }
    ensure!(total == count, "water witness and receiver mask disagree");
    let routes: Vec<_> = histogram.iter().enumerate().filter(|(_,n)| **n != 0)
        .map(|(bits,n)| [bits,*n]).collect();
    Ok(json!({
        "scope":"One depth-tested sea replay. Positive weighted PPR branch. Strict samples have current near depth. No final visibility, owner ID, unfiltered colour or radiometric delta claim.",
        "active":active,"receivers":count,"accepted_pixels":accepted,
        "strict_current_colour":classes[0],"strict_history_colour":classes[1],"strict_mixed_colour":classes[2],
        "strict_filter":"One route, positive reflection multiplier, valid near opaque projection, no vertical hole fill, far mix, hidden-surface mix, night floor, glare remap or mirror override.",
        "route_bits":{"facet":1,"four_tap":2,"current":4,"history":8,"depth_unconfirmed":16,"far_mix":32,
                      "competing_shading":64,"mirror_override":128,"no_reflection":256,"fill":512},
        "route_bits_and_pixels":routes,
        "sample_columns":["x","y","projected_source_x","projected_source_y","route_bits"],
        "coordinate_scope":"Top-left integer pixels. First weighted four-tap source or facet range anchor. History uses the reprojected UV. Facet colour has a separate depth-test UV.",
        "strict_samples":examples.iter().flatten().collect::<Vec<_>>(),
        "replay_rgba16_sha256":eo_data::tables::sha256_hex(bytes)
    }))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn water_ppr_mask_projected_sources_separate_history_from_fallback() -> Result<()> {
        let pixel = |bits: u16| [0x6400 + bits, 0x3c00, 0x3c00, 0x3c00];
        let values = [
            [0,0,0,0xbc00], [0x6400,0,0,0x3c00], pixel(6), pixel(9), pixel(13),
            pixel(7), pixel(6|16), pixel(9|32), pixel(9|64), pixel(6|128), pixel(6|256), pixel(9|512),
        ];
        let data: Vec<_> = values.into_iter().flatten().flat_map(u16::to_le_bytes).collect();
        let v = describe(&data,[12,1],11,true)?;
        assert_eq!(v["accepted_pixels"],10);
        assert_eq!(v["strict_current_colour"],1);
        assert_eq!(v["strict_history_colour"],1);
        assert_eq!(v["strict_mixed_colour"],1);
        assert_eq!(v["strict_samples"].as_array().unwrap().len(),3);
        assert!(describe(&data,[12,1],11,false).is_err());
        assert!(describe(&data,[12,1],10,true).is_err());
        assert!(describe(&data[8..16],[1,1],1,false).is_ok());
        for (lane,value) in [(0,0x3c00u16),(1,0x4000),(2,0x3e00),(2,0x7e00),(3,0)] {
            let mut bad = data[16..24].to_vec();
            bad[lane*2..lane*2+2].copy_from_slice(&value.to_le_bytes());
            assert!(describe(&bad,[1,1],1,true).is_err());
        }
        assert_eq!(number(&0x67ffu16.to_le_bytes())?,2047);
        Ok(())
    }
}
