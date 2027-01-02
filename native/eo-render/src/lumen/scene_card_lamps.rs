//! Record the native card writer's selected visibility rays at the same
//! orthographic tap as radiosity. No extra light traversal or shadow query.
use crate::rt_dynamic_lights::RtDynamicLightsExtractor;
use crate::rt_waves::swap;
use anyhow::{Result, ensure};
use serde_json::{Value, json};

const ROW: usize = 13 * 16;

pub(super) fn bytes() -> u64 {
    if crate::rt_scene::lumen_evidence::enabled() {
        super::PAGES as u64 * ROW as u64
    } else {
        0
    }
}

pub(super) fn layout(source: &mut String) {
    swap(
        source,
        "sampled_probe: array<vec4u,1500>,",
        "sampled_probe: array<vec4u,1500>, lamp_taps: array<vec4u,3900>,",
    );
}

pub(super) fn instrument(source: &mut String) {
    // Only the source-lighting variant selects the three physical rays.
    if !source.contains("fn rt_offer_lamp(") {
        return;
    }
    // Carry the actual cursor decision through key, fill and residual
    // selection. Sequential fixtures do not consume a grid word.
    for (counter, route) in [(100, 1), (101, 2), (103, 2)] {
        let call = format!("lc_observe({counter}u);");
        swap(source, &call, &format!("{call} lc_lamp_route = {route}u;"));
    }
    swap(
        source,
        "struct RtLamp {",
        "struct RtLamp { lc_source: vec3u,",
    );
    swap(
        source,
        "var a = RtLamp(pos,",
        "var a = RtLamp(lc_lamp_source, pos,",
    );
    let offer = "rt_offer_lamp(&lamps, rt_lamp_head(li),";
    swap(
        source,
        offer,
        &format!(
            "lc_lamp_source = vec3u(i+1u,li.kind,select(0u,lc_lamp_route,i < frame_count && cursor.x != 0u));\n        {offer}"
        ),
    );
    swap(
        source,
        "fn rt_lamp_visible(a:",
        "fn rt_lamp_visible(lc_rank:u32, a:",
    );
    for (index, role) in ["key", "fill", "sample"].iter().enumerate() {
        swap(
            source,
            &format!("rt_lamp_visible(lamps.{role},"),
            &format!("rt_lamp_visible({index}u, lamps.{role},"),
        );
    }
    swap(
        source,
        "let rgb = a.rgb * rt_local_vis(p, dir, ray.w);",
        "let lc_vis = rt_local_vis(p, dir, ray.w);
    lc_record_lamp(lc_rank, a, ray.w, lc_vis);
    let rgb = a.rgb * lc_vis;",
    );
    swap(
        source,
        "let base = lc_lighting(h,o,d,0.);",
        "lc_lamp_begin(id, page.slot_face, h);
            let base = lc_lighting(h,o,d,0.);
            lc_lamp_start = 0u;",
    );
    source.push_str(crate::wgsl!("scene_card_lamps.wgsl"));
}

fn sample(
    page: usize,
    probe: [u32; 20],
    data: &[u8],
    emitters: &RtDynamicLightsExtractor,
) -> Result<Value> {
    let header: [u32; 4] = bytemuck::pod_read_unaligned(&data[..16]);
    if header == [0; 4] {
        // Uninstrumented source-lighting path.
        return Ok(Value::Null);
    }
    ensure!(
        header == [page as u32 + 1, probe[0], probe[1], probe[6]],
        "Card lamp ray belongs to a different receiver"
    );
    let mut rays = Vec::new();
    for (role, entry) in ["key", "fill", "residual"]
        .into_iter()
        .zip(data[16..].chunks_exact(64))
    {
        let words: [u32; 16] = bytemuck::pod_read_unaligned(entry);
        if words[0] == 0 {
            continue;
        }
        let slot = (words[0] - 1) as usize;
        let kind = words[1];
        let route = match words[2] {
            0 => "sequential",
            1 => "shared",
            2 => "point",
            _ => anyhow::bail!("Invalid card lamp word route"),
        };
        let f = words.map(f32::from_bits);
        ensure!(
            slot < 1088
                && f[3..].iter().all(|x| x.is_finite())
                && (f[3] == 0. || f[3] == 1.)
                && f[15] > 0.,
            "Invalid selected card lamp"
        );
        let lens: [f32; 3] = f[4..7].try_into().unwrap();
        // The slot only binds this draw to the exact dynamic upload. Slots
        // alone identify neither a source across frames nor a moving light.
        let vehicle = emitters.observed_vehicle(slot, kind, lens);
        rays.push(json!({
            "role":role, "kind":kind, "vehicle":vehicle, "route":route,
            "position_m":lens, "clip":&f[8..12], "end_m":f[7],
            "selected_rgb":&f[12..15], "visible":f[3] == 1.,
        }));
    }
    Ok(Value::Array(rays))
}

pub(super) fn attach(
    report: &mut Value,
    probes: &[u8],
    lamps: &[u8],
    emitters: &RtDynamicLightsExtractor,
) -> Result<()> {
    for row in report["samples"].as_array_mut().unwrap() {
        let page = row["page"].as_u64().unwrap() as usize;
        let probe = bytemuck::pod_read_unaligned(&probes[80 * page..80 * (page + 1)]);
        row["lamp_rays"] = sample(page, probe, &lamps[ROW * page..ROW * (page + 1)], emitters)?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lumen_card_lamp_capture_uses_the_observed_atlas_only() {
        use wgpu::naga;
        for enabled in [false, true] {
            let f = crate::look::ShaderFeatures {
                rt_gi: true,
                rt_refine: true,
                surface_lighting: true,
                source_lighting: enabled,
                ..crate::look::ShaderFeatures::NONE
            };
            crate::look::with_shader_features(f, || {
                super::super::with_lumen_surface_cache(true, || {
                    super::super::radiosity::with_lumen_radiosity(true, || {
                        let ordinary = super::super::capture_source();
                        assert!(!ordinary.contains("lamp_taps"));
                        crate::rt_scene::lumen_evidence::with_test_observer(|| {
                            let source = super::super::capture_source();
                            assert_eq!(source.contains("fn lc_record_lamp("), enabled);
                            for shader in [source, super::super::radiosity::source()] {
                                let m = naga::front::wgsl::parse_str(&shader)
                                    .unwrap_or_else(|e| panic!("{}", e.emit_to_string(&shader)));
                                naga::valid::Validator::new(
                                    naga::valid::ValidationFlags::all(),
                                    naga::valid::Capabilities::all(),
                                )
                                .validate(&m)
                                .unwrap_or_else(|e| panic!("{}", e.emit_to_string(&shader)));
                                let (_, atlas) = m
                                    .types
                                    .iter()
                                    .find(|(_, t)| t.name.as_deref() == Some("LcAtlas"))
                                    .unwrap();
                                let naga::TypeInner::Struct { members, .. } = &atlas.inner else {
                                    panic!()
                                };
                                let taps = members
                                    .iter()
                                    .find(|m| m.name.as_deref() == Some("lamp_taps"))
                                    .unwrap();
                                assert_eq!(
                                    u64::from(taps.offset) + bytes(),
                                    super::super::BYTES + super::super::radiosity::extra_bytes()
                                );
                            }
                        });
                    });
                });
            });
        }
    }

    #[test]
    fn lumen_card_lamp_payload_rejects_a_different_hit_and_empty_slots() {
        let ext = RtDynamicLightsExtractor::new();
        let mut probe = [0; 20];
        probe[0] = 12;
        probe[1] = 7;
        probe[6] = 53;
        let mut words = [0u32; ROW / 4];
        assert!(
            sample(2, probe, bytemuck::cast_slice(&words), &ext)
                .unwrap()
                .is_null()
        );
        words[..4].copy_from_slice(&[3, 12, 7, 53]);
        // A stale payload with cleared slot headers is unselected.
        words[19] = 10f32.to_bits();
        assert_eq!(
            sample(2, probe, bytemuck::cast_slice(&words), &ext).unwrap(),
            json!([])
        );
        words[4..8].copy_from_slice(&[13, 1, 1, 0]);
        words[8..19].fill(1f32.to_bits());
        let rays = sample(2, probe, bytemuck::cast_slice(&words), &ext).unwrap();
        assert_eq!(rays[0]["role"], "key");
        assert_eq!(rays[0]["route"], "shared");
        assert_eq!(rays[0]["visible"], false);
        assert!(rays[0]["vehicle"].is_null());
        words[6] = 3;
        assert!(sample(2, probe, bytemuck::cast_slice(&words), &ext).is_err());
        words[6] = 1;
        probe[6] += 1;
        assert!(sample(2, probe, bytemuck::cast_slice(&words), &ext).is_err());
    }
}
