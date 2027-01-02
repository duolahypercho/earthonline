//! Scoped camera proof for the existing native editor lamp series.
//! Share the light-sample map. The normal pipelines have no extra binding.
use anyhow::{Result, ensure};
use serde_json::{Value, json};
use wgpu::{Buffer, BufferUsages};

const LANES: [&str; 4] = ["fog", "people", "hero_skin", "strands"];
const WORDS: usize = 12 + 8 * LANES.len();
pub(crate) const BYTES: u64 = 4 * WORDS as u64;
pub(crate) const DRAW_BINDING: u32 = 33;
pub(crate) const FOG_BINDING: u32 = 28;

pub(crate) fn requested() -> bool {
    ["EO_EDITOR_CHECK", "EO_LAMP_SERIES"]
        .iter()
        .all(|name| std::env::var(name).as_deref() == Ok("1"))
}

fn unsupported(limits: &wgpu::Limits, fragment: bool) -> Option<&'static str> {
    if !fragment {
        return Some("no_fragment_writable_storage");
    }
    // Require the full native query profile for the combined draw groups.
    if limits.max_storage_buffers_per_shader_stage < 29
        || limits.max_buffers_and_acceleration_structures_per_shader_stage < 29
        || limits.max_bindings_per_bind_group <= DRAW_BINDING
        || u64::from(limits.max_storage_buffer_binding_size) < BYTES
        || limits.max_buffer_size < BYTES
    {
        return Some("lamp_receiver_binding_limits");
    }
    None
}

pub(crate) fn allocate(ctx: &crate::GpuContext) -> Result<Option<Buffer>, &'static str> {
    let clustered = super::clustered::requested();
    use crate::ambient::terrain_receivers as terrain;
    let terrain = terrain::requested();
    if terrain && (requested() || clustered) {
        return Err("conflicting_receiver_checks");
    }
    if !requested() && !clustered && !terrain {
        return Ok(None);
    }
    let fragment = ctx
        .adapter
        .get_downlevel_capabilities()
        .flags
        .contains(wgpu::DownlevelFlags::FRAGMENT_WRITABLE_STORAGE);
    if let Some(reason) = unsupported(&ctx.device.limits(), fragment) {
        return Err(reason);
    }
    let size = if terrain { terrain::BYTES } else if clustered { super::clustered::BYTES } else { BYTES };
    if size > ctx.device.limits().max_storage_buffer_binding_size as u64 || size > ctx.device.limits().max_buffer_size {
        return Err("lamp_receiver_buffer_limits");
    }
    terrain::BOUND.store(terrain, std::sync::atomic::Ordering::Release);
    super::clustered::BOUND.store(clustered, std::sync::atomic::Ordering::Release);
    Ok(Some(ctx.device.create_buffer(&wgpu::BufferDescriptor {
        label: Some(if terrain { "terrain receiver samples" } else { "lamp receiver samples" }),
        size,
        mapped_at_creation: false,
        usage: BufferUsages::STORAGE | BufferUsages::COPY_SRC | BufferUsages::COPY_DST,
    })))
}

fn controls(change: u64, lamp: Option<[f32; 4]>, feet: Option<[f32; 3]>) -> [u32; WORDS] {
    let mut words = [0; WORDS];
    if let Some(light) = lamp {
        words[..4].copy_from_slice(&light.map(f32::to_bits));
    }
    if let Some(p) = feet {
        words[4..7].copy_from_slice(&p.map(f32::to_bits));
        words[7] = 1f32.to_bits();
    }
    words[8] = change as u32;
    words[9] = (change >> 32) as u32;
    words
}

impl crate::look::LookGpu {
    /// Only a private editor capture can arm the stage counters. An absent
    /// lamp still records whether the staged area reached any receiver.
    pub fn stage_lamp_receivers(
        &self,
        queue: &wgpu::Queue,
        change: u64,
        lamp: Option<[f32; 4]>,
        feet: Option<[f32; 3]>,
    ) {
        if let Some(buffer) = &self.lamp_receivers {
            queue.write_buffer(
                buffer,
                0,
                bytemuck::cast_slice(&controls(change, lamp, feet)),
            );
        }
    }
}

pub(crate) fn decode(bytes: &[u8], frame: u64) -> Result<Value> {
    ensure!(
        bytes.len() == BYTES as usize,
        "incomplete lamp receiver counters"
    );
    let words: [u32; WORDS] =
        std::array::from_fn(|i| u32::from_le_bytes(bytes[4 * i..4 * i + 4].try_into().unwrap()));
    let change = u64::from(words[8]) | (u64::from(words[9]) << 32);
    let slot = words[11].checked_sub(1);
    ensure!(
        change != 0 && slot.map_or(words[10] == 0, |last| last == !words[10]),
        "missing lamp change or ambiguous source slots"
    );
    let light = words[0..4]
        .iter()
        .copied()
        .map(f32::from_bits)
        .collect::<Vec<_>>();
    let feet = words[4..7]
        .iter()
        .copied()
        .map(f32::from_bits)
        .collect::<Vec<_>>();
    let staged = words[7] == 1f32.to_bits();
    ensure!(
        light.iter().chain(&feet).all(|v| v.is_finite())
            && (staged || words[7] == 0)
            && (light[3] > 0. || words[..4] == [0; 4]),
        "invalid lamp receiver controls"
    );
    let active = light[3] > 0.;
    let mut rows = json!({});
    let mut found = false;
    for (lane, row) in LANES.iter().zip(words[12..].chunks_exact(8)) {
        let [
            visits,
            outside,
            blocked,
            shared,
            positive,
            bits,
            reverse_index,
            max_index,
        ] = *<&[u32; 8]>::try_from(row).unwrap();
        let peak = f32::from_bits(bits);
        let seen = u64::from(blocked) + u64::from(shared) + u64::from(outside);
        ensure!(
            (staged || visits == 0)
                && (active || seen == 0)
                && seen <= u64::from(visits)
                && positive <= shared
                && peak.is_finite()
                && peak >= 0.
                && (peak > 0.) == (positive > 0),
            "inconsistent {lane} lamp counters"
        );
        found |= seen > 0;
        let state = if !staged {
            "no_receiver_target"
        } else if visits == 0 {
            "no_receiver_evaluation"
        } else if !active {
            "no_staged_lamp"
        } else if seen == 0 {
            "lamp_not_evaluated"
        } else if shared == 0 && blocked == 0 {
            "no_sealed_room"
        } else if positive > 0 {
            "positive"
        } else if shared > 0 {
            "admitted_dark"
        } else {
            "blocked"
        };
        rows[*lane] = json!({"state":state, "visits":visits, "outside":outside, "blocked":blocked,
            "admitted":shared, "positive":positive, "peak_rgb":peak});
        if matches!(*lane, "hero_skin" | "strands") && visits > 0 {
            let min_index = !reverse_index;
            ensure!(
                min_index <= max_index && (min_index == max_index || visits > 1),
                "missing or inconsistent {lane} actor identities"
            );
            rows[*lane]["agent_index_min"] = min_index.into();
            rows[*lane]["agent_index_max"] = max_index.into();
        } else {
            ensure!(
                reverse_index == 0 && max_index == 0,
                "unexpected {lane} actor identities"
            );
        }
    }
    ensure!(found == slot.is_some(), "lamp slot and counters disagree");
    Ok(
        json!({"state":"recorded","frame":frame,"change":change,"source_slot":slot,
        "point_range":active.then_some(light),"feet":staged.then_some(feet),"receivers":rows,
        "scope":"Actual evaluations within 0.75 m of the staged feet, up to 2.2 m high. Peak is the largest linear channel before blending. Skin and strand ranges cover all visiting agent indices. Fog and ordinary people are spatial only. These counts do not identify winning pixels."}),
    )
}

// Specialize only the modules compiled for this proof. Each wrapper returns
// the unchanged gate decision or the existing lamp term, evaluated once.
fn add_probe(mut src: String, lane: u32) -> String {
    let (group, binding) = if lane == 0 {
        (0, FOG_BINDING)
    } else {
        (1, DRAW_BINDING)
    };
    src.push_str(&format!("\nconst LR_BASE: u32 = {}u;\n@group({group}) @binding({binding}) var<storage, read_write> lr_proof: LampReceiverProof;\n", lane * 8));
    src.push_str(include_str!("lamp_receivers.wgsl"));
    src
}

pub(crate) fn fog(src: String, enabled: bool) -> String {
    if !enabled || super::clustered::bound() {
        return src;
    }
    let src = src.replace("let space = lf_room(p);", "lr_visit(p); let space = lf_room(p);")
        .replace("if (!lf_shares_air(space, li))", "lr_slot = index; if (!lr_gate(lf_shares_air(space, li), space, li.kind, li.pos, li.range))")
        .replace("return li.color * (e * phase);", "return lr_energy(li.color * (e * phase));");
    add_probe(src, 0)
}

const GATHER: &str = "let li = sky_lights[sky_clusters[cl.x + k]];";
const TRACK: &str = "lr_slot = sky_clusters[cl.x + k]; let li = sky_lights[lr_slot];";

pub(crate) fn people(src: String, enabled: bool) -> String {
    let test = "iv_receives_lamp(receiver, li.pos, is_int_tube)";
    if !enabled || super::clustered::bound() || !src.contains(test) {
        return src;
    }
    let src = src
        .replace(
            "let cl = pl_cluster(world);",
            "lr_visit(world); let cl = pl_cluster(world);",
        )
        .replace(GATHER, TRACK)
        .replace(
            test,
            &format!("lr_gate({test}, receiver, li.kind, li.pos, li.range)"),
        )
        .replace(
            "out = out + pp_lobes(g, cls, l, nl, li.color * e);",
            "out = out + lr_energy(pp_lobes(g, cls, l, nl, li.color * e));",
        );
    add_probe(src, 1)
}

pub(crate) fn hero(src: String, enabled: bool, strands: bool) -> String {
    if !enabled || super::clustered::bound() {
        return src;
    }
    let test = "iv_receives_lamp(hero_lamp_receiver, li.pos, is_int_tube)";
    let at = "let cl = hero_light_cluster(world);";
    let actor = "lr_actor(world, h_instances[slot].mesh_slice.w);";
    let src = src.replace(GATHER, TRACK).replace(
        test,
        &format!("lr_gate({test}, hero_lamp_receiver, li.kind, li.pos, li.range)"),
    );
    if strands {
        let term = "li.color * e * collection_strand(t, v, l, color, r, specular, 1.0, 0.0)";
        // The measured scalp is shared by the direct and stacked draws.
        // Both use the compact owner carried by the current opacity map.
        // Other strands carry their own slot into strand_shade.
        let measured = "let lr_dom = h_strand_dom_u.params.z;
            if (lr_dom >= 2. && lr_dom < 2. + f32(arrayLength(&h_instances))) {
                lr_actor(world, h_instances[u32(lr_dom) - 2u].mesh_slice.w);
            }";
        let src = src
            .replace(at, &format!("{actor} {at}"))
            .replacen(actor, measured, 1)
            .replace(term, &format!("lr_energy({term})"))
            .replace(
                "acc = acc + rad * (bsdf_l + lamp_sheen);",
                "acc = acc + lr_energy(rad * (bsdf_l + lamp_sheen));",
            );
        add_probe(src, 3)
    } else {
        // The second cluster in the skin module is the separate specular term.
        let term = "rad * local_irr * (s.albedo / HERO_PI) * dir_ao";
        let src = src
            .replace(at, &format!("lr_here = false; {at}"))
            .replacen(at, &format!("if (s.is_skin) {{ {actor} }} {at}"), 1)
            .replace(term, &format!("lr_energy({term})"));
        add_probe(src, 2)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lamp_receivers_preserve_ordinary_shaders_and_validate_proof_variants() {
        use crate::look::{ShaderFeatures, with_shader_features};
        use crate::people_hero::{HeroPeopleFeatures, hero_shader_sources};
        with_shader_features(
            ShaderFeatures {
                interior_volumes: true,
                ..ShaderFeatures::NONE
            },
            || {
                let skin = hero_shader_sources(HeroPeopleFeatures::ALL, false).skin;
                let strands =
                    crate::people_strands::draw_shader_source(HeroPeopleFeatures::ALL, false);
                let air = crate::lit_fog::shader_source();
                assert_eq!(fog(air.clone(), false), air);
                for (module, hair) in [(skin, false), (strands, true)] {
                    assert_eq!(hero(module.clone(), false, hair), module);
                    crate::cache_visibility_test::validate(&hero(module, true, hair));
                }
                crate::cache_visibility_test::validate(&fog(air, true));
            },
        );
    }

    #[test]
    fn lamp_receivers_validate_the_stacked_scalp_path() {
        use crate::look::{ShaderFeatures, with_shader_features};
        use crate::people_hero::HeroPeopleFeatures;
        with_shader_features(
            ShaderFeatures {
                interior_volumes: true,
                ..ShaderFeatures::NONE
            },
            || {
                let src = crate::people_strands::stacks_draw_source(HeroPeopleFeatures::ALL, 32_768);
                assert_eq!(hero(src.clone(), false, true), src);
                crate::cache_visibility_test::validate(&hero(src, true, true));
            },
        );
    }

    #[test]
    fn lamp_receivers_require_actor_indices_only_for_visited_hero_lanes() {
        let mut w = controls(1, None, Some([0.; 3]));
        let read = |w: &[u32]| decode(bytemuck::cast_slice(w), 77);
        let base = 12 + 2 * 8;
        w[base] = 1;
        assert!(read(&w).is_err(), "unidentified visit");
        w[base + 6] = !0;
        let row = read(&w).unwrap();
        assert_eq!(row["receivers"]["hero_skin"]["agent_index_min"], 0);
        assert_eq!(row["receivers"]["hero_skin"]["agent_index_max"], 0);
        w[base + 7] = 4;
        assert!(read(&w).is_err(), "one visit cannot have two owners");
        w[base] = 2;
        let row = read(&w).unwrap();
        assert_eq!(row["receivers"]["hero_skin"]["agent_index_min"], 0);
        assert_eq!(row["receivers"]["hero_skin"]["agent_index_max"], 4);
        w[base] = 0;
        assert!(
            read(&w).is_err(),
            "stale identity after the draw disappeared"
        );
    }

    #[test]
    fn lamp_receivers_gpu_preserve_skin_and_strand_agent_indices() {
        // Different compact slots, primary indices and visibility. Use the
        // actual proof shader specialization on both cluster call patterns.
        let input = [[0u32, 0, 0, 17], [0, 0, 0, 4], [0, 0, 0, 93]];
        let common = r#"
struct IvLightReceiver { enabled: bool, room: i32 }
struct TestInstance { mesh_slice: vec4u }
@group(0) @binding(1) var<storage, read> h_instances: array<TestInstance>;
struct TestDom { params: vec4f }
var<private> h_strand_dom_u: TestDom;
struct Skin { is_skin: bool }
fn hero_light_cluster(world: vec3f) -> vec2u { return vec2u(0u); }
fn first(world: vec3f, slot: u32) {
    let s = Skin(true);
    let cl = hero_light_cluster(world);
}
fn second(world: vec3f, slot: u32) {
    let cl = hero_light_cluster(world);
}
@compute @workgroup_size(1)
fn furnace(@builtin(global_invocation_id) id: vec3u) {
    if (id.x != 0u) { return; }
    lr_proof.feet = vec4f(0., 0., 0., 1.);
    lr_proof.change = vec2u(1u, 0u);
    h_strand_dom_u.params.z = 3.;
    first(vec3f(0., 1., 0.), 0u);
    second(vec3f(0., 1., 0.), 0u);
    first(vec3f(3., 1., 0.), 2u);
    second(vec3f(3., 1., 0.), 2u);
}
"#;
        for hair in [false, true] {
            let src = hero(common.into(), true, hair).replace(
                &format!("@group(1) @binding({DRAW_BINDING})"),
                "@group(0) @binding(0)",
            );
            let Some(rows) = crate::metal_energy_tests::read_grid_with_input(
                src,
                6,
                1,
                Some((1, bytemuck::cast_slice(&input))),
            ) else {
                return;
            };
            let result = decode(&bytemuck::cast_slice(&rows)[..BYTES as usize], 1).unwrap();
            let lane = &result["receivers"][if hair { "strands" } else { "hero_skin" }];
            assert_eq!(lane["visits"], if hair { 2 } else { 1 });
            assert_eq!(lane["agent_index_min"], if hair { 4 } else { 17 });
            assert_eq!(lane["agent_index_max"], 17);
        }
    }

    #[test]
    fn lamp_receivers_detect_stale_counts_or_ambiguous_sources() {
        let full = wgpu::Limits::unlimited();
        assert!(unsupported(&full, false).is_some());
        assert!(unsupported(&full, true).is_none());
        let small = wgpu::Limits {
            max_bindings_per_bind_group: DRAW_BINDING,
            ..full
        };
        assert!(unsupported(&small, true).is_some());
        let pin = u64::from(u32::MAX) + 7;
        let mut w = controls(pin, Some([1., 3., 5., 12.]), Some([0., 0., 0.]));
        let read = |w: &[u32]| decode(bytemuck::cast_slice(w), 77);
        let row = read(&w).unwrap();
        assert_eq!(row["change"], pin);
        assert_eq!(
            row["receivers"]["strands"]["state"],
            "no_receiver_evaluation"
        );
        w[12..18].copy_from_slice(&[3, 1, 1, 1, 1, 2f32.to_bits()]);
        assert!(read(&w).is_err());
        w[10] = !4;
        w[11] = 6;
        assert!(read(&w).is_err());
        w[11] = 5;
        assert_eq!(read(&w).unwrap()["receivers"]["fog"]["peak_rgb"], 2.);
        w[16] = 2;
        assert!(read(&w).is_err());
        w[16] = 1;
        w[..4].fill(0);
        assert!(read(&w).is_err());
        assert!(decode(&[0; 4], 0).is_err());
    }

    #[test]
    fn lamp_receivers_gpu_gate_counts_the_exact_staged_point() {
        use crate::interior_volumes::{IV_SEAL_SKY, InteriorVolume};
        let mut room = InteriorVolume::from_basis(
            [0., 0.],
            [1., 0.],
            [0., 1.],
            [8., 8.],
            0.,
            4.,
            IV_SEAL_SKY | crate::room_base::IV_ROOM_BASE,
        )
        .unwrap()
        .with_portal(2., 6., 1, 3.);
        room.haze_params[0] = ((1024 << 12) | 3071) as f32;
        room.probe_box_max[3] = 4095.;
        let src = crate::true_sources::enforced(fog(crate::lit_fog::shader_source(), true), true)
            .replace(
                "@group(0) @binding(0) var<uniform> look: Look;",
                "var<private> look: Look;",
            )
            .replace("@group(0) @binding(28)", "@group(0) @binding(0)")
            + r#"
@compute @workgroup_size(1)
fn furnace(@builtin(global_invocation_id) id: vec3u) {
    if (id.x != 0u) { return; }
    look.lx[20].w = 1.;
    look.lx[21].w = 1.;
    lr_proof.lamp = vec4f(2., 2., -2., 9.);
    lr_proof.feet = vec4f(2., 0., 1., 1.);
    lr_proof.change = vec2u(5u, 0u);
    lr_slot = 7u;
    var li: LfLight;
    li.kind = 2u;
    li.range = 9.;
    li.pos = lr_proof.lamp.xyz;
    for (var i = 0u; i < 4u; i++) {
        let p = vec3f(select(2.6, 1.4, i == 0u), 2., 1.);
        lr_visit(p);
        let space = lf_room(p);
        if (i == 2u) { li.range += 1.; }
        if (i == 3u) { li.range = 9.; li.pos.x += 0.01; }
        if (lr_gate(lf_shares_air(space, li), space, li.kind, li.pos, li.range)) {
            _ = lr_energy(vec3f(1., 0., 0.));
        }
    }
}"#;
        let Some(rows) = crate::metal_energy_tests::read_grid_with_input(
            src,
            6,
            1,
            Some((27, bytemuck::bytes_of(&room))),
        ) else {
            return;
        };
        let result = decode(&bytemuck::cast_slice(&rows)[..BYTES as usize], 12).unwrap();
        assert_eq!(result["source_slot"], 7);
        let fog = &result["receivers"]["fog"];
        assert_eq!(fog["visits"], 4);
        assert_eq!(fog["blocked"], 1);
        assert_eq!(fog["admitted"], 1);
        assert_eq!(fog["positive"], 1);
    }
}
