//! Reuse a screen-probe proposal across two frames. One receiver owns
//! each reservoir and the existing guarded gather still owns all output.
use super::process_args;
pub const LUMEN_RESTIR_GATHER_SWITCHES: [&str; 2] =
    ["--lumen-restir-gather", "--no-lumen-restir-gather"];
pub(super) const BINDING: u32 = 22;

pub(super) fn requested() -> bool {
    let [on, off] = LUMEN_RESTIR_GATHER_SWITCHES;
    crate::facade::last_switch(process_args(), on, off)
}

pub(super) fn selected() -> bool {
    if !requested() {
        return false;
    }
    if !super::final_gather::requested() {
        return true;
    }
    process_args()
        .iter()
        .rev()
        .find(|s| **s == LUMEN_RESTIR_GATHER_SWITCHES[0] || **s == super::LUMEN_LITE_SWITCHES[0])
        .is_some_and(|s| s == LUMEN_RESTIR_GATHER_SWITCHES[0])
}

pub(super) fn supported(l: &wgpu::Limits) -> bool {
    // Same scene and cache as the guarded trace, one additional read/write buffer.
    l.max_storage_buffers_per_shader_stage >= 14
        && l.max_bindings_per_bind_group > BINDING
        && l.max_buffers_and_acceleration_structures_per_shader_stage >= 20
}

pub(super) fn bytes(l: &wgpu::Limits, size: (u32, u32)) -> u64 {
    let needed = u64::from(size.0) * u64::from(size.1) * 16;
    if needed
        <= l.max_buffer_size
            .min(u64::from(l.max_storage_buffer_binding_size))
    {
        needed
    } else {
        16
    }
}

pub(super) fn history(d: &wgpu::Device, size: (u32, u32)) -> wgpu::Buffer {
    d.create_buffer(&wgpu::BufferDescriptor {
        label: Some("Lumen receiver proposal history"),
        size: bytes(&d.limits(), size),
        usage: wgpu::BufferUsages::STORAGE,
        mapped_at_creation: false,
    })
}

pub(super) fn specialize(mut source: String) -> String {
    // Pick only after the ordinary segment checks and any per-donor
    // rejection. Save the selected mask for filtering and upsampling.
    let key = "lp_save(stencil, hp, lp_owners(hp, pixel, c, n, depth));";
    let guard = if source.contains("fn lp_used(") {
        "stencil=lp_used(stencil); lp_rest_kept=false;"
    } else {
        ""
    };
    let observe = if super::lumen::scene::requested(crate::look::shader_features()) {
        "lc_observe(select(115u,114u,stencil.reason<=2u));"
    } else {
        ""
    };
    crate::rt_waves::swap(
        &mut source,
        key,
        &format!(
            r#"
    if(stencil.reason<=2u){{
        {guard}
        stencil.weights=lrg_receiver(hp,stencil.weights);
    }} else {{
        lrg_clear(hp);
    }}
    {observe}
    {key}"#
        ),
    );
    let empty = "textureStore(rt_out_b, hp, vec4<f32>(0.0, 1.0, 0.0, RT_NONE));";
    crate::rt_waves::swap(&mut source, empty, &format!("lrg_clear(hp); {empty}"));
    source.push('\n');
    source.push_str(crate::wgsl!("restir_gather.wgsl"));
    source
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lumen_restir_gather_respects_binding_and_history_limits() {
        let mut l = wgpu::Limits::unlimited();
        assert!(supported(&l));
        l.max_storage_buffer_binding_size = 65536;
        assert_eq!(bytes(&l, (64, 64)), 65536);
        assert_eq!(bytes(&l, (64, 65)), 16);
        l.max_storage_buffers_per_shader_stage = 13;
        assert!(!supported(&l));
    }

    #[test]
    fn lumen_restir_gather_preserves_current_weights_and_rejects_stale_light_gpu() {
        let scene = crate::wgsl!("../rt_scene.wgsl");
        let pcg = &scene[scene.find("fn rt_pcg(").unwrap()..];
        let pcg = &pcg[..pcg.find("\n}").unwrap() + 2];
        let src = crate::wgsl!("restir_gather.wgsl")
            .split_once("@group")
            .unwrap()
            .0;
        let shader = format!(
            r#"
{pcg}
{src}
@group(0) @binding(0) var<storage,read_write> result:array<vec4f>;
@compute @workgroup_size(1)
fn furnace(@builtin(global_invocation_id) id:vec3u){{
    let p=vec4f(.5,.25,.25,0.);
    let q=vec4f(.125,0.,.375,.5);
    // The fourth donor was bright last frame. A new wall blocks it.
    let light=vec4f(2.,1.,0.,1000.);
    let seed=rt_pcg(id.x);
    let prev=lrg_fresh(q,rt_pcg(seed));
    var old=q;
    old[prev]=-old[prev];
    let fresh=lrg_fresh(p,seed);
    let chosen=lrg_resample(p,fresh,old,lrg_uniform(seed+4u));
    let reset=lrg_resample(p,fresh,vec4f(0.),0.);
    result[id.x*2u]=vec4f(light[fresh],light[chosen],light[chosen]*light[chosen],light[reset]);
    result[id.x*2u+1u]=vec4f(f32(prev),f32(chosen),f32(fresh),0.);
}}
"#
        );
        let Some(rows) = crate::metal_energy_tests::read_grid(shader, 16384, 1) else {
            return;
        };
        let mut moments = [0.; 3];
        let mut reused = 0;
        for row in &rows {
            assert_eq!(row[0], row[3], "a reset must keep the fresh draw");
            assert!(row[5] < 3. && row[1] <= 2., "blocked donor {row:?}");
            if row[5] != row[6] {
                assert_eq!(row[4], row[5]);
                reused += 1;
            }
            for i in 0..3 {
                moments[i] += row[i] / rows.len() as f32;
            }
        }
        let [fresh, mean, square] = moments;
        let variance = square - mean * mean;
        eprintln!(
            "reservoir fresh {fresh}, temporal {mean}, variance {variance}, changed selection {reused}"
        );
        assert!(reused > 0);
        assert!((fresh - 1.25).abs() < 0.035 && (mean - 1.25).abs() < 0.035);
        assert!((variance - 0.6875).abs() < 0.035);
    }
}
