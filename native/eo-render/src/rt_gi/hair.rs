//! Screen-probe transport through the current hero deep-opacity volume.
//! The four slabs are a light-space approximation. Do not use the previous
//! pose if hero preparation, simulation or the opacity draw was skipped.
use crate::people_strands::{HeroStrandDomUniform, PeopleStrandsGpu};
use std::sync::atomic::{AtomicBool, Ordering};
use wgpu::{BindGroupEntry, BindingResource, Buffer, TextureView};

#[cfg(test)]
mod tests;

pub(super) fn inject(mut source: String) -> String {
    use super::lumen::waves::{block_end, once};
    let observe = crate::rt_scene::lumen_evidence::enabled() && source.contains("fn lc_observe(");
    // Keep the screen hit in the candidate block so the wave permutation
    // stores attenuated radiance and never applies transmission twice.
    if source.contains("l = candidate.radiance;") {
        let at = once(&source, "l = candidate.radiance;") + "l = candidate.radiance;".len();
        source.insert_str(
            at,
            if observe {
                "\n            let groom_factor = lp_hair_transmission(o, d, candidate.distance);
            l *= groom_factor;
            lp_observe_groom(LP_GROOM_SCREEN, groom_factor, candidate.radiance, l);"
            } else {
                "\n            l *= lp_hair_transmission(o, d, candidate.distance);"
            },
        );
    }
    let start = once(
        &source,
        "    if (need_hw) {\n        let h = rt_hit(o, d, 0.0, rt.fwd.w);",
    );
    let at = block_end(&source, start);
    let close = source[..at].rfind('}').unwrap();
    let traced = "    let transmission = lp_hair_transmission(o, d, select(rt.fwd.w, h.t, h.hit));\n        l *= transmission;\n        open *= transmission;\n    ";
    if observe {
        source.insert_str(close, &format!(
            "    let before_groom = l;\n    {traced}    lp_observe_groom(LP_GROOM_TRACED, transmission, before_groom, l);\n    "
        ));
        source.push_str(&crate::rt_scene::lumen_evidence::groom::shader());
    } else {
        source.insert_str(close, traced);
    }
    source.push('\n');
    source.push_str(crate::wgsl!("hair.wgsl"));
    source
}

pub(super) struct Hair {
    empty: (TextureView, TextureView, Buffer),
    pub(super) active: AtomicBool,
}

pub(super) type Views<'a> = (&'a TextureView, &'a TextureView, &'a Buffer);

impl Hair {
    pub(super) fn new(device: &wgpu::Device) -> Self {
        let view = |format| {
            super::target(
                device,
                "empty groom",
                (1, 1),
                format,
                wgpu::TextureUsages::TEXTURE_BINDING,
            )
        };
        let disabled = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("no current groom"),
            size: std::mem::size_of::<HeroStrandDomUniform>() as u64,
            usage: wgpu::BufferUsages::UNIFORM,
            mapped_at_creation: false,
        });
        Self {
            empty: (
                view(wgpu::TextureFormat::Depth32Float),
                view(wgpu::TextureFormat::Rgba16Float),
                disabled,
            ),
            active: AtomicBool::new(false),
        }
    }

    pub(super) fn views<'a>(&'a self, groom: Option<&'a PeopleStrandsGpu>) -> Views<'a> {
        match groom {
            Some(g) => (&g.dom_depth_view, &g.dom_slab_view, &g.dom_u_buf),
            None => (&self.empty.0, &self.empty.1, &self.empty.2),
        }
    }
}

pub(super) fn entries((front, slabs, uniform): Views<'_>) -> [BindGroupEntry<'_>; 3] {
    [
        BindGroupEntry {
            binding: 8,
            resource: BindingResource::TextureView(front),
        },
        BindGroupEntry {
            binding: 9,
            resource: BindingResource::TextureView(slabs),
        },
        BindGroupEntry {
            binding: 10,
            resource: uniform.as_entire_binding(),
        },
    ]
}

impl super::RtGi {
    pub(crate) fn start_groom<'a>(
        &self,
        agents: Option<&'a crate::agents::AgentsGpu>,
    ) -> Option<(&'a PeopleStrandsGpu, u64)> {
        self.hair.as_ref()?.active.store(false, Ordering::Relaxed);
        let groom = agents?.hero()?.strands()?;
        Some((groom, groom.dom_generation()))
    }
}

impl crate::Renderer {
    pub fn lumen_hair_status(&self) -> serde_json::Value {
        let gi = self.rt_gi.as_ref();
        let hair = gi.and_then(|g| g.hair.as_ref());
        let active = hair.is_some_and(|h| h.active.load(Ordering::Relaxed));
        let fallback = if active {
            None
        } else if !gi.is_some_and(|g| g.lumen_screen_probes_active()) {
            Some("no_screen_probe_gather")
        } else if hair.is_none() {
            Some("strand_hair_disabled")
        } else {
            Some("no_current_groom_or_probe_dispatch")
        };
        serde_json::json!({
            "active": active,
            "fallback_reason": fallback,
            "representation": "visible_hero_four_light_space_slabs",
            "scope": "probe_rays_only",
            "measurement": "current_opacity_map_bound_to_probe_dispatch"
        })
    }
}
