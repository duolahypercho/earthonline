//! (`--agent-shaders-by-kind`, off by default) The opaque receivers compiled for the bodies
//! their own draws hold.
//!
//! The people's receiver draws the early ranges of the camera's opaque list
//! (people_ranges.rs): meshes owned by person models alone, no rail skeleton, no helper,
//! atlas materials with only the hero head, person role and optional cloth dye flags, no negative
//! `emissive.w`. The car receiver draws the meshes before the first person mesh. A fragment
//! branches on facts the compiler cannot see (the material's flags, the model's skeleton),
//! and Apple's compiler sizes a shader's registers and stack by its largest path. So each
//! receiver is compiled once more with the paths its bodies can never take turned off by a
//! constant and their calls left out. Every edit removes code behind a test that is false
//! for every fragment of those draws, so the picture is the same.
//!
//! The whole receivers are built as before and drawn without the switch (and by the lab
//! toggle `agent_shaders_by_kind` off).

use super::car_split::{self, Kinds};
use eo_agents::library::Library;
use eo_agents::M_CONTACT;
use std::ops::Range;

pub const SWITCHES: [&str; 2] = ["--agent-shaders-by-kind", "--no-agent-shaders-by-kind"];

pub fn accepts(arg: &str) -> bool {
    SWITCHES.contains(&arg)
}

#[cfg(test)]
thread_local! { static SETTING: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) }; }

/// The launch switch for the calling thread, in tests.
#[cfg(test)]
pub(crate) fn with_setting<T>(on: bool, f: impl FnOnce() -> T) -> T {
    let before = SETTING.replace(Some(on));
    let out = f();
    SETTING.set(before);
    out
}

fn requested() -> bool {
    #[cfg(test)]
    if let Some(on) = SETTING.get() {
        return on;
    }
    crate::facade::last_switch(crate::rt_gi::process_args(), "--agent-shaders-by-kind", "--no-agent-shaders-by-kind")
}

/// Whether the second pipelines are built: asked for, or a lab may ask.
pub(super) fn wanted() -> bool {
    requested() || crate::lab::enabled()
}

/// Whether this frame draws with them.
pub(super) fn drawn() -> bool {
    crate::lab::toggle_bool("agent_shaders_by_kind", requested())
}

/// A receiver compiled for its bodies, and (`--agents-depth-first`) its solid depth.
pub(super) struct Pair {
    pub(super) pipe: wgpu::RenderPipeline,
    pub(super) depth: Option<wgpu::RenderPipeline>,
}

/// What the materials of one receiver's draws can be.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Facts {
    pub(super) kinds: Kinds,
    pub(super) contact: bool,
    pub(super) pbr: bool,
    pub(super) brushed: bool,
}

/// The facts of the opaque index ranges of `meshes`. None for an index or a material out of
/// range: nothing is proven, and the whole shader stays.
pub(super) fn facts(lib: &Library, meshes: impl Iterator<Item = u32>) -> Option<Facts> {
    let mut f = Facts { kinds: Kinds::NONE, contact: false, pbr: false, brushed: false };
    for id in meshes {
        let m = lib.meshes.get(id as usize)?;
        let end = m.first_index.checked_add(m.index_count)?;
        for &i in lib.indices.get(m.first_index as usize..end as usize)? {
            let v = lib.vertices.get(usize::try_from(i64::from(m.base_vertex) + i64::from(i)).ok()?)?;
            let mat = lib.materials.get((v.tag & 0xffff) as usize)?;
            f.kinds = f.kinds.union(Kinds::of(mat));
            f.contact |= mat.flags & M_CONTACT != 0;
            f.pbr |= mat.emissive[3] < 0.0;
            // brushed.wgsl `brushed_tag`
            f.brushed |= (-261.0..=-256.0).contains(&mat.thin_absorption);
        }
    }
    Some(f)
}

pub(super) fn range_facts(lib: &Library, ranges: &[Range<u32>]) -> Option<Facts> {
    facts(lib, ranges.iter().cloned().flatten())
}

/// Replace every `from`, `least` of them at the fewest (0: a block this build compiled out).
fn cut(s: &mut String, least: usize, from: &str, to: &str) -> Option<()> {
    if s.matches(from).count() < least {
        return None;
    }
    *s = s.replace(from, to);
    Some(())
}

/// What neither receiver's bodies can reach by their materials.
fn by_materials(s: &mut String, f: Facts) -> Option<()> {
    if !f.contact {
        cut(s, 1, "return ag_contact(in, ag_agents[in.agent]);", "")?;
    }
    if !f.pbr {
        cut(s, 0, "if (pbr_record != 0u && !pbr_core(pbr_record, &s, &m)) { ag_hole = true; }", "")?;
        cut(s, 0, "pom_gltf(pbr_record, frame.cam_pos.xyz - in.world, look.key_dir.xyz);", "")?;
    }
    Some(())
}

/// The people's receiver source for the early ranges. None where a place to edit is not
/// found (the shader changed under it): the whole shader stays.
pub(super) fn people(src: &str, f: Facts) -> Option<String> {
    // the draws' own guarantee (people_ranges.rs); anything else is not what this was written for
    let others = Kinds::PAINT | Kinds::LAMP | Kinds::GLASS | Kinds::THIN | Kinds::BLEND;
    if f.kinds.has(others) || f.contact || f.pbr || !src.contains("const AG_PIPE: u32 = 2u;") {
        return None;
    }
    // the material families off, `look_light`'s flag tests read through them
    let (mut s, _) = car_split::specialise(src, f.kinds)?;
    by_materials(&mut s, f)?;
    // no rail skeleton among them. Riders are these same bodies: `ag_rail_rider` stays.
    cut(&mut s, 1, "let rail = AG_HAS_RAIL && ", "let rail = false && AG_HAS_RAIL && ")?;
    cut(&mut s, 1, "if (AG_HAS_RAIL && ag_models[a.model].skeleton == AG_RAIL) {",
        "if (false && AG_HAS_RAIL && ag_models[a.model].skeleton == AG_RAIL) {")?;
    cut(&mut s, 1, "ag_rail_finish(&s,&m,a,select(in.world,in.local,moving),in.uv,\n                       select(dpx,rail_dx,moving),select(dpy,rail_dy,moving),select(n,local_n,moving));", "")?;
    cut(&mut s, 1, "return ag_rail_platform(g,rail_agent,in.local,in.world,aaa_dn);", "")?;
    cut(&mut s, 1, "return ag_rail_indoor(g,rail_agent,in.local,in.world,aaa_dn);", "")?;
    // behind `AG_PIPE` or a lamp flag, constant here, but still calls in the text
    cut(&mut s, 1, "m = ag_vehicle_instance(m,a);", "")?;
    cut(&mut s, 1, "car = ag_car_prepare(&g, in, cd);", "")?;
    cut(&mut s, 1, "c = ag_car_finish(c, car, in.world, g, in.local, cd.px);", "")?;
    cut(&mut s, 1, "ag_weather(&s, in.local, a, wx_fw(dpx, dpy));", "")?;
    cut(&mut s, 1, " * ag_lamp(a.flags, m.flags, in.local.x);", ";")?;
    cut(&mut s, 1, "em = ag_coupe_optic(&s, lamp, m.layer == -4, in.uv, abs(duvx)+abs(duvy), em);", "")?;
    cut(&mut s, 0, "uv_pbr = pom_surface(ag_coupe, kit_sampler, 2, 3u, in.uv, duvx, duvy, dpx, dpy,\n                                 frame.cam_pos.xyz - in.world, look.key_dir.xyz, m.thin_absorption, true);", "")?;
    if !f.brushed {
        cut(&mut s, 0, "brushed_local(&s, in.local * scale, max(length(dpx), length(dpy)), ng,\n                      ag_rotate(a.rot, vec3f(0,1,0)), ag_rotate(a.rot, vec3f(1,0,0)));", "")?;
    }
    Some(s)
}

/// The car receiver's source. `--car-split` already sets the material families; else they
/// are set here. None: nothing to change, or the source is not the cars' module.
pub(super) fn cars(src: &str, f: Facts) -> Option<String> {
    if !src.contains("const AG_PIPE: u32 = 1u;") {
        return None;
    }
    let mut s = car_split::specialise(src, f.kinds).map_or_else(|| src.to_string(), |(s, _)| s);
    by_materials(&mut s, f)?;
    // the people's code, behind `AG_PIPE`
    cut(&mut s, 0, "let rider = ag_rail_rider(g,rail_agent,in.world,person_class);", "")?;
    cut(&mut s, 0, "return vec4<f32>(ag_station_person(rider.rgb, in.world.y), rider.a);", "")?;
    cut(&mut s, 0, "c = vec4<f32>(c.rgb + pp_person(g, person_class), c.a);", "")?;
    cut(&mut s, 0, "c = vec4<f32>(c.rgb + pl_person(g, in.world, person_class), c.a);", "")?;
    cut(&mut s, 0, "c = vec4<f32>(max(c.rgb + pb_person(g, in.world, ag_agents[in.agent].pos) * (1.0 - lk_fog_out), vec3<f32>(0.0)), c.a);", "")?;
    (s != src).then_some(s)
}

#[cfg(test)]
pub(crate) mod tests;
