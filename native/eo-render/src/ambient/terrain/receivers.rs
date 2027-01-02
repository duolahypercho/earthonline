//! Fixed-shot evidence only. The city draw saves its operands and the existing
//! resolve identifies the visible surface. Share the two optional diagnostic
//! slots, never the lamp or haze observers themselves.
use super::AmbientInputs;
use anyhow::{Result, ensure};
use serde_json::{Value, json};
use std::sync::{
    Arc, LazyLock,
    atomic::{AtomicBool, Ordering},
};

const GRID: [u32; 2] = [96, 54];
const CANDIDATES: usize = 6;
const WORDS: usize = 8 + 28 * CANDIDATES;
pub(crate) const BYTES: u64 = 16 + GRID[0] as u64 * GRID[1] as u64 * WORDS as u64 * 4;
pub(crate) static BOUND: AtomicBool = AtomicBool::new(false);

fn mode(args: &[String], control: &str) -> Option<bool> {
    let without = match control {
        "all" => false,
        "without-casters" => true,
        _ => return None,
    };
    let has = |key: &str| args.iter().any(|s| s == key);
    let active = [
        "shots",
        "play-look",
        "scene-light-capture",
        "software-rays-only",
        "virtual-shadow-maps",
        "sun-clipmap",
        "sync-capture",
        "capture-lock",
    ];
    let off = [
        "rt-gi",
        "rt-reflect",
        "rt-shadows",
        "restir-di",
        "dynamic-res",
        "keep-sun-pages",
    ];
    (active
        .iter()
        .all(|k| has(&format!("--{k}")) && !has(&format!("--no-{k}")))
        && off
            .iter()
            .all(|k| has(&format!("--no-{k}")) && !has(&format!("--{k}")))
        && args
            .windows(2)
            .any(|pair| pair[0] == "--msaa" && pair[1] == "1")
        && ![
            "--play",
            "--clip",
            "--bench",
            "--light-samples",
            "--lumen-haze",
            "--lumen",
        ]
        .into_iter()
        .any(has))
    .then_some(without)
}

static MODE: LazyLock<Option<bool>> = LazyLock::new(|| {
    let control = std::env::var("EO_TERRAIN_RECEIVERS").ok()?;
    std::env::var_os("EO_SHOT_FRAMES")?;
    mode(crate::rt_gi::process_args(), &control)
});

pub(crate) fn requested() -> bool {
    MODE.is_some()
}
pub(crate) fn omit_casters() -> bool {
    *MODE == Some(true)
}
pub(crate) fn bound() -> bool {
    BOUND.load(Ordering::Acquire)
}

pub(super) struct Survey {
    grid: Arc<eo_data::ElevationGrid>,
    cuts: eo_structures::cut_ground::CutIndex,
}

impl Survey {
    pub(super) fn capture(inputs: &AmbientInputs) -> Option<Arc<Self>> {
        let super::AmbientGround::Elevation(grid) = &inputs.ground else {
            return None;
        };
        requested().then(|| {
            Arc::new(Self {
                grid: grid.clone(),
                cuts: eo_structures::cut_ground::CutIndex::new(
                    inputs.terrain_cuts().cloned().collect(),
                ),
            })
        })
    }

    fn point(&self, xyz: [f32; 3]) -> Value {
        let [x, _, z] = xyz.map(f64::from);
        let h = |x, z| self.grid.ground(x, z);
        let d = self.grid.meta.cell_size;
        let slope = (h(x + d, z) - h(x - d, z)).hypot(h(x, z + d) - h(x, z - d)) / (2. * d);
        let cut = self.cuts.terrain_cut_at(x, z).map(|c| {
            json!({
                "floor":c.floor.is_finite().then_some(c.floor),
                "canopy":c.canopy, "buried_roof":c.buried_roof
            })
        });
        json!({"surface_m":h(x,z),"grade":slope,"cut":cut})
    }
}

fn parts() -> (&'static str, &'static str, &'static str) {
    let (common, rest) = crate::wgsl!("receivers.wgsl")
        .split_once("// tr:draw")
        .unwrap();
    let (draw, sky) = rest.split_once("// tr:sky").unwrap();
    (common, draw, sky)
}

pub(crate) fn draw(mut source: String) -> String {
    use crate::rt_waves::swap;
    let (common, record, _) = parts();
    // The plain forward entry. Never instrument standalone light loops,
    // impostors or the separate full-screen ray composite.
    swap(
        &mut source,
        "    return shade(in);",
        "    let tr_color = shade(in);\n    tr_record(in, tr_color);\n    return tr_color;",
    );
    swap(
        &mut source,
        "    var av = AMB_OPEN;",
        "    tr_lit += 1u;\n    var av = AMB_OPEN;",
    );
    swap(
        &mut source,
        "        cloud_t = sky_cloud_transmittance(world);",
        "        tr_sun = sun_vis;\n        cloud_t = sky_cloud_transmittance(world);",
    );
    swap(
        &mut source,
        "        av = amb_sample_ground(world, ng, n);",
        "        tr_sampling = true;\n        av = amb_sample_ground(world, ng, n);",
    );
    swap(
        &mut source,
        "    amb_cached_wf = wf;",
        "    amb_cached_wf = wf;\n    if (tr_sampling) { tr_anchor = vec4f(p.xz, wf, -1.); }",
    );
    swap(
        &mut source,
        "    let high = amb_link_mask(next_codes, hi);",
        "    let high = amb_link_mask(next_codes, hi);\n    if (tr_sampling && !ground && slab == 0u && tr_anchor.w < 0.) { tr_anchor.w = layer; tr_links = low | (high << 8u); }",
    );
    swap(
        &mut source,
        "    let vs = min(amb_vis(c, n), t);",
        "    let vs = min(amb_vis(c, n), t);\n    if (tr_sampling) { tr_sky = vs; }",
    );
    swap(
        &mut source,
        "        irr = amb_irradiance(av, n, env_e * env_i);",
        "        irr = amb_irradiance(av, n, env_e * env_i);\n        tr_ambient = irr;\n        tr_sampling = false;",
    );
    let add = "irr += reflected * select(1.0, EO_LIGHT_BOUNCE_GAIN * EO_FLOOR_BOUNCE_GAIN, EO_LIGHT_ENV_ACTIVE);";
    swap(
        &mut source,
        add,
        &format!(
            "let tr_before = irr;\n                    {add}\n                    tr_bounce = vec4f(irr - tr_before, ag.w);"
        ),
    );
    source.push_str(common);
    source.push_str(record);
    source
}

pub(crate) fn resolve(mut source: String, active: bool) -> String {
    if active {
        let (common, _, observe) = parts();
        crate::rt_waves::swap(
            &mut source,
            "    let d = textureLoad(rs_depth, p, 0);",
            "    let d = textureLoad(rs_depth, p, 0);\n    tr_winner(p, dims, out_dims, d);",
        );
        source.push_str(common);
        source.push_str(observe);
    }
    source
}

impl crate::Renderer {
    pub fn arm_terrain_receivers(&self, size: [u32; 2], frame: usize) {
        if let Some(buffer) = &self.look.sky.terrain_receivers {
            let mut clear = vec![0u32; BYTES as usize / 4];
            clear[..4].copy_from_slice(&[
                frame as u32,
                size[0],
                size[1],
                u32::from(self.look.terrain_casting(self.planet_scene().is_some())),
            ]);
            self.queue
                .write_buffer(buffer, 0, bytemuck::cast_slice(&clear));
        }
    }

    pub fn read_terrain_receivers(
        &self,
        ctx: &crate::GpuContext,
        frame: usize,
    ) -> Result<Option<Value>> {
        let Some(buffer) = &self.look.sky.terrain_receivers else {
            return Ok(requested().then(
                || json!({"state":"unavailable", "reason": self.look.lamp_receivers_unavailable}),
            ));
        };
        let staging = ctx.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("saved terrain receivers"),
            size: BYTES,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let mut enc = ctx.device.create_command_encoder(&Default::default());
        enc.copy_buffer_to_buffer(buffer, 0, &staging, 0, BYTES);
        enc.clear_buffer(buffer, 0, Some(16));
        ctx.queue.submit([enc.finish()]);
        let bytes = crate::read_mapped(ctx, &staging)?;
        let survey = self
            .ambient
            .res
            .get()
            .and_then(|res| res.state.lock().unwrap().terrain.survey.clone());
        report(
            &bytes,
            frame,
            self.look.sky.frame_index(),
            survey.as_deref(),
        )
        .map(Some)
    }
}

fn report(bytes: &[u8], frame: usize, sky: u32, survey: Option<&Survey>) -> Result<Value> {
    use crate::ambient_bake::f16_value;
    ensure!(
        bytes.len() == BYTES as usize && frame != 0 && sky != 0,
        "Missing terrain frame"
    );
    let [saved, w, h, casters]: [u32; 4] = bytemuck::pod_read_unaligned(&bytes[..16]);
    ensure!(
        saved as usize == frame && w != 0 && h != 0 && casters <= 1,
        "Stale terrain frame"
    );
    let stride = [w.div_ceil(GRID[0]), h.div_ceil(GRID[1])];
    let (mut resolved, mut overflow, mut ambiguous, mut hidden) = (0, 0, 0, 0);
    let mut samples = Vec::new();
    for (index, chunk) in bytes[16..].chunks_exact(WORDS * 4).enumerate() {
        let data: [u32; WORDS] = std::array::from_fn(|i| {
            u32::from_ne_bytes(chunk[i * 4..i * 4 + 4].try_into().unwrap())
        });
        let address = [index as u32 % GRID[0], index as u32 / GRID[0]];
        let pixel = std::array::from_fn::<_, 2, _>(|i| address[i] * stride[i] + stride[i] / 2);
        if pixel[0] >= w || pixel[1] >= h {
            ensure!(
                data[0] == 0 && data[1] == 0,
                "Terrain address outside framebuffer"
            );
            continue;
        }
        ensure!(
            data[1] == 1 && data[2..4] == pixel && data[7] == sky,
            "Repeated, missing or stale terrain resolve"
        );
        resolved += 1;
        let count = data[0] as usize;
        if count > CANDIDATES {
            overflow += 1;
            continue;
        }
        let depth = f32::from_bits(data[4]);
        ensure!((0.0..=1.0).contains(&depth), "Invalid terrain depth");
        let mut matched = data[8..]
            .chunks_exact(28)
            .take(count)
            .filter(|tap| depth > 0. && tap[..4] == data[4..8]);
        let Some(tap) = matched.next() else {
            hidden += 1;
            continue;
        };
        // Multiple light evaluations in one shade call cannot be attributed.
        if matched.next().is_some() || tap[7] != 1 {
            ambiguous += 1;
            continue;
        }
        let f = |i: usize| f32::from_bits(tap[i]);
        let rgb = |i| [f(i), f(i + 1), f(i + 2)];
        let world = rgb(8);
        let hdr = [
            f16_value(data[5] as u16),
            f16_value((data[5] >> 16) as u16),
            f16_value(data[6] as u16),
        ];
        ensure!(
            (8..28).all(|i| f(i).is_finite()) && hdr.into_iter().all(f32::is_finite),
            "Nonfinite terrain sample"
        );
        let mask = f(23) as u32;
        samples.push(json!({"pixel":pixel, "depth":depth, "hdr":hdr, "object":tap[4],"material":tap[5],"kind":tap[6],
            "world":world,"normal":rgb(12),"survey":survey.map(|s| s.point(world)),
            "sun_visibility":(f(11) >= 0.).then(||f(11)), "sky_visibility":(f(15) >= 0.).then(||f(15)),
            "xz":[f(16),f(17)],"weight":f(18),"layer":(f(19) >= 0.).then(||f(19)),
            "links":[mask & 255,mask >> 8], "ambient":rgb(20),"ground":rgb(24),"ground_weight":f(27)}));
    }
    Ok(
        json!({"state":"measured","frame":frame,"sky_frame":sky,"size":[w,h],"terrain_casters":casters==1,
        "resolved":resolved, "overflow":overflow,"ambiguous":ambiguous,"no_match":hidden,"samples":samples}),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn terrain_receiver_modes_are_exclusive_to_fixed_forward_shots() {
        let mut args: Vec<String> = "--shots list --play-look --scene-light-capture --software-rays-only --virtual-shadow-maps --sun-clipmap --sync-capture --capture-lock --no-rt-gi --no-rt-reflect --no-rt-shadows --no-restir-di --no-dynamic-res --no-keep-sun-pages --msaa 1".split_whitespace().map(String::from).collect();
        assert_eq!(mode(&args, "all"), Some(false));
        assert_eq!(mode(&args, "without-casters"), Some(true));
        assert_eq!(mode(&args, "anything"), None);
        for bad in [
            "--play",
            "--lumen-haze",
            "--light-samples",
            "--rt-gi",
            "--dynamic-res",
            "--no-scene-light-capture",
        ] {
            args.push(bad.into());
            assert_eq!(mode(&args, "all"), None);
            args.pop();
        }
        args.remove(0);
        assert_eq!(mode(&args, "all"), None);
    }

    #[test]
    fn terrain_receiver_rejects_occluded_stale_ambiguous_and_overflowed_fragments() {
        let mut buf = vec![0u32; BYTES as usize / 4];
        buf[..4].copy_from_slice(&[72, 1, 1, 1]);
        buf[4..12].copy_from_slice(&[1, 1, 0, 0, 0.5f32.to_bits(), 0, 0, 99]);
        buf.copy_within(8..12, 12);
        buf[19] = 1;
        let read = |data: &[u32]| report(bytemuck::cast_slice(data), 72, 99, None);
        assert_eq!(read(&buf).unwrap()["samples"].as_array().unwrap().len(), 1);
        for i in 12..16 {
            buf[i] ^= 1;
            assert_eq!(read(&buf).unwrap()["no_match"], 1);
            buf[i] ^= 1;
        }
        buf[4] = 2;
        buf.copy_within(12..40, 40);
        assert_eq!(read(&buf).unwrap()["ambiguous"], 1);
        buf[4] = CANDIDATES as u32 + 1;
        assert_eq!(read(&buf).unwrap()["overflow"], 1);
        buf[11] = 98;
        assert!(read(&buf).is_err());
        buf[11] = 99;
        buf[0] -= 1;
        assert!(read(&buf).is_err());
    }

    #[test]
    fn terrain_receiver_validates_assembled_camera_and_resolve_for_both_volume_modes() {
        use crate::{
            ambient::ShaderLevels,
            look::{self, ShaderFeatures},
        };
        use wgpu::naga;
        let check = |source: String, group, binding| {
            let module = naga::front::wgsl::parse_str(&source)
                .unwrap_or_else(|e| panic!("{}", e.emit_to_string(&source)));
            naga::valid::Validator::new(
                naga::valid::ValidationFlags::all(),
                naga::valid::Capabilities::all(),
            )
            .validate(&module)
            .unwrap_or_else(|e| panic!("{}", e.emit_to_string(&source)));
            let slot = module
                .global_variables
                .iter()
                .find(|(_, v)| {
                    v.binding
                        .as_ref()
                        .is_some_and(|at| at.group == group && at.binding == binding)
                })
                .unwrap()
                .1;
            let naga::TypeInner::Struct { span, .. } = &module.types[slot.ty].inner else {
                panic!()
            };
            assert_eq!(u64::from(*span), BYTES);
        };
        look::with_shader_features(
            ShaderFeatures {
                physical_materials: true,
                source_lighting: true,
                virtual_shadow_maps: true,
                ..ShaderFeatures::NONE
            },
            || {
                for levels in [ShaderLevels::Off, ShaderLevels::Full] {
                    let src = look::city_shader_source_with(levels);
                    assert!(!src.contains("tr_pixels"));
                    check(
                        draw(src),
                        1,
                        crate::light_samples::lamp_receivers::DRAW_BINDING,
                    );
                }
                let raw = crate::sky::resolve_source(&look::look_common_source());
                assert_eq!(resolve(raw.clone(), false), raw);
                check(
                    resolve(raw, true),
                    0,
                    crate::lumen_haze::receivers::entry().binding,
                );
            },
        );
    }
}
