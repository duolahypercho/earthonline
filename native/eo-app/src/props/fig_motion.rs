//! Paired depth readbacks from the isolated admitted-fig fixture.
//! Both endpoints use the engine's own jitter sequence, depth attachments,
//! weather, foliage clock, cascades and prop submission.
use super::*;
use crate::bench::{fig_layer_depth, fig_scene_depth};
use serde_json::{Value, json};
use std::path::Path;

struct Field {
    extent: [u32; 2],
    pixels: Vec<f32>,
    clear: f32,
    vp: [[f32; 4]; 4],
}

impl Field {
    fn measure(&self, prior: &Self) -> Result<Value> {
        ensure!(
            self.extent == prior.extent
                && self.vp == prior.vp
                && self.pixels.len() == prior.pixels.len(),
            "projection or extent changed during matched depth probe"
        );
        let mut covered = [0u32; 2];
        let mut delta = 0u32;
        let mut silhouette = 0u32;
        let mut max_z = 0.0_f32;
        for (&a, &b) in prior.pixels.iter().zip(&self.pixels) {
            ensure!(
                (0.0..=1.0).contains(&a) && (0.0..=1.0).contains(&b),
                "invalid depth"
            );
            let aa = a != self.clear;
            let bb = b != self.clear;
            covered[0] += u32::from(aa);
            covered[1] += u32::from(bb);
            silhouette += u32::from(aa != bb);
            let dz = (a - b).abs();
            delta += u32::from(dz > 2e-6);
            max_z = max_z.max(dz);
        }
        ensure!(
            covered[0] > 0 && covered[1] > 0,
            "depth pass produced no geometry"
        );
        Ok(
            json!({"size":self.extent,"clear":self.clear,"reversed_z":self.clear==0.,
            "occupied":covered,"view_projection_columns":self.vp,"max_z_delta":max_z,
            "abs_z_delta_over_2e-6":delta,"changed_foreground_mask":silhouette}),
        )
    }
}

struct DepthPair {
    jitter: [f32; 2],
    scene: Field,
    sun: Field,
}
impl DepthPair {
    fn capture(
        ctx: &GpuContext,
        r: &Renderer,
        cam: &Camera,
        target: &SourceTarget,
    ) -> Result<Self> {
        let jitter = r.look.sky.jitter();
        let camera = Camera {
            jitter: [cam.jitter[0] + jitter[0], cam.jitter[1] + jitter[1]],
            ..*cam
        };
        let image = fig_scene_depth(ctx, r, &target.targets.depth, &camera)?;
        let layer = r
            .look
            .shadow_layer_views()
            .first()
            .context("missing first cascade")?;
        let sun = fig_layer_depth(ctx, layer.clone(), &camera)?;
        let vp = r.look.shadow_cascade_vps()[0];
        let clip = glam::Mat4::from_cols_array_2d(&vp).project_point3(Vec3::new(0., 3.54, 0.));
        ensure!(
            clip.is_finite()
                && clip.x.abs() < 1.
                && clip.y.abs() < 1.
                && (0.0..=1.0).contains(&clip.z),
            "fig outside first cascade {clip:?}"
        );
        Ok(Self {
            jitter,
            scene: Field {
                extent: [image.w, image.h],
                pixels: image.d,
                clear: 0.,
                vp: camera.view_proj().to_cols_array_2d(),
            },
            sun: Field {
                extent: [sun.w, sun.h],
                pixels: sun.d,
                clear: 1.,
                vp,
            },
        })
    }
}

/// Compare a fixed camera after one matching temporal phase, keeping actual
/// world wind active. No time or weather change is carried into the next view.
pub(super) fn capture(
    ctx: &GpuContext,
    r: &Renderer,
    cam: &Camera,
    target: &SourceTarget,
    draws: usize,
    file: &Path,
    kind: eo_sky::Kind,
    admitted: bool,
) -> Result<(usize, Value)> {
    let original = r.look.sky.options();
    let options = eo_render::sky::SkyOptions {
        weather: eo_render::sky::WeatherMode::Preset(kind),
        ..original
    };
    r.look.set_sky_options(options);
    r.set_keep_depth(true);
    let p = r.props.get().context("missing admitted prop clock")?;
    // Begin at the held time before stepping. A real prior pose is required
    // even when a new clock origin invalidated the previous camera history.
    let start = 0.7;
    let render = |seconds: f64| {
        p.set_time(seconds);
        r.update(&ctx.queue, cam);
        let mut enc = ctx.device.create_command_encoder(&Default::default());
        r.encode(&mut enc, &target.view, None, &target.targets.depth, None);
        ctx.queue.submit([enc.finish()]);
    };
    for _ in 0..draws {
        render(start);
    }
    let first = DepthPair::capture(ctx, r, cam, target)?;
    let initial = p.fig_diagnostics();
    let begin = file.with_extension("bind.png");
    crate::bench::write_png(
        &begin,
        target.width,
        target.height,
        &crate::bench::read_color(ctx, &target.out)?,
    )?;
    let mut frames = 0;
    loop {
        frames += 1;
        render(start + frames as f64 / 60.);
        if frames >= 16 && r.look.sky.jitter() == first.jitter {
            break;
        }
        ensure!(frames < 64, "no matched temporal phase");
    }
    let end = DepthPair::capture(ctx, r, cam, target)?;
    let now = p.fig_diagnostics();
    let camera = end.scene.measure(&first.scene)?;
    let sun = end.sun.measure(&first.sun)?;
    let wx = r.look.sky.weather();
    let result = json!({"weather":format!("{kind:?}"),"wind_xz_m_s":wx.wind,"seed":options.seed,
        "prop_clock_s":[start,start+frames as f64/60.],"sky_clock_s":r.look.sky.world_time(),
        "settled_frames":draws,"advanced_frames":frames,"jitter_ndc":[first.jitter,end.jitter],
        "sun_cascade":0,"shadow_mask":r.look.encoded_shadow_mask(),"camera":camera,"sun":sun,
        "first":initial,"last":now});
    std::fs::write(
        file.with_extension("motion.json"),
        serde_json::to_vec_pretty(&result)?,
    )?;
    let crown = target.read_frame(ctx, file)?;
    eprintln!(
        "fig depth {kind:?} frames={frames} camera={} sun={} pose={now}",
        camera["abs_z_delta_over_2e-6"], sun["abs_z_delta_over_2e-6"]
    );
    if admitted {
        let breeze = kind == eo_sky::Kind::Marine;
        for field in [&camera, &sun] {
            let n = field["abs_z_delta_over_2e-6"]
                .as_u64()
                .context("missing depth count")?;
            ensure!(
                (n > 0) == breeze,
                "wrong projected depth delta for {kind:?}: {n}"
            );
        }
        if !breeze {
            ensure!(
                now["moving_joints"] == 0 && now["air_speed_m_s"] == 0.,
                "nonzero motion in calm control"
            );
        }
    }
    r.look.set_sky_options(original);
    r.set_keep_depth(false);
    Ok((crown, result))
}
