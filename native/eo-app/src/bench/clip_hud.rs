//! A clip's `"hud": true`: the game's own HUD (eo-ui, as `--capture-ui hud-play` wires it)
//! drawn over each written frame. Only the written picture changes: the frame is read back,
//! laid under the interface and read again, so the renderer's targets are as they were.

use anyhow::{Context, Result};
use eo_render::{GpuContext, wgpu};
use eo_ui::{HudMode, HudState, Input, Screen, Ui};

use crate::{Args, World};

// Only player clips can select the cockpit. Both driving views use
// the recorded speed for map zoom.
fn clip_mode(kmh: Option<f64>, first_person: bool) -> HudMode {
    kmh.map_or(HudMode::OnFoot, |speed| HudMode::Drive { speed_kph: speed as f32, first_person })
}

#[test]
fn clip_camera_keeps_navigation_speed_without_driver_instruments() {
    assert_eq!(clip_mode(None, false), HudMode::OnFoot);
    for speed in [0.0, 67.6] {
        assert_eq!(clip_mode(Some(speed), true), HudMode::Drive { speed_kph: speed as f32, first_person: true });
        assert_eq!(clip_mode(Some(speed), false), HudMode::Drive { speed_kph: speed as f32, first_person: false });
    }
}

pub(super) struct Hud {
    ui: Ui,
    off: crate::ui::Offscreen,
    size: (u32, u32),
    frames: u32,
}

impl Hud {
    pub(super) fn start(ctx: &GpuContext, world: &World, args: &Args, w: u32, h: u32) -> Result<Self> {
        let paths = eo_data::DataPaths::discover()?;
        let land = eo_data::LandCover::load(&paths).ok();
        let tunnels = args.structures.is_some_and(|o| o.tunnels);
        let mut ui = crate::ui::make_ui(ctx, &world.city, land.as_ref(), &paths, None, tunnels);
        ui.set_map_places(crate::map_pois::places_for_run(world, args));
        ui.capture_startup();
        ui.set_screen(Screen::Hud);
        ui.settings.player = Default::default();
        ui.set_context_hud(args.game.context_hud);
        crate::game_lane::apply_play_hud(&mut ui, args.game.play_hud);
        ui.set_screen_age(0.0);
        let off = crate::ui::offscreen(ctx, w, h, false);
        Ok(Self { ui, off, size: (w, h), frames: 0 })
    }

    pub(super) fn interaction_key(&self) -> &'static str {
        self.ui.settings.player.interaction_key()
    }

    /// `rgba` (the frame) with the HUD over it, for a player at `at` (x, z) heading `heading`
    /// (compass rad) at `hour`, driving at `kmh` or on foot.
    pub(super) fn over(&mut self, ctx: &GpuContext, rgba: &[u8], at: [f64; 2], heading: f64, hour: f64, kmh: Option<f64>, first_person: bool, selection: Option<&crate::interaction::Selection>) -> Result<Vec<u8>> {
        let (w, h) = self.size;
        anyhow::ensure!(rgba.len() == (w * h * 4) as usize, "hud: the frame is not {w}x{h} RGBA");
        ctx.queue.write_texture(
            self.off.color.as_image_copy(),
            rgba,
            wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(w * 4), rows_per_image: Some(h) },
            wgpu::Extent3d { width: w, height: h, depth_or_array_layers: 1 },
        );
        let mode = clip_mode(kmh, first_person);
        self.ui.hud = HudState { player: at.map(|v| v as f32), heading: heading as f32, hour: hour as f32, mode, ..HudState::default() };
        if let Some(selected) = selection {
            selected.clone().apply(&mut self.ui.hud);
        }
        // the clip's own time, past the HUD's arrival
        let time = 100.0 + f64::from(self.frames) / 30.0;
        let warm = if self.frames == 0 { 4 } else { 1 };
        for k in 0..warm {
            self.ui.set_time(time - f64::from(warm - 1 - k) / 60.0);
            let mut enc = ctx.device.create_command_encoder(&Default::default());
            self.ui.prepare(&ctx.device, &ctx.queue, &mut enc, w, h, &Input::default());
            if k + 1 == warm {
                self.ui.draw(&ctx.device, &mut enc, &self.off.ui, self.off.ui_format, None);
            }
            ctx.queue.submit([enc.finish()]);
        }
        self.frames += 1;
        crate::bench::read_color(ctx, &self.off.color).context("hud: reading the frame back")
    }
}
