//! (`--car-tyre-fx`) Once a frame: what the driven car's tyres did (eo-player tyre_marks.rs)
//! handed to the renderer (eo-render tyre_fx.rs). Marks fade out over [`MARK_S`]; puffs rise,
//! spread and thin over their life.

use eo_player::tyre_marks::{PUFF_S, PuffKind, TyreMarks};
use eo_player::{CollisionWorld, Mode, Player};
use eo_render::tyre_fx::{Mark, Puff};
use std::sync::Mutex;

/// A mark's life, s: it fades over the last half.
const MARK_S: f32 = 90.0;

#[derive(Default)]
struct State {
    marks: TyreMarks,
    mark_out: Vec<Mark>,
    puff_out: Vec<Puff>,
}

static STATE: Mutex<Option<State>> = Mutex::new(None);

pub(crate) fn frame(ctx: &eo_render::GpuContext, renderer: &eo_render::Renderer, player: &Player, world: &CollisionWorld, wetness: f64, dt: f32) {
    let mut state = STATE.lock().unwrap_or_else(|e| e.into_inner());
    if !eo_data::drive_next::on("car-tyre-fx") {
        if state.take().is_some() {
            renderer.set_tyre_fx(ctx, &[], &[]);
        }
        return;
    }
    let state = state.get_or_insert_default();
    let dt = f64::from(dt).clamp(0.0, 0.1);
    match player.mode {
        Mode::Driving(i) => state.marks.step(world, i, &player.vehicles[i], wetness, dt),
        _ => state.marks.settle(dt),
    }
    state.mark_out.clear();
    state.mark_out.extend(state.marks.marks().iter().filter_map(|m| {
        let age = state.marks.clock_s() - m.born_s;
        let dark = m.dark * ((MARK_S - age as f32) / (0.5 * MARK_S)).clamp(0.0, 1.0);
        let v = |p: glam::DVec3, w: f32| { let p = p.as_vec3(); [p.x, p.y, p.z, w] };
        (dark > 0.0).then(|| Mark { from_hw: v(m.from, 0.5 * m.width_m), to_dark: v(m.to, dark), normal: v(m.normal, 0.0) })
    }));
    state.puff_out.clear();
    state.puff_out.extend(state.marks.puffs().iter().filter(|p| p.age_s < PUFF_S).map(|p| {
        let t = p.age_s / PUFF_S;
        let at = p.at.as_vec3();
        let (albedo, opacity) = match p.kind {
            PuffKind::Smoke => ([0.62, 0.62, 0.63], 0.45),
            PuffKind::Dust => ([0.36, 0.28, 0.19], 0.35),
        };
        let radius = 0.18 + 0.9 * t;
        Puff {
            at_radius: [at.x, at.y + 0.12 + 0.7 * t, at.z, radius],
            albedo_alpha: [albedo[0], albedo[1], albedo[2], opacity * p.strength.max(0.3) * (1.0 - t)],
            ground: [at.y, 0.0, 0.0, 0.0],
        }
    }));
    renderer.set_tyre_fx(ctx, &state.mark_out, &state.puff_out);
}
