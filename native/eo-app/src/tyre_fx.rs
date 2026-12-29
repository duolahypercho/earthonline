//! (`--car-tyre-fx`) Once a frame: what the driven car's tyres did (eo-player tyre_marks.rs)
//! handed to the renderer (eo-render tyre_fx.rs). Marks fade out over [`MARK_S`]; puffs rise,
//! spread and thin over their life. A damaged engine's steam (eo-player steam.rs, behind
//! `--crash-drive`) goes into the same puffs.

use eo_player::steam::{self, Steam};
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
    steam: Steam,
}

static STATE: Mutex<Option<State>> = Mutex::new(None);

pub(crate) fn frame(ctx: &eo_render::GpuContext, renderer: &eo_render::Renderer, player: &Player, world: &CollisionWorld, wetness: f64, dt: f32) {
    let mut state = STATE.lock().unwrap_or_else(|e| e.into_inner());
    let tyres = eo_data::drive_next::on("car-tyre-fx");
    // (a car has a crash record only under `--crash-drive`)
    let steams = player.vehicles.iter().any(|v| v.crash().is_some_and(|c| steam::engine_fault(c.power)));
    if !tyres && !steams && state.as_ref().is_none_or(|s| s.steam.puffs().is_empty()) {
        if state.take().is_some() {
            renderer.set_tyre_fx(ctx, &[], &[]);
        }
        return;
    }
    let state = state.get_or_insert_default();
    let dt = f64::from(dt).clamp(0.0, 0.1);
    match player.mode {
        Mode::Driving(i) if tyres => state.marks.step(world, i, &player.vehicles[i], wetness, dt),
        _ => state.marks.settle(dt),
    }
    for (i, v) in player.vehicles.iter().enumerate() {
        let Some(crash) = v.crash() else { continue };
        let rot = v.pose(world).1;
        let source = steam::Source { place: v.datum(world), rot, size: [v.spec.width, v.spec.height, v.spec.length], vel: rot * glam::DVec3::Z * v.forward_speed(world), power: crash.power };
        state.steam.emit(i, &source, dt);
    }
    let [x, z] = player.weather.effective_wind();
    state.steam.step(glam::DVec3::new(x, 0.0, z), dt);
    state.mark_out.clear();
    state.mark_out.extend(state.marks.marks().iter().filter_map(|m| {
        let age = state.marks.clock_s() - m.born_s;
        let dark = m.dark * ((MARK_S - age as f32) / (0.5 * MARK_S)).clamp(0.0, 1.0);
        let v = |p: glam::DVec3, w: f32| { let p = p.as_vec3(); [p.x, p.y, p.z, w] };
        (dark > 0.0).then(|| Mark { from_hw: v(m.from, 0.5 * m.width_m), to_dark: v(m.to, dark), normal: v(m.normal, 0.0) })
    }));
    state.puff_out.clear();
    // the steam first: the pool cuts what is past its end
    state.puff_out.extend(state.steam.puffs().iter().map(|p| {
        let t = (p.age_s / steam::PUFF_S) as f32;
        let at = p.at.as_vec3();
        let c = 0.75 - 0.53 * p.grey as f32;
        Puff {
            at_radius: [at.x, at.y, at.z, 0.07 + 0.5 * t],
            albedo_alpha: [c, c, c * 1.02, 0.34 * (1.0 - t) * (8.0 * t).min(1.0)],
            ground: [at.y - 10.0, 0.0, 0.0, 0.0],
        }
    }));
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
