//! (`--car-glass-master`, CM5 of Docs/CAR-MATERIALS-PLAN.md) The windows' glass by
//! position and body type, on CM1's frame of six vehicle bodies (car_split.rs `shot`: HDR
//! target, 13 h and 21.5 h, the lamps lit by night), through the cars' own module and the
//! mixed one. Needs a GPU and the agent library.
//!
//! Off, the shader is its text without the switch's blocks (eo-render agents.rs test
//! `the_car_glass_compiles_in_and_out`), which is the text the step started from
//! (cm5/tools/off_text.py); what is left is the glass frames' binding (21), bound with
//! `--car-materials`: here the frames with and without it are the same bytes.

use super::car_split::{HOURS, ONE, differing, shot};
use eo_render::{GpuContext, GpuOptions};

fn gpu() -> GpuContext {
    let opts = GpuOptions::default();
    GpuContext::new(GpuContext::create_instance(&opts), None, opts).expect("a GPU adapter is required")
}

fn module(car_finish: bool) -> &'static str {
    if car_finish { "cars-module" } else { "mixed-module" }
}

/// Off: the frames with the glass frames bound are the bytes drawn without them (one
/// build drawing the same bytes twice is car_records.rs's).
#[test]
fn car_glass_off_draws_the_frames_drawn_before_it() {
    let _one = ONE.lock().unwrap_or_else(|e| e.into_inner());
    let ctx = gpu();
    assert!(!eo_render::agents::car_glass_master(), "off by default");
    for car_finish in [true, false] {
        eo_render::agents::set_car_glass_frames(false);
        let (before, _) = shot(&ctx, car_finish, false);
        eo_render::agents::set_car_glass_frames(true);
        let (off, ms) = shot(&ctx, car_finish, false);
        for (n, hour) in HOURS.iter().enumerate() {
            let name = format!("{}-{hour}h", module(car_finish));
            let differ = differing(&before[n], &off[n]);
            eprintln!("car glass off, {name}: {} of {} pixels differ from the frame without the glass frames bound (attach {ms:.0} ms)", differ.len(), off[n].len() / 8);
            for (x, y, a, b, ulp) in differ.iter().take(12) {
                eprintln!("  ({x}, {y}): {a:?} -> {b:?} ({ulp} f16 steps)");
            }
            assert!(differ.is_empty(), "{name}: off, the frame as before");
        }
    }
}

/// On: every module's pipelines compile with no validation or internal error (`shot`
/// panics on one) and the windows change the frame by day and by night.
#[test]
fn car_glass_on_reaches_the_frame() {
    let _one = ONE.lock().unwrap_or_else(|e| e.into_inner());
    let ctx = gpu();
    for car_finish in [true, false] {
        let (off, _) = shot(&ctx, car_finish, false);
        eo_render::agents::set_car_glass_master(true);
        let on = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| shot(&ctx, car_finish, false)));
        eo_render::agents::set_car_glass_master(false);
        let (on, ms) = on.unwrap_or_else(|e| std::panic::resume_unwind(e));
        for (n, hour) in HOURS.iter().enumerate() {
            let name = format!("{}-{hour}h", module(car_finish));
            let moved = differing(&off[n], &on[n]).len();
            eprintln!("car glass on, {name}: {moved} of {} pixels differ from off (attach {ms:.0} ms)", on[n].len() / 8);
            assert!(moved > 0, "{name}: the glass reaches the frame");
        }
    }
}
