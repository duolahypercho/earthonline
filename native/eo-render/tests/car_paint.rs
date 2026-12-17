//! (`--car-paint-master`, CM4 of Docs/CAR-MATERIALS-PLAN.md) The layered paint on the
//! GPU: CM1's frame of six vehicle bodies (car_split.rs `shot`: HDR target, 13 h and
//! 21.5 h, the lamps lit by night), through the cars' own module and the mixed one.
//! With the switch every car pipeline compiles (no validation or internal error) and
//! the paint's code reaches the frame; without it the frames are the bytes drawn before
//! (the WGSL is the same text: car-materials-evidence/cm4/tools/car_paint_sf.py), and
//! `EO_CAR_PAINT_FRAMES_SAVE=<dir>` / `EO_CAR_PAINT_FRAMES_BEFORE=<dir>` save and compare
//! them with another build's. Needs a GPU and the agent library.

use super::car_split::{HOURS, ONE, differing, shot};
use eo_render::{GpuContext, GpuOptions};

fn gpu() -> GpuContext {
    let opts = GpuOptions::default();
    GpuContext::new(GpuContext::create_instance(&opts), None, opts).expect("a GPU adapter is required")
}

fn module(car_finish: bool) -> &'static str {
    if car_finish { "cars-module" } else { "mixed-module" }
}

/// The frames with the switch `on` (set for the pipelines' build, then put back).
fn painted(ctx: &GpuContext, car_finish: bool, on: bool) -> (Vec<Vec<u8>>, f64) {
    eo_render::agents::set_car_paint_master(on);
    let out = shot(ctx, car_finish, false);
    eo_render::agents::set_car_paint_master(false);
    out
}

fn f16(b: [u8; 2]) -> f32 {
    let h = u16::from_le_bytes(b);
    let s = if h >> 15 != 0 { -1.0 } else { 1.0 };
    let e = ((h >> 10) & 31) as i32;
    let m = (h & 1023) as f32;
    if e == 31 {
        return f32::NAN;
    }
    s * if e == 0 { m * 2f32.powi(-24) } else { (1.0 + m / 1024.0) * 2f32.powi(e - 15) }
}

/// The mean of each channel over the frame (f16 HDR), for the report.
fn mean(frame: &[u8]) -> [f32; 3] {
    let mut s = [0.0f64; 3];
    let n = frame.len() / 8;
    for p in frame.chunks(8) {
        for (k, v) in s.iter_mut().enumerate() {
            *v += f64::from(f16([p[2 * k], p[2 * k + 1]]));
        }
    }
    s.map(|v| (v / n as f64) as f32)
}

/// The cars' own module (`--car-finish`, the play look's).
#[test]
fn car_paint_master_in_the_cars_module() {
    compiles_and_reaches_the_frame_off_keeps_it(true);
}

/// The mixed module (the cars and the people in one, without `--car-finish`).
#[test]
fn car_paint_master_in_the_mixed_module() {
    compiles_and_reaches_the_frame_off_keeps_it(false);
}

/// Off: given saved frames, the saved bytes (one build drawing the same bytes twice is
/// car_records.rs's). On: the cars' pipelines compile and the paint moves pixels,
/// every one finite.
fn compiles_and_reaches_the_frame_off_keeps_it(car_finish: bool) {
    let _one = ONE.lock().unwrap_or_else(|e| e.into_inner());
    let ctx = gpu();
    {
        let (off, ms_off) = painted(&ctx, car_finish, false);
        let (on, ms_on) = painted(&ctx, car_finish, true);
        for (n, hour) in HOURS.iter().enumerate() {
            let name = format!("{}-{hour}h.hdr", module(car_finish));
            if let Ok(dir) = std::env::var("EO_CAR_PAINT_FRAMES_SAVE") {
                std::fs::create_dir_all(&dir).unwrap();
                std::fs::write(std::path::Path::new(&dir).join(&name), &off[n]).unwrap();
                std::fs::write(std::path::Path::new(&dir).join(format!("on-{name}")), &on[n]).unwrap();
            }
            if let Ok(dir) = std::env::var("EO_CAR_PAINT_FRAMES_BEFORE") {
                let before = std::fs::read(std::path::Path::new(&dir).join(&name)).unwrap_or_else(|e| panic!("{dir}/{name}: {e}"));
                let differ = differing(&before, &off[n]);
                eprintln!("car paint off, {name}: {} of {} pixels differ from the saved frame", differ.len(), off[n].len() / 8);
                assert!(differ.is_empty(), "{name}: without the switch the bytes drawn before");
            }
            let moved = differing(&off[n], &on[n]);
            let finite = on[n].chunks(2).all(|h| f16([h[0], h[1]]).is_finite());
            eprintln!(
                "car paint, {name}: the switch moves {} of {} pixels; frame mean {:?} off, {:?} on; attach {ms_off:.0} ms off, {ms_on:.0} ms on",
                moved.len(),
                on[n].len() / 8,
                mean(&off[n]),
                mean(&on[n])
            );
            assert!(finite, "{name}: every pixel finite with the switch");
            assert!(!moved.is_empty(), "{name}: the paint's code reaches the frame");
        }
    }
}
