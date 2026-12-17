//! (CM2 of Docs/CAR-MATERIALS-PLAN.md) The cars drawn from their records
//! (eo-agents data/car-finishes.json) are the cars drawn before them: CM1's frame of
//! six vehicle bodies (car_split.rs `shot`: HDR target, 13 h and 21.5 h, the lamps
//! lit by night), through the cars' own module and the mixed one. Needs a GPU and the
//! agent library.
//!
//! Before and after: `EO_CAR_FRAMES_SAVE=<dir>` writes the frames, and
//! `EO_CAR_FRAMES_BEFORE=<dir>` compares them byte for byte with frames saved by
//! another build (CM2 saved the compiled table's at 9d045aa45 and compared the
//! records' with them).

use super::car_split::{HOURS, ONE, differing, shot};
use eo_render::{GpuContext, GpuOptions};

fn gpu() -> GpuContext {
    let opts = GpuOptions::default();
    GpuContext::new(GpuContext::create_instance(&opts), None, opts).expect("a GPU adapter is required")
}

fn module(car_finish: bool) -> &'static str {
    if car_finish { "cars-module" } else { "mixed-module" }
}

/// Each module's frames: the same bytes twice, and, given a saved set, the saved bytes.
#[test]
fn car_records_draw_the_frames_drawn_before_them() {
    let _one = ONE.lock().unwrap_or_else(|e| e.into_inner());
    let ctx = gpu();
    for car_finish in [true, false] {
        let (now, ms) = shot(&ctx, car_finish, false);
        let (again, _) = shot(&ctx, car_finish, false);
        for (n, hour) in HOURS.iter().enumerate() {
            let name = format!("{}-{hour}h.hdr", module(car_finish));
            assert!(differing(&now[n], &again[n]).is_empty(), "{name}: one build draws the same bytes twice");
            if let Ok(dir) = std::env::var("EO_CAR_FRAMES_SAVE") {
                std::fs::create_dir_all(&dir).unwrap();
                std::fs::write(std::path::Path::new(&dir).join(&name), &now[n]).unwrap();
            }
            match std::env::var("EO_CAR_FRAMES_BEFORE") {
                Ok(dir) => {
                    let before = std::fs::read(std::path::Path::new(&dir).join(&name)).unwrap_or_else(|e| panic!("{dir}/{name}: {e}"));
                    let differ = differing(&before, &now[n]);
                    eprintln!("car records, {name}: {} of {} pixels differ from the saved frame (attach {ms:.0} ms)", differ.len(), now[n].len() / 8);
                    for (x, y, a, b, ulp) in differ.iter().take(12) {
                        eprintln!("  ({x}, {y}): {a:?} -> {b:?} ({ulp} f16 steps)");
                    }
                    assert!(differ.is_empty(), "{name}: the records draw the bytes drawn before them");
                }
                Err(_) => eprintln!("car records, {name}: drawn twice the same (attach {ms:.0} ms); no saved frames to compare (EO_CAR_FRAMES_BEFORE)"),
            }
        }
    }
}

/// The records reach the frame: a new car's lacquer roughness changed in the table
/// (eo-agents `records::reload`, as the live editor does) moves the cars' pixels, and
/// the table put back draws the first bytes again.
#[test]
fn car_records_reach_the_frame() {
    let _one = ONE.lock().unwrap_or_else(|e| e.into_inner());
    let ctx = gpu();
    let records = eo_agents::automotive::records::current();
    let text = records.text.clone();
    let from = r#""value": 0.04, "wgsl": "AG_CAR_COAT_NEW""#;
    assert_eq!(text.matches(from).count(), 1);
    let (first, _) = shot(&ctx, true, false);
    eo_agents::automotive::records::reload(&text.replacen(from, r#""value": 0.2, "wgsl": "AG_CAR_COAT_NEW""#, 1)).unwrap();
    let (rough, _) = shot(&ctx, true, false);
    eo_agents::automotive::records::reload(&text).unwrap();
    let (back, _) = shot(&ctx, true, false);
    for (n, hour) in HOURS.iter().enumerate() {
        let moved = differing(&first[n], &rough[n]).len();
        eprintln!("car records, {hour} h: a lacquer roughness of 0.2 for 0.04 moves {moved} of {} pixels", first[n].len() / 8);
        assert!(moved > 0 || n > 0, "{hour} h: the record's constant reaches the frame (by day, in the sun's highlight)");
        assert!(differing(&first[n], &back[n]).is_empty(), "{hour} h: the table put back draws the same bytes");
    }
}
