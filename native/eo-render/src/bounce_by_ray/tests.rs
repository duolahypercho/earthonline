use super::*;

#[test]
fn bounce_by_ray_is_off_until_named() {
    let [on, off] = SWITCHES;
    assert!(!requested(["--lumen"].iter()));
    assert!(requested([off, on].iter()));
    assert!(!requested([on, off].iter()));
}

/// A closed room on the processor: every cell emits 1 and its one ray reads another cell's
/// mean, as `br_incoming` and `lh_learn` do (8 samples in the mean, a sample a frame for the
/// first 8 and one in 8 frames after). The mean of the room after each of `frames`.
fn closed_room(albedo: f64, frames: u32) -> Vec<f64> {
    const CELLS: usize = 4096;
    let mut light = vec![0.0f64; CELLS];
    let mut held = vec![(0u32, 0u32); CELLS];
    let mut seed = 0x9e37_79b9u32;
    let mut pick = || {
        seed ^= seed << 13;
        seed ^= seed >> 17;
        seed ^= seed << 5;
        seed as usize % CELLS
    };
    (1..=frames)
        .map(|frame| {
            for cell in 0..CELLS {
                let (seen, at) = held[cell];
                if seen != 0 && frame - at < if seen < 8 { 1 } else { 8 } {
                    continue;
                }
                // a cell not yet lit is not there to be read: that hit has its emission alone
                let other = pick();
                let incoming = if held[other].0 == 0 { 1.0 } else { light[other] };
                let sample = 1.0 + albedo * incoming;
                let seen = (seen + 1).min(8);
                light[cell] += (sample - light[cell]) / f64::from(seen);
                held[cell] = (seen, frame);
            }
            light.iter().sum::<f64>() / CELLS as f64
        })
        .collect()
}

/// A cell that reads cells that read it must not gain light: the room's mean stays below what
/// its emission and albedo allow, and rises toward it.
#[test]
fn bounce_by_ray_closed_room_gains_no_light() {
    for albedo in [0.5, 0.8, 0.92] {
        let room = closed_room(albedo, 2400);
        let limit = 1.0 / (1.0 - albedo);
        assert!(room.iter().all(|&m| m <= limit * 1.001), "albedo {albedo}");
        eprintln!("closed room, albedo {albedo}: {:.2} after 60 frames, {:.2} after 600, {:.2} after 2400, of {limit:.2}",
            room[59], room[599], room[2399]);
        assert!(room[599] >= room[59] && room[2399] >= room[599] - 0.01 * limit);
        assert!(room[2399] > 0.9 * limit, "albedo {albedo}: {}", room[2399]);
    }
}
