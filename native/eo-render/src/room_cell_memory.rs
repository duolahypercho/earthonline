//! `--room-cell-memory` (off; on with `--interior-light`; lab toggle `room_cell_memory`, read when
//! the passes are built; works on `--room-bounce-mean`): a room's hit cells hold the most samples
//! their count can, and take them in successive frames.
//!
//! A cell took 24 samples in successive frames and then one in 8 frames toward 64, so a still of
//! 45 frames held some 27 of 4 rays: for a bright place that fills a sixteenth of what the cell
//! sees (a sun patch) its mean is off by a third, each cell its own way, and no screen history
//! can average a cell that stays. With the switch a cell takes every frame until it holds 120
//! samples (the later ones keep weighing more, so its memory is some 480 frames once full), and
//! starts again where `--light-by-cause` says its light changed. More rays in the first two
//! seconds after a room comes into view; not measured.
pub const SWITCHES: [&str; 2] = ["--room-cell-memory", "--no-room-cell-memory"];
const TOGGLE: &str = "room_cell_memory";
/// The most a room's cell can count (room_bounce_mean.rs `MOST`).
pub const KEEP: u32 = 120;

pub fn accepts(arg: &str) -> bool {
    SWITCHES.contains(&arg)
}

#[cfg(test)]
thread_local! { static FORCED: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) }; }

/// (tests) The switch for this thread alone, inside `body`.
#[cfg(test)]
pub(crate) fn with<R>(on: bool, body: impl FnOnce() -> R) -> R {
    struct Restore(Option<bool>);
    impl Drop for Restore {
        fn drop(&mut self) {
            FORCED.set(self.0);
        }
    }
    let _restore = Restore(FORCED.replace(Some(on)));
    body()
}

pub fn on() -> bool {
    #[cfg(test)]
    if let Some(on) = FORCED.get() {
        return on;
    }
    let asked = crate::room_base::part(crate::rt_gi::process_args(), SWITCHES[0], SWITCHES[1]);
    crate::lab::toggle_bool(TOGGLE, asked)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn room_cell_memory_is_off_until_named_and_fits_the_cells_count() {
        assert!(SWITCHES.iter().all(|s| accepts(s)) && !accepts("--room-cell"));
        // room_bounce_mean.rs counts a room's samples from 100 up, under the cells' marks at 254
        assert!(KEEP <= 120);
    }
}
