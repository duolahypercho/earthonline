//! `--room-bounce-mean` (off; lab toggles `room_bounce_mean`, `room_bounce_rays`): the light
//! of a hit cell in a room is the mean of more bounce rays.
//!
//! A cell of the hit cache holds a running mean of 8 samples, each with one bounce ray
//! (`--bounce-by-ray`). Under the open sky most of those rays find light. In a room the light
//! comes through a window that fills a tenth of what a wall sees, or less: among 8 rays none,
//! one or two meet it, and neighbouring cells differ by about their own light. The gather
//! shows that as faint dots and pale squares on plain walls, other ones each time.
//!
//! With the switch a cell whose hit lies in an interior volume holds `KEEP` samples of `RAYS`
//! bounce rays each, the first 24 of them in successive frames, the later ones weighing more. On
//! the processor, in a closed room whose window is a sixteenth of what a cell sees, neighbours
//! then differ by 11 % where they differed by 46 %, and the room is at 96 % of its light after
//! 30 frames. A lamp that is switched
//! still starts the mean again (`--light-by-cause`). Cells outside the volumes are lit as
//! before, by the same rays. Without `--bounce-by-ray` only the mean is longer.

pub const SWITCHES: [&str; 2] = ["--room-bounce-mean", "--no-room-bounce-mean"];
const KEEP: u32 = 64;
const RAYS: u32 = 4;
/// `ROOM` + the samples fit under the cells' marks (hit_cache.wgsl `LH_WATER`, 254).
const MOST: u32 = 120;

pub fn accepts(arg: &str) -> bool {
    SWITCHES.contains(&arg)
}

#[cfg(test)]
fn requested<S: AsRef<str>>(args: impl Iterator<Item = S>) -> bool {
    args.filter(|a| accepts(a.as_ref())).last().is_some_and(|a| a.as_ref() == SWITCHES[0])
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

fn asked() -> bool {
    #[cfg(test)]
    if let Some(on) = FORCED.get() {
        return on;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| crate::room_base::part(crate::rt_gi::process_args(), SWITCHES[0], SWITCHES[1]))
}

fn built() -> bool {
    #[cfg(test)]
    if let Some(on) = FORCED.get() {
        return on;
    }
    asked() || crate::lab::enabled()
}

/// The samples a room's cell holds and the rays of each; 0 samples: as without the switch.
pub fn sizes() -> (u32, u32) {
    if !built() {
        return (0, 1);
    }
    let keep = crate::lab::toggle_u32("room_bounce_mean", if asked() { KEEP } else { 0 }).min(MOST);
    let keep = if keep > 0 && crate::room_cell_memory::on() { crate::room_cell_memory::KEEP.min(MOST) } else { keep };
    (keep, crate::lab::toggle_u32("room_bounce_rays", RAYS).clamp(1, 8))
}

/// What the card reads from `RtWaterParams::lamps[3]` (its low 12 bits; room_light_frames.rs has the next).
pub(crate) fn card_word() -> u32 {
    match sizes() {
        (0, _) => 0,
        (keep, rays) => keep | rays << 8,
    }
}

fn applies() -> bool {
    built() && crate::look::shader_features().interior_volumes_active()
}

fn swap(s: &mut String, at: &str, to: &str) {
    assert_eq!(s.matches(at).count(), 1, "--room-bounce-mean: missing or ambiguous `{at}`");
    *s = s.replacen(at, to, 1);
}

/// A room's cell counts its samples from `RBM_ROOM` up, so whoever reads the count knows it.
const COMMON: &str = "
// (`--room-bounce-mean`; room_bounce_mean.rs)
const RBM_ROOM: u32 = 100u;
const RBM_QUICK: u32 = 24u;
fn rbm_keep() -> u32 { return u32(rt_water.lamps.w + .5) & 255u; }
";
const PACE: &str = "    return age >= select(LH_REST, 1u, seen < LH_QUICK);\n";

/// `COMMON`, with `--room-cell-memory` every one of a room cell's samples in successive frames.
fn common() -> String {
    if !crate::room_cell_memory::on() {
        return COMMON.to_owned();
    }
    COMMON.replace("const RBM_QUICK: u32 = 24u;", &format!("const RBM_QUICK: u32 = {}u;", crate::room_cell_memory::KEEP))
}

/// The kernels that find a ray's cell: how soon a room's cell asks for its next sample.
pub(crate) fn find(s: &mut String) {
    if !applies() {
        return;
    }
    swap(s, PACE, "    return age >= select(LH_REST, 1u, seen < LH_QUICK || (seen > RBM_ROOM && seen < RBM_ROOM + min(rbm_keep(), RBM_QUICK)));\n");
    s.push_str(&common());
}

const LEARN: &str = "    let seen = min((lh_cells[slot].state & 255u) + 1u, select(LH_KEEP, LH_KEEP_METAL, toward));\n";
const MEAN: &str = "        mean = was + (sample - was) / f32(seen);\n";
const STATE: &str = "select(select(seen, LH_VIEW, view), LH_WATER, water)";
const NUMBER: &str = "        number = select(LH_QUICK + lh_frame() / LH_REST, seen, seen < LH_QUICK);\n";
const DIRECTION: &str = "rt_cosine(n, rt_rand2(who, number, 0x6b1u))";

/// The kernel that lights the listed hits. `at`: the ray's index there.
pub(crate) fn light(s: &mut String, at: &str) {
    if !applies() {
        return;
    }
    let learn = format!("lh_learn({at}, h, l);");
    swap(s, &learn, &format!("rbm_at = o + lp_rays[{at}].dir.xyz * h.t + h.n * .004;\n            {learn}"));
    swap(s, LEARN, "    let held = lh_cells[slot].state & 255u;
    let room = rbm_here(rbm_at);
    let seen = select(min(held + 1u, select(LH_KEEP, LH_KEEP_METAL, toward)),
        min(select(held, held - RBM_ROOM, held > RBM_ROOM) + 1u, room), room != 0u);
");
    // Early samples saw neighbours that were not lit yet: the later ones count for more.
    let learned = s.find("fn lh_learn(").expect("the cells' learning");
    let mut rest = s.split_off(learned);
    swap(&mut rest, MEAN, "        mean = was + (sample - was) / select(f32(seen), .5 * f32(seen + 1u), room != 0u);\n");
    s.push_str(&rest);
    swap(s, STATE, "select(select(seen + select(0u, RBM_ROOM, room != 0u), LH_VIEW, view), LH_WATER, water)");
    s.push_str(&common());
    s.push_str("var<private> rbm_at: vec3f;
// The samples a cell at `p` holds; 0 outside the interior volumes.
fn rbm_here(p: vec3f) -> u32 {
    let keep = rbm_keep();
    if (keep == 0u || rt_iv_eval(p).seal_sky <= .05) { return 0u; }
    return keep;
}
");
    if !s.contains(DIRECTION) {
        return;
    }
    let call = format!("br_incoming({at}, rc_hit_p, h.n, h.t)");
    swap(s, &call, &format!("rbm_incoming({at}, rc_hit_p, h.n, h.t)"));
    swap(s, NUMBER, &format!("{NUMBER}        if (seen > RBM_ROOM) {{ number = select(RBM_QUICK + lh_frame() / LH_REST, seen - RBM_ROOM, seen - RBM_ROOM < RBM_QUICK); }}\n"));
    swap(s, DIRECTION, "rt_cosine(n, rt_rand2(who, number * rbm_rays + rbm_ray, 0x6b1u))");
    s.push_str("var<private> rbm_rays: u32 = 1u;
var<private> rbm_ray: u32 = 0u;
// `br_incoming`, in a room the mean of a few rays of the cell's sequence.
fn rbm_incoming(at: u32, p0: vec3f, n: vec3f, t0: f32) -> vec3f {
    if (rbm_here(p0 + n * .004) != 0u) { rbm_rays = clamp((u32(rt_water.lamps.w + .5) >> 8u) & 15u, 1u, 8u); }
    var sum = vec3f(0.);
    for (rbm_ray = 0u; rbm_ray < rbm_rays; rbm_ray++) { sum += br_incoming(at, p0, n, t0); }
    return sum / f32(rbm_rays);
}
");
}

#[cfg(test)]
mod tests {
    use super::*;

    // (the kernels' own test is lumen/hit_regions_tests.rs)
    #[test]
    fn room_bounce_mean_fits_the_cells_count_and_follows_the_last_switch() {
        // hit_cache.wgsl: 254 and 255 are marks
        assert!(COMMON.contains("const RBM_ROOM: u32 = 100u;") && 100 + MOST < 254 && KEEP <= MOST);
        // the card reads the word from a float
        assert_eq!((MOST | 8 << 8) as f32 as u32, MOST | 8 << 8);
        assert_eq!((with(false, card_word), with(true, card_word)), (0, KEEP | RAYS << 8));
        let ask = |args: &[&str]| requested(args.iter().copied());
        assert!(!ask(&[]) && ask(&["--room-bounce-mean"]) && !ask(&["--room-bounce-mean", "--no-room-bounce-mean"]));
        assert!(SWITCHES.iter().all(|s| accepts(s)) && !accepts("--room-bounce"));
    }
}
