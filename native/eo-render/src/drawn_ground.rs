//! `--drawn-ground-plane` (off): the shaders' "ground here" from the drawn street, not the survey.
//!
//! `amb_plane(xz).z` is the survey on 8 m cells, 0.4 to 0.9 m under the drawn pavement at the foot
//! of walls. With the switch the plane texture is twice as tall: the upper half as it was (the
//! ambient volume was baked on the survey and keeps reading it), the lower half `(survey, drawn -
//! survey)` a cell, and every `amb_plane(..).z` in the city's shaders reads their sum
//! (`amb_ground_here`, one fetch as before). The difference is small, so a half float holds it to a
//! millimetre.
//!
//! A street tile's worker finds the paving at its cells' centres (`heights`); the values go
//! up when the tile is first shown and stay when it leaves: they belong to the city, not to what is
//! resident, so nothing pops back. Far cells never loaded keep the survey. A stepped street keeps
//! an error that 8 m cells cannot hold.
//!
//! Lab toggle `drawn_ground_plane` (0: every difference written as 0, the survey; needs the launch
//! switch, which builds the texture and the shaders).

use std::borrow::Cow;
use std::sync::LazyLock;

pub const SWITCHES: [&str; 2] = ["--drawn-ground-plane", "--no-drawn-ground-plane"];
const TOGGLE: &str = "drawn_ground_plane";

/// The plane's cells a street tile covers, a side.
pub const CELLS: usize = 16;
const _: () = assert!(CELLS as f64 * crate::ambient_bake::PLANE_CELL_M == eo_street::STREET_TILE_M);
/// A surface is ground between these heights of the survey there (decks and roofs are not).
const UNDER_M: f64 = 1.0;
const OVER_M: f64 = 2.5;
/// A cell with no paving at its centre (under a building) takes the nearest one's, this many cells away at most.
const NEAREST: i32 = 2;

pub fn accepts(arg: &str) -> bool {
    SWITCHES.contains(&arg)
}

pub(crate) fn launched_in(args: &[String]) -> bool {
    crate::facade::last_switch(args, SWITCHES[0], SWITCHES[1])
}

#[cfg(test)]
thread_local! { static FORCED: std::cell::Cell<bool> = const { std::cell::Cell::new(false) }; }

/// (tests) `body` with the switch.
#[cfg(test)]
pub(crate) fn with_on<R>(on: bool, body: impl FnOnce() -> R) -> R {
    struct Restore(bool);
    impl Drop for Restore {
        fn drop(&mut self) { FORCED.set(self.0); }
    }
    let _restore = Restore(FORCED.replace(on));
    body()
}

/// Whether the texture and the shaders are built for it.
pub(crate) fn on() -> bool {
    #[cfg(test)]
    { FORCED.get() }
    #[cfg(not(test))]
    {
        static ON: LazyLock<bool> = LazyLock::new(|| launched_in(crate::rt_gi::process_args()));
        *ON
    }
}

/// Whether the differences are written (else zeros).
pub(crate) fn drawn() -> bool {
    on() && crate::lab::toggle_bool(TOGGLE, true)
}

/// The drawn ground at the centre of each of a street tile's cells (rows along z): the highest
/// paving there round the survey height `survey`; where the centre has none (under a building),
/// the nearest cell's within `NEAREST`, as far over its own survey; past that the open ground.
/// `paved` gives every walkable street surface over a point (`StreetWorld::paved_heights`, which
/// also has what a neighbouring tile's mesh draws there), `open` the open ground.
pub fn heights(key: (i32, i32), survey: impl Fn(f64, f64) -> f64, paved: impl Fn(f64, f64) -> Vec<f64>, open: impl Fn(f64, f64) -> f64) -> Box<[f32; CELLS * CELLS]> {
    let cell = crate::ambient_bake::PLANE_CELL_M;
    let origin = [key.0 as f64 * eo_street::STREET_TILE_M, key.1 as f64 * eo_street::STREET_TILE_M];
    const SIDE: i32 = CELLS as i32 + 2 * NEAREST;
    let centre = |i: i32, j: i32| [origin[0] + (f64::from(i - NEAREST) + 0.5) * cell, origin[1] + (f64::from(j - NEAREST) + 0.5) * cell];
    // the paving over the survey at each centre of the tile and `NEAREST` cells round it
    let over: Vec<Option<f64>> = (0..SIDE * SIDE).map(|k| {
        let [x, z] = centre(k % SIDE, k / SIDE);
        let ground = survey(x, z);
        paved(x, z).into_iter().filter(|h| *h >= ground - UNDER_M && *h <= ground + OVER_M).max_by(f64::total_cmp).map(|h| h - ground)
    }).collect();
    let mut out = Box::new([f32::NAN; CELLS * CELLS]);
    for (k, value) in out.iter_mut().enumerate() {
        let (i, j) = ((k % CELLS) as i32 + NEAREST, (k / CELLS) as i32 + NEAREST);
        let near = (-NEAREST..=NEAREST).flat_map(|dj| (-NEAREST..=NEAREST).map(move |di| (di, dj)))
            .filter_map(|(di, dj)| over[((j + dj) * SIDE + i + di) as usize].map(|o| (di * di + dj * dj, o)))
            .min_by_key(|(d, _)| *d);
        let [x, z] = centre(i, j);
        *value = match near {
            Some((_, o)) => (survey(x, z) + o) as f32,
            None => open(x, z) as f32,
        };
    }
    out
}

/// `src` with every `amb_plane(..).z` reading the ground here; as it was without the switch.
pub(crate) fn readers(src: Cow<'_, str>) -> Cow<'_, str> {
    if !on() || !src.contains("amb_plane(") {
        return src;
    }
    let mut out = String::with_capacity(src.len());
    let mut rest: &str = &src;
    while let Some(at) = rest.find("amb_plane(") {
        let open = at + "amb_plane(".len();
        let mut depth = 1;
        let close = rest[open..].char_indices().find_map(|(i, c)| {
            depth += i32::from(c == '(') - i32::from(c == ')');
            (depth == 0).then_some(open + i)
        });
        match close {
            Some(close) if rest[close + 1..].starts_with(".z") && !rest[..at].ends_with("fn ") => {
                out.push_str(&rest[..at]);
                out.push_str("amb_ground_here(");
                out.push_str(&rest[open..=close]);
                rest = &rest[close + 3..];
            }
            _ => {
                out.push_str(&rest[..open]);
                rest = &rest[open..];
            }
        }
    }
    out.push_str(rest);
    Cow::Owned(out)
}

/// ambient.wgsl's part: `amb_plane` over the upper half, and the lower half's reader.
pub(crate) fn ambient(src: String) -> String {
    if !on() {
        return src;
    }
    const UV: &str = "let uv = clamp(t, vec2<f32>(0.5), vec2<f32>(n - 0.5)) / n;";
    assert_eq!(src.matches(UV).count(), 1, "amb_plane's uv");
    let mut s = src.replace(UV, "let uv = clamp(t, vec2<f32>(0.5), vec2<f32>(n - 0.5)) / vec2<f32>(n, n * 2.0);");
    s.push_str(
        "\n// (`--drawn-ground-plane`) the lower half: the survey and the drawn street's height over it\nfn amb_ground_here(xz: vec2<f32>) -> f32 {\n    let n = f32(AMB_PLANE_TEXELS);\n    let t = clamp((xz - look.lx[11].xy) / AMB_PLANE_CELL_M, vec2<f32>(0.5), vec2<f32>(n - 0.5));\n    let p = textureSampleLevel(lx_ambient_plane, lk_ao_samp, (t + vec2<f32>(0.0, n)) / vec2<f32>(n, n * 2.0), 0.0);\n    return p.x + p.y;\n}\n",
    );
    s
}

#[cfg(test)]
#[path = "drawn_ground_tests.rs"]
mod tests;
