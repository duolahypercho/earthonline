//! `--drawn-ground-plane` (off): the shaders' "ground here" from the drawn street, not the survey.
//!
//! `amb_plane(xz).z` is the survey on 8 m cells, 0.4 to 0.9 m under the drawn pavement at the foot
//! of walls. With the switch the plane texture is twice as tall: the upper half as it was (the
//! ambient volume was baked on the survey and keeps reading it), the lower half `(survey, drawn -
//! survey)` a cell, and every `amb_plane(..).z` in the city's shaders reads their sum
//! (`amb_ground_here`, one fetch as before). The difference is small, so a half float holds it to a
//! millimetre.
//!
//! A street tile's worker finds the drawn height at its cells' centres (`heights`); the values go
//! up when the tile is first shown and stay when it leaves: they belong to the city, not to what is
//! resident, so nothing pops back. Far cells never loaded keep the survey. A stepped street keeps
//! an error that 8 m cells cannot hold.
//!
//! Lab toggle `drawn_ground_plane` (0: every difference written as 0, the survey; needs the launch
//! switch, which builds the texture and the shaders).

use eo_street::mesh::TileMesh;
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

/// The drawn ground at the centre of each of a street tile's cells (rows along z), NaN where
/// neither the cell nor one near it has any: the highest near-level triangle of the tile's mesh
/// round the survey height `survey`.
pub fn heights(mesh: &TileMesh, key: (i32, i32), survey: impl Fn(f64, f64) -> f64) -> Box<[f32; CELLS * CELLS]> {
    let cell = crate::ambient_bake::PLANE_CELL_M;
    let origin = [key.0 as f64 * eo_street::STREET_TILE_M, key.1 as f64 * eo_street::STREET_TILE_M];
    let centre = |i: usize, j: usize| [origin[0] + (i as f64 + 0.5) * cell, origin[1] + (j as f64 + 0.5) * cell];
    let ground: Vec<f64> = (0..CELLS * CELLS).map(|k| { let c = centre(k % CELLS, k / CELLS); survey(c[0], c[1]) }).collect();
    let mut found = [f32::NAN; CELLS * CELLS];
    for tri in mesh.indices.chunks_exact(3) {
        let [a, b, c] = [0, 1, 2].map(|k| mesh.positions[tri[k] as usize].map(f64::from));
        let (u, v) = ([b[0] - a[0], b[1] - a[1], b[2] - a[2]], [c[0] - a[0], c[1] - a[1], c[2] - a[2]]);
        let n = [u[1] * v[2] - u[2] * v[1], u[2] * v[0] - u[0] * v[2], u[0] * v[1] - u[1] * v[0]];
        // walls and kerb faces are not ground
        if n[1] * n[1] < 0.49 * (n[0] * n[0] + n[1] * n[1] + n[2] * n[2]) {
            continue;
        }
        let det = u[0] * v[2] - v[0] * u[2];
        if det.abs() < 1e-12 {
            continue;
        }
        let span = |axis: usize, from: f64| {
            let lo = a[axis].min(b[axis]).min(c[axis]);
            let hi = a[axis].max(b[axis]).max(c[axis]);
            (((lo - from) / cell - 0.5).ceil().max(0.0) as usize)..(((hi - from) / cell - 0.5).floor() as isize + 1).clamp(0, CELLS as isize) as usize
        };
        for j in span(2, origin[1]) {
            for i in span(0, origin[0]) {
                let p = centre(i, j);
                let (dx, dz) = (p[0] - a[0], p[1] - a[2]);
                let (s, t) = ((dx * v[2] - v[0] * dz) / det, (u[0] * dz - dx * u[2]) / det);
                if s < -1e-6 || t < -1e-6 || s + t > 1.0 + 1e-6 {
                    continue;
                }
                let h = a[1] + s * u[1] + t * v[1];
                let k = j * CELLS + i;
                if h >= ground[k] - UNDER_M && h <= ground[k] + OVER_M && !(found[k] as f64 >= h) {
                    found[k] = h as f32;
                }
            }
        }
    }
    // the cells without one take the nearest's, as far over their own survey
    let mut out = Box::new(found);
    for k in 0..CELLS * CELLS {
        if !found[k].is_nan() {
            continue;
        }
        let (i, j) = ((k % CELLS) as i32, (k / CELLS) as i32);
        let near = (-NEAREST..=NEAREST).flat_map(|dj| (-NEAREST..=NEAREST).map(move |di| (di, dj)))
            .filter_map(|(di, dj)| {
                let (x, y) = (i + di, j + dj);
                let at = (0..CELLS as i32).contains(&x) && (0..CELLS as i32).contains(&y);
                let m = at.then(|| y as usize * CELLS + x as usize)?;
                (!found[m].is_nan()).then(|| (di * di + dj * dj, found[m] as f64 - ground[m]))
            })
            .min_by_key(|(d, _)| *d);
        if let Some((_, over)) = near {
            out[k] = (ground[k] + over) as f32;
        }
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
