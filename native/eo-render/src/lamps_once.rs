//! `--listed-lamps-once` (lab toggle `listed_lamps_once`): a glowing face on which a lamp of
//! the lamp list lies is dark to every ray that gathers light, since that lamp already lights
//! the scene. To the eye and to mirrors it glows as before (rt_scene.wgsl `rt_own_light`,
//! the material flag `F_LISTED_LAMP`). Which faces those are is read from the geometry and
//! the list, not from names: a face is listed where a lamp's tube passes within `REACH_M`
//! of its middle.
use glam::Vec3;
use std::sync::OnceLock;

pub const SWITCHES: [&str; 2] = ["--listed-lamps-once", "--no-listed-lamps-once"];
/// How far a face's middle may lie from a lamp's tube and be that lamp's face.
pub const REACH_M: f32 = 0.3;

pub fn accepts(arg: &str) -> bool {
    SWITCHES.contains(&arg)
}

fn requested<S: AsRef<str>>(args: impl Iterator<Item = S>) -> bool {
    args.filter(|a| accepts(a.as_ref())).last().is_some_and(|a| a.as_ref() == SWITCHES[0])
}

/// The launch names it: loaders mark their listed faces.
pub fn launched() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| requested(std::env::args()))
}

/// Marked faces are dark to gathering rays this frame.
pub(crate) fn active() -> bool {
    launched() && crate::lab::toggle_bool("listed_lamps_once", true)
}

/// A lamp of the list as a tube: its middle, the unit axis it lies along and half its length.
#[derive(Clone, Copy, Debug)]
pub struct Tube {
    pub middle: Vec3,
    pub axis: Vec3,
    pub half_len: f32,
}

impl Tube {
    fn distance(&self, p: Vec3) -> f32 {
        let v = p - self.middle;
        (v - self.axis * v.dot(self.axis).clamp(-self.half_len, self.half_len)).length()
    }
}

/// Whether a lamp of `lamps` lies on a face whose middle is `p`.
pub fn on_a_lamp(p: Vec3, lamps: &[Tube]) -> bool {
    lamps.iter().any(|l| l.distance(p) <= REACH_M)
}

/// Puts the listed triangles of one part's `indices` first, each in the order it was, and
/// says how many indices they are.
pub fn listed_first(indices: &mut [u32], position: impl Fn(u32) -> Vec3, lamps: &[Tube]) -> usize {
    let mut listed = Vec::new();
    let mut other = Vec::new();
    for t in indices.chunks_exact(3) {
        let middle = (position(t[0]) + position(t[1]) + position(t[2])) / 3.0;
        if on_a_lamp(middle, lamps) { &mut listed } else { &mut other }.extend_from_slice(t);
    }
    let n = listed.len();
    listed.extend(other);
    indices[..listed.len()].copy_from_slice(&listed);
    n
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn listed_lamps_once_is_off_until_named() {
        let [on, off] = SWITCHES;
        assert!(!requested(["--lumen"].iter()));
        assert!(requested([off, on].iter()));
        assert!(!requested([on, off].iter()));
    }

    /// A face under a tube is listed, a sign a metre off it is not, and the listed come first.
    #[test]
    fn listed_lamps_once_marks_the_faces_on_a_tube_and_leaves_a_sign() {
        let tube = [Tube { middle: Vec3::new(0., 3., 0.), axis: Vec3::X, half_len: 1.5 }];
        // a sign's triangle, then one under the tube near its end
        let v = [
            Vec3::new(0., 2., 1.), Vec3::new(0.5, 2., 1.), Vec3::new(0., 1.6, 1.),
            Vec3::new(1.2, 2.9, 0.), Vec3::new(1.4, 2.9, 0.1), Vec3::new(1.4, 2.9, -0.1),
        ];
        let mut ix = [0, 1, 2, 3, 4, 5];
        assert_eq!(listed_first(&mut ix, |i| v[i as usize], &tube), 3);
        assert_eq!(ix, [3, 4, 5, 0, 1, 2]);
        assert!(!on_a_lamp(Vec3::new(3., 3., 0.), &tube), "past the tube's end");
    }

    /// What a gathering ray gets from a face: nothing from a listed one with the switch, so
    /// what reaches a point is its lamp's light alone; a sign keeps its light; a mirror sees
    /// both.
    #[test]
    fn listed_lamps_once_face_is_dark_to_gathering_rays_alone() {
        let scene = crate::wgsl!("rt_scene.wgsl");
        let from = scene.find("fn rt_own_light(").expect("rt_own_light");
        let own = &scene[from..from + scene[from..].find("\n}").unwrap() + 2];
        for mirror in [false, true] {
            let probe = format!(
                "const RT_F_TRUE_NITS: u32 = 33554432u;
const RT_F_LISTED_LAMP: u32 = 2147483648u;
const RT_LAMP_FACES: bool = {mirror};
struct RtMat {{ emissive: vec4f, flags: u32 }}
struct Water {{ lamps: vec4f }}
var<private> rt_water: Water;
{own}
@group(0) @binding(0) var<storage, read_write> results: array<vec4f>;
@compute @workgroup_size(1)
fn furnace(@builtin(global_invocation_id) id: vec3u) {{
    rt_water.lamps = vec4f(1., f32(id.y), 0., 0.);
    let m = RtMat(vec4f(32.), select(0u, RT_F_LISTED_LAMP, id.x == 1u));
    let i = (id.y * 4u + id.x) * 2u;
    results[i] = vec4f(rt_own_light(m), 1.);
    results[i + 1u] = vec4f(0.);
}}
"
            );
            let Some(rows) = crate::metal_energy_tests::read_grid(probe, 4, 2) else { return };
            for (i, row) in rows.iter().enumerate() {
                let (listed, once) = (i % 4 == 1, i / 4 == 1);
                let want = if listed && once && !mirror { 0.0 } else { 32.0 };
                assert_eq!(row[0], want, "mirror={mirror} listed={listed} once={once}");
            }
        }
    }
}
