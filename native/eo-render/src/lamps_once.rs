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

/// (`--lamps-once-mirrors`, part of the base; lab toggle `lamps_once_mirrors`) The same for the
/// reflections: off a rough surface a lamp's face is not seen (rt_scene.wgsl `rt_lamp_seen`).
pub const MIRROR_SWITCHES: [&str; 2] = ["--lamps-once-mirrors", "--no-lamps-once-mirrors"];

pub fn accepts(arg: &str) -> bool {
    SWITCHES.contains(&arg) || MIRROR_SWITCHES.contains(&arg)
}

/// The card's word: `value`, and a quarter more while the mirrors' rule is in force.
pub(crate) fn card_word() -> f32 {
    static ASKED: OnceLock<bool> = OnceLock::new();
    let asked = *ASKED.get_or_init(|| crate::room_base::part(&std::env::args().collect::<Vec<_>>(), MIRROR_SWITCHES[0], MIRROR_SWITCHES[1]));
    value() as f32 + if crate::lab::toggle_bool("lamps_once_mirrors", asked) { 0.25 } else { 0.0 }
}

fn requested<S: AsRef<str>>(args: impl Iterator<Item = S>) -> bool {
    args.filter(|a| accepts(a.as_ref())).last().is_some_and(|a| a.as_ref() == SWITCHES[0])
}

/// A glowing face of at least this radiance (scene units) is a lamp's: the station's tubes
/// are 28 to 32, the brightest sign, LED or glow that is no lamp is under 6.
pub const LAMP_RADIANCE: f32 = 10.0;
/// The longest straight run that one lamp stands for (the list's longest tube).
pub const RUN_M: f32 = 4.1;
/// The solid angle of a tube lamp's cone (sr): what turns a fixture's flux into intensity.
pub const TUBE_SR: f32 = 5.6;
/// A fixture's reach by its power: a lamp of the list's mean flux reaches this far.
pub const MEAN_REACH_M: f32 = 7.5;

/// The launch names it: loaders mark their listed faces.
pub fn launched() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    // (part of the interior base: a tube a ray meets by chance is a soft cloud on the floor)
    // (`--true-sources` too: a tube that shines must light the room)
    *ON.get_or_init(|| crate::true_sources::on() || crate::room_base::part(&std::env::args().collect::<Vec<_>>(), SWITCHES[0], SWITCHES[1]))
}

/// What is in force this frame: 0 as without; 1 the faces under a lamp of the list are dark
/// to gathering rays; 2 (the switch's own value) the faces that no lamp stands for are
/// lamps of the list too, and dark as well.
pub(crate) fn value() -> u32 {
    if !launched() {
        return 0;
    }
    crate::lab::toggle_u32("listed_lamps_once", 2).min(2)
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

/// A run of glowing faces that becomes a lamp of the list.
#[derive(Clone, Copy, Debug)]
pub struct Fixture {
    pub middle: Vec3,
    /// 0 along `across`, 1 upright, 2 along `back`.
    pub along: usize,
    pub half_len: f32,
    /// Where its faces look, by their light.
    pub dir: Vec3,
    /// Radiance x area x pi over its open faces.
    pub flux: f32,
}

impl Fixture {
    /// The reach of a fixture by its power, `mean` the flux of the list's mean lamp.
    pub fn reach(&self, mean: f32) -> f32 {
        (MEAN_REACH_M * (self.flux / mean.max(1e-3)).sqrt()).clamp(1.5, MEAN_REACH_M)
    }
}

const CELL_M: f32 = 0.5;

/// Every triangle of a scene in cells, for the short rays of `open`.
pub struct Surfaces {
    tris: Vec<[Vec3; 3]>,
    cells: std::collections::HashMap<[i32; 3], Vec<u32>>,
}

impl Surfaces {
    pub fn new(tris: impl Iterator<Item = [Vec3; 3]>) -> Self {
        let tris: Vec<_> = tris.collect();
        let mut cells = std::collections::HashMap::<[i32; 3], Vec<u32>>::new();
        for (i, t) in tris.iter().enumerate() {
            let lo = (t[0].min(t[1]).min(t[2]) / CELL_M).floor().as_ivec3();
            let hi = (t[0].max(t[1]).max(t[2]) / CELL_M).floor().as_ivec3();
            for x in lo.x..=hi.x {
                for y in lo.y..=hi.y {
                    for z in lo.z..=hi.z {
                        cells.entry([x, y, z]).or_default().push(i as u32);
                    }
                }
            }
        }
        Self { tris, cells }
    }

    fn blocked(&self, o: Vec3, d: Vec3, far: f32) -> bool {
        let lo = (o.min(o + d * far) / CELL_M).floor().as_ivec3();
        let hi = (o.max(o + d * far) / CELL_M).floor().as_ivec3();
        for x in lo.x..=hi.x {
            for y in lo.y..=hi.y {
                for z in lo.z..=hi.z {
                    for &i in self.cells.get(&[x, y, z]).map_or(&[][..], Vec::as_slice) {
                        if hit(o, d, &self.tris[i as usize], far) {
                            return true;
                        }
                    }
                }
            }
        }
        false
    }

    /// Whether light can leave the front of the face: one of five rays of 0.3 m is clear.
    /// A hidden top or a face inside a closed housing fails it.
    pub fn open(&self, t: &[Vec3; 3]) -> bool {
        let n = (t[1] - t[0]).cross(t[2] - t[0]).normalize_or_zero();
        let a = (t[1] - t[0]).normalize_or_zero();
        let b = n.cross(a);
        let o = (t[0] + t[1] + t[2]) / 3.0 + n * 0.004;
        [n, n + a, n - a, n + b, n - b].iter().any(|d| !self.blocked(o, d.normalize_or_zero(), 0.3))
    }
}

fn hit(o: Vec3, d: Vec3, t: &[Vec3; 3], far: f32) -> bool {
    let (e1, e2) = (t[1] - t[0], t[2] - t[0]);
    let p = d.cross(e2);
    let det = e1.dot(p);
    if det.abs() < 1e-12 {
        return false;
    }
    let s = o - t[0];
    let u = s.dot(p) / det;
    let q = s.cross(e1);
    let v = d.dot(q) / det;
    let at = e2.dot(q) / det;
    (-1e-6..=1.0 + 1e-6).contains(&u) && v >= -1e-6 && u + v <= 1.0 + 1e-6 && at > 1e-4 && at < far
}

/// The fixtures of a scene's lamp faces that no lamp of the list stands for. `faces`: each
/// open one with its radiance. `across` and `back` are the scene's own level axes. Faces that
/// share a corner are one piece; pieces in a straight line are one run up to `RUN_M`, and a
/// longer piece is cut into runs.
pub fn fixtures(faces: &[([Vec3; 3], f32)], across: Vec3, back: Vec3) -> Vec<Fixture> {
    let local = |p: Vec3| [p.dot(across), p.y, p.dot(back)];
    let mut parent: Vec<usize> = (0..faces.len()).collect();
    fn root(p: &mut [usize], mut i: usize) -> usize {
        while p[i] != i {
            p[i] = p[p[i]];
            i = p[i];
        }
        i
    }
    let mut corner = std::collections::HashMap::<[i32; 3], usize>::new();
    for (i, (t, _)) in faces.iter().enumerate() {
        for v in t {
            let j = *corner.entry((*v / 0.005).round().as_ivec3().to_array()).or_insert(i);
            let (a, b) = (root(&mut parent, i), root(&mut parent, j));
            parent[a] = b;
        }
    }
    #[derive(Clone, Copy)]
    struct Piece {
        lo: [f32; 3],
        hi: [f32; 3],
        flux: f32,
        dir: Vec3,
    }
    let merge = |a: &Piece, b: &Piece| Piece {
        lo: std::array::from_fn(|k| a.lo[k].min(b.lo[k])),
        hi: std::array::from_fn(|k| a.hi[k].max(b.hi[k])),
        flux: a.flux + b.flux,
        dir: a.dir + b.dir,
    };
    let mut pieces = std::collections::BTreeMap::<usize, Piece>::new();
    for (i, (t, radiance)) in faces.iter().enumerate() {
        let n = (t[1] - t[0]).cross(t[2] - t[0]);
        let flux = radiance * 0.5 * n.length() * std::f32::consts::PI;
        let mut one = Piece { lo: local(t[0]), hi: local(t[0]), flux, dir: n.normalize_or_zero() * flux };
        for v in &t[1..] {
            let q = local(*v);
            for k in 0..3 {
                one.lo[k] = one.lo[k].min(q[k]);
                one.hi[k] = one.hi[k].max(q[k]);
            }
        }
        let r = root(&mut parent, i);
        pieces.entry(r).and_modify(|p| *p = merge(p, &one)).or_insert(one);
    }
    let long = |p: &Piece| {
        let size: [f32; 3] = std::array::from_fn(|k| p.hi[k] - p.lo[k]);
        if size[1] >= size[0] && size[1] >= size[2] { 1 } else if size[2] >= size[0] { 2 } else { 0 }
    };
    let mut rows = std::collections::BTreeMap::<(usize, i32, i32), Vec<Piece>>::new();
    for p in pieces.values() {
        let axis = long(p);
        let [a, b] = [[1, 2], [0, 2], [0, 1]][axis];
        let at = |k: usize| (0.5 * (p.lo[k] + p.hi[k]) / 0.25).round() as i32;
        rows.entry((axis, at(a), at(b))).or_default().push(*p);
    }
    let mut out = Vec::new();
    for ((axis, ..), mut row) in rows {
        row.sort_by(|a, b| a.lo[axis].total_cmp(&b.lo[axis]));
        let mut runs: Vec<Piece> = Vec::new();
        for p in row {
            match runs.last_mut() {
                Some(cur) if p.lo[axis] - cur.hi[axis] <= 0.35 && p.hi[axis] - cur.lo[axis] <= RUN_M => *cur = merge(cur, &p),
                _ => runs.push(p),
            }
        }
        for run in runs {
            let len = run.hi[axis] - run.lo[axis];
            let n = ((len / RUN_M - 1e-6).ceil() as usize).max(1);
            for j in 0..n {
                let mut c: [f32; 3] = std::array::from_fn(|k| 0.5 * (run.lo[k] + run.hi[k]));
                c[axis] = run.lo[axis] + len * (j as f32 + 0.5) / n as f32;
                out.push(Fixture {
                    middle: across * c[0] + Vec3::Y * c[1] + back * c[2],
                    along: axis,
                    half_len: 0.5 * len / n as f32,
                    dir: run.dir.normalize_or(Vec3::NEG_Y),
                    flux: run.flux / n as f32,
                });
            }
        }
    }
    out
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

    fn quad(x0: f32, x1: f32, y: f32, radiance: f32) -> [([Vec3; 3], f32); 2] {
        // a face looking down, 0.2 m wide
        let [a, b, c, d] = [[x0, -0.1], [x1, -0.1], [x1, 0.1], [x0, 0.1]].map(|[x, z]| Vec3::new(x, y, z));
        [([a, b, c], radiance), ([a, c, d], radiance)]
    }

    /// Two short faces in a line are one lamp, a long one is cut into lengths a lamp of the
    /// list has, and the lamps carry the faces' light.
    #[test]
    fn listed_lamps_once_completes_a_row_with_the_faces_power() {
        let faces: Vec<_> = [quad(0., 1., 3., 30.), quad(1.2, 2., 3., 30.), quad(10., 19., 3., 30.)].concat();
        let got = fixtures(&faces, Vec3::X, Vec3::Z);
        assert_eq!(got.len(), 4, "one run and three lengths: {got:?}");
        let flux: f32 = got.iter().map(|f| f.flux).sum();
        let want = 30.0 * (1.0 + 0.8 + 9.0) * 0.2 * std::f32::consts::PI;
        assert!((flux - want).abs() < 1e-2 * want, "{flux} against {want}");
        assert!(got.iter().all(|f| f.along == 0 && f.half_len <= RUN_M / 2.0 && f.dir.y.abs() > 0.99));
        assert!(got[0].reach(142.0) < MEAN_REACH_M && got[0].reach(1.0) == MEAN_REACH_M);
    }

    /// A face under a lid 5 cm off is not open, the same face alone is.
    #[test]
    fn listed_lamps_once_takes_no_light_from_a_hidden_face() {
        let face = quad(0., 1., 3., 30.)[0].0;
        let down = (face[1] - face[0]).cross(face[2] - face[0]).normalize();
        let lid: Vec<[Vec3; 3]> = quad(-2., 3., 3. + down.y * 0.05, 0.)
            .iter()
            .map(|(t, _)| t.map(|v| Vec3::new(v.x, v.y, v.z * 20.)))
            .collect();
        assert!(Surfaces::new([face].into_iter()).open(&face));
        assert!(!Surfaces::new(lid.into_iter().chain([face])).open(&face));
    }

    /// What a gathering ray gets from a face: nothing from a listed one with the switch, so
    /// what reaches a point is its lamp's light alone; a sign keeps its light; a mirror sees
    /// both.
    /// `rt_lamp_seen` mirrored, and a floor's reflection ray that meets a tube of 30 units once in
    /// thirty frames against a room of 1: how far the 7 frame history steps.
    #[test]
    fn lamps_once_mirrors_leave_a_rough_floor_no_spots() {
        let seen = |rough: f32| {
            let t = ((rough - 0.05) / 0.10).clamp(0.0, 1.0);
            1.0 - t * t * (3.0 - 2.0 * t)
        };
        assert_eq!((seen(0.02), seen(0.3)), (1.0, 0.0));
        let step = |face: f32| {
            let (mut held, mut most) = (1.0f32, 0.0f32);
            for frame in 0..600 {
                let now = if frame % 30 == 0 { face.max(1.0) } else { 1.0 };
                let next = held + (now - held) / 8.0;
                if frame >= 300 {
                    most = most.max((next - held).abs());
                }
                held = next;
            }
            most
        };
        let (before, after) = (step(30.0), step(30.0 * seen(0.2)));
        println!("a rough floor's largest step: {before:.2} -> {after:.2} of the room's light");
        assert!(before > 3.0 && after < 0.01);
        assert!(crate::wgsl!("rt_scene.wgsl").contains("return 1.0 - smoothstep(0.05, 0.15, rt_mirror_rough);"));
        assert!(accepts("--no-lamps-once-mirrors"));
    }

    #[test]
    fn listed_lamps_once_face_is_dark_to_gathering_rays_alone() {
        let scene = crate::wgsl!("rt_scene.wgsl");
        let from = scene.find("fn rt_own_light(").expect("rt_own_light");
        let own = &scene[from..from + scene[from..].find("\n}").unwrap() + 2];
        for mirror in [false, true] {
            let probe = format!(
                "const RT_F_TRUE_NITS: u32 = 33554432u;
const RT_F_LISTED_LAMP: u32 = 2147483648u;
const RT_F_ADDED_LAMP: u32 = 67108864u;
const RT_LAMP_FACES: bool = {mirror};
fn rt_lamp_seen() -> f32 {{ return 1.; }}
struct RtMat {{ emissive: vec4f, flags: u32 }}
struct Water {{ lamps: vec4f }}
var<private> rt_water: Water;
{own}
@group(0) @binding(0) var<storage, read_write> results: array<vec4f>;
@compute @workgroup_size(1)
fn furnace(@builtin(global_invocation_id) id: vec3u) {{
    rt_water.lamps = vec4f(1., f32(id.y), 0., 0.);
    var flags = select(0u, RT_F_LISTED_LAMP, id.x == 1u);
    if (id.x == 2u) {{ flags = RT_F_ADDED_LAMP; }}
    let m = RtMat(vec4f(32.), flags);
    let i = (id.y * 4u + id.x) * 2u;
    results[i] = vec4f(rt_own_light(m), 1.);
    results[i + 1u] = vec4f(0.);
}}
"
            );
            let Some(rows) = crate::metal_energy_tests::read_grid(probe, 4, 3) else { return };
            for (i, row) in rows.iter().enumerate() {
                let (face, once) = (i % 4, i / 4);
                let dark = !mirror && ((face == 1 && once >= 1) || (face == 2 && once >= 2));
                let want = if dark { 0.0 } else { 32.0 };
                assert_eq!(row[0], want, "mirror={mirror} face={face} once={once}");
            }
        }
    }
}
