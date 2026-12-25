//! Walls between a point of the haze and the cells that light it: the fill's rays and the light a
//! point truly gets come from a small ray caster over boxes here; the wall table, the cells' say and
//! the two grids' blend are the shaders' own text, run on the processor (`wgsl_cpu`).
use super::*;
use crate::people_hero::f32_to_f16_bits as half;
use crate::wgsl_cpu::{Shader, V};
use glam::{IVec3, Vec3, vec3};
use std::collections::HashMap;
use wgpu::naga;

const SKY: f32 = 1.0;
const SUN_E: f32 = 10.0;
const ALBEDO: f32 = 0.3;
const PI: f32 = std::f32::consts::PI;
/// The harness's grids are small; the game's are 64 wide.
const DIMS: IVec3 = IVec3::new(16, 8, 16);

type Box3 = (Vec3, Vec3);

#[derive(Clone)]
struct Scene {
    boxes: Vec<Box3>,
    /// Daylight outside, or (false) a dark street and a room whose walls glow inside.
    day: bool,
}

/// The nearest face a ray meets: distance, whether met from within, the face's outward-to-ray normal.
fn cast(boxes: &[Box3], o: Vec3, d: Vec3) -> Option<(f32, bool, Vec3)> {
    let mut best: Option<(f32, bool, Vec3)> = None;
    for &(lo, hi) in boxes {
        let (mut t0, mut t1, mut a0, mut a1) = (-1e30f32, 1e30f32, 0, 0);
        let mut met = true;
        for k in 0..3 {
            if d[k].abs() < 1e-12 {
                met &= o[k] >= lo[k] && o[k] <= hi[k];
                continue;
            }
            let (a, b) = ((lo[k] - o[k]) / d[k], (hi[k] - o[k]) / d[k]);
            let (a, b) = if a > b { (b, a) } else { (a, b) };
            if a > t0 {
                (t0, a0) = (a, k);
            }
            if b < t1 {
                (t1, a1) = (b, k);
            }
        }
        if !met || t0 > t1 || t1 < 1e-3 {
            continue;
        }
        let (t, back, k) = if t0 > 1e-3 { (t0, false, a0) } else { (t1, true, a1) };
        if t < 60.0 && best.is_none_or(|b| t < b.0) {
            let mut n = Vec3::ZERO;
            n[k] = if d[k] > 0.0 { -1.0 } else { 1.0 };
            best = Some((t, back, n));
        }
    }
    best
}

/// A 4 x 4 m room, 2.6 m high, walls and roof 0.2 m, on flat ground; `door`: 1 x 2.1 m in the +z wall.
fn room(door: bool, day: bool) -> Scene {
    let b = |x0: f32, y0: f32, z0: f32, x1: f32, y1: f32, z1: f32| (vec3(x0, y0, z0), vec3(x1, y1, z1));
    let mut boxes = vec![
        b(-500.0, -20.0, -500.0, 500.0, 0.0, 500.0),
        b(-2.2, 0.0, -2.2, -2.0, 2.6, 2.2),
        b(2.0, 0.0, -2.2, 2.2, 2.6, 2.2),
        b(-2.0, 0.0, -2.2, 2.0, 2.6, -2.0),
        b(-2.2, 2.6, -2.2, 2.2, 2.8, 2.2),
    ];
    if door {
        boxes.extend([b(-2.0, 0.0, 2.0, -0.5, 2.6, 2.2), b(0.5, 0.0, 2.0, 2.0, 2.6, 2.2), b(-0.5, 2.1, 2.0, 0.5, 2.6, 2.2)]);
    } else {
        boxes.push(b(-2.0, 0.0, 2.0, 2.0, 2.6, 2.2));
    }
    Scene { boxes, day }
}

fn sun() -> Vec3 {
    vec3(0.3, 0.7, 0.65).normalize()
}

/// The light a ray of the fill brings from `o` toward `d` (sky_visibility.wgsl `sv_light`, `sv_sun`).
fn radiance(s: &Scene, o: Vec3, d: Vec3, lane: u32) -> (f32, Option<(f32, bool, Vec3)>) {
    let hit = cast(&s.boxes, o, d);
    let light = match hit {
        None => if s.day { SKY } else { 0.0 },
        Some((_, true, _)) => 0.0,
        Some((t, false, n)) => {
            let q = o + d * t;
            if !s.day {
                // the room's own walls glow
                if q.x.abs() <= 2.001 && q.z.abs() <= 2.001 && q.y <= 2.601 { 1.0 } else { 0.0 }
            } else {
                let nl = n.dot(sun()).max(0.0);
                let e = if nl > 0.0 && cast(&s.boxes, q + n * 0.004, sun()).is_none() { SUN_E * nl } else { 0.0 };
                let u = (lane as f32 * 0.7548777 + 0.5).fract();
                let phi = 6.2831853 * (lane as f32 * 0.5698403 + 0.5).fract();
                let side = n.cross(if n.x.abs() > 0.9 { Vec3::Y } else { Vec3::X }).normalize();
                let up = n * (1.0 - u).sqrt() + (side * phi.cos() + n.cross(side) * phi.sin()) * u.sqrt();
                let sky = if up.y > 0.0 && cast(&s.boxes, q + n * 0.01, up).is_none() { SKY } else { 0.0 };
                ALBEDO * (e / PI + sky)
            }
        }
    };
    (light, hit)
}

fn fib(i: u32, n: u32) -> Vec3 {
    let y = 1.0 - (2.0 * i as f32 + 1.0) / n as f32;
    let r = (1.0 - y * y).max(0.0).sqrt();
    let phi = i as f32 * 2.3999632;
    vec3(r * phi.cos(), y, r * phi.sin())
}

/// A room turned by `turn` and moved by `shift` against the grid.
#[derive(Clone, Copy)]
struct Pose {
    turn: f32,
    shift: Vec3,
}

impl Pose {
    fn all() -> Vec<Pose> {
        let shifts = [vec3(0.0, 0.0, 0.0), vec3(0.5, 0.0, 0.3), vec3(1.0, 0.0, 1.0), vec3(1.5, 0.0, 0.7)];
        [0.0f32, 15.0, 30.0, 45.0].iter().flat_map(|a| shifts.map(|shift| Pose { turn: a.to_radians(), shift })).collect()
    }
    fn dir_to_room(&self, d: Vec3) -> Vec3 {
        let (s, c) = self.turn.sin_cos();
        vec3(c * d.x + s * d.z, d.y, -s * d.x + c * d.z)
    }
    fn dir_to_world(&self, d: Vec3) -> Vec3 {
        let (s, c) = self.turn.sin_cos();
        vec3(c * d.x - s * d.z, d.y, s * d.x + c * d.z)
    }
    fn to_world(&self, p: Vec3) -> Vec3 {
        self.dir_to_world(p) + self.shift
    }
}

/// Six irradiances of a point and, per ray, its plane (`sv_note`): sv_fill's sums.
fn gather(s: &Scene, pose: Pose, at_room: Vec3, rays: u32) -> ([f32; 6], bool, Vec<[f32; 4]>) {
    let (mut sum, mut held, mut backs) = ([0.0f32; 6], [0.0f32; 6], 0);
    let mut planes = Vec::with_capacity(rays as usize);
    for i in 0..rays {
        let d = fib(i, rays);
        let dr = pose.dir_to_room(d);
        let (light, hit) = radiance(s, at_room, dr, i);
        planes.push(match hit {
            None => [0.0, 0.0, 0.0, -1.0],
            Some((t, back, n)) => {
                backs += u32::from(back);
                let n = pose.dir_to_world(n);
                let m = if n.dot(d) >= 0.0 { n } else { -n };
                [m.x, m.y, m.z, m.dot(d) * t]
            }
        });
        for a in 0..6 {
            let w = (if a % 2 == 1 { -d[a / 2] } else { d[a / 2] }).max(0.0);
            sum[a] += light * w;
            held[a] += w;
        }
    }
    (std::array::from_fn(|a| sum[a] * PI / held[a].max(1e-8)), backs * 5 <= rays * 2, planes)
}

fn between(text: &str, from: &str, to: &str) -> String {
    let rest = &text[text.find(from).unwrap_or_else(|| panic!("no {from}"))..];
    rest[..rest.find(to).unwrap_or_else(|| panic!("no {to}"))].to_owned()
}

/// The shaders' own text round a small pair of grids.
fn harness() -> Shader {
    let sv = crate::wgsl!("../sky_visibility.wgsl");
    let common = sv.split_once("// sv:fill\n").unwrap().0;
    let dims = "const SV_DIMS = array<vec3i, 2>(vec3i(64, 16, 64), vec3i(64, 8, 64));";
    let base = "const SV_BASE = array<u32, 2>(0u, 65536u);";
    assert!(common.contains(dims) && common.contains(base));
    let n = DIMS.x * DIMS.y * DIMS.z;
    let common = common
        .replace(dims, &format!("const SV_DIMS = array<vec3i, 2>(vec3i({0}, {1}, {2}), vec3i({0}, {1}, {2}));", DIMS.x, DIMS.y, DIMS.z))
        .replace(base, &format!("const SV_BASE = array<u32, 2>(0u, {n}u);"));
    let haze = crate::wgsl!("../lumen_haze.wgsl");
    let walls = crate::wgsl!("../sky_visibility/walls.wgsl");
    let text = format!(
        "{common}{}{}{}
const LK_PI = 3.14159265;
const LHZ_FACES_OVER_SPHERE: f32 = {:?};
struct LhzParams {{ v: vec4f, parts: vec4f }}
@group(1) @binding(1) var<uniform> lhz: LhzParams;
@group(2) @binding(0) var<uniform> sv: SvWindow;
@group(2) @binding(3) var<storage, read> sv_cells: array<SvCell>;
{}
@compute @workgroup_size(1) fn main() {{ }}",
        walls.replace("@group(2) @binding(4) var<storage, read_write> sv_walls: array<u32>;", "var<private> sv_walls: array<u32, 100>;"),
        between(sv, "const SV_RAYS", "const SV_REACH"),
        between(sv, "// Fixed directions", "// A hit that no cell holds"),
        eo_sky::lit_fog::FACES_OVER_SPHERE as f32,
        between(haze, "// each cell's wall table", "// The same from an open sky"),
    );
    let module = naga::front::wgsl::parse_str(&text).unwrap_or_else(|e| panic!("{}", e.emit_to_string(&text)));
    Shader::new(module)
}

/// sv_wall_texel's choice of a ray for each direction, so a cell need not run 12 800 turns of it
/// here (`the_table_the_shader_writes` holds the two together).
fn table(sh: &Shader, planes: &[[f32; 4]]) -> Vec<u32> {
    (0..100u32)
        .map(|texel| {
            let u = [(texel % 10) as f32 + 0.5, (texel / 10) as f32 + 0.5].map(|x| x / 10.0);
            let dir = sh.call("sv_oct_dec", vec![V::vec(&u)]).unwrap().floats();
            let dir = Vec3::from_slice(&dir);
            let best = (0..planes.len()).fold((0, -2.0f32), |b, i| {
                let c = fib(i as u32, planes.len() as u32).dot(dir);
                if c > b.1 { (i, c) } else { b }
            });
            sh.call("sv_wall_pack", vec![V::vec(&planes[best.0])]).unwrap().u()
        })
        .collect()
}

struct Grids<'a> {
    sh: &'a Shader,
    scene: &'a Scene,
    pose: Pose,
    origin: [IVec3; 2],
    cells: Vec<V>,
    walls: Vec<V>,
    made: HashMap<(usize, IVec3), ()>,
    mark: usize,
}

impl<'a> Grids<'a> {
    fn new(sh: &'a Shader, scene: &'a Scene, pose: Pose) -> Self {
        let n = (DIMS.x * DIMS.y * DIMS.z) as usize * 2;
        let empty = V::L(vec![V::L(vec![V::U(0); 9]), V::U(0)]);
        let origin = [2.0f32, 8.0].map(|cell| (pose.shift / cell).floor().as_ivec3() - IVec3::new(DIMS.x / 2, 3, DIMS.z / 2));
        sh.forget(0);
        let o = sh.global("sv");
        let row = |o: IVec3| V::L(vec![V::I(o.x), V::I(o.y), V::I(o.z), V::I(0)]);
        sh.store(&o, V::L(vec![V::L(vec![row(origin[0]), row(origin[1])]), V::vec(&[0.0; 4])]));
        for name in ["lhz", "sv_cells", "lhz_walls"] {
            sh.global(name);
        }
        Grids { sh, scene, pose, origin, cells: vec![empty; n], walls: vec![V::U(0); n * 100], made: HashMap::new(), mark: 0 }
    }

    /// Fills the eight cells of each grid round `p`.
    fn fill(&mut self, p: Vec3) {
        let mut new = false;
        for (level, cell) in [2.0f32, 8.0].into_iter().enumerate() {
            let base = (p / cell - 0.5).floor().as_ivec3();
            for i in 0..8 {
                let c = base + IVec3::new(i & 1, (i >> 1) & 1, (i >> 2) & 1);
                assert!((c - self.origin[level]).cmpge(IVec3::ZERO).all() && (c - self.origin[level]).cmplt(DIMS).all());
                if self.made.insert((level, c), ()).is_some() {
                    continue;
                }
                new = true;
                let w = c.rem_euclid(DIMS);
                let slot = level * (DIMS.x * DIMS.y * DIMS.z) as usize + ((w.y * DIMS.z + w.z) * DIMS.x + w.x) as usize;
                let centre = (c.as_vec3() + 0.5) * cell;
                let (faces, valid, planes) = gather(self.scene, self.pose, self.pose.dir_to_room(centre - self.pose.shift), 128);
                let halves: Vec<f32> = faces.iter().flat_map(|&e| [e; 3]).collect();
                let words = halves.chunks(2).map(|h| V::U(u32::from(half(h[0])) | u32::from(half(h[1])) << 16)).collect();
                let tag = self.sh.call("sv_tag", vec![V::U(level as u32), V::L(vec![V::I(c.x), V::I(c.y), V::I(c.z)])]).unwrap().u();
                let filled = 0x8000_0000 | if valid { 0x4000_0000 } else { 0 };
                self.cells[slot] = V::L(vec![V::L(words), V::U(tag | filled)]);
                for (t, word) in table(self.sh, &planes).into_iter().enumerate() {
                    self.walls[slot * 100 + t] = V::U(word);
                }
            }
        }
        if new || self.mark == 0 {
            self.sh.store(&self.sh.global("sv_cells"), V::L(self.cells.clone()));
            self.sh.store(&self.sh.global("lhz_walls"), V::L(self.walls.clone()));
            self.mark = self.sh.mark();
        }
    }

    /// `lhz_at` at room point `p`, as the mean over the ways to look; `walls`: the toggle.
    fn light(&mut self, p: Vec3, walls: bool) -> f32 {
        let p = self.pose.to_world(p);
        self.fill(p);
        let on = f32::from(u8::from(walls));
        self.sh.store(&self.sh.global("lhz"), V::L(vec![V::vec(&[1.0, 0.0, 0.0, 0.0]), V::vec(&[0.0, 0.0, on, 0.0])]));
        // two opposite ways: their mean is the part that does not lean
        let got: f32 = [1.0f32, -1.0]
            .iter()
            .map(|&s| self.sh.call("lhz_at", vec![V::vec(&p.to_array()), V::vec(&[s, 0.0, 0.0]), V::vec(&[0.0; 3])]).unwrap().floats()[0])
            .sum();
        self.sh.forget(self.mark);
        got * 0.5
    }
}

/// What a cell at the point itself would hold, with many rays, in the same measure.
fn truth(s: &Scene, p: Vec3) -> f32 {
    let (faces, ..) = gather(s, Pose { turn: 0.0, shift: Vec3::ZERO }, p, 2000);
    faces.iter().sum::<f32>() / eo_sky::lit_fog::FACES_OVER_SPHERE as f32 / (4.0 * PI)
}

/// Twelve points `off` metres from the walls, inside (`side` 1) or outside (`side` -1) them.
fn by_the_walls(dist: f32, outside: bool) -> Vec<Vec3> {
    let r = if outside { 2.2 + dist } else { 2.0 - dist };
    let mut out = Vec::new();
    for a in [-1.0f32, 0.0, 1.0] {
        for y in [0.5, 2.1] {
            out.extend([vec3(r, y, a), vec3(-r, y, a), vec3(a, y, r), vec3(a, y, -r)]);
        }
    }
    out
}

/// Light that passes a wall, as a share of the light on its far side: without and with the tables.
fn leak(scene: &Scene, outside_points: bool, full: f32) -> Vec<[f32; 4]> {
    let sh = harness();
    let distances = [0.1f32, 0.5, 1.0, 2.0];
    let mut sums = vec![[0.0f32; 4]; 4]; // mean old, worst old, mean new, worst new
    let poses = Pose::all();
    for &pose in &poses {
        let mut grids = Grids::new(&sh, scene, pose);
        for (k, &d) in distances.iter().enumerate() {
            let points = by_the_walls(d, outside_points);
            // (2 m in from every wall is the middle of the room)
            for &p in &points {
                for (j, walls) in [false, true].into_iter().enumerate() {
                    let e = grids.light(p, walls) / full;
                    sums[k][2 * j] += e / (points.len() * poses.len()) as f32;
                    sums[k][2 * j + 1] = sums[k][2 * j + 1].max(e);
                }
            }
        }
    }
    println!("  from wall |  no walls: mean  worst |  walls: mean  worst");
    for (d, s) in distances.iter().zip(&sums) {
        println!("  {d:7.1} m |  {:14.3} {:6.3} |  {:11.3} {:6.3}", s[0], s[1], s[2], s[3]);
    }
    sums
}

#[test]
fn rooms_a_closed_room_keeps_the_street_out() {
    let scene = room(false, true);
    let street = truth(&scene, vec3(0.0, 1.3, 4.0));
    println!("closed room beside a sunlit street (share of the street's light; the truth is 0)");
    let t = leak(&scene, false, street);
    assert!(t[1][1] > 0.5, "the fault is there without the tables: {}", t[1][1]);
    assert!(t[1][3] < 0.05 && t[2][3] < 0.05 && t[3][3] < 0.05, "{t:?}");
    assert!(t[0][2] < 0.05, "{t:?}");
}

#[test]
fn rooms_a_lit_room_stays_in() {
    let scene = room(false, false);
    let inside = truth(&scene, vec3(0.0, 1.3, 0.0));
    println!("dark street round a lit room (share of the room's light; the truth is 0)");
    let t = leak(&scene, true, inside);
    assert!(t[1][2] < 0.05 && t[1][2] < 0.25 * t[1][0], "{t:?}");
}

#[test]
fn rooms_an_open_doorway_lets_the_light_through() {
    let sh = harness();
    let scene = room(true, true);
    let street = truth(&scene, vec3(0.0, 1.3, 4.0));
    println!("open doorway 1 x 2.1 m, on its axis (share of the street's light; mean over 16 poses)");
    println!("  inside door |  truth  no walls  walls  worst pose's error");
    for d in [0.1f32, 0.5, 1.0, 2.0] {
        let points = [vec3(0.0, 0.5, 2.0 - d), vec3(0.0, 1.3, 2.0 - d)];
        let want: Vec<f32> = points.iter().map(|&p| truth(&scene, p)).collect();
        let (mut old, mut new, mut worst) = (0.0f32, 0.0f32, 0.0f32);
        for pose in Pose::all() {
            let mut grids = Grids::new(&sh, &scene, pose);
            for (p, w) in points.iter().zip(&want) {
                let got = grids.light(*p, true);
                new += got / 32.0;
                old += grids.light(*p, false) / 32.0;
                worst = if (got - w).abs() > worst.abs() { got - w } else { worst };
            }
        }
        let want = want.iter().sum::<f32>() / 2.0;
        println!("  {d:9.1} m |  {:5.3}  {:8.3}  {:5.3}  {:+.3}", want / street, old / street, new / street, worst / street);
        if d == 0.5 || d == 1.0 {
            assert!((new - want).abs() <= 0.15 * want, "{d}: {new} for {want}");
        }
    }
}

/// Narrower than the cells: no cell may stand between the walls, and the air is not black.
#[test]
fn rooms_a_narrow_alley_is_not_black() {
    let sh = harness();
    for width in [1.0f32, 1.5] {
        let mut boxes = vec![(vec3(-500.0, -20.0, -500.0), vec3(500.0, 0.0, 500.0))];
        boxes.push((vec3(-width / 2.0 - 3.0, 0.0, -10.0), vec3(-width / 2.0, 8.0, 10.0)));
        boxes.push((vec3(width / 2.0, 0.0, -10.0), vec3(width / 2.0 + 3.0, 8.0, 10.0)));
        let scene = Scene { boxes, day: true };
        let points: Vec<Vec3> = [-0.4f32, 0.4].iter().flat_map(|x| [0.3f32, 1.5, 4.0].iter().flat_map(move |&y| [-2.0f32, 1.3].map(|z| vec3(x * width, y, z)))).collect();
        let want: Vec<f32> = points.iter().map(|&p| truth(&scene, p)).collect();
        let mut least = f32::MAX;
        for pose in Pose::all() {
            let mut grids = Grids::new(&sh, &scene, pose);
            for (p, w) in points.iter().zip(&want) {
                least = least.min(grids.light(*p, true) / w);
            }
        }
        println!("alley {width} m: the least light over the truth {least:.2}");
        assert!(least > 0.2, "{width}: {least}");
    }
}

/// The shader's own choice and packing of a cell's planes is the one the tests above use.
#[test]
fn rooms_the_table_the_shader_writes() {
    let sh = harness();
    let pose = Pose { turn: 0.4, shift: Vec3::ZERO };
    let (.., planes) = gather(&room(true, true), pose, vec3(0.7, 1.0, 0.4), 128);
    let mine = table(&sh, &planes);
    let rows = V::L(planes.iter().map(|p| V::vec(p)).collect());
    sh.store(&sh.global("sv_planes"), rows);
    let out = sh.global("sv_walls");
    let mark = sh.mark();
    for texel in 0..128 {
        sh.call("sv_wall_texel", vec![V::U(texel), V::U(0)]);
        sh.forget(mark);
    }
    let theirs: Vec<u32> = sh.load(&out).list().iter().map(V::u).collect();
    assert_eq!(theirs, mine);
}

fn validate(label: &str, text: &str) {
    let module = naga::front::wgsl::parse_str(text).unwrap_or_else(|e| panic!("{label}: {}", e.emit_to_string(text)));
    naga::valid::Validator::new(naga::valid::ValidationFlags::all(), naga::valid::Capabilities::all())
        .validate(&module)
        .unwrap_or_else(|e| panic!("{label}: {}", e.emit_to_string(text)));
}

/// With the switch the fill writes the tables and the haze reads them; without it the fill's text is
/// the file's own, and there is no buffer to size.
#[test]
fn rooms_both_forms_of_the_shaders_validate() {
    use crate::look::{ShaderFeatures, with_shader_features};
    let features = ShaderFeatures { rt_shadows: true, rt_gi: true, light_field: true, radiance_cache: true, ..ShaderFeatures::ALL };
    with_shader_features(features, || {
        let off = with_launched(false, crate::sky_visibility::fill_source);
        validate("fill off", &off);
        assert!(!off.contains("sv_wall") && !off.contains("sv_note") && !off.contains("sv_planes"));
        with_launched(true, || {
            let on = crate::sky_visibility::fill_source();
            validate("fill on", &on);
            assert!(on.contains("sv_wall_texel(lane, sv_slot(level, ask.xyz));") && on.contains("sv_note(h.hit"));
            validate("haze light", &light_source());
        });
        // the readers the light field's feed has are the file's own either way
        let read = with_launched(false, crate::sky_visibility::read_source);
        assert_eq!(with_launched(true, crate::sky_visibility::read_source), read);
        assert!(!read.contains("sv_wall"));
    });
    assert_eq!(crate::sky_visibility::WALL_TEXELS, 100);
    assert_eq!(crate::sky_visibility::wall_bytes(), 98_304 * 400);
}
