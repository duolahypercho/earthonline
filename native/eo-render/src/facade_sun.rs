//! (`--facade-sun`, off by default; `--no-facade-sun`) Sunlight thrown by glass facades onto the
//! street and the buildings opposite. The mirrors are the tall sheets of glass that `--tower-glass`
//! measures as geometry loads (tower_glass.rs: plane, extents, storeys, panes, whose glass), so any
//! building of any city or region has them. The light is a function of the sun, the facade's plane and
//! the glass's measured reflectance (facade_sun.wgsl); nothing is baked and nothing is traced.
//!
//! What it costs is kept down by a map. When the sun, the eye or the facades have moved enough, the
//! processor marks in 16 m cells round the eye which facades' beams can pass over each. A pixel reads
//! its cell, and only one under a beam does the rest. Map and mirrors are the last rows of the
//! facades' table (`FacadeGpu::age_buf`).
//!
//! It needs `--tower-glass` (the mirrors) and `--real-windows` (the reflectances). Measured by others:
//! in a street as wide as its glazed facades are high the reflected sun adds up to 85 W/m2 on the
//! ground, 15 % (Valledor et al., COBEE 2025, https://hal.science/hal-05172872).

use glam::{Vec2, Vec3, vec2};
use std::collections::HashMap;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Mutex, OnceLock};

/// The switch, and the form that takes it out again.
pub const SWITCHES: [&str; 2] = ["--facade-sun", "--no-facade-sun"];

const CELL_M: f32 = 16.0;
/// Cells on a side of the map: 1 km.
const SIDE: usize = 64;
/// Mirrors in the table at once, the nearest ones.
const MIRRORS: usize = 512;
/// Rows the table ends with: the map's place, its cells and four rows a mirror.
const ROWS: usize = 1 + SIDE * SIDE + 4 * MIRRORS;
/// estimate: how far a beam is followed over the ground. A 100 m tower's reaches so far at a sun of
/// 18 degrees, and by then a street of buildings has met it.
const REACH_M: f32 = 300.0;
/// The bottom of the glass can stand on a podium, and the street can fall away from it.
const BELOW_M: f32 = 20.0;
/// The map is made anew when the sun has turned this much (radians: 1.5 m at the end of a beam).
const TURN: f32 = 0.005;
/// ... or this many frames after a facade was loaded.
const SETTLE: u32 = 30;

/// Whether `args` turn it on (neither switch: off; the last of the two wins).
fn on_in(args: &[String]) -> bool {
    args.iter().rev().find(|a| SWITCHES.contains(&a.as_str())).is_some_and(|a| a == SWITCHES[0])
}

/// The command line alone: whether the mirrors are kept as geometry loads.
pub fn at_start() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| on_in(&std::env::args().collect::<Vec<_>>())) && crate::tower_glass::at_start()
}

/// `--facade-sun`, or a live A/B job's `facade_sun` (lab.rs) in a game started with it.
pub fn on() -> bool {
    at_start() && crate::lab::toggle_bool("facade_sun", true) && crate::rooms::real_windows()
}

/// Rows of the facades' table it takes.
pub fn rows() -> u32 {
    if at_start() { ROWS as u32 } else { 0 }
}

/// The shader's part, for every shader with rooms.wgsl.
pub fn wgsl() -> String {
    text(on())
}

pub(crate) fn text(on: bool) -> String {
    if on {
        format!("const FSUN_ON: bool = true;\nconst FSUN_ROWS: u32 = {ROWS}u;\nconst FSUN_SIDE: f32 = {SIDE}.0;\n{}", crate::wgsl!("facade_sun.wgsl"))
    } else {
        "const FSUN_ON: bool = false;\nfn facade_sun_at(p: vec3<f32>, n: vec3<f32>, v: vec3<f32>) -> f32 { return 0.0; }\n".into()
    }
}

/// A region's building, apart from the city's (whose owners are their numbers).
pub fn region_owner(id: &str) -> u64 {
    let mut h = std::hash::DefaultHasher::new();
    std::hash::Hash::hash(id, &mut h);
    std::hash::Hasher::finish(&h) | REGION
}
const REGION: u64 = 1 << 63;

/// A sheet of glass as the shader reads it: the facade's two rows (tower_glass.rs `Row`), its extents
/// (along from and to, up from and to), and its glass (kind and building) with its share of the sheet.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Mirror(pub [[f32; 4]; 4]);

type Key = [i32; 4];
static HELD: Mutex<Option<HashMap<u64, Vec<(Key, Mirror)>>>> = Mutex::new(None);
static CHANGES: AtomicUsize = AtomicUsize::new(0);

/// The glass of a kit material on a tall sheet, as rooms.wgsl `rw_glass_kind` has it (`RW_GT_*`).
pub fn glass_kind(material: &str, office: bool) -> u32 {
    let tv = (crate::rooms::pane_tv_flags(material) >> crate::rooms::PANE_TV_SHIFT) & 15;
    match (crate::rooms::kit_glass_room(material), tv) {
        (2, _) => 1,
        (_, 1..=4) => 5,
        (_, 5..=6) => 4,
        (_, 7..=10) => 3,
        _ => if office { 3 } else { 0 },
    }
}

/// A building of a region is drawn anew: the mirrors it had are gone.
pub fn forget(owner: u64) {
    if at_start() && owner & REGION != 0 && let Some(held) = HELD.lock().unwrap().as_mut() {
        held.remove(&owner);
    }
}

/// One sheet of glass of `owner`; `key` its plane and corner, the same for all its geometries.
pub fn add(owner: u64, key: Key, mirror: Mirror) {
    if !at_start() {
        return;
    }
    let mut held = HELD.lock().unwrap();
    let own = held.get_or_insert_default().entry(owner).or_default();
    match own.iter_mut().find(|o| o.0 == key) {
        Some(o) if o.1 == mirror => return,
        Some(o) => o.1 = mirror,
        None => own.push((key, mirror)),
    }
    CHANGES.fetch_add(1, Ordering::Release);
}

/// What one facades' table has of it.
#[derive(Default)]
pub struct Map {
    seen: usize,
    waited: u32,
    eye: Vec3,
    sun: Vec3,
}

impl Map {
    /// The table's last rows when they need to change; `region`: the buildings of one, else the city's.
    pub fn update(&mut self, eye: Vec3, sun: Vec3, region: Option<&[crate::glass_settings::Owner]>) -> Option<Vec<[f32; 4]>> {
        if !on() {
            return None;
        }
        let new = CHANGES.load(Ordering::Acquire);
        self.waited += 1;
        let loaded = new != self.seen && self.waited >= SETTLE;
        if !loaded && (eye - self.eye).length() < CELL_M && (sun - self.sun).length() < TURN {
            return None;
        }
        *self = Self { seen: new, waited: 0, eye, sun };
        let held = HELD.lock().unwrap();
        let held = held.as_ref()?;
        Some(match region {
            Some(owners) => map(owners.iter().filter_map(|o| held.get(&region_owner(&o.id))).flatten().map(|m| m.1), eye, sun),
            None => map(held.iter().filter(|o| o.0 & REGION == 0).flat_map(|o| o.1).map(|m| m.1), eye, sun),
        })
    }
}

/// The beam of `m` over the ground: its corner, the glass's way and the beam's, each as long as it is,
/// with the metres from the glass that a step of the last one is.
fn beam(m: &Mirror, sun: Vec3) -> Option<(Vec2, Vec2, Vec2)> {
    let [[tx, tz, off, _], _, [from, to, _, top], _] = m.0;
    let low = m.0[2][2] - BELOW_M;
    let (n, t) = (vec2(tz, -tx), vec2(tx, tz));
    let facing = n.dot(vec2(sun.x, sun.z));
    if facing < 0.03 || sun.y < 0.02 {
        return None;
    }
    let way = n * (2.0 * facing) - vec2(sun.x, sun.z);
    let way = way * ((top - low) / sun.y);
    Some((n * off + t * from, t * (to - from), way.clamp_length_max(REACH_M)))
}

/// The rows: the map's corner, for each cell the mirrors whose beams can pass over it (the nearest
/// first: least stands between), and the mirrors.
fn map(all: impl Iterator<Item = Mirror>, eye: Vec3, sun: Vec3) -> Vec<[f32; 4]> {
    let corner = (vec2(eye.x, eye.z) / CELL_M).floor() * CELL_M - Vec2::splat(CELL_M * (SIDE / 2) as f32);
    let span = CELL_M * SIDE as f32;
    let mut near: Vec<(f32, Mirror, (Vec2, Vec2, Vec2))> = all
        .filter_map(|m| {
            let b = beam(&m, sun)?;
            let away = (b.0 + b.1 / 2.0 - vec2(eye.x, eye.z)).length();
            (away - b.1.length() / 2.0 < span / 2.0 + REACH_M).then_some((away, m, b))
        })
        .collect();
    near.sort_by(|a, b| a.0.total_cmp(&b.0));
    near.truncate(MIRRORS);
    let mut cells = vec![[(f32::INFINITY, 0u32); 4]; SIDE * SIDE];
    let mut rows = vec![[0.0; 4]; ROWS];
    rows[0] = [corner.x, corner.y, 1.0 / CELL_M, 0.0];
    for (i, (_, m, (at, wide, way))) in near.iter().enumerate() {
        let first = 1 + SIDE * SIDE + 4 * i;
        rows[first..first + 4].copy_from_slice(&m.0);
        // a cell is under the beam when its middle is within half a diagonal of it
        let margin = CELL_M * 0.8;
        let area = wide.perp_dot(*way);
        if area.abs() < 0.01 {
            continue;
        }
        let slack = vec2(way.length(), wide.length()) * (margin / area.abs());
        let at = *at - corner;
        let ends = [at, at + *wide, at + *way, at + *wide + *way];
        let lo = ends.iter().fold(Vec2::INFINITY, |a, e| a.min(*e)) - margin;
        let hi = ends.iter().fold(Vec2::NEG_INFINITY, |a, e| a.max(*e)) + margin;
        let cell = |v: f32| (v / CELL_M).floor().clamp(0.0, SIDE as f32) as usize;
        for z in cell(lo.y)..(cell(hi.y) + 1).min(SIDE) {
            for x in cell(lo.x)..(cell(hi.x) + 1).min(SIDE) {
                let p = vec2(x as f32 + 0.5, z as f32 + 0.5) * CELL_M - at;
                let (s, r) = (p.perp_dot(*way) / area, wide.perp_dot(p) / area);
                if s < -slack.x || s > 1.0 + slack.x || r < -slack.y || r > 1.0 + slack.y {
                    continue;
                }
                let list = &mut cells[z * SIDE + x];
                let mut new = (r.max(0.0) * way.length(), first as u32);
                for o in list {
                    if new.0 < o.0 {
                        std::mem::swap(o, &mut new);
                    }
                }
            }
        }
    }
    for (row, c) in rows[1..].iter_mut().zip(&cells) {
        *row = c.map(|c| c.1 as f32);
    }
    rows
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::wgsl_cpu::{Shader, V};

    #[test]
    fn the_switch_is_opt_in_and_the_last_one_wins() {
        let a = |s: &[&str]| on_in(&s.iter().map(|x| x.to_string()).collect::<Vec<_>>());
        assert!(!a(&[]) && a(&["--facade-sun"]) && !a(&["--facade-sun", "--no-facade-sun"]));
        assert!(rows() == 0 && wgsl().contains("FSUN_ON: bool = false") && !wgsl().contains("fa_ages"));
    }

    /// The city's shader with it is a valid module, with the city's height field and without.
    #[test]
    fn the_city_shader_validates_with_it() {
        use crate::look::{AAA_ALL, ShaderFeatures, sf_select};
        for aaa_buildings in [AAA_ALL, 0] {
            crate::look::with_shader_features(ShaderFeatures { weather_fx: true, aaa_buildings, ..ShaderFeatures::NONE }, || {
                let off = crate::look::city_shader_source_class(crate::look::CITY_GENERAL);
                assert_eq!(off.matches(&text(false)).count(), 1);
                assert!(off.contains("facade_sun = facade_sun_at(in.world, s.n, v)") && off.contains("(facade_sun * lk_out_w)"));
                let on = off.replace(&text(false), &sf_select(&text(true)));
                assert_eq!(on.contains("var open = sf_sun_shadow(q, nf, l)"), aaa_buildings != 0);
                crate::cache_visibility_test::validate(&on);
            });
        }
    }

    /// The kinds are the shader's own.
    #[test]
    fn a_sheets_glass_is_the_kind_its_panes_are_drawn_as() {
        let text = include_str!("rooms.wgsl");
        for (name, i) in [("HOME", 0), ("SHOP", 1), ("OFFICE", 3), ("TINTED", 4), ("MIRROR", 5)] {
            assert!(text.contains(&format!("const RW_GT_{name}: u32 = {i}u;")));
        }
        assert_eq!(glass_kind("glass-storefront", false), 1);
        assert!([3, 4, 5].contains(&glass_kind("glass-dark", true)));
    }

    /// A 30 x 60 m facade in the plane z = 10 that faces +z, its panes 1.5 m wide, storeys of 4 m with 2.8 m of glass.
    fn tower() -> Mirror {
        Mirror([[-1.0, 0.0, 10.0, 0.0], [1.5, 4.0, 1.0, 2.8], [-20.0, 10.0, 6.0, 66.0], [3.0 + 8.0 * 5.0, 1.0, 0.0, 0.0]])
    }

    fn sun() -> Vec3 {
        Vec3::new(0.3, 0.9, 0.7).normalize()
    }

    fn cell(rows: &[[f32; 4]], x: f32, z: f32) -> [f32; 4] {
        let (x, z) = ((x - rows[0][0]) * rows[0][2], (z - rows[0][1]) * rows[0][2]);
        rows[1 + z as usize * SIDE + x as usize]
    }

    /// The beam falls in front of the facade, away from the sun's side, and nowhere behind it.
    #[test]
    fn the_map_marks_the_cells_under_a_beam() {
        let rows = map(std::iter::once(tower()), Vec3::ZERO, sun());
        assert_eq!(rows.len(), ROWS);
        let first = (1 + SIDE * SIDE) as f32;
        // along is -x here: the glass runs from x = -10 to 20; the light comes down on -x, +z of it
        assert_eq!(cell(&rows, 0.0, 30.0), [first, 0.0, 0.0, 0.0]);
        assert_eq!(cell(&rows, 0.0, -60.0), [0.0; 4], "behind it");
        assert_eq!(cell(&rows, 200.0, 30.0), [0.0; 4], "past its end");
        assert_eq!(cell(&rows, 0.0, 200.0), [0.0; 4], "past the top's light");
        let night = map(std::iter::once(tower()), Vec3::ZERO, Vec3::new(0.0, 0.5, -0.8));
        assert!(night[1..1 + SIDE * SIDE].iter().all(|c| *c == [0.0; 4]), "the sun behind the facade");
    }

    /// Four beams a cell, those of the nearest glass.
    #[test]
    fn a_cell_keeps_the_nearest_mirrors() {
        let back = |k: i32| {
            let mut m = tower();
            m.0[0][2] = 10.0 - 6.0 * k as f32;
            m
        };
        let rows = map((0..6).rev().map(back), Vec3::ZERO, sun());
        let planes: Vec<f32> = cell(&rows, 0.0, 30.0).iter().map(|i| rows[*i as usize][2]).collect();
        assert_eq!(planes, [10.0, 4.0, -2.0, -8.0]);
    }

    fn shader() -> Shader {
        let all = crate::look::sf_select(&format!("{}\n// sf:end\n{}", crate::wgsl!("look_common.wgsl"), include_str!("facade_sun.wgsl")));
        let own = all[all.find("const FSUN_DISC").unwrap()..all.find("// All facades' light at").unwrap()].to_string();
        let slope = all.find("fn glass_pane_slope").unwrap();
        let panes = &all[all.find("const GLASS_PANE_TILT").unwrap()..slope + all[slope..].find("\n}").unwrap() + 3];
        let open = &own[own.find("fn fsun_open").unwrap()..];
        let own = own.replace(&open[..open.find("\n}\n").unwrap() + 3], "fn fsun_open(p: vec3<f32>, q: vec3<f32>, nf: vec3<f32>, l: vec3<f32>) -> f32 { return 1.0; }\n");
        let src = format!(
            "struct Look {{ key_dir: vec4<f32> }};\nstruct RwGlass {{ refl: f32 }};\n@group(0) @binding(0) var<uniform> look: Look;\n\
             @group(0) @binding(1) var<storage, read> fa_ages: array<vec4<f32>>;\nconst FSUN_ROWS: u32 = 4u;\n\
             fn rw_glass_at(kind: u32, group: u32, c: f32) -> RwGlass {{ var g: RwGlass; g.refl = f32(kind) * 0.1; return g; }}\n\
             fn sky_cloud_transmittance(p: vec3<f32>) -> f32 {{ return 1.0; }}\n\
             fn rm_pane_draw(key: vec3<f32>) -> f32 {{ return fract(sin(dot(key, vec3<f32>(12.9898, 78.233, 37.719))) * 43758.5453); }}\n{panes}{own}"
        );
        let s = Shader::new(wgpu::naga::front::wgsl::parse_str(&src).unwrap_or_else(|e| panic!("{}", e.emit_to_string(&src))));
        s.store(&s.global("look"), V::L(vec![V::vec(&sun().extend(1.0).to_array())]));
        s.store(&s.global("fa_ages"), V::L(tower().0.iter().map(|r| V::vec(r)).collect()));
        s
    }

    fn light(s: &Shader, p: Vec3, n: Vec3) -> f32 {
        s.call("fsun_facade", vec![V::U(0), V::vec(&p.to_array()), V::vec(&n.to_array()), V::F(0.0)]).unwrap().f()
    }

    /// On a road 20 m in front: panes of light with dark bands between them, whose mean is the sun's
    /// share on the road times the reflectance times the share of glass; none behind or beside the beam.
    #[test]
    fn a_facade_throws_the_sun_its_glass_mirrors() {
        let s = shader();
        let l = sun();
        // the middle of the glass, at the road's height: (down 36 m) along the mirrored ray
        let down = 36.0 / l.y;
        let middle = Vec3::new(5.0 - l.x * down, 0.0, 10.0 + l.z * down);
        let mut all = vec![];
        for i in 0..24 {
            for k in 0..24 {
                // six panes by four storeys, as the beam lays them on the road
                let (a, b) = ((i as f32 + 0.5) / 24.0 - 0.5, (k as f32 + 0.5) / 24.0 - 0.5);
                all.push(light(&s, middle + Vec3::new(a * 9.0, 0.0, 0.0) + Vec3::new(-l.x, 0.0, l.z) * (b * 16.0 / l.y), Vec3::Y));
            }
        }
        let mean = all.iter().sum::<f32>() / all.len() as f32;
        let flat = l.y * 0.3 * 2.8 / 4.0;
        assert!((mean / flat - 1.0).abs() < 0.12, "{mean} against {flat}");
        let most = all.iter().fold(0.0f32, |a, b| a.max(*b));
        assert!(all.iter().any(|v| *v < 0.2 * flat) && most > 1.1 * flat && most < 3.0 * l.y * 0.3, "it has panes: {most}");
        assert_eq!(light(&s, Vec3::new(0.0, 0.0, 5.0), Vec3::Y), 0.0, "behind the glass");
        assert_eq!(light(&s, middle + Vec3::X * 60.0, Vec3::Y), 0.0, "beside the beam");
        assert_eq!(light(&s, middle, Vec3::Z), 0.0, "a wall that faces away from the glass");
    }

    /// A pane's light along one axis: what the image gains in size it loses in brightness, and past the
    /// focus of a hollow pane it is no more than the pane against the sun's disc.
    #[test]
    fn a_panes_light_keeps_its_energy() {
        let s = shader();
        let axis = |x: f32, grow: f32, blur: f32| s.call("fsun_axis", vec![V::F(x), V::F(0.7), V::F(grow), V::F(blur)]).unwrap().f();
        assert!((axis(0.0, 1.0, 0.01) - 1.0).abs() < 1e-3 && axis(0.8, 1.0, 0.01) == 0.0);
        for (grow, blur) in [(1.0, 0.1), (1.6, 0.1), (0.4, 0.1), (0.0, 0.2), (-0.5, 0.2)] {
            let sum: f32 = (0..4000).map(|i| axis(i as f32 * 0.001 - 2.0, grow, blur) * 0.001).sum();
            assert!((sum / 1.4 - 1.0).abs() < 0.02, "grow {grow}, blur {blur}: {sum}");
        }
    }
}
