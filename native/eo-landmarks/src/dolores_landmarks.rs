//! Hero landmark buildings bordering Mission Dolores Park:
//!
//! 1. **Mission High School** (`ds79`, 3750 18th Street, 1924-1927, John Reid Jr.)
//!    Spanish Baroque / Churrigueresque school facing Dolores Park across 18th St:
//!    tall white stucco bell tower (127 ft / 39 m to dome finial, ~48 m spire),
//!    glazed blue/gold/cream mosaic octagonal dome, 4-story carved tan cast-stone
//!    Churrigueresque central frontispiece, curved Spanish Baroque gable parapet,
//!    flanking white stucco classroom wings with terracotta Spanish clay barrel-tile
//!    hipped and gabled roofs, tall buttressed white stucco auditorium fly-tower
//!    with mission bell-cote, secondary "Baby Tower" cupola, and east cast-stone
//!    top-floor arcaded corner pavilion.
//!
//! 2. **601 Dolores Street** (`260112224`, 1908-1910, Rev. Francis W. Reid)
//!    Historic dark red-brick Gothic Revival church (Mission Park Congregational /
//!    Golden Gate Lutheran Church / "Castle on the Park") at SE corner of 19th St
//!    and Dolores St: steep dark red-brick west-facing nave gable with grand
//!    pointed Gothic window, iconic tall square crenellated red-brick bell tower
//!    with corner buttresses and limestone coping, dark charcoal-slate steep roofs,
//!    and south gabled entrance chapel.
//!
//! 3. **651-655 Dolores Street** (`260108214`, 1916, William H. Crim Jr.)
//!    Second Church of Christ, Scientist ("The Light House") at SE corner of
//!    Cumberland St and Dolores St: warm cream Beaux-Arts neoclassical sanctuary
//!    with 4-column / 3-arch west portico, octagonal clerestory drum with
//!    semicircular Palladian fanlight windows, and massive weathered copper-brown
//!    hemispherical dome.
//!
//! Sources:
//! - Footprints: `public/data/sf/sf-footprints.json.gz` (`ds79`, DataSF, PDDL) and
//!   `public/data/sf/sf-city.json.gz` (`260112224`, `260108214`, OpenStreetMap, ODbL).
//! - Heights & architecture: Wikipedia / NoeHill / SF Planning historic surveys and
//!   Wikimedia Commons CC-licensed photography; unmeasured proportions are INFERRED
//!   to match the surveyed footprints and photographs.
//!
//! Kill switch: `--no-dolores-landmarks` disables both these meshes and their
//! building-record claims, restoring the previous kit output.

use crate::geometry::{Frozen, MeshArrays, Rgb, V3, srgb_hex};
use crate::set::{Structure, plain_material};
use std::f64::consts::PI;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicI8, Ordering};
use std::time::Instant;

/// DataSF footprint record for Mission High School (3750 18th St; erroneously h=39m flat box in pack).
pub const MISSION_HIGH_RECORD: &str = "ds79";
/// OSM footprint record for 601 Dolores St (Mission Park Congregational / Golden Gate Lutheran Church).
pub const DOLORES_BRICK_CHURCH_RECORD: &str = "260112224";
/// OSM footprint record for 651-655 Dolores St (Second Church of Christ, Scientist / "The Light House").
pub const SECOND_CHURCH_RECORD: &str = "260108214";

/// All city building records claimed by Dolores Park surrounding hero landmarks
/// (without `sf-building-` prefix, matching `eo_landmarks::set::claimed_records`).
pub const CLAIMED_RECORDS: [&str; 3] = [
    MISSION_HIGH_RECORD,
    DOLORES_BRICK_CHURCH_RECORD,
    SECOND_CHURCH_RECORD,
];

/// Slice alias for `CLAIMED_RECORDS`.
pub const CLAIMS: &[&str] = &CLAIMED_RECORDS;

/// Process override: -1 = read CLI args (`--no-dolores-landmarks`), 0 = off, 1 = on.
static ENABLED_OVERRIDE: AtomicI8 = AtomicI8::new(-1);

pub fn enabled_in_args(args: &[String]) -> bool {
    !args.iter().any(|a| a == "--no-dolores-landmarks")
}

/// Whether Dolores Park surrounding hero landmarks are enabled (`--no-dolores-landmarks` turns them off).
pub fn enabled() -> bool {
    match ENABLED_OVERRIDE.load(Ordering::Relaxed) {
        0 => false,
        1 => true,
        _ => {
            static FROM_ARGS: OnceLock<bool> = OnceLock::new();
            *FROM_ARGS.get_or_init(|| {
                let args: Vec<String> = std::env::args().collect();
                enabled_in_args(&args)
            })
        }
    }
}

/// Explicitly enable or disable Dolores Park hero landmarks (for CLI wiring and unit tests).
pub fn set_enabled(on: bool) {
    ENABLED_OVERRIDE.store(if on { 1 } else { 0 }, Ordering::Relaxed);
}

/// Building record keys claimed when `enabled()` is true (empty when `--no-dolores-landmarks`).
pub fn claims() -> &'static [&'static str] {
    if enabled() { &CLAIMED_RECORDS } else { &[] }
}

/// Build report for load diagnostics.
#[derive(Clone, Debug)]
pub struct Report {
    pub buildings: usize,
    pub structures: usize,
    pub triangles: usize,
    pub ms: f64,
}

// ---------------------------------------------------------------------------
// Geometry & finish builder (patterned after ferry_building.rs)
// ---------------------------------------------------------------------------

#[derive(Clone, Copy)]
enum Fin {
    Stucco,
    CastStone,
    Trim,
    Terracotta,
    Brick,
    Slate,
    Roof,
    Frame,
    Sash,
    WhiteMetal,
    Glass,
    Mosaic,
    CopperDome,
    Dark,
}

/// (key, kit_finish, cast_shadow, roughness, metalness, env_class)
type FinSpec = (&'static str, Option<&'static str>, bool, f64, f64, &'static str);

const FINISHES: [FinSpec; 14] = [
    ("stucco", Some("float-finish-stucco"), true, 0.86, 0.0, "facade-painted"),
    // Dressed carved sandstone ashlar CC0 relief (white_sandstone_blocks_02, pom_m = 0.010; locked w/ @optics #81)
    ("cast-stone", Some("limestone-ashlar"), true, 0.68, 0.0, "facade-masonry"),
    ("trim", Some("cast-stone-trim"), true, 0.72, 0.0, "facade-masonry"),
    ("terracotta", Some("clay-barrel-tile"), true, 0.70, 0.0, "facade-masonry"),
    // Historic weathered SF common-bond brickwork CC0 scan (brick_wall_006, pom_m = 0.014; locked w/ @optics #81)
    ("brick", Some("brick-common-bond"), true, 0.84, 0.0, "facade-masonry"),
    ("slate", Some("composition-shingle"), true, 0.86, 0.0, "facade-painted"),
    ("roof", Some("asphalt-roof"), true, 0.95, 0.0, "asphalt"),
    ("frame", Some("painted-steel"), true, 0.44, 0.0, "painted-metal"),
    ("sash", Some("painted-white"), false, 0.56, 0.0, "facade-painted"),
    ("white-metal", Some("painted-white"), true, 0.48, 0.0, "facade-painted"),
    // Routed via structure:dolores-landmarks:{glass,mosaic,copper-dome} to @optics PBR handlers (#81)
    ("glass", None, false, 0.055, 0.0, "facade-glass"),
    ("mosaic", None, true, 0.16, 0.04, "facade-masonry"),
    ("copper-dome", None, true, 0.44, 0.24, "facade-masonry"),
    ("dark", None, false, 0.94, 0.0, "facade-masonry"),
];

fn sub(a: V3, b: V3) -> V3 {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}
fn cross(a: V3, b: V3) -> V3 {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}
fn dot(a: V3, b: V3) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}
fn mul(c: Rgb, k: f64) -> Rgb {
    [
        (c[0] * k).clamp(0.0, 1.0),
        (c[1] * k).clamp(0.0, 1.0),
        (c[2] * k).clamp(0.0, 1.0),
    ]
}

fn h01(x: f64, z: f64, salt: i64) -> f64 {
    let (a, b) = ((x * 10.0).round() as i64, (z * 10.0).round() as i64);
    let h = (a.wrapping_mul(73_856_093) ^ b.wrapping_mul(19_349_663) ^ salt.wrapping_mul(83_492_791))
        .rem_euclid(10_007);
    h as f64 / 10_007.0
}

/// Subtle baked sky visibility (downward soffits shaded, verticals crisp, tops open).
fn sky(c: Rgb, n: V3) -> Rgb {
    if n[1] < -0.5 {
        mul(c, 0.62)
    } else if n[1] > 0.5 {
        c
    } else {
        mul(c, 0.95)
    }
}

fn push_quad(m: &mut MeshArrays, a: V3, b: V3, c: V3, d: V3, col: Rgb, want: V3) {
    let n = cross(sub(b, a), sub(d, a));
    let col = sky(col, want);
    if dot(n, want) >= 0.0 {
        m.quad(a, b, c, d, col);
    } else {
        m.quad(d, c, b, a, col);
    }
}

fn push_tri(m: &mut MeshArrays, a: V3, b: V3, c: V3, col: Rgb, want: V3) {
    let n = cross(sub(b, a), sub(c, a));
    let col = sky(col, want);
    if dot(n, want) >= 0.0 {
        m.tri(a, b, c, col);
    } else {
        m.tri(a, c, b, col);
    }
}

/// Orthonormal local plan frame (`u` along primary facade, `n` perpendicular, `base` datum y).
#[derive(Clone, Copy)]
struct Frame {
    o: [f64; 2],
    u: [f64; 2],
    n: [f64; 2],
    base: f64,
}

impl Frame {
    fn at(&self, u: f64, v: f64, y: f64) -> V3 {
        [
            self.o[0] + self.u[0] * u + self.n[0] * v,
            self.base + y,
            self.o[1] + self.u[1] * u + self.n[1] * v,
        ]
    }
    fn dir(&self, du: f64, dv: f64, dy: f64) -> V3 {
        [self.u[0] * du + self.n[0] * dv, dy, self.u[1] * du + self.n[1] * dv]
    }
}

/// A planar wall segment in frame `(u, v)`: from `a` along unit `t` for `len`, facing unit `n`.
#[derive(Clone, Copy)]
struct Wall {
    a: [f64; 2],
    t: [f64; 2],
    n: [f64; 2],
    len: f64,
}

impl Wall {
    fn new(a: [f64; 2], b: [f64; 2], n: [f64; 2]) -> Self {
        let len = (b[0] - a[0]).hypot(b[1] - a[1]).max(1e-6);
        Self {
            a,
            t: [(b[0] - a[0]) / len, (b[1] - a[1]) / len],
            n,
            len,
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum ArchStyle {
    Flat,
    Round,
    Gothic,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum BackKind {
    Glass,
    DarkVoid,
    Louver,
    Door,
}

#[derive(Clone, Copy)]
struct Op {
    s: f64,
    w: f64,
    sill: f64,
    spring: f64,
    arch: ArchStyle,
}

impl Op {
    fn r(&self) -> f64 {
        self.w * 0.5
    }
    fn l(&self) -> f64 {
        self.s - self.r()
    }
    fn rt(&self) -> f64 {
        self.s + self.r()
    }
    fn top(&self) -> f64 {
        match self.arch {
            ArchStyle::Flat => self.spring,
            ArchStyle::Round => self.spring + self.r(),
            // Pointed equilateral/lancet Gothic arch rises 0.72 * w above spring
            ArchStyle::Gothic => self.spring + self.w * 0.72,
        }
    }
    /// Sample point `i` in `0..=segs` along the arch from left (`l, spring`) to right (`rt, spring`).
    fn arch_pt(&self, i: usize, segs: usize) -> (f64, f64) {
        let t = i as f64 / segs as f64;
        match self.arch {
            ArchStyle::Flat => (self.l() + self.w * t, self.spring),
            ArchStyle::Round => {
                let th = PI * (1.0 - t);
                (self.s + self.r() * th.cos(), self.spring + self.r() * th.sin())
            }
            ArchStyle::Gothic => {
                // Two circular arcs meeting at apex (s, spring + 0.72 * w)
                let rise = self.w * 0.72;
                let half = self.r();
                // Circle center offset from midline such that circle passes through (half, 0) and (0, rise)
                let rad = (half * half + rise * rise) / (2.0 * half);
                let cx_off = rad - half; // center at s +/- cx_off
                let apex_th = (rise / rad).asin();
                if t <= 0.5 {
                    let u = t * 2.0; // 0 at left spring -> 1 at apex
                    let ang = u * apex_th;
                    let x = (self.s + cx_off) - rad * ang.cos();
                    let y = self.spring + rad * ang.sin();
                    (x, y)
                } else {
                    let u = (1.0 - t) * 2.0; // 1 at apex -> 0 at right spring
                    let ang = u * apex_th;
                    let x = (self.s - cx_off) + rad * ang.cos();
                    let y = self.spring + rad * ang.sin();
                    (x, y)
                }
            }
        }
    }
}

const ARCH_SEGS: usize = 12;

struct MeshPool {
    meshes: Vec<MeshArrays>,
}

impl MeshPool {
    fn new() -> Self {
        let meshes = FINISHES
            .iter()
            .map(|(k, ..)| MeshArrays::new(&format!("dolores-landmarks:{k}")))
            .collect();
        Self { meshes }
    }

    fn into_structures(self) -> (Vec<Structure>, usize) {
        let mut out = Vec::new();
        let mut tris = 0usize;
        for (i, m) in self.meshes.into_iter().enumerate() {
            if m.triangles() == 0 {
                continue;
            }
            let (key, kit, cast, rough, metal, env) = FINISHES[i];
            let frozen: Frozen = m.freeze();
            tris += frozen.triangles();
            out.push(Structure {
                name: format!("dolores-landmarks:{key}"),
                cast,
                footway: false,
                kit: kit.map(str::to_string),
                material: plain_material(rough, metal, env),
                mesh: frozen,
            });
        }
        (out, tris)
    }
}

struct Palette {
    stucco: Rgb,
    cast_stone: Rgb,
    trim: Rgb,
    terracotta: Rgb,
    brick: Rgb,
    slate: Rgb,
    roof: Rgb,
    frame: Rgb,
    sash: Rgb,
    mullion_fin: Fin,
    white_metal: Rgb,
    glass: Rgb,
    blind: Rgb,
    dark: Rgb,
}

struct B<'a> {
    f: Frame,
    pool: &'a mut MeshPool,
    pal: Palette,
}

impl<'a> B<'a> {
    fn mesh(&mut self, k: Fin) -> &mut MeshArrays {
        &mut self.pool.meshes[k as usize]
    }

    fn tone(&self, k: Fin) -> Rgb {
        match k {
            Fin::Stucco => self.pal.stucco,
            Fin::CastStone => self.pal.cast_stone,
            Fin::Trim => self.pal.trim,
            Fin::Terracotta => self.pal.terracotta,
            Fin::Brick => self.pal.brick,
            Fin::Slate => self.pal.slate,
            Fin::Roof => self.pal.roof,
            Fin::Frame => self.pal.frame,
            Fin::Sash => self.pal.sash,
            Fin::WhiteMetal => self.pal.white_metal,
            Fin::Glass => self.pal.glass,
            Fin::Mosaic => [1.0, 1.0, 1.0],
            Fin::CopperDome => srgb_hex(0x6d503a),
            Fin::Dark => self.pal.dark,
        }
    }

    fn p(&self, w: &Wall, s: f64, y: f64, d: f64) -> V3 {
        self.f.at(
            w.a[0] + w.t[0] * s + w.n[0] * d,
            w.a[1] + w.t[1] * s + w.n[1] * d,
            y,
        )
    }

    fn wn(&self, w: &Wall, k: f64) -> V3 {
        self.f.dir(w.n[0] * k, w.n[1] * k, 0.0)
    }

    fn wt(&self, w: &Wall, k: f64) -> V3 {
        self.f.dir(w.t[0] * k, w.t[1] * k, 0.0)
    }

    /// Frame-aligned axis box `[u0, u1] x [v0, v1] x [y0, y1]`.
    fn uvbox(&mut self, k: Fin, u: [f64; 2], v: [f64; 2], y: [f64; 2], col: Rgb) {
        let f = self.f;
        let p = |ui: usize, vi: usize, yi: usize| f.at(u[ui], v[vi], y[yi]);
        let (nu, nv, ny) = (f.dir(1.0, 0.0, 0.0), f.dir(0.0, 1.0, 0.0), [0.0, 1.0, 0.0]);
        let neg = |a: V3| [-a[0], -a[1], -a[2]];
        let m = self.mesh(k);
        // -v face, +v face, -u face, +u face, +y top, -y bottom
        push_quad(m, p(0, 0, 0), p(1, 0, 0), p(1, 0, 1), p(0, 0, 1), col, neg(nv));
        push_quad(m, p(1, 1, 0), p(0, 1, 0), p(0, 1, 1), p(1, 1, 1), col, nv);
        push_quad(m, p(0, 1, 0), p(0, 0, 0), p(0, 0, 1), p(0, 1, 1), col, neg(nu));
        push_quad(m, p(1, 0, 0), p(1, 1, 0), p(1, 1, 1), p(1, 0, 1), col, nu);
        push_quad(m, p(0, 0, 1), p(1, 0, 1), p(1, 1, 1), p(0, 1, 1), col, ny);
        push_quad(m, p(0, 1, 0), p(1, 1, 0), p(1, 0, 0), p(0, 0, 0), col, neg(ny));
    }

    /// Wall-aligned box on `w`: `s[0..1]` along wall, `y[0..1]`, `d[0..1]` out of wall face.
    #[allow(clippy::too_many_arguments)]
    fn wbox(&mut self, k: Fin, w: &Wall, s: [f64; 2], y: [f64; 2], d: [f64; 2], back: bool, bottom: bool, tone: f64) {
        let col = mul(self.tone(k), tone);
        self.wbox_col(k, w, s, y, d, back, bottom, col);
    }

    #[allow(clippy::too_many_arguments)]
    fn wbox_col(&mut self, k: Fin, w: &Wall, s: [f64; 2], y: [f64; 2], d: [f64; 2], back: bool, bottom: bool, col: Rgb) {
        let pts: Vec<V3> = (0..8)
            .map(|q| self.p(w, s[q & 1], y[(q >> 1) & 1], d[(q >> 2) & 1]))
            .collect();
        let (nt, nn, up) = (self.wt(w, 1.0), self.wn(w, 1.0), [0.0, 1.0, 0.0]);
        let neg = |v: V3| [-v[0], -v[1], -v[2]];
        let m = self.mesh(k);
        push_quad(m, pts[4], pts[5], pts[7], pts[6], col, nn);
        if back {
            push_quad(m, pts[0], pts[1], pts[3], pts[2], col, neg(nn));
        }
        push_quad(m, pts[1], pts[5], pts[7], pts[3], col, nt);
        push_quad(m, pts[0], pts[4], pts[6], pts[2], col, neg(nt));
        push_quad(m, pts[2], pts[3], pts[7], pts[6], col, up);
        if bottom {
            push_quad(m, pts[0], pts[1], pts[5], pts[4], col, neg(up));
        }
    }

    /// Wall panel over `s[0..1]` x `y[0..1]` with `ops` cut cleanly out (single horizontal tier).
    #[allow(clippy::too_many_arguments)]
    fn panel(&mut self, k: Fin, w: &Wall, s: [f64; 2], y: [f64; 2], d: f64, ops: &[Op], tone: f64) {
        let col = mul(self.tone(k), tone);
        let want = self.wn(w, 1.0);
        let mut ops: Vec<Op> = ops.iter().copied().filter(|o| o.rt() > s[0] && o.l() < s[1]).collect();
        ops.sort_by(|a, b| a.s.total_cmp(&b.s));
        let mut cur = s[0];
        let mut quads: Vec<[V3; 4]> = Vec::new();
        let mut tris: Vec<[V3; 3]> = Vec::new();
        for o in &ops {
            let (l, r) = (o.l().max(s[0]), o.rt().min(s[1]));
            if l > cur + 1e-5 {
                quads.push([
                    self.p(w, cur, y[0], d),
                    self.p(w, l, y[0], d),
                    self.p(w, l, y[1], d),
                    self.p(w, cur, y[1], d),
                ]);
            }
            if o.sill > y[0] + 1e-5 {
                quads.push([
                    self.p(w, l, y[0], d),
                    self.p(w, r, y[0], d),
                    self.p(w, r, o.sill, d),
                    self.p(w, l, o.sill, d),
                ]);
            }
            if y[1] > o.top() + 1e-5 {
                quads.push([
                    self.p(w, l, o.top(), d),
                    self.p(w, r, o.top(), d),
                    self.p(w, r, y[1], d),
                    self.p(w, l, y[1], d),
                ]);
            }
            if o.arch != ArchStyle::Flat {
                let (cl, cr) = (self.p(w, l, o.top(), d), self.p(w, r, o.top(), d));
                for i in 0..ARCH_SEGS {
                    let (x0, y0) = o.arch_pt(i, ARCH_SEGS);
                    let (x1, y1) = o.arch_pt(i + 1, ARCH_SEGS);
                    let corner = if i < ARCH_SEGS / 2 { cl } else { cr };
                    tris.push([corner, self.p(w, x0, y0, d), self.p(w, x1, y1, d)]);
                }
                if o.arch == ArchStyle::Gothic {
                    // Fill tiny triangle between cl, cr and apex
                    let (xa, ya) = o.arch_pt(ARCH_SEGS / 2, ARCH_SEGS);
                    tris.push([cl, self.p(w, xa, ya, d), cr]);
                }
            }
            cur = r;
        }
        if s[1] > cur + 1e-5 {
            quads.push([
                self.p(w, cur, y[0], d),
                self.p(w, s[1], y[0], d),
                self.p(w, s[1], y[1], d),
                self.p(w, cur, y[1], d),
            ]);
        }
        let m = self.mesh(k);
        for [a, b, c, e] in quads {
            push_quad(m, a, b, c, e, col, want);
        }
        for [a, b, c] in tris {
            push_tri(m, a, b, c, col, want);
        }
    }

    /// Panel split into horizontal bands at `splits` so stacked stories never overlap in s.
    #[allow(clippy::too_many_arguments)]
    fn panel_bands(&mut self, k: Fin, w: &Wall, s: [f64; 2], y: [f64; 2], splits: &[f64], d: f64, ops: &[Op], tone: f64) {
        let mut edges = vec![y[0]];
        edges.extend(splits.iter().copied().filter(|v| *v > y[0] + 1e-4 && *v < y[1] - 1e-4));
        edges.push(y[1]);
        for band in edges.windows(2) {
            let mine: Vec<Op> = ops
                .iter()
                .copied()
                .filter(|o| {
                    let mid = (o.sill + o.top()) * 0.5;
                    mid >= band[0] && mid < band[1]
                })
                .collect();
            self.panel(k, w, s, [band[0], band[1]], d, &mine, tone);
        }
    }

    /// Recessed opening with darkened reveal, glass/void/louver/door backing, mullions & optional trim.
    #[allow(clippy::too_many_arguments)]
    fn opening(
        &mut self,
        reveal_fin: Fin,
        w: &Wall,
        o: &Op,
        reveal_m: f64,
        back: BackKind,
        cols: usize,
        rows: usize,
        sill_fin: Option<Fin>,
        arch_band: Option<(Fin, f64, f64)>,
    ) {
        let d0 = 0.0;
        let d1 = -reveal_m;
        // Reveal jambs, sill, lintel/arch soffit with baked reveal AO
        let col_deep = mul(self.tone(reveal_fin), 0.56);
        let col_sill = mul(self.tone(reveal_fin), 0.85);
        let (nt, up) = (self.wt(w, 1.0), [0.0, 1.0, 0.0]);
        let jl = [
            self.p(w, o.l(), o.sill, d0),
            self.p(w, o.l(), o.spring, d0),
            self.p(w, o.l(), o.spring, d1),
            self.p(w, o.l(), o.sill, d1),
        ];
        let jr = [
            self.p(w, o.rt(), o.sill, d0),
            self.p(w, o.rt(), o.spring, d0),
            self.p(w, o.rt(), o.spring, d1),
            self.p(w, o.rt(), o.sill, d1),
        ];
        let sl = [
            self.p(w, o.l(), o.sill, d0),
            self.p(w, o.rt(), o.sill, d0),
            self.p(w, o.rt(), o.sill, d1),
            self.p(w, o.l(), o.sill, d1),
        ];
        let mut soffit: Vec<(V3, V3, V3, V3, V3)> = Vec::new();
        if o.arch != ArchStyle::Flat {
            for i in 0..ARCH_SEGS {
                let (x0, y0) = o.arch_pt(i, ARCH_SEGS);
                let (x1, y1) = o.arch_pt(i + 1, ARCH_SEGS);
                let dx = x1 - x0;
                let dy = y1 - y0;
                let len = dx.hypot(dy).max(1e-6);
                // Inward normal into opening (pointing down/center)
                let it = self.wt(w, dy / len);
                let inward = [it[0], -dx / len, it[2]];
                soffit.push((
                    self.p(w, x0, y0, d0),
                    self.p(w, x1, y1, d0),
                    self.p(w, x1, y1, d1),
                    self.p(w, x0, y0, d1),
                    inward,
                ));
            }
        }
        let lintel = [
            self.p(w, o.l(), o.spring, d0),
            self.p(w, o.rt(), o.spring, d0),
            self.p(w, o.rt(), o.spring, d1),
            self.p(w, o.l(), o.spring, d1),
        ];
        {
            let m = self.mesh(reveal_fin);
            push_quad(m, jl[0], jl[1], jl[2], jl[3], col_deep, nt);
            push_quad(m, jr[0], jr[1], jr[2], jr[3], col_deep, [-nt[0], -nt[1], -nt[2]]);
            if o.sill > 0.2 {
                push_quad(m, sl[0], sl[1], sl[2], sl[3], col_sill, up);
            }
            if o.arch != ArchStyle::Flat {
                for (a, b, c, e, n) in soffit {
                    push_quad(m, a, b, c, e, mul(col_deep, 0.88), n);
                }
            } else {
                push_quad(m, lintel[0], lintel[1], lintel[2], lintel[3], mul(col_deep, 0.82), [0.0, -1.0, 0.0]);
            }
        }

        // Back pane
        match back {
            BackKind::Glass => {
                self.glass_lights(w, o, d1, cols.max(1), rows.max(1));
                self.mullions(w, o, d1, cols.max(1), rows.max(1));
            }
            BackKind::DarkVoid => {
                self.flat_pane(Fin::Dark, w, o, d1, self.pal.dark);
            }
            BackKind::Louver => {
                self.flat_pane(Fin::Dark, w, o, d1, self.pal.dark);
                // Slanted louvers across the opening
                let slats = ((o.spring - o.sill) / 0.28).round().max(3.0) as usize;
                for k in 0..slats {
                    let sy = o.sill + (o.spring - o.sill) * (k as f64 + 0.5) / slats as f64;
                    self.wbox(Fin::Frame, w, [o.l() + 0.06, o.rt() - 0.06], [sy - 0.04, sy + 0.05], [d1 + 0.02, d1 + 0.14], false, true, 0.72);
                }
                if o.arch != ArchStyle::Flat {
                    self.mullions(w, o, d1 + 0.02, 2, 1);
                }
            }
            BackKind::Door => {
                let door_top = (o.spring - 0.15).max(o.sill + 2.2).min(o.spring);
                // Deeply shadowed dark mahogany/bronze double door inside recessed portal
                let door_col = srgb_hex(0x18130f);
                self.wbox_col(Fin::Dark, w, [o.l() + 0.04, o.rt() - 0.04], [o.sill, door_top], [d1 - 0.04, d1 + 0.04], false, false, door_col);
                // Recessed dark portal frame & center meeting stile + transom bar
                self.wbox(Fin::Frame, w, [o.l(), o.l() + 0.10], [o.sill, door_top], [d1 + 0.04, d1 + 0.14], false, false, 0.65);
                self.wbox(Fin::Frame, w, [o.rt() - 0.10, o.rt()], [o.sill, door_top], [d1 + 0.04, d1 + 0.14], false, false, 0.65);
                self.wbox(Fin::Frame, w, [o.s - 0.06, o.s + 0.06], [o.sill, door_top], [d1 + 0.04, d1 + 0.12], false, false, 0.72);
                self.wbox(Fin::Frame, w, [o.l(), o.rt()], [door_top - 0.09, door_top + 0.09], [d1 + 0.02, d1 + 0.18], false, true, 0.78);
                if o.arch != ArchStyle::Flat {
                    let transom = Op { s: o.s, w: o.w, sill: door_top, spring: o.spring, arch: o.arch };
                    self.glass_lights(w, &transom, d1 + 0.02, 2, 1);
                    self.mullions(w, &transom, d1 + 0.02, 2, 1);
                }
            }
        }

        // Projecting sill ledge
        if let Some(sf) = sill_fin {
            self.wbox(sf, w, [o.l() - 0.14, o.rt() + 0.14], [o.sill - 0.16, o.sill + 0.02], [0.0, 0.16], false, true, 1.0);
        }

        // Optional proud archivolt band around arch
        if let Some((af, band, proud)) = arch_band {
            if o.arch != ArchStyle::Flat {
                self.archivolt(af, w, o, band, proud, 0.0);
            }
        }
    }

    fn flat_pane(&mut self, k: Fin, w: &Wall, o: &Op, d: f64, col: Rgb) {
        let want = self.wn(w, 1.0);
        let r = [
            self.p(w, o.l(), o.sill, d),
            self.p(w, o.rt(), o.sill, d),
            self.p(w, o.rt(), o.spring, d),
            self.p(w, o.l(), o.spring, d),
        ];
        let ctr = self.p(w, o.s, o.spring, d);
        let pts: Vec<V3> = (0..=ARCH_SEGS)
            .map(|i| {
                let (x, y) = o.arch_pt(i, ARCH_SEGS);
                self.p(w, x, y, d)
            })
            .collect();
        let m = self.mesh(k);
        push_quad(m, r[0], r[1], r[2], r[3], col, want);
        if o.arch != ArchStyle::Flat {
            for i in 0..ARCH_SEGS {
                push_tri(m, ctr, pts[i], pts[i + 1], col, want);
            }
        }
    }

    /// Multi-pane reflective float glass with per-pane hand-set tilt, varied interior roller shades/blinds,
    /// and subtle leaded stained-glass jewel tones on Gothic cathedral arches.
    fn glass_lights(&mut self, w: &Wall, o: &Op, d: f64, cols: usize, rows: usize) {
        let want = self.wn(w, 1.0);
        let wt = self.wt(w, 1.0);
        let base = self.pal.glass;
        let blind = self.pal.blind;
        let c = self.p(w, o.s, o.spring, 0.0);
        // Per-window organic shade pull depth (28% of windows show partial warm-cream/putty roller shades at top)
        let win_h = h01(c[0], c[2], 197);
        let shade_drop = if o.arch == ArchStyle::Flat && win_h < 0.28 {
            0.22 + 0.34 * h01(c[0], c[2], 389)
        } else {
            0.0
        };
        let shade_tone = 0.80 + 0.28 * h01(c[0], c[2], 461);
        let is_gothic = o.arch == ArchStyle::Gothic;
        let pick = |idx: i64, row_top_frac: f64| -> Rgb {
            if is_gothic {
                // Deep leaded cathedral stained-glass jewel tones so bright limestone rose tracery pops crisply (dolores-church-601)
                let g = h01(c[0], c[2], 173 + idx * 11);
                let jewel = if g < 0.24 {
                    srgb_hex(0x2a2317) // deep antique amber glass
                } else if g < 0.50 {
                    srgb_hex(0x162129) // deep leaded slate-blue
                } else if g < 0.72 {
                    srgb_hex(0x1e261d) // deep sage cathedral glass
                } else {
                    srgb_hex(0x271a1a) // deep antique ruby-umber
                };
                mul(jewel, 0.76 + 0.44 * h01(c[0], c[2], 293 + idx * 7))
            } else if shade_drop > 0.0 && (1.0 - row_top_frac) < shade_drop {
                // Subtle interior roller blind / curtain catching soft interior daylight behind glass
                mul(blind, shade_tone * (0.90 + 0.16 * h01(c[0], c[2], 313 + idx)))
            } else {
                // Deep sky-reflecting float glass with varied dark classroom room depth behind each pane
                let t = h01(c[0], c[2], 251 + idx * 5);
                let room_depth = 0.65 + 0.85 * t;
                let warm_hint = if h01(c[0], c[2], 617 + idx) < 0.16 { 1.15 } else { 1.0 };
                [
                    (base[0] * room_depth * warm_hint).min(1.0),
                    (base[1] * room_depth * (0.96 + 0.08 * t)).min(1.0),
                    (base[2] * room_depth * (1.02 + 0.10 * (1.0 - t))).min(1.0),
                ]
            }
        };
        let pane_nrm = |idx: i64| -> V3 {
            // Subtle hand-set glass pane bow & tilt (+/- 0.05 rad) so adjacent lights catch distinct sky reflections
            let tx = (h01(c[0], c[2], 541 + 9 * idx) - 0.5) * 0.052;
            let ty = (h01(c[0], c[2], 659 + 13 * idx) - 0.5) * 0.048 + 0.024;
            let nx = want[0] + wt[0] * tx;
            let ny = want[1] + ty;
            let nz = want[2] + wt[2] * tx;
            let l = (nx * nx + ny * ny + nz * nz).sqrt().max(1e-9);
            [nx / l, ny / l, nz / l]
        };
        let mut quads: Vec<([V3; 4], Rgb, V3)> = Vec::new();
        let mut tris: Vec<([V3; 3], Rgb, V3)> = Vec::new();
        let mut idx = 0i64;
        if o.spring > o.sill + 0.05 {
            for r in 0..rows {
                let y0 = o.sill + (o.spring - o.sill) * r as f64 / rows as f64;
                let y1 = o.sill + (o.spring - o.sill) * (r + 1) as f64 / rows as f64;
                let row_frac = (r as f64 + 0.5) / rows as f64;
                for cc in 0..cols {
                    let s0 = o.l() + o.w * cc as f64 / cols as f64;
                    let s1 = o.l() + o.w * (cc + 1) as f64 / cols as f64;
                    quads.push((
                        [
                            self.p(w, s0, y0, d),
                            self.p(w, s1, y0, d),
                            self.p(w, s1, y1, d),
                            self.p(w, s0, y1, d),
                        ],
                        pick(idx, row_frac),
                        pane_nrm(idx),
                    ));
                    idx += 1;
                }
            }
        }
        if o.arch != ArchStyle::Flat {
            let ctr = self.p(w, o.s, o.spring, d);
            for k in 0..ARCH_SEGS {
                let (x0, y0) = o.arch_pt(k, ARCH_SEGS);
                let (x1, y1) = o.arch_pt(k + 1, ARCH_SEGS);
                let sec = (k * 3 / ARCH_SEGS) as i64;
                tris.push((
                    [ctr, self.p(w, x0, y0, d), self.p(w, x1, y1, d)],
                    pick(100 + sec, 0.95),
                    pane_nrm(100 + sec),
                ));
            }
        }
        let m = self.mesh(Fin::Glass);
        for (q, col, nrm) in quads {
            let gn = cross(sub(q[1], q[0]), sub(q[3], q[0]));
            let col = sky(col, want);
            if dot(gn, want) >= 0.0 {
                m.quad_n(q[0], q[1], q[2], q[3], col, nrm);
            } else {
                m.quad_n(q[3], q[2], q[1], q[0], col, nrm);
            }
        }
        for (t, col, nrm) in tris {
            let gn = cross(sub(t[1], t[0]), sub(t[2], t[0]));
            let col = sky(col, want);
            let (a, b, e) = if dot(gn, want) >= 0.0 {
                (t[0], t[1], t[2])
            } else {
                (t[0], t[2], t[1])
            };
            let (ia, ib, ic) = (m.vertex(a, nrm, col), m.vertex(b, nrm, col), m.vertex(e, nrm, col));
            m.tri_idx(ia, ib, ic);
        }
    }

    fn mullions(&mut self, w: &Wall, o: &Op, d: f64, cols: usize, rows: usize) {
        let mf = self.pal.mullion_fin;
        let outer = 0.105;
        let bw = 0.064;
        let dd = [d, d + 0.11];
        // Recessed dark inner shadow frame behind sunlit white muntins (05-mission-high.jpg / mhs_2026_2.jpg!)
        self.wbox(Fin::Frame, w, [o.l(), o.l() + 0.05], [o.sill, o.spring], [d + 0.08, d + 0.16], false, false, 0.72);
        self.wbox(Fin::Frame, w, [o.rt() - 0.05, o.rt()], [o.sill, o.spring], [d + 0.08, d + 0.16], false, false, 0.72);
        // Crisp outer perimeter sash frame
        self.wbox(mf, w, [o.l(), o.l() + outer], [o.sill, o.spring], dd, false, false, 1.0);
        self.wbox(mf, w, [o.rt() - outer, o.rt()], [o.sill, o.spring], dd, false, false, 1.0);
        self.wbox(mf, w, [o.l(), o.rt()], [o.sill, o.sill + outer], dd, false, false, 1.0);
        if o.arch == ArchStyle::Flat {
            self.wbox(mf, w, [o.l(), o.rt()], [o.spring - outer, o.spring], dd, false, true, 1.0);
        } else {
            self.wbox(mf, w, [o.l(), o.rt()], [o.spring - 0.075, o.spring + 0.075], dd, false, true, 1.0);
        }
        for c in 1..cols {
            let s = o.l() + o.w * c as f64 / cols as f64;
            let top = if o.arch == ArchStyle::Flat {
                o.spring
            } else {
                let mut best_y = o.spring;
                for i in 0..ARCH_SEGS {
                    let (x0, y0) = o.arch_pt(i, ARCH_SEGS);
                    let (x1, y1) = o.arch_pt(i + 1, ARCH_SEGS);
                    if (s >= x0 && s <= x1) || (s >= x1 && s <= x0) {
                        let frac = if (x1 - x0).abs() > 1e-6 { (s - x0) / (x1 - x0) } else { 0.5 };
                        best_y = y0 + (y1 - y0) * frac.clamp(0.0, 1.0);
                        break;
                    }
                }
                best_y
            };
            self.wbox(mf, w, [s - bw * 0.5, s + bw * 0.5], [o.sill, top - 0.02], dd, false, false, 1.0);
        }
        for r in 1..rows {
            let ry = o.sill + (o.spring - o.sill) * r as f64 / rows as f64;
            // Slightly bolder double-hung meeting rail in the middle
            let rh = if rows >= 2 && r == rows / 2 { bw * 0.72 } else { bw * 0.46 };
            self.wbox(mf, w, [o.l(), o.rt()], [ry - rh, ry + rh], dd, false, true, 1.0);
        }
        // Radiating semicircular Palladian fanlight muntins + concentric inner lunette ring inside round arches (651 Dolores St!)
        if o.arch == ArchStyle::Round && o.w >= 2.2 {
            let col = mul(self.tone(mf), 1.04);
            let up = self.wn(w, 1.0);
            let md = d + 0.14;
            let hub = self.p(w, o.s, o.spring + 0.02, md);
            let rims: Vec<V3> = (1..6)
                .map(|k| {
                    let ang = PI * k as f64 / 6.0;
                    self.p(w, o.s + (o.r() - 0.04) * ang.cos(), o.spring + (o.r() - 0.04) * ang.sin(), md)
                })
                .collect();
            let ring_r = o.r() * 0.50;
            let inner_arc: Vec<V3> = (0..=8)
                .map(|k| {
                    let ang = PI * k as f64 / 8.0;
                    self.p(w, o.s + ring_r * ang.cos(), o.spring + ring_r * ang.sin(), md)
                })
                .collect();
            let m = self.mesh(mf);
            for rim in rims {
                m.beam_up(hub, rim, 0.095, 0.08, col, Some(up));
            }
            for seg in inner_arc.windows(2) {
                m.beam_up(seg[0], seg[1], 0.085, 0.075, col, Some(up));
            }
        }
        // Crisp high-contrast Gothic Y-tracery & radiating rose-wheel medallion inside pointed Gothic arches (601 Dolores St!)
        if o.arch == ArchStyle::Gothic && o.w >= 1.8 {
            let col = mul(self.tone(mf), 1.12);
            let up = self.wn(w, 1.0);
            let md = d + 0.12;
            let apex = self.p(w, o.s, o.top() - 0.08, md);
            let mid_sp = self.p(w, o.s, o.spring + 0.04, md);
            let (xl, yl) = o.arch_pt(ARCH_SEGS / 4, ARCH_SEGS);
            let (xr, yr) = o.arch_pt(3 * ARCH_SEGS / 4, ARCH_SEGS);
            let pl = self.p(w, xl, yl, md);
            let pr = self.p(w, xr, yr, md);
            let rose_y = o.spring + (o.top() - o.spring) * 0.46;
            let fork = self.p(w, o.s, rose_y, md);
            let rose_pts: Vec<V3> = if o.w >= 3.5 {
                let rr = o.w * 0.22;
                (0..12)
                    .map(|i| {
                        let a = 2.0 * PI * i as f64 / 12.0;
                        self.p(w, o.s + rr * a.cos(), rose_y + rr * a.sin(), md + 0.02)
                    })
                    .collect()
            } else {
                Vec::new()
            };
            let m = self.mesh(mf);
            m.beam_up(mid_sp, fork, 0.14, 0.12, col, Some(up));
            m.beam_up(fork, pl, 0.13, 0.11, col, Some(up));
            m.beam_up(fork, pr, 0.13, 0.11, col, Some(up));
            m.beam_up(fork, apex, 0.12, 0.10, col, Some(up));
            if !rose_pts.is_empty() {
                let rsegs = rose_pts.len();
                for i in 0..rsegs {
                    let p0 = rose_pts[i];
                    let p1 = rose_pts[(i + 1) % rsegs];
                    m.beam_up(p0, p1, 0.135, 0.11, col, Some(up));
                    if i % 2 == 0 {
                        m.beam_up(fork, p0, 0.09, 0.085, col, Some(up));
                    }
                }
            }
        }
    }

    fn archivolt(&mut self, k: Fin, w: &Wall, o: &Op, band: f64, proud: f64, d: f64) {
        let col = self.tone(k);
        let want = self.wn(w, 1.0);
        let mut faces: Vec<([V3; 4], V3)> = Vec::new();
        for i in 0..ARCH_SEGS {
            let (x0, y0) = o.arch_pt(i, ARCH_SEGS);
            let (x1, y1) = o.arch_pt(i + 1, ARCH_SEGS);
            let (dx, dy) = (x1 - x0, y1 - y0);
            let len = dx.hypot(dy).max(1e-6);
            // Outward normal in wall (s, y) plane: (-dy, dx) / len
            let (ox, oy) = (-dy / len, dx / len);
            let (x0o, y0o) = (x0 + ox * band, y0 + oy * band);
            let (x1o, y1o) = (x1 + ox * band, y1 + oy * band);
            // Front band face
            faces.push((
                [
                    self.p(w, x0, y0, d + proud),
                    self.p(w, x1, y1, d + proud),
                    self.p(w, x1o, y1o, d + proud),
                    self.p(w, x0o, y0o, d + proud),
                ],
                want,
            ));
            let out_dir = {
                let t = self.wt(w, ox);
                [t[0], oy, t[2]]
            };
            faces.push((
                [
                    self.p(w, x0o, y0o, d),
                    self.p(w, x1o, y1o, d),
                    self.p(w, x1o, y1o, d + proud),
                    self.p(w, x0o, y0o, d + proud),
                ],
                out_dir,
            ));
            faces.push((
                [
                    self.p(w, x0, y0, d),
                    self.p(w, x1, y1, d),
                    self.p(w, x1, y1, d + proud),
                    self.p(w, x0, y0, d + proud),
                ],
                [-out_dir[0], -out_dir[1], -out_dir[2]],
            ));
        }
        let m = self.mesh(k);
        for ([a, b, c, e], n) in faces {
            push_quad(m, a, b, c, e, col, n);
        }
    }

    /// Hipped roof over `[u0, u1] x [v0, v1]` with eave overhang, shadowed soffit, and ridge cap.
    #[allow(clippy::too_many_arguments)]
    fn hipped_roof(&mut self, k: Fin, u: [f64; 2], v: [f64; 2], y_eave: f64, y_ridge: f64, overhang: f64, ridge_along_u: bool) {
        let col = self.tone(k);
        let u0 = u[0] - overhang;
        let u1 = u[1] + overhang;
        let v0 = v[0] - overhang;
        let v1 = v[1] + overhang;
        let du = u1 - u0;
        let dv = v1 - v0;
        let f = self.f;
        let m = self.mesh(k);
        if ridge_along_u {
            let inset = (dv * 0.45).min(du * 0.35);
            let vc = (v0 + v1) * 0.5;
            let ru0 = u0 + inset;
            let ru1 = u1 - inset;
            if matches!(k, Fin::Terracotta) {
                // Subdivided weathered sun-baked Spanish clay tile slope strips (subtle kiln-fired sienna/umber variation + darker eave band)
                let strips = ((ru1 - ru0) / 1.5).round().clamp(4.0, 44.0) as usize;
                let n_south = f.dir(0.0, -1.0, 1.4);
                let n_north = f.dir(0.0, 1.0, 1.4);
                // Hip triangles at west & east ends of the south/north faces
                push_tri(m, f.at(u0, v0, y_eave), f.at(ru0, v0, y_eave), f.at(ru0, vc, y_ridge), mul(col, 0.90), n_south);
                push_tri(m, f.at(ru1, v0, y_eave), f.at(u1, v0, y_eave), f.at(ru1, vc, y_ridge), mul(col, 0.94), n_south);
                push_tri(m, f.at(ru0, v1, y_eave), f.at(u0, v1, y_eave), f.at(ru0, vc, y_ridge), mul(col, 0.92), n_north);
                push_tri(m, f.at(u1, v1, y_eave), f.at(ru1, v1, y_eave), f.at(ru1, vc, y_ridge), mul(col, 0.90), n_north);
                let v_mid = v0 + (vc - v0) * 0.32;
                let y_mid = y_eave + (y_ridge - y_eave) * 0.32;
                for i in 0..strips {
                    let xa = ru0 + (ru1 - ru0) * i as f64 / strips as f64;
                    let xb = ru0 + (ru1 - ru0) * (i + 1) as f64 / strips as f64;
                    let h = h01(xa, vc, 719 + i as i64 * 13);
                    let warm = 0.86 + 0.24 * h;
                    let tint = [
                        (col[0] * warm * (0.96 + 0.08 * h)).min(1.0),
                        (col[1] * warm * (0.92 + 0.12 * (1.0 - h))).min(1.0),
                        (col[2] * warm * 0.95).min(1.0),
                    ];
                    // Darker weathered clay near the eave, slightly sun-baked clay higher toward the ridge
                    push_quad(m, f.at(xa, v0, y_eave), f.at(xb, v0, y_eave), f.at(xb, v_mid, y_mid), f.at(xa, v_mid, y_mid), mul(tint, 0.84), n_south);
                    push_quad(m, f.at(xa, v_mid, y_mid), f.at(xb, v_mid, y_mid), f.at(xb, vc, y_ridge), f.at(xa, vc, y_ridge), mul(tint, 1.02), n_south);
                    push_quad(m, f.at(xb, v1, y_eave), f.at(xa, v1, y_eave), f.at(xa, vc, y_ridge), f.at(xb, vc, y_ridge), mul(tint, 0.94), n_north);
                }
            } else {
                // South slope (v0 -> vc), North slope (v1 -> vc)
                push_quad(m, f.at(u0, v0, y_eave), f.at(u1, v0, y_eave), f.at(ru1, vc, y_ridge), f.at(ru0, vc, y_ridge), col, f.dir(0.0, -1.0, 1.4));
                push_quad(m, f.at(u1, v1, y_eave), f.at(u0, v1, y_eave), f.at(ru0, vc, y_ridge), f.at(ru1, vc, y_ridge), col, f.dir(0.0, 1.0, 1.4));
            }
            push_tri(m, f.at(u0, v1, y_eave), f.at(u0, v0, y_eave), f.at(ru0, vc, y_ridge), mul(col, 0.92), f.dir(-1.0, 0.0, 1.4));
            push_tri(m, f.at(u1, v0, y_eave), f.at(u1, v1, y_eave), f.at(ru1, vc, y_ridge), mul(col, 0.92), f.dir(1.0, 0.0, 1.4));
            // Deeply shadowed underside soffit for crisp eave overhang line
            push_quad(m, f.at(u0, v0, y_eave), f.at(u0, v1, y_eave), f.at(u1, v1, y_eave), f.at(u1, v0, y_eave), mul(col, 0.36), [0.0, -1.0, 0.0]);
            // Dense sloped barrel-tile rib rows, scalloped eave starter caps & hip/ridge barrel caps for authentic Spanish clay roofs
            if matches!(k, Fin::Terracotta) {
                let ribs = ((ru1 - ru0) / 0.56).floor().max(2.0) as usize;
                for i in 0..=ribs {
                    let rx = ru0 + (ru1 - ru0) * i as f64 / ribs as f64;
                    let h1 = h01(rx, vc, 701 + i as i64 * 7);
                    let h2 = h01(rx, v0, 881 + i as i64 * 11);
                    let tone = 0.72 + 0.42 * h1;
                    let rcol = [
                        (col[0] * tone * (0.92 + 0.16 * h2)).min(1.0),
                        (col[1] * tone * (0.86 + 0.18 * h1)).min(1.0),
                        (col[2] * tone * 0.90).min(1.0),
                    ];
                    let p0 = f.at(rx, v0 + 0.04, y_eave + 0.05);
                    let p1 = f.at(rx, vc, y_ridge + 0.05);
                    self.mesh(k).beam_up(p0, p1, 0.17, 0.14, rcol, None);
                    // Scalloped projecting barrel-tile eave cap casting rhythmic shadow along the gutter line (05-mission-high.jpg)
                    self.uvbox(k, [rx - 0.10, rx + 0.10], [v0 - 0.08, v0 + 0.12], [y_eave - 0.04, y_eave + 0.16], mul(rcol, 0.92));
                    // Dark shadowed valley trough beside each eave barrel-tile end
                    if i < ribs {
                        let vx = rx + 0.5 * (ru1 - ru0) / ribs as f64;
                        self.uvbox(Fin::Dark, [vx - 0.08, vx + 0.08], [v0 - 0.04, v0 + 0.06], [y_eave - 0.02, y_eave + 0.08], srgb_hex(0x1f1410));
                    }
                }
                // Raised hip cap barrel tiles along all 4 hip corners
                let hc = mul(col, 0.84);
                for (ux, vx, rux) in [(u0, v0, ru0), (u0, v1, ru0), (u1, v0, ru1), (u1, v1, ru1)] {
                    self.mesh(k).beam_up(f.at(ux, vx, y_eave + 0.06), f.at(rux, vc, y_ridge + 0.09), 0.26, 0.20, hc, None);
                }
            }
            // Raised ridge barrel-tile cap with subtle warm weathering contrast
            let rc = mul(col, if matches!(k, Fin::Terracotta) { 1.10 } else { 0.94 });
            self.uvbox(k, [ru0 - 0.18, ru1 + 0.18], [vc - 0.24, vc + 0.24], [y_ridge - 0.10, y_ridge + 0.26], rc);
        } else {
            let inset = (du * 0.45).min(dv * 0.35);
            let uc = (u0 + u1) * 0.5;
            let rv0 = v0 + inset;
            let rv1 = v1 - inset;
            push_quad(m, f.at(u0, v1, y_eave), f.at(u0, v0, y_eave), f.at(uc, rv0, y_ridge), f.at(uc, rv1, y_ridge), col, f.dir(-1.0, 0.0, 1.4));
            push_quad(m, f.at(u1, v0, y_eave), f.at(u1, v1, y_eave), f.at(uc, rv1, y_ridge), f.at(uc, rv0, y_ridge), col, f.dir(1.0, 0.0, 1.4));
            push_tri(m, f.at(u0, v0, y_eave), f.at(u1, v0, y_eave), f.at(uc, rv0, y_ridge), col, f.dir(0.0, -1.0, 1.4));
            push_tri(m, f.at(u1, v1, y_eave), f.at(u0, v1, y_eave), f.at(uc, rv1, y_ridge), col, f.dir(0.0, 1.0, 1.4));
            push_quad(m, f.at(u0, v0, y_eave), f.at(u0, v1, y_eave), f.at(u1, v1, y_eave), f.at(u1, v0, y_eave), mul(col, 0.55), [0.0, -1.0, 0.0]);
            let rc = mul(col, 1.05);
            self.uvbox(k, [uc - 0.22, uc + 0.22], [rv0 - 0.15, rv1 + 0.15], [y_ridge - 0.12, y_ridge + 0.22], rc);
        }
    }

    /// Gabled roof over `[u0, u1] x [v0, v1]` with optional masonry gable end triangles and stone verge coping.
    #[allow(clippy::too_many_arguments)]
    fn gable_roof(
        &mut self,
        roof_fin: Fin,
        gable_wall_fin: Option<Fin>,
        coping_fin: Option<Fin>,
        u: [f64; 2],
        v: [f64; 2],
        y_eave: f64,
        y_ridge: f64,
        overhang: f64,
        ridge_along_u: bool,
    ) {
        let rcol = self.tone(roof_fin);
        let f = self.f;
        if ridge_along_u {
            let vc = (v[0] + v[1]) * 0.5;
            let (u0, u1) = (u[0] - overhang * 0.5, u[1] + overhang * 0.5);
            let (v0, v1) = (v[0] - overhang, v[1] + overhang);
            {
                let m = self.mesh(roof_fin);
                if matches!(roof_fin, Fin::Slate | Fin::Terracotta) {
                    let strips = ((u1 - u0) / 2.2).round().clamp(4.0, 24.0) as usize;
                    let ns = f.dir(0.0, -1.0, 1.2);
                    let nn = f.dir(0.0, 1.0, 1.2);
                    for i in 0..strips {
                        let xa = u0 + (u1 - u0) * i as f64 / strips as f64;
                        let xb = u0 + (u1 - u0) * (i + 1) as f64 / strips as f64;
                        let t1 = 0.84 + 0.24 * h01(xa, v0, 743 + i as i64 * 17);
                        let t2 = 0.84 + 0.24 * h01(xa, v1, 757 + i as i64 * 19);
                        push_quad(m, f.at(xa, v0, y_eave), f.at(xb, v0, y_eave), f.at(xb, vc, y_ridge), f.at(xa, vc, y_ridge), mul(rcol, t1), ns);
                        push_quad(m, f.at(xb, v1, y_eave), f.at(xa, v1, y_eave), f.at(xa, vc, y_ridge), f.at(xb, vc, y_ridge), mul(rcol, t2), nn);
                    }
                } else {
                    push_quad(m, f.at(u0, v0, y_eave), f.at(u1, v0, y_eave), f.at(u1, vc, y_ridge), f.at(u0, vc, y_ridge), rcol, f.dir(0.0, -1.0, 1.2));
                    push_quad(m, f.at(u1, v1, y_eave), f.at(u0, v1, y_eave), f.at(u0, vc, y_ridge), f.at(u1, vc, y_ridge), rcol, f.dir(0.0, 1.0, 1.2));
                }
                push_quad(m, f.at(u0, v0, y_eave), f.at(u0, v1, y_eave), f.at(u1, v1, y_eave), f.at(u1, v0, y_eave), mul(rcol, 0.34), [0.0, -1.0, 0.0]);
            }
            // Patinated copper ridge flashing on historic slate Gothic roofs (601 Dolores St) vs matching ridge cap
            if matches!(roof_fin, Fin::Slate) {
                self.uvbox(Fin::CopperDome, [u0, u1], [vc - 0.19, vc + 0.19], [y_ridge - 0.08, y_ridge + 0.24], srgb_hex(0x4c5852));
                // Subtle horizontal slate course shadow battens along both steep slopes
                let courses = ((y_ridge - y_eave) / 1.15).floor().max(2.0) as usize;
                for c in 1..courses {
                    let frac = c as f64 / courses as f64;
                    let cy = y_eave + (y_ridge - y_eave) * frac;
                    let cv0 = v0 + (vc - v0) * frac;
                    let cv1 = v1 + (vc - v1) * frac;
                    let ccol = mul(rcol, 0.72);
                    self.mesh(roof_fin).beam_up(f.at(u0 + 0.08, cv0, cy + 0.03), f.at(u1 - 0.08, cv0, cy + 0.03), 0.10, 0.05, ccol, None);
                    self.mesh(roof_fin).beam_up(f.at(u0 + 0.08, cv1, cy + 0.03), f.at(u1 - 0.08, cv1, cy + 0.03), 0.10, 0.05, ccol, None);
                }
            } else {
                self.uvbox(roof_fin, [u0, u1], [vc - 0.20, vc + 0.20], [y_ridge - 0.10, y_ridge + 0.24], mul(rcol, 1.06));
            }
            // Dense sloped barrel-tile rib rows on Spanish terracotta gables
            if matches!(roof_fin, Fin::Terracotta) {
                let ribs = ((u1 - u0) / 0.60).floor().max(2.0) as usize;
                for i in 0..=ribs {
                    let rx = u0 + (u1 - u0) * i as f64 / ribs as f64;
                    let tone = 0.74 + 0.36 * h01(rx, vc, 733 + i as i64 * 7);
                    let p0 = f.at(rx, v0 + 0.05, y_eave + 0.05);
                    let p1 = f.at(rx, vc, y_ridge + 0.05);
                    self.mesh(roof_fin).beam_up(p0, p1, 0.16, 0.13, mul(rcol, tone), None);
                }
            }
            if let Some(gf) = gable_wall_fin {
                let gcol = self.tone(gf);
                let m = self.mesh(gf);
                push_tri(m, f.at(u[0], v[0], y_eave), f.at(u[0], v[1], y_eave), f.at(u[0], vc, y_ridge), gcol, f.dir(-1.0, 0.0, 0.0));
                push_tri(m, f.at(u[1], v[1], y_eave), f.at(u[1], v[0], y_eave), f.at(u[1], vc, y_ridge), gcol, f.dir(1.0, 0.0, 0.0));
            }
            if let Some(cf) = coping_fin {
                let ccol = self.tone(cf);
                for (ux, sgn) in [(u[0], -1.0), (u[1], 1.0)] {
                    for ve in [v[0], v[1]] {
                        let p0 = f.at(ux + sgn * 0.05, ve, y_eave + 0.15);
                        let p1 = f.at(ux + sgn * 0.05, vc, y_ridge + 0.25);
                        self.mesh(cf).beam_up(p0, p1, 0.42, 0.36, ccol, None);
                    }
                }
            }
        } else {
            let uc = (u[0] + u[1]) * 0.5;
            let (u0, u1) = (u[0] - overhang, u[1] + overhang);
            let (v0, v1) = (v[0] - overhang * 0.5, v[1] + overhang * 0.5);
            {
                let m = self.mesh(roof_fin);
                push_quad(m, f.at(u0, v1, y_eave), f.at(u0, v0, y_eave), f.at(uc, v0, y_ridge), f.at(uc, v1, y_ridge), rcol, f.dir(-1.0, 0.0, 1.2));
                push_quad(m, f.at(u1, v0, y_eave), f.at(u1, v1, y_eave), f.at(uc, v1, y_ridge), f.at(uc, v0, y_ridge), rcol, f.dir(1.0, 0.0, 1.2));
                push_quad(m, f.at(u0, v0, y_eave), f.at(u0, v1, y_eave), f.at(u1, v1, y_eave), f.at(u1, v0, y_eave), mul(rcol, 0.55), [0.0, -1.0, 0.0]);
            }
            self.uvbox(roof_fin, [uc - 0.18, uc + 0.18], [v0, v1], [y_ridge - 0.1, y_ridge + 0.2], mul(rcol, 1.04));
            if let Some(gf) = gable_wall_fin {
                let gcol = self.tone(gf);
                let m = self.mesh(gf);
                push_tri(m, f.at(u[0], v[0], y_eave), f.at(u[1], v[0], y_eave), f.at(uc, v[0], y_ridge), gcol, f.dir(0.0, -1.0, 0.0));
                push_tri(m, f.at(u[1], v[1], y_eave), f.at(u[0], v[1], y_eave), f.at(uc, v[1], y_ridge), gcol, f.dir(0.0, 1.0, 0.0));
            }
        }
    }

    /// Lathe solid centered at local `(cu, cv)` with profile `&[(radius, y_rel)]`.
    fn lathe_local(&mut self, k: Fin, cu: f64, cv: f64, prof: &[[f64; 2]], segs: usize, col: Rgb) {
        let p = self.f.at(cu, cv, 0.0);
        let base = self.f.base;
        let abs_prof: Vec<[f64; 2]> = prof.iter().map(|[r, y]| [*r, base + *y]).collect();
        self.mesh(k).lathe(p[0], p[2], &abs_prof, segs, col, None, None);
    }
}

/// Evenly space `n` bay centers over `[a + margin, b - margin]`.
fn evenly_spaced(a: f64, b: f64, margin: f64, target_pitch: f64) -> Vec<f64> {
    let span = b - a - 2.0 * margin;
    if span < target_pitch * 0.45 {
        return vec![];
    }
    let n = (span / target_pitch).round().max(1.0) as usize;
    let p = span / n as f64;
    (0..n).map(|i| a + margin + p * (i as f64 + 0.5)).collect()
}

// ---------------------------------------------------------------------------
// Hero Landmark #1: Mission High School (ds79, 3750 18th Street)
// ---------------------------------------------------------------------------

fn build_mission_high(pool: &mut MeshPool, level_at: &dyn Fn(f64, f64) -> f64) {
    let s = eo_data::groundscale::scale();
    let sc = |p: [f64; 2]| [p[0] * s, p[1] * s];

    // Surveyed south 18th St baseline from ds79: SW (-777.4, 1837.1) to SE (-607.2, 1824.2).
    let sw = sc([-777.4, 1837.1]);
    let se = sc([-607.2, 1824.2]);
    let dx = se[0] - sw[0];
    let dz = se[1] - sw[1];
    let length = dx.hypot(dz); // 170.69 * s
    let u = [dx / length, dz / length];
    // North (+v) into school block: z decreases northward so (-z) -> (u[1], -u[0]) = (-0.0756, -0.9971)
    let n = [u[1], -u[0]];

    // Anchor base y to the 18th St frontispiece sidewalk level; skirt foundations below lowest perimeter terrain.
    let mut f = Frame { o: sw, u, n, base: 0.0 };
    let mut front_ys: Vec<f64> = (0..=12)
        .map(|i| {
            let uu = length * (0.42 + 0.36 * i as f64 / 12.0);
            let p = f.at(uu, -1.5, 0.0);
            level_at(p[0], p[2])
        })
        .collect();
    front_ys.sort_by(|a, b| a.total_cmp(b));
    f.base = front_ys[front_ys.len() / 2];

    let mut min_y = f.base;
    for k in 0..=16 {
        let frac = k as f64 / 16.0;
        for (uu, vv) in [
            (length * frac, -1.0),
            (length * frac, 68.0 * s),
            (0.0, 68.0 * s * frac),
            (length, 59.0 * s * frac),
        ] {
            let p = f.at(uu, vv, 0.0);
            min_y = min_y.min(level_at(p[0], p[2]));
        }
    }
    let foot = (min_y - f.base).min(0.0) - 2.4;

    let pal = Palette {
        // Bright warm-ivory Mission High stucco (#ebe7dd over float-finish-stucco #e2ddd2)
        stucco: [0.99, 0.985, 0.97],
        // Weathered antique buff-sandstone Churrigueresque cast stone (05-mission-high.jpg)
        cast_stone: [0.72, 0.59, 0.44],
        trim: [0.80, 0.69, 0.55],
        // Deep weathered sun-baked burnt-sienna Spanish clay barrel tile (matches 05-mission-high.jpg under midday sun)
        terracotta: [0.28, 0.145, 0.095],
        // Red-brick ceremonial front entry stairs
        brick: [0.76, 0.52, 0.42],
        slate: [0.54, 0.52, 0.50],
        roof: [0.76, 0.74, 0.70],
        frame: [0.52, 0.58, 0.64],
        // Cool pale slate-blue-white steel industrial window mullions (11-mission-high-tower-closeup.jpg & 05-mission-high.jpg!)
        sash: [0.76, 0.84, 0.90],
        mullion_fin: Fin::Sash,
        white_metal: [0.98, 0.98, 0.97],
        // Deep sky-reflecting float classroom glass + soft warm-putty partially drawn roller shades
        glass: [0.036, 0.054, 0.072],
        blind: [0.22, 0.21, 0.19],
        dark: [0.012, 0.012, 0.014],
    };

    let mut b = B { f, pool, pal };

    // Key horizontal plan coordinates (surveyed metres scaled by s to match ds79 lot exactly)
    let su = |m: f64| m * s;
    let sv = |m: f64| m * s;

    let u_w0 = su(0.0);
    let u_w1 = su(49.2); // West projecting 2-story wing ends here
    let u_wc0 = su(49.2); // West classroom wing begins
    let u_wc1 = su(104.8); // West classroom wing meets central frontispiece
    let u_fp0 = su(104.8); // Central 4-story Churrigueresque frontispiece (11.6 m surveyed)
    let u_fp1 = su(116.4);
    let u_ew0 = su(122.15); // East 1-story terracotta wing projects south from here
    let u_ew1 = length; // 170.69 * s

    let v_wc_front = sv(7.0);
    let v_wc_back = sv(23.0);
    let v_fp_front = sv(6.4);
    let v_aud_front = sv(22.0);
    let v_aud_back = sv(66.5);
    let v_ew_front = sv(0.0);
    let v_ew_back = sv(16.8);
    let v_em_front = sv(27.0); // East 3-story recessed classroom wing
    let v_em_back = sv(58.8);
    let v_ep_u0 = su(144.0); // East corner pavilion with cast-stone top floor
    let v_ep_front = sv(21.8);

    // =========================================================================
    // 1. WEST PROJECTING 2-STORY WING (u = 0..49.2*s, v = 0..69*s, Church St corner)
    // =========================================================================
    {
        let h_w = 11.8;
        let v_f = sv(0.0);
        let v_b = sv(68.5);
        // Inset core behind windowed south & west walls (reveal 0.32 m < 0.55 m inset)
        b.uvbox(Fin::Stucco, [u_w0 + 0.55, u_w1], [v_f + 0.55, v_b], [foot, h_w - 0.3], b.pal.stucco);
        // Close north & east edges of the 0.55 m outer facade shell so corners are watertight
        b.uvbox(Fin::Stucco, [u_w0, u_w0 + 0.55], [v_b - 0.55, v_b], [foot, h_w], b.pal.stucco);
        b.uvbox(Fin::Stucco, [u_w1 - 0.55, u_w1], [v_f, v_f + 0.55], [foot, h_w], b.pal.stucco);
        b.uvbox(Fin::Roof, [u_w0 + 0.6, u_w1 - 0.5], [v_f + 0.6, v_b - 0.5], [h_w - 0.8, h_w - 0.35], b.pal.roof);
        // South (18th St) & West (Church St) facades with grouped pairs of tall multi-pane sash windows
        let w_south = Wall::new([u_w0, v_f], [u_w1, v_f], [0.0, -1.0]);
        let w_west = Wall::new([u_w0, v_b], [u_w0, v_f], [-1.0, 0.0]);
        for w in [w_south, w_west] {
            let cs = evenly_spaced(0.0, w.len, 2.8, 5.2);
            let mut ops = Vec::new();
            for &c in &cs {
                for off in [-0.78, 0.78] {
                    ops.push(Op { s: c + off, w: 1.24, sill: 2.6, spring: 5.8, arch: ArchStyle::Flat });
                    ops.push(Op { s: c + off, w: 1.24, sill: 7.2, spring: 10.4, arch: ArchStyle::Flat });
                }
            }
            b.panel_bands(Fin::Stucco, &w, [0.0, w.len], [foot, h_w], &[6.5], 0.0, &ops, 1.0);
            for o in &ops {
                b.opening(Fin::Stucco, &w, o, 0.32, BackKind::Glass, 2, 3, Some(Fin::Trim), None);
            }
            // Cast-stone plinth, stringcourse & weathered terracotta tile coping cornice
            b.wbox(Fin::Trim, &w, [-0.1, w.len + 0.1], [foot, 1.8], [0.0, 0.14], false, false, 0.88);
            b.wbox(Fin::Trim, &w, [-0.15, w.len + 0.15], [6.4, 6.8], [0.0, 0.18], false, true, 0.96);
            b.wbox(Fin::Trim, &w, [-0.25, w.len + 0.25], [h_w - 0.4, h_w], [0.0, 0.32], false, true, 0.95);
            b.wbox(Fin::Terracotta, &w, [-0.35, w.len + 0.35], [h_w, h_w + 0.65], [0.0, 0.48], true, true, 1.0);
        }
        // Low 1-story terracotta-roofed annex along SW Church St edge (visible far left of mhs_2026_1.jpg)
        b.hipped_roof(Fin::Terracotta, [u_w0, su(20.0)], [v_f, sv(13.0)], h_w + 0.1, h_w + 2.6, 0.45, true);

        // 3-story North-West Classroom Annex rising cleanly behind the 2-story west wing (mhs_2026_1.jpg far left!)
        // Naturally screens generic kit boxes behind Mission High's west wing in dolores-mission-high.png.
        let h_nw = 15.8;
        let v_nw0 = sv(22.0);
        b.uvbox(Fin::Stucco, [u_w0 + 0.55, u_w1], [v_nw0 + 0.55, v_b], [h_w - 0.5, h_nw], b.pal.stucco);
        b.uvbox(Fin::Stucco, [u_w0, u_w0 + 0.55], [v_nw0, v_b], [h_w - 0.5, h_nw], b.pal.stucco);
        b.uvbox(Fin::Roof, [u_w0 + 0.6, u_w1 - 0.6], [v_nw0 + 0.6, v_b - 0.6], [h_nw - 0.5, h_nw - 0.12], b.pal.roof);
        let w_nw_south = Wall::new([u_w0, v_nw0], [u_w1, v_nw0], [0.0, -1.0]);
        let nw_cs = evenly_spaced(0.0, w_nw_south.len, 2.6, 5.2);
        let mut nw_ops = Vec::new();
        for &c in &nw_cs {
            for off in [-0.74, 0.74] {
                nw_ops.push(Op { s: c + off, w: 1.18, sill: 12.2, spring: 14.8, arch: ArchStyle::Flat });
            }
        }
        b.panel(Fin::Stucco, &w_nw_south, [0.0, w_nw_south.len], [h_w - 0.5, h_nw], 0.0, &nw_ops, 0.98);
        for o in &nw_ops {
            b.opening(Fin::Stucco, &w_nw_south, o, 0.34, BackKind::Glass, 2, 3, Some(Fin::Trim), None);
        }
        b.wbox(Fin::Stucco, &w_nw_south, [-0.15, w_nw_south.len + 0.15], [h_nw - 0.65, h_nw - 0.42], [0.0, 0.12], false, true, 0.80);
        b.wbox(Fin::Trim, &w_nw_south, [-0.24, w_nw_south.len + 0.24], [h_nw - 0.42, h_nw + 0.06], [0.0, 0.32], false, true, 0.95);

        // Sloping white-stucco Auditorium Stagehouse West Fly-Tower Wing (u = 36..54*s, rising 15.8 -> 21.8 m, mhs_2026_1.jpg!)
        let f = b.f;
        let fu0 = su(36.0);
        let fu1 = su(54.2);
        let fv0 = sv(22.2);
        let fv1 = sv(52.0);
        let (hy0, hy1) = (15.8, 21.8);
        let scol = mul(b.pal.stucco, 0.97);
        let rcol = mul(b.pal.roof, 0.96);
        let m = b.mesh(Fin::Stucco);
        // South sloped wall
        push_quad(m, f.at(fu0, fv0, h_w - 0.5), f.at(fu1, fv0, h_w - 0.5), f.at(fu1, fv0, hy1), f.at(fu0, fv0, hy0), scol, f.dir(0.0, -1.0, 0.0));
        // North sloped wall
        push_quad(m, f.at(fu1, fv1, h_w - 0.5), f.at(fu0, fv1, h_w - 0.5), f.at(fu0, fv1, hy0), f.at(fu1, fv1, hy1), scol, f.dir(0.0, 1.0, 0.0));
        // West vertical gable end
        push_quad(m, f.at(fu0, fv1, h_w - 0.5), f.at(fu0, fv0, h_w - 0.5), f.at(fu0, fv0, hy0), f.at(fu0, fv1, hy0), scol, f.dir(-1.0, 0.0, 0.0));
        // Sloped roof deck + crisp white parapet coping rake
        let rm = b.mesh(Fin::Roof);
        push_quad(rm, f.at(fu0, fv0, hy0), f.at(fu1, fv0, hy1), f.at(fu1, fv1, hy1), f.at(fu0, fv1, hy0), rcol, f.dir(-0.32, 0.0, 0.95));
        let trim_rake = mul(b.pal.trim, 0.94);
        b.mesh(Fin::Trim).beam_up(f.at(fu0, fv0 - 0.14, hy0 + 0.06), f.at(fu1, fv0 - 0.14, hy1 + 0.06), 0.38, 0.34, trim_rake, None);
    }

    // =========================================================================
    // 2. WEST CLASSROOM WING WITH TERRACOTTA HIPPED ROOF (u = 49.2..104.8*s)
    // =========================================================================
    {
        let h_eave = 14.2;
        let h_ridge = 17.9;
        let v0 = v_wc_front;
        let v1 = v_wc_back;
        // Inset core behind south facade windows (reveal 0.38 m < 0.60 m)
        b.uvbox(Fin::Stucco, [u_wc0, u_wc1], [v0 + 0.60, v1], [foot, h_eave], b.pal.stucco);
        b.uvbox(Fin::Stucco, [u_wc0, u_wc0 + 0.60], [v0, v0 + 0.60], [foot, h_eave], b.pal.stucco);

        // Iconic South facade along 18th St ("MISSION HIGH SCHOOL" — 3 distinct tall multi-pane sashes per bay!)
        let w = Wall::new([u_wc0, v0], [u_wc1, v0], [0.0, -1.0]);
        let arch_bay_end = (6.2 * (0.5 + 0.5 * s)).min(w.len * 0.18);
        let bay_cs = evenly_spaced(arch_bay_end + 1.0, w.len - 1.2, 0.8, 6.2);
        let mut ops = Vec::new();
        // Far-west arched corner pavilion bay (2 paired lights lower, arched upper)
        let corner_s = arch_bay_end * 0.52;
        ops.push(Op { s: corner_s, w: 2.6, sill: 2.8, spring: 6.4, arch: ArchStyle::Flat });
        ops.push(Op { s: corner_s, w: 2.7, sill: 8.7, spring: 11.6, arch: ArchStyle::Round });
        // Each main classroom bay: 3 distinct tall sash windows separated by crisp stucco/stone mullions (05-mission-high.jpg!)
        for &c in &bay_cs {
            for off in [-1.48, 0.0, 1.48] {
                ops.push(Op { s: c + off, w: 1.18, sill: 2.8, spring: 6.6, arch: ArchStyle::Flat });
                ops.push(Op { s: c + off, w: 1.18, sill: 8.7, spring: 12.7, arch: ArchStyle::Flat });
            }
        }
        b.panel_bands(Fin::Stucco, &w, [0.0, w.len], [foot, h_eave], &[7.6], 0.0, &ops, 1.0);
        for (idx, o) in ops.iter().enumerate() {
            let is_upper = o.sill > 7.5;
            let cols = if idx < 2 { 3 } else { 2 };
            b.opening(
                if is_upper { Fin::CastStone } else { Fin::Stucco },
                &w,
                o,
                0.38,
                BackKind::Glass,
                cols,
                3,
                Some(Fin::CastStone),
                if o.arch == ArchStyle::Round { Some((Fin::CastStone, 0.32, 0.22)) } else { None },
            );
        }

        // Ground plinth, continuous sill ledges, incised "MISSION HIGH SCHOOL" fascia & rain-wash cornice undercuts (05-mission-high.jpg)
        b.wbox(Fin::Trim, &w, [-0.15, w.len + 0.15], [foot, 2.0], [0.0, 0.16], false, false, 0.84);
        b.wbox(Fin::Trim, &w, [-0.12, w.len + 0.12], [6.65, 6.95], [0.0, 0.14], false, true, 0.90);
        b.wbox(Fin::Stucco, &w, [-0.10, w.len + 0.10], [6.44, 6.65], [0.0, 0.08], false, true, 0.78);
        // Incised "MISSION HIGH SCHOOL" architectural frieze band + fine shadowed character-block cadence along west wing
        let ins_l = arch_bay_end + 1.4;
        let ins_r = (arch_bay_end + 25.5).min(w.len - 2.0);
        b.wbox(Fin::Stucco, &w, [ins_l - 0.4, ins_r + 0.4], [7.38, 7.82], [0.0, 0.04], false, true, 0.88);
        let n_glyphs = 19usize; // "MISSION HIGH SCHOOL" (19 characters incl. spaces)
        let pitch = (ins_r - ins_l) / n_glyphs as f64;
        for g in 0..n_glyphs {
            if g == 7 || g == 12 {
                continue; // word spaces in "MISSION HIGH SCHOOL"
            }
            let gx = ins_l + (g as f64 + 0.5) * pitch;
            b.wbox(Fin::Stucco, &w, [gx - pitch * 0.28, gx + pitch * 0.28], [7.48, 7.72], [0.03, 0.07], false, false, 0.52);
        }
        b.wbox(Fin::CastStone, &w, [-0.15, w.len + 0.15], [8.25, 8.70], [0.0, 0.26], false, true, 0.96);
        b.wbox(Fin::CastStone, &w, [-0.12, w.len + 0.12], [8.06, 8.25], [0.0, 0.14], false, true, 0.62);
        // Subtle vertical rain-wash shadow apron directly under every window sill
        for o in &ops {
            b.wbox(Fin::Stucco, &w, [o.l() - 0.06, o.rt() + 0.06], [o.sill - 0.34, o.sill - 0.16], [0.0, 0.04], false, false, 0.84);
        }
        // Continuous carved buff cast-stone upper-story frieze, pilasters, sculpted cornice brackets & overhanging eave
        b.wbox(Fin::CastStone, &w, [-0.2, w.len + 0.2], [12.85, 13.65], [0.0, 0.26], false, true, 0.92);
        b.wbox(Fin::CastStone, &w, [-0.3, w.len + 0.3], [13.65, h_eave], [0.0, 0.48], false, true, 0.88);
        // Deep shadowed frieze groove + rhythmic carved stone modillion brackets directly under cornice
        b.wbox(Fin::CastStone, &w, [-0.22, w.len + 0.22], [13.42, 13.66], [0.0, 0.34], false, true, 0.46);
        let n_mod = ((w.len / 1.4).round() as usize).max(8);
        for mi in 0..n_mod {
            let mx = 0.7 + (w.len - 1.4) * mi as f64 / n_mod as f64;
            b.wbox(Fin::CastStone, &w, [mx - 0.12, mx + 0.12], [13.28, 13.65], [0.26, 0.44], false, true, 0.96);
        }
        // 18th St front courtyard concrete retaining curb & slender dark-iron perimeter fence (visible above lawn in 05-mission-high.jpg)
        {
            let fv = sv(-1.6);
            b.uvbox(Fin::Trim, [u_wc0, u_wc1 - 0.6], [fv - 0.22, fv + 0.22], [foot, 0.75], mul(b.pal.trim, 0.76));
            b.uvbox(Fin::Frame, [u_wc0, u_wc1 - 0.6], [fv - 0.05, fv + 0.05], [2.42, 2.50], b.pal.frame);
            b.uvbox(Fin::Frame, [u_wc0, u_wc1 - 0.6], [fv - 0.04, fv + 0.04], [0.82, 0.88], b.pal.frame);
            let fp_n = (((u_wc1 - u_wc0) / 3.4).round() as usize).max(6);
            for pi in 0..=fp_n {
                let pu = u_wc0 + (u_wc1 - 0.6 - u_wc0) * pi as f64 / fp_n as f64;
                b.uvbox(Fin::Frame, [pu - 0.05, pu + 0.05], [fv - 0.05, fv + 0.05], [0.75, 2.54], b.pal.frame);
            }
        }
        // Carved tan cast-stone pilasters framing every bay + carved mullions on upper story
        let mut pier_xs = vec![0.4, arch_bay_end];
        for pair in bay_cs.windows(2) {
            pier_xs.push((pair[0] + pair[1]) * 0.5);
        }
        pier_xs.push(w.len - 0.5);
        for px in pier_xs {
            b.wbox(Fin::CastStone, &w, [px - 0.46, px + 0.46], [8.65, 12.95], [0.0, 0.24], false, false, 0.96);
            b.wbox(Fin::CastStone, &w, [px - 0.56, px + 0.56], [12.45, 12.95], [0.0, 0.32], false, true, 0.90);
        }
        // Ornate arched corner cast-stone pavilion crown framing the far-west bay (mhs_2026_1.jpg)
        b.wbox(Fin::CastStone, &w, [0.0, arch_bay_end + 0.2], [13.0, 14.8], [0.0, 0.38], false, true, 0.94);

        // Long weathered Spanish clay barrel-tile hipped roof with sloped tile ribs
        b.hipped_roof(Fin::Terracotta, [u_wc0, u_wc1 + 0.5], [v0, v1], h_eave - 0.15, h_ridge, 0.55, true);
    }

    // =========================================================================
    // 3. TALL WHITE STUCCO AUDITORIUM / STAGEHOUSE + MISSION BELL-COTE + BABY TOWER
    // =========================================================================
    {
        let u0 = su(54.0);
        let u1 = su(105.0);
        let v0 = v_aud_front;
        let v1 = v_aud_back;
        let h_aud = 21.8;
        // Inset core behind south wall louver opening (reveal 0.35 m < 0.55 m)
        b.uvbox(Fin::Stucco, [u0, u1], [v0 + 0.55, v1], [foot, h_aud], b.pal.stucco);
        b.uvbox(Fin::Stucco, [u0, u0 + 0.55], [v0, v0 + 0.55], [foot, h_aud], b.pal.stucco);
        b.uvbox(Fin::Stucco, [u1 - 0.55, u1], [v0, v0 + 0.55], [foot, h_aud], b.pal.stucco);
        b.uvbox(Fin::Roof, [u0 + 0.6, u1 - 0.6], [v0 + 0.6, v1 - 0.6], [h_aud - 0.5, h_aud - 0.1], b.pal.roof);

        // South auditorium wall rising high above the terracotta roof: 7 buttress pilasters + triangular gable caps!
        let w = Wall::new([u0, v0], [u1, v0], [0.0, -1.0]);
        let vent = Op { s: w.len * 0.14, w: 3.4, sill: 17.6, spring: 19.6, arch: ArchStyle::Round };
        b.panel(Fin::Stucco, &w, [0.0, w.len], [foot, h_aud], 0.0, &[vent], 1.0);
        // Pale light-grey horizontal louver grille matching 05-mission-high.jpg (not a black hole!)
        b.flat_pane(Fin::Sash, &w, &vent, -0.22, mul(b.pal.sash, 0.62));
        for k in 0..8 {
            let ly = vent.sill + (vent.top() - vent.sill) * (k as f64 + 0.5) / 8.0;
            let hw = if ly <= vent.spring {
                vent.r()
            } else {
                let dy = ly - vent.spring;
                (vent.r() * vent.r() - dy * dy).max(0.0).sqrt()
            };
            if hw > 0.3 {
                b.wbox(Fin::Sash, &w, [vent.s - hw, vent.s + hw], [ly - 0.06, ly + 0.06], [-0.20, -0.04], false, true, 0.92);
            }
        }
        // Continuous horizontal cornice band + recessed cornice shadow groove near top of auditorium
        b.wbox(Fin::Stucco, &w, [-0.18, w.len + 0.18], [h_aud - 1.16, h_aud - 0.90], [0.0, 0.14], false, true, 0.78);
        b.wbox(Fin::Stucco, &w, [-0.22, w.len + 0.22], [h_aud - 0.90, h_aud - 0.42], [0.0, 0.32], false, true, 0.95);
        b.wbox(Fin::Stucco, &w, [-0.20, w.len + 0.20], [h_aud - 0.42, h_aud - 0.24], [0.0, 0.22], false, true, 0.80);
        b.wbox(Fin::Trim, &w, [-0.28, w.len + 0.28], [h_aud - 0.24, h_aud + 0.06], [0.0, 0.38], false, true, 0.94);
        let n_but = 7usize;
        for i in 0..=n_but {
            let bx = w.len * (0.04 + 0.92 * i as f64 / n_but as f64);
            // Subtle shaded vertical stucco recess beside each buttress pier for architectural relief
            b.wbox(Fin::Stucco, &w, [bx - 0.68, bx - 0.54], [16.5, h_aud - 0.25], [0.0, 0.12], false, false, 0.82);
            b.wbox(Fin::Stucco, &w, [bx + 0.54, bx + 0.68], [16.5, h_aud - 0.25], [0.0, 0.12], false, false, 0.82);
            let bay_tone = 0.94 + 0.05 * h01(bx, v0, 811 + i as i64);
            b.wbox(Fin::Stucco, &w, [bx - 0.55, bx + 0.55], [16.5, h_aud], [0.0, 0.56], false, false, bay_tone);
            // Subtle weathered stucco tone variation across recessed bays between buttresses
            if i < n_but && i > 0 {
                let bx_next = w.len * (0.04 + 0.92 * (i + 1) as f64 / n_but as f64);
                let w_tone = 0.94 + 0.04 * h01(bx, bx_next, 823 + i as i64);
                b.wbox(Fin::Stucco, &w, [bx + 0.72, bx_next - 0.72], [17.4, h_aud - 1.22], [0.0, 0.04], false, false, w_tone);
            }
            let (p_l, p_r, p_t) = (
                b.p(&w, bx - 1.05, h_aud, 0.52),
                b.p(&w, bx + 1.05, h_aud, 0.52),
                b.p(&w, bx, h_aud + 1.15, 0.52),
            );
            let (q_l, q_r, q_t) = (
                b.p(&w, bx - 1.05, h_aud, -0.35),
                b.p(&w, bx + 1.05, h_aud, -0.35),
                b.p(&w, bx, h_aud + 1.15, -0.35),
            );
            let scol = b.pal.stucco;
            let want = b.wn(&w, 1.0);
            let m = b.mesh(Fin::Stucco);
            push_tri(m, p_l, p_r, p_t, scol, want);
            push_tri(m, q_r, q_l, q_t, scol, [-want[0], -want[1], -want[2]]);
            push_quad(m, p_l, p_t, q_t, q_l, scol, [0.0, 1.0, 0.0]);
            push_quad(m, p_t, p_r, q_r, q_t, scol, [0.0, 1.0, 0.0]);
        }

        // Far-west slender arched white stucco Mission bell-cote on auditorium roof (05-mission-high.jpg!)
        let bc_u = u0 + su(4.5);
        let bc_v = v0 + sv(5.5);
        b.uvbox(Fin::Stucco, [bc_u - 1.35, bc_u + 1.35], [bc_v - 0.80, bc_v + 0.80], [h_aud - 0.5, 23.6], b.pal.stucco);
        b.uvbox(Fin::Stucco, [bc_u - 0.95, bc_u + 0.95], [bc_v - 0.68, bc_v + 0.68], [23.6, 25.1], b.pal.stucco);
        b.uvbox(Fin::Stucco, [bc_u - 0.62, bc_u + 0.62], [bc_v - 0.62, bc_v + 0.62], [25.1, 25.75], b.pal.stucco);
        b.uvbox(Fin::Trim, [bc_u - 0.72, bc_u + 0.72], [bc_v - 0.70, bc_v + 0.70], [25.75, 25.92], mul(b.pal.trim, 0.96));
        b.uvbox(Fin::Dark, [bc_u - 0.34, bc_u + 0.34], [bc_v - 0.74, bc_v - 0.58], [23.3, 24.75], mul(b.pal.dark, 2.2));

        // Secondary "Baby Tower" (Boys' Courtyard, ~100 ft = 30.2 m, visible peeking behind auditorium in mhs_2026_1.jpg)
        let bt_u = su(68.5);
        let bt_v = sv(54.0);
        let bh = 2.6;
        b.uvbox(Fin::Stucco, [bt_u - bh, bt_u + bh], [bt_v - bh, bt_v + bh], [foot, 24.4], b.pal.stucco);
        b.uvbox(Fin::CastStone, [bt_u - bh - 0.25, bt_u + bh + 0.25], [bt_v - bh - 0.25, bt_v + bh + 0.25], [24.2, 24.9], b.pal.cast_stone);
        b.uvbox(Fin::CastStone, [bt_u - bh * 0.82, bt_u + bh * 0.82], [bt_v - bh * 0.82, bt_v + bh * 0.82], [24.9, 27.8], b.pal.cast_stone);
        // Dark belfry arches on south/east/west faces of Baby Tower
        b.uvbox(Fin::Dark, [bt_u - 0.75, bt_u + 0.75], [bt_v - bh * 0.84, bt_v + bh * 0.84], [25.2, 27.3], b.pal.dark);
        b.uvbox(Fin::Dark, [bt_u - bh * 0.84, bt_u + bh * 0.84], [bt_v - 0.75, bt_v + 0.75], [25.2, 27.3], b.pal.dark);
        // Small cupola dome + finial
        let dome_prof = [
            [1.95, 27.8],
            [1.90, 28.4],
            [1.62, 29.1],
            [1.08, 29.7],
            [0.42, 30.1],
            [0.12, 30.4],
            [0.06, 31.8],
        ];
        b.lathe_local(Fin::CastStone, bt_u, bt_v, &dome_prof, 8, b.pal.cast_stone);
    }

    // =========================================================================
    // 4. CENTRAL 4-STORY CARVED CHURRIGUERESQUE FRONTISPIECE (u = 104.8..116.4*s)
    // =========================================================================
    {
        let h_fp = 20.4;
        let v_f = v_fp_front;
        let v_b = sv(24.0);
        // White stucco backing pavilion inset behind 0.72 m portal & 0.58 m window reveals + flanking cheek strips
        b.uvbox(Fin::Stucco, [u_fp0 - 1.6, u_fp1 + 2.2], [v_f + 0.92, v_b], [foot, h_fp], b.pal.stucco);
        b.uvbox(Fin::Stucco, [u_fp0 - 1.6, u_fp0], [v_f + 0.12, v_f + 0.94], [foot, h_fp], b.pal.stucco);
        b.uvbox(Fin::Stucco, [u_fp1, u_fp1 + 2.2], [v_f + 0.12, v_f + 0.94], [foot, h_fp], b.pal.stucco);
        b.uvbox(Fin::Roof, [u_fp0 - 1.0, u_fp1 + 1.6], [v_f + 1.05, v_b - 0.6], [h_fp - 0.6, h_fp - 0.15], b.pal.roof);

        // Broad red-brick ceremonial entry stairs descending toward 18th St w/ weathered riser shadows & steel handrails (mhs_2026_2.jpg!)
        let steps = 10usize;
        let stair_top = 1.9;
        let stair_depth = 3.6;
        for i in 0..steps {
            let y1 = stair_top * (i + 1) as f64 / steps as f64;
            let y0 = if i == 0 { foot } else { stair_top * i as f64 / steps as f64 };
            let sv0 = v_f - stair_depth * (1.0 - i as f64 / steps as f64);
            let tread_tone = 0.86 + 0.16 * h01(i as f64, sv0, 503);
            b.uvbox(Fin::Brick, [u_fp0 - 0.4, u_fp1 + 0.4], [sv0, v_f + 0.3], [y0, y1], mul(b.pal.brick, tread_tone));
            // Shaded vertical riser face contrast for crisp sunlit step rhythm
            b.uvbox(Fin::Brick, [u_fp0 - 0.4, u_fp1 + 0.4], [sv0 - 0.02, sv0 + 0.02], [y0.max(0.0), y1 - 0.03], mul(b.pal.brick, 0.62));
        }
        // 4 sleek brushed dark-steel stair pipe handrails matching mhs_2026_2.jpg
        let f_st = b.f;
        let rail_col = b.pal.frame;
        for rf in [0.04, 0.36, 0.64, 0.96] {
            let ru = u_fp0 - 0.2 + (u_fp1 - u_fp0 + 0.4) * rf;
            let p_bot = f_st.at(ru, v_f - stair_depth, 1.05);
            let p_top = f_st.at(ru, v_f - 0.15, stair_top + 0.95);
            b.mesh(Fin::Frame).beam_up(p_bot, p_top, 0.07, 0.07, rail_col, None);
            for post_t in [0.05, 0.5, 0.95] {
                let pv = v_f - stair_depth * (1.0 - post_t);
                let py = stair_top * post_t;
                b.uvbox(Fin::Frame, [ru - 0.035, ru + 0.035], [pv - 0.035, pv + 0.035], [py, py + 0.98], b.pal.frame);
            }
        }
        // White stucco stair cheek walls
        b.uvbox(Fin::Stucco, [u_fp0 - 1.2, u_fp0 - 0.35], [v_f - stair_depth, v_f + 0.3], [foot, stair_top + 0.35], b.pal.stucco);
        b.uvbox(Fin::Stucco, [u_fp1 + 0.35, u_fp1 + 1.2], [v_f - stair_depth, v_f + 0.3], [foot, stair_top + 0.35], b.pal.stucco);

        // Main carved buff-sandstone frontispiece wall (authentic paired 2+2 window bays + grand central Baroque pier, mhs_2026_2.jpg!)
        let w = Wall::new([u_fp0, v_f], [u_fp1, v_f], [0.0, -1.0]);
        let bw = w.len;
        // Twin round-arched main entrance portals at ground level (y = 1.9..6.0 m)
        let portal_l = Op { s: bw * 0.275, w: bw * 0.24, sill: stair_top, spring: 4.5, arch: ArchStyle::Round };
        let portal_r = Op { s: bw * 0.725, w: bw * 0.24, sill: stair_top, spring: 4.5, arch: ArchStyle::Round };
        let mut ops = vec![portal_l, portal_r];

        // Paired 2 + 2 upper columns (framing the extra-wide central Baroque sculpted niche pier at bw * 0.50!)
        let col_cs = [bw * 0.155, bw * 0.350, bw * 0.650, bw * 0.845];
        let win_w = (bw * 0.135).clamp(1.42, 2.05);
        let floor_ys = [(7.1, 10.1), (11.1, 14.1), (15.1, 18.0)];
        for &(sill, top) in &floor_ys {
            for &cs in &col_cs {
                ops.push(Op { s: cs, w: win_w, sill, spring: top, arch: ArchStyle::Flat });
            }
        }
        b.panel_bands(Fin::CastStone, &w, [0.0, bw], [foot, h_fp], &[6.6, 10.6, 14.6], 0.0, &ops, 0.86);

        // Deeply recessed twin arched entrance portals (0.72 m shadow recess + hanging bronze lanterns + bold carved archivolts!)
        for p in [portal_l, portal_r] {
            b.opening(Fin::CastStone, &w, &p, 0.72, BackKind::Door, 2, 1, None, Some((Fin::CastStone, 0.48, 0.46)));
            // Dark recessed shadow inner jamb & arch collar framing the deep entrance void
            b.wbox(Fin::CastStone, &w, [p.l() - 0.14, p.l() + 0.02], [p.sill, p.spring], [0.0, 0.24], false, false, 0.44);
            b.wbox(Fin::CastStone, &w, [p.rt() - 0.02, p.rt() + 0.14], [p.sill, p.spring], [0.0, 0.24], false, false, 0.44);
            // Ornate hanging dark-bronze lantern fixture centered beneath each entrance arch (mhs_2026_2.jpg!)
            b.wbox(Fin::Frame, &w, [p.s - 0.04, p.s + 0.04], [p.spring - 0.10, p.top() - 0.10], [-0.36, -0.28], false, false, 0.70);
            b.wbox(Fin::Frame, &w, [p.s - 0.22, p.s + 0.22], [p.spring - 0.56, p.spring - 0.10], [-0.46, -0.18], true, true, 0.85);
            b.wbox(Fin::CastStone, &w, [p.s - 0.14, p.s + 0.14], [p.spring - 0.48, p.spring - 0.18], [-0.48, -0.16], false, false, 1.05);
        }
        // Deeply recessed upper 12 multi-pane windows (0.58 m carved stone jamb shadow depth + 3x4 crisp muntin cadence!)
        for o in &ops[2..] {
            b.opening(Fin::CastStone, &w, o, 0.58, BackKind::Glass, 3, 4, Some(Fin::CastStone), None);
            b.wbox(Fin::CastStone, &w, [o.l() - 0.10, o.l()], [o.sill, o.spring], [0.0, 0.12], false, false, 0.54);
            b.wbox(Fin::CastStone, &w, [o.rt(), o.rt() + 0.10], [o.sill, o.spring], [0.0, 0.12], false, false, 0.54);
        }

        // Deep high-relief 3D Churrigueresque vertical pilasters, grand central Baroque niche pier & carved bosses (mhs_2026_2.jpg!)
        let pier_fracs = [0.028, 0.252, 0.500, 0.748, 0.972];
        for (pi, &pf) in pier_fracs.iter().enumerate() {
            let px = bw * pf;
            let pw = if pi == 2 { 1.24 } else if pi == 0 || pi == 4 { 0.92 } else { 0.68 };
            // Dark recessed edge shadow channels flanking each pilaster for crisp carved relief
            b.wbox(Fin::CastStone, &w, [px - pw * 0.58, px - pw * 0.46], [stair_top, h_fp], [0.0, 0.18], false, false, 0.44);
            b.wbox(Fin::CastStone, &w, [px + pw * 0.46, px + pw * 0.58], [stair_top, h_fp], [0.0, 0.18], false, false, 0.44);
            // Primary stepped pilaster backing pier
            b.wbox(Fin::CastStone, &w, [px - pw * 0.48, px + pw * 0.48], [stair_top, h_fp + 0.25], [0.0, 0.48], false, false, 0.84);
            if pi == 2 {
                // Extra-wide grand central Churrigueresque Baroque niche pier: twin engaged colonnettes framing dark recessed niches!
                for sx in [-0.30, 0.30] {
                    b.wbox(Fin::CastStone, &w, [px + sx - 0.18, px + sx + 0.18], [stair_top + 0.4, h_fp - 0.25], [0.48, 0.82], false, true, 1.06);
                }
                for &(sill, top) in &floor_ys {
                    b.wbox(Fin::CastStone, &w, [px - 0.18, px + 0.18], [sill + 0.3, top - 0.3], [0.40, 0.54], false, true, 0.48);
                    b.wbox(Fin::CastStone, &w, [px - 0.13, px + 0.13], [sill + 0.8, top - 0.8], [0.54, 0.76], false, true, 1.04);
                }
            } else {
                // Proud sculpted central colonnette / Baroque relief shaft catching direct sun
                b.wbox(Fin::CastStone, &w, [px - pw * 0.23, px + pw * 0.23], [stair_top + 0.4, h_fp - 0.25], [0.48, 0.80], false, true, 1.06);
            }
            // Fine horizontal Churrigueresque carved stone bosses & recessed shadow bands along each pilaster shaft
            for k in 0..15 {
                let yy = 3.0 + k as f64 * 1.02;
                if yy < h_fp - 0.6 {
                    b.wbox(Fin::CastStone, &w, [px - pw * 0.36, px + pw * 0.36], [yy, yy + 0.16], [0.48, 0.86], false, true, 0.52);
                    b.wbox(Fin::CastStone, &w, [px - pw * 0.30, px + pw * 0.30], [yy + 0.16, yy + 0.42], [0.48, 0.88], false, true, 1.05);
                }
            }
            // Ground-level carved circular Baroque cartouche medallions on the 3 main entry piers (M / H / S in mhs_2026_2.jpg)
            if pi == 0 || pi == 2 || pi == 4 {
                b.wbox(Fin::CastStone, &w, [px - 0.34, px + 0.34], [4.35, 5.15], [0.52, 0.78], false, true, 0.56);
                b.wbox(Fin::CastStone, &w, [px - 0.22, px + 0.22], [4.48, 5.02], [0.78, 0.94], false, true, 1.08);
            }
            // Deeply projecting carved capitals, scrolled corbels & dark shadow soffits at every story
            for by in [6.20, 10.20, 14.20, 18.10] {
                b.wbox(Fin::CastStone, &w, [px - pw * 0.66, px + pw * 0.66], [by - 0.18, by], [0.0, 0.60], false, true, 0.46);
                b.wbox(Fin::CastStone, &w, [px - pw * 0.72, px + pw * 0.72], [by, by + 0.74], [0.0, 0.86], false, true, 0.96);
            }
            // Slender stepped Baroque finial pinnacle rising above the cresting frieze
            b.wbox(Fin::CastStone, &w, [px - 0.30, px + 0.30], [h_fp, h_fp + 0.78], [0.0, 0.56], true, false, 0.98);
            b.wbox(Fin::CastStone, &w, [px - 0.18, px + 0.18], [h_fp + 0.78, h_fp + 1.24], [0.06, 0.48], true, false, 1.04);
        }
        // Outward scrolled corner volute brackets flanking the upper frontispiece crown (05-mission-high.jpg!)
        for &(cx, dir) in &[(-0.42, -1.0_f64), (bw + 0.42, 1.0_f64)] {
            b.wbox(Fin::CastStone, &w, [cx - 0.35, cx + 0.35], [17.8, 19.35], [0.0, 0.52], true, true, 0.90);
            b.wbox(Fin::CastStone, &w, [cx + dir * 0.18 - 0.26, cx + dir * 0.18 + 0.26], [18.9, 19.6], [0.04, 0.46], true, true, 0.98);
        }
        // Sculpted broken Baroque window pediments, deep shadow soffits & carved relief spandrel medallions over every upper window
        for &(sill, top) in &floor_ys {
            for &cs in &col_cs {
                // Dark shadow groove under window hood + bold projecting carved lintel hood + scrolled broken pediment ears
                b.wbox(Fin::CastStone, &w, [cs - win_w * 0.56, cs + win_w * 0.56], [top - 0.02, top + 0.14], [0.0, 0.36], false, true, 0.46);
                b.wbox(Fin::CastStone, &w, [cs - win_w * 0.62, cs + win_w * 0.62], [top + 0.14, top + 0.44], [0.0, 0.54], false, true, 1.04);
                b.wbox(Fin::CastStone, &w, [cs - win_w * 0.48, cs - win_w * 0.14], [top + 0.44, top + 0.64], [0.16, 0.48], false, true, 0.98);
                b.wbox(Fin::CastStone, &w, [cs + win_w * 0.14, cs + win_w * 0.48], [top + 0.44, top + 0.64], [0.16, 0.48], false, true, 0.98);
                b.wbox(Fin::CastStone, &w, [cs - 0.14, cs + 0.14], [top + 0.44, top + 0.72], [0.22, 0.56], false, true, 1.06);
                // Recessed dark carved spandrel panel + raised central Baroque cartouche medallion boss
                b.wbox(Fin::CastStone, &w, [cs - win_w * 0.48, cs + win_w * 0.48], [sill - 0.62, sill - 0.14], [0.0, 0.18], false, true, 0.54);
                b.wbox(Fin::CastStone, &w, [cs - win_w * 0.22, cs + win_w * 0.22], [sill - 0.52, sill - 0.22], [0.18, 0.40], false, true, 1.06);
            }
        }
        // Bold overhanging horizontal Churrigueresque entablatures & deep dark shadow undercut grooves
        for &(y0, y1, proj) in &[
            (6.10, 7.05, 0.60),
            (10.10, 11.00, 0.54),
            (14.10, 15.00, 0.54),
            (18.05, 19.25, 0.72),
        ] {
            // Deep dark carved recess directly underneath each cornice slab
            b.wbox(Fin::CastStone, &w, [-0.28, bw + 0.28], [y0 - 0.24, y0], [0.0, proj * 0.62], false, true, 0.44);
            // Main entablature frieze + proud sunlit upper cornice fillet
            b.wbox(Fin::CastStone, &w, [-0.36, bw + 0.36], [y0, y1 - 0.26], [0.0, proj * 0.78], false, true, 0.84);
            b.wbox(Fin::CastStone, &w, [-0.44, bw + 0.44], [y1 - 0.26, y1], [0.0, proj], false, true, 1.05);
        }
        // Continuous carved Baroque cresting frieze of slender pinnacles + shadowed arch niches (y = 19.25..20.45 m)
        let n_crest = 14usize;
        for i in 0..n_crest {
            let cx = bw * (i as f64 + 0.5) / n_crest as f64;
            let pitch = bw / n_crest as f64;
            // Recessed dark carved niche between finials
            b.wbox(Fin::CastStone, &w, [cx - pitch * 0.44, cx + pitch * 0.44], [19.25, 19.95], [0.0, 0.22], true, false, 0.54);
            // Slender stepped carved cresting pinnacle (capped cleanly below main pier finials at h_fp = 20.4 m)
            let ch = if i % 2 == 0 { 0.92 } else { 0.68 };
            b.wbox(Fin::CastStone, &w, [cx - 0.22, cx + 0.22], [19.25, 19.25 + ch], [0.16, 0.44], true, false, 1.00);
            b.wbox(Fin::CastStone, &w, [cx - 0.13, cx + 0.13], [19.25 + ch, 19.25 + ch + 0.20], [0.20, 0.40], true, false, 1.06);
        }

        // Iconic curved white stucco Spanish Baroque `espadaña` gable behind frontispiece top (05-mission-high.jpg!)
        // Open central round arch cutout letting sky show through, flanked by graceful stepped/curved Mission shoulders.
        let g_v = v_f + 1.3;
        let gc_u = (u_fp0 + u_fp1) * 0.5;
        let gw_h = bw * 0.46;
        let gw_wall = Wall::new([gc_u - gw_h, g_v], [gc_u + gw_h, g_v], [0.0, -1.0]);
        let g_arch = Op { s: gw_h, w: 2.0, sill: h_fp + 0.30, spring: h_fp + 1.70, arch: ArchStyle::Round };
        let (p0, p1) = (gw_h * 0.46, gw_h * 1.54);
        // Smoothly stepped curved Baroque shoulders on left & right (disjoint from center bay -> zero Z-fighting)
        for &(f0, f1, top_off) in &[
            (0.00, 0.16, 0.72),
            (0.16, 0.32, 1.18),
            (0.32, 0.46, 1.82),
        ] {
            b.wbox(Fin::Stucco, &gw_wall, [gw_h * f0, gw_h * f1], [h_fp - 0.3, h_fp + top_off], [-0.45, 0.0], true, false, 1.0);
            b.wbox(Fin::Trim, &gw_wall, [gw_h * f0 - 0.04, gw_h * f1 + 0.04], [h_fp + top_off, h_fp + top_off + 0.16], [-0.48, 0.08], true, true, 0.95);
            let rf0 = 2.0 - f1;
            let rf1 = 2.0 - f0;
            b.wbox(Fin::Stucco, &gw_wall, [gw_h * rf0, gw_h * rf1], [h_fp - 0.3, h_fp + top_off], [-0.45, 0.0], true, false, 1.0);
            b.wbox(Fin::Trim, &gw_wall, [gw_h * rf0 - 0.04, gw_h * rf1 + 0.04], [h_fp + top_off, h_fp + top_off + 0.16], [-0.48, 0.08], true, true, 0.95);
        }
        // Center open-arched gable wall (front + back faces + open jambs/arch soffit, sky visible through arch!)
        b.panel(Fin::Stucco, &gw_wall, [p0, p1], [h_fp - 0.3, h_fp + 3.15], 0.0, &[g_arch], 1.0);
        let gw_back = Wall::new([gc_u + gw_h, g_v + 0.45], [gc_u - gw_h, g_v + 0.45], [0.0, 1.0]);
        let g_arch_back = Op { s: gw_h, w: 2.0, sill: h_fp + 0.30, spring: h_fp + 1.70, arch: ArchStyle::Round };
        b.panel(Fin::Stucco, &gw_back, [p0, p1], [h_fp - 0.3, h_fp + 3.15], 0.0, &[g_arch_back], 1.0);
        b.wbox(Fin::Stucco, &gw_wall, [p0, p0 + 0.12], [h_fp + 1.82, h_fp + 3.15], [-0.45, 0.0], false, false, 0.96);
        b.wbox(Fin::Stucco, &gw_wall, [p1 - 0.12, p1], [h_fp + 1.82, h_fp + 3.15], [-0.45, 0.0], false, false, 0.96);
        b.wbox(Fin::Stucco, &gw_wall, [g_arch.l() - 0.02, g_arch.l() + 0.08], [g_arch.sill, g_arch.spring], [-0.45, 0.0], false, false, 0.85);
        b.wbox(Fin::Stucco, &gw_wall, [g_arch.rt() - 0.08, g_arch.rt() + 0.02], [g_arch.sill, g_arch.spring], [-0.45, 0.0], false, false, 0.85);
        b.wbox(Fin::Stucco, &gw_wall, [g_arch.l(), g_arch.rt()], [g_arch.sill - 0.08, g_arch.sill], [-0.45, 0.0], false, false, 0.90);
        // Rounded Baroque crown pediment over arch
        b.wbox(Fin::Stucco, &gw_wall, [gw_h * 0.62, gw_h * 1.38], [h_fp + 3.15, h_fp + 3.55], [-0.45, 0.02], true, false, 1.0);
        b.wbox(Fin::Trim, &gw_wall, [gw_h * 0.56, gw_h * 1.44], [h_fp + 3.55, h_fp + 3.75], [-0.50, 0.10], true, true, 0.96);
    }

    // =========================================================================
    // 5. ICONIC SPANISH BAROQUE BELL TOWER + FINE MOSAIC DOME + CONTINUOUS SPIRE
    // =========================================================================
    {
        // Anchored directly east of the frontispiece (u_surveyed ~ 118.4, v_surveyed ~ 10.6)
        let tc_u = su(118.4);
        let tc_v = sv(10.6);
        // Taller, more slender graceful shaft + sculpted belfry matching 05-mission-high.jpg proportions!
        let h0 = 3.55; // 7.1 m square white stucco shaft
        let y_shaft_top = 30.2; // rises ~10 m cleanly above the 20.4 m frontispiece
        let y_belfry_top = 38.65;
        let y_dome_base = 38.90;
        let y_dome_top = 43.10;
        let y_finial_top = 44.20;
        let y_spire_top = 52.6;

        // Clean bright warm-white stucco square tower shaft (foot -> 30.2 m)
        b.uvbox(Fin::Stucco, [tc_u - h0, tc_u + h0], [tc_v - h0, tc_v + h0], [foot, y_shaft_top], b.pal.stucco);

        // 4 faces of tower shaft: sculpted ivory-stucco Baroque cartouche slit window + pendant console (05-mission-high.jpg!)
        let shaft_faces = [
            Wall::new([tc_u - h0, tc_v - h0], [tc_u + h0, tc_v - h0], [0.0, -1.0]), // South (faces Dolores Park!)
            Wall::new([tc_u + h0, tc_v - h0], [tc_u + h0, tc_v + h0], [1.0, 0.0]),  // East
            Wall::new([tc_u + h0, tc_v + h0], [tc_u - h0, tc_v + h0], [0.0, 1.0]),  // North
            Wall::new([tc_u - h0, tc_v + h0], [tc_u - h0, tc_v - h0], [-1.0, 0.0]), // West
        ];
        for w in &shaft_faces {
            let mid = w.len * 0.5;
            // Subtle shaded cornice reveal directly under the sandstone belfry balcony
            b.wbox(Fin::Stucco, w, [0.0, w.len], [29.05, 29.45], [0.0, 0.08], false, true, 0.78);
            // Sculpted pale warm-ivory cartouche surround & deep crisp shadow vertical lancet slit (matches 05-mission-high.jpg!)
            b.wbox(Fin::Stucco, w, [mid - 0.90, mid + 0.90], [26.25, 28.95], [0.0, 0.24], false, true, 0.94);
            b.wbox(Fin::Stucco, w, [mid - 1.06, mid + 1.06], [28.65, 29.05], [0.0, 0.34], false, true, 0.88);
            b.wbox(Fin::Stucco, w, [mid - 0.48, mid + 0.48], [26.52, 28.60], [0.22, 0.28], false, true, 0.72);
            b.wbox(Fin::Dark, w, [mid - 0.24, mid + 0.24], [26.68, 28.46], [0.26, 0.31], false, false, 1.0);
            // Tapered ivory diamond/scroll console pendant beneath the cartouche
            b.wbox(Fin::Stucco, w, [mid - 0.64, mid + 0.64], [25.60, 26.25], [0.0, 0.20], false, true, 0.90);
            b.wbox(Fin::Stucco, w, [mid - 0.30, mid + 0.30], [25.02, 25.60], [0.0, 0.14], false, true, 0.86);
        }

        // Bold 3-tier corbelled carved buff-sandstone belfry cornice / balcony w/ dark shadow undercut & carved front shield (11-mission-high-tower-closeup.jpg!)
        b.uvbox(Fin::CastStone, [tc_u - h0 - 0.12, tc_u + h0 + 0.12], [tc_v - h0 - 0.12, tc_v + h0 + 0.12], [29.40, 29.65], mul(b.pal.cast_stone, 0.52));
        b.uvbox(Fin::CastStone, [tc_u - h0 - 0.28, tc_u + h0 + 0.28], [tc_v - h0 - 0.28, tc_v + h0 + 0.28], [29.65, 30.18], mul(b.pal.cast_stone, 0.84));
        b.uvbox(Fin::CastStone, [tc_u - h0 - 0.58, tc_u + h0 + 0.58], [tc_v - h0 - 0.58, tc_v + h0 + 0.58], [30.18, 30.74], b.pal.cast_stone);
        b.uvbox(Fin::CastStone, [tc_u - h0 - 0.78, tc_u + h0 + 0.78], [tc_v - h0 - 0.78, tc_v + h0 + 0.78], [30.74, 31.15], mul(b.pal.cast_stone, 1.04));
        // Ornate carved circular stone shield medallion on each belfry balcony bracket directly above the shaft cartouche
        for w in &shaft_faces {
            let mid = w.len * 0.5;
            b.wbox(Fin::CastStone, w, [mid - 1.15, mid + 1.15], [29.25, 30.85], [0.40, 0.92], false, true, 0.92);
            b.wbox(Fin::CastStone, w, [mid - 0.58, mid + 0.58], [29.60, 30.52], [0.92, 1.08], false, true, 1.06);
        }

        // 4 prominent tall sculpted Baroque corner urns/finials flanking the belfry (05-mission-high.jpg!)
        let urn_prof = [
            [0.50, 31.15],
            [0.36, 31.50],
            [0.64, 32.15],
            [0.72, 32.90],
            [0.50, 33.60],
            [0.28, 34.00],
            [0.42, 34.35],
            [0.14, 34.95],
        ];
        for su_s in [-1.0, 1.0] {
            for sv_s in [-1.0, 1.0] {
                let uu = tc_u + su_s * (h0 - 0.08);
                let vv = tc_v + sv_s * (h0 - 0.08);
                b.lathe_local(Fin::CastStone, uu, vv, &urn_prof, 10, mul(b.pal.cast_stone, 0.98));
            }
        }

        // Tall, slender, richly carved tan cast-stone Belfry Stage (y = 31.1..38.2 m, 5.5 m square)
        let hb = 2.75;
        let belfry_faces = [
            Wall::new([tc_u - hb, tc_v - hb], [tc_u + hb, tc_v - hb], [0.0, -1.0]),
            Wall::new([tc_u + hb, tc_v - hb], [tc_u + hb, tc_v + hb], [1.0, 0.0]),
            Wall::new([tc_u + hb, tc_v + hb], [tc_u - hb, tc_v + hb], [0.0, 1.0]),
            Wall::new([tc_u - hb, tc_v + hb], [tc_u - hb, tc_v - hb], [-1.0, 0.0]),
        ];
        // Deep dark interior chamber inside belfry so tall arches read as dramatic shadowed voids
        b.uvbox(Fin::Dark, [tc_u - hb + 0.92, tc_u + hb - 0.92], [tc_v - hb + 0.92, tc_v + hb - 0.92], [31.15, 37.8], b.pal.dark);
        // Hanging aged-bronze bell silhouette suspended inside the dark belfry arch
        let bell_prof = [
            [0.84, 33.1],
            [0.70, 33.55],
            [0.54, 34.25],
            [0.44, 34.85],
            [0.24, 35.15],
            [0.12, 35.65],
        ];
        b.lathe_local(Fin::Dark, tc_u, tc_v, &bell_prof, 10, srgb_hex(0x30261d));

        for w in &belfry_faces {
            let mid = w.len * 0.5;
            // Taller, grander open round-arched belfry opening (2.06 m wide x 5.03 m tall, deep 0.86 m shadow recess!)
            let arch = Op { s: mid, w: 2.06, sill: 31.15, spring: 35.15, arch: ArchStyle::Round };
            b.panel(Fin::CastStone, w, [0.0, w.len], [31.15, y_belfry_top], 0.0, &[arch], 0.90);
            b.opening(Fin::CastStone, w, &arch, 0.86, BackKind::DarkVoid, 1, 1, None, Some((Fin::CastStone, 0.36, 0.34)));
            // Dark wrought-iron balustrade rail, spindles & center carved stone urn pedestal inside belfry sill (11-mission-high-tower-closeup.jpg)
            b.wbox(Fin::CastStone, w, [arch.l() - 0.02, arch.rt() + 0.02], [31.15, 31.38], [-0.28, 0.06], false, false, 0.78);
            b.wbox(Fin::Frame, w, [arch.l() - 0.02, arch.rt() + 0.02], [31.92, 32.02], [-0.26, 0.04], false, true, 0.85);
            for bi in 0..7 {
                let bx = arch.l() + 0.16 + (arch.w - 0.32) * bi as f64 / 6.0;
                b.wbox(Fin::Frame, w, [bx - 0.035, bx + 0.035], [31.38, 31.94], [-0.20, -0.04], false, false, 0.80);
            }
            b.wbox(Fin::CastStone, w, [mid - 0.28, mid + 0.28], [31.38, 32.15], [-0.18, 0.18], true, true, 0.96);
            b.wbox(Fin::CastStone, w, [mid - 0.18, mid + 0.18], [32.15, 32.62], [-0.12, 0.12], true, true, 1.04);
            // Flanking twin carved Baroque corner pilasters w/ dark fluting shadow grooves, scrolled volutes & capitals
            for sx in [0.0, w.len - 1.12] {
                b.wbox(Fin::CastStone, w, [sx - 0.16, sx + 1.12], [31.15, y_belfry_top - 0.55], [0.0, 0.38], false, false, 0.84);
                // Dark carved shadow channels flanking the central pilaster shaft
                b.wbox(Fin::CastStone, w, [sx + 0.06, sx + 0.18], [31.4, 37.3], [0.34, 0.44], false, false, 0.48);
                b.wbox(Fin::CastStone, w, [sx + 0.86, sx + 0.98], [31.4, 37.3], [0.34, 0.44], false, false, 0.48);
                b.wbox(Fin::CastStone, w, [sx + 0.18, sx + 0.86], [31.4, 37.3], [0.38, 0.64], false, true, 1.04);
                // Ornate carved capital collars & dark shadow soffits at mid-shaft and arch spring level
                for cy in [33.1, 34.95, 36.85] {
                    b.wbox(Fin::CastStone, w, [sx - 0.18, sx + 1.18], [cy - 0.14, cy], [0.0, 0.56], false, true, 0.46);
                    b.wbox(Fin::CastStone, w, [sx - 0.22, sx + 1.22], [cy, cy + 0.48], [0.0, 0.72], false, true, 0.96);
                }
            }
            // Iconic circular oculus above each belfry arch w/ deeper aperture, sculpted stone ring & clear vertical spacing (05-mission-high.jpg!)
            let oc_y = 37.30;
            let oc_r = 0.48;
            let segs = 16usize;
            let want = b.wn(w, 1.0);
            let ring_col = mul(b.pal.cast_stone, 1.02);
            let inner_shadow = mul(b.pal.cast_stone, 0.46);
            let void_col = b.pal.dark;
            let ctr_d = b.p(w, mid, oc_y, 0.04);
            for i in 0..segs {
                let a0 = 2.0 * PI * i as f64 / segs as f64;
                let a1 = 2.0 * PI * (i + 1) as f64 / segs as f64;
                let p0 = b.p(w, mid + oc_r * a0.cos(), oc_y + oc_r * a0.sin(), 0.04);
                let p1 = b.p(w, mid + oc_r * a1.cos(), oc_y + oc_r * a1.sin(), 0.04);
                push_tri(b.mesh(Fin::Dark), ctr_d, p0, p1, void_col, want);
                // Recessed inner bevel ring for sharp shadow depth
                let r_sh = oc_r + 0.09;
                let s0 = b.p(w, mid + oc_r * a0.cos(), oc_y + oc_r * a0.sin(), 0.16);
                let s1 = b.p(w, mid + oc_r * a1.cos(), oc_y + oc_r * a1.sin(), 0.16);
                let s2 = b.p(w, mid + r_sh * a1.cos(), oc_y + r_sh * a1.sin(), 0.16);
                let s3 = b.p(w, mid + r_sh * a0.cos(), oc_y + r_sh * a0.sin(), 0.16);
                push_quad(b.mesh(Fin::CastStone), s0, s1, s2, s3, inner_shadow, want);
                // Proud outer carved stone oculus ring (top 38.04 < cornice undercut 38.09, bottom 36.56 > archivolt 36.54)
                let r1 = oc_r + 0.26;
                let q0 = b.p(w, mid + r_sh * a0.cos(), oc_y + r_sh * a0.sin(), 0.30);
                let q1 = b.p(w, mid + r_sh * a1.cos(), oc_y + r_sh * a1.sin(), 0.30);
                let q2 = b.p(w, mid + r1 * a1.cos(), oc_y + r1 * a1.sin(), 0.30);
                let q3 = b.p(w, mid + r1 * a0.cos(), oc_y + r1 * a0.sin(), 0.30);
                push_quad(b.mesh(Fin::CastStone), q0, q1, q2, q3, ring_col, want);
            }
            // Sculpted Baroque cornice & deep shadow undercut crowning the belfry above oculus
            b.wbox(Fin::CastStone, w, [-0.24, w.len + 0.24], [y_belfry_top - 0.56, y_belfry_top - 0.34], [0.0, 0.38], false, true, 0.46);
            b.wbox(Fin::CastStone, w, [-0.36, w.len + 0.36], [y_belfry_top - 0.34, y_belfry_top + 0.14], [0.0, 0.56], false, true, 1.04);
        }
        // Belfry top cap, 4 Baroque corner transition buttress scrolls & octagonal stone drum collar (05-mission-high.jpg!)
        b.uvbox(Fin::CastStone, [tc_u - hb - 0.15, tc_u + hb + 0.15], [tc_v - hb - 0.15, tc_v + hb + 0.15], [y_belfry_top - 0.18, y_dome_base], mul(b.pal.cast_stone, 0.88));
        for su_s in [-1.0, 1.0] {
            for sv_s in [-1.0, 1.0] {
                let cu = tc_u + su_s * (hb - 0.28);
                let cv = tc_v + sv_s * (hb - 0.28);
                b.uvbox(Fin::CastStone, [cu - 0.38, cu + 0.38], [cv - 0.38, cv + 0.38], [y_dome_base, y_dome_base + 0.78], mul(b.pal.cast_stone, 0.96));
                b.uvbox(Fin::CastStone, [cu - 0.24, cu + 0.24], [cv - 0.24, cv + 0.24], [y_dome_base + 0.78, y_dome_base + 1.24], mul(b.pal.cast_stone, 1.02));
            }
        }
        b.lathe_local(Fin::CastStone, tc_u, tc_v, &[[2.68, y_belfry_top], [2.58, y_dome_base + 0.14], [2.46, y_dome_base + 0.26]], 8, b.pal.cast_stone);

        // Ultra-Fine 48x18 Ornate Glazed Ceramic Mosaic Filigree Dome (y = 38.90..43.10 m)
        // Matched 1:1 to 11-mission-high-tower-closeup.jpg: terracotta-brown/cream/indigo diagonal chevrons
        // + luminous turquoise-teal & golden-ochre star-rosette medallions + emerald-teal ceramic base & finial collars!
        let terracotta_glaze = srgb_hex(0x7c4a38);
        let turquoise = srgb_hex(0x4792a1);
        let deep_teal = srgb_hex(0x2a5a64);
        let indigo = srgb_hex(0x2c3f54);
        let gold = srgb_hex(0xd0a250);
        let aged_cream = srgb_hex(0xd9d0bd);
        let rib_stone = srgb_hex(0xc0b299);
        let dome_segs = 48usize; // 6 fine glazed tile columns per octagonal face
        let dome_rings = 18usize;
        let dome_r = 2.45;
        let dome_h = y_dome_top - y_dome_base;
        let ring_ry = |r: usize| -> (f64, f64) {
            let t = r as f64 / dome_rings as f64;
            let phi = t * PI * 0.5;
            let rad = dome_r * phi.cos().powf(0.84) + 0.22 * (1.0 - phi.cos());
            let rad = if r == dome_rings { 0.40 } else { rad };
            let y = y_dome_base + dome_h * phi.sin().powf(0.95);
            (rad, y)
        };
        for r in 0..dome_rings {
            let (r0, y0) = ring_ry(r);
            let (r1, y1) = ring_ry(r + 1);
            for s_i in 0..dome_segs {
                let a0 = 2.0 * PI * s_i as f64 / dome_segs as f64 + PI / 8.0;
                let a1 = 2.0 * PI * (s_i + 1) as f64 / dome_segs as f64 + PI / 8.0;
                let am = (a0 + a1) * 0.5;
                let p0 = b.f.at(tc_u + r0 * a0.cos(), tc_v + r0 * a0.sin(), y0);
                let p1 = b.f.at(tc_u + r0 * a1.cos(), tc_v + r0 * a1.sin(), y0);
                let p2 = b.f.at(tc_u + r1 * a1.cos(), tc_v + r1 * a1.sin(), y1);
                let p3 = b.f.at(tc_u + r1 * a0.cos(), tc_v + r1 * a0.sin(), y1);
                // Symmetrical coordinate within each of the 8 octagonal dome faces (0..5 -> mirrored 0,1,2,2,1,0)
                let fc = s_i % 6;
                let sym = fc.min(5 - fc); // 0 = rib edge, 1 = mid petal, 2 = face center
                let chev = (s_i + r) % 3;
                let col = match r {
                    // Geometric emerald-teal, terracotta & cream glazed ceramic skirt band (11-mission-high-tower-closeup.jpg)
                    0 => match s_i % 3 {
                        0 => deep_teal,
                        1 => aged_cream,
                        _ => terracotta_glaze,
                    },
                    1 => if s_i % 2 == 0 { turquoise } else { terracotta_glaze },
                    2 => if (s_i + 1) % 2 == 0 { aged_cream } else { indigo },
                    // Narrow golden-ochre & terracotta zigzag collar
                    3 => if sym == 2 { gold } else if chev == 0 { terracotta_glaze } else { aged_cream },
                    // Main ornate turquoise-teal & gold star-rosette medallions set inside terracotta/cream/indigo chevrons!
                    4 | 12 => match sym {
                        0 => if chev == 0 { terracotta_glaze } else { aged_cream },
                        1 => indigo,
                        _ => turquoise,
                    },
                    5 | 11 => match sym {
                        0 => if chev == 1 { indigo } else { aged_cream },
                        1 => turquoise,
                        _ => gold,
                    },
                    6 | 10 => match sym {
                        0 => terracotta_glaze,
                        1 => gold,
                        _ => turquoise,
                    },
                    7 | 9 => match sym {
                        0 => aged_cream,
                        1 => turquoise,
                        _ => aged_cream,
                    },
                    8 => match sym {
                        0 => indigo,
                        1 => aged_cream,
                        _ => gold, // luminous golden starburst heart inside turquoise rosette
                    },
                    // Upper terracotta/cream/indigo chevron crown converging to cupola finial
                    13 | 14 => match chev {
                        0 => terracotta_glaze,
                        1 => aged_cream,
                        _ => indigo,
                    },
                    15 => if sym == 2 { turquoise } else { aged_cream },
                    16 => gold,
                    _ => deep_teal,
                };
                // Subtle ceramic kiln glaze micro-variation so tiles read handcrafted
                let glaze = 0.94 + 0.12 * h01(r as f64, s_i as f64, 947);
                let want = b.f.dir(am.cos(), am.sin(), 0.75);
                push_quad(b.mesh(Fin::Mosaic), p0, p1, p2, p3, mul(col, glaze), want);
            }
        }
        // 8 slender raised aged-stone Baroque ribs along the dome's octagonal seams
        for k in 0..8 {
            let ang = 2.0 * PI * k as f64 / 8.0 + PI / 8.0;
            for r in 0..dome_rings {
                let (r0, y0) = ring_ry(r);
                let (r1, y1) = ring_ry(r + 1);
                let p0 = b.f.at(tc_u + (r0 + 0.03) * ang.cos(), tc_v + (r0 + 0.03) * ang.sin(), y0);
                let p1 = b.f.at(tc_u + (r1 + 0.03) * ang.cos(), tc_v + (r1 + 0.03) * ang.sin(), y1);
                b.mesh(Fin::Trim).beam_up(p0, p1, 0.10, 0.09, rib_stone, None);
            }
        }

        // Glazed turquoise ceramic neck ring + carved stone cupola finial collar (11-mission-high-tower-closeup.jpg!)
        b.lathe_local(Fin::Mosaic, tc_u, tc_v, &[[0.68, y_dome_top - 0.08], [0.72, y_dome_top + 0.24], [0.54, y_dome_top + 0.44]], 12, turquoise);
        let finial_prof = [
            [0.56, y_dome_top + 0.38],
            [0.54, y_dome_top + 0.72],
            [0.34, y_finial_top],
        ];
        b.lathe_local(Fin::CastStone, tc_u, tc_v, &finial_prof, 10, b.pal.cast_stone);

        // Crisp unbroken white flagpole spire (y = 43.75..52.2 m, min radius 0.11 m so zero sub-pixel breaks!)
        let spire_prof = [
            [0.17, y_finial_top - 0.1],
            [0.15, y_finial_top + 2.5],
            [0.13, y_finial_top + 5.5],
            [0.11, y_spire_top - 0.3],
            [0.19, y_spire_top - 0.12],
            [0.08, y_spire_top + 0.1],
        ];
        b.lathe_local(Fin::WhiteMetal, tc_u, tc_v, &spire_prof, 8, b.pal.white_metal);
    }

    // =========================================================================
    // 6. EAST 1-STORY PROJECTING TERRACOTTA-ROOFED COURTYARD / GYM WING (u = 122.15..170.7*s)
    // =========================================================================
    {
        // Short recessed terracotta-roofed hyphen connecting Bell Tower to East Wing w/ tall staircase window & carved apron (mhs_2026_2.jpg right!)
        let hyp_u0 = su(118.4);
        let hyp_u1 = u_ew0 + 0.2;
        let hyp_v0 = sv(8.8);
        let hyp_v1 = sv(16.8);
        let h_hyp = 9.2;
        b.uvbox(Fin::Stucco, [hyp_u0, hyp_u1], [hyp_v0 + 0.60, hyp_v1], [foot, h_hyp], b.pal.stucco);
        let w_hyp = Wall::new([hyp_u0, hyp_v0], [hyp_u1, hyp_v0], [0.0, -1.0]);
        let hyp_door = Op { s: w_hyp.len * 0.55, w: 1.9, sill: 0.0, spring: 2.3, arch: ArchStyle::Round };
        let hyp_win = Op { s: w_hyp.len * 0.55, w: 2.0, sill: 4.1, spring: 8.2, arch: ArchStyle::Flat };
        b.panel_bands(Fin::Stucco, &w_hyp, [0.0, w_hyp.len], [foot, h_hyp], &[3.4], 0.0, &[hyp_door, hyp_win], 1.0);
        b.opening(Fin::Stucco, &w_hyp, &hyp_door, 0.42, BackKind::Door, 2, 1, None, None);
        b.opening(Fin::Stucco, &w_hyp, &hyp_win, 0.36, BackKind::Glass, 2, 4, Some(Fin::CastStone), None);
        // Carved sandstone Baroque apron scroll below hyphen staircase window (mhs_2026_2.jpg!)
        b.wbox(Fin::CastStone, &w_hyp, [hyp_win.l() - 0.16, hyp_win.rt() + 0.16], [3.55, 4.08], [0.0, 0.32], false, true, 0.94);
        b.wbox(Fin::CastStone, &w_hyp, [hyp_win.l() + 0.12, hyp_win.rt() - 0.12], [3.15, 3.55], [0.0, 0.22], false, true, 0.84);
        b.hipped_roof(Fin::Terracotta, [hyp_u0, hyp_u1], [hyp_v0, hyp_v1], h_hyp - 0.1, h_hyp + 1.8, 0.4, true);

        // Projecting 1-story East Courtyard/Gym Wing fronting 18th St (v = 0..16.8*s)
        let h_eave = 7.9;
        let h_ridge = 11.8;
        // Inset backing box behind south arched windows (reveal 0.42 m < 0.62 m) + close west/east corner returns
        b.uvbox(Fin::Stucco, [u_ew0, u_ew1], [v_ew_front + 0.62, v_ew_back], [foot, h_eave], b.pal.stucco);
        b.uvbox(Fin::Stucco, [u_ew0, u_ew0 + 0.62], [v_ew_front, v_ew_front + 0.62], [foot, h_eave], b.pal.stucco);
        b.uvbox(Fin::Stucco, [u_ew1 - 0.62, u_ew1], [v_ew_front, v_ew_front + 0.62], [foot, h_eave], b.pal.stucco);
        let w_s = Wall::new([u_ew0, v_ew_front], [u_ew1, v_ew_front], [0.0, -1.0]);
        let cs = evenly_spaced(0.0, w_s.len, 3.6, 7.2);
        let ops: Vec<Op> = cs
            .iter()
            .map(|&c| Op { s: c, w: 3.1, sill: 1.8, spring: 5.2, arch: ArchStyle::Round })
            .collect();
        b.panel(Fin::Stucco, &w_s, [0.0, w_s.len], [foot, h_eave], 0.0, &ops, 1.0);
        for o in &ops {
            b.opening(Fin::Stucco, &w_s, o, 0.42, BackKind::Glass, 3, 2, Some(Fin::Trim), None);
        }
        b.wbox(Fin::Trim, &w_s, [-0.15, w_s.len + 0.15], [foot, 1.4], [0.0, 0.14], false, false, 0.88);
        b.wbox(Fin::Trim, &w_s, [-0.25, w_s.len + 0.25], [h_eave - 0.35, h_eave], [0.0, 0.30], false, true, 0.95);

        // Bold terracotta red clay barrel-tile gabled roof (west & east white stucco gables visible in mhs_2026_1.jpg!)
        b.gable_roof(
            Fin::Terracotta,
            Some(Fin::Stucco),
            None,
            [u_ew0, u_ew1],
            [v_ew_front, v_ew_back],
            h_eave - 0.12,
            h_ridge,
            0.55,
            true,
        );
    }

    // =========================================================================
    // 7. EAST 3-STORY CLASSROOM WING + CAST-STONE TOP-FLOOR CORNER PAVILION
    // =========================================================================
    {
        // Middle 3-story recessed white stucco link (u = 121..144*s, v = 27..58.8*s)
        let u0 = su(120.5);
        let u1 = v_ep_u0;
        let h_m = 17.6;
        b.uvbox(Fin::Stucco, [u0, u1], [v_em_front + 0.58, v_em_back], [foot, h_m], b.pal.stucco);
        b.uvbox(Fin::Roof, [u0 + 0.5, u1 - 0.5], [v_em_front + 0.8, v_em_back - 0.5], [h_m - 0.6, h_m - 0.15], b.pal.roof);

        let wm = Wall::new([u0, v_em_front], [u1, v_em_front], [0.0, -1.0]);
        let cs = evenly_spaced(0.0, wm.len, 2.0, 4.6);
        let mut ops = Vec::new();
        for &c in &cs {
            for off in [-0.72, 0.72] {
                ops.push(Op { s: c + off, w: 1.16, sill: 8.6, spring: 11.4, arch: ArchStyle::Flat });
                ops.push(Op { s: c + off, w: 1.16, sill: 12.8, spring: 15.6, arch: ArchStyle::Flat });
            }
        }
        b.panel_bands(Fin::Stucco, &wm, [0.0, wm.len], [foot, h_m], &[12.0], 0.0, &ops, 1.0);
        for o in &ops {
            b.opening(Fin::Stucco, &wm, o, 0.34, BackKind::Glass, 2, 3, Some(Fin::Trim), None);
        }
        b.wbox(Fin::Trim, &wm, [-0.2, wm.len + 0.2], [h_m - 0.45, h_m], [0.0, 0.30], false, true, 0.94);

        // South-East Corner Projecting Pavilion (u = 144..170.7*s, v = 21.8..58.8*s)
        // Signature carved tan cast-stone top-floor arcaded gallery (05-mission-high.jpg far right!)
        let h_p = 18.4;
        // Inset core behind all 3 windowed facades (south, east, west; reveal 0.38 m < 0.60 m)
        b.uvbox(Fin::Stucco, [v_ep_u0 + 0.60, u_ew1 - 0.60], [v_ep_front + 0.60, v_em_back], [foot, h_p], b.pal.stucco);
        b.uvbox(Fin::Stucco, [v_ep_u0, u_ew1], [v_em_back - 0.60, v_em_back], [foot, h_p], b.pal.stucco);
        b.uvbox(Fin::Roof, [v_ep_u0 + 0.7, u_ew1 - 0.7], [v_ep_front + 0.7, v_em_back - 0.7], [h_p - 0.5, h_p - 0.1], b.pal.roof);
        let wp_s = Wall::new([v_ep_u0, v_ep_front], [u_ew1, v_ep_front], [0.0, -1.0]);
        let wp_e = Wall::new([u_ew1, v_ep_front], [u_ew1, v_em_back], [1.0, 0.0]);
        let wp_w = Wall::new([v_ep_u0, v_em_front], [v_ep_u0, v_ep_front], [-1.0, 0.0]);
        for w in [wp_s, wp_e, wp_w] {
            let cs = evenly_spaced(0.0, w.len, 1.6, 5.2);
            let mut ops = Vec::new();
            for &c in &cs {
                if w.len > 10.0 {
                    ops.push(Op { s: c, w: 1.5, sill: 8.8, spring: 11.4, arch: ArchStyle::Flat });
                }
                // Crisp wide clerestory gallery window divided into multi-pane sash lights
                ops.push(Op { s: c, w: 3.3, sill: 14.4, spring: 17.2, arch: ArchStyle::Flat });
            }
            b.panel_bands(Fin::Stucco, &w, [0.0, w.len], [foot, h_p], &[13.2], 0.0, &ops, 1.0);
            for o in &ops {
                let top_fl = o.sill > 13.0;
                b.opening(
                    if top_fl { Fin::CastStone } else { Fin::Stucco },
                    &w,
                    o,
                    0.38,
                    BackKind::Glass,
                    if top_fl { 4 } else { 2 },
                    3,
                    Some(Fin::CastStone),
                    None,
                );
            }
            // Signature continuous carved tan cast-stone top-floor band + medallion frieze panels (05-mission-high.jpg!)
            b.wbox(Fin::CastStone, &w, [-0.18, w.len + 0.18], [13.0, 14.35], [0.0, 0.24], false, true, 0.94);
            for &c in &cs {
                // Decorative recessed frieze panel + cast-stone medallion studs under each top-floor window
                b.wbox(Fin::Stucco, &w, [c - 1.55, c + 1.55], [13.25, 14.05], [0.23, 0.27], false, false, 0.94);
                for k in -2..=2 {
                    let mx = c + k as f64 * 0.56;
                    b.wbox(Fin::CastStone, &w, [mx - 0.14, mx + 0.14], [13.48, 13.82], [0.26, 0.34], false, true, 0.86);
                }
            }
            b.wbox(Fin::CastStone, &w, [-0.25, w.len + 0.25], [17.3, h_p], [0.0, 0.42], false, true, 0.90);
            let mut piers = vec![0.4, w.len - 0.4];
            for pair in cs.windows(2) {
                piers.push((pair[0] + pair[1]) * 0.5);
            }
            for px in piers {
                b.wbox(Fin::CastStone, &w, [px - 0.42, px + 0.42], [14.3, 17.4], [0.0, 0.26], false, false, 0.95);
            }
        }
        // Shallow muted weathered-slate/stone hipped monitor roof over SE corner pavilion (matches 05-mission-high.jpg!)
        b.hipped_roof(Fin::Slate, [v_ep_u0 + 2.0, u_ew1 - 2.0], [v_ep_front + 2.0, v_em_back - 6.0], h_p - 0.1, h_p + 2.0, 0.35, true);
    }
}

// ---------------------------------------------------------------------------
// Hero Landmark #2: 601 Dolores Street (260112224, Red-Brick Gothic Revival Church)
// Mission Park Congregational / Golden Gate Lutheran Church ("Castle on the Park")
// ---------------------------------------------------------------------------

fn build_dolores_brick_church(pool: &mut MeshPool, level_at: &dyn Fn(f64, f64) -> f64) {
    let s = eo_data::groundscale::scale();
    let sc = |p: [f64; 2]| [p[0] * s, p[1] * s];

    // Surveyed corners of 260112224:
    // NW (-555.6, 2017.2), NE (-532.4, 2016.5), SE (-529.8, 2047.5), SW (-552.9, 2049.4)
    let nw = sc([-555.6, 2017.2]);
    let ne = sc([-532.4, 2016.5]);
    let sw = sc([-552.9, 2049.4]);
    let se = sc([-529.8, 2047.5]);

    // Frame: origin = NW (19th & Dolores corner), +u = East along 19th St, +v = South along Dolores St
    let dx = ne[0] - nw[0];
    let dz = ne[1] - nw[1];
    let depth = dx.hypot(dz); // ~23.2 * s (E-W)
    let u = [dx / depth, dz / depth];
    // South along Dolores St (+z): (-u[1], u[0]) -> check dot with (sw - nw)
    let mut n = [-u[1], u[0]];
    if (sw[0] - nw[0]) * n[0] + (sw[1] - nw[1]) * n[1] < 0.0 {
        n = [-n[0], -n[1]];
    }
    let span_v = ((sw[0] - nw[0]) * n[0] + (sw[1] - nw[1]) * n[1]).abs(); // ~32.3 * s (N-S)

    // Sample terrain across Dolores St front & all 4 corners
    let mut f = Frame { o: nw, u, n, base: 0.0 };
    let front_ys: Vec<f64> = (0..=8)
        .map(|i| {
            let vv = span_v * i as f64 / 8.0;
            let p = f.at(-1.2, vv, 0.0);
            level_at(p[0], p[2])
        })
        .collect();
    // Anchor at mid-front Dolores St level so downhill 19th St shows authentic church basement plinth
    f.base = front_ys[front_ys.len() / 2];
    let mut min_y = f.base;
    for p in [nw, ne, sw, se] {
        min_y = min_y.min(level_at(p[0], p[1]));
    }
    let foot = (min_y - f.base).min(0.0) - 2.6;

    let pal = Palette {
        stucco: [0.95, 0.94, 0.90],
        cast_stone: [0.95, 0.90, 0.81],
        // Weathered buff-limestone coping, sills, Gothic tracery & belt courses (01-view-ne-2026.jpg / 02-may-2025.jpg!)
        trim: [0.82, 0.78, 0.70],
        terracotta: [0.46, 0.28, 0.20],
        // Muted weathered historic dark clinker-red / dusty oxblood church brick (blends naturally into Mission blocks!)
        brick: [0.54, 0.33, 0.27],
        // Deep dark weathered charcoal-slate Gothic roof planes
        slate: [0.28, 0.30, 0.35],
        roof: [0.42, 0.42, 0.45],
        frame: [0.46, 0.44, 0.42],
        sash: [0.92, 0.88, 0.80],
        // Cream-limestone Gothic tracery mullions inside the pointed west-gable & belfry arches
        mullion_fin: Fin::Trim,
        white_metal: [0.92, 0.92, 0.92],
        // Deep leaded stained-glass / cathedral window tone
        glass: [0.036, 0.042, 0.052],
        blind: [0.14, 0.12, 0.10],
        dark: [0.012, 0.011, 0.012],
    };

    let mut b = B { f, pool, pal };

    let v_nave0 = 0.0;
    let v_nave1 = span_v * 0.43; // North Sanctuary Nave + grand west gable
    let v_tw0 = span_v * 0.41; // Tall square crenellated red-brick bell tower
    let v_tw1 = (v_tw0 + 7.8 * (0.5 + 0.5 * s)).min(span_v * 0.69);
    let v_chap0 = v_tw1 - 0.3; // South lower gabled entrance chapel
    let v_chap1 = span_v;

    // =========================================================================
    // 1. NORTH SANCTUARY NAVE + STEEP WEST-FACING GOTHIC GABLE (v = 0..0.43*span)
    // =========================================================================
    {
        let h_eave = 10.2;
        let h_ridge = 17.2;
        // Core brick body inset behind west (0.48 m) & north (0.42 m) Gothic window reveals
        b.uvbox(Fin::Brick, [0.68, depth], [v_nave0 + 0.62, v_nave1], [foot, h_eave], b.pal.brick);
        b.uvbox(Fin::Brick, [depth - 0.62, depth], [v_nave0, v_nave0 + 0.62], [foot, h_eave], b.pal.brick);
        b.uvbox(Fin::Brick, [0.0, 0.68], [v_nave1 - 0.62, v_nave1], [foot, h_eave], b.pal.brick);

        // West gable facade facing Dolores Park (u = 0): grand pointed Gothic window + buttresses!
        let w_west = Wall::new([0.0, v_nave1], [0.0, v_nave0], [-1.0, 0.0]);
        let gwin_w = (w_west.len * 0.38).clamp(4.2, 5.2);
        let gwin = Op {
            s: w_west.len * 0.5,
            w: gwin_w,
            sill: 2.9,
            spring: 6.2, // top = 6.2 + gwin_w*0.72 <= 9.95 m < h_eave (10.2 m) so zero gable overlap!
            arch: ArchStyle::Gothic,
        };
        // Full west wall up to gable eaves (and gable triangle up to 17.2 m)
        b.panel(Fin::Brick, &w_west, [0.0, w_west.len], [foot, h_eave], 0.0, &[gwin], 1.0);
        // Steep red-brick west & east triangular gables + limestone coping + steep charcoal-slate roof!
        b.gable_roof(
            Fin::Slate,
            Some(Fin::Brick),
            Some(Fin::Trim),
            [0.0, depth],
            [v_nave0, v_nave1],
            h_eave - 0.15,
            h_ridge,
            0.35,
            true,
        );
        b.opening(
            Fin::Brick,
            &w_west,
            &gwin,
            0.48,
            BackKind::Glass,
            4,
            3,
            Some(Fin::Trim),
            Some((Fin::Trim, 0.34, 0.24)),
        );
        // Small stone-trimmed gable lancet high in the west brick gable peak
        let peak_s = w_west.len * 0.5;
        b.wbox(Fin::Trim, &w_west, [peak_s - 0.55, peak_s + 0.55], [13.4, 14.8], [0.0, 0.18], false, true, 0.96);
        b.wbox(Fin::Dark, &w_west, [peak_s - 0.28, peak_s + 0.28], [13.6, 14.6], [0.16, 0.21], false, false, 1.0);

        // Stepped Gothic corner brick buttresses on NW & SW corners of nave with weathered tonal contrast & limestone caps
        for &bs in &[0.55, w_west.len - 0.55] {
            b.wbox(Fin::Brick, &w_west, [bs - 0.65, bs + 0.65], [foot, 5.2], [0.0, 0.72], false, false, 0.84);
            b.wbox(Fin::Trim, &w_west, [bs - 0.72, bs + 0.72], [5.2, 5.48], [0.0, 0.80], false, true, 0.96);
            b.wbox(Fin::Brick, &w_west, [bs - 0.55, bs + 0.55], [5.48, h_eave + 0.3], [0.0, 0.48], false, false, 0.92);
            b.wbox(Fin::Trim, &w_west, [bs - 0.62, bs + 0.62], [h_eave + 0.3, h_eave + 0.62], [0.0, 0.56], false, true, 0.96);
        }
        // Dark weathered basement plinth brick + stone water-table belt across Dolores front
        b.wbox(Fin::Brick, &w_west, [0.0, w_west.len], [foot, 1.75], [0.0, 0.08], false, false, 0.72);
        b.wbox(Fin::Trim, &w_west, [-0.15, w_west.len + 0.15], [1.75, 2.08], [0.0, 0.22], false, true, 0.96);
        b.wbox(Fin::Brick, &w_west, [-0.12, w_west.len + 0.12], [1.55, 1.75], [0.0, 0.14], false, true, 0.58);

        // North (19th St) flank: 4 tall pointed Gothic aisle windows separated by stepped brick buttresses
        let w_north = Wall::new([0.0, v_nave0], [depth, v_nave0], [0.0, -1.0]);
        let n_cs = evenly_spaced(0.0, w_north.len, 2.4, 5.2);
        let n_ops: Vec<Op> = n_cs
            .iter()
            .map(|&c| Op { s: c, w: 2.1, sill: 3.0, spring: 6.4, arch: ArchStyle::Gothic })
            .collect();
        b.panel(Fin::Brick, &w_north, [0.0, w_north.len], [foot, h_eave], 0.0, &n_ops, 0.94);
        for o in &n_ops {
            b.opening(Fin::Brick, &w_north, o, 0.44, BackKind::Glass, 3, 3, Some(Fin::Trim), Some((Fin::Trim, 0.24, 0.18)));
        }
        for (bi, pair) in n_cs.windows(2).enumerate() {
            let bs = (pair[0] + pair[1]) * 0.5;
            let bt = 0.84 + 0.10 * h01(bs, bi as f64, 919);
            b.wbox(Fin::Brick, &w_north, [bs - 0.42, bs + 0.42], [foot, h_eave - 0.5], [0.0, 0.50], false, false, bt);
            b.wbox(Fin::Trim, &w_north, [bs - 0.48, bs + 0.48], [h_eave - 0.5, h_eave - 0.22], [0.0, 0.56], false, true, 0.96);
        }
        b.wbox(Fin::Brick, &w_north, [0.0, w_north.len], [foot, 1.75], [0.0, 0.08], false, false, 0.72);
        b.wbox(Fin::Trim, &w_north, [-0.15, w_north.len + 0.15], [1.75, 2.08], [0.0, 0.20], false, true, 0.96);
    }

    // =========================================================================
    // 2. ICONIC TALL SQUARE CRENELLATED RED-BRICK BELL TOWER ("CASTLE ON THE PARK")
    // =========================================================================
    {
        let tw = v_tw1 - v_tw0; // ~8.2 m square
        let u0 = 0.6;
        let u1 = u0 + tw;
        let h_cornice = 20.0;
        let h_parapet = 21.8;

        // Solid dark interior belfry core + lower solid red-brick shaft
        b.uvbox(Fin::Brick, [u0, u1], [v_tw0, v_tw1], [foot, 13.6], b.pal.brick);
        b.uvbox(Fin::Dark, [u0 + 0.9, u1 - 0.9], [v_tw0 + 0.9, v_tw1 - 0.9], [13.5, h_cornice], b.pal.dark);
        b.uvbox(Fin::Roof, [u0 + 0.5, u1 - 0.5], [v_tw0 + 0.5, v_tw1 - 0.5], [h_cornice - 0.4, h_cornice + 0.1], b.pal.roof);

        let t_faces = [
            Wall::new([u0, v_tw1], [u0, v_tw0], [-1.0, 0.0]), // West (faces Dolores Park!)
            Wall::new([u0, v_tw0], [u1, v_tw0], [0.0, -1.0]), // North (faces 19th St!)
            Wall::new([u1, v_tw0], [u1, v_tw1], [1.0, 0.0]),  // East
            Wall::new([u1, v_tw1], [u0, v_tw1], [0.0, 1.0]),  // South
        ];
        for (fi, w) in t_faces.iter().enumerate() {
            let mid = w.len * 0.5;
            // Subtle directional brick masonry variation across tower faces
            let face_tone = 0.92 + 0.08 * h01(fi as f64, mid, 953);
            // Tall pointed Gothic louvered belfry arch on every face (y = 14.0..19.2 m) w/ stone tracery mullions
            let belfry = Op { s: mid, w: (tw * 0.36).clamp(2.4, 3.2), sill: 14.0, spring: 17.2, arch: ArchStyle::Gothic };
            b.panel(Fin::Brick, w, [0.0, w.len], [13.4, h_cornice], 0.0, &[belfry], face_tone);
            b.opening(
                Fin::Brick,
                w,
                &belfry,
                0.60,
                BackKind::Louver,
                3,
                2,
                Some(Fin::Trim),
                Some((Fin::Trim, 0.30, 0.24)),
            );
            // Recessed Gothic arrow-slit tower loophole w/ limestone sill & hood on lower bell-tower shaft (y = 7.2..10.2 m)
            b.wbox(Fin::Trim, w, [mid - 0.44, mid + 0.44], [7.20, 10.10], [0.0, 0.16], false, true, 0.94);
            b.wbox(Fin::Dark, w, [mid - 0.18, mid + 0.18], [7.42, 9.85], [0.14, 0.19], false, false, 1.0);
            b.wbox(Fin::Trim, w, [mid - 0.56, mid + 0.56], [7.04, 7.24], [0.0, 0.24], false, true, 0.96);
            // Mid-height cream limestone belt course, dark brick corbel shadow bands & corbelled cornice
            b.wbox(Fin::Brick, w, [-0.16, w.len + 0.16], [12.56, 12.90], [0.0, 0.16], false, true, 0.58);
            b.wbox(Fin::Trim, w, [-0.24, w.len + 0.24], [12.90, 13.38], [0.0, 0.26], false, true, 0.96);
            b.wbox(Fin::Brick, w, [-0.18, w.len + 0.18], [h_cornice - 0.82, h_cornice - 0.55], [0.0, 0.20], false, true, 0.56);
            b.wbox(Fin::Brick, w, [-0.26, w.len + 0.26], [h_cornice - 0.55, h_cornice], [0.0, 0.32], false, true, 0.84);
            b.wbox(Fin::Trim, w, [-0.32, w.len + 0.32], [h_cornice, h_cornice + 0.28], [0.0, 0.38], false, true, 0.96);

            // Bold stepped Gothic corner brick buttresses rising to corner crenellated turrets (darker weathered base)
            for &bs in &[0.55, w.len - 0.55] {
                b.wbox(Fin::Brick, w, [bs - 0.65, bs + 0.65], [foot, 13.0], [0.0, 0.65], false, false, 0.82);
                b.wbox(Fin::Trim, w, [bs - 0.72, bs + 0.72], [13.0, 13.32], [0.0, 0.72], false, true, 0.96);
                b.wbox(Fin::Brick, w, [bs - 0.55, bs + 0.55], [13.32, h_parapet + 0.75], [0.0, 0.45], true, false, 0.90);
                // Corner turret limestone cap
                b.wbox(Fin::Trim, w, [bs - 0.62, bs + 0.62], [h_parapet + 0.75, h_parapet + 1.02], [-0.45, 0.52], true, true, 0.96);
            }

            // Signature Crenellated Castle Battlements along each tower wall (crop_02_east_church.png!)
            b.wbox(Fin::Brick, w, [0.0, w.len], [h_cornice + 0.25, h_cornice + 0.95], [-0.45, 0.08], true, false, 0.86);
            // 3 central castle merlons with pale limestone caps between the taller corner turrets
            let n_merl = 3usize;
            for k in 0..n_merl {
                let mx = 1.6 + (w.len - 3.2) * (k as f64 + 0.5) / n_merl as f64;
                b.wbox(Fin::Brick, w, [mx - 0.58, mx + 0.58], [h_cornice + 0.95, h_parapet], [-0.45, 0.10], true, false, 0.90);
                b.wbox(Fin::Trim, w, [mx - 0.64, mx + 0.64], [h_parapet, h_parapet + 0.24], [-0.50, 0.16], true, true, 0.96);
            }
        }
    }

    // =========================================================================
    // 3. SOUTH GABLED ENTRANCE CHAPEL + REAR PARISH TRANSEPT (v = 0.68..1.0*span)
    // =========================================================================
    {
        let h_eave = 7.4;
        let h_ridge = 13.2;
        b.uvbox(Fin::Brick, [0.72, depth], [v_chap0, v_chap1], [foot, h_eave], b.pal.brick);
        b.uvbox(Fin::Brick, [0.0, 0.72], [v_chap1 - 0.6, v_chap1], [foot, h_eave], b.pal.brick);

        // West gabled chapel front facing Dolores St: pointed Gothic entry portal + gable lancets (crop_02_east_church.png!)
        let w_c = Wall::new([0.0, v_chap1], [0.0, v_chap0], [-1.0, 0.0]);
        let mid = w_c.len * 0.5;
        let portal = Op { s: mid, w: 3.4, sill: 0.4, spring: 3.4, arch: ArchStyle::Gothic };
        b.panel(Fin::Brick, &w_c, [0.0, w_c.len], [foot, h_eave], 0.0, &[portal], 1.0);
        b.opening(Fin::Brick, &w_c, &portal, 0.52, BackKind::Door, 2, 1, None, Some((Fin::Trim, 0.30, 0.22)));
        // Authentic triplet of slender Gothic lancet openings in south chapel gable above portal (crop_02_east_church.png!)
        for &(off, top_y) in &[(-1.05, 9.65), (0.0, 10.45), (1.05, 9.65)] {
            b.wbox(Fin::Trim, &w_c, [mid + off - 0.34, mid + off + 0.34], [7.75, top_y], [0.0, 0.18], false, true, 0.95);
            b.wbox(Fin::Dark, &w_c, [mid + off - 0.18, mid + off + 0.18], [7.95, top_y - 0.24], [0.16, 0.21], false, false, 1.0);
            b.wbox(Fin::Trim, &w_c, [mid + off - 0.42, mid + off + 0.42], [7.62, 7.78], [0.0, 0.24], false, true, 0.96);
        }
        // Entry stone stairs to Dolores St sidewalk + grounded dark-stone churchyard retaining wall & iron fence
        for st in 0..4 {
            let sy = 0.12 * (st + 1) as f64;
            let sx = -1.2 + 0.3 * st as f64;
            b.uvbox(Fin::Trim, [sx, 0.1], [v_chap0 + mid - 2.2, v_chap0 + mid + 2.2], [foot, sy], mul(b.pal.trim, 0.90));
        }
        // Grounded dark-stone churchyard wall along Dolores St frontage (north of chapel entrance & along 19th St)
        let wall_stone = srgb_hex(0x4c4842);
        let wall_cap = srgb_hex(0x8c8476);
        b.uvbox(Fin::CastStone, [-1.55, -1.10], [v_nave0 - 0.8, v_chap0 + mid - 2.5], [foot, 0.78], wall_stone);
        b.uvbox(Fin::Trim, [-1.62, -1.03], [v_nave0 - 0.85, v_chap0 + mid - 2.45], [0.78, 0.94], wall_cap);
        b.uvbox(Fin::Frame, [-1.36, -1.28], [v_nave0 - 0.8, v_chap0 + mid - 2.5], [1.62, 1.70], b.pal.frame);
        let cw_posts = 9usize;
        for pi in 0..=cw_posts {
            let pv = (v_nave0 - 0.7) + ((v_chap0 + mid - 2.6) - (v_nave0 - 0.7)) * pi as f64 / cw_posts as f64;
            b.uvbox(Fin::Frame, [-1.38, -1.26], [pv - 0.04, pv + 0.04], [0.94, 1.74], b.pal.frame);
        }
        b.uvbox(Fin::CastStone, [-1.55, depth * 0.75], [v_nave0 - 1.35, v_nave0 - 0.90], [foot, 0.78], wall_stone);
        b.uvbox(Fin::Trim, [-1.62, depth * 0.75 + 0.05], [v_nave0 - 1.42, v_nave0 - 0.83], [0.78, 0.94], wall_cap);
        // Steep slate gable roof over south chapel
        b.gable_roof(
            Fin::Slate,
            Some(Fin::Brick),
            Some(Fin::Trim),
            [0.0, depth],
            [v_chap0, v_chap1],
            h_eave - 0.15,
            h_ridge,
            0.35,
            true,
        );

        // Rear connecting brick transept behind the bell tower (u = 8.4..depth, v = v_nave1..v_chap0)
        let u_tr0 = (0.6 + (v_tw1 - v_tw0)).min(depth * 0.55);
        b.uvbox(Fin::Brick, [u_tr0, depth], [v_nave1 - 0.4, v_chap0 + 0.4], [foot, 9.0], b.pal.brick);
        b.gable_roof(Fin::Slate, Some(Fin::Brick), None, [u_tr0, depth], [v_nave1 - 0.4, v_chap0 + 0.4], 8.85, 14.4, 0.3, false);
    }
}

// ---------------------------------------------------------------------------
// Hero Landmark #3: 651-655 Dolores Street (260108214)
// Second Church of Christ, Scientist ("The Light House", 1916 — Beaux-Arts Dome)
// ---------------------------------------------------------------------------

fn build_second_church_domed(pool: &mut MeshPool, level_at: &dyn Fn(f64, f64) -> f64) {
    let s = eo_data::groundscale::scale();
    let sc = |p: [f64; 2]| [p[0] * s, p[1] * s];

    // Surveyed centroid (-529.14, 2116.42); aligned with SF street grid (~ -4.33 deg)
    let ctr = sc([-529.14, 2116.42]);
    let u = [0.99714, -0.07558]; // +u = East
    let n = [0.07558, 0.99714];  // +v = South

    let hu = 19.0 * s; // half-extent E-W (~38 m surveyed)
    let hv = 12.6 * s; // half-extent N-S (~25.2 m surveyed)

    let mut f = Frame { o: ctr, u, n, base: 0.0 };
    // Anchor base to West Dolores St portico entrance datum
    let mut front_ys: Vec<f64> = (0..=6)
        .map(|i| {
            let vv = -hv * 0.7 + 1.4 * hv * i as f64 / 6.0;
            let p = f.at(-hu - 1.5, vv, 0.0);
            level_at(p[0], p[2])
        })
        .collect();
    front_ys.sort_by(|a, b| a.total_cmp(b));
    f.base = front_ys[front_ys.len() / 2];

    let mut min_y = f.base;
    for su_s in [-1.0, 1.0] {
        for sv_s in [-1.0, 1.0] {
            let p = f.at(su_s * hu, sv_s * hv, 0.0);
            min_y = min_y.min(level_at(p[0], p[2]));
        }
    }
    let foot = (min_y - f.base).min(0.0) - 3.0;

    let pal = Palette {
        // Warm weathered cream Beaux-Arts stucco & dressed limestone (12b-dolores-651-color.jpg!)
        stucco: [0.93, 0.90, 0.80],
        cast_stone: [0.89, 0.85, 0.75],
        trim: [0.94, 0.91, 0.82],
        terracotta: [0.62, 0.42, 0.32],
        brick: [0.80, 0.58, 0.50],
        slate: [0.52, 0.54, 0.58],
        roof: [0.74, 0.72, 0.68],
        frame: [0.40, 0.38, 0.36],
        // Crisp bright cream Palladian fanlight & sanctuary window muntins so they read sharply against recessed glass
        sash: [0.96, 0.94, 0.88],
        mullion_fin: Fin::Sash,
        white_metal: [0.94, 0.93, 0.90],
        glass: [0.022, 0.028, 0.036],
        blind: [0.18, 0.17, 0.15],
        dark: [0.014, 0.013, 0.013],
    };

    let mut b = B { f, pool, pal };

    let h_cornice = 11.4;
    let h_parapet = 13.4;

    // 1. Main Beaux-Arts Cubic Sanctuary Pavilion (warm weathered stucco walls + limestone trim)
    let u_body0 = -hu + 4.4;
    let u_body1 = hu;
    // Inset core behind all 4 windowed/doored walls (reveal 0.45 m < 0.68 m)
    b.uvbox(Fin::Stucco, [u_body0 + 0.68, u_body1 - 0.68], [-hv + 0.68, hv - 0.68], [foot, h_parapet], b.pal.stucco);
    // Close west flanking piers of sanctuary outside the portico width
    let p_hv_outer = (hv * 0.72).clamp(8.5, 11.5);
    b.uvbox(Fin::Stucco, [u_body0, u_body0 + 0.70], [-hv, -p_hv_outer], [foot, h_parapet], b.pal.stucco);
    b.uvbox(Fin::Stucco, [u_body0, u_body0 + 0.70], [p_hv_outer, hv], [foot, h_parapet], b.pal.stucco);
    b.uvbox(Fin::Roof, [u_body0 + 0.7, u_body1 - 0.7], [-hv + 0.7, hv - 0.7], [h_parapet - 0.6, h_parapet - 0.15], b.pal.roof);

    // Side & rear neoclassical stucco facades + engaged pilasters + rain-wash weathering + arched sanctuary windows
    let side_walls = [
        Wall::new([u_body0, -hv], [u_body1, -hv], [0.0, -1.0]), // North
        Wall::new([u_body1, hv], [u_body0, hv], [0.0, 1.0]),    // South
        Wall::new([u_body1, -hv], [u_body1, hv], [1.0, 0.0]),   // East
    ];
    for w in &side_walls {
        let cs = evenly_spaced(0.0, w.len, 3.2, 6.8);
        let ops: Vec<Op> = cs
            .iter()
            .map(|&c| Op { s: c, w: 3.0, sill: 3.4, spring: 7.4, arch: ArchStyle::Round })
            .collect();
        b.panel(Fin::Stucco, w, [0.0, w.len], [foot, h_parapet], 0.0, &ops, 1.0);
        for o in &ops {
            b.opening(Fin::Stucco, w, o, 0.45, BackKind::Glass, 3, 3, Some(Fin::CastStone), Some((Fin::CastStone, 0.30, 0.20)));
            // Subtle rain-wash weathering apron beneath each arched sanctuary window sill
            b.wbox(Fin::Stucco, w, [o.l() - 0.08, o.rt() + 0.08], [o.sill - 0.45, o.sill - 0.16], [0.0, 0.04], false, false, 0.84);
        }
        // Engaged neoclassical wall pilasters framing the sanctuary window bays + corners
        let mut p_xs = vec![0.48, w.len - 0.48];
        for pair in cs.windows(2) {
            p_xs.push((pair[0] + pair[1]) * 0.5);
        }
        for px in p_xs {
            b.wbox(Fin::Trim, w, [px - 0.46, px + 0.46], [2.2, h_cornice - 0.78], [0.0, 0.22], false, false, 0.96);
            b.wbox(Fin::CastStone, w, [px - 0.56, px + 0.56], [h_cornice - 1.25, h_cornice - 0.78], [0.0, 0.32], false, true, 0.94);
        }
        b.wbox(Fin::CastStone, w, [-0.25, w.len + 0.25], [foot, 2.2], [0.0, 0.22], false, false, 0.84);
        // Subtle cornice rain-wash band + continuous classical dentil cornice blocks on side & rear elevations
        b.wbox(Fin::Stucco, w, [0.0, w.len], [h_cornice - 1.12, h_cornice - 0.78], [0.0, 0.05], false, false, 0.82);
        b.wbox(Fin::CastStone, w, [-0.28, w.len + 0.28], [h_cornice - 0.78, h_cornice - 0.50], [0.0, 0.34], false, true, 0.64);
        let n_dent = ((w.len / 0.62).round() as usize).max(10);
        for di in 0..n_dent {
            let dx = 0.3 + (w.len - 0.6) * di as f64 / n_dent as f64;
            b.wbox(Fin::CastStone, w, [dx - 0.12, dx + 0.12], [h_cornice - 0.76, h_cornice - 0.50], [0.34, 0.50], false, true, 0.96);
        }
        b.wbox(Fin::CastStone, w, [-0.35, w.len + 0.35], [h_cornice - 0.5, h_cornice + 0.2], [0.0, 0.58], false, true, 0.95);
        b.wbox(Fin::Stucco, w, [0.0, w.len], [h_parapet - 0.65, h_parapet - 0.30], [0.0, 0.05], false, false, 0.84);
        b.wbox(Fin::CastStone, w, [-0.30, w.len + 0.30], [h_parapet - 0.3, h_parapet + 0.15], [0.0, 0.35], false, true, 0.98);
    }

    // 2. Grand West Portico facing Dolores Park (4 fluted Ionic columns, 3 arches w/ hanging lanterns, dentil cornice & rain-streaked frieze — 12b-dolores-651-color.jpg!)
    {
        let p_hv = (hv * 0.72).clamp(8.5, 11.5);
        let u_p0 = -hu;
        let u_p1 = u_body0;
        // Raised portico deck & wide limestone entry steps descending to Dolores St
        b.uvbox(Fin::CastStone, [u_p0, u_p1 + 0.4], [-p_hv, p_hv], [foot, 1.8], mul(b.pal.cast_stone, 0.90));
        for st in 0..7 {
            let sy = 1.8 * (st + 1) as f64 / 7.0;
            let sx = u_p0 - 2.6 * (1.0 - st as f64 / 7.0);
            b.uvbox(Fin::CastStone, [sx, u_p0 + 0.2], [-p_hv * 0.85, p_hv * 0.85], [foot, sy], mul(b.pal.cast_stone, 0.92));
        }
        // Shadowed recessed portico loggia back wall with 3 arched doors
        let w_back = Wall::new([u_p1, p_hv], [u_p1, -p_hv], [-1.0, 0.0]);
        let arch_cs = [w_back.len * 0.21, w_back.len * 0.50, w_back.len * 0.79];
        let doors: Vec<Op> = arch_cs
            .iter()
            .map(|&c| Op { s: c, w: 3.4, sill: 1.8, spring: 6.4, arch: ArchStyle::Round })
            .collect();
        b.panel(Fin::Trim, &w_back, [0.0, w_back.len], [1.8, h_cornice], 0.0, &doors, 0.76);
        for d in &doors {
            b.opening(Fin::Trim, &w_back, d, 0.48, BackKind::Door, 2, 1, None, Some((Fin::CastStone, 0.30, 0.20)));
        }

        // Front portico: 4 fluted classical Ionic/Corinthian columns supporting 3 grand semicircular arches + dentil entablature (12b-dolores-651-color.jpg!)
        let w_front = Wall::new([u_p0, p_hv], [u_p0, -p_hv], [-1.0, 0.0]);
        let col_ys = [0.65, w_front.len * 0.355, w_front.len * 0.645, w_front.len - 0.65];
        for &cs in &col_ys {
            let cv = p_hv - cs;
            // Molded Attic pedestal + fluted classical shaft + Ionic scroll capital & abacus
            b.uvbox(Fin::CastStone, [u_p0 - 0.12, u_p0 + 1.22], [cv - 0.70, cv + 0.70], [1.8, 2.7], mul(b.pal.cast_stone, 0.94));
            let col_prof = [
                [0.56, 2.70],
                [0.48, 2.98],
                [0.45, 5.40],
                [0.40, 7.12],
                [0.46, 7.28],
                [0.58, 7.58],
                [0.66, 7.85],
            ];
            b.lathe_local(Fin::Trim, u_p0 + 0.55, cv, &col_prof, 16, b.pal.trim);
            // 12 crisp classical column flute shadow ribs around each shaft
            let f_col = b.f;
            let fl_col = mul(b.pal.cast_stone, 0.72);
            for fl in 0..12 {
                let ang = 2.0 * PI * fl as f64 / 12.0;
                let p0 = f_col.at(u_p0 + 0.55 + 0.455 * ang.cos(), cv + 0.455 * ang.sin(), 3.05);
                let p1 = f_col.at(u_p0 + 0.55 + 0.405 * ang.cos(), cv + 0.405 * ang.sin(), 7.05);
                b.mesh(Fin::CastStone).beam_up(p0, p1, 0.045, 0.035, fl_col, None);
            }
            // Ionic capital volute scroll pads & square abacus slab
            b.uvbox(Fin::CastStone, [u_p0 - 0.08, u_p0 + 1.18], [cv - 0.68, cv + 0.68], [7.54, 7.86], mul(b.pal.cast_stone, 0.96));
        }
        // 3 open semicircular portico arches spanning between the 4 columns + hanging bronze pendant lanterns (12b-dolores-651-color.jpg!)
        let portico_arches: Vec<Op> = col_ys
            .windows(2)
            .map(|pair| {
                let mid = (pair[0] + pair[1]) * 0.5;
                let w_a = (pair[1] - pair[0] - 1.05).max(2.0);
                Op { s: mid, w: w_a, sill: 1.8, spring: 7.45, arch: ArchStyle::Round }
            })
            .collect();
        b.panel(Fin::Trim, &w_front, [0.0, w_front.len], [7.45, 9.6], 0.0, &portico_arches, 1.0);
        for a in &portico_arches {
            b.archivolt(Fin::CastStone, &w_front, a, 0.28, 0.20, 0.0);
            // Suspended bronze pendant lantern centered inside each portico arch
            b.wbox(Fin::Frame, &w_front, [a.s - 0.03, a.s + 0.03], [6.45, a.top() - 0.1], [-0.95, -0.89], false, false, 0.70);
            b.wbox(Fin::Frame, &w_front, [a.s - 0.20, a.s + 0.20], [5.95, 6.45], [-1.08, -0.76], true, true, 0.85);
        }
        // Entablature architrave, classical dentil frieze, incised weathered inscription & attic parapet (12b-dolores-651-color.jpg!)
        b.uvbox(Fin::Trim, [u_p0 - 0.15, u_p1 + 0.3], [-p_hv - 0.15, p_hv + 0.15], [9.5, 13.0], b.pal.trim);
        b.wbox(Fin::CastStone, &w_front, [-0.35, w_front.len + 0.35], [9.4, 9.85], [0.0, 0.45], false, true, 0.94);
        // Dark shadow soffit + rhythmic classical dentil tooth row directly under portico cornice
        b.wbox(Fin::CastStone, &w_front, [-0.36, w_front.len + 0.36], [10.46, 10.80], [0.0, 0.44], false, true, 0.62);
        let n_p_dent = ((w_front.len / 0.56).round() as usize).max(16);
        for di in 0..n_p_dent {
            let dx = 0.25 + (w_front.len - 0.50) * di as f64 / n_p_dent as f64;
            b.wbox(Fin::CastStone, &w_front, [dx - 0.11, dx + 0.11], [10.48, 10.80], [0.44, 0.64], false, true, 0.98);
        }
        b.wbox(Fin::CastStone, &w_front, [-0.52, w_front.len + 0.52], [10.80, 11.42], [0.0, 0.78], false, true, 0.94);
        // Subtle rain-streaked frieze inscription ("SECOND CHURCH OF CHRIST, SCIENTIST") on the attic face
        let f_l = w_front.len * 0.14;
        let f_r = w_front.len * 0.86;
        let n_let = 26usize;
        let lp = (f_r - f_l) / n_let as f64;
        for li in 0..n_let {
            if li == 6 || li == 13 || li == 16 || li == 22 {
                continue;
            }
            let lx = f_l + (li as f64 + 0.5) * lp;
            b.wbox(Fin::CastStone, &w_front, [lx - lp * 0.26, lx + lp * 0.26], [11.98, 12.28], [0.0, 0.06], false, false, 0.62);
            // Faint weathered vertical rain-wash streak directly below cast-metal frieze lettering (12b-dolores-651-color.jpg!)
            let streak_h = 0.28 + 0.26 * h01(lx, li as f64, 677);
            b.wbox(Fin::Trim, &w_front, [lx - lp * 0.22, lx + lp * 0.22], [11.98 - streak_h, 11.98], [0.0, 0.03], false, false, 0.84);
        }
        b.wbox(Fin::CastStone, &w_front, [-0.35, w_front.len + 0.35], [12.7, 13.2], [0.0, 0.48], false, true, 0.98);
    }

    // 3. Octagonal Clerestory Drum with Corner Pilasters & Semicircular Palladian Lunette Windows (domed_church.jpg!)
    let dome_u = 1.5; // centered over sanctuary
    let dome_v = 0.0;
    let drum_r = (hv * 0.86).clamp(9.6, 11.6);
    let y_drum0 = h_parapet - 0.2;
    let y_drum1 = y_drum0 + 4.4;
    {
        // Octagonal drum wall faces
        let segs = 8usize;
        let pts: Vec<[f64; 2]> = (0..segs)
            .map(|i| {
                let a = 2.0 * PI * i as f64 / segs as f64 + PI / 8.0;
                [dome_u + drum_r * a.cos(), dome_v + drum_r * a.sin()]
            })
            .collect();
        // Inner dark core behind lunette windows
        b.lathe_local(Fin::Dark, dome_u, dome_v, &[[drum_r - 0.7, y_drum0], [drum_r - 0.7, y_drum1]], 8, b.pal.dark);
        for i in 0..segs {
            let p0 = pts[i];
            let p1 = pts[(i + 1) % segs];
            let mid_ang = 2.0 * PI * (i as f64 + 0.5) / segs as f64 + PI / 8.0;
            let w = Wall::new(p0, p1, [mid_ang.cos(), mid_ang.sin()]);
            let lunette = Op {
                s: w.len * 0.5,
                w: (w.len * 0.52).clamp(3.2, 4.6),
                sill: y_drum0 + 0.85,
                spring: y_drum0 + 0.95,
                arch: ArchStyle::Round,
            };
            b.panel(Fin::Stucco, &w, [0.0, w.len], [y_drum0, y_drum1], 0.0, &[lunette], 1.0);
            b.opening(Fin::Stucco, &w, &lunette, 0.42, BackKind::Glass, 3, 1, Some(Fin::CastStone), Some((Fin::CastStone, 0.26, 0.18)));
            // Classical corner pilasters framing every octagonal drum edge
            b.wbox(Fin::CastStone, &w, [-0.12, 0.62], [y_drum0, y_drum1 - 0.45], [0.0, 0.24], false, false, 0.92);
            b.wbox(Fin::CastStone, &w, [w.len - 0.62, w.len + 0.12], [y_drum0, y_drum1 - 0.45], [0.0, 0.24], false, false, 0.92);
            // Drum cornice shadow undercut & projecting cap ring
            b.wbox(Fin::CastStone, &w, [-0.20, w.len + 0.20], [y_drum1 - 0.64, y_drum1 - 0.45], [0.0, 0.28], false, true, 0.64);
            b.wbox(Fin::CastStone, &w, [-0.28, w.len + 0.28], [y_drum1 - 0.45, y_drum1 + 0.16], [0.0, 0.48], false, true, 0.95);
        }
    }

    // 4. Massive Smooth Hemispherical Weathered Bronze-Terracotta Shingled Dome (48x24 smooth vertex-blended, 12b-dolores-651-color.jpg!)
    {
        let dome_r = drum_r * 0.94;
        let y_base = y_drum1 + 0.05;
        let dome_h = dome_r * 0.84; // classical hemisphere (~8.5-9.5 m tall -> apex ~26.8 m!)
        let d_segs = 48usize;
        let d_rings = 24usize;
        // Molded warm stone dome skirt collar ring (visible cleanly in 12b-dolores-651-color.jpg)
        b.lathe_local(
            Fin::CastStone,
            dome_u,
            dome_v,
            &[[dome_r + 0.35, y_base - 0.2], [dome_r + 0.25, y_base + 0.85], [dome_r - 0.05, y_base + 1.05]],
            48,
            mul(b.pal.cast_stone, 0.86),
        );
        // Seamless smoothly blended weathered warm bronze-terracotta patina (ZERO blocky patchwork squares, ZERO dark cage bars!)
        let base_copper = srgb_hex(0x6e4f3b);
        let warm_bronze = srgb_hex(0x7c5941);
        let patina_shade = srgb_hex(0x5b4636);
        let ring_ry = |r: usize| -> (f64, f64) {
            let phi = (r as f64 / d_rings as f64) * (PI * 0.488);
            (dome_r * phi.cos(), y_base + 0.80 + dome_h * phi.sin())
        };
        let f_d = b.f;
        let m = b.mesh(Fin::CopperDome);
        // Build smooth vertex grid so both normals & subtle horizontal shingle patina blend seamlessly across the hemisphere
        let mut grid: Vec<Vec<u32>> = Vec::with_capacity(d_rings + 1);
        for r in 0..=d_rings {
            let (rad, yy) = ring_ry(r);
            let t = r as f64 / d_rings as f64;
            let phi = t * (PI * 0.488);
            // Subtle horizontal shingle-course weathering wave + gentle radial rain-patina modulation (+/- 6%)
            let course_wave = 0.965 + 0.035 * ((r as f64) * 2.15).sin();
            let elev_lift = 0.84 + 0.18 * t;
            let mut row = Vec::with_capacity(d_segs + 1);
            for si in 0..=d_segs {
                let ang = 2.0 * PI * (si % d_segs) as f64 / d_segs as f64;
                let pos = f_d.at(dome_u + rad * ang.cos(), dome_v + rad * ang.sin(), yy);
                // Smooth analytic hemispherical outward normal
                let nr = phi.cos();
                let ny = phi.sin() * (dome_r / dome_h);
                let nl = nr.hypot(ny).max(1e-6);
                let nrm = f_d.dir((nr / nl) * ang.cos(), (nr / nl) * ang.sin(), ny / nl);
                // Continuous organic bronze-to-patina variation (zero hard per-quad borders!)
                let m1 = 0.5 + 0.5 * (ang * 3.0 + t * 5.2).sin() * (ang * 5.0 - t * 3.8).cos();
                let m2 = 0.5 + 0.5 * (ang * 7.0 + t * 9.4).cos();
                let w_mix = (0.35 + 0.45 * m1 + 0.20 * m2).clamp(0.0, 1.0);
                let base_c = [
                    patina_shade[0] * (1.0 - w_mix) + warm_bronze[0] * w_mix,
                    patina_shade[1] * (1.0 - w_mix) + warm_bronze[1] * w_mix,
                    patina_shade[2] * (1.0 - w_mix) + warm_bronze[2] * w_mix,
                ];
                let col = mul(
                    [
                        0.45 * base_copper[0] + 0.55 * base_c[0],
                        0.45 * base_copper[1] + 0.55 * base_c[1],
                        0.45 * base_copper[2] + 0.55 * base_c[2],
                    ],
                    elev_lift * course_wave,
                );
                row.push(m.vertex(pos, nrm, col));
            }
            grid.push(row);
        }
        for r in 0..d_rings {
            for si in 0..d_segs {
                let a = grid[r][si];
                let b_v = grid[r][si + 1];
                let c = grid[r + 1][si + 1];
                let e = grid[r + 1][si];
                // Right-handed outward winding: (+Y) x (+d_ang in XZ) points radially outward (+X at ang=0)
                m.tri_idx(a, c, b_v);
                m.tri_idx(a, e, c);
            }
        }
        // Subtle weathered-bronze crown cap & low finial ring at dome apex (12b-dolores-651-color.jpg!)
        let (rc, yc) = ring_ry(d_rings);
        b.lathe_local(
            Fin::CopperDome,
            dome_u,
            dome_v,
            &[
                [rc + 0.36, yc - 0.14],
                [rc + 0.26, yc + 0.16],
                [rc * 0.55, yc + 0.34],
                [0.24, yc + 0.46],
                [0.10, yc + 0.72],
                [0.02, yc + 0.85],
            ],
            24,
            srgb_hex(0x594232),
        );
    }
}

// ---------------------------------------------------------------------------
// Public entry point
// ---------------------------------------------------------------------------

/// Build all Dolores Park surrounding hero landmark buildings as `Structure`
/// draw batches (merged by finish), returning `(structures, report)`.
/// Returns empty when `--no-dolores-landmarks` disables the feature.
pub fn build_structures(level_at: &dyn Fn(f64, f64) -> f64) -> (Vec<Structure>, Report) {
    if !enabled() {
        return (
            Vec::new(),
            Report {
                buildings: 0,
                structures: 0,
                triangles: 0,
                ms: 0.0,
            },
        );
    }
    let t0 = Instant::now();
    let mut pool = MeshPool::new();
    build_mission_high(&mut pool, level_at);
    build_dolores_brick_church(&mut pool, level_at);
    build_second_church_domed(&mut pool, level_at);
    let (structures, triangles) = pool.into_structures();
    let report = Report {
        buildings: 3,
        structures: structures.len(),
        triangles,
        ms: t0.elapsed().as_secs_f64() * 1e3,
    };
    (structures, report)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Mutex;

    static TEST_LOCK: Mutex<()> = Mutex::new(());

    #[test]
    fn kill_switch_controls_claims_and_output() {
        let _g = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let args = |v: &[&str]| v.iter().map(|s| s.to_string()).collect::<Vec<_>>();
        assert!(enabled_in_args(&args(&["eo-app"])));
        assert!(!enabled_in_args(&args(&["eo-app", "--no-dolores-landmarks"])));

        set_enabled(false);
        assert!(claims().is_empty());
        let (s_off, r_off) = build_structures(&|_, _| 20.0);
        assert!(s_off.is_empty());
        assert_eq!(r_off.triangles, 0);

        set_enabled(true);
        assert_eq!(claims().len(), 3);
        assert!(claims().contains(&MISSION_HIGH_RECORD));
        assert!(claims().contains(&DOLORES_BRICK_CHURCH_RECORD));
        assert!(claims().contains(&SECOND_CHURCH_RECORD));
    }

    #[test]
    fn builds_valid_non_empty_landmark_geometry_with_expected_heights() {
        let _g = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        set_enabled(true);
        let base_y = 20.0;
        let (structs, rep) = build_structures(&|_, _| base_y);
        assert_eq!(rep.buildings, 3);
        assert!(rep.structures >= 8, "expected distinct PBR finish structures, got {}", rep.structures);
        assert!(rep.triangles > 2_000 && rep.triangles < 85_000, "unexpected triangle budget: {}", rep.triangles);

        let mut max_y = f64::NEG_INFINITY;
        let mut min_y = f64::INFINITY;
        for st in &structs {
            assert!(!st.mesh.is_empty());
            assert!(st.mesh.positions.iter().all(|v| v.is_finite()));
            assert!(st.mesh.normals.iter().all(|v| v.is_finite()));
            assert!(st.mesh.colors.iter().all(|v| v.is_finite() && *v >= 0.0 && *v <= 1.0));
            max_y = max_y.max(st.mesh.max_y);
            min_y = min_y.min(st.mesh.min_y);
        }
        // Mission High flagpole spire reaches base_y + 52.2 m; foundations extend below base_y
        assert!(max_y > base_y + 48.0 && max_y < base_y + 56.0, "max_y {max_y} out of Mission High spire range");
        assert!(min_y < base_y - 1.5, "foundations should skirt below datum (min_y={min_y})");
    }
}
