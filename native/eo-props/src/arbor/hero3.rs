//! (`--arbor3`, stage 3: the hero level's data) What the renderer draws of a pollarded plane
//! within the hero range: its old wood welded (`weld3`, simplified to `HERO_WOOD_TRIS`), this
//! year's shoots as thin tubes from inside their knuckles, and its leaves as instances (one per
//! bud: the stalk's foot on the shoot's bark, the stalk's and the blade's directions, the blade's
//! face, width, leaf map, fold, curl, twist and colour jitter), for every pool variant the plane's
//! plan pollards. Built once on worker threads and cached as one file:
//!
//!   `<cache_dir>/props/arbor3-<key>.bin`
//!
//! `key` = SHA-256 over a format version and every source the build reads, first 16 bytes in hex.
//! File: `EOARBOR3` (8 bytes), SHA-256 of the payload (32), payload (little endian): u32 form
//! count, then per form: u32 variant, f64 height, the wood and the shoots (each: u32 vertex
//! count, u32 index count, positions and normals (f32 x 3), indices (u32)), u32 leaf count and
//! each leaf (`LeafInstance`, 19 f32 and a u32). Written via a temporary file and a rename.

use super::grow2::{Regime, plan};
use super::grow3::{Hero, PlaneLook, Season, grow_pollard_with};
use super::skeleton::{V3, add, cross, dot, len, mul, norm, perpendicular, sub};
use super::weld3::{CELL_M, Field, WoodMesh, simplify, weld};
use super::{Taxon, VARIANTS};
use anyhow::{Result, anyhow, bail};
use sha2::{Digest, Sha256};
use std::path::Path;
use std::sync::Arc;

const FORMAT: &str = "eo-props arbor3 hero v1";
const MAGIC: &[u8; 8] = b"EOARBOR3";
/// (`--plane-look`) a cook of the look's trees: the same layout.
const MAGIC_LOOK: &[u8; 8] = b"EOARBORL";
const SOURCES: &[&[u8]] = &[include_bytes!("hero3.rs"), include_bytes!("grow3.rs"), include_bytes!("weld3.rs"), include_bytes!("grow2.rs"), include_bytes!("skeleton.rs")];

/// The hero level's old wood (triangles).
pub const HERO_WOOD_TRIS: usize = 30_000;
/// A shoot tube's sides.
pub const SHOOT_SIDES: usize = 4;
/// How far a shoot tube's axis may run off the shoot's grown path (m).
const SHOOT_TOL_M: f64 = 0.004;

/// One leaf, as the renderer instances it (tree-local, y up, m).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LeafInstance {
    /// Its stalk's foot on its shoot's bark.
    pub foot: [f32; 3],
    /// Its blade's width.
    pub width: f32,
    /// Its blade's axis, stalk to tip.
    pub axis: [f32; 3],
    /// Its fold along the midrib (a share of its size).
    pub fold: f32,
    /// Its blade's face (the upper side).
    pub face: [f32; 3],
    /// Its curl toward the tip (a share of its size).
    pub curl: f32,
    /// Its stalk's direction from the bud.
    pub stalk: [f32; 3],
    /// Its twist along the blade (radians, at the tip).
    pub twist: f32,
    /// Its colour jitter: hue, saturation, value.
    pub tint: [f32; 3],
    /// Its leaf map (the atlas tile).
    pub map: u32,
}

/// A pollarded plane's hero level.
#[derive(Clone, Debug)]
pub struct HeroForm {
    pub variant: usize,
    pub height: f64,
    pub wood: WoodMesh,
    pub shoots: WoodMesh,
    pub leaves: Vec<LeafInstance>,
    /// Grown with `PlaneLook` on: a leaf's `tint[0]` is its hue turn, and the renderer draws the
    /// plane's plated bark.
    pub look: bool,
}

/// The pool variants the plane's plan pollards (the ones grown to the leaf).
pub fn hero_variants() -> Vec<usize> {
    (0..VARIANTS).filter(|&v| plan(Taxon::LondonPlane, v).regime == Regime::Pollard).collect()
}

fn f3(v: V3) -> [f32; 3] {
    [v[0] as f32, v[1] as f32, v[2] as f32]
}

/// The points a shoot's tube keeps: its ends and the fewest between that hold its axis within
/// `SHOOT_TOL_M` of the grown path (Douglas-Peucker).
fn keep(pts: &[V3], tol: f64) -> Vec<usize> {
    let n = pts.len();
    let mut mark = vec![false; n];
    (mark[0], mark[n - 1]) = (true, true);
    let mut stack = vec![(0usize, n - 1)];
    while let Some((i, j)) = stack.pop() {
        if j <= i + 1 {
            continue;
        }
        let (a, c) = (pts[i], sub(pts[j], pts[i]));
        let cl = dot(c, c).max(1e-12);
        let (far, d) = (i + 1..j)
            .map(|k| {
                let w = sub(pts[k], a);
                (k, len(sub(w, mul(c, (dot(w, c) / cl).clamp(0.0, 1.0)))))
            })
            .fold((i, 0.0), |m, x| if x.1 > m.1 { x } else { m });
        if d > tol {
            mark[far] = true;
            stack.push((i, far));
            stack.push((far, j));
        }
    }
    (0..n).filter(|&k| mark[k]).collect()
}

/// This year's shoots as tubes of `SHOOT_SIDES` sides round their kept points, each closed on a
/// point at its tip (its foot is inside its knuckle or its wand).
fn shoot_tubes(h: &Hero) -> WoodMesh {
    let mut m = WoodMesh::default();
    let s = SHOOT_SIDES;
    for sh in &h.shoots {
        // (`--plane-look`: a millimetre closer, the more curved shoots' stalks kept on their wood)
        let k = keep(&sh.pts, if h.look { SHOOT_TOL_M - 0.001 } else { SHOOT_TOL_M });
        let pts: Vec<V3> = k.iter().map(|&i| sh.pts[i]).collect();
        let radii: Vec<f64> = k.iter().map(|&i| sh.radii[i]).collect();
        let base = m.positions.len() as u32;
        let mut nrm = perpendicular(norm(sub(pts[1], pts[0])));
        for (i, &p) in pts.iter().enumerate() {
            let t = norm(sub(pts[(i + 1).min(pts.len() - 1)], pts[i.saturating_sub(1)]));
            nrm = norm(sub(nrm, mul(t, dot(nrm, t))));
            let bn = cross(t, nrm);
            for j in 0..s {
                let a = std::f64::consts::TAU * j as f64 / s as f64;
                let d = add(mul(nrm, a.cos()), mul(bn, a.sin()));
                m.positions.push(f3(add(p, mul(d, radii[i]))));
                m.normals.push(f3(d));
            }
        }
        for i in 1..pts.len() as u32 {
            for j in 0..s as u32 {
                let (a, b) = (base + (i - 1) * s as u32 + j, base + (i - 1) * s as u32 + (j + 1) % s as u32);
                let (c, d) = (b + s as u32, a + s as u32);
                m.indices.extend_from_slice(&[a, b, c, a, c, d]);
            }
        }
        let last = pts.len() - 1;
        let tip = m.positions.len() as u32;
        let tdir = norm(sub(pts[last], pts[last - 1]));
        m.positions.push(f3(add(pts[last], mul(tdir, radii[last]))));
        m.normals.push(f3(tdir));
        let ring = base + (last * s) as u32;
        for j in 0..s as u32 {
            m.indices.extend_from_slice(&[ring + j, ring + (j + 1) % s as u32, tip]);
        }
    }
    m
}

/// A pool variant's hero level, grown for `season`.
pub fn build(variant: usize, season: Season) -> HeroForm {
    build_with(variant, season, PlaneLook::default())
}

/// `build` with the look options.
pub fn build_with(variant: usize, season: Season, look: PlaneLook) -> HeroForm {
    let h = grow_pollard_with(variant, season, look);
    let field = Field::new(&h);
    let welded = weld(&field, CELL_M);
    let mut error = 0.004;
    let mut wood = simplify(&welded, HERO_WOOD_TRIS, error);
    // (`--plane-look`) the burls can stop the simplifier at its error before the budget
    while look.on && wood.triangles() > HERO_WOOD_TRIS && error < 1.0 {
        error *= 2.0;
        wood = simplify(&welded, HERO_WOOD_TRIS, error);
    }
    let shoots = shoot_tubes(&h);
    let height = h.leaves.iter().map(|l| l.foot[1]).fold(h.fork[1], f64::max);
    let leaves = h
        .leaves
        .iter()
        .map(|l| LeafInstance {
            foot: f3(l.foot),
            width: l.width as f32,
            axis: f3(l.axis),
            fold: l.fold as f32,
            face: f3(l.face),
            curl: l.curl as f32,
            stalk: f3(l.stalk),
            twist: l.twist as f32,
            tint: f3(l.tint),
            map: l.map as u32,
        })
        .collect();
    HeroForm { variant, height, wood, shoots, leaves, look: look.on }
}

pub(super) fn cache_key(season: Season, look: PlaneLook) -> String {
    let mut h = Sha256::new();
    h.update(FORMAT.as_bytes());
    h.update(format!("{season:?}").as_bytes());
    if look.on {
        h.update(b"plane-look");
        h.update(LEAVES_PROVENANCE.as_bytes());
    }
    for s in SOURCES {
        h.update(s);
    }
    h.finalize()[..16].iter().map(|b| format!("{b:02x}")).collect()
}

/// Every hero variant's hero level, built on worker threads (or read from the cache under
/// `cache_dir`).
pub fn cook_heroes(cache_dir: Option<&Path>, season: Season) -> Result<Arc<Vec<HeroForm>>> {
    cook_heroes_with(cache_dir, season, PlaneLook::default())
}

/// `cook_heroes` with the look options (eo-app `--plane-look`).
pub fn cook_heroes_with(cache_dir: Option<&Path>, season: Season, look: PlaneLook) -> Result<Arc<Vec<HeroForm>>> {
    let path = cache_dir.map(|c| c.join("props").join(format!("arbor3-{}.bin", cache_key(season, look))));
    if let Some(p) = &path
        && let Ok(bytes) = std::fs::read(p)
    {
        match decode(&bytes) {
            Ok(forms) => return Ok(Arc::new(forms)),
            Err(e) => eprintln!("arbor3: the cache {} is unreadable ({e}); building again", p.display()),
        }
    }
    let vs = hero_variants();
    let forms: Vec<HeroForm> = std::thread::scope(|s| {
        let handles: Vec<_> = vs.iter().map(|&v| s.spawn(move || build_with(v, season, look))).collect();
        handles.into_iter().map(|h| h.join().expect("arbor3 build")).collect()
    });
    if let Some(p) = &path {
        if let Some(dir) = p.parent() {
            std::fs::create_dir_all(dir)?;
        }
        let tmp = p.with_extension("tmp");
        std::fs::write(&tmp, encode(&forms))?;
        std::fs::rename(&tmp, p)?;
    }
    Ok(Arc::new(forms))
}

fn put_mesh(out: &mut Vec<u8>, m: &WoodMesh) {
    out.extend_from_slice(&(m.positions.len() as u32).to_le_bytes());
    out.extend_from_slice(&(m.indices.len() as u32).to_le_bytes());
    for v in m.positions.iter().chain(&m.normals) {
        for x in v {
            out.extend_from_slice(&x.to_le_bytes());
        }
    }
    for i in &m.indices {
        out.extend_from_slice(&i.to_le_bytes());
    }
}

pub fn encode(forms: &[HeroForm]) -> Vec<u8> {
    let mut p = vec![];
    p.extend_from_slice(&(forms.len() as u32).to_le_bytes());
    for f in forms {
        p.extend_from_slice(&(f.variant as u32).to_le_bytes());
        p.extend_from_slice(&f.height.to_le_bytes());
        put_mesh(&mut p, &f.wood);
        put_mesh(&mut p, &f.shoots);
        p.extend_from_slice(&(f.leaves.len() as u32).to_le_bytes());
        for l in &f.leaves {
            for x in l.foot.iter().chain([l.width].iter()).chain(&l.axis).chain([l.fold].iter()).chain(&l.face).chain([l.curl].iter()).chain(&l.stalk).chain([l.twist].iter()).chain(&l.tint) {
                p.extend_from_slice(&x.to_le_bytes());
            }
            p.extend_from_slice(&l.map.to_le_bytes());
        }
    }
    let mut out = if forms.iter().any(|f| f.look) { MAGIC_LOOK } else { MAGIC }.to_vec();
    out.extend_from_slice(&Sha256::digest(&p));
    out.extend_from_slice(&p);
    out
}

struct Reader<'a>(&'a [u8], usize);

impl Reader<'_> {
    fn take(&mut self, n: usize) -> Result<&[u8]> {
        let s = self.0.get(self.1..self.1 + n).ok_or_else(|| anyhow!("truncated at {}", self.1))?;
        self.1 += n;
        Ok(s)
    }
    fn u32(&mut self) -> Result<u32> {
        Ok(u32::from_le_bytes(self.take(4)?.try_into()?))
    }
    fn f32(&mut self) -> Result<f32> {
        Ok(f32::from_le_bytes(self.take(4)?.try_into()?))
    }
    fn f64(&mut self) -> Result<f64> {
        Ok(f64::from_le_bytes(self.take(8)?.try_into()?))
    }
    fn v3(&mut self) -> Result<[f32; 3]> {
        Ok([self.f32()?, self.f32()?, self.f32()?])
    }
    fn mesh(&mut self) -> Result<WoodMesh> {
        let (nv, ni) = (self.u32()? as usize, self.u32()? as usize);
        let positions = (0..nv).map(|_| self.v3()).collect::<Result<Vec<_>>>()?;
        let normals = (0..nv).map(|_| self.v3()).collect::<Result<Vec<_>>>()?;
        let indices = (0..ni).map(|_| self.u32()).collect::<Result<Vec<_>>>()?;
        Ok(WoodMesh { positions, normals, indices })
    }
}

pub(super) fn decode(bytes: &[u8]) -> Result<Vec<HeroForm>> {
    if bytes.len() < 40 || (&bytes[..8] != MAGIC && &bytes[..8] != MAGIC_LOOK) {
        bail!("not an arbor3 cook");
    }
    let payload = &bytes[40..];
    if Sha256::digest(payload).as_slice() != &bytes[8..40] {
        bail!("the payload's digest does not match");
    }
    let mut r = Reader(payload, 0);
    let n = r.u32()? as usize;
    let mut forms = Vec::with_capacity(n);
    for _ in 0..n {
        let variant = r.u32()? as usize;
        let height = r.f64()?;
        let wood = r.mesh()?;
        let shoots = r.mesh()?;
        let nl = r.u32()? as usize;
        let mut leaves = Vec::with_capacity(nl);
        for _ in 0..nl {
            let (foot, width, axis, fold, face, curl, stalk, twist, tint) = (r.v3()?, r.f32()?, r.v3()?, r.f32()?, r.v3()?, r.f32()?, r.v3()?, r.f32()?, r.v3()?);
            leaves.push(LeafInstance { foot, width, axis, fold, face, curl, stalk, twist, tint, map: r.u32()? });
        }
        forms.push(HeroForm { variant, height, wood, shoots, leaves, look: &bytes[..8] == MAGIC_LOOK });
    }
    Ok(forms)
}

// ---------------------------------------------------------------- (`--grown-trees`) the drawn hero level

/// The plane's leaf maps' provenance (`scripts/vegetation/leaf-atlas.py`, CC0, procedural): the
/// atlas's tiles, and per map its painted stalk's foot, its blade's base and its blade's width,
/// shares of its tile (x across the blade, y from the tip, row 0, down to the stalk). Compiled in:
/// the props library's key hashes it with the drawn heroes (eo-render `PropLibrary::key_with`).
pub const LEAVES_PROVENANCE: &str = include_str!("../../../../public/assets/vegetation/arbor/leaves/london-plane-leaves.provenance.json");

/// One leaf map (an atlas tile) as the drawn leaves read it.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LeafMap {
    /// Its tile in the atlas (column, row; rows top first).
    pub tile: [u32; 2],
    /// The painted stalk's foot (x, y: shares of the tile; y from the tip).
    pub foot: [f64; 2],
    /// The blade's base, where the painted stalk meets the blade.
    pub base: [f64; 2],
    /// The blade's width (a share of the tile's).
    pub blade_w: f64,
    /// The share of the tile the leaf covers (alpha at least 0.5, measured on the map by the
    /// caller): the leaf's area over the tile's, for the crown's leaf area.
    pub opaque: f64,
}

/// The four leaf maps (0 old, 1 sun, 2 shade, 3 young: `grow3::Leaf::map`) from the provenance,
/// each with its measured coverage `opaque[map]`.
pub fn leaf_maps(opaque: [f64; 4]) -> Result<[LeafMap; 4]> {
    let v: serde_json::Value = serde_json::from_str(LEAVES_PROVENANCE)?;
    let rows = v["variants"].as_array().ok_or_else(|| anyhow!("the leaf maps' provenance has no variants"))?;
    let pair = |r: &serde_json::Value, k: &str| -> Result<[f64; 2]> {
        let a = r[k].as_array().filter(|a| a.len() == 2).ok_or_else(|| anyhow!("leaf map: no {k}"))?;
        Ok([a[0].as_f64().unwrap_or(f64::NAN), a[1].as_f64().unwrap_or(f64::NAN)])
    };
    let mut out = [LeafMap { tile: [0; 2], foot: [0.0; 2], base: [0.0; 2], blade_w: 0.0, opaque: 0.0 }; 4];
    for (k, m) in out.iter_mut().enumerate() {
        let r = rows.iter().find(|r| r["variant"].as_u64() == Some(k as u64)).ok_or_else(|| anyhow!("leaf map {k} missing"))?;
        let t = pair(r, "tile")?;
        *m = LeafMap { tile: [t[0] as u32, t[1] as u32], foot: pair(r, "stalkFoot")?, base: pair(r, "bladeBase")?, blade_w: r["bladeWidth"].as_f64().unwrap_or(f64::NAN), opaque: opaque[k] };
        let ok = |x: f64| x.is_finite() && (0.0..=1.0).contains(&x);
        if !(m.foot.iter().chain(&m.base).all(|&x| ok(x)) && m.blade_w > 0.0 && ok(m.blade_w) && m.foot[1] > m.base[1] && ok(m.opaque)) {
            bail!("leaf map {k}: {m:?} out of range");
        }
    }
    Ok(out)
}

/// Half the strip that carries a leaf's painted stalk, a share of its tile across: the strip is
/// cut from the map round the stalk's line (foot to blade base), and the alpha test leaves the
/// stalk (a few texels wide) of it.
pub const STALK_STRIP: f64 = 0.04;

/// A pollarded plane's hero level as drawn: its welded wood and shoots (part 0, the plane's bark
/// tint and mottle as the grown trees' bark takes them, `trunk_params.rs`) and every leaf as its
/// own small mesh (part 1): a strip from the stalk's foot along the stalk to the blade's base,
/// carrying the map's painted stalk, then the blade (3 rows by 3 columns of quads), folded along
/// its midrib, curled toward its tip and twisted (`LeafInstance`). The map's stalk foot is drawn
/// at the leaf's foot on its shoot's bark, so each leaf is attached by construction: the bottom
/// edge of its strip (the lowest in texture space) is centred on the foot.
#[derive(Clone, Debug, Default)]
pub struct HeroDraw {
    /// Tree-local, y up, m; UVs y-up within the leaf's tile (a leaf's x, 1 - y); colours linear
    /// (the bark's tint; a leaf's crown tone times its own value jitter).
    pub mesh: crate::eztree::EzMesh,
    /// By vertex: a leaf's map (0-3); 0 on the wood (`--plane-look`: 1 on this year's shoots).
    pub map: Vec<u8>,
    /// By vertex: a leaf's id 0-254 from its index (255, `form::NO_CARD`, on the wood).
    pub leaf_id: Vec<u8>,
    /// Leaves drawn.
    pub leaves: usize,
}

/// Value noise in 3D, 0..1 (the bark's mottle, as the grown trees' `mesh::noise3`).
fn noise3(p: V3) -> f64 {
    let h = |x: i64, y: i64, z: i64| -> f64 {
        let mut n = (x.wrapping_mul(73_856_093) ^ y.wrapping_mul(19_349_663) ^ z.wrapping_mul(83_492_791)) as u64;
        n ^= n >> 13;
        n = n.wrapping_mul(0x5bd1_e995);
        n ^= n >> 15;
        (n & 0xffff) as f64 / 65535.0
    };
    let f = [p[0].floor(), p[1].floor(), p[2].floor()];
    let t = [p[0] - f[0], p[1] - f[1], p[2] - f[2]];
    let s = t.map(|v| v * v * (3.0 - 2.0 * v));
    let (x, y, z) = (f[0] as i64, f[1] as i64, f[2] as i64);
    let mut acc = 0.0;
    for dz in 0..2 {
        for dy in 0..2 {
            for dx in 0..2 {
                let w = (if dx == 1 { s[0] } else { 1.0 - s[0] }) * (if dy == 1 { s[1] } else { 1.0 - s[1] }) * (if dz == 1 { s[2] } else { 1.0 - s[2] });
                acc += w * h(x + dx, y + dy, z + dz);
            }
        }
    }
    acc
}

fn smooth(e0: f64, e1: f64, x: f64) -> f64 {
    let t = ((x - e0) / (e1 - e0)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// The plane's bark tint at a point of the wood: the grown trees' rule (`mesh::bark_colour`:
/// the species' bark, its mottle toward its mottle tint, darker at the foot) on the plane's
/// parameters.
fn bark_tint(p: V3) -> [f64; 3] {
    let sp = super::trunk(Taxon::LondonPlane);
    let mut c = sp.bark;
    if sp.mottle > 0.0 {
        let m = noise3([p[0] / 0.32, p[1] / 0.45, p[2] / 0.32]) * 0.7 + noise3([p[0] / 0.11, p[1] / 0.15, p[2] / 0.11]) * 0.3;
        let k = smooth(0.45, 0.62, m) * sp.mottle;
        for i in 0..3 {
            c[i] += (sp.mottle_tint[i] - c[i]) * k;
        }
    }
    let root = root_shade(p[1]);
    c.map(|v| v * root)
}

/// The bark's darkening toward the foot, by height (m).
fn root_shade(y: f64) -> f64 {
    0.82 + 0.18 * (y.max(0.0) / 1.2).min(1.0)
}

/// The plane's mean bark tint as `draw` paints it off `--plane-look` (away from the foot), the
/// level the plated bark keeps: sampled over a 4 m cube.
pub fn mean_bark_tint() -> [f64; 3] {
    let mut s = [0.0; 3];
    const N: usize = 16;
    for x in 0..N {
        for y in 0..N {
            for z in 0..N {
                let c = bark_tint([x as f64 * 0.25, 2.0 + y as f64 * 0.25, z as f64 * 0.25]);
                for k in 0..3 {
                    s[k] += c[k];
                }
            }
        }
    }
    s.map(|v| v / (N * N * N) as f64)
}

/// What turning a linear colour `c` by `angle` (radians of Oklab hue, B. Ottosson 2020) multiplies
/// each of its channels by.
pub fn hue_turn(c: [f64; 3], angle: f64) -> [f64; 3] {
    let l = (0.412_221_470_8 * c[0] + 0.536_332_536_3 * c[1] + 0.051_445_992_9 * c[2]).cbrt();
    let m = (0.211_903_498_2 * c[0] + 0.680_699_545_1 * c[1] + 0.107_396_956_6 * c[2]).cbrt();
    let s = (0.088_302_461_9 * c[0] + 0.281_718_837_6 * c[1] + 0.629_978_700_5 * c[2]).cbrt();
    let lum = 0.210_454_255_3 * l + 0.793_617_785_0 * m - 0.004_072_046_8 * s;
    let a = 1.977_998_495_1 * l - 2.428_592_205_0 * m + 0.450_593_709_9 * s;
    let b = 0.025_904_037_1 * l + 0.782_771_766_2 * m - 0.808_675_766_0 * s;
    let (a, b) = (a * angle.cos() - b * angle.sin(), a * angle.sin() + b * angle.cos());
    let l = (lum + 0.396_337_777_4 * a + 0.215_803_757_3 * b).powi(3);
    let m = (lum - 0.105_561_345_8 * a - 0.063_854_172_8 * b).powi(3);
    let s = (lum - 0.089_484_177_5 * a - 1.291_485_548_0 * b).powi(3);
    let out = [4.076_741_662_1 * l - 3.307_711_591_3 * m + 0.230_969_929_2 * s, -1.268_438_004_6 * l + 2.609_757_401_1 * m - 0.341_319_396_5 * s, -0.004_196_086_3 * l - 0.703_418_614_7 * m + 1.707_614_701_0 * s];
    std::array::from_fn(|k| (out[k] / c[k].max(1e-6)).max(0.0))
}

fn v64(p: [f32; 3]) -> V3 {
    [p[0] as f64, p[1] as f64, p[2] as f64]
}

/// The drawn hero level of `f`, every length times `k` (the drawn tree's size over the grown
/// one's), its leaves from `maps`.
pub fn draw(f: &HeroForm, maps: &[LeafMap; 4], k: f64) -> HeroDraw {
    let mut d = HeroDraw::default();
    let m = &mut d.mesh;
    // the wood, then the shoots: part 0. (`--plane-look`: the bark's colours are its texture's, so
    // the vertex keeps only the darkening at the foot, and the shoots are marked)
    for (wi, w) in [&f.wood, &f.shoots].into_iter().enumerate() {
        let base = m.positions.len() as u32;
        for (p, n) in w.positions.iter().zip(&w.normals) {
            let p = mul(v64(*p), k);
            m.positions.push(f3(p));
            m.normals.push(*n);
            m.uvs.push([0.5, 0.5]);
            let c = if f.look { [root_shade(p[1]); 3] } else { bark_tint(p) };
            m.colors.push(c.map(|c| c as f32));
            m.part.push(0);
            d.map.push((f.look && wi == 1) as u8);
            d.leaf_id.push(super::NO_CARD);
        }
        m.indices.extend(w.indices.iter().map(|i| base + i));
    }
    // each leaf's tile size (m), stalk and blade frame
    struct Frame {
        lm: LeafMap,
        s: f64,
        foot: V3,
        base: V3,
        x: V3,
        n: V3,
        a: V3,
    }
    let frames: Vec<Frame> = f
        .leaves
        .iter()
        .map(|l| {
            let lm = maps[l.map as usize % 4];
            let s = l.width as f64 / lm.blade_w * k;
            let a = norm(v64(l.axis));
            let x = norm(cross(a, v64(l.face)));
            let n = cross(x, a);
            let foot = mul(v64(l.foot), k);
            let base = add(foot, mul(norm(v64(l.stalk)), (lm.foot[1] - lm.base[1]) * s));
            Frame { lm, s, foot, base, x, n, a }
        })
        .collect();
    // the crown's light at each leaf (the grown trees' Beer-Lambert tone through the crown's own
    // leaf area: each leaf its tile's area times the map's coverage)
    let mids: Vec<V3> = frames.iter().map(|q| add(q.base, mul(q.a, 0.5 * q.lm.base[1] * q.s))).collect();
    let areas: Vec<f64> = frames.iter().map(|q| q.s * q.s * q.lm.opaque).collect();
    let light = super::crown_bake::from_leaves(&mids, &areas);
    // (`--plane-look`) the plane's measured upper face, the colour the hue turns are taken about
    let upper = f.look.then(|| super::Cards::get().ok().map(|c| c.of(Taxon::LondonPlane).upper)).flatten();
    const ROWS: [f64; 3] = [0.0, 0.5, 1.0];
    for (i, (l, q)) in f.leaves.iter().zip(&frames).enumerate() {
        let tone = (light[i].tone * (1.0 + 0.5 * l.tint[2] as f64)).clamp(0.0, 1.0) as f32;
        let id = (i % 255) as u8;
        // (above 1 is allowed: the renderer brings a leaf back under 1 keeping its hue)
        let color = match upper {
            Some(u) => hue_turn(u, l.tint[0] as f64).map(|r| tone * r as f32),
            None => [tone; 3],
        };
        let first = m.positions.len() as u32;
        let (fx, fy, bx, by) = (q.lm.foot[0], q.lm.foot[1], q.lm.base[0], q.lm.base[1]);
        let h = STALK_STRIP;
        let mut push = |m: &mut crate::eztree::EzMesh, p: V3, uv: [f64; 2]| {
            m.positions.push(f3(p));
            m.normals.push([0.0; 3]);
            m.uvs.push([uv[0] as f32, (1.0 - uv[1]) as f32]);
            m.colors.push(color);
            m.part.push(1);
            d.map.push(l.map as u8 % 4);
            d.leaf_id.push(id);
        };
        // the stalk's strip: its foot's two corners (0, 1)
        push(m, sub(q.foot, mul(q.x, h * q.s)), [fx - h, fy]);
        push(m, add(q.foot, mul(q.x, h * q.s)), [fx + h, fy]);
        // the blade: 3 rows (its base, halfway, its tip) by 4 columns (its edges and the stalk
        // strip's two sides), from 2
        let cols = [0.0, bx - h, bx + h, 1.0];
        for r in ROWS {
            let y = by * (1.0 - r);
            let dv = by - y;
            let th = l.twist as f64 * r;
            let (c, sn) = (th.cos(), th.sin());
            let xr = add(mul(q.x, c), mul(q.n, sn));
            let nr = sub(mul(q.n, c), mul(q.x, sn));
            for u in cols {
                let du = u - bx;
                let lift = l.fold as f64 * du.abs() * q.s - l.curl as f64 * dv * dv * q.s;
                let p = add(add(add(q.base, mul(xr, du * q.s)), mul(q.a, dv * q.s)), mul(nr, lift));
                push(m, p, [u, y]);
            }
        }
        let g = |r: u32, c: u32| first + 2 + r * 4 + c;
        let mut tris = vec![[first, first + 1, g(0, 2)], [first, g(0, 2), g(0, 1)]];
        for r in 0..2 {
            for c in 0..3 {
                tris.push([g(r, c), g(r, c + 1), g(r + 1, c + 1)]);
                tris.push([g(r, c), g(r + 1, c + 1), g(r + 1, c)]);
            }
        }
        // counter-clockwise seen from the upper face (the front: the leaf pipeline shows the
        // lower face from behind); vertex normals from the faces
        for t in &mut tris {
            let [pa, pb, pc] = t.map(|v| v64(m.positions[v as usize]));
            let nf = cross(sub(pb, pa), sub(pc, pa));
            let nf = if dot(nf, q.n) < 0.0 {
                t.swap(1, 2);
                mul(nf, -1.0)
            } else {
                nf
            };
            for &v in t.iter() {
                let o = &mut m.normals[v as usize];
                *o = f3(add(v64(*o), nf));
            }
            m.indices.extend_from_slice(t);
        }
        for v in first..m.positions.len() as u32 {
            let o = &mut m.normals[v as usize];
            let n = v64(*o);
            *o = f3(if len(n) > 1e-12 { norm(n) } else { q.n });
        }
    }
    d.leaves = f.leaves.len();
    d
}

/// The share of an atlas tile's texels a leaf covers (alpha at least half), `rgba` the atlas
/// `width` texels wide, the tile `tile_px` square at column and row `tile`.
pub fn tile_coverage(rgba: &[u8], width: usize, tile: [u32; 2], tile_px: usize) -> f64 {
    let (x0, y0) = (tile[0] as usize * tile_px, tile[1] as usize * tile_px);
    let mut n = 0usize;
    for y in y0..y0 + tile_px {
        for x in x0..x0 + tile_px {
            if rgba.get((y * width + x) * 4 + 3).is_some_and(|&a| a >= 128) {
                n += 1;
            }
        }
    }
    n as f64 / (tile_px * tile_px) as f64
}
