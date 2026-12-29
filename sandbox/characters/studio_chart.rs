// SPDX-License-Identifier: Apache-2.0
// Paint the fitted 24b body page in the session library, before GPU attachment.
// The bind geometry, UVs, atlas selectors, head, skin roughness and rig stay intact.
use super::anchors::Anchor;
use anyhow::{Context, Result, ensure};
use eo_agents::{
    AgentVertex, HeroVertexExtra, M_ATLAS, M_PERSON_ROLE_MASK, M_PERSON_ROLE_SHIFT,
    M_ROLE_BODY_SKIN, M_ROLE_CLOTH, library::Library, people::unpack_hd_layer, pose_pool::*,
    vertex_role,
};
use eo_render::hlod_bake::{bc3_encode, bc3_texel};
use glam::{Vec2, Vec3};
use serde_json::{Value, json};
use std::collections::BTreeSet;

const SIDE: usize = 2048;
const LEVELS: usize = 10; // 2048 through 4
const DOT_LEVELS: usize = 5;
const RADIUS: f32 = 0.01575;
const CORE: f32 = 0.0145;
const MAX_SITES: usize = 48;
const MAX_FACES: usize = 800_000;
const MAX_VISITS: usize = 72_000_000;
const MAX_AREA: usize = 12_000;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Page {
    Body,
    Shirt,
    Shorts,
}

impl Page {
    fn name(self) -> &'static str {
        match self {
            Self::Body => "body",
            Self::Shirt => "shirt",
            Self::Shorts => "shorts",
        }
    }

    fn rect(self, side: usize) -> (usize, usize, usize) {
        match self {
            Self::Body => (0, side / 4, side / 4),
            Self::Shirt => (0, side / 2, side / 2),
            Self::Shorts => (side / 2, side / 2, side / 2),
        }
    }

    fn pixel(self, uv: [u16; 2]) -> Vec2 {
        let (x, y, size) = self.rect(SIDE);
        Vec2::new(x as f32, y as f32) + Vec2::from(uv.map(f32::from)) * (size as f32 / 65535.)
    }

    fn accepts(self, joint: usize) -> bool {
        self != Self::Body
            || matches!(
                joint,
                J_L_UARM
                    | J_R_UARM
                    | J_L_FARM
                    | J_R_FARM
                    | J_L_HAND
                    | J_R_HAND
                    | J_L_THIGH
                    | J_R_THIGH
                    | J_L_CALF
                    | J_R_CALF
                    | J_L_FOOT
                    | J_R_FOOT
            )
    }
}

fn page(v: &AgentVertex, extra: &HeroVertexExtra) -> Option<Page> {
    match (vertex_role(v.tag), extra.attrs) {
        (M_ROLE_BODY_SKIN, [150, _, _, 0x52]) => Some(Page::Body),
        (M_ROLE_CLOTH, [127, _, _, 0x59]) => Some(Page::Shirt),
        (M_ROLE_CLOTH, [128, _, _, 0x59]) => Some(Page::Shorts),
        _ => None, // including the ankle-relative shoe chart and the head
    }
}

struct Tier<'a> {
    verts: &'a [AgentVertex],
    extra: &'a [HeroVertexExtra],
    indices: &'a [u32],
}

struct Face {
    page: Page,
    p: [Vec3; 3],
    uv: [Vec2; 3],
}

impl<'a> Tier<'a> {
    fn read(lib: &'a Library, model: u32, mesh_id: u32) -> Result<Self> {
        let actor = &lib.models[model as usize];
        let mesh = lib
            .meshes
            .get(mesh_id as usize)
            .context("missing chart mesh")?;
        ensure!(
            mesh.pad[..2] == [actor.skeleton, actor.joints]
                && mesh.glass_count == 0
                && mesh.index_count % 3 == 0
                && mesh.index_count as usize <= 3 * MAX_FACES,
            "unexpected fitted chart layout"
        );
        let start = mesh.first_index as usize;
        let indices = lib
            .indices
            .get(start..start + mesh.index_count as usize)
            .context("incomplete chart indices")?;
        let base = usize::try_from(mesh.base_vertex)?;
        let end = base + *indices.iter().max().context("empty chart mesh")? as usize + 1;
        let verts = lib.vertices.get(base..end).context("bad chart indices")?;
        let extra = lib
            .hero_extra
            .get(base..end)
            .context("missing HD attributes")?;
        ensure!(verts.len() <= 3 * MAX_FACES, "oversized chart mesh");
        for (v, e) in verts.iter().zip(extra) {
            if page(v, e).is_some() {
                let mat = lib
                    .materials
                    .get((v.tag & 65535) as usize)
                    .context("missing HD material")?;
                ensure!(
                    v.pos.iter().all(|x| x.is_finite())
                        && mat.flags & (M_ATLAS | M_PERSON_ROLE_MASK)
                            == (M_ATLAS | (vertex_role(v.tag) << M_PERSON_ROLE_SHIFT)),
                    "unexpected material on a body chart"
                );
            }
        }
        Ok(Tier {
            verts,
            extra,
            indices,
        })
    }

    fn face(&self, ids: [u32; 3]) -> Result<Option<Face>> {
        let i = ids.map(|k| k as usize);
        let tiles = i.map(|k| page(&self.verts[k], &self.extra[k]));
        ensure!(tiles == [tiles[0]; 3], "mixed HD chart triangle");
        Ok(tiles[0].map(|page| Face {
            page,
            p: i.map(|k| Vec3::from(self.verts[k].pos)),
            uv: i.map(|k| page.pixel(self.extra[k].hd_uv)),
        }))
    }

    fn anchor(&self, a: &Anchor) -> Result<Option<(Face, Vec2)>> {
        ensure!(
            a.rest.is_finite()
                && a.bary.iter().all(|w| (0.0..=1.).contains(w))
                && (a.bary.iter().sum::<f32>() - 1.).abs() < 1e-4
                && self
                    .indices
                    .chunks_exact(3)
                    .any(|t| t == a.indices.as_slice()),
            "invalid surface anchor {}",
            a.name
        );
        let Some(f) = self.face(a.indices)? else {
            return Ok(None);
        };
        let [x, y, z] = a.bary;
        ensure!(
            (f.p[0] * x + f.p[1] * y + f.p[2] * z).distance(a.rest) < 0.0001,
            "stale chart anchor {}",
            a.name
        );
        let uv = f.uv[0] * x + f.uv[1] * y + f.uv[2] * z;
        Ok(Some((f, uv)))
    }
}

struct Site {
    name: &'static str,
    joint: usize,
    page: Page,
    rest: Vec3,
    normal: Vec3,
    shift: f32,
    uv: [Vec2; 2],
    levels: usize,
    limit: &'static str,
    area: usize,
    both: usize,
}

impl Site {
    fn stop(&mut self, level: usize, why: &'static str) {
        if level < self.levels {
            self.levels = level;
            self.limit = why;
        }
    }
}

// Owner is one-based. At level zero light and edge start as independent
// four-sample masks. Convert to coverage bytes before reducing the pyramid.
#[derive(Clone, Copy, Default)]
struct Dot {
    owner: u8,
    light: u8,
    edge: u8,
    seen: u8,
}

fn weights(p: Vec2, [a, b, c]: [Vec2; 3]) -> Option<Vec3> {
    let d = (b - a).perp_dot(c - a);
    if d.abs() < 1e-8 {
        return None;
    }
    let y = (p - a).perp_dot(c - a) / d;
    let z = (b - a).perp_dot(p - a) / d;
    let w = Vec3::new(1. - y - z, y, z);
    (w.min_element() >= -1e-5).then_some(w)
}

// Include triangles narrower than a pixel when checking a distant UV alias.
fn witness(p: Vec2, uv: [Vec2; 3]) -> Option<Vec3> {
    if let Some(w) = weights(p, uv) {
        return Some(w);
    }
    let mut best = 0.501;
    let mut hit = None;
    for (i, j) in [(0, 1), (1, 2), (2, 0)] {
        let d = uv[j] - uv[i];
        let t = ((p - uv[i]).dot(d) / d.length_squared().max(1e-12)).clamp(0., 1.);
        let distance = p.distance_squared(uv[i] + d * t);
        if distance < best {
            best = distance;
            let mut w = Vec3::ZERO;
            w[i] = 1. - t;
            w[j] = t;
            hit = Some(w);
        }
    }
    hit
}

fn visit(
    f: &Face,
    level: usize,
    work: &mut usize,
    mut accept: impl FnMut(usize, Vec2, [Vec2; 3]),
) -> Result<()> {
    let side = SIDE >> level;
    let (x, y, n) = f.page.rect(side);
    let uv = f.uv.map(|p| p / (1 << level) as f32);
    let lo = uv[0].min(uv[1]).min(uv[2]);
    let hi = uv[0].max(uv[1]).max(uv[2]);
    let left = (lo.x as usize).clamp(x, x + n - 1);
    let right = (hi.x as usize).clamp(x, x + n - 1);
    let top = (lo.y as usize).clamp(y, y + n - 1);
    let bottom = (hi.y as usize).clamp(y, y + n - 1);
    *work += (right - left + 1) * (bottom - top + 1);
    ensure!(*work <= MAX_VISITS, "HD marker raster budget exceeded");
    for row in top..=bottom {
        for col in left..=right {
            accept(
                row * side + col,
                Vec2::new(col as f32 + 0.5, row as f32 + 0.5),
                uv,
            );
        }
    }
    Ok(())
}

fn stamp(tier: &Tier<'_>, sites: &mut [Site], work: &mut usize) -> Result<Vec<Dot>> {
    let mut field = vec![Dot::default(); SIDE * SIDE];
    for t in tier.indices.chunks_exact(3) {
        let Some(f) = tier.face([t[0], t[1], t[2]])? else {
            continue;
        };
        let [a, b, c] = f.p;
        let lo = a.min(b).min(c);
        let hi = a.max(b).max(c);
        let n = (b - a).cross(c - a);
        for i in 0..sites.len() {
            let s = &sites[i];
            let center = s.rest;
            if s.page != f.page
                || s.levels == 0
                || n.dot(s.normal) <= 0.
                || center.distance_squared(center.clamp(lo, hi)) > RADIUS * RADIUS
            {
                continue;
            }
            visit(&f, 0, work, |at, p, uv| {
                let mut light = 0u8;
                let mut edge = 0u8;
                for k in 0..4 {
                    let q =
                        p + Vec2::new((k & 1) as f32, (k >> 1) as f32) * 0.5 - Vec2::splat(0.25);
                    let Some(w) = weights(q, uv) else { continue };
                    let d = (a * w.x + b * w.y + c * w.z).distance_squared(center);
                    if d <= CORE * CORE {
                        light |= 1 << k;
                    } else if d <= RADIUS * RADIUS {
                        edge |= 1 << k;
                    }
                }
                if (light | edge) == 0 {
                    return;
                }
                let px = &mut field[at];
                let owner = (i + 1) as u8;
                if px.owner != 0 && px.owner != owner {
                    sites[px.owner as usize - 1].stop(0, "overlapping markers");
                    sites[i].stop(0, "overlapping markers");
                    return;
                }
                px.owner = owner;
                px.light |= light;
                px.edge |= edge;
            })?;
        }
    }
    for dot in &mut field {
        if dot.owner == 0 {
            continue;
        }
        dot.edge &= !dot.light;
        dot.light = (dot.light.count_ones() * 255 / 4) as u8;
        dot.edge = (dot.edge.count_ones() * 255 / 4) as u8;
        sites[dot.owner as usize - 1].area += 1;
    }
    Ok(field)
}

fn reduce(src: &[Dot], level: usize, sites: &mut [Site]) -> Vec<Dot> {
    let n = SIDE >> level;
    let mut dst = vec![Dot::default(); n * n];
    for (i, p) in src.iter().enumerate() {
        if p.owner == 0 || sites[p.owner as usize - 1].levels <= level {
            continue;
        }
        let q = &mut dst[(i / (4 * n)) * n + (i % (2 * n)) / 2];
        if q.owner != 0 && q.owner != p.owner {
            sites[q.owner as usize - 1].stop(level, "mip overlap");
            sites[p.owner as usize - 1].stop(level, "mip overlap");
            continue;
        }
        q.owner = p.owner;
        q.light = q.light.saturating_add(((u16::from(p.light) + 2) / 4) as u8);
        q.edge = q.edge.saturating_add(((u16::from(p.edge) + 2) / 4) as u8);
    }
    dst
}

// Reject a marker if either tier also maps it to a remote surface. Include a
// bilinear guard around every affected texel. A conflict at a coarser level
// ends only that marker's mip chain.
fn verify(
    tiers: &[Tier<'_>; 2],
    sites: &mut [Site],
    field: &mut [Dot],
    level: usize,
    work: &mut usize,
) -> Result<()> {
    let n = SIDE >> level;
    let mut guard = vec![0u8; n * n];
    for (i, d) in field.iter().enumerate() {
        if d.owner == 0 || (d.light | d.edge) == 0 {
            continue;
        }
        let k = d.owner as usize - 1;
        if sites[k].levels <= level {
            continue;
        }
        let (x, y, w) = sites[k].page.rect(n);
        let (u, v) = (i % n, i / n);
        if u <= x || u + 1 >= x + w || v <= y || v + 1 >= y + w {
            sites[k].stop(level, "tile boundary");
            continue;
        }
        for j in [i - n, i, i + n] {
            for slot in &mut guard[j - 1..=j + 1] {
                if *slot != 0 && *slot != d.owner {
                    sites[*slot as usize - 1].stop(level, "filter overlap");
                    sites[k].stop(level, "filter overlap");
                }
                *slot = d.owner;
            }
        }
    }
    let reach = 0.026 + 0.003 * (1 << level) as f32;
    for (lod, tier) in tiers.iter().enumerate() {
        for t in tier.indices.chunks_exact(3) {
            let Some(f) = tier.face([t[0], t[1], t[2]])? else {
                continue;
            };
            let [a, b, c] = f.p;
            visit(&f, level, work, |i, p, uv| {
                let owner = guard[i];
                if owner == 0 {
                    return;
                }
                let s = &mut sites[owner as usize - 1];
                if s.levels <= level {
                    return;
                }
                let Some(w) = witness(p, uv) else { return };
                let q = a * w.x + b * w.y + c * w.z;
                if q.distance_squared(s.rest) > reach * reach {
                    s.stop(level, "remote UV witness");
                } else if field[i].owner == owner {
                    field[i].seen |= 1 << lod;
                }
            })?;
        }
    }
    if level == 0 {
        for d in field.iter() {
            if d.seen == 3 {
                sites[d.owner as usize - 1].both += 1;
            }
        }
        for (k, s) in sites.iter_mut().enumerate() {
            if s.area < 12 || s.area > MAX_AREA || s.both * 10 < s.area * 8 {
                s.stop(0, "insufficient matching surface");
            }
            for uv in s.uv {
                let x = (uv.x as usize).min(n - 1);
                let y = (uv.y as usize).min(n - 1);
                let dot = field[y * n + x];
                if dot.owner as usize != k + 1 || dot.light == 0 {
                    s.stop(0, "anchor outside bright centre");
                }
            }
        }
    }
    Ok(())
}

fn prepare(
    tiers: &[Tier<'_>; 2],
    full: &[Anchor],
    reduced: &[Anchor],
    skipped: &mut Vec<Value>,
) -> Result<Vec<Site>> {
    for anchors in [full, reduced] {
        let mut names = BTreeSet::new();
        ensure!(
            anchors.len() <= MAX_SITES && anchors.iter().all(|a| names.insert(a.name)),
            "duplicate or excessive marker names"
        );
    }
    let mut sites: Vec<Site> = Vec::new();
    for a in full {
        let mut skip = |reason: &str| skipped.push(json!({"name":a.name,"reason":reason}));
        let Some(b) = reduced
            .iter()
            .find(|b| b.name == a.name && b.joint == a.joint)
        else {
            skip("missing reduced anchor");
            continue;
        };
        let (Some((f, uv0)), Some((g, uv1))) = (tiers[0].anchor(a)?, tiers[1].anchor(b)?) else {
            skip("outside authored HD panels");
            continue;
        };
        let shift = a.rest.distance(b.rest);
        if f.page != g.page || !f.page.accepts(a.joint) || shift > 0.012 {
            skip("unmatched chart, limb or position");
            continue;
        }
        let normal = (f.p[1] - f.p[0]).cross(f.p[2] - f.p[0]).normalize_or_zero();
        if normal == Vec3::ZERO || sites.iter().any(|s| s.rest.distance(a.rest) < 2. * RADIUS) {
            skip("degenerate or duplicate site");
            continue;
        }
        sites.push(Site {
            name: a.name,
            joint: a.joint,
            page: f.page,
            rest: a.rest,
            normal,
            shift,
            uv: [uv0, uv1],
            levels: DOT_LEVELS,
            limit: "level cap",
            area: 0,
            both: 0,
        });
    }
    for a in reduced
        .iter()
        .filter(|b| !full.iter().any(|a| a.name == b.name))
    {
        skipped.push(json!({"name":a.name,"reason":"missing source anchor"}));
    }
    Ok(sites)
}

// The sleeves and leggings use the original fitted body chart. The shoulder
// and hip ends sit under the native T-shirt and shorts. The wrist plane is
// 2 mm proximal to the hand joint. Leggings extend under the shoe opening.
const WRIST_INSET: f32 = 0.002;
const ANKLE_OVERLAP: f32 = 0.035;
const BODY_SIDE: usize = SIDE / 4;

struct Limb {
    joint: usize,
    wrist: Vec3,
    forearm: Vec3,
    shoulder: Vec3,
    upper_arm: Vec3,
    hip: Vec3,
    thigh: Vec3,
    ankle: Vec3,
    shin: Vec3,
}

impl Limb {
    fn fit(bind: &[[f32; 3]], left: bool) -> Result<Self> {
        let a = if left { J_L_UARM } else { J_R_UARM };
        let h = if left { J_L_THIGH } else { J_R_THIGH };
        let pos = |j: usize| Vec3::from(bind[j]);
        let axis = |j, k| {
            (pos(k) - pos(j))
                .try_normalize()
                .context("invalid fitted limb axis")
        };
        Ok(Self {
            joint: a,
            wrist: pos(a + 2),
            forearm: axis(a + 2, a + 1)?,
            shoulder: pos(a),
            upper_arm: axis(a, a + 1)?,
            hip: pos(h),
            thigh: axis(h, h + 1)?,
            ankle: pos(h + 2),
            shin: axis(h + 2, h + 1)?,
        })
    }

    // Positive distances are inside. Keep hand influences near the wrist
    // for a straight cuff, but never follow finger weights onto the palm.
    fn distance(&self, v: &AgentVertex) -> Vec2 {
        let p = Vec3::from(v.pos);
        let a = self.joint;
        let h = if a == J_L_UARM { J_L_THIGH } else { J_R_THIGH };
        let mut arm = 0.0f32;
        let mut leg = 0.0f32;
        let mut fingers = 0.0f32;
        for (j, w) in v.joints.into_iter().zip(v.weights) {
            let j = usize::from(j);
            let w = f32::from(w) / 255.;
            if (a..=a + 2).contains(&j) {
                arm += w;
            }
            if (a + 3..=a + 17).contains(&j) {
                fingers += w;
            }
            if (h..=h + 2).contains(&j) {
                leg += w;
            }
        }
        let sleeve = ((arm - 0.32) * 0.18)
            .min((0.10 - fingers) * 0.35)
            .min((p - self.shoulder).dot(self.upper_arm) + 0.045)
            .min((p - self.wrist).dot(self.forearm) - WRIST_INSET);
        let leggings = ((leg - 0.32) * 0.18)
            .min((p - self.hip).dot(self.thigh) + 0.065)
            .min((p - self.ankle).dot(self.shin) + ANKLE_OVERLAP);
        Vec2::new(sleeve, leggings)
    }
}

// Four subpixels per body texel. Record each tier independently so UV
// overlaps with exposed skin can veto a textile assignment at either LOD.
#[derive(Clone, Copy, Default)]
struct Pattern {
    arm: u8,
    leg: u8,
    bare: u8,
}

#[derive(Clone, Copy, Default)]
struct Fabric {
    arm: u8,
    leg: u8,
    bare: u8,
    padding: bool,
}

fn combine(a: Pattern, b: Pattern) -> Fabric {
    let arm = a.arm | b.arm;
    let leg = a.leg | b.leg;
    let bare = a.bare | b.bare | (arm & leg);
    let used = (arm | leg | bare).count_ones().max(1);
    let amount = |bits: u8| ((bits.count_ones() * 255 + used / 2) / used) as u8;
    Fabric {
        arm: amount(arm & !bare),
        leg: amount(leg & !bare),
        bare: amount(bare),
        padding: false,
    }
}

// Estimate the in-plane width of one bilinear transition directly from
// the original chart at triangles crossing the cuff. A covered ankle may
// have no body triangles that cross the plane.
fn cuff_width(uv: [Vec2; 3], signed: [f32; 3]) -> Option<f32> {
    let d = Vec3::from(signed);
    if d.min_element() > 0. || d.max_element() <= 0. {
        return None;
    }
    let ab = uv[1] - uv[0];
    let ac = uv[2] - uv[0];
    let area = ab.perp_dot(ac).abs();
    if area < 0.01 {
        return None;
    }
    let mm = ((d.y - d.x) * ac - (d.z - d.x) * ab).length() * 1000. / area;
    mm.is_finite().then_some(mm)
}

fn pattern(tier: &Tier<'_>, limbs: &[Limb; 2], work: &mut usize) -> Result<(Vec<Pattern>, Value)> {
    let mut grid = vec![Pattern::default(); BODY_SIDE * BODY_SIDE];
    let mut widths: [Vec<f32>; 2] = Default::default();
    for t in tier.indices.chunks_exact(3) {
        let ids = [t[0], t[1], t[2]];
        let Some(f) = tier.face(ids)? else { continue };
        if f.page != Page::Body {
            continue;
        }
        let scores = ids.map(|j| {
            let v = &tier.verts[j as usize];
            limbs[0].distance(v).max(limbs[1].distance(v))
        });
        for limb in limbs {
            for (ix, centre, axis, inset) in [
                (0, limb.wrist, limb.forearm, WRIST_INSET),
                (1, limb.ankle, limb.shin, -ANKLE_OVERLAP),
            ] {
                if widths[ix].len() < 4096 && f.p.iter().all(|p| p.distance(centre) < 0.13) {
                    if let Some(v) = cuff_width(f.uv, f.p.map(|p| (p - centre).dot(axis) - inset)) {
                        widths[ix].push(v);
                    }
                }
            }
        }
        visit(&f, 0, work, |at, p, uv| {
            let pixel = &mut grid[(at / SIDE - BODY_SIDE) * BODY_SIDE + at % SIDE];
            for i in 0..4 {
                let q = p + Vec2::new((i & 1) as f32, (i >> 1) as f32) * 0.5 - Vec2::splat(0.25);
                let Some(w) = weights(q, uv) else { continue };
                let d = w.x * scores[0] + w.y * scores[1] + w.z * scores[2];
                match (d.x >= 0., d.y >= 0.) {
                    (true, false) => pixel.arm |= 1 << i,
                    (false, true) => pixel.leg |= 1 << i,
                    _ => pixel.bare |= 1 << i,
                }
            }
        })?;
    }
    let [wrist, ankle] = widths.map(|mut samples| {
        samples.sort_by(f32::total_cmp);
        let n = samples.len();
        json!({"crossing_faces":n,"median_mm_per_texel":samples.get(n/2),
            "p95_mm_per_texel":samples.get(n*95/100)})
    });
    Ok((grid, json!({"wrist":wrist,"ankle":ankle})))
}

// Give UV cuts a two-texel gutter, only in genuinely empty chart space.
fn pad(grid: &mut Vec<Fabric>) {
    for _ in 0..2 {
        let mut next = grid.clone();
        for y in 1..BODY_SIDE - 1 {
            for x in 1..BODY_SIDE - 1 {
                let i = y * BODY_SIDE + x;
                let v = grid[i];
                if v.bare != 0 || v.arm != 0 || v.leg != 0 {
                    continue;
                }
                let mut near = Fabric {
                    padding: true,
                    ..Default::default()
                };
                for row in [i - BODY_SIDE, i, i + BODY_SIDE] {
                    for p in &grid[row - 1..=row + 1] {
                        near.bare |= p.bare;
                        near.arm = near.arm.max(p.arm);
                        near.leg = near.leg.max(p.leg);
                    }
                }
                if near.bare == 0 && (near.arm > 0) != (near.leg > 0) {
                    next[i] = near;
                }
            }
        }
        *grid = next;
    }
}

fn clothing(
    tiers: &[Tier<'_>; 2],
    bind: &[[f32; 3]],
    work: &mut usize,
) -> Result<(Vec<Vec<Fabric>>, Value)> {
    ensure!(
        bind.len() == LIVE_POSE_JOINTS && bind.iter().flatten().all(|v| v.is_finite()),
        "invalid sleeve bind"
    );
    let limbs = [Limb::fit(bind, true)?, Limb::fit(bind, false)?];
    let (a, first) = pattern(&tiers[0], &limbs, work)?;
    let (b, second) = pattern(&tiers[1], &limbs, work)?;
    let mut grid = Vec::with_capacity(a.len());
    let (mut arms, mut legs, mut exposed, mut shared, mut veto) =
        (0usize, 0usize, 0usize, 0usize, 0usize);
    for (x, y) in a.into_iter().zip(b) {
        let g = combine(x, y);
        arms += usize::from(g.arm > 0);
        legs += usize::from(g.leg > 0);
        exposed += usize::from(g.bare > 0);
        shared +=
            usize::from((g.arm > 0 && x.arm & y.arm != 0) || (g.leg > 0 && x.leg & y.leg != 0));
        veto += usize::from((x.arm | x.leg | y.arm | y.leg) & (x.bare | y.bare) != 0);
        grid.push(g);
    }
    ensure!(
        arms > 250 && legs > 250 && exposed > 250 && shared * 10 >= (arms + legs) * 8,
        "insufficient matching 24b sleeve and leg UV coverage ({arms}, {legs}, {exposed}, {shared})"
    );
    pad(&mut grid);
    let mut levels = vec![grid];
    for level in 1..DOT_LEVELS {
        let n = BODY_SIDE >> level;
        let src = &levels[level - 1];
        let mut dst = Vec::with_capacity(n * n);
        for y in 0..n {
            for x in 0..n {
                let i = y * 4 * n + 2 * x;
                let four = [src[i], src[i + 1], src[i + 2 * n], src[i + 2 * n + 1]];
                let avg = |channel: fn(Fabric) -> u8| {
                    ((four.iter().map(|&g| u16::from(channel(g))).sum::<u16>() + 2) / 4) as u8
                };
                dst.push(Fabric {
                    arm: avg(|g| g.arm),
                    leg: avg(|g| g.leg),
                    bare: avg(|g| g.bare),
                    padding: four.iter().all(|g| g.padding),
                });
            }
        }
        levels.push(dst);
    }
    Ok((
        levels,
        json!({"arm_texels":arms,"leg_texels":legs,"exposed_texels":exposed,
        "shared_textile_texels":shared,"exposed_conflicts":veto,"lod0":first,"lod1":second,
        "wrist_inset_mm":WRIST_INSET*1000.,"ankle_overlap_mm":ANKLE_OVERLAP*1000.,
        "gutter_texels":2,"body_mask_levels":DOT_LEVELS}),
    ))
}

fn graphite(rgb: &mut [u8], shirt: bool) {
    // Retain source luminance variation. The normal and roughness charts
    // and the shader's own occlusion and crease response remain live.
    let luma = (54 * u32::from(rgb[0]) + 183 * u32::from(rgb[1]) + 19 * u32::from(rgb[2])) >> 8;
    let v = (if shirt { 13 } else { 9 }) + (luma * 23 / 255) as u8;
    rgb[..3].copy_from_slice(&[v, v + 2, v + 6]);
}

fn mark(rgb: &mut [u8], d: Dot) {
    let core = f32::from(d.light) / 255.;
    let rim = (f32::from(d.edge) / 255.).min(1. - core);
    let linear = |v: u8| {
        let s = f32::from(v) / 255.;
        if s < 0.04045 {
            s / 12.92
        } else {
            ((s + 0.055) / 1.055).powf(2.4)
        }
    };
    for (i, c) in rgb[..3].iter_mut().enumerate() {
        let l = linear(*c) * (1. - core - rim)
            + linear([252, 252, 249][i]) * core
            + linear([9, 13, 20][i]) * rim;
        let s = if l <= 0.0031308 {
            12.92 * l
        } else {
            1.055 * l.powf(1. / 2.4) - 0.055
        };
        *c = (255. * s).round() as u8;
    }
}

// Only RGB endpoints and indices of selected BC3 blocks can change. The
// existing codec works on a four-pixel stripe, avoiding a full RGBA page.
#[derive(Default)]
struct Boundary {
    mixed_blocks: usize,
    preserved_blocks: usize,
    max_bare_delta: u8,
}

// A BC3 block shares a palette across 16 texels. At the UV and cuff
// boundaries keep the source block if fitting it would recolour exposed
// skin beyond the quantisation tolerance. No global skin colour operation.
const BARE_TOLERANCE: u8 = 12;
fn protect(original: &[u8], candidate: &[u8], mask: u16, stats: &mut Boundary) -> bool {
    if mask == 0 {
        return false;
    }
    stats.mixed_blocks += 1;
    let mut delta = 0;
    for i in 0..16 {
        if mask & (1 << i) == 0 {
            continue;
        }
        let a = bc3_texel(original, 4, i % 4, i / 4);
        let b = bc3_texel(candidate, 4, i % 4, i / 4);
        for k in 0..3 {
            delta = delta.max(a[k].abs_diff(b[k]));
        }
    }
    if delta > BARE_TOLERANCE {
        stats.preserved_blocks += 1;
        true
    } else {
        stats.max_bare_delta = stats.max_bare_delta.max(delta);
        false
    }
}

fn layer(
    bc: &mut [u8],
    level: usize,
    field: Option<&[Dot]>,
    sites: &[Site],
    suit: Option<&[Fabric]>,
    boundary: &mut Boundary,
) -> (usize, usize, usize) {
    let n = SIDE >> level;
    let mut changed = 0;
    let mut body_blocks = 0;
    let mut marker_pixels = 0;
    // The last 4x4 block includes the eyes and mouth.
    if n < 8 {
        return (0, 0, 0);
    }
    let mut rgba = vec![0u8; n * 16];
    let mut paint = vec![false; n / 4];
    let mut bare = vec![0u16; n / 4];
    let mut marked = vec![0usize; n / 4];
    let mut actual = vec![false; n / 4];
    let first = if n >= 16 && (field.is_some() || suit.is_some()) {
        n / 4
    } else {
        n / 2
    };
    for y in (first..n).step_by(4) {
        let cloth = y >= n / 2;
        let width = if cloth { n } else { n / 4 };
        let stripe = &mut bc[y * n..y * n + width * 4];
        let row = &mut rgba[..width * 16];
        let blocks = &mut paint[..width / 4];
        blocks.fill(cloth);
        bare.fill(0);
        marked.fill(0);
        actual.fill(false);
        eo_agents::skeleton::bc_format(0).decompress(stripe, width, 4, row);
        for (k, px) in row.chunks_exact_mut(4).enumerate() {
            let x = k % width;
            if cloth {
                graphite(px, x < n / 2);
            } else if let Some(grid) = suit {
                let g = grid[(y + k / width - width) * width + x];
                let amount = g.arm.saturating_add(g.leg);
                if amount > 0 {
                    actual[x / 4] |= !g.padding;
                    let before = [px[0], px[1], px[2]];
                    graphite(px, g.arm >= g.leg);
                    if amount < 255 {
                        let t = f32::from(amount) / 255.;
                        for i in 0..3 {
                            px[i] = (f32::from(before[i]) * (1. - t) + f32::from(px[i]) * t).round()
                                as u8;
                        }
                    }
                    blocks[x / 4] = true;
                } else if g.bare > 0 {
                    bare[x / 4] |= 1 << (4 * (k / width) + x % 4);
                    continue;
                }
            }
            if let Some(f) = field {
                let d = f[(y + k / width) * n + x];
                if d.owner != 0
                    && (d.light | d.edge) != 0
                    && sites[d.owner as usize - 1].levels > level
                {
                    mark(px, d);
                    blocks[x / 4] = true;
                    marked[x / 4] += 1;
                }
            }
        }
        let encoded = bc3_encode(row, width, 4);
        for (k, &use_block) in blocks.iter().enumerate() {
            if !use_block {
                continue;
            }
            // Never disturb an exposed island just to extend a UV gutter.
            if bare[k] != 0 && !actual[k] && marked[k] == 0 {
                continue;
            }
            if protect(
                &stripe[k * 16..k * 16 + 16],
                &encoded[k * 16..k * 16 + 16],
                bare[k],
                boundary,
            ) {
                continue;
            }
            let start = k * 16 + 8;
            let src = &encoded[start..start + 8];
            let dst = &mut stripe[start..start + 8];
            if &*dst != src {
                dst.copy_from_slice(src);
                marker_pixels += marked[k];
                changed += 1;
                if !cloth {
                    body_blocks += 1;
                }
            }
        }
    }
    (changed, body_blocks, marker_pixels)
}

pub(crate) fn paint(
    lib: &mut Library,
    model: u32,
    full: &[Anchor],
    reduced: &[Anchor],
    finish: super::fabric::Finish,
) -> Result<Value> {
    let cast = lib
        .meta
        .metahuman_actor
        .as_ref()
        .context("no fitted marker cast")?;
    let actor = lib.models.get(model as usize).context("no marker actor")?;
    let near = cast.portrait_mesh_for(model).context("no live reduction")?;
    ensure!(
        cast.models.contains(&model)
            && actor.class == eo_agents::CLASS_PERSON
            && cast.actor_bind(model).is_some()
            && actor.joints as usize == LIVE_POSE_JOINTS
            && near != actor.meshes[0],
        "expected two fitted marker tiers"
    );
    let hero = lib
        .meta
        .hero_models
        .iter()
        .find(|h| h.model == model)
        .context("missing hero layer")?;
    let (_, body) = unpack_hd_layer(hero.hd_head_layer);
    ensure!(
        body != u32::MAX
            && !lib
                .meta
                .hero_models
                .iter()
                .any(|h| h.model != model && unpack_hd_layer(h.hd_head_layer).1 == body),
        "absent or shared HD body page"
    );
    let maps = lib
        .hd_heads
        .get(body as usize)
        .context("missing body textures")?;
    let bytes: usize = (0..LEVELS)
        .map(|l| eo_agents::skeleton::bc_level_bytes(0, (SIDE >> l) as u32))
        .sum();
    ensure!(
        maps.body_res == SIDE as u32
            && maps.body_albedo_bc3.len() == bytes
            && maps.body_normal_bc5.len() == bytes,
        "expected the complete 2048px 24b body page"
    );
    let tiers = [
        Tier::read(lib, model, actor.meshes[0])?,
        Tier::read(lib, model, near)?,
    ];
    let mut skipped = Vec::new();
    let mut sites = prepare(&tiers, full, reduced, &mut skipped)?;
    let mut work = 0;
    let (suit, coverage) = clothing(
        &tiers,
        cast.actor_bind(model).context("missing suit bind")?,
        &mut work,
    )?;
    let mut pyramid: Vec<Vec<Dot>> = Vec::new();
    for level in 0..DOT_LEVELS {
        if !sites.iter().any(|s| s.levels > level) {
            break;
        }
        let mut field = if level == 0 {
            stamp(&tiers[0], &mut sites, &mut work)?
        } else {
            reduce(&pyramid[level - 1], level, &mut sites)
        };
        verify(&tiers, &mut sites, &mut field, level, &mut work)?;
        pyramid.push(field);
    }
    let mut accepted = Vec::new();
    for s in &sites {
        let entry = json!({"name":s.name,"joint":s.joint,"page":s.page.name(),
            "source_rest_m":s.rest.to_array(),"lod_delta_mm":s.shift*1000.,
            "centres_px":s.uv.map(|p|p.to_array()),"area_px":s.area,"shared_px":s.both,
            "levels":s.levels,"limit":s.limit});
        if s.levels == 0 {
            skipped.push(entry);
        } else {
            accepted.push(entry);
        }
    }
    let mut mips = Vec::new();
    let mut finish_blocks = 0;
    if !accepted.is_empty() {
        // No writes before both meshes, ownership and footprint checks pass.
        let chain = &mut lib.hd_heads[body as usize].body_albedo_bc3;
        let mut start = 0;
        for level in 0..LEVELS {
            let side = SIDE >> level;
            let len = eo_agents::skeleton::bc_level_bytes(0, side as u32);
            let mut boundary = Boundary::default();
            let (blocks, skin, dots) = layer(
                &mut chain[start..start + len],
                level,
                pyramid.get(level).map(Vec::as_slice),
                &sites,
                suit.get(level).map(Vec::as_slice),
                &mut boundary,
            );
            let treated = finish.apply(&mut chain[start..start + len], side);
            finish_blocks += treated;
            mips.push(
                json!({"roughness_blocks":treated,"size":side,"rgb_blocks_changed":blocks,
                "mixed_blocks":boundary.mixed_blocks,"preserved_blocks":boundary.preserved_blocks,
                "max_bare_srgb_delta":boundary.max_bare_delta,
                "skin_blocks_changed":skin,"marker_texels":dots}),
            );
            start += len;
        }
    }
    Ok(
        json!({"model":model,"body_layer":body,"side":SIDE,"bc3_bytes":bytes,
        "coverage":coverage,"bare_srgb_tolerance":BARE_TOLERANCE,
        "painted":accepted.len(),"sites":accepted,"skipped":skipped,"mips":mips,
        "diameter_mm":2000.*RADIUS,"core_mm":2000.*CORE,
        "max_marker_levels":DOT_LEVELS,"max_site_area_px":MAX_AREA,
        "max_sites":MAX_SITES,"max_lod_delta_mm":12,"min_shared_coverage":0.8,
        "mask_bytes":pyramid.iter().map(|p| std::mem::size_of_val(p.as_slice())).sum::<usize>()
            + suit.iter().map(|p| std::mem::size_of_val(p.as_slice())).sum::<usize>(),
        "max_raster_visits":MAX_VISITS,"raster_visits":work,
        "alpha_and_normals_preserved":finish_blocks==0,"finish":format!("{finish:?}"),
        "roughness_blocks":finish_blocks,"skin_roughness_preserved":true,"normals_preserved":true}),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fitted_planes_expose_hands_and_cover_the_ankle_opening() {
        let limb = Limb {
            joint: J_L_UARM,
            wrist: Vec3::X,
            forearm: -Vec3::X,
            shoulder: Vec3::ZERO,
            upper_arm: Vec3::X,
            hip: Vec3::Y,
            thigh: -Vec3::Y,
            ankle: Vec3::ZERO,
            shin: Vec3::Y,
        };
        let sample = |j: usize, p: Vec3| {
            limb.distance(&AgentVertex {
                pos: p.to_array(),
                joints: [j as u8, 0, 0, 0],
                weights: [255, 0, 0, 0],
                ..Default::default()
            })
        };
        assert!(sample(J_L_FARM, Vec3::X * 0.97).x > 0.);
        assert!(sample(J_L_HAND, Vec3::X * 1.01).x < 0.);
        assert!(sample(J_L_FINGER0, Vec3::X * 0.97).x < 0.);
        assert!(sample(J_NECK, Vec3::Y).max_element() < 0.);
        assert!(sample(J_L_CALF, Vec3::Y * 0.25).y > 0.);
        assert!(sample(J_L_FOOT, Vec3::Y * (-0.02)).y > 0.);
        assert!(sample(J_L_FOOT, Vec3::Y * (-0.05)).y < 0.);
    }

    #[test]
    fn both_lods_protect_bare_skin_and_limit_bc3_bleed() {
        let core = Pattern {
            arm: 15,
            ..Default::default()
        };
        let exposed = Pattern {
            bare: 15,
            ..Default::default()
        };
        assert_eq!(combine(core, core).arm, 255);
        assert_eq!(combine(core, exposed).arm, 0);
        assert_eq!(combine(exposed, core).bare, 255);
        let original = bc3_encode(&[158, 107, 86, 109].repeat(16), 4, 4);
        let dark = bc3_encode(&[18, 20, 26, 109].repeat(16), 4, 4);
        let mut stats = Boundary::default();
        assert!(protect(&original, &dark, 1, &mut stats));
        assert!(!protect(&original, &dark, 0, &mut stats));
        assert_eq!(stats.preserved_blocks, 1);
        let width = cuff_width([Vec2::ZERO, Vec2::X, Vec2::Y], [-0.002, 0.001, -0.002]).unwrap();
        assert!((width - 3.).abs() < 1e-4);
    }

    #[test]
    fn lookup_uses_source_tiles_and_rejects_the_head() {
        assert_eq!(Page::Body.pixel([0, 0]), Vec2::new(0., 512.));
        assert_eq!(Page::Shirt.pixel([0, 0]), Vec2::new(0., 1024.));
        assert_eq!(Page::Shorts.pixel([0, 0]), Vec2::new(1024., 1024.));
        assert!(!Page::Body.accepts(J_HEAD));
        assert!(Page::Body.accepts(J_L_CALF));
        let tri = [Vec2::ZERO, Vec2::X, Vec2::Y];
        assert_eq!(
            weights(Vec2::splat(0.25), tri),
            Some(Vec3::new(0.5, 0.25, 0.25))
        );
        assert!(witness(Vec2::splat(2.), tri).is_none());
    }

    #[test]
    fn colour_only_keeps_all_protected_bytes() {
        let pixels = [160u8, 125, 75, 88].repeat(16 * 16);
        let original = bc3_encode(&pixels, 16, 16);
        let mut bc = original.clone();
        let (changed, skin, dots) = layer(&mut bc, 7, None, &[], None, &mut Boundary::default());
        assert_eq!((changed, skin, dots), (8, 0, 0));
        assert_eq!(bc[..128], original[..128]);
        for i in (0..bc.len()).step_by(16) {
            assert_eq!(bc[i..i + 8], original[i..i + 8]);
        }
        let mut tail = original[..16].to_vec();
        assert_eq!(
            layer(&mut tail, 9, None, &[], None, &mut Boundary::default()),
            (0, 0, 0)
        );
        assert_eq!(tail.as_slice(), &original[..16]);
    }

    #[test]
    fn remote_witness_cuts_only_the_unsafe_mip() {
        let mut v = AgentVertex::default();
        v.tag = eo_agents::tag_with_role(0, 0, M_ROLE_BODY_SKIN);
        v.pos = Vec3::X.to_array();
        let vertices = [v; 3];
        let extra = [[0, 0], [16384, 0], [0, 16384]].map(|hd_uv| HeroVertexExtra {
            attrs: [150, 0, 255, 0x52],
            hd_uv,
            ..Default::default()
        });
        let tiers = [0, 1].map(|_| Tier {
            verts: &vertices,
            extra: &extra,
            indices: &[0, 1, 2],
        });
        let mut sites = [Site {
            name: "test",
            joint: J_L_CALF,
            page: Page::Body,
            rest: Vec3::ZERO,
            normal: Vec3::Z,
            shift: 0.,
            uv: [Vec2::ZERO; 2],
            levels: DOT_LEVELS,
            limit: "level cap",
            area: 0,
            both: 0,
        }];
        let mut field = vec![Dot::default(); 128 * 128];
        field[35 * 128 + 3] = Dot {
            owner: 1,
            light: 255,
            ..Default::default()
        };
        let mut work = 0;
        verify(&tiers, &mut sites, &mut field, 4, &mut work).unwrap();
        assert_eq!(sites[0].levels, 4);
        assert_eq!(sites[0].limit, "remote UV witness");
    }
}
