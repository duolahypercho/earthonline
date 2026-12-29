//! A car file whose materials are not named our way still gets roles and finishes. For each glTF
//! material: a role (`SLOTS`), a finish, a confidence and a one-line reason. In this order: a name
//! of ours (`Role@finish` is a person's own choice); the name rules of `data/vehicle-detect.json`
//! on the material's name, then on its nodes' and meshes'; the glTF factors; the geometry (wheels,
//! panes, what the panes enclose, lamps). Nothing is refused: what stays unknown is a neutral trim
//! (or, one textured material for a whole car, left as authored) with a low confidence, and is
//! listed. Docs/VEHICLE-MATERIALS.md says the same for car makers.
//!
//! The geometry's thresholds are fractions of the car's own box (length L along z, height H,
//! width W), so no unit is assumed. They are our rules of thumb, not measurements (hence the low
//! confidence); a wrong guess is corrected by naming the part.

use super::{Master, SLOTS, blender_slot, coupe_role, has_pigment, registration};
use anyhow::{Context, Result};
use glam::{Mat4, Vec3};
use std::collections::{BTreeMap, HashMap};

/// What a decision rests on; `confidence` follows from it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Evidence {
    Name,
    MaterialWords,
    NodeWords,
    Factors,
    Geometry,
    Unknown,
}

impl Evidence {
    fn confidence(self) -> f32 {
        match self {
            Self::Name => 1.0,
            Self::MaterialWords => 0.85,
            Self::NodeWords => 0.7,
            Self::Factors => 0.6,
            Self::Geometry => 0.4,
            Self::Unknown => 0.2,
        }
    }
}

/// One material of a file and what it was taken to be.
#[derive(Clone, Debug)]
pub struct Part {
    /// The glTF material index; None for primitives that have no material.
    pub material: Option<usize>,
    /// The material's name as the file has it.
    pub name: String,
    /// The role, or a factory surface's name; None keeps the file's own material.
    pub role: Option<&'static str>,
    /// The finish to bind (None for a factory surface or no role).
    pub finish: Option<String>,
    /// Keep the file's own colour (`Role@own`).
    pub own: bool,
    pub evidence: Evidence,
    pub confidence: f32,
    pub reason: String,
    /// Triangle area, as a share of the car's.
    pub share: f32,
    /// The file's base colour factor (linear) and whether it has a colour picture.
    pub base: [f32; 4],
    pub textured: bool,
}

impl Part {
    /// The material name that says this decision (`Role@finish`, `Role@own`), or None.
    pub fn bound_name(&self) -> Option<String> {
        let role = self.role?;
        Some(match (&self.finish, self.own) {
            _ if self.evidence == Evidence::Name => self.name.clone(),
            (_, true) => format!("{role}@own"),
            (Some(f), false) => format!("{role}@{f}"),
            (None, false) => role.to_owned(),
        })
    }
}

/// Who has to fix what is wrong: the car's maker (geometry) or the materials.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Fix {
    Shape,
    Material,
}

#[derive(Clone, Debug, Default)]
pub struct Report {
    pub parts: Vec<Part>,
    pub issues: Vec<(Fix, String)>,
}

impl Report {
    pub fn part(&self, material: Option<usize>) -> Option<&Part> {
        self.parts.iter().find(|p| p.material == material)
    }
}

/// A role of ours, or a factory surface, by its exact name.
fn role_named(name: &str) -> Option<&'static str> {
    SLOTS.iter().map(|s| s.0).chain(registration::FACTORY_SURFACES).find(|r| *r == name)
}

/// A role name (ours, an alias the cook already takes, or a factory surface): what it resolves to.
fn known(raw: &str, workshop: Option<&str>) -> Option<(&'static str, Option<String>)> {
    let (semantic, preset) = match workshop {
        Some(id) => registration::Source::Workshop(id).role(raw),
        None => blender_slot(raw),
    };
    Some((role_named(coupe_role(semantic))?, preset.map(str::to_owned)))
}

/// Whether any material in use has a name the cook does not know.
pub(crate) fn has_foreign_names(doc: &gltf::Document, workshop: Option<&str>) -> bool {
    doc.meshes().flat_map(|m| m.primitives()).any(|p| known(p.material().name().unwrap_or(""), workshop).is_none())
}

/// Lower-case words of a name: split at anything not a letter, and between a small and a capital.
fn words(name: &str) -> Vec<String> {
    let mut out: Vec<String> = vec![];
    let mut word = String::new();
    let mut small = false;
    for c in name.chars() {
        if (!c.is_alphabetic() || (small && c.is_uppercase())) && !word.is_empty() {
            out.push(std::mem::take(&mut word));
        }
        small = c.is_lowercase();
        if c.is_alphabetic() {
            word.extend(c.to_lowercase());
        }
    }
    if !word.is_empty() {
        out.push(word);
    }
    out
}

/// The words and the joins of up to three neighbours (`tail_light` and `taillight` alike), each
/// also without a plural s.
fn terms(name: &str) -> Vec<String> {
    let w = words(name);
    let mut out = vec![];
    for n in 1..=3 {
        for run in w.windows(n) {
            let t = run.concat();
            if t.len() > 3 && t.ends_with('s') && !t.ends_with("ss") {
                out.push(t[..t.len() - 1].to_owned());
            }
            out.push(t);
        }
    }
    out
}

/// `*` any run, `?` one character.
fn glob(pattern: &[u8], name: &[u8]) -> bool {
    match pattern.split_first() {
        None => name.is_empty(),
        Some((b'*', rest)) => (0..=name.len()).any(|i| glob(rest, &name[i..])),
        Some((&c, rest)) => name.split_first().is_some_and(|(&n, tail)| (c == b'?' || c == n) && glob(rest, tail)),
    }
}

/// The name rules (`data/vehicle-detect.json`).
pub const RULES: &str = "eo-agents/data/vehicle-detect.json";

#[derive(serde::Deserialize)]
struct Table {
    rules: Vec<Row>,
}

#[derive(serde::Deserialize)]
struct Row {
    role: String,
    #[serde(default)]
    finish: String,
    #[serde(default)]
    nodes: bool,
    #[serde(default, rename = "match")]
    how: Match,
    patterns: Vec<String>,
}

#[derive(serde::Deserialize, Default, Clone, Copy)]
#[serde(rename_all = "lowercase")]
enum Match {
    #[default]
    Word,
    Exact,
    Wildcard,
}

struct Rule {
    /// A role of ours, or `lamp` / `lens`.
    role: &'static str,
    finish: &'static str,
    nodes: bool,
    how: Match,
    patterns: Vec<String>,
}

fn parse_rules(text: &'static str) -> Result<Vec<Rule>> {
    let table: Table = serde_json::from_str(text).context(RULES)?;
    table
        .rules
        .into_iter()
        .map(|r| {
            let role = ["lamp", "lens"].into_iter().find(|w| *w == r.role).or_else(|| role_named(&r.role)).with_context(|| format!("{RULES}: no role {}", r.role))?;
            anyhow::ensure!(r.finish.is_empty() || super::find(&r.finish).is_some(), "{RULES}: no finish {}", r.finish);
            let patterns = r.patterns.iter().map(|p| p.to_lowercase()).collect();
            Ok(Rule { role, finish: String::leak(r.finish), nodes: r.nodes, how: r.how, patterns })
        })
        .collect()
}

fn rules() -> Result<&'static [Rule]> {
    static R: std::sync::OnceLock<Vec<Rule>> = std::sync::OnceLock::new();
    if let Some(r) = R.get() {
        return Ok(r);
    }
    // the path written out: eo-builtin finds the tables it must carry by it
    let read = eo_data::tables::parsed("eo-agents/data/vehicle-detect.json", parse_rules)?;
    Ok(R.get_or_init(|| read))
}

/// The first rule that takes `name`: (role, finish or "", the pattern). `nodes`: a node's name.
fn by_words(rules: &'static [Rule], name: &str, nodes: bool) -> Option<(&'static str, &'static str, &'static str)> {
    let t = terms(name);
    let whole = name.trim().to_lowercase();
    rules.iter().filter(|r| !nodes || r.nodes).find_map(|r| {
        let hit = r.patterns.iter().find(|p| match r.how {
            Match::Word => t.iter().any(|t| t == *p),
            Match::Exact => whole == **p,
            Match::Wildcard => glob(p.as_bytes(), whole.as_bytes()),
        })?;
        Some((r.role, r.finish, hit.as_str()))
    })
}

/// A connected piece of one material, in the car's frame (+y up, +z nose).
struct Piece {
    material: Option<usize>,
    lo: Vec3,
    hi: Vec3,
    area: f32,
    points: Vec<Vec3>,
    node: String,
}

impl Piece {
    fn mid(&self) -> Vec3 {
        (self.lo + self.hi) * 0.5
    }
}

/// The pieces of every primitive of the default scene (vertices at one place are one vertex), and
/// how many meshes carry more than one material.
fn pieces(doc: &gltf::Document, blob: &[u8]) -> Result<(Vec<Piece>, usize)> {
    let scene = doc.default_scene().or_else(|| doc.scenes().next()).context("no scene")?;
    let mut stack: Vec<_> = scene.nodes().map(|n| (n, Mat4::IDENTITY)).collect();
    let mut prims = vec![];
    let mut several = 0;
    let (mut lo, mut hi) = (Vec3::splat(f32::MAX), Vec3::splat(f32::MIN));
    while let Some((node, parent)) = stack.pop() {
        let world = parent * Mat4::from_cols_array_2d(&node.transform().matrix());
        stack.extend(node.children().map(|c| (c, world)));
        let name = node.name().unwrap_or("");
        let Some(mesh) = node.mesh().filter(|_| !name.starts_with("shadow-proxy")) else { continue };
        let used: std::collections::BTreeSet<_> = mesh.primitives().map(|p| p.material().index()).collect();
        several += usize::from(used.len() > 1);
        for p in mesh.primitives().filter(|p| p.mode() == gltf::mesh::Mode::Triangles) {
            let reader = p.reader(|b| match b.source() {
                gltf::buffer::Source::Bin => Some(blob),
                gltf::buffer::Source::Uri(_) => None,
            });
            let Some(at) = reader.read_positions() else { continue };
            let at: Vec<Vec3> = at.map(|q| world.transform_point3(Vec3::from(q))).collect();
            for q in at.iter().filter(|q| q.is_finite()) {
                lo = lo.min(*q);
                hi = hi.max(*q);
            }
            let ix: Vec<u32> = match reader.read_indices() {
                Some(i) => i.into_u32().collect(),
                None => (0..at.len() as u32).collect(),
            };
            prims.push((p.material().index(), format!("{name} {}", mesh.name().unwrap_or("")), at, ix));
        }
    }
    anyhow::ensure!(lo.x <= hi.x, "no triangles");
    // one ten-thousandth of the car's size
    let step = (hi - lo).max_element().max(1e-6) * 1e-4;
    fn root(up: &mut [u32], mut i: u32) -> u32 {
        while up[i as usize] != i {
            up[i as usize] = up[up[i as usize] as usize];
            i = up[i as usize];
        }
        i
    }
    let mut out = vec![];
    for (material, node, at, ix) in prims {
        let mut ids: HashMap<[i64; 3], u32> = HashMap::new();
        let weld: Vec<u32> = at
            .iter()
            .map(|q| {
                let n = ids.len() as u32;
                *ids.entry((*q / step).round().to_array().map(|v| v as i64)).or_insert(n)
            })
            .collect();
        let mut up: Vec<u32> = (0..ids.len() as u32).collect();
        let tris: Vec<[usize; 3]> = ix.chunks_exact(3).map(|t| [t[0] as usize, t[1] as usize, t[2] as usize]).filter(|t| t.iter().all(|&i| i < at.len())).collect();
        for t in &tris {
            let a = root(&mut up, weld[t[0]]);
            for &i in &t[1..] {
                let b = root(&mut up, weld[i]);
                up[b as usize] = a;
            }
        }
        let mut found: BTreeMap<u32, Piece> = BTreeMap::new();
        for t in &tris {
            let r = root(&mut up, weld[t[0]]);
            let piece = found.entry(r).or_insert_with(|| Piece { material, lo: Vec3::splat(f32::MAX), hi: Vec3::splat(f32::MIN), area: 0.0, points: vec![], node: node.clone() });
            let [a, b, c] = t.map(|i| at[i]);
            piece.area += (b - a).cross(c - a).length() * 0.5;
            for q in [a, b, c] {
                piece.lo = piece.lo.min(q);
                piece.hi = piece.hi.max(q);
                piece.points.push(q);
            }
        }
        out.extend(found.into_values());
    }
    Ok((out, several))
}

/// The car's box.
#[derive(Clone, Copy)]
struct Frame {
    lo: Vec3,
    hi: Vec3,
}

impl Frame {
    fn of<'a>(p: impl Iterator<Item = &'a Piece>) -> Self {
        let (lo, hi) = p.fold((Vec3::splat(f32::MAX), Vec3::splat(f32::MIN)), |(a, b), p| (a.min(p.lo), b.max(p.hi)));
        Self { lo, hi }
    }
    fn size(&self) -> Vec3 {
        (self.hi - self.lo).max(Vec3::splat(1e-6))
    }
    fn mid(&self) -> Vec3 {
        (self.lo + self.hi) * 0.5
    }
    /// Height as a share of H, from the lowest point.
    fn up(&self, y: f32) -> f32 {
        (y - self.lo.y) / self.size().y
    }
}

/// Every point of every piece through `turn` (a rotation by quarter turns about y).
fn turned(all: &mut [Piece], turn: impl Fn(Vec3) -> Vec3) {
    for piece in all {
        let (a, b) = (turn(piece.lo), turn(piece.hi));
        (piece.lo, piece.hi) = (a.min(b), a.max(b));
        piece.points.iter_mut().for_each(|p| *p = turn(*p));
    }
}

/// A wheel: its centre, its radius and its half width.
#[derive(Clone, Copy)]
struct Wheel {
    at: Vec3,
    r: f32,
    half: f32,
}

/// Round pieces, low, out at the sides, towards the ends: the largest of each corner.
fn wheels(all: &[Piece], f: Frame) -> Vec<Wheel> {
    let (size, mid) = (f.size(), f.mid());
    let mut corner: [Option<Wheel>; 4] = [None; 4];
    for p in all {
        let d = p.hi - p.lo;
        let dia = (d.y + d.z) * 0.5;
        let at = p.mid();
        // tyre diameters from 0.07 (a long bus) to 0.3 (a small car) of the length
        if !(0.07 * size.z..0.32 * size.z).contains(&dia)
            || (d.y - d.z).abs() > 0.2 * dia
            || d.x > 1.1 * dia
            || f.up(p.lo.y) > 0.08
            || (at.x - mid.x).abs() < 0.2 * size.x
            || (at.z - mid.z).abs() < 0.12 * size.z
        {
            continue;
        }
        let i = usize::from(at.x > mid.x) + 2 * usize::from(at.z > mid.z);
        if corner[i].is_none_or(|w| w.r < dia * 0.5) {
            corner[i] = Some(Wheel { at, r: dia * 0.5, half: d.x * 0.5 });
        }
    }
    corner.into_iter().flatten().collect()
}

fn wheel_of(p: &Piece, wheels: &[Wheel]) -> Option<Wheel> {
    wheels.iter().copied().find(|w| {
        let reach = w.r * 1.08;
        [p.lo.y, p.hi.y].iter().all(|y| (y - w.at.y).abs() <= reach)
            && [p.lo.z, p.hi.z].iter().all(|z| (z - w.at.z).abs() <= reach)
            && (p.mid().x - w.at.x).abs() <= w.half + w.r * 0.35
    })
}

/// The glTF factors of one material.
#[derive(Clone, Copy)]
struct Factors {
    base: [f32; 4],
    textured: bool,
    metallic: f32,
    roughness: f32,
    glow: Vec3,
    clear: bool,
    clearcoat: bool,
}

impl Factors {
    fn of(m: Option<gltf::Material>) -> Self {
        let Some(m) = m else {
            return Self { base: [0.5, 0.5, 0.5, 1.0], textured: false, metallic: 0.0, roughness: 0.6, glow: Vec3::ZERO, clear: false, clearcoat: false };
        };
        let pbr = m.pbr_metallic_roughness();
        let ext = eo_assets::material_extensions::MaterialExtensions::read(&m);
        let base = pbr.base_color_factor();
        let clearcoat = m.extension_value("KHR_materials_clearcoat").and_then(|v| v.get("clearcoatFactor")?.as_f64()).is_some_and(|c| c > 0.5);
        // glTF's defaults (white, fully metal, fully rough) are a material nobody set up, not metal
        let untouched = base == [1.0; 4] && pbr.metallic_factor() == 1.0 && pbr.roughness_factor() == 1.0 && pbr.metallic_roughness_texture().is_none();
        Self {
            base,
            textured: pbr.base_color_texture().is_some(),
            metallic: if untouched { 0.0 } else { pbr.metallic_factor() },
            roughness: pbr.roughness_factor(),
            glow: Vec3::from(m.emissive_factor()) * m.emissive_strength().unwrap_or(1.0),
            clear: ext.optics[1] > 0.1 || (m.alpha_mode() == gltf::material::AlphaMode::Blend && base[3] < 0.9),
            clearcoat,
        }
    }
    fn light(&self) -> f32 {
        0.2126 * self.base[0] + 0.7152 * self.base[1] + 0.0722 * self.base[2]
    }
    /// White or Blender's unset 0.8 grey: no colour was chosen.
    fn unset(&self) -> bool {
        !self.textured && self.base[..3].iter().all(|&c| c > 0.75)
    }
    /// The lamp's colour, from its glow if it has one.
    fn lamp_colour(&self) -> &'static str {
        let [r, g, b] = if self.glow.max_element() > 0.05 { self.glow.to_array() } else { [self.base[0], self.base[1], self.base[2]] };
        if r > 0.08 && r > 3.0 * g && r > 3.0 * b {
            "red"
        } else if r > 0.2 && g > 0.12 * r && g < 0.7 * r && b < 0.3 * r {
            "amber"
        } else {
            "clear"
        }
    }
}

/// What one material covers, over its pieces.
#[derive(Default)]
struct Cover {
    area: f32,
    wheel: f32,
    inside: f32,
    /// Area-weighted centre.
    at: Vec3,
    lo: Option<(Vec3, Vec3)>,
    /// Its points' least and greatest distance from their wheel's axle, in radii.
    radial: Option<(f32, f32)>,
}

impl Cover {
    fn share_in_wheels(&self) -> f32 {
        self.wheel / self.area.max(1e-9)
    }
}

/// A lamp by colour and place: (role, finish). `end`: above 0 the nose, below the tail.
fn lamp(f: &Factors, end: f32, lens: bool) -> (&'static str, &'static str) {
    match (f.lamp_colour(), lens) {
        ("red", true) => ("VehicleTaillampLens", ""),
        ("red", false) => ("VehicleTaillamp", ""),
        ("amber", true) => ("VehicleIndicatorLens", "amber-lens"),
        ("amber", false) => ("VehicleIndicator", ""),
        (_, true) if end < 0.0 => ("VehicleReverseLens", ""),
        (_, true) => ("VehicleHeadlampLens", ""),
        (_, false) if end < 0.0 => ("VehicleReverse", ""),
        (_, false) => ("VehicleHeadlamp", ""),
    }
}

const GLASS: [&str; 4] = ["VehicleGlass", "VehicleGlassTint", "VehicleWindshield", "VehicleWindshieldInner"];

/// A windscreen is a pane across most of the width, forward of the middle.
fn pane(c: &Cover, f: Frame) -> &'static str {
    let Some((lo, hi)) = c.lo else { return "VehicleGlass" };
    if c.at.z - f.mid().z > 0.05 * f.size().z && hi.x - lo.x > 0.55 * f.size().x && hi.z - lo.z < 0.3 * f.size().z {
        "VehicleWindshield"
    } else {
        "VehicleGlass"
    }
}

/// Detect from a whole GLB.
pub fn detect_glb(bytes: &[u8]) -> Result<Report> {
    let g = eo_assets::material_extensions::parse_glb(bytes).map_err(|e| anyhow::anyhow!("glTF parse: {e}"))?;
    detect(&g.document, g.blob.as_deref().unwrap_or_default(), None)
}

/// Every material in use. `workshop`: the workshop car's id, whose own aliases are names of ours.
pub fn detect(doc: &gltf::Document, blob: &[u8], workshop: Option<&str>) -> Result<Report> {
    let rules = rules()?;
    let (mut all, several) = pieces(doc, blob)?;
    // the car's length lies along z
    let raw = Frame::of(all.iter()).size();
    if raw.x > raw.z {
        turned(&mut all, |p| Vec3::new(-p.z, p.y, p.x));
    }
    let mats: Vec<gltf::Material> = doc.materials().collect();
    let name_of = |k: Option<usize>| k.and_then(|i| mats[i].name()).unwrap_or("").to_owned();
    // Which end is the nose: names that say front or rear outvote glTF's +z.
    let mid_z = Frame::of(all.iter()).mid().z;
    let nose: f32 = all
        .iter()
        .map(|p| {
            let name = name_of(p.material);
            let end = match known(&name, workshop).map(|r| r.0).or_else(|| by_words(rules, &name, false).map(|r| r.0)) {
                Some("VehicleHeadlamp" | "VehicleHeadlampLens" | "VehicleWindshield") => 1.0,
                Some("VehicleTaillamp" | "VehicleTaillampLens" | "VehicleBrakeLamp") => -1.0,
                _ => 0.0,
            };
            end * (p.mid().z - mid_z).signum() * p.area
        })
        .sum();
    if nose < 0.0 {
        turned(&mut all, |p| Vec3::new(-p.x, p.y, -p.z));
    }
    let frame = Frame::of(all.iter());
    let (size, mid) = (frame.size(), frame.mid());
    let found = wheels(&all, frame);
    // three corners are enough to trust them
    let found = if found.len() >= 3 { found } else { vec![] };

    let mut keys: Vec<Option<usize>> = all.iter().map(|p| p.material).collect();
    keys.sort();
    keys.dedup();
    let total: f32 = all.iter().map(|p| p.area).sum::<f32>().max(1e-9);
    let factors: BTreeMap<_, _> = keys.iter().map(|&k| (k, Factors::of(k.and_then(|i| mats.get(i).cloned())))).collect();
    let mut cover: BTreeMap<Option<usize>, Cover> = BTreeMap::new();
    for p in &all {
        let c = cover.entry(p.material).or_default();
        c.area += p.area;
        c.at += p.mid() * p.area;
        c.lo = Some(c.lo.map_or((p.lo, p.hi), |(a, b)| (a.min(p.lo), b.max(p.hi))));
        if let Some(w) = wheel_of(p, &found) {
            c.wheel += p.area;
            for q in &p.points {
                let d = ((q.y - w.at.y).hypot(q.z - w.at.z)) / w.r;
                let (a, b) = c.radial.unwrap_or((d, d));
                c.radial = Some((a.min(d), b.max(d)));
            }
        }
    }
    cover.values_mut().for_each(|c| c.at /= c.area.max(1e-9));

    // First pass: names, words and clear materials, which place the panes.
    let mut said: BTreeMap<Option<usize>, (&'static str, String, Evidence, String)> = BTreeMap::new();
    for (&k, c) in &cover {
        let name = name_of(k);
        let f = factors[&k];
        let end = (c.at.z - mid.z) / size.z;
        if let Some((role, preset)) = known(&name, workshop) {
            said.insert(k, (role, preset.unwrap_or_default(), Evidence::Name, "a name of ours".into()));
            continue;
        }
        let in_wheels = c.share_in_wheels() > 0.8;
        let resolve = |role: &'static str, finish: &'static str| -> (&'static str, &'static str) {
            match role {
                "lens" => lamp(&f, end, true),
                "lamp" => lamp(&f, end, f.clear),
                // "glass" small at an end is a lamp's cover, else a pane
                "VehicleGlass" if c.area < 0.03 * total && end.abs() > 0.38 => lamp(&f, end, true),
                "VehicleGlass" => (pane(c, frame), ""),
                // rubber on a wheel is the tyre, elsewhere a seal
                "VehicleRubberSeal" if in_wheels => ("VehicleTyre", ""),
                // "paint" or "body" on a wheel is the rim
                "VehiclePaint" if in_wheels => ("VehicleAlloy", ""),
                _ => (role, finish),
            }
        };
        if let Some((role, finish, word)) = by_words(rules, &name, false) {
            let (role, finish) = resolve(role, finish);
            said.insert(k, (role, finish.into(), Evidence::MaterialWords, format!("its name says \"{word}\"")));
            continue;
        }
        // the nodes and meshes that carry it, by the area that agrees
        let mut votes: BTreeMap<(&str, &str, &str), f32> = BTreeMap::new();
        for p in all.iter().filter(|p| p.material == k) {
            // exporters write the material's name into the node's (Sketchfab): only the rest counts
            let node = if name.is_empty() { p.node.clone() } else { p.node.replace(&name, " ") };
            if let Some(v) = by_words(rules, &node, true) {
                *votes.entry(v).or_default() += p.area;
            }
        }
        if let Some(((role, finish, word), _)) = votes.into_iter().max_by(|a, b| a.1.total_cmp(&b.1)).filter(|v| v.1 > 0.6 * c.area) {
            let (role, finish) = resolve(role, finish);
            said.insert(k, (role, finish.into(), Evidence::NodeWords, format!("its parts are named \"{word}\"")));
            continue;
        }
        if f.clear {
            let small_at_end = c.area < 0.03 * total && end.abs() > 0.38;
            let (role, finish) = if small_at_end { lamp(&f, end, true) } else { (pane(c, frame), "") };
            said.insert(k, (role, finish.into(), Evidence::Factors, format!("see-through ({})", if small_at_end { "small, at an end" } else { "a pane" })));
        }
    }

    // The cabin: what the panes enclose.
    let panes = all.iter().filter(|p| said.get(&p.material).is_some_and(|s| GLASS.contains(&s.0)) && frame.up(p.lo.y) > 0.3);
    let cabin = panes.fold(None::<(Vec3, Vec3)>, |a, p| Some(a.map_or((p.lo, p.hi), |(a, b)| (a.min(p.lo), b.max(p.hi)))));
    let (glass_lo, glass_hi) = cabin.unwrap_or((
        Vec3::new(frame.lo.x, frame.lo.y + 0.55 * size.y, mid.z - 0.25 * size.z),
        Vec3::new(frame.hi.x, frame.lo.y + 0.95 * size.y, mid.z + 0.2 * size.z),
    ));
    for p in &all {
        if wheel_of(p, &found).is_none()
            && (p.lo.x - mid.x).abs().max((p.hi.x - mid.x).abs()) < 0.44 * size.x
            && (glass_lo.z - 0.02 * size.z..=glass_hi.z + 0.02 * size.z).contains(&p.mid().z)
            && p.hi.z - p.lo.z < (glass_hi.z - glass_lo.z) * 1.1
            && frame.up(p.lo.y) > 0.12
            && p.hi.y <= glass_hi.y + 0.01 * size.y
        {
            cover.get_mut(&p.material).expect("covered").inside += p.area;
        }
    }

    // Second pass: what is left, by factors and place.
    let body_area = |k: &Option<usize>| cover[k].area - cover[k].wheel - cover[k].inside;
    let has_paint = said.values().any(|s| s.0 == "VehiclePaint");
    // the largest outer surface that is not yet anything, and is neither metal nor near black
    let paint = keys
        .iter()
        .copied()
        .filter(|k| !has_paint && !said.contains_key(k) && cover[k].share_in_wheels() <= 0.1)
        .filter(|k| factors[k].textured || factors[k].clearcoat || (factors[k].light() > 0.02 && factors[k].metallic < 0.95))
        .max_by(|a, b| {
            let score = |k: &Option<usize>| body_area(k) * if factors[k].clearcoat { 2.0 } else { 1.0 };
            score(a).total_cmp(&score(b))
        })
        .filter(|k| body_area(k) > 0.15 * total);
    let lone = keys.len() == 1;
    let mut report = Report::default();
    for &k in &keys {
        let c = &cover[&k];
        let f = factors[&k];
        let (role, asked, evidence, reason) = if let Some(s) = said.remove(&k) {
            (Some(s.0), s.1, s.2, s.3)
        } else {
            let end = (c.at.z - mid.z) / size.z;
            let (lo, hi) = c.lo.expect("covered");
            let tell = |role: &'static str, how: Evidence, why: &str| (Some(role), String::new(), how, why.to_owned());
            let wheel_share = c.share_in_wheels();
            if lone {
                if f.textured {
                    (None, String::new(), Evidence::Unknown, "one textured material for the whole car: left as authored".to_owned())
                } else {
                    tell("VehiclePaint", Evidence::Unknown, "one material for the whole car: painted")
                }
            } else if wheel_share > 0.8 {
                let (inner, outer) = c.radial.unwrap_or((0.0, 1.0));
                // nothing else in the wheels: tyre and rim are one material
                let others = keys.iter().any(|o| *o != k && cover[o].share_in_wheels() > 0.8);
                if outer > 0.9 && inner < 0.4 && !others {
                    tell("VehicleTrimBlack", Evidence::Unknown, "one material for tyre and rim: not guessed")
                } else if outer > 0.9 && f.metallic < 0.5 && (f.light() < 0.2 || f.unset()) {
                    tell("VehicleTyre", Evidence::Geometry, "the outer ring of a wheel, not metal")
                } else if f.metallic > 0.5 || f.light() > 0.2 {
                    tell(if f.light() > 0.1 { "VehicleAlloy" } else { "VehicleAlloyDark" }, Evidence::Geometry, "metal inside a wheel")
                } else {
                    tell("VehicleWheelSteel", Evidence::Geometry, "dark, inside a wheel")
                }
            } else if wheel_share > 0.1 {
                tell("VehicleTrimBlack", Evidence::Unknown, "one material on wheels and body: not guessed")
            } else if f.glow.max_element() > 0.05 {
                if c.inside > 0.5 * c.area {
                    tell("VehicleScreen", Evidence::Factors, "it glows, in the cabin")
                } else {
                    let (role, finish) = lamp(&f, end, false);
                    (Some(role), finish.to_owned(), Evidence::Factors, format!("it glows {} at the {}", f.lamp_colour(), if end < 0.0 { "rear" } else { "front" }))
                }
            } else if c.inside > 0.8 * c.area {
                if frame.up(hi.y) < frame.up(glass_lo.y) && frame.up(lo.y) < 0.3 && hi.y - lo.y < 0.12 * size.y {
                    tell("VehicleFloor", Evidence::Geometry, "flat and lowest in the cabin")
                } else if lo.y > glass_hi.y - 0.14 * size.y {
                    tell("VehicleHeadliner", Evidence::Geometry, "just under the roof, inside")
                } else if c.at.z > glass_hi.z - 0.3 * (glass_hi.z - glass_lo.z) {
                    tell("VehicleInterior", Evidence::Geometry, "at the front of the cabin (dash)")
                } else if f.roughness > 0.75 {
                    tell("VehicleSeatFabric", Evidence::Geometry, "inside the cabin, rough (seats)")
                } else {
                    tell("VehicleInterior", Evidence::Geometry, "enclosed by the panes")
                }
            } else if cabin.is_none() && f.roughness < 0.15 && f.metallic < 0.5 && f.light() < 0.08 && frame.up(lo.y) > 0.5 {
                tell(pane(c, frame), Evidence::Geometry, "dark, smooth and high up: panes")
            } else if c.area < 0.03 * total && end.abs() > 0.4 && (0.2..0.7).contains(&frame.up(c.at.y)) && (f.lamp_colour() == "red" || (f.light() > 0.4 && f.roughness < 0.2 && f.metallic < 0.5)) {
                let (role, finish) = lamp(&f, end, false);
                (Some(role), finish.to_owned(), Evidence::Geometry, format!("small, {} at the {}", f.lamp_colour(), if end < 0.0 { "rear" } else { "front" }))
            } else if paint == Some(k) {
                tell("VehiclePaint", Evidence::Geometry, "the largest outer surface")
            } else if f.metallic > 0.5 {
                tell(if f.roughness < 0.2 { "VehicleChrome" } else { "VehicleSteel" }, Evidence::Factors, "metallic")
            } else if f.clearcoat {
                tell("VehiclePaint", Evidence::Factors, "has a clear coat")
            } else if frame.up(hi.y) < 0.28 {
                tell("VehicleUnderbody", Evidence::Geometry, "under the floor line")
            } else if f.light() < 0.05 && !f.textured {
                tell("VehicleTrimBlack", Evidence::Factors, "near black, not metal")
            } else {
                tell("VehicleTrimSatin", Evidence::Unknown, "nothing says what it is: neutral trim")
            }
        };
        let (finish, own) = finish_of(role, &asked, evidence, &f);
        report.parts.push(Part {
            material: k,
            name: name_of(k),
            role,
            finish,
            own,
            evidence,
            confidence: evidence.confidence(),
            reason,
            share: c.area / total,
            base: f.base,
            textured: f.textured,
        });
    }
    issues(&mut report, &cover, &found, cabin.is_some(), several, doc);
    Ok(report)
}

/// The finish to bind, and whether the file's own colour is kept.
fn finish_of(role: Option<&'static str>, asked: &str, evidence: Evidence, f: &Factors) -> (Option<String>, bool) {
    let Some((role, standard)) = role.and_then(|r| SLOTS.iter().find(|s| s.0 == r)).copied() else {
        return (None, false);
    };
    if asked == super::OWN_COLOUR {
        return (Some(standard.to_owned()), true);
    }
    // a finish of another family than the role's is not bound
    let fits = evidence == Evidence::Name || super::Bindings::default().assign(&format!("{role}={asked}")).is_ok();
    let finish = if asked.is_empty() || !fits { standard } else { asked };
    let pigment = super::find(standard).is_some_and(|p| has_pigment(p.master));
    // a colour the maker chose stays; white by default does not count, and rubber is black anyway
    let chosen = f.textured || !f.unset();
    let own = evidence != Evidence::Name && asked.is_empty() && pigment && chosen && role != "VehicleTyre";
    (Some(finish.to_owned()), own)
}

/// Trim and cabin parts, whose colour a car's maker picks.
fn trim(role: &str) -> bool {
    // (a roof lining is light on purpose)
    role.contains("Trim") || matches!(role, "VehicleInterior" | "VehicleInteriorTrim" | "VehicleLeather" | "VehicleSeatFabric" | "VehicleSeatInsert" | "VehicleFloor" | "VehicleRubberSeal")
}

fn issues(report: &mut Report, cover: &BTreeMap<Option<usize>, Cover>, wheels: &[Wheel], panes: bool, several: usize, doc: &gltf::Document) {
    use Fix::{Material, Shape};
    let mut out: Vec<(Fix, String)> = vec![];
    let has = |f: &dyn Fn(&str) -> bool| report.parts.iter().any(|p| p.role.is_some_and(f));
    let named = |n: &str| doc.nodes().any(|d| d.name() == Some(n));
    if !["Wheel_FL", "Wheel_FR", "Wheel_RL", "Wheel_RR"].iter().all(|w| named(w)) {
        out.push((Shape, format!("no Wheel_FL/FR/RL/RR nodes, so the wheels do not turn or steer ({} of 4 found by shape)", wheels.len())));
    }
    if !has(&|r| GLASS.contains(&r)) && !panes {
        out.push((Shape, "no glass".into()));
    }
    if !has(&|r| matches!(r, "VehicleInterior" | "VehicleLeather" | "VehicleSeatFabric" | "VehicleSeatPerforated" | "VehicleFloor" | "VehicleSuede")) {
        out.push((Shape, "no interior".into()));
    }
    if !has(&|r| r == "VehiclePaint" || r.starts_with("VehicleLiveryBody")) {
        out.push((Shape, "no painted body (VehiclePaint)".into()));
    }
    if !has(&|r| r == "VehicleTyre") {
        out.push((Shape, "no tyre (VehicleTyre)".into()));
    }
    for (word, what) in [("Headlamp", "headlamp"), ("Taillamp", "tail lamp")] {
        if !has(&|r| r.contains(word)) {
            out.push((Shape, format!("no {what}")));
        }
    }
    if several > 0 {
        out.push((Shape, format!("{several} meshes carry more than one material")));
    }
    if report.parts.len() == 1 {
        out.push((Shape, "the whole car is one material: split it by part".into()));
    }
    for p in &report.parts {
        let label = if p.name.is_empty() { "<no material>" } else { &p.name };
        let shared = cover[&p.material].share_in_wheels();
        // (in a file named our way a trim on wheels and body is meant)
        if p.evidence != Evidence::Name && (0.1..=0.8).contains(&shared) && !matches!(p.role, Some("VehicleBrakeDisc" | "VehicleCaliper")) {
            out.push((Shape, format!("{label}: one material on wheels ({:.0} %) and body", shared * 100.0)));
        }
        if p.material.is_none() {
            out.push((Shape, "some primitives have no material".into()));
        }
        if p.evidence == Evidence::Unknown {
            out.push((Material, format!("{label}: not matched ({})", p.reason)));
        }
        let Some(role) = p.role else { continue };
        let finish = p.finish.as_deref().and_then(super::find);
        match (&p.finish, finish) {
            (Some(f), None) => out.push((Material, format!("{label}: no finish called {f}"))),
            _ => {}
        }
        // the colour drawn: the file's own, or the finish's
        let drawn = if p.own {
            (!p.textured).then(|| [p.base[0], p.base[1], p.base[2]])
        } else {
            finish.filter(|f| f.master != Master::Paint).map(|f| crate::hex_linear(f.color))
        };
        // white or cream: light (linear 0.45 is sRGB 180), and red no weaker than blue
        if trim(role) && drawn.is_some_and(|c| c[0] > 0.45 && c[1] > 0.4 && c[0] >= c[2]) {
            out.push((Material, format!("{label}: {role} is white or cream, probably unset")));
        }
    }
    out.dedup();
    report.issues = out;
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    /// A GLB of boxes: (node name, material, centre, size) in metres, +z the nose.
    fn car(materials: serde_json::Value, boxes: &[(&str, usize, [f32; 3], [f32; 3])]) -> Vec<u8> {
        let (mut bin, mut views, mut accessors, mut meshes, mut nodes) = (vec![], vec![], vec![], vec![], vec![]);
        for (i, (name, material, at, size)) in boxes.iter().enumerate() {
            let p: Vec<[f32; 3]> = (0..8).map(|k| std::array::from_fn(|a| at[a] + size[a] * if k >> a & 1 == 1 { 0.5 } else { -0.5 })).collect();
            #[rustfmt::skip]
            let ix: [u32; 36] = [0,2,1,1,2,3, 4,5,6,5,7,6, 0,1,4,1,5,4, 2,6,3,3,6,7, 0,4,2,2,4,6, 1,3,5,3,7,5];
            for (bytes, count, kind, ty) in [(bytemuck::cast_slice::<_, u8>(&p), 8, 5126, "VEC3"), (bytemuck::cast_slice::<_, u8>(&ix), 36, 5125, "SCALAR")] {
                views.push(json!({"buffer":0,"byteOffset":bin.len(),"byteLength":bytes.len()}));
                let mut a = json!({"bufferView":views.len()-1,"componentType":kind,"count":count,"type":ty});
                if ty == "VEC3" {
                    a["min"] = json!([at[0]-size[0]*0.5, at[1]-size[1]*0.5, at[2]-size[2]*0.5]);
                    a["max"] = json!([at[0]+size[0]*0.5, at[1]+size[1]*0.5, at[2]+size[2]*0.5]);
                }
                accessors.push(a);
                bin.extend_from_slice(bytes);
            }
            meshes.push(json!({"primitives":[{"attributes":{"POSITION":2*i},"indices":2*i+1,"material":material}]}));
            nodes.push(json!({"mesh":i,"name":name}));
        }
        let mut doc = json!({"asset":{"version":"2.0"},"scenes":[{"nodes":(0..boxes.len()).collect::<Vec<_>>()}],
            "nodes":nodes,"meshes":meshes,"accessors":accessors,"bufferViews":views,
            "buffers":[{"byteLength":bin.len()}],"materials":materials})
        .to_string()
        .into_bytes();
        while doc.len() % 4 != 0 {
            doc.push(b' ');
        }
        let mut glb = b"glTF".to_vec();
        for v in [2u32, (28 + doc.len() + bin.len()) as u32, doc.len() as u32, 0x4E4F534A] {
            glb.extend_from_slice(&v.to_le_bytes());
        }
        glb.extend_from_slice(&doc);
        glb.extend_from_slice(&(bin.len() as u32).to_le_bytes());
        glb.extend_from_slice(&0x004E4942u32.to_le_bytes());
        glb.extend_from_slice(&bin);
        glb
    }

    type Boxes = Vec<(&'static str, usize, [f32; 3], [f32; 3])>;

    /// A sedan of boxes. Materials: 0 body, 1 tyre, 2 rim, 3 windscreen, 4 side glass,
    /// 5 seats, 6 head lamp, 7 tail lamp, 8 floor.
    fn sedan() -> Boxes {
        let mut b: Boxes = vec![
            ("Object", 0, [0.0, 0.62, 0.0], [1.8, 0.5, 4.5]),
            ("Object", 0, [0.0, 1.43, -0.2], [1.5, 0.06, 1.8]),
            ("Object", 3, [0.0, 1.15, 0.85], [1.5, 0.45, 0.1]),
            ("Object", 4, [0.8, 1.15, -0.2], [0.02, 0.4, 1.8]),
            ("Object", 4, [-0.8, 1.15, -0.2], [0.02, 0.4, 1.8]),
            ("Object", 5, [0.4, 0.9, -0.1], [0.5, 0.6, 0.5]),
            ("Object", 5, [-0.4, 0.9, -0.1], [0.5, 0.6, 0.5]),
            ("Object", 8, [0.0, 0.42, -0.1], [1.4, 0.03, 1.6]),
        ];
        for x in [-0.8, 0.8] {
            b.push(("Object", 6, [x * 0.8, 0.7, 2.27], [0.3, 0.14, 0.05]));
            b.push(("Object", 7, [x * 0.8, 0.75, -2.27], [0.3, 0.14, 0.05]));
            for z in [-1.4, 1.4] {
                b.push(("Object", 1, [x, 0.33, z], [0.22, 0.66, 0.66]));
                b.push(("Object", 2, [x * 1.02, 0.33, z], [0.2, 0.4, 0.4]));
            }
        }
        b
    }

    fn roles(r: &Report) -> Vec<&'static str> {
        r.parts.iter().map(|p| p.role.unwrap_or("-")).collect()
    }

    #[test]
    fn detect_foreign_words_as_exporters_write_them() {
        let rules = rules().unwrap();
        for (name, role) in [
            ("carpaint", "VehiclePaint"), ("Body_Paint.001", "VehiclePaint"), ("glass_front", "VehicleWindshield"), ("WindScreen", "VehicleWindshield"),
            ("tire", "VehicleTyre"), ("Tires_Rubber", "VehicleTyre"), ("rim", "VehicleAlloy"), ("Chrome-2", "VehicleChrome"), ("interior_leather", "VehicleLeather"),
            ("DashBoard", "VehicleInterior"), ("plastic_black", "VehicleTrimBlack"), ("headlight_lens", "VehicleHeadlampLens"), ("Tail_Lights", "VehicleTaillamp"),
            ("SteeringWheel", "VehicleLeather"), ("markerlamp", "VehicleDRL"), ("cabglass", "VehicleGlass"), ("seatframe", "VehicleMetalDark"), ("wheelarch_plastic", "VehicleUnderbody"), ("M_Seats_Fabric", "VehicleSeatFabric"), ("brake_disc", "VehicleBrakeDisc"),
        ] {
            assert_eq!(by_words(rules, name, false).map(|r| r.0), Some(role), "{name}");
        }
        for name in ["Material.001", "tripo_material_7f3a", "0134_DimGray", "Color_M05", "edge_color000255", "primer"] {
            assert_eq!(by_words(rules, name, false), None, "{name}");
        }
        assert!(glob(b"mat_*_body?", b"mat_07_body1") && !glob(b"mat_*", b"a_mat_"));
    }

    #[test]
    fn detect_a_car_by_its_shape_alone() {
        let m = json!([
            {"name":"Material.001","pbrMetallicRoughness":{"baseColorFactor":[0.02,0.1,0.4,1],"metallicFactor":0.3,"roughnessFactor":0.3}},
            {"name":"Material.002","pbrMetallicRoughness":{"baseColorFactor":[0.01,0.01,0.01,1],"metallicFactor":0,"roughnessFactor":0.9}},
            {"name":"Material.003","pbrMetallicRoughness":{"baseColorFactor":[0.5,0.5,0.52,1],"metallicFactor":1,"roughnessFactor":0.3}},
            {"name":"Material.004","alphaMode":"BLEND","pbrMetallicRoughness":{"baseColorFactor":[0.1,0.1,0.1,0.3]}},
            {"name":"Material.005","alphaMode":"BLEND","pbrMetallicRoughness":{"baseColorFactor":[0.1,0.1,0.1,0.5]}},
            {"name":"Material.006","pbrMetallicRoughness":{"baseColorFactor":[0.1,0.05,0.02,1],"metallicFactor":0,"roughnessFactor":0.8}},
            {"name":"Material.007","emissiveFactor":[1,1,0.9]},
            {"name":"Material.008","emissiveFactor":[1,0,0]},
            {"name":"Material.009","pbrMetallicRoughness":{"baseColorFactor":[0.03,0.03,0.03,1],"metallicFactor":0,"roughnessFactor":0.9}}
        ]);
        let r = detect_glb(&car(m, &sedan())).unwrap();
        assert_eq!(roles(&r), ["VehiclePaint", "VehicleTyre", "VehicleAlloy", "VehicleWindshield", "VehicleGlass", "VehicleSeatFabric", "VehicleHeadlamp", "VehicleTaillamp", "VehicleFloor"], "{:#?}", r.parts);
        assert_eq!(r.parts[5].bound_name().unwrap(), "VehicleSeatFabric@own");
        assert!(r.issues.iter().all(|i| i.1 != "no interior" && i.1 != "no glass"), "{:?}", r.issues);
    }

    #[test]
    fn detect_says_when_it_cannot_know() {
        // one material for everything: painted if plain
        let all: Boxes = sedan().into_iter().map(|mut b| { b.1 = 0; b }).collect();
        let r = detect_glb(&car(json!([{"name":"tripo_material"}]), &all)).unwrap();
        assert_eq!(roles(&r), ["VehiclePaint"]);
        assert!(r.parts[0].confidence < 0.3 && r.issues.iter().any(|i| i.1.contains("one material")), "{:?}", r.issues);
        // one material for the tyres and the body
        let mixed: Boxes = sedan().into_iter().map(|mut b| { b.1 = usize::from(b.1 > 1); b }).collect();
        let two = json!([{"name":"a","pbrMetallicRoughness":{"baseColorFactor":[0.02,0.02,0.02,1],"metallicFactor":0}},{"name":"b"}]);
        let r = detect_glb(&car(two, &mixed)).unwrap();
        assert!(r.issues.iter().any(|i| i.1.starts_with("a: one material on wheels") || i.1.starts_with("a: not matched")), "{:?} {:?}", r.parts, r.issues);
    }

    /// Every car in the repository keeps what its names say, so the cook never guesses for them.
    #[test]
    fn detect_leaves_our_named_cars_alone() {
        let root = eo_data::DataPaths::discover().unwrap().repo_root.join("public/assets/vehicles");
        let mut checked = 0;
        for set in std::fs::read_dir(root).unwrap().flatten().filter(|e| e.path().is_dir()) {
            for path in std::fs::read_dir(set.path()).unwrap().flatten().map(|e| e.path()).filter(|p| p.extension().is_some_and(|e| e == "glb")) {
                let g = eo_assets::material_extensions::parse_glb(&std::fs::read(&path).unwrap()).unwrap();
                assert!(!has_foreign_names(&g.document, None), "{}", path.display());
                checked += 1;
            }
        }
        assert!(checked > 0);
    }
}
