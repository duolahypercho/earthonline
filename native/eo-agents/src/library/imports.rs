//! A car file brought in by hand or by an agent: one GLB, or one a level of detail. It is
//! checked (size, finite numbers, which way is up, a car's length), its parts are told apart
//! ([`Detect`]), its wheels and the ground under it are found, and it is appended to a loaded
//! library as `vehicle/<name>`: at the end, so every model's id stays. Imported files are
//! kept in `external/vehicle-import/<name>` (never committed) and appended again at the next
//! start. No traffic draws them.

use super::{Builder, CookOptions, Library, MAX_MESHES};
use crate::automotive::{Bindings, SLOTS, blender_slot, choose, find};
use crate::catalog::AgentsJs;
use crate::vehicles::{CookedBody, LampColours, cabin_windows, cook_with_parts};
use crate::HeroVertexExtra;
use anyhow::{Context, Result, anyhow, bail, ensure};
use glam::{Mat4, Vec3};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::collections::{BTreeMap, HashMap};
use std::path::{Path, PathBuf};

/// The private folder, under the repository root.
pub const ROOT: &str = "external/vehicle-import";
const SPEC: &str = "import.json";
const SCHEMA: &str = "vehicle-import-1";
/// A level's file at most (the live preview's own limit for a model).
const MAX_BYTES: u64 = 64 * 1024 * 1024;
/// A car is this long, m: shortest to longest (a microcar to a 20 m articulated bus).
const LENGTH_M: std::ops::RangeInclusive<f64> = 2.5..=20.0;
/// Material rows a vertex can name (`AgentVertex::tag`), less room for this import.
const MAX_ROWS: usize = 65_536 - 1_024;

/// What one part (a material of the file) is.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct Found {
    pub part: String,
    /// A role of `SLOTS`, or empty: not known, the part keeps the file's own material.
    pub role: String,
    /// A finish's name, `own` for the file's own colour, or empty: the role's usual one.
    pub finish: String,
    /// 0 to 1.
    pub confidence: f32,
    pub reason: String,
}

/// Tell the parts of a GLB apart.
pub type Detect = fn(&[u8]) -> Result<Vec<Found>>;

/// The detector imports use.
pub const DETECT: Detect = by_file;

/// The part a material of the file is called.
fn part_name(name: Option<&str>, index: usize) -> String {
    name.filter(|n| !n.trim().is_empty()).map_or_else(|| format!("material {index}"), str::to_owned)
}

/// Our own names where the file has them, else what automotive/detect.rs reads from its words,
/// factors and shape.
pub fn by_file(glb: &[u8]) -> Result<Vec<Found>> {
    let mut found = by_name(glb)?;
    if found.iter().any(|f| f.confidence < 1.0) {
        for p in crate::automotive::detect::detect_glb(glb)?.parts {
            let (Some(role), Some(f)) = (p.role, p.material.and_then(|i| found.get_mut(i))) else { continue };
            if f.confidence < 1.0 {
                let finish = if p.own { crate::automotive::OWN_COLOUR.to_owned() } else { p.finish.unwrap_or_default() };
                *f = Found { part: std::mem::take(&mut f.part), role: role.to_owned(), finish, confidence: p.confidence, reason: p.reason };
            }
        }
    }
    Ok(found)
}

/// The names the cook already binds (`blender_slot`).
pub fn by_name(glb: &[u8]) -> Result<Vec<Found>> {
    let doc = eo_assets::material_extensions::parse_glb(glb).map_err(|e| anyhow!("glTF: {e}"))?.document;
    Ok(doc
        .materials()
        .filter_map(|m| m.index().map(|i| part_name(m.name(), i)))
        .map(|part| {
            let (semantic, preset) = blender_slot(&part);
            let slot = SLOTS.iter().find(|s| s.0 == semantic);
            let (role, finish, confidence, reason) = match slot {
                Some(&(role, usual)) => {
                    let exact = part.split(['@', ':', '.']).next() == Some(role);
                    let finish = preset.unwrap_or(usual);
                    (role.to_owned(), finish.to_owned(), if exact { 1.0 } else { 0.8 }, if exact { "the material is named as the role" } else { "a material name the role is known by" })
                }
                None => (String::new(), String::new(), 0.0, "no role is known by this name"),
            };
            Found { part, role, finish, confidence, reason: reason.into() }
        })
        .collect())
}

/// What is asked to be imported.
#[derive(Clone, Debug, Default)]
pub struct Import {
    pub name: String,
    /// The levels of detail, the finest first.
    pub levels: Vec<Vec<u8>>,
    /// Scale the car to this length.
    pub length_m: Option<f64>,
    /// Parts named by hand, over what is detected: part name to `Role` or `Role@finish`.
    pub parts: BTreeMap<String, String>,
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Spec {
    schema: String,
    levels: usize,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    length_m: Option<f64>,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    parts: BTreeMap<String, String>,
}

/// What an import came to.
#[derive(Clone, Debug, Default, Serialize)]
pub struct Report {
    pub name: String,
    pub asset: String,
    /// Width, height, length as drawn, m.
    pub size_m: [f64; 3],
    pub scale: f64,
    pub notes: Vec<String>,
    /// By level.
    pub triangles: Vec<u32>,
    pub wheels: Value,
    pub parts: Vec<Found>,
}

impl Report {
    /// The roles of the part names, by slot.
    pub fn part_slots(&self) -> BTreeMap<String, usize> {
        self.parts.iter().filter_map(|p| Some((p.part.clone(), SLOTS.iter().position(|s| s.0 == p.role)?))).collect()
    }
}

pub fn check_name(name: &str) -> Result<()> {
    ensure!(
        (1..=48).contains(&name.len()) && name.bytes().all(|c| c.is_ascii_alphanumeric() || b"-_".contains(&c)),
        "an import's name is 1 to 48 letters, digits, - and _"
    );
    Ok(())
}

/// Read one file, at most [`MAX_BYTES`].
pub fn read_level(path: &Path) -> Result<Vec<u8>> {
    ensure!(path.extension().is_some_and(|e| e.eq_ignore_ascii_case("glb")), "{}: a car file is a .glb", path.display());
    let meta = path.metadata().with_context(|| path.display().to_string())?;
    ensure!(meta.is_file() && meta.len() > 0 && meta.len() <= MAX_BYTES, "{}: a car file is 1 byte to {} MiB", path.display(), MAX_BYTES >> 20);
    std::fs::read(path).with_context(|| path.display().to_string())
}

/// The bounds of everything the file's scene draws. Every number must be finite.
fn bounds(glb: &[u8]) -> Result<(Vec3, Vec3)> {
    let gltf = eo_assets::material_extensions::parse_glb(glb).map_err(|e| anyhow!("glTF: {e}"))?;
    let (doc, blob) = (&gltf.document, gltf.blob.as_deref());
    let scene = doc.default_scene().or_else(|| doc.scenes().next()).context("the file has no scene")?;
    let mut stack: Vec<_> = scene.nodes().map(|n| (n, Mat4::IDENTITY)).collect();
    let (mut lo, mut hi) = (Vec3::splat(f32::MAX), Vec3::splat(f32::MIN));
    let mut seen = 0;
    while let Some((node, parent)) = stack.pop() {
        seen += 1;
        ensure!(seen <= doc.nodes().len(), "the file's nodes are no tree");
        let world = parent * Mat4::from_cols_array_2d(&node.transform().matrix());
        ensure!(world.is_finite(), "node {:?} has a transform that is not finite", node.name().unwrap_or(""));
        stack.extend(node.children().map(|c| (c, world)));
        for prim in node.mesh().into_iter().flat_map(|m| m.primitives()) {
            let reader = prim.reader(|b| match b.source() {
                gltf::buffer::Source::Bin => blob,
                gltf::buffer::Source::Uri(_) => None,
            });
            let positions = reader.read_positions().context("a mesh has no positions, or they are outside the file")?;
            for p in positions {
                let p = world.transform_point3(Vec3::from(p));
                ensure!(p.is_finite(), "node {:?} has a position that is not finite", node.name().unwrap_or(""));
                lo = lo.min(p);
                hi = hi.max(p);
            }
        }
    }
    ensure!(lo.x <= hi.x, "the file draws nothing");
    Ok((lo, hi))
}

/// The scale that makes a file of length `length` (its Z extent) a car, and what was assumed.
fn scale(length: f64, asked: Option<f64>) -> Result<(f64, Option<String>)> {
    ensure!(length > 0.0, "the car has no length along Z");
    if let Some(m) = asked {
        ensure!(LENGTH_M.contains(&m), "length_m must be {} to {} metres, not {m}", LENGTH_M.start(), LENGTH_M.end());
        return Ok((m / length, None));
    }
    if LENGTH_M.contains(&length) {
        return Ok((1.0, None));
    }
    for (unit, to_m) in [("centimetres", 0.01), ("millimetres", 0.001), ("inches", 0.0254)] {
        if LENGTH_M.contains(&(length * to_m)) {
            return Ok((to_m, Some(format!("{length:.0} long: read as {unit}, {:.2} m", length * to_m))));
        }
    }
    bail!("the car is {length:.3} long: a car is {} to {} metres. Give length_m", LENGTH_M.start(), LENGTH_M.end())
}

/// Which way the file stands: +Y up and the nose along Z.
fn check_axes(size: Vec3) -> Result<()> {
    ensure!(!(size.y > size.z && size.y > size.x), "the longest side is Y ({:.2} of {:.2} x {:.2} x {:.2}): a car file has +Y up (export a Z-up scene with +Y up)", size.y, size.x, size.y, size.z);
    ensure!(size.x <= size.z, "the longest side is X ({:.2} of {:.2} x {:.2} x {:.2}): a car file has its nose along +Z (turn it 90 degrees about Y)", size.x, size.x, size.y, size.z);
    Ok(())
}

/// The file with each known part's material renamed `Role@finish:its own name`, which is
/// what the cook binds by.
fn renamed(glb: &[u8], found: &[Found]) -> Result<Vec<u8>> {
    ensure!(glb.len() >= 20 && &glb[..4] == b"glTF" && &glb[16..20] == b"JSON", "not a binary glTF 2 file");
    let n = u32::from_le_bytes(glb[12..16].try_into()?) as usize;
    let json = glb.get(20..20 + n).context("a truncated glTF")?;
    let mut doc: Value = serde_json::from_slice(json)?;
    for (i, m) in doc["materials"].as_array_mut().into_iter().flatten().enumerate() {
        let part = part_name(m["name"].as_str(), i);
        let Some(f) = found.iter().find(|f| f.part == part && !f.role.is_empty()) else { continue };
        let finish = if f.finish.is_empty() { String::new() } else { format!("@{}", f.finish) };
        m["name"] = json!(format!("{}{finish}:{}", f.role, part.replace(['@', ':'], " ")));
    }
    let mut text = serde_json::to_vec(&doc)?;
    text.resize(text.len().next_multiple_of(4), b' ');
    let rest = &glb[20 + n..];
    let mut out = Vec::with_capacity(20 + text.len() + rest.len());
    out.extend_from_slice(&glb[..8]);
    out.extend_from_slice(&u32::try_from(20 + text.len() + rest.len())?.to_le_bytes());
    out.extend_from_slice(&u32::try_from(text.len())?.to_le_bytes());
    out.extend_from_slice(b"JSON");
    out.extend_from_slice(&text);
    out.extend_from_slice(rest);
    Ok(out)
}

/// What is detected, with the parts named by hand over it.
fn detected(glb: &[u8], by_hand: &BTreeMap<String, String>, detect: Detect) -> Result<Vec<Found>> {
    let mut found = detect(glb)?;
    for (part, value) in by_hand {
        let at = found.iter_mut().find(|f| f.part == *part).with_context(|| format!("parts: the file has no part {part:?}"))?;
        let (role, finish) = value.split_once('@').unwrap_or((value, ""));
        let slot = choose::role(role).with_context(|| format!("parts.{part}: {role:?} is no role"))?;
        let role = SLOTS[slot].0;
        if !finish.is_empty() && finish != crate::automotive::OWN_COLOUR {
            ensure!(find(finish).is_some(), "parts.{part}: unknown finish {finish:?}");
            Bindings::default().assign(&format!("{role}={finish}")).with_context(|| format!("parts.{part}"))?;
        }
        *at = Found { part: part.clone(), role: role.to_owned(), finish: finish.to_owned(), confidence: 1.0, reason: "named by hand".into() };
    }
    Ok(found)
}

/// Move a cooked level by `shift` and scale it.
fn place(body: &mut CookedBody, shift: Vec3, by: f32) {
    let at = |p: [f32; 3]| ((Vec3::from(p) - shift) * by).to_array();
    for v in &mut body.vertices {
        v.pos = at(v.pos);
    }
    for p in body.pivots.iter_mut().flatten().chain(body.driver_seat.iter_mut()).chain(body.driver_handle.iter_mut()).chain(body.passenger_seat.iter_mut()).chain(body.steering_wheel.iter_mut()) {
        *p = at(*p);
    }
    for door in body.driver_door.iter_mut().chain(body.passenger_door.iter_mut()) {
        let p = at([door.pivot_and_angle[0], door.pivot_and_angle[1], door.pivot_and_angle[2]]);
        door.pivot_and_angle[..3].copy_from_slice(&p);
    }
    body.min = at(body.min);
    body.max = at(body.max);
}

/// The tyres' corners (FL, FR, RL, RR: +X is the left, +Z the nose) and their radius.
fn tyres(body: &CookedBody) -> ([Option<[f32; 3]>; 4], Option<f32>) {
    let tyre: Vec<bool> = body.material_names.iter().map(|n| blender_slot(n).0 == "VehicleTyre").collect();
    let mut corners = [(Vec3::splat(f32::MAX), Vec3::splat(f32::MIN)); 4];
    for v in &body.vertices {
        if tyre.get((v.tag & 0xffff) as usize) == Some(&true) {
            let p = Vec3::from(v.pos);
            let c = &mut corners[usize::from(p.z < 0.0) * 2 + usize::from(p.x < 0.0)];
            *c = (c.0.min(p), c.1.max(p));
        }
    }
    let at = corners.map(|(lo, hi)| (lo.x <= hi.x).then(|| ((lo + hi) * 0.5).to_array()));
    let radii: Vec<f32> = corners.iter().filter(|(lo, hi)| lo.x <= hi.x).map(|(lo, hi)| (hi.y - lo.y) * 0.5).collect();
    (at, (!radii.is_empty()).then(|| radii.iter().sum::<f32>() / radii.len() as f32))
}

/// Check, detect and cook `import`, and append it to `lib` as `vehicle/<name>`. `lib` is
/// unchanged on an error.
pub fn append(lib: &mut Library, import: &Import, opts: CookOptions, detect: Detect) -> Result<Report> {
    check_name(&import.name)?;
    ensure!((1..=3).contains(&import.levels.len()), "give one file, or two or three levels of detail, the finest first");
    ensure!(lib.meshes.len() + 4 <= MAX_MESHES, "the library has no room for another body (restart to drop the replaced imports)");
    ensure!(lib.materials.len() < MAX_ROWS, "the library has no room for more materials (restart to drop the replaced imports)");
    let mut report = Report { name: import.name.clone(), asset: format!("vehicle/{}", import.name), ..Default::default() };
    let js = AgentsJs::load()?;
    let lamps = LampColours::from_js(&js);
    let mut lods: [Option<CookedBody>; 3] = Default::default();
    let mut place_by = None;
    for (k, bytes) in import.levels.iter().enumerate() {
        ensure!(bytes.len() as u64 <= MAX_BYTES, "level {k} is over {} MiB", MAX_BYTES >> 20);
        let (lo, hi) = bounds(bytes).with_context(|| format!("level {k}"))?;
        let (shift, by) = match place_by {
            Some(at) => at,
            None => {
                let size = hi - lo;
                check_axes(size)?;
                let (by, note) = scale(f64::from(size.z), import.length_m)?;
                report.notes.extend(note);
                report.scale = by;
                report.size_m = (size.as_dvec3() * by).to_array().map(|v| (v * 1000.0).round() / 1000.0);
                let shift = Vec3::new((lo.x + hi.x) * 0.5, lo.y, (lo.z + hi.z) * 0.5);
                *place_by.insert((shift, by as f32))
            }
        };
        let mut by_hand = import.parts.clone();
        if k > 0 {
            // (a coarser level need not have every part)
            let has: std::collections::BTreeSet<String> = detect(bytes)?.into_iter().map(|f| f.part).collect();
            by_hand.retain(|p, _| has.contains(p));
        }
        let found = detected(bytes, &by_hand, detect).with_context(|| format!("level {k}"))?;
        let named = renamed(bytes, &found)?;
        let mut body = cook_with_parts(&named, &lamps, opts.car_materials, opts.car_panels, false, opts.gltf_transmission, &[], opts.vehicle_materials.is_some())
            .with_context(|| format!("level {k} did not cook"))?;
        if !opts.gltf_materials || opts.gltf_factors_only {
            body.extensions.clear();
            body.extension_maps.clear();
        }
        if opts.cabin_windows {
            cabin_windows(&mut body);
        }
        ensure!(!body.vertices.is_empty(), "level {k} draws nothing");
        place(&mut body, shift, by);
        report.triangles.push(body.triangles);
        if k == 0 {
            report.parts = found;
        }
        lods[k] = Some(body);
    }
    let finest = lods[0].as_mut().context("no level")?;
    let (corners, tyre_radius) = tyres(finest);
    let named = finest.pivots.iter().all(Option::is_some);
    if !named {
        finest.pivots = corners;
    }
    if let Some(p) = corners.iter().flatten().map(|c| c[1]).reduce(f32::max) {
        ensure!(f64::from(p) < report.size_m[1] * 0.5, "the tyres are above the middle of the car: it stands upside down (+Y up)");
    }
    let radius = tyre_radius.unwrap_or_else(|| js.vehicles.get("sedan").map_or(0.33, |s| s.wheel_radius_m as f32));
    let found = finest.pivots.iter().flatten().count();
    report.wheels = json!({
        "found": found, "by": if named { "the nodes Wheel_FL, FR, RL, RR" } else if found > 0 { "the tyre parts" } else { "nothing" },
        "radius_m": (f64::from(radius) * 1000.0).round() / 1000.0, "at_m": finest.pivots,
    });
    if found < 4 {
        report.notes.push(format!("{found} of 4 wheels found: name the tyre material VehicleTyre (parts) or the wheel nodes Wheel_FL, FR, RL, RR"));
    }
    if !named {
        report.notes.push("no Wheel_XX and Wheel_XX_Spin nodes: its wheels do not turn or steer".into());
    }
    if opts.vehicle_materials.is_none() {
        report.notes.push("this run binds no car finishes (--vehicle-materials): the file's own colours are drawn".into());
    }
    let unknown = report.parts.iter().filter(|p| p.role.is_empty()).count();
    if unknown > 0 {
        report.notes.push(format!("{unknown} parts have no role and keep the file's material; name them with parts to choose their finish"));
    }

    let mut b = Builder { lib: std::mem::take(lib), mat_ids: HashMap::new() };
    b.vehicle_caged(&import.name, &lods, report.size_m[2] as f32, radius, opts, false, None, None);
    if !b.lib.hero_extra.is_empty() {
        b.lib.hero_extra.resize(b.lib.vertices.len(), HeroVertexExtra { tangent: [127, 0, 0, 127], attrs: [255, 128, 255, 0], hd_uv: [0, 0], morph_vertex: u32::MAX });
    }
    *lib = b.lib;
    Ok(report)
}

/// Keep `import`'s files under `root` (`<repo>/`[`ROOT`]), in place of an earlier one of its name.
pub fn save(root: &Path, import: &Import) -> Result<PathBuf> {
    check_name(&import.name)?;
    let dir = root.join(&import.name);
    let new = root.join(format!(".{}.new", import.name));
    if new.exists() {
        std::fs::remove_dir_all(&new)?;
    }
    std::fs::create_dir_all(&new)?;
    for (k, bytes) in import.levels.iter().enumerate() {
        std::fs::write(new.join(format!("lod{k}.glb")), bytes)?;
    }
    let spec = Spec { schema: SCHEMA.into(), levels: import.levels.len(), length_m: import.length_m, parts: import.parts.clone() };
    std::fs::write(new.join(SPEC), serde_json::to_vec_pretty(&spec)?)?;
    if dir.exists() {
        std::fs::remove_dir_all(&dir)?;
    }
    std::fs::rename(&new, &dir)?;
    Ok(dir)
}

/// The import kept as `root/name`.
pub fn read(root: &Path, name: &str) -> Result<Import> {
    check_name(name)?;
    let dir = root.join(name);
    let spec: Spec = serde_json::from_slice(&std::fs::read(dir.join(SPEC)).with_context(|| format!("{name}: no {SPEC}"))?)?;
    ensure!(spec.schema == SCHEMA && (1..=3).contains(&spec.levels), "{name}: not a {SCHEMA} folder");
    let levels = (0..spec.levels).map(|k| read_level(&dir.join(format!("lod{k}.glb")))).collect::<Result<_>>()?;
    Ok(Import { name: name.to_owned(), levels, length_m: spec.length_m, parts: spec.parts })
}

/// The names kept under `root`, in order.
pub fn kept(root: &Path) -> Vec<String> {
    let mut out: Vec<String> = std::fs::read_dir(root)
        .into_iter()
        .flatten()
        .flatten()
        .filter(|e| e.path().join(SPEC).is_file())
        .filter_map(|e| e.file_name().into_string().ok())
        .filter(|n| check_name(n).is_ok())
        .collect();
    out.sort();
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::library::PeopleSource;

    fn sedan() -> (PathBuf, Vec<u8>) {
        let root = eo_data::DataPaths::discover().unwrap().repo_root;
        let bytes = std::fs::read(root.join("public/assets/vehicles/fleet-v4/sedan-lod0.glb")).unwrap();
        (root, bytes)
    }

    fn opts() -> CookOptions {
        CookOptions { car_materials: true, fleet_v4: true, vehicle_materials: Some(Bindings::default()), ..Default::default() }
    }

    #[test]
    fn an_import_is_measured_and_refused_with_a_reason() {
        assert_eq!(scale(4.5, None).unwrap(), (1.0, None));
        assert_eq!(scale(450.0, None).unwrap().0, 0.01);
        assert_eq!(scale(4500.0, None).unwrap().0, 0.001);
        assert_eq!(scale(2.0, Some(4.0)).unwrap().0, 2.0);
        assert!(scale(1.0, None).is_err() && scale(4.5, Some(30.0)).is_err() && scale(0.0, None).is_err());
        assert!(check_axes(Vec3::new(1.8, 1.5, 4.5)).is_ok() && check_axes(Vec3::new(2.5, 4.0, 7.0)).is_ok());
        assert!(check_axes(Vec3::new(1.8, 4.5, 1.5)).unwrap_err().to_string().contains("+Y up"));
        assert!(check_axes(Vec3::new(4.5, 1.5, 1.8)).unwrap_err().to_string().contains("+Z"));
        assert!(check_name("my-car_2").is_ok() && check_name("../x").is_err() && check_name("").is_err());
        assert!(bounds(b"not a model").is_err());
    }

    #[test]
    fn an_import_joins_a_library_at_its_end_and_is_kept() {
        let (root, bytes) = sedan();
        let mut lib = Library::load_opts(&root, None, &PeopleSource::Off, opts()).unwrap();
        let (models, meshes, names) = (lib.models.len(), lib.meshes.len(), lib.meta.model_names.clone());
        let found = by_name(&bytes).unwrap();
        assert!(found.iter().any(|f| f.role == "VehiclePaint" && f.confidence == 1.0), "{found:?}");
        let unknown = Import { name: "brought".into(), levels: vec![bytes], length_m: Some(5.0), parts: [("no such part".to_owned(), "VehicleWood".to_owned())].into() };
        assert!(append(&mut lib, &unknown, opts(), DETECT).unwrap_err().to_string().contains("level 0"));
        assert_eq!(lib.models.len(), models, "unchanged on an error");
        let import = Import { parts: Default::default(), ..unknown };
        let r = append(&mut lib, &import, opts(), DETECT).unwrap();
        assert_eq!((r.size_m[2], r.wheels["found"].as_u64()), (5.0, Some(4)));
        assert_eq!((lib.models.len(), lib.meshes.len() > meshes), (models + 1, true));
        assert_eq!(lib.meta.model_names[..models], names[..]);
        assert_eq!(lib.meta.vehicle_models["brought"], models as u32);
        let parts = choose::body_parts(&lib);
        assert!(parts["brought"].contains_key(&choose::PAINT), "{:?}", parts["brought"]);
        let low = lib.meshes[lib.models[models].meshes[0] as usize];
        let y = lib.indices[low.first_index as usize..(low.first_index + low.index_count) as usize].iter()
            .map(|&i| lib.vertices[(low.base_vertex + i as i32) as usize].pos[1]).fold(f32::MAX, f32::min);
        assert!(y.abs() < 0.01, "stands on the ground: {y}");

        let dir = std::env::temp_dir().join(format!("eo-import-{}", std::process::id()));
        save(&dir, &import).unwrap();
        save(&dir, &import).unwrap();
        assert_eq!(kept(&dir), ["brought"]);
        let again = read(&dir, "brought").unwrap();
        assert_eq!((again.length_m, again.levels), (import.length_m, import.levels));
        std::fs::remove_dir_all(dir).unwrap();
    }
}
