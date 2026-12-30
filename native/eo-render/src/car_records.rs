//! (CM2 of Docs/CAR-MATERIALS-PLAN.md) The car shader's look constants from the car
//! records: every parameter of eo-agents/data/car-finishes.json that names a `wgsl`
//! constant (the masters' and topics' shared look; eo-agents `automotive::records`),
//! and of the other car record sets eo-agents lists (`records::SHADER_SETS`: CM6's
//! lamps, CM9's stickers as they merge). Every finishes constant must be declared in
//! agents_draw.wgsl once; another set's constant not declared yet is left for its step's
//! shader pass. No constant is set by two sets.
//!
//! agents_draw.wgsl keeps each such constant's declaration with today's value, so the
//! file still compiles alone and the shared engine's text A/B reads it. When the cars'
//! shader is put together, a record whose value differs from the shader's literal (as
//! the f32 naga makes of it) rewrites that one literal; a record equal to it leaves the
//! text as it is, byte for byte, so Metal compiles the same source (CM1 found Metal's
//! compile sensitive to the code's shape: a uniform buffer in place of the literals
//! would not be pixel-equal).
//!
//! Live: the preview worker (reload.rs) takes the records as the module `car-finishes.json`
//! (`earth_watch` on native/eo-agents/data/car-finishes.json); inside its scope the
//! watched text is read in place of the run's records, so an edit rebuilds the agents'
//! preview pipelines with the new values. Another set is read the same way under its
//! file's name, once reload.rs lists that name.
//!
//! In the running game (`--car-live-look`, off by default): the shader reads the look
//! constants that only tune a value from a table in the agents' material buffer
//! ([`live_source`], [`look_rows`]), so an edit is a buffer write with no compile. Off,
//! the source and the buffer are as they were, byte for byte. On, the compiler can no longer fold
//! those values, so the picture is not promised to be bit-equal.

use anyhow::{Context, Result, bail, ensure};
use eo_agents::AgentMaterial;
use eo_agents::automotive::{PROFILE_COUNT, Profile, records};
use eo_assets::material_live::LiveRecords;
use eo_assets::material_record::{RecordSet, Value, hex};
use std::collections::BTreeMap;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, Ordering};

/// The records' module name for the live preview (reload.rs `MODULES`).
pub const MODULE: &str = "car-finishes.json";

/// The records this compile reads: the preview's watched text inside its scope, else
/// the run's (eo-agents `records::current`). A watched text is checked as at start-up;
/// a fault fails the preview's compile, naming it.
pub(crate) fn with_records<T>(f: impl FnOnce(&RecordSet) -> T) -> T {
    let run = eo_agents::automotive::records::current();
    match crate::shader_src::current(MODULE, run.text.as_str()) {
        std::borrow::Cow::Borrowed(_) => f(&run.set),
        std::borrow::Cow::Owned(text) => {
            let l = eo_agents::automotive::records::load(&text).unwrap_or_else(|e| panic!("car records ({MODULE}): {e:#}"));
            f(&l.set)
        }
    }
}

/// The other car record sets this compile reads (eo-agents `records::SHADER_SETS`), each
/// the preview's watched text inside its scope, else the run's.
fn other_sets() -> Vec<(&'static str, RecordSet)> {
    eo_agents::automotive::records::SHADER_SETS
        .iter()
        .map(|&(name, text)| {
            let t = crate::shader_src::current(name, text());
            (name, RecordSet::parse(&t).unwrap_or_else(|e| panic!("car records ({name}): {e:#}")))
        })
        .collect()
}

static LIVE_LOOK: AtomicBool = AtomicBool::new(false);

/// `--car-live-look` / `--no-car-live-look` (eo-app main.rs, play.rs, net.rs), before the
/// agents' pipelines are made.
pub fn set_live_look(on: bool) {
    LIVE_LOOK.store(on, Ordering::Relaxed);
}

pub fn live_look() -> bool {
    LIVE_LOOK.load(Ordering::Relaxed)
}

/// Constants an edit cannot reach in the running game: where the geometry's code finds a
/// body type, a livery's bands, the bus sign or a tread's shape, and the two colours
/// `--car-lamp-master` works out from its own records.
const LAUNCH_ONLY: &[&str] = &[
    "AG_CAR_LED_RED",
    "AG_CAR_LED_AMBER",
    "AG_CG_MPV_TOP",
    "AG_CG_BUS_TOP",
    "AG_CG_SIDE_NX",
    "AG_MUNI_WIN_BOTTOM",
    "AG_MUNI_WIN_TOP",
    "AG_MUNI_UP_GAP",
    "AG_MUNI_UP_H",
    "AG_MUNI_LOW_SILVER",
    "AG_MUNI_LOW_H",
    "AG_SIGN_HALF_W",
    "AG_SIGN_MID_Y",
    "AG_SIGN_DOT_MEAN",
    "AG_CM7_TWI_MM",
    "AG_CM7_TWI_COUNT",
    "AG_CM7_TREAD_DEPTH_PASSENGER",
    "AG_CM7_TREAD_DEPTH_LIGHT_TRUCK",
    "AG_CM7_TREAD_DEPTH_BUS_TRUCK",
];

/// One constant of the live table: a vec4 of it.
struct LookSlot {
    set: &'static str,
    id: String,
    field: String,
    wgsl: String,
    /// The record's value holds this many numbers.
    n: usize,
}

/// The live table's constants in order. The order comes from this run's records alone, so
/// every shader and the buffer agree on it.
fn look_slots() -> &'static [LookSlot] {
    static SLOTS: OnceLock<Vec<LookSlot>> = OnceLock::new();
    SLOTS.get_or_init(|| {
        let draw = crate::wgsl!("agents_draw.wgsl");
        let mut out = vec![];
        let mut add = |name: &'static str, set: &RecordSet| {
            for r in &set.records {
                for (field, p) in eo_assets::material_live::fields(r) {
                    let Some(wgsl) = p.wgsl.as_ref().filter(|w| !LAUNCH_ONLY.contains(&w.as_str()) && !declared(draw, w).is_empty()) else { continue };
                    let n = record_f32(&p.value).map_or(0, |v| v.len());
                    if (1..=4).contains(&n) {
                        out.push(LookSlot { set: name, id: r.id.clone(), field, wgsl: wgsl.clone(), n });
                    }
                }
            }
        };
        add(MODULE, &records::current().set);
        for (name, text) in records::SHADER_SETS.iter().filter(|(n, _)| records::LIVE_SETS.contains(n)) {
            add(name, &RecordSet::parse(text()).unwrap_or_else(|e| panic!("car records ({name}): {e:#}")));
        }
        out
    })
}

/// Whether an edit to this field of a look record shows in the running game.
pub fn is_live(id: &str, field: &str) -> bool {
    live_look() && can_be_live(id, field)
}

/// Whether [`is_live`] would hold with `--car-live-look`.
pub fn can_be_live(id: &str, field: &str) -> bool {
    look_slots().iter().any(|s| s.id == id && s.field == field)
}

/// How many vec4 constants one material row holds.
const PER_ROW: usize = 3;

/// The live table as `store` has it: rows that go between the library's materials and the
/// vehicle profiles.
pub(crate) fn look_rows(store: &LiveRecords) -> Vec<AgentMaterial> {
    let slots = look_slots();
    let mut rows = vec![AgentMaterial::default(); slots.len().div_ceil(PER_ROW)];
    for (k, s) in slots.iter().enumerate() {
        let p = eo_assets::material_live::fields(store.get(&s.id).expect("a joined set")).find(|(f, _)| *f == s.field).expect("the slot's field").1;
        let v = record_f32(&p.value).expect("a checked value");
        let row = &mut rows[k / PER_ROW];
        let lane = [&mut row.base, &mut row.emissive, &mut row.params][k % PER_ROW].as_mut_slice();
        lane[..v.len()].copy_from_slice(&v);
    }
    rows
}

/// The rows the vehicle profiles take at the buffer's end.
const PROFILE_TAIL: usize = PROFILE_COUNT * std::mem::size_of::<Profile>() / std::mem::size_of::<AgentMaterial>();

/// `src` reading the live table: each constant's uses in function bodies become a call that
/// reads its row. The declarations stay, for text put in later and for constant
/// expressions, which keep the launch value. Constants of the sets in `watched` (a
/// preview's own text) stay as they are.
fn live_source(src: String, watched: &[&str]) -> String {
    let slots = look_slots();
    let rows = slots.len().div_ceil(PER_ROW);
    let calls: BTreeMap<&str, (String, String)> = slots
        .iter()
        .enumerate()
        .filter(|(_, s)| !watched.contains(&s.set) && !declared(&src, &s.wgsl).is_empty())
        .map(|(k, s)| {
            let name = format!("ag_live_{}", s.wgsl.to_lowercase());
            let (ty, part) = [("f32", "x"), ("vec2<f32>", "xy"), ("vec3<f32>", "xyz"), ("vec4<f32>", "xyzw")][s.n - 1];
            let back = PROFILE_TAIL + rows - k / PER_ROW;
            let lane = ["base", "emissive", "params"][k % PER_ROW];
            let code = format!("fn {name}() -> {ty} {{ return materials[arrayLength(&materials) - {back}u].{lane}.{part}; }}\n");
            (s.wgsl.as_str(), (name, code))
        })
        .collect();
    let mut out = String::with_capacity(src.len() + 16 * 1024);
    let mut copied = 0;
    let mut used = std::collections::BTreeSet::new();
    each_use(&src, |name, at| {
        if let Some((call, _)) = calls.get(name) {
            out.push_str(&src[copied..at]);
            out.push_str(call);
            out.push_str("()");
            copied = at + name.len();
            used.insert(name);
        }
    });
    out.push_str(&src[copied..]);
    out.push_str("\n// (`--car-live-look`) the look constants from the material buffer (car_records.rs)\n");
    for name in used {
        out.push_str(&calls[name].1);
    }
    out
}

/// Every word of `src` outside comments and `const` statements, and where it stands.
fn each_use<'a>(src: &'a str, mut f: impl FnMut(&'a str, usize)) {
    let b = src.as_bytes();
    let word = |c: u8| c.is_ascii_alphanumeric() || c == b'_';
    let (mut i, mut first, mut constant) = (0, true, false);
    while i < b.len() {
        if src[i..].starts_with("//") {
            i += src[i..].find('\n').unwrap_or(b.len() - i);
        } else if src[i..].starts_with("/*") {
            let mut depth = 0;
            loop {
                if b[i..].starts_with(b"/*") {
                    depth += 1;
                    i += 2;
                } else if b[i..].starts_with(b"*/") {
                    depth -= 1;
                    i += 2;
                } else {
                    i += 1;
                }
                if depth == 0 || i >= b.len() {
                    break;
                }
            }
            // a comment may hold more than ASCII
            while !src.is_char_boundary(i.min(b.len())) {
                i += 1;
            }
        } else if word(b[i]) {
            let start = i;
            while i < b.len() && word(b[i]) {
                i += 1;
            }
            let w = &src[start..i];
            if std::mem::take(&mut first) {
                constant = w == "const";
            }
            if !constant {
                f(w, start);
            }
        } else {
            if matches!(b[i], b';' | b'{' | b'}') {
                first = true;
                constant = false;
            }
            i += 1;
        }
    }
}

/// The sets a preview's own text stands in for in this compile.
fn watched_sets() -> Vec<&'static str> {
    let owned = |name: &str| matches!(crate::shader_src::current(name, ""), std::borrow::Cow::Owned(_));
    std::iter::once(MODULE).chain(records::SHADER_SETS.iter().map(|(n, _)| *n)).filter(|n| owned(n)).collect()
}

/// agents_draw.wgsl with the records' look constants (unchanged where they agree), read
/// from the live table with `--car-live-look`.
pub(crate) fn apply(src: String) -> String {
    let src = apply_records(src);
    if live_look() { live_source(src, &watched_sets()) } else { src }
}

/// [`apply`] without the live values: the constants as the records give them at the launch.
pub(crate) fn apply_records(src: String) -> String {
    let others = other_sets();
    with_records(|finishes| {
        // (`--car-lamp-master`) the lamp colours worked out from the lamp records (item 3)
        let lamp_master = crate::car_lamp_master::finishes(finishes);
        let finishes = lamp_master.as_ref().unwrap_or(finishes);
        let mut sets = vec![(MODULE, finishes, true)];
        sets.extend(others.iter().map(|(name, set)| (*name, set, false)));
        apply_sets(&sets, src)
    })
    .unwrap_or_else(|e| panic!("car records on agents_draw.wgsl: {e:#}"))
}

/// (`--car-decals`, car_decals.rs) One of `records::SHADER_SETS` on a text of its own (code
/// appended to the agents' source with its switch): its constants declared there set from
/// the set as this compile reads it (the preview's watched text inside its scope).
pub(crate) fn apply_other(name: &str, src: String) -> String {
    let sets = other_sets();
    let (_, set) = sets.iter().find(|(n, _)| *n == name).unwrap_or_else(|| panic!("car records: {name} is not in records::SHADER_SETS"));
    apply_sets(&[(name, set, false)], src).unwrap_or_else(|e| panic!("car records ({name}): {e:#}"))
}

/// A record parameter's value as the f32 components the shader reads.
fn record_f32(v: &Value) -> Result<Vec<f32>> {
    Ok(match v {
        // a colour is sRGB byte / 255, divided in f32 as the shader does
        Value::Text(t) => hex(t)?.iter().map(|&b| f32::from(b) / 255.0).collect(),
        v => v.components()?.iter().map(|&c| c as f32).collect(),
    })
}

/// A WGSL float literal as naga reads it: an abstract float (f64), made f32.
fn literal(s: &str) -> Result<f32> {
    let t = s.trim().trim_end_matches('f');
    let v: f64 = t.parse().with_context(|| format!("a float literal, not {s:?}"))?;
    Ok(v as f32)
}

/// The shortest decimal naga reads back as `v` (abstract float made f32).
fn write(v: f32) -> String {
    let mut s = format!("{v:?}");
    if !s.contains(['.', 'e']) {
        s.push_str(".0");
    }
    if (s.parse::<f64>().unwrap() as f32).to_bits() == v.to_bits() {
        return s;
    }
    (8..=17).map(|p| format!("{v:.p$e}")).find(|s| (s.parse::<f64>().unwrap() as f32).to_bits() == v.to_bits()).expect("a finite f32")
}

/// Where `name` is declared at the start of a line.
fn declared(src: &str, name: &str) -> Vec<usize> {
    let head = format!("const {name}:");
    src.match_indices(&head).map(|(i, _)| i).filter(|&i| i == 0 || src.as_bytes()[i - 1] == b'\n').collect()
}

/// A constant's declaration: (type, right-hand side, the byte range of the right-hand side).
fn declaration<'a>(src: &'a str, name: &str) -> Result<(&'a str, &'a str, std::ops::Range<usize>)> {
    let head = format!("const {name}:");
    let at = declared(src, name);
    ensure!(at.len() == 1, "{name} is declared {} times in agents_draw.wgsl (a recorded constant is declared once)", at.len());
    let start = at[0] + head.len();
    let end = start + src[start..].find(';').with_context(|| format!("{name}: no ';'"))?;
    let (ty, rhs) = src[start..end].split_once('=').with_context(|| format!("{name}: no '='"))?;
    let rhs_start = start + ty.len() + 1;
    let lead = rhs.len() - rhs.trim_start().len();
    let rhs = rhs.trim();
    Ok((ty.trim(), rhs, rhs_start + lead..rhs_start + lead + rhs.len()))
}

/// The literal's components and how to write new ones in its form.
enum Form {
    Scalar,
    /// `vecN<f32>(a, b, c)`
    Vector(usize),
    /// `vec3<f32>(r, g, b) / 255.0`: sRGB bytes
    Bytes,
    /// (CM3's role vectors) `array<f32, N>(a, b, ..)`
    Array(usize),
}

fn read(ty: &str, rhs: &str) -> Result<(Form, Vec<f32>)> {
    if ty == "f32" {
        return Ok((Form::Scalar, vec![literal(rhs)?]));
    }
    if let Some(n) = ty.strip_prefix("array<f32, ").and_then(|t| t.strip_suffix('>')) {
        let n: usize = n.trim().parse().with_context(|| format!("an array's length, not {ty}"))?;
        let inner = rhs.strip_prefix(&format!("{ty}(")).and_then(|a| a.strip_suffix(')')).with_context(|| format!("{ty}(..), not {rhs:?}"))?;
        let parts = inner.split(',').map(literal).collect::<Result<Vec<_>>>()?;
        ensure!(parts.len() == n, "{n} components in {rhs:?}");
        return Ok((Form::Array(n), parts));
    }
    let n = match ty {
        "vec2<f32>" => 2,
        "vec3<f32>" => 3,
        "vec4<f32>" => 4,
        _ => bail!("a recorded constant is f32 or vecN<f32>, not {ty}"),
    };
    let (args, bytes) = match rhs.strip_suffix("/ 255.0") {
        Some(a) => (a.trim(), true),
        None => (rhs, false),
    };
    let inner = args.strip_prefix(&format!("vec{n}<f32>(")).and_then(|a| a.strip_suffix(')')).with_context(|| format!("vec{n}<f32>(..), not {rhs:?}"))?;
    let parts = inner.split(',').map(literal).collect::<Result<Vec<_>>>()?;
    ensure!(parts.len() == n, "{n} components in {rhs:?}");
    Ok(if bytes { (Form::Bytes, parts.iter().map(|b| b / 255.0).collect()) } else { (Form::Vector(n), parts) })
}

/// Set every recorded constant in `src`; one whose record agrees with its literal is not touched.
pub(crate) fn apply_set(set: &RecordSet, src: String) -> Result<String> {
    apply_sets(&[(MODULE, set, true)], src)
}

/// [`apply_set`] over several sets, (name, set, every constant declared): a constant of a
/// set that is not `strict` and that the shader does not declare is skipped; a constant
/// named by two sets is refused.
pub(crate) fn apply_sets(sets: &[(&str, &RecordSet, bool)], mut src: String) -> Result<String> {
    let mut edits = vec![];
    let mut by = std::collections::BTreeMap::new();
    for &(set_name, set, strict) in sets {
        for (name, record, param) in set.shader_constants() {
            if let Some(other) = by.insert(name.to_owned(), set_name) {
                bail!("{name} is set by two car record sets ({other} and {set_name})");
            }
            if !strict && declared(&src, name).is_empty() {
                continue;
            }
            let (ty, rhs, range) = declaration(&src, name).with_context(|| format!("{set_name}: {}", record.id))?;
            let (form, now) = read(ty, rhs).with_context(|| format!("{}: {name}", record.id))?;
            let want = record_f32(&param.value).with_context(|| format!("{}: {name}", record.id))?;
            ensure!(want.len() == now.len(), "{}: {name} has {} components, the record {}", record.id, now.len(), want.len());
            if want.iter().zip(&now).all(|(a, b)| a.to_bits() == b.to_bits()) {
                continue;
            }
            let text = match (&form, &param.value) {
                (Form::Bytes, Value::Text(t)) => {
                    let b = hex(t)?;
                    format!("vec3<f32>({:.1}, {:.1}, {:.1}) / 255.0", f32::from(b[0]), f32::from(b[1]), f32::from(b[2]))
                }
                (Form::Bytes, _) => bail!("{}: {name} is sRGB bytes; its record is a #RRGGBB colour", record.id),
                (Form::Scalar, _) => write(want[0]),
                (Form::Vector(n), _) => format!("vec{n}<f32>({})", want.iter().map(|&c| write(c)).collect::<Vec<_>>().join(", ")),
                (Form::Array(n), _) => format!("array<f32, {n}>({})", want.iter().map(|&c| write(c)).collect::<Vec<_>>().join(", ")),
            };
            edits.push((range, text));
        }
    }
    edits.sort_by_key(|e| std::cmp::Reverse(e.0.start));
    for (range, text) in edits {
        src.replace_range(range, &text);
    }
    Ok(src)
}

/// (`--car-lamps`) A daytime running lamp's luminance, cd/m^2: its intensity on the axis
/// over its lit lens (car/master/emissive `drl_cd`, `drl_lens_m2`).
pub fn drl_cd_m2() -> f64 {
    with_records(|set| -> Result<f64> {
        let r = set.get("car/master/emissive").context("car records: no car/master/emissive")?;
        Ok(r.param("drl_cd")?.number()? / r.param("drl_lens_m2")?.number()?)
    })
    .unwrap_or_else(|e| panic!("car records: {e:#}"))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn records() -> &'static RecordSet {
        &eo_agents::automotive::records::current().set
    }

    /// Every look constant of the car shader has a record, and the records hold
    /// today's values: putting them in leaves agents_draw.wgsl as it is, byte for byte.
    #[test]
    fn car_records_leave_the_car_shader_as_it_was() {
        let src = crate::wgsl!("agents_draw.wgsl");
        assert_eq!(apply_set(records(), src.to_owned()).unwrap(), src, "the records hold the shader's values");
        assert_eq!(apply(src.to_owned()), src, "with the other car record sets too");
        let others = other_sets();
        let recorded: std::collections::BTreeSet<&str> =
            records().shader_constants().map(|c| c.0).chain(others.iter().flat_map(|(_, set)| set.shader_constants().map(|c| c.0))).collect();
        // The car look's constants: f32 and vecN<f32> constants of the cars' branch. Left out:
        // structure (roles, masters, families, pipelines, switches), sign glyph geometry, the
        // bores' layout, and the people's own materials (PP_, PB_, PL_).
        let structure = ["AG_M_", "AG_ROLE_", "AG_FAM_", "AG_PIPE", "SF_", "AG_IN_BORE", "AG_BORE_", "AG_INV_2PI", "AG_SIGN_GLYPHS", "AG_SIGN_COLS", "AG_SIGN_ROWS", "AG_SIGN_ROUTE_N", "AG_SIGN_LINE_N", "AG_HAS_RAIL", "PP_", "PB_", "PL_"];
        let mut missing = vec![];
        for line in src.lines() {
            let Some(rest) = line.strip_prefix("const ") else { continue };
            let Some((name, tail)) = rest.split_once(':') else { continue };
            let ty = tail.split('=').next().unwrap_or("").trim();
            let is_look = ty == "f32" || (ty.starts_with("vec") && ty.ends_with("<f32>"));
            if is_look && !structure.iter().any(|s| name.starts_with(s)) && !recorded.contains(name) {
                missing.push(name.to_owned());
            }
        }
        assert!(missing.is_empty(), "car look constants with no record (eo-agents/data/car-finishes.json or a set in records::SHADER_SETS): {missing:?}");
    }

    /// Another car record set (CM6's lamps, CM9's stickers): a constant the shader declares
    /// is set from it, one not declared yet is left for its step, and no constant is set
    /// by two sets.
    #[test]
    fn car_records_take_the_other_car_record_sets() {
        let src = crate::wgsl!("agents_draw.wgsl");
        let other = |wgsl: &str, value: &str| {
            RecordSet::parse(&format!(
                r#"{{"schema": "eo-material-records/1", "set": "car-other", "about": "test", "records": [{{"id": "car/other/a", "master": "decal", "source": "estimate, measured in CM9", "params": {{"x": {{"value": {value}, "wgsl": "{wgsl}"}}}}}}]}}"#
            ))
            .unwrap()
        };
        let both = |o: &RecordSet| apply_sets(&[(MODULE, records(), true), ("car-other.json", o, false)], src.to_owned());
        assert_eq!(both(&other("AG_CAR_NOT_YET_DECLARED", "0.5")).unwrap(), src, "a constant for a later shader pass is left");
        let out = both(&other("AG_CAR_LETTERING", "[0.1, 0.1, 0.1]")).unwrap_err();
        assert!(format!("{out:#}").contains("AG_CAR_LETTERING is set by two car record sets"), "{out:#}");
        let finishes = eo_agents::automotive::records::current().text.as_str();
        let (from, to) = (r#""wgsl": "AG_CAR_LETTERING""#, r#""wgsl": "AG_CAR_LETTERING_MOVED""#);
        assert_eq!(finishes.matches(from).count(), 1);
        let moved = RecordSet::parse(&finishes.replacen(from, to, 1)).unwrap();
        let out = apply_sets(&[(MODULE, &moved, false), ("car-other.json", &other("AG_CAR_LETTERING", "[0.1, 0.1, 0.1]"), false)], src.to_owned()).unwrap();
        assert!(out.contains("const AG_CAR_LETTERING: vec3<f32> = vec3<f32>(0.1, 0.1, 0.1);"), "a declared constant is set from the other set");
    }

    /// A changed record changes only its constant's literal, in the literal's form; a
    /// record naming a constant the shader does not declare is refused.
    #[test]
    fn car_records_rewrite_only_a_changed_constant() {
        let src = crate::wgsl!("agents_draw.wgsl");
        let text = eo_agents::automotive::records::current().text.as_str();
        let edit = |from: &str, to: &str| {
            assert_eq!(text.matches(from).count(), 1, "{from}");
            let l = eo_agents::automotive::records::load(&text.replacen(from, to, 1)).unwrap();
            apply_set(&l.set, src.to_owned())
        };
        let out = edit(r#""value": 0.04, "wgsl": "AG_CAR_COAT_NEW""#, r#""value": 0.05, "wgsl": "AG_CAR_COAT_NEW""#).unwrap();
        let changed: Vec<(&str, &str)> = src.lines().zip(out.lines()).filter(|(a, b)| a != b).collect();
        assert_eq!(changed.len(), 1, "{changed:?}");
        assert!(changed[0].1.starts_with("const AG_CAR_COAT_NEW: f32 = 0.05;"), "{changed:?}");
        let out = edit(r##""value": "#A6ABAF""##, r##""value": "#A0ABAF""##).unwrap();
        assert!(out.contains("const AG_MUNI_SILVER_SRGB: vec3<f32> = vec3<f32>(160.0, 171.0, 175.0) / 255.0;"));
        let out = edit(r#""value": [0.96, 0.94, 0.89], "wgsl": "AG_CAR_CHALK""#, r#""value": [0.1, 0.94, 1e-3], "wgsl": "AG_CAR_CHALK""#).unwrap();
        assert!(out.contains("const AG_CAR_CHALK: vec3<f32> = vec3<f32>(0.1, 0.94, 0.001);"), "{}", out.lines().find(|l| l.contains("AG_CAR_CHALK:")).unwrap());
        let e = format!("{:#}", edit(r#""wgsl": "AG_CAR_COAT_NEW""#, r#""wgsl": "AG_CAR_COAT_NOWHERE""#).unwrap_err());
        assert!(e.contains("AG_CAR_COAT_NOWHERE is declared 0 times"), "{e}");
    }

    #[test]
    fn car_records_write_literals_naga_reads_back() {
        for v in [0.04f32, 0.1, 1.0 / 3.0, 5100.0, 1e-7, 316.22778, 0.149, 3.447] {
            let s = write(v);
            assert_eq!(literal(&s).unwrap().to_bits(), v.to_bits(), "{v} -> {s}");
        }
    }

    /// The live preview: inside its scope a watched records text sets the constants.
    #[test]
    fn car_records_follow_the_watched_text_in_a_preview() {
        let text = eo_agents::automotive::records::current().text.replacen(r#""value": 0.04, "wgsl": "AG_CAR_COAT_NEW""#, r#""value": 0.05, "wgsl": "AG_CAR_COAT_NEW""#, 1);
        let src = crate::shader_src::scoped([(MODULE.to_owned(), text)].into(), || apply(crate::wgsl!("agents_draw.wgsl").to_owned()));
        assert!(src.contains("const AG_CAR_COAT_NEW: f32 = 0.05;"));
        assert!(apply(crate::wgsl!("agents_draw.wgsl").to_owned()).contains("const AG_CAR_COAT_NEW: f32 = 0.04;"), "outside the scope the run's records");
    }

    /// (`--car-live-look`) Every use of a live constant in a function body reads the table,
    /// at the row `look_rows` puts it in; no constant expression holds one; the later
    /// splices still find their places; the cars' module and the mixed one validate.
    #[test]
    fn live_glass_keeps_the_inside_mirror_cabin() {
        let source = live_source(include_str!("agents_draw.wgsl").to_owned(), &[]);
        assert!(source.contains("ag_live_ag_mirror_r()"));
        let draw = crate::car_windscreen::with_cabin(source);
        assert_eq!(draw.matches("ag_rc_mirror(g, in.agent, in.local)").count(), 1);
        assert!(draw.contains("fn ag_rc_mirror("));
    }

    #[test]
    fn car_records_live_look_reads_every_constant_from_the_table() {
        use crate::look::{ShaderFeatures, with_shader_features};
        assert!(!live_look(), "off by default");
        let f = ShaderFeatures { car_materials: true, car_reflections: true, car_finish: true, car_lamps: true, car_wet: true, ..ShaderFeatures::ALL };
        with_shader_features(f, || {
            for wear in [false, true] {
                let draw = live_source(apply(crate::look::sf_select(crate::wgsl!("agents_draw.wgsl"))), &[]);
                let draw = if wear { crate::car_wear::source_on(draw) } else { draw };
                let mut bare = vec![];
                each_use(&draw, |w, _| bare.extend(look_slots().iter().filter(|s| s.wgsl == w).map(|s| &s.wgsl)));
                assert!(bare.is_empty(), "read as constants: {bare:?}");
                for line in draw.lines().filter(|l| l.trim_start().starts_with("const ")) {
                    let rhs = line.split_once('=').map_or("", |(_, r)| r);
                    each_use(rhs, |w, _| assert!(look_slots().iter().all(|s| s.wgsl != w), "a constant expression keeps the launch value: {line}"));
                }
                for pipe in ["0u", "1u"] {
                    let src = format!(
                        "{}\n{}\n{}\n{}\n{}\n{}\n{}",
                        crate::agents::agents_city_source(),
                        crate::agents::people_shading_wgsl(),
                        crate::agents::car_wgsl(),
                        crate::wgsl!("agents_types.wgsl"),
                        crate::wgsl!("agents_common.wgsl"),
                        draw,
                        crate::look::sf_select(crate::wgsl!("sky_velocity.wgsl")),
                    )
                    .replacen("const AG_PIPE: u32 = 0u;", &format!("const AG_PIPE: u32 = {pipe};"), 1);
                    let src = if wear { format!("enable primitive_index;\n{src}") } else { src };
                    let module = wgpu::naga::front::wgsl::parse_str(&src).unwrap_or_else(|e| panic!("wear {wear}, AG_PIPE {pipe}: {}", e.emit_to_string(&src)));
                    wgpu::naga::valid::Validator::new(wgpu::naga::valid::ValidationFlags::all(), wgpu::naga::valid::Capabilities::all()).validate(&module).unwrap_or_else(|e| panic!("wear {wear}, AG_PIPE {pipe}: {e:?}"));
                }
            }
        });
    }

    /// Each constant's function reads the lane its value is in, counted from the buffer's end.
    #[test]
    fn car_records_live_look_rows_match_their_reads() {
        let mut store = LiveRecords::default();
        records::join_live(&mut store).unwrap();
        let rows = look_rows(&store);
        let src = live_source(apply(crate::wgsl!("agents_draw.wgsl").to_owned()), &[]);
        let mut seen = 0;
        for s in look_slots() {
            let Some(code) = src.lines().find(|l| l.starts_with(&format!("fn ag_live_{}()", s.wgsl.to_lowercase()))) else { continue };
            let back: usize = code.split("arrayLength(&materials) - ").nth(1).unwrap().split('u').next().unwrap().parse().unwrap();
            let row = &rows[PROFILE_TAIL + rows.len() - back];
            let lane = if code.contains("].base.") { row.base } else if code.contains("].emissive.") { row.emissive } else { row.params };
            let (_, declared) = declaration(&src, &s.wgsl).and_then(|(ty, rhs, _)| read(ty, rhs)).unwrap();
            assert_eq!(lane[..s.n], declared[..], "{}", s.wgsl);
            seen += 1;
        }
        println!("{} constants in {} rows, {seen} read by agents_draw.wgsl; launch only: {}", look_slots().len(), rows.len(), LAUNCH_ONLY.len());
        for name in LAUNCH_ONLY {
            assert_eq!(declared(&src, name).len(), 1, "{name}");
        }
        assert!(seen > 100);
        let watched = live_source(apply(crate::wgsl!("agents_draw.wgsl").to_owned()), &["car-paint.json"]);
        assert!(!watched.contains("ag_live_ag_cp_") && watched.contains("ag_live_ag_cg_"), "a preview's own set stays constants");
    }
}
