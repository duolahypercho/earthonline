//! Stickers and marks (Docs/CAR-MATERIALS-PLAN.md, step CM9): the sourced records in CM2's
//! shape, the sticker atlas' pin and its registration check, and the frames where each fleet
//! body carries them, checked against the bodies themselves.

use eo_agents::automotive::decals::{self, AtlasState, Exposure, Registration};
use eo_agents::catalog::AgentsJs;
use eo_agents::vehicles::{LampColours, cook_body_opts};
use eo_assets::material_record::{RecordSet, Status, status};
use glam::Vec3;

fn repo() -> std::path::PathBuf {
    eo_data::DataPaths::discover().expect("repository root").repo_root
}

fn sha256(bytes: &[u8]) -> String {
    use sha2::{Digest, Sha256};
    Sha256::digest(bytes).iter().map(|b| format!("{b:02x}")).collect()
}

/// The records load with CM2's parser (every value sourced, in bounds, no shader constant set
/// twice, no unknown field), all under car/decal or car/livery, drawn by the decal master, and
/// every shader constant is the stickers' own.
#[test]
fn car_decal_records_load_with_the_material_record_parser() {
    let set = RecordSet::parse(decals::CAR_DECALS).expect("car-decals.json");
    assert_eq!(set.set, "car-decals");
    assert!(set.records.len() >= 12, "{}", set.records.len());
    let mut estimates = 0;
    let mut cited = 0;
    for r in &set.records {
        assert!(r.id.starts_with("car/decal/") || r.id.starts_with("car/livery/"), "{}", r.id);
        assert_eq!(r.master, "decal", "{}", r.id);
        for (_, _, p) in r.all() {
            match status(r.source_of(p).expect("sourced")).expect("a source") {
                Status::Estimate { step } => {
                    assert_eq!(step, 9, "{}: estimates here are CM9's to measure", r.id);
                    estimates += 1;
                }
                _ => cited += 1,
            }
        }
    }
    for (w, r, _) in set.shader_constants() {
        assert!(w.starts_with("AG_CAR_DECAL_"), "{}: {w} is not one of the stickers' constants", r.id);
    }
    // 26 of 81 values are cited, measured or derived today; the rest are CM9's estimates,
    // owed street photographs (the plan's CM9 row)
    assert!(cited >= 25, "measured or cited values: {cited} (estimates {estimates})");
}

/// The plate rectangles the shader will read are each sticker's measured centre and size over
/// the 12 x 6 in plate, inside the plate and apart; the year colours follow the rotation the
/// Commons photographs show.
#[test]
fn registration_stickers_sit_where_measured_in_their_year_colour() {
    let set = decals::records().unwrap();
    let reg = Registration::from_records(&set).unwrap();
    for (id, rect, size) in [("car/decal/registration-year", reg.year_rect, reg.year_size), ("car/decal/registration-month", reg.month_rect, reg.month_size)] {
        let c = match &set.get(id).unwrap().param("plate_centre").unwrap().value {
            eo_assets::material_record::Value::Vector(v) => [v[0], v[1]],
            v => panic!("{v:?}"),
        };
        let want = [c[0] - size[0] / decals::PLATE_M[0] / 2.0, c[1] - size[1] / decals::PLATE_M[1] / 2.0, c[0] + size[0] / decals::PLATE_M[0] / 2.0, c[1] + size[1] / decals::PLATE_M[1] / 2.0];
        for k in 0..4 {
            assert!((rect[k] - want[k]).abs() < 0.002, "{id}: rect {rect:?}, centre and size give {want:?}");
            assert!((0.0..=1.0).contains(&rect[k]), "{id}: {rect:?}");
        }
    }
    assert!(reg.month_rect[2] < reg.year_rect[0], "month left of year");
    let named = |y: i32| decals::ROTATION[(y - reg.base_year).rem_euclid(5) as usize];
    for (year, colour) in [(2018, "orange"), (2019, "blue"), (2021, "red"), (2022, "green"), (2024, "blue"), (2025, "yellow"), (2026, "red"), (2027, "green")] {
        assert_eq!(named(year), colour, "{year}");
        assert_eq!(reg.year_colour(year), reg.colours[decals::ROTATION.iter().position(|c| *c == colour).unwrap()]);
    }
}

/// Chroma falls from whole to the recorded share at the ink's life and keeps falling; the edge
/// lifts only past the life; a flat face and a blue ink age faster, the cabin side slower.
#[test]
fn stickers_fade_and_lift_with_years_on_the_car() {
    let a = decals::Ageing::from_records(&decals::records().unwrap()).unwrap();
    let w0 = a.wear(0.0, Exposure::Vertical, false);
    assert_eq!((w0.chroma, w0.lift), (1.0, 0.0));
    let at_life = a.wear(a.life, Exposure::Vertical, false);
    assert!((at_life.chroma - a.chroma_at_life).abs() < 1e-9 && at_life.lift == 0.0);
    let mut last = 1.0;
    for y in 1..20 {
        let w = a.wear(y as f64, Exposure::Vertical, false);
        assert!(w.chroma < last && (0.0..=1.0).contains(&w.lift));
        last = w.chroma;
    }
    let y = 5.0;
    let v = a.wear(y, Exposure::Vertical, false);
    assert!(a.wear(y, Exposure::Flat, false).chroma < v.chroma);
    assert!(a.wear(y, Exposure::Vertical, true).chroma < v.chroma);
    assert!(a.wear(y, Exposure::BehindGlass, false).chroma > v.chroma);
    assert!(a.wear(a.life + 2.0, Exposure::Vertical, false).lift > 0.0);
}

/// The atlas pin: both files, every cell on the grid inside its gutter, sized from its
/// millimetres, drawn from a record, every record drawn; the digits' pitch fits the cell.
#[test]
fn the_sticker_atlas_pin_is_well_formed() {
    let set = decals::records().unwrap();
    let pin = decals::atlas().unwrap();
    pin.check(&set).unwrap();
    let digits = pin.cell("digits").expect("a digits cell");
    let (pitch, first) = (digits.glyph_pitch_mm.unwrap(), digits.first_glyph_mm.unwrap());
    assert!(first + 10.0 * pitch <= digits.size_mm[0] + pitch, "ten digits fit the cell");
    for year in 2015..=2027 {
        assert!(pin.cell(&format!("reg-year-{year}")).is_some(), "{year}");
    }
    let reg = Registration::from_records(&set).unwrap();
    let y = pin.cell("reg-year-2026").unwrap();
    assert!((y.size_mm[0] - reg.year_size[0] * 1000.0).abs() < 0.01 && (y.size_mm[1] - reg.year_size[1] * 1000.0).abs() < 0.01, "the year sticker is drawn at its measured size");
}

/// The atlas was drawn from the records, art and scripts as they are now: editing any of them
/// without drawing it again fails here.
#[test]
fn the_sticker_atlas_was_drawn_from_these_records() {
    let root = repo();
    let prov: serde_json::Value = serde_json::from_str(include_str!("../data/car-decals-atlas.provenance.json")).unwrap();
    let inputs = prov["inputs"].as_object().unwrap();
    assert!(inputs.contains_key("native/eo-agents/data/car-decals.json"));
    for (path, want) in inputs {
        let got = sha256(&std::fs::read(root.join(path)).unwrap_or_else(|e| panic!("{path}: {e}")));
        assert_eq!(&got, want.as_str().unwrap(), "{path} changed since the atlas was drawn: run make_art.py, then build_atlas.py --build");
    }
    let pin = decals::atlas().unwrap();
    for (k, f) in &pin.files {
        assert_eq!(prov["outputs"][&f.path].as_str(), Some(f.sha256.as_str()), "{k}");
    }
    assert!(prov["generator"].as_str().unwrap().starts_with("none"), "no image generator drew the atlas");
}

/// Registration: nothing fetched is a note; the pinned files are ready; a wrong file is refused.
#[test]
fn the_sticker_atlas_is_drawn_only_when_it_is_the_pinned_one() {
    let pin = decals::atlas().unwrap();
    let empty = std::env::temp_dir().join(format!("eo-car-decals-empty-{}", std::process::id()));
    std::fs::create_dir_all(&empty).unwrap();
    assert!(matches!(decals::atlas_state(&pin, Some(&empty)).unwrap(), AtlasState::NotFetched(n) if n.contains("car decals not fetched")));
    assert!(matches!(decals::atlas_state(&pin, None).unwrap(), AtlasState::NotFetched(_)));
    let Some(root) = decals::atlas_root(&repo()) else { return };
    match decals::atlas_state(&pin, Some(&root)).unwrap() {
        AtlasState::NotFetched(note) => eprintln!("{note}"),
        AtlasState::Ready(albedo, aux) => {
            // a copy with one byte changed, and a copy with one file only: both refused
            let bad = std::env::temp_dir().join(format!("eo-car-decals-bad-{}", std::process::id()));
            std::fs::create_dir_all(&bad).unwrap();
            let mut bytes = std::fs::read(&albedo).unwrap();
            let n = bytes.len();
            bytes[n / 2] ^= 1;
            std::fs::write(bad.join(&pin.files["albedo"].path), &bytes).unwrap();
            std::fs::copy(&aux, bad.join(&pin.files["aux"].path)).unwrap();
            let e = decals::atlas_state(&pin, Some(&bad)).unwrap_err();
            assert!(format!("{e:#}").contains("refused"), "{e:#}");
            std::fs::remove_file(bad.join(&pin.files["albedo"].path)).unwrap();
            assert!(decals::atlas_state(&pin, Some(&bad)).is_err(), "one file without the other");
            std::fs::remove_dir_all(&bad).ok();
        }
    }
    std::fs::remove_dir_all(&empty).ok();
}

/// Every frame belongs to the very GLB in the checkout and lies on it: its origin within 4 mm of
/// a triangle of the material kind it names, facing the same way; its axes orthonormal; each
/// rear plate's face 12 x 6 in.
#[test]
fn sticker_frames_lie_on_their_bodies() {
    let root = repo();
    let frames = decals::frames().unwrap();
    let js = AgentsJs::load().expect("agents JS export");
    let lamps = LampColours::from_js(&js);
    assert!(frames.bodies.len() >= 30, "{}", frames.bodies.len());
    let mut checked = 0;
    for (url, b) in &frames.bodies {
        let bytes = std::fs::read(root.join("public").join(url.trim_start_matches('/'))).unwrap_or_else(|e| panic!("{url}: {e}"));
        assert_eq!(sha256(&bytes), b.glb_sha256, "{url} changed since its frames were found: run scripts/assets/car-decals/frames.py");
        let body = cook_body_opts(&bytes, &lamps, true, false).unwrap_or_else(|e| panic!("{url}: {e:#}"));
        let tris: Vec<([Vec3; 3], String)> = body
            .opaque
            .chunks(3)
            .chain(body.glass.chunks(3))
            .map(|t| {
                let v = [0, 1, 2].map(|k| Vec3::from(body.vertices[t[k] as usize].pos));
                let local = (body.vertices[t[0] as usize].tag & 0xffff) as usize;
                (v, decals::kind_of(&body.material_names[local]))
            })
            .collect();
        for (name, f) in &b.frames {
            let (o, a, u, n) = (Vec3::from(f.origin), Vec3::from(f.across), Vec3::from(f.up), Vec3::from(f.normal));
            for v in [a, u, n] {
                assert!((v.length() - 1.0).abs() < 2e-3, "{url} {name}: not a unit axis");
            }
            assert!(a.dot(u).abs() < 2e-3 && a.dot(n).abs() < 2e-3 && u.dot(n).abs() < 2e-3, "{url} {name}: axes not square");
            assert!((u.cross(n) - a).length() < 3e-3, "{url} {name}: across is not up x normal");
            // (at a crease several triangles touch the origin: the one facing the frame's way counts)
            let mut near = vec![];
            for (t, kind) in &tris {
                if *kind != f.on {
                    continue;
                }
                let lo = t[0].min(t[1]).min(t[2]) - Vec3::splat(0.01);
                let hi = t[0].max(t[1]).max(t[2]) + Vec3::splat(0.01);
                if o.cmplt(lo).any() || o.cmpgt(hi).any() {
                    continue;
                }
                near.push((point_triangle(o, t), (t[1] - t[0]).cross(t[2] - t[0]).normalize_or_zero().dot(n).abs()));
            }
            let best = near.iter().map(|x| x.0).fold(f32::MAX, f32::min);
            let facing = near.iter().filter(|x| x.0 < best + 0.001).map(|x| x.1).fold(0.0f32, f32::max);
            assert!(best < 0.004, "{url} {name}: {best} m from any {} triangle", f.on);
            assert!(facing > 0.8, "{url} {name}: the frame's normal is {facing} off the surface's");
            checked += 1;
        }
        let plate = b.frames.get("rear_plate").unwrap_or_else(|| panic!("{url}: no rear plate"));
        let size = plate.size.unwrap();
        assert!((size[0] - 0.3048).abs() < 0.005 && (size[1] - 0.1524).abs() < 0.005, "{url}: plate {size:?}");
    }
    assert!(checked > 300, "{checked} frames");
}

/// The places each sticker may use exist on most bodies with a surface that suits it.
#[test]
fn most_bodies_offer_each_sticker_a_place() {
    let frames = decals::frames().unwrap();
    for (sticker, places, surfaces) in decals::PLACES {
        let offered = frames.bodies.values().filter(|b| places.iter().any(|p| b.frames.get(*p).is_some_and(|f| f.suits(surfaces)))).count();
        assert!(offered * 10 >= frames.bodies.len() * 8, "{sticker}: {offered} of {} bodies", frames.bodies.len());
    }
}

fn point_triangle(p: Vec3, t: &[Vec3; 3]) -> f32 {
    let (a, b, c) = (t[0], t[1], t[2]);
    let n = (b - a).cross(c - a);
    if n.length_squared() < 1e-14 {
        return f32::MAX;
    }
    let nn = n.normalize();
    let q = p - nn * (p - a).dot(nn);
    let inside = [(a, b), (b, c), (c, a)].iter().all(|(x, y)| (*y - *x).cross(q - *x).dot(n) >= 0.0);
    if inside {
        return (p - q).length();
    }
    [(a, b), (b, c), (c, a)]
        .iter()
        .map(|(x, y)| {
            let e = *y - *x;
            let t = ((p - *x).dot(e) / e.length_squared()).clamp(0.0, 1.0);
            (p - (*x + e * t)).length()
        })
        .fold(f32::MAX, f32::min)
}
