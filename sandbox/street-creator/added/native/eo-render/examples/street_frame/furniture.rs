//! Install the surveyed signs as native props. Keep the exported post and face
//! transforms, rather than running the citywide placement planner a second time.
#[path = "furniture_cache.rs"]
mod cache;
#[path = "clock.rs"]
mod clock;
#[path = "crossing_faces.rs"]
mod crossing_faces;
#[path = "hardware.rs"]
mod hardware;
#[path = "object_marker.rs"]
mod object_marker;
#[path = "optics.rs"]
mod optics;
#[path = "overhead.rs"]
mod overhead;
#[path = "furniture_profile.rs"]
mod profile;
#[path = "furniture_trees.rs"]
mod trees;
#[path = "furniture_turns.rs"]
mod turns;

use anyhow::{Context, Result, ensure};
use eo_props::{JsProps, Model, shop_lettering, sign_atlas};
use eo_render::{
    GpuContext, Renderer,
    props::{self, GpuPropInstance},
    props_lib::{self, PropLibrary},
};
use eo_street::sandbox::Patch;
use serde_json::{Value, json};
use std::{
    collections::{BTreeMap, BTreeSet},
    path::Path,
};

const CELL: usize = 112;
const SIDE: usize = props_lib::BIG_RES as usize;
const STOCK_ROWS: usize = 3;

fn standard_art(label: &str) -> Option<Value> {
    match label {
        "RIGHT LANE MUST TURN RIGHT" => Some(json!({"svg":"R3-7R"})),
        "PEDESTRIAN (SYM) XING/(45 LA-DN)" => {
            Some(json!({"stack":[{"svg":"W11-2"},{"svg":"W16-7PL","sizeIn":[24,12]}]}))
        }
        "(45 LA-DN)" => Some(json!({"svg":"W16-7PL"})),
        "SPEED LIMIT 15" | "SPEED LIMIT 20" | "SPEED LIMIT 30" => {
            // Replace only the numeral field specified by the project's
            // FHWA R2-1 layout. The stored 25 mph example must never leak in.
            let mut spec = sign_atlas::art::Manifest::get()
                .spec("faces", "speedLimit")?
                .clone();
            spec["replace"][0]["text"] = json!(label.strip_prefix("SPEED LIMIT ")?);
            Some(spec)
        }
        _ => None,
    }
}

fn legend(plate: &Value, label: &str) -> Result<Vec<(String, usize)>> {
    let category = plate["category"].as_str().context("category")?;
    let mut lines = Vec::new();
    let text = match category {
        "OTHER REGULATORY" if label == "EXC BUSES" && plate["code"] == "R(SF).0059" => {
            return Ok(vec![("EXC".into(), 19), ("BUSES".into(), 19)]);
        }
        "STREET CLEANING" => label
            .trim_start_matches("NPRK ")
            .trim_end_matches(" STCL")
            .to_owned(),
        "PARKING:RPP" | "PARKING" => {
            let (limit, times) = label.split_once(" PRK ").context("missing parking time")?;
            lines.push((limit.replace(" HR", " HOUR"), 17));
            lines.push(("PARKING".to_owned(), 14));
            times.replace(" EXC ", " EXCEPT ").replace("\"\"", "\"")
        }
        "TOW (TANSAT)" | "TOW (TANP ANY TIME)" => {
            return Ok(vec![
                ("TOW AWAY".into(), 15),
                (
                    if category == "TOW (TANSAT)" {
                        "NO STOPPING"
                    } else {
                        "NO PARKING"
                    }
                    .into(),
                    20,
                ),
                ("ANY TIME".into(), 17),
            ]);
        }
        "TRANSIT STOP" => {
            let routes = plate["routes"]
                .as_array()
                .context("missing transit routes")?;
            let names = routes
                .iter()
                .filter_map(Value::as_str)
                .collect::<Vec<_>>()
                .join("  ");
            ensure!(!names.is_empty(), "empty transit routes");
            return Ok(vec![
                ("MUNI".into(), 12),
                (names, 20),
                (
                    format!("STOP {}", plate["code"].as_str().context("stop ID")?),
                    8,
                ),
            ]);
        }
        _ if label == "(H/C SYM) PARK ONLY/MIN FINE $250" => {
            return Ok(vec![("MINIMUM FINE".into(), 9), ("$250".into(), 11)]);
        }
        _ if label == "NO RIGHT TURN (SYM) ON RED" => return Ok(vec![("ON RED".into(), 16)]),
        _ if label == "SCHOOL (SYM)/SCHOOL" => return Ok(vec![("SCHOOL".into(), 15)]),
        _ if label == "SCHOOL/SPEED LIMIT 15/WHEN CHILDREN ARE PRESENT" => {
            return Ok(vec![
                ("SCHOOL".into(), 11),
                ("SPEED LIMIT".into(), 10),
                ("15".into(), 29),
                ("WHEN CHILDREN".into(), 8),
                ("ARE PRESENT".into(), 8),
            ]);
        }
        _ if label.starts_with("MUNI ") && label.contains("FLAG") => {
            return Ok(vec![("MUNI".into(), 20)]);
        }
        _ => label
            .replace("NPRK", "NO PARKING")
            .replace(" PRK ", " PARKING ")
            .replace("NO RIGHT TURN (SYM)", "NO RIGHT TURN")
            .replace("NO LEFT TURN (SYM)", "NO LEFT TURN")
            .replace("TA (SYM)", "TOW AWAY")
            .replace("PLO", "PASSENGER LOADING ONLY")
            .replace(" EXC ", " EXCEPT ")
            .replace("/", " / "),
    };
    let mut wrapped = Vec::<String>::new();
    for word in text.split_whitespace() {
        if let Some(line) = wrapped
            .last_mut()
            .filter(|line| line.len() + word.len() < 16)
        {
            line.push(' ');
            line.push_str(word);
        } else {
            wrapped.push(word.to_owned());
        }
    }
    lines.extend(wrapped.into_iter().map(|text| (text, 10)));
    if category == "STREET CLEANING" {
        lines.push(("STREET SWEEPING".to_owned(), 8));
    }
    Ok(lines)
}

fn draw_legend(
    art: &sign_atlas::art::SignArt,
    letters: &shop_lettering::LetterFonts,
    target: &mut [u8],
    x: usize,
    y: usize,
    plate: &Value,
    label: &str,
) -> Result<()> {
    let category = plate["category"].as_str().context("category")?;
    let (background, ink) = match category {
        "STREET CLEANING" | "PARKING:NPRK ANY TIME" | "TOW (TANSAT)" | "TOW (TANP ANY TIME)" => {
            ("white", "red")
        }
        "PARKING:RPP" | "PARKING" => ("white", "green"),
        _ if label.starts_with("(H/C SYM)")
            || label.starts_with("MUNI ") && label.contains("FLAG") =>
        {
            ("blue", "white")
        }
        _ if label == "SCHOOL (SYM)/SCHOOL" => ("yellow", "black"),
        _ if label.starts_with("NPPZ") || label.starts_with("TANS") => ("white", "red"),
        _ if plate["sign_class"] == "GUIDE" => ("green", "white"),
        _ if plate["sign_class"] == "WARNING" => ("yellow", "black"),
        _ if label.contains("TA (SYM)") || label.starts_with("NPRK") => ("white", "red"),
        _ => ("white", "black"),
    };
    let bg = art.colour(background)?;
    let fg = art.colour(ink)?;
    // Keep the verified pictogram but reserve the lower field for the actual
    // restriction. No example hours, permit numbers or fine amounts survive.
    let symbol = if art.is_fallback() {
        None
    } else {
        match (category, label) {
            ("STREET CLEANING", _) => Some((json!({"layout":"R30B(CA)"}), 13.5 / 24., 52)),
            (_, "(H/C SYM) PARK ONLY/MIN FINE $250") => {
                Some((json!({"layout":"R99(CA)"}), 16.6 / 18., 85))
            }
            (_, "NO RIGHT TURN (SYM) ON RED") => Some((json!({"svg":"R3-1"}), 1., 77)),
            (_, "SCHOOL (SYM)/SCHOOL") => Some((json!({"svg":"S1-1"}), 1., 77)),
            _ => None,
        }
    };
    let header = symbol.as_ref().map_or(0, |s| s.2);
    let mut put = |u: usize, v: usize, c: [u8; 4]| {
        let p = ((y + v) * SIDE + x + u) * 4;
        target[p..p + 4].copy_from_slice(&c);
    };
    for v in 0..CELL {
        for u in 0..CELL {
            let margin = u.min(v).min(CELL - 1 - u).min(CELL - 1 - v);
            put(u, v, if (3..5).contains(&margin) { fg } else { bg });
        }
    }
    let mut lines = legend(plate, label)?;
    if art.is_fallback() {
        let fallback = match (category, label) {
            ("STREET CLEANING", _) => Some("NO PARKING"),
            (_, "(H/C SYM) PARK ONLY/MIN FINE $250") => Some("ACCESSIBLE PARKING ONLY"),
            (_, "NO RIGHT TURN (SYM) ON RED") => Some("NO RIGHT TURN"),
            _ => None,
        };
        if let Some(text) = fallback {
            lines.insert(0, (text.to_owned(), 16));
        }
    }
    let total = lines.iter().map(|line| line.1).sum::<usize>();
    ensure!(total > 0 && total < 140, "unreasonable legend length");
    let usable = (CELL - 16 - header).min(total * 2);
    let mut top = header + (CELL - header - usable) / 2;
    for (i, (text, weight)) in lines.iter().enumerate() {
        let h = (usable * weight / total).max(1);
        let banner = i == 0 && (category == "TRANSIT STOP" || category.starts_with("TOW ("));
        let school = i == 0 && label.starts_with("SCHOOL/SPEED LIMIT");
        let field = if banner {
            art.colour("red")?
        } else if school {
            art.colour("yellow")?
        } else {
            bg
        };
        let ink = if banner { art.colour("white")? } else { fg };
        let mask = shop_lettering::rasterise_cell(
            letters,
            &shop_lettering::CellSpec {
                text,
                face: shop_lettering::FACE_CONDENSED,
                stacked: false,
                aspect: (CELL - 14) as f32 / h as f32,
            },
        )
        .with_context(|| format!("missing sign glyph for {text}"))?;
        let mut any = false;
        for v in 0..h {
            for u in 0..CELL - 14 {
                let src = ((v * shop_lettering::CELL_H as usize / h)
                    * shop_lettering::CELL_W as usize
                    + u * shop_lettering::CELL_W as usize / (CELL - 14))
                    * 2;
                let alpha = mask[src] as u16;
                any |= alpha > 0;
                let colour = std::array::from_fn(|k| {
                    ((ink[k] as u16 * alpha + field[k] as u16 * (255 - alpha)) / 255) as u8
                });
                put(7 + u, top + v, colour);
            }
        }
        ensure!(any, "empty sign glyphs for {text}");
        top += h;
    }
    if let Some((spec, crop, rows)) = symbol {
        draw_official(art, &spec, target, x, y, crop, rows)?;
    }
    Ok(())
}

fn draw_official(
    art: &sign_atlas::art::SignArt,
    spec: &Value,
    target: &mut [u8],
    x: usize,
    y: usize,
    crop: f64,
    rows: usize,
) -> Result<()> {
    let png = sign_atlas::art::render_spec_png(art, spec, CELL as u32)?;
    let mut reader = png::Decoder::new(std::io::Cursor::new(png)).read_info()?;
    let mut pixels = vec![
        0;
        reader
            .output_buffer_size()
            .context("invalid sign image size")?
    ];
    let frame = reader.next_frame(&mut pixels)?;
    let (w, h) = (frame.width as usize, frame.height as usize);
    ensure!(
        frame.color_type == png::ColorType::Rgba && w > 0 && h > 0,
        "expected nonempty RGBA sign"
    );
    let height = (h as f64 * crop).floor() as usize;
    for v in 0..rows {
        for u in 0..CELL {
            let src = (v * height / rows * w + u * w / CELL) * 4;
            let dst = ((y + v) * SIDE + x + u) * 4;
            if rows == CELL || pixels[src + 3] > 0 {
                target[dst..dst + 4].copy_from_slice(&pixels[src..src + 4]);
            }
        }
    }
    Ok(())
}

pub(super) struct Library {
    loading: Option<std::thread::JoinHandle<Result<ReadyLibrary>>>,
    ready: Option<ReadyLibrary>,
}

impl Library {
    pub fn new(
        art_root: Option<&Path>,
        signals: bool,
        with_trees: bool,
        output: &Path,
    ) -> Result<Self> {
        let art = art_root.map(Path::to_owned);
        let output = output.to_owned();
        // The base library is independent of the street solve. Join before the
        // first patch adds its own signs or uses any model slot.
        let loading = std::thread::Builder::new()
            .name("street-furniture".into())
            .spawn(move || ReadyLibrary::cook(art.as_deref(), signals, with_trees, &output))?;
        Ok(Self {
            loading: Some(loading),
            ready: None,
        })
    }

    fn ready(&mut self) -> Result<&mut ReadyLibrary> {
        if let Some(worker) = self.loading.take() {
            self.ready = Some(
                worker
                    .join()
                    .map_err(|_| anyhow::anyhow!("furniture cooker panicked"))??,
            );
        }
        self.ready.as_mut().context("missing furniture library")
    }

    pub fn finish(&mut self) -> Result<()> {
        self.ready()?.finish()
    }
}

impl Drop for Library {
    fn drop(&mut self) {
        if let Some(worker) = self.loading.take() {
            let _ = worker.join();
        }
    }
}

struct ReadyLibrary {
    lib: PropLibrary,
    source: JsProps,
    fonts: sign_atlas::art::SignArt,
    letters: shop_lettering::LetterFonts,
    by_label: BTreeMap<(String, String), u32>,
    tiles: Vec<[f32; 4]>,
    pipe_radius: f64,
    optics: Option<optics::Optics>,
    mounts: [u32; 4],
    shoe: u32,
    trees: Option<trees::Forms>,
}

impl ReadyLibrary {
    fn cook(
        art_root: Option<&Path>,
        signals: bool,
        with_trees: bool,
        output: &Path,
    ) -> Result<Self> {
        let mut timer = profile::Timer::start();
        let mut repo = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
        let mut source = JsProps::from_gz(eo_props::data::PROPS_JS_GZ)?;
        // With a project data root, install the same verified signal meshes
        // and lens images that the shared prop cooker uses in the game.
        if signals && std::env::var_os("EO_REPO_ROOT").is_some() {
            repo = eo_data::DataPaths::discover()?.repo_root;
            eo_props::signal_models::set_signal_models(true);
            let models =
                eo_props::signal_models::active().context("missing signal model provenance")?;
            source.street_props.extend(models.props.clone());
        }
        let pipe_radius = source.consts["signPostRadiusM"]
            .as_f64()
            .context("sign post radius")?;
        ensure!(pipe_radius > 0., "invalid library pole radius");
        let lens =
            eo_data::CaStandards::bundled()?.metric_key("signal-lens-size", "circularNewFaces")?;
        timer.mark("manifest");
        let cache = cache::Cache::open(output, &repo, &source);
        let local = cache.as_ref().map(|cache| cache.root.as_path());
        timer.mark("cache source verification");
        let ez = with_trees
            .then(|| eo_props::eztree::cook_all_with(None, 4))
            .transpose()?;
        timer.mark("ez-tree");
        let extras = eo_render::props_lib2::LibExtras {
            ez: ez.as_deref(),
            species_lod: with_trees,
            ..Default::default()
        };
        let mut lib = PropLibrary::load_full(&repo, &source, lens, &extras, [0.; 4], local)?;
        drop(cache);
        timer.mark("prop library");
        let trees = ez
            .as_ref()
            .map(|ez| trees::Forms::cook(&mut lib, ez))
            .transpose()?;
        if signals && eo_props::signal_models::active().is_some() {
            for key in ["signalHead", "pedHead"] {
                let prop = source.street_prop(key)?;
                ensure!(
                    lib.sources.iter().any(|s| s.contains(&prop.path)),
                    "missing verified {key}"
                );
                println!("native signal model: {}", prop.path);
            }
        }
        for model in [Model::SignPost, Model::SignPlate] {
            let mesh = lib.models[model as usize].meshes[0];
            ensure!(
                mesh != props_lib::NONE && (mesh as usize) < lib.meshes.len(),
                "missing sign model"
            );
        }
        timer.mark("tree forms");
        let fonts = if let Some(root) = art_root {
            sign_atlas::art::SignArt::load(root)?
        } else {
            sign_atlas::art::SignArt::load_fallback().context("sign art fonts")?
        };
        let letters =
            shop_lettering::LetterFonts::system().context("no lettering font available")?;
        timer.mark("art verification");
        let stock = if fonts.is_fallback() {
            sign_atlas::sign_face_atlas(&source, &fonts.fonts)?
        } else {
            let atlases = sign_atlas::cook_sign_atlases_with(
                &source,
                &fonts.fonts,
                &[],
                ["", ""],
                Some(&fonts),
            )?;
            atlases.faces
        };
        println!(
            "sign art: {}",
            if fonts.is_fallback() {
                "built-in drawings"
            } else {
                "verified FHWA and Caltrans artwork, Overpass"
            }
        );
        ensure!(
            stock.width as usize == SIDE && stock.height as usize == SIDE,
            "sign atlas resolution mismatch"
        );
        ensure!(
            stock.tiles.len() <= STOCK_ROWS * sign_atlas::SIGN_FACE_COLUMNS as usize,
            "stock sign atlas too tall"
        );
        lib.big_layers[1] = stock.rgba;
        timer.mark("stock atlas");
        let mounts = hardware::cook(&mut lib)?;
        let shoe=hardware::delineator_shoe(&mut lib);
        let optics = signals
            .then(|| optics::Optics::cook(&mut lib))
            .transpose()?;
        timer.mark("optics");
        Ok(Self {
            shoe,
            mounts,
            optics,
            trees,
            lib,
            source,
            fonts,
            letters,
            by_label: BTreeMap::new(),
            tiles: stock.tiles,
            pipe_radius,
        })
    }

    fn face(&mut self, category: &str, label: &str, plate: &Value) -> Result<(u32, &'static str)> {
        // Only use an inventory design when the recorded legend agrees with
        // its actual wording and direction. Other restrictions keep their text.
        let name = match (category, label) {
            ("STOP", "STOP") => Some("stop"),
            ("ALL WAY", "ALL WAY") => Some("allWay"),
            ("ONE WAY(RA)", "ONE WAY (RA)") => Some("oneWayRight"),
            ("ONE WAY(LA)", "ONE WAY (LA)") => Some("oneWayLeft"),
            ("SPEED LIMIT", "SPEED LIMIT 25") => Some("speedLimit"),
            ("NO LEFT TURN", "NO LEFT TURN (SYM)") => Some("noLeftTurn"),
            ("NO RIGHT TURN", "NO RIGHT TURN (SYM)") => Some("noRightTurn"),
            ("PARKING:NPRK ANY TIME", "NPRK ANY TIME") => Some("noParking"),
            ("OTHER REGULATORY", "DO NOT ENTER") => Some("doNotEnter"),
            ("OTHER WARNING", "PEDESTRIAN (SYM)") => Some("pedestrian"),
            ("SCHOOL", "SCHOOL (SYM) XING/(45 LA-DN)") => Some("school"),
            ("OTHER WARNING", "SPEED HUMP") => Some("warning"),
            ("OTHER REGULATORY", "NO DBL PKG ANY TIME COMMERCIAL VEH INCLUDED") => {
                Some("noDoubleParking")
            }
            ("SCHOOL AHEAD", "SCHOOL  (SYM) AHEAD") => Some("schoolAhead"),
            ("BIKE GUIDE", "BIKE (SYM) BIKE ROUTE") => Some("bikeGuide"),
            ("PARKING", "1 HR PRK 7AM-6PM EXC SUN") => Some("timeParking"),
            _ => None,
        };
        if let Some(name) = name {
            let id = self
                .source
                .signs
                .faces
                .iter()
                .position(|f| f == name)
                .context(name)?;
            return Ok((id as u32, "inventory"));
        }
        let spec = if self.fonts.is_fallback() {
            None
        } else {
            standard_art(label)
        };
        let turn = turns::Turn::from_record(plate, label);
        let marker = object_marker::Marker::from_record(plate, label);
        let crossing = crossing_faces::artwork(plate, label);
        let kind = match category {
            _ if turn.is_some() => "turn_symbol",
            _ if marker.is_some() => "object_marker",
            _ if crossing.is_some() => "crossing_legend",
            _ if label.starts_with("TYPE P ") => "unidentified",
            "STREET NAME" => "street_name",
            "PROVISIONAL" => "unidentified",
            "STREET CLEANING" | "PARKING:RPP" | "PARKING" => "parking_legend",
            _ if label == "(H/C SYM) PARK ONLY/MIN FINE $250" => "accessible_legend",
            "TRANSIT STOP" => "transit_legend",
            _ if spec.is_some() => "official_art",
            _ => "recorded_text",
        };
        let key = (
            category.to_owned(),
            if let Some(turn) = turn {
                format!("{turn:?} {}", plate["size"])
            } else if crossing.is_some() {
                format!("{} {} {} {}", label, plate["code"], plate["size"], plate["arrow_dir"])
            } else if kind == "object_marker" || kind == "unidentified" {
                format!("{} {} {}", label, plate["code"], plate["size"])
            } else if kind == "transit_legend" {
                format!("{} {}", label, plate["code"])
            } else {
                label.to_owned()
            },
        );
        if let Some(&id) = self.by_label.get(&key) {
            return Ok((id, kind));
        }
        let id = self.tiles.len() as u32;
        let column = self.by_label.len() % (SIDE / CELL);
        let row = self.by_label.len() / (SIDE / CELL);
        let x = column * CELL;
        let y = STOCK_ROWS * sign_atlas::SIGN_FACE_CELL as usize + row * CELL;
        ensure!(y + CELL <= SIDE, "sign atlas capacity exceeded");
        let target = &mut self.lib.big_layers[1];
        if kind == "street_name" {
            let title = label
                .split_whitespace()
                .map(|word| {
                    let mut letters = word.chars();
                    let first = letters.next().unwrap_or_default();
                    format!("{first}{}", letters.as_str().to_lowercase())
                })
                .collect::<Vec<_>>()
                .join(" ");
            let (blade, _) = sign_atlas::street_name_atlas(&[title], &self.fonts.fonts)?;
            for v in 0..CELL {
                for u in 0..CELL {
                    let c = blade.pixel((u * 2) as u32, (v / 2) as u32);
                    let pos = ((y + v) * SIDE + x + u) * 4;
                    target[pos..pos + 4].copy_from_slice(&c);
                }
            }
        } else if let Some(turn) = turn {
            let size: [f64; 2] = serde_json::from_value(plate["size"].clone())?;
            turns::draw(&self.fonts, &self.letters, turn, size, target, x, y)?;
        } else if let Some(art) = crossing {
            let size = serde_json::from_value(plate["size"].clone())?;
            crossing_faces::draw(art, &self.letters, size, target, x, y)?;
        } else if let Some(spec) = spec {
            draw_official(&self.fonts, &spec, target, x, y, 1., CELL)?;
        } else if let Some(marker) = marker {
            marker.draw(&self.fonts, target, x, y);
        } else if kind == "unidentified" {
            for v in 0..CELL {
                let start = ((y + v) * SIDE + x) * 4;
                for p in target[start..start + CELL * 4].chunks_exact_mut(4) {
                    p.copy_from_slice(&[186, 185, 180, 255]);
                }
            }
        } else {
            draw_legend(&self.fonts, &self.letters, target, x, y, plate, label)?;
        }
        let side = SIDE as f32;
        let span = (CELL - 2) as f32 / side;
        self.tiles.push([
            (x + 1) as f32 / side,
            1. - (y + CELL - 1) as f32 / side,
            span,
            span,
        ]);
        self.by_label.insert(key, id);
        Ok((id, kind))
    }

    pub fn finish(&mut self) -> Result<()> {
        let count = self.lib.face_count as usize;
        let back = self.lib.faces[count];
        self.lib.faces.truncate(count);
        self.lib.faces.resize(self.tiles.len(), [1.0; 4]);
        self.lib.faces.push(back);
        self.lib.faces.extend(&self.tiles);
        self.lib.face_count = self.tiles.len() as u32;
        ensure!(
            self.lib.faces.len() == 2 * self.tiles.len() + 1,
            "invalid atlas tables"
        );
        ensure!(
            self.tiles.iter().all(|tile| tile[2] > 0. && tile[3] > 0.),
            "empty sign tile"
        );
        println!(
            "{} native face slots, {} recorded legends",
            self.lib.face_count,
            self.by_label.len()
        );
        profile::library(self);
        Ok(())
    }
}

#[derive(Default)]
pub(super) struct Signs {
    instances: Vec<GpuPropInstance>,
    counts: BTreeMap<&'static str, usize>,
    posts: usize,
    countdown_mounts: usize,
    shoes: usize,
    overhead: usize,
    paired: usize,
    channels: usize,
    plate_ids: BTreeSet<String>,
    signal_poles: usize,
    signal_heads: usize,
    masts: usize,
    protected: usize,
    clock: Option<clock::Clock>,
    displays: Vec<(GpuPropInstance, bool)>,
    trees: Value,
}

#[cfg(test)]
#[test]
fn flexible_base_is_a_required_part_and_a_shared_countdown_is_not_a_second_post() {
    let mut scene = Signs::default();
    scene.posts = 1;
    scene.shoes = 1;
    scene.countdown_mounts = 1;
    scene.plate_ids.extend(["island".to_string(), "crossing".to_string()]);
    let shoe = 17;
    for model in [2, 3, 3, shoe] {
        scene.instances.push(GpuPropInstance { model, ..Default::default() });
    }
    assert!(scene.check_hardware(2, shoe, true).is_ok());
    scene.instances.pop();
    assert!(scene.check_hardware(2, shoe, true).is_err());
    scene.instances.push(GpuPropInstance { model: 2, ..Default::default() });
    assert!(scene.check_hardware(2, shoe, true).is_err());
}

impl Signs {
    fn check_hardware(&self, supports: usize, shoe_model: u32, signals: bool) -> Result<()> {
        let sleeves = self.overhead * if signals { 2 } else { 4 };
        let expected = self.posts + self.shoes + self.plate_ids.len() + 2 * self.channels + sleeves;
        let shoes = self.instances.iter().filter(|p| p.model == shoe_model).count();
        ensure!(
            self.posts + self.overhead + self.countdown_mounts == supports
                && self.instances.len() == expected && shoes == self.shoes,
            "invalid sign assembly: {} of {expected} parts, {shoes} of {} delineator shoes, {} of {supports} supports",
            self.instances.len(), self.shoes, self.posts + self.overhead + self.countdown_mounts
        );
        Ok(())
    }

    pub(super) fn add_canopy(
        &mut self,
        library: &mut Library,
        origin: [f64; 3],
        samples: &[[i32; 4]],
        hillside: &[[i32; 4]],
    ) -> Result<()> {
        let forms = library
            .ready()?
            .trees
            .as_ref()
            .context("missing canopy library")?;
        trees::canopy(&mut self.instances, forms, origin, samples)?;
        self.trees["context"] = json!(samples.len());
        trees::canopy(&mut self.instances, forms, origin, hillside)?;
        self.trees["hillside"] = json!(hillside.len());
        Ok(())
    }

    pub fn collect(
        patch: &Patch,
        library: &mut Library,
        contract: Option<&Path>,
        signs: bool,
        tree_folder: Option<&Path>,
    ) -> Result<Self> {
        let library = library.ready()?;
        let mut timer = profile::Timer::start();
        let mut result = Self::default();
        let mut supports = BTreeSet::new();
        let mut attachments = Vec::new();
        for post in patch.furniture["props"]
            .as_array()
            .context("missing props")?
        {
            if !signs || post["kind"] != "sign" {
                continue;
            }
            let id = post["id"].as_str().context("missing post ID")?;
            ensure!(supports.insert(id), "duplicate sign support {id}");
            let plates = post["plates"].as_array().context("missing plates")?;
            ensure!(!plates.is_empty(), "empty support {id}");
            let [east, north, up]: [f64; 3] = serde_json::from_value(post["pos_xyz"].clone())?;
            let [x, y, z] = [
                patch.origin[0] + east,
                patch.origin[1] + up,
                patch.origin[2] - north,
            ];
            let height = post["height_m"].as_f64().context("support height")?;
            let radius = post["radius_m"].as_f64().context("support radius")?;
            ensure!(
                height > 0. && radius > 0. && [x, y, z].into_iter().all(f64::is_finite),
                "invalid support {id}"
            );
            let mount = post
                .get("mast_attachment")
                .map(|_| overhead::Mount::read(patch, post))
                .transpose()?;
            let receiver = post.get("ped_attachment");
            if let Some(a) = receiver {
                result.countdown_mounts += usize::from(contract.is_some());
                let signal = patch.furniture["props"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .find(|p| p["id"] == a["signal_id"])
                    .context("missing countdown pole")?;
                ensure!(
                    mount.is_none()
                        && plates.len() == 1
                        && signal["subtype"] == "PedCountdown"
                        && signal["crosswalk_id"] == a["crosswalk_id"]
                        && signal["pos_xyz"] == post["pos_xyz"]
                        && signal["height_m"] == post["height_m"]
                        && signal["radius_m"] == post["radius_m"],
                    "pedestrian sign detached from countdown {id}"
                );
            }
            let is_delineator = plates.iter().any(|plate| {
                plate["support"] == "DELINEATOR BASE SAFE HIT" && plate["code"] == "R1-6.0001"
            });
            if is_delineator {
                ensure!(plates.len() == 1 && mount.is_none() && receiver.is_none(),
                    "delineator needs its own post and one flexible base on {id}");
                result.shoes += 1;
            }
            if let Some(m) = &mount {
                ensure!(plates.len() == 1, "ambiguous arm station");
                if contract.is_none() {
                    m.support(&mut result.instances, [x, y, z], radius, library);
                }
                result.overhead += 1;
            } else if receiver.is_none() || contract.is_none() {
                let width = (radius / library.pipe_radius) as f32;
                result.instances.push(GpuPropInstance {
                    pos: [x as f32, y as f32, z as f32],
                    scale: [width, height as f32, width],
                    model: Model::SignPost as u32,
                    ..Default::default()
                });
                result.posts += 1;
            }
            let mut stops = Vec::new();
            let mut plaques = Vec::new();
            for plate in plates {
                let plaque_id = plate["id"].as_str().context("missing plate ID")?;
                ensure!(
                    result.plate_ids.insert(plaque_id.into()),
                    "duplicate plate {plaque_id}"
                );
                let label = plate["label"].as_str().context("missing legend")?;
                let category = plate["category"]
                    .as_str()
                    .context("missing sign category")?;
                let [dx, north]: [f64; 2] = serde_json::from_value(plate["face"].clone())?;
                let dz = -north;
                let [w, h]: [f64; 2] = serde_json::from_value(plate["size"].clone())?;
                let center = plate["center_m"].as_f64().context("plate elevation")?;
                ensure!(
                    (dx.hypot(dz) - 1.).abs() < 1e-5
                        && w > 0.
                        && h > 0.
                        && center > 0.
                        && center <= height,
                    "invalid plate geometry {plaque_id}"
                );
                let (variant, class) = library.face(category, label, plate)?;
                *result.counts.entry(class).or_default() += 1;
                let [x, board_y, z] = mount.as_ref().map_or([x, y + center, z], |m| m.center());
                let face_offset = if let Some(a) = receiver {
                    let v = a["face_offset_m"]
                        .as_f64()
                        .context("pedestrian plate offset")?;
                    ensure!(
                        (v - radius - 0.034).abs() < 1e-6,
                        "disconnected countdown sign channel"
                    );
                    v
                } else {
                    mount.as_ref().map_or(hardware::FACE, |m| m.offset)
                };
                ensure!((board_y - y - center).abs() < 0.001, "invalid board height");
                let instance = GpuPropInstance {
                    pos: [
                        (x + face_offset * dx) as f32,
                        board_y as f32,
                        (z + face_offset * dz) as f32,
                    ],
                    yaw: dx.atan2(dz) as f32,
                    scale: [w as f32, h as f32, 1.],
                    model: Model::SignPlate as u32,
                    variant,
                    ..Default::default()
                };
                // Native +Z faces the reader. The exporter stores ENU,
                // so its north component must point toward game -Z.
                let [px, _, pz] = instance.pos.map(f64::from);
                let normal = [f64::from(instance.yaw).sin(), f64::from(instance.yaw).cos()];
                let face_distance = (px - x) * dx + (pz - z) * dz;
                ensure!(
                    (normal[0] - dx).hypot(normal[1] - dz) < 1e-5
                        && (face_distance - face_offset).abs() < 0.001,
                    "plate facing or datum mismatch {plaque_id}"
                );
                if is_delineator {
                    ensure!((center-h/2.-0.06).abs()<0.001 && receiver.is_none() && mount.is_none(),
                        "incorrect delineator mounting height");
                    result.instances.push(GpuPropInstance {
                        pos:[x as f32,y as f32,z as f32],yaw:instance.yaw,scale:[1.;3],
                        model:library.shoe,..Default::default()
                    });
                }
                if let Some(m) = &mount {
                    m.install(&mut result.instances, instance, library.mounts)?;
                    result.channels += 2;
                    result.instances.push(instance);
                    continue;
                }
                // Check the actual single-precision transforms. Native posts
                // have five sides at the far LOD. Their inscribed circle is
                // the conservative contact test for any plate yaw.
                let project = |p: [f32; 3], depth: f32| {
                    let (sin, cos) = instance.yaw.sin_cos();
                    [p[0] + depth * sin, p[2] + depth * cos]
                };
                let seat = [x as f32, y as f32, z as f32];
                // A countdown pole is wider and tapered. Recess the inner
                // flange inside its shaft and meet the actual panel back.
                let backset = face_offset - hardware::FACE;
                let stretch = if receiver.is_some() {
                    (backset + hardware::FLANGE) / (hardware::FLANGE - hardware::ROOT)
                } else {
                    1.0
                };
                let shift = backset + (1.0 - stretch) * hardware::FLANGE;
                let root = project(seat, (shift + stretch * hardware::ROOT) as f32);
                let flange = project(seat, (shift + stretch * hardware::FLANGE) as f32);
                let back = project(instance.pos, -0.003);
                let at_shaft = (root[0] - seat[0]).hypot(root[1] - seat[2]);
                let contact = (flange[0] - back[0]) * normal[0] as f32
                    + (flange[1] - back[1]) * normal[1] as f32;
                ensure!(
                    at_shaft < (radius * (std::f64::consts::PI / 5.).cos()) as f32 && contact > 0.0,
                    "sign hardware separation {plaque_id}"
                );
                let offsets: &[f64] = if object_marker::Marker::from_record(plate, label).is_some()
                {
                    &[-15. / 36., 0., 15. / 36.]
                } else if h > 0.29 {
                    &[-0.27, 0.27]
                } else {
                    &[0.]
                };
                for &fraction in offsets {
                    let at = center + fraction * h;
                    ensure!(
                        at > 0.
                            && at < height
                            && radius > hardware::ROOT
                            && radius < hardware::BACK,
                        "detached sign hardware {plaque_id}"
                    );
                    let place =
                        |m: f64| [(x + m * dx) as f32, (y + at) as f32, (z + m * dz) as f32];
                    let [channel, bolt, _, _] = library.mounts;
                    result.instances.push(GpuPropInstance {
                        pos: place(shift),
                        yaw: instance.yaw,
                        scale: [w as f32, 1., stretch as f32],
                        model: channel,
                        ..Default::default()
                    });
                    result.instances.push(GpuPropInstance {
                        pos: place(backset),
                        yaw: instance.yaw,
                        scale: [1.; 3],
                        model: bolt,
                        ..Default::default()
                    });
                    result.channels += 1;
                }
                let extent = (center - h / 2., center + h / 2., [dx, dz]);
                match category {
                    "STOP" => stops.push(extent),
                    "ALL WAY" => plaques.push(extent),
                    _ => {}
                }
                result.instances.push(instance);
            }
            if let Some(m) = mount {
                attachments.push(m);
            }
            for plaque in plaques {
                ensure!(
                    stops
                        .iter()
                        .filter(|stop| stop.2 == plaque.2 && stop.0 > plaque.1)
                        .count()
                        == 1,
                    "ALL WAY without one matching STOP above on {id}"
                );
                result.paired += 1;
            }
        }
        ensure!(!signs || !supports.is_empty(), "missing sign supports");
        result.check_hardware(supports.len(), library.shoe, contract.is_some())?;
        println!(
            "signs: {} posts, {} plates, {} paired STOP and ALL WAY, {} attached channels, {:?}",
            result.posts,
            result.plate_ids.len(),
            result.paired,
            result.channels,
            result.counts
        );
        timer.mark("recorded faces");
        if let Some(path) = contract {
            result.add_signals(patch, library, path, &attachments)?;
        }
        for arm in &attachments {
            arm.check(&result.instances)?;
        }
        println!("{} boards on shared mast arms", attachments.len());
        if let Some(path) = tree_folder {
            let forms = library
                .trees
                .as_ref()
                .context("missing street tree library")?;
            result.trees = trees::add(&mut result.instances, patch, &library.lib, forms, path)?;
        }
        timer.mark("signals and trees");
        profile::instances(&result, library, patch.camera.len())?;
        Ok(result)
    }

    fn add_signals(
        &mut self,
        patch: &Patch,
        library: &ReadyLibrary,
        file: &Path,
        attachments: &[overhead::Mount],
    ) -> Result<()> {
        use eo_data::street_contract::{SignalHeadKind, SignalHeadSpec};
        let data: Value = serde_json::from_slice(
            &std::fs::read(file)
                .with_context(|| format!("signal geometry needs {}", file.display()))?,
        )?;
        let mut clock = clock::Clock::read(
            &file.with_file_name("signal_clock.json"),
            patch.camera.len(),
        )?;
        let optics = library.optics.as_ref().context("missing optics")?;
        let specs: Vec<SignalHeadSpec> = serde_json::from_value(data["signal_heads"].clone())?;
        let mut poles = BTreeMap::<[u64; 3], Vec<(&Value, &SignalHeadSpec)>>::new();
        for prop in patch.furniture["props"]
            .as_array()
            .context("missing props")?
        {
            if prop["kind"] != "signal_pole" && prop["kind"] != "signal_mast_arm" {
                continue;
            }
            let id = prop["id"].as_str().context("signal ID")?;
            let index: usize = id
                .strip_prefix("signal_")
                .context("signal index")?
                .parse()?;
            let spec = specs
                .get(index)
                .with_context(|| format!("signal record missing for {id}"))?;
            let yaw = prop["yaw_rad"].as_f64().context("signal bearing")?;
            let length = prop["arm_length_m"].as_f64().context("signal arm length")?;
            ensure!(
                prop["subtype"] == format!("{:?}", spec.kind)
                    && (yaw + spec.face_yaw_rad).abs() < 1e-6
                    && (length - spec.arm_length_m).abs() < 1e-6,
                "signal geometry does not match {id}"
            );
            let seat: [f64; 3] = serde_json::from_value(prop["pos_xyz"].clone())?;
            poles
                .entry(seat.map(f64::to_bits))
                .or_default()
                .push((prop, spec));
        }
        ensure!(!poles.is_empty(), "no signal assemblies");
        // Measure the selected native housing across all LODs. The arm must
        // clear even the tallest protected head fitted to the same beam.
        let lib = &library.lib;
        let extent = |model: Model, axis: usize, sign: f32| -> Result<f64> {
            let size = lib.models[model as usize]
                .meshes
                .iter()
                .filter(|&&i| i != props_lib::NONE)
                .flat_map(|&i| {
                    let mesh = &lib.meshes[i as usize];
                    lib.indices[mesh.first as usize..(mesh.first + mesh.count) as usize]
                        .iter()
                        .map(move |&j| {
                            sign * lib.vertices[mesh.base_vertex as usize + j as usize].pos[axis]
                        })
                })
                .reduce(f32::max)
                .context("missing signal housing")?;
            ensure!(size > 0., "invalid signal housing");
            Ok(f64::from(size))
        };
        let head_top = extent(Model::SignalHead, 1, 1.)?;
        let ped_back = extent(Model::PedHead, 2, -1.)?;
        let base_radius = library.source.num("signalHardware", "poleRadiusBaseM");
        let top_radius = library.source.num("signalHardware", "poleRadiusTopM");
        let clamp_radius = (0.032 / base_radius) as f32;
        println!("native signal housing top: {head_top:.3} m, ped rear: {ped_back:.3} m");
        for (key, group) in poles {
            let [e, n, h] = key.map(f64::from_bits);
            let [x, y, z] = [
                patch.origin[0] + e,
                patch.origin[1] + h,
                patch.origin[2] - n,
            ];
            let (post, first) = group[0];
            let radius = post["radius_m"].as_f64().context("signal pole radius")?;
            let height = post["height_m"].as_f64().context("signal pole height")?;
            let scale = (radius / base_radius) as f32;
            ensure!(
                scale.is_finite() && scale > 0. && height > 0.,
                "invalid signal pole"
            );
            let base = [x as f32, y as f32, z as f32];
            self.instances.push(GpuPropInstance {
                model: Model::SignalPole as u32,
                pos: base,
                scale: [scale, height as f32, scale],
                ..Default::default()
            });
            self.signal_poles += 1;
            // New packets carry the rigid offsets. Older exports can recover
            // the same axis from two distinct stations along the arm.
            let mut mounted = Vec::new();
            for &(prop, spec) in &group {
                ensure!(
                    spec.pole_pos_3d == first.pole_pos_3d,
                    "two source poles share a seat"
                );
                let mut layout = eo_props::signals::regional_signal_layout(spec);
                if spec.kind == SignalHeadKind::ProtectedArrow4 {
                    layout.head_scale = [1.; 3];
                }
                let channel = clock.register(
                    prop["id"].as_str().context("missing signal ID")?,
                    spec,
                    &data,
                )?;
                let mut offset: [f64; 3] =
                    std::array::from_fn(|i| spec.head_pos_3d[i] - spec.pole_pos_3d[i]);
                if let Some(value) = prop.get("head_offset_xyz") {
                    let [east, north, up]: [f64; 3] = serde_json::from_value(value.clone())?;
                    let position: [f64; 3] = serde_json::from_value(prop["head_xyz"].clone())?;
                    let expected = [e + east, n + north, h + up];
                    ensure!(
                        position
                            .iter()
                            .zip(expected)
                            .all(|(p, q)| (p - q).abs() < 1e-7),
                        "head position does not match support"
                    );
                    offset = [east, up, -north];
                } else if layout.has_mast_arm {
                    if let Some((_, other)) = group
                        .iter()
                        .find(|(_, other)| (other.arm_length_m - spec.arm_length_m).abs() > 1e-6)
                    {
                        let gap = other.arm_length_m - spec.arm_length_m;
                        for k in [0, 2] {
                            offset[k] = (other.head_pos_3d[k] - spec.head_pos_3d[k])
                                * spec.arm_length_m
                                / gap;
                        }
                    }
                }
                if layout.has_mast_arm {
                    let reach = offset[0].hypot(offset[2]);
                    ensure!(
                        (reach - spec.arm_length_m).abs() < 1e-5,
                        "invalid rigid mast reach"
                    );
                }
                mounted.push((spec, layout, offset, channel));
            }
            let arm = mounted
                .iter()
                .filter(|(_, layout, _, _)| layout.has_mast_arm)
                .map(|(spec, _, [dx, dy, dz], _)| (spec.arm_length_m, (-dz).atan2(*dx), *dy))
                .max_by(|a, b| a.0.total_cmp(&b.0));
            let arm_height = mounted
                .iter()
                .filter(|(_, layout, _, _)| layout.has_mast_arm)
                .map(|(spec, layout, offset, _)| {
                    let extra = if spec.kind == SignalHeadKind::ProtectedArrow4 {
                        0.175
                    } else {
                        0.
                    };
                    offset[1] + head_top * f64::from(layout.head_scale[1]) + extra + 0.18
                })
                .reduce(f64::max);
            let arm_height = match arm {
                Some((length, yaw, _)) => Some(overhead::Mount::resolve_height(
                    attachments,
                    glam::DVec3::new(x, y, z),
                    length,
                    yaw,
                    arm_height.context("missing measured mast height")?,
                    height,
                )?),
                None => None,
            };
            for (spec, layout, [dx, dy, dz], channel) in mounted {
                let protected = spec.kind == SignalHeadKind::ProtectedArrow4;
                let pedestrian = spec.kind == SignalHeadKind::PedCountdown;
                let yaw = spec.face_yaw_rad;
                let offset = if pedestrian && dx.hypot(dz) < 1e-6 {
                    // The base and top radii are scaled together. Place the
                    // actual housing back against the shaft at this height.
                    ensure!((0.0..=height).contains(&dy), "ped head outside pole height");
                    let shaft_radius =
                        radius * (1. + (top_radius / base_radius - 1.) * dy / height);
                    shaft_radius + ped_back * f64::from(layout.head_scale[2])
                } else {
                    0.
                };
                if layout.has_mast_arm {
                    let (length, direction, rise) = arm.context("missing mast geometry")?;
                    let axis = [direction.cos(), -direction.sin()];
                    let along = dx * axis[0] + dz * axis[1];
                    ensure!(
                        along > 0. && along <= length + 1e-6 && (rise - dy).abs() < 0.01,
                        "signal head outside mast"
                    );
                    ensure!(
                        (dx - along * axis[0]).hypot(dz - along * axis[1]) < 1e-5,
                        "head outside shared mast"
                    );
                    let top = dy
                        + head_top * f64::from(layout.head_scale[1])
                        + if protected { 0.175 } else { 0. };
                    let beam = arm_height.context("missing beam height")?;
                    ensure!(
                        beam <= height && beam - top >= 0.17,
                        "insufficient mast clearance"
                    );
                    // A short native metal pipe bridges the head and the
                    // beam. Its ends remain inside the two mating surfaces.
                    self.instances.push(GpuPropInstance {
                        model: Model::SignalPole as u32,
                        pos: [(x + dx) as f32, (y + top - 0.025) as f32, (z + dz) as f32],
                        scale: [clamp_radius, (beam - top + 0.025) as f32, clamp_radius],
                        ..Default::default()
                    });
                }
                let head = GpuPropInstance {
                    model: if protected {
                        optics.protected
                    } else if pedestrian {
                        Model::PedHead as u32
                    } else {
                        Model::SignalHead as u32
                    },
                    lamp: channel,
                    pos: [
                        (x + dx + offset * yaw.sin()) as f32,
                        (y + dy) as f32,
                        (z + dz + offset * yaw.cos()) as f32,
                    ],
                    yaw: yaw as f32,
                    scale: layout.head_scale,
                    variant: u32::from(layout.head_variant),
                    ..Default::default()
                };
                self.instances.push(head);
                if protected || pedestrian {
                    self.displays.push((head, pedestrian));
                }
                self.signal_heads += 1;
                if spec.kind == SignalHeadKind::ProtectedArrow4 {
                    self.protected += 1;
                }
            }
            if let Some((length, yaw, _)) = arm {
                self.instances.push(GpuPropInstance {
                    model: Model::MastArm as u32,
                    pos: [
                        base[0],
                        (y + arm_height.context("missing beam height")?) as f32,
                        base[2],
                    ],
                    yaw: yaw as f32,
                    scale: [(length + 0.30) as f32, 1., 1.],
                    ..Default::default()
                });
                self.masts += 1;
            }
        }
        clock.finish()?;
        self.clock = Some(clock);
        for frame in 0..patch.camera.len() {
            let (words, displays) = self.display_frame(optics, frame)?;
            ensure!(
                words.len() <= props::LAMP_CAPACITY as usize
                    && self.instances.len() + displays.len() <= props::INSTANCE_CAPACITY as usize,
                "signal buffer overflow"
            );
        }
        println!(
            "signals: {} poles, {} mast arms, {} heads ({} protected arrow layouts)",
            self.signal_poles, self.masts, self.signal_heads, self.protected
        );
        Ok(())
    }

    fn display_frame(
        &self,
        optics: &optics::Optics,
        index: usize,
    ) -> Result<(Vec<u32>, Vec<GpuPropInstance>)> {
        let clock = self.clock.as_ref().context("missing signal clock")?;
        let mut words = clock.words(index);
        let mut displays = Vec::new();
        let timer = words.len() as u32;
        words.push(1);
        for &(head, ped) in &self.displays {
            if ped {
                if let Some(seconds) = clock.countdown(head.lamp, index) {
                    for (place, digit) in [seconds / 10, seconds % 10].into_iter().enumerate() {
                        if place == 0 && digit == 0 {
                            continue;
                        }
                        let mut pos = head.pos;
                        let dx = 0.065 + 0.098 * place as f32;
                        pos[0] += dx * head.yaw.cos();
                        pos[2] -= dx * head.yaw.sin();
                        displays.push(GpuPropInstance {
                            model: optics.digits[digit],
                            lamp: timer,
                            pos,
                            ..head
                        });
                    }
                }
            } else {
                let lamp = head.lamp + 1;
                let word = words[lamp as usize];
                if word != 3 {
                    displays.push(GpuPropInstance {
                        model: optics.arrows[word as usize - 1],
                        lamp,
                        ..head
                    });
                }
            }
        }
        Ok((words, displays))
    }
    pub fn update(
        &self,
        ctx: &GpuContext,
        renderer: &Renderer,
        library: &Library,
        index: usize,
    ) -> Result<Value> {
        let Some(clock) = &self.clock else {
            return Ok(Value::Null);
        };
        let library = library
            .ready
            .as_ref()
            .context("missing furniture library")?;
        let optics = library.optics.as_ref().context("missing signal optics")?;
        let (words, displays) = self.display_frame(optics, index)?;
        let gpu = renderer.props.get().context("props GPU unavailable")?;
        gpu.write_lamps(&ctx.queue, &words);
        if !displays.is_empty() {
            ctx.queue.write_buffer(
                gpu.instance_buffer(),
                (self.instances.len() * std::mem::size_of::<GpuPropInstance>()) as u64,
                bytemuck::cast_slice(&displays),
            );
        }
        gpu.set_high_water((self.instances.len() + displays.len()) as u32);
        Ok(clock.report(index))
    }
    pub fn report(&self) -> Value {
        json!({"mast_boards":self.overhead, "trees":self.trees, "signal_poles": self.signal_poles, "signal_heads": self.signal_heads, "mast_arms": self.masts, "protected_heads": self.protected, "source": "SFMTA street sign inventory · https://data.sfgov.org/d/m48z-6ji4",
            "supports": self.posts, "plates": self.plate_ids.len(),
            "pedestrian_mounts": self.countdown_mounts, "delineator_shoes": self.shoes,
            "stop_all_way_pairs": self.paired, "channels":self.channels, "face_art": self.counts})
    }

    pub fn attach(&self, ctx: &GpuContext, renderer: &Renderer, library: &Library) -> Result<()> {
        ensure!(
            self.instances.len() <= props::INSTANCE_CAPACITY as usize,
            "sign instance overflow"
        );
        let library = library
            .ready
            .as_ref()
            .context("missing furniture library")?;
        renderer.attach_props(ctx, &library.lib)?;
        let gpu = renderer.props.get().context("props GPU unavailable")?;
        ctx.queue.write_buffer(
            gpu.instance_buffer(),
            0,
            bytemuck::cast_slice(&self.instances),
        );
        gpu.set_features(
            props::F_SIGNS
                | if self.trees.is_null() {
                    0
                } else {
                    props::F_LEAF
                },
        );
        gpu.set_resident_bounds(props::ResidentPropBounds {
            street: props::PropRegion::from_instances(&self.instances),
            ..Default::default()
        });
        gpu.set_high_water(self.instances.len() as u32);
        gpu.set_enabled(true);
        Ok(())
    }
}
