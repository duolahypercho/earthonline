//! (`--garage-structures`, parking plan P8/P9) The stalls on a garage's decks, and (with the deck
//! finish, `--garage-deck-finish`, on unless `--no-garage-deck-finish`) the paint that marks them.
//!
//! On each deck (the ground, every deck over it, the roof) the car-park solver (eo-street
//! `lots::solve`: the city's surveyed stalls and aisles, the CBC's accessible spaces) lays its
//! stalls over the garage's footprint, the ground keeping its entrances clear. A stall is kept
//! unless it reaches within a wall's thickness of the outline, holds one of the plan's columns,
//! or overlaps a zone kept clear for driving (eo-kit `parking_structure::keep_clear`: the ramp
//! strip and its run-in and run-out on every deck, the aprons inside the portals on the ground).
//! The cars (eo-app `garage_cars`) park in the regular stalls kept; the finish paints the lines
//! of every stall kept and the access aisles' borders and hatching (eo-street `lots::stall_lines`)
//! white at the lots' stall line (`lot-stall-line-width`, approved: 4 in), the street's marking
//! white, a `marking_lift` over the deck: thin plates in the garage's own kit mesh.
//!
//! A garage's two layouts (its ground, with its entrances' mouths, and the decks over it) are
//! solved once and kept.

use eo_street::lots::{LotLayout, Stall, Survey};
use std::collections::HashMap;
use std::sync::{Arc, Mutex, OnceLock};

/// A stall this close to the outline would put a car in the garage's wall (its wall thickness
/// and a hand's gap).
pub const WALL_CLEAR_M: f64 = 0.45;
/// A stall this close to a column's centre would hold the column (half the column and a hand's gap).
pub const COLUMN_CLEAR_M: f64 = 0.45;

/// One deck's stalls kept: the storey it is (the roof's the one over the top storey), the
/// deck's top (world, game y), each stall kept with its index in the solver's layout (the cars'
/// seed), and the access aisles kept.
#[derive(Clone, Debug)]
pub struct DeckStalls {
    pub storey: usize,
    pub y: f64,
    pub stalls: Vec<(usize, Stall)>,
    pub layout: LotLayout,
}

pub(crate) fn inside(p: [f64; 2], ring: &[[f64; 2]]) -> bool {
    let mut c = false;
    let mut j = ring.len() - 1;
    for i in 0..ring.len() {
        let (a, b) = (ring[i], ring[j]);
        if (a[1] > p[1]) != (b[1] > p[1]) && p[0] < (b[0] - a[0]) * (p[1] - a[1]) / (b[1] - a[1]) + a[0] {
            c = !c;
        }
        j = i;
    }
    c
}

fn seg_dist(p: [f64; 2], a: [f64; 2], b: [f64; 2]) -> f64 {
    let (dx, dz) = (b[0] - a[0], b[1] - a[1]);
    let l2 = dx * dx + dz * dz;
    let t = if l2 > 0.0 { (((p[0] - a[0]) * dx + (p[1] - a[1]) * dz) / l2).clamp(0.0, 1.0) } else { 0.0 };
    (p[0] - a[0] - dx * t).hypot(p[1] - a[1] - dz * t)
}

pub(crate) fn ring_dist(p: [f64; 2], ring: &[[f64; 2]]) -> f64 {
    (0..ring.len()).map(|i| seg_dist(p, ring[i], ring[(i + 1) % ring.len()])).fold(f64::MAX, f64::min)
}

/// Whether a quad (a stall, an access aisle) and a zone's quad overlap: a corner or the middle of
/// the first inside the second, or a corner of the second inside the first.
fn overlaps(q: &[[f64; 2]; 4], zone: &[[f64; 2]; 4]) -> bool {
    let mid = [(q[0][0] + q[1][0] + q[2][0] + q[3][0]) / 4.0, (q[0][1] + q[1][1] + q[2][1] + q[3][1]) / 4.0];
    q.iter().chain(std::iter::once(&mid)).any(|&c| inside(c, &zone[..])) || zone.iter().any(|&c| inside(c, &q[..]))
}

/// Whether a quad (a stall, an access aisle) stands clear of the walls (every point of its sides at
/// the quarters at least `WALL_CLEAR_M` from the outline) and of every column given.
fn quad_clear(q: &[[f64; 2]; 4], ring: &[[f64; 2]], columns: &[[f64; 2]]) -> bool {
    let near_wall = (0..4).any(|k| {
        let (a, b) = (q[k], q[(k + 1) % 4]);
        (0..=4).any(|t| {
            let t = t as f64 / 4.0;
            ring_dist([a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t], ring) < WALL_CLEAR_M
        })
    });
    let holds_column = columns.iter().any(|&c| inside(c, &q[..]) || (0..4).any(|k| seg_dist(c, q[k], q[(k + 1) % 4]) < COLUMN_CLEAR_M));
    !near_wall && !holds_column
}

/// (`--garage-pillars`) As `quad_clear`, the columns standing on the stall lines (`place_pillars`):
/// a stall gives way only to a column inside it more than half a column from both its sides (one
/// on a line between two stalls takes a corner of each, as the garages' columns do).
fn quad_clear_lines(q: &[[f64; 2]; 4], ring: &[[f64; 2]], columns: &[[f64; 2]]) -> bool {
    use eo_kit::archetypes::parking_structure::COLUMN_M;
    quad_clear(q, ring, &[]) && !columns.iter().any(|&c| inside(c, &q[..]) && seg_dist(c, q[1], q[2]) > COLUMN_M / 2.0 && seg_dist(c, q[3], q[0]) > COLUMN_M / 2.0)
}

/// The lift lobby signs' word (the photographed garage's sign).
pub const LOBBY_SIGN_WORD: &str = "ELEVATORS";
/// The stairwell door exit signs' word.
pub const EXIT_SIGN_WORD: &str = "EXIT";
/// The sign's letters' height over its plate's (INFERRED from the photograph).
pub const LOBBY_SIGN_CAP_SHARE: f64 = 0.5;

/// (`--garage-cores`, `--garage-pillars`) Letters the lift lobbies' signs (`lobby-sign`: ELEVATORS),
/// stairwell door signs (`exit-sign`: EXIT), column wayfinding plates (`level-sign`: 2A, 2B, ...),
/// and architectural exterior/interior address & clearance signs (`facade-sign`, `portal-canopy`):
/// Overpass Bold raised a centimetre off each plate's visible face(s), centred and reading left to
/// right to a viewer facing the sign (black-on-yellow for `clear-sign`, white on dark plates).
pub fn letter_signs(planned: &mut eo_kit::pipeline::Planned) -> usize {
    use eo_kit::elevation::PartArgs;
    let signs: Vec<eo_kit::elevation::Part> = planned
        .plan
        .parts
        .iter()
        .filter(|q| matches!(q.kind.as_str(), "lobby-sign" | "exit-sign" | "level-sign" | "facade-sign" | "portal-canopy"))
        .cloned()
        .collect();
    if signs.is_empty() {
        return 0;
    }
    planned.plan.materials.insert("sign-letters".into(), "painted-white".into());
    planned.plan.materials.insert("sign-letters-dark".into(), "painted-steel@14171a".into());
    let mut added = 0;
    for sign in signs {
        let label = match sign.kind.as_str() {
            "lobby-sign" => LOBBY_SIGN_WORD,
            "exit-sign" => EXIT_SIGN_WORD,
            _ => match sign.meta.get("label").and_then(|v| v.as_str()) {
                Some(s) if !s.is_empty() => s,
                _ => continue,
            },
        };
        let cap_share = match sign.kind.as_str() {
            "exit-sign" => 0.58,
            "level-sign" => 0.54,
            "facade-sign" | "portal-canopy" => 0.52,
            _ => LOBBY_SIGN_CAP_SHARE,
        };
        let mut cap = (sign.y1 - sign.y0) * cap_share;
        let max_w = (sign.s1 - sign.s0) - 0.06;
        let Some(mut word) = word_pieces(label, cap) else { return added };
        if word.1 > max_w && word.1 > 1e-4 && max_w > 0.04 {
            cap *= max_w / word.1;
            let Some(fitted) = word_pieces(label, cap) else { return added };
            word = fitted;
        }
        if word.1 > (sign.s1 - sign.s0) - 0.02 {
            continue;
        }
        let b = sign.basis;
        let (sc, yc) = ((sign.s0 + sign.s1) / 2.0, (sign.y0 + sign.y1) / 2.0);
        let letter_slot = if sign.slot == "clear-sign" { "sign-letters-dark" } else { "sign-letters" };
        // Determine visible face(s):
        // - Double-sided blade / freestanding overhead signs (`w0 < 0 && w1 > 0 && thick <= 0.14`) -> both sides
        // - Exterior street-facing signs (`w1 > 0.05 && w0 >= -0.02`) -> outward `+n` face (`w1`)
        // - Interior lobby / stairwell / column signs -> inward `-n` face (`w0`)
        let w_lo = sign.w0.min(sign.w1);
        let w_hi = sign.w0.max(sign.w1);
        let double_sided = w_lo < -0.005 && w_hi > 0.005 && (w_hi - w_lo) <= 0.14;
        let outward_only = !double_sided && w_hi > 0.04 && w_lo >= -0.02;
        let faces: Vec<(f64, f64, f64)> = if double_sided {
            vec![(w_lo - 0.01, w_lo, -1.0), (w_hi, w_hi + 0.01, 1.0)]
        } else if outward_only {
            vec![(w_hi, w_hi + 0.012, 1.0)]
        } else {
            vec![(w_lo - 0.01, w_lo, -1.0)]
        };
        for (lw0, lw1, side_sign) in faces {
            // Viewer looking at face pointing along `side_sign * n`:
            // viewer's forward = -side_sign * n; viewer's right in (x east, z south) = (fwd.z, -fwd.x) = side_sign * (-n.z, n.x)
            // wait: for side_sign = -1 (inward face pointing -n, viewer looks +n): right = (-n.z, n.x).
            // for side_sign = +1 (outward face pointing +n, viewer looks -n): right = (n.z, -n.x).
            let right = [-side_sign * (-b.n[1]), -side_sign * b.n[0]];
            let way = if right[0] * b.u[0] + right[1] * b.u[1] >= 0.0 { 1.0 } else { -1.0 };
            for piece in &word.0 {
                let profile: Vec<[f64; 2]> = piece.iter().map(|p| [sc + way * (p[0] - word.1 / 2.0), yc - cap / 2.0 + p[1]]).collect();
                let mut a = PartArgs::profile("sign-letters", letter_slot, sign.s0, sign.s1, profile);
                a.w0 = lw0;
                a.w1 = lw1;
                if planned
                    .plan
                    .add_plate(&b, a.meta(serde_json::json!({ "archetype": "parking-structure", "part": "sign-letters", "storey": sign.meta.get("storey").cloned(), "roof": sign.meta.get("roof").cloned() })))
                    .is_some()
                {
                    added += 1;
                }
            }
        }
    }
    added
}

/// Weather and desaturate a surveyed linear RGB paint colour toward matte municipal concrete paint
/// (prevents electric neon purple/baby-blue concrete under indoor auto-exposure while preserving
/// exact surveyed hue identity; INFERRED).
fn weather_concrete_paint(c: [f64; 3], desat: f64, gain: f64, floor_y: f64) -> [f64; 3] {
    let y = 0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2];
    let mut out = [
        ((c[0] + (y - c[0]) * desat) * gain).clamp(0.0, 1.0),
        ((c[1] + (y - c[1]) * desat) * gain).clamp(0.0, 1.0),
        ((c[2] + (y - c[2]) * desat) * gain).clamp(0.0, 1.0),
    ];
    let y_out = 0.2126 * out[0] + 0.7152 * out[1] + 0.0722 * out[2];
    if y_out < floor_y {
        let add = floor_y - y_out;
        for v in &mut out {
            *v = (*v + add).clamp(0.0, 1.0);
        }
    }
    out
}

/// The street palette's marking colour a garage's survey names ("yellow"; else the white).
fn marking_tint(colour: &str) -> [u8; 3] {
    eo_street::material::StreetMaterial::get().tint(if colour == "yellow" { "markingYellow" } else { "markingWhite" })
}

/// The finish a garage's paint is laid on: cast concrete's scan under the paint
/// (`painted-concrete`). `painted-white`, the paint before, carries the painted timber trim's
/// detail (weathering `WX_DI_PAINTED_WHITE`): columns, lines and bollards drew as wood.
pub const PAINT_BASE: &str = "painted-concrete";

/// `base@rrggbb` drawn as the linear reflectance `c`: the kit multiplies the base finish's own
/// colour by the tint's bytes to the 2.2 (draw.wgsl `kit_object`), so the bytes are `c` over the
/// base's colour (kit-material-specs.json), to the 1/2.2, clamped to white.
pub(crate) fn paint_on(base: &str, c: [f64; 3]) -> String {
    static BASES: OnceLock<HashMap<String, [f64; 3]>> = OnceLock::new();
    let bases = BASES.get_or_init(|| {
        let lin = |v: f64| if v <= 0.04045 { v / 12.92 } else { ((v + 0.055) / 1.055).powf(2.4) };
        eo_assets::kit::KitLibrary::load()
            .map(|lib| {
                lib.specs
                    .iter()
                    .filter_map(|(k, spec)| {
                        let h = spec.p["color"].as_str()?.trim_start_matches('#');
                        let b = |i: usize| u8::from_str_radix(h.get(i..i + 2)?, 16).ok().map(|v| lin(v as f64 / 255.0));
                        Some((k.clone(), [b(0)?, b(2)?, b(4)?]))
                    })
                    .collect()
            })
            .unwrap_or_default()
    });
    let b = bases.get(base).copied().unwrap_or([1.0; 3]);
    let byte = |i: usize| ((c[i] / b[i].max(1e-4)).clamp(0.0, 1.0).powf(1.0 / 2.2) * 255.0).round() as u8;
    format!("{base}@{:02x}{:02x}{:02x}", byte(0), byte(1), byte(2))
}

/// `paint_on` from 8-bit sRGB (a street palette tint).
pub(crate) fn paint_srgb(base: &str, t: [u8; 3]) -> String {
    let lin = |v: u8| {
        let v = v as f64 / 255.0;
        if v <= 0.04045 { v / 12.92 } else { ((v + 0.055) / 1.055).powf(2.4) }
    };
    paint_on(base, [lin(t[0]), lin(t[1]), lin(t[2])])
}

/// (`--garage-pillars`) Replaces the plan's column grid with columns where the stalls put them, as
/// the garages photographed have them (eo-kit `garages::survey`; 833 Mission St): along both
/// edges of every drive aisle of the decks' layout, on the stall line between two stalls, a column
/// bay apart (the registry's `column_spacing`: three stalls), their aisle face on the stalls' front
/// line, so none stands in an aisle; clear of the walls (the facades' piers stand there) and of
/// every zone kept for driving on any deck (the ramp strip, the aprons); one on every storey, deck
/// to soffit, over each other. A surveyed garage's columns wear their level's colour over a white
/// base; the others are the plan's bare concrete. Returns the columns placed (each storey's count
/// once).
pub fn place_pillars(planned: &mut eo_kit::pipeline::Planned, rec: &eo_kit::pipeline::LoadedRecord) -> usize {
    use eo_kit::archetypes::parking_structure::{keep_clear, COLUMN_M, SLAB_M};
    use eo_kit::elevation::PartArgs;
    use eo_kit::frame::Basis;
    if !eo_kit::garages::pillars() {
        return 0;
    }
    let Some(reg) = eo_kit::garages::registry() else { return 0 };
    let Some(g) = reg.garages.get(&rec.key) else { return 0 };
    if planned.classified.archetype != eo_kit::classify::PARKING_STRUCTURE || rec.polygon.len() < 3 || planned.plan.storeys.is_empty() {
        return 0;
    }
    let ring: Vec<[f64; 2]> = rec.polygon.iter().map(|p| [p.x, p.z]).collect();
    let Some(solved) = layouts(&rec.key, &ring, &g.entrances) else { return 0 };
    let deck = &solved[1];
    let Some(first) = deck.stalls.iter().find(|s| s.kind == eo_street::lots::StallKind::Regular) else { return 0 };
    let spacing = (first.corners[1][0] - first.corners[0][0]).hypot(first.corners[1][1] - first.corners[0][1]);
    let bay = ((reg.column_spacing / spacing).round() as i64).max(1);
    let zones = keep_clear(&planned.plan, &planned.frame);
    let h = COLUMN_M / 2.0;
    let mut at: Vec<([f64; 2], [f64; 2], [f64; 2])> = vec![]; // (centre, aisle tangent, inward normal into stall)
    for a in &deck.aisles {
        let (dx, dz) = (a.b[0] - a.a[0], a.b[1] - a.a[1]);
        let l = dx.hypot(dz);
        if l < 1e-9 {
            continue;
        }
        let t = [dx / l, dz / l];
        let lattice = |c: [f64; 2]| (((c[0] - first.corners[0][0]) * t[0] + (c[1] - first.corners[0][1]) * t[1]) / spacing).round() as i64;
        for s in deck.stalls.iter().filter(|s| s.kind == eo_street::lots::StallKind::Regular && a.fronted_by(s)) {
            for c in [s.corners[0], s.corners[1]] {
                if lattice(c).rem_euclid(bay) != 0 {
                    continue;
                }
                let centre = [c[0] + s.inward[0] * h, c[1] + s.inward[1] * h];
                let foot = [-1.0, 1.0].map(|i| [-1.0, 1.0].map(|j| [centre[0] + (t[0] * i - t[1] * j) * (h + 0.3), centre[1] + (t[1] * i + t[0] * j) * (h + 0.3)]));
                let foot = [foot[0][0], foot[1][0], foot[1][1], foot[0][1]];
                let clear = inside(centre, &ring) && ring_dist(centre, &ring) > COLUMN_M + WALL_CLEAR_M && !zones.iter().any(|z| overlaps(&foot, &z.quad));
                if clear && !at.iter().any(|(p, _, _)| (p[0] - centre[0]).hypot(p[1] - centre[1]) < 0.1) {
                    at.push((centre, t, s.inward));
                }
            }
        }
    }
    // the plan's grid gives way
    planned.plan.parts.retain(|p| p.kind != "column");
    let paint = eo_kit::garages::survey(&rec.key).filter(|p| !p.level_colours.is_empty());
    if let Some(p) = paint {
        planned.plan.materials.insert("pillar-base".into(), PAINT_BASE.into());
        planned.plan.materials.insert("level-sign".into(), "painted-steel-light@223a52".into());
        for (i, c) in p.level_colours.iter().enumerate() {
            // Weathered matte municipal concrete paint (desaturated from raw Oklab chroma so
            // columns never glow neon pink/magenta under indoor exposure while staying legible).
            planned.plan.materials.insert(format!("pillar-level-{i}"), paint_on(PAINT_BASE, weather_concrete_paint(*c, 0.44, 0.90, 0.075)));
        }
    }
    let base = planned.plan.base_y;
    let storeys: Vec<(usize, f64, f64)> = planned.plan.storeys.iter().map(|s| (s.index, base + s.y0, base + s.y1 - SLAB_M)).collect();
    for (ci, (centre, t, inward)) in at.iter().enumerate() {
        // Basis with +n pointing into the stall (away from the drive aisle) so w = -h is the aisle face.
        let basis = Basis { origin: *centre, u: *t, n: *inward };
        for &(k, floor, soffit) in &storeys {
            let meta = serde_json::json!({ "archetype": "parking-structure", "part": "column", "storey": k, "pillar": true });
            match paint {
                Some(p) => {
                    let band = floor + p.white_base.min(soffit - floor);
                    planned.plan.add_box(&basis, PartArgs::new("column", "pillar-base", -h, h, floor, band, -h, h).meta(meta.clone()));
                    let slot = format!("pillar-level-{}", k % p.level_colours.len());
                    planned.plan.add_box(&basis, PartArgs::new("column", &slot, -h, h, band, soffit, -h, h).meta(meta));
                    // (BP-01C) Stenciled bay/level marker plates facing the drive aisle on alternating columns.
                    if ci % 2 == 0 && soffit - floor >= 2.2 {
                        let lvl = (k + 1).to_string();
                        let bay_ch = (b'A' + ((ci / 2) % 6) as u8) as char;
                        let label = format!("{lvl}{bay_ch}");
                        let sm = serde_json::json!({ "archetype": "parking-structure", "part": "level-sign", "storey": k, "label": label });
                        planned.plan.add_box(&basis, PartArgs::new("level-sign", "level-sign", -0.22, 0.22, floor + 1.54, floor + 1.84, -h - 0.012, -h).meta(sm).shadow(false));
                    }
                }
                None => {
                    planned.plan.add_box(&basis, PartArgs::new("column", "column", -h, h, floor, soffit, -h, h).meta(meta));
                }
            }
        }
    }
    // (`--garage-cores`) Paint each floor's elevator lobby CMU face in authentic weathered
    // level-colour enamel as photographed at 833 Mission St (`sf-garage-survey.json` photos 4, 6, 7:
    // Ground neutral architectural warm grey, Level 2 Magenta, Level 3 Purple, Level 4 Blue,
    // Level 5 Teal, Level 6 Slate, and Roof Level 7 headhouse architectural warm buff concrete).
    if let Some(p) = paint {
        let roof_k = planned.plan.storeys.len() as u64;
        planned.plan.materials.insert("core-level-roof".into(), paint_on("painted-block", [0.68, 0.65, 0.60]));
        for (i, c) in p.level_colours.iter().enumerate() {
            let core_col = if i == 0 {
                // Ground lobby: clean warm architectural off-white/slate painted CMU
                [0.64, 0.63, 0.61]
            } else {
                // Elevated decks: authentic weathered municipal level-colour CMU enamel (richly
                // legible level identity without electric neon glow or black shadow crush)
                weather_concrete_paint(*c, 0.34, 0.86, 0.14)
            };
            planned.plan.materials.insert(format!("core-level-{i}"), paint_on("painted-block", core_col));
            planned.plan.materials.insert(format!("bollard-level-{i}"), paint_on("painted-steel-light", weather_concrete_paint(*c, 0.32, 0.78, 0.065)));
        }
        for part in planned.plan.parts.iter_mut().filter(|q| q.kind == "core-face" || q.kind == "bollard") {
            if let Some(k) = part.meta.get("storey").and_then(|v| v.as_u64()) {
                let i = k as usize % p.level_colours.len();
                part.slot = if part.kind == "core-face" {
                    if k >= roof_k { "core-level-roof".into() } else { format!("core-level-{i}") }
                } else {
                    format!("bollard-level-{i}")
                };
            }
        }
    }
    if let Some(a) = planned.plan.extra.get_mut("archetype").and_then(|a| a.as_object_mut()) {
        a.insert("pillars".into(), serde_json::json!(at.len()));
    }
    at.len()
}

/// (`--garage-floor-decals`) Per-garage directional aisle tyre tracks and grouped stall-row oil
/// drip decals built from `layouts` for every registry multi-storey garage in `city`. Empty when
/// `--garage-structures` or `--garage-floor-decals` is off.
pub fn floor_decals(city: &eo_data::City) -> Vec<crate::cc0_decals::Decal> {
    if !eo_kit::garages::any_enabled() || !crate::cc0_decals::garage_floor_decals() {
        return vec![];
    }
    let Some(reg) = eo_kit::garages::registry() else { return vec![] };
    let mut out = vec![];
    for b in &city.buildings {
        let key = b.id.trim_start_matches("sf-building-");
        let Some(g) = reg.garages.get(key) else { continue };
        let mut ring: Vec<[f64; 2]> = b.points.chunks_exact(2).map(|p| [p[0], p[1]]).collect();
        if ring.len() > 1 && ring.first() == ring.last() {
            ring.pop();
        }
        if ring.len() < 3 {
            continue;
        }
        let Some(solved) = layouts(key, &ring, &g.entrances) else { continue };
        floor_decals_for_layout(key, &solved[1], &mut out);
    }
    out
}

/// Build `DK_GARAGE_AISLE` and `DK_GARAGE_STALL_ROW` decals from one garage's solved deck layout.
pub(crate) fn floor_decals_for_layout(key: &str, deck: &LotLayout, out: &mut Vec<crate::cc0_decals::Decal>) {
    use crate::cc0_decals::{Decal, garage_aisle_kind, garage_stall_row_kind};
    let h32 = |a: u32, b: u32| -> f32 {
        let mut h = a.wrapping_mul(0x9e37_79b1) ^ b.wrapping_mul(0x85eb_ca77).rotate_left(13);
        h ^= h >> 15;
        h = h.wrapping_mul(0x2c1b_3c6d);
        h ^= h >> 12;
        h = h.wrapping_mul(0x297a_2d39);
        h ^= h >> 15;
        (h >> 8) as f32 / 16_777_216.0
    };
    let run_id = eo_street::hash32(key);
    let mut row_idx = 0u32;
    for (ai, aisle) in deck.aisles.iter().enumerate() {
        let (dx, dz) = (aisle.b[0] - aisle.a[0], aisle.b[1] - aisle.a[1]);
        let len = dx.hypot(dz);
        if len < 1.0 || aisle.width < 1.5 {
            continue;
        }
        let t = [dx / len, dz / len];
        let n = [-t[1], t[0]]; // +px in cc0.wgsl (`vec2(-ax.y, ax.x)`)
        let c = [(aisle.a[0] + aisle.b[0]) * 0.5, (aisle.a[1] + aisle.b[1]) * 0.5];
        out.push(Decal {
            c: [c[0] as f32, c[1] as f32],
            a: [t[0] as f32, t[1] as f32],
            half: [(len * 0.5) as f32, (aisle.width * 0.5 + 0.35) as f32],
            kind: garage_aisle_kind(aisle.one_way),
            seed: h32(run_id, ai as u32),
        });
        for side in [1.0f64, -1.0] {
            let mut row_stalls: Vec<(f64, f64, f64)> = deck
                .stalls
                .iter()
                .filter(|s| aisle.fronted_by(s) && (s.inward[0] * n[0] + s.inward[1] * n[1]) * side > 0.5)
                .map(|s| {
                    let s_mid = (s.centre[0] - aisle.a[0]) * t[0] + (s.centre[1] - aisle.a[1]) * t[1];
                    let w_front = (s.corners[1][0] - s.corners[0][0]).hypot(s.corners[1][1] - s.corners[0][1]);
                    let fm = [(s.corners[0][0] + s.corners[1][0]) * 0.5, (s.corners[0][1] + s.corners[1][1]) * 0.5];
                    let bm = [(s.corners[2][0] + s.corners[3][0]) * 0.5, (s.corners[2][1] + s.corners[3][1]) * 0.5];
                    let depth = ((bm[0] - fm[0]) * s.inward[0] + (bm[1] - fm[1]) * s.inward[1]).abs();
                    (s_mid, w_front, depth)
                })
                .collect();
            if row_stalls.is_empty() {
                continue;
            }
            row_stalls.sort_by(|a, b| a.0.total_cmp(&b.0));
            let base_pitch = row_stalls[row_stalls.len() / 2].1.max(1.8);
            let mut i = 0usize;
            while i < row_stalls.len() {
                let mut j = i;
                while j + 1 < row_stalls.len() && (row_stalls[j + 1].0 - row_stalls[j].0) <= base_pitch * 1.45 {
                    j += 1;
                }
                let count = j - i + 1;
                let s0 = row_stalls[i].0;
                let s1 = row_stalls[j].0;
                let pitch = if count > 1 { (s1 - s0) / (count - 1) as f64 } else { row_stalls[i].1.max(1.8) };
                let depth = row_stalls[i + count / 2].2.max(2.5);
                let s_min = s0 - pitch * 0.5;
                let s_max = s1 + pitch * 0.5;
                let s_c = (s_min + s_max) * 0.5;
                let hl = (s_max - s_min) * 0.5;
                let off_c = side * (aisle.width * 0.5 + depth * 0.5);
                let rc = [aisle.a[0] + t[0] * s_c + n[0] * off_c, aisle.a[1] + t[1] * s_c + n[1] * off_c];
                out.push(Decal {
                    c: [rc[0] as f32, rc[1] as f32],
                    a: [t[0] as f32, t[1] as f32],
                    half: [hl as f32, (depth * 0.5) as f32],
                    kind: garage_stall_row_kind(pitch, side < 0.0),
                    seed: h32(run_id ^ 0x51a1_1000, row_idx),
                });
                row_idx += 1;
                i = j + 1;
            }
        }
    }
}

/// The survey and the standards the solver reads (None when either is missing: no stalls).
fn inputs() -> Option<&'static (Survey, eo_data::standards::Rulebook)> {
    static INPUTS: OnceLock<Option<(Survey, eo_data::standards::Rulebook)>> = OnceLock::new();
    INPUTS
        .get_or_init(|| {
            let survey = eo_data::DataPaths::discover()
                .ok()
                .and_then(|p| eo_data::read_maybe_gzip(&p.sf("sf-lot-survey.json.gz")).ok())
                .and_then(|b| serde_json::from_slice::<serde_json::Value>(&b).ok())
                .and_then(|v| Survey::from_json(&v).ok());
            let rb = eo_data::standards::Rulebook::bundled("us-ca-sf").ok();
            if survey.is_none() || rb.is_none() {
                eprintln!("garage stalls: no lot survey or standards: no stalls on the decks");
            }
            survey.zip(rb)
        })
        .as_ref()
}

/// A garage's two layouts: its ground (its entrances' mouths kept clear) and the decks over it.
pub(crate) fn layouts(key: &str, ring: &[[f64; 2]], mouths: &[[f64; 2]]) -> Option<Arc<[LotLayout; 2]>> {
    static SOLVED: OnceLock<Mutex<HashMap<String, Option<Arc<[LotLayout; 2]>>>>> = OnceLock::new();
    let memo = SOLVED.get_or_init(Default::default);
    if let Some(hit) = memo.lock().unwrap_or_else(|e| e.into_inner()).get(key) {
        return hit.clone();
    }
    let (survey, rb) = inputs()?;
    let solved = (|| {
        let ground = eo_street::lots::solve(ring, &[], mouths, None, survey, rb).ok()?;
        let decks = eo_street::lots::solve(ring, &[], &[], None, survey, rb).ok()?;
        Some(Arc::new([ground, decks]))
    })();
    memo.lock().unwrap_or_else(|e| e.into_inner()).insert(key.to_string(), solved.clone());
    solved
}

/// Every deck's stalls kept, for a garage planned as a parking structure (none for anything else).
pub fn deck_stalls(rec: &eo_kit::pipeline::LoadedRecord, planned: &eo_kit::pipeline::Planned) -> Vec<DeckStalls> {
    use eo_kit::archetypes::parking_structure::keep_clear;
    let Some(g) = eo_kit::garages::registry().and_then(|r| r.garages.get(&rec.key)) else { return vec![] };
    if planned.classified.archetype != eo_kit::classify::PARKING_STRUCTURE || rec.polygon.len() < 3 {
        return vec![];
    }
    let ring: Vec<[f64; 2]> = rec.polygon.iter().map(|p| [p.x, p.z]).collect();
    let Some(solved) = layouts(&rec.key, &ring, &g.entrances) else { return vec![] };
    let columns: Vec<[f64; 2]> = planned.plan.parts.iter().filter(|p| p.kind == "column").map(|p| p.basis.origin).collect();
    // the ramp strip and its run-in and run-out on every deck, the aprons on the ground
    let zones = keep_clear(&planned.plan, &planned.frame);
    let storeys = &planned.plan.storeys;
    // the floors cars stand on: the ground, each deck's slab top, the roof deck
    let base = planned.plan.base_y;
    let mut decks: Vec<(usize, f64)> = storeys.iter().map(|s| (s.index, base + s.y0)).collect();
    if let Some(top) = storeys.last() {
        decks.push((top.index + 1, base + top.y1));
    }
    decks
        .into_iter()
        .map(|(k, y)| {
            let layout = &solved[(k > 0) as usize];
            let open = |q: &[[f64; 2]; 4]| !zones.iter().any(|z| z.decks.contains(&k) && overlaps(q, &z.quad));
            // (`--garage-pillars`) the columns on the stall lines take a corner of a stall, not the stall
            let clear = |q: &[[f64; 2]; 4]| if eo_kit::garages::pillars() { quad_clear_lines(q, &ring, &columns) } else { quad_clear(q, &ring, &columns) };
            let stalls: Vec<(usize, Stall)> = layout.stalls.iter().enumerate().filter(|(_, st)| clear(&st.corners) && open(&st.corners)).map(|(i, st)| (i, st.clone())).collect();
            let aisles: Vec<[[f64; 2]; 4]> = layout.access_aisles.iter().filter(|q| quad_clear(q, &ring, &[]) && open(q)).copied().collect();
            let kept = LotLayout { stalls: stalls.iter().map(|(_, s)| s.clone()).collect(), access_aisles: aisles, ..layout.clone() };
            DeckStalls { storey: k, y, stalls, layout: kept }
        })
        .collect()
}

/// (`--garage-deck-finish`) Paints the stalls kept on every deck of a garage planned as a parking
/// structure: each line of `lots::stall_lines` a plate the stall line's width (`lot-stall-line-width`)
/// and `lift` (the street's `marking_lift`) thick on the deck, in slot `marking` (the street's
/// marking white painted on concrete, `PAINT_BASE`). Returns the lines painted.
pub fn paint(planned: &mut eo_kit::pipeline::Planned, rec: &eo_kit::pipeline::LoadedRecord, lift: f64) -> usize {
    use eo_kit::elevation::PartArgs;
    use eo_kit::frame::P2;
    if !eo_kit::garages::deck_finish() {
        return 0;
    }
    let Ok(w) = eo_data::standards::deviation("lot-stall-line-width") else { return 0 };
    // the street's marking white, or the colour the garage's photographs show (833 Mission St: yellow)
    // (`--garage-pillars` with them: off, the white of before)
    let survey = eo_kit::garages::survey(&rec.key).filter(|_| eo_kit::garages::pillars());
    let lines_tint = marking_tint(survey.map_or("white", |s| s.lines.as_str()));
    planned.plan.materials.insert("marking".into(), paint_srgb(PAINT_BASE, lines_tint));
    if let Some(s) = survey.filter(|s| s.arrows != s.lines) {
        let t = marking_tint(&s.arrows);
        planned.plan.materials.insert("marking-arrow".into(), paint_srgb(PAINT_BASE, t));
    }
    let decks = deck_stalls(rec, planned);
    let arrows = paint_arrows(planned, rec, &decks, lift);
    let (bays, words) = paint_bays(planned, rec, &decks, lift, stencil_cap());
    let mut lines = 0;
    let has_ws = planned.plan.materials.contains_key("wheel-stop");
    for d in decks {
        for (a, b) in eo_street::lots::stall_lines(&d.layout) {
            let (dx, dz) = (b[0] - a[0], b[1] - a[1]);
            let len = dx.hypot(dz);
            if len < 1e-6 {
                continue;
            }
            let n = [-dz / len * w / 2.0, dx / len * w / 2.0];
            let points = vec![P2 { x: a[0] - n[0], z: a[1] - n[1] }, P2 { x: b[0] - n[0], z: b[1] - n[1] }, P2 { x: b[0] + n[0], z: b[1] + n[1] }, P2 { x: a[0] + n[0], z: a[1] + n[1] }];
            let part = PartArgs { kind: "deck-marking".into(), slot: "marking".into(), points, y0: d.y, y1: d.y + lift, side_faces: Some(false), ..Default::default() };
            if let Some(at) = planned.plan.add_prism(part.meta(serde_json::json!({ "archetype": "parking-structure", "part": "deck-marking", "storey": d.storey }))) {
                // its top alone: a line's 12 mm sides and its underside lie in the deck's top
                planned.plan.parts[at].bottom_cap = false;
                lines += 1;
            }
        }
        // (BP-06C) Precast chamfered concrete wheel stops centered near the head of every regular stall
        // (1.80 m x 0.15 m x 0.11 m, stepped bevel profile, 0.78 m off the back line; INFERRED).
        if has_ws {
            for (_, st) in d.stalls.iter().filter(|(_, s)| s.kind == eo_street::lots::StallKind::Regular) {
                let [fl, fr, br, bl] = st.corners;
                let back = [(bl[0] + br[0]) * 0.5, (bl[1] + br[1]) * 0.5];
                let front = [(fl[0] + fr[0]) * 0.5, (fl[1] + fr[1]) * 0.5];
                let (ax, az) = (back[0] - front[0], back[1] - front[1]);
                let slen = ax.hypot(az);
                if slen < 3.0 {
                    continue;
                }
                let fwd = [ax / slen, az / slen];
                let right = [-fwd[1], fwd[0]];
                let sw = ((fr[0] - fl[0]) * right[0] + (fr[1] - fl[1]) * right[1]).abs();
                let hl = (sw - 0.58).clamp(1.20, 1.80) * 0.5;
                let wc = [back[0] - fwd[0] * 0.78, back[1] - fwd[1] * 0.78];
                let basis = eo_kit::frame::Basis { origin: wc, u: right, n: fwd };
                let wm = serde_json::json!({ "archetype": "parking-structure", "part": "wheel-stop", "storey": d.storey });
                planned.plan.add_box(&basis, PartArgs::new("wheel-stop", "wheel-stop", -hl, hl, d.y, d.y + 0.065, -0.075, 0.075).meta(wm.clone()).shadow(false));
                planned.plan.add_box(&basis, PartArgs::new("wheel-stop", "wheel-stop", -hl + 0.04, hl - 0.04, d.y + 0.065, d.y + 0.110, -0.048, 0.048).meta(wm).shadow(false));
            }
        }
    }
    if let Some(a) = planned.plan.extra.get_mut("archetype").and_then(|a| a.as_object_mut()) {
        a.insert("stallLines".into(), serde_json::json!(lines));
        a.insert("aisleArrows".into(), serde_json::json!(arrows));
        a.insert("bays".into(), serde_json::json!(bays));
        a.insert("bayWordPieces".into(), serde_json::json!(words));
    }
    lines
}

/// (`--garage-bays`) The bays' words' letter height, metres: the approved deviation's
/// (`garage-bay-stencil-height`, 12 in; without it no words, the green fills alone).
pub fn stencil_cap() -> Option<f64> {
    eo_data::standards::deviation("garage-bay-stencil-height").ok()
}

/// A bay's word's baseline this far into the stall from its front line (INFERRED: clear of the
/// stall's head, where a car's bumper overhangs).
pub const WORD_SET_IN_M: f64 = 0.45;
/// The gap between a two-line word's lines, a share of the letter height (INFERRED).
pub const WORD_LINE_GAP: f64 = 0.5;
/// A car-share bay's green stops this short of its lines and of its head and foot (INFERRED: a
/// painter's margin).
pub const FILL_MARGIN_M: f64 = 0.05;

/// (`--garage-bays`) Which kept stalls of the decks a surveyed garage sets aside (eo-kit
/// `garages::survey` `bays`): for each use, on each of its decks, the kept regular stall
/// nearest the garage's mapped entrances (the first, the main one, alone on the ground), then its
/// own row (same front line, same way in) outward from it, then the next nearest, to the count.
/// Keyed by (storey, the stall's index in the solver's layout). The layout itself is untouched.
pub fn bay_uses(rec: &eo_kit::pipeline::LoadedRecord, decks: &[DeckStalls]) -> HashMap<(usize, usize), eo_kit::garages::BayUse> {
    let mut out = HashMap::new();
    let (Some(survey), Some(g)) = (eo_kit::garages::survey(&rec.key).filter(|_| eo_kit::garages::bays()), eo_kit::garages::registry().and_then(|r| r.garages.get(&rec.key))) else { return out };
    if g.entrances.is_empty() {
        return out;
    }
    let front_mid = |s: &Stall| [(s.corners[0][0] + s.corners[1][0]) / 2.0, (s.corners[0][1] + s.corners[1][1]) / 2.0];
    for set in &survey.bays {
        for &k in &set.decks {
            let Some(d) = decks.iter().find(|d| d.storey == k) else { continue };
            let anchors: &[[f64; 2]] = if k == 0 { &g.entrances[..1] } else { &g.entrances };
            let near = |s: &Stall| anchors.iter().map(|a| (s.centre[0] - a[0]).hypot(s.centre[1] - a[1])).fold(f64::MAX, f64::min);
            let mut free: Vec<&(usize, Stall)> = d.stalls.iter().filter(|(i, s)| s.kind == eo_street::lots::StallKind::Regular && !out.contains_key(&(k, *i))).collect();
            free.sort_by(|a, b| near(&a.1).total_cmp(&near(&b.1)));
            let Some(first) = free.first().map(|f| (*f).clone()) else { continue };
            let (f0, n0) = (front_mid(&first.1), first.1.inward);
            let along = |s: &Stall| {
                let m = front_mid(s);
                ((m[0] - f0[0]) * -n0[1] + (m[1] - f0[1]) * n0[0]).abs()
            };
            let same_row = |s: &Stall| s.inward[0] * n0[0] + s.inward[1] * n0[1] > 0.999 && {
                let m = front_mid(s);
                ((m[0] - f0[0]) * n0[0] + (m[1] - f0[1]) * n0[1]).abs() < 0.05
            };
            let mut row: Vec<&(usize, Stall)> = free.iter().copied().filter(|f| same_row(&f.1)).collect();
            row.sort_by(|a, b| along(&a.1).total_cmp(&along(&b.1)));
            let rest = free.iter().copied().filter(|f| !same_row(&f.1));
            for (i, _) in row.into_iter().chain(rest).take(set.count) {
                out.insert((k, *i), set.use_);
            }
        }
    }
    out
}

/// The pieces of a stencilled word `cap` high, kept once a word (eo-props `stencil`).
fn word_pieces(text: &str, cap: f64) -> Option<Arc<(Vec<Vec<[f64; 2]>>, f64)>> {
    static WORDS: OnceLock<Mutex<HashMap<(String, u64), Arc<(Vec<Vec<[f64; 2]>>, f64)>>>> = OnceLock::new();
    let font = eo_props::stencil::bold_face()?;
    let key = (text.to_string(), cap.to_bits());
    let memo = WORDS.get_or_init(Default::default);
    if let Some(hit) = memo.lock().unwrap_or_else(|e| e.into_inner()).get(&key) {
        return Some(hit.clone());
    }
    let made = Arc::new(eo_props::stencil::stencil(font, text, cap));
    memo.lock().unwrap_or_else(|e| e.into_inner()).insert(key, made.clone());
    Some(made)
}

/// (`--garage-bays`) Marks the bays `bay_uses` sets aside: a car-share bay filled green (the
/// street palette's coloured-pavement green, `markingBikeGreen`) inside its lines; with `cap` (the
/// approved letter height) each bay's word stencilled at its head, read from the aisle (its
/// letters' tops away from it), centred across the stall, on two lines (the first nearest the
/// aisle) where one does not fit between the lines, in white or in the lines' colour. Returns the
/// bays marked and the word pieces painted.
fn paint_bays(planned: &mut eo_kit::pipeline::Planned, rec: &eo_kit::pipeline::LoadedRecord, decks: &[DeckStalls], lift: f64, cap: Option<f64>) -> (usize, usize) {
    use eo_kit::elevation::PartArgs;
    use eo_kit::frame::P2;
    let uses = bay_uses(rec, decks);
    let Some(survey) = eo_kit::garages::survey(&rec.key) else { return (0, 0) };
    if uses.is_empty() {
        return (0, 0);
    }
    let Ok(line) = eo_data::standards::deviation("lot-stall-line-width") else { return (0, 0) };
    let tint = |name: &str| paint_srgb(PAINT_BASE, eo_street::material::StreetMaterial::get().tint(name));
    planned.plan.materials.insert("bay-green".into(), tint("markingBikeGreen"));
    planned.plan.materials.insert("marking-white".into(), tint("markingWhite"));
    let (mut bays, mut pieces) = (0, 0);
    for d in decks {
        for (i, st) in &d.stalls {
            let Some(use_) = uses.get(&(d.storey, *i)) else { continue };
            let Some(set) = survey.bays.iter().find(|b| b.use_ == *use_) else { continue };
            let [fl, fr, _, bl] = st.corners;
            let across = [fr[0] - fl[0], fr[1] - fl[1]];
            let width = across[0].hypot(across[1]);
            let a = [across[0] / width, across[1] / width];
            let n = st.inward;
            let depth = ((bl[0] - fl[0]) * n[0] + (bl[1] - fl[1]) * n[1]).abs();
            let meta = serde_json::json!({ "archetype": "parking-structure", "part": "deck-bay", "storey": d.storey, "use": format!("{use_:?}") });
            let mut layer = 1.0;
            if set.green {
                // inside the lines, a margin off its head and foot
                let (m, e) = (line / 2.0 + FILL_MARGIN_M, FILL_MARGIN_M);
                let at = |s: f64, t: f64| [fl[0] + a[0] * s + n[0] * t, fl[1] + a[1] * s + n[1] * t];
                let shift = |p: [f64; 2]| [p[0] - fl[0], p[1] - fl[1]];
                // the stall's own lean (an angled stall's back is shifted along its row)
                let lean = { let b = shift(bl); (b[0] * a[0] + b[1] * a[1]) / depth.max(1e-9) };
                let q = [at(m + lean * e, e), at(width - m + lean * e, e), at(width - m + lean * (depth - e), depth - e), at(m + lean * (depth - e), depth - e)];
                let points = q.iter().map(|p| P2 { x: p[0], z: p[1] }).collect();
                let part = PartArgs { kind: "deck-marking".into(), slot: "bay-green".into(), points, y0: d.y, y1: d.y + lift, side_faces: Some(false), ..Default::default() };
                if let Some(at) = planned.plan.add_prism(part.meta(meta.clone())) {
                    planned.plan.parts[at].bottom_cap = false;
                }
                layer = 2.0;
            }
            bays += 1;
            let Some(cap) = cap else { continue };
            // the words: one line if it fits between the lines, else a line a word
            let room = width - line - 2.0 * FILL_MARGIN_M;
            let one = word_pieces(&set.word, cap);
            let lines: Vec<Arc<(Vec<Vec<[f64; 2]>>, f64)>> = match one {
                Some(w) if w.1 <= room => vec![w],
                _ => set.word.split_whitespace().filter_map(|t| word_pieces(t, cap)).collect(),
            };
            if lines.iter().any(|w| w.1 > room) {
                continue;
            }
            let slot = if set.word_colour == "white" { "marking-white" } else { "marking" };
            // reader in the aisle facing in: text x to the reader's right, text up away from them
            let right = [-n[1], n[0]];
            let mid = [(fl[0] + fr[0]) / 2.0, (fl[1] + fr[1]) / 2.0];
            for (k, w) in lines.iter().enumerate() {
                let base = WORD_SET_IN_M + k as f64 * cap * (1.0 + WORD_LINE_GAP);
                if base + cap > depth - FILL_MARGIN_M {
                    break;
                }
                for piece in &w.0 {
                    let points = piece.iter().map(|p| {
                        let (x, y) = (p[0] - w.1 / 2.0, base + p[1]);
                        P2 { x: mid[0] + right[0] * x + n[0] * y, z: mid[1] + right[1] * x + n[1] * y }
                    });
                    let part = PartArgs { kind: "deck-marking".into(), slot: slot.into(), points: points.collect(), y0: d.y, y1: d.y + lift * layer, side_faces: Some(false), ..Default::default() };
                    if let Some(at) = planned.plan.add_prism(part.meta(meta.clone())) {
                        planned.plan.parts[at].bottom_cap = false;
                        pieces += 1;
                    }
                }
            }
        }
    }
    (bays, pieces)
}

/// An aisle's arrow's tail this far in from the end of the stretch its stalls front (INFERRED:
/// clear of the turn in from the cross aisle, a stall's width or so).
pub const ARROW_SET_IN_M: f64 = 3.0;
/// An arrow that would touch a wall, a column or a zone kept clear for driving moves this far
/// down its lane and tries again (as far as the aisle's middle).
const ARROW_STEP_M: f64 = 1.0;

/// (`--garage-arrows`, with the deck finish) Paints the direction arrows of every deck's drive
/// aisles (eo-street `lots::Aisle`, over the stretch the deck's kept stalls front): one straight
/// arrow a lane near its upstream end, pointing the way the lane runs, on the aisle's centre line
/// between its two rows (a two-way aisle's two arrows at its two ends), the approved
/// `garage-aisle-arrows` (CA MUTCD's 18 ft Type I arrow: its length, width and stem), as the
/// stall lines are painted, in the garage's surveyed arrow colour. Returns the arrows painted.
fn paint_arrows(planned: &mut eo_kit::pipeline::Planned, rec: &eo_kit::pipeline::LoadedRecord, decks: &[DeckStalls], lift: f64) -> usize {
    use eo_kit::archetypes::parking_structure::keep_clear;
    use eo_kit::elevation::PartArgs;
    use eo_kit::frame::P2;
    if !eo_kit::garages::aisle_arrows() {
        return 0;
    }
    let (Ok(dev), Some((_, rb))) = (eo_data::standards::deviation("garage-aisle-arrows"), inputs()) else { return 0 };
    let Ok(([len, width], stem)) = rb.lane_arrow("typeI_18ft") else { return 0 };
    debug_assert!((dev - len).abs() < 1e-9, "the approved length is the figure's");
    let outline = eo_street::lots::arrow_outline(len, width, stem);
    let ring: Vec<[f64; 2]> = rec.polygon.iter().map(|p| [p.x, p.z]).collect();
    let columns: Vec<[f64; 2]> = planned.plan.parts.iter().filter(|p| p.kind == "column").map(|p| p.basis.origin).collect();
    let zones = keep_clear(&planned.plan, &planned.frame);
    let slot = if planned.plan.materials.contains_key("marking-arrow") { "marking-arrow" } else { "marking" };
    let mut painted = 0;
    for d in decks {
        let open = |q: &[[f64; 2]; 4]| q.iter().all(|c| inside(*c, &ring)) && quad_clear(q, &ring, &columns) && !zones.iter().any(|z| z.decks.contains(&d.storey) && overlaps(q, &z.quad));
        for a in &d.layout.aisles {
            let (dx, dz) = (a.b[0] - a.a[0], a.b[1] - a.a[1]);
            let l = dx.hypot(dz);
            if l < 1e-9 {
                continue;
            }
            let t = [dx / l, dz / l];
            let at = |s: f64| [a.a[0] + t[0] * s, a.a[1] + t[1] * s];
            // the stretch this deck's kept stalls front
            let (lo, hi) = d.stalls.iter().filter(|(_, s)| a.fronted_by(s)).flat_map(|(_, s)| [s.corners[0], s.corners[1]]).map(|c| (c[0] - a.a[0]) * t[0] + (c[1] - a.a[1]) * t[1]).fold((f64::MAX, f64::MIN), |(lo, hi), x| (lo.min(x), hi.max(x)));
            if !(hi - lo > 2.0 * (ARROW_SET_IN_M + len)) {
                continue;
            }
            let lanes: &[f64] = if a.one_way { &[1.0] } else { &[1.0, -1.0] };
            for &way in lanes {
                // travel along `way * t` on the aisle's centre line (x east, z south: right of
                // (x, z) is (-z, x))
                let dir = [t[0] * way, t[1] * way];
                let right = [-dir[1], dir[0]];
                let off = 0.0;
                let mut s = if way > 0.0 { lo + ARROW_SET_IN_M } else { hi - ARROW_SET_IN_M };
                let mid = (lo + hi) / 2.0;
                let mut placed_first = false;
                while (s + way * len - mid) * way <= 0.0 {
                    let tail = at(s);
                    let base = [tail[0] + right[0] * off, tail[1] + right[1] * off];
                    let place = |p: [f64; 2]| [base[0] + dir[0] * p[0] + right[0] * p[1], base[1] + dir[1] * p[0] + right[1] * p[1]];
                    let quad = [place([0.0, -width / 2.0]), place([len, -width / 2.0]), place([len, width / 2.0]), place([0.0, width / 2.0])];
                    if open(&quad) {
                        let points = outline.iter().map(|p| place(*p)).map(|p| P2 { x: p[0], z: p[1] }).collect();
                        let part = PartArgs { kind: "deck-marking".into(), slot: slot.into(), points, y0: d.y, y1: d.y + lift, side_faces: Some(false), ..Default::default() };
                        if let Some(at) = planned.plan.add_prism(part.meta(serde_json::json!({ "archetype": "parking-structure", "part": "deck-arrow", "storey": d.storey }))) {
                            planned.plan.parts[at].bottom_cap = false;
                            painted += 1;
                        }
                        if !placed_first {
                            placed_first = true;
                            // Repeat directional arrows every 32 m down long drive aisles so long
                            // aisle sightlines carry realistic painted wayfinding.
                            s += way * 32.0;
                            continue;
                        }
                        s += way * 32.0;
                        continue;
                    }
                    s += way * ARROW_STEP_M;
                }
            }
        }
    }
    painted
}

#[cfg(test)]
mod tests {
    use super::*;

    /// (`--garage-deck-finish`) At 833 Mission St every deck keeps its stalls, and the finish paints
    /// each kept stall's sides: plates of the stall line's width on the deck's top, inside the
    /// footprint, clear of the zones kept for driving, in the street's marking white; the paint
    /// leaves the far rung and stands in a group of its own (the collision skips it). Off, the deck
    /// is the roof membrane again, unpainted.
    #[test]
    fn the_decks_paint_every_stall_kept_inside_the_footprint() {
        use eo_kit::archetypes::parking_structure::keep_clear;
        let _switches = crate::garage_lights::SWITCHES.lock().unwrap_or_else(|e| e.into_inner());
        eo_kit::garages::pin(true);
        eo_kit::garages::pin_lights(false);
        let root = eo_kit::repo_root().expect("repo root");
        let (_, kc) = eo_kit::city::KitCity::load(&root).expect("city");
        let i = kc.records.iter().position(|r| r.key == "156123224").unwrap();
        let rec = &kc.records[i];
        let lift = eo_street::StreetOptions::load().expect("street options").marking_lift;
        let w = eo_data::standards::deviation("lot-stall-line-width").unwrap();
        // off: the membrane, no paint
        eo_kit::garages::pin_deck_finish(false);
        let mut bare = eo_kit::pipeline::plan_building(rec, &kc.world, i as u32, 10.0).expect("plans");
        assert_eq!((bare.plan.material("deck"), bare.plan.material("roof")), (Some("membrane-roof"), Some("membrane-roof")));
        assert_eq!(paint(&mut bare, rec, lift), 0);
        // on (the stalls' lines alone, the plan's columns: the arrows and pillars have their own tests)
        eo_kit::garages::pin_deck_finish(true);
        eo_kit::garages::pin_aisle_arrows(false);
        eo_kit::garages::pin_pillars(false);
        let mut p = eo_kit::pipeline::plan_building(rec, &kc.world, i as u32, 10.0).expect("plans");
        assert_eq!((p.plan.material("deck"), p.plan.material("roof")), (Some("deck-concrete"), Some("deck-concrete")), "the decks and the roof deck in concrete");
        let decks = deck_stalls(rec, &p);
        assert_eq!(decks.len(), p.plan.storeys.len() + 1, "the ground, every deck, the roof");
        let lines = paint(&mut p, rec, lift);
        let white = eo_street::material::StreetMaterial::get().tint("markingWhite");
        assert_eq!(p.plan.material("marking"), Some(paint_srgb(PAINT_BASE, white).as_str()));
        let marks: Vec<_> = p.plan.parts.iter().filter(|q| q.kind == "deck-marking").collect();
        assert_eq!(marks.len(), lines);
        let ring: Vec<[f64; 2]> = rec.polygon.iter().map(|q| [q.x, q.z]).collect();
        let zones = keep_clear(&p.plan, &p.frame);
        let y_of: std::collections::HashMap<usize, f64> = decks.iter().map(|d| (d.storey, d.y)).collect();
        let mut centres: std::collections::HashMap<usize, Vec<([f64; 2], [f64; 2])>> = Default::default();
        for m in &marks {
            let k = m.meta.get("storey").and_then(|v| v.as_u64()).unwrap() as usize;
            let pts: Vec<[f64; 2]> = match &m.shape {
                eo_kit::elevation::Shape::Prism(pts) => pts.iter().map(|q| [q.x, q.z]).collect(),
                _ => panic!("a marking is a prism"),
            };
            assert!((m.y0 - y_of[&k]).abs() < 1e-9 && (m.y1 - m.y0 - lift).abs() < 1e-9, "storey {k}: on the deck's top, the lift thick");
            for q in &pts {
                assert!(inside(*q, &ring) && ring_dist(*q, &ring) > WALL_CLEAR_M - w, "storey {k}: paint by the wall");
            }
            let a = [(pts[0][0] + pts[3][0]) / 2.0, (pts[0][1] + pts[3][1]) / 2.0];
            let b = [(pts[1][0] + pts[2][0]) / 2.0, (pts[1][1] + pts[2][1]) / 2.0];
            let mid = [(a[0] + b[0]) / 2.0, (a[1] + b[1]) / 2.0];
            assert!(!zones.iter().any(|z| z.decks.contains(&k) && inside(mid, &z.quad)), "storey {k}: paint where cars drive up the ramp");
            centres.entry(k).or_default().push((a, b));
        }
        // every stall kept has both its sides painted
        let mut stalls = 0;
        for d in &decks {
            assert!(d.stalls.len() > 20, "storey {}: {} stalls", d.storey, d.stalls.len());
            let lines = &centres[&d.storey];
            for (_, st) in &d.stalls {
                let [fl, fr, br, bl] = st.corners;
                for (a, b) in [(fl, bl), (fr, br)] {
                    let m = [(a[0] + b[0]) / 2.0, (a[1] + b[1]) / 2.0];
                    assert!(lines.iter().any(|(p, q)| seg_dist(m, *p, *q) < 1e-6), "storey {}: a stall side unpainted", d.storey);
                }
                stalls += 1;
            }
        }
        eprintln!("833 Mission St: {stalls} stalls on {} decks, {lines} lines painted", decks.len());
        // the paint is its own group near (its tops alone: two triangles a line), gone far
        let near = eo_kit::pipeline::build_rung_with(&p, 0, 0);
        let group = near.groups.iter().find(|(name, _, _)| Some(name.as_str()) == p.plan.material("marking")).unwrap_or_else(|| panic!("a group of its own: {:?}", near.groups.iter().map(|g| &g.0).collect::<Vec<_>>()));
        assert_eq!(group.2.triangles(), 2 * lines, "two triangles a line");
        assert!(!eo_kit::pipeline::rung_parts(&p, 2).iter().any(|q| q.kind == "deck-marking"), "past 170 m");
        eo_kit::garages::pin_deck_finish(false);
        eo_kit::garages::pin(false);
    }

    /// (`--garage-arrows`) At 833 Mission St every deck's aisles carry their direction arrows: each
    /// the approved arrow's size (18 ft), on its aisle's centre line between the rows pointing along
    /// the aisle (a two-way aisle: one each way), inside the footprint and clear of the ramp zones,
    /// in the marking group and gone at the far rung; off, the stalls' lines alone.
    #[test]
    fn the_decks_aisles_carry_their_arrows() {
        use eo_kit::archetypes::parking_structure::keep_clear;
        let _switches = crate::garage_lights::SWITCHES.lock().unwrap_or_else(|e| e.into_inner());
        eo_kit::garages::pin(true);
        eo_kit::garages::pin_lights(false);
        eo_kit::garages::pin_deck_finish(true);
        let root = eo_kit::repo_root().expect("repo root");
        let (_, kc) = eo_kit::city::KitCity::load(&root).expect("city");
        let i = kc.records.iter().position(|r| r.key == "156123224").unwrap();
        let rec = &kc.records[i];
        let lift = eo_street::StreetOptions::load().expect("street options").marking_lift;
        eo_kit::garages::pin_pillars(true);
        let len = eo_data::standards::deviation("garage-aisle-arrows").unwrap();
        let arrows_of = |p: &eo_kit::pipeline::Planned| p.plan.parts.iter().filter(|q| q.meta.get("part").and_then(|v| v.as_str()) == Some("deck-arrow")).count();
        // off
        eo_kit::garages::pin_aisle_arrows(false);
        let mut bare = eo_kit::pipeline::plan_building(rec, &kc.world, i as u32, 10.0).expect("plans");
        let lines = paint(&mut bare, rec, lift);
        assert_eq!(arrows_of(&bare), 0);
        // on
        eo_kit::garages::pin_aisle_arrows(true);
        assert!(eo_kit::garages::cache_tag().contains("-arrows-v"), "the kit tiles keyed on them");
        let mut p = eo_kit::pipeline::plan_building(rec, &kc.world, i as u32, 10.0).expect("plans");
        assert_eq!(paint(&mut p, rec, lift), lines, "the same lines");
        let decks = deck_stalls(rec, &p);
        let ring: Vec<[f64; 2]> = rec.polygon.iter().map(|q| [q.x, q.z]).collect();
        let zones = keep_clear(&p.plan, &p.frame);
        let mut by_deck: std::collections::HashMap<usize, usize> = Default::default();
        for m in p.plan.parts.iter().filter(|q| q.meta.get("part").and_then(|v| v.as_str()) == Some("deck-arrow")) {
            let k = m.meta.get("storey").and_then(|v| v.as_u64()).unwrap() as usize;
            let pts: Vec<[f64; 2]> = match &m.shape {
                eo_kit::elevation::Shape::Prism(pts) => pts.iter().map(|q| [q.x, q.z]).collect(),
                _ => panic!("an arrow is a prism"),
            };
            assert_eq!(pts.len(), 7, "a straight arrow's outline");
            assert!(m.kind == "deck-marking" && (m.slot == "marking" || m.slot == "marking-arrow"), "painted as the lines are");
            let (tail, tip) = ([(pts[0][0] + pts[6][0]) / 2.0, (pts[0][1] + pts[6][1]) / 2.0], pts[3]);
            let along = [tip[0] - tail[0], tip[1] - tail[1]];
            assert!((along[0].hypot(along[1]) - len).abs() < 1e-6, "storey {k}: the approved length");
            for q in &pts {
                assert!(inside(*q, &ring), "storey {k}: an arrow outside the deck");
            }
            assert!(!zones.iter().any(|z| z.decks.contains(&k) && (inside(tail, &z.quad) || inside(tip, &z.quad))), "storey {k}: an arrow on the ramp's way");
            // in an aisle of this deck, along it, in the lane to its right
            let d = decks.iter().find(|d| d.storey == k).unwrap();
            let lane = d.layout.aisles.iter().find_map(|a| {
                let (dx, dz) = (a.b[0] - a.a[0], a.b[1] - a.a[1]);
                let l = dx.hypot(dz);
                let t = [dx / l, dz / l];
                let n = [-t[1], t[0]];
                let mid = [(tail[0] + tip[0]) / 2.0, (tail[1] + tip[1]) / 2.0];
                let off = (mid[0] - a.a[0]) * n[0] + (mid[1] - a.a[1]) * n[1];
                let cos = (along[0] * t[0] + along[1] * t[1]) / len;
                (off.abs() <= a.width / 2.0 && cos.abs() > 0.999).then_some((a.one_way, off, cos, a.width))
            });
            let (one_way, off, cos, w) = lane.unwrap_or_else(|| panic!("storey {k}: an arrow in no aisle"));
            let _ = (one_way, w, cos);
            assert!(off.abs() < 1e-6, "storey {k}: an arrow off the aisle's centre line ({off:.2} m)");
            *by_deck.entry(k).or_default() += 1;
        }
        let total: usize = by_deck.values().sum();
        eprintln!("833 Mission St: {total} aisle arrows on {} of {} decks", by_deck.len(), decks.len());
        assert!(decks.iter().all(|d| by_deck.get(&d.storey).copied().unwrap_or(0) >= 2), "every deck's aisles arrowed: {by_deck:?}");
        assert!(!eo_kit::pipeline::rung_parts(&p, 2).iter().any(|q| q.kind == "deck-marking"), "past 170 m");
        eo_kit::garages::pin_aisle_arrows(false);
        eo_kit::garages::pin_pillars(false);
        eo_kit::garages::pin_deck_finish(false);
        eo_kit::garages::pin(false);
    }

    /// (`--garage-pillars`) At 833 Mission St the columns stand along the drive aisles' edges, as the
    /// garage's photographs show them: none in an aisle (each its aisle face on the stall front line,
    /// clear of every aisle's lane), on a stall line a column bay apart, over each other on every
    /// storey, clear of the ramp zones; the stalls keep their places beside them (the plan's own grid
    /// had stood columns in the aisles and taken whole stalls); the lines and arrows yellow, each
    /// level's columns its colour over a white base; off, the plan's grid and the white again.
    #[test]
    fn the_columns_line_the_aisles_and_wear_their_level_colours() {
        use eo_kit::archetypes::parking_structure::{keep_clear, COLUMN_M};
        let _switches = crate::garage_lights::SWITCHES.lock().unwrap_or_else(|e| e.into_inner());
        eo_kit::garages::pin(true);
        eo_kit::garages::pin_lights(false);
        eo_kit::garages::pin_deck_finish(true);
        eo_kit::garages::pin_aisle_arrows(true);
        let root = eo_kit::repo_root().expect("repo root");
        let (_, kc) = eo_kit::city::KitCity::load(&root).expect("city");
        let i = kc.records.iter().position(|r| r.key == "156123224").unwrap();
        let rec = &kc.records[i];
        let lift = eo_street::StreetOptions::load().expect("street options").marking_lift;
        let columns_of = |p: &eo_kit::pipeline::Planned| -> Vec<[f64; 2]> { p.plan.parts.iter().filter(|q| q.kind == "column").map(|q| q.basis.origin).collect() };
        // off: the plan's grid, white paint
        eo_kit::garages::pin_pillars(false);
        let mut grid = eo_kit::pipeline::plan_building(rec, &kc.world, i as u32, 10.0).expect("plans");
        assert_eq!(place_pillars(&mut grid, rec), 0);
        paint(&mut grid, rec, lift);
        let white = marking_tint("white");
        assert_eq!(grid.plan.material("marking"), Some(paint_srgb(PAINT_BASE, white).as_str()));
        let stalls_grid: usize = deck_stalls(rec, &grid).iter().map(|d| d.stalls.len()).sum();
        // on
        eo_kit::garages::pin_pillars(true);
        assert!(eo_kit::garages::cache_tag().contains("-pillars-v"), "the kit tiles keyed on them");
        let mut p = eo_kit::pipeline::plan_building(rec, &kc.world, i as u32, 10.0).expect("plans");
        let placed = place_pillars(&mut p, rec);
        paint(&mut p, rec, lift);
        let decks = deck_stalls(rec, &p);
        let layout = &decks.iter().find(|d| d.storey == 1).unwrap().layout;
        let ring: Vec<[f64; 2]> = rec.polygon.iter().map(|q| [q.x, q.z]).collect();
        let zones = keep_clear(&p.plan, &p.frame);
        let cols = columns_of(&p);
        let uppers = p.plan.parts.iter().filter(|q| q.kind == "column" && q.slot != "pillar-base").count();
        assert_eq!(uppers, placed * p.plan.storeys.len(), "a column a storey at each place");
        let mut places: Vec<[f64; 2]> = vec![];
        for c in &cols {
            if !places.iter().any(|q| (q[0] - c[0]).hypot(q[1] - c[1]) < 1e-6) {
                places.push(*c);
            }
        }
        assert_eq!(places.len(), placed, "over each other on every storey");
        for c in &places {
            assert!(inside(*c, &ring), "a column outside the garage");
            assert!(!zones.iter().any(|z| inside(*c, &z.quad)), "a column on the ramp's way");
            for a in &layout.aisles {
                let (dx, dz) = (a.b[0] - a.a[0], a.b[1] - a.a[1]);
                let l = dx.hypot(dz);
                let t = [dx / l, dz / l];
                let along = (c[0] - a.a[0]) * t[0] + (c[1] - a.a[1]) * t[1];
                let off = ((c[0] - a.a[0]) * -t[1] + (c[1] - a.a[1]) * t[0]).abs();
                if along > -1.0 && along < l + 1.0 {
                    assert!(off >= a.width / 2.0 + COLUMN_M / 2.0 - 1e-6, "a column {off:.2} m off an aisle's centre line, in the aisle");
                }
            }
        }
        // the old grid stood columns in the aisles; the new places none (above) and keep the stalls
        let grid_cols = columns_of(&grid);
        let in_aisle = |c: &[f64; 2]| layout.aisles.iter().any(|a| {
            let (dx, dz) = (a.b[0] - a.a[0], a.b[1] - a.a[1]);
            let l = dx.hypot(dz);
            let t = [dx / l, dz / l];
            let along = (c[0] - a.a[0]) * t[0] + (c[1] - a.a[1]) * t[1];
            along > 0.0 && along < l && ((c[0] - a.a[0]) * -t[1] + (c[1] - a.a[1]) * t[0]).abs() < a.width / 2.0
        });
        let grid_in = grid_cols.iter().filter(|c| in_aisle(c)).count();
        let stalls_now: usize = decks.iter().map(|d| d.stalls.len()).sum();
        eprintln!("833 Mission St: {placed} columns a storey along the aisles (the grid's {} had {grid_in} in an aisle); {stalls_now} stalls kept (the grid's {stalls_grid})", grid_cols.len());
        assert!(placed > 40, "{placed} columns");
        assert!(stalls_now >= stalls_grid, "the stalls keep their places: {stalls_now} against {stalls_grid}");
        // the photographed paint: yellow lines and arrows, the levels' colours over a white base
        let yellow = marking_tint("yellow");
        assert_eq!(p.plan.material("marking"), Some(paint_srgb(PAINT_BASE, yellow).as_str()));
        let survey = eo_kit::garages::survey("156123224").expect("surveyed");
        for (k, st) in p.plan.storeys.iter().enumerate() {
            let slots: std::collections::BTreeSet<&str> = p.plan.parts.iter().filter(|q| q.kind == "column" && q.meta.get("storey").and_then(|v| v.as_u64()) == Some(st.index as u64)).map(|q| q.slot.as_str()).collect();
            let level = format!("pillar-level-{}", k % survey.level_colours.len());
            assert!(slots.contains("pillar-base") && slots.contains(level.as_str()), "storey {k}: {slots:?}");
        }
        assert!(p.plan.material("pillar-level-0").is_some_and(|m| m.starts_with("painted-concrete@")), "the levels' colours, on concrete");
        assert_eq!(p.plan.material("pillar-base"), Some("painted-concrete"), "the white base on concrete, not the timber trim's paint");
        eo_kit::garages::pin_pillars(false);
        eo_kit::garages::pin_aisle_arrows(false);
        eo_kit::garages::pin_deck_finish(false);
        eo_kit::garages::pin(false);
    }

    /// (`--garage-bays`) At 833 Mission St the surveyed bays are marked on stalls already there: four
    /// car-share bays on the ground nearest the main entrance, in one row, each filled green inside
    /// its lines; twelve reserved bays on each of decks 1 and 2 nearest an entrance; every stall,
    /// column and line where it was (the bays only paint); each bay's word at the approved 12 in,
    /// CAR SHARE white and RESERVED in the lines' colour, inside its stall past its head's set-in,
    /// read from the aisle; off, no bay.
    #[test]
    fn the_bays_are_marked_on_the_stalls_already_there() {
        let _switches = crate::garage_lights::SWITCHES.lock().unwrap_or_else(|e| e.into_inner());
        eo_kit::garages::pin(true);
        eo_kit::garages::pin_lights(false);
        eo_kit::garages::pin_deck_finish(true);
        eo_kit::garages::pin_aisle_arrows(true);
        eo_kit::garages::pin_pillars(true);
        let root = eo_kit::repo_root().expect("repo root");
        let (_, kc) = eo_kit::city::KitCity::load(&root).expect("city");
        let i = kc.records.iter().position(|r| r.key == "156123224").unwrap();
        let rec = &kc.records[i];
        let lift = eo_street::StreetOptions::load().expect("street options").marking_lift;
        let plan = |bays: bool| {
            eo_kit::garages::pin_bays(bays);
            let mut p = eo_kit::pipeline::plan_building(rec, &kc.world, i as u32, 10.0).expect("plans");
            place_pillars(&mut p, rec);
            p
        };
        let parts_of = |p: &eo_kit::pipeline::Planned, part: &str| p.plan.parts.iter().filter(|q| q.meta.get("part").and_then(|v| v.as_str()) == Some(part)).count();
        // off
        let mut off = plan(false);
        let lines = paint(&mut off, rec, lift);
        assert_eq!(parts_of(&off, "deck-bay"), 0);
        let stalls_off: Vec<(usize, Vec<usize>)> = deck_stalls(rec, &off).iter().map(|d| (d.storey, d.stalls.iter().map(|(i, _)| *i).collect())).collect();
        // on
        let mut p = plan(true);
        assert!(eo_kit::garages::cache_tag().contains("-bays-v"), "the kit tiles keyed on them");
        assert_eq!(paint(&mut p, rec, lift), lines, "the same lines");
        let decks = deck_stalls(rec, &p);
        let stalls_on: Vec<(usize, Vec<usize>)> = decks.iter().map(|d| (d.storey, d.stalls.iter().map(|(i, _)| *i).collect())).collect();
        assert_eq!(stalls_on, stalls_off, "every stall where it was");
        assert_eq!(p.plan.parts.iter().filter(|q| q.kind == "column").count(), off.plan.parts.iter().filter(|q| q.kind == "column").count(), "every column where it was");
        let uses = bay_uses(rec, &decks);
        let count = |k: usize, u: eo_kit::garages::BayUse| uses.iter().filter(|((s, _), v)| *s == k && **v == u).count();
        assert_eq!(count(0, eo_kit::garages::BayUse::CarShare), 4, "four car-share bays on the ground");
        assert_eq!((count(1, eo_kit::garages::BayUse::Reserved), count(2, eo_kit::garages::BayUse::Reserved)), (12, 12), "twelve reserved on decks 1 and 2");
        assert_eq!(uses.len(), 28);
        // the car-share row: by the main entrance, one front line, one way in
        let g = eo_kit::garages::registry().unwrap().garages.get("156123224").unwrap();
        let ground = decks.iter().find(|d| d.storey == 0).unwrap();
        let share: Vec<&Stall> = ground.stalls.iter().filter(|(i, _)| uses.get(&(0, *i)) == Some(&eo_kit::garages::BayUse::CarShare)).map(|(_, s)| s).collect();
        let n0 = share[0].inward;
        assert!(share.iter().all(|s| s.inward[0] * n0[0] + s.inward[1] * n0[1] > 0.999), "one row");
        let near = |s: &Stall| (s.centre[0] - g.entrances[0][0]).hypot(s.centre[1] - g.entrances[0][1]);
        let nearest_any = ground.stalls.iter().filter(|(_, s)| s.kind == eo_street::lots::StallKind::Regular).map(|(_, s)| near(s)).fold(f64::MAX, f64::min);
        assert!((share.iter().map(|s| near(s)).fold(f64::MAX, f64::min) - nearest_any).abs() < 1e-9, "the row starts at the stall nearest the main entrance");
        // the green, inside its stalls; no words yet
        assert_eq!(p.plan.material("bay-green").map(|m| m.to_string()), Some(paint_srgb(PAINT_BASE, eo_street::material::StreetMaterial::get().tint("markingBikeGreen"))));
        let fills: Vec<&eo_kit::elevation::Part> = p.plan.parts.iter().filter(|q| q.slot == "bay-green").collect();
        assert_eq!(fills.len(), 4, "a fill a car-share bay");
        for f in &fills {
            let eo_kit::elevation::Shape::Prism(pts) = &f.shape else { panic!("a fill is a prism") };
            let held = share.iter().any(|s| pts.iter().all(|q| inside([q.x, q.z], &s.corners[..])));
            assert!(held, "a fill outside its stall");
        }
        // the approved letter height paints the words in the game's own pass
        assert_eq!(stencil_cap(), Some(0.3048), "12 in, approved");
        let painted_words = p.plan.parts.iter().filter(|q| q.meta.get("part").and_then(|v| v.as_str()) == Some("deck-bay") && q.slot != "bay-green").count();
        if eo_props::stencil::bold_face().is_some() {
            assert!(painted_words > 28 * 8, "{painted_words} word pieces painted");
            assert!(p.plan.parts.iter().any(|q| q.slot == "marking-white") && p.plan.parts.iter().any(|q| q.slot == "marking" && q.meta.get("part").and_then(|v| v.as_str()) == Some("deck-bay")), "CAR SHARE white, RESERVED in the lines' colour");
        }
        // with a letter height (the check alone): every word piece inside its stall, past the set-in
        if eo_props::stencil::bold_face().is_some() {
            let mut w = plan(true);
            paint(&mut w, rec, lift);
            let before = w.plan.parts.len();
            let (bays, pieces) = paint_bays(&mut w, rec, &decks, lift, Some(0.3048));
            assert_eq!(bays, 28);
            assert!(pieces > 28 * 8, "{pieces} word pieces");
            let words = &w.plan.parts[before..];
            for q in words.iter().filter(|q| q.slot != "bay-green") {
                let eo_kit::elevation::Shape::Prism(pts) = &q.shape else { panic!() };
                let k = q.meta.get("storey").and_then(|v| v.as_u64()).unwrap() as usize;
                let d = decks.iter().find(|d| d.storey == k).unwrap();
                let held = d.stalls.iter().filter(|(i, _)| uses.contains_key(&(k, *i))).any(|(_, s)| {
                    pts.iter().all(|p| {
                        let c = [p.x, p.z];
                        let into = (c[0] - s.corners[0][0]) * s.inward[0] + (c[1] - s.corners[0][1]) * s.inward[1];
                        inside(c, &s.corners[..]) && into >= WORD_SET_IN_M - 0.02
                    })
                });
                assert!(held, "storey {k}: a word piece outside its bay or over its head");
            }
            eprintln!("833 Mission St: {bays} bays, {pieces} word pieces at 12 in");
        }
        eo_kit::garages::pin_bays(false);
        eo_kit::garages::pin_pillars(false);
        eo_kit::garages::pin_aisle_arrows(false);
        eo_kit::garages::pin_deck_finish(false);
        eo_kit::garages::pin(false);
    }

    #[test]
    fn floor_decals_cover_833_mission_aisles_and_stall_rows() {
        let _switches = crate::garage_lights::SWITCHES.lock().unwrap_or_else(|e| e.into_inner());
        eo_kit::garages::pin(true);
        crate::cc0_decals::set_garage_floor_decals(true);
        let root = eo_kit::repo_root().expect("repo root");
        let (city, kc) = eo_kit::city::KitCity::load(&root).expect("city");
        let rec = kc.records.iter().find(|r| r.key == "156123224").unwrap();
        let ring: Vec<[f64; 2]> = rec.polygon.iter().map(|p| [p.x, p.z]).collect();
        let g = eo_kit::garages::registry().unwrap().garages.get("156123224").unwrap();
        let solved = layouts(&rec.key, &ring, &g.entrances).unwrap();
        let mut fm = vec![];
        floor_decals_for_layout(&rec.key, &solved[1], &mut fm);
        let aisles = fm.iter().filter(|d| (d.kind & 255) == crate::cc0_decals::DK_GARAGE_AISLE).count();
        let rows = fm.iter().filter(|d| (d.kind & 255) == crate::cc0_decals::DK_GARAGE_STALL_ROW).count();
        eprintln!("833 Mission St floor decals: {aisles} aisles, {rows} stall rows ({} total)", fm.len());
        assert_eq!(aisles, solved[1].aisles.len());
        assert!(rows >= aisles && fm.len() < 120, "compact grouped decals: {aisles} aisles, {rows} rows");
        let all = floor_decals(&city);
        assert!(all.len() > fm.len(), "citywide garage floor decals: {}", all.len());
        crate::cc0_decals::set_garage_floor_decals(false);
        assert!(floor_decals(&city).is_empty(), "kill switch turns off floor decals");
        crate::cc0_decals::set_garage_floor_decals(true);
        eo_kit::garages::pin(false);
    }
}
