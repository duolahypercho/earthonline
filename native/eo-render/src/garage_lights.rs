//! (`--garage-lights`, with `--garage-structures`) The parking garages' luminaires lit at all
//! hours: their lenses glow at their luminance (draw.wgsl, `// sf:GARAGE_LIGHTS`), and near the
//! eye their light falls on the decks, the cars and the people under them (sky_lights.wgsl).
//!
//! The luminaires are eo-kit's (`parking_structure::luminaires`): a Lambertian downlight on each
//! storey's soffit, sized to the CBC's least egress light (`garage-egress-illumination`, 1 fc).
//! A lens carries `GLOW_CODE` in its vertex normal's w byte (kit.rs): under the facade clutter's
//! glow codes (64 and up, draw.wgsl now tests those as over 0.5) and over the facade weather's
//! marks (1-62), on a lens no other code marks.

/// The lens's code in a kit vertex normal's w byte.
pub const GLOW_CODE: u8 = 63;

/// The luminaires' colour, linear RGB at unit luminance: a crisp neutral-white commercial LED
/// (about 4500 K, as modern relamped garages commonly are). INFERRED.
pub const RGB: [f32; 3] = [0.99, 0.99, 0.96];

/// The frame list's kind of a luminaire's light (sky_lights.wgsl `lt_garage`, sky_light.wgsl):
/// a Lambertian downlight lighting only its own storey, down to `size` under it.
pub const LIGHT_KIND: u32 = 9;
// Only the transient frame list changes. The legacy tag overlaps neon.
// Keep the deck (10) and shadowed interior fixture (11) distinct.
const SOURCE_LIGHT_KIND: u32 = 12;
/// A luminaire's entry in the shop windows' list (`GpuShopLight::kind`; sky_lights.wgsl
/// `lights_shops` hands it to `lt_garage`), apart from the shops' and the market's kinds.
pub const ENTRY_KIND: u32 = 0x8100;
/// Its light ends where the floor under its axis falls to `FLOOR_LUX` (I0 h^2 / d^4).
pub const FLOOR_LUX: f64 = 0.5;
/// The luminaires near the eye are lit: within this far across, and with the band they light
/// within `BAND_REACH_M` of the eye's height (its own deck and the next each way).
pub const REACH_M: f64 = 35.0;
pub const BAND_REACH_M: f64 = 4.0;
/// A luminaire lights down to its mount over its deck and this much more (the deck's own face).
pub const BAND_MARGIN_M: f64 = 0.15;

/// (the deck fill, `--no-garage-deck-fill` without it) The frame list's kind of a piece of a
/// storey's deck lit as its luminaires light it on average (eo-kit `DeckFill`: their flux over the
/// deck), where they are not lit one by one: the decks seen from the street, the far parts of the
/// eye's own. sky_light.wgsl `gl_deck_e`; its `intensity` is 0, so every other pass that reads
/// the frame list (the haze, the streaks, the people, the contact shadows) takes nothing from it.
pub const DECK_KIND: u32 = 10;
/// A deck piece's entry in the shop windows' list (sky_lights.wgsl `lt_deck`).
pub const DECK_ENTRY_KIND: u32 = 0x8101;
/// The deck's albedo for the light it sends back up to the soffit over it: aged concrete,
/// INFERRED from the reference sheet eo-look's `bounce::GROUND_ALBEDO` cites (US EPA 2012: new grey
/// concrete about 0.40, weathered lower; a garage deck tyre-worn and oil-stained, at its low end).
pub const DECK_ALBEDO: f64 = 0.25;
/// How far across the near luminaires hand over to their deck's fill (m): from `REACH_M` less
/// the farthest a luminaire's light reaches (beyond it a point's light is not all gathered) this
/// much nearer the eye out to there.
pub const HANDOVER_M: f64 = 6.0;

static DECK_FILL: crate::own_switch::Switch = crate::own_switch::Switch::new(true);
static ENCLOSURE: crate::own_switch::Switch = crate::own_switch::Switch::new(true);
static CINEMATIC: crate::own_switch::Switch = crate::own_switch::Switch::new(true);
static REF_LOOKDEV: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// One garage's coarse bounding box and covered-storey pieces, kept on the CPU once `shop_entries`
/// plans the garages so the camera meter (`cine_post.rs`) knows when the eye stands inside a
/// covered deck and can open up daytime exposure cleanly (0 outdoors, zero frame-time cost).
struct GarageEnclosureBox {
    min: [f32; 3],
    max: [f32; 3],
    pieces: Vec<eo_kit::archetypes::parking_structure::DeckFill>,
}

static ENCLOSURE_BOXES: std::sync::RwLock<Vec<GarageEnclosureBox>> = std::sync::RwLock::new(Vec::new());

/// Vertical margin (m) on deck-piece Y tests so points right on a floor or soffit stay inside
/// their own storey without ever bleeding across the 0.30 m slab into the next.
pub const DECK_Y_MARGIN_M: f32 = 0.06;

/// Distance (m) inward from a garage's nearest open perimeter edge over which indoor daytime
/// camera exposure adaptation ramps from 0 to 1. INFERRED.
pub const INDOOR_ADAPT_M: f64 = 2.5;

fn build_enclosure_box(pieces: Vec<eo_kit::archetypes::parking_structure::DeckFill>) -> Option<GarageEnclosureBox> {
    if pieces.is_empty() {
        return None;
    }
    let (mut min, mut max) = ([f32::MAX; 3], [f32::MIN; 3]);
    for f in &pieces {
        for c in f.corners() {
            min[0] = min[0].min(c[0] as f32);
            max[0] = max[0].max(c[0] as f32);
            min[2] = min[2].min(c[1] as f32);
            max[2] = max[2].max(c[1] as f32);
        }
        min[1] = min[1].min(f.y[0] as f32 - 0.15);
        max[1] = max[1].max(f.y[1] as f32 + 0.15);
    }
    Some(GarageEnclosureBox { min, max, pieces })
}

fn eye_indoor_share_in(boxes: &[GarageEnclosureBox], eye: [f32; 3]) -> f32 {
    let (ex, ey, ez) = (eye[0] as f64, eye[1] as f64, eye[2] as f64);
    let mut best = 0.0_f64;
    for b in boxes {
        if eye[0] < b.min[0] || eye[0] > b.max[0] || eye[1] < b.min[1] || eye[1] > b.max[1] || eye[2] < b.min[2] || eye[2] > b.max[2] {
            continue;
        }
        for (k, f) in b.pieces.iter().enumerate() {
            if ey < f.y[0] - 0.10 || ey > f.y[1] + 0.10 || !f.holds(ex, ez) {
                continue;
            }
            let (dx, dz) = (ex - f.centre[0], ez - f.centre[1]);
            let s = dx * f.along[0] + dz * f.along[1];
            let w = -dx * f.along[1] + dz * f.along[0];
            // Distance to slanted ends (perimeter walls)
            let mut d = (s - (f.edges[0] + f.edges[1] * w)).min((f.edges[2] + f.edges[3] * w) - s);
            // Distance to open long sides (where no sibling piece continues past the edge)
            let nw = [-f.along[1], f.along[0]];
            let side = if w >= 0.0 { 1.0 } else { -1.0 };
            let step = (f.half_w - w.abs()).max(0.0) + 0.4;
            let bx = ex + nw[0] * side * step;
            let bz = ez + nw[1] * side * step;
            let open_side = !b.pieces.iter().enumerate().any(|(j, g)| {
                j != k && ey >= g.y[0] - 0.10 && ey <= g.y[1] + 0.10 && g.holds(bx, bz)
            });
            if open_side {
                d = d.min(f.half_w - w.abs());
            }
            let share = eo_look::math::smoothstep(0.0, INDOOR_ADAPT_M, d.max(0.0));
            best = best.max(share);
        }
    }
    best as f32
}

/// (`--garage-lights`, `--no-garage-enclosure` off) How far inside a covered garage storey the
/// camera eye stands (`0.0` outside every garage or when enclosure / deck fill is off, rising
/// smoothly to `1.0` over `INDOOR_ADAPT_M` inside a covered deck).
pub fn eye_indoor_share(eye: [f32; 3]) -> f32 {
    if !enclosure() || !deck_fill() {
        return 0.0;
    }
    let boxes = ENCLOSURE_BOXES.read().unwrap_or_else(|e| e.into_inner());
    if boxes.is_empty() {
        return 0.0;
    }
    eye_indoor_share_in(&boxes, eye)
}

/// (`--no-garage-deck-fill`) Off: the luminaires lit one by one near the eye alone, as before it.
pub fn set_deck_fill(on: bool) {
    DECK_FILL.store(on, std::sync::atomic::Ordering::Relaxed);
}

/// The deck fill (with `--garage-lights`; on unless `--no-garage-deck-fill`).
pub fn deck_fill() -> bool {
    DECK_FILL.load(std::sync::atomic::Ordering::Relaxed)
}

/// (`--no-garage-enclosure`) Off: outdoor ambient inside a garage storey is unattenuated
/// (`gl_enclosure` returns 1.0).
pub fn set_enclosure(on: bool) {
    ENCLOSURE.store(on, std::sync::atomic::Ordering::Relaxed);
}

/// Garage interior ambient enclosure (with `--garage-lights`; on unless `--no-garage-enclosure`).
pub fn enclosure() -> bool {
    ENCLOSURE.load(std::sync::atomic::Ordering::Relaxed)
}

/// (`--no-garage-cinematic`) Off: restores the earlier garage enclosure, luminaire, concrete-wear,
/// near-field AO, and indoor exposure behavior before the cinematic lookdev pass.
pub fn set_cinematic(on: bool) {
    CINEMATIC.store(on, std::sync::atomic::Ordering::Relaxed);
}

/// Garage cinematic lookdev pass (with `--garage-structures` / `--garage-lights`; on unless
/// `--no-garage-cinematic`).
pub fn cinematic() -> bool {
    CINEMATIC.load(std::sync::atomic::Ordering::Relaxed)
}

/// (`--ref-lookdev` / `--no-ref-lookdev`) Opt-in real-world reference-matched lookdev pass
/// (`Docs/GAME-REF-AUDIT.md`): off by default everywhere (`0.000 ms`, bit-identical baseline).
pub fn set_ref_lookdev(on: bool) {
    REF_LOOKDEV.store(on, std::sync::atomic::Ordering::Relaxed);
}

/// Whether `--ref-lookdev` is active (off by default).
pub fn ref_lookdev() -> bool {
    REF_LOOKDEV.load(std::sync::atomic::Ordering::Relaxed)
}

/// Where the near luminaires hand over to the deck fill: [from, to] m across from the eye.
pub fn handover() -> [f64; 2] {
    let reach = eo_kit::archetypes::parking_structure::luminaire_photometry().map(|p| (p.candela * p.mount * p.mount / FLOOR_LUX).powf(0.25)).unwrap_or(0.0);
    let to = REACH_M - reach;
    [to - HANDOVER_M, to]
}

/// The constants every light shader reads (with the shop windows': shop_lights.rs `wgsl`); the
/// code that reads them is compiled in only with the feature (`// sf:GARAGE_LIGHTS`).
pub fn consts_wgsl() -> String {
    let features = crate::look::shader_features();
    let light_kind = if features.source_lighting && features.garage_lights { SOURCE_LIGHT_KIND } else { LIGHT_KIND };
    let nit = eo_kit::archetypes::parking_structure::luminaire_photometry().map(|p| p.candela / p.lens_area).unwrap_or(0.0);
    format!(
        "\n// generated by garage_lights.rs (`--garage-lights`)\nconst GL_KIND: u32 = {light_kind}u;\nconst GL_ENTRY: u32 = {ENTRY_KIND}u;\nconst GL_CODE: f32 = {}.0;\nconst GL_LENS_NIT: f32 = {:.1};\n// radiance units per cd/m2 by day (eo-look phys: one unit of irradiance is lux_per_unit lux)\nconst GL_DAY_UNITS: f32 = {:.6e};\nconst GL_RGB: vec3<f32> = vec3<f32>({:.3}, {:.3}, {:.3});\nconst GL_REACH_M: f32 = {REACH_M:.1};\nconst GL_BAND_REACH_M: f32 = {BAND_REACH_M:.1};\nconst GL_BAND_MARGIN_M: f32 = {BAND_MARGIN_M:.2};\n// (the deck fill)\nconst GL_DECK_ON: bool = {};\nconst GL_ENCLOSURE: bool = {};\nconst GL_CINEMATIC: bool = {};\nconst GL_DECK_KIND: u32 = {DECK_KIND}u;\nconst GL_DECK_ENTRY: u32 = {DECK_ENTRY_KIND}u;\nconst GL_DECK_ALBEDO: f32 = {DECK_ALBEDO:.3};\nconst GL_DECK_REACH_M: f32 = {:.1};\nconst GL_DROP_M: f32 = {:.3};\nconst GL_HAND_NEAR_M: f32 = {:.2};\nconst GL_HAND_FAR_M: f32 = {:.2};\n",
        GLOW_CODE,
        nit,
        1.0 / eo_look::phys::lux_per_unit(),
        RGB[0],
        RGB[1],
        RGB[2],
        deck_fill(),
        enclosure(),
        cinematic(),
        crate::sky::CLUSTER_FAR_M,
        eo_kit::archetypes::parking_structure::LUMINAIRE_DROP_M,
        handover()[0],
        handover()[1]
    )
}

/// The draw shader's part (nothing without the feature: compiled out).
pub fn draw_wgsl() -> String {
    "\n// sf:GARAGE_LIGHTS+\n// radiance units per cd/m2 this frame: the daylight's by day, the lamps' at night (props_draw.wgsl `pr_sl_units`)\nfn gl_units() -> f32 {\n    let w = clamp(max(skyu.night.x, skyu.night.z), 0.0, 1.0);\n    return GL_DAY_UNITS * pow(max(skyu.bloom_w2.z / GL_DAY_UNITS, 1.0), w);\n}\n// sf:end\n".to_string()
}

/// A deck fill's piece as an entry of the shop windows' list (sky_lights.wgsl `lt_deck` reads it):
/// its middle and deck (pos), its axis and soffit (dir), its walls (colour: s at w 0 either end
/// and its half width; area and open: their slopes), its mean light (candela, lux).
pub fn deck_entry(f: &eo_kit::archetypes::parking_structure::DeckFill) -> crate::shop_lights::GpuShopLight {
    crate::shop_lights::GpuShopLight {
        pos: [f.centre[0] as f32, f.y[0] as f32, f.centre[1] as f32],
        range: 0.0,
        colour: [f.edges[0] as f32, f.edges[2] as f32, f.half_w as f32],
        candela: f.lux as f32,
        dir: [f.along[0] as f32, f.y[1] as f32, f.along[1] as f32],
        area: f.edges[1] as f32,
        open: f.edges[3] as f32,
        span: 24.0,
        security: 0.0,
        kind: DECK_ENTRY_KIND,
    }
}

/// Every garage's luminaires as entries of the shop windows' light list (none without the
/// switch): each lens's middle, its peak intensity straight down, the band it lights (its mount
/// and `BAND_MARGIN_M`, in `area`), lit at all hours (`span` 24).
pub fn shop_entries(kc: &eo_kit::city::KitCity, set: &crate::kit::KitSet) -> Vec<crate::shop_lights::GpuShopLight> {
    use eo_kit::archetypes::parking_structure::luminaires;
    let (Some(reg), Some(sw)) = (eo_kit::garages::registry().filter(|_| eo_kit::garages::lights()), set.streets.as_deref()) else {
        if let Ok(mut b) = ENCLOSURE_BOXES.write() {
            b.clear();
        }
        return vec![];
    };
    let mut out = vec![];
    let mut boxes = vec![];
    for (b, rec) in kc.records.iter().enumerate() {
        if !reg.garages.contains_key(&rec.key) || kc.excluded.contains(&b) || rec.polygon.len() < 3 {
            continue;
        }
        let (floor, _, _) = crate::kit::kit_floor(kc, sw, b as u32);
        let Some(p) = crate::kit::plan_kit_building(kc, Some(sw), b as u32, floor.y) else { continue };
        if p.classified.archetype != eo_kit::classify::PARKING_STRUCTURE {
            continue;
        }
        if deck_fill() {
            // (the deck fill) each piece: its middle and deck (pos), its axis and soffit (dir),
            // its walls (colour: s at w 0 either end and its half width; area and open: their
            // slopes), its mean light (candela, lux)
            let fills = eo_kit::archetypes::parking_structure::deck_fills(&p.plan);
            out.extend(fills.iter().map(deck_entry));
            if let Some(gb) = build_enclosure_box(fills) {
                boxes.push(gb);
            }
        }
        for l in luminaires(&p.plan) {
            let range = (l.candela * l.mount * l.mount / FLOOR_LUX).powf(0.25);
            out.push(crate::shop_lights::GpuShopLight {
                pos: l.pos.map(|v| v as f32),
                range: range as f32,
                colour: RGB,
                candela: l.candela as f32,
                dir: [0.0, -1.0, 0.0],
                area: (l.mount + BAND_MARGIN_M) as f32,
                open: 0.0,
                span: 24.0,
                security: 1.0,
                kind: ENTRY_KIND,
            });
        }
        if ref_lookdev() {
            // (`--ref-lookdev`) Dedicated warm-white local lobby wall-sconce wash light in front of
            // each lift lobby's glowing sconce between the two elevator doors, evenly illuminating
            // the brushed stainless doors, wrap-around jambs, off-white CMU pier, call panel & apron.
            for part in p.plan.parts.iter().filter(|q| q.kind == "lobby-sconce-lens") {
                let s_mid = 0.5 * (part.s0 + part.s1);
                let w_out = part.w0.min(part.w1) - 0.52;
                let (wx, wz) = part.basis.at(s_mid, w_out);
                let floor_y = part.meta.get("floorY").and_then(|v| v.as_f64()).unwrap_or(part.y0 - 1.9);
                let soffit_y = part.meta.get("soffitY").and_then(|v| v.as_f64()).unwrap_or(part.y1 + 0.55);
                let ly = (soffit_y - 0.14).max(part.y1 + 0.12);
                let mount = (ly - floor_y).max(1.2);
                let candela = 165.0_f64;
                let range = (candela * mount * mount / FLOOR_LUX).powf(0.25).clamp(4.5, 9.0);
                out.push(crate::shop_lights::GpuShopLight {
                    pos: [wx as f32, ly as f32, wz as f32],
                    range: range as f32,
                    colour: [1.0, 0.965, 0.90],
                    candela: candela as f32,
                    dir: [0.0, -1.0, 0.0],
                    area: (mount + BAND_MARGIN_M) as f32,
                    open: 0.0,
                    span: 24.0,
                    security: 1.0,
                    kind: ENTRY_KIND,
                });
            }
        }
    }
    if let Ok(mut b) = ENCLOSURE_BOXES.write() {
        *b = boxes;
    }
    out
}

/// (`--interior-light`) Every garage's covered decks as rooms: open on all sides, the floor the
/// deck and the ceiling the soffit over it, over the footprint's box along its longest edge.
pub fn rooms(kc: &eo_kit::city::KitCity, set: &crate::kit::KitSet) -> Vec<crate::interior_volumes::InteriorVolume> {
    let (Some(reg), Some(sw)) = (eo_kit::garages::registry(), set.streets.as_deref()) else { return vec![] };
    let mut out = vec![];
    for (b, rec) in kc.records.iter().enumerate() {
        if !reg.garages.contains_key(&rec.key) || kc.excluded.contains(&b) || rec.polygon.len() < 3 {
            continue;
        }
        let (floor, _, _) = crate::kit::kit_floor(kc, sw, b as u32);
        let Some(p) = crate::kit::plan_kit_building(kc, Some(sw), b as u32, floor.y) else { continue };
        if p.classified.archetype != eo_kit::classify::PARKING_STRUCTURE {
            continue;
        }
        let base = if p.plan.base_y.is_nan() { floor.y } else { p.plan.base_y };
        let ring: Vec<[f64; 2]> = rec.polygon.iter().map(|v| [v.x, v.z]).collect();
        let decks: Vec<[f64; 2]> = p.plan.storeys.iter().map(|s| [base + s.y0, base + s.y1 - eo_kit::archetypes::parking_structure::SLAB_M]).collect();
        out.extend(deck_rooms(&ring, &decks).iter().filter_map(|r| r.volume(None)));
    }
    out
}

/// One room a deck (`[floor, soffit]`, world y) over `ring`'s box along its longest edge.
fn deck_rooms(ring: &[[f64; 2]], decks: &[[f64; 2]]) -> Vec<crate::room_base::RoomSpec> {
    use crate::interior_volumes::{IV_PORTAL_BACK, IV_PORTAL_FRONT, IV_PORTAL_LEFT, IV_PORTAL_RIGHT};
    let edges = ring.iter().zip(ring.iter().cycle().skip(1));
    let Some((dir, len)) = edges.map(|(a, b)| ([b[0] - a[0], b[1] - a[1]], (b[0] - a[0]).hypot(b[1] - a[1]))).max_by(|a, b| a.1.total_cmp(&b.1)) else { return vec![] };
    let across = [dir[0] / len, dir[1] / len];
    let back = [-across[1], across[0]];
    let (mut lo, mut hi) = ([f64::MAX; 2], [f64::MIN; 2]);
    for v in ring {
        let p = [v[0] * across[0] + v[1] * across[1], v[0] * back[0] + v[1] * back[1]];
        lo = [lo[0].min(p[0]), lo[1].min(p[1])];
        hi = [hi[0].max(p[0]), hi[1].max(p[1])];
    }
    let origin = [0, 1].map(|i| across[i] * lo[0] + back[i] * lo[1]);
    let size = [hi[0] - lo[0], hi[1] - lo[1]];
    decks
        .iter()
        .filter(|d| d[1] - d[0] > 1.5)
        .map(|&[floor, top]| crate::room_base::RoomSpec {
            origin,
            across,
            back,
            size,
            floor: floor - 0.05,
            top,
            open: IV_PORTAL_FRONT | IV_PORTAL_BACK | IV_PORTAL_LEFT | IV_PORTAL_RIGHT,
            doorway: [0.0, size[0]],
            reach: top - floor,
            spans: [[0.0, size[0]], [0.0, size[0]], [0.0, size[1]], [0.0, size[1]]],
            heights: [floor, top],
            tubes: true,
            ..Default::default()
        })
        .collect()
}

/// (tests) The garages' pins and the deck fill's switch are process-wide: the tests that set
/// them, here and in look.rs, hold this.
#[cfg(test)]
pub(crate) static SWITCHES: std::sync::Mutex<()> = std::sync::Mutex::new(());

#[cfg(test)]
mod tests {
    use super::*;

    /// The city shader with the garages' lenses compiled in parses and validates (naga, on the
    /// CPU), carries the lens luminance the kit's photometry gives (I0 over the lens), and without
    /// the feature holds none of it.
    #[test]
    fn the_city_shader_takes_the_lenses_glow_only_with_the_feature() {
        let _switches = SWITCHES.lock().unwrap_or_else(|e| e.into_inner());
        use wgpu::naga;
        eo_kit::garages::pin(true);
        eo_kit::garages::pin_lights(true);
        let p = eo_kit::archetypes::parking_structure::luminaire_photometry().expect("photometry");
        let nit = p.candela / p.lens_area;
        eprintln!("luminaire: {:.0} cd over {:.3} m2 of lens, {nit:.0} cd/m2, {:.2} m over the deck, pitch {:.2} x {:.2} m, for {:.2} lux", p.candela, p.lens_area, p.mount, p.pitch[0], p.pitch[1], p.lux);
        assert!(nit > 1000.0 && nit < 20_000.0, "an LED garage lens: {nit:.0} cd/m2");
        let on = crate::look::with_shader_features(crate::look::ShaderFeatures { garage_lights: true, ..crate::look::ShaderFeatures::ALL }, crate::look::city_shader_source);
        assert!(on.contains("GL_LENS_NIT") && on.contains("fn gl_units"), "the lenses' code");
        assert!(on.contains(&format!("const GL_LENS_NIT: f32 = {nit:.1};")), "the kit's luminance");
        let module = naga::front::wgsl::parse_str(&on).unwrap_or_else(|e| panic!("city shader: {}", e.emit_to_string(&on)));
        naga::valid::Validator::new(naga::valid::ValidationFlags::all(), naga::valid::Capabilities::all())
            .validate(&module)
            .unwrap_or_else(|e| panic!("city shader: {}", e.emit_to_string(&on)));
        let off = crate::look::with_shader_features(crate::look::ShaderFeatures::ALL, crate::look::city_shader_source);
        // (the constants ride the shop lights' with every light shader; the code reading them goes)
        assert!(!off.contains("fn gl_units") && !off.contains("- GL_CODE)") && !off.contains("li.kind == GL_KIND"), "none of the code without the feature");
        eo_kit::garages::pin_lights(false);
        eo_kit::garages::pin(false);
    }

    /// Each deck of a garage turned on the street is a room that holds a car's height over its
    /// whole floor, and nothing over the roof or outside the walls.
    #[test]
    fn garage_decks_are_rooms() {
        let (c, s) = (0.8, 0.6);
        let ring: Vec<[f64; 2]> = [[0.0, 0.0], [60.0, 0.0], [60.0, 30.0], [0.0, 30.0]].iter().map(|&[x, z]| [100.0 + c * x - s * z, -50.0 + s * x + c * z]).collect();
        let rooms: Vec<_> = deck_rooms(&ring, &[[10.0, 12.8], [13.1, 15.9]]).iter().filter_map(|r| r.volume(None)).collect();
        assert_eq!(rooms.len(), 2);
        let at = |x: f64, y: f32, z: f64| [(100.0 + c * x - s * z) as f32, y, (-50.0 + s * x + c * z) as f32];
        for (x, z) in [(1.0, 1.0), (30.0, 15.0), (59.0, 29.0)] {
            assert!(rooms[0].contains(at(x, 11.6, z)) && rooms[1].contains(at(x, 14.7, z)), "{x} {z}");
            assert!(!rooms.iter().any(|v| v.contains(at(x, 17.0, z))), "over the roof");
        }
        assert!(!rooms.iter().any(|v| v.contains(at(-3.0, 11.6, 15.0)) || v.contains(at(30.0, 11.6, 34.0))), "outside");
    }

    /// A deck piece's entry, read as the shaders read it (sky_lights.wgsl `lt_deck`, then
    /// sky_light.wgsl `gl_deck_e`), holds the points eo-kit's piece holds, between its deck and
    /// its soffit: at 833 Mission St, every storey's pieces at a lattice of points.
    #[test]
    fn a_deck_entry_holds_what_its_piece_holds() {
        let _switches = SWITCHES.lock().unwrap_or_else(|e| e.into_inner());
        use eo_kit::archetypes::parking_structure::deck_fills;
        eo_kit::garages::pin(true);
        eo_kit::garages::pin_lights(true);
        let root = eo_kit::repo_root().expect("repo root");
        let (_, kc) = eo_kit::city::KitCity::load(&root).expect("city");
        let i = kc.records.iter().position(|r| r.key == "156123224").unwrap();
        let p = eo_kit::pipeline::plan_building(&kc.records[i], &kc.world, i as u32, 10.0).expect("plans");
        let fills = deck_fills(&p.plan);
        assert!(!fills.is_empty());
        let (mut inside, mut checked) = (0, 0);
        for f in &fills {
            let e = deck_entry(f);
            // lt_deck: the frame list's light
            let hy = 0.5 * (e.dir[1] - e.pos[1]);
            let (pos, dir, color, co, ci) = ([e.pos[0], e.pos[1] + hy, e.pos[2]], [e.dir[0], hy, e.dir[2]], e.colour, e.area, e.open);
            // gl_deck_e's test (with DECK_Y_MARGIN_M so exact floor and soffit faces never drop out)
            let holds = |x: f32, y: f32, z: f32| {
                let q = [x - pos[0], y - pos[1], z - pos[2]];
                let s = q[0] * dir[0] + q[2] * dir[2];
                let w = -q[0] * dir[2] + q[2] * dir[0];
                !(q[1].abs() > dir[1] + DECK_Y_MARGIN_M || w.abs() > color[2] || s < color[0] + co * w || s > color[1] + ci * w)
            };
            let cs = f.corners();
            let lo = cs.iter().fold([f64::MAX; 2], |a, c| [a[0].min(c[0]), a[1].min(c[1])]);
            let hi = cs.iter().fold([f64::MIN; 2], |a, c| [a[0].max(c[0]), a[1].max(c[1])]);
            let mid = (0.5 * (f.y[0] + f.y[1])) as f32;
            let mut x = lo[0] - 2.0;
            while x < hi[0] + 2.0 {
                let mut z = lo[1] - 2.0;
                while z < hi[1] + 2.0 {
                    let want = f.holds(x, z);
                    // (a point within a few cm of the piece's walls may fall either way in f32)
                    let walls = (0..4).map(|k| { let (a, b) = (cs[k], cs[(k + 1) % 4]); let (dx, dz) = (b[0] - a[0], b[1] - a[1]); let l2 = (dx * dx + dz * dz).max(1e-12); let t = (((x - a[0]) * dx + (z - a[1]) * dz) / l2).clamp(0.0, 1.0); (x - a[0] - dx * t).hypot(z - a[1] - dz * t) }).fold(f64::MAX, f64::min);
                    if walls > 0.02 {
                        assert_eq!(holds(x as f32, mid, z as f32), want, "storey {}: ({x:.2}, {z:.2})", f.storey);
                        assert_eq!(holds(x as f32, f.y[0] as f32, z as f32), want, "exact floor storey {}: ({x:.2}, {z:.2})", f.storey);
                        assert_eq!(holds(x as f32, f.y[0] as f32 - 0.01, z as f32), want, "floor eps storey {}: ({x:.2}, {z:.2})", f.storey);
                        assert_eq!(holds(x as f32, f.y[1] as f32, z as f32), want, "exact soffit storey {}: ({x:.2}, {z:.2})", f.storey);
                        assert!(!holds(x as f32, f.y[1] as f32 + 0.5, z as f32) && !holds(x as f32, f.y[0] as f32 - 0.5, z as f32), "above its soffit or under its deck");
                        inside += want as usize;
                        checked += 1;
                    }
                    z += 0.73;
                }
                x += 0.73;
            }
        }
        eprintln!("{} pieces: {inside} of {checked} points held", fills.len());
        assert!(inside > 1000 && inside < checked);
        // Verify CPU eye_indoor_share matches 833 Mission St covered deck interior and respects switches.
        let gb = build_enclosure_box(fills.clone()).expect("box");
        let f2 = fills.iter().find(|f| f.storey == 2).expect("storey 2");
        let inside_eye = [f2.centre[0] as f32, (0.5 * (f2.y[0] + f2.y[1])) as f32, f2.centre[1] as f32];
        let above_roof = [f2.centre[0] as f32, gb.max[1] + 5.0, f2.centre[1] as f32];
        let street_eye = [gb.min[0] - 20.0, inside_eye[1], gb.min[2] - 20.0];
        assert!(eye_indoor_share_in(&[gb], inside_eye) > 0.9, "center of deck 2 is indoors");
        let gb2 = build_enclosure_box(fills.clone()).expect("box");
        assert_eq!(eye_indoor_share_in(&[gb2], above_roof), 0.0, "above roof is outdoors");
        let gb3 = build_enclosure_box(fills).expect("box");
        assert_eq!(eye_indoor_share_in(&[gb3], street_eye), 0.0, "street outside is outdoors");
        {
            let mut lock = ENCLOSURE_BOXES.write().unwrap();
            *lock = build_enclosure_box(eo_kit::archetypes::parking_structure::deck_fills(&p.plan)).into_iter().collect();
        }
        assert!(eye_indoor_share(inside_eye) > 0.9, "enclosure on");
        set_enclosure(false);
        assert_eq!(eye_indoor_share(inside_eye), 0.0, "enclosure off returns 0");
        set_enclosure(true);
        set_deck_fill(false);
        assert_eq!(eye_indoor_share(inside_eye), 0.0, "deck fill off returns 0");
        set_deck_fill(true);
        ENCLOSURE_BOXES.write().unwrap().clear();
        eo_kit::garages::pin_lights(false);
        eo_kit::garages::pin(false);
    }

    /// The light passes with the luminaires compiled in parse and validate: the gather and the
    /// clusters (sky_lights.wgsl, `lt_garage`, its storey's test and the first phase), the lamp shadows' ranking
    /// (light_shadow.wgsl), and the city shader's lights (sky_light.wgsl, kind `GL_KIND`).
    #[test]
    fn garage_neon_source_kinds_match_across_light_passes() {
        use crate::look::{ShaderFeatures, with_shader_features};

        fn tag(src: &str, name: &str) -> u32 {
            let prefix = format!("const {name}: u32 = ");
            let mut tags = src.lines().filter_map(|line| line.trim().strip_prefix(&prefix));
            let word = tags.next().unwrap_or_else(|| panic!("missing {name}"));
            assert!(tags.next().is_none(), "ambiguous {name}");
            word.split_once("u;").unwrap().0.parse().unwrap()
        }

        let _switches = SWITCHES.lock().unwrap_or_else(|e| e.into_inner());
        for garage_lights in [false, true] {
            for source_lighting in [false, true] {
                let features = ShaderFeatures { garage_lights, source_lighting, ..ShaderFeatures::ALL };
                with_shader_features(features, || {
                    let gather = crate::shop_lights::wgsl() + &crate::look::sf_select(crate::wgsl!("sky_lights.wgsl"));
                    let shadow = crate::light_shadow::compute_source();
                    let city = crate::look::city_shader_source();
                    let props = crate::look::props_city_base_source();
                    let kind = tag(&gather, "GL_KIND");
                    let neon = crate::shop_lights::NEON_LIGHT_KIND;
                    for src in [&gather, &shadow, &city, &props] {
                        assert_eq!(tag(src, "GL_KIND"), kind);
                        assert_eq!(tag(src, "GL_DECK_KIND"), DECK_KIND);
                        assert_eq!(tag(src, "GL_ENTRY"), 0x8100);
                        assert_eq!(tag(src, "GL_DECK_ENTRY"), 0x8101);
                    }
                    assert_eq!(tag(&gather, "NEON_KIND"), neon);
                    assert_eq!(tag(&shadow, "NEON_KIND"), neon);
                    assert_eq!(tag(&city, "SKY_NEON_KIND"), neon);
                    assert_eq!(tag(&props, "SKY_NEON_KIND"), neon);
                    assert_eq!(gather.contains("l.kind = GL_KIND;"), garage_lights);
                    assert_eq!(gather.contains("l.kind != GL_KIND || lt_garage_meets("), garage_lights);
                    assert_eq!(city.contains("li.kind == GL_KIND"), garage_lights);
                    assert!(gather.contains("l.kind = NEON_KIND;"));
                    if source_lighting && garage_lights {
                        // An actual neon record must bypass the garage storey test.
                        assert_ne!(kind, neon);
                        assert!(kind > crate::interior_volumes::INTERIOR_SHADOW_LIGHT_KIND);
                        assert!(kind < crate::sky_reflect::LAMP_KIND);
                    } else {
                        assert_eq!(kind, 9, "retain the previous frame tag");
                    }
                });
            }
        }
    }

    #[test]
    fn the_light_passes_take_the_luminaires() {
        let _switches = SWITCHES.lock().unwrap_or_else(|e| e.into_inner());
        use wgpu::naga;
        let validate = |label: &str, src: &str| {
            let m = naga::front::wgsl::parse_str(src).unwrap_or_else(|e| panic!("{label}: {}", e.emit_to_string(src)));
            naga::valid::Validator::new(naga::valid::ValidationFlags::all(), naga::valid::Capabilities::all())
                .validate(&m)
                .unwrap_or_else(|e| panic!("{label}: {}", e.emit_to_string(src)));
        };
        let f = crate::look::ShaderFeatures { garage_lights: true, ..crate::look::ShaderFeatures::ALL };
        let gather = crate::look::with_shader_features(f, || {
            format!("{}\n{}\nconst LT_TILE_M: f32 = 1.0;\n{}{}", crate::wgsl!("sky_common.wgsl"), crate::sky::sea_wgsl(), crate::shop_lights::wgsl() + &crate::sky::cine_lamps_wgsl(true) + &crate::sky::night_photometry_wgsl() + &crate::sky::lamp_bounce_wgsl() + &crate::sky::lamp_units_wgsl(), crate::look::sf_select(crate::wgsl!("sky_lights.wgsl")))
        });
        assert!(gather.contains("fn lt_garage") && gather.contains("lt_garage_meets(l, lo, hi)"), "the gather's code and the clusters' storey test");
        assert!(!gather.contains("l.kind == GL_KIND || l.kind == GL_DECK_KIND"), "the garages' entries in the first phase, not the shops' late one");
        assert!(gather.contains("fn lt_deck(") && gather.contains("lt_deck_meets(l, lo, hi)"), "the deck fill's gather and clusters");
        validate("the gather", &gather);
        validate("the lamp shadows", &crate::light_shadow::compute_source());
        let city = crate::look::with_shader_features(f, crate::look::city_shader_source);
        assert!(city.contains("li.kind == GL_KIND"), "the lights' shape");
        assert!(city.contains("fn gl_deck_e") && city.contains("gl_deck = max(gl_deck, gl_deck_e(li, world, n))"), "the deck fill's light");
        validate("the city shader", &city);
        // the fill off: the same code, its constant false (the near luminaires as before it)
        set_deck_fill(false);
        let off_fill = crate::look::with_shader_features(f, crate::look::city_shader_source);
        set_deck_fill(true);
        assert!(off_fill.contains("const GL_DECK_ON: bool = false;"), "the fill's switch");
        validate("the city shader without the fill", &off_fill);
        // the enclosure off: gl_enclosure returns 1.0 (unattenuated outdoor ambient as before)
        set_enclosure(false);
        let off_enc = crate::look::with_shader_features(f, crate::look::city_shader_source);
        set_enclosure(true);
        assert!(off_enc.contains("const GL_ENCLOSURE: bool = false;"), "the enclosure's switch");
        validate("the city shader without the enclosure", &off_enc);
        // the cinematic lookdev switch off: restores prior constants cleanly and validates across passes
        set_cinematic(false);
        eo_kit::garages::pin_grime(false);
        let off_cine = crate::look::with_shader_features(f, crate::look::city_shader_source);
        let off_ao = crate::look::with_shader_features(f, crate::look::ao_shader_source);
        let off_rs = crate::look::with_shader_features(f, || format!("{}\n{}", crate::look::look_common_source(), crate::look::sf_select(crate::wgsl!("sky_resolve.wgsl"))));
        set_cinematic(true);
        eo_kit::garages::pin_grime(true);
        assert!(off_cine.contains("const GL_CINEMATIC: bool = false;") && off_cine.contains("const SF_GARAGE_CINEMATIC: bool = false;") && off_cine.contains("const SF_GARAGE_GRIME: bool = false;"), "the cinematic and grime switches");
        validate("the city shader without garage-cinematic/grime", &off_cine);
        validate("surfaces_ao without garage-cinematic", &off_ao);
        validate("sky_resolve without garage-cinematic", &off_rs);
        // --ref-lookdev opt-in switch: default false, ON validates city + ao cleanly and strips REF_LOOKDEV_CITY from lean passes
        assert!(!ref_lookdev(), "--ref-lookdev must default to false");
        assert!(city.contains("const SF_REF_LOOKDEV: bool = false;"), "SF_REF_LOOKDEV false by default");
        set_ref_lookdev(true);
        let on_pr_city = crate::look::with_shader_features(f, crate::look::city_shader_source);
        let on_pr_ao = crate::look::with_shader_features(f, crate::look::ao_shader_source);
        set_ref_lookdev(false);
        assert!(on_pr_city.contains("const SF_REF_LOOKDEV: bool = true;"), "SF_REF_LOOKDEV true when enabled");
        validate("the city shader with --ref-lookdev", &on_pr_city);
        validate("surfaces_ao with --ref-lookdev", &on_pr_ao);
        // garage-lights ON without interior-pbr ON: surfaces_ao must still validate (play-look case)
        let f_no_ipbr = crate::look::ShaderFeatures { interior_pbr: false, garage_lights: true, ..crate::look::ShaderFeatures::ALL };
        let play_ao = crate::look::with_shader_features(f_no_ipbr, crate::look::ao_shader_source);
        validate("surfaces_ao with garage-lights and no interior-pbr", &play_ao);
        let off = crate::look::with_shader_features(crate::look::ShaderFeatures::ALL, || crate::look::sf_select(crate::wgsl!("sky_lights.wgsl")));
        assert!(!off.contains("lt_garage"), "no gather without the feature");
    }
}
