//! Parameter instances for the shared vehicle shader. Colors are sRGB.
//! A material slot is assigned at cook time. Player paint travels in the
//! existing per-car color and clip words and never enters the mesh cache.
use crate::{AgentMaterial, GpuAgent, hex_linear, hex_packed};
use Master::*;
use anyhow::{Result, anyhow, ensure};

/// Stable IDs shared with the vehicle branch of agents_draw.wgsl.
/// Only tagged vehicles use negative params.w values.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum Master {
    Paint = 1,
    Glass,
    Tint,
    Rotor,
    Opaque,
    Textile,
    Emissive,
    Decal,
    Masked,
    Additive,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Instance {
    pub master: Master,
    pub name: &'static str,
    pub color: &'static str,
    pub roughness: u8,
    pub metalness: u8,
    /// Paint finish ID, glass absorption, rotor ring strength, surface grain,
    /// weave contrast, light gain, decal coverage or open area in percent.
    pub detail: u8,
    /// The surface library's picture this finish is grained with ([`surfaces::NAMES`]), "" for none.
    pub surface: &'static str,
}
/// A working vehicle's paint, and one in the colour its own file gives (agents_draw.wgsl).
pub const M_COMMERCIAL: u32 = 1 << 18;
pub const M_OWN_PAINT: u32 = 1 << 19;

/// (car-paint.json `car/paint/commercial`) Body `id`'s levels with its paint and livery
/// marked as a working vehicle's; at 2 its `VehiclePaint` takes its cargo box's white.
/// The second result maps new cabin seam vertices back to their sources at each level.
pub(crate) fn commercial_paint<'a>(
    id: &str,
    lods: &'a [Option<crate::vehicles::CookedBody>; 3],
) -> (std::borrow::Cow<'a, [Option<crate::vehicles::CookedBody>; 3]>, [Vec<u32>; 3]) {
    let kind = crate::car_paint::records().get("car/paint/commercial").and_then(|r| r.param(id).ok()?.value.components().ok()?.first().copied()).unwrap_or(0.0);
    let mut lods = std::borrow::Cow::Borrowed(lods);
    let mut seams: [Vec<u32>; 3] = Default::default();
    if lods.iter().flatten().any(cabin_parts::one_material) {
        for (body, sources) in lods.to_mut().iter_mut().zip(&mut seams) {
            if let Some(body) = body {
                *sources = cabin_parts::split(id, body);
            }
        }
    }
    let own = lods[0].as_ref().map(cabin_parts::own_colours).unwrap_or_default();
    if !own.is_empty() {
        for (level, body) in lods.to_mut().iter_mut().enumerate() {
            body.iter_mut().for_each(|b| cabin_parts::keep_colours(&own, level > 0, b));
        }
    }
    // the finishes a body's class sells, where its file cannot say them (car-trim.json)
    if cabin_parts::swaps_trim(id) {
        lods.to_mut().iter_mut().flatten().for_each(|b| cabin_parts::swap_trim(id, b));
    }
    if kind < 1.0 {
        return (lods, seams);
    }
    for body in lods.to_mut().iter_mut().flatten() {
        let white = body.material_names.iter().position(|n| n.starts_with("VehicleLiveryBodyWhite")).map(|i| body.materials[i].base);
        for (m, name) in body.materials.iter_mut().zip(&body.material_names) {
            if name.starts_with("VehiclePaint") || name.starts_with("VehicleLivery") {
                m.flags |= M_COMMERCIAL;
            }
            if let Some(white) = white
                && kind >= 2.0
                && name.starts_with("VehiclePaint")
            {
                m.base = white;
                m.flags |= M_OWN_PAINT;
            }
        }
    }
    (lods, seams)
}

/// The paints come first in the records (`car/finish/`), then the other finishes.
pub const PAINT_COUNT: usize = 48;

pub(crate) mod cabin_parts; // one-material cabins split into seats, carpet, headliner
pub mod cages;
pub mod choose; // a part's finish chosen by hand (live editor, side panel)
pub mod decals;
pub mod detect; // roles and finishes for a car file that is not named our way
pub mod glass; // (CM5, `--car-glass-master`) the windows: light-through by position and body type
pub mod dent_stream;
pub mod high_stop; // (`--car-lamp-master`) the high-mounted stop lamp: a body's own, or one added
pub mod masks;
pub mod panel_quality; // ripple and wandering lines on outer panels, for the vehicle checker
pub mod records;
pub mod surfaces; // (`--car-surfaces`) the surface library's names and index
pub mod rebind; // a finish edited while the game runs, on the rows a cooked library bound
pub(crate) mod registration;
mod surface;
pub mod wear; // (CM3, `--car-wear`) each car's age and dirt, from its id
pub mod treads;
pub use surface::*;

/// The reference library's 164 instances, from the car records (CM2).
pub fn instances() -> &'static [Instance] {
    let l = records::current();
    &l.catalog[..l.library]
}

/// Whether a material's name is a role of ours as written (else the cook guesses it).
pub fn known_material(name: &str) -> bool {
    registration::Source::Fleet.resolve(name).is_ok()
}

pub fn find(name: &str) -> Option<&'static Instance> {
    catalog().find(|p| p.name == name)
}
pub const FINISHES: [&str; 4] = ["Metallic", "Gloss", "Pearl", "Satin"];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PaintChoice {
    pub rgb: u32,
    pub finish: u8,
}
impl PaintChoice {
    pub fn preset(i: usize) -> Self {
        let p = &instances()[i % PAINT_COUNT];
        Self {
            rgb: hex_packed(p.color),
            finish: p.detail,
        }
    }
    pub fn parse(s: &str) -> Result<Self> {
        if let Some(i) = instances()[..PAINT_COUNT].iter().position(|p| p.name == s) {
            return Ok(Self::preset(i));
        }
        let hex = s.strip_prefix('#').unwrap_or(s);
        ensure!(
            hex.len() == 6 && hex.bytes().all(|b| b.is_ascii_hexdigit()),
            "expected RRGGBB or a paint preset"
        );
        Ok(Self {
            rgb: hex_packed(hex),
            finish: 1,
        })
    }
    pub fn apply(self, a: &mut GpuAgent) {
        a.color = (a.color & 0xff00_0000) | (self.rgb & 0x00ff_ffff);
        // The three panel animations occupy bits 0..24. The driver's
        // door is a separate float. This is never called on rail or people.
        a.clip = (a.clip & 0x00ff_ffff) | (u32::from(self.finish) << 24);
    }
    pub fn hex(self) -> String {
        format!(
            "{:02X}{:02X}{:02X}",
            self.rgb as u8,
            (self.rgb >> 8) as u8,
            (self.rgb >> 16) as u8
        )
    }
}

// The slot order has no meaning outside this table and its cook cache key.
#[rustfmt::skip]
pub const SLOTS:[(&str,&str);63]=[
    ("VehiclePaint", "metallic-ruby"),
    ("VehicleGlass", "windscreen"),
    ("VehicleGlassTint", "privacy"),
    ("VehicleHeadlampLens", "head-lens"),
    ("VehicleTaillampLens", "rear-lens"),
    ("VehicleIndicatorLens", "amber-lens"),
    ("VehicleLampLensFrost", "frosted-lens"),
    ("VehicleBrakeDisc", "iron-disc"),
    ("VehicleCaliper", "caliper"),
    ("VehicleTyre", "tire"),
    ("VehicleTrimBlack", "abs-black"),
    ("VehicleTrimGloss", "piano-black"),
    ("VehicleTrimSatin", "satin-trim"),
    ("VehicleInterior", "dash"),
    ("VehicleLeather", "leather"),
    ("VehicleRubberSeal", "rubber-seal"),
    ("VehicleRimLip", "silver-trim"),
    ("VehicleInteriorTrim", "console"),
    ("VehicleChrome", "chrome"),
    ("VehicleMirror", "mirror"),
    ("VehicleLampReflector", "reflector"),
    ("VehicleAlloy", "bright-alloy"),
    ("VehicleAlloyDark", "gunmetal"),
    ("VehicleWheelSteel", "wheel-steel"),
    ("VehicleMetalCast", "cast-metal"),
    ("VehicleMetalDark", "dark-metal"),
    ("VehicleSteel", "steel"),
    ("VehicleUnderbody", "underbody"),
    ("VehicleSeatFabric", "seat-charcoal"),
    ("VehicleSeatInsert", "seat-grey"),
    ("VehicleFloor", "carpet"),
    ("VehicleHeadlamp", "led-white"),
    ("VehicleTaillamp", "tail-red"),
    ("VehicleBrakeLamp", "brake-red"),
    ("VehicleIndicator", "turn-amber"),
    ("VehicleReverse", "reverse-white"),
    ("VehicleSignLED", "sign-amber"),
    ("VehicleScreen", "screen-cyan"),
    ("VehicleLiveryBodyWhite", "vinyl-white"),
    ("VehicleLiveryBodyBlack", "vinyl-black"),
    ("VehicleLiveryYellow", "vinyl-yellow"),
    ("VehicleLiveryBodyYellow", "vinyl-yellow"),
    ("VehicleLiveryWhite", "vinyl-white"),
    ("VehicleLiveryDark", "vinyl-charcoal"),
    ("VehicleReverseLens", "head-lens"),
    ("VehicleGrille", "grille"),
    ("VehicleMesh", "mesh-fine"),
    ("VehicleSpeaker", "speaker"),
    ("VehicleVent", "vent"),
    ("VehicleDRL", "daylight"),
    ("VehicleEmergencyBlue", "beacon-blue"),
    ("VehicleEmergencyRed", "beacon-red"),
    ("VehicleWindshield", "laminated"),
    ("VehicleWindshieldInner", "clear-glass"),
    ("VehicleCarbon", "carbon-twill"),
    ("VehicleBrushed", "brushed-aluminium"),
    ("VehicleSeatPerforated", "perforated-hide"),
    ("VehicleBelt", "belt"),
    ("VehicleHeadliner", "headliner"),
    ("VehicleSuede", "suede"),
    ("VehicleWood", "walnut"),
    ("VehicleBrass", "brass"),
    ("VehicleInstrumentGlass", "low-iron"),
];

// Keep optical part names intact until the private lamp meshes have been extracted.
fn coupe_role(semantic: &str) -> &str {
    match semantic {
        "box-paint" => "VehiclePaint",
        "box-tyre" => "VehicleTyre",
        "Crimson enamel" => "VehiclePaint",
        "Graphite" => "VehicleTrimSatin",
        "Weather seals" | "EPDM | Window channel" => "VehicleRubberSeal",
        "Dark steel" => "VehicleMetalDark",
        "Satin trim" => "VehicleInteriorTrim",
        "Black chrome" => "VehicleAlloyDark",
        "Window finisher" => "VehicleChrome",
        "Lamp | Clear polycarbonate" => "VehicleHeadlampLens",
        "Lamp | Ruby polycarbonate" => "VehicleTaillampLens",
        "Headlamp | Satin bezel" => "VehicleBrushed",
        "Projector | Optical blue" => "VehicleLampLensFrost",
        "Lamp | Graphite reflector" => "VehicleMetalDark",
        "Instrument glass" => "VehicleInstrumentGlass",
        "Amber cap" => "VehicleIndicatorLens",
        "Lamp | Garnet reflector" => "VehicleLampReflector",
        other => other,
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Bindings(pub(crate) [u8; SLOTS.len()]);
impl Default for Bindings {
    fn default() -> Self {
        Self(SLOTS.map(|(_, name)| {
            catalog()
                .position(|x| x.name == name)
                .expect("known vehicle preset") as u8
        }))
    }
}
impl Bindings {
    /// Only assign a compatible family. A masked grille can also be
    /// mounted on an existing opaque trim slot without changing its draw pass.
    pub fn assign(&mut self, assignment: &str) -> Result<()> {
        let (slot, name) = assignment
            .split_once('=')
            .ok_or_else(|| anyhow!("expected VehiclePart=preset"))?;
        let i = SLOTS
            .iter()
            .position(|s| s.0 == slot)
            .ok_or_else(|| anyhow!("unknown vehicle slot {slot}"))?;
        let j = catalog()
            .position(|p| p.name == name)
            .ok_or_else(|| anyhow!("unknown vehicle instance {name}"))?;
        let family = find(SLOTS[i].1).unwrap().master;
        ensure!(
            family != Paint,
            "use --vehicle-paint for the player's paint"
        );
        ensure!(
            choose::same_pass(family, catalog().nth(j).unwrap().master)
                || (matches!(slot, "VehicleSeatInsert" | "VehicleSeatFabric")
                    && matches!(
                        name,
                        "leather"
                            | "tan-leather"
                            | "ivory-leather"
                            | "perforated-hide"
                            | "stitched-hide"
                    ))
                || (family == Opaque
                    && catalog().nth(j).unwrap().master == Masked
                    && slot.starts_with("VehicleTrim")),
            "incompatible {assignment}"
        );
        self.0[i] = j as u8;
        Ok(())
    }
    /// Where a material's name binds: its slot, and the finish the slot or the name asks for.
    /// `workshop`: a workshop car's material, and whether it has a metallic-roughness map.
    fn binding(&self, name: &str, workshop: Option<bool>) -> Option<Binding> {
        let (semantic, requested) = blender_slot(name);
        let role = coupe_role(semantic);
        let slot = SLOTS.iter().position(|s| s.0 == role)?;
        let mut set = *self;
        let factory = self.0[slot] == Self::default().0[slot];
        let own = requested == Some(OWN_COLOUR);
        if let Some(preset) = requested
            && factory
            && !own
        {
            if let Err(error) = set.assign(&format!("{role}={preset}")) {
                eprintln!("Ignoring vehicle finish: {error}");
            }
        }
        let mut how = if own && factory { Binding::OWN } else { 0 };
        if let Some(has_rm) = workshop {
            how |= Binding::WORKSHOP;
            how |= if has_rm { Binding::MAPPED } else { 0 };
            how |= if factory && (own || !name.contains('@')) { Binding::FACTORY } else { 0 };
        }
        Some(Binding { slot: slot as u8, finish: set.0[slot], how, pad: 0 })
    }

    /// Bind `m` by its name (`workshop` as in `binding`), and return what it was bound to.
    pub(crate) fn bind_named(&self, name: &str, m: &mut AgentMaterial, workshop: Option<bool>) -> Option<Binding> {
        let binding = self.binding(name, workshop);
        match binding {
            Some(b) => b.bind(&records::current().catalog, m),
            None => workshop_paint(m, [m.params[0], m.params[1]], workshop == Some(true)),
        }
        binding
    }

    pub(crate) fn bind_workshop(&self, name: &str, m: &mut AgentMaterial, has_rm: bool) {
        self.bind_named(name, m, Some(has_rm));
    }

    pub(crate) fn bind(&self, name: &str, m: &mut AgentMaterial) {
        self.bind_named(name, m, None);
    }
}

/// A workshop car's mapped paint keeps the factors its maps were made for.
fn workshop_paint(m: &mut AgentMaterial, factors: [f32; 2], has_rm: bool) {
    if has_rm && m.flags & crate::M_PAINT != 0 {
        m.layer = crate::vehicles::WORKSHOP_PAINT;
        m.params[..2].copy_from_slice(&factors);
    }
}

/// `Slot@own` in a material's name: the slot's standard finish in the file's own colour, for the parts
/// of one slot that differ by colour alone (a dial's face, its marks and its needle).
pub const OWN_COLOUR: &str = "own";

/// The finish name that makes a `VehicleTaillamp` part a steady amber marker ([`M_MARKER`]).
pub const MARKER_FINISH: &str = "marker-orange";
pub use crate::vehicles::M_MARKER;

/// Finishes whose colour is the part's own pigment (not lacquer, glass, light or a mark on the paint).
fn has_pigment(master: Master) -> bool {
    matches!(master, Opaque | Masked | Textile | Rotor)
}

/// A material's slot and finish, by index: what is left to know once its name is read.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, bytemuck::Pod, bytemuck::Zeroable)]
pub struct Binding {
    /// Index in `SLOTS`.
    pub slot: u8,
    /// Index in the records' catalog.
    pub finish: u8,
    /// `WORKSHOP`, `MAPPED`, `FACTORY`, `OWN`.
    how: u8,
    pad: u8,
}

impl Binding {
    const WORKSHOP: u8 = 1;
    /// (workshop) It has a metallic-roughness map.
    const MAPPED: u8 = 2;
    /// (workshop) Neither the launch nor the name asks for another finish than the slot's.
    const FACTORY: u8 = 4;
    /// The name asks for the file's own colour ([`OWN_COLOUR`]) and the launch for no other finish.
    const OWN: u8 = 8;

    /// The finish of `catalog` this binding names, put on `m` as the car file has it.
    pub(crate) fn bind(self, catalog: &[Instance], m: &mut AgentMaterial) {
        let base = m.base;
        let factors = [m.params[0], m.params[1]];
        self.bind_finish(catalog, m);
        if self.how & Self::OWN != 0 && has_pigment(catalog[self.finish as usize].master) {
            m.base = base;
        }
        if self.how & Self::WORKSHOP == 0 {
            return;
        }
        let mapped = self.how & Self::MAPPED != 0;
        // Workshop textures already contain the factory pigment. Preserve the
        // authored base factor unless an explicit preset replaces that finish.
        let default = catalog.iter().find(|p| p.name == SLOTS[self.slot as usize].1).unwrap();
        if self.how & Self::FACTORY != 0 && has_pigment(default.master) {
            m.base = base;
            // glTF stores absolute roughness and metalness in the green and
            // blue channels. A factory preset must not scale them a second time.
            if mapped {
                m.params[..2].copy_from_slice(&factors);
            }
        }
        workshop_paint(m, factors, mapped);
    }

    fn bind_finish(self, catalog: &[Instance], m: &mut AgentMaterial) {
        let slot = self.slot as usize;
        let name = SLOTS[slot].0;
        let p = &catalog[self.finish as usize];
        let color = hex_linear(p.color);
        let amount = p.detail as f32 / 100.;
        m.params[0] = p.roughness as f32 / 100.;
        m.params[1] = p.metalness as f32 / 100.;
        m.params[3] = -(p.master as u8 as f32);
        m.rough_flatten = surface_code(slot, p);
        if matches!(
            name,
            "VehicleLeather"
                | "VehicleSeatPerforated"
                | "VehicleBelt"
                | "VehicleHeadliner"
                | "VehicleSuede"
        ) {
            m.flags |= crate::vehicles::ROLE_INTERIOR << crate::vehicles::M_ROLE_SHIFT;
        } else if name == "VehicleRimLip" {
            m.flags |= crate::vehicles::ROLE_WHEEL << crate::vehicles::M_ROLE_SHIFT;
        }
        match p.master {
            Paint => {
                m.flags |= crate::M_PAINT;
            }
            Glass | Tint => {
                m.base[..3].copy_from_slice(&color);
                m.base[3] = amount;
                m.thin_absorption = amount;
            }
            Emissive | Additive => {
                // Retain the installed luminous scale and the lamp flags
                // that drive brake, reverse, indicator and daytime states.
                let peak = m.emissive[..3].iter().copied().fold(0f32, f32::max);
                let intensity = if peak > 0. { peak } else { 1. };
                m.emissive[..3].copy_from_slice(&color.map(|c| c * amount * intensity));
                // A tail lamp part asking for the marker's finish is a front marker: amber (the
                // side marker record, J578), at its table's candela against the tail lamp's over
                // each one's lit lens, and no longer a tail or stop lamp.
                if name == "VehicleTaillamp" && p.name == MARKER_FINISH {
                    use crate::car_lamps::{Kind, current};
                    let l = current();
                    let marker = l.get(Kind::SideMarkerFront);
                    let ratio = (marker.design_cd.unwrap_or(0.0) / l.number(Kind::SideMarkerFront, "lens_area_m2"))
                        / (l.get(Kind::Tail).design_cd.unwrap_or(1.0) / l.number(Kind::Tail, "lens_area_m2"));
                    let luma = |c: [f32; 3]| 0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2];
                    let tail = catalog.iter().find(|x| x.name == SLOTS[slot].1).map_or(color, |x| hex_linear(x.color));
                    let amber = marker.rec709_drawn().map(|c| c as f32);
                    let k = luma(tail) / luma(amber) * ratio as f32 * amount * intensity;
                    m.emissive[..3].copy_from_slice(&amber.map(|c| c * k));
                    m.flags = (m.flags & !crate::M_TAIL) | M_MARKER;
                }
                // A light bar's module is dark until its warning flashes (agents_draw.wgsl
                // `ag_warn_emit`): no standing light, and unlit its colour through a dark tint
                // and back (car/finish/privacy's loss, twice).
                if name.starts_with("VehicleEmergency") {
                    let through = 1. - catalog.iter().find(|x| x.name == "privacy").map_or(0, |x| x.detail) as f32 / 100.;
                    m.emissive[..3].fill(0.);
                    m.base[..3].copy_from_slice(&color.map(|c| c * through * through));
                }
            }
            Decal => {
                // The sign distinguishes body vinyl from fixed artwork. Preserve
                // the authored scheme until the user requests another instance.
                if name.starts_with("VehicleLiveryBody") {
                    m.rough_flatten = -m.rough_flatten;
                }
                if p.name == SLOTS[slot].1 {
                    return;
                }
                for (base, c) in m.base.iter_mut().zip(color) {
                    *base += amount * (c - *base);
                }
            }
            Rotor | Opaque | Masked if m.layer == crate::library::local_coupe::COUPE_ATLAS => {
                // The atlas already carries the factory color and perforations.
                // Only modulate the sample when a different finish is requested.
                let factory = hex_linear(catalog.iter().find(|p| p.name == SLOTS[slot].1).unwrap().color);
                for i in 0..3 {
                    m.base[i] = color[i] / factory[i].max(0.001);
                }
            }
            _ => m.base[..3].copy_from_slice(&color),
        }
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn automotive_fleet_has_a_repaintable_body_at_every_detail_level() {
        use crate::library::{CookOptions, Library, PeopleSource};
        let root = eo_data::DataPaths::discover().unwrap().repo_root;
        let opts = CookOptions {
            fleet_v4: true,
            studio_cars: true,
            car_materials: true,
            far_body: true,
            vehicle_materials: Some(Bindings::default()),
            ..Default::default()
        };
        let lib = Library::load_opts(&root, None, &PeopleSource::Off, opts).unwrap();
        assert!(!lib.meta.vehicle_models.is_empty());
        for (id, &model) in &lib.meta.vehicle_models {
            for (lod, &mesh) in lib.models[model as usize].meshes.iter().enumerate() {
                let mesh = &lib.meshes[mesh as usize];
                let range = mesh.first_index..mesh.first_index + mesh.index_count;
                let repaintable = range.into_iter().any(|i| {
                    let v =
                        &lib.vertices[mesh.base_vertex as usize + lib.indices[i as usize] as usize];
                    let m = &lib.materials[(v.tag & 0xffff) as usize];
                    (m.flags & crate::M_PAINT != 0 && m.params[3] == -1.)
                        || (m.params[3] == -8. && m.rough_flatten < 0.)
                });
                assert!(repaintable, "{id} LOD {lod} has no paintable body");
            }
        }
    }

    /// The box truck's cab is marked and takes its cargo box's white; a sedan is left alone.
    #[test]
    fn automotive_commercial_paint_by_body() {
        let glb = std::fs::read(concat!(env!("CARGO_MANIFEST_DIR"), "/../../public/assets/vehicles/studio-cars/boxTruck-lod0.glb")).unwrap();
        let cooked = crate::vehicles::cook_body_with(&glb, &crate::vehicles::LampColours::from_js(&crate::catalog::AgentsJs::load().unwrap()), false).unwrap();
        let lods = [Some(cooked), None, None];
        assert!(matches!(commercial_paint("sedan", &lods).0, std::borrow::Cow::Borrowed(_)));
        let (out, _) = commercial_paint("boxTruck", &lods);
        let body = out[0].as_ref().unwrap();
        let of = |start: &str| body.materials[body.material_names.iter().position(|n| n.starts_with(start)).unwrap()];
        let (cab, cargo) = (of("VehiclePaint"), of("VehicleLiveryBodyWhite"));
        assert_eq!(cab.base, cargo.base);
        assert_eq!(cab.flags & (M_COMMERCIAL | M_OWN_PAINT), M_COMMERCIAL | M_OWN_PAINT);
        assert_eq!(cargo.flags & (M_COMMERCIAL | M_OWN_PAINT), M_COMMERCIAL);
        eprintln!("cargo box white {:?}", cargo.base);
    }

    #[test]
    fn automotive_marker_finish_makes_a_steady_amber_marker_not_a_tail_lamp() {
        use crate::M_TAIL;
        let set = Bindings::default();
        let part = AgentMaterial { flags: M_TAIL, emissive: [1., 0.02, 0.01, 0.], ..Default::default() };
        let (mut marker, mut tail) = (part, part);
        set.bind("VehicleTaillamp@marker-orange", &mut marker);
        set.bind("VehicleTaillamp", &mut tail);
        assert_eq!(marker.flags & (M_TAIL | M_MARKER), M_MARKER);
        assert_eq!(marker.flags & M_COMMERCIAL, 0);
        assert_eq!(tail.flags & (M_TAIL | M_MARKER), M_TAIL);
        // J578 amber: green well over blue and a fair share of red, where the tail's red has next to none
        let [r, g, b, _] = marker.emissive;
        assert!(r > 0.0 && g > 0.2 * r && g < 0.6 * r && b < 0.1 * r, "amber {r} {g} {b}");
        assert!(marker.emissive[0] < tail.emissive[0]);
    }

    #[test]
    fn automotive_marker_finish_light_bar_modules_are_dark_unlit() {
        let set = Bindings::default();
        for (role, top) in [("VehicleEmergencyRed", 0), ("VehicleEmergencyBlue", 2)] {
            let mut m = AgentMaterial { base: [0.8, 0.8, 0.8, 1.], emissive: [0.4, 0.4, 0.4, 0.], ..Default::default() };
            set.bind(role, &mut m);
            assert_eq!(m.emissive[..3], [0.; 3], "{role}");
            assert!(m.base[top] > 0.02 && m.base[top] < 0.15, "{role} {:?}", m.base);
        }
    }

    #[test]
    fn automotive_factory_artwork_survives_repainting() {
        let set = Bindings::default();
        let mut body = AgentMaterial {
            base: [0.8, 0.42, 0.03, 1.],
            ..Default::default()
        };
        let mut mark = body;
        set.bind("VehicleLiveryBodyYellow", &mut body);
        set.bind("VehicleLiveryYellow", &mut mark);
        assert_eq!(body.base, [0.8, 0.42, 0.03, 1.]);
        assert_eq!(body.base, mark.base);
        assert!(body.rough_flatten < 0. && mark.rough_flatten > 0.);
    }

    /// `@own`: the standard finish of the slot, in the file's colour, on a fleet body too; a finish
    /// the launch asks for still wins, and a slot whose colour is no pigment takes no such name.
    #[test]
    fn automotive_part_keeps_its_own_colour_when_its_name_asks() {
        let file = |base: [f32; 3]| AgentMaterial { base: [base[0], base[1], base[2], 1.], ..Default::default() };
        let bound = |set: &Bindings, name: &str, base: [f32; 3]| {
            let mut m = file(base);
            assert!(set.bind_named(name, &mut m, None).is_some());
            m
        };
        let set = Bindings::default();
        for (slot, own) in [("VehicleInterior", [0.72, 0.7, 0.66]), ("VehicleSeatFabric", [0.16; 3]), ("VehicleWheelSteel", [0.65; 3])] {
            let (plain, mark) = (bound(&set, slot, own), bound(&set, &format!("{slot}@own:mark.001"), own));
            assert_ne!(plain.base, mark.base, "{slot}: the record's colour without it");
            assert_eq!(mark, AgentMaterial { base: file(own).base, ..plain }, "{slot}: nothing else differs");
        }
        let mut dressed = Bindings::default();
        dressed.assign("VehicleLeather=tan-leather").unwrap();
        assert_eq!(bound(&dressed, "VehicleLeather@own", [0.5; 3]), bound(&dressed, "VehicleLeather", [0.5; 3]));
        // a workshop body keeps its own as it is: the name changes nothing there
        let [mut named, mut plain] = [file([0.5; 3]); 2];
        set.bind_workshop("VehicleLeather@own", &mut named, true);
        set.bind_workshop("VehicleLeather", &mut plain, true);
        assert_eq!(named, plain);
        for (name, good) in [("VehicleInterior@own:dial-mark", true), ("VehicleGlass@own", false), ("VehicleHeadlamp@own", false), ("VehicleInterior@owned", false)] {
            assert_eq!(registration::Source::Fleet.resolve(name).is_ok(), good, "{name}");
        }
    }

    #[test]
    fn automotive_catalog() {
        let mut families = [0usize; 10];
        let mut ids = std::collections::HashSet::new();
        let mut unique = std::collections::HashSet::new();
        for (i, p) in instances().iter().enumerate() {
            families[p.master as usize - 1] += 1;
            assert!(
                ids.insert(p.name)
                    && unique.insert((p.master as u8, p.color, p.roughness, p.metalness, p.detail))
            );
            assert!(
                p.color.len() == 7
                    && p.color.starts_with('#')
                    && p.color[1..].bytes().all(|b| b.is_ascii_hexdigit())
            );
            assert!(p.roughness <= 100 && p.metalness <= 100);
            assert_eq!(i < PAINT_COUNT, p.master == Paint);
            if p.master == Paint {
                let paint = PaintChoice::parse(p.name).unwrap();
                assert_eq!(paint.hex(), p.color[1..]);
                assert!((1..=4).contains(&paint.finish));
                continue;
            }
            let mut b = Bindings::default();
            let slot = SLOTS
                .iter()
                .find(|s| find(s.1).unwrap().master == p.master)
                .unwrap()
                .0;
            b.assign(&format!("{slot}={}", p.name)).unwrap();
            let mut m = AgentMaterial {
                layer: -2,
                params: [0., 0., 0.7, 0.],
                emissive: [0., 0., 0., -4.],
                ..Default::default()
            };
            b.bind(slot, &mut m);
            assert_eq!(m.params[3], -(p.master as u8 as f32));
            assert_eq!(m.params[2], 0.7);
            assert_eq!(m.layer, -2);
            assert_eq!(m.emissive[3], -4.);
            assert_eq!(m.params[0], p.roughness as f32 / 100.);
        }
        assert_eq!(families, [48, 10, 10, 10, 30, 16, 14, 10, 8, 8]);
    }
    /// Every row the registry can bind: each slot with its default and with every instance
    /// of its master, from a plain material and from an atlas one. CM2 moved the instances
    /// into the car records; the digest is the one the compiled-in table gave
    /// (9d045aa45), so the records draw the same rows. A record change moves it on purpose.
    /// Moved on purpose: the light bar's modules are dark unlit, and a tail lamp part with the
    /// marker's finish binds as an amber marker; finishes that name a surface carry its layer in
    /// `rough_flatten` from bit 17 (2419 rows of 6977, nothing else in them).
    /// And the city bus got its own finishes (car/finish-extra/bus-*); the walnut a paler brown.
    pub(crate) fn bind_table() -> Vec<AgentMaterial> {
        let mut rows = vec![];
        for (slot, _) in SLOTS.iter() {
            let master = find(SLOTS.iter().find(|s| s.0 == *slot).unwrap().1).unwrap().master;
            let mut names = vec![None];
            names.extend(catalog().filter(|p| p.master == master && master != Paint).map(|p| Some(p.name)));
            for name in names {
                let mut b = Bindings::default();
                if let Some(n) = name {
                    b.assign(&format!("{slot}={n}")).unwrap();
                }
                for start in [
                    AgentMaterial { base: [0.5, 0.4, 0.3, 1.], emissive: [0.2, 0.3, 0.4, 0.], params: [0.3, 0.2, 0.7, 0.], ..Default::default() },
                    AgentMaterial { layer: crate::library::local_coupe::COUPE_ATLAS, ..Default::default() },
                ] {
                    let mut m = start;
                    b.bind(slot, &mut m);
                    rows.push(m);
                    let mut w = start;
                    b.bind_workshop(slot, &mut w, true);
                    rows.push(w);
                }
            }
        }
        for slot in 1..SLOTS.len() {
            for p in catalog().filter(|p| p.master == find(SLOTS[slot].1).unwrap().master) {
                rows.push(surface::part_override(slot, p.name).unwrap());
            }
        }
        rows
    }

    #[test]
    fn automotive_records_bind_the_rows_the_compiled_table_bound() {
        use sha2::{Digest, Sha256};
        let digest = |table: &[AgentMaterial]| -> String {
            Sha256::digest(bytemuck::cast_slice::<_, u8>(table))
                .iter().map(|b| format!("{b:02x}")).collect()
        };
        let mut rows = bind_table();
        assert_eq!(rows.len(), 7912);
        assert_eq!(digest(&rows), "2f11b0997c031a20ffba821c8764d185f88156430579dc45eedc8e3299c00ab3",
                   "the bound rows changed");

        // Only the five marker lamps moved off the bit shared with paint.
        // Mapping them back must reproduce the entire previous table.
        let mut markers = 0;
        for row in &mut rows {
            if row.flags & M_MARKER != 0 {
                assert_eq!(row.flags & (M_COMMERCIAL | crate::M_RESIDENT_DYE | crate::M_TAIL), 0);
                row.flags = (row.flags & !M_MARKER) | (1 << 18);
                markers += 1;
            }
        }
        assert_eq!(markers, 5);
        assert_eq!(digest(&rows), "9cb5740808531b42e656f35683a514327c2f4123a844d4a68a9c4a0cfe0759e0",
                   "changes extend beyond the marker lamp bit");
    }

    #[test]
    fn automotive_preserves_atlas_colors_until_reassigned() {
        let mut set = Bindings::default();
        for slot in ["VehicleBrakeDisc", "VehicleGrille", "VehicleTrimBlack"] {
            let mut m = AgentMaterial {
                layer: crate::library::local_coupe::COUPE_ATLAS,
                ..Default::default()
            };
            set.bind(slot, &mut m);
            assert_eq!(m.base[..3], [1.; 3]);
        }
        let mut disc = AgentMaterial {
            layer: crate::library::local_coupe::COUPE_ATLAS,
            ..Default::default()
        };
        set.assign("VehicleBrakeDisc=carbon-disc").unwrap();
        set.bind("VehicleBrakeDisc", &mut disc);
        assert!(disc.base[..3].iter().all(|&c| c > 0. && c < 1.));
        assert_eq!(disc.params[1], 0.);
    }
    #[test]
    fn automotive_assignments_preserve_rigging_and_alpha() {
        let mut a = GpuAgent {
            color: 0x7f000000,
            clip: 0x12ab34,
            clip_phase: 0.85,
            ..Default::default()
        };
        PaintChoice::parse("pearl-ruby").unwrap().apply(&mut a);
        assert_eq!(
            (a.color, a.clip, a.clip_phase),
            (0x7f3b35cf, 0x0312ab34, 0.85)
        );
        assert_eq!(PaintChoice::parse("#00ab9a").unwrap().hex(), "00AB9A");
        for s in ["", "gg9900", "12345", "1111111", "1234é", "tire"] {
            assert!(PaintChoice::parse(s).is_err());
        }
        let mut b = Bindings::default();
        assert!(b.assign("VehicleGlass=chrome").is_err());
        assert!(b.assign("VehicleTrimBlack=grille").is_ok());
        let mut m = AgentMaterial::default();
        b.bind("VehicleTrimBlack", &mut m);
        assert_eq!(m.params[3], -9.);
        let prior = m;
        b.bind("Unlisted", &mut m);
        assert_eq!(prior, m);
    }
}
