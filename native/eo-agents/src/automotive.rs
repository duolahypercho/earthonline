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
}
const fn instance(
    master: Master,
    name: &'static str,
    color: &'static str,
    roughness: u8,
    metalness: u8,
    detail: u8,
) -> Instance {
    Instance {
        master,
        name,
        color,
        roughness,
        metalness,
        detail,
    }
}
pub const PAINT_COUNT: usize = 48;
#[rustfmt::skip]
pub static INSTANCES: [Instance;164] = [
    instance(Paint, "metallic-ruby", "#CF353B", 39, 46, 1),
    instance(Paint, "metallic-cobalt", "#235DBA", 39, 46, 1),
    instance(Paint, "metallic-evergreen", "#17634C", 39, 46, 1),
    instance(Paint, "metallic-amber", "#DF9C36", 39, 46, 1),
    instance(Paint, "metallic-snow", "#EAECEE", 39, 46, 1),
    instance(Paint, "metallic-carbon", "#1A1B20", 39, 46, 1),
    instance(Paint, "metallic-silver", "#AAB2BA", 39, 46, 1),
    instance(Paint, "metallic-violet", "#653F92", 39, 46, 1),
    instance(Paint, "metallic-copper", "#B66039", 39, 46, 1),
    instance(Paint, "metallic-slate", "#545E68", 39, 46, 1),
    instance(Paint, "metallic-lagoon", "#188D95", 39, 46, 1),
    instance(Paint, "metallic-burgundy", "#792037", 39, 46, 1),
    instance(Paint, "gloss-ruby", "#CF353B", 38, 0, 2),
    instance(Paint, "gloss-cobalt", "#235DBA", 38, 0, 2),
    instance(Paint, "gloss-evergreen", "#17634C", 38, 0, 2),
    instance(Paint, "gloss-amber", "#DF9C36", 38, 0, 2),
    instance(Paint, "gloss-snow", "#EAECEE", 38, 0, 2),
    instance(Paint, "gloss-carbon", "#1A1B20", 38, 0, 2),
    instance(Paint, "gloss-silver", "#AAB2BA", 38, 0, 2),
    instance(Paint, "gloss-violet", "#653F92", 38, 0, 2),
    instance(Paint, "gloss-copper", "#B66039", 38, 0, 2),
    instance(Paint, "gloss-slate", "#545E68", 38, 0, 2),
    instance(Paint, "gloss-lagoon", "#188D95", 38, 0, 2),
    instance(Paint, "gloss-burgundy", "#792037", 38, 0, 2),
    instance(Paint, "pearl-ruby", "#CF353B", 37, 24, 3),
    instance(Paint, "pearl-cobalt", "#235DBA", 37, 24, 3),
    instance(Paint, "pearl-evergreen", "#17634C", 37, 24, 3),
    instance(Paint, "pearl-amber", "#DF9C36", 37, 24, 3),
    instance(Paint, "pearl-snow", "#EAECEE", 37, 24, 3),
    instance(Paint, "pearl-carbon", "#1A1B20", 37, 24, 3),
    instance(Paint, "pearl-silver", "#AAB2BA", 37, 24, 3),
    instance(Paint, "pearl-violet", "#653F92", 37, 24, 3),
    instance(Paint, "pearl-copper", "#B66039", 37, 24, 3),
    instance(Paint, "pearl-slate", "#545E68", 37, 24, 3),
    instance(Paint, "pearl-lagoon", "#188D95", 37, 24, 3),
    instance(Paint, "pearl-burgundy", "#792037", 37, 24, 3),
    instance(Paint, "satin-ruby", "#CF353B", 51, 12, 4),
    instance(Paint, "satin-cobalt", "#235DBA", 51, 12, 4),
    instance(Paint, "satin-evergreen", "#17634C", 51, 12, 4),
    instance(Paint, "satin-amber", "#DF9C36", 51, 12, 4),
    instance(Paint, "satin-snow", "#EAECEE", 51, 12, 4),
    instance(Paint, "satin-carbon", "#1A1B20", 51, 12, 4),
    instance(Paint, "satin-silver", "#AAB2BA", 51, 12, 4),
    instance(Paint, "satin-violet", "#653F92", 51, 12, 4),
    instance(Paint, "satin-copper", "#B66039", 51, 12, 4),
    instance(Paint, "satin-slate", "#545E68", 51, 12, 4),
    instance(Paint, "satin-lagoon", "#188D95", 51, 12, 4),
    instance(Paint, "satin-burgundy", "#792037", 51, 12, 4),
    instance(Glass, "clear-glass", "#E5EFF0", 6, 0, 9),
    instance(Glass, "low-iron", "#E8EFEF", 4, 0, 6),
    instance(Glass, "windscreen", "#C5DEDC", 6, 0, 14),
    instance(Glass, "laminated", "#B7D1CE", 8, 0, 16),
    instance(Glass, "blue-glass", "#AAC6D5", 7, 0, 19),
    instance(Glass, "heat-glass", "#AFBBA7", 9, 0, 21),
    instance(Glass, "head-lens", "#E7EDF1", 5, 0, 11),
    instance(Glass, "rear-lens", "#C82524", 8, 0, 34),
    instance(Glass, "amber-lens", "#DD7119", 7, 0, 32),
    instance(Glass, "frosted-lens", "#E6E4DE", 14, 0, 28),
    instance(Tint, "privacy", "#323943", 8, 0, 68),
    instance(Tint, "smoke", "#61656A", 8, 0, 38),
    instance(Tint, "smoke-light", "#9DA3A5", 7, 0, 24),
    instance(Tint, "smoke-dark", "#343537", 8, 0, 78),
    instance(Tint, "bronze-film", "#926D49", 9, 0, 42),
    instance(Tint, "green-film", "#4C8173", 8, 0, 35),
    instance(Tint, "blue-film", "#536D90", 7, 0, 40),
    instance(Tint, "graphite-film", "#4C4C51", 10, 0, 54),
    instance(Tint, "solar-film", "#567F82", 8, 0, 56),
    instance(Tint, "roof-film", "#252630", 9, 0, 84),
    instance(Rotor, "iron-disc", "#909297", 36, 94, 74),
    instance(Rotor, "turned-steel", "#B5B6BA", 24, 98, 96),
    instance(Rotor, "ventilated-iron", "#797775", 41, 89, 78),
    instance(Rotor, "brushed-disc", "#ABAEAF", 30, 96, 90),
    instance(Rotor, "ceramic-disc", "#636569", 43, 0, 49),
    instance(Rotor, "carbon-disc", "#494A4C", 44, 0, 36),
    instance(Rotor, "zinc-disc", "#A6ABB0", 33, 87, 68),
    instance(Rotor, "seasoned-disc", "#7B7168", 44, 86, 54),
    instance(Rotor, "performance-disc", "#969A9D", 28, 96, 98),
    instance(Rotor, "alloy-disc", "#BBBDBD", 32, 91, 62),
    instance(Opaque, "tire", "#272729", 79, 0, 16),
    instance(Opaque, "abs-black", "#2E3032", 55, 0, 6),
    instance(Opaque, "piano-black", "#222329", 21, 0, 2),
    instance(Opaque, "satin-trim", "#4B4D50", 45, 0, 6),
    instance(Opaque, "dash", "#33363B", 68, 0, 18),
    instance(Opaque, "console", "#454649", 52, 0, 8),
    instance(Opaque, "leather", "#393332", 58, 0, 21),
    instance(Opaque, "tan-leather", "#AC7953", 54, 0, 22),
    instance(Opaque, "ivory-leather", "#D0C3AF", 52, 0, 16),
    instance(Opaque, "chrome", "#D3D4D6", 15, 100, 0),
    instance(Opaque, "mirror", "#D9DCDE", 16, 100, 0),
    instance(Opaque, "reflector", "#CDCFD3", 18, 99, 0),
    instance(Opaque, "bright-alloy", "#ADB2B8", 26, 96, 6),
    instance(Opaque, "gunmetal", "#62676D", 35, 94, 7),
    instance(Opaque, "wheel-steel", "#86898F", 39, 95, 9),
    instance(Opaque, "cast-metal", "#7D7C7A", 45, 91, 14),
    instance(Opaque, "dark-metal", "#4F5154", 37, 92, 9),
    instance(Opaque, "steel", "#9FA3A6", 29, 99, 5),
    instance(Opaque, "bronze", "#B78B53", 30, 96, 8),
    instance(Opaque, "brass", "#C09E63", 25, 98, 4),
    instance(Opaque, "copper-metal", "#BD785B", 32, 98, 4),
    instance(Opaque, "caliper", "#B42B22", 38, 0, 4),
    instance(Opaque, "underbody", "#2A2C2D", 81, 0, 22),
    instance(Opaque, "rubber-seal", "#262523", 67, 0, 10),
    instance(Opaque, "silver-trim", "#B8BCBE", 28, 90, 7),
    instance(Opaque, "walnut", "#75462E", 39, 0, 13),
    instance(Opaque, "white-enamel", "#D9D8D3", 41, 0, 4),
    instance(Opaque, "grey-plastic", "#727479", 58, 0, 11),
    instance(Opaque, "graphite-abs", "#4A4C51", 61, 0, 11),
    instance(Opaque, "ceramic", "#CCC9BF", 29, 0, 3),
    instance(Textile, "seat-charcoal", "#37383D", 84, 0, 58),
    instance(Textile, "seat-grey", "#67696E", 82, 0, 55),
    instance(Textile, "seat-ash", "#979995", 78, 0, 52),
    instance(Textile, "seat-sand", "#AF9A79", 82, 0, 41),
    instance(Textile, "seat-navy", "#2A3449", 84, 0, 56),
    instance(Textile, "seat-wine", "#652D3B", 81, 0, 45),
    instance(Textile, "seat-olive", "#585D47", 83, 0, 62),
    instance(Textile, "suede", "#56483F", 91, 0, 22),
    instance(Textile, "suede-black", "#2C2D30", 90, 0, 21),
    instance(Textile, "suede-camel", "#9C7255", 89, 0, 27),
    instance(Textile, "carpet", "#323237", 95, 0, 92),
    instance(Textile, "headliner", "#B7B6AE", 86, 0, 46),
    instance(Textile, "belt", "#2C2E31", 75, 0, 68),
    instance(Textile, "belt-red", "#AE3432", 74, 0, 67),
    instance(Textile, "canvas", "#998D78", 85, 0, 86),
    instance(Textile, "tweed", "#625951", 88, 0, 94),
    instance(Emissive, "led-white", "#F3F6FF", 24, 0, 100),
    instance(Emissive, "led-cool", "#DBE9FF", 20, 0, 105),
    instance(Emissive, "led-warm", "#FFE0B7", 26, 0, 90),
    instance(Emissive, "halogen", "#FFD298", 25, 0, 83),
    instance(Emissive, "xenon", "#DAE2FF", 20, 0, 112),
    instance(Emissive, "tail-red", "#FF2413", 28, 0, 94),
    instance(Emissive, "brake-red", "#FF190E", 24, 0, 106),
    instance(Emissive, "turn-amber", "#FF9B21", 26, 0, 100),
    instance(Emissive, "reverse-white", "#FFF7E7", 25, 0, 98),
    instance(Emissive, "sign-amber", "#FFAF36", 34, 0, 88),
    instance(Emissive, "screen-cyan", "#5DAED0", 12, 0, 36),
    instance(Emissive, "screen-white", "#E4E8EE", 14, 0, 45),
    instance(Emissive, "cabin-ivory", "#F4DAAA", 31, 0, 56),
    instance(Emissive, "marker-orange", "#FF771A", 26, 0, 68),
    instance(Decal, "vinyl-white", "#E2E1DC", 42, 0, 97),
    instance(Decal, "vinyl-black", "#27282A", 45, 0, 98),
    instance(Decal, "vinyl-yellow", "#E4B533", 43, 0, 96),
    instance(Decal, "vinyl-red", "#C93734", 39, 0, 92),
    instance(Decal, "vinyl-blue", "#315995", 41, 0, 95),
    instance(Decal, "vinyl-green", "#267454", 40, 0, 96),
    instance(Decal, "vinyl-orange", "#DF752E", 42, 0, 95),
    instance(Decal, "vinyl-cream", "#D6C6A6", 47, 0, 93),
    instance(Decal, "vinyl-charcoal", "#4C4D52", 52, 0, 94),
    instance(Decal, "vinyl-silver", "#A3A6A8", 39, 0, 90),
    instance(Masked, "grille", "#393A3E", 35, 88, 58),
    instance(Masked, "mesh-fine", "#333336", 42, 91, 42),
    instance(Masked, "mesh-open", "#3E4044", 39, 92, 72),
    instance(Masked, "mesh-silver", "#A5A7AB", 30, 95, 55),
    instance(Masked, "speaker", "#343538", 64, 0, 38),
    instance(Masked, "vent", "#282C30", 57, 0, 62),
    instance(Masked, "diffuser", "#404248", 44, 0, 48),
    instance(Masked, "insert", "#6E7276", 45, 89, 32),
    instance(Additive, "daylight", "#EBF4FF", 22, 0, 100),
    instance(Additive, "running-warm", "#FFF0D6", 24, 0, 86),
    instance(Additive, "running-blue", "#D2E6FF", 20, 0, 102),
    instance(Additive, "beacon-red", "#FF2015", 24, 0, 98),
    instance(Additive, "beacon-blue", "#3876FF", 24, 0, 98),
    instance(Additive, "halo", "#CCDFFF", 21, 0, 65),
    instance(Additive, "courtesy", "#FFE1AF", 25, 0, 54),
    instance(Additive, "ambient", "#83CAEB", 28, 0, 42),
];

pub mod masks;
pub(crate) mod registration;
mod surface;
pub mod wear; // (CM3, `--car-wear`) each car's age and dirt, from its id
pub use surface::*;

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
        let p = &INSTANCES[i % PAINT_COUNT];
        Self {
            rgb: hex_packed(p.color),
            finish: p.detail,
        }
    }
    pub fn parse(s: &str) -> Result<Self> {
        if let Some(i) = INSTANCES[..PAINT_COUNT].iter().position(|p| p.name == s) {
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
            family == catalog().nth(j).unwrap().master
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
    // Workshop textures already contain the factory pigment. Preserve the
    // authored base factor unless an explicit preset replaces that finish.
    pub(crate) fn bind_workshop(&self, name: &str, m: &mut AgentMaterial, has_rm: bool) {
        let base = m.base;
        let factors = [m.params[0], m.params[1]];
        self.bind(name, m);
        if let Some(i) = slot_of(m)
            && self.0[i] == Self::default().0[i]
            && !name.contains('@')
            && matches!(find(SLOTS[i].1).unwrap().master, Opaque | Masked | Textile | Rotor)
        {
            m.base = base;
            // glTF stores absolute roughness and metalness in the green and
            // blue channels. A factory preset must not scale them a second time.
            if has_rm {
                m.params[..2].copy_from_slice(&factors);
            }
        }
        if has_rm && m.flags & crate::M_PAINT != 0 {
            m.layer = crate::vehicles::WORKSHOP_PAINT;
            m.params[..2].copy_from_slice(&factors);
        }
    }

    pub(crate) fn bind(&self, name: &str, m: &mut AgentMaterial) {
        let (semantic, requested) = blender_slot(name);
        let name = coupe_role(semantic);
        let Some(slot) = SLOTS.iter().position(|s| s.0 == name) else {
            return;
        };
        let mut binding = *self;
        if let Some(preset) = requested
            && self.0[slot] == Self::default().0[slot]
        {
            if let Err(error) = binding.assign(&format!("{name}={preset}")) {
                eprintln!("Ignoring vehicle finish: {error}");
            }
        }
        let p = catalog().nth(binding.0[slot] as usize).unwrap();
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
                let factory = hex_linear(find(SLOTS[slot].1).unwrap().color);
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

    #[test]
    fn automotive_catalog() {
        let mut families = [0usize; 10];
        let mut ids = std::collections::HashSet::new();
        let mut unique = std::collections::HashSet::new();
        for (i, p) in INSTANCES.iter().enumerate() {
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
