//! Shared names, part IDs and GPU data for vehicles exported from Blender.
//! Keep the existing mesh and agent layouts, including the three moving panels.
use super::*;
use crate::library::Library;

/// Every finish a role can bind: the 164, then the extras (the car records, CM2).
pub fn catalog() -> impl Iterator<Item = &'static Instance> {
    super::records::current().catalog.iter()
}

/// A slot's name without the words after a bar, which say what part of the vehicle it is
/// (`VehicleBrushed | window frame`). Any other name (`Lamp | Ruby polycarbonate`) stays whole.
pub fn without_words(name: &str) -> &str {
    name.split_once(" | ").map_or(name, |(slot, _)| if slot.starts_with("Vehicle") { slot } else { name })
}

/// Accept duplicated Blender names and a preset after @. Unrelated glTF
/// materials stay authored. Do not classify arbitrary substrings as glass.
pub fn blender_slot(raw: &str) -> (&str, Option<&str>) {
    let stem = raw
        .rsplit_once('.')
        .filter(|(_, n)| n.len() >= 3 && n.bytes().all(|b| b.is_ascii_digit()))
        .map_or(raw, |(n, _)| n);
    let name = stem.split(':').next().unwrap_or(stem);
    let (key, preset) = name
        .split_once('@')
        .map_or((name, None), |(n, p)| (n, Some(p)));
    let key = without_words(key);
    let semantic = match key {
        "Car Paint" | "Body Paint" | "BodyPaint" => "VehiclePaint",
        "Windshield" | "Windscreen" => "VehicleWindshield",
        "Window Glass" | "Side Glass" => "VehicleGlass",
        "Window Tint" => "VehicleGlassTint",
        "Tyre" | "Tire" | "Tire Rubber" | "VehicleTire" => "VehicleTyre",
        "Rim" | "Wheel Alloy" => "VehicleAlloy",
        "Brake Disc" | "Brake Rotor" => "VehicleBrakeDisc",
        "Brake Caliper" | "Caliper" => "VehicleCaliper",
        "Leather" | "Seat Leather" | "Sewn hide" | "Edge binding" => "VehicleLeather",
        "Seat Fabric" => "VehicleSeatFabric",
        "Perforated Leather" => "VehicleSeatPerforated",
        "Suede" => "VehicleSuede",
        "Carpet" => "VehicleFloor",
        "Seat Belt" | "Belt webbing" => "VehicleBelt",
        "Headliner" => "VehicleHeadliner",
        "Carbon Fiber" | "Carbon Fibre" => "VehicleCarbon",
        "Brushed Aluminium" | "Brushed Aluminum" | "Brushed alloy" => "VehicleBrushed",
        "Estate walnut" | "Walnut" => "VehicleWood",
        "Satin brass" | "Brass" => "VehicleBrass",
        "Dial crystal" => "VehicleInstrumentGlass",
        "Trim atlas" => "VehicleTrimSatin",
        "Bakelite" => "VehicleTrimGloss",
        "Graphite steel" => "VehicleWheelSteel",
        "Wheel recess" => "VehicleUnderbody",
        "Headlight" | "Headlamp" => "VehicleHeadlamp",
        "Headlight Lens" => "VehicleHeadlampLens",
        "Taillight" | "Tail Light" => "VehicleTaillamp",
        "Taillight Lens" => "VehicleTaillampLens",
        "Brake Light" => "VehicleBrakeLamp",
        "DRL" => "VehicleDRL",
        "Grille" => "VehicleGrille",
        "Dashboard" => "VehicleInterior",
        "Decal" => "VehicleLiveryWhite",
        other => other,
    };
    (semantic, preset.or((key == "Sewn hide").then_some("stitched-hide")))
}

// The signed detail lane carries 7 bits of strength, 4 bits of surface
// treatment, a one-based slot (6 bits) and the surface library's layer from 1 (0:
// none, from bit 17). A negative value still marks body vinyl.
pub(super) fn surface_code(slot: usize, p: &Instance) -> f32 {
    let kind = match SLOTS[slot].0 {
        "VehicleWindshield" => 8,
        "VehicleWindshieldInner" => 9,
        "VehicleHeadlampLens" => 10,
        "VehicleTaillampLens" => 11,
        "VehicleTyre" | "VehicleRubberSeal" => 7,
        _ => match p.name {
            "leather" | "tan-leather" | "ivory-leather" => 1,
            "stitched-hide" => 2,
            "perforated-hide" => 3,
            "suede" | "suede-black" | "suede-camel" | "carpet" | "headliner" => 4,
            "carbon-twill" => 5,
            "brushed-aluminium" | "wheel-steel" | "silver-trim" | "steel" => 6,
            "screen-white" | "screen-cyan" => 12,
            _ => 0,
        },
    };
    let layer = super::surfaces::layer_of(p.surface);
    ((layer << 17) | ((slot + 1) << 11) | (kind << 7) | usize::from(p.detail)) as f32
}

/// Mirrors use chrome lighting but keep their own adjustable surface even
/// without finish presets. Leave the family unset and the file's pigment intact.
pub(crate) fn keep_mirror_slot(name: &str, material: &mut AgentMaterial) {
    if blender_slot(name).0 == "VehicleMirror" {
        let slot = SLOTS.iter().position(|s| s.0 == "VehicleMirror").expect("registered mirror slot");
        material.rough_flatten = ((slot + 1) << 11) as f32;
    }
}

pub fn slot_of(m: &AgentMaterial) -> Option<usize> {
    if !(-10. ..=-1.).contains(&m.params[3]) {
        return None;
    }
    let index = (((m.rough_flatten.abs() as usize) >> 11) & 63).checked_sub(1)?;
    (index < SLOTS.len()).then_some(index)
}

/// Examine only the actual triangles of the nearest mesh, once when editing.
/// Several vehicles can share a cooked material and a GLB can have unused slots.
pub fn parts(lib: &Library, body: &str) -> Vec<usize> {
    let Some(model) = lib.model(body).and_then(|i| lib.models.get(i as usize)) else {
        return vec![];
    };
    let Some(mesh) = lib.meshes.get(model.meshes[0] as usize) else {
        return vec![];
    };
    let mut used = [false; SLOTS.len()];
    for (start, len) in [
        (mesh.first_index, mesh.index_count),
        (mesh.glass_first, mesh.glass_count),
    ] {
        for &index in &lib.indices[start as usize..(start + len) as usize] {
            let vertex = &lib.vertices[mesh.base_vertex as usize + index as usize];
            if let Some(slot) = slot_of(&lib.materials[(vertex.tag & 65535) as usize]) {
                used[slot] = true;
            }
        }
    }
    used.iter()
        .enumerate()
        .filter_map(|(i, &found)| (found && i != 0).then_some(i))
        .collect()
}

/// Rows at the end of the existing material buffer. Zero is a factory part.
/// The high byte of clip holds 0..4 for unmodified paint or an index 8..255.
pub const PROFILE_ROWS: usize = 64;
pub const PROFILE_START: usize = 8;
pub const PROFILE_COUNT: usize = 256 - PROFILE_START;
const _: () = assert!(SLOTS.len() < PROFILE_ROWS);
pub type Profile = [AgentMaterial; PROFILE_ROWS];

pub fn part_override(slot: usize, preset: &str) -> Option<AgentMaterial> {
    let mut set = Bindings::default();
    let (name, default) = *SLOTS.get(slot)?;
    set.assign(&format!("{name}={preset}")).ok()?;
    let mut m = AgentMaterial {
        base: [1.; 4],
        layer: -1,
        ..Default::default()
    };
    set.bind(name, &mut m);
    let p = find(preset)?;
    if p.master == Decal {
        m.base[..3].copy_from_slice(&hex_linear(p.color));
    }
    // Relative factors for pieces with a packed texture. Keep the per-pixel
    // modulation rather than replacing the texture with an average.
    if matches!(p.master, Opaque | Rotor | Masked) {
        let base = hex_linear(find(default)?.color);
        for i in 0..3 {
            m.emissive[i] = m.base[i] / base[i].max(0.001);
        }
    }
    Some(m)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn automotive_blender_names_and_profiles() {
        let set = Bindings::default();
        let mut m = AgentMaterial::default();
        set.bind("Seat Leather@tan-leather.003", &mut m);
        assert_eq!(m.base[..3], hex_linear("#AC7953"));
        assert_eq!(SLOTS[slot_of(&m).unwrap()].0, "VehicleLeather");
        assert_eq!(blender_slot("VehicleGlass.001").0, "VehicleGlass");
        assert_eq!(blender_slot("Window Frame").0, "Window Frame");
        assert_eq!(blender_slot("VehicleBrushed | window frame.002"), ("VehicleBrushed", None));
        assert_eq!(blender_slot("VehiclePaint | roof@white"), ("VehiclePaint", Some("white")));
        assert_eq!(blender_slot("VehicleInteriorTrim | ceiling@own"), ("VehicleInteriorTrim", Some("own")));
        let mut m = AgentMaterial { base: [0.7, 0.6, 0.1, 1.], ..Default::default() };
        set.bind("VehicleInteriorTrim | ceiling@own", &mut m);
        assert_eq!(m.base, [0.7, 0.6, 0.1, 1.], "the part keeps its file's colour");
        assert_eq!(blender_slot("Lamp | Ruby polycarbonate").0, "Lamp | Ruby polycarbonate");
        for (i, (name, preset)) in SLOTS.iter().enumerate() {
            let mut m = AgentMaterial::default();
            set.bind(name, &mut m);
            assert_eq!(slot_of(&m), Some(i));
            assert_eq!(
                m.rough_flatten.abs() as u32 & 127,
                u32::from(find(preset).unwrap().detail)
            );
            if i > 0 {
                assert!(part_override(i, preset).is_some(), "{name}");
            }
        }
    }
}
