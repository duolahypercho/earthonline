//! A car's parts chosen by hand: which role a name means, which finishes a role takes and by
//! what group, what a body's roles are finished in now, and the profile row of a choice.
#[cfg(test)]
use super::Bindings;
use super::{Instance, Master, SLOTS, blender_slot, catalog, find, part_override};
use crate::library::Library;
use crate::{AgentMaterial, hex_linear};
use anyhow::{Result, anyhow, ensure};
use std::collections::{BTreeMap, HashMap};

/// The body paint's slot: its choice is the car's colour and coat, not a row.
pub const PAINT: usize = 0;

/// The finish groups, in the order they are listed.
pub const GROUPS: [&str; 10] = ["paint", "leather", "fabric", "plastic", "wood", "metal", "glass", "rubber", "lamp", "other"];

/// The slot a role or part name means: `VehicleLeather`, `leather`, or a name the files use
/// (`Seat Leather.001`, `blender_slot`).
pub fn role(name: &str) -> Option<usize> {
    let known = blender_slot(name).0;
    SLOTS.iter().position(|s| s.0 == known).or_else(|| {
        SLOTS.iter().position(|s| s.0.strip_prefix("Vehicle").is_some_and(|short| short.eq_ignore_ascii_case(name)))
    })
}

pub fn group(p: &Instance) -> &'static str {
    use Master::*;
    let has = |words: &[&str]| words.iter().any(|w| p.name.contains(w));
    match p.master {
        Paint => "paint",
        Glass | Tint if has(&["lens"]) => "lamp",
        Glass | Tint => "glass",
        Emissive | Additive => "lamp",
        Decal => "other",
        _ if has(&["leather", "hide", "suede"]) => "leather",
        _ if has(&["walnut", "wood", "oak", "-ash", "maple"]) => "wood",
        _ if has(&["tire", "tyre", "rubber", "seal"]) => "rubber",
        Textile => "fabric",
        _ if has(&["carpet", "headliner", "belt", "seat-"]) => "fabric",
        _ if p.metalness >= 50 => "metal",
        Rotor | Masked => "other",
        _ => "plastic",
    }
}

/// The finishes a role takes, grouped, each group in the records' order.
pub fn finishes(slot: usize) -> Vec<&'static Instance> {
    let mut all: Vec<&'static Instance> = catalog()
        .filter(|p| if slot == PAINT { p.master == Master::Paint } else { p.master != Master::Paint && part_override(slot, p.name).is_some() })
        .collect();
    all.sort_by_key(|p| GROUPS.iter().position(|g| *g == group(p)));
    all
}

/// Every finish by group, with its colour.
pub fn by_group() -> BTreeMap<&'static str, Vec<&'static Instance>> {
    let mut out: BTreeMap<_, Vec<_>> = BTreeMap::new();
    for p in catalog() {
        out.entry(group(p)).or_default().push(p);
    }
    out
}

/// What a role of each vehicle body is finished in: the finish the cook bound at the nearest
/// level, the one with the most triangles where a role has several. A body cooked without
/// finishes (`--vehicle-materials`) has none.
pub fn body_parts(lib: &Library) -> BTreeMap<String, BTreeMap<usize, &'static str>> {
    let rows: HashMap<u32, (u8, u8)> = lib.bound.iter().map(|b| (b.row, (b.binding.slot, b.binding.finish))).collect();
    let names: Vec<&'static str> = catalog().map(|p| p.name).collect();
    let mut out = BTreeMap::new();
    for (body, &model) in &lib.meta.vehicle_models {
        let Some(mesh) = lib.models.get(model as usize).and_then(|m| lib.meshes.get(m.meshes[0] as usize)) else { continue };
        let mut count: BTreeMap<(u8, u8), u32> = BTreeMap::new();
        for (first, n) in [(mesh.first_index, mesh.index_count), (mesh.glass_first, mesh.glass_count)] {
            for &i in &lib.indices[first as usize..(first + n) as usize] {
                let v = &lib.vertices[(mesh.base_vertex + i as i32) as usize];
                if let Some(&at) = rows.get(&(v.tag & 0xffff)) {
                    *count.entry(at).or_default() += 1;
                }
            }
        }
        let mut most: BTreeMap<usize, (u32, &'static str)> = BTreeMap::new();
        for ((slot, finish), n) in count {
            if let Some(&name) = names.get(finish as usize)
                && most.get(&usize::from(slot)).is_none_or(|m| n > m.0)
            {
                most.insert(usize::from(slot), (n, name));
            }
        }
        if !most.is_empty() {
            out.insert(body.clone(), most.into_iter().map(|(s, (_, name))| (s, name)).collect());
        }
    }
    out
}

/// A choice for one role: a finish, a colour, or both (`"tan-leather"`, `"#802020"`,
/// `"tan-leather #802020"`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct Choice {
    pub finish: Option<&'static str>,
    /// `0xRRGGBB`.
    pub rgb: Option<u32>,
}

impl Choice {
    pub fn parse(slot: usize, text: &str) -> Result<Self> {
        let mut out = Self { finish: None, rgb: None };
        for word in text.split_whitespace() {
            let hex = word.strip_prefix('#').unwrap_or(word);
            if hex.len() == 6 && hex.bytes().all(|b| b.is_ascii_hexdigit()) && find(word).is_none() {
                ensure!(out.rgb.is_none(), "give one colour");
                out.rgb = u32::from_str_radix(hex, 16).ok();
                continue;
            }
            ensure!(out.finish.is_none(), "give one finish");
            let finish = find(word).ok_or_else(|| anyhow!("unknown finish {word:?}, see earth_assets prefix material/car/"))?;
            if slot == PAINT {
                ensure!(finish.master == Master::Paint, "the body paint takes a paint, not {word} (group {})", group(finish));
            } else {
                ensure!(finish.master != Master::Paint && part_override(slot, finish.name).is_some(), "{} does not take {word} (group {}): it needs another draw pass", SLOTS[slot].0, group(finish));
            }
            out.finish = Some(finish.name);
        }
        ensure!(out.finish.is_some() || out.rgb.is_some(), "a choice is a finish name, a colour RRGGBB, or both");
        Ok(out)
    }

    /// The profile row of this choice on a part finished in `detected`. None for the paint.
    pub fn row(&self, slot: usize, detected: &str) -> Option<AgentMaterial> {
        if slot == PAINT {
            return None;
        }
        let name = self.finish.unwrap_or(detected);
        let mut m = part_override(slot, name).or_else(|| part_override(slot, SLOTS[slot].1))?;
        if let Some(rgb) = self.rgb {
            let p = find(name)?;
            let color = hex_linear(&format!("#{rgb:06x}"));
            let factory = hex_linear(find(SLOTS[slot].1)?.color);
            m.base[..3].copy_from_slice(&color);
            for i in 0..3 {
                // (a luminous part keeps its gain; a textured one is modulated by the share)
                m.emissive[i] = match p.master {
                    Master::Emissive | Master::Additive => color[i] * p.detail as f32 / 100.0,
                    _ => color[i] / factory[i].max(0.001),
                };
            }
        }
        Some(m)
    }
}

/// Whether two masters draw in the same pass with the same inputs, so a role of one takes a
/// finish of the other (leather on a dashboard, plastic on a seat).
pub(super) fn same_pass(a: Master, b: Master) -> bool {
    let soft = |m| matches!(m, Master::Opaque | Master::Textile);
    a == b || (soft(a) && soft(b))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn automotive_every_finish_has_a_group_and_every_role_some_finishes() {
        let all = by_group();
        assert_eq!(all.values().map(Vec::len).sum::<usize>(), catalog().count());
        for g in ["paint", "leather", "fabric", "plastic", "wood", "metal", "glass"] {
            assert!(all.contains_key(g), "{g}");
        }
        for (slot, (name, default)) in SLOTS.iter().enumerate() {
            let f = finishes(slot);
            assert!(f.iter().any(|p| p.name == *default), "{name} takes its own finish");
        }
        let dash = role("Dashboard").unwrap();
        assert_eq!((role("interior"), role("VehicleInterior"), role("paint"), role("bumper")), (Some(dash), Some(dash), Some(PAINT), None));
        let takes = |name: &str| Bindings::default().assign(&format!("VehicleInterior={name}")).is_ok();
        assert!(takes("tan-leather") && !takes("windscreen"));
    }

    #[test]
    fn automotive_a_choice_is_a_finish_a_colour_or_both() {
        let seat = role("VehicleLeather").unwrap();
        assert_eq!(Choice::parse(seat, "tan-leather").unwrap(), Choice { finish: Some("tan-leather"), rgb: None });
        assert_eq!(Choice::parse(seat, "#802010").unwrap(), Choice { finish: None, rgb: Some(0x802010) });
        let both = Choice::parse(seat, "tan-leather 802010").unwrap();
        let row = both.row(seat, "leather").unwrap();
        assert_eq!(row.base[..3], hex_linear("#802010"));
        assert_eq!(row.params, part_override(seat, "tan-leather").unwrap().params);
        for bad in ["", "glass", "windscreen", "leather ivory-leather", "#12345"] {
            assert!(Choice::parse(seat, bad).is_err(), "{bad}");
        }
        assert!(Choice::parse(PAINT, "pearl-ruby").is_ok() && Choice::parse(PAINT, "leather").is_err());
        assert!(Choice::parse(PAINT, "205087").unwrap().row(PAINT, "metallic-ruby").is_none());
    }
}
