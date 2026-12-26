//! Values are serialized by semantic part name, never by a GPU index.
//! Old paint-only records deserialize with the factory values below.
use eo_agents::bus_livery;
use eo_agents::automotive::{self, PAINT_COUNT, Profile, SLOTS};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

#[derive(Clone, Debug, PartialEq, Eq, Deserialize, Serialize)]
#[serde(default)]
pub(crate) struct Tuning {
    coat: u8,
    flakes: u8,
    ripple: u8,
    wear: u8,
    lights: u8,
    visor: u8,
    secondary: Option<String>,
    stripes: Option<String>,
    parts: BTreeMap<String, String>,
    /// (`--bus-livery`) A city bus's paint scheme, by name; None: the launch's.
    livery: Option<String>,
}

impl Default for Tuning {
    fn default() -> Self {
        Self {
            coat: 100,
            flakes: 100,
            ripple: 65,
            wear: 12,
            lights: 100,
            visor: 38,
            secondary: None,
            stripes: None,
            parts: Default::default(),
            livery: None,
        }
    }
}
pub(super) const CONTROLS: [&str; 9] = [
    "Paint",
    "Clear coat",
    "Flakes",
    "Orange peel",
    "Color shift",
    "Twin stripes",
    "Wear",
    "Sun strip",
    "Lamp output",
];

/// The place among a bus's parts of the control that cycles its paint schemes.
pub(super) const LIVERY: usize = SLOTS.len();
pub(super) fn is_livery(page: usize, parts: &[usize]) -> bool {
    page >= CONTROLS.len() && parts[page - CONTROLS.len()] == LIVERY
}

impl Tuning {
    pub(super) fn livery(&self) -> Option<(u8, &'static bus_livery::Scheme)> {
        let n = bus_livery::number(self.livery.as_deref()?)?;
        Some((n, bus_livery::scheme(n)?))
    }

    pub(super) fn profile(&self, finish: u8) -> Profile {
        let mut rows: Profile = [Default::default(); automotive::PROFILE_ROWS];
        let unit = |v: u8, limit: u8| v.min(limit) as f32 * 0.01;
        let color = |name: &Option<String>| -> [f32; 4] {
            let Some(s) = name
                .as_deref()
                .filter(|s| s.len() == 6 && s.bytes().all(|b| b.is_ascii_hexdigit()))
            else {
                return [0.; 4];
            };
            let [r, g, b] = eo_agents::hex_linear(&format!("#{s}"));
            [r, g, b, 1.]
        };
        rows[0].flags = finish.into();
        rows[0].params = [
            unit(self.coat, 150),
            unit(self.flakes, 200),
            unit(self.ripple, 100),
            unit(self.wear, 100),
        ];
        rows[0].base = color(&self.secondary);
        rows[0].emissive = color(&self.stripes);
        rows[0].thin_absorption = unit(self.visor, 100);
        rows[0].rough_flatten = unit(self.lights, 150);
        for (key, preset) in &self.parts {
            if let Some(slot) = SLOTS.iter().position(|s| s.0 == key)
                && let Some(m) = automotive::part_override(slot, preset)
            {
                rows[slot + 1] = m;
            }
        }
        rows
    }

    pub(super) fn label(&self, index: usize, parts: &[usize]) -> String {
        if is_livery(index, parts) {
            return format!("Livery   {}", self.livery().map_or("As launched", |(_, s)| s.title.as_str()));
        }
        if index >= CONTROLS.len() {
            let (name, _) = SLOTS[parts[index - CONTROLS.len()]];
            let display = name.trim_start_matches("Vehicle");
            let preset = self.parts.get(name).map_or("Factory", String::as_str);
            return format!("{display}   {preset}");
        }
        let value = match index {
            1 => self.coat,
            2 => self.flakes,
            3 => self.ripple,
            6 => self.wear,
            7 => self.visor,
            8 => self.lights,
            4 | 5 => {
                let rgb = if index == 4 {
                    &self.secondary
                } else {
                    &self.stripes
                };
                return format!(
                    "{}   {}",
                    CONTROLS[index],
                    rgb.as_ref().map_or("Off".into(), |s| format!("#{s}"))
                );
            }
            _ => return String::new(),
        };
        format!("{}   {}%", CONTROLS[index], value)
    }

    pub(super) fn hex(&mut self, index: usize, hex: String) {
        if index == 4 {
            self.secondary = Some(hex)
        } else if index == 5 {
            self.stripes = Some(hex)
        }
    }

    pub(super) fn adjust(&mut self, index: usize, parts: &[usize], step: i32) {
        let cycle = |curr: usize, n: usize| {
            if step == 0 {
                0
            } else {
                (curr as i32 + step).rem_euclid(n as i32) as usize
            }
        };
        if is_livery(index, parts) {
            let schemes = bus_livery::schemes();
            let next = match self.livery() {
                Some((n, _)) => cycle(usize::from(n) - 1, schemes.len()),
                None if step < 0 => schemes.len() - 1,
                None => 0,
            };
            self.livery = (step != 0).then(|| schemes[next].id.clone());
            return;
        }
        if index >= CONTROLS.len() {
            let slot = parts[index - CONTROLS.len()];
            let key = SLOTS[slot].0;
            let list: Vec<_> = automotive::catalog()
                .skip(PAINT_COUNT)
                .filter(|p| automotive::part_override(slot, p.name).is_some())
                .map(|p| p.name)
                .collect();
            let old = self
                .parts
                .get(key)
                .and_then(|s| list.iter().position(|&v| v == s))
                .map_or(0, |i| i + 1);
            match cycle(old, list.len() + 1) {
                0 => {
                    self.parts.remove(key);
                }
                pos => {
                    self.parts.insert(key.into(), list[pos - 1].into());
                }
            }
            return;
        }
        if matches!(index, 4 | 5) {
            let rgb = if index == 4 {
                &mut self.secondary
            } else {
                &mut self.stripes
            };
            let list = &automotive::instances()[..PAINT_COUNT / automotive::FINISHES.len()];
            let old = rgb
                .as_ref()
                .and_then(|s| list.iter().position(|v| &v.color[1..] == s))
                .map_or(0, |i| i + 1);
            let next = cycle(old, list.len() + 1);
            *rgb = (next != 0).then(|| list[next - 1].color[1..].to_string());
            return;
        }
        let default = Self::default();
        let (value, base, min, max) = match index {
            1 => (&mut self.coat, default.coat, 0, 150),
            2 => (&mut self.flakes, default.flakes, 0, 200),
            3 => (&mut self.ripple, default.ripple, 0, 100),
            6 => (&mut self.wear, default.wear, 0, 100),
            7 => (&mut self.visor, default.visor, 0, 100),
            8 => (&mut self.lights, default.lights, 25, 150),
            _ => return,
        };
        *value = if step == 0 {
            base
        } else {
            (i32::from(*value) + step * 5).clamp(min, max) as u8
        };
    }
}
