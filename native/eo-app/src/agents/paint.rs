//! Preview locally. Only an explicit apply or reset changes the saved finish.
mod tuning;
use super::PlayerVisual;
use super::garage::Garage;
use eo_agents::automotive::{FINISHES, PAINT_COUNT, PaintChoice};
use eo_agents::automotive::{PROFILE_COUNT, PROFILE_START};
use tuning::CONTROLS;
pub(super) use tuning::Tuning;
use winit::keyboard::KeyCode;

#[derive(Default)]
pub(crate) struct PaintEditor {
    garage: Option<Garage>,
    save_error: bool,
    saved: Vec<Option<PaintChoice>>,
    tuning: std::collections::BTreeMap<usize, Tuning>,
    dirty: std::collections::BTreeSet<usize>,
    preview: Option<Preview>,
}

struct Preview {
    index: usize,
    choice: PaintChoice,
    digits: String,
    tuning: Tuning,
    page: usize,
    parts: Vec<usize>,
}

impl PaintEditor {
    pub(super) fn bind(&mut self, i: usize, id: String) {
        let Some(garage) = &mut self.garage else {
            return;
        };
        if let Some((saved, tuning)) = garage.bind(i, id) {
            self.tuning.insert(i, tuning);
            self.dirty.insert(i);
            if self.saved.len() <= i {
                self.saved.resize(i + 1, None);
            }
            self.saved[i].get_or_insert(saved);
        }
    }
    fn commit(&mut self, i: usize, choice: Option<PaintChoice>) {
        let tuning = self
            .preview
            .as_ref()
            .filter(|_| choice.is_some())
            .map(|p| p.tuning.clone())
            .unwrap_or_default();
        if let Some(garage) = &mut self.garage
            && let Err(e) = garage.save(i, choice, &tuning)
        {
            eprintln!("Could not save vehicle finish: {e}");
            self.save_error = true;
            return;
        }
        if self.saved.len() <= i {
            self.saved.resize(i + 1, None);
        }
        self.tuning.insert(i, tuning);
        self.dirty.insert(i);
        self.saved[i] = choice;
        self.preview = None;
    }
    fn adjustments(&self, i: usize) -> Option<&Tuning> {
        self.preview
            .as_ref()
            .filter(|p| p.index == i)
            .map(|p| &p.tuning)
            .or_else(|| self.tuning.get(&i))
    }
    pub(super) fn apply_vehicle(&self, i: usize, car: &mut eo_agents::GpuAgent) {
        if let Some(choice) = self.get(i) {
            choice.apply(car);
            if i < PROFILE_COUNT && self.adjustments(i).is_some_and(|t| *t != Tuning::default()) {
                car.clip = (car.clip & 0x00ff_ffff) | (((i + PROFILE_START) as u32) << 24);
            }
        }
    }
    pub(crate) fn flush(
        &mut self,
        gpu: &eo_render::agents::AgentsGpu,
        queue: &eo_render::wgpu::Queue,
    ) {
        while let Some(i) = self.dirty.pop_first() {
            if let Some(c) = self.get(i)
                && let Some(t) = self.adjustments(i)
                && *t != Tuning::default()
            {
                gpu.vehicle_profile(queue, i, &t.profile(c.finish));
            }
        }
    }
    pub(super) fn reset(&mut self, i: usize) {
        self.tuning.remove(&i);
        self.dirty.remove(&i);
        if let Some(slot) = self.saved.get_mut(i) {
            *slot = None;
        }
        if let Some(garage) = &mut self.garage
            && let Some(key) = garage.keys.get_mut(i)
        {
            *key = None;
        }
        if self.preview.as_ref().is_some_and(|p| p.index == i) {
            self.preview = None;
        }
    }
    pub(super) fn get(&self, i: usize) -> Option<PaintChoice> {
        self.preview
            .as_ref()
            .filter(|p| p.index == i)
            .map(|p| p.choice)
            .or_else(|| self.saved.get(i).copied().flatten())
    }
    /// Paint car `i` for this run, with nothing written to the garage.
    pub(crate) fn put(&mut self, i: usize, choice: PaintChoice) {
        if self.saved.len() <= i {
            self.saved.resize(i + 1, None);
        }
        self.saved[i] = Some(choice);
    }
    fn begin(&mut self, i: usize, original: PaintChoice) {
        self.save_error = false;
        self.preview = Some(Preview {
            index: i,
            choice: self.get(i).unwrap_or(original),
            digits: String::new(),
            parts: Vec::new(),
            page: 0,
            tuning: self.tuning.get(&i).cloned().unwrap_or_default(),
        });
    }
    pub(crate) fn active(&self) -> bool {
        self.preview.is_some()
    }
    pub(crate) fn prompt(&self) -> Option<(String, String)> {
        let p = self.preview.as_ref()?;
        let rgb = if p.digits.is_empty() {
            p.choice.hex()
        } else {
            format!("{:_<6}", p.digits)
        };
        if p.page != 0 {
            let mut label = p.tuning.label(p.page, &p.parts);
            if !p.digits.is_empty() {
                label = format!("{}   #{rgb}", CONTROLS[p.page]);
            }
            let hint = if self.save_error {
                "Save failed   Enter retry   Esc cancel"
            } else if matches!(p.page, 4 | 5) {
                "Arrows or hex   Tab next   Backspace reset   Enter save"
            } else {
                "Left/right change   [ ] part   Backspace reset   Enter save"
            };
            return Some((label, hint.into()));
        }
        let surface = FINISHES[p.choice.finish as usize - 1];
        let guide = if self.save_error {
            "Save failed   Enter retry   Esc cancel"
        } else if p.digits.is_empty() {
            "Arrows or hex   Tab parts   Enter save   R reset   Esc cancel"
        } else if p.digits.len() == 6 {
            "Enter apply   Backspace edit   Esc cancel"
        } else {
            "Type six hex digits   Backspace edit   Esc cancel"
        };
        Some((format!("{surface} #{rgb}"), guide.into()))
    }
    pub(crate) fn key(&mut self, code: KeyCode) {
        use KeyCode::*;
        let Some(p) = self.preview.as_mut() else {
            return;
        };
        let i = p.index;
        self.dirty.insert(i);
        match code {
            Tab | BracketLeft | BracketRight if i < PROFILE_COUNT => {
                let count = CONTROLS.len() + p.parts.len();
                p.page = (p.page + if code == BracketLeft { count - 1 } else { 1 }) % count;
                p.digits.clear();
            }
            ArrowLeft | ArrowRight | ArrowDown | ArrowUp if p.page != 0 => {
                let step = if matches!(code, ArrowLeft | ArrowDown) {
                    -1
                } else {
                    1
                };
                p.tuning.adjust(p.page, &p.parts, step);
                p.digits.clear();
            }
            Backspace if p.page != 0 && p.digits.is_empty() => p.tuning.adjust(p.page, &p.parts, 0),
            KeyR if p.page != 0 => {
                p.tuning.adjust(p.page, &p.parts, 0);
                p.digits.clear();
            }
            Escape => self.preview = None,
            KeyR => self.commit(i, None),
            Enter | NumpadEnter if p.digits.is_empty() || p.digits.len() == 6 => {
                let choice = p.choice;
                self.commit(i, Some(choice));
            }
            ArrowLeft | ArrowRight => {
                let n = PAINT_COUNT / FINISHES.len();
                let current = (0..n).find(|&j| PaintChoice::preset(j).rgb == p.choice.rgb);
                let next = if code == ArrowRight {
                    current.map_or(0, |j| (j + 1) % n)
                } else {
                    current.map_or(n - 1, |j| (j + n - 1) % n)
                };
                p.choice.rgb = PaintChoice::preset(next).rgb;
                p.digits.clear();
            }
            ArrowUp | ArrowDown => {
                let n = FINISHES.len() as u8;
                let step = if code == ArrowUp { 1 } else { n - 1 };
                p.choice.finish = 1 + (p.choice.finish - 1 + step) % n;
            }
            Backspace => {
                p.digits.pop();
            }
            _ => {
                let codes = [
                    Digit0, Digit1, Digit2, Digit3, Digit4, Digit5, Digit6, Digit7, Digit8, Digit9,
                    KeyA, KeyB, KeyC, KeyD, KeyE, KeyF,
                ];
                if matches!(p.page, 0 | 4 | 5)
                    && let Some(j) = codes.iter().position(|&c| c == code)
                {
                    if p.digits.len() == 6 {
                        p.digits.clear();
                    }
                    p.digits.push(b"0123456789ABCDEF"[j] as char);
                    if p.digits.len() == 6 {
                        if p.page == 0 {
                            p.choice.rgb = eo_agents::hex_packed(&p.digits);
                        } else {
                            p.tuning.hex(p.page, p.digits.clone());
                        }
                    }
                }
            }
        }
    }
}

impl PlayerVisual {
    pub(crate) fn with_paint(game: &crate::game_lane::GameSwitches) -> Self {
        let mut visual = Self::default();
        if game.vehicle_materials && game.vehicle_paint.is_some() {
            visual.paint.saved.push(game.vehicle_paint);
        }
        visual
    }
    pub(crate) fn interactive_paint(game: &crate::game_lane::GameSwitches) -> Self {
        let mut visual = Self::with_paint(game);
        if game.vehicle_materials {
            if let Some(path) = eo_ui::settings::default_path() {
                visual.paint.garage =
                    Some(Garage::open(path.with_file_name("vehicle-finishes.json")));
            }
        }
        visual
    }
    // Local vehicles are appended. Count same-model cars only, so a different
    // model or a transferred traffic car never changes a garage identity.
    pub(super) fn bind_garage_car(
        &mut self,
        player: &eo_player::Player,
        i: usize,
        workshop: Option<&str>,
    ) {
        let Some(garage) = &self.paint.garage else {
            return;
        };
        if garage.keys.get(i).is_some_and(Option::is_some) {
            return;
        }
        let model = player.vehicles[i].spec.config.model;
        let ordinal = player.vehicles[..i]
            .iter()
            .enumerate()
            .filter(|(j, v)| v.spec.config.model == model && self.override_body(*j).is_none())
            .count();
        self.paint.bind(
            i,
            if let Some(id) = workshop.filter(|_| model.body() == "localCoupe") {
                format!("workshop/{id}/{ordinal}")
            } else {
                format!("garage/{}/{}/{}", model.body(), model as u8, ordinal)
            },
        );
    }
    pub(crate) fn open_paint(
        &mut self,
        player: &eo_player::Player,
        cw: &eo_player::CollisionWorld,
        lib: Option<&eo_agents::library::Library>,
    ) -> bool {
        use eo_player::Mode;
        let pos = player.position(cw);
        let Some((i, v)) = player
            .vehicles
            .iter()
            .enumerate()
            .filter(|(k, v)| match player.mode {
                Mode::Driving(index) => index == *k,
                Mode::OnFoot => pos.distance(v.datum(cw)) <= 4.,
                _ => false,
            })
            .min_by(|(_, a), (_, b)| {
                pos.distance_squared(a.datum(cw))
                    .total_cmp(&pos.distance_squared(b.datum(cw)))
            })
        else {
            return false;
        };
        self.bind_garage_car(player, i, lib.and_then(|l| l.meta.workshop_id.as_deref()));
        let original = self
            .vehicle_overrides
            .get(i)
            .and_then(Option::as_ref)
            .map_or_else(
                || super::workshop_or_factory_paint(v.spec.config.model, lib),
                |(_, color)| color.as_str(),
            );
        self.paint.begin(
            i,
            PaintChoice::parse(original).unwrap_or_else(|_| PaintChoice::preset(0)),
        );
        if let Some(lib) = lib {
            let name = self
                .override_body(i)
                .unwrap_or_else(|| v.spec.config.model.body());
            let slots = eo_agents::automotive::parts(lib, name);
            if let Some(p) = &mut self.paint.preview {
                p.parts = slots;
            }
        }
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use KeyCode::*;
    #[test]
    fn automotive_saved_choices_survive_restart_and_stay_separate() {
        let dir = std::env::temp_dir().join(format!(
            "eo-garage-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        let path = dir.join("vehicle-finishes.json");
        let open = || PaintEditor {
            garage: Some(Garage::open(path.clone())),
            ..Default::default()
        };
        let ruby = PaintChoice::preset(0);
        let mut editor = open();
        for (i, id) in ["garage/localCoupe/255/0", "garage/localCoupe/255/1"]
            .iter()
            .enumerate()
        {
            editor.bind(i, id.to_string());
            editor.begin(i, ruby);
            for code in [ArrowDown, Digit0, KeyA, KeyB, KeyC, Digit0, Digit1] {
                editor.key(code);
            }
            if i == 1 {
                editor.key(ArrowRight);
                editor.key(ArrowUp);
            }
            editor.key(Enter);
        }
        let mut other = open();
        other.bind(0, "garage/localCoupe/255/1".into());
        other.bind(1, "garage/localCoupe/255/0".into());
        assert_eq!(other.get(1).unwrap().hex(), "0ABC01");
        assert_eq!(other.get(1).unwrap().finish, 4);
        assert_eq!(other.get(0), Some(ruby));
        other.begin(1, ruby);
        other.key(ArrowLeft);
        other.key(Escape);
        other.begin(0, ruby);
        other.key(KeyR);
        let mut after = open();
        after.bind(0, "garage/localCoupe/255/0".into());
        after.bind(1, "garage/localCoupe/255/1".into());
        assert_eq!(after.get(0), editor.get(0));
        assert_eq!(after.get(1), None);
        // Reject an unreadable existing save rather than silently losing another car.
        std::fs::write(&path, b"{broken").unwrap();
        after.begin(1, ruby);
        after.key(Enter);
        assert!(after.save_error && after.active());
        assert_eq!(std::fs::read(&path).unwrap(), b"{broken");
        std::fs::remove_file(path).unwrap();
        std::fs::remove_dir(dir).unwrap();
    }

    #[test]
    fn automotive_part_tuning_persists_and_cancels() {
        let path = std::env::temp_dir().join(format!("eo-car-tuning-{}.json", std::process::id()));
        let open = || {
            let mut e = PaintEditor {
                garage: Some(Garage::open(path.clone())),
                ..Default::default()
            };
            e.bind(0, "workshop/test/0".into());
            e.begin(0, PaintChoice::preset(0));
            e.preview.as_mut().unwrap().parts = vec![
                eo_agents::automotive::SLOTS
                    .iter()
                    .position(|s| s.0 == "VehicleLeather")
                    .unwrap(),
            ];
            e
        };
        let mut e = open();
        for k in [
            Tab, ArrowRight, Tab, Tab, Tab, Digit0, Digit4, Digit6, KeyA, Digit0, Digit5, Tab,
            ArrowRight, Tab, Tab, Tab, Tab, ArrowLeft,
        ] {
            e.key(k);
        }
        let expected = e.adjustments(0).unwrap().clone();
        let rows = expected.profile(1);
        assert_eq!(rows[0].params[0], 1.05);
        assert_eq!(rows[0].base[3], 1.);
        assert_eq!(rows[0].emissive[3], 1.);
        assert!(rows.iter().any(|m| m.params[3] == -5.));
        e.key(Enter);
        let mut reload = open();
        assert_eq!(reload.adjustments(0), Some(&expected));
        reload.key(Tab);
        reload.key(ArrowRight);
        reload.key(Escape);
        assert_eq!(reload.adjustments(0), Some(&expected));
        let mut agent = eo_agents::GpuAgent {
            clip: 0x008022af,
            ..Default::default()
        };
        reload.apply_vehicle(0, &mut agent);
        assert_eq!(agent.clip, ((PROFILE_START as u32) << 24) | 0x008022af);
        std::fs::remove_file(path).unwrap();
    }
    #[test]
    fn automotive_editor_preview_cancel_apply_and_reset() {
        let mut e = PaintEditor::default();
        let initial = PaintChoice::preset(0);
        e.begin(2, initial);
        e.key(ArrowLeft);
        assert_eq!(e.get(2), Some(PaintChoice::preset(11)));
        e.key(Escape);
        assert_eq!(e.get(2), None);
        e.begin(2, initial);
        for k in [ArrowUp, Digit0, KeyF, KeyA, Enter] {
            e.key(k);
        }
        assert!(e.active());
        assert_eq!(e.get(2).unwrap().rgb, initial.rgb);
        for k in [Digit3, KeyD, Digit2, Backspace, Digit1, Enter] {
            e.key(k);
        }
        assert!(!e.active());
        assert_eq!(e.get(2).unwrap().hex(), "0FA3D1");
        assert_eq!(e.get(2).unwrap().finish, 2);
        assert_eq!(e.get(0), None);
        e.begin(2, initial);
        e.key(ArrowRight);
        e.key(Escape);
        assert_eq!(e.get(2).unwrap().hex(), "0FA3D1");
        e.begin(2, initial);
        e.key(KeyR);
        assert_eq!(e.get(2), None);
    }
    #[test]
    fn automotive_switch_disables_paint_and_assignments() {
        let mut game = crate::game_lane::GameSwitches::default();
        assert!(!game.vehicle_materials);
        game.take("--vehicle-instance", Some("VehicleSeatFabric=seat-sand"))
            .unwrap();
        game.take("--vehicle-paint", Some("pearl-snow")).unwrap();
        assert_eq!(
            PlayerVisual::with_paint(&game).paint.get(0).unwrap().finish,
            3
        );
        game.take("--no-vehicle-materials", None).unwrap();
        assert!(!game.vehicle_materials);
        assert!(PlayerVisual::with_paint(&game).paint.get(0).is_none());
    }
    #[test]
    fn automotive_reset_clears_garage_key_for_rebound_vehicle() {
        let path = std::env::temp_dir().join(format!("eo-paint-reset-{}.json", std::process::id()));
        let _ = std::fs::remove_file(&path);
        let mut e = PaintEditor {
            garage: Some(Garage::open(path.clone())),
            ..Default::default()
        };
        let first = PaintChoice::preset(1);
        e.bind(0, "garage/sedan/0/0".into());
        e.begin(0, first);
        e.key(Enter);
        // Overriding slot 0 with another car must clear its garage key so a new
        // save does not overwrite the previous car's saved finish.
        e.reset(0);
        assert_eq!(e.garage.as_ref().unwrap().keys[0], None);
        e.bind(0, "garage/compactHatch/1/0".into());
        let second = PaintChoice::preset(4);
        e.begin(0, second);
        e.key(Enter);
        let mut reload = PaintEditor {
            garage: Some(Garage::open(path.clone())),
            ..Default::default()
        };
        reload.bind(0, "garage/sedan/0/0".into());
        reload.bind(1, "garage/compactHatch/1/0".into());
        assert_eq!(reload.get(0), Some(first));
        assert_eq!(reload.get(1), Some(second));
        let _ = std::fs::remove_file(&path);
    }
}
