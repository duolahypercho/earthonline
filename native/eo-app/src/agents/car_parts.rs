//! A car's parts in the finishes chosen by hand: `vehicle.<body>.parts.<role>` for every car of
//! a body and `object.<id>.parts.<role>` for one placed car, which wins. A car with such a
//! choice draws from a profile of its own at the end of the material buffer, as a car tuned in
//! the garage does (the top byte of its clip says which); the choices are put on the list as it
//! goes to the renderer. Without a choice nothing is copied or written.

use eo_agents::GpuAgent;
use eo_agents::automotive::choose::{Choice, PAINT, body_parts};
use eo_agents::automotive::{PROFILE_COUNT, PROFILE_START, PaintChoice, Profile, find};
use eo_agents::library::Library;
use std::collections::BTreeMap;
use std::sync::{Mutex, MutexGuard};

/// The choices of one car or body, by slot.
pub(crate) type Choices = BTreeMap<usize, Choice>;

/// The profiles kept for choices: the last of the buffer's, so the garage's cars (the first,
/// by their number) never meet them.
const LOOKS: usize = 128;

/// The clip's top byte of look `n`.
fn code(n: usize) -> u32 {
    (PROFILE_COUNT - 1 - n + PROFILE_START) as u32
}

/// The look a clip's top byte names, if it is one of ours.
fn look_of(code: u32) -> Option<usize> {
    (PROFILE_COUNT - 1 + PROFILE_START).checked_sub(code as usize).filter(|&n| n < LOOKS)
}

/// By vehicle asset: the slots of an imported file's part names.
static PART_NAMES: Mutex<BTreeMap<String, BTreeMap<String, usize>>> = Mutex::new(BTreeMap::new());

pub(crate) fn name_parts(asset: &str, parts: BTreeMap<String, usize>) {
    PART_NAMES.lock().unwrap_or_else(|e| e.into_inner()).insert(asset.to_owned(), parts);
}

pub(crate) fn part_names() -> BTreeMap<String, BTreeMap<String, usize>> {
    PART_NAMES.lock().unwrap_or_else(|e| e.into_inner()).clone()
}

#[derive(Clone, Default, PartialEq)]
struct Look {
    /// Each slot's choice, and the finish it lies on.
    parts: Vec<(usize, Choice, &'static str)>,
    /// The car's coat (1 to 4; 0 as made).
    coat: u8,
    /// (one placed car) its paint is its own choice.
    painted: bool,
}

impl Look {
    fn profile(&self) -> Profile {
        let mut rows: Profile = [Default::default(); eo_agents::automotive::PROFILE_ROWS];
        // the factory's controls (agents_draw.wgsl `ag_vehicle_instance`)
        rows[0].flags = self.coat.into();
        rows[0].params = [1.0, 1.0, 0.65, 0.12];
        rows[0].thin_absorption = 0.38;
        rows[0].rough_flatten = 1.0;
        for &(slot, choice, on) in &self.parts {
            if let Some(m) = choice.row(slot, on) {
                rows[slot + 1] = m;
            }
        }
        rows
    }
}

#[derive(Default)]
pub(crate) struct Looks {
    bodies: BTreeMap<String, Choices>,
    /// A look and when it was last asked for.
    table: Vec<(Look, u64)>,
    /// The looks whose rows are not on the GPU yet.
    dirty: std::collections::BTreeSet<usize>,
    clock: u64,
    /// Changes with every body choice.
    revision: u64,
}

impl Looks {
    /// The clip's top byte that draws `look`, kept for as long as it is asked for.
    fn intern(&mut self, look: Look) -> u32 {
        self.clock += 1;
        let n = match self.table.iter().position(|(l, _)| *l == look) {
            Some(n) => n,
            None => {
                let n = if self.table.len() < LOOKS {
                    self.table.push(Default::default());
                    self.table.len() - 1
                } else {
                    // the one not asked for the longest
                    (0..LOOKS).min_by_key(|&n| self.table[n].1).unwrap_or_default()
                };
                self.table[n].0 = look;
                self.dirty.insert(n);
                n
            }
        };
        self.table[n].1 = self.clock;
        code(n)
    }

    /// One placed car's own choices: what its instance carries until the list is dressed.
    pub fn car(&mut self, choices: &Choices, coat: u8) -> u32 {
        let parts = choices.iter().filter(|(s, _)| **s != PAINT).map(|(&s, &c)| (s, c, eo_agents::automotive::SLOTS[s].1)).collect();
        self.intern(Look { parts, coat, painted: choices.contains_key(&PAINT) })
    }

    pub fn set_body(&mut self, body: &str, slot: usize, choice: Option<Choice>) {
        match choice {
            Some(c) => {
                self.bodies.entry(body.to_owned()).or_default().insert(slot, c);
            }
            None => {
                if let Some(of) = self.bodies.get_mut(body) {
                    of.remove(&slot);
                    if of.is_empty() {
                        self.bodies.remove(body);
                    }
                }
            }
        }
        self.revision += 1;
    }
}

pub(crate) fn looks() -> MutexGuard<'static, Looks> {
    static LOOKS_NOW: Mutex<Option<&'static Mutex<Looks>>> = Mutex::new(None);
    let mut at = LOOKS_NOW.lock().unwrap_or_else(|e| e.into_inner());
    let shared: &'static Mutex<Looks> = at.get_or_insert_with(|| Box::leak(Box::default()));
    shared.lock().unwrap_or_else(|e| e.into_inner())
}

/// Paint `a` as a paint choice says: the colour, the coat, or a paint's both.
pub(crate) fn paint(a: &mut GpuAgent, c: Choice) {
    let preset = c.finish.and_then(find);
    let rgb = c.rgb.map(|v| v.swap_bytes() >> 8).or_else(|| preset.map(|p| eo_agents::hex_packed(p.color)));
    let coat = preset.map(|p| p.detail).unwrap_or((a.clip >> 24) as u8);
    PaintChoice { rgb: rgb.unwrap_or(a.color), finish: coat }.apply(a);
}

/// What `dress` keeps of a library.
#[derive(Default)]
struct OfLibrary {
    /// The library it was read from, and the live finishes' revision.
    stamp: (usize, u64),
    /// By model: the body's name.
    bodies: Vec<Option<String>>,
    /// By body: what each role is finished in.
    parts: BTreeMap<String, BTreeMap<usize, &'static str>>,
}

#[derive(Default)]
pub(crate) struct CarParts {
    of: OfLibrary,
    drawn: Vec<GpuAgent>,
    seen_parts: bool,
}

impl CarParts {
    /// The rows of every look go to a new renderer's buffer.
    pub fn renew(&mut self) {
        self.of = Default::default();
    }

    /// `list` with the chosen finishes, or None when no choice reaches it; the profiles to
    /// write are given to `upload`.
    pub fn dress(&mut self, list: &[GpuAgent], lib: &Library, mut upload: impl FnMut(usize, &Profile)) -> Option<&[GpuAgent]> {
        let mut looks = looks();
        if looks.bodies.is_empty() && looks.table.is_empty() {
            return None;
        }
        let stamp = (std::ptr::from_ref(lib) as usize, eo_assets::material_live::store().revision());
        if self.of.stamp != stamp {
            let mut bodies = vec![None; lib.models.len()];
            for (name, &m) in &lib.meta.vehicle_models {
                if let Some(at) = bodies.get_mut(m as usize) {
                    *at = Some(name.clone());
                }
            }
            self.of = OfLibrary { stamp, bodies, parts: body_parts(lib) };
            looks.dirty = (0..looks.table.len()).collect();
        }
        self.seen_parts = false;
        self.drawn.clear();
        for a in list {
            let mut a = *a;
            if let Some(Some(body)) = self.of.bodies.get(a.model as usize) {
                self.seen_parts |= dress_one(&mut looks, &mut a, body, self.of.parts.get(body));
            }
            self.drawn.push(a);
        }
        for n in std::mem::take(&mut looks.dirty) {
            upload(PROFILE_COUNT - 1 - n, &looks.table[n].0.profile());
        }
        self.seen_parts.then_some(self.drawn.as_slice())
    }
}

/// Put the choices for `body` on one car, its own over the body's. False: left as it was.
fn dress_one(looks: &mut Looks, a: &mut GpuAgent, body: &str, detected: Option<&BTreeMap<usize, &'static str>>) -> bool {
    let code = a.clip >> 24;
    let own = look_of(code).and_then(|n| looks.table.get(n)).map(|l| l.0.clone());
    // a car tuned in the garage keeps what its owner saved
    if own.is_none() && code as usize >= PROFILE_START {
        return false;
    }
    let body_choices = looks.bodies.get(body);
    if own.is_none() && body_choices.is_none() {
        return false;
    }
    let mut choices: Choices = body_choices.cloned().unwrap_or_default();
    let body_paint = choices.remove(&PAINT);
    let coat = own.as_ref().map(|l| l.coat);
    for (slot, c, _) in own.iter().flat_map(|l| &l.parts) {
        choices.insert(*slot, *c);
    }
    if let Some(coat) = coat {
        a.clip = (a.clip & 0x00ff_ffff) | (u32::from(coat) << 24);
    }
    // (a placed car's own paint is already on it, and wins)
    if let Some(c) = body_paint.filter(|_| own.as_ref().is_none_or(|l| !l.painted)) {
        paint(a, c);
    }
    let parts: Vec<_> = choices
        .into_iter()
        .filter_map(|(slot, c)| Some((slot, c, *detected?.get(&slot)?)))
        .collect();
    if !parts.is_empty() {
        let coat = ((a.clip >> 24) as u8).clamp(1, 4);
        a.clip = (a.clip & 0x00ff_ffff) | (looks.intern(Look { parts, coat, painted: false }) << 24);
    }
    true
}

#[cfg(test)]
mod tests {
    use super::*;
    use eo_agents::automotive::choose::role;

    fn chosen(slot: usize, text: &str) -> Choices {
        Choices::from([(slot, Choice::parse(slot, text).unwrap())])
    }

    fn car() -> GpuAgent {
        GpuAgent { color: 0xff33_2211, clip: 0x0012_ab34, ..Default::default() }
    }

    #[test]
    fn a_car_takes_its_bodys_choices_and_its_own_win() {
        let seat = role("VehicleLeather").unwrap();
        let dash = role("VehicleInterior").unwrap();
        let detected = BTreeMap::from([(seat, "leather"), (dash, "dash")]);
        let mut looks = Looks::default();
        let mut a = car();
        assert!(!dress_one(&mut looks, &mut a, "sedan", Some(&detected)), "no choice");
        assert_eq!(a.clip, car().clip);

        looks.set_body("sedan", seat, Some(Choice::parse(seat, "tan-leather").unwrap()));
        looks.set_body("sedan", PAINT, Some(Choice::parse(PAINT, "#205087").unwrap()));
        assert!(dress_one(&mut looks, &mut a, "sedan", Some(&detected)));
        assert_eq!((a.color, a.clip & 0x00ff_ffff), (0xff87_5020, 0x0012_ab34), "the paint, and the panels as they were");
        let n = look_of(a.clip >> 24).unwrap();
        assert_eq!(looks.table[n].0.parts, [(seat, Choice::parse(seat, "tan-leather").unwrap(), "leather")]);
        assert_eq!(looks.table[n].0.profile()[0].flags, 1);
        assert!(looks.table[n].0.profile()[seat + 1].params[3] < 0.0, "the shader takes the row");

        let mut own = car();
        own.clip |= looks.car(&chosen(seat, "ivory-leather"), 4) << 24;
        assert!(dress_one(&mut looks, &mut own, "sedan", Some(&detected)));
        let l = &looks.table[look_of(own.clip >> 24).unwrap()].0;
        assert_eq!((l.parts[0].1.finish, l.coat), (Some("ivory-leather"), 4));
        assert_eq!(own.color, 0xff87_5020, "the body's paint, where the car chose none of its own");
        let mut painted = car();
        painted.clip |= looks.car(&chosen(PAINT, "#ff0000"), 2) << 24;
        assert!(dress_one(&mut looks, &mut painted, "sedan", Some(&detected)));
        assert_eq!(painted.color, car().color, "its own paint wins");

        let mut tuned = car();
        tuned.clip |= (PROFILE_START as u32) << 24;
        assert!(!dress_one(&mut looks, &mut tuned, "sedan", Some(&detected)));
        looks.set_body("sedan", seat, None);
        looks.set_body("sedan", PAINT, None);
        let mut b = car();
        assert!(!dress_one(&mut looks, &mut b, "sedan", Some(&detected)));
    }

    #[test]
    fn looks_are_shared_and_the_oldest_makes_room() {
        let seat = role("VehicleLeather").unwrap();
        let mut looks = Looks::default();
        let first = looks.car(&chosen(seat, "#000000"), 1);
        assert_eq!((first, looks.car(&chosen(seat, "#000000"), 1)), (255, 255));
        for i in 1..LOOKS {
            looks.car(&chosen(seat, &format!("#{i:06x}")), 1);
        }
        assert_eq!(looks.table.len(), LOOKS);
        looks.car(&chosen(seat, "#000000"), 1);
        let new = looks.car(&chosen(seat, "#ffffff"), 1);
        assert_eq!(new, code(1), "the first stays, being asked for");
        assert_eq!(look_of(code(LOOKS - 1)), Some(LOOKS - 1));
        assert_eq!(look_of(code(LOOKS)), None);
    }
}
