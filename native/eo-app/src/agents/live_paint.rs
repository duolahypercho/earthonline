//! Paint edits of the running game (live editor, `paint.<body>`): the colour and finish every
//! car of a body is drawn in, whoever drives it and wherever it is parked. The edit is made on
//! the list as it goes to the renderer, so the raster, the reflections and the shadows agree
//! and a car has its own paint back when the edit is undone. Without an edit nothing is copied.

use eo_agents::GpuAgent;
use eo_agents::automotive::{FINISHES, PROFILE_START, PaintChoice};
use eo_agents::catalog::AgentsJs;
use eo_agents::library::Library;
use std::collections::BTreeMap;
use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering};

/// The name of an edit to every body that is not in a livery (buses, taxis, police).
pub(crate) const ALL: &str = "all";

/// What an edit changes; None keeps the car's own.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(crate) struct Paint {
    /// sRGB, packed as `GpuAgent::color`.
    pub rgb: Option<u32>,
    /// A place in `FINISHES`, from 1.
    pub finish: Option<u8>,
}

static EDITS: Mutex<BTreeMap<String, Paint>> = Mutex::new(BTreeMap::new());
static REVISION: AtomicU64 = AtomicU64::new(0);

/// The finish `name` is (`metallic`), as `GpuAgent::clip` carries it.
pub(crate) fn finish(name: &str) -> Option<u8> {
    FINISHES.iter().position(|f| f.eq_ignore_ascii_case(name)).map(|i| i as u8 + 1)
}

/// `body`'s paint from now on; None: each car's own.
pub(crate) fn set(body: &str, paint: Option<Paint>) {
    let mut edits = EDITS.lock().unwrap();
    match paint {
        Some(p) => drop(edits.insert(body.to_owned(), p)),
        None => drop(edits.remove(body)),
    }
    REVISION.fetch_add(1, Ordering::Release);
}

/// The edits by model index, made again when an edit or the library changes.
#[derive(Default)]
pub(super) struct LivePaint {
    made: (u64, usize),
    by_model: Vec<Option<Paint>>,
    drawn: Vec<GpuAgent>,
}

impl LivePaint {
    /// `list` in the edited paint, or None when no edit reaches a model.
    pub fn repaint(&mut self, list: &[GpuAgent], lib: &Library) -> Option<&[GpuAgent]> {
        let revision = REVISION.load(Ordering::Acquire);
        if revision == 0 {
            return None;
        }
        if self.made != (revision, lib.models.len()) {
            self.made = (revision, lib.models.len());
            self.by_model = by_model(&EDITS.lock().unwrap(), &lib.meta.vehicle_models, lib.models.len());
        }
        if self.by_model.iter().all(Option::is_none) {
            return None;
        }
        self.drawn.clear();
        self.drawn.extend(list.iter().map(|a| match self.by_model.get(a.model as usize) {
            Some(Some(p)) => painted(*a, *p),
            _ => *a,
        }));
        Some(&self.drawn)
    }
}

fn by_model(edits: &BTreeMap<String, Paint>, models: &BTreeMap<String, u32>, n: usize) -> Vec<Option<Paint>> {
    let mut out = vec![None; n];
    if let Some(all) = edits.get(ALL) {
        let liveries = AgentsJs::load().map(|js| js.specs).unwrap_or_default();
        for (body, &model) in models {
            if liveries.get(body).is_none_or(|s| s.paint_set != "livery") {
                out[model as usize] = Some(*all);
            }
        }
    }
    // A body's own edit wins, value by value.
    for (body, p) in edits {
        if let Some(&model) = models.get(body) {
            let under = out[model as usize].unwrap_or_default();
            out[model as usize] = Some(Paint { rgb: p.rgb.or(under.rgb), finish: p.finish.or(under.finish) });
        }
    }
    out
}

fn painted(mut a: GpuAgent, p: Paint) -> GpuAgent {
    let code = a.clip >> 24;
    if code as usize >= PROFILE_START {
        return a; // tuned in the garage: its paint is one of its parts
    }
    let choice = PaintChoice { rgb: p.rgb.unwrap_or(a.color), finish: p.finish.unwrap_or(code as u8) };
    choice.apply(&mut a);
    a
}

#[cfg(test)]
mod tests {
    use super::*;

    fn models() -> BTreeMap<String, u32> {
        ["sedan", "cityBus", "coupe"].iter().enumerate().map(|(i, n)| (n.to_string(), i as u32 + 1)).collect()
    }

    #[test]
    fn live_paint_reaches_every_car_but_the_liveries_and_a_body_wins_over_all() {
        let edits = BTreeMap::from([
            (ALL.to_owned(), Paint { rgb: None, finish: finish("metallic") }),
            ("coupe".to_owned(), Paint { rgb: Some(0x112233), finish: None }),
        ]);
        let by = by_model(&edits, &models(), 5);
        assert_eq!(by[1], Some(Paint { rgb: None, finish: Some(1) }));
        assert_eq!(by[2], None, "a bus keeps its livery");
        assert_eq!(by[3], Some(Paint { rgb: Some(0x112233), finish: Some(1) }));
        assert!(by[0].is_none() && by[4].is_none());
        let bus = BTreeMap::from([("cityBus".to_owned(), Paint { rgb: None, finish: Some(4) })]);
        assert_eq!(by_model(&bus, &models(), 5)[2], Some(Paint { rgb: None, finish: Some(4) }), "unless it is named");
    }

    #[test]
    fn live_paint_keeps_what_it_does_not_name() {
        let car = GpuAgent { color: 0xff33_2211, clip: 0x0080_22af, ..Default::default() };
        let a = painted(car, Paint { rgb: None, finish: finish("Satin") });
        assert_eq!((a.color, a.clip), (car.color, 0x0480_22af));
        let a = painted(car, Paint { rgb: Some(0x00aa_bbcc), finish: None });
        assert_eq!((a.color, a.clip), (0xffaa_bbcc, car.clip));
        let tuned = GpuAgent { clip: (PROFILE_START as u32) << 24, ..car };
        assert_eq!(painted(tuned, Paint { rgb: Some(0), finish: Some(1) }).color, tuned.color);
        assert_eq!(finish("chrome"), None);
    }
}
