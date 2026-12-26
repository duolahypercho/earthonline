//! Paint edits of the running game: the colour and finish every car of a body is drawn in, whoever
//! drives it and wherever it is parked. They are the live settings `car/body.color` and
//! `car/body.finish` (eo-data `scoped`), set for one body, a city or the world. The edit is made on
//! the list as it goes to the renderer, so the raster, the reflections and the shadows agree
//! and a car has its own paint back when the edit is undone. Without an edit nothing is copied.

use crate::scoped_settings::{in_city, store};
use eo_agents::GpuAgent;
use eo_agents::automotive::{FINISHES, PROFILE_START, PaintChoice};
use eo_agents::catalog::AgentsJs;
use eo_agents::library::Library;
use eo_assets::material_live::{LiveRecords, scoped_revision};
use eo_assets::material_record::Value;
use eo_data::scoped::Here;
use std::collections::BTreeMap;

/// The settings' record.
const RECORD: &str = "car/body";
/// A body's asset, as every drawn thing's: `vehicle/<body>`.
const ASSET: &str = "vehicle/";

/// What an edit changes; None keeps the car's own.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
struct Paint {
    /// sRGB, packed as `GpuAgent::color`.
    rgb: Option<u32>,
    /// A place in `FINISHES`, from 1.
    finish: Option<u8>,
}

/// The finish `name` is (`metallic`), as `GpuAgent::clip` carries it.
pub(crate) fn finish(name: &str) -> Option<u8> {
    FINISHES.iter().position(|f| f.eq_ignore_ascii_case(name)).map(|i| i as u8 + 1)
}

/// The edits by model index, made again when an edit or the library changes.
#[derive(Default)]
pub(super) struct LivePaint {
    made: (u64, usize),
    by_model: Vec<Option<Paint>>,
    drawn: Vec<GpuAgent>,
}

impl LivePaint {
    /// The cars drawn from here take the settings.
    pub fn new() -> Self {
        match store() {
            Ok(mut s) => s.set_drawn(RECORD),
            Err(e) => eprintln!("live paint: {e:#}"),
        }
        Self::default()
    }

    /// `list` in the edited paint, or None when no edit reaches a model.
    pub fn repaint(&mut self, list: &[GpuAgent], lib: &Library) -> Option<&[GpuAgent]> {
        let revision = scoped_revision();
        if revision == 0 {
            return None;
        }
        if self.made != (revision, lib.models.len()) {
            self.made = (revision, lib.models.len());
            let made = store().and_then(|s| by_model(&s, &lib.meta.vehicle_models, lib.models.len()));
            self.by_model = made.inspect_err(|e| eprintln!("live paint: {e:#}")).unwrap_or_default();
            // one colour all over: no paint scheme's number in it (`--bus-livery`)
            for (p, m) in self.by_model.iter_mut().zip(&lib.models) {
                if let Some(Paint { rgb: Some(c), .. }) = p && eo_agents::bus_livery::first_row(m).is_some() {
                    *c = eo_agents::bus_livery::encode(*c, 0);
                }
            }
            let reached = self.by_model.iter().flatten().count();
            eprintln!("live paint: {reached} bodies repainted, {} pipelines built since launch", eo_render::pipeline_threads::built());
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

fn by_model(s: &LiveRecords, models: &BTreeMap<String, u32>, n: usize) -> anyhow::Result<Vec<Option<Paint>>> {
    let liveries = AgentsJs::load().map(|js| js.specs).unwrap_or_default();
    let mut out = vec![None; n];
    let city = in_city(s);
    for (body, &model) in models {
        let asset = format!("{ASSET}{body}");
        let here = Here { asset: Some(&asset), ..city };
        let livery = liveries.get(body).is_some_and(|s| s.paint_set == "livery");
        let set = |field: &str| -> anyhow::Result<Option<String>> {
            let got = s.resolve(&format!("{RECORD}.{field}"), &here, &Value::Own)?;
            // a livery is given up only for the body by name
            let named = got.from.is_some_and(|f| f.starts_with("asset/"));
            Ok(match got.value {
                Value::Text(t) if named || !livery => Some(t),
                _ => None,
            })
        };
        let p = Paint {
            rgb: set("color")?.map(|c| eo_agents::hex_packed(c.trim_start_matches('#')) & 0x00ff_ffff),
            finish: set("finish")?.and_then(|f| finish(&f)),
        };
        if let Some(slot) = out.get_mut(model as usize).filter(|_| p != Paint::default()) {
            *slot = Some(p);
        }
    }
    Ok(out)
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
        let mut s = LiveRecords::default();
        s.add_settings().unwrap();
        let mut by = |at: &str| {
            s.set_layer(eo_data::scoped::Layer { at: serde_json::from_str(at).unwrap(), ..Default::default() }).unwrap();
            by_model(&s, &models(), 5).unwrap()
        };
        let p = |rgb, finish| Some(Paint { rgb, finish });
        let got = by(r##"{"world": {"car/body.finish": "metallic"}, "asset/vehicle/coupe": {"car/body.color": "#332211"}}"##);
        assert_eq!(got, [None, p(None, Some(1)), None, p(Some(0x112233), Some(1)), None], "a bus keeps its livery");
        let got = by(r#"{"city/sf": {"car/body.finish": "satin"}, "asset/vehicle/cityBus": {"car/body.finish": "satin"}}"#);
        assert_eq!(got[1..4], [p(None, Some(4)); 3], "unless it is named");
        assert_eq!(by(r#"{"city/porto": {"car/body.finish": "satin"}}"#), [None; 5], "another city's cars");
        let choices = s.setting("car/body.finish").unwrap().1.choices.clone();
        assert_eq!(choices.iter().map(|c| finish(c)).collect::<Vec<_>>(), (1..=FINISHES.len() as u8).map(Some).collect::<Vec<_>>(), "every finish the shader has");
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
