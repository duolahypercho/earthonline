//! (`--bus-livery`) The city buses in their paint schemes (eo-agents `bus_livery`): the launch's
//! choice, and the live settings `car/bus` over it (eo-data `scoped`), set for the bus, a city
//! or the world. As the paint edits beside it (live_paint.rs) this works on the list on its way
//! to the renderer, so every pass agrees and an undone edit gives the first paint back: a
//! scheme and a base are the bus's own colour, the other colours the schemes' rows on the GPU.

use crate::scoped_settings::{in_city, store};
use eo_agents::bus_livery::{Choice, chosen, decode, default_color, dressed, first_row, table};
use eo_agents::library::Library;
use eo_agents::{AgentMaterial, GpuAgent};
use eo_assets::material_live::{LiveRecords, scoped_revision};
use eo_assets::material_record::Value;
use eo_data::scoped::Here;

const RECORD: &str = "car/bus";

/// What the buses of one model wear.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Bus {
    model: u32,
    /// Its schemes' first row in the library's materials.
    row: u32,
    choice: Choice,
    base: Option<u32>,
    /// The colours a to d in place of the schemes'.
    colors: [Option<u32>; 4],
}

/// The buses' paint, made again when an edit or the library changes.
#[derive(Default)]
pub(super) struct BusLivery {
    made: Option<(u64, usize)>,
    buses: Vec<Bus>,
    drawn: Vec<GpuAgent>,
}

impl BusLivery {
    /// `list` with its buses in their schemes, or None when none changes; `put` writes a model's
    /// rows where the shader reads them.
    pub fn dress(&mut self, list: &[GpuAgent], lib: &Library, mut put: impl FnMut(u32, &[AgentMaterial])) -> Option<&[GpuAgent]> {
        let launch = chosen()?;
        let made = (scoped_revision(), std::ptr::from_ref(lib) as usize);
        if self.made != Some(made) {
            self.made = Some(made);
            let buses = store().and_then(|mut s| {
                let buses = buses(&s, lib, launch)?;
                if !buses.is_empty() {
                    s.set_drawn(RECORD);
                }
                Ok(buses)
            });
            self.buses = buses.inspect_err(|e| eprintln!("bus livery: {e:#}")).unwrap_or_default();
            for b in &self.buses {
                put(b.row, &table(&b.colors));
            }
        }
        let paint = |a: &GpuAgent| self.buses.iter().find(|b| b.model == a.model).map_or(a.color, |b| dressed(a.color, a.clip >> 24 != 0, b.choice, b.base));
        if list.iter().all(|a| paint(a) == a.color) {
            return None;
        }
        let drawn = list.iter().map(|a| GpuAgent { color: paint(a), ..*a }).collect();
        self.drawn = drawn;
        Some(&self.drawn)
    }
}

/// (captures that upload a list of their own) `a` as the launch dresses it.
pub(crate) fn launched(a: &mut GpuAgent, lib: &Library) {
    if let Some(choice) = chosen().filter(|_| first_row(&lib.models[a.model as usize]).is_some()) {
        a.color = dressed(a.color, a.clip >> 24 != 0, choice, None);
    }
}

/// The scheme and base the buses of `model` wear, from the entry `dress` reads (`buses`): the
/// live settings over the launch's choice.
fn wears(s: Option<&LiveRecords>, lib: &Library, model: u32, launch: Choice) -> (Choice, Option<u32>) {
    let all = s.and_then(|s| buses(s, lib, launch).ok()).unwrap_or_default();
    all.iter().find(|b| b.model == model).map_or((launch, None), |b| (b.choice, b.base))
}

/// The colour the player's `body` has as built, if it carries schemes.
pub(super) fn as_built(lib: &Library, body: &str) -> Option<u32> {
    let model = lib.model(body)?;
    first_row(&lib.models[model as usize])?;
    let (choice, base) = wears(store().ok().as_deref(), lib, model, chosen()?);
    Some(dressed(default_color(), false, choice, base))
}

/// The player's own bus before its garage paint: one `built` for the player wears the launch's
/// scheme, one taken from the street its own. The scheme's number, if it carries them.
pub(super) fn players(c: &mut GpuAgent, lib: &Library, built: bool) -> Option<u8> {
    first_row(&lib.models[c.model as usize])?;
    let (choice, _) = wears(store().ok().as_deref(), lib, c.model, chosen()?);
    if built {
        c.color = default_color();
    }
    Some(decode(dressed(c.color, false, choice, None)))
}

fn buses(s: &LiveRecords, lib: &Library, launch: Choice) -> anyhow::Result<Vec<Bus>> {
    let city = in_city(s);
    let mut out = vec![];
    for (body, &model) in &lib.meta.vehicle_models {
        let Some(row) = lib.models.get(model as usize).and_then(first_row) else { continue };
        let asset = format!("vehicle/{body}");
        let here = Here { asset: Some(&asset), ..city };
        let set = |field: &str| -> anyhow::Result<Option<String>> {
            Ok(match s.resolve(&format!("{RECORD}.{field}"), &here, &Value::Own)?.value {
                Value::Text(t) => Some(t),
                _ => None,
            })
        };
        let color = |key: &str| -> anyhow::Result<Option<u32>> { Ok(set(key)?.map(|c| eo_agents::hex_packed(&c) & 0x00ff_ffff)) };
        let choice = set("livery")?.map(|name| Choice::named(&name)).transpose()?.unwrap_or(launch);
        out.push(Bus { model, row, choice, base: color("base")?, colors: [color("a")?, color("b")?, color("c")?, color("d")?] });
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use eo_agents::bus_livery::{MIXED, ROWS, TABLE, encode, number, schemes, scheme, set_chosen};
    use eo_agents::{GpuModel, hex_linear, hex_packed};

    /// A library with a car, the older bus and a bus that carries schemes, its table after two rows.
    fn library() -> Library {
        let mut lib = Library { models: vec![GpuModel::default(); 3], materials: vec![Default::default(); 2], ..Default::default() };
        for (i, name) in ["sedan", "schoolBus", "cityBus"].iter().enumerate() {
            lib.meta.vehicle_models.insert(name.to_string(), i as u32);
        }
        lib.models[2].joints = lib.materials.len() as u32 + 1;
        lib.materials.extend(table(&[None; 4]));
        lib
    }

    fn bus(edits: &str, launch: Choice) -> Bus {
        let mut s = LiveRecords::default();
        s.add_settings().unwrap();
        s.set_layer(eo_data::scoped::Layer { at: serde_json::from_str(edits).unwrap(), ..Default::default() }).unwrap();
        let got = buses(&s, &library(), launch).unwrap();
        assert_eq!(got.len(), 1, "only the body with schemes");
        got[0]
    }

    #[test]
    fn bus_livery_edits_reach_the_bus_and_its_rows() {
        let plain = bus("{}", Choice::Mixed);
        assert_eq!(plain, Bus { model: 2, row: 2, choice: Choice::Mixed, base: None, colors: [None; 4] });
        let wings = Choice::One(number("wings").unwrap());
        let b = bus(r##"{"world": {"car/bus.livery": "wings", "car/bus.d": "#010203"}, "asset/vehicle/cityBus": {"car/bus.a": "#205087", "car/bus.base": "#112233"}}"##, Choice::Mixed);
        assert_eq!((b.choice, b.base), (wings, Some(0x0033_2211)));
        assert_eq!(b.colors, [Some(hex_packed("#205087") & 0x00ff_ffff), None, None, Some(0x0003_0201)]);
        assert_eq!(bus(r#"{"asset/vehicle/sedan": {"car/bus.livery": "wings"}}"#, Choice::Mixed), plain, "another body's edit");
        assert_eq!(bus(r#"{"city/sf": {"car/bus.livery": "mixed"}}"#, wings).choice, Choice::Mixed, "over the launch");
        // the player's bus and the garage's colour read the same entry
        let mut s = LiveRecords::default();
        s.add_settings().unwrap();
        let at = r##"{"world": {"car/bus.livery": "wings", "car/bus.base": "#112233"}}"##;
        s.set_layer(eo_data::scoped::Layer { at: serde_json::from_str(at).unwrap(), ..Default::default() }).unwrap();
        assert_eq!(wears(Some(&s), &library(), 2, Choice::Mixed), (wings, Some(0x0033_2211)));
        assert_eq!(wears(None, &library(), 2, Choice::Mixed), (Choice::Mixed, None));
        // the rows the shader reads: each red of the first scheme is the edit's blue, its silver stays
        let (rows, first) = (table(&b.colors), &schemes()[0]);
        assert_eq!(rows.len(), TABLE);
        let zones: Vec<usize> = first.zones.iter().map(|z| z.color()).collect();
        assert!(zones.contains(&0) && zones.contains(&1), "{zones:?}: both kinds are looked at");
        for (row, &key) in rows[1..].iter().zip(&zones) {
            let want = if key == 1 { "#205087" } else { first.color(key).unwrap() };
            assert_eq!(row.emissive[..3], hex_linear(want), "colour {key}");
        }
        assert_eq!(rows[2 * ROWS + 2].emissive[..3], hex_linear("#010203"), "the newest scheme's d");
    }

    #[test]
    fn bus_livery_setting_offers_every_scheme() {
        let mut s = LiveRecords::default();
        s.add_settings().unwrap();
        let mut want: Vec<&str> = vec![MIXED];
        want.extend(schemes().iter().map(|s| s.id.as_str()));
        assert_eq!(s.setting("car/bus.livery").unwrap().1.choices, want, "eo-assets/data/settings.json, car/bus");
        for key in eo_agents::bus_livery::KEYS {
            assert!(s.setting(&format!("car/bus.{key}")).is_some(), "{key}");
        }
    }

    /// The launch's choice is the process's, so what needs it is one test.
    #[test]
    fn bus_livery_dresses_the_list_and_leaves_the_rest() {
        let lib = library();
        let nose = number("silver-red-nose").unwrap();
        let of = |n: u8| 0xff00_0000 | encode(hex_packed(scheme(n).unwrap().color(0).unwrap()), n) & 0x00ff_ffff;
        let car = |model, color| GpuAgent { model, color, ..Default::default() };
        let list = [car(0, 0xffff_ffff), car(1, 0xffff_ffff), car(2, of(nose)), car(2, 0xffff_ffff)];
        let mut livery = BusLivery::default();
        set_chosen(None);
        assert!(livery.dress(&list, &lib, |_, _| panic!("a write without the switch")).is_none());

        set_chosen(Some(Choice::Mixed));
        let mut wrote = vec![];
        let got = livery.dress(&list, &lib, |row, rows| wrote.push((row, rows.len()))).unwrap().to_vec();
        assert_eq!(got.iter().map(|a| a.color).collect::<Vec<_>>(), [0xffff_ffff, 0xffff_ffff, of(nose), of(1)]);
        assert!(livery.dress(&list[..3], &lib, |_, _| panic!("written again")).is_none(), "nothing to change, nothing copied");
        assert_eq!(wrote, [(2, TABLE)]);

        let wings = number("wings").unwrap();
        set_chosen(Some(Choice::One(wings)));
        let mut one = list[2];
        launched(&mut one, &lib);
        assert_eq!(one.color, of(wings));
        let mut plain = list[0];
        launched(&mut plain, &lib);
        assert_eq!(plain, list[0]);
        // painted in the garage: with a scheme of its own it keeps it, without one it wears the launch's
        let green = GpuAgent { clip: 1 << 24, ..car(2, encode(hex_packed("#3a7d44"), nose)) };
        let mut kept = green;
        launched(&mut kept, &lib);
        assert_eq!(kept, green);
        let mut wears = GpuAgent { color: encode(green.color, 0), ..green };
        launched(&mut wears, &lib);
        assert_eq!((decode(wears.color), wears.color), (wings, encode(green.color, wings)));
        // the player's: as built, or taken from the street, whose own scheme a mix keeps
        let mut built = car(2, 0xff2b_33a8);
        assert_eq!((players(&mut built, &lib, true), players(&mut plain, &lib, true)), (Some(wings), None));
        launched(&mut built, &lib);
        assert_eq!((built.color, plain), (of(wings), list[0]));
        assert_eq!(as_built(&lib, "cityBus").map(|c| c & 0x00ff_ffff), Some(of(wings) & 0x00ff_ffff));
        set_chosen(Some(Choice::Mixed));
        let mut taken = list[2];
        assert_eq!((players(&mut taken, &lib, false), taken), (Some(nose), list[2]));

        let parse = |line: &[&str]| crate::parse_args_from(&line.iter().map(|s| s.to_string()).collect::<Vec<_>>());
        assert!(parse(&["--bus-livery", "wings"]).is_ok() && chosen() == Some(Choice::One(wings)));
        assert!(parse(&["--bus-livery", MIXED]).is_ok() && chosen() == Some(Choice::Mixed));
        assert!(parse(&["--bus-livery", "bus-9"]).err().is_some_and(|e| format!("{e:#}").contains("wings")), "it lists the names");
        assert!(parse(&["--no-bus-livery"]).is_ok() && chosen().is_none());
        // its zones are in the cars' materials, so the switch turns those on, in play too
        let materials = |line: &[&str]| parse(line).unwrap().look.car_materials;
        assert_eq!(materials(&["--bus-livery", "wings"]), 1);
        assert_eq!(materials(&["--bus-livery", "wings", "--no-bus-livery"]), materials(&[]));
        let line: Vec<String> = ["--play", "--bus-livery", "wings"].iter().map(|s| s.to_string()).collect();
        assert_eq!(crate::play::parse_play_for_test(&line).unwrap().look.car_materials, 1);
        set_chosen(None);
        assert_eq!(parse(&["--sf-city-bus"]).is_ok(), eo_agents::catalog::city_bus_ready().is_ok(), "refused while the files are not pinned");
        assert!(parse(&["--no-sf-city-bus"]).is_ok_and(|a| !a.sf_city_bus));
    }
}
