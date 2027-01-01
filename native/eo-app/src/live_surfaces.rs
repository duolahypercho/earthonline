//! The shared material table (`eo-assets/data/materials.json`) on the world's own surfaces: a
//! named material of a building, a fitting, a station or any placed model takes a record's
//! colour, roughness and metalness, the same record a car's trim is made of, so one edit of
//! `metal/steel` shows on both. The live setting `surface/shared.record` says which record, for
//! one material by name; unset, a material keeps its own and its row is never written.
//!
//! A material with maps, glass, or one the shader draws by a rule of its own (streets, landmarks,
//! wet ground) is not plain factors and takes none. Where the colour is in the vertices the record
//! gives the finish alone. `grain` is not drawn here. The far city's baked boxes and the street
//! furniture's own table are not reached.

use crate::scoped_settings::{in_city, store};
use anyhow::{Context, Result, ensure};
use eo_assets::material_live::{LiveRecords, scoped_revision};
use eo_assets::material_record::{SHARED, Value, hex};
use eo_data::roof_colours::srgb_to_linear;
use eo_data::scoped::Here;
use eo_render::authored::{F_ALPHA_MASK, F_BLEND, F_GLASS, F_STREET, F_TEXTURED, F_UV0_EMISSIVE, F_UV0_MAPS, F_UV0_SIGN, F_VERTEX_COLOUR, F_WET_SURFACE, GpuMaterial};
use eo_render::landmarks::{F_LANDMARK, F_LM_FLOOD, F_WET_GROUND};
use serde_json::json;
use std::borrow::Cow;
use std::collections::BTreeMap;
use std::sync::{Mutex, MutexGuard};

/// The setting's record.
pub(crate) const RECORD: &str = "surface/shared";
const SETTING: &str = "surface/shared.record";
/// `earth_assets` with this prefix lists the materials that can take a record.
pub(crate) const READ: &str = "surface.";
const PAGE: usize = 128;

/// One material of the world as the run uploaded it, and as it is drawn now.
struct Row {
    id: u32,
    name: String,
    own: GpuMaterial,
    now: GpuMaterial,
}

#[derive(Default)]
struct Surfaces {
    rows: Vec<Row>,
    /// The records' and the scoped settings' revisions `now` was made from.
    made: (u64, u64),
}

static SURFACES: Mutex<Option<Surfaces>> = Mutex::new(None);

fn surfaces() -> MutexGuard<'static, Option<Surfaces>> {
    SURFACES.lock().unwrap_or_else(|e| e.into_inner())
}

/// What a material is called: its key in the world's table without the factors after it.
fn plain_name(key: &str) -> &str {
    key.split(['|', '@']).next().unwrap_or(key).trim()
}

/// Whether nothing but the row's factors makes the surface.
fn takes(m: &GpuMaterial) -> bool {
    const OTHER: u32 = F_TEXTURED | F_BLEND | F_GLASS | F_STREET | F_UV0_MAPS | F_UV0_SIGN | F_UV0_EMISSIVE | F_ALPHA_MASK
        | F_WET_SURFACE | F_LANDMARK | F_LM_FLOOD | F_WET_GROUND;
    m.layer == -1 && m.flags & OTHER == 0 && m.emissive == [0.0; 4]
}

/// `own` in the record `id` of the shared table.
fn dressed(s: &LiveRecords, id: &str, own: GpuMaterial) -> Result<GpuMaterial> {
    ensure!(s.is_shared(id), "{id} is not in the shared material table");
    let r = s.get(id).with_context(|| format!("no record {id}"))?;
    let mut m = own;
    if own.flags & F_VERTEX_COLOUR == 0 {
        let rgb = hex(r.param("color")?.colour()?)?.map(|c| srgb_to_linear(f32::from(c) / 255.0));
        m.base[..3].copy_from_slice(&rgb);
    }
    m.params[0] = r.param("roughness")?.number()? as f32;
    m.params[1] = r.param("metalness")?.number()? as f32;
    Ok(m)
}

impl Surfaces {
    fn new(names: &[String], rows: &[GpuMaterial]) -> Self {
        let rows = names.iter().zip(rows).enumerate().filter_map(|(id, (key, m))| {
            let name = plain_name(key);
            (!name.is_empty() && takes(m)).then(|| Row { id: id as u32, name: name.to_owned(), own: *m, now: *m })
        });
        Self { rows: rows.collect(), made: (0, 0) }
    }

    /// The rows the edits since the last call change, as (row, material).
    fn changes(&mut self, s: &mut LiveRecords) -> Result<Vec<(u32, GpuMaterial)>> {
        let made = (s.revision(), s.scoped_revision());
        if self.made == made {
            return Ok(vec![]);
        }
        self.made = made;
        let mut out = vec![];
        let city = in_city(s);
        for row in &mut self.rows {
            let here = Here { material: Some(&row.name), ..city };
            let new = match s.resolve(SETTING, &here, &Value::Own)?.value {
                Value::Text(id) => {
                    s.set_drawn(&id);
                    dressed(s, &id, row.own)?
                }
                _ => row.own,
            };
            if new != row.now {
                row.now = new;
                out.push((row.id, new));
            }
        }
        Ok(out)
    }
}

/// Take in the world's materials, as they are about to be uploaded, and give them back in the
/// records the run starts with (`--settings-layer`).
pub(crate) fn start<'a>(names: &[String], rows: &'a [GpuMaterial]) -> Cow<'a, [GpuMaterial]> {
    let mut out = Cow::Borrowed(rows);
    let mut new = Surfaces::new(names, rows);
    let edits = store().and_then(|mut s| {
        s.add_shared()?;
        s.set_drawn(RECORD);
        new.changes(&mut s)
    });
    match edits {
        Ok(edits) => edits.into_iter().for_each(|(id, m)| out.to_mut()[id as usize] = m),
        Err(e) => eprintln!("live surfaces: {e:#}"),
    }
    *surfaces() = Some(new);
    out
}

/// Put the edits since the last call on the GPU. Returns how many materials changed.
pub(crate) fn update(renderer: &eo_render::Renderer, queue: &eo_render::wgpu::Queue) -> usize {
    let mut held = surfaces();
    let Some(held) = held.as_mut().filter(|h| scoped_revision() != 0 || h.made.1 != 0) else { return 0 };
    match store().and_then(|mut s| held.changes(&mut s)) {
        Ok(rows) => {
            renderer.write_materials(queue, &rows);
            rows.len()
        }
        Err(e) => {
            eprintln!("live surfaces: {e:#}");
            0
        }
    }
}

/// Enumerate the same names as `page` without resolving every material's finish.
pub(crate) fn names() -> std::collections::BTreeSet<String> {
    let held = surfaces();
    let mut names = std::collections::BTreeSet::new();
    for row in held.iter().flat_map(|h| &h.rows) {
        if !names.contains(&row.name) {
            names.insert(row.name.clone());
        }
    }
    names
}

/// Refuse a record for a material this run does not draw from plain factors.
pub(crate) fn check(material: &str) -> Result<()> {
    let held = surfaces();
    let held = held.as_ref().context("no world is loaded")?;
    ensure!(held.rows.iter().any(|r| r.name == material), "material/{material}: no material of that name is made of plain factors here (one with maps, or glass, takes no record); earth_assets with prefix {READ} lists them");
    Ok(())
}

/// The materials that can take a record, by name, with how each is drawn now.
pub(crate) fn page(prefix: &str, offset: usize) -> Result<serde_json::Value> {
    let want = prefix.strip_prefix(READ).unwrap_or(prefix);
    let held = surfaces(); // before the store, as in `update`
    let s = store()?;
    let mut by: BTreeMap<&str, Vec<&Row>> = BTreeMap::new();
    for r in held.iter().flat_map(|h| &h.rows).filter(|r| r.name.starts_with(want)) {
        by.entry(&r.name).or_default().push(r);
    }
    let start = offset.min(by.len());
    let end = (start + PAGE).min(by.len());
    let mut list = vec![];
    for (name, rows) in by.iter().skip(start).take(end - start) {
        let here = Here { material: Some(name), ..in_city(&s) };
        let m = &rows[0].now;
        list.push(json!({
            "field": format!("at.material/{name}"), "record": s.resolve(SETTING, &here, &Value::Own)?.value,
            "roughness": m.params[0], "metalness": m.params[1], "rows": rows.len(),
            "colour": if m.flags & F_VERTEX_COLOUR != 0 { "in the vertices: the record gives the finish alone" } else { "the record's" },
        }));
    }
    Ok(json!({"surfaces": list, "total": by.len(), "next": (end < by.len()).then_some(end)}))
}

/// What `earth_features` says.
pub(crate) fn features() -> serde_json::Value {
    let held = surfaces();
    json!({
        "how": format!("at.material/<name> {{\"{SETTING}\":\"metal/steel\"}} draws a material of the world from the shared table; material.metal/steel then edits it together with every car part that uses the record. null gives it its own back."),
        "list": format!("earth_assets with prefix {READ}"),
        "records": format!("the opaque records of native/{SHARED}"),
        "count": held.iter().map(|h| h.rows.len()).sum::<usize>(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use eo_assets::material_live::Fields;

    fn records() -> LiveRecords {
        let mut s = LiveRecords::default();
        s.add_settings().unwrap();
        s.add_shared().unwrap();
        s
    }

    fn at(s: &mut LiveRecords, layer: &str) {
        s.set_layer(eo_data::scoped::Layer { at: serde_json::from_str(layer).unwrap(), ..Default::default() }).unwrap();
    }

    fn row(flags: u32) -> GpuMaterial {
        GpuMaterial { base: [0.2, 0.3, 0.4, 1.0], params: [0.7, 0.0, 0.0, 0.0], flags, ..GpuMaterial::vertex_colour() }
    }

    #[test]
    fn live_surfaces_draw_a_named_material_from_the_shared_record_and_give_it_back() {
        let names = ["door-pull|[0.2, 0.3]|0|0.7", "door-pull|[0.9, 0.9]|0|0.5", "wall", "tinted", "pane"].map(String::from);
        let rows = [row(0), row(0), row(0), row(F_VERTEX_COLOUR), row(F_GLASS)];
        let mut s = records();
        let mut w = Surfaces::new(&names, &rows);
        assert_eq!(w.rows.iter().map(|r| r.id).collect::<Vec<_>>(), [0, 1, 2, 3], "glass takes none");
        assert!(w.changes(&mut s).unwrap().is_empty(), "nothing set: nothing written");

        at(&mut s, r#"{"material/door-pull": {"surface/shared.record": "metal/steel"}, "material/tinted": {"surface/shared.record": "metal/steel"}}"#);
        let got = w.changes(&mut s).unwrap();
        assert_eq!(got.iter().map(|g| g.0).collect::<Vec<_>>(), [0, 1, 3], "every use of the name, and no other material");
        let steel = s.get("metal/steel").unwrap();
        let want = [steel.param("roughness").unwrap().number().unwrap() as f32, steel.param("metalness").unwrap().number().unwrap() as f32];
        assert!(got.iter().all(|g| g.1.params[..2] == want));
        let grey = srgb_to_linear(f32::from(hex(steel.param("color").unwrap().colour().unwrap()).unwrap()[0]) / 255.0);
        assert_eq!((got[0].1.base[0], got[0].1.base[3]), (grey, 1.0));
        assert_eq!(got[2].1.base, rows[3].base, "its colour is in the vertices");
        assert!(s.is_drawn("metal/steel"), "an editor can tell that an edit of the record shows");
        assert!(w.changes(&mut s).unwrap().is_empty());

        // the edit a car's steel takes
        s.set("metal/steel", &Fields::from([("roughness".to_owned(), Value::Number(0.5))])).unwrap();
        let got = w.changes(&mut s).unwrap();
        assert_eq!((got.len(), got[0].1.params[0]), (3, 0.5));

        at(&mut s, "{}");
        let back = w.changes(&mut s).unwrap();
        assert_eq!(back, [(0, rows[0]), (1, rows[1]), (3, rows[3])], "its own again, bit for bit");
    }

    #[test]
    fn live_surfaces_offer_every_opaque_shared_record_and_no_other() {
        let s = records();
        let (_, set) = s.sets().find(|(p, _)| *p == SHARED).unwrap();
        let opaque: Vec<&str> = set.records.iter().filter(|r| r.master == "opaque").map(|r| r.id.as_str()).collect();
        let (_, p) = s.setting(SETTING).unwrap();
        assert_eq!(p.choices, opaque);
        for id in opaque {
            dressed(&s, id, row(0)).unwrap();
        }
    }
}
