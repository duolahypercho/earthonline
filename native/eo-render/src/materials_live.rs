//! Material records edited while the game runs (eo-assets `material_live`), put on the
//! agents' material buffer: only the rows an edit changes are written, no pipeline is made.
//!
//! The buffer: the library's materials; with `--car-live-look`, the look constants' table
//! (`car_records::look_rows`); then the player garage's profile rows, addressed from the
//! buffer's end. The finish rows are the library's bound rows, bound again with the edited
//! finishes (eo-agents `automotive::rebind`).
//!
//! Every pipeline that draws the agents reads this one buffer. What copied a finish out of
//! the library before keeps the launch value: the traced scene's vehicle vertices
//! (agents.rs `build_vehicle_rt_library`, colour and roughness), and a garage car's profile
//! rows until its paint is next chosen (eo-app agents/paint.rs).

use eo_agents::AgentMaterial;
use eo_agents::automotive::rebind::{BoundRow, rebind};
use eo_agents::automotive::{PROFILE_COUNT, Profile, records, slot_of};
use eo_agents::library::Library;
use eo_assets::material_live::{LiveRecords, store};

/// What the last edits put on the GPU.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Written {
    /// Material rows with a changed finish.
    pub rows: usize,
    /// Rows of the look table (three constants each).
    pub look_rows: usize,
}

pub(crate) struct LiveMaterials {
    bound: Vec<BoundRow>,
    now: Vec<AgentMaterial>,
    /// The look table and its first row; empty without `--car-live-look`.
    look: Vec<AgentMaterial>,
    look_at: usize,
    revision: u64,
}

impl LiveMaterials {
    /// The state of a buffer made from `lib`, and that buffer's bytes; the second value is
    /// whether anything in it can change after.
    pub fn new(lib: &Library) -> (Self, Vec<u8>, bool) {
        let mut s = store();
        records::join_live(&mut s).unwrap_or_else(|e| panic!("car records: {e:#}"));
        let look = if crate::car_records::live_look() { crate::car_records::look_rows(&s) } else { vec![] };
        Self::with(lib, look)
    }

    fn with(lib: &Library, look: Vec<AgentMaterial>) -> (Self, Vec<u8>, bool) {
        // A row something changed after its bind would lose that change in a rebind.
        let catalog = &records::current().catalog;
        let (bound, other): (Vec<BoundRow>, Vec<BoundRow>) =
            lib.bound.iter().partition(|b| lib.materials.get(b.row as usize).is_some_and(|m| bytemuck::bytes_of(m) == bytemuck::bytes_of(&b.with(catalog))));
        if !other.is_empty() {
            eprintln!("live materials: {} of {} finish rows are not what their records give and stay as cooked", other.len(), lib.bound.len());
        }
        let now = bound.iter().map(|b| lib.materials[b.row as usize]).collect();
        let look_at = lib.materials.len();
        let mut bytes = bytemuck::cast_slice::<_, u8>(&lib.materials).to_vec();
        let schemes = lib.models.iter().any(|m| eo_agents::bus_livery::first_row(m).is_some()); // (`--bus-livery`)
        let writable = !look.is_empty() || schemes || lib.materials.iter().any(|m| slot_of(m).is_some());
        if writable {
            bytes.extend_from_slice(bytemuck::cast_slice(&look));
            bytes.resize(bytes.len() + PROFILE_COUNT * std::mem::size_of::<Profile>(), 0);
        }
        (Self { bound, now, look, look_at, revision: 0 }, bytes, writable)
    }

    /// The rows `store`'s edits since the last call change, as (row, material).
    fn changes(&mut self, store: &LiveRecords) -> (Vec<(u32, AgentMaterial)>, Written) {
        let mut out = vec![];
        let mut n = Written::default();
        if store.revision() == self.revision {
            return (out, n);
        }
        let ids = store.changed_since(self.revision);
        if let Some((_, finishes)) = store.sets().find(|(p, _)| *p == records::PATH)
            && ids.iter().any(|id| finishes.get(id).is_some())
        {
            // The store checked the set when it took the edit.
            let (catalog, _) = records::catalog_of(finishes).expect("a checked set");
            out = rebind(&self.bound, &catalog, &mut self.now);
            n.rows = out.len();
        }
        if !self.look.is_empty() {
            for (k, (was, new)) in self.look.iter_mut().zip(crate::car_records::look_rows(store)).enumerate() {
                if bytemuck::bytes_of(was) != bytemuck::bytes_of(&new) {
                    *was = new;
                    out.push(((self.look_at + k) as u32, new));
                    n.look_rows += 1;
                }
            }
        }
        self.revision = store.revision();
        (out, n)
    }

    /// Write what the store's edits since the last call change. None: no edit since.
    pub fn update(&mut self, queue: &wgpu::Queue, buffer: &wgpu::Buffer) -> Option<Written> {
        let s = store();
        if s.revision() == self.revision {
            return None;
        }
        let (rows, n) = self.changes(&s);
        for (row, m) in rows {
            queue.write_buffer(buffer, u64::from(row) * std::mem::size_of::<AgentMaterial>() as u64, bytemuck::bytes_of(&m));
        }
        Some(n)
    }
}

impl crate::Renderer {
    /// Put rows of the world's materials on the GPU, where every pass that draws or traces the
    /// world reads them. A row keeps its flags and its layer: they chose its shader at launch.
    pub fn write_materials(&self, queue: &wgpu::Queue, rows: &[(u32, crate::authored::GpuMaterial)]) {
        // An alpha cutoff is part of caster depth even if the texture itself
        // did not change. Group material updates into one shadow invalidation.
        if rows.iter().any(|(_, m)| m.uses_uv0_cutout() && !m.is_blend() && self.look.shadow_mask_write(m.layer as u32)) {
            self.shadow_write("alpha cutoff", true);
        }
        for (row, m) in rows {
            queue.write_buffer(&self._material_buf, u64::from(*row) * std::mem::size_of_val(m) as u64, bytemuck::bytes_of(m));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use eo_agents::automotive::Bindings;
    use eo_agents::library::{CookOptions, PeopleSource};
    use eo_assets::material_live::Fields;
    use eo_assets::material_record::Value;

    /// The buffer keeps the library's rows where the vertices point and the profiles at the
    /// end; an edit gives the rows to write, a finish's among the library's and a look
    /// constant's in the table; taken back, the buffer's bytes are the first ones again.
    #[test]
    fn car_records_live_edits_give_the_rows_to_write() {
        let root = eo_data::DataPaths::discover().unwrap().repo_root;
        let opts = CookOptions { gltf_materials: true, car_materials: true, fleet_v4: true, vehicle_materials: Some(Bindings::default()), ..Default::default() };
        let lib = Library::load_opts(&root, None, &PeopleSource::Off, opts).unwrap();
        let mut s = LiveRecords::default();
        records::join_live(&mut s).unwrap();
        let profiles = PROFILE_COUNT * std::mem::size_of::<Profile>();
        let rows = bytemuck::cast_slice::<_, u8>(&lib.materials);

        let (_, plain, writable) = LiveMaterials::with(&lib, vec![]);
        assert!(writable && plain[..rows.len()] == *rows && plain.len() == rows.len() + profiles, "off: the buffer as it was");

        let look = crate::car_records::look_rows(&s);
        let (mut live, first, _) = LiveMaterials::with(&lib, look.clone());
        assert_eq!(live.bound.len(), lib.bound.len());
        assert_eq!(first.len(), plain.len() + look.len() * 64);
        let mut buffer = first.clone();
        let mut put = |live: &mut LiveMaterials, s: &LiveRecords| {
            let (rows, n) = live.changes(s);
            for (row, m) in rows {
                buffer[row as usize * 64..][..64].copy_from_slice(bytemuck::bytes_of(&m));
            }
            (n, buffer == first)
        };
        assert_eq!(put(&mut live, &s), (Written::default(), true));
        let one = |k: &str, v: Value| Fields::from([(k.to_owned(), v)]);
        s.set("car/finish/windscreen", &one("roughness", Value::Number(0.05))).unwrap();
        let (n, same) = put(&mut live, &s);
        assert!(n.rows > 0 && n.look_rows == 0 && !same, "{n:?}");
        s.set("car/paint/flake-layer", &one("flake_share", Value::Number(0.2))).unwrap();
        assert_eq!(put(&mut live, &s), (Written { rows: 0, look_rows: 1 }, false));
        s.undo().unwrap();
        s.undo().unwrap();
        assert_eq!(put(&mut live, &s), (Written { rows: n.rows, look_rows: 1 }, true), "taken back");

        // a shared material's edit writes the rows of the finish that uses it
        s.set("car/finish/tire", &one("roughness", Value::Number(0.7))).unwrap();
        let (tyres, _) = put(&mut live, &s);
        s.undo().unwrap();
        assert!(tyres.rows > 0 && put(&mut live, &s).1);
        s.set("rubber/tyre", &one("roughness", Value::Number(0.7))).unwrap();
        assert_eq!(put(&mut live, &s), (tyres, false));
        s.undo().unwrap();
        assert_eq!(put(&mut live, &s), (tyres, true), "taken back");
    }
}
