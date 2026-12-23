//! A finish edited while the game runs, put on the rows a cooked library bound.
//!
//! The cook binds each car part's material to a finish and keeps the result
//! (`Library::materials`). It also keeps, for each such row, the material as the car's
//! file has it and the slot and finish it was bound to ([`BoundRow`], `Library::bound`),
//! so the same bind can run again with other records. Rows the bind never touched (people,
//! props, rail, parts with no slot) are not here and cannot change.
use super::{Binding, Instance};
use crate::AgentMaterial;

/// One bound row of `Library::materials`.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
pub struct BoundRow {
    pub row: u32,
    pub binding: Binding,
    /// The material before the bind. Where the row heads glTF extension rows,
    /// `emissive[3]` is already their index: the bind leaves that lane alone.
    pub before: AgentMaterial,
}

impl BoundRow {
    /// The row with `catalog`'s finishes.
    pub fn with(&self, catalog: &[Instance]) -> AgentMaterial {
        let mut m = self.before;
        self.binding.bind(catalog, &mut m);
        m
    }
}

/// The rows of `bound` that `catalog` draws otherwise than `now` (one material per bound
/// row, in order): each is put in `now` and returned with its row.
pub fn rebind(bound: &[BoundRow], catalog: &[Instance], now: &mut [AgentMaterial]) -> Vec<(u32, AgentMaterial)> {
    assert_eq!(bound.len(), now.len());
    let mut changed = vec![];
    for (b, now) in bound.iter().zip(now) {
        let m = b.with(catalog);
        if bytemuck::bytes_of(&m) != bytemuck::bytes_of(now) {
            *now = m;
            changed.push((b.row, m));
        }
    }
    changed
}

#[cfg(test)]
mod tests {
    use super::super::{Bindings, SLOTS, records};
    use super::*;
    use crate::library::{CookOptions, Library, PeopleSource};
    use eo_assets::material_live::{Fields, LiveRecords};
    use eo_assets::material_record::Value;

    fn fleet() -> Library {
        let root = eo_data::DataPaths::discover().unwrap().repo_root;
        let opts = CookOptions {
            gltf_materials: true,
            car_materials: true,
            car_panels: true,
            fleet_v4: true,
            studio_cars: true,
            far_body: true,
            vehicle_materials: Some(Bindings::default()),
            ..Default::default()
        };
        Library::load_opts(&root, None, &PeopleSource::Off, opts).unwrap()
    }

    fn catalog(s: &LiveRecords) -> Vec<Instance> {
        records::catalog_of(s.sets().find(|(p, _)| *p == records::PATH).unwrap().1).unwrap().0
    }

    /// On the fleet as cooked: the kept rows give the cooked bytes back; editing one finish
    /// changes the rows bound to it and no other; editing it back restores every byte; the
    /// cache keeps the rows.
    #[test]
    fn automotive_an_edited_finish_changes_its_own_rows_and_back() {
        let lib = fleet();
        assert!(!lib.bound.is_empty());
        let mut now: Vec<AgentMaterial> = lib.bound.iter().map(|b| lib.materials[b.row as usize]).collect();
        let original = now.clone();
        let mut store = LiveRecords::default();
        records::join_live(&mut store).unwrap();
        assert_eq!(rebind(&lib.bound, &catalog(&store), &mut now), [], "the cook's own bytes");
        println!("{} materials, {} bound rows", lib.materials.len(), lib.bound.len());

        for (name, field, value) in [
            ("windscreen", "absorption", Value::Number(0.4)),
            ("tire", "roughness", Value::Number(0.11)),
            ("tail-red", "color", Value::Text("#204060".into())),
            ("metallic-ruby", "metalness", Value::Number(0.31)),
        ] {
            let id = format!("car/finish/{name}");
            store.set(&id, &Fields::from([(field.to_owned(), value)])).unwrap();
            let edited = catalog(&store);
            let changed = rebind(&lib.bound, &edited, &mut now);
            let own: Vec<u32> = lib.bound.iter().filter(|b| edited[b.binding.finish as usize].name == name).map(|b| b.row).collect();
            assert!(!changed.is_empty(), "{name}");
            assert!(changed.iter().all(|(row, _)| own.contains(row)), "{name}: another finish's row changed");
            println!("{name}.{field}: {} of its {} rows", changed.len(), own.len());
            for (row, m) in &changed {
                assert_eq!(m.emissive[3].to_bits(), lib.materials[*row as usize].emissive[3].to_bits(), "the extension rows' index");
                assert_eq!((m.flags, m.layer), (lib.materials[*row as usize].flags, lib.materials[*row as usize].layer));
            }
            store.undo().unwrap();
            assert_eq!(rebind(&lib.bound, &catalog(&store), &mut now).len(), changed.len());
            assert_eq!(bytemuck::cast_slice::<_, u8>(&now), bytemuck::cast_slice::<_, u8>(&original), "{name}: edited back");
        }

        let path = std::env::temp_dir().join(format!("eo-bound-rows-{}.eoal", std::process::id()));
        crate::library::write_cache(&path, &lib).unwrap();
        let read = crate::library::read_cache(&path).unwrap();
        std::fs::remove_file(&path).unwrap();
        assert_eq!((read.bound, read.materials), (lib.bound, lib.materials));
    }

    /// Two roles whose finishes make the same bytes keep a row each: an edit to one finish
    /// leaves the other role's part as it was.
    #[test]
    fn automotive_two_roles_that_look_the_same_do_not_share_a_live_row() {
        let set = Bindings::default();
        let live = |name: &str| {
            let mut m = AgentMaterial::default();
            let binding = set.bind_named(name, &mut m, None).unwrap();
            (BoundRow { row: binding.slot.into(), binding, before: AgentMaterial::default() }, m)
        };
        let (a, b) = (live("VehicleLiveryYellow"), live("VehicleLiveryWhite"));
        assert_ne!(a.0.binding, b.0.binding);
        assert_eq!(SLOTS[a.0.row as usize].0, "VehicleLiveryYellow");
        let mut edited = records::current().catalog.clone();
        edited[a.0.binding.finish as usize].roughness ^= 1;
        let mut now = [a.1, b.1];
        let changed = rebind(&[a.0, b.0], &edited, &mut now);
        assert_eq!(changed.iter().map(|c| c.0).collect::<Vec<_>>(), [a.0.row]);
    }

    /// Bytes drawn for every vehicle triangle, whatever the rows are numbered: run with
    /// `--ignored --nocapture` before and after a change to how rows are shared.
    #[test]
    #[ignore = "prints a digest to compare two builds"]
    fn automotive_fleet_draw_digest() {
        use sha2::{Digest, Sha256};
        let lib = fleet();
        let mut h = Sha256::new();
        for m in &lib.models {
            for &k in m.meshes.iter().filter(|&&k| k != crate::NO_MESH) {
                let mesh = &lib.meshes[k as usize];
                for (first, n) in [(mesh.first_index, mesh.index_count), (mesh.glass_first, mesh.glass_count)] {
                    for &i in &lib.indices[first as usize..(first + n) as usize] {
                        let v = lib.vertices[(mesh.base_vertex + i as i32) as usize];
                        let mut mat = lib.materials[(v.tag & 0xffff) as usize];
                        let head = mat.emissive[3];
                        if head < 0.0 {
                            mat.emissive[3] = 0.0;
                            let at = -head as usize - 1;
                            let rows = 2 + (-1 - lib.materials[at + 1].layer) as usize;
                            h.update(bytemuck::cast_slice::<_, u8>(&lib.materials[at..at + rows]));
                        }
                        h.update(bytemuck::bytes_of(&mat));
                        h.update(bytemuck::bytes_of(&crate::AgentVertex { tag: v.tag & !0xffff, ..v }));
                    }
                }
            }
        }
        let digest: String = h.finalize().iter().map(|b| format!("{b:02x}")).collect();
        println!("fleet: {} materials, {} vertices, drawn sha256 {digest}", lib.materials.len(), lib.vertices.len());
    }
}
