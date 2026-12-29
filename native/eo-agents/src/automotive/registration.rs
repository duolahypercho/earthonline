//! Registration uses the active scene, never the list of materials in a receipt.
use super::{Bindings, SLOTS, blender_slot};
use anyhow::{Context, Result, ensure};
use std::collections::{BTreeMap, BTreeSet};

/// Surfaces only the factory fleet may name: the plate's UV pass, the bus sign and the like.
/// They have no editable preset and are never a fallback for other names.
pub(super) const FACTORY_SURFACES: [&str; 12] = [
    "VehiclePlate", "VehiclePole", "VehicleSign", "VehicleVoid", "VehicleBoxAluminium", "VehicleBoxPanel",
    "VehicleBoxRoof", "VehicleCargoLiner", "VehicleGarnet", "VehicleRuby", "VehiclePrism", "VehicleMetroLens",
];

#[derive(Clone, Copy)]
pub(crate) enum Source<'a> {
    Fleet,
    Workshop(&'a str),
    Coupe,
}

impl Source<'_> {
    pub(crate) fn role(self, raw: &str) -> (&str, Option<&str>) {
        let (name, preset) = blender_slot(raw);
        // Color names alone are ambiguous on any other vehicle.
        let name = match (self, name) {
            (Self::Workshop("estate-wagon"), "Vermilion") => "VehicleInteriorTrim",
            (Self::Workshop("estate-wagon"), "Mocha") => "VehicleInterior",
            (Self::Workshop("estate-wagon"), "Champagne thread") => "VehicleSeatFabric",
            (Self::Coupe, name) => super::coupe_role(name),
            _ => name,
        };
        (name, preset)
    }

    /// Whether `raw` is meant as a role of ours (then a mistake in it is still refused).
    fn knows(self, raw: &str) -> bool {
        let (name, _) = self.role(raw);
        SLOTS.iter().any(|s| s.0 == name) || FACTORY_SURFACES.contains(&name)
    }

    pub(super) fn resolve(self, raw: &str) -> Result<&str> {
        ensure!(
            !raw.split_once(':')
                .is_some_and(|(_, suffix)| suffix.contains('@')),
            "place @preset before the surface suffix"
        );
        let (name, preset) = self.role(raw);
        if matches!(self, Self::Fleet) && FACTORY_SURFACES.contains(&name) {
            ensure!(preset.is_none(), "factory surface cannot take a preset");
            return Ok(name);
        }
        let slot = SLOTS.iter().find(|s| s.0 == name).context("unregistered material")?;
        if preset == Some(super::OWN_COLOUR) {
            ensure!(super::find(slot.1).is_some_and(|p| super::has_pigment(p.master)), "{name} has no colour of its own to keep");
        } else if let Some(p) = preset {
            Bindings::default().assign(&format!("{name}={p}"))?;
        }
        Ok(name)
    }

    pub(crate) fn check(self, doc: &gltf::Document) -> Result<BTreeSet<String>> {
        let scene = doc
            .default_scene()
            .or_else(|| doc.scenes().next())
            .context("missing vehicle scene")?;
        let mut stack: Vec<_> = scene.nodes().collect();
        let mut seen = vec![false; doc.nodes().len()];
        let mut roles = BTreeSet::new();
        let mut hubs = BTreeSet::new();
        let mut failures = BTreeMap::new();
        let mut total = 0;
        let mut rejected = 0;
        // A name that is no role at all is not refused: `detect` gives that part one.
        let mut foreign = 0;
        while let Some(node) = stack.pop() {
            ensure!(!seen[node.index()], "vehicle nodes must form a hierarchy");
            seen[node.index()] = true;
            if matches!(self, Self::Workshop(_))
                && let Some(name @ ("Wheel_FL" | "Wheel_FR" | "Wheel_RL" | "Wheel_RR")) =
                    node.name()
            {
                let spin = format!("{name}_Spin");
                ensure!(hubs.insert(name), "duplicate wheel hub {name}");
                ensure!(
                    node.children().filter(|n| n.name() == Some(&spin)).count() == 1,
                    "{name} needs one {spin} child"
                );
            }
            stack.extend(node.children());
            let Some(mesh) = node.mesh() else { continue };
            for prim in mesh.primitives() {
                total += 1;
                let mat = prim.material();
                let name = mat
                    .name()
                    .filter(|n| !n.trim().is_empty())
                    .unwrap_or("<unassigned>");
                match self.resolve(name) {
                    Ok(role) => {
                        roles.insert(role.to_owned());
                    }
                    Err(_) if !self.knows(name) => foreign += 1,
                    Err(e) => {
                        rejected += 1;
                        failures.entry(name.to_owned()).or_insert_with(|| {
                            format!(
                                "{name:?} on node {} ({}) primitive {}: {e}",
                                node.index(),
                                node.name().unwrap_or("unnamed"),
                                prim.index()
                            )
                        });
                    }
                }
            }
        }
        ensure!(total > 0, "empty vehicle scene");
        ensure!(
            rejected == 0,
            "Vehicle registration blocked. {}/{} primitives resolved. {}",
            total - rejected,
            total,
            failures.into_values().collect::<Vec<_>>().join(" | ")
        );
        // A car not named our way may lack any part: the audit lists what is missing.
        if foreign > 0 {
            return Ok(roles);
        }
        // The catalogue can also supply a standalone license plate with
        // its own UV sets and map digests. It has no car body or lamp rig.
        if matches!(self, Self::Fleet) && roles.len() == 1 && roles.contains("VehiclePlate") {
            return Ok(roles);
        }
        let has = |names: &[&str]| names.iter().any(|n| roles.contains(*n));
        ensure!(
            has(&["VehiclePaint"])
                || (matches!(self, Self::Fleet)
                    && roles.iter().any(|n| n.starts_with("VehicleLiveryBody"))),
            "assign VehiclePaint to a body mesh"
        );
        ensure!(
            has(&[
                "VehicleGlass",
                "VehicleGlassTint",
                "VehicleWindshield",
                "VehicleWindshieldInner"
            ]),
            "assign VehicleGlass or VehicleWindshield to a window mesh"
        );
        for role in ["VehicleTyre", "VehicleHeadlamp", "VehicleTaillamp"] {
            ensure!(
                roles.contains(role),
                "missing vehicle role {role} on a mesh"
            );
        }
        if matches!(self, Self::Workshop(_)) {
            ensure!(hubs.len() == 4, "missing a wheel hub in the active scene");
        }
        Ok(roles)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{AgentMaterial, automotive::slot_of};
    use serde_json::json;

    fn scene(extra: serde_json::Value) -> gltf::Document {
        let mut prims = (0..5)
            .map(|i| json!({"attributes":{"POSITION":0},"material":i}))
            .collect::<Vec<_>>();
        prims.push(extra);
        let doc = json!({
            "asset":{"version":"2.0"}, "scenes":[{"nodes":[0,1,3,5,7]}],
            "nodes":[{"mesh":0,"name":"Body"},
                {"name":"Wheel_FL","children":[2]},{"name":"Wheel_FL_Spin"},
                {"name":"Wheel_FR","children":[4]},{"name":"Wheel_FR_Spin"},
                {"name":"Wheel_RL","children":[6]},{"name":"Wheel_RL_Spin"},
                {"name":"Wheel_RR","children":[8]},{"name":"Wheel_RR_Spin"}],
            "meshes":[{"primitives":prims}],
            "buffers":[{"byteLength":36}],
            "bufferViews":[{"buffer":0,"byteLength":36}],
            "accessors":[{"bufferView":0,"componentType":5126,"count":3,"type":"VEC3","min":[0,0,0],"max":[1,1,0]}],
            "materials":[{"name":"Body Paint.002"},{"name":"Side Glass"},{"name":"Tire"},
                {"name":"Headlamp"},{"name":"Tail Light"},{"name":"Walnut.008"},
                {"name":"Material.001"},{"name":"VehicleGlass@chrome"},{"name":"Vermilion"}]
        });
        gltf::Gltf::from_slice(doc.to_string().as_bytes())
            .unwrap()
            .document
    }

    #[test]
    fn automotive_registration_checks_each_used_primitive() {
        let workshop = Source::Workshop("sedan");
        let prim = |id: u32| scene(json!({"attributes":{"POSITION":0},"material":id}));
        let valid = workshop.check(&prim(5)).unwrap();
        assert!(valid.contains("VehicleWood") && valid.contains("VehicleTyre"));
        for source in [workshop, Source::Fleet] {
            // a name that is no role, or no material at all, goes to `detect`
            assert!(source.check(&prim(6)).is_ok());
            assert!(source.check(&scene(json!({"attributes":{"POSITION":0}}))).is_ok());
            for (doc, problem) in [(prim(7), "incompatible")] {
                let error = source.check(&doc).unwrap_err().to_string();
                assert!(
                    error.contains(problem) && error.contains("Body") && error.contains("5/6"),
                    "{error}"
                );
            }
        }
        assert!(Source::Workshop("estate-wagon").check(&prim(8)).is_ok());
        assert!(workshop.resolve("VehiclePlate").is_err());
        assert!(Source::Fleet.resolve("VehiclePlate").is_ok());
        assert!(workshop.resolve("VehicleGlass:glass@chrome").is_err());
    }

    #[test]
    fn automotive_workshop_factory_pigment_and_explicit_preset() {
        let set = Bindings::default();
        let base = [0.67, 0.28, 0.03, 1.];
        for (alias, slot) in [
            ("Belt webbing", "VehicleBelt"),
            ("Brushed alloy", "VehicleBrushed"),
            ("Satin brass", "VehicleBrass"),
            ("Dial crystal", "VehicleInstrumentGlass"),
            ("Estate walnut.002", "VehicleWood"),
            ("Sewn hide", "VehicleLeather"),
        ] {
            let mut m = AgentMaterial {
                base,
                ..Default::default()
            };
            set.bind_workshop(alias, &mut m, false);
            assert_eq!(SLOTS[slot_of(&m).unwrap()].0, slot);
            if slot != "VehicleInstrumentGlass" {
                assert_eq!(m.base, base);
            }
        }
        let mut m = AgentMaterial {
            base,
            ..Default::default()
        };
        m.params = [1., 1., 0., 0.];
        set.bind_workshop("VehicleLeather", &mut m, true);
        assert_eq!(m.params[..2], [1., 1.]);
        set.bind_workshop("VehicleLeather@tan-leather.003", &mut m, true);
        assert!((m.params[0] - 0.54).abs() < 1e-6);
        assert_eq!(m.base[..3], crate::hex_linear("#AC7953"));
    }

    #[test]
    fn automotive_registration_accepts_shipped_detail_levels() {
        let root = eo_data::DataPaths::discover()
            .unwrap()
            .repo_root
            .join("public/assets/vehicles");
        for set in ["fleet-v3", "fleet-v4", "studio-cars", "patrol-sedan"] {
            let mut checked = 0;
            for entry in std::fs::read_dir(root.join(set)).unwrap() {
                let path = entry.unwrap().path();
                if path.extension().and_then(|s| s.to_str()) != Some("glb") {
                    continue;
                }
                let g = eo_assets::material_extensions::parse_glb(&std::fs::read(&path).unwrap())
                    .unwrap();
                Source::Fleet
                    .check(&g.document)
                    .unwrap_or_else(|e| panic!("{}: {e}", path.display()));
                checked += 1;
            }
            assert!(checked > 0);
        }
    }
}
