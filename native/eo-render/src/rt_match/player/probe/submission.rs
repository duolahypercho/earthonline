//! Join the mapped opaque commands and visible scatter to the exact upload
//! and skin dispatch. No extra draw, shader instrumentation or pixel claims.
use super::{Published, SkinCand, SkinPick, Stamp};
use crate::agents::page_cull::residency::PageMap;
use eo_agents::{GpuAgent, GpuMesh, library::Library};
use serde_json::{Value, json};
use std::collections::{BTreeMap, BTreeSet};

const MAX_ACTORS: usize = 12;

#[derive(Default)]
pub(super) struct Frame {
    pub(super) pages: Option<PageMap>,
    actors: BTreeMap<u32, (GpuAgent, Option<(GpuAgent, u32)>)>,
    velocity: Option<(Stamp, bool, Option<(usize, usize)>)>,
}

impl Frame {
    pub(super) fn upload(
        &mut self,
        agents: &[GpuAgent],
        candidates: &[SkinCand],
        previous: impl Fn(usize) -> Option<(GpuAgent, u32)>,
    ) {
        self.actors.clear();
        for c in candidates {
            let i = c.agent as usize;
            if let Some(&actor) = agents.get(i)
                && actor.model == c.model
                && actor.pos == c.pos
                && actor.scale == c.scale
            {
                self.actors.insert(c.agent, (actor, previous(i)));
            }
        }
    }

    pub(super) fn velocity(
        &mut self,
        stamp: Stamp,
        history: bool,
        current: &[[f32; 4]],
        previous: &[[f32; 4]],
    ) {
        let palette = (history
            && !current.is_empty()
            && current.len() == previous.len()
            && current
                .iter()
                .chain(previous)
                .flatten()
                .all(|x| x.is_finite()))
        .then(|| {
            let changed = current.iter().zip(previous).filter(|(a, b)| a != b).count();
            (current.len(), changed)
        });
        self.velocity = Some((stamp, history, palette));
    }

    fn motion(&self, stamp: Stamp, actor: u32, rig: [u32; 3]) -> Value {
        let Some((_, history, palette)) = self.velocity.filter(|v| v.0 == stamp) else {
            return Value::Null;
        };
        let previous = self
            .actors
            .get(&actor)
            .and_then(|r| r.1)
            .filter(|_| history);
        let live = previous.and_then(|(_, base)| {
            palette.filter(|&(n, _)| rig[2] == 1 && base == 0 && n == rig[1] as usize * 3)
        });
        json!({
            "shared_camera_command": true, "history_bound": history,
            "previous_pose":previous.map(|(p,_)| pose(&p)),
            "previous_live_palette_rows":live.map(|v| v.0),
            "changed_live_palette_rows":live.map(|v| v.1),
            "mode":match (previous,rig[2],live) {
                (None,_,_) => "no_valid_history",
                (_,0,_) => "baked_animation",
                (_,1,Some(_)) => "live_palette",
                (_,_,_) => "rigid_or_unverified",
            },
            "pixel_vectors": Value::Null,
        })
    }
}

fn pose(a: &GpuAgent) -> Value {
    json!({"position":a.pos,"rotation":a.rot,"scale":a.scale,"walk_phase":a.anim,
           "clip":a.clip,"clip_phase":a.clip_phase,"steer":a.steer,"speed":a.speed})
}

#[derive(Clone, Copy, Eq, PartialEq, Ord, PartialOrd)]
struct Role {
    material: u32,
    role: u32,
    weighted: bool,
}

struct Mesh {
    geometry: GpuMesh,
    // End index of each run of triangles sharing the same material,
    // role and validated nonzero skin weights. Mixed faces are unclassified.
    runs: Vec<(u32, Option<Role>)>,
}

impl Mesh {
    fn new(lib: &Library, id: usize) -> Option<Self> {
        let m = *lib.meshes.get(id)?;
        if m.pad[1] == 0 || m.index_count == 0 || m.index_count % 3 != 0 {
            return None;
        }
        let end = m.first_index.checked_add(m.index_count)?;
        let indices = lib.indices.get(m.first_index as usize..end as usize)?;
        let role = |raw: u32| {
            let index = usize::try_from(i64::from(m.base_vertex) + i64::from(raw)).ok()?;
            let v = lib.vertices.get(index)?;
            let material = v.tag & 0xffff;
            let flags = lib.materials.get(material as usize)?.flags;
            let face = eo_agents::vertex_role(v.tag);
            let base = (flags & eo_agents::M_PERSON_ROLE_MASK) >> eo_agents::M_PERSON_ROLE_SHIFT;
            if face != 0 && base != 0 && face != base {
                return None;
            }
            let weighted = v.weights.iter().any(|&w| w != 0)
                && v.weights
                    .iter()
                    .zip(v.joints)
                    .all(|(&w, j)| w == 0 || u32::from(j) < m.pad[1]);
            Some(Role {
                material,
                role: face.max(base),
                weighted,
            })
        };
        let mut runs: Vec<(u32, Option<Role>)> = Vec::new();
        for (i, tri) in indices.chunks_exact(3).enumerate() {
            let r = role(tri[0]).filter(|v| role(tri[1]) == Some(*v) && role(tri[2]) == Some(*v));
            let end = (i as u32 + 1) * 3;
            if let Some((last, old)) = runs.last_mut()
                && *old == r
            {
                *last = end;
            } else {
                runs.push((end, r));
            }
        }
        Some(Self { geometry: m, runs })
    }

    fn materials(&self, first: u32, count: u32) -> Value {
        let start = first - self.geometry.first_index;
        let end = start + count;
        let mut n = BTreeMap::<Option<Role>, u32>::new();
        let mut lo = 0;
        for &(hi, r) in &self.runs {
            let indices = hi.min(end).saturating_sub(lo.max(start));
            if indices != 0 {
                *n.entry(r).or_default() += indices / 3;
            }
            if hi >= end {
                break;
            }
            lo = hi;
        }
        let mut skin = 0;
        let mut cloth = 0;
        let mut unknown = n.remove(&None).unwrap_or_default();
        let entries:Vec<_> = n.into_iter().map(|(r,triangles)| {
            let r = r.unwrap();
            match r.role {
                eo_agents::M_ROLE_BODY_SKIN | eo_agents::M_ROLE_FACE_SKIN if r.weighted => skin += triangles,
                eo_agents::M_ROLE_CLOTH if r.weighted => cloth += triangles,
                eo_agents::M_ROLE_NONE => unknown += triangles,
                _ => (),
            }
            json!({"material":r.material,"role":r.role,"weighted":r.weighted,"triangles":triangles})
        }).collect();
        let classified = unknown < count / 3;
        json!({"sections":entries,"weighted_skin_triangles":classified.then_some(skin),
               "weighted_cloth_triangles":classified.then_some(cloth),
               "unclassified_triangles":unknown})
    }
}

pub(super) struct Catalog {
    meshes: BTreeMap<u32, Mesh>,
    models: Vec<[u32; 2]>,
}

impl Catalog {
    pub(super) fn new(lib: &Library) -> Self {
        let models: Vec<_> = lib
            .models
            .iter()
            .map(|m| {
                if m.class == eo_agents::CLASS_PERSON {
                    [m.meshes[0], m.meshes[1]]
                } else {
                    [eo_agents::NO_MESH; 2]
                }
            })
            .collect();
        let ids = models.iter().flatten().copied().collect::<BTreeSet<_>>();
        let meshes = ids
            .into_iter()
            .filter_map(|id| Some((id, Mesh::new(lib, id as usize)?)))
            .collect();
        Self { meshes, models }
    }

    pub(super) fn source(&self, mesh: u32, cmd: &[u32], frame: &Frame) -> Option<u32> {
        let m = self.meshes.get(&mesh)?.geometry;
        let [count, _, first, base, _] = <[u32; 5]>::try_from(cmd).ok()?;
        if count == 0 || count % 3 != 0 || base as i32 != m.base_vertex {
            return None;
        }
        let offset = match first
            .checked_sub(m.first_index)
            .filter(|&v| v < m.index_count)
        {
            Some(offset) => offset,
            None => frame.pages.as_ref()?.offset(mesh as usize, first, count)?,
        };
        if offset % 3 != 0 || offset.checked_add(count)? > m.index_count {
            return None;
        }
        m.first_index.checked_add(offset)
    }

    pub(super) fn report(
        &self,
        frame: &Frame,
        submitted: &Published,
        commands: &[u8],
        visible: &[u8],
    ) -> Value {
        self.rows(
            frame,
            submitted.offer.stamp,
            submitted.offer.subject.map(|b| b.agent),
            &submitted.picks,
            commands,
            visible,
        )
    }

    fn rows(
        &self,
        frame: &Frame,
        stamp: Stamp,
        player: Option<u32>,
        rays: &[SkinPick],
        commands: &[u8],
        visible: &[u8],
    ) -> Value {
        let mut rows = Vec::new();
        let mut invalid = 0;
        let mut unsupported = 0;
        let mut shared = 0;
        let mut total = 0;
        for (&mesh, source) in &self.meshes {
            let at = mesh as usize * crate::DRAW_ARGS_BYTES as usize;
            let Some(raw) = commands.get(at..at + 20) else {
                invalid += 1;
                continue;
            };
            let cmd: [u32; 5] = bytemuck::pod_read_unaligned(raw);
            let [count, instances, first, _, start] = cmd;
            if count == 0 || instances == 0 {
                continue;
            }
            let Some(end) = start
                .checked_add(instances)
                .filter(|&e| e <= crate::agents::AGENT_CAPACITY)
            else {
                invalid += 1;
                continue;
            };
            let Some(entries) = visible.get(start as usize * 4..end as usize * 4) else {
                invalid += 1;
                continue;
            };
            let Some(canonical) = self.source(mesh, &cmd, frame) else {
                invalid += 1;
                continue;
            };
            let mut actors = BTreeMap::new();
            let mut duplicate = false;
            for (i, word) in entries.chunks_exact(4).enumerate() {
                let entry = u32::from_le_bytes(word.try_into().unwrap());
                let id = entry & 0x0fff_ffff;
                let lod = entry >> 28;
                let Some((a, _)) = frame.actors.get(&id) else {
                    unsupported += 1;
                    continue;
                };
                if self
                    .models
                    .get(a.model as usize)
                    .and_then(|m| m.get(lod as usize))
                    != Some(&mesh)
                    || a.flags & eo_agents::AGENT_HERO_CLAIMED != 0
                {
                    unsupported += 1;
                    continue;
                }
                duplicate |= actors.insert(id, (a, lod, start + i as u32)).is_some();
            }
            if duplicate {
                invalid += 1;
                continue;
            }
            if actors.is_empty() {
                continue;
            }
            let multiple = actors.len() > 1;
            shared += usize::from(multiple);
            total += actors.len();
            let m = source.geometry;
            let materials = source.materials(canonical, count);
            let mut ordered: Vec<_> = actors.into_iter().collect();
            ordered
                .sort_by_key(|(id, _)| (player != Some(*id), !rays.iter().any(|p| p.agent == *id)));
            for (id, (a, lod, instance)) in ordered.into_iter().take(MAX_ACTORS) {
                let traced = rays
                    .iter()
                    .find(|p| p.agent == id && p.model == a.model && p.pos == a.pos);
                let is_player = player == Some(id);
                let ray = traced.map(|p| {
                    let same = p.lod == lod && p.live.is_none()
                        && p.key.first_index == m.first_index && p.key.index_count == m.index_count
                        && i64::from(p.key.src_first) + i64::from(p.key.index_shift) == i64::from(m.base_vertex);
                    json!({"slot":p.slot,"lod":p.lod,"first_index":p.key.first_index,"indices":p.key.index_count,
                           "same_source_includes_camera_span":same,"same_pose_input":same,
                           "intersection_pixels":Value::Null})
                });
                let item = json!({
                    "agent_index":id,"player":is_player,"model":a.model,"mesh":mesh,
                    "lod":lod,"instance":instance,"command_instances":instances,
                    "first_index":first,"source_first_index":canonical,"indices":count,"base_vertex":m.base_vertex,
                    "streamed":first != canonical,"rig":m.pad,"pose":pose(a),"materials":materials,
                    "velocity":frame.motion(stamp,id,m.pad),"ray":ray,
                });
                rows.push(((!is_player, !multiple, mesh, traced.is_none(), id), item));
            }
        }
        rows.sort_by_key(|(key, _)| *key);
        let evidence: Vec<_> = rows.into_iter().take(MAX_ACTORS).map(|(_, v)| v).collect();
        json!({
            "source":stamp.json(),"generation":frame.pages.as_ref().map(|p|p.generation),
            "shared_mesh_commands":shared,"matched_instances":total,"invalid_commands":invalid,
            "unverified_instances":unsupported,"actors":evidence,
            "scope":"Opaque LOD0/1 person skin submissions with a registered trace source. Actor indices belong to this upload. No pixel, ray-hit, or garment color measurements."
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rt_match::SkinKey;
    use eo_agents::{AgentMaterial, AgentVertex, GpuModel, M_ROLE_BODY_SKIN, M_ROLE_CLOTH};

    fn fixture() -> (Catalog, Frame, Stamp, SkinPick) {
        let mut lib = Library::default();
        lib.models.push(GpuModel {
            class: eo_agents::CLASS_PERSON,
            meshes: [0; 4],
            ..Default::default()
        });
        lib.meshes.push(GpuMesh {
            index_count: 6,
            base_vertex: -1,
            pad: [8, 1, 1],
            ..Default::default()
        });
        lib.indices.extend([1, 2, 3, 4, 5, 6]);
        for (i, role) in [M_ROLE_BODY_SKIN, M_ROLE_CLOTH].into_iter().enumerate() {
            lib.materials.push(AgentMaterial {
                flags: role << eo_agents::M_PERSON_ROLE_SHIFT,
                ..Default::default()
            });
            lib.vertices.extend(
                [AgentVertex {
                    tag: eo_agents::tag_with_role(i as u32, 0, role),
                    weights: [255, 0, 0, 0],
                    ..Default::default()
                }; 3],
            );
        }
        let catalog = Catalog::new(&lib);
        let mut frame = Frame::default();
        let actors = [0., 2.].map(|x| GpuAgent {
            pos: [x, 0., 1.],
            scale: 1.,
            anim: x / 4.,
            ..Default::default()
        });
        let candidates = [0, 1].map(|agent| SkinCand {
            player_center: None,
            agent,
            model: 0,
            pos: actors[agent as usize].pos,
            scale: 1.,
            color_flags: [1.; 4],
        });
        frame.upload(&actors, &candidates, |i| {
            (i == 0).then_some((GpuAgent::default(), 0))
        });
        let stamp = Stamp {
            epoch: 4,
            frame: 5,
            upload: 3,
            palette: 9,
        };
        frame.velocity(stamp, true, &[[1.; 4]; 3], &[[0.; 4]; 3]);
        let ray = SkinPick {
            live: None,
            slot: 6,
            agent: 0,
            model: 0,
            lod: 0,
            key: SkinKey {
                src_first: 0,
                vcount: 6,
                first_index: 0,
                index_count: 6,
                index_shift: -1,
                col_off: 0,
            },
            pos: actors[0].pos,
            radius: 2.,
            color_flags: [1.; 4],
        };
        (catalog, frame, stamp, ray)
    }

    #[test]
    fn skeletal_clip_joins_weighted_cloth_skin_shared_instances_and_current_history() {
        let (catalog, frame, stamp, ray) = fixture();
        let command = [6u32, 2, 0, (-1i32) as u32, 1];
        let visible = [0u32, 1, 0];
        let report = catalog.rows(
            &frame,
            stamp,
            Some(0),
            &[ray],
            bytemuck::cast_slice(&command),
            bytemuck::cast_slice(&visible),
        );
        assert_eq!(report["shared_mesh_commands"], 1);
        assert_eq!(report["matched_instances"], 2);
        let player = &report["actors"][0];
        assert_eq!(player["instance"], 2);
        assert_eq!(player["materials"]["weighted_cloth_triangles"], 1);
        assert_eq!(player["materials"]["weighted_skin_triangles"], 1);
        assert_eq!(player["velocity"]["mode"], "live_palette");
        assert_eq!(player["velocity"]["changed_live_palette_rows"], 3);
        assert_eq!(player["ray"]["same_pose_input"], true);
        let other = &report["actors"][1];
        assert_eq!(other["pose"]["walk_phase"], 0.5);
        assert_eq!(other["velocity"]["mode"], "no_valid_history");
        assert!(other["ray"].is_null());
    }

    #[test]
    fn skeletal_clip_unknown_materials_do_not_claim_garment_coverage() {
        let (mut catalog, frame, stamp, _) = fixture();
        catalog.meshes.get_mut(&0).unwrap().runs = vec![(6, None)];
        let command = [6u32, 1, 0, u32::MAX, 0];
        let rows = catalog.rows(
            &frame,
            stamp,
            Some(0),
            &[],
            bytemuck::cast_slice(&command),
            bytemuck::cast_slice(&[0u32]),
        );
        let materials = &rows["actors"][0]["materials"];
        assert_eq!(materials["unclassified_triangles"], 2);
        assert!(materials["weighted_skin_triangles"].is_null());
        assert!(materials["weighted_cloth_triangles"].is_null());
    }

    #[test]
    fn skeletal_clip_refuses_stale_history_wrong_rays_and_corrupt_draws() {
        let (catalog, frame, stamp, mut ray) = fixture();
        let changed = Stamp {
            palette: 10,
            ..stamp
        };
        ray.key.index_shift = 1;
        let rows = |cmd: &[u32], visible: &[u32]| {
            catalog.rows(
                &frame,
                changed,
                Some(0),
                &[ray],
                bytemuck::cast_slice(cmd),
                bytemuck::cast_slice(visible),
            )
        };
        let cloth = [3, 1, 3, u32::MAX, 0];
        let shortened = rows(&cloth, &[0]);
        let player = &shortened["actors"][0];
        assert!(player["velocity"].is_null());
        assert_eq!(player["ray"]["same_pose_input"], false);
        assert_eq!(player["materials"]["weighted_cloth_triangles"], 1);
        assert_eq!(player["materials"]["weighted_skin_triangles"], 0);
        for invalid in [
            [3, 1, 1, u32::MAX, 0],
            [3, 1, 0, 0, 0],
            [6, 1, 3, u32::MAX, 0],
            [3, 1, 0, u32::MAX, u32::MAX],
            [3, 2, 0, u32::MAX, 0],
        ] {
            let bad = rows(&invalid, &[0, 0]);
            assert_eq!(bad["invalid_commands"], 1);
            assert_eq!(bad["matched_instances"], 0);
        }
        assert_eq!(rows(&cloth, &[7])["unverified_instances"], 1);
    }
}
