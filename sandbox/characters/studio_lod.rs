// SPDX-License-Identifier: Apache-2.0
//! Indexed footwear on the two live portrait draws. The renderer labels its
//! reduced portrait LOD1. The ordinary distance tier in meshes[1] has a
//! different vertex stream, as do the extra vertices for ray tracing.
#[path = "studio_placement.rs"]
mod placement;
use anyhow::{Context, Result, ensure};
use eo_agents::{
    AgentVertex, HeroFrameOutput, M_ROLE_CLOTH,
    library::Library,
    pose_pool::{J_L_CALF, J_L_FOOT, J_R_FOOT, LIVE_POSE_JOINTS},
    vertex_role,
};
use glam::{Vec3, Vec4};
use serde_json::{Value, json};
use std::collections::BTreeMap;

// Preserve the bits of all inputs to shoe skinning. Mesh-local indices and
// UV seam copies can differ across levels. A key identifies one material
// point, including its weights, so coincident points can separate in motion.
type Points = BTreeMap<[u8; 20], [u8; 12]>;

fn xyz(p: [f32; 3]) -> [u8; 12] {
    let mut bytes = [0; 12];
    for (dst, x) in bytes.chunks_exact_mut(4).zip(p) {
        dst.copy_from_slice(&x.to_le_bytes());
    }
    bytes
}

fn key(v: &AgentVertex) -> [u8; 20] {
    let mut bytes = [0; 20];
    bytes[..12].copy_from_slice(&xyz(v.pos));
    bytes[12..16].copy_from_slice(&v.joints);
    bytes[16..].copy_from_slice(&v.weights);
    bytes
}

// people_skin_morph.wgsl normalizes the four decoded weights and rotates
// the scaled result after skinning. Only ordinary cloth corners reach here.
pub(super) fn skin(v: &AgentVertex, frame: &HeroFrameOutput) -> Result<Vec3> {
    let inst = &frame.instances[0];
    let point = Vec3::from(v.pos).extend(1.);
    let weights = v.weights.map(|w| f32::from(w) / 255.);
    let sum = weights.iter().sum::<f32>();
    ensure!(sum > 1e-4, "unweighted fitted shoe vertex");
    let inv = sum.recip();
    let mut local = Vec3::ZERO;
    for (joint, weight) in v.joints.into_iter().zip(weights) {
        if weight == 0. {
            continue;
        }
        let j = usize::from(joint);
        ensure!(j < LIVE_POSE_JOINTS, "invalid fitted shoe influence");
        let rows = &frame.live_bones[3 * j..3 * j + 3];
        let p = Vec3::from_array(std::array::from_fn(|i| Vec4::from(rows[i]).dot(point)));
        local += p * (weight * inv);
    }
    let p = local * inst.pos_scale[3].max(1e-4);
    let q = Vec3::from_slice(&inst.rot);
    let t = 2. * q.cross(p);
    let world = Vec3::from_slice(&inst.pos_scale) + (p + inst.rot[3] * t + q.cross(t));
    ensure!(world.is_finite(), "non-finite fitted shoe position");
    Ok(world)
}

/// Four columns of the final affine skin transform for each foot and
/// toe. A rolling tread can leave no common vertex on successive ticks.
/// These columns allow either contact to be measured on the other pose.
/// Track translation is restored by the receipt reader, once per tick.
fn foot_columns(frame: &HeroFrameOutput) -> [[[[f32; 3]; 4]; 2]; 2] {
    let inst = &frame.instances[0];
    let spin = Vec3::from_slice(&inst.rot);
    [J_L_FOOT, J_R_FOOT].map(|foot| {
        [foot, foot + 1].map(|joint| {
            std::array::from_fn(|column| {
                let p = Vec3::from_array(std::array::from_fn(|axis| {
                    frame.live_bones[3 * joint + axis][column]
                })) * inst.pos_scale[3].max(1e-4);
                let t = 2. * spin.cross(p);
                let w = p + inst.rot[3] * t + spin.cross(t);
                if column == 3 {
                    (w + Vec3::from_slice(&inst.pos_scale)).to_array()
                } else {
                    w.to_array()
                }
            })
        })
    })
}

/// The fitted tread uses only the two foot links. Extra influences
/// have no two-link reconstruction and produce no witness.
fn witness(v: &AgentVertex, foot: usize) -> Option<([f32; 3], f32)> {
    let mut w = [0u16; 2];
    for (joint, amount) in v.joints.into_iter().zip(v.weights) {
        if amount == 0 {
            continue;
        }
        let link = usize::from(joint).checked_sub(foot)?;
        *w.get_mut(link)? += u16::from(amount);
    }
    let sum = w[0] + w[1];
    if sum == 0 {
        return None;
    }
    Some((v.pos, f32::from(w[1]) / f32::from(sum)))
}

pub(super) fn measure(
    lib: &Library,
    model: u32,
    bind: &[[f32; 3]],
    frame: &HeroFrameOutput,
    take: Option<&super::Take>,
    travel: f64,
) -> Result<Value> {
    let cast = lib.meta.metahuman_actor.as_ref().context("missing cast")?;
    let actor = lib.models.get(model as usize).context("missing model")?;
    let near = cast
        .portrait_mesh_for(model)
        .context("missing reduced live portrait")?;
    let inst = frame.instances.first().context("missing live portrait")?;
    ensure!(
        actor.class == eo_agents::CLASS_PERSON
            && actor.joints as usize == LIVE_POSE_JOINTS
            && bind.len() == LIVE_POSE_JOINTS
            && cast.actor_bind(model) == Some(bind)
            && frame.instances.len() == 1
            && inst.rig_info[0] == 0
            && inst.rig_info[1] == actor.joints
            && frame.live_bones.len() == 3 * eo_agents::HERO_MAX_JOINTS,
        "expected one fully posed fitted portrait"
    );
    let measure_mesh = |id: u32, reduced: bool| -> Result<(Value, Points)> {
        let mesh = lib
            .meshes
            .get(id as usize)
            .context("missing portrait mesh")?;
        let base = usize::try_from(mesh.base_vertex)?;
        ensure!(
            mesh.pad[..2] == [actor.skeleton, actor.joints]
                && mesh.index_count > 0
                && mesh.index_count % 3 == 0
                && mesh.glass_count == 0,
            "unexpected portrait index or rig layout"
        );
        let first = mesh.first_index as usize;
        let indices = lib
            .indices
            .get(first..first + mesh.index_count as usize)
            .context("missing portrait indices")?;
        // The studio draw includes the optical shell. Record the dispatch
        // extent without it as well, for consumers using the atlas alone.
        // Unindexed vertices added for ray tracing never enter this sample.
        let opaque_count = *indices.iter().max().context("empty portrait")? as usize + 1;
        let count = cast
            .eye_overlay(id)
            .iter()
            .max()
            .map_or(opaque_count, |&last| opaque_count.max(last as usize + 1));
        let vertices = lib
            .vertices
            .get(base..base + count)
            .context("missing portrait vertices")?;
        let extra = lib
            .hero_extra
            .get(base..base + count)
            .context("missing portrait attributes")?;
        if !reduced {
            ensure!(
                base == inst.mesh_slice[0] as usize && count <= inst.mesh_slice[1] as usize,
                "live pose targets a different source mesh"
            );
        }
        let mut low = [f64::INFINITY; 2];
        let mut heel = [None::<f64>; 2];
        let mut forefoot = [None::<f64>; 2];
        let mut touching = [Vec::new(), Vec::new()];
        let mut material = [Vec::new(), Vec::new()];
        let stair = take.filter(|t| t.step != 0.);
        let mut placement = [placement::Placement::default(); 2];
        // UV seams can duplicate an indexed vertex. Count distinct contact
        // points per bind-space zone, independently of the low-water mark.
        let mut patches: [[std::collections::BTreeSet<[u8; 12]>; 2]; 2] = Default::default();
        let mut seen = vec![false; count];
        let mut checked = 0usize;
        let mut points = Points::new();
        for tri in indices.chunks_exact(3) {
            for &index in tri {
                let i = index as usize;
                let v = &vertices[i];
                if vertex_role(v.tag) != M_ROLE_CLOTH || v.pos[1] >= bind[J_L_CALF][1] {
                    continue;
                }
                // The first corner selects the opaque cloth pass. Reject
                // animated extensions that could override the skin rows.
                let first = tri[0] as usize;
                ensure!(
                    vertex_role(vertices[first].tag) == M_ROLE_CLOTH
                        && [first, i].into_iter().all(|k| {
                            matches!(u32::from(extra[k].attrs[3] & 15), 0 | M_ROLE_CLOTH)
                        })
                        && extra[i].morph_vertex == u32::MAX,
                    "unsupported shoe draw attributes"
                );
                if std::mem::replace(&mut seen[i], true) {
                    continue;
                }
                checked += 1;
                let p = skin(v, frame)?;
                points.insert(key(v), xyz(p.to_array()));
                let ground =
                    take.map_or(0., |a| a.ground(f64::from(p.z) + travel) - a.ground(travel));
                let gap = f64::from(p.y) - ground;
                let side = usize::from(v.pos[0] < 0.);
                low[side] = low[side].min(gap);
                if v.pos[1] <= 0.05 && let Some(t) = stair {
                    placement[side].point(
                        super::RUN,
                        t.step,
                        f64::from(p.z) + travel,
                        f64::from(p.y) + t.ground(travel),
                        gap,
                    );
                }
                // Track the same material zones through the pivot. A toe
                // touching the ground can conceal a raised heel. Classify
                // in bind space so turning the actor cannot swap the zones.
                let ankle = [J_L_FOOT, J_R_FOOT][side];
                if v.pos[2] <= bind[ankle][2] - 0.02 {
                    heel[side] = Some(heel[side].map_or(gap, |h| h.min(gap)));
                    if gap <= 1e-5 {
                        patches[side][0].insert(xyz(p.to_array()));
                    }
                }
                if v.pos[2] >= 0.5 * (bind[ankle][2] + bind[ankle + 1][2]) {
                    forefoot[side] = Some(forefoot[side].map_or(gap, |h| h.min(gap)));
                    if gap <= 1e-5 {
                        patches[side][1].insert(xyz(p.to_array()));
                    }
                }
                if gap <= 1e-5 {
                    touching[side].push((index, p.to_array()));
                    if let Some((point,weight))=witness(v,ankle){
                        material[side].push((index,point,weight));
                    }
                }
            }
        }
        ensure!(
            low.iter().all(|v| v.is_finite()),
            "missing indexed fitted footwear"
        );
        let bytes: Vec<u8> = points.keys().flatten().copied().collect();
        let posed: Vec<u8> = points.values().flatten().copied().collect();
        let mut receipt = json!({
            "low_m":low, "heel_low_m":heel, "forefoot_low_m":forefoot,
            "heel_points":patches.each_ref().map(|zones| zones[0].len()),
            "forefoot_points":patches.each_ref().map(|zones| zones[1].len()),
            "touching":touching, "vertices_checked":checked,
            "material":material,"foot_columns":foot_columns(frame),
            "mesh_id":id, "base_vertex":base, "vertex_count":count,
            "opaque_vertex_count":opaque_count, "reduced_live_mesh":reduced,
            "distinct_vertices":points.len(), "vertex_set_sha256":eo_assets::glb::sha256_hex(&bytes),
            "posed_sha256":eo_assets::glb::sha256_hex(&posed),
        });
        if let Some(t) = take.filter(|t| t.step != 0. || !t.profile_mm.is_empty()) {
            // Compare skin inputs and winding on the indexed outsole,
            // independent of vertex numbering, seam copies and face order.
            let mut soles = Vec::new();
            let mut surface_low = low;
            let mut edges = ProfileEdges::new(t, travel)?;
            for tri in indices.chunks_exact(3) {
                let corners = [0, 1, 2].map(|i| &vertices[tri[i] as usize]);
                if corners.iter().all(|v| vertex_role(v.tag) == M_ROLE_CLOTH && v.pos[1] <= 0.05) {
                    let [a, b, c] = corners.map(key);
                    soles.push([a, b, c].min([b, c, a]).min([c, a, b]));
                    let side = usize::from(corners[0].pos[0] < 0.);
                    let [p, q, r] = corners.map(|v| skin(v, frame));
                    let [p, q, r] = [p?.as_dvec3(), q?.as_dvec3(), r?.as_dvec3()];
                    for (u, v) in [(p, q), (q, r), (r, p)] {
                        surface_low[side] =
                            surface_low[side].min(edge_gap(t, travel, u, v));
                    }
                    if let Some(edges) = &mut edges {
                        let posed = [p, q, r];
                        for [i, j] in [[0, 1], [1, 2], [2, 0]] {
                            edges.record(vertices, [tri[i], tri[j]], [posed[i], posed[j]])?;
                        }
                    }
                }
            }
            soles.sort_unstable();
            receipt["sole_triangles_sha256"] =
                json!(eo_assets::glb::sha256_hex(bytemuck::cast_slice(&soles)));
            receipt["sole_triangles"] = json!(soles.len());
            // Keep raw point samples in low_m, including edge-only gaps.
            receipt["surface_low_m"] = json!(surface_low);
            if let Some(edges) = edges {
                receipt["edge_contacts"] = json!(edges.rows.map(|side| side.into_values().collect::<Vec<_>>()));
            }
            if let Some(t) = stair {
                receipt["placement"] = json!(placement.map(|p| p.report(super::RUN, t.step)));
            }
        }
        Ok((receipt, points))
    };
    let (lod0, full) = measure_mesh(actor.meshes[0], false)?;
    let (lod1, reduced) = measure_mesh(near, true)?;
    ensure!(
        lod0["base_vertex"] != lod1["base_vertex"],
        "duplicate portrait draw"
    );
    Ok(json!({
        "lod0":lod0, "lod1":lod1,
        "identical_vertex_set":full.keys().eq(reduced.keys()),
        "identical_positions":full == reduced,
    }))
}

// Intersections are identified by two mesh-local IDs and a profile
// knot. Distinct seam copies remain distinct, unlike a shared triangle edge.
struct ProfileEdges {
    // Profile index, longitudinal position and floor height in the same
    // translated world frame as skin() and the vertex contact witnesses.
    cuts: Vec<(usize, f64, f64)>,
    rows: [BTreeMap<([u32; 2], usize), Value>; 2],
}

impl ProfileEdges {
    fn new(t: &super::Take, travel: f64) -> Result<Option<Self>> {
        let heights = &t.profile_mm;
        if heights.is_empty() || t.step != 0. {
            return Ok(None);
        }
        ensure!(travel.is_finite() && t.grade == 0., "invalid grade-profile origin");
        let mut cuts = Vec::new();
        let last = heights.len() - 1;
        let origin = t.ground(travel);
        for (cut, &y) in heights.iter().enumerate() {
            // The profile is clamped at both ends. Only a change in slope
            // can make an interior extremum. Compare exact integer rises.
            let left = heights[cut.saturating_sub(1)];
            let right = heights[(cut + 1).min(last)];
            if 2 * i32::from(y) == i32::from(left) + i32::from(right) {
                continue;
            }
            let z = 0.25 * cut as f64;
            let floor = t.ground(z) - origin;
            ensure!(floor.is_finite(), "invalid profile cut");
            cuts.push((cut, z - travel, floor));
        }
        Ok((!cuts.is_empty()).then_some(Self { cuts, rows: Default::default() }))
    }

    fn record(
        &mut self, vertices: &[AgentVertex], mut ids: [u32; 2], mut posed: [glam::DVec3; 2],
    ) -> Result<()> {
        if ids[0] > ids[1] {
            ids.swap(0, 1);
            posed.swap(0, 1);
        }
        let [a, b] = posed;
        ensure!(a.is_finite() && b.is_finite(), "non-finite posed shoe edge");
        if ids[0] == ids[1] || a.z == b.z {
            return Ok(());
        }
        // The vertex pass already reports endpoints. A coplanar edge has
        // no single interior crossing, so never manufacture a midpoint.
        let first = self.cuts.partition_point(|&(_, z, _)| z <= a.z.min(b.z));
        for &(cut, z, floor) in &self.cuts[first..] {
            if z >= a.z.max(b.z) { break; }
            let u = (z - a.z) / (b.z - a.z);
            let mut point = a + (b - a) * u;
            point.z = z;
            let gap_m = point.y - floor;
            ensure!(u > 0. && u < 1. && point.is_finite() && gap_m.is_finite(),
                "invalid profile edge intersection");
            // Deeper penetration stays visible in the raw surface minimum.
            if gap_m.abs() > 1e-5 { continue; }
            let [lo, hi] = ids.map(|id| vertices.get(id as usize));
            let lo = lo.context("missing first shoe vertex")?;
            let hi = hi.context("missing second shoe vertex")?;
            let side = usize::from(lo.pos[0] < 0.);
            ensure!(side == usize::from(hi.pos[0] < 0.)
                && lo.pos.into_iter().chain(hi.pos).all(f32::is_finite),
                "invalid bind positions on profile edge");
            let ankle = [J_L_FOOT, J_R_FOOT][side];
            // Skin each endpoint in the next pose before applying u. A
            // single averaged toe weight would not track this material.
            let bind = [
                witness(lo, ankle).context("unsupported first shoe influence")?,
                witness(hi, ankle).context("unsupported second shoe influence")?,
            ];
            self.rows[side].entry((ids, cut)).or_insert_with(|| json!({
                "ids":ids, "bind":bind, "u":u, "point":point.to_array(), "gap_m":gap_m, "cut":cut,
                "posed":[a.to_array(),b.to_array()]
            }));
        }
        Ok(())
    }
}

// The gap over one plane is affine in each posed triangle. Corners
// alone miss a ridge or the higher side of a riser inside a mesh edge.
fn edge_gap(t: &super::Take, travel: f64, a: glam::DVec3, b: glam::DVec3) -> f64 {
    let stairs = t.step != 0.;
    let pitch = if stairs { super::RUN } else { 0.25 };
    let offset = if stairs { 0.5 * pitch } else { 0. };
    let mut i = ((a.z.min(b.z) + travel - offset) / pitch).ceil();
    let mut gap = f64::INFINITY;
    loop {
        let cut = offset + i * pitch;
        if cut > a.z.max(b.z) + travel {
            break;
        }
        let y = if a.z == b.z {
            a.y.min(b.y)
        } else {
            let u = ((cut - travel - a.z) / (b.z - a.z)).clamp(0., 1.);
            a.y + (b.y - a.y) * u
        };
        let top = if stairs {
            t.grade * cut + t.step * i + t.step.max(0.)
        } else {
            t.ground(cut)
        };
        gap = gap.min(y - (top - t.ground(travel)));
        i += 1.;
    }
    gap
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_shared_profile_crossing_has_one_ordered_pair_of_material_points() {
        use glam::DVec3;
        let mut t = super::super::Take::default();
        t.profile_mm = vec![0, 20, 0];
        let mut edges = ProfileEdges::new(&t, 0.125).unwrap().unwrap();
        let vertices = [0, 1].map(|i| AgentVertex {
            pos: [0.1, 0.01, 0.5 * i as f32],
            joints: [(J_L_FOOT + i) as u8, 0, 0, 0],
            weights: [255, 0, 0, 0],
            ..Default::default()
        });
        let a = DVec3::new(0.10, 0.01, 0.);
        let b = DVec3::new(0.14, 0.01, 0.5);
        edges.record(&vertices, [1, 0], [b, a]).unwrap();
        edges.record(&vertices, [0, 1], [a, b]).unwrap();
        assert_eq!(edges.rows[0].len(), 1);
        assert!(edges.rows[1].is_empty());
        let row = &edges.rows[0][&([0, 1], 1)];
        assert_eq!(row["ids"], json!([0, 1]));
        assert_eq!(row["bind"], json!([[vertices[0].pos, 0.], [vertices[1].pos, 1.]]));
        assert_eq!(row["posed"], json!([a.to_array(), b.to_array()]));
        assert_eq!(row["u"], 0.25);
        assert_eq!(row["point"][2], 0.125);
        assert_eq!(row["gap_m"], 0.);
        edges.rows[0].clear();
        edges.record(&vertices, [0, 1], [a, a.with_z(0.125)]).unwrap();
        edges.record(&vertices, [0, 1], [a, b.with_y(0.011)]).unwrap();
        assert!(edges.rows[0].is_empty());
        assert!(ProfileEdges::new(&t, f64::NAN).is_err());
        t.profile_mm = vec![0, 0];
        assert!(ProfileEdges::new(&t, 0.).unwrap().is_none());
        t.step = 0.15;
        t.profile_mm.clear();
        assert!(ProfileEdges::new(&t, 0.).unwrap().is_none());
    }

    #[test]
    fn indexed_edges_check_the_higher_tread_and_profile_crests() {
        use glam::DVec3;
        let mut take = super::super::Take::default();
        for step in [-0.15_f64, 0.15] {
            take.step = step;
            let a = DVec3::new(0., step.max(0.) - 0.002, 0.08);
            let b = DVec3::new(0., step.max(0.), 0.14);
            // The edge spans the first nosing at 0.16 m in world space.
            assert!((edge_gap(&take, 0.05, a, b) + 0.001).abs() < 1e-9);
            assert!((edge_gap(&take, 0.05, b, a) + 0.001).abs() < 1e-9);
            assert!(edge_gap(&take, 0., a, b).is_infinite());
        }
        take.step = 0.;
        take.profile_mm = vec![0, 20, 0];
        let a = DVec3::new(0., 0.015, 0.125);
        let b = DVec3::new(0., 0.015, 0.375);
        assert!((edge_gap(&take, 0., a, b) + 0.005).abs() < 1e-9);
    }

    #[test]
    fn indexed_shoe_points_ignore_uv_seams_and_preserve_skin_weights() {
        let corner = AgentVertex {
            pos: [1., 0., 0.],
            joints: [49, 50, 0, 0],
            weights: [170, 85, 0, 0],
            ..Default::default()
        };
        let mut seam = corner;
        seam.uv[0] ^= 1;
        assert_eq!(key(&corner), key(&seam));
        seam.weights.swap(0, 1);
        assert_ne!(key(&corner), key(&seam));

        let mut frame = HeroFrameOutput::default();
        frame.instances.push(eo_agents::HeroInstanceData {
            rot: [0., 1., 0., 0.],
            pos_scale: [1., 2., 3., 2.],
            ..Default::default()
        });
        frame
            .live_bones
            .resize(3 * eo_agents::HERO_MAX_JOINTS, [0.; 4]);
        for j in [49, 50] {
            frame.live_bones[3 * j] = [1., 0., 0., 0.];
        }
        frame.live_bones[3 * 50 + 1] = [0., 1., 0., 3.];
        assert!(
            skin(&corner, &frame)
                .unwrap()
                .distance(Vec3::new(-1., 4., 3.))
                < 1e-6
        );
        assert!(
            skin(&seam, &frame)
                .unwrap()
                .distance(Vec3::new(-1., 6., 3.))
                < 1e-6
        );
    }
}

/// Identity for the indexed opaque skin used by pose and draw receipts.
/// Hash the pose inputs once per loaded actor. Ignore repainting and UV
/// edits, which do not move a surface. The live knee remap is independent
/// of the ordinary vertex rows.
pub(super) fn skin_geometry(lib: &Library, model: u32) -> Result<Value> {
    let c = lib.meta.metahuman_actor.as_ref().context("missing fitted cast")?;
    let actor = lib.models.get(model as usize).context("missing fit")?;
    let Some(reduced) = c.portrait_mesh_for(model) else { return Ok(Value::Null) };
    let mut out=json!({});
    for (key,id) in [("lod0",actor.meshes[0]),("lod1",reduced)] {
        let mesh=lib.meshes.get(id as usize).context("bad skin mesh")?;
        let base=usize::try_from(mesh.base_vertex)?;
        let start=mesh.first_index as usize;
        let inds=lib.indices.get(start..start+mesh.index_count as usize).context("bad skin indices")?;
        let n=*inds.iter().max().context("empty skin")? as usize+1;
        let verts=lib.vertices.get(base..base+n).context("bad skin range")?;
        let extra=lib.hero_extra.get(base..base+n).context("bad extra range")?;
        let mut bytes=b"eo-studio:skin-geometry-v1".to_vec();
        bytes.extend(mesh.index_count.to_le_bytes());
        bytes.extend_from_slice(bytemuck::cast_slice::<_,u8>(inds));
        for (v,e) in verts.iter().zip(extra) {
            bytes.extend(xyz(v.pos));
            bytes.extend(v.normal[..3].iter().map(|&x| x as u8));
            bytes.extend(v.joints);
            bytes.extend(v.weights);
            bytes.extend(vertex_role(v.tag).to_le_bytes());
            bytes.extend(e.attrs);
            bytes.extend(e.morph_vertex.to_le_bytes());
        }
        let knees:BTreeMap<_,_>=c.knee_weights().filter_map(|(idx,w)| {
            let i=(idx as usize).checked_sub(base)?;
            (i<n).then_some((i as u32,w))
        }).collect();
        for (i,w) in knees { bytes.extend(i.to_le_bytes()); bytes.extend(w.joints); bytes.extend(w.weights); }
        out[key]=json!(eo_assets::glb::sha256_hex(&bytes));
    }
    Ok(out)
}
