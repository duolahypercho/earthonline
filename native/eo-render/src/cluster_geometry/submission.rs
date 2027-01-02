//! Bridge from producer identities to this frame's already placed scene
//! geometry. Positions and object bounds must share the same local Y-up metre
//! frame. Placement, material registration and resource lifetime stay upstream.

use super::{Cooked, cook_nanite_cached, cook_shared_cached};
use crate::{
    authored::{
        F_ALPHA_MASK, F_BLEND, F_GLASS, F_HOUSE_SPECIAL, F_STREET, F_THIN_GLASS, F_UV0_MAPS, MaterialTable,
    },
    scene::{self, GpuObject, ObjectKind, Vertex},
};
use std::{
    collections::{HashMap, HashSet},
    path::Path,
    sync::Arc,
};

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct Key {
    pub source: Arc<str>,
    pub object: u64,
    pub part: u32,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Primitive {
    pub key: Key,
    pub revision: [u8; 32],
    /// The scene object owns the exact index range, signed base and bounds.
    pub scene_id: u32,
    pub original_material: u32,
    /// Actual draw material after registration, including any kit palette offset.
    pub resolved_material: u32,
    /// Only set for static, baked positions. Animated objects need separate poses.
    pub rigid: bool,
}

impl Primitive {
    /// Immutable authored morphs change only when the verified asset changes.
    /// The full revision and placement key are checked alongside this serial.
    pub(crate) fn baked_serial(&self) -> u64 {
        u64::from_le_bytes(self.revision[..8].try_into().unwrap())
    }
}

pub mod animated;
pub(crate) mod displacement;
mod placed;
pub(crate) mod skinned;
pub use placed::{BakedPose, Frame, Registration, State};

#[derive(Debug)]
pub struct Batch<'a> {
    pub object_ids: Vec<u32>,
    pub uv0_objects: Vec<u32>,
    by_id: HashMap<u32, Registration<'a>>,
}

impl<'a> Batch<'a> {
    pub fn lookup(&self, scene_id: u32) -> Option<&'a Primitive> {
        self.registration(scene_id)
            .filter(|r| r.state != State::Ordinary)
            .map(|r| r.primitive)
    }

    /// Includes fallback owners, so a missing pose or material switch can
    /// be reconciled with the producer without remapping scene IDs.
    pub fn registration(&self, scene_id: u32) -> Option<Registration<'a>> {
        self.by_id.get(&scene_id).copied()
    }
}

enum Route {
    Ordinary,
    Static,
    Uv0,
}

/// True only for materials whose fragments always participate in opaque
/// depth. glTF base-color maps carry their own alpha mode in the extension
/// rows, independently of the parent flags and base color factor.
pub fn opaque_material(
    rows: &[crate::authored::GpuMaterial],
    id: usize,
) -> Result<bool, &'static str> {
    let m = rows.get(id).ok_or("material outside active table")?;
    if m.flags & (F_BLEND | F_ALPHA_MASK | F_GLASS | F_THIN_GLASS | F_HOUSE_SPECIAL | F_STREET) != 0
        || m.base[3] != 1.
    {
        return Ok(false);
    }
    if m.emissive[3] >= 0. {
        return Ok(true);
    }
    let link = -m.emissive[3];
    if link.fract() != 0. || link as usize >= rows.len().saturating_sub(1) {
        return Err("incomplete glTF material link");
    }
    let record = link as usize;
    let n = usize::try_from(-1i64 - i64::from(rows[record].layer))
        .map_err(|_| "invalid glTF map count")?;
    let descriptors = rows[record + 1..]
        .get(..n)
        .ok_or("incomplete glTF map descriptors")?;
    // pbr_core in gltf_maps.wgsl discards masked samples, and uses the
    // sampled alpha for blend. Only -2 is the opaque base color mode.
    Ok(descriptors
        .iter()
        .all(|d| d.emissive[3] != 14. || d.rough_flatten == -2.))
}

/// Direct UV0 cutouts the city can sample before writing visibility. Other
/// alpha modes, layered glTF maps and material overrides retain ordinary draws.
pub fn camera_cutout(o: &GpuObject, rows: &[crate::authored::GpuMaterial]) -> bool {
    (o.kind == ObjectKind::Model as u32
        || (o.kind == ObjectKind::Landmark as u32 && o.lod_role == scene::LOD_PARK_AAA))
        && o.copy == 0
        && rows.get(o.material as usize).is_some_and(|m| {
            m.flags == (F_UV0_MAPS | F_ALPHA_MASK)
                && m.layer >= 0 && m.emissive[3] >= 0.
                && m.base[3] > 0. && m.base[3] <= 1.
        })
}

/// A single card still needs an open topology. Indexed sheets spanning
/// multiple leaves instead keep every original face pinned. In both cases
/// the hardware visibility shader must read direct finite UV0 coordinates.
pub fn exact_cutout_source(o: &GpuObject, vertices: &[Vertex], indices: &[u32]) -> bool {
    let Some(end) = o.first_index.checked_add(o.index_count) else { return false };
    let Some(source) = indices.get(o.first_index as usize..end as usize) else { return false };
    if source.is_empty() || source.len() % 3 != 0 {
        return false;
    }
    let single = source.len() <= 3 * super::CLUSTER_TRIANGLES;
    let mut incidence = HashMap::<[u32; 5], u8>::new();
    source.iter().all(|&i| {
        let Some(at) = i.checked_add_signed(o.base_vertex) else { return false };
        let Some(&v) = vertices.get(at as usize) else { return false };
        if single {
            let n = incidence.entry(bytemuck::cast(v)).or_default();
            *n += 1;
            if *n > 2 { return false; }
        }
        !moves_in_shader(o.object_kind(), &v)
            && v.pos.iter().all(|x| x.is_finite())
            && super::uv_lanes(v.color).iter().all(|f| f.is_finite())
    })
}

/// Moving escalator vertices are reposed by draw.wgsl after the static
/// hierarchy was built. Their authored bounds cannot cull that motion.
pub(crate) fn moves_in_shader(kind: u32, v: &Vertex) -> bool {
    let tag = (v.normal >> 24) as i8;
    (kind == ObjectKind::Model as u32 && tag == 26)
        || ((kind == ObjectKind::Landmark as u32 || kind == ObjectKind::LandmarkNoShadow as u32) && tag == crate::escalators::ESC_TAG_BYTE)
}

fn route(
    p: &Primitive,
    o: &GpuObject,
    vertices: &[Vertex],
    indices: &[u32],
    materials: &MaterialTable,
    pose: Option<&BakedPose<'_>>,
) -> Result<Route, &'static str> {
    let kind = o.object_kind();
    let kit = kind == ObjectKind::Kit as u32;
    let model = kind == ObjectKind::Model as u32 || kind == ObjectKind::Landmark as u32;
    let supported = if kit {
        matches!(o.lod_role, scene::LOD_ALWAYS | scene::LOD_KIT_NEAR)
            && !crate::kit::is_glass_part(o)
    } else {
        (model || kind == ObjectKind::Building as u32)
            && matches!(
                o.lod_role,
                scene::LOD_ALWAYS | scene::LOD_NEAR | scene::LOD_LANDMARK_NEAR
            )
    };
    // High kind bits include the blend flag and special vertex encodings.
    if crate::rigid_vegetation::grove::is_source(o) || (!p.rigid && pose.is_none()) || !supported || kind != o.kind || o.copy != 0 || o.index_count < 12 {
        return Ok(Route::Ordinary);
    }
    if o.index_count % 3 != 0 {
        return Err("static object has an incomplete triangle");
    }
    let end = o
        .first_index
        .checked_add(o.index_count)
        .ok_or("index range overflow")?;
    let indices = indices
        .get(o.first_index as usize..end as usize)
        .ok_or("index range outside scene")?;
    let vertex = |index: u32| {
        index
            .checked_add_signed(o.base_vertex)
            .and_then(|i| vertices.get(i as usize))
            .ok_or("base-adjusted index outside scene")
    };
    // draw.wgsl adds the top color byte to the palette base for kind 5.
    // A multi-material kit draw stays with its existing kit owner.
    let offset = if kit {
        vertex(indices[0])?.color >> 24
    } else {
        0
    };
    let id = o
        .material
        .checked_add(offset)
        .ok_or("material index overflow")? as usize;
    if !opaque_material(&materials.gpu, id)? {
        return Ok(Route::Ordinary);
    }
    let m = &materials.gpu[id];
    let mut mapped = model && m.flags & F_UV0_MAPS != 0;
    if model && materials.gltf_materials && m.emissive[3] < 0.0 {
        mapped |= materials.uses_gltf_uv0(id);
    }
    if (0..3).any(|i| !o.min[i].is_finite() || !o.max[i].is_finite() || o.min[i] > o.max[i]) {
        return Err("invalid static object bounds");
    }
    for &i in indices {
        let v = vertex(i)?;
        if let Some(pose) = pose {
            let absolute = i.checked_add_signed(o.base_vertex).ok_or("bad posed vertex")?;
            if !pose.matches(absolute, v) {
                return Ok(Route::Ordinary);
            }
        }
        if moves_in_shader(kind, v) || (kit && v.color >> 24 != offset) {
            return Ok(Route::Ordinary);
        }
        if (0..3).any(|axis| !(o.min[axis]..=o.max[axis]).contains(&v.pos[axis])) {
            return Err("non-finite or out-of-bounds static vertex");
        }
        // Packed glTF UV-pair IDs use a non-finite half. The reducer only
        // accepts two direct finite UV0 lanes, so retain the original draw.
        if mapped && (v.color & 0x7c00 == 0x7c00 || v.color & 0x7c00_0000 == 0x7c00_0000) {
            return Ok(Route::Ordinary);
        }
    }
    if id != p.resolved_material as usize {
        return Err("stale resolved material");
    }
    Ok(if mapped { Route::Uv0 } else { Route::Static })
}

/// Preserve producer order. A malformed submission fails before any replacement.
/// A valid but unsupported primitive stays in the ordinary draw list.
pub fn validate<'a>(
    vertices: &[Vertex],
    indices: &[u32],
    objects: &[GpuObject],
    materials: &MaterialTable,
    primitives: &'a [Primitive],
) -> Result<Batch<'a>, &'static str> {
    validate_frame(vertices, indices, objects, materials, primitives, None)
}

pub(crate) fn validate_frame<'a>(
    vertices: &[Vertex],
    indices: &[u32],
    objects: &[GpuObject],
    materials: &MaterialTable,
    primitives: &'a [Primitive],
    frame: Option<Frame<'_>>,
) -> Result<Batch<'a>, &'static str> {
    let mut poses = HashMap::new();
    if let Some(frame) = frame {
        for pose in frame.poses {
            if pose.serial == frame.serial && !pose.owner.rigid
                && poses.insert(pose.owner.scene_id, pose).is_some()
            {
                return Err("ambiguous baked pose");
            }
        }
    }
    let mut keys = HashSet::new();
    let mut by_id = HashMap::new();
    for p in primitives {
        if p.key.source.trim().is_empty()
            || !keys.insert(&p.key)
            || by_id.insert(p.scene_id, Registration { primitive: p, state: State::Ordinary }).is_some()
        {
            return Err("missing source or ambiguous primitive identity");
        }
    }
    let mut object_ids = Vec::new();
    let mut uv0_objects = Vec::new();
    for p in primitives {
        let o = objects
            .get(p.scene_id as usize)
            .ok_or("primitive outside scene")?;
        let pose = poses.get(&p.scene_id).copied().filter(|pose| pose.owner == p);
        match route(p, o, vertices, indices, materials, pose)? {
            Route::Ordinary => continue,
            Route::Uv0 => uv0_objects.push(p.scene_id),
            Route::Static => {}
        }
        by_id.get_mut(&p.scene_id).unwrap().state = match pose {
            Some(pose) => State::Posed(pose.serial),
            None => State::Rigid,
        };
        object_ids.push(p.scene_id);
    }
    Ok(Batch {
        object_ids,
        uv0_objects,
        by_id,
    })
}

/// The geometry cache is keyed by submitted bytes. Identity and content
/// revision are always looked up from this submission, even on a cache hit.
pub fn validate_and_cook<'a>(
    vertices: &[Vertex],
    indices: &[u32],
    objects: &[GpuObject],
    materials: &MaterialTable,
    primitives: &'a [Primitive],
    cache_dir: Option<&Path>,
    nanite_pages: bool,
) -> anyhow::Result<(Batch<'a>, Cooked)> {
    cook_frame(vertices, indices, objects, materials, primitives, cache_dir, nanite_pages, None)
}

/// Explicitly baked poses use the same shared pages as rigid parts for
/// this frame only. Their changing vertices must not fill the persistent
/// static cache. A frame with no admitted poses still uses that cache.
#[allow(clippy::too_many_arguments)]
pub fn cook_frame<'a>(
    vertices: &[Vertex],
    indices: &[u32],
    objects: &[GpuObject],
    materials: &MaterialTable,
    primitives: &'a [Primitive],
    cache_dir: Option<&Path>,
    nanite_pages: bool,
    frame: Option<Frame<'_>>,
) -> anyhow::Result<(Batch<'a>, Cooked)> {
    let batch = validate_frame(vertices, indices, objects, materials, primitives, frame)
        .map_err(anyhow::Error::msg)?;
    let cache_dir = cache_dir.filter(|_| {
        !batch.by_id.values().any(|r| matches!(r.state, State::Posed(_)))
    });
    let cooked = if nanite_pages {
        cook_nanite_cached(
            vertices,
            indices,
            objects,
            &batch.object_ids,
            cache_dir,
            &batch.uv0_objects,
        )?
    } else {
        cook_shared_cached(vertices, indices, objects, &batch.object_ids, cache_dir)?
    };
    anyhow::ensure!(
        cooked.object_ids == batch.object_ids,
        "static cook changed the submitted object list"
    );
    Ok((batch, cooked))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::authored::{GpuMaterial, pack_uv0_f16};

    fn primitive(scene_id: u32, source: &str) -> Primitive {
        Primitive {
            key: Key {
                source: source.into(),
                object: u64::MAX,
                part: 3,
            },
            revision: [scene_id as u8; 32],
            scene_id,
            original_material: 19,
            resolved_material: scene_id,
            rigid: true,
        }
    }

    fn mesh() -> ([Vertex; 4], Vec<u32>, [GpuObject; 2], MaterialTable) {
        let vertices = [[0., 0., 0.], [1., 0., 0.], [0., 1., 0.], [0., 0., 1.]].map(|pos| Vertex {
            pos,
            normal: 0,
            color: pack_uv0_f16([pos[0], pos[1]]),
        });
        let faces = [0, 2, 1, 1, 2, 3, 0, 1, 3, 0, 3, 2];
        let mut indices = faces.to_vec();
        indices.extend(faces.map(|i| i + 1));
        let a = GpuObject::new(ObjectKind::Model, [0.; 3], [1.; 3], 0, 12, 0);
        let b = GpuObject {
            first_index: 12,
            base_vertex: -1,
            material: 1,
            ..a
        };
        let mut table = MaterialTable::new();
        table.gpu.push(GpuMaterial {
            flags: F_UV0_MAPS,
            ..GpuMaterial::vertex_colour()
        });
        (vertices, indices, [a, b], table)
    }

    #[test]
    fn two_sources_keep_original_ids_and_signed_base_through_both_cooks() {
        let (v, i, o, t) = mesh();
        let parts = [primitive(1, "fig"), primitive(0, "block")];
        for on in [false, true] {
            let (batch, cooked) = validate_and_cook(&v, &i, &o, &t, &parts, None, on).unwrap();
            assert_eq!(batch.object_ids, [1, 0]);
            assert_eq!(batch.uv0_objects, [1]);
            assert_eq!(cooked.object_ids, batch.object_ids);
            assert!(!cooked.clusters.is_empty());
            for c in &cooked.clusters {
                let p = batch.lookup(c.object_id).unwrap();
                assert_eq!(p.key, parts[1 - c.object_id as usize].key);
                assert_eq!(p.revision, [c.object_id as u8; 32]);
                assert_eq!(p.original_material, 19);
                assert_eq!(p.resolved_material, o[c.object_id as usize].material);
            }
        }
    }

    #[test]
    fn nanite_mixed_import_roundtrips_instances_baked_pose_and_fallback_bindings() {
        use crate::cluster_geometry::{decode,encode,shared};
        let (v,indices,[a,b],materials) = mesh();
        let mut vertices=v.to_vec();
        vertices.extend(v.map(|mut vertex| {
            vertex.pos[0]+=5.;
            vertex
        }));
        let mut pose=v;
        pose[2].pos[1]=0.75;
        vertices.extend(pose);
        let objects=[a,b,GpuObject{base_vertex:4,min:[5.,0.,0.],max:[6.,1.,1.],..a},
            GpuObject{base_vertex:7,..b},a];
        let mut parts:Vec<_>=(0..5).map(|i| {
            let mut p=primitive(i,"assembly");
            p.key.object=100+u64::from(i/2);
            p.key.part=i%2;
            p.resolved_material=i%2;
            p.original_material=50+i%2;
            p.rigid=i<3;
            p
        }).collect();
        parts[2].revision=parts[0].revision;
        let owner=parts[3].clone();
        let poses=[BakedPose{owner:&owner, serial:17, first_vertex:8, vertices:&pose}];
        let (batch,cooked)=cook_frame(&vertices,&indices,&objects,&materials,&parts,None,true,
            Some(Frame{serial:17,poses:&poses})).unwrap();
        assert!(cooked.page_report.applied);
        assert_eq!(batch.object_ids,[0,1,2,3]);
        assert_eq!(batch.uv0_objects,[1,3]);
        assert!(batch.lookup(4).is_none());
        for (i,p) in parts.iter().enumerate() {
            let r=batch.registration(i as u32).unwrap();
            assert_eq!(r.primitive,p);
            assert_eq!(r.state, match i { 0..=2 => State::Rigid, 3 => State::Posed(17), _ => State::Ordinary });
        }
        let copy=decode(&encode(&cooked,&[7;32]),&[7;32]).unwrap();
        assert_eq!(copy.object_ids,batch.object_ids);
        let mut corners=vec![Vec::new();4];
        for c in copy.clusters.iter().filter(|c| c.children==0) {
            let id=c.object_id as usize;
            let part=batch.lookup(c.object_id).unwrap();
            let o=objects[id];
            assert_eq!(part.resolved_material,o.material);
            for &offset in shared::faces(&copy,c) {
                let first=(o.first_index+offset) as usize;
                for &index in &indices[first..first+3] {
                    corners[id].push(vertices[index.checked_add_signed(o.base_vertex).unwrap() as usize]);
                }
            }
        }
        for (id,actual) in corners.iter().enumerate() {
            let base=[0,0,4,8][id];
            let expected:Vec<_>=indices[..12].iter().map(|&i|vertices[base+i as usize]).collect();
            assert_eq!(actual,&expected);
        }
        // No implicit use of stale positions, producer revisions or pose banks.
        let mut revised=owner.clone();
        revised.revision=[99;32];
        for (serial,owner,positions) in [(16,&owner,&pose),(17,&revised,&pose),(17,&owner,&v)] {
            let poses=[BakedPose{owner,serial,first_vertex:8,vertices:positions}];
            let (batch,cooked)=cook_frame(&vertices,&indices,&objects,&materials,&parts,None,true,
                Some(Frame{serial:17,poses:&poses})).unwrap();
            assert_eq!(batch.registration(3).unwrap().state,State::Ordinary);
            assert!(batch.lookup(3).is_none());
            assert_eq!(cooked.object_ids,[0,1,2]);
        }
    }

    #[test]
    fn malformed_or_ambiguous_submissions_are_rejected() {
        let (v, i, o, t) = mesh();
        let p = primitive(0, "fig");
        let mut q = primitive(1, "fig");
        assert!(validate(&v, &i, &o, &t, &[p.clone(), q.clone()]).is_err());
        q.key.part += 1;
        q.scene_id = p.scene_id;
        assert!(validate(&v, &i, &o, &t, &[p.clone(), q]).is_err());
        for bad in [
            GpuObject {
                first_index: u32::MAX,
                ..o[0]
            },
            GpuObject {
                index_count: 13,
                ..o[0]
            },
            GpuObject {
                base_vertex: -1,
                ..o[0]
            },
            GpuObject {
                base_vertex: i32::MAX,
                ..o[0]
            },
            GpuObject {
                max: [0.5; 3],
                ..o[0]
            },
            GpuObject {
                min: [f32::NAN; 3],
                ..o[0]
            },
            GpuObject {
                material: 1,
                ..o[0]
            },
            GpuObject {
                material: u32::MAX,
                ..o[0]
            },
        ] {
            assert!(validate(&v, &i, &[bad], &t, std::slice::from_ref(&p)).is_err());
        }
    }

    #[test]
    fn ordinary_draws_are_excluded_individually() {
        let (v, i, mut o, mut t) = mesh();
        let mut parts = [primitive(0, "a"), primitive(1, "b")];
        for flag in [
            F_ALPHA_MASK,
            F_BLEND,
            F_GLASS,
            F_THIN_GLASS,
            F_HOUSE_SPECIAL,
            F_STREET,
        ] {
            t.gpu[1].flags = flag | F_UV0_MAPS;
            let b = validate(&v, &i, &o, &t, &parts).unwrap();
            assert_eq!(b.object_ids, [0]);
            assert!(b.lookup(1).is_none() && b.uv0_objects.is_empty());
        }
        t.gpu[1].flags = F_UV0_MAPS;
        parts[1].rigid = false;
        assert_eq!(validate(&v, &i, &o, &t, &parts).unwrap().object_ids, [0]);
        parts[1].rigid = true;
        o[1].kind |= scene::BLEND_BIT;
        assert_eq!(validate(&v, &i, &o, &t, &parts).unwrap().object_ids, [0]);
    }

    #[test]
    fn gltf_direct_uvs_and_uv_pair_indirection_are_distinct() {
        let (mut v, i, o, mut t) = mesh();
        let parts = [primitive(0, "a"), primitive(1, "b")];
        t.gltf_materials = true;
        t.gpu[1].flags = 0;
        t.gpu[1].emissive[3] = -2.;
        assert!(validate(&v, &i, &o, &t, &parts).is_err());
        t.gpu.extend([GpuMaterial::vertex_colour(); 2]);
        t.gpu[2].layer = -2;
        assert_eq!(validate(&v, &i, &o, &t, &parts).unwrap().uv0_objects, [1]);
        v[0].color = 0x7c00_0001;
        assert_eq!(validate(&v, &i, &o, &t, &parts).unwrap().object_ids, [0]);
    }

    #[test]
    fn animated_step_tags_stay_in_the_ordinary_draw_even_with_negative_base() {
        let (mut v, i, mut o, t) = mesh();
        let p = [primitive(1, "step")];
        for (kind, tag) in [(ObjectKind::Model, 26), (ObjectKind::Landmark, 77)] {
            o[1].kind = kind as u32;
            v[3].normal = tag << 24;
            assert!(validate(&v, &i, &o, &t, &p).unwrap().object_ids.is_empty());
            v[3].normal = 0;
            assert_eq!(validate(&v, &i, &o, &t, &p).unwrap().object_ids, [1]);
        }
    }

    #[test]
    fn extension_mask_cannot_occlude_an_opaque_object_behind_it() {
        let (v, i, o, mut t) = mesh();
        let parts = [primitive(0, "back"), primitive(1, "front")];
        t.gltf_materials = true;
        t.gpu[1].flags = 0;
        t.gpu[1].emissive[3] = -2.;
        t.gpu.extend([GpuMaterial::vertex_colour(); 3]);
        t.gpu[2].layer = -3;
        t.gpu[3].emissive[3] = 16.;
        t.gpu[4].emissive[3] = 14.;
        for cutoff in [0., 0.5, 1., -1., f32::NAN] {
            t.gpu[4].rough_flatten = cutoff;
            assert_eq!(validate(&v, &i, &o, &t, &parts).unwrap().object_ids, [0]);
        }
        t.gpu[4].rough_flatten = -2.;
        assert_eq!(validate(&v, &i, &o, &t, &parts).unwrap().object_ids, [0, 1]);
        for invalid in [-4, i32::MIN, 0, i32::MAX] {
            t.gpu[2].layer = invalid;
            assert!(validate(&v, &i, &o, &t, &parts).is_err());
        }
    }

    #[test]
    fn kit_uses_vertex_alpha_as_a_palette_offset_only() {
        let (mut v, i, mut o, mut t) = mesh();
        o[0].kind = ObjectKind::Kit as u32;
        o[0].lod_role = scene::LOD_KIT_NEAR;
        let parts = [Primitive {
            resolved_material: 1,
            ..primitive(0, "kit")
        }];
        for vertex in &mut v {
            vertex.color = 0x0100_0000;
        }
        let b = validate(&v, &i, &o, &t, &parts).unwrap();
        assert_eq!(b.object_ids, [0]);
        assert!(b.uv0_objects.is_empty());
        t.gpu[1].flags = F_GLASS;
        assert!(
            validate(&v, &i, &o, &t, &parts)
                .unwrap()
                .object_ids
                .is_empty()
        );
        t.gpu[1].flags = 0;
        v[1].color = 0;
        assert!(
            validate(&v, &i, &o, &t, &parts)
                .unwrap()
                .object_ids
                .is_empty()
        );
    }
}
