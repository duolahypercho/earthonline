//! Earth raster-to-TLAS ownership for guarded, half-rate GI reprojection.
//! The public geometry layout is unchanged. A zero table entry always means
//! unknown, including every unregistered, transparent, dynamic and kit source.
use crate::rt_scene::{RtGeom, RtKey, TABLE_ENTRIES};
use crate::scene::{BLEND_BIT, GpuObject, ObjectKind};
use std::collections::HashMap;
use std::sync::atomic::{AtomicU8, Ordering};

/// The first submitted view establishes power. Only a transition
/// invalidates same-camera lighting, including prior opaque radiance.
#[derive(Default)]
pub(crate) struct LampState(AtomicU8);

impl LampState {
    pub(crate) fn changed(&self, powered: bool) -> bool {
        let current = 1 + u8::from(powered);
        let previous = self.0.swap(current, Ordering::Relaxed);
        previous != 0 && previous != current
    }
}

pub(crate) const BYTES: u64 = TABLE_ENTRIES as u64 * 4;

// Exact geometry range and shading material. Position-only matches cannot
// distinguish overlapping surfaces. Ambiguity within a registration fails shut.
type Range = (u32, u32, u32, u32);

pub(crate) struct Index(HashMap<Range, u32>);

impl Index {
    pub(crate) fn new(objects: &[GpuObject], first: u32) -> Self {
        let mut index = HashMap::new();
        for (offset, o) in objects.iter().enumerate() {
            if o.kind & (BLEND_BIT | 255) != ObjectKind::Model as u32
                || o.copy != 0
                || o.base_vertex < 0
                || o.index_count < 3
            {
                continue;
            }
            let slot = u32::try_from(offset)
                .ok()
                .and_then(|i| first.checked_add(i))
                .and_then(|i| i.checked_add(1))
                .unwrap_or(0);
            let key = (
                o.base_vertex as u32,
                o.first_index,
                o.index_count,
                o.material,
            );
            index.entry(key).and_modify(|s| *s = 0).or_insert(slot);
        }
        Self(index)
    }

    pub(crate) fn slot(&self, g: &RtGeom) -> u32 {
        if g.kind & (0x8000_0000 | 255) != ObjectKind::Model as u32 {
            return 0;
        }
        self.0
            .get(&(g.base_vertex, g.first_index, g.index_count, g.material))
            .copied()
            .unwrap_or(0)
    }
}

pub(crate) struct Owners {
    queue: wgpu::Queue,
    ids: wgpu::Buffer,
    objects: wgpu::Buffer,
    registered: HashMap<RtKey, Box<[u32]>>,
}

impl Owners {
    pub(crate) fn supported(l: &wgpu::Limits, object_bytes: u64) -> bool {
        // Worst temporal layout: scene 10 storage + card atlas, two owner
        // bindings, observation buffer. Four uniforms, TLAS and Metal's
        // runtime-length reservation leave ample space below 29 arguments.
        l.max_storage_buffers_per_shader_stage >= 14
            && l.max_uniform_buffers_per_shader_stage >= 4
            && l.max_bindings_per_bind_group >= 22
            && object_bytes.max(BYTES) <= u64::from(l.max_storage_buffer_binding_size)
            && BYTES <= l.max_buffer_size
    }

    pub(crate) fn new(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        objects: &wgpu::Buffer,
    ) -> Option<Self> {
        if !Self::supported(&device.limits(), objects.size())
            || !objects.usage().contains(wgpu::BufferUsages::STORAGE)
        {
            return None;
        }
        Some(Self {
            queue: queue.clone(),
            objects: objects.clone(),
            ids: device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("GI geometry to static raster owner"),
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                size: BYTES,
                mapped_at_creation: false,
            }),
            registered: HashMap::new(),
        })
    }

    pub(crate) fn buffers(&self) -> [wgpu::Buffer; 2] {
        [self.ids.clone(), self.objects.clone()]
    }

    pub(crate) fn forget(&mut self, k: RtKey) {
        self.registered.remove(&k);
    }

    pub(crate) fn register(&mut self, k: RtKey, geoms: &[RtGeom], index: &Index) {
        let slots: Box<[_]> = geoms.iter().map(|g| index.slot(g)).collect();
        if slots.iter().any(|&slot| slot != 0) {
            self.registered.insert(k, slots);
        }
    }

    pub(crate) fn upload(&self, k: RtKey, at: u32, len: u32) {
        let ids = upload_slots(self.registered.get(&k).map(AsRef::as_ref), len as usize);
        self.queue.write_buffer(
            &self.ids,
            4 * u64::from(at),
            bytemuck::cast_slice(ids.as_ref()),
        );
    }

    pub(crate) fn release(&self, k: RtKey, at: u32, len: u32) {
        // Every owned range is cleared before it can become an unknown
        // geometry. Queue ordering protects the previous submitted frame.
        if self.registered.contains_key(&k) {
            self.queue
                .write_buffer(&self.ids, 4 * u64::from(at), &vec![0; len as usize * 4]);
        }
    }
}

// All-or-none. An absent registration, stale length or retired key writes
// explicit zeroes even on the first use of a newly recycled table range.
fn upload_slots(slots: Option<&[u32]>, n: usize) -> std::borrow::Cow<'_, [u32]> {
    match slots {
        Some(ids) if ids.len() == n => std::borrow::Cow::Borrowed(ids),
        _ => std::borrow::Cow::Owned(vec![0; n]),
    }
}

pub(crate) fn source(mut source: String) -> String {
    // This specialization is compiled only for the temporal pass. The
    // trace and spatial layouts never need access to raster instances.
    let mut swap = |key: &str, value: &str| {
        assert_eq!(source.matches(key).count(), 1, "GI temporal marker {key}");
        source = source.replace(key, value);
    };
    swap(
        "if (h.t < distance_only_before) { return r; }",
        "if (h.t < distance_only_before) { proof_stamp = proof_owner(h); return r; }",
    );
    swap(
        "fn rt_temporal(@builtin(global_invocation_id) gid: vec3<u32>) {",
        "fn rt_temporal(@builtin(global_invocation_id) gid: vec3<u32>) {
         // lp:history-observe if (all(gid.xy == vec2u(0u))) { inspection_route(45u,gid.xy,1u); }
         var proof_ok = false;",
    );
    swap(
        "if (!lp_reuse) { break; }",
        "if (!lp_reuse && k == 0) {
             // lp:history-observe inspection_route(46u,gid.xy,1u);
             if (!(rt.prev_cam.w > 1.5)) {
                 // lp:history-observe inspection_route(47u,gid.xy,1u);
                 proof_reason = 1u; break;
             }
         }",
    );
    swap(
        "if (any(q != lp_center) && !lp_common(",
        "if (lp_reuse && any(q != lp_center) && !lp_common(",
    );
    // Only one original tap can be within a strict half step of the
    // actual even-pixel capture. Require the original weight, depth and
    // normal gates too. A denied footprint never shares this tap's proof.
    swap(
        "hist = hist + textureLoad(rt_in_d, q, 0) * bw;",
        "if (!lp_reuse) {
             if (!(bw > .05 && all(abs(uv * vec2f(rt.size.zw) - .5 - 2.*vec2f(q)) < vec2f(1.)))) { continue; }
             // lp:history-observe inspection_route(48u,gid.xy,1u);
             proof_ok = proof_candidate(hp,q,uv,c.xyz,g);
             // lp:history-observe if (inspection_queries > 0u) { inspection_route(49u,gid.xy,inspection_queries); }
             // lp:history-observe if (proof_reason == 10u) { inspection_route(51u,gid.xy,1u); }
             if (!proof_ok) { continue; }
         }
         hist = hist + textureLoad(rt_in_d, q, 0) * bw;",
    );
    swap(
        "hist = hist / wsum;",
        "// lp:history-observe if (proof_ok) { inspection_route(52u,gid.xy,1u); }
         hist = hist / wsum;",
    );
    source.push_str(&format!(
        "\nconst HISTORY_EXCLUDED_FLAGS: u32 = {}u;\n",
        crate::authored::F_GLASS | crate::authored::F_BLEND | crate::authored::F_ALPHA_MASK
    ));
    source.push_str(crate::wgsl!("history_support.wgsl"));
    source
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lumen_history_lamp_switch_expires_once_per_view() {
        let a = LampState::default();
        let b = LampState::default();
        for (power, changed) in [(true, false), (true, false), (false, true), (false, false), (true, true)] {
            assert_eq!(a.changed(power), changed);
            assert!(!b.changed(false));
        }
    }

    #[test]
    fn lumen_screen_probe_temporal_owner_lifecycle_and_limits() {
        let ids = [14, 0, 206];
        let mut table = [u32::MAX; 3];
        for registration in [None, Some(&ids[..2]), Some(&ids[..]), None] {
            table.copy_from_slice(&upload_slots(registration, 3));
            assert_eq!(
                table,
                if registration == Some(&ids[..]) {
                    ids
                } else {
                    [0; 3]
                }
            );
        }
        let mut l = wgpu::Limits::default();
        l.max_storage_buffers_per_shader_stage = 14;
        assert!(Owners::supported(&l, 64));
        assert!(!Owners::supported(
            &l,
            u64::from(l.max_storage_buffer_binding_size) + 1
        ));
        l.max_storage_buffers_per_shader_stage = 13;
        assert!(!Owners::supported(&l, 64));
    }

    fn check_object_layout(module: &wgpu::naga::Module) {
        use std::mem::{offset_of, size_of};
        let object = module
            .types
            .iter()
            .find(|(_, t)| t.name.as_deref() == Some("HistoryObject"))
            .unwrap()
            .1;
        let wgpu::naga::TypeInner::Struct { members, span } = &object.inner else {
            panic!("missing object table")
        };
        assert_eq!(*span as usize, size_of::<GpuObject>());
        let expected = [
            ("lo", offset_of!(GpuObject, min)),
            ("count", offset_of!(GpuObject, index_count)),
            ("hi", offset_of!(GpuObject, max)),
            ("first", offset_of!(GpuObject, first_index)),
            ("vertex", offset_of!(GpuObject, base_vertex)),
            ("kind", offset_of!(GpuObject, kind)),
            ("duplicate", offset_of!(GpuObject, copy)),
            ("material", offset_of!(GpuObject, material)),
            ("lod", offset_of!(GpuObject, lod_group)),
        ];
        assert_eq!(members.len(), expected.len());
        for (field, (name, offset)) in members.iter().zip(expected) {
            assert_eq!(
                (field.name.as_deref(), field.offset as usize),
                (Some(name), offset)
            );
        }
        let lod = offset_of!(GpuObject, lod_group);
        assert_eq!(lod + 4, offset_of!(GpuObject, lod_role));
        assert_eq!(lod + 8, offset_of!(GpuObject, far_first_index));
        assert_eq!(lod + 12, offset_of!(GpuObject, far_index_count));
        let id = module
            .global_variables
            .iter()
            .find(|(_, v)| v.name.as_deref() == Some("history_objects"))
            .unwrap()
            .1
            .ty;
        let wgpu::naga::TypeInner::Array { stride, .. } = module.types[id].inner else {
            panic!("missing record array")
        };
        assert_eq!(stride as usize, size_of::<GpuObject>());
    }

    #[test]
    fn lumen_screen_probe_temporal_guard_validates() {
        use crate::{look, rt_gi};
        for enabled in [false, true] {
            let features = look::ShaderFeatures {
                rt_gi: true,
                surface_lighting: enabled,
                radiance_cache: enabled,
                ..look::ShaderFeatures::NONE
            };
            look::with_shader_features(features, || {
                rt_gi::with_lumen_screen_probes(true, || {
                    rt_gi::with_lumen_probe_visibility(true, || {
                        rt_gi::with_lumen_screen_trace(enabled, || {
                            let original = rt_gi::lumen_source(false, false);
                            assert!(!original.contains("history_objects"));
                        for shader in [source(original)] {
                                let n = wgpu::naga::front::wgsl::parse_str(&shader)
                                    .unwrap_or_else(|e| panic!("{}", e.emit_to_string(&shader)));
                                check_object_layout(&n);
                                wgpu::naga::valid::Validator::new(
                                    wgpu::naga::valid::ValidationFlags::all(),
                                    wgpu::naga::valid::Capabilities::all(),
                                )
                                .validate(&n)
                                .unwrap_or_else(|e| panic!("{}", e.emit_to_string(&shader)));
                            }
                        })
                    });
                })
            });
        }
    }

    #[test]
    fn lumen_screen_probe_temporal_registration_is_exact_and_one_based() {
        let mut o = GpuObject::new(ObjectKind::Model, [0.; 3], [1.; 3], 19, 6, 3);
        o.material = 5;
        let g = RtGeom {
            base_vertex: 3,
            vertex_count: 4,
            first_index: 19,
            index_count: 6,
            material: 5,
            kind: 4,
        };
        let first = Index::new(&[o], 0);
        assert_eq!(first.slot(&g), 1);
        assert_eq!(Index::new(&[o], 0x7fff_ffff).slot(&g), 0x8000_0000);
        assert_eq!(Index::new(&[o], u32::MAX).slot(&g), 0);
        assert_eq!(Index::new(&[o, o], 0).slot(&g), 0);
        assert_eq!(first.slot(&RtGeom { material: 6, ..g }), 0);
        assert_eq!(
            first.slot(&RtGeom {
                first_index: 18,
                ..g
            }),
            0
        );
        assert_eq!(
            first.slot(&RtGeom {
                index_count: 3,
                ..g
            }),
            0
        );
        assert_eq!(first.slot(&RtGeom { kind: 5, ..g }), 0);
        assert_eq!(
            first.slot(&RtGeom {
                kind: 4 | 0x8000_0000,
                ..g
            }),
            0
        );
        o.kind |= BLEND_BIT;
        assert_eq!(Index::new(&[o], 0).slot(&g), 0);
    }
}
