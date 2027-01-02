//! Static shadow and reflection views share the camera cook's leaf partition.
//! Camera packets are transient. Other views can still draw exact source
//! triangles when the camera is elsewhere or a refinement page is missing.
pub(crate) mod source;
mod uploads;

use super::{Cooked, faces, hierarchy};
use crate::scene::GpuObject;
use wgpu::util::DeviceExt;

#[derive(Clone, Copy)]
pub(crate) enum Faces<'a> {
    Offsets(&'a [u32]),
    /// Verified first/end source index and min/max raw vertex index.
    Span([u32; 4]),
}
pub(crate) type Leaf<'a> = (&'a super::Cluster, Faces<'a>);

/// One validation and one object-ordered leaf walk for all secondary
/// views. A device limit or table failure still permits ray export.
pub(crate) fn collect(
    mesh: &Cooked,
    objects: &[GpuObject],
    want_views: bool,
    mut export: impl FnMut(usize, &GpuObject, &[Leaf<'_>]),
) -> Option<Vec<[u32; 4]>> {
    if !mesh.shared
        || !mesh.page_report.applied
        || !mesh.page_report.nanite_lod
        || (mesh.runtime.is_none()
            && !hierarchy::valid(&mesh.clusters, mesh.coarse_indices.len(), &mesh.pages, true))
    {
        return None;
    }
    let mut leaves: Vec<_> = mesh
        .clusters
        .iter()
        .enumerate()
        .filter(|(_, c)| c.children == 0)
        .map(|(id, c)| {
            (
                c,
                match &mesh.runtime {
                    Some(cache) => Faces::Span(cache.spans[id]),
                    None => Faces::Offsets(faces(mesh, c)),
                },
            )
        })
        .collect();
    leaves.sort_unstable_by_key(|(c, _)| c.object_id);
    let size = leaves.last()?.0.object_id.checked_add(1)?;
    if size as usize > objects.len() {
        return None;
    }
    let mut rows = want_views.then(|| {
        let mut rows = vec![[0; 4]; size as usize + 1];
        rows[0][0] = size;
        rows
    });
    for group in leaves.chunk_by(|(a, _), (b, _)| a.object_id == b.object_id) {
        let id = group[0].0.object_id as usize;
        let object = &objects[id];
        export(id, object, group);
        if group.len() > 1
            && let Some(buf) = rows.as_mut()
            && append(buf, id, object, group).is_none()
        {
            rows = None;
        }
    }
    rows.filter(|r| r.len() > size as usize + 1)
}

fn append(
    rows: &mut Vec<[u32; 4]>,
    id: usize,
    object: &GpuObject,
    group: &[Leaf<'_>],
) -> Option<()> {
    let begin = u32::try_from(rows.len()).ok()?;
    let n = pack(rows, object.index_count, group.iter().copied())?;
    rows[id + 1] = [begin, n, object.first_index, object.index_count];
    Some(())
}

fn pack<'a>(
    rows: &mut Vec<[u32; 4]>,
    count: u32,
    leaves: impl Iterator<Item = Leaf<'a>>,
) -> Option<u32> {
    let mut total = 0;
    let mut size = 0;
    for (c, offsets) in leaves {
        let (first, end, n) = match offsets {
            Faces::Offsets(src) => (*src.first()?, src.last()?.checked_add(3)?, src.len()),
            Faces::Span([a, b, ..]) => (a, b, c.original_count() as usize / 3),
        };
        if end > count || first >= end {
            return None;
        }
        total += n;
        size += 1;
        let [x, y, z] = c.min.map(f32::to_bits);
        rows.push([x, y, z, first]);
        let [x, y, z] = c.max.map(f32::to_bits);
        rows.push([x, y, z, end]);
    }
    (total * 3 == count as usize).then_some(size)
}

#[cfg(test)]
pub(crate) fn table(
    d: &wgpu::Device,
    mesh: &Cooked,
    objects: &[GpuObject],
    bounded: bool,
    export: impl FnMut(usize, &GpuObject, &[Leaf<'_>]),
) -> Option<wgpu::Buffer> {
    table_with_sources(d, mesh, objects, bounded, None, export)
}

pub(crate) fn table_with_sources(
    d: &wgpu::Device,
    mesh: &Cooked,
    objects: &[GpuObject],
    bounded: bool,
    materials: Option<&[crate::authored::GpuMaterial]>,
    export: impl FnMut(usize, &GpuObject, &[Leaf<'_>]),
) -> Option<wgpu::Buffer> {
    let limits = d.limits();
    let mut rows = collect(
        mesh,
        objects,
        limits.max_storage_buffers_per_shader_stage >= 5,
        export,
    )
    .unwrap_or_default();
    let mut usage = wgpu::BufferUsages::STORAGE;
    // Static rows can be absent in a stream-only area. Reserve bounded
    // slots for later uploads even when no initial object spans two leaves.
    let (banks, per_bank) = crate::cluster_draw::ClusterDraw::secondary_shape();
    let bank_rows = banks * 2 * per_bank;
    let prefix = rows.first().map_or(0, |r| r[0] as usize + 1);
    let target = objects.len() + 1;
    let expanded = rows.len() - prefix + target + bank_rows;
    if mesh.shared
        && mesh.stream_kit.as_ref().is_some_and(|k| k.camera)
        && limits.max_storage_buffers_per_shader_stage >= 5
        && expanded <= u32::MAX as usize
        && expanded as u64 * 16
            <= limits
                .max_buffer_size
                .min(limits.max_storage_buffer_binding_size)
    {
        let end = rows.len();
        rows.resize(expanded, [0; 4]);
        rows.copy_within(prefix..end, target);
        rows[prefix..target].fill([0; 4]);
        for header in rows.iter_mut().take(prefix).skip(1) {
            if header[1] != 0 {
                header[0] += (target - prefix) as u32;
            }
        }
        rows[0][0] = objects.len() as u32;
        // The published offset identifies a streamed bank even when the
        // camera replaces it before the bounded counters arrive.
        rows[0][2] = (expanded - bank_rows) as u32;
        rows[0][3] = (2 * per_bank) as u32;
        usage |= wgpu::BufferUsages::COPY_DST;
        #[cfg(test)]
        {
            usage |= wgpu::BufferUsages::COPY_SRC;
        }
    }
    if rows.is_empty() {
        return None;
    }
    // Only the bounded path returns the spare words of both counter
    // buffers. Without a reader the shaders need no extra atomics.
    rows[0][1] = u32::from(bounded);
    if bounded && let Some(materials) = materials {
        // The source marker is optional. It cannot displace a static range or a bank.
        let max_bytes = limits.max_buffer_size.min(limits.max_storage_buffer_binding_size as u64);
        source::mark_projected(&mut rows, materials, max_bytes / 16);
    }
    let bytes = bytemuck::cast_slice(&rows);
    if bytes.len() as u64
        > limits
            .max_buffer_size
            .min(limits.max_storage_buffer_binding_size as u64)
    {
        return None;
    }
    Some(d.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("Nanite shared shadow and probe leaves"),
        contents: bytes,
        usage,
    }))
}

/// Publish the stable source offsets after the payload and before the camera
/// route. Original indices remain valid whether or not a page is resident.
pub(crate) fn publish(
    queue: &wgpu::Queue,
    table: &wgpu::Buffer,
    bank: usize,
    id: u32,
    range: (u32, u32),
    mesh: &Cooked,
) -> Option<u32> {
    let (banks, max) = crate::cluster_draw::ClusterDraw::secondary_shape();
    if !mesh.shared || bank >= banks || mesh.clusters.len() > max || mesh.runtime.is_some() {
        return None;
    }
    let base = (table.size() / 16).checked_sub((2 * max * (banks - bank)) as u64)?;
    let (first, count) = range;
    let mut rows = Vec::with_capacity(2 * mesh.clusters.len());
    let leaves = mesh
        .clusters
        .iter()
        .filter(|c| c.children == 0)
        .map(|c| (c, Faces::Offsets(faces(mesh, c))));
    let n = pack(&mut rows, count, leaves)?;
    if n < 2 {
        return None;
    }
    let header = [u32::try_from(base).ok()?, n, first, count];
    queue.write_buffer(table, base * 16, bytemuck::cast_slice(&rows));
    queue.write_buffer(table, (u64::from(id) + 1) * 16, bytemuck::bytes_of(&header));
    Some(n)
}

// Keep baseline shaders, layouts and live reload identical without the table.
fn replace(source: &mut String, old: &str, new: &str) {
    assert_eq!(
        source.matches(old).count(),
        1,
        "missing or ambiguous view shader insertion"
    );
    *source = source.replace(old, new);
}

pub(crate) fn shadow(mut source: String) -> String {
    replace(
        &mut source,
        "    for (var c = 0u; c < 3u; c = c + 1u) {",
        "    let original = vec2u(first, count);\n    for (var c = 0u; c < 3u; c = c + 1u) {",
    );
    replace(
        &mut source,
        "        if (sp.compact == 1u) {",
        r#"        if (inside) {
            let span = view_span(i, original.x, original.y, c);
            if (span.y < original.y && view_leaves[0].y != 0u) {
                // Shadow words 6, 7, 14 count nonempty trimmed ranges by
                // cascade. Word 15 counts complete leaf rejection.
                let lane = select(6u + c, 14u, c == 2u);
                atomicAdd(&counters[select(lane, 15u, span.y == 0u)], 1u);
            }
            first = span.x;
            count = span.y;
            inside = count != 0u;
        }
        if (sp.compact == 1u) {"#,
    );
    source
        .push_str("\nfn view_plane(view:u32, k:u32)->vec4f { return sp.planes[6u * view + k]; }\n");
    source.push_str(crate::wgsl!("views.wgsl"));
    source
}

pub(crate) fn probe(mut source: String) -> String {
    replace(
        &mut source,
        "    let s = probe_select(i);",
        "    var s = probe_select(i);",
    );
    replace(
        &mut source,
        "    let slot = atomicAdd(&counters[0], 1u);",
        r#"    let span = view_span(i, s.y, s.z, 6u);
    // Words 4..9 belong to the preparatory count, never to a drawn face.
    if (span.y < s.z && view_leaves[0].y != 0u) {
        atomicAdd(&counters[select(10u, 11u, span.y == 0u)], 1u);
    }
    if (span.y == 0u) { return; }
    s = vec3u(1u, span);
    let slot = atomicAdd(&counters[0], 1u);"#,
    );
    replace(
        &mut source,
        "    if (probe_select(i).x == 0u) {",
        "    let s = probe_select(i);\n    if (s.x == 0u) {",
    );
    replace(
        &mut source,
        "        if (in_planes(o, f * 6u)) {",
        "        if (in_planes(o, f * 6u) && view_span(i, s.y, s.z, f).y != 0u) {",
    );
    source.push_str(
        r#"
fn view_plane(view:u32, k:u32)->vec4f {
    if (view == 6u) { return pc.planes[k]; }
    return pf.planes[6u * view + k];
}
"#,
    );
    source.push_str(crate::wgsl!("views.wgsl"));
    source
}

/// Only the existing bounded-draw readback supplies these observations.
/// Keep the source frame with each list, including a zero result.
#[derive(Default)]
pub(crate) struct Observed {
    uploads: uploads::Registry,
    sun: Option<(u64, u32, [u32; 3], u32, bool)>,
    probe: Option<(u64, u32, u32, u32, bool)>,
    sun_sources: Option<Vec<serde_json::Value>>,
    probe_sources: Option<serde_json::Value>,
    probe_owner: Option<crate::probe::submitted::Submitted>,
}

impl Observed {
    pub(crate) fn reset(&mut self) {
        // Discarding the feedback ring does not evict models or cancel queued uploads.
        self.uploads.discard_history();
        *self = Self { uploads: std::mem::take(&mut self.uploads), ..Self::default() };
    }

    /// Only the diagnostic copy learns about count-emulated faces. The
    /// original plan still controls sampling, clearing and bound recovery.
    pub(crate) fn record_submitted(
        &mut self,
        mut m: crate::FrameBounds,
        serial: Option<u64>,
        submitted: Option<crate::probe::submitted::Submitted>,
        word: impl Fn(u64, usize) -> u32,
    ) {
        let face = submitted.filter(|job| {
            self.probe.is_none_or(|s| s.0 < m.frame)
                && job.matches(&m, serial, |i| word(crate::FB_PROBE, i))
        });
        m.probe = face.map(|job| (job.pos, job.face, job.bound));
        if face.is_some() {
            self.probe_owner = face;
        }
        self.record(m, serial, word);
    }

    fn record(
        &mut self,
        m: crate::FrameBounds,
        serial: Option<u64>,
        word: impl Fn(u64, usize) -> u32,
    ) {
        if let Some((_, mask, drawn)) = m.shadow
            && self.sun.is_none_or(|s| s.0 < m.frame)
        {
            let read = |lane| word(crate::FB_SHADOW, lane);
            let trimmed = [6, 7, 14].map(read);
            let within = (0..3).all(|c| {
                if mask & (1 << c) == 0 {
                    trimmed[c] == 0
                } else {
                    trimmed[c] <= read(c) && read(c) <= drawn[c]
                }
            });
            self.sun = Some((m.frame, mask, trimmed, read(15), within));
            self.sun_sources = serial.map(|s| (0..3)
                .filter(|&c| mask & (1 << c) != 0)
                .map(|c| self.uploads.identify(m.frame, source::read(s, true, c as u32, drawn[c], read)))
                .collect());
        }
        if let Some((_, face, drawn)) = m.probe
            && self.probe.is_none_or(|s| s.0 < m.frame)
        {
            let read = |lane| word(crate::FB_PROBE, lane);
            let within = read(10) <= read(0) && read(0) <= drawn;
            self.probe = Some((m.frame, face, read(10), read(11), within));
            self.probe_sources = serial.map(|s| self.uploads.identify(m.frame, source::read(s, false, face, drawn, read)));
        }
    }

    pub(crate) fn report(&self, frame: u64, after: u64) -> serde_json::Value {
        use serde_json::json;
        let current = |f: u64| f > after && f <= frame && frame - f <= 4;
        let sun = self.sun.filter(|s| current(s.0)).map(|(source, mask, counts, rejected, within)| {
            json!({"frame":source,"cascade_mask":mask,"trimmed":counts,"rejected":rejected,"within_bounds":within,"sources":self.sun_sources})
        });
        let probe = self.probe.filter(|s| current(s.0)).map(|(source, face, count, rejected, within)| {
            let mut row = json!({"frame":source,"face":face,"trimmed":count,"rejected":rejected,"within_bounds":within,"sources":self.probe_sources});
            if let Some(owner) = self.probe_owner {
                owner.describe(&mut row);
            }
            row
        });
        json!({"frame":frame, "sun":sun, "probe":probe,
               "scope":"Latest submitted lists from bounded feedback since clip start. Trim counts exclude unchanged ranges. Source samples record submitted index spans, not pixel coverage."})
    }
}

#[cfg(test)]
mod tests;
