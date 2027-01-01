//! Static shadow and reflection views share the camera cook's leaf partition.
//! Camera packets are transient. Other views can still draw exact source
//! triangles when the camera is elsewhere or a refinement page is missing.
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
    let mut total = 0;
    for &(c, offsets) in group {
        let (first, end, n) = match offsets {
            Faces::Offsets(src) => (*src.first()?, src.last()?.checked_add(3)?, src.len()),
            Faces::Span([a, b, ..]) => (a, b, c.original_count() as usize / 3),
        };
        if end > object.index_count || first >= end {
            return None;
        }
        total += n;
        let [x, y, z] = c.min.map(f32::to_bits);
        rows.push([x, y, z, first]);
        let [x, y, z] = c.max.map(f32::to_bits);
        rows.push([x, y, z, end]);
    }
    if total * 3 != object.index_count as usize {
        return None;
    }
    rows[id + 1] = [
        begin,
        group.len().try_into().ok()?,
        object.first_index,
        object.index_count,
    ];
    Some(())
}

pub(crate) fn table(
    d: &wgpu::Device,
    mesh: &Cooked,
    objects: &[GpuObject],
    export: impl FnMut(usize, &GpuObject, &[Leaf<'_>]),
) -> Option<wgpu::Buffer> {
    let limits = d.limits();
    let rows = collect(
        mesh,
        objects,
        limits.max_storage_buffers_per_shader_stage >= 5,
        export,
    )?;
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
        usage: wgpu::BufferUsages::STORAGE,
    }))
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

#[cfg(test)]
mod tests;
