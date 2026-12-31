//! `--lumen-probe-share` (off): the listing pass reads each probe once a group.
//!
//! An 8x8 group of receivers can use at most 3x3 probe tiles. Without the switch
//! every receiver reads its four probes' depth and normal twice (the plane
//! weights, then the visibility rays) and their 64 directions from the atlas.
//! With it the group reads the nine tiles' texels and works out their positions
//! and ray origins once, into threadgroup memory, and the receivers read those.
//! The values are the same ones, so every output keeps its bits.

use crate::room_edge_light::FACED;
use crate::rt_waves::swap;

/// `lp_select`'s reading of one probe, and what it becomes.
const SELECT: &str = "        let c = rt_pos(p);
        let vd = dot(c.xyz, rt.fwd.xyz);
        if (textureLoad(rt_gb_n, p, 0).a >= .25 && c.w > 0. && vd > 0. && vd < rt.fade.y) {
            distances[i] = abs(dot(c.xyz - position, normal));
            valid[i] = 1.;
        }
";
const SELECT_SHARED: &str = "        let kept = lg_probe[lg_index(stencil.tile[i])];
        if (kept.w > 0.) {
            distances[i] = abs(dot(kept.xyz - position, normal));
            valid[i] = 1.;
        }
";
const FACED_SHARED: &str = "            valid[i] = max(pow(max(dot(lg_face[lg_index(stencil.tile[i])].xyz, normal), 0.), 4.), 1e-6);\n";
/// `lp_supported`'s ray to one probe.
const RAY: &str = "        let normal = normalize(textureLoad(rt_gb_n, p, 0).xyz * 2. - 1.);
        let q = rt_pos(p).xyz;
        let segment = lp_origin(q, normal, dot(q, rt.fwd.xyz)) - start;
";
const RAY_SHARED: &str = "        let segment = lg_origin[lg_index(stencil.tile[i])].xyz - start;
";
/// `lp_integral`'s texel.
const TEXEL: &str = "incident += textureLoad(rt_in_a, vec2i(p), 0) * stencil.weights[j];";
const TEXEL_SHARED: &str = "incident += lg_texel[lg_index(stencil.tile[j]) * 64u + i] * stencil.weights[j];";
const PREPARE: &str = "    lp_prepare(gid.xy);\n";

const SHARED: &str = "var<workgroup> lg_texel: array<vec4f, 576>;
// A probe's position (w: whether receivers may use it) and its ray's origin.
var<workgroup> lg_probe: array<vec4f, 9>;
var<workgroup> lg_origin: array<vec4f, 9>;
// The first tile a receiver of this group can start from. Each uses the next
// one or two along an axis (lp_stencil), so three of each are enough.
var<private> lg_first: vec2u;
fn lg_index(tile: vec2u) -> u32 {
    let at = tile - lg_first;
    return min(at.y * 3u + at.x, 8u);
}
// lp_prepare, and the group's probes: every lane takes its direction's texel of
// each tile, the first nine also one probe.
fn lg_prepare(gid: vec2u) {
    let coord = gid % 8u;
    let lane = coord.y * 8u + coord.x;
    lp_directions[lane] = lp_direction(coord);
    let last = lp_grid(rt.size.zw) - 1u;
    let jitter = lp_jitter(u32(rt.cam.w));
    let pixel = min((gid - coord) * 2u, rt.size.zw - 1u);
    lg_first = min((max(pixel, jitter) - jitter) / 16u, last);
    for (var k = 0u; k < 9u; k++) {
        let tile = lg_first + vec2u(k % 3u, k / 3u);
        if (all(tile <= last)) {
            lg_texel[k * 64u + lane] = textureLoad(rt_in_a, vec2i(tile * 8u + coord), 0);
        }
    }
    if (lane < 9u) {
        let tile = min(lg_first + vec2u(lane % 3u, lane / 3u), last);
        let p = lp_pixel(tile, rt.size.zw, u32(rt.cam.w));
        let gn = textureLoad(rt_gb_n, p, 0);
        let c = rt_pos(p);
        let vd = dot(c.xyz, rt.fwd.xyz);
        let usable = gn.a >= .25 && c.w > 0. && vd > 0. && vd < rt.fade.y;
        lg_probe[lane] = vec4f(c.xyz, select(0., 1., usable));
        lg_origin[lane] = vec4f(lp_origin(c.xyz, normalize(gn.xyz * 2. - 1.), vd), 0.);
    }
    workgroupBarrier();
}
";

/// A listing pass (the one that serves the accepted receivers) that reads the
/// group's probes once. It writes every word of its threadgroup memory before
/// reading it, so its pipeline does not zero that memory first.
pub(crate) fn source(listing: &str) -> String {
    let mut s = listing.to_owned();
    let mut shared = SHARED.to_owned();
    if s.contains(FACED) {
        // (`--room-edge-light`) the probe's facing too, kept with its position
        const VALID: &str = "            valid[i] = 1.;\n";
        swap(&mut s, &SELECT.replace(VALID, FACED), &SELECT_SHARED.replace(VALID, FACED_SHARED));
        swap(&mut shared, "var<private> lg_first", "var<workgroup> lg_face: array<vec4f, 9>;\nvar<private> lg_first");
        swap(&mut shared, "    }\n    workgroupBarrier();", "        lg_face[lane] = vec4f(normalize(gn.xyz * 2. - 1.), 0.);\n    }\n    workgroupBarrier();");
    } else {
        swap(&mut s, SELECT, SELECT_SHARED);
    }
    swap(&mut s, RAY, RAY_SHARED);
    if s.contains("fn gc_read(") {
        swap(&mut s, "gc_read(textureLoad(rt_in_a, vec2i(p), 0),", "gc_read(lg_texel[lg_index(stencil.tile[j]) * 64u + i],");
    } else {
        swap(&mut s, TEXEL, TEXEL_SHARED);
    }
    swap(&mut s, PREPARE, "    lg_prepare(gid.xy);\n");
    s.push_str(&shared);
    crate::rt_gi::lumen::jitter::appended(s)
}

pub(crate) fn pipeline(d: &wgpu::Device, layout: &wgpu::PipelineLayout, source: &str) -> wgpu::ComputePipeline {
    let label = Some("lumen-list-share");
    let module = d.create_shader_module(wgpu::ShaderModuleDescriptor {
        label,
        source: wgpu::ShaderSource::Wgsl(source.into()),
    });
    d.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label,
        layout: Some(layout),
        module: &module,
        entry_point: Some("rt_trace"),
        compilation_options: wgpu::PipelineCompilationOptions { zero_initialize_workgroup_memory: false, ..Default::default() },
        cache: None,
    })
}
