// A coarser posed triangle can enclose a raster garment. Recognize an
// outward crossing only from a resolved depth patch, with a second,
// independently directed crossing on the same nearby surface. This is a
// geometric test, not a claim of raster ownership.
const LF_POSE_LIMIT: f32 = 0.012;
const LF_POSE_COVERAGE: bool = false;
const LF_POSE_RANGE: f32 = select(LF_POSE_LIMIT, 4. * LF_POSE_LIMIT, LF_POSE_COVERAGE);
struct LfPoseExit {
    owner: vec2u,   // TLAS instance index and custom data (never zero together)
    offset: vec3f,  // from the biased receiver, in metres
    n: vec3f,       // winding, before the ray-facing flip
    inward: f32,   // evidence of local occlusion, never permission to retrace
}

fn lf_pose_patch(p: vec3f, dx: vec3f, dy: vec3f, pixel_scale: f32) -> bool {
    let bound = min(length(p) * pixel_scale * 4., 0.03);
    return dot(dx, dx) < bound * bound && dot(dy, dy) < bound * bound;
}

fn lf_pose_aligned(n: vec3f, d: vec3f, winding: vec3f, posed: vec3f, t: f32) -> bool {
    return t > 0. && t <= LF_POSE_LIMIT && dot(winding, d) * t <= 0.006
        && dot(n, d) > 0.05 && dot(winding, d) > 0.05 && dot(posed, d) > 0.05
        && dot(n, winding) > 0.8 && dot(n, posed) > 0.8 && dot(winding, posed) > 0.8;
}

fn lf_pose_same_surface(a: LfPoseExit, b: LfPoseExit) -> bool {
    let delta = b.offset - a.offset;
    return a.owner.y != 0u && all(a.owner == b.owner) && dot(a.n, b.n) > 0.9
        && abs(dot(a.n, delta)) <= 0.00075 && abs(dot(b.n, delta)) <= 0.00075;
}

fn lf_pose_next(t: f32, span: f32) -> f32 {
    let next = bitcast<f32>(bitcast<u32>(t) + 1u);
    return select(0., next, t > 0. && t <= LF_POSE_LIMIT && next > t && next < span);
}

var<private> lf_pose_n: vec3f;
var<private> lf_pose_checked: bool;
var<private> lf_pose_camera: LfPoseExit;

// A known occluder cannot supply any light. Missing or unpublished data
// cannot certify occlusion. Carry their weights separately: replacing
// every blocked corner with open sky makes a dark fold brighter at its edge.
var<private> lf_pose_corner: u32;
var<private> lf_pose_tri: f32;
var<private> lf_pose_mask: u32;
var<private> lf_pose_mass: f32;
var<private> lf_pose_peak: f32;
var<private> lf_pose_confidence: f32;
var<private> lf_pose_used: bool;

fn lf_pose_inward(n: vec3f, d: vec3f, winding: vec3f, posed: vec3f, t: f32) -> f32 {
    // A grazing ray can travel further along the same shell. Preserve the
    // normal-distance bound on both the raster plane and hit plane. The
    // longer interval is for confidence only and fades out over its outer half.
    let ng = dot(winding, d);
    if (!(t > 0. && t < LF_POSE_RANGE && ng < 0.
        && min(dot(n, d), dot(posed, d)) < 0.
        && max(abs(dot(n, d)), -ng) * t <= 0.006
        && dot(n, winding) > 0.8 && dot(n, posed) > 0.8 && dot(winding, posed) > 0.8)) {
        return 0.;
    }
    let entering = min(-ng, -min(dot(n, d), dot(posed, d)));
    return smoothstep(0., 0.05, entering) * (1. - smoothstep(0.5 * LF_POSE_RANGE, LF_POSE_RANGE, t));
}

fn lf_pose_coverage(edge: f32, valid: f32, inward: f32, total: f32, peak: f32) -> f32 {
    // Condition support on the remaining stencil only when at least two
    // corners actually contributed. Require at least half a cell of support
    // to reach full confidence. Unpublished corners still lower the result.
    // Fade the correction if removing the largest tap leaves less
    // support than an average corner or the cache's minimum weight.
    let support = smoothstep(0., max(total / 8., .0001 * 8. * 1.5), max(0., total - peak));
    return edge * clamp(valid / max(0.5, 1. - support * inward), 0., 1.);
}

fn lf_pose_vertex_normal(i: u32) -> vec3f {
    return unpack4x8snorm(rt_dyn[RT_DYN_VERT_BASE_W + i * 5u + 3u]).xyz;
}

fn lf_pose_exit(instance: u32, custom: u32, geom_index: u32, prim_index: u32,
                bary: vec2f, t: f32, d: vec3f, object_to_world: mat4x3f, world_to_object: mat4x3f) -> LfPoseExit {
    var empty: LfPoseExit;
    if ((custom & (RT_DYN_BIT | RT_LEAF_BIT)) != RT_DYN_BIT || geom_index != 0u
        || !(t > 0. && t <= LF_POSE_RANGE)
        || !(dot(lf_pose_n, d) > 0.05 || (LF_POSE_COVERAGE && dot(lf_pose_n, lf_pose_n) > 0.9))) {
        return empty;
    }
    let ib = (custom & 0x7fffffu) * RT_DYN_INST_WORDS;
    let geo = rt_dyn[ib + 4u];
    let kind = rt_dyn[ib + 5u];
    if (kind != RT_DYN_KIND_PERSON || geo < LF_POSE_FIRST || geo >= LF_POSE_END) {
        return empty;
    }
    let gb = RT_DYN_GEO_BASE_W + geo * RT_DYN_GEO_WORDS;
    let ia = RT_DYN_IDX_BASE_W + rt_dyn[gb + 1u] + 3u * prim_index;
    let vb = rt_dyn[gb];
    let a = vb + rt_dyn[ia];
    let b = vb + rt_dyn[ia + 1u];
    let c = vb + rt_dyn[ia + 2u];
    let p = rt_dyn_vpos(a);
    let tri = cross(rt_dyn_vpos(b) - p, rt_dyn_vpos(c) - p);
    let vn = lf_pose_vertex_normal(a) * (1. - bary.x - bary.y)
        + lf_pose_vertex_normal(b) * bary.x + lf_pose_vertex_normal(c) * bary.y;
    let ng = rt_dynamic_normal(tri, object_to_world, world_to_object, kind);
    let ns = rt_dynamic_normal(vn, object_to_world, world_to_object, kind);
    if (!(dot(ng, ng) > 1e-20 && dot(ns, ns) > 1e-12 && dot(vn, vn) > 1e-4)) {
        return empty;
    }
    let winding = normalize(ng);
    if (!lf_pose_aligned(lf_pose_n, d, winding, normalize(ns), t)) {
        if (LF_POSE_COVERAGE) {
            empty.inward = lf_pose_inward(lf_pose_n, d, winding, normalize(ns), t);
        }
        return empty;
    }
    return LfPoseExit(vec2u(instance, custom), d * t, winding, 0.);
}

// The first query still covers the complete segment. Only a corroborated
// exit can advance tmin, and only once, by one representable float. Even
// another piece of the same garment must still block the retraced segment.
fn lf_pose_connected(origin: vec3f, delta: vec3f, span: f32) -> bool {
    let d = delta / span;
    let blocker = rt_hit_ex(origin, d, 1e-5, span, false, span + 1.);
    // lf-pose: primary
    if (lf.params.w < 0.5) { return !blocker.hit; }
    if (LF_POSE_COVERAGE && blocker.hit && blocker.pose.inward > 0.) {
        lf_pose_mask |= 1u << lf_pose_corner;
        lf_pose_mass += lf_pose_tri * blocker.pose.inward;
    }
    if (!blocker.hit || blocker.pose.owner.y == 0u) {
        return !blocker.hit;
    }
    let start = lf_pose_next(blocker.t, span);
    if (!(start > 0.)) { return false; }
    if (!lf_pose_checked) {
        lf_pose_checked = true;
        let to_eye = lf.cam.xyz - origin;
        let dist = length(to_eye);
        if (dist > LF_POSE_LIMIT && dot(lf_pose_n, to_eye / dist) > 0.05) {
            let check = rt_hit_ex(origin, to_eye / dist, 1e-5, LF_POSE_LIMIT, false, LF_POSE_LIMIT + 1.);
            lf_pose_camera = check.pose;
        }
    }
    if (!lf_pose_same_surface(blocker.pose, lf_pose_camera)) { return false; }
    let beyond = rt_hit_ex(origin, d, start, span, false, span + 1.);
    // lf-pose: retry
    return !beyond.hit;
}
