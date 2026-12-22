// (`--ray-waves`; waves.rs) What a ray kernel leaves for its shade kernel: the
// hit and the ray's direction with its inverse pdf, and, for a hit on a moving
// instance only, that instance's matrix.
struct LpRay { rec: RtHitRecord, dir: vec4f }
@group(2) @binding(24) var<storage, read_write> lp_rays: array<LpRay>;
@group(2) @binding(25) var<storage, read_write> lp_matrices: array<RtHitMatrix>;
fn lp_keep(at: u32, o: vec3f, d: vec3f, tmin: f32, tmax: f32, dir: vec4f) {
    let h = rt_hit_trace(o, d, tmin, tmax);
    let r = rt_hit_store(h);
    lp_rays[at] = LpRay(r, dir);
    if (rt_hit_moving(r)) { lp_matrices[at] = rt_hit_matrix(h); }
}
// A ray that walked nothing: the screen answered it, or there is no ray.
fn lp_keep_other(at: u32, state: u32, radiance: vec3f, dir: vec4f) {
    lp_rays[at] = LpRay(RtHitRecord(vec4u(bitcast<vec3u>(radiance), 0u), vec4u(state, 0u, 0u, 0u)), dir);
}
fn lp_kept(at: u32) -> RayIntersection {
    return rt_hit_stored(lp_rays[at].rec, lp_matrices[at]);
}
