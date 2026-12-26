// (`--one-light-cache`) For a module that traces with `rt_hit_ex` and holds no stored ray:
// which triangle the last hit was (hit_cache.rs `keep_hits` sets these where the hit is
// made), and the cell there.
var<private> br_ids: vec4u;
var<private> br_o2w: mat4x3f;
var<private> br_w2o: mat4x3f;

// The cell of the last `rt_hit_ex` hit, at `p`, reached after `t` along `d`.
fn br_hit(p: vec3f, d: vec3f, t: f32) -> u32 {
    var kept: RayIntersection;
    kept.object_to_world = br_o2w;
    kept.world_to_object = br_w2o;
    let face = br_face(br_ids, kept);
    var n = face.n * inverseSqrt(max(dot(face.n, face.n), 1e-30));
    if (dot(n, d) > 0.) { n = -n; }
    return br_cell(p, n, d, t, face.what);
}
