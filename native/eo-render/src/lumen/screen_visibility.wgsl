// Earth compatibility check on the actual texel addressed in the previous
// opaque HDR. A closest-depth projection alone cannot distinguish two
// surfaces separated by an edge-on partition. This only decides eligibility;
// rejected candidates continue through the original hardware ray.
struct LpScreenAddress {
    current: vec2u,
    previous: vec2u,
    view_depth: f32,
}
var<private> lp_address: LpScreenAddress;

struct LpVisibility {
    status: u32,   // 0 unverified, 1 clear, 2 blocked
    span: f32,
    blocker: f32,
    incidence: f32,
    displacement: f32,
}

fn lp_screen_visibility(start: vec3f) -> LpVisibility {
    var check: LpVisibility;
    let size = rt.size.zw;
    let current_pixel = lp_address.current;
    let prior_pixel = lp_address.previous;
    if (any(textureDimensions(rt_prev_hdr) != size) || any(current_pixel >= size) || any(prior_pixel >= size)) {
        return check;
    }
    // Intersect the ray of the previous texel center with its view-depth
    // plane. The projection rows include any prior subpixel jitter. Using
    // the current ray's fractional point would miss changes of ownership.
    let prior_ray = lp_history_ray(prior_pixel, size, lp_address.view_depth);
    if (!(dot(prior_ray,prior_ray) > 0.)) { return check; }
    let point = rt.prev_cam.xyz - rt.cam.xyz + prior_ray;
    let clip = look.view_proj_rel * vec4f(point, 1.);
    if (!(clip.w > 0.)) { return check; }
    let uv = ls_project(clip).xy;
    if (!ls_inside(uv) || any(vec2u(uv * vec2f(size)) != current_pixel)) { return check; }

    let current = rt_pos(vec2i(current_pixel));
    let view_depth = dot(current.xyz, rt.fwd.xyz);
    if (!(current.w > 0. && view_depth > 0.)) { return check; }
    let n = normalize(textureLoad(rt_gb_n, current_pixel, 0).xyz * 2. - 1.);
    let finish = lp_origin(point, n, clip.w);
    let segment = finish - start;
    let distance_to_surface = length(segment);
    if (!(distance_to_surface > 0. && distance_to_surface < rt.fwd.w)) { return check; }
    let direction = segment / distance_to_surface;
    check.displacement = distance(point, current.xyz);
    check.span = distance_to_surface;
    check.incidence = abs(dot(direction, n));
    // No terminal hit tolerance. A cutout-aware blocker anywhere between
    // the production surface biases disqualifies this screen candidate.
    let h = rt_hit_ex(start, direction, 0., distance_to_surface, false, distance_to_surface + 1.);
    check.status = select(1u, 2u, h.hit);
    check.blocker = select(0., h.t, h.hit);
    return check;
}
