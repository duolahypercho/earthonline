// Earth camera and attribute checks for a decoded brick-local ray.
// Include after nanite_pages/brick_raster.wgsl.
fn brick_ray_finite(v: vec3f) -> bool {
    let exponent = vec3u(0x7f800000u);
    return all((bitcast<vec3u>(v) & exponent) != exponent);
}

fn checked_brick_hit(
    origin: vec3f,
    direction: vec3f,
    base_direction: vec3f,
    limits: vec2f,
    brick_max: vec3u,
    reverse_bits: vec2u,
) -> NaniteBrickHit {
    let miss = NaniteBrickHit(0xffffffffu, 0.0);
    if (!brick_ray_finite(origin) || !brick_ray_finite(direction)
        || !brick_ray_finite(base_direction) || !brick_ray_finite(vec3f(limits, 0.0))
        || limits.x < 0.0 || limits.y < limits.x
        || any(brick_max < vec3u(1u)) || any(brick_max > vec3u(4u))) {
        return miss;
    }
    let lengths_sq = vec2f(dot(direction, direction), dot(base_direction, base_direction));
    if (!brick_ray_finite(vec3f(lengths_sq, 0.0)) || any(lengths_sq <= vec2f(0.0))) {
        return miss;
    }

    let hit = nanite_trace_brick(origin, direction, brick_max, reverse_bits,
                                 nanite_brick_bias(base_direction));
    if (hit.voxel >= 64u || !brick_ray_finite(vec3f(hit.time))
        || hit.time < limits.x || hit.time > limits.y) {
        return miss;
    }
    // Check for an out-of-brick coordinate aliasing a valid flat index.
    // Simultaneous crossings can land on either side of an internal face.
    let cell = vec3u(hit.voxel, hit.voxel >> 2u, hit.voxel >> 4u) & vec3u(3u);
    let point = origin + direction * hit.time;
    // Four f32 epsilons at the origin's scale. Apply only to cell faces.
    let roundoff = min(vec3f(0.25), 4.76837158203125e-7 * max(abs(origin), vec3f(4.0)));
    if (any(cell >= brick_max) || !brick_ray_finite(point)
        || any(point < vec3f(0.0)) || any(point >= vec3f(brick_max))
        || any(point < vec3f(cell) - roundoff)
        || any(point > vec3f(cell) + vec3f(1.0) + roundoff)) {
        return miss;
    }
    return hit;
}
