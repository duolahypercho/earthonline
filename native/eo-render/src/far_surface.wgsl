// sf:FAR_SURFACE+
// (`--far-surface`, Priority 5 / SU12) Far Surface Tile Cache ("RVT-lite"):
// preserves macro road/sidewalk/block/park tone, wear contrast, and matte roughness
// beyond the CC0 near-scan fade distance (85 m -> horizon).

fn far_surf_hash(p: vec2<f32>) -> f32 {
    return fract(sin(dot(p, vec2<f32>(127.1, 311.7))) * 43758.5453);
}

fn far_surf_noise(p: vec2<f32>) -> f32 {
    let i = floor(p);
    let f = fract(p);
    let u = f * f * (3.0 - 2.0 * f);
    return mix(
        mix(far_surf_hash(i), far_surf_hash(i + vec2<f32>(1.0, 0.0)), u.x),
        mix(far_surf_hash(i + vec2<f32>(0.0, 1.0)), far_surf_hash(i + vec2<f32>(1.0, 1.0)), u.x),
        u.y
    );
}

// Apply far-distance macro surface coherence (albedo contrast + matte roughness floor)
// past the near CC0 scan reach so distant roads, sidewalks, parks, and roofs stay grounded.
fn far_surface_apply(s: ptr<function, Surface>, world: vec3<f32>, n: vec3<f32>, dist: f32, is_street: bool, is_ground: bool) {
    let far_w = smoothstep(52.0, 155.0, dist);
    if (far_w <= 0.005) {
        return;
    }
    // Block-scale (26 m), district-scale (110 m), and lot-scale (8.5 m) orthophoto coherence.
    let n_block = far_surf_noise(world.xz / 26.0 + vec2<f32>(4.2, 11.7));
    let n_dist = far_surf_noise(world.xz / 110.0 + vec2<f32>(19.1, 3.3));
    let n_patch = far_surf_noise(world.xz / 8.5 + vec2<f32>(7.7, 23.4));
    let macro_var = n_block * 0.44 + n_dist * 0.34 + n_patch * 0.22;
    let luma = dot((*s).albedo, vec3<f32>(0.2126, 0.7152, 0.0722));

    if (is_street) {
        let is_asphalt = luma < 0.24;
        let seg_tone = mix(0.68, 1.32, macro_var);
        let warm_cool = mix(vec3<f32>(0.90, 0.95, 1.08), vec3<f32>(1.10, 1.02, 0.90), n_dist);
        let target_alb = select((*s).albedo * seg_tone * warm_cool, clamp((*s).albedo * seg_tone * vec3<f32>(0.82, 0.86, 0.94), vec3<f32>(0.035), vec3<f32>(0.16)), is_asphalt);
        (*s).albedo = mix((*s).albedo, target_alb, far_w * 0.88);
        let dry_rough_floor = select(0.88, 0.92, is_asphalt);
        (*s).rough = mix((*s).rough, max((*s).rough, dry_rough_floor), far_w * 0.92);
    } else if (is_ground) {
        let turf_shift = mix(vec3<f32>(0.68, 0.92, 0.62), vec3<f32>(1.22, 1.08, 0.78), macro_var);
        (*s).albedo = mix((*s).albedo, (*s).albedo * turf_shift, far_w * 0.84);
        (*s).rough = mix((*s).rough, max((*s).rough, 0.94), far_w * 0.92);
    } else if (n.y > 0.55) {
        // Distant flat gravel/tar roofs & plazas: distinct block-to-block roofing membrane & ballast breakup.
        let roof_tone = mix(0.62, 1.24, macro_var);
        let roof_hue = mix(vec3<f32>(0.90, 0.92, 0.98), vec3<f32>(1.12, 1.02, 0.88), n_block);
        (*s).albedo = mix((*s).albedo, (*s).albedo * roof_tone * roof_hue, far_w * 0.82);
        (*s).rough = mix((*s).rough, max((*s).rough, 0.88), far_w * 0.86);
    }
}
// sf:end
