// Only a measured scalp whose hero slot matches the live DOM uniform
// reaches this pipeline. Retain the ordered vertex entry and composite
// radiance in the original triangle order over the resolved sky.
@fragment
fn strand_measured_fs(in: StrandVertOut) -> @location(0) vec4<f32> {
    let alpha = strand_measured_coverage(in);
    if (alpha >= 0.99 || alpha <= 0.0) {
        discard;
    }
    let world = in.world_t.xyz;
    let tan = normalize(in.tan_edge.xyz);
    let v = normalize(hframe.cam_pos.xyz - world);
    let optics = unpack2x16unorm(in.smeta.z);
    let portrait = hero_is_portrait(h_instances[in.smeta.x].rig_info.y);
    return vec4<f32>(strand_measured_radiance(world, tan, v, in.color_cov.rgb, optics, portrait), alpha);
}
