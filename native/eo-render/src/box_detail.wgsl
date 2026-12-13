// The length of the second row removes the camera rotation from the
// vertical projection. A normal 60 degree lens at unit scale gives 1.
// Bound the zoomed handoff to 270 m, inside the 300 m prop residency.
fn box_projection(vp: mat4x4<f32>, scale: vec3<f32>) -> f32 {
    let lens = length(vec3<f32>(vp[0].y, vp[1].y, vp[2].y));
    return lens * max(scale.x, max(scale.y, scale.z)) * 0.57735027;
}

fn box_range(projection: f32) -> f32 {
    return 1.0 + 0.35 * smoothstep(1.4, 3.0, projection);
}
