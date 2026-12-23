// (`--tree-screen-size`) Where a street tree hands over to its picture: where its bounding sphere
// covers as many pixels as one view of the picture holds (`TS_VIEW_PX`), at 1080 lines. So a small
// tree becomes its picture sooner than a big one, and a long lens keeps the tree itself for longer.
// `r` its sphere's radius (m) at its own size. The least is where the picture would show its flat
// side as the eye walks by; the most lies inside the 300 m the props keep loaded.
// Read by props_cull.wgsl and tree_impostors.wgsl alike, so the two never differ.
fn tree_handover(vp: mat4x4<f32>, r: f32) -> f32 {
    // the second row's length: the lens alone, without the camera's turn (box_detail.wgsl)
    let lens = length(vec3<f32>(vp[0].y, vp[1].y, vp[2].y));
    return clamp(1080.0 / TS_VIEW_PX * lens * r, TS_NEAREST_M, TS_FARTHEST_M);
}
