// Four vec4s per trailing storage row. Material IDs are unchanged.
fn pbr_uv_pair(id: u32) -> vec4f {
    let row = materials[arrayLength(&materials) - 1u - id / 4u];
    switch (id & 3u) {
        case 0u: { return row.base; }
        case 1u: { return row.emissive; }
        case 2u: { return row.params; }
        default: { return vec4f(bitcast<f32>(row.layer), bitcast<f32>(row.flags), row.rough_flatten, row.thin_absorption); }
    }
}
