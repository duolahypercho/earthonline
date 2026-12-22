//! The city shader reads its constant tables where they are (module constants in
//! `constant` memory), not from a copy in each thread's stack. This reads every
//! table both ways on the GPU, over indices inside and past its end, and
//! compares the bits. Needs a GPU.

use eo_render::look::{self, NATURE_ALL, ShaderFeatures};
use eo_render::{GpuContext, GpuOptions, read_mapped, wgpu};

const TABLES: [&str; 12] = [
    "LM_GG_FLOOD_POS",
    "LM_GG_FLOOD_AIM",
    "LM_GG_STRUTS",
    "LM_GG_OFFSET",
    "NT_MULCH_MEDIAN_PALMS",
    "NT_MULCH_RIM_PALMS",
    "NT_GUARD_RIM_PALMS",
    "NT_DOLORES_WALK_PTS",
    "SP_POUR_Q",
    "DECK_BODY_SPHERES",
    "PARK_FINISH_LAYERS",
    "FITTED_ROUGH_INTERVALS",
];

/// The declaration `const <name> ... ;` of `source`, without its semicolon.
fn declaration<'a>(source: &'a str, name: &str) -> Option<&'a str> {
    let at = [format!("\nconst {name} "), format!("\nconst {name}:")].iter().find_map(|head| source.find(head.as_str()))?;
    let text = &source[at + 1..];
    Some(&text[..text.find(';').expect("a constant ends with a semicolon")])
}

/// `name`'s declaration after those of the constants it names.
fn declarations(source: &str, name: &str, out: &mut Vec<(String, String)>) {
    if out.iter().any(|(n, _)| n == name) {
        return;
    }
    let text = declaration(source, name).unwrap_or_else(|| panic!("no constant {name} in the city shader"));
    let value = &text[text.find('=').unwrap()..];
    for word in value.split(|c: char| !c.is_ascii_alphanumeric() && c != '_') {
        if word.starts_with(|c: char| c.is_ascii_uppercase()) && declaration(source, word).is_some() {
            declarations(source, word, out);
        }
    }
    out.push((name.to_string(), format!("{text};")));
}

/// The element type of the array `declaration` declares.
fn element(declaration: &str) -> &str {
    let text = &declaration[declaration.find("array<").unwrap() + 6..];
    let mut depth = 0;
    let end = text.find(|c| {
        depth += i32::from(c == '<') - i32::from(c == '>');
        depth == 0 && c == ','
    });
    text[..end.expect("a sized array")].trim()
}

/// The tables of the shaders outside the city's, each from its own file.
const OTHERS: [(&str, &str); 14] = [
    ("AG_MAP_COLORS", include_str!("../src/agents_draw.wgsl")),
    ("TWI_SOFT_OFFSETS", include_str!("../src/sky_resolve.wgsl")),
    ("TWI_SOFT_WEIGHTS", include_str!("../src/sky_resolve.wgsl")),
    ("GROUND_WAVE_MODES", include_str!("../src/planet/ground.wgsl")),
    ("VC_FAR_TAU_W", include_str!("../src/sky_clouds.wgsl")),
    ("VC_FAR_TAU_W3", include_str!("../src/sky_clouds.wgsl")),
    ("CS_LIGHT_TAP_D", include_str!("../src/sky_clouds.wgsl")),
    ("CS_LIGHT_TAP_FP", include_str!("../src/sky_clouds.wgsl")),
    ("CS_LIGHT_TAP_LOD", include_str!("../src/sky_clouds.wgsl")),
    ("CS_LIGHT_TAP_TLIM", include_str!("../src/sky_clouds.wgsl")),
    ("VOL_CI2_CUT", include_str!("../src/sky_volume.wgsl")),
    ("W_PPR_SMEAR_WEIGHTS", include_str!("../src/water.wgsl")),
    ("W_WALL_TAPS", include_str!("../src/water.wgsl")),
    ("W_FACET_NODES", include_str!("../src/water.wgsl")),
];

#[test]
fn constant_tables_read_in_place_give_the_copys_bits() {
    let features = ShaderFeatures { nature: NATURE_ALL, street_pbr: true, ..ShaderFeatures::ALL };
    let city = look::with_shader_features(features, look::city_shader_source);
    let opts = GpuOptions::default();
    let ctx = GpuContext::new(GpuContext::create_instance(&opts), None, opts).expect("a GPU adapter is required");
    let d = &ctx.device;
    // (the chop's octaves are vectors the water names; the reads are what is under test)
    let chop = format!(
        "\nconst WS_OCT0 = vec3<f32>(1.5, -2.25, 0.1);\nconst WS_OCT1 = vec3<f32>(3.5, 4.75, 0.2);\nconst WS_OCT2 = vec3<f32>(7.0, 8.5, -0.3);\n{}",
        include_str!("../src/water.wgsl")
    );
    let tables = TABLES.iter().map(|&n| (n, city.as_str())).chain(OTHERS).chain([("WS_CHOP_OCTAVES", chop.as_str())]);
    for (name, source) in tables {
        assert!(!source.contains(&format!("= {name};")), "{name} is copied to the stack again");
        let mut decls = Vec::new();
        declarations(source, name, &mut decls);
        let decls: String = decls.iter().map(|(_, t)| format!("{t}\n")).collect();
        // `bits` takes any of the tables' element types.
        let ty = element(declaration(source, name).unwrap());
        let bits = if ty.starts_with("vec4") {
            "return bitcast<vec4<u32>>(v);"
        } else if ty.starts_with("vec3") {
            "return vec4<u32>(bitcast<vec3<u32>>(v), 0u);"
        } else if ty.starts_with("vec2") {
            "return vec4<u32>(bitcast<vec2<u32>>(v), 0u, 0u);"
        } else {
            "return vec4<u32>(bitcast<u32>(v), 0u, 0u, 0u);"
        };
        let wgsl = format!(
            "{decls}
@group(0) @binding(0) var<storage, read> idx: array<u32>;
@group(0) @binding(1) var<storage, read_write> out: array<vec4<u32>>;
fn bits(v: {ty}) -> vec4<u32> {{ {bits} }}
@compute @workgroup_size(1) fn main() {{
    var copy = {name};
    for (var k = 0u; k < arrayLength(&idx); k += 1u) {{
        let i = idx[k];
        out[2u * k] = bits(copy[i]);
        out[2u * k + 1u] = bits({name}[i]);
    }}
}}"
        );
        // every index of the longest table, then far past any
        let indices: Vec<u32> = (0..128).chain([255, 65_535, u32::MAX]).collect();
        let bytes = (indices.len() * 32) as u64;
        let input = d.create_buffer(&wgpu::BufferDescriptor { label: None, size: (indices.len() * 4) as u64, usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false });
        ctx.queue.write_buffer(&input, 0, bytemuck::cast_slice(&indices));
        let output = d.create_buffer(&wgpu::BufferDescriptor { label: None, size: bytes, usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC, mapped_at_creation: false });
        let read = d.create_buffer(&wgpu::BufferDescriptor { label: None, size: bytes, usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false });
        let module = d.create_shader_module(wgpu::ShaderModuleDescriptor { label: Some(name), source: wgpu::ShaderSource::Wgsl(wgsl.into()) });
        let pipeline = d.create_compute_pipeline(&wgpu::ComputePipelineDescriptor { label: Some(name), layout: None, module: &module, entry_point: Some("main"), compilation_options: Default::default(), cache: None });
        let group = d.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &pipeline.get_bind_group_layout(0),
            entries: &[wgpu::BindGroupEntry { binding: 0, resource: input.as_entire_binding() }, wgpu::BindGroupEntry { binding: 1, resource: output.as_entire_binding() }],
        });
        let mut enc = d.create_command_encoder(&Default::default());
        {
            let mut pass = enc.begin_compute_pass(&Default::default());
            pass.set_pipeline(&pipeline);
            pass.set_bind_group(0, &group, &[]);
            pass.dispatch_workgroups(1, 1, 1);
        }
        enc.copy_buffer_to_buffer(&output, 0, &read, 0, bytes);
        ctx.queue.submit([enc.finish()]);
        let raw = read_mapped(&ctx, &read).unwrap();
        for (k, pair) in raw.chunks_exact(32).enumerate() {
            assert_eq!(pair[..16], pair[16..], "{name}[{}]", indices[k]);
        }
        assert!(raw.iter().any(|&b| b != 0), "{name} was read");
    }
}
