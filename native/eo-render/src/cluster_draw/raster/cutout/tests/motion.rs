//! Repeat the registered mask draw after moving only its shared vertex span.
//! Keep the texture anchored to UV0, not to the screen-space projection.
use super::*;

pub(super) fn check(
    ctx: &GpuContext,
    wide: bool,
    layout: &wgpu::BindGroupLayout,
    lighting: &wgpu::BindGroupLayout,
    draw: &wgpu::BindGroup,
    empty: &wgpu::BindGroup,
    stage: &wgpu::Buffer,
) {
    const W: u32 = 32;
    const H: u32 = 8;
    let d = &ctx.device;
    let (raster, vertices, indices) = single_quad(ctx, wide);
    let src = VS
        .replace(
            "@location(0) pos: vec3f,",
            "@location(0) pos: vec3f, @location(2) uv: u32,",
        )
        .replace("pos.xy * vec2f(.5, -.5) + .5", "unpack2x16float(uv)");
    raster.install(
        d,
        layout,
        lighting,
        &src,
        &[
            wgpu::VertexAttribute {
                format: wgpu::VertexFormat::Float32x3,
                offset: 0,
                shader_location: 0,
            },
            wgpu::VertexAttribute {
                format: wgpu::VertexFormat::Uint32,
                offset: 16,
                shader_location: 2,
            },
        ],
    );
    let vb = d.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: None,
        contents: bytemuck::cast_slice(&vertices),
        usage: Usage::VERTEX | Usage::COPY_DST,
    });
    let ib = d.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: None,
        contents: bytemuck::cast_slice(&indices),
        usage: Usage::INDEX,
    });
    let pivot = glam::Vec3::NEG_X;
    // Closed, partly open, closed again. The odd width puts both alpha
    // transitions and the shared triangle edge away from pixel centres.
    for width in [W, 17, W] {
        let rot = glam::Quat::from_rotation_y((width as f32 / W as f32).acos());
        let mut posed = vertices[12..].to_vec();
        for v in &mut posed {
            v.pos = (pivot + rot * (glam::Vec3::from(v.pos) - pivot)).to_array();
        }
        ctx.queue.write_buffer(
            &vb,
            12 * size_of::<Vertex>() as u64,
            bytemuck::cast_slice(&posed),
        );
        let mut enc = d.create_command_encoder(&Default::default());
        raster.encode_with(
            d,
            &mut enc,
            draw,
            |pass| pass.set_bind_group(1, empty, &[]),
            &vb,
            &ib,
            (W, H),
        );
        let view = raster.view().unwrap();
        enc.copy_buffer_to_buffer(&view.pixels, 0, stage, 0, u64::from(W * H) * 8);
        ctx.queue.submit([enc.finish()]);
        let bytes = crate::read_mapped(ctx, stage).unwrap();
        let words: Vec<u32> = bytemuck::pod_collect_to_vec(&bytes);
        for y in 0..H {
            for x in 0..W {
                // The final texture upload in the fixture leaves a solid
                // rectangle. Sample the ordinary card analytically at each
                // pixel centre. Vacated pixels must return to the backing.
                let texel = ((2 * x + 1) * W) / (2 * width);
                let front = x < width && (6..25).contains(&texel) && (1..6).contains(&y);
                let upper = (2 * x + 1) * H + (2 * y + 1) * width < 2 * width * H;
                let z = if front { 0.75 } else { 0.25 };
                let expected =
                    visibility::pack(u32::from(front), u32::from(front && upper), z).unwrap();
                let i = 2 * (x + y * W) as usize;
                assert_eq!(
                    &words[i..i + 2],
                    &expected,
                    "hinge width {width} at ({x},{y})"
                );
            }
        }
    }
}
