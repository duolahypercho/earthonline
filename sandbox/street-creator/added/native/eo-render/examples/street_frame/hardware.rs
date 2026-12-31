//! A shared metal channel and bolt for surveyed plates in the sandbox.
use anyhow::{Result, ensure};
use eo_props::Model;
use eo_render::props_lib::{GpuPropMesh, GpuPropModel, NONE, PropLibrary, PropVertex};
pub const FACE: f64 = 0.067;
pub const BACK: f64 = 0.064;
// Extend the hidden ends into the shaft and sheet by a small margin.
// The far pole is a pentagon and game positions use single precision.
pub const ROOT: f64 = 0.0255;
pub const FLANGE: f64 = 0.0655;

fn block(lib: &mut PropLibrary, lo: [f32; 3], hi: [f32; 3], metal: PropVertex) -> u32 {
    let start = lib.indices.len() as u32;
    let base = lib.vertices.len() as i32;
    for axis in 0..3 {
        let u = (axis + 1) % 3;
        let v = (axis + 2) % 3;
        for side in [false, true] {
            let first = lib.vertices.len() as u32 - base as u32;
            for (a, b) in [(0, 0), (1, 0), (1, 1), (0, 1)] {
                let mut vertex = metal;
                vertex.pos[axis] = if side { hi[axis] } else { lo[axis] };
                vertex.pos[u] = if a == 1 { hi[u] } else { lo[u] };
                vertex.pos[v] = if b == 1 { hi[v] } else { lo[v] };
                vertex.normal = [0; 4];
                vertex.normal[axis] = if side { 127 } else { -127 };
                vertex.uv = [a * 65535, b * 65535];
                lib.vertices.push(vertex);
            }
            let faces = if side {
                [0, 1, 2, 0, 2, 3]
            } else {
                [0, 2, 1, 0, 3, 2]
            };
            lib.indices.extend(faces.map(|i| first + i));
        }
    }
    let mesh = lib.meshes.len() as u32;
    lib.meshes.push(GpuPropMesh {
        first: start,
        count: 36,
        base_vertex: base,
        ..Default::default()
    });
    let model = lib.models.len() as u32;
    lib.models.push(GpuPropModel {
        meshes: [mesh, mesh, mesh, NONE],
        lod: [35., 80., 140., 140.],
        radius: 0.5,
        cast: [1, 0, 0, 0],
        ..Default::default()
    });
    model
}
// Unit sleeve along local X. The inner lip seats into the actual taper
// including the polygonal far LOD. The backs and rim are closed.
fn sleeve(lib: &mut PropLibrary, metal: PropVertex) -> u32 {
    const STEPS: u32 = 20;
    let first = lib.indices.len() as u32;
    let base = lib.vertices.len() as i32;
    let profile = [(-0.5, 1.), (0.5, 1.), (0.5, 0.52), (-0.5, 0.52), (-0.5, 1.)];
    for (band, edge) in profile.windows(2).enumerate() {
        let offset = lib.vertices.len() as u32 - base as u32;
        for i in 0..=STEPS {
            let t = i as f32 / STEPS as f32;
            let (s, c) = (t * std::f32::consts::TAU).sin_cos();
            for (k, &(x, r)) in edge.iter().enumerate() {
                let mut v = metal;
                v.pos = [x, c * r, s * r];
                let n = match band {
                    0 => [0., c, s],
                    1 => [1., 0., 0.],
                    2 => [0., -c, -s],
                    _ => [-1., 0., 0.],
                };
                v.normal = [0; 4];
                for j in 0..3 {
                    v.normal[j] = (127. * n[j]).round() as i8;
                }
                v.uv = [(t * 65535.).round() as u16, k as u16 * 65535];
                lib.vertices.push(v);
            }
            if i > 0 {
                let a = offset + (i - 1) * 2;
                lib.indices.extend([a, a + 2, a + 1, a + 1, a + 2, a + 3]);
            }
        }
    }
    let mesh = lib.meshes.len() as u32;
    lib.meshes.push(GpuPropMesh {
        first,
        count: lib.indices.len() as u32 - first,
        base_vertex: base,
        ..Default::default()
    });
    let model = lib.models.len() as u32;
    lib.models.push(GpuPropModel {
        meshes: [mesh, mesh, mesh, NONE],
        lod: [35., 80., 140., 140.],
        radius: 1.13,
        cast: [1, 0, 0, 0],
        ..Default::default()
    });
    model
}

/// Low flexible marker on a precast island. The shoe is recessed into
/// the support by 3 mm and its upper lip meets the underside of the panel.
pub fn delineator_shoe(lib: &mut PropLibrary) -> u32 {
    use eo_render::props_lib::{SURFACE_TAG_RUBBER_PLASTIC, surface_tag_flags};
    let post = lib.meshes[lib.models[Model::SignPost as usize].meshes[0] as usize];
    let mut rubber = lib.vertices[post.base_vertex as usize];
    let mut material = lib.materials[rubber.material as usize];
    material.flags = surface_tag_flags(SURFACE_TAG_RUBBER_PLASTIC);
    material.base = [0.026, 0.026, 0.029, 1.];
    material.layer = 0;
    rubber.material = lib.materials.len() as u32;
    rubber.color = [255; 4];
    lib.materials.push(material);
    block(lib, [-0.135, -0.003, -0.090], [0.135, 0.060, 0.090], rubber)
}

pub fn cook(lib: &mut PropLibrary) -> Result<[u32; 4]> {
    let post = lib.meshes[lib.models[Model::SignPost as usize].meshes[0] as usize];
    let zinc = lib.vertices[post.base_vertex as usize];
    let plate = lib.meshes[lib.models[Model::SignPlate as usize].meshes[0] as usize];
    let rear = lib.indices[plate.cut_first as usize..(plate.cut_first + plate.cut_count) as usize]
        .iter()
        .map(|&i| lib.vertices[plate.base_vertex as usize + i as usize].pos[2])
        .reduce(f32::min)
        .unwrap_or(0.);
    ensure!(
        (FACE + rear as f64 - BACK).abs() < 1e-6 && FLANGE > BACK && FLANGE < FACE,
        "incompatible sign face datum"
    );
    let channel = block(
        lib,
        [-0.395, -0.019, ROOT as f32],
        [0.395, 0.019, FLANGE as f32],
        zinc,
    );
    let fastener = block(lib, [-0.006, -0.006, 0.062], [0.006, 0.006, 0.071], zinc);
    let band = sleeve(lib, zinc);
    let pad = block(lib, [-0.5, -0.5, 0.], [0.5, 0.5, 1.], zinc);
    Ok([channel, fastener, band, pad])
}
