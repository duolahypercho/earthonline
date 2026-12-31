//! Cook the protected housing from the registered three-lens stock mesh.
use anyhow::{Context, Result, ensure};
use eo_props::Model;
use eo_render::props_lib::{
    GpuPropMesh, GpuPropModel, NONE, P_LENS, P_LENS_SHIFT, P_TEX, PropLibrary, PropVertex,
};

pub struct Optics {
    pub protected: u32,
    pub arrows: [u32; 2],
    pub digits: [u32; 10],
}
const CUT: f32 = 0.175;
fn cut(a: PropVertex, b: PropVertex, y: f32) -> PropVertex {
    let t = (y - a.pos[1]) / (b.pos[1] - a.pos[1]);
    let lerp = |x: f32, z: f32| x + (z - x) * t;
    let mut v = a;
    v.pos = std::array::from_fn(|k| lerp(a.pos[k], b.pos[k]));
    v.pos[1] = y;
    v.uv = std::array::from_fn(|k| lerp(a.uv[k] as f32, b.uv[k] as f32).round() as u16);
    let n: [f32; 3] = std::array::from_fn(|k| lerp(a.normal[k] as f32, b.normal[k] as f32));
    let len = n.iter().map(|q| q * q).sum::<f32>().sqrt();
    if len > 0. {
        for k in 0..3 {
            v.normal[k] = (n[k] * 127. / len).round() as i8;
        }
    }
    v
}
fn half(tri: [PropVertex; 3], lower: bool) -> Vec<PropVertex> {
    let seam = if lower { CUT } else { -CUT };
    let inside = |v: PropVertex| {
        if lower {
            v.pos[1] <= seam
        } else {
            v.pos[1] >= seam
        }
    };
    let mut quad = Vec::with_capacity(4);
    for k in 0..3 {
        let a = tri[k];
        let b = tri[(k + 1) % 3];
        if inside(a) {
            quad.push(a);
        }
        if inside(a) != inside(b) && a.pos[1] != seam && b.pos[1] != seam {
            quad.push(cut(a, b, seam));
        }
    }
    for v in &mut quad {
        v.pos[1] -= seam;
    }
    quad
}
fn push_mesh(lib: &mut PropLibrary, vertices: Vec<PropVertex>, indices: Vec<u32>) -> u32 {
    let id = lib.meshes.len() as u32;
    lib.meshes.push(GpuPropMesh {
        first: lib.indices.len() as u32,
        count: indices.len() as u32,
        base_vertex: lib.vertices.len() as i32,
        ..Default::default()
    });
    lib.indices.extend(indices);
    lib.vertices.extend(vertices);
    id
}
fn push_model(lib: &mut PropLibrary, model: GpuPropModel) -> u32 {
    let id = lib.models.len() as u32;
    lib.models.push(model);
    id
}
fn lens(lib: &PropLibrary, aspect: u32) -> Result<u32> {
    lib.materials
        .iter()
        .position(|m| m.flags & P_LENS != 0 && (m.flags >> P_LENS_SHIFT) & 3 == aspect)
        .map(|i| i as u32)
        .context("missing stock signal lens")
}
fn housing(lib: &mut PropLibrary, stock: GpuPropModel) -> Result<u32> {
    let [red, amber, green] = [lens(lib, 0)?, lens(lib, 1)?, lens(lib, 2)?];
    let dark = lib.materials.len() as u32;
    let mut backing = lib.materials[green as usize];
    backing.flags = 0;
    backing.base = [0.012, 0.025, 0.021, 1.];
    backing.layer = 0;
    lib.materials.push(backing);
    let mut model = stock;
    model.radius += CUT;
    let mut mesh_ids = std::collections::BTreeMap::new();
    for mesh in &mut model.meshes {
        if *mesh == NONE {
            continue;
        }
        if let Some(&id) = mesh_ids.get(mesh) {
            *mesh = id;
            continue;
        }
        let source = lib.meshes[*mesh as usize];
        ensure!(source.cut_count == 0, "unexpected cutout signal mesh");
        let mut vertices = Vec::new();
        let mut indices = Vec::new();
        for indices_in in lib.indices[source.first as usize..(source.first + source.count) as usize]
            .chunks_exact(3)
        {
            let tri = std::array::from_fn(|k| {
                lib.vertices[source.base_vertex as usize + indices_in[k] as usize]
            });
            for lower in [false, true] {
                let mut quad = half(tri, lower);
                if quad.len() < 3 {
                    continue;
                }
                if lower {
                    for v in &mut quad {
                        if v.material == amber {
                            v.material = green;
                        } else if v.material == green {
                            v.material = dark;
                        }
                    }
                }
                let first = vertices.len() as u32;
                for j in 2..quad.len() as u32 {
                    indices.extend([first, first + j - 1, first + j]);
                }
                vertices.extend(quad);
            }
        }
        for (material, center) in [
            (red, 0.525),
            (amber, 0.175),
            (green, -0.175),
            (dark, -0.525),
        ] {
            let mut lo = f32::INFINITY;
            let mut hi = f32::NEG_INFINITY;
            for v in vertices.iter().filter(|v| v.material == material) {
                lo = lo.min(v.pos[1]);
                hi = hi.max(v.pos[1]);
            }
            ensure!(
                (0.5 * (lo + hi) - center).abs() < 0.003 && hi - lo > 0.25,
                "unregistered lens at {center}: {lo}..{hi}"
            );
        }
        let id = push_mesh(lib, vertices, indices);
        mesh_ids.insert(*mesh, id);
        *mesh = id;
    }
    Ok(push_model(lib, model))
}

fn panel(
    lib: &mut PropLibrary,
    points: &[[f32; 2]],
    indices: &[u32],
    depth: f32,
    material: u32,
) -> u32 {
    let vertices = points
        .iter()
        .map(|&[x, y]| PropVertex {
            pos: [x, y, depth],
            normal: [0, 0, 127, 0],
            color: [255; 4],
            uv: [((x + 0.5) * 65535.) as u16, ((0.5 - y) * 65535.) as u16],
            material,
            ..Default::default()
        })
        .collect();
    let mesh = push_mesh(lib, vertices, indices.to_vec());
    push_model(
        lib,
        GpuPropModel {
            meshes: [mesh, mesh, mesh, NONE],
            lod: [45., 120., 220., 220.],
            radius: 1.,
            ..Default::default()
        },
    )
}
fn digit(lib: &mut PropLibrary, n: usize, material: u32) -> u32 {
    let segments = [
        "abcdef", "bc", "abdeg", "abcdg", "bcfg", "acdfg", "acdefg", "abc", "abcdefg", "abcdfg",
    ];
    let mut vertices = vec![];
    let mut indices = vec![];
    for s in segments[n].bytes() {
        let (x, y, horiz) = [
            (0., 0.078, true),
            (0.03, 0.039, false),
            (0.03, -0.039, false),
            (0., -0.078, true),
            (-0.03, -0.039, false),
            (-0.03, 0.039, false),
            (0., 0., true),
        ][(s - b'a') as usize];
        let (w, h) = if horiz {
            (0.027, 0.006)
        } else {
            (0.006, 0.034)
        };
        let i = vertices.len() as u32;
        vertices.extend([
            [x - w, y - h],
            [x + w, y - h],
            [x + w, y + h],
            [x - w, y + h],
        ]);
        indices.extend([i, i + 1, i + 2, i, i + 2, i + 3]);
    }
    panel(lib, &vertices, &indices, 0.004, material)
}
impl Optics {
    pub fn cook(lib: &mut PropLibrary) -> Result<Self> {
        let model = lib.models[Model::SignalHead as usize];
        let protected = housing(lib, model)?;
        let source = lib.meshes[model.meshes[0] as usize];
        let green = lens(lib, 2)?;
        let depth = lib.indices[source.first as usize..(source.first + source.count) as usize]
            .iter()
            .map(|&i| lib.vertices[source.base_vertex as usize + i as usize])
            .filter(|v| v.material == green)
            .map(|v| v.pos[2])
            .reduce(f32::max)
            .context("missing signal lens depth")?;
        let points = [
            [-0.11, 0.],
            [-0.019, -0.089],
            [0.008, -0.062],
            [-0.035, -0.021],
            [0.098, -0.021],
            [0.098, 0.021],
            [-0.035, 0.021],
            [0.008, 0.062],
            [-0.019, 0.089],
        ]
        .map(|[x, y]| [x, y - 0.525]);
        let indices = [
            0, 1, 2, 0, 2, 3, 0, 3, 6, 0, 6, 7, 0, 7, 8, 3, 4, 5, 3, 5, 6,
        ];
        let mut arrows = [0; 2];
        let mut amber = 0;
        for aspect in [1, 2] {
            let mut light = lib.materials[lens(lib, aspect)? as usize];
            light.flags &= !P_TEX;
            light.layer = 0;
            let index = lib.materials.len() as u32;
            lib.materials.push(light);
            if aspect == 1 {
                amber = index;
            }
            arrows[aspect as usize - 1] = panel(lib, &points, &indices, depth + 0.004, index);
        }
        let digits = std::array::from_fn(|n| digit(lib, n, amber));
        println!(
            "native protected housing: four registered lenses, independent arrow and countdown models"
        );
        Ok(Self {
            protected,
            arrows,
            digits,
        })
    }
}
