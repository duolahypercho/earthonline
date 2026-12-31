//! `--indoor-finish`: the weather, the street's dirt, the stone trim and the joints of an outer
//! wall stay outdoors.
//!
//! The city's walls take rain streaks, splash, ground dirt, stone courses and stucco joints by
//! their kind and their height over the ground. None of it asks on which side of a wall a surface
//! is, so a room got a granite base, rain streaks and a dark joint 0.36 m over its floor. A
//! surface that faces the inside of an interior volume (interior_volumes.rs) sealed from the sky
//! takes none of them, nor the run-off and soot of the wall it stands in (facade_age.wgsl
//! `fw_apply`): no rain falls there. Nor does an untextured surface weather there as the city's
//! untagged iron does (geom_polish.wgsl `geom_indoor_pbr`): plaster, chairs and a stair's rail
//! had its rain streaks, rust and chalk. A finish that flattens its scan's relief there fills
//! the scan's pits as much (cc0.wgsl `room_relief`): a room's smooth paint is drawn from the
//! outdoor stucco's scan and kept its black pits. The volume ends just behind the walls' faces, so
//! an upright face that looks into it from inside the wall (a door leaf, a sash, a casing) counts
//! too; a sill's top and an opening's sides do not, on either side of the glass. The rule knows no
//! building and no place. The volume is looked up once a fragment (draw.wgsl `ivf_look`), and the
//! bounds test in front of it ends the look-up out in the street.
use eo_assets::park_models::{ParkAssetMaterial, ParkAssetMesh};
use std::sync::OnceLock;

/// The same recipe must key the compressed cache and cook both sizes of the UV0 maps.
/// Only the opaque paint slot opts in. A brass plate can reference the very same images.
pub fn paint_recipe(mat: &ParkAssetMaterial) -> &'static str {
    if mat.name == "paint:wood:interior"
        && mat.alpha_mode == eo_assets::glb::AlphaMode::Opaque
        && mat.albedo.is_some()
        && on()
    {
        "|interior-coat-v1"
    } else {
        ""
    }
}

/// Estimate the intact pigment from the triangles which actually use this slot. An atlas
/// can contain large empty margins and several finishes. Weight by UV area so the many
/// small triangles along chipped bevels don't outvote the flat faces.
fn pigment(mesh: &ParkAssetMesh, slot: usize) -> Option<[u8; 3]> {
    let image = mesh.materials[slot].albedo.as_ref()?;
    let mut hist = [[0.0_f64; 256]; 3];
    let mut total = 0.;
    for part in mesh.parts.iter().filter(|p| p.material as usize == slot) {
        let start = part.first_index as usize;
        for tri in mesh.indices.get(start..start + part.index_count as usize)?.chunks_exact(3) {
            let uv = |i: usize| mesh.uvs.get(tri[i] as usize).copied();
            let (a, b, c) = (uv(0)?, uv(1)?, uv(2)?);
            let weight = ((b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])).abs() as f64;
            if !weight.is_finite() || weight == 0. {
                continue;
            }
            let coord = |k: usize, size: u32| {
                let t = (a[k] + b[k] + c[k]) / 3.;
                (t.rem_euclid(1.) * size as f32) as usize
            };
            let pos = 4 * (coord(1, image.height) * image.width as usize + coord(0, image.width));
            let pixel = image.rgba.get(pos..pos + 3)?;
            for (channel, &value) in hist.iter_mut().zip(pixel) {
                channel[value as usize] += weight;
            }
            total += weight;
        }
    }
    if total == 0. {
        return None;
    }
    Some(hist.map(|channel| {
        let mut rest = total * 0.5;
        channel.iter().position(|w| { rest -= w; rest <= 0. }).unwrap_or(255) as u8
    }))
}

/// Recoat before resizing, mip generation and compression. Keeping the old chip normals
/// or polished spots under a clean colour still makes tiny highlights flash in motion.
pub fn finish_paint(mesh: &mut ParkAssetMesh, slot: usize) {
    let Some(mat) = mesh.materials.get(slot) else { return };
    if paint_recipe(mat).is_empty() {
        return;
    }
    let Some(tone) = pigment(mesh, slot) else { return };
    recoat(&mut mesh.materials[slot], tone);
}

/// Fill a small isolated notch along an otherwise straight run of millwork. A dent
/// can span several bevel facets, each with its own short pair of edges. Work on
/// mesh neighbours, never across an opening, a material boundary or a UV split.
pub(crate) fn straighten_paint(mesh: &mut ParkAssetMesh, slot: usize) {
    use glam::Vec3;

    if paint_recipe(&mesh.materials[slot]).is_empty() || mesh.normals.len() != mesh.positions.len() {
        return;
    }
    let mut adjacent = vec![Vec::<usize>::new(); mesh.positions.len()];
    let mut shared = vec![false; adjacent.len()];
    for part in &mesh.parts {
        let start = part.first_index as usize;
        let Some(indices) = mesh.indices.get(start..start + part.index_count as usize) else { return };
        for face in indices.chunks_exact(3) {
            if face.iter().any(|&i| i as usize >= adjacent.len()) {
                return;
            }
            for &v in face {
                let i = v as usize;
                if part.material as usize != slot {
                    shared[i] = true;
                } else {
                    for &u in face {
                        let row = &mut adjacent[i];
                        if v != u && row.len() <= 12 && !row.contains(&(u as usize)) {
                            row.push(u as usize);
                        }
                    }
                }
            }
        }
    }

    // Use the original one-ring throughout. Reject ambiguous matches rather than
    // moving a profile corner or pulling two fillets into one.
    let point = |i: usize| Vec3::from(mesh.positions[i]);
    let normal = |i: usize| Vec3::from(mesh.normals[i]);
    let mut repairs = Vec::new();
    'vertex: for (i, row) in adjacent.iter().enumerate() {
        if shared[i] || row.len() > 12 {
            continue;
        }
        let mut repair = None;
        for (j, &a) in row.iter().enumerate() {
            for &b in &row[j + 1..] {
                // The two intact ends of a centimetre-scale chip lie on the
                // same extrusion axis in model space, within 0.18 mm.
                let chord = point(b) - point(a);
                let d = chord.abs();
                let k = if d.x >= d.y.max(d.z) { 0 } else if d.y > d.z { 1 } else { 2 };
                let span = chord[k];
                if !(0.009..=0.043).contains(&span.abs()) {
                    continue;
                }
                let axis = [Vec3::X, Vec3::Y, Vec3::Z][k];
                let t = (point(i)[k] - point(a)[k]) / span;
                if (t - 0.5).abs() > 0.08 || (chord - axis * span).length() > 0.00018 {
                    continue;
                }
                let p = point(a).lerp(point(b), t);
                let ends = normal(a) + normal(b);
                if !(0.00012..=0.0026).contains(&p.distance(point(i)))
                    || normal(a).dot(normal(b)) < 0.93
                    || normal(i).dot(ends) < 1.76
                {
                    continue;
                }
                if repair.is_some() {
                    continue 'vertex;
                }
                repair = Some((i, p, ends.normalize(), a, b, chord.normalize()));
            }
        }
        repairs.extend(repair);
    }
    for (i, p, n, a, b, tangent) in repairs {
        mesh.positions[i] = p.to_array();
        mesh.normals[i] = n.to_array();
        // The tilt reaches both shoulders of the notch. Remove only the component
        // along the repaired run, retaining the bevel across it.
        for j in [a, i, b] {
            if !shared[j] {
                let old = Vec3::from(mesh.normals[j]);
                if let Some(n) = (old - tangent * old.dot(tangent)).try_normalize() {
                    mesh.normals[j] = n.to_array();
                }
            }
        }
    }
}

fn recoat(mat: &mut ParkAssetMaterial, tone: [u8; 3]) {
    // Keep fine grain near the median and roll off large excursions (exposed wood,
    // cracks and filler) to a few sRGB levels. A lookup avoids a divide per channel.
    let curves = tone.map(|mid| {
        std::array::from_fn::<_, 256, _>(|i| {
            let d = i as f32 - mid as f32;
            (mid as f32 + d * 5. / (7. + d.abs())).round() as u8
        })
    });
    if let Some(map) = &mut mat.albedo {
        for p in map.rgba.chunks_exact_mut(4) {
            for k in 0..3 {
                p[k] = curves[k][p[k] as usize];
            }
        }
    }
    if let Some(map) = &mut mat.normal {
        for p in map.rgba.chunks_exact_mut(4) {
            // One quarter of the relief, preserving +Y and the unit hemisphere.
            let x = (p[0] as f32 - 127.5) * 0.25;
            let y = (p[1] as f32 - 127.5) * 0.25;
            p[0] = (127.5 + x).round() as u8;
            p[1] = (127.5 + y).round() as u8;
            p[2] = (127.5 + (127.5 * 127.5 - x * x - y * y).sqrt()).round() as u8;
        }
    }
    if let Some(map) = &mut mat.orm {
        for p in map.rgba.chunks_exact_mut(4) {
            // Satin dielectric. Retain the baked contact occlusion and height.
            p[1] = p[1].max(128);
            p[2] = 0;
        }
    }
}


pub const SWITCHES: [&str; 2] = ["--indoor-finish", "--no-indoor-finish"];

pub fn accepts(arg: &str) -> bool {
    SWITCHES.contains(&arg)
}

#[cfg(test)]
fn requested<S: AsRef<str>>(args: impl Iterator<Item = S>) -> bool {
    args.filter(|a| accepts(a.as_ref())).last().is_some_and(|a| a.as_ref() == SWITCHES[0])
}

/// Whether the command line asks for it (off).
pub fn on() -> bool {
    #[cfg(test)]
    if let Some(forced) = FORCED.with(|f| f.get()) {
        return forced;
    }
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| crate::room_base::part(crate::rt_gi::process_args(), SWITCHES[0], SWITCHES[1]))
}

/// The switch, or the lab's toggle `indoor_finish` in a running engine.
pub(crate) fn wanted() -> bool {
    crate::lab::toggle_bool("indoor_finish", on())
}

#[cfg(test)]
thread_local! {
    /// (tests) The switch for the shaders this thread builds, whatever the command line says.
    pub(crate) static FORCED: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn paint_uses_its_own_faces_and_leaves_shared_hardware_and_outdoor_wood_alone() {
        use eo_assets::park_models::{DecodedImage, ParkAssetPart};
        let map = |p: [u8; 4]| Some(DecodedImage { width: 4, height: 4, rgba: p.repeat(16) });
        let mut paint = ParkAssetMaterial {
            name: "paint:wood:interior".into(),
            alpha_mode: eo_assets::glb::AlphaMode::Opaque,
            alpha_cutoff: 0.5,
            emissive: [0.; 3],
            emissive_strength: 0.,
            double_sided: false,
            base_color: [1.; 4],
            roughness: 1.,
            metallic: 1.,
            albedo: map([24, 13, 6, 255]),
            normal: map([180, 80, 234, 255]),
            orm: map([182, 45, 12, 107]),
        };
        // A blue finish occupies a small corner of a brown atlas.
        paint.albedo.as_mut().unwrap().rgba[..4].copy_from_slice(&[95, 151, 202, 255]);
        let mut mesh = ParkAssetMesh {
            materials: vec![paint.clone(); 3],
            uvs: vec![[0., 0.], [0.6, 0.], [0., 0.6]],
            indices: vec![0, 1, 2],
            parts: vec![ParkAssetPart {
                material: 0, first_index: 0, index_count: 3, min: [0.; 3], max: [1.; 3],
            }],
            ..Default::default()
        };
        mesh.materials[1].name = "hardware:brass:interior".into();
        mesh.materials[2].name = "paint:wood:exterior".into();
        FORCED.with(|s| s.set(Some(false)));
        assert_eq!(paint_recipe(&paint), "");
        finish_paint(&mut mesh, 0);
        assert_eq!(mesh.materials[0].albedo.as_ref().unwrap().rgba, paint.albedo.as_ref().unwrap().rgba);
        FORCED.with(|s| s.set(Some(true)));
        assert!(!paint_recipe(&paint).is_empty());
        for mat in &mesh.materials[1..] {
            assert_eq!(paint_recipe(mat), "");
        }
        assert_eq!(pigment(&mesh, 0), Some([95, 151, 202]));
        // Preserve the bevel profile and the seam between separate islands. The
        // middle point dips by 1 mm along a 30 mm straight run of painted trim.
        let mut notched = mesh.clone();
        notched.positions = vec![[0., 0., 0.], [0.001, 0.015, 0.], [0., 0.03, 0.], [0., 0.015, 0.08]];
        notched.normals = vec![[1., 0., 0.]; 4];
        notched.indices = vec![0, 1, 3, 1, 2, 3];
        notched.parts[0].index_count = 6;
        let mut fixed = notched.clone();
        straighten_paint(&mut fixed, 0);
        assert_eq!(fixed.positions[1], [0., 0.015, 0.]);
        assert_eq!(fixed.positions[3], notched.positions[3]);
        assert_eq!(fixed.normals, notched.normals);
        let mut corner = notched.clone();
        corner.normals[2] = [0., 0., 1.];
        straighten_paint(&mut corner, 0);
        assert_eq!(corner.positions, notched.positions);
        let mut joint = notched.clone();
        joint.parts.push(ParkAssetPart { material: 1, ..joint.parts[0].clone() });
        straighten_paint(&mut joint, 0);
        assert_eq!(joint.positions, notched.positions);
        let mut step = notched.clone();
        step.positions[1][0] = 0.008;
        straighten_paint(&mut step, 0);
        assert_eq!(step.positions[1][0], 0.008);
        finish_paint(&mut mesh, 0);
        FORCED.with(|s| s.set(None));
        let after = &mesh.materials[0];
        let a = &after.albedo.as_ref().unwrap().rgba;
        assert_eq!(&a[..4], &[95, 151, 202, 255]);
        assert!(a[4] >= 90 && a[5] >= 146 && a[6] >= 197 && a[6] < 202);
        let n = &after.normal.as_ref().unwrap().rgba;
        assert!(n[0] > 128 && n[0] < 145 && n[1] < 128 && n[1] > 110 && n[2] > 250);
        let o = &after.orm.as_ref().unwrap().rgba;
        assert!(o[1] >= 128);
        assert_eq!([o[0], o[2], o[3]], [182, 0, 107]);
        for other in &mesh.materials[1..] {
            assert_eq!(other.albedo.as_ref().unwrap().rgba, paint.albedo.as_ref().unwrap().rgba);
        }
        mesh.uvs.fill([0., 0.]);
        assert_eq!(pigment(&mesh, 0), None);
    }

    #[test]
    fn indoor_finish_follows_the_last_switch() {
        assert!(!requested(std::iter::empty::<&str>()));
        assert!(requested(["--no-indoor-finish", "--indoor-finish"].into_iter()));
        assert!(!requested(["--indoor-finish", "--no-indoor-finish"].into_iter()));
    }

    /// A room 4 m by 5 m whose box ends 5 cm behind the walls' faces, turned as the avenue is: which
    /// faces the shader counts as the room's.
    #[test]
    fn a_face_that_looks_into_the_room_from_inside_the_wall_is_indoors() {
        use crate::interior_volumes::{IV_SEAL_SKY, InteriorVolume};
        use crate::look::{self, ShaderFeatures};
        use crate::wgsl_cpu::{Shader, V};
        use wgpu::naga;
        FORCED.with(|s| s.set(Some(true)));
        let src = look::with_shader_features(ShaderFeatures { interior_volumes: true, ..ShaderFeatures::NONE }, || look::city_shader_source_class(look::CITY_GENERAL));
        FORCED.with(|s| s.set(None));
        let mut shader = Shader::new(naga::front::wgsl::parse_str(&src).unwrap_or_else(|e| panic!("{}", e.emit_to_string(&src))));
        shader.stub("iv_count", V::U(1));
        shader.stub("iv_possible", V::B(true));
        let (across, back, origin) = ([0.6f64, 0.8], [-0.8f64, 0.6], [30.0f64, -12.0]);
        let volume = InteriorVolume::from_basis(origin, across, back, [4.1, 5.1], 10.0, 12.6, IV_SEAL_SKY).unwrap();
        let fields: &[f32] = bytemuck::cast_slice(std::slice::from_ref(&volume));
        shader.store(&shader.global("lx_interiors"), V::L(vec![V::L(fields.chunks(4).map(V::vec).collect())]));
        // a point of the room's frame (across, up, back) and the way the face looks there
        let indoors = |at: [f64; 3], n: [f64; 3]| {
            let turn = |a: f64, b: f64| [across[0] * a + back[0] * b, across[1] * a + back[1] * b];
            let (p, m) = (turn(at[0], at[2]), turn(n[0], n[2]));
            let args = vec![V::vec(&[(origin[0] + p[0]) as f32, (10.0 + at[1]) as f32, (origin[1] + p[1]) as f32]), V::vec(&[m[0] as f32, n[1] as f32, m[1] as f32])];
            shader.call("ivf_look", args) == Some(V::B(true))
        };
        let (into, out, side, up) = ([0.0, 0.0, 1.0], [0.0, 0.0, -1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]);
        assert!(indoors([2.0, 1.2, 0.05], into), "the wall's own face");
        assert!(indoors([2.0, 0.0, 2.0], up), "the floor");
        for deep in [0.05, 0.15, 0.23] {
            assert!(indoors([2.0, 1.2, -deep], into), "a door leaf {deep} m behind the box");
            assert!(!indoors([2.0, 1.2, -deep], out), "the same leaf's street face");
            assert!(!indoors([2.0, 1.2, -deep], side), "the opening's side, on whichever side of its glass");
            assert!(!indoors([2.0, 0.9, -deep], up), "the sill in front of the glass or behind it");
        }
        assert!(!indoors([2.0, 1.2, -0.40], into), "a fence or a wall beyond the house's own");
        assert!(!indoors([2.0, 3.2, -0.10], into), "the storey over the room");
        assert!(!indoors([-0.10, 1.2, -3.0], into), "the street");
    }

    /// The run-off drawn under an unmarked wall's storey lines (facade_age.wgsl `fw_apply`: every
    /// 3.25 m from 0.85 m over the street) ends in an edge, which stood 1.3 m over the floor of a
    /// room one storey up. A street wall keeps it; a room's wall keeps its own paint, whatever its
    /// height and wear.
    #[test]
    fn no_rain_runs_down_a_rooms_wall() {
        use crate::look::{self, AAA_DETAIL, ShaderFeatures};
        use crate::wgsl_cpu::{Shader, V};
        use wgpu::naga;
        FORCED.with(|s| s.set(Some(true)));
        let f = ShaderFeatures { interior_volumes: true, facade_patina: true, aaa_buildings: AAA_DETAIL, ..ShaderFeatures::NONE };
        let src = look::with_shader_features(f, || look::city_shader_source_class(look::CITY_GENERAL));
        FORCED.with(|s| s.set(None));
        let mut shader = Shader::new(naga::front::wgsl::parse_str(&src).unwrap_or_else(|e| panic!("{}", e.emit_to_string(&src))));
        shader.stub("amb_on", V::B(false));
        let with = |of: &str, fields: &[(&str, V)]| {
            let mut v = shader.zeros(of);
            let V::L(l) = &mut v else { unreachable!() };
            for (name, value) in fields {
                l[shader.member(of, name)] = value.clone();
            }
            v
        };
        const PAINT: [f32; 3] = [0.62, 0.60, 0.55];
        shader.store(&shader.global("objects"), V::L(vec![with("Object", &[("max", V::vec(&[8.0, 7.2, 0.0])), ("kind", V::U(5))])]));
        shader.store(&shader.global("fa_ages"), V::L(vec![V::vec(&[3.6, 0.0, 0.0, 0.0])]));
        let material = with("Material", &[("flags", V::U(crate::facade::material_flags("interior-smooth-plaster", false, false)))]);
        // before the mark, or the first `forget` takes it along
        let is_indoors = shader.global("ivf_indoors");
        let start = shader.mark();
        // the paint's green left at `h` over the street, a mean along the wall
        let left = |indoors: bool, h: f32| {
            shader.store(&is_indoors, V::B(indoors));
            let of = |along: f32| {
                let s = shader.alloc(with("Surface", &[("albedo", V::vec(&PAINT)), ("rough", V::F(0.8)), ("ao", V::F(1.0))]));
                let (world, n, d) = (V::vec(&[along, h, 0.0]), V::vec(&[0.0, 0.0, 1.0]), V::vec(&[0.002, 0.0, 0.0]));
                shader.call("fw_apply", vec![s.clone(), material.clone(), world, n, V::U(0), V::F(-1.0), V::vec(&[0.0, 0.0]), V::F(0.0), d, V::vec(&[0.0, 0.002, 0.0])]);
                let out = shader.load(&s).list()[shader.member("Surface", "albedo")].floats()[1] / PAINT[1];
                shader.forget(start);
                out
            };
            (0..40).map(|k| of(0.13 * k as f32)).sum::<f32>() / 40.0
        };
        let (under, over) = (left(false, 4.06), left(false, 4.14));
        println!("a street wall under and over the line at 4.10 m: {under:.3} and {over:.3}");
        assert!(under < over - 0.02, "the line this keeps out of rooms: {under} and {over}");
        for h in [0.02, 0.3, 1.0, 2.9, 4.06, 4.14, 5.4, 6.9] {
            assert_eq!(left(true, h), 1.0, "{h} m up");
        }
    }

    /// An untextured, untagged surface out of doors ages as painted iron: streaks, rust, chalk
    /// (`--smooth-uv`). A room's plaster under the same call keeps its paint: its colour within
    /// 2.5 % each way, its hue, its roughness and no metal.
    #[test]
    fn a_rooms_paint_neither_streaks_nor_rusts() {
        use crate::look::{self, ShaderFeatures};
        use crate::wgsl_cpu::{Shader, V};
        use wgpu::naga;
        FORCED.with(|s| s.set(Some(true)));
        let f = ShaderFeatures { interior_volumes: true, ..ShaderFeatures::NONE };
        let src = crate::pbr_pipeline::with_mask(crate::pbr_pipeline::BIT_SMOOTH_UV, || look::with_shader_features(f, || look::city_shader_source_class(look::CITY_GENERAL)));
        FORCED.with(|s| s.set(None));
        assert!(src.contains("gp_u = geom_indoor_pbr(") && src.contains("let gp_room = ivf_room();"));
        let mut shader = Shader::new(naga::front::wgsl::parse_str(&src).unwrap_or_else(|e| panic!("{}", e.emit_to_string(&src))));
        const LIME: [f32; 3] = [0.77, 0.71, 0.56];
        let start = shader.mark();
        // the share of the paint's red and blue left at points of a wall 6 m by 3 m, and its metal
        let mut wall = |room: bool| {
            let mut seen = vec![];
            for k in 0..240 {
                let at = V::vec(&[0.25 * (k % 24) as f32 + 0.07, 0.3 * (k / 24) as f32 + 0.05, 7.0]);
                let (n, paint) = (V::vec(&[0.0, 0.0, 1.0]), V::vec(&LIME));
                let scan = shader.zeros("GeomScanDetail");
                let out = if room {
                    shader.call("geom_indoor_pbr", vec![n, paint, V::F(0.62), V::F(0.0), V::F(1.0), at, V::F(0.004), V::F(4.0), scan])
                } else {
                    shader.call("geom_untextured_pbr", vec![n.clone(), paint, V::F(0.62), V::F(0.0), V::F(1.0), n, at.clone(), at, V::F(0.004), V::F(0.0), V::F(4.0), V::B(false), scan, V::F(0.0), V::U(0), V::U(0), V::B(false)])
                }
                .expect("a surface");
                let field = |name| out.list()[shader.member("GeomUntexturedOut", name)].clone();
                let c = field("albedo").floats();
                seen.push([c[0] / LIME[0], c[2] / LIME[2], field("rough").f(), field("metal").f()]);
                shader.forget(start);
            }
            let of = |i: usize| seen.iter().map(|s| s[i]).fold((f32::MAX, f32::MIN), |(a, b), v| (a.min(v), b.max(v)));
            [of(0), of(1), of(2), of(3)]
        };
        let (street, room) = (wall(false), wall(true));
        println!("red, blue, roughness and metal left on plaster: street {street:.2?}, room {room:.2?}");
        assert!(street[0].0 < 0.80, "the streaks this keeps out of rooms");
        assert!(room[0].0 > 0.97 && room[0].1 < 1.03 && (room[0].0 - room[1].0).abs() < 0.002);
        assert!(room[2] == (0.62, 0.62) && room[3] == (0.0, 0.0));
    }

    /// A mistake in the shader's own text shows only when it is built, and both switches are off
    /// in a plain run: here they are on, one at a time and together, in every class of the city.
    #[test]
    fn the_city_builds_with_the_indoor_finish_and_masonry_trim() {
        use crate::look::{self, ShaderFeatures};
        use crate::pbr_pipeline as p;
        use wgpu::naga;
        let f = ShaderFeatures { interior_volumes: true, ..ShaderFeatures::NONE };
        let layers = p::BIT_AGE_MODEL | p::BIT_DECALS_BY_CAUSE | p::BIT_TRIM_SHEETS;
        for (rooms, masonry) in [(false, false), (true, false), (false, true), (true, true)] {
            FORCED.with(|s| s.set(Some(rooms)));
            crate::trim_on_masonry::FORCED.with(|s| s.set(Some(masonry)));
            let built = p::with_mask(layers, || {
                look::with_shader_features(f, || {
                    let mut all: Vec<(String, String)> = [look::CITY_GENERAL, look::CITY_STREET, look::CITY_LANDMARK, look::CITY_SPECIAL, look::CITY_GLASS]
                        .into_iter()
                        .map(|class| (format!("class {class}"), look::city_shader_source_class(class)))
                        .collect();
                    all.push(("blend".into(), look::city_shader_source_blend()));
                    all.push(("probe".into(), look::city_shader_source_probe()));
                    all
                })
            });
            // the wall's joints, its age, its decals, its trim and the look-up itself
            let general = &built[0].1;
            let uses = general.matches("ivf_indoors").count();
            assert!(if rooms { uses >= 7 } else { uses == 0 }, "rooms {rooms}: {uses} uses");
            assert_eq!(general.contains("bldg_ext = bldg_ext && !ivf_indoors"), rooms, "rooms {rooms}");
            // a room's paint fills the scan's pits, over the key light too
            assert_eq!(general.contains("micro_ao = mix(1.0, micro_ao, room_relief)"), rooms, "rooms {rooms}");
            assert_eq!(general.contains("stone_trim = stone_trim && trim_wears("), masonry, "masonry {masonry}");
            // precast cladding grooves: without the switch their strength is the joints' own, set once
            assert_eq!(general.matches("var keep_panel = keep_j;").count(), 1, "masonry {masonry}");
            assert_eq!(general.matches("keep_panel = ").count(), if masonry { 2 } else { 1 }, "masonry {masonry}");
            for (name, src) in &built {
                let module = naga::front::wgsl::parse_str(src).unwrap_or_else(|e| panic!("{name}, rooms {rooms}, masonry {masonry}: {}", e.emit_to_string(src)));
                naga::valid::Validator::new(naga::valid::ValidationFlags::all(), naga::valid::Capabilities::all())
                    .validate(&module)
                    .unwrap_or_else(|e| panic!("{name}, rooms {rooms}, masonry {masonry}: {}", e.emit_to_string(src)));
            }
        }
        FORCED.with(|s| s.set(None));
        crate::trim_on_masonry::FORCED.with(|s| s.set(None));
    }
}
