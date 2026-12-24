//! What one triangle's shader has to know: the list it is drawn in, its object's
//! kind and the whole numbers of its material. Triangles that agree on these run
//! the same code, so a shader can have them built in.
use crate::{GpuMaterial, GpuObject};
use std::collections::HashMap;

/// The object kinds with shaders of their own; class 0 is every other kind.
pub(crate) const KINDS: usize = 32;
/// As many get their class at the start. The rest waits for kinds that come on screen later.
const AT_START: usize = 15;

/// A kind word and a material record that stands for its class.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Known {
    pub kind: u32,
    pub record: usize,
    /// (`--city-bin-folds`) what the class claims beyond the record's words (`folds::Classes`)
    pub folds: u32,
}

/// Whether a shader has `v` built in: whole numbers are the switches and codes that code
/// hangs on. A fraction is a quantity (a roughness, a scale). It is read, as the compiler
/// would fold it into its neighbours and round another way.
fn built_in(v: f32) -> bool {
    v.is_finite() && v.fract() == 0.0
}

/// What a record's shader hangs on: the words that records of one class agree on.
pub(crate) fn words(m: &GpuMaterial) -> [u32; 16] {
    let mut words: [u32; 16] = bytemuck::cast(*m);
    for (k, word) in words.iter_mut().enumerate() {
        match k {
            0..3 => *word = 0,
            12 | 13 => {} // the layer and the flags
            // (no number has these bits)
            _ if !built_in(f32::from_bits(*word)) => *word = u32::MAX,
            _ => {}
        }
    }
    words
}

/// Each record's class (records that differ in colour or in fractions only share one), and
/// one record of each class.
pub(crate) fn material_classes(materials: &[GpuMaterial]) -> (Vec<u32>, Vec<usize>) {
    let mut seen = HashMap::new();
    let mut one = vec![];
    let of = materials.iter().enumerate().map(|(i, m)| {
        let words = words(m);
        *seen.entry(words).or_insert_with(|| {
            one.push(i);
            one.len() as u32 - 1
        })
    });
    (of.collect(), one)
}

/// The kind words of the most triangles, for the first classes from 1 up.
pub(crate) fn kinds(objects: &[GpuObject]) -> Vec<u32> {
    let mut triangles = HashMap::<u32, u64>::new();
    for o in objects.iter().filter(|o| o.index_count > 0) {
        *triangles.entry(o.kind).or_default() += u64::from(o.index_count);
    }
    let mut kinds: Vec<_> = triangles.into_iter().collect();
    kinds.sort_by_key(|&(kind, n)| (std::cmp::Reverse(n), kind));
    kinds.truncate(AT_START);
    kinds.into_iter().map(|(kind, _)| kind).collect()
}

/// `src` with its fragment stage reading its object and its material through `bin_object` and
/// `bin_material`, which the caller adds.
pub(crate) fn fragment_reads(src: &str) -> String {
    let src = src
        .replace("objects[in.object]", "bin_object(in.object)")
        .replace("objects[object]", "bin_object(object)")
        .replace("materials[in.material]", "bin_material(in.material)");
    assert!(src.contains("= bin_material(in.material);"), "the city's fragment shader reads its material another way");
    src
}

/// `src` (a bin's shader) for triangles of `known` alone. The object, the colour and
/// the record's fractions are still read; the kind and the rest of the record are
/// constants, so the compiler leaves out what they never reach.
pub(crate) fn source(src: &str, known: Known, materials: &[GpuMaterial]) -> String {
    let m = &materials[known.record];
    // Rust prints the shortest decimal that reads back as the same number.
    let number = |v: f32, read: &str| if built_in(v) { format!("{v:?}f") } else { format!("m.{read}") };
    let vec4 = |v: [f32; 4], of: &str| format!("vec4<f32>({})", [0, 1, 2, 3].map(|k| number(v[k], &format!("{of}.{}", ["x", "y", "z", "w"][k]))).join(", "));
    let src = fragment_reads(src).replace("objects[inst]", "bin_object(inst)");
    // (`--city-surface-shaders`)
    let (kind, bytes) = super::surfaces::split(known.kind);
    let src = match bytes {
        Some(bytes) => super::surfaces::source(src, bytes),
        None => src,
    };
    let own = format!(
        "{src}\n// (`--city-bins`; city_bins/signature.rs) what every triangle of this bin shares\n\
         fn bin_object(i: u32) -> Object {{\n    var o = objects[i];\n    o.kind = {kind}u;\n    return o;\n}}\n\
         fn bin_material(i: u32) -> Material {{\n    let m = materials[i];\n    return Material(vec4<f32>(m.base.rgb, {alpha}), {emissive}, {params}, {layer}i, {flags}u, {flatten}, {absorption});\n}}\n",
        alpha = number(m.base[3], "base.a"),
        emissive = vec4(m.emissive, "emissive"),
        params = vec4(m.params, "params"),
        layer = m.layer,
        flags = m.flags,
        flatten = number(m.rough_flatten, "rough_flatten"),
        absorption = number(m.thin_absorption, "thin_absorption"),
    );
    super::folds::source(own, known.folds, known.record)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::scene::ObjectKind;

    #[test]
    fn records_that_differ_in_colour_or_fractions_only_share_a_class() {
        let plain = GpuMaterial { params: [0.9, 0.0, 0.0, 0.0], ..GpuMaterial::vertex_colour() };
        let red = GpuMaterial { base: [0.5, 0.1, 0.1, plain.base[3]], ..plain };
        let clear = GpuMaterial { base: [0.5, 0.1, 0.1, 0.5], ..plain };
        let glossy = GpuMaterial { params: [0.2, 0.0, 0.0, 0.0], ..plain };
        let metal = GpuMaterial { params: [0.2, 1.0, 0.0, 0.0], ..plain };
        let broken = GpuMaterial { params: [f32::NAN, 1.0, 0.0, 0.0], ..plain };
        let other = GpuMaterial { layer: plain.layer + 1, ..plain };
        let (of, one) = material_classes(&[plain, red, clear, glossy, metal, broken, other, red]);
        assert_eq!(of, [0, 0, 1, 0, 2, 2, 3, 0]);
        assert_eq!(one, [0, 2, 4, 6]);
    }

    #[test]
    fn a_shader_reads_the_fractions_and_has_the_whole_numbers() {
        let m = GpuMaterial { base: [0.5, 0.1, 0.1, 1.0], emissive: [0.0, 0.25, 0.0, -9.0], params: [0.3, 1.0, 0.0, f32::INFINITY], layer: 4, flags: 34, rough_flatten: -67.0, thin_absorption: 0.12 };
        let own = source("var m = materials[in.material]; let o = objects[in.object];", Known { kind: 9, record: 0, folds: 0 }, &[m]);
        assert!(own.contains("Material(vec4<f32>(m.base.rgb, 1.0f), vec4<f32>(0.0f, m.emissive.y, 0.0f, -9.0f), vec4<f32>(m.params.x, 1.0f, 0.0f, m.params.w), 4i, 34u, -67.0f, m.thin_absorption)"), "{own}");
        assert!(own.contains("o.kind = 9u;"));
    }

    #[test]
    fn the_kinds_with_the_most_triangles_get_classes() {
        let object = |kind, index_count| GpuObject { kind, index_count, ..GpuObject::new(ObjectKind::Building, [0.; 3], [1.; 3], 0, 0, 0) };
        let mut objects: Vec<_> = (0..40).map(|k| object(100 + k, 3 * k)).collect();
        objects.push(object(7, 3000));
        let kinds = kinds(&objects);
        assert_eq!(kinds.len(), AT_START);
        assert_eq!(kinds[..3], [7, 139, 138]);
    }
}
