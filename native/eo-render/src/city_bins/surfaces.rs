//! `--city-surface-shaders` (off by default), with `--city-bins`: a street's and the ground's
//! triangles run a shader made for the surface their vertices name, as a wall's run one for its
//! material.
//!
//! A street vertex names its class in its colour's alpha (asphalt, gutter, kerb, footway, verge;
//! draw.wgsl `SC_*`), and a terrain vertex says there and in its normal's spare byte whether it is
//! plain ground. Read at run time, every street pixel holds the code of all classes and room for
//! what the largest of them keeps. Where a triangle's three corners agree, the bytes are constants
//! of its shader. The picture stays the same: what is interpolated between three equal values is
//! that value, but for its last bits, and the shaders round the class and compare the rest against
//! steps far from it.
//!
//! The bins sort by the object's kind word (`signature.rs` `Known`), so the surface goes into that
//! word's top byte, which no street or terrain object uses. Lab toggle `city_surfaces`.
use std::sync::OnceLock;

pub const SWITCHES: [&str; 2] = ["--city-surface-shaders", "--no-city-surface-shaders"];

pub fn accepts(arg: &str) -> bool {
    SWITCHES.contains(&arg)
}

fn asked() -> bool {
    static ASKED: OnceLock<bool> = OnceLock::new();
    *ASKED.get_or_init(|| {
        let args: Vec<String> = std::env::args().collect();
        crate::facade::last_switch(&args, "--city-surface-shaders", "--no-city-surface-shaders")
    })
}

/// Whether this frame's triangles are sorted by their surface too.
pub(crate) fn on() -> bool {
    crate::lab::toggle_bool("city_surfaces", asked())
}

const TOP: u32 = 24;
const TERRAIN: u32 = crate::scene::ObjectKind::Terrain as u32;
const STREET: u32 = crate::scene::ObjectKind::Street as u32;
/// A street's classes that get shaders of their own: 0 up to this (`SURFACES` in city_bins.wgsl).
const CLASSES: u32 = 32;
/// Ground with full alpha: with a clear spare byte, and with any.
const PLAIN: u32 = 64;
const FULL: u32 = 65;

/// What the triangles of a bin share of their vertices' bytes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Bytes {
    /// The colour's alpha.
    pub alpha: u32,
    /// The normal's spare byte.
    pub spare: Option<u32>,
}

/// A bin's kind word: the objects' own, and what their vertices say.
pub(crate) fn split(word: u32) -> (u32, Option<Bytes>) {
    match (word & ((1 << TOP) - 1), word >> TOP) {
        (STREET, class @ 1..=CLASSES) => (STREET, Some(Bytes { alpha: class - 1, spare: None })),
        (TERRAIN, PLAIN) => (TERRAIN, Some(Bytes { alpha: 255, spare: Some(0) })),
        (TERRAIN, FULL) => (TERRAIN, Some(Bytes { alpha: 255, spare: None })),
        _ => (word, None),
    }
}

/// A bin's shader `src` with its fragments' `aux` as `bytes` say (`vs`: the alpha in 255ths, the
/// normal's w).
pub(crate) fn source(src: String, bytes: Bytes) -> String {
    const ENTRY: &str = "fn fs_rtg(in: VOut) -> RtgOut {\n";
    assert_eq!(src.matches(ENTRY).count(), 1, "the bin's fragment entry has another form");
    let spare = bytes.spare.map_or(String::new(), |b| format!("    in.aux.y = {:?};\n", f32::from(b as u8 as i8) / 127.0));
    let known = format!(
        "fn fs_rtg(in_read: VOut) -> RtgOut {{\n    var in = in_read;\n    // (`--city-surface-shaders`) the same at all three corners\n    in.aux.x = {:?};\n{spare}",
        bytes.alpha as f32,
    );
    src.replacen(ENTRY, &known, 1)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_last_switch_wins_and_the_word_reads_back() {
        let args = |list: &[&str]| list.iter().map(|s| s.to_string()).collect::<Vec<_>>();
        let [with, without] = SWITCHES;
        assert!(accepts(with) && accepts(without) && !accepts("--city-bins"));
        assert!(crate::facade::last_switch(&args(&[without, with]), with, without));
        assert!(!crate::facade::last_switch(&args(&[with, without]), with, without));
        assert_eq!(split(6), (6, None));
        assert_eq!(split(6 | 1 << TOP), (6, Some(Bytes { alpha: 0, spare: None })));
        assert_eq!(split(6 | 6 << TOP), (6, Some(Bytes { alpha: 5, spare: None })));
        assert_eq!(split(6 | (CLASSES + 1) << TOP), (6 | (CLASSES + 1) << TOP, None));
        assert_eq!(split(1 | PLAIN << TOP), (1, Some(Bytes { alpha: 255, spare: Some(0) })));
        assert_eq!(split(1 | FULL << TOP), (1, Some(Bytes { alpha: 255, spare: None })));
        // the house's bits and the see-through bit are not surfaces
        for word in [4 | 1 << 29, 5 | 64 << TOP, 6 | 256, 1 | 1 << 14, 6 | 1 << 14 | 3 << TOP] {
            assert_eq!(split(word), (word, None));
        }
    }

    /// The sort's own function, run on the processor over vertices as the city packs them.
    #[test]
    fn the_sort_names_a_surface_only_where_the_corners_agree() {
        let src = crate::wgsl!("../city_bins.wgsl");
        for line in [format!("const SURFACES: u32 = {CLASSES}u;"), format!("const PLAIN: u32 = {PLAIN}u;"), format!("const FULL: u32 = {FULL}u;")] {
            assert_eq!(src.matches(&line).count(), 1, "{line}");
        }
        let start = src.find("fn surface_of(").unwrap();
        let body = &src[start..start + src[start..].find("\n}\n").unwrap() + 3];
        let consts = format!("const SURFACES: u32 = {CLASSES}u;\nconst PLAIN: u32 = {PLAIN}u;\nconst FULL: u32 = {FULL}u;\n");
        use crate::wgsl_cpu::{Shader, V};
        let shader = Shader::new(wgpu::naga::front::wgsl::parse_str(&format!("{consts}{body}")).unwrap());
        let word = |kind: u32, alpha: [u32; 3], spare: [u32; 3]| {
            let of = |v: [u32; 3]| V::L(v.map(V::U).to_vec());
            shader.call("surface_of", vec![V::U(kind), of(alpha), of(spare)]).unwrap().u()
        };
        assert_eq!(word(6, [5; 3], [1, 2, 3]), 6 | 6 << TOP);
        assert_eq!(word(6, [0; 3], [0; 3]), 6 | 1 << TOP);
        assert_eq!(word(6, [5, 5, 4], [0; 3]), 6);
        assert_eq!(word(6, [CLASSES; 3], [0; 3]), 6);
        assert_eq!(word(6, [255; 3], [0; 3]), 6);
        assert_eq!(word(1, [255; 3], [0; 3]), 1 | PLAIN << TOP);
        assert_eq!(word(1, [255; 3], [0, 0, 9]), 1 | FULL << TOP);
        assert_eq!(word(1, [255, 254, 255], [0; 3]), 1);
        assert_eq!(word(1, [5; 3], [0; 3]), 1);
        for kind in [0, 4, 5, 7, 9, 6 | 256, 1 | 1 << 14] {
            assert_eq!(word(kind, [5; 3], [0; 3]), kind);
        }
    }

    #[test]
    fn a_surfaces_shader_validates_and_drops_the_other_classes() {
        use crate::city_bins::signature::{self, Known};
        use crate::city_bins::traced_near::tests::{list_source, play};
        crate::look::with_shader_features(play(), || {
            let materials = [crate::street::street_material(), crate::GpuMaterial::vertex_colour()];
            for (class, record, word) in [
                (crate::look::CITY_STREET, 0, STREET | 1 << TOP),
                (crate::look::CITY_STREET, 0, STREET | 6 << TOP),
                (crate::look::CITY_GENERAL, 1, TERRAIN | PLAIN << TOP),
                (crate::look::CITY_GENERAL, 1, TERRAIN | FULL << TOP),
            ] {
                let list = list_source(class, true);
                let own = signature::source(&list, Known { kind: word, record, folds: 0 }, &materials);
                let (kind, bytes) = split(word);
                assert!(own.contains(&format!("    o.kind = {kind}u;\n")), "the object keeps its own kind");
                assert!(own.contains(&format!("    in.aux.x = {:?};\n", bytes.unwrap().alpha as f32)));
                assert_eq!(own.contains("    in.aux.y = 0.0;\n"), bytes.unwrap().spare.is_some());
                crate::cache_visibility_test::validate(&own);
                // (`--drop-replaced-light` makes its near shader from this one)
                let near = crate::city_bins::old_light::near_source(&own, true).expect("a near shader");
                assert!(near.contains("var in = in_read;"));
                crate::cache_visibility_test::validate(&near);
            }
        });
    }
}
