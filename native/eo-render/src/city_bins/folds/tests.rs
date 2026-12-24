use super::*;
use crate::scene::ObjectKind;

fn plain() -> GpuMaterial {
    GpuMaterial { params: [0.5, 0.0, 0.0, 0.0], ..GpuMaterial::vertex_colour() }
}

/// A closed box from `floor` to `ceil` over x and z from 0 to `side`, axis by axis.
fn room(side: f32, floor: f32, ceil: f32) -> InteriorVolume {
    InteriorVolume {
        origin_extent: [0.0, 0.0, side, side],
        inv_basis: [1.0, 0.0, 0.0, 1.0],
        y_bounds_flags: [floor, ceil, (IV_SEAL_SUN | IV_SEAL_SKY) as f32, 0.6],
        ..bytemuck::Zeroable::zeroed()
    }
}

#[test]
fn a_triangle_half_in_a_volume_is_not_sealed() {
    let boxes = seal_boxes(&[room(10.0, 0.0, 3.0)]);
    let all = |p: [[f32; 3]; 3]| p.into_iter().all(|p| boxes[0].holds(p));
    // a floor, and a wall a little inside
    assert!(all([[1.0, 0.0, 1.0], [9.0, 0.0, 1.0], [9.0, 0.0, 9.0]]));
    assert!(all([[0.02, 0.0, 1.0], [0.02, 2.9, 1.0], [0.02, 2.9, 9.0]]));
    // one corner through the wall, on it, under the floor, at the ceiling
    for corner in [[10.5, 0.0, 1.0], [10.0, 0.0, 1.0], [1.0, -0.01, 1.0], [1.0, 2.99, 1.0]] {
        assert!(!all([[1.0, 0.0, 1.0], [9.0, 0.0, 1.0], corner]), "{corner:?}");
    }
}

#[test]
fn a_box_gives_way_to_the_volumes_before_it() {
    // an open volume (a doorway) or a roof that lets light in is no sealed box
    let mut door = room(10.0, 0.0, 3.0);
    door.portal_rect = [1.0, 2.0, 1.0, 3.0];
    let mut hazy = room(10.0, 0.0, 3.0);
    hazy.y_bounds_flags[2] = IV_SEAL_SUN as f32;
    assert!(seal_boxes(&[door]).is_empty() && seal_boxes(&[hazy]).is_empty());
    // one of them before a closed box where it lies: the shader may take it first
    assert!(seal_boxes(&[door, room(10.0, 0.0, 3.0)]).is_empty());
    // far below, it does not matter
    let mut low = door;
    low.y_bounds_flags = [-20.0, -17.0, 3.0, 0.6];
    assert_eq!(seal_boxes(&[low, room(10.0, 0.0, 3.0)]).len(), 1);
    // two floors of a station: the lower box keeps clear of where the upper one half weighs
    let stacked = seal_boxes(&[room(10.0, 0.0, 3.0), room(10.0, -3.0, 0.02)]);
    assert_eq!(stacked.len(), 2);
    assert!(stacked[1].y[1] < -0.05, "{stacked:?}");
    assert_eq!(seal_words(&stacked)[0][0].to_bits(), 2);
}

#[test]
fn records_go_where_their_facts_say() {
    let brick = GpuMaterial { layer: 2, ..plain() };
    let materials = [plain(), GpuMaterial { base: [0.5, 0.1, 0.1, 1.0], ..plain() }, brick];
    let mut classes = Classes::new(&materials, 16);
    let base = classes.base.clone();
    assert_eq!((base[0], classes.bases()), (base[1], 2));
    let never = classes.never().unwrap();
    let (none, all): (HashSet<usize>, HashSet<usize>) = (HashSet::new(), (0..3).collect());
    let at = |t: &[u32], record: usize, variant: usize| t[VARIANTS * record + variant];
    // nothing asked for: the classes of the materials, whatever the triangle is
    let off = classes.assign(0, &all, &all, |_| false);
    assert!((0..3).all(|r| (0..VARIANTS).all(|v| at(&off, r, v) == base[r])));
    // a case of its own, and no tag
    classes.cases.insert(1);
    let on = classes.assign(ALL, &all, &all, |_| false);
    assert_eq!(at(&on, 0, 0), base[0]);
    assert_eq!(classes.folds[base[0] as usize], TAG);
    let own = at(&on, 1, 0);
    assert!(own > never, "{on:?}");
    assert_eq!((classes.one[own as usize], classes.folds[own as usize]), (1, MATERIAL | TAG));
    // sealed and baked triangles of one record: classes of their own, and records of one class share them
    assert_eq!(classes.folds[at(&on, 0, 1) as usize], TAG | SEALED);
    assert_eq!(classes.folds[at(&on, 0, 2) as usize], TAG | BAKED);
    assert_eq!(classes.folds[at(&on, 0, 3) as usize], TAG | SEALED | BAKED);
    // no volume and no station near the record's objects: nothing of that
    let apart = classes.assign(ALL, &none, &none, |_| false);
    assert!((0..VARIANTS).all(|v| at(&apart, 0, v) == base[0]));
    // a tag set while the game runs: the record leaves the class that says it has none
    classes.untagged[0] = false;
    let tagged = classes.assign(ALL, &none, &none, |_| false);
    let other = at(&tagged, 0, 0);
    assert!(other > never && classes.folds[other as usize] == 0, "{tagged:?}");
    // whole numbers edited: another record's class, or none
    classes.edit(0, brick);
    classes.untagged[0] = true;
    assert_eq!(at(&classes.assign(ALL, &none, &none, |_| false), 0, 0), base[2]);
    classes.edit(0, GpuMaterial { layer: 9, ..plain() });
    assert_eq!(at(&classes.assign(ALL, &none, &none, |_| false), 0, 0), never);
    // a colour or a fraction: the class stays
    classes.edit(0, GpuMaterial { base: [0.9, 0.9, 0.9, 1.0], params: [0.25, 0.0, 0.0, 0.0], ..plain() });
    assert_eq!(at(&classes.assign(ALL, &none, &none, |_| false), 0, 0), base[0]);
    // a record of its own that draws little goes back; the glass bit stays
    classes.demoted.insert(1);
    let back = classes.assign(ALL, &none, &none, |_| true);
    assert_eq!(at(&back, 1, 0), base[1] | 1 << 31);
}

/// A record written into another class while the game runs: the class's shader is built from a
/// record that was made with its numbers, never from the one that moved in.
#[test]
fn a_record_that_moved_in_lends_no_constants() {
    let brick = GpuMaterial { layer: 2, ..plain() };
    let materials = [plain(), brick];
    let mut classes = Classes::new(&materials, 16);
    classes.cases.insert(0);
    let all: HashSet<usize> = [0, 1].into();
    classes.edit(0, brick);
    let table = classes.assign(ALL, &all, &all, |_| false);
    for variant in 0..VARIANTS {
        let class = table[variant] as usize;
        assert_eq!(classes.one[class], 1, "variant {variant}");
        assert_eq!(classes.folds[class] & MATERIAL, 0, "variant {variant}");
    }
}

#[test]
fn a_used_up_pool_claims_nothing() {
    let materials = [plain()];
    let all: HashSet<usize> = [0].into();
    // one spare number: the class that is never given a shader
    let mut classes = Classes::new(&materials, 1);
    let table = classes.assign(ALL, &all, &all, |_| false);
    assert_eq!(table, [0; VARIANTS]);
    assert_eq!(classes.folds[0], TAG);
    // and a tagged record does not stay in a class that says it has no tag
    classes.untagged[0] = false;
    assert_eq!(classes.assign(ALL, &all, &all, |_| false), [1; VARIANTS]);
    // without a pool (the switch off) nothing moves
    assert_eq!(Classes::new(&materials, 0).assign(0, &all, &all, |_| false), [0; VARIANTS]);
}

#[test]
fn the_facts_come_from_objects_tags_and_cases() {
    let boxes = seal_boxes(&[room(10.0, 0.0, 3.0)]);
    let object = |material, kind, min: [f32; 3], max| GpuObject { material, kind, index_count: 3, min, max, ..GpuObject::new(ObjectKind::Building, min, max, 0, 3, 0) };
    let objects = [
        object(1, 2, [2.0, 0.0, 2.0], [3.0, 1.0, 3.0]),
        object(2, STATION, [9.0, 0.0, 9.0], [40.0, 1.0, 40.0]),
        object(3, 2, [20.0, 0.0, 20.0], [21.0, 1.0, 21.0]),
    ];
    let (sealable, station) = reached(&objects, &boxes);
    assert_eq!((sealable, station), ([1, 2].into(), [2].into()));
    assert!(untagged(0.0) && untagged(255.0) && !untagged(256.0) && !untagged(4096.0));
    let src = "fn st_tex(mi: u32) -> StTex {\n    switch mi {\n        case 3339u: { return StTex(1); }\n        default: { return StTex(-1); }\n    }\n}\n        case 3u: { return 79u; }\n        case 3418u: { return StSign(0, 1u, 0u, 1.0); }\n";
    assert_eq!(cases(src).collect::<Vec<_>>(), [3339, 3418]);
}

/// A sign's code in the same draw as baked faces: the sort asks all three corners for the baked
/// code, so a triangle with another stays unfolded; the shader's side of it is checked here, the
/// sort's in `city_bins.wgsl`.
#[test]
fn the_sort_takes_all_three_corners_or_none() {
    let sort = include_str!("../../city_bins.wgsl");
    assert!(sort.contains("all(code == vec3<u32>(24u))"));
    assert!(sort.contains("!(kind == 4u && any(code == vec3<u32>(26u)))"));
    for (name, value) in [("SEALED", SEALED), ("BAKED", BAKED)] {
        assert!(sort.contains(&format!("const {name}: u32 = {value}u;")));
    }
    assert!(sort.contains(&format!("boxes: array<vec4<f32>, {}>,", 3 * MAX_BOXES)));
}

#[test]
fn a_source_has_the_facts_it_is_told() {
    let src = "fn fs_rtg(in: VOut) -> RtgOut {\n}\nfn st_baked(in: VOut) -> bool {\n}\nfn st_is_sign(in: VOut) -> bool {\n}\n    let iv = iv_eval(world);\n    gp_stag_u = (gp_tag_code >> 8u) & 0xfu;\n    gp_wear_u = (gp_tag_code >> 12u) & 0x3u;\n";
    assert_eq!(source(src.into(), 0, 7), src);
    let all = source(src.into(), ALL, 7);
    for has in ["in.material = 7u;", "iv.seal_sun = 1.0;", "iv.seal_sky = 1.0;", "gp_stag_u = 0u;", "gp_wear_u = 0u;", "return true;", "return false;"] {
        assert!(all.contains(has), "{has}: {all}");
    }
}
