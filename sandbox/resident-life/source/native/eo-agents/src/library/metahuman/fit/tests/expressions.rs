use super::{Library, PathBuf, base};
use sha2::{Digest, Sha256};
use std::collections::BTreeSet;

fn face(lib: &Library, model: u32) -> ([u8; 32], BTreeSet<u16>, usize, usize) {
    let hero = lib.meta.hero_models.iter().find(|h| h.model == model).unwrap();
    let mut hasher = Sha256::new();
    let mut channels = BTreeSet::new();
    let mut count = 0;
    let mut total = 0;
    for vi in hero.base_vertex as usize..(hero.base_vertex + hero.vertex_count) as usize {
        let ext = lib.hero_extra[vi];
        if ext.attrs[3] != 0x11 {
            continue;
        }
        let v = lib.vertices[vi];
        // Different material and hero indices are intentional when a
        // measured prefix exists. Compare the actual skin and controls.
        hasher.update(bytemuck::bytes_of(&v.pos));
        hasher.update(bytemuck::bytes_of(&v.joints));
        hasher.update(bytemuck::bytes_of(&v.weights));
        hasher.update(bytemuck::bytes_of(&ext.hd_uv));
        if ext.morph_vertex != u32::MAX {
            let header = lib.morph_headers[ext.morph_vertex as usize];
            assert!(header.delta_count <= 16);
            let start = header.delta_offset as usize;
            let mut seen = BTreeSet::new();
            for d in &lib.morph_deltas[start..start + header.delta_count as usize] {
                let key = d.shape_and_dx as u16;
                assert!(seen.insert(key));
                channels.insert(key);
                total += 1;
                if matches!(key, 23 | 24 | 39 | 58 | 59) {
                    hasher.update(bytemuck::bytes_of(d));
                    count += 1;
                }
            }
        }
    }
    assert!(count > 0);
    (hasher.finalize().into(), channels, count, total)
}

#[test]
#[ignore = "requires a local EO_METAHUMAN_EXPRESSIVE collection"]
fn metahuman_mixed_extended_faces_keep_original_jaw_smile_and_blink() {
    let root =
        PathBuf::from(std::env::var_os("EO_METAHUMAN_EXPRESSIVE").expect("supply EO_METAHUMAN_EXPRESSIVE"));
    let (original, compact_len) = {
        let lib = base(true).with_metahuman_crowd(&root.join("compact")).unwrap();
        let pack = lib.meta.metahuman_actor.as_ref().unwrap();
        assert_eq!(pack.target_count(), 8);
        assert!(pack.expression_source_sha256.is_none());
        let faces: Vec<_> = pack
            .models
            .iter()
            .take(8)
            .map(|&model| face(&lib, model))
            .collect();
        (faces, lib.morph_deltas.len())
    };
    let lib = base(true).with_metahuman_crowd(&root).unwrap();
    let pack = lib.meta.metahuman_actor.as_ref().unwrap();
    assert_eq!((pack.target_count(), pack.models.len()), (11, 35));
    assert!(pack.expression_source_sha256.is_some());
    let mut extra = 0;
    let mut covered = [0; 8];
    for (i, &model) in pack.models.iter().enumerate().skip(3) {
        let target = pack.target_index(i).unwrap() - 3;
        let (identity, keys, old, all) = face(&lib, model);
        let (saved, original_keys, original_count, _) = &original[target];
        assert_eq!(original_keys.len(), 5);
        assert_eq!(&identity, saved);
        assert_eq!(&old, original_count);
        assert_eq!(keys.iter().filter(|&&key| key < 67).count(), 17);
        assert_eq!(keys.iter().filter(|&&key| key >= 0x8000).count(), 20);
        assert!(all > old);
        if covered[target] == 0 {
            extra += all - old;
        }
        covered[target] += 1;
    }
    assert_eq!(covered, [4; 8]);
    // Count the measured data independently of the number of looks.
    let measured: usize = pack.models[..3]
        .iter()
        .map(|&model| {
            let h = lib.meta.hero_models.iter().find(|h| h.model == model).unwrap();
            lib.hero_extra[h.base_vertex as usize..][..h.vertex_count as usize]
                .iter()
                .filter(|v| v.morph_vertex != u32::MAX)
                .map(|v| lib.morph_headers[v.morph_vertex as usize].delta_count as usize)
                .sum::<usize>()
        })
        .sum();
    assert_eq!(lib.morph_deltas.len(), measured + compact_len + extra);
    eprintln!(
        "Checked all 32 looks with 5 original controls, 12 added and 20 residuals. Added {extra} packed deltas shared across 8 faces."
    );
}
