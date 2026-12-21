// Consume each submitted range one original leaf at a time. A leaf
// cannot be split, reordered, silently omitted or borrowed from a
// different object. A rejected slot terminates any open range.
pub(crate) fn regional_run_expansion(raw: &[u32], submitted: &[u32]) -> std::result::Result<(usize, u32), &'static str> {
    const LIMIT: u32 = 3 * eo_render::cluster_geometry::CLUSTER_TRIANGLES as u32;
    if raw.is_empty() || raw.len() > 32_768 * 5 || raw.len() % 5 != 0 || raw.len() != submitted.len() {
        return Err("invalid regional command extent");
    }
    let leaves: &[[u32; 5]] = bytemuck::cast_slice(raw);
    let draws: &[[u32; 5]] = bytemuck::cast_slice(submitted);
    let mut next = None;
    let mut remaining = 0u32;
    let mut runs = 0usize;
    let mut faces = 0u32;
    for (&leaf, &cmd) in leaves.iter().zip(draws) {
        let [n, instances, first, base, object] = leaf;
        if n == 0 {
            if remaining != 0 || leaf != [0; 5] || cmd != [0; 5] {
                return Err("submission crosses a rejected slot or has stale words");
            }
            next = None;
            continue;
        }
        if instances != 1 || n > LIMIT || n % 3 != 0 {
            return Err("malformed original leaf");
        }
        let key = (first, base, object);
        if remaining == 0 {
            if next == Some(key) {
                return Err("adjacent visible leaves were not merged");
            }
            let [count, copies, start, signed_base, owner] = cmd;
            if count == 0 || copies != 1 || count % 3 != 0 || (start, signed_base, owner) != key {
                return Err("missing or misaddressed leader");
            }
            start.checked_add(count).ok_or("submitted index range wraps")?;
            remaining = count;
            runs += 1;
            faces = faces.checked_add(count / 3).ok_or("submitted face count overflow")?;
        } else if cmd != [0; 5] || next != Some(key) {
            return Err("overlapping draw or discontinuous source range");
        }
        remaining = remaining.checked_sub(n).ok_or("draw ends inside a leaf")?;
        next = Some((first.checked_add(n).ok_or("leaf index range wraps")?, base, object));
    }
    if remaining != 0 {
        return Err("draw exceeds the source cut");
    }
    Ok((runs, faces))
}

#[test]
fn planet_regional_run_expansion_validates_original_slots() {
    let base = (-37i32) as u32;
    let z = [0u32; 5];
    let a = [384, 1, 42, base, 2];
    let b = [384, 1, 426, base, 2];
    let c = [6, 1, 1194, base, 2];
    let d = [384, 1, 1200, base, 3];
    let e = [3, 1, 1584, base, 3];
    let raw = [a, b, z, c, d, e];
    let runs = [[768, 1, 42, base, 2], z, z, c, [387, 1, 1200, base, 3], z];
    let check = |src: &[[u32; 5]], out: &[[u32; 5]]| {
        regional_run_expansion(src.as_flattened(), out.as_flattened())
    };
    assert_eq!(check(&raw, &runs), Ok((3, 387)));
    assert_eq!(check(&[z; 6], &[z; 6]), Ok((0, 0)));
    assert!(check(&raw, &raw).is_err(), "unmerged run");
    assert!(check(&raw, &runs[..5]).is_err());
    assert!(check(&raw[..5], &runs).is_err());
    assert!(regional_run_expansion(&[0; 4], &[0; 4]).is_err());
    assert!(check(&[], &[]).is_err());
    for (i, bad) in [
        (0, [765, 1, 42, base, 2]),       // partial leaf
        (0, [771, 1, 42, base, 2]),       // reaches into the rejected gap
        (0, [768, 2, 42, base, 2]),       // duplicated instances
        (0, [768, 1, 42, 37, 2]),         // signed base was lost
        (0, [768, 1, 45, base, 2]),       // shifted first index
        (1, b),                           // duplicate follower
        (2, [0, 0, 0, 0, 2]),            // stale disabled command
        (3, z),                           // omitted tail
        (3, [393, 1, 1194, base, 2]),     // crosses an object boundary
        (4, [390, 1, 1200, base, 3]),     // overruns the last slot
    ] {
        let mut broken = runs;
        broken[i] = bad;
        assert!(check(&raw, &broken).is_err(), "slot {i}: {bad:?}");
    }
    let mut moved = runs;
    moved.swap(0, 4);
    assert!(check(&raw, &moved).is_err());
    // Identical total count with an illegal join across a different owner.
    assert!(check(&[c, d, e], &[[393, 1, 1194, base, 2], z, z]).is_err());
    let overflow = [3, 1, u32::MAX - 2, base, 2];
    assert!(check(&[overflow], &[overflow]).is_err());
}

#[test]
fn planet_regional_run_expansion_validates_capacity() {
    let n = 32_768u32;
    let mut raw = (0..n).map(|i| [384, 1, i * 384, 0, 0]).collect::<Vec<_>>();
    let mut runs = vec![[0u32; 5]; n as usize];
    runs[0] = [384 * n, 1, 0, 0, 0];
    assert_eq!(regional_run_expansion(raw.as_flattened(), runs.as_flattened()), Ok((1, n * 128)));
    raw.push([0; 5]);
    runs.push([0; 5]);
    assert!(regional_run_expansion(raw.as_flattened(), runs.as_flattened()).is_err());
}
