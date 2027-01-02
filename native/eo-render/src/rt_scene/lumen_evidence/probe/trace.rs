//! One measured uniform dispatch plus optional child work. Count directions
//! in the query kernel only, after mask and guided slot rejection, before
//! either screen or hardware tracing. No extra binding, dispatch or mapping.
use super::super::{enabled, projected};
use crate::rt_waves::swap;
use anyhow::{Result, ensure};
use serde_json::{Value, json};

const BYTES: usize = 8 * 4;

pub(crate) fn bytes() -> u64 {
    let args = crate::rt_gi::process_args();
    if enabled()
        && args.iter().any(|a| a == "--clip")
        && crate::facade::last_switch(args, "--light-samples", "--no-light-samples")
        // The launch flag is stable across capture and readback. When Lite
        // wins this slot, no tiles run and the report remains null.
        && crate::rt_gi::lumen::lumen_screen_probes_enabled()
    {
        BYTES as u64
    } else {
        0
    }
}

/// The optional probe prefix precedes both existing end-relative records.
pub(crate) fn tail_bytes() -> u64 {
    bytes()
        + if enabled() && crate::gi_contact::requested() {
            crate::gi_contact::evidence::corner::BYTES + projected::bytes()
        } else {
            0
        }
}

fn attach(source: &mut String) -> bool {
    if bytes() == 0 || !source.contains("fn lc_observe(") {
        return false;
    }
    let field = if source.contains("projected_tail: array<atomic<u32>>") {
        "projected_tail"
    } else if source.contains("corner_tail: array<atomic<u32>>") {
        "corner_tail"
    } else {
        if source.contains("texels: array<LcTexel>,") {
            swap(
                source,
                "texels: array<LcTexel>,",
                "texels: array<LcTexel,76800>,",
            );
        }
        swap(source, "// lc:records", "probe_tail: array<atomic<u32>>,");
        "probe_tail"
    };
    source.push_str(&format!(
        r#"
fn lc_count_probe(slot: u32) {{
    if (lc.settings.y == 0u) {{ return; }}
    let end = arrayLength(&lc.{field});
    if (end >= {offset}u) {{
        atomicAdd(&lc.{field}[end - {offset}u + slot], 1u);
    }}
}}
"#,
        offset = tail_bytes() / 4
    ));
    true
}

/// Applied at the pipeline boundary. Wave shading and hit-cache resolve
/// also derive from the trace template and must never count the rays again.
pub(crate) fn dispatch(mut source: String) -> String {
    if !attach(&mut source) {
        return source;
    }
    let first = if source.contains("let la_word_here =") {
        3
    } else {
        0
    };
    // On the child path the empty tile already returned before this point.
    let entry = "    let hp = vec2i(gid.xy);";
    swap(
        &mut source,
        entry,
        &format!(
            "{entry}
    if (all(gid.xy % 8u == vec2u(0u))) {{ lc_count_probe({first}u); }}"
        ),
    );
    let admitted = "        textureStore(rt_out_a, hp, vec4f(0.));\n        return;\n    }";
    swap(
        &mut source,
        admitted,
        &format!(
            "{admitted}
    if (all(gid.xy % 8u == vec2u(0u))) {{ lc_count_probe({}u); }}",
            first + 1
        ),
    );
    let ray = if source.contains("let d = pa_direction(pa_word);") {
        "let d = pa_direction(pa_word);"
    } else {
        "let d = lp_direction(gid.xy % 8u);"
    };
    swap(
        &mut source,
        ray,
        &format!("{ray}\n    lc_count_probe({}u);", first + 2),
    );
    source
}

pub(crate) fn resolve(mut source: String) -> String {
    if attach(&mut source) {
        swap(
            &mut source,
            "if (vd > 0. && la_receiver(px, hp, c.xyz, n, vd)) { return; }",
            "lc_count_probe(6u);
    if (vd > 0. && la_receiver(px, hp, c.xyz, n, vd)) { lc_count_probe(7u); return; }",
        );
    }
    source
}

pub(crate) fn split(extra: &[u8]) -> Result<(&[u8], &[u8])> {
    ensure!(
        extra.len() == tail_bytes() as usize,
        "Incomplete Lumen diagnostic records"
    );
    Ok(extra.split_at(bytes() as usize))
}

pub(crate) fn report(data: &[u8]) -> Result<Value> {
    ensure!(data.len() == BYTES, "Incomplete screen probe trace");
    let [
        tiles,
        probes,
        rays,
        elected,
        children,
        child_rays,
        attempts,
        accepted,
    ]: [u32; 8] = bytemuck::pod_read_unaligned(data);
    let within = |count: u32, groups: u32| u64::from(count) <= u64::from(groups) * 64;
    ensure!(
        probes <= tiles
            && within(rays, probes)
            && elected <= tiles
            && children <= elected
            && within(child_rays, children)
            && elected <= attempts
            && within(attempts, tiles)
            && accepted <= attempts
            && (accepted == 0 || children > 0),
        "Unbalanced screen probe trace"
    );
    if tiles == 0 {
        return Ok(Value::Null);
    }
    Ok(json!({
        "tiles":tiles, "probes":probes, "rays":rays,
        "child_elected":elected, "child_probes":children, "child_rays":child_rays,
        "child_attempts":attempts, "child_receivers":accepted,
        "scope":"Same draw. Valid probes and issued directions after culling and guided selection, before screen or hardware tracing. Child receivers count successful adaptive gathers."
    }))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lumen_probe_capture_separates_issued_directions_from_adaptive_work() {
        let read = |words: [u32; 8]| report(bytemuck::cast_slice(&words));
        assert!(read([0; 8]).unwrap().is_null());
        assert!(report(&[0; BYTES - 4]).is_err());
        let fixed = read([5, 4, 256, 0, 0, 0, 0, 0]).unwrap();
        assert_eq!(fixed["probes"], 4);
        assert_eq!(fixed["rays"], 256);
        assert_eq!(fixed["child_receivers"], 0);
        let child = read([5, 4, 180, 2, 1, 56, 21, 13]).unwrap();
        assert_eq!(child["child_probes"], 1);
        assert_eq!(child["child_rays"], 56);
        assert_eq!(child["child_receivers"], 13);
        for invalid in [
            [1, 2, 64, 0, 0, 0, 0, 0],
            [1, 1, 65, 0, 0, 0, 0, 0],
            [1, 1, 64, 0, 0, 0, 1, 1],
            [1, 1, 64, 1, 2, 64, 1, 0],
            [1, 1, 64, 1, 1, 65, 1, 0],
            [1, 1, 64, 1, 1, 64, 2, 3],
            [1, 1, 64, 1, 1, 64, 0, 0],
            [1, 1, 64, 1, 1, 64, 65, 0],
        ] {
            assert!(read(invalid).is_err(), "{invalid:?}");
        }
    }

    #[test]
    fn lumen_probe_capture_preserves_end_relative_records_and_skips_play() {
        use crate::rt_gi::{with_lumen_screen_probes, with_process_args};
        crate::rt_scene::lumen_evidence::with_test_observer(|| {
            with_lumen_screen_probes(true, || {
                for args in [
                    &["--play", "--light-samples"][..],
                    &["--clip"],
                    &["--clip", "--light-samples", "--no-light-samples"],
                ] {
                    with_process_args(args, || assert_eq!(bytes(), 0));
                }
                with_process_args(&["--clip", "--light-samples"], || {
                    assert_eq!(tail_bytes(), BYTES as u64);
                    assert!(split(&[0; BYTES - 1]).is_err());
                    assert_eq!(split(&[0; BYTES]).unwrap().1.len(), 0);
                });
                with_process_args(
                    &[
                        "--clip",
                        "--light-samples",
                        "--gi-contact",
                        "--park-aaa-assets",
                        "--cluster-view",
                    ],
                    || {
                        let mut data = vec![0; tail_bytes() as usize];
                        data[BYTES] = 10;
                        *data.last_mut().unwrap() = 20;
                        let (probe, rest) = split(&data).unwrap();
                        assert_eq!(probe, &[0; BYTES]);
                        let (hit, corners) = projected::split(rest).unwrap();
                        assert_eq!(hit[0], 10);
                        assert_eq!(corners.last(), Some(&20));
                    },
                );
            })
        });
    }
}
