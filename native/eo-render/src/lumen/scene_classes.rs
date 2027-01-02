//! A fixed-shot card lookup can be made by the directional cache updater or
//! the GI gather. The existing class counters include both. Count the former
//! at that same lookup and subtract only after checking both partitions.
use anyhow::{Result, ensure};
use serde_json::{Value, json};

pub(super) const KINDS: [&str; 6] = [
    "static",
    "rigid",
    "skinned",
    "leaf",
    "posed_person",
    "other",
];
// The end-relative contact sentinel checks the size modulo 128 words.
// Reserve one aligned group only when another observer is using that tail.
const DATA: usize = KINDS.len() * 2 * 4;

pub(super) fn bytes() -> u64 {
    let args = crate::rt_gi::process_args();
    if !crate::rt_scene::lumen_evidence::enabled()
        || !args.iter().any(|s| s == "--shots")
        || !crate::facade::last_switch(args, "--light-samples", "--no-light-samples")
        || !crate::facade::last_switch(args, "--lumen-surface-cache", "--no-lumen-surface-cache")
    {
        return 0;
    }
    if super::probe::trace::tail_bytes() == 0 {
        DATA as u64
    } else {
        128 * 4
    }
}

pub(crate) fn split(extra: &[u8]) -> Result<(&[u8], &[u8])> {
    let len = bytes() as usize;
    ensure!(extra.len() >= len, "Truncated card receiver observations");
    Ok(extra.split_at(len))
}

// Only the native directional updater. Other shaders keep reading the
// ordinary class counts, including the card writer and wave-shaded GI.
pub(super) fn instrument(source: &mut String) {
    use crate::rt_waves::swap;
    if bytes() == 0 {
        return;
    }
    if source.contains("texels: array<LcTexel>,") {
        swap(
            source,
            "texels: array<LcTexel>,",
            "texels: array<LcTexel,76800>,",
        );
    }
    swap(source, "// lc:records", "updater_tail: array<atomic<u32>>,");
    swap(
        source,
        "atomicAdd(&lc.counts[80u + 3u*lc_receiver(h) + column],1u);",
        &format!(
            r#"
        let lc_kind = lc_receiver(h);
        atomicAdd(&lc.counts[80u + 3u*lc_kind + column],1u);
        let lc_end = arrayLength(&lc.updater_tail);
        if (column > 0u && lc_end >= {offset}u) {{
            atomicAdd(&lc.updater_tail[lc_end - {offset}u + 2u*lc_kind + column - 1u], 1u);
        }}"#,
            offset = (bytes() + super::probe::trace::tail_bytes()) / 4
        ),
    );
}

pub(crate) fn report(base: &[u8], extra: &[u8]) -> Result<Value> {
    ensure!(
        base.len() == super::COUNTER_BYTES as usize && extra.len() >= DATA,
        "Missing scoped card coverage"
    );
    let word = |i: usize| {
        u64::from(u32::from_le_bytes(
            base[i * 4..i * 4 + 4].try_into().unwrap(),
        ))
    };
    let mut result = json!({});
    let mut updates = [0u64; 2];
    for (i, kind) in KINDS.into_iter().enumerate() {
        let [n, hits]: [u32; 2] = bytemuck::pod_read_unaligned(&extra[8 * i..8 * i + 8]);
        let (n, hits) = (u64::from(n), u64::from(hits));
        let lookups = word(81 + 3 * i);
        let matched = word(82 + 3 * i);
        ensure!(
            hits <= n && n <= lookups && hits <= matched && matched - hits <= lookups - n,
            "Invalid {kind} updater or gather coverage"
        );
        result[kind] = json!({"updater_lookups":n,"updater_matches":hits,
            "gi_lookups":lookups-n, "gi_matches":matched-hits});
        updates[0] += n;
        updates[1] += hits;
    }
    // The update skips misses and backfaces before lrc_shade. A stale,
    // truncated or missing update must never be credited to the gather.
    ensure!(
        updates[0] + word(33) + word(36) == word(32) && updates[1] == word(34),
        "Updater classes disagree with traced card rays"
    );
    Ok(result)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn card_class_use_excludes_update_only_skin_and_rigid_misses() {
        let mut words = vec![0u32; super::super::COUNTER_BYTES as usize / 4];
        words[32] = 5;
        words[33] = 2;
        words[34] = 1;
        words[36] = 1;
        words[81] = 1;
        words[82] = 1;
        words[84] = 2;
        words[85] = 1;
        words[87] = 1;
        words[88] = 1;
        let counts = [0u32, 0, 1, 0, 1, 1, 0, 0, 0, 0, 0, 0];
        let read = |v: &[u32]| report(bytemuck::cast_slice(&words), bytemuck::cast_slice(v));
        let rows = read(&counts).unwrap();
        assert_eq!(rows["skinned"]["updater_matches"], 1);
        assert_eq!(rows["skinned"]["gi_matches"], 0);
        assert_eq!(rows["rigid"]["gi_lookups"], 1);
        assert_eq!(rows["rigid"]["gi_matches"], 1);
        assert!(read(&counts[..11]).is_err());
        assert!(read(&[0; 12]).is_err());
        let mut wrong = counts;
        wrong[2] = 2;
        wrong[4] = 0;
        assert!(read(&wrong).is_err());
    }

    #[test]
    fn card_class_use_validates_actual_updater_and_preserves_contact_tail() {
        use crate::look::{ShaderFeatures, with_shader_features};
        use crate::rt_gi::{with_lumen_radiosity, with_lumen_surface_cache, with_process_args};
        crate::rt_scene::lumen_evidence::with_test_observer(|| {
            for mode in ["--clip", "--play"] {
                with_process_args(&[mode, "--light-samples", "--lumen-surface-cache"], || {
                    assert_eq!(bytes(), 0)
                });
            }
            with_process_args(
                &[
                    "--shots",
                    "--light-samples",
                    "--lumen-surface-cache",
                    "--gi-contact",
                ],
                || {
                    with_shader_features(
                        ShaderFeatures {
                            rt_gi: true,
                            radiance_cache: true,
                            ..ShaderFeatures::NONE
                        },
                        || {
                            with_lumen_surface_cache(true, || {
                                crate::radiance_cache::native::with_lumen_radiance_cache(
                                    true,
                                    || {
                                        assert_eq!(bytes(), 128 * 4);
                                        let mut data = vec![
                                            0;
                                            (bytes() + crate::gi_contact::evidence::corner::BYTES)
                                                as usize
                                        ];
                                        data[0] = 11;
                                        *data.last_mut().unwrap() = 12;
                                        let (classes, tail) = split(&data).unwrap();
                                        assert_eq!(classes[0], 11);
                                        let (_, corner) =
                                            super::super::probe::trace::split(tail).unwrap();
                                        assert_eq!(corner.last(), Some(&12));
                                        for radio in [false, true] {
                                            with_lumen_radiosity(radio, || {
                                                let source = crate::radiance_cache::shader_source();
                                                super::super::assert_corner_layout(&source, radio);
                                                use wgpu::naga;
                                                let module = naga::front::wgsl::parse_str(&source)
                                                    .unwrap_or_else(|e| {
                                                        panic!("{}", e.emit_to_string(&source))
                                                    });
                                                naga::valid::Validator::new(
                                                    naga::valid::ValidationFlags::all(),
                                                    naga::valid::Capabilities::all(),
                                                )
                                                .validate(&module)
                                                .unwrap_or_else(|e| {
                                                    panic!("{}", e.emit_to_string(&source))
                                                });
                                            });
                                        }
                                    },
                                )
                            })
                        },
                    );
                },
            );
        });
    }
}
