// SPDX-License-Identifier: Apache-2.0
//! Sampled source actions for an existing, verified portrait. Bake once per
//! fitted head, then reuse across clothing variants. See cook_expressions.
use crate::morphs::*;
use anyhow::{Context, Result, ensure};
use glam::Vec3;

pub const FILE: &str = "expressions.eoa";
pub const MAX_BYTES: usize = 16 << 20;
const SCALE_M: f32 = 0.000002;
const RECORD: usize = 10;
const HEADER: usize = 4 + 64 * 2 + 4;

pub const ACTIONS: &[usize] = &[
    AK_JAW_LEFT,
    AK_JAW_RIGHT,
    AK_JAW_FORWARD,
    AK_TONGUE_OUT,
    AK_MOUTH_FUNNEL,
    AK_MOUTH_PUCKER,
    AK_MOUTH_STRETCH_L,
    AK_MOUTH_STRETCH_R,
    AK_MOUTH_FROWN_L,
    AK_MOUTH_FROWN_R,
    AK_MOUTH_PRESS_L,
    AK_MOUTH_PRESS_R,
    AK_MOUTH_ROLL_LOWER,
    AK_MOUTH_ROLL_UPPER,
    AK_MOUTH_SHRUG_LOWER,
    AK_MOUTH_SHRUG_UPPER,
    AK_MOUTH_LEFT,
    AK_MOUTH_RIGHT,
    AK_BROW_DOWN_L,
    AK_BROW_DOWN_R,
    AK_BROW_INNER_UP,
    AK_CHEEK_PUFF,
    AK_EYE_WIDE_L,
    AK_EYE_WIDE_R,
    AK_NOSE_SNEER_L,
    AK_NOSE_SNEER_R,
];

/// Packed codes for funnel × pucker, left × right press, and the
/// half-strength upper roll. These use the ordinary EOH2 weight rule.
pub const PAIR_KEYS: [usize; 3] = [0xae34, 0xb233, 0xb737];

fn row_index(key: usize) -> Option<usize> {
    if key < crate::HERO_MORPH_COUNT {
        Some(key)
    } else {
        PAIR_KEYS
            .iter()
            .position(|&k| k == key)
            .map(|i| crate::HERO_MORPH_COUNT + i)
    }
}

fn digest(s: &str) -> bool {
    s.len() == 64
        && s.bytes()
            .all(|v| v.is_ascii_digit() || (b'a'..=b'f').contains(&v))
}

/// The source and the specific fitted target are both part of the binding.
/// Samples store signed micrometre-scale displacement in the game's rest
/// frame. Normals and compression are computed on the final fitted mesh.
pub struct Samples {
    count: usize,
    records: Vec<Vec<(u32, Vec3)>>,
}

impl Samples {
    pub fn encode(
        source: &str,
        head: &str,
        count: usize,
        actions: &[Vec<(u32, Vec3)>],
    ) -> Result<Vec<u8>> {
        Self::encode_with_pairs(source, head, count, actions, &[])
    }

    pub fn encode_with_pairs(
        source: &str,
        head: &str,
        count: usize,
        actions: &[Vec<(u32, Vec3)>],
        pairs: &[(u16, Vec<(u32, Vec3)>)],
    ) -> Result<Vec<u8>> {
        ensure!(digest(source) && digest(head), "invalid expression binding");
        ensure!(
            pairs.is_empty() || pairs.iter().map(|p| p.0 as usize).eq(PAIR_KEYS),
            "expected the complete ordered set of speech correctives"
        );
        ensure!(
            actions.len() == ACTIONS.len() && (3..=1_000_000).contains(&count),
            "expression dimensions"
        );
        let mut bytes = if pairs.is_empty() { b"EOA1" } else { b"EOA2" }.to_vec();
        bytes.extend_from_slice(source.as_bytes());
        bytes.extend_from_slice(head.as_bytes());
        bytes.extend_from_slice(&(count as u32).to_le_bytes());
        for (key, row) in ACTIONS
            .iter()
            .copied()
            .zip(actions)
            .chain(pairs.iter().map(|(key, row)| (*key as usize, row)))
        {
            ensure!(
                !row.is_empty()
                    && row.len() <= count
                    && bytes.len() + 8 + RECORD * row.len() <= MAX_BYTES,
                "expression payload size"
            );
            bytes.extend_from_slice(&(key as u32).to_le_bytes());
            bytes.extend_from_slice(&(row.len() as u32).to_le_bytes());
            let mut last = None;
            for &(i, delta) in row {
                ensure!(
                    (i as usize) < count && last.is_none_or(|old| old < i),
                    "expression sample order"
                );
                ensure!(
                    delta.is_finite() && delta.length() < 0.09999,
                    "out-of-range expression displacement"
                );
                last = Some(i);
                bytes.extend_from_slice(&i.to_le_bytes());
                let mut nonzero = false;
                for c in delta.to_array() {
                    let value = (c / SCALE_M).round();
                    ensure!(
                        value.abs() <= i16::MAX as f32,
                        "expression component overflow"
                    );
                    nonzero |= value != 0.;
                    bytes.extend_from_slice(&(value as i16).to_le_bytes());
                }
                ensure!(nonzero, "empty expression record");
            }
        }
        Ok(bytes)
    }

    pub fn decode(bytes: &[u8], source: &str, head: &str, count: usize) -> Result<Self> {
        ensure!(
            digest(source) && digest(head) && (3..=1_000_000).contains(&count),
            "invalid expression binding"
        );
        ensure!(
            (HEADER..=MAX_BYTES).contains(&bytes.len()) && matches!(&bytes[..4], b"EOA1" | b"EOA2"),
            "bad expression header"
        );
        ensure!(
            &bytes[4..68] == source.as_bytes() && &bytes[68..132] == head.as_bytes(),
            "expressions belong to a different rig or head"
        );
        let mut data = &bytes[132..];
        fn next(data: &mut &[u8]) -> Result<usize> {
            let (n, rest) = data
                .split_at_checked(4)
                .context("short expression header")?;
            *data = rest;
            Ok(u32::from_le_bytes(n.try_into()?) as usize)
        }
        ensure!(next(&mut data)? == count, "expression vertex count");
        let mut records = vec![Vec::new(); crate::HERO_MORPH_COUNT + PAIR_KEYS.len()];
        let pairs = if &bytes[..4] == b"EOA2" {
            PAIR_KEYS.as_slice()
        } else {
            &[]
        };
        for &key in ACTIONS.iter().chain(pairs) {
            ensure!(next(&mut data)? == key, "unexpected source action");
            let n = next(&mut data)?;
            ensure!((1..=count).contains(&n), "invalid action count");
            let (row, rest) = data
                .split_at_checked(n * RECORD)
                .context("truncated source action")?;
            data = rest;
            let entries = &mut records[row_index(key).context("invalid source key")?];
            entries.reserve(n);
            let mut last = None;
            for sample in row.chunks_exact(RECORD) {
                let i = u32::from_le_bytes(sample[..4].try_into()?);
                ensure!(
                    (i as usize) < count && last.is_none_or(|old| old < i),
                    "unordered expression sample"
                );
                last = Some(i);
                let c = |k: usize| i16::from_le_bytes([sample[k], sample[k + 1]]) as f32 * SCALE_M;
                let delta = Vec3::new(c(4), c(6), c(8));
                ensure!(
                    delta != Vec3::ZERO && delta.length() < 0.1,
                    "invalid source expression sample"
                );
                entries.push((i, delta));
            }
        }
        ensure!(data.is_empty(), "trailing expression data");
        Ok(Self { count, records })
    }

    pub fn get(&self, key: usize) -> Option<&[(u32, Vec3)]> {
        self.records
            .get(row_index(key)?)
            .filter(|r| !r.is_empty())
            .map(Vec::as_slice)
    }

    // Validate against the head already opened by the assembly. This also
    // runs when no live mesh is requested. Never mask a key collision by
    // changing detail settings or deferring the data to a different target.
    pub(super) fn validate_part(&self, bytes: &[u8]) -> Result<()> {
        ensure!(
            bytes.len() >= 16 && bytes.starts_with(b"EOH2"),
            "expressions require a measured head"
        );
        let word = |d: &[u8]| u32::from_le_bytes(d[..4].try_into().unwrap()) as usize;
        let n = word(&bytes[4..]);
        let indices = word(&bytes[8..]);
        let deltas = word(&bytes[12..]);
        ensure!(
            n == self.count
                && (3..=6_000_000).contains(&indices)
                && indices % 3 == 0
                && deltas <= n * 8,
            "inconsistent expression target"
        );
        let end = 16 + 52 * n;
        let start = end + 4 * indices;
        ensure!(
            bytes.len() == start + deltas * 32,
            "truncated expression target"
        );
        let mut keys = [false; crate::HERO_MORPH_COUNT];
        for d in bytes[start..].chunks_exact(32) {
            let key = word(&d[4..]);
            ensure!(
                self.get(key).is_none(),
                "source key {key} is already present on the head"
            );
            if let Some(v) = keys.get_mut(key) {
                *v = true;
            }
        }
        ensure!(
            keys[AK_JAW_OPEN]
                && !keys[VI_PP..=VI_U].contains(&true)
                && ACTIONS.iter().all(|&key| !keys[key]),
            "incompatible authored expression keys"
        );
        let roles = bytes[16..end]
            .chunks_exact(52)
            .map(|v| [v[48], v[49], v[50], v[51]])
            .collect::<Vec<_>>();
        self.validate_head(&roles)
    }

    pub fn validate_head(&self, roles: &[[u8; 4]]) -> Result<()> {
        ensure!(roles.len() == self.count, "fitted head coverage");
        for &(i, _) in self.records.iter().flatten() {
            ensure!(
                matches!(roles[i as usize][3], 0x11 | 0x58 | 0x87 | 0x75),
                "expression targets an incompatible surface"
            );
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn source_actions_bind_to_one_fit_and_reject_damaged_payloads() {
        let (src, head) = ("a".repeat(64), "b".repeat(64));
        let p = Vec3::new(0.005031, 0.002727, -0.003329);
        let rows = vec![vec![(0, p), (2, -p)]; ACTIONS.len()];
        let bytes = Samples::encode(&src, &head, 3, &rows).unwrap();
        let clip = Samples::decode(&bytes, &src, &head, 3).unwrap();
        assert!(clip.get(AK_MOUTH_LEFT).unwrap()[1].1.distance(-p) < 2e-6);
        assert!(clip.get(AK_JAW_OPEN).is_none());
        assert!(clip.validate_head(&[[0, 0, 0, 0x11]; 3]).is_ok());
        assert!(clip.validate_head(&[[0, 0, 0, 0x54]; 3]).is_err());
        for (s, h, n) in [(&src, &head, 4), (&head, &head, 3), (&src, &src, 3)] {
            assert!(Samples::decode(&bytes, s, h, n).is_err());
        }
        for end in 0..bytes.len() {
            assert!(Samples::decode(&bytes[..end], &src, &head, 3).is_err());
        }
        let mut duplicate = bytes.clone();
        duplicate[HEADER + 8 + RECORD..HEADER + 8 + RECORD + 4].fill(0);
        assert!(Samples::decode(&duplicate, &src, &head, 3).is_err());
        let mut extra = bytes;
        extra.push(0);
        assert!(Samples::decode(&extra, &src, &head, 3).is_err());
    }

    #[test]
    fn speech_pairs_require_the_exact_source_order_and_a_complete_payload() {
        let hash = "4".repeat(64);
        let rows = vec![vec![(1, Vec3::X * 0.001)]; ACTIONS.len()];
        let mut pairs = PAIR_KEYS.map(|key| (key as u16, vec![(1, Vec3::Y * 0.002)]));
        let encode = |data: &[_]| Samples::encode_with_pairs(&hash, &hash, 3, &rows, data);
        let mut bytes = encode(&pairs).unwrap();
        let decoded = Samples::decode(&bytes, &hash, &hash, 3).unwrap();
        assert_eq!(&bytes[..4], b"EOA2");
        for key in PAIR_KEYS {
            assert!(decoded.get(key).unwrap()[0].1.distance(Vec3::Y * 0.002) < 0.000001);
        }
        assert!(decoded.get(0xae35).is_none());
        assert!(encode(&pairs[..2]).is_err());
        pairs.swap(1, 2);
        assert!(encode(&pairs).is_err());
        let pair = HEADER + ACTIONS.len() * (8 + RECORD);
        assert!(Samples::decode(&bytes[..pair], &hash, &hash, 3).is_err());
        bytes[3] = b'1';
        assert!(Samples::decode(&bytes, &hash, &hash, 3).is_err());
        bytes[3] = b'2';
        bytes[pair] ^= 1;
        assert!(Samples::decode(&bytes, &hash, &hash, 3).is_err());
    }

    #[test]
    fn sampled_keys_are_disjoint_from_the_verified_head_at_every_level() {
        let hash = "a".repeat(64);
        let rows = vec![vec![(1, Vec3::X * 0.001)]; ACTIONS.len()];
        let encoded = Samples::encode(&hash, &hash, 3, &rows).unwrap();
        let clip = Samples::decode(&encoded, &hash, &hash, 3).unwrap();
        let mut head = b"EOH2".to_vec();
        head.extend([3u32, 3, 2].into_iter().flat_map(u32::to_le_bytes));
        for _ in 0..3 {
            head.extend([0; 51]);
            head.push(0x11);
        }
        head.extend([0; 12]);
        let delta = head.len();
        head.resize(delta + 64, 0);
        head[delta + 4] = AK_JAW_OPEN as u8;
        head[delta + 36] = AK_EYE_BLINK_L as u8;
        assert!(clip.validate_part(&head).is_ok());
        let pairs = PAIR_KEYS.map(|k| (k as u16, vec![(0, Vec3::Y * 0.001)]));
        let encoded = Samples::encode_with_pairs(&hash, &hash, 3, &rows, &pairs).unwrap();
        let combined = Samples::decode(&encoded, &hash, &hash, 3).unwrap();
        assert!(combined.validate_part(&head).is_ok());
        for key in PAIR_KEYS {
            let mut collision = head.clone();
            collision[delta + 36..delta + 40].copy_from_slice(&(key as u32).to_le_bytes());
            assert!(combined.validate_part(&collision).is_err());
        }
        assert!(clip.validate_part(&head[..head.len() - 1]).is_err());
        head[delta + 36] = ACTIONS[0] as u8;
        assert!(clip.validate_part(&head).is_err());
        head[delta + 36] = VI_U as u8;
        assert!(clip.validate_part(&head).is_err());
        head[delta + 36] = AK_EYE_BLINK_L as u8;
        head[4] = 4;
        assert!(clip.validate_part(&head).is_err());
    }

    #[test]
    fn writer_never_clamps_a_bad_sample_or_overwrites_authored_keys() {
        let hash = "a".repeat(64);
        for p in [Vec3::NAN, Vec3::X * 0.066, Vec3::ZERO] {
            let rows = vec![vec![(1, p)]; ACTIONS.len()];
            assert!(Samples::encode(&hash, &hash, 3, &rows).is_err());
        }
        let mut unique = std::collections::BTreeSet::new();
        for &key in ACTIONS {
            assert!(key < crate::HERO_MORPH_COUNT && key >= AK_BROW_DOWN_L && unique.insert(key));
        }
        assert!(!unique.contains(&AK_JAW_OPEN));
    }
}
