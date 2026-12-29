// SPDX-License-Identifier: Apache-2.0
//! Sparse live influences use the same two-word rows as the morph headers.
//! Only a private upload of the registered body vertices receives the tag.
use super::{
    HERO_MAX_INSTANCES, HERO_MAX_JOINTS, HeroInstanceData, HeroMorphHeader, HeroVertexExtra,
    Library,
};
use anyhow::{Context, Result, ensure};
use eo_agents::dna::knee::{FIRST, KneeWeight};
use eo_agents::{HERO_FITTED_JOINTS, pose_pool::LIVE_POSE_JOINTS, valid_live_palette_count};
use std::borrow::Cow;

const TAG: u32 = 1 << 31;
pub(super) const JOINTS: u32 = HERO_FITTED_JOINTS as u32;
const _: () = assert!(FIRST as usize == LIVE_POSE_JOINTS);
const _: () = assert!(JOINTS == 63 && JOINTS as usize <= HERO_MAX_JOINTS);

/// A solved palette occupies the same slot as its canonical pose.
pub(super) fn palette<'a>(inst: &HeroInstanceData, rows: &'a [[f32; 4]]) -> Option<&'a [[f32; 4]]> {
    let slot = inst.rig_info[0] as usize;
    if slot >= HERO_MAX_INSTANCES || !valid_live_palette_count(inst.rig_info[1]) {
        return None;
    }
    let start = slot * HERO_MAX_JOINTS * 3;
    rows.get(start..start + inst.rig_info[1] as usize * 3)
}

pub(super) fn capacity(device: &wgpu::Device) -> u64 {
    let limits = device.limits();
    limits
        .max_buffer_size
        .min(u64::from(limits.max_storage_buffer_binding_size))
}

pub(super) struct Upload<'a> {
    pub attributes: Cow<'a, [HeroVertexExtra]>,
    pub rows: Cow<'a, [HeroMorphHeader]>,
}

impl<'a> Upload<'a> {
    pub fn prepare(
        library: &Library,
        attributes: &'a [HeroVertexExtra],
        headers: &'a [HeroMorphHeader],
        capacity: u64,
    ) -> Result<Self> {
        let mut upload = Self {
            attributes: Cow::Borrowed(attributes),
            rows: Cow::Borrowed(headers),
        };
        if let Some(cast) = &library.meta.metahuman_actor {
            cast.validate_knee_vertices(library)?;
            for (index, weight) in cast.knee_weights() {
                upload.append(index, weight)?;
            }
            ensure!(
                std::mem::size_of_val(&*upload.rows) as u64 <= capacity,
                "MetaHuman morph and knee headers exceed device storage limit"
            );
        }
        Ok(upload)
    }

    fn append(&mut self, index: u32, weight: KneeWeight) -> Result<()> {
        let local = index as usize;
        let e = self
            .attributes
            .get(local)
            .context("missing knee upload vertex")?;
        ensure!(
            e.morph_vertex == u32::MAX && matches!(e.attrs, [150, _, _, 0x52]),
            "invalid knee upload vertex {index}"
        );
        let row = self.rows.len();
        ensure!(row < (TAG - 1) as usize, "knee upload tag overflow");
        self.rows.to_mut().push(HeroMorphHeader {
            delta_offset: u32::from_le_bytes(weight.joints),
            delta_count: u32::from_le_bytes(weight.weights),
        });
        self.attributes.to_mut()[local].morph_vertex = TAG | row as u32;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::super::{HeroIdentity, identity_hero_prev_instances, match_hero_prev_instances};
    use super::*;

    #[test]
    fn knee_upload_is_sparse_and_never_aliases_a_morph_or_baked_palette() {
        let mut attributes = [HeroVertexExtra::default(); 3];
        attributes[1].attrs = [150, 58, 201, 0x52];
        attributes[1].morph_vertex = u32::MAX;
        let headers = [HeroMorphHeader {
            delta_offset: 9,
            delta_count: 2,
        }];
        let mut upload =
            Upload::prepare(&Library::default(), &attributes, &headers, u64::MAX).unwrap();
        let w = KneeWeight {
            joints: [47, 56, 57, 58],
            weights: [90, 74, 51, 40],
        };
        assert!(upload.append(0, w).is_err());
        assert!(upload.append(3, w).is_err());
        assert!(matches!(upload.attributes, Cow::Borrowed(_)));
        assert!(matches!(upload.rows, Cow::Borrowed(_)));
        upload.append(1, w).unwrap();
        assert!(upload.append(1, w).is_err());
        assert_eq!(attributes[1].morph_vertex, u32::MAX);
        assert_eq!(upload.attributes[0], attributes[0]);
        assert_eq!(upload.attributes[1].morph_vertex, TAG | 1);
        assert_eq!(upload.attributes[2], attributes[2]);
        assert_eq!(upload.rows.len(), 2);
        assert_eq!(upload.rows[0], headers[0]);
        assert_eq!(upload.rows[1].delta_offset.to_le_bytes(), w.joints);
        assert_eq!(upload.rows[1].delta_count.to_le_bytes(), w.weights);
    }

    #[test]
    fn knee_shader_rows_are_live_only_in_both_passes() {
        use super::super::{HeroPeopleFeatures, hero_shader_sources};
        use crate::wgsl_cpu::{Shader, V};

        let sources = hero_shader_sources(HeroPeopleFeatures::ALL, false);
        let joints = u32::from_le_bytes([47, 56, 57, 58]);
        let weights = u32::from_le_bytes([90, 74, 51, 40]);
        for src in [sources.morph, sources.velocity] {
            let shader = Shader::new(wgpu::naga::front::wgsl::parse_str(&src).unwrap());
            let mut v = shader.zeros("RawAgentVertex");
            let V::L(fields) = &mut v else { unreachable!() };
            fields[shader.member("RawAgentVertex", "joints_u8")] = V::U(48);
            fields[shader.member("RawAgentVertex", "weights_unorm8")] = V::U(255);
            let original = V::L(vec![V::U(48), V::U(255)]);
            let fitted = V::L(vec![V::U(joints), V::U(weights)]);
            shader.store(
                &shader.global("morph_headers"),
                V::L(vec![V::L(vec![V::U(9), V::U(2)]), fitted.clone()]),
            );
            let get = |tag, slot, count| {
                shader
                    .call(
                        "hero_live_influences",
                        vec![v.clone(), V::U(tag), V::U(slot), V::U(count), V::U(1)],
                    )
                    .unwrap()
            };
            assert_eq!(get(TAG | 1, 63, JOINTS), fitted);
            assert_eq!(get(TAG | 1, 63, LIVE_POSE_JOINTS as u32), original);
            assert_eq!(get(TAG | 1, 63, 1), original);
            assert_eq!(get(TAG | 1, u32::MAX, JOINTS), original);
            for tag in [0, TAG, TAG | 2, u32::MAX] {
                assert_eq!(get(tag, 0, JOINTS), original);
            }
        }
    }

    #[test]
    fn knee_palette_requires_all_rows_and_motion_uses_the_previous_solve() {
        let mut current = HeroInstanceData::default();
        current.rig_info = [2, JOINTS, 0, super::super::HERO_IFLAG_HERO_CAST];
        let rows = vec![[0.; 4]; (2 * HERO_MAX_JOINTS + JOINTS as usize) * 3];
        assert!(palette(&current, &rows[..rows.len() - 1]).is_none());
        assert_eq!(palette(&current, &rows).unwrap().len(), 63 * 3);
        let mut ordinary = current;
        ordinary.rig_info[1] = LIVE_POSE_JOINTS as u32;
        assert_eq!(palette(&ordinary, &rows).unwrap().len(), 55 * 3);
        let mut invalid = current;
        invalid.rig_info[1] -= 1;
        assert!(palette(&invalid, &rows).is_none());
        invalid.rig_info = [u32::MAX, JOINTS, 0, 0];
        assert!(palette(&invalid, &rows).is_none());

        let previous = |now, before| {
            match_hero_prev_instances(&[now], &[before], 0., HeroIdentity::default())[0].prev_rig[3]
        };
        assert_eq!(previous(current, ordinary), 1);
        assert_eq!(previous(ordinary, current), JOINTS);
        assert_eq!(
            identity_hero_prev_instances(&[current], 0.)[0].prev_rig[3],
            JOINTS
        );
    }
}
