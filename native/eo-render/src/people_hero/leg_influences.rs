// SPDX-License-Identifier: Apache-2.0
//! Sparse live influences share the 8-byte row format of the GPU header
//! buffer. Append them after the morph range and tag only the upload copy
//! of non-morphing body vertices. The ordinary vertex stream, all 55-joint
//! baked tiers and the CPU expression bank stay untouched.
use super::{HeroMorphHeader, HeroVertexExtra, Library};
use eo_agents::dna::knee::KneeWeight;
use std::borrow::Cow;

const TAG: u32 = 1 << 31;
const _: () = assert!(eo_agents::HERO_FLAG_KNEES == 4);

pub(super) struct Upload<'a> {
    pub attributes: Cow<'a, [HeroVertexExtra]>,
    pub rows: Cow<'a, [HeroMorphHeader]>,
}

impl<'a> Upload<'a> {
    pub fn prepare(
        library: &Library,
        first: u32,
        attributes: &'a [HeroVertexExtra],
        headers: &'a [HeroMorphHeader],
    ) -> Self {
        let mut upload = Self {
            attributes: Cow::Borrowed(attributes),
            rows: Cow::Borrowed(headers),
        };
        if let Some(cast) = &library.meta.metahuman_actor {
            cast.validate_knee_vertices(library).expect("inconsistent fitted skinning data");
            for (index, weight) in cast.knee_weights() {
                upload.append(index, first, weight);
            }
        }
        upload
    }

    fn append(&mut self, index: u32, first: u32, weight: KneeWeight) {
        let Some(local) = index.checked_sub(first).map(|v| v as usize) else { return };
        let Some(e) = self.attributes.get(local) else { return };
        assert_eq!(e.morph_vertex, u32::MAX);
        assert!(matches!(e.attrs, [150, _, _, 0x52]));
        let row = self.rows.len();
        assert!(row < (TAG - 1) as usize);
        self.rows.to_mut().push(HeroMorphHeader {
            delta_offset: u32::from_le_bytes(weight.joints),
            delta_count: u32::from_le_bytes(weight.weights),
        });
        self.attributes.to_mut()[local].morph_vertex = TAG | row as u32;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn knee_upload_is_sparse_and_never_aliases_a_morph_or_baked_palette() {
        let mut attributes = [HeroVertexExtra::default(); 3];
        attributes[1].attrs = [150, 58, 201, 0x52];
        attributes[1].morph_vertex = u32::MAX;
        let headers = [HeroMorphHeader { delta_offset: 9, delta_count: 2 }];
        let mut upload = Upload::prepare(&Library::default(), 168, &attributes, &headers);
        let w = KneeWeight { joints: [47, 56, 57, 58], weights: [90, 74, 51, 40] };
        upload.append(167, 168, w);
        upload.append(171, 168, w);
        assert!(matches!(upload.attributes, Cow::Borrowed(_)));
        assert!(matches!(upload.rows, Cow::Borrowed(_)));
        upload.append(169, 168, w);
        assert_eq!(attributes[1].morph_vertex, u32::MAX);
        assert_eq!(upload.attributes[0].morph_vertex, 0);
        assert_eq!(upload.attributes[1].morph_vertex, TAG | 1);
        assert_eq!(upload.attributes[2].morph_vertex, 0);
        assert_eq!(upload.rows.len(), 2);
        assert_eq!(upload.rows[0], headers[0]);
        assert_eq!(upload.rows[1].delta_offset.to_le_bytes(), w.joints);
        assert_eq!(upload.rows[1].delta_count.to_le_bytes(), w.weights);
    }
}
