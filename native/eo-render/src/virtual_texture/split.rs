//! Share the same draw selection and shader pair between the ordinary
//! renderer and the opt-in same-frame correctness checks.
use crate::ClassPipelines;
use wgpu::RenderPipeline;

// Keep street-near (bit 3) on its unmodified production pipeline.
pub(crate) const PARTIAL: u8 = 127 & !(1 << 3);

/// Counter offsets identify the seven original *early* command ranges.
/// A mask must never be interpreted as a material or asset identifier.
pub(crate) fn lane(word: u64) -> u8 {
    match word {
        0 => 0,
        28 => 1,
        20 => 2,
        30 => 3,
        22 => 4,
        24 => 5,
        26 => 6,
        _ => panic!("unexpected VT comparison list {word}"),
    }
}

fn select(cp: &ClassPipelines, bit: u8) -> &RenderPipeline {
    match bit {
        0 => &cp.general,
        1 => cp.general_near.as_ref().expect("volume general"),
        2 => &cp.street,
        3 => cp.street_near.as_ref().expect("volume street"),
        4 => &cp.landmark,
        5 => cp.special.as_ref().expect("special"),
        6 => cp.glass.as_ref().expect("opaque glass"),
        _ => unreachable!(),
    }
}

pub(crate) struct Pipelines {
    pub(crate) read: ClassPipelines,
    pub(crate) feedback: Option<ClassPipelines>,
}

impl Pipelines {
    pub(crate) fn pair<'a>(
        &'a self,
        original: &'a ClassPipelines,
        mask: u8,
        counter: u64,
    ) -> (&'a RenderPipeline, Option<&'a RenderPipeline>) {
        assert_eq!(counter % 4, 0);
        let bit = lane(counter / 4);
        if mask & (1 << bit) == 0 {
            (select(original, bit), None)
        } else {
            let writer = self.feedback.as_ref().expect("active VT comparison writer");
            (select(&self.read, bit), Some(select(writer, bit)))
        }
    }
}
