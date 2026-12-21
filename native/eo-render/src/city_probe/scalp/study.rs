//! Controlled trials on ordered measured scalps. The first three quads
//! share their endpoints. Keep the fourth separate because the final
//! section suppresses it before reading any control on the next curve.
use super::{OnceLock, requested};
use wgpu::util::DeviceExt;

pub(crate) const INDICES: [u16; 24] = [
    0, 1, 2, 2, 1, 5, 2, 5, 8, 8, 5, 11, 8, 11, 14, 14, 11, 17, 18, 19, 20, 20, 19, 23,
];
pub(crate) const INDEX: u8 = 1;
pub(crate) const SHADER: u8 = 2;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) enum Study {
    Compare,
    Abba(u8, bool),
}

impl Study {
    fn parse(value: &str) -> Option<Self> {
        if value == "pairs" {
            return Some(Self::Compare);
        }
        let variant = value.strip_suffix("-baab").unwrap_or(value);
        let mask = match variant {
            "indexed" => INDEX,
            "measured" => SHADER,
            "both" => INDEX | SHADER,
            _ => return None,
        };
        Some(Self::Abba(mask, value != variant))
    }

    // Masks 0/1/2/3 occur in both submission orders. A timing
    // sequence has short balanced blocks for a moving nearby actor.
    pub(super) fn plan(self, id: u64) -> (u8, Option<(u8, bool)>) {
        let phase = (id % 8) as u8;
        match self {
            Self::Compare => (0, Some((phase.min(7 - phase), phase >= 4))),
            Self::Abba(mask, reverse) => (
                if (2..6).contains(&phase) != reverse {
                    mask
                } else {
                    0
                },
                None,
            ),
        }
    }
}

pub(super) fn study() -> Option<Study> {
    static STUDY: OnceLock<Option<Study>> = OnceLock::new();
    *STUDY.get_or_init(|| {
        if !requested()
            || !super::super::writer_cost()
            || super::super::copies()
            || std::env::var_os("EO_LAB_VT_BATCH").is_some()
        {
            return None;
        }
        Study::parse(&std::env::var("EO_LAB_SCALP_STUDY").ok()?)
    })
}

pub(crate) struct Resources {
    pub(crate) indices: wgpu::Buffer,
    pub(crate) shader: wgpu::RenderPipeline,
}

impl Resources {
    pub(crate) fn create(
        device: &wgpu::Device,
        make_pipeline: impl FnOnce() -> wgpu::RenderPipeline,
    ) -> Option<Self> {
        study()?;
        Some(Self {
            indices: device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("ordered scalp shared vertices"),
                contents: bytemuck::cast_slice(&INDICES),
                usage: wgpu::BufferUsages::INDEX | wgpu::BufferUsages::COPY_SRC,
            }),
            shader: make_pipeline(),
        })
    }
}

// Called only inside the measured, ordered draw branch. If the original
// shader would choose the other lobe model, retain its generic entry.
pub(crate) fn eligible(request: u8, slot: u32, live_dom: Option<u32>) -> u8 {
    let allow = if Some(slot) == live_dom {
        INDEX | SHADER
    } else {
        INDEX
    };
    request & allow
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn matches_ordered_ribbon_topology_including_the_padded_quad() {
        let address = |key: u32, vi: u32| {
            let part = key & 3;
            if part == 3 && vi >= 18 {
                return None;
            }
            let v = ((key >> 2) * 15 + 4 * part) * 6 + vi;
            let corner = v % 6;
            let curve = v / 6 / 15;
            let knot = (v / 6) % 15 + u32::from(matches!(corner, 2 | 3 | 5));
            let right = matches!(corner, 1 | 4 | 5);
            Some((curve, 16 * curve + knot, right))
        };
        let mut sample = INDICES;
        sample.sort_unstable();
        assert_eq!(1 + sample.windows(2).filter(|x| x[0] != x[1]).count(), 12);
        let mut valid = 0;
        for key in 0..111_789 * 4 {
            for (v, &i) in INDICES.iter().enumerate() {
                let expected = address(key, v as u32);
                assert!(i < 24);
                assert_eq!(address(key, u32::from(i)), expected);
                if let Some((curve, knot, _)) = expected {
                    assert_eq!(curve, key >> 2);
                    assert_eq!(knot / 16, curve);
                    valid += 1;
                }
            }
        }
        assert_eq!(valid, 111_789 * 15 * 6);
    }

    #[test]
    fn specialization_follows_the_actual_uniform_and_never_a_previous_slot() {
        for slot in 0..16 {
            for flags in 0..4 {
                assert_eq!(eligible(flags, slot, Some(slot)), flags);
                assert_eq!(eligible(flags, slot, None), flags & INDEX);
                assert_eq!(eligible(flags, slot, Some((slot + 1) % 16)), flags & INDEX);
            }
        }
        assert_eq!(Study::parse("1"), None);
        assert_eq!(Study::parse(""), None);
        for group in 0..10 {
            let cycle = (group * 8..group * 8 + 8).collect::<Vec<_>>();
            for mask in 0..4 {
                for order in [false, true] {
                    assert_eq!(
                        cycle
                            .iter()
                            .filter(|&&id| { Study::Compare.plan(id) == (0, Some((mask, order))) })
                            .count(),
                        1
                    );
                }
            }
            for mask in 1..4 {
                let actual: Vec<_> = cycle
                    .iter()
                    .map(|&i| Study::Abba(mask, false).plan(i))
                    .collect();
                for (&id, &(choice, pair)) in cycle.iter().zip(&actual) {
                    assert_eq!(Study::Abba(mask, true).plan(id), (choice ^ mask, None));
                    assert!(pair.is_none());
                }
                assert_eq!(
                    actual.iter().map(|x| x.0).collect::<Vec<_>>(),
                    [0, 0, mask, mask, mask, mask, 0, 0]
                );
            }
        }
    }
}
