//! Same six writers and seven readers in all arms. A contrast changes
//! only the selected feedback pipelines. Do not infer a drawing cost from
//! the readback-heavy comparison sequence.
use super::writer_cost::Trial;
use std::sync::OnceLock;

#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) enum Study {
    Compare,
    Timing,
}

type Configuration = Result<Option<Study>, &'static str>;

fn select(mode: &str, copy: Option<&str>, writer_cost: bool, split: bool) -> Configuration {
    match (mode, copy, writer_cost, split) {
        ("street-compare", Some("1"), true, true) => Ok(Some(Study::Compare)),
        ("street-abba", None | Some("0"), true, true) => Ok(Some(Study::Timing)),
        _ => Err(
            "EO_LAB_VT_BATCH requires vt-writer-cost and active split VT, with COPY=1 for street-compare or COPY unset/0 for street-abba",
        ),
    }
}

pub(super) fn configured() -> Configuration {
    static MODE: OnceLock<Configuration> = OnceLock::new();
    *MODE.get_or_init(|| {
        let Some(mode) = std::env::var_os("EO_LAB_VT_BATCH") else {
            return Ok(None);
        };
        let copy = std::env::var_os("EO_LAB_CITY_PROBE_COPY");
        select(
            mode.to_str().ok_or("non-UTF8 EO_LAB_VT_BATCH")?,
            copy.as_ref()
                .map(|c| c.to_str().ok_or("non-UTF8 EO_LAB_CITY_PROBE_COPY"))
                .transpose()?,
            super::writer_cost(),
            crate::pbr_pipeline::vt_split_feedback() && crate::virtual_texture::enabled(),
        )
    })
}

pub(super) fn active() -> Option<Study> {
    configured().expect("invalid batch experiment during renderer setup")
}

pub(super) fn trial(id: u64) -> Option<Trial> {
    let mut t = Trial::at(id)?;
    if active() == Some(Study::Compare) {
        t.omit = 0;
        t.copy = true;
    }
    Some(t)
}

impl Study {
    /// Only the street-free pipeline is admitted. The general shader moved
    /// votes across adjacent grass pages even with exact attachment bytes.
    pub(super) fn street_masks(self, id: u64) -> [u8; 3] {
        self.masks(id).map(|mask| mask & 4)
    }

    /// Entry order is first private draw, second private draw, production.
    /// All entries use the same production reader and the original near
    /// pipelines. Bits 0 and 2 designate general-free and street-free.
    fn masks(self, id: u64) -> [u8; 3] {
        let mut result = [0; 3];
        match self {
            Self::Compare => {
                if let Some(t) = Trial::at(id) {
                    let rotation = (id / 64) % 4;
                    let slot = ((id / 4 + rotation) % 8) as usize;
                    result[1 - t.reference] = [0, 1, 4, 5, 5, 4, 1, 0][slot];
                }
            }
            Self::Timing => result[2] = [0, 5, 5, 0][(id / 24 % 4) as usize],
        }
        result
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn invalid_pairs_cannot_fall_through_to_writer_omissions() {
        for setting in [
            ("street-abba", None),
            ("street-abba", Some("0")),
            ("street-compare", Some("1")),
        ] {
            let (mode, copy) = setting;
            assert!(select(mode, copy, true, true).unwrap().is_some());
            assert!(select(mode, copy, true, false).is_err());
            assert!(select(mode, copy, false, true).is_err());
        }
        for (mode, copy) in [
            ("street-abba", Some("1")),
            ("street-abba", Some("yes")),
            ("street-compare", Some("0")),
            ("street-compare", None),
            ("abba", None),
            ("compare", Some("1")),
            ("abba", Some("1")),
            ("compare", None),
            ("compare", Some("0")),
            ("abba", Some("yes")),
            ("", None),
            ("x", Some("1")),
        ] {
            assert!(select(mode, copy, true, true).is_err());
        }
    }

    #[test]
    fn street_pairs_retain_all_other_writers_in_both_orders() {
        for first in (0..256).step_by(32) {
            let mut counts = [[0; 2]; 2];
            for id in first..first + 256 {
                let masks = Study::Compare.street_masks(id);
                if let Some(t) = Trial::at(id) {
                    assert_eq!(masks[2], 0);
                    assert_eq!(masks[t.reference], 0);
                    let contrast = masks[1 - t.reference];
                    assert!(matches!(contrast, 0 | 4));
                    counts[t.reference][usize::from(contrast == 4)] += 1;
                } else {
                    assert_eq!(masks, [0; 3]);
                }
            }
            assert_eq!(counts, [[16, 16]; 2]);
        }
        for id in 0..384 {
            let bit = if (24..72).contains(&(id % 96)) { 4 } else { 0 };
            assert_eq!(Study::Timing.street_masks(id), [0, 0, bit]);
        }
    }

    #[test]
    fn each_full_feedback_comparison_has_a_matched_original_in_both_orders() {
        for first in (0..256).step_by(32) {
            let mut counts = [[0; 6]; 2];
            for id in first..first + 256 {
                let m = Study::Compare.masks(id);
                assert_eq!(m[2], 0);
                if let Some(t) = Trial::at(id) {
                    assert_eq!(m[t.reference], 0);
                    counts[t.reference][m[1 - t.reference] as usize] += 1;
                } else {
                    assert_eq!(m, [0; 3]);
                }
            }
            for order in counts {
                assert_eq!(order, [8, 8, 0, 0, 8, 8]);
            }
        }
        for id in 0..384 {
            let m = Study::Timing.masks(id);
            assert_eq!(m[0..2], [0, 0]);
            assert_eq!(m[2], if (24..72).contains(&(id % 96)) { 5 } else { 0 });
        }
    }
}
