// SPDX-License-Identifier: Apache-2.0
//! Control curves and pose-space correctives. Compile once per rig.
use super::reader::{Reader, check, cutoffs};
use anyhow::{Result, ensure};

struct Segment {
    input: u16,
    output: u16,
    low: f32,
    high: f32,
    slope: f32,
    bias: f32,
}

pub(super) struct Curves(Vec<Segment>);

impl Curves {
    pub fn read(r: &mut Reader<'_>, inputs: usize, outputs: usize) -> Result<Self> {
        let input = r.ids()?;
        let output = r.ids()?;
        let low = r.numbers()?;
        let high = r.numbers()?;
        let slope = r.numbers()?;
        let bias = r.numbers()?;
        check(&input, inputs)?;
        check(&output, outputs)?;
        let n = input.len();
        ensure!(
            output.len() == n && [low.len(), high.len(), slope.len(), bias.len()] == [n; 4],
            "inconsistent DNA control curve"
        );
        Ok(Self(
            (0..n)
                .map(|i| Segment {
                    input: input[i],
                    output: output[i],
                    low: low[i],
                    high: high[i],
                    slope: slope[i],
                    bias: bias[i],
                })
                .collect(),
        ))
    }

    pub fn targets(&self, range: std::ops::Range<usize>) -> bool {
        self.0
            .iter()
            .any(|s| range.contains(&usize::from(s.output)))
    }
    pub fn apply(&self, inputs: &[f32], outputs: &mut [f32], n: usize) {
        outputs.fill(0.);
        // Inclusive bounds meet at knots. Pick the first matching interval
        // for each contiguous driver/receiver pair, then sum other drivers.
        let mut previous = None;
        for c in self.0.iter().take(n) {
            let pair = Some((c.input, c.output));
            if previous == pair {
                continue;
            }
            let x = inputs[c.input as usize];
            previous = None;
            if (c.low..=c.high).contains(&x) {
                outputs[c.output as usize] += c.slope * x + c.bias;
                previous = pair;
            }
        }
        for x in outputs {
            *x = x.clamp(0., 1.);
        }
    }
}

pub(super) struct Corrective {
    scale: f32,
    inputs: Vec<u16>,
}

impl Corrective {
    pub fn read(r: &mut Reader<'_>, start: usize, count: usize, total: usize) -> Result<Vec<Self>> {
        let rows = r.ids()?;
        let cols = r.ids()?;
        let factors = r.numbers()?;
        ensure!(
            rows.len() == cols.len() && rows.len() == factors.len(),
            "inconsistent corrective terms"
        );
        let mut result: Vec<_> = (0..count)
            .map(|_| Self {
                scale: 1.,
                inputs: Vec::new(),
            })
            .collect();
        for ((row, col), scale) in rows.into_iter().zip(cols).zip(factors) {
            let range = start..start + count;
            ensure!(
                range.contains(&(row as usize))
                    && (col as usize) < total
                    && !range.contains(&(col as usize)),
                "invalid corrective dependency"
            );
            let entry = &mut result[row as usize - start];
            entry.inputs.push(col);
            entry.scale *= scale;
        }
        ensure!(
            result
                .iter()
                .all(|p| p.scale.is_finite() && !p.inputs.is_empty()),
            "incomplete corrective table"
        );
        Ok(result)
    }

    pub fn value(&self, controls: &[f32]) -> f32 {
        self.inputs
            .iter()
            .fold(self.scale, |v, &i| v * controls[i as usize].clamp(0., 1.))
            .min(1.)
    }
}

pub(super) struct Channels {
    shape_lods: Vec<u16>,
    shapes: Vec<(u16, u16)>,
    map_lods: Vec<u16>,
    maps: Curves,
}
impl Channels {
    pub fn read(
        r: &mut Reader<'_>,
        lods: usize,
        inputs: usize,
        shapes: usize,
        maps: usize,
    ) -> Result<Self> {
        let shape_lods = r.ids()?;
        let from = r.ids()?;
        let to = r.ids()?;
        ensure!(from.len() == to.len(), "invalid shape assignment");
        cutoffs(&shape_lods, lods, from.len())?;
        check(&from, inputs)?;
        check(&to, shapes)?;
        let map_lods = r.ids()?;
        let maps = Curves::read(r, inputs, maps)?;
        cutoffs(&map_lods, lods, maps.0.len())?;
        Ok(Self {
            shape_lods,
            shapes: from.into_iter().zip(to).collect(),
            map_lods,
            maps,
        })
    }

    pub fn apply(&self, lod: usize, inputs: &[f32], shapes: &mut [f32], maps: &mut [f32]) {
        shapes.fill(0.);
        let count = self.shape_lods.get(lod).copied().unwrap_or(0) as usize;
        for &(src, dst) in &self.shapes[..count] {
            shapes[dst as usize] = inputs[src as usize];
        }
        self.maps.apply(
            inputs,
            maps,
            self.map_lods.get(lod).copied().unwrap_or(0) as usize,
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn changing_level_clears_inactive_shapes_and_maps() {
        let channels = Channels {
            shape_lods: vec![2, 1, 0],
            shapes: vec![(1, 0), (0, 1)],
            map_lods: vec![1, 0, 0],
            maps: Curves(vec![Segment {
                input: 0,
                output: 0,
                low: 0.,
                high: 1.,
                slope: 0.5,
                bias: 0.25,
            }]),
        };
        let mut shapes = [0.; 2];
        let mut maps = [0.];
        channels.apply(0, &[0.25, 0.75], &mut shapes, &mut maps);
        assert_eq!((shapes, maps), ([0.75, 0.25], [0.375]));
        channels.apply(1, &[1., 0.25], &mut shapes, &mut maps);
        assert_eq!((shapes, maps), ([0.25, 0.], [0.]));
        channels.apply(2, &[1., 1.], &mut shapes, &mut maps);
        assert_eq!((shapes, maps), ([0., 0.], [0.]));
    }

    #[test]
    fn corrective_is_a_clipped_product_of_all_drivers() {
        let expr = Corrective {
            scale: 1.5,
            inputs: vec![1, 0, 2],
        };
        assert_eq!(expr.value(&[0.5, 0.25, 1.]), 0.1875);
        assert_eq!(expr.value(&[1., 1., 1.]), 1.);
        assert_eq!(expr.value(&[1., -0.1, 1.]), 0.);
    }

    #[test]
    fn knots_apply_once_and_different_inputs_accumulate() {
        let c = |i, l, h, b| Segment {
            input: i,
            output: 0,
            low: l,
            high: h,
            slope: 0.5,
            bias: b,
        };
        let curves = Curves(vec![
            c(0, 0., 0.5, 0.),
            c(0, 0.5, 1., 0.1),
            c(1, 0., 1., 0.),
        ]);
        let mut out = [0.];
        curves.apply(&[0.5, 0.5], &mut out, 3);
        assert_eq!(out, [0.5]);
        curves.apply(&[1., 1.], &mut out, 3);
        assert_eq!(out, [1.]);
        curves.apply(&[-1., 1.], &mut out, 1);
        assert_eq!(out, [0.]);
    }
}
