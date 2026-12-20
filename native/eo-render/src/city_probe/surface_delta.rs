#[cfg(test)]
#[path = "surface_delta_tests.rs"]
mod tests;

use eo_farshore::half::f16;
use serde_json::{Value, json};

#[derive(Clone, Copy)]
enum Encoding {
    Half,
    Depth,
    Packed10,
    Bytes8,
}

impl Encoding {
    fn decode(self, texel: &[u8]) -> [u32; 4] {
        match self {
            Self::Half => std::array::from_fn(|i| {
                u32::from(u16::from_le_bytes([texel[2 * i], texel[2 * i + 1]]))
            }),
            Self::Depth => [
                u32::from_le_bytes([texel[0], texel[1], texel[2], texel[3]]),
                0,
                0,
                0,
            ],
            Self::Packed10 => {
                let bits = u32::from_le_bytes([texel[0], texel[1], texel[2], texel[3]]);
                std::array::from_fn(|i| (bits >> (i * 10)) & if i == 3 { 3 } else { 1023 })
            }
            Self::Bytes8 => std::array::from_fn(|i| u32::from(texel[i])),
        }
    }

    fn finite(self, bits: u32) -> bool {
        match self {
            Self::Half => bits & 0x7c00 != 0x7c00,
            Self::Depth => bits & 0x7f800000 != 0x7f800000,
            _ => true,
        }
    }

    fn finite_delta(self, channel: usize, a: u32, b: u32) -> (f64, u64) {
        // Monotonic finite float codes, with both signed zeros at rank zero.
        let rank = |bits, sign: u32| {
            let magnitude = i64::from(bits & (sign - 1));
            if bits & sign == 0 {
                magnitude
            } else {
                -magnitude
            }
        };
        match self {
            Self::Half => {
                let number = |bits| f64::from(f16::from_bits(bits as u16).to_f32());
                (
                    (number(a) - number(b)).abs(),
                    rank(a, 0x8000).abs_diff(rank(b, 0x8000)),
                )
            }
            Self::Depth => {
                let number = |bits| f64::from(f32::from_bits(bits));
                (
                    (number(a) - number(b)).abs(),
                    rank(a, 0x80000000).abs_diff(rank(b, 0x80000000)),
                )
            }
            _ => {
                let steps = u64::from(a.abs_diff(b));
                let max = match self {
                    Self::Packed10 if channel == 3 => 3.,
                    Self::Packed10 => 1023.,
                    _ => 255.,
                };
                (steps as f64 / max, steps)
            }
        }
    }
}

#[derive(Default)]
struct Channel {
    differing: u64,
    both_finite: u64,
    reference_nonfinite: u64,
    control_nonfinite: u64,
    both_nonfinite: u64,
    differing_nonfinite: u64,
    max_abs: f64,
    max_steps: u64,
    abs_at: Option<[u32; 2]>,
    steps_at: Option<[u32; 2]>,
}

impl Channel {
    fn observe(&mut self, encoding: Encoding, index: usize, a: u32, b: u32, at: [u32; 2]) {
        let af = encoding.finite(a);
        let bf = encoding.finite(b);
        self.both_finite += u64::from(af && bf);
        self.reference_nonfinite += u64::from(!af);
        self.control_nonfinite += u64::from(!bf);
        self.both_nonfinite += u64::from(!af && !bf);
        if a == b {
            return;
        }
        self.differing += 1;
        if !af || !bf {
            self.differing_nonfinite += 1;
            return;
        }
        let (abs, steps) = encoding.finite_delta(index, a, b);
        if self.abs_at.is_none() || abs > self.max_abs {
            self.max_abs = abs;
            self.abs_at = Some(at);
        }
        if self.steps_at.is_none() || steps > self.max_steps {
            self.max_steps = steps;
            self.steps_at = Some(at);
        }
    }

    fn report(&self, encoding: Encoding) -> Value {
        let mut value = json!({
            "differing":self.differing,
            "both_finite":self.both_finite,
            "reference_nonfinite":self.reference_nonfinite,
            "control_nonfinite":self.control_nonfinite,
            "both_nonfinite":self.both_nonfinite,
            "differing_nonfinite":self.differing_nonfinite,
            "max_finite_abs":(self.both_finite != 0).then_some(self.max_abs),
            "max_finite_abs_at":self.abs_at,
        });
        let (steps, position) = match encoding {
            Encoding::Half | Encoding::Depth => ("max_ulp", "max_ulp_at"),
            _ => ("max_integer_steps", "max_integer_steps_at"),
        };
        value[steps] = json!((self.both_finite != 0).then_some(self.max_steps));
        value[position] = json!(self.steps_at);
        value
    }
}

/// Compare tightly packed, little-endian attachment texels in attachment order.
/// The caller must remove any GPU copy-row padding before passing the bytes.
pub(super) fn compare(
    format: wgpu::TextureFormat,
    width: u32,
    reference: &[u8],
    control: &[u8],
) -> Option<Value> {
    let (encoding, stride, names): (_, _, &[&str]) = match format {
        wgpu::TextureFormat::Rgba16Float => (Encoding::Half, 8, &["r", "g", "b", "a"]),
        wgpu::TextureFormat::Rgb10a2Unorm => (Encoding::Packed10, 4, &["r", "g", "b", "a"]),
        wgpu::TextureFormat::Rgba8Unorm => (Encoding::Bytes8, 4, &["r", "g", "b", "a"]),
        wgpu::TextureFormat::Depth32Float => (Encoding::Depth, 4, &["depth"]),
        _ => return None,
    };
    let row_bytes = (width as usize).checked_mul(stride)?;
    if row_bytes == 0
        || reference.is_empty()
        || reference.len() != control.len()
        || reference.len() % row_bytes != 0
    {
        return None;
    }
    let height = u32::try_from(reference.len() / row_bytes).ok()?;
    let mut channels: [Channel; 4] = std::array::from_fn(|_| Channel::default());
    let mut differing_texels = 0u64;
    let mut bbox: Option<[u32; 4]> = None;
    let mut first = Vec::new();
    for (i, (a, b)) in reference
        .chunks_exact(stride)
        .zip(control.chunks_exact(stride))
        .enumerate()
    {
        let a = encoding.decode(a);
        let b = encoding.decode(b);
        let x = (i % width as usize) as u32;
        let y = (i / width as usize) as u32;
        for c in 0..names.len() {
            channels[c].observe(encoding, c, a[c], b[c], [x, y]);
        }
        if a == b {
            continue;
        }
        differing_texels += 1;
        let bounds = bbox.get_or_insert([x, y, x, y]);
        bounds[0] = bounds[0].min(x);
        bounds[1] = bounds[1].min(y);
        bounds[2] = bounds[2].max(x);
        bounds[3] = bounds[3].max(y);
        if first.len() < 6 {
            first.push(json!({"x":x, "y":y, "reference_codes":&a[..names.len()], "control_codes":&b[..names.len()]}));
        }
    }
    let channels = &channels[..names.len()];
    let different_channels = channels.iter().map(|c| c.differing).sum::<u64>();
    let peak = channels
        .iter()
        .enumerate()
        .filter(|(_, c)| c.abs_at.is_some())
        .max_by(|(_, a), (_, b)| a.max_abs.total_cmp(&b.max_abs))
        .map(|(index, c)| json!({"channel":names[index], "at":c.abs_at, "absolute":c.max_abs}));
    let reports = names
        .iter()
        .zip(channels)
        .map(|(&name, stats)| (name.to_owned(), stats.report(encoding)))
        .collect::<serde_json::Map<_, _>>();
    Some(json!({
        "format":format!("{format:?}"), "width":width, "height":height,
        "texels":u64::from(width)*u64::from(height), "identical":differing_texels == 0,
        "different_texels":differing_texels, "different_channels":different_channels,
        "bbox_xyxy_inclusive":bbox, "peak_finite_absolute":peak,
        "channels":reports,
        "first_mismatches":first,
    }))
}
