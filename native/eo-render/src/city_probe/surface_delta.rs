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

    fn finite_delta(self, channel: usize, a: u32, b: u32) -> (f64, u32) {
        // Monotonic finite float codes, with both signed zeros at rank zero.
        let rank = |bits, sign: u32| {
            let magnitude = (bits & (sign - 1)) as i32;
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
                let steps = a.abs_diff(b);
                (f64::from(steps) / self.unorm_max(channel), steps)
            }
        }
    }

    fn unorm_max(self, channel: usize) -> f64 {
        match self {
            Self::Packed10 if channel == 3 => 3.,
            Self::Packed10 => 1023.,
            _ => 255.,
        }
    }
}

// One channel and metric at a time. A fully different 1080p attachment can
// require at most 15.83 MiB for one f64 ordering key vector, or 7.91 MiB for u32.
// Larger inputs or allocation failures use exact radix selection in fixed space.
const MAX_PERCENTILE_VALUES: usize = 1920 * 1080;

fn nearest_ranks(count: usize) -> [usize; 3] {
    [50, 95, 99].map(|p| ((count as u128 * p).div_ceil(100) - 1) as usize)
}

fn radix_percentiles<T, I>(count: usize, bytes: usize, samples: impl Fn() -> I) -> Option<[u64; 3]>
where
    T: Into<u64>,
    I: Iterator<Item = T>,
{
    if count == 0 {
        return None;
    }
    let mut ranks = nearest_ranks(count);
    let mut prefixes = [0u64; 3];
    for byte in (0..bytes).rev() {
        let shift = byte * 8;
        let mask = u64::MAX.checked_shl((shift + 8) as u32).unwrap_or(0);
        let mut bins = [[0usize; 256]; 3];
        let mut observed = 0usize;
        for sample in samples() {
            let key = sample.into();
            let bucket = ((key >> shift) & 255) as usize;
            observed += 1;
            for i in 0..3 {
                if key & mask == prefixes[i] {
                    bins[i][bucket] += 1;
                }
            }
        }
        if observed != count {
            return None;
        }
        for i in 0..3 {
            let bucket = bins[i].iter().position(|&n| {
                if ranks[i] < n {
                    true
                } else {
                    ranks[i] -= n;
                    false
                }
            })?;
            prefixes[i] |= (bucket as u64) << shift;
        }
    }
    Some(prefixes)
}

fn select_percentiles<T, I>(count: usize, bytes: usize, samples: impl Fn() -> I) -> Option<[u64; 3]>
where
    T: Copy + Ord + Into<u64>,
    I: Iterator<Item = T>,
{
    if count == 0 {
        return None;
    }
    let mut values = Vec::<T>::new();
    if count <= MAX_PERCENTILE_VALUES && values.try_reserve_exact(count).is_ok() {
        let mut iter = samples();
        values.extend(iter.by_ref().take(count));
        if values.len() != count || iter.next().is_some() {
            return None;
        }
        return Some(nearest_ranks(count).map(|rank| (*values.select_nth_unstable(rank).1).into()));
    }
    radix_percentiles(count, bytes, samples)
}

fn channel_percentiles(
    encoding: Encoding,
    index: usize,
    stride: usize,
    reference: &[u8],
    control: &[u8],
    count: usize,
) -> Option<(Value, Value)> {
    if count == 0 {
        return Some((Value::Null, Value::Null));
    }
    // Same binary and finite predicate as Channel::observe. Include a signed
    // zero mismatch in both distributions, with zero absolute and ULP distance.
    let samples = || {
        reference
            .chunks_exact(stride)
            .zip(control.chunks_exact(stride))
            .filter_map(move |(a, b)| {
                let a = encoding.decode(a)[index];
                let b = encoding.decode(b)[index];
                (a != b && encoding.finite(a) && encoding.finite(b))
                    .then(|| encoding.finite_delta(index, a, b))
            })
    };
    let steps = select_percentiles(count, 4, || samples().map(|(_, step)| step))?;
    let absolute = match encoding {
        // Positive finite f64 bit patterns order exactly like their numbers.
        // Retain existing f64 subtraction, even for a tiny half next to a large half.
        Encoding::Half | Encoding::Depth => {
            select_percentiles(count, 8, || samples().map(|(abs, _)| abs.to_bits()))?
                .map(f64::from_bits)
        }
        _ => steps.map(|n| n as f64 / encoding.unorm_max(index)),
    };
    Some((
        json!({"p50":absolute[0], "p95":absolute[1], "p99":absolute[2]}),
        json!({"p50":steps[0], "p95":steps[1], "p99":steps[2]}),
    ))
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
    max_steps: u32,
    abs_at: Option<[u32; 2]>,
    abs_codes: Option<[u32; 2]>,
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
            self.abs_codes = Some([a, b]);
        }
        if self.steps_at.is_none() || steps > self.max_steps {
            self.max_steps = steps;
            self.steps_at = Some(at);
        }
    }

    fn report(&self, encoding: Encoding, absolute: Value, step_percentiles: Value) -> Value {
        let mut value = json!({
            "differing":self.differing,
            "both_finite":self.both_finite,
            "reference_nonfinite":self.reference_nonfinite,
            "control_nonfinite":self.control_nonfinite,
            "both_nonfinite":self.both_nonfinite,
            "differing_nonfinite":self.differing_nonfinite,
            "finite_differences":self.differing - self.differing_nonfinite,
            "finite_abs_percentiles":absolute,
            "max_finite_abs":(self.both_finite != 0).then_some(self.max_abs),
            "max_finite_abs_at":self.abs_at,
            "max_finite_abs_reference_code":self.abs_codes.map(|codes| codes[0]),
            "max_finite_abs_control_code":self.abs_codes.map(|codes| codes[1]),
        });
        let (steps, position, percentiles) = match encoding {
            Encoding::Half | Encoding::Depth => ("max_ulp", "max_ulp_at", "ulp_percentiles"),
            _ => (
                "max_integer_steps",
                "max_integer_steps_at",
                "integer_step_percentiles",
            ),
        };
        value[steps] = json!((self.both_finite != 0).then_some(self.max_steps));
        value[position] = json!(self.steps_at);
        value[percentiles] = step_percentiles;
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
        .enumerate()
        .map(|(index, (&name, stats))| {
            let count = usize::try_from(stats.differing - stats.differing_nonfinite).ok()?;
            let (absolute, steps) =
                channel_percentiles(encoding, index, stride, reference, control, count)?;
            Some((name.to_owned(), stats.report(encoding, absolute, steps)))
        })
        .collect::<Option<serde_json::Map<_, _>>>()?;
    Some(json!({
        "format":format!("{format:?}"), "width":width, "height":height,
        "texels":u64::from(width)*u64::from(height), "identical":differing_texels == 0,
        "different_texels":differing_texels, "different_channels":different_channels,
        "bbox_xyxy_inclusive":bbox, "peak_finite_absolute":peak,
        "channels":reports,
        "first_mismatches":first,
    }))
}
