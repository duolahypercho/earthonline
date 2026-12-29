//! (`--scene-light-capture`, plan step CA0) The scene's own light beside each
//! captured frame: the linear HDR frame the display pass reads (after the
//! temporal resolve and any depth of field or motion blur, before the meter,
//! the lens, the bloom and the display curve), with the exposure the frame
//! was drawn with. A patch can then be read twice: as light in the scene
//! (cd/m2) and as a value on the display, so a fault in the light is told
//! apart from a fault in the curve (Docs/EARTH-ENGINE-PLAN.md 5.18, CA0).
//!
//! Off (the default) nothing is recorded and nothing is read back: the frame
//! is the one drawn before, pixel for pixel. On, the frame is unchanged too:
//! the source texture is only copied out after the frame has finished.
//!
//! Units: the renderer's radiance times `eo_look::phys::lux_per_unit()` is
//! luminance in cd/m2 (the look's daylight is calibrated on the luminous solar
//! constant through the coastal clear atmosphere, eo-look `phys::e_toa_units`).
//! `eo_sky::photometry::lux_per_unit()` (the rig's older calibration on a clear
//! noon's 90 klx) is recorded beside it so the two scales can be compared.

use std::sync::Mutex;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};

/// The command-line switch (off unless given).
pub const SWITCH: &str = "--scene-light-capture";

/// Whether `args` turn the capture on (the last of `--scene-light-capture` /
/// `--no-scene-light-capture` wins).
pub fn in_args(args: &[String]) -> bool {
    let mut on = false;
    for a in args {
        if a == SWITCH {
            on = true;
        } else if a == "--no-scene-light-capture" {
            on = false;
        }
    }
    on
}

/// Read once from the process's command line.
pub fn enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| in_args(&std::env::args().collect::<Vec<_>>()))
}

/// The texture the display pass read in the last encoded frame.
static SOURCE: Mutex<Option<wgpu::Texture>> = Mutex::new(None);
/// The look's exposure (`look.key.w`, the hour's: radiance x exposure / 0.6 is the
/// display curve's input before the meter's gain), f64 bits.
static EXPOSURE: AtomicU64 = AtomicU64::new(0);
/// The sun's altitude of the last look update (deg), f32 bits.
static SUN_ALT: AtomicU32 = AtomicU32::new(0);
/// Frames recorded (each a texture handle kept; a counter for the capture's record).
static FRAMES: AtomicU64 = AtomicU64::new(0);

/// Last recorded display-input frame, or None when scene-light capture is off.
pub(crate) fn recorded_frame() -> Option<u64> {
    enabled().then(|| FRAMES.load(Ordering::Relaxed))
}

/// (renderer) Note the texture the display pass reads this frame. Nothing when off.
pub(crate) fn note_source(tex: &wgpu::Texture) {
    if !enabled() {
        return;
    }
    *SOURCE.lock().unwrap() = Some(tex.clone());
    FRAMES.fetch_add(1, Ordering::Relaxed);
}

/// (look) Note the exposure written into `look.key.w` and the sun's altitude. Nothing when off.
pub(crate) fn note_exposure(exposure: f64, sun_alt_deg: f64) {
    if !enabled() {
        return;
    }
    EXPOSURE.store(exposure.to_bits(), Ordering::Relaxed);
    SUN_ALT.store((sun_alt_deg as f32).to_bits(), Ordering::Relaxed);
}

/// One frame of scene light, read back.
pub struct SceneLight {
    pub width: u32,
    pub height: u32,
    /// Linear RGB radiance in the renderer's units, rows top to bottom.
    pub rgb: Vec<[f32; 3]>,
    /// `look.key.w` of the frame.
    pub exposure: f64,
    pub sun_alt_deg: f64,
    /// The cinematic camera's meter state (`CamState`'s first eight words:
    /// ev, gain, mean, sun_e, init, k_shadow, k_high, lo), when that camera runs.
    pub cam_state: Option<[f32; 8]>,
    /// Frames noted so far in this process.
    pub frames_noted: u64,
    pub source_label: String,
}

/// IEEE half to f32.
pub fn f16_to_f32(h: u16) -> f32 {
    let s = ((h >> 15) & 1) as u32;
    let e = ((h >> 10) & 0x1f) as u32;
    let m = (h & 0x3ff) as u32;
    let bits = if e == 0 {
        if m == 0 {
            s << 31
        } else {
            // subnormal: normalise
            let mut e2 = 127 - 15 + 1;
            let mut m2 = m;
            while m2 & 0x400 == 0 {
                m2 <<= 1;
                e2 -= 1;
            }
            (s << 31) | ((e2 as u32) << 23) | ((m2 & 0x3ff) << 13)
        }
    } else if e == 31 {
        (s << 31) | (0xff << 23) | (m << 13)
    } else {
        (s << 31) | ((e + 127 - 15) << 23) | (m << 13)
    };
    f32::from_bits(bits)
}

/// Read back the last noted frame (after the caller's frames have been submitted).
pub fn read(ctx: &crate::GpuContext, renderer: &crate::Renderer) -> anyhow::Result<SceneLight> {
    let tex = SOURCE.lock().unwrap().clone().ok_or_else(|| anyhow::anyhow!("scene light: no frame noted (is {SWITCH} given?)"))?;
    anyhow::ensure!(tex.format() == wgpu::TextureFormat::Rgba16Float, "scene light: source format {:?}, expected Rgba16Float", tex.format());
    let (w, h) = (tex.width(), tex.height());
    let row = (w * 8).div_ceil(256) * 256;
    let buf = ctx.device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("scene-light"),
        size: row as u64 * h as u64,
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let state = renderer.look.cine().and_then(|c| c.camera_state_buffer()).map(|sb| {
        let b = ctx.device.create_buffer(&wgpu::BufferDescriptor { label: Some("scene-light-cam-state"), size: 32, usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false });
        (sb.clone(), b)
    });
    let mut enc = ctx.device.create_command_encoder(&Default::default());
    enc.copy_texture_to_buffer(
        tex.as_image_copy(),
        wgpu::TexelCopyBufferInfo { buffer: &buf, layout: wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(row), rows_per_image: Some(h) } },
        wgpu::Extent3d { width: w, height: h, depth_or_array_layers: 1 },
    );
    if let Some((src, dst)) = &state {
        enc.copy_buffer_to_buffer(src, 0, dst, 0, 32);
    }
    crate::pace::submit(&ctx.queue, [enc.finish()]);
    let bytes = crate::read_mapped(ctx, &buf)?;
    let mut rgb = Vec::with_capacity((w * h) as usize);
    for y in 0..h as usize {
        let r = &bytes[y * row as usize..y * row as usize + w as usize * 8];
        for px in r.chunks_exact(8) {
            let c = |k: usize| f16_to_f32(u16::from_le_bytes([px[2 * k], px[2 * k + 1]]));
            rgb.push([c(0), c(1), c(2)]);
        }
    }
    let cam_state = match &state {
        Some((_, b)) => {
            let s = crate::read_mapped(ctx, b)?;
            let mut v = [0f32; 8];
            for (k, c) in s.chunks_exact(4).take(8).enumerate() {
                v[k] = f32::from_le_bytes(c.try_into().unwrap());
            }
            Some(v)
        }
        None => None,
    };
    Ok(SceneLight {
        width: w,
        height: h,
        rgb,
        exposure: f64::from_bits(EXPOSURE.load(Ordering::Relaxed)),
        sun_alt_deg: f32::from_bits(SUN_ALT.load(Ordering::Relaxed)) as f64,
        cam_state,
        frames_noted: FRAMES.load(Ordering::Relaxed),
        source_label: format!("{w}x{h} {:?} mips {}", tex.format(), tex.mip_level_count()),
    })
}

/// Rec. 709 luminance weights (the display pass's `CAM_LW`).
pub const LW: [f32; 3] = [0.2126, 0.7152, 0.0722];

impl SceneLight {
    /// cd/m2 per renderer radiance unit (eo-look `phys::lux_per_unit`).
    pub fn cd_per_unit() -> f64 {
        eo_look::phys::lux_per_unit()
    }

    /// Scene units a lamp's lux has at this sun, over the daylight's: 1 while the sun is up,
    /// the night rig's scale at night (some 1,600; eo-sky `emitter_units_per_lux`, what
    /// sky.rs gives a room's lamps). `cd_per_unit` is the daylight's, so a lamp-lit face at
    /// night is `luminance / this` cd/m2.
    pub fn lamp_unit_over_day(sun_alt_deg: f64) -> f64 {
        let night = eo_sky::night_photometry::lamp_units_per_lux(sun_alt_deg);
        eo_sky::night_photometry::emitter_units_per_lux(night, eo_sky::night::lamps_on(sun_alt_deg)) * eo_sky::photometry::lux_per_unit()
    }

    /// Write a PFM (little-endian float RGB, rows bottom to top as the format
    /// asks) in cd/m2.
    pub fn write_pfm(&self, path: &std::path::Path) -> anyhow::Result<()> {
        use std::io::Write;
        let k = Self::cd_per_unit() as f32;
        let mut f = std::io::BufWriter::new(std::fs::File::create(path)?);
        write!(f, "PF\n{} {}\n-1.0\n", self.width, self.height)?;
        let w = self.width as usize;
        for y in (0..self.height as usize).rev() {
            for p in &self.rgb[y * w..(y + 1) * w] {
                for c in p {
                    let v = if c.is_finite() { c * k } else { 0.0 };
                    f.write_all(&v.to_le_bytes())?;
                }
            }
        }
        f.flush()?;
        Ok(())
    }

    /// The record written beside the frame: units, exposure, the meter, and
    /// luminance percentiles of the whole frame (cd/m2).
    pub fn record(&self) -> serde_json::Value {
        let k = Self::cd_per_unit();
        let mut lum: Vec<f32> = self.rgb.iter().map(|p| (p[0] * LW[0] + p[1] * LW[1] + p[2] * LW[2]) * k as f32).filter(|v| v.is_finite()).collect();
        lum.sort_by(|a, b| a.partial_cmp(b).unwrap());
        let pct = |q: f64| lum.get(((lum.len().saturating_sub(1)) as f64 * q).round() as usize).copied().unwrap_or(0.0) as f64;
        // the hour's EV100 the look's exposure stands for (eo-look `phys::exposure_at_ev100`
        // inverted, no compensation): mid grey (cd/m2) = 0.6 x 0.18 x k / exposure, EV100 = log2(L S / K).
        let ev100_of = |e: f64| if e > 0.0 { Some(((0.6 * 0.18 * k / e) * 100.0 / eo_look::phys::METER_K).log2()) } else { None };
        let gain = self.cam_state.map(|s| s[1] as f64).filter(|g| g.is_finite() && *g > 0.0);
        // PFM values are in physical daylight units. The lamp ratio above
        // is relative to the 90 klx rig, so convert that reference as well.
        let lamp = Self::lamp_unit_over_day(self.sun_alt_deg) * k / eo_sky::photometry::lux_per_unit();
        serde_json::json!({
            "switch": SWITCH,
            "file": "the .scene.pfm beside this record: linear RGB in cd/m2 (renderer radiance x cd_per_unit), rows bottom to top (PFM)",
            "source": self.source_label,
            "stage": "the display pass's input: after the temporal resolve (and depth of field / motion blur when on), before the meter, the lens, bloom and the display curve",
            "cd_per_unit": k,
            "cd_per_unit_source": "eo_look::phys::lux_per_unit (luminous solar constant through the coastal clear atmosphere)",
            "cd_per_unit_rig_90klx": eo_sky::photometry::lux_per_unit(),
            "exposure_key_w": self.exposure,
            "sun_alt_deg": self.sun_alt_deg,
            "ev100_hour": ev100_of(self.exposure),
            "ev100_with_meter_gain": gain.and_then(|g| ev100_of(self.exposure * g)),
            "cam_state": self.cam_state.map(|s| serde_json::json!({
                "ev_log2_exposure_in_use": s[0], "gain": s[1], "mean_log2": s[2], "sun_e": s[3], "init": s[4],
                "k_shadow": s[5], "k_high": s[6], "lo": s[7],
            })),
            "frames_noted": self.frames_noted,
            // lamp-lit faces in cd/m2: the night frame counts a lamp's lux `lamp_unit_over_day` times
            "lamp_unit_over_day": lamp,
            "luminance_cd_m2_by_lamps": { "p50": pct(0.5) / lamp, "p90": pct(0.9) / lamp, "p99": pct(0.99) / lamp },
            "luminance_cd_m2": { "p01": pct(0.01), "p10": pct(0.10), "p50": pct(0.5), "p90": pct(0.9), "p99": pct(0.99), "n": lum.len() },
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn scene_light_switch_parses_last_wins() {
        let s = |v: &[&str]| v.iter().map(|x| x.to_string()).collect::<Vec<_>>();
        assert!(!in_args(&s(&["--play-look"])));
        assert!(in_args(&s(&["--play-look", SWITCH])));
        assert!(!in_args(&s(&[SWITCH, "--no-scene-light-capture"])));
    }

    /// A lamp of `c` candela over a floor `d` m under it gives the same lux by day and by
    /// night: its scene units differ by the frame's own unit, which the record takes out.
    #[test]
    fn scene_light_lamps_give_the_same_lux_by_day_and_night() {
        let (c, d) = (127.0, 2.6);
        let lux = |alt: f64| {
            let night = eo_sky::night_photometry::lamp_units_per_lux(alt);
            let units = c * eo_sky::night_photometry::emitter_units_per_lux(night, eo_sky::night::lamps_on(alt)) / (d * d);
            units * eo_sky::photometry::lux_per_unit() / SceneLight::lamp_unit_over_day(alt)
        };
        for alt in [60.0, 10.0, 2.0, -5.0, -17.0] {
            assert!((lux(alt) - c / (d * d)).abs() < 1e-6 * c, "{alt}: {} lx", lux(alt));
        }
        // by day the daylight's own unit; at night three orders over it
        assert!((SceneLight::lamp_unit_over_day(60.0) - 1.0).abs() < 1e-9);
        assert!((1000.0..2500.0).contains(&SceneLight::lamp_unit_over_day(-17.0)));
    }

    #[test]
    fn scene_light_lamp_meter_round_trips_the_pfm_scale() {
        for alt in [20., -5., -25.] {
            let k = eo_sky::night_photometry::emitter_units_per_lux(
                eo_sky::night_photometry::lamp_units_per_lux(alt),
                eo_sky::night::lamps_on(alt),
            );
            let scene = SceneLight {
                width: 1, height: 1, rgb: vec![[k as f32; 3]],
                exposure: 1., sun_alt_deg: alt, cam_state: None,
                frames_noted: 1, source_label: String::new(),
            };
            let cd = scene.record()["luminance_cd_m2_by_lamps"]["p50"].as_f64().unwrap();
            assert!((cd - 1.).abs() < 1e-5, "{alt}: {cd}");
        }
    }

    #[test]
    fn scene_light_half_decodes() {
        assert_eq!(f16_to_f32(0x3c00), 1.0);
        assert_eq!(f16_to_f32(0xc000), -2.0);
        assert_eq!(f16_to_f32(0x7bff), 65504.0);
        assert_eq!(f16_to_f32(0x0000), 0.0);
        assert!((f16_to_f32(0x0001) - 5.960_464_5e-8).abs() < 1e-12); // smallest subnormal
        assert!((f16_to_f32(0x3555) - 0.333_251_95).abs() < 1e-6);
    }
}
