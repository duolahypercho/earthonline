//! Shared window output policy. The compositor gets scene highlights in units
//! of SDR white. A float attachment alone does not opt a window into HDR.
use crate::Args;
use eo_render::{GpuContext, Renderer, wgpu};
use std::time::{Duration, Instant};
use winit::dpi::PhysicalSize;

pub const HDR_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba16Float;
/// A repeatable two stops above reference white for captures without a screen.
pub const CAPTURE_HEADROOM: f32 = 4.0;

pub fn capture_format(hdr: bool) -> wgpu::TextureFormat {
    if hdr { HDR_FORMAT } else { wgpu::TextureFormat::Rgba8UnormSrgb }
}

pub fn ui_views(format: wgpu::TextureFormat) -> &'static [wgpu::TextureFormat] {
    if format == HDR_FORMAT { &[] } else { &[wgpu::TextureFormat::Rgba8Unorm] }
}

pub(crate) fn present_mode(args: &Args) -> wgpu::PresentMode {
    if args.vsync { wgpu::PresentMode::AutoVsync } else { wgpu::PresentMode::AutoNoVsync }
}

fn supports_hdr(caps: &wgpu::SurfaceCapabilities) -> bool {
    // The legacy formats list is for Auto. Some backends only advertise
    // floating-point targets in the explicit color-space table.
    caps.color_spaces(HDR_FORMAT).contains(wgpu::SurfaceColorSpaces::EXTENDED_SRGB_LINEAR)
}

/// Only windows that sample their backdrop need a copyable drawable.
/// Framebuffer-only surfaces are cheaper on tile-based GPUs.
pub enum Overlay {
    None,
    Hud,
    Backdrop,
}

/// A saved preference is applied only by interactive windows. Headless
/// output remains reproducible, even on a machine with a calibrated display.
#[derive(Debug, Default, Clone, Copy)]
pub(crate) struct WindowHdr {
    auto: bool,
    calibration: Calibration,
}

#[derive(Debug, Clone, Copy)]
struct Calibration {
    peak_limit: f32,
    paper_white: f32,
    ui_white: f32,
}

impl Default for Calibration {
    fn default() -> Self {
        Self { peak_limit: 0.0, paper_white: 1.0, ui_white: 1.0 }
    }
}

impl From<&eo_ui::settings::PlayerSettings> for Calibration {
    fn from(p: &eo_ui::settings::PlayerSettings) -> Self {
        Self { peak_limit: p.hdr_peak as f32, paper_white: p.hdr_paper_white as f32, ui_white: p.hdr_ui_brightness as f32 }
    }
}

impl Calibration {
    fn peak(self, current: f32) -> f32 {
        if self.peak_limit >= 1.0 { current.min(self.peak_limit) } else { current }
    }
}

/// CLI parsers have already resolved multiple flags in command-line order.
/// Explicit switches only override the mode, leaving calibration usable.
pub fn apply_settings(args: &mut Args, raw: &[String], player: &eo_ui::settings::PlayerSettings) {
    let explicit = raw.iter().any(|s| matches!(s.as_str(), "--hdr" | "--no-hdr"));
    args.window_hdr = WindowHdr {
        auto: !explicit && player.hdr_mode == "auto",
        calibration: Calibration::from(player),
    };
    if !explicit {
        args.hdr = player.hdr_mode == "on";
    }
}

fn live_peak(info: &wgpu::DisplayHdrInfo) -> f32 {
    info.tone_map_headroom().filter(|v| v.is_finite() && *v >= 1.0).unwrap_or(1.0)
}

fn hdr_panel(info: &wgpu::DisplayHdrInfo) -> bool {
    // Apple can withhold EDR until the first HDR drawable. Potential is
    // enough to choose the surface, never enough to light a pixel.
    live_peak(info) > 1.0 || info.headroom.and_then(|h| h.potential).is_some_and(|v| v.is_finite() && v > 1.0)
}

pub fn capture_ui(ui: &mut eo_ui::Ui, hdr: bool) {
    if hdr {
        ui.set_hdr_output(CAPTURE_HEADROOM, 1.0);
    }
}

pub struct Display {
    next_read: Option<Instant>,
    last_peak: f32,
    calibration: Calibration,
    live_controls: bool,
}

impl Display {
    pub fn configure(
        ctx: &GpuContext,
        surface: &wgpu::Surface<'_>,
        size: PhysicalSize<u32>,
        args: &Args,
        overlay: Overlay,
    ) -> anyhow::Result<(wgpu::SurfaceConfiguration, Self)> {
        let mut config = surface
            .get_default_config(&ctx.adapter, size.width.max(1), size.height.max(1))
            .ok_or_else(|| anyhow::anyhow!("surface unsupported by adapter"))?;
        let caps = surface.get_capabilities(&ctx.adapter);
        config.format = caps.formats.iter().copied().find(|f| f.is_srgb()).unwrap_or(caps.formats[0]);
        let mut next_read = None;
        let auto = args.window_hdr.auto && hdr_panel(&surface.display_hdr_info(&ctx.adapter));
        if args.window_hdr.auto && !auto {
            eprintln!("display: Auto selected SDR (no extended brightness reported)");
        }
        if args.hdr || auto {
            let features = ctx.adapter.get_texture_format_features(HDR_FORMAT);
            if supports_hdr(&caps) && features.flags.sample_count_supported(args.msaa) {
                config.format = HDR_FORMAT;
                config.color_space = wgpu::SurfaceColorSpace::ExtendedSrgbLinear;
                next_read = Some(Instant::now());
                eprintln!("display: HDR, linear extended sRGB, RGBA16Float");
            } else {
                eprintln!("display: HDR unavailable for this display or surface, using SDR ({:?})", config.format);
            }
        }
        if matches!(overlay, Overlay::Backdrop) && caps.usages.contains(wgpu::TextureUsages::COPY_SRC) {
            config.usage |= wgpu::TextureUsages::COPY_SRC;
        }
        let plain = config.format.remove_srgb_suffix();
        if !matches!(overlay, Overlay::None) && plain != config.format {
            config.view_formats = vec![plain];
        }
        config.present_mode = present_mode(args);
        surface.configure(&ctx.device, &config);
        Ok((config, Self {
            next_read,
            last_peak: 0.0,
            calibration: args.window_hdr.calibration,
            live_controls: matches!(overlay, Overlay::Backdrop),
        }))
    }

    /// Read on the window thread. Brightness, battery state and moving the
    /// window can all change the available range without resizing the surface.
    pub fn update(&mut self, ctx: &GpuContext, surface: &wgpu::Surface<'_>, renderer: &mut Renderer, ui: Option<&mut eo_ui::Ui>) {
        let Some(next) = &mut self.next_read else { return };
        let now = Instant::now();
        if now >= *next {
            let peak = live_peak(&surface.display_hdr_info(&ctx.adapter));
            if self.last_peak == 0.0 || (self.last_peak > 1.0) != (peak > 1.0) {
                eprintln!("display: current headroom {peak:.2}x SDR white");
            }
            self.last_peak = peak;
            *next = now + Duration::from_millis(250);
        }
        if let Some(ui) = ui {
            if self.live_controls {
                self.calibration = Calibration::from(&ui.settings.player);
            }
            ui.set_hdr_output(self.calibration.peak(self.last_peak), self.calibration.ui_white);
        }
        renderer.look.set_display_calibration(self.calibration.peak(self.last_peak), self.calibration.paper_white);
    }
}

/// CPU readback is only for requested captures. An HDR still retains the
/// exact half-float surface alongside the PNG used for ordinary viewers.
pub struct Frame {
    pub rgba: Vec<u8>,
    linear: Option<Vec<u8>>,
    width: u32,
    height: u32,
}

fn rgb(pixel: &[u8]) -> [f32; 3] {
    std::array::from_fn(|i| {
        let b = u16::from_le_bytes([pixel[i * 2], pixel[i * 2 + 1]]);
        eo_farshore::half::f16::from_bits(b).to_f32()
    })
}

pub(crate) fn preview(pixel: &[u8]) -> [u8; 4] {
    // Compress luminance, then reduce chroma toward the same gray only
    // where a channel would exceed the PNG gamut. This keeps bright,
    // saturated reflections from getting darker as their energy rises.
    let c = rgb(pixel);
    let y = 0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2];
    let mapped = eo_ui::contrast::preview_luminance(y);
    let gain = if y > 0.75 { mapped / y } else { 1.0 };
    let top = c[0].max(c[1]).max(c[2]);
    let chroma = if top * gain > 1.0 { (1.0 - mapped) / (top - y) } else { gain };
    let [r, g, b] = c.map(|v| {
        let linear = mapped + (v - y) * chroma;
        (eo_data::roof_colours::linear_to_srgb(linear) * 255.0).round() as u8
    });
    [r, g, b, 255]
}

impl Frame {
    pub fn read(ctx: &GpuContext, color: &wgpu::Texture) -> anyhow::Result<Self> {
        use wgpu::TextureFormat as F;
        let (w, h) = (color.width(), color.height());
        let (stride, bgra) = match color.format() {
            HDR_FORMAT => (8, false),
            F::Rgba8UnormSrgb | F::Rgba8Unorm => (4, false),
            F::Bgra8UnormSrgb | F::Bgra8Unorm => (4, true),
            other => anyhow::bail!("unsupported capture format {other:?}"),
        };
        let pitch = w * stride;
        let row = pitch.div_ceil(wgpu::COPY_BYTES_PER_ROW_ALIGNMENT) * wgpu::COPY_BYTES_PER_ROW_ALIGNMENT;
        let buf = ctx.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("capture"),
            size: row as u64 * h as u64,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mut enc = ctx.device.create_command_encoder(&Default::default());
        enc.copy_texture_to_buffer(
            color.as_image_copy(),
            wgpu::TexelCopyBufferInfo { buffer: &buf, layout: wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(row), rows_per_image: Some(h) } },
            wgpu::Extent3d { width: w, height: h, depth_or_array_layers: 1 },
        );
        eo_render::pace::submit(&ctx.queue, [enc.finish()]);
        let mut bytes = eo_render::read_mapped(ctx, &buf)?;
        if row != pitch {
            for y in 1..h as usize {
                let start = y * row as usize;
                bytes.copy_within(start..start + pitch as usize, y * pitch as usize);
            }
            bytes.truncate((pitch * h) as usize);
        }
        if bgra {
            bytes.chunks_exact_mut(4).for_each(|p| p.swap(0, 2));
        }
        let (rgba, linear) = if color.format() == HDR_FORMAT {
            (bytes.chunks_exact(8).flat_map(preview).collect(), Some(bytes))
        } else {
            (bytes, None)
        };
        Ok(Self { rgba, linear, width: w, height: h })
    }

    pub fn write(&self, path: &std::path::Path) -> anyhow::Result<()> {
        // The play window can save its frame before it writes the counters
        // that normally create the output directory.
        if let Some(dir) = path.parent() {
            std::fs::create_dir_all(dir)?;
        }
        crate::bench::write_png(path, self.width, self.height, &self.rgba)?;
        if let Some(bytes) = &self.linear {
            let file = std::fs::File::create(path.with_extension("pfm"))?;
            write_pfm(std::io::BufWriter::new(file), self.width, self.height, bytes)?;
        }
        Ok(())
    }
}

// Portable float map: rows run bottom to top, negative scale denotes
// little-endian RGB floats. One is reference white, with no preview curve.
fn write_pfm(mut out: impl std::io::Write, w: u32, h: u32, pixels: &[u8]) -> std::io::Result<()> {
    write!(out, "PF\n{w} {h}\n-1.0\n")?;
    for row in pixels.rchunks_exact(w as usize * 8) {
        for pixel in row.chunks_exact(8) {
            for channel in rgb(pixel) {
                out.write_all(&channel.to_le_bytes())?;
            }
        }
    }
    out.flush()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hdr_is_opt_in_and_last_switch_wins_in_all_window_modes() {
        for (flags, expected) in [
            ("", false),
            ("--hdr", true),
            ("--hdr --no-hdr", false),
            ("--no-hdr --hdr", true),
        ] {
            let args = |prefix: &str| {
                format!("{prefix} {flags}").split_whitespace().map(str::to_string).collect::<Vec<_>>()
            };
            assert_eq!(crate::parse_args_from(&args("--bench")).unwrap().hdr, expected);
            assert_eq!(crate::parse_args_from(&args("--play-look --bench")).unwrap().hdr, expected);
            assert_eq!(crate::play::parse_args(&args("--play")).unwrap().hdr, expected);
            assert_eq!(crate::net::parse_args_for_test(&args("--connect local")).unwrap().hdr, expected);
            assert_eq!(crate::ui::parse_args(&args("--ui")).unwrap().hdr, expected);
        }
    }

    #[test]
    fn hdr_player_preference_uses_the_window_only_and_explicit_flags_win() {
        let mut s = eo_ui::settings::Settings::default();
        for (mode, flags, force, auto) in [
            ("auto", "", false, true),
            ("off", "", false, false),
            ("on", "", true, false),
            ("on", "--hdr --no-hdr", false, false),
            ("off", "--no-hdr --hdr", true, false),
            ("auto", "--no-hdr", false, false),
        ] {
            s.player.hdr_mode = mode.into();
            let raw: Vec<_> = format!("--play {flags}").split_whitespace().map(str::to_owned).collect();
            let mut args = crate::play::parse_args(&raw).unwrap();
            crate::ui::apply_play_settings(&s, &raw, &mut args);
            assert_eq!((args.hdr, args.window_hdr.auto), (force, auto), "{mode}, {flags}");
        }
        let bench = crate::parse_args_from(&["--bench".into()]).unwrap();
        assert!(!bench.hdr && !bench.window_hdr.auto);
    }

    #[test]
    fn hdr_auto_cannot_invent_headroom_from_a_panel_rating_or_an_invalid_reading() {
        let info = |current, potential| wgpu::DisplayHdrInfo {
            headroom: Some(wgpu::DisplayHeadroom { current, potential, ..Default::default() }),
            ..Default::default()
        };
        for point in [None, Some(f32::NAN), Some(1.0), Some(f32::INFINITY)] {
            let sdr = info(point, point);
            assert!(!hdr_panel(&sdr));
            assert_eq!(live_peak(&sdr), 1.0);
            let warming = info(point, Some(4.0));
            assert!(hdr_panel(&warming));
            assert_eq!(live_peak(&warming), 1.0);
        }
        let hdr = info(Some(2.0), None);
        assert!(hdr_panel(&hdr));
        assert_eq!(live_peak(&hdr), 2.0);
        let mut settings = eo_ui::settings::PlayerSettings::default();
        settings.hdr_peak = 3.0;
        settings.hdr_paper_white = 1.25;
        settings.hdr_ui_brightness = 0.75;
        let c = Calibration::from(&settings);
        assert_eq!((c.peak(2.0), c.peak(4.0), c.paper_white, c.ui_white), (2.0, 3.0, 1.25, 0.75));
        assert_eq!(Calibration::default().peak(5.0), 5.0);
    }

    #[test]
    fn hdr_requires_a_supported_format_and_transfer_pair() {
        use wgpu::{SurfaceColorSpaces as Spaces, SurfaceFormatCapabilities as Pair, TextureFormat as Format};
        let mut caps = wgpu::SurfaceCapabilities::default();
        caps.formats.push(Format::Bgra8UnormSrgb);
        caps.format_capabilities.push(Pair { format: HDR_FORMAT, color_spaces: Spaces::SRGB });
        caps.format_capabilities.push(Pair { format: Format::Rgb10a2Unorm, color_spaces: Spaces::BT2100_PQ });
        assert!(!supports_hdr(&caps));
        caps.format_capabilities.push(Pair { format: HDR_FORMAT, color_spaces: Spaces::EXTENDED_SRGB_LINEAR });
        assert!(supports_hdr(&caps));
        assert_eq!(capture_format(false), Format::Rgba8UnormSrgb);
        assert!(ui_views(capture_format(true)).is_empty());
    }

    #[test]
    fn hdr_play_frame_creates_its_capture_folder_on_first_use() {
        let dir = std::env::temp_dir().join(format!("eo-hdr-frame-{}", std::process::id()));
        let png = dir.join("play-frame.png");
        let frame = Frame { width: 1, height: 1, rgba: vec![0, 0, 0, 255], linear: Some(vec![0; 8]) };
        frame.write(&png).unwrap();
        assert!(png.is_file() && png.with_extension("pfm").is_file());
        std::fs::remove_file(png.with_extension("pfm")).unwrap();
        std::fs::remove_file(png).unwrap();
        std::fs::remove_dir(dir).unwrap();
    }

    #[test]
    fn hdr_preview_keeps_the_sunlit_reflection_brighter_than_the_sky() {
        // Linear samples from the waterfront shot. Scaling by the strongest
        // channel makes the redder reflection darker than the surrounding sky.
        let luminance = |c: [f32; 3]| {
            let pixel: Vec<u8> = c.into_iter()
                .flat_map(|v| eo_farshore::half::f16::from_f32(v).to_bits().to_le_bytes())
                .collect();
            let [r, g, b, _] = preview(&pixel);
            let [r, g, b] = eo_data::roof_colours::rgb8_linear([r, g, b]);
            0.2126 * r + 0.7152 * g + 0.0722 * b
        };
        let sky = luminance([2.193, 1.096, 0.315]);
        let reflection = luminance([3.277, 1.283, 0.729]);
        assert!(sky > 0.75 && reflection > sky, "sky {sky}, reflection {reflection}");
        assert!((luminance([0.18; 3]) - 0.18).abs() < 0.003);
    }

    #[test]
    fn hdr_float_capture_retains_highlights_and_writes_bottom_row_first() {
        let pixels: Vec<u8> = [0.0, 0.5, 1.0, 1.0, 3.5, 2.0, 1.0, 1.0].into_iter()
            .flat_map(|v| eo_farshore::half::f16::from_f32(v).to_bits().to_le_bytes())
            .collect();
        let mut out = Vec::new();
        write_pfm(&mut out, 1, 2, &pixels).unwrap();
        let raw = out.strip_prefix(b"PF\n1 2\n-1.0\n").unwrap();
        let values: Vec<_> = raw.chunks_exact(4).map(|v| f32::from_le_bytes(v.try_into().unwrap())).collect();
        assert_eq!(values, [3.5, 2.0, 1.0, 0.0, 0.5, 1.0]);
        let [r, g, b, a] = preview(&pixels[8..]);
        assert!(r > g && g > b && b > 0 && a == 255);
    }
}
