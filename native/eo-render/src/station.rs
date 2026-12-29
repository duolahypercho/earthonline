//! (`--subway-art`, eo-app station.rs) The station's surfaces drawn from the CC0 sets (cc0.rs
//! `STATION_SETS` and the shared sets) under its baked light: each textured material's recipe
//! as the Blender look-dev draws it (build_embarcadero.py `--texture-spec`: the scan, its
//! repeat, the mean albedo, the tiles' tone, shift and joints, the roughness, the normal),
//! resolved to its CC0 layer and material index, and compiled into the city's shaders as
//! `st_tex` (draw.wgsl `st_textured`; `// sf:STATION`, out of every shader without it).

use std::sync::Mutex;

/// One textured station material, resolved.
#[derive(Clone, Debug, PartialEq)]
pub struct StationTexture {
    /// Its index in the material table.
    pub material: u32,
    /// Its CC0 material layer (cc0.rs `layer_of`).
    pub layer: u32,
    /// One repeat of the scan (m).
    pub repeat_m: f32,
    /// The mean linear albedo the look-dev drew it at: the scan scaled to it.
    pub albedo: [f32; 3],
    /// 0-1: the scan pulled toward its mean.
    pub flatten: f32,
    /// The scan's saturation (1: its own).
    pub saturation: f32,
    /// Each tile (u, v m) its own tone between `low` and 1: [u, v, low]; u 0 none.
    pub tile_tone: [f32; 3],
    /// Each tile (u, v m) its own patch of the scan; u 0 none.
    pub tile_shift: [f32; 2],
    /// Joints: [tile u m, tile v m, width m]; width 0 none.
    pub joints: [f32; 3],
    pub joint_colour: [f32; 3],
    /// Roughness: base + gain x the scan's map (gain 0: base alone).
    pub rough_base: f32,
    pub rough_gain: f32,
    /// The scan's normal strength (0: the surface's own normal).
    pub normal: f32,
}

/// The station's architectural layout constants (from `eo_landmarks::subway_deck::build`),
/// compiled into `// sf:STATION+` WGSL constants (`ST_AXIS`, `ST_ORIGIN`, `ST_HALF_W`,
/// `ST_LEVEL_Y`, `ST_CEIL_Y`, `ST_TRACKBED_Y`) so floor-contact AO, ceiling trough
/// reflections, walkway scuff tracks, and lower-wall weathering match the true 1:1 levels.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct StationLayout {
    /// Unit vector along the station box in plan (x, z).
    pub axis: [f32; 2],
    /// Plan anchor at `(u_min, v_mid)` of the station box outline (x, z), world metres.
    pub origin: [f32; 2],
    /// Half-width of the station box across `axis`, metres: `[concourse, platform]`.
    pub half_w: [f32; 2],
    /// Walking floor heights (world y, metres) for concourse (-1), Muni (-2), BART (-3).
    pub level_y: [f32; 3],
    /// Ceiling / dropped concourse soffit heights (world y, metres) for (-1), (-2), (-3).
    pub ceil_y: [f32; 3],
    /// Trackbed heights (world y, metres) for Muni (-2), BART (-3).
    pub trackbed_y: [f32; 2],
    /// The platform decks across the box from its centre line, `[lo, hi]` for Muni (-2) and BART (-3).
    pub deck: [[f32; 2]; 2],
    /// The openings in the ceilings of Muni (-2) and BART (-3), `[along lo, along hi, across lo, across hi]`
    /// from `origin`; a box with no size is unused.
    pub open: [[[f32; 4]; OPENINGS]; 2],
}

/// The most ceiling openings a platform storey holds.
pub const OPENINGS: usize = 16;

/// An opening's edge takes the walls that stand on it, m.
const OPEN_EDGE_M: f32 = 0.3;

/// A platform's floor reaches this far past its boarding edge, m.
const DECK_LIP_M: f32 = 0.05;

impl StationLayout {
    /// The ceiling over a point: its storey's, or the one above where its storey is open there. The shader's
    /// `st_ceil_at` is this rule.
    pub fn ceil_at(&self, y: f32, along: f32, across: f32) -> f32 {
        if y >= self.level_y[0] - 0.35 {
            return self.ceil_y[0];
        }
        let i = usize::from(y < self.trackbed_y[0] - 0.5);
        let open = self.open[i].iter().any(|o| {
            o[1] > o[0] && along >= o[0] - OPEN_EDGE_M && along <= o[1] + OPEN_EDGE_M && across >= o[2] - OPEN_EDGE_M && across <= o[3] + OPEN_EDGE_M
        });
        self.ceil_y[if open { i } else { i + 1 }]
    }

    /// The floors under a point at height `y`, `across` metres off the centre line: how far over the nearest
    /// deck and the nearest track bed it stands (99 where there is none). A platform is a floor only where its
    /// deck is; past its edges the track bed is. The shader's `st_floor_dy` is this rule.
    pub fn floor_dy(&self, y: f32, across: f32) -> [f32; 2] {
        let over = |dy: &mut f32, d: f32| {
            if d >= -0.04 {
                *dy = dy.min(d.max(0.0));
            }
        };
        let (mut floor, mut bed) = (99.0f32, 99.0f32);
        over(&mut floor, y - self.level_y[0]);
        for (i, e) in self.deck.iter().enumerate() {
            if across >= e[0] - DECK_LIP_M && across <= e[1] + DECK_LIP_M {
                over(&mut floor, y - self.level_y[i + 1]);
            }
            over(&mut bed, y - self.trackbed_y[i]);
        }
        [floor, bed]
    }
}

impl Default for StationLayout {
    fn default() -> Self {
        Self {
            axis: [1.0, 0.0],
            origin: [0.0, 0.0],
            half_w: [13.57, 7.62],
            // 1:1 Embarcadero fallback heights (overridden dynamically by Station::load from subway_deck::build).
            level_y: [-3.957, -9.240, -14.498],
            ceil_y: [0.193, -4.857, -10.138],
            trackbed_y: [-10.304, -15.689],
            deck: [[-5.58, 4.92], [-5.58, 4.42]],
            open: [[[0.0; 4]; OPENINGS]; 2],
        }
    }
}

/// Optional per-material shading overrides from `embarcadero-station.textures.json`
/// (`#[serde(default)]` fields), kept separate from [`StationTexture`] so its struct
/// literal remains compatible across crates.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct StationTextureExtra {
    pub material: u32,
    /// Optional metalness override (< 0.0 preserves the GLB material's own metalness).
    pub metalness: f32,
    /// Physical grout bevel normal & crevice AO strength (default 1.0 when joints are set).
    pub grout_depth: f32,
    /// Matte roughness inside tile/panel grout joints (default 0.92).
    pub grout_rough: f32,
    /// Scanned CC0 AO + height-cavity weight (default 0.65).
    pub ao: f32,
    /// Foot-traffic / wear roughness modulation (< 0.0: automatic on walkable floors).
    pub rough_scuff: f32,
}

impl StationTextureExtra {
    pub const DEFAULT: Self = Self {
        material: 0,
        metalness: -1.0,
        grout_depth: 1.0,
        grout_rough: 0.92,
        ao: 0.65,
        rough_scuff: -1.0,
    };
}

/// Sign/poster GPU array dimensions (power-of-2 on both axes for exact hardware mipmaps):
/// - Portrait 2:3 slices (`1024x1536`) upload upright (`rot90 = false`).
/// - Landscape 4:1 slices (`2048x512`) upload transposed (`rot90 = true`), keeping full 2048 px
///   horizontal sharpness across BART/Muni wayfinding & LED dot-matrix text with zero mip bleed.
pub const SIGN_TEX_W: u32 = 1024;
pub const SIGN_TEX_H: u32 = 2048;

/// The luminance (cd/m2) a sign of each kind is lit to: a backlit poster, a hanging
/// wayfinding box, an LED board; an enamel plate has no light.
pub fn sign_nits(kind: SignKind) -> f32 {
    match kind {
        SignKind::Poster => 250.0,
        SignKind::Wayfinding => 300.0,
        SignKind::Led => 450.0,
        SignKind::Plaque => 0.0,
    }
}

/// Shading category of a UV0-mapped station sign or backlit ad poster (matches draw.wgsl `ST_SIGN_*`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u32)]
pub enum SignKind {
    /// Backlit transit ad lightbox (acrylic glazing + subtle internal fluorescent diffuser falloff).
    Poster = 0,
    /// Backlit polycarbonate BART / Muni hanging wayfinding sign.
    Wayfinding = 1,
    /// Smoked-acrylic overhead dot-matrix LED train arrival display.
    Led = 2,
    /// Ambient-lit architectural enamel/aluminum graphic plate (Emergency Call Box).
    Plaque = 3,
}

impl SignKind {
    pub fn default_emissive(self) -> f32 {
        match self {
            Self::Poster => 0.52,
            Self::Wayfinding => 0.65,
            Self::Led => 2.10,
            Self::Plaque => 0.0,
        }
    }
}

/// One decoded sign or backlit poster image ready to upload into the station's `st_signs` texture array.
#[derive(Clone, Debug)]
pub struct StationSignSlice {
    /// Material index in `MaterialTable` that renders this sign/poster.
    pub material: u32,
    /// Shading model (`Poster`, `Wayfinding`, `Led`, `Plaque`).
    pub kind: SignKind,
    /// Emissive radiance multiplier.
    pub emissive: f32,
    /// Source PNG dimensions (pixels).
    pub width: u32,
    pub height: u32,
    /// Raw sRGB RGBA8 pixels, top-left origin (`width * height * 4` bytes).
    pub rgba: Vec<u8>,
}

impl StationSignSlice {
    /// Landscape signs (`width > height`) upload transposed into `1024x2048` so their wide text
    /// axis gets the full 2048 px dimension without horizontal downsampling.
    pub fn rot90(&self) -> bool {
        self.width > self.height
    }
}

struct Table {
    /// The station's axis in plan (x, z), a unit vector: its textures run along it, across it and up.
    axis: [f32; 2],
    textures: Vec<StationTexture>,
}

#[derive(Default)]
struct State {
    table: Option<Table>,
    layout: Option<StationLayout>,
    extras: Vec<StationTextureExtra>,
    signs: Vec<StationSignSlice>,
}

static STATE: Mutex<State> = Mutex::new(State { table: None, layout: None, extras: Vec::new(), signs: Vec::new() });

/// Set the station's textures (eo-app, with the station's art loaded): before the city's shaders are made.
pub fn set_textures(axis: [f32; 2], textures: Vec<StationTexture>) {
    STATE.lock().unwrap().table = Some(Table { axis, textures });
}

/// Clear any previously registered station textures and extras (e.g. `--no-station-textures`).
pub fn clear_textures() {
    let mut s = STATE.lock().unwrap();
    s.table = None;
    s.extras.clear();
}

/// Register the station's high-resolution UV0 sign & backlit poster slices (`eo-app` `Station::load`,
/// before shaders compile and GPU resources are uploaded).
pub fn set_signs(signs: Vec<StationSignSlice>) {
    STATE.lock().unwrap().signs = signs;
}

/// Clear any previously registered station sign slices (e.g. `--no-station-textures`).
pub fn clear_signs() {
    STATE.lock().unwrap().signs.clear();
}

/// Set the station's architectural layout constants (eo-app `Station::load`, before shaders compile).
pub fn set_layout(layout: StationLayout) {
    STATE.lock().unwrap().layout = Some(layout);
}

/// Set optional per-material recipe overrides resolved alongside [`set_textures`].
pub fn set_extras(extras: Vec<StationTextureExtra>) {
    STATE.lock().unwrap().extras = extras;
}

fn srgb_to_lin_lut() -> [f32; 256] {
    let mut lut = [0.0f32; 256];
    for (i, slot) in lut.iter_mut().enumerate() {
        let s = i as f32 / 255.0;
        *slot = if s <= 0.04045 { s / 12.92 } else { ((s + 0.055) / 1.055).powf(2.4) };
    }
    lut
}

fn lin_to_srgb_lut() -> [u8; 4096] {
    let mut lut = [0u8; 4096];
    for (i, slot) in lut.iter_mut().enumerate() {
        let l = i as f32 / 4095.0;
        let s = if l <= 0.003_130_8 { l * 12.92 } else { 1.055 * l.powf(1.0 / 2.4) - 0.055 };
        *slot = (s.clamp(0.0, 1.0) * 255.0).round() as u8;
    }
    lut
}

#[inline]
fn encode_srgb(l: f32, lut: &[u8; 4096]) -> u8 {
    lut[(l.clamp(0.0, 1.0) * 4095.0).round() as usize]
}

/// Resample one sign slice into `(dst_w, dst_h)` in linear light (transposing landscape images when
/// `rot90` is true so `uv_tex = uv.yx` samples upright) and build its full power-of-2 mip chain.
fn build_sign_mips(slice: &StationSignSlice, dst_w: u32, dst_h: u32, s2l: &[f32; 256], l2s: &[u8; 4096]) -> Vec<(u32, u32, Vec<u8>)> {
    let sw = slice.width.max(1) as usize;
    let sh = slice.height.max(1) as usize;
    let dw = dst_w as usize;
    let dh = dst_h as usize;
    let rot90 = slice.rot90();
    let src = &slice.rgba;
    // Decode source once to linear RGBA f32 so bilinear resampling is physically accurate on sRGB text & LEDs.
    let mut src_lin = vec![[0.0f32; 4]; sw * sh];
    for (i, px) in src.chunks_exact(4).take(sw * sh).enumerate() {
        src_lin[i] = [s2l[px[0] as usize], s2l[px[1] as usize], s2l[px[2] as usize], px[3] as f32 / 255.0];
    }
    let mut cur_lin = vec![[0.0f32; 4]; dw * dh];
    let mut mip0 = vec![0u8; dw * dh * 4];
    for dy in 0..dh {
        for dx in 0..dw {
            // Portrait: (u, v) = ((dx+0.5)/dw, (dy+0.5)/dh).
            // Landscape rot90: transpose so u_src runs along dy (2048 px) and v_src runs along dx (1024 px);
            // WGSL samples with uv_tex = uv.yx.
            let (u, v) = if rot90 {
                ((dy as f32 + 0.5) / dh as f32, (dx as f32 + 0.5) / dw as f32)
            } else {
                ((dx as f32 + 0.5) / dw as f32, (dy as f32 + 0.5) / dh as f32)
            };
            let fx = (u * sw as f32 - 0.5).clamp(0.0, (sw - 1) as f32);
            let fy = (v * sh as f32 - 0.5).clamp(0.0, (sh - 1) as f32);
            let x0 = fx.floor() as usize;
            let y0 = fy.floor() as usize;
            let x1 = (x0 + 1).min(sw - 1);
            let y1 = (y0 + 1).min(sh - 1);
            let tx = fx - x0 as f32;
            let ty = fy - y0 as f32;
            let p00 = src_lin[y0 * sw + x0];
            let p10 = src_lin[y0 * sw + x1];
            let p01 = src_lin[y1 * sw + x0];
            let p11 = src_lin[y1 * sw + x1];
            let mut out = [0.0f32; 4];
            for c in 0..4 {
                let top = p00[c] + (p10[c] - p00[c]) * tx;
                let bot = p01[c] + (p11[c] - p01[c]) * tx;
                out[c] = top + (bot - top) * ty;
            }
            let idx = dy * dw + dx;
            cur_lin[idx] = out;
            let o = idx * 4;
            mip0[o] = encode_srgb(out[0], l2s);
            mip0[o + 1] = encode_srgb(out[1], l2s);
            mip0[o + 2] = encode_srgb(out[2], l2s);
            mip0[o + 3] = (out[3].clamp(0.0, 1.0) * 255.0).round() as u8;
        }
    }
    let mip_count = dst_w.max(dst_h).ilog2() + 1;
    let mut mips = Vec::with_capacity(mip_count as usize);
    mips.push((dst_w, dst_h, mip0));
    let (mut cw, mut ch) = (dw, dh);
    for _ in 1..mip_count {
        let nw = (cw / 2).max(1);
        let nh = (ch / 2).max(1);
        let mut next_lin = vec![[0.0f32; 4]; nw * nh];
        let mut bytes = vec![0u8; nw * nh * 4];
        for y in 0..nh {
            let sy0 = (y * 2).min(ch - 1);
            let sy1 = (y * 2 + 1).min(ch - 1);
            for x in 0..nw {
                let sx0 = (x * 2).min(cw - 1);
                let sx1 = (x * 2 + 1).min(cw - 1);
                let a = cur_lin[sy0 * cw + sx0];
                let b = cur_lin[sy0 * cw + sx1];
                let c = cur_lin[sy1 * cw + sx0];
                let d = cur_lin[sy1 * cw + sx1];
                let mut avg = [0.0f32; 4];
                for k in 0..4 {
                    avg[k] = 0.25 * (a[k] + b[k] + c[k] + d[k]);
                }
                let i = y * nw + x;
                next_lin[i] = avg;
                let o = i * 4;
                bytes[o] = encode_srgb(avg[0], l2s);
                bytes[o + 1] = encode_srgb(avg[1], l2s);
                bytes[o + 2] = encode_srgb(avg[2], l2s);
                bytes[o + 3] = (avg[3].clamp(0.0, 1.0) * 255.0).round() as u8;
            }
        }
        mips.push((nw as u32, nh as u32, bytes));
        cur_lin = next_lin;
        cw = nw;
        ch = nh;
    }
    mips
}

/// Upload the registered station sign/poster slices into a dedicated `Rgba8UnormSrgb` 2D texture array
/// (`@group(0) @binding(41)` `st_signs`). When no slices are registered (e.g. `--no-station-textures`
/// or before sign PNGs exist), returns a 1x1x1 stand-in `D2Array` texture (0 counted bytes).
pub fn upload_signs(ctx: &crate::GpuContext) -> (wgpu::Texture, wgpu::TextureView, u64) {
    let slices = STATE.lock().unwrap().signs.clone();
    let d = &ctx.device;
    if slices.is_empty() {
        let size = wgpu::Extent3d { width: 1, height: 1, depth_or_array_layers: 1 };
        let tex = d.create_texture(&wgpu::TextureDescriptor {
            label: Some("station-signs-empty"),
            size,
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8UnormSrgb,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });
        ctx.queue.write_texture(
            tex.as_image_copy(),
            &[0u8, 0, 0, 255],
            wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(4), rows_per_image: Some(1) },
            size,
        );
        let view = tex.create_view(&wgpu::TextureViewDescriptor {
            dimension: Some(wgpu::TextureViewDimension::D2Array),
            ..Default::default()
        });
        return (tex, view, 0);
    }
    let (w, h) = (SIGN_TEX_W, SIGN_TEX_H);
    let mip_count = w.max(h).ilog2() + 1;
    let layers = slices.len() as u32;
    let s2l = srgb_to_lin_lut();
    let l2s = lin_to_srgb_lut();
    let cooked: Vec<Vec<(u32, u32, Vec<u8>)>> = std::thread::scope(|sc| {
        let handles: Vec<_> = slices
            .iter()
            .map(|sl| sc.spawn(|| build_sign_mips(sl, w, h, &s2l, &l2s)))
            .collect();
        handles.into_iter().map(|h| h.join().unwrap()).collect()
    });
    let tex = d.create_texture(&wgpu::TextureDescriptor {
        label: Some("station-signs"),
        size: wgpu::Extent3d { width: w, height: h, depth_or_array_layers: layers },
        mip_level_count: mip_count,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rgba8UnormSrgb,
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
        view_formats: &[],
    });
    let mut total_bytes = 0u64;
    for (layer, mips) in cooked.iter().enumerate() {
        for (mip_level, (mw, mh, data)) in mips.iter().enumerate() {
            total_bytes += data.len() as u64;
            ctx.queue.write_texture(
                wgpu::TexelCopyTextureInfo {
                    texture: &tex,
                    mip_level: mip_level as u32,
                    origin: wgpu::Origin3d { x: 0, y: 0, z: layer as u32 },
                    aspect: wgpu::TextureAspect::All,
                },
                data,
                wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(mw * 4),
                    rows_per_image: Some(*mh),
                },
                wgpu::Extent3d { width: *mw, height: *mh, depth_or_array_layers: 1 },
            );
        }
    }
    let view = tex.create_view(&wgpu::TextureViewDescriptor {
        dimension: Some(wgpu::TextureViewDimension::D2Array),
        ..Default::default()
    });
    (tex, view, total_bytes)
}

fn f(v: f32) -> String {
    format!("{v:.6}")
}

fn v2(v: [f32; 2]) -> String {
    format!("vec2<f32>({}, {})", f(v[0]), f(v[1]))
}

fn v3(v: [f32; 3]) -> String {
    format!("vec3<f32>({}, {}, {})", f(v[0]), f(v[1]), f(v[2]))
}

fn v4(v: [f32; 4]) -> String {
    format!("vec4<f32>({}, {}, {}, {})", f(v[0]), f(v[1]), f(v[2]), f(v[3]))
}

fn format_wgsl(state: &State) -> String {
    let layout = state.layout.unwrap_or_default();
    let (axis, textures) = state.table.as_ref().map_or((layout.axis, &[][..]), |t| (t.axis, &t.textures[..]));
    let extras = &state.extras;
    let signs = &state.signs;
    let mut s = String::from("\n// sf:STATION+\n// generated by station.rs: the station's layout, textured materials & UV0 sign slices\n");
    s += &format!("const ST_AXIS: vec2<f32> = {};\n", v2(axis));
    s += &format!("const ST_WEAR: bool = {};\n", crate::surface_wear::station_wear());
    s += &format!("const ST_ORIGIN: vec2<f32> = {};\n", v2(layout.origin));
    s += &format!("const ST_HALF_W: vec2<f32> = {};\n", v2(layout.half_w));
    s += &format!("const ST_LEVEL_Y: vec3<f32> = {};\n", v3(layout.level_y));
    s += &format!("const ST_CEIL_Y: vec3<f32> = {};\n", v3(layout.ceil_y));
    s += &format!("const ST_TRACKBED_Y: vec2<f32> = {};\n", v2(layout.trackbed_y));
    let [muni, bart] = layout.deck;
    s += &format!("const ST_DECK: vec4<f32> = vec4<f32>({:.6}, {:.6}, {:.6}, {:.6});\n", muni[0], muni[1], bart[0], bart[1]);
    s += &format!("const ST_DECK_LIP: f32 = {DECK_LIP_M:.6};\n");
    for (i, boxes) in layout.open.iter().enumerate() {
        s += &format!("fn st_open_{i}(along: f32, across: f32) -> bool {{\n    return false");
        for o in boxes.iter().filter(|o| o[1] > o[0]) {
            let e = OPEN_EDGE_M;
            s += &format!("\n        || (along >= {:.3} && along <= {:.3} && across >= {:.3} && across <= {:.3})", o[0] - e, o[1] + e, o[2] - e, o[3] + e);
        }
        s += ";\n}\n";
    }
    s += "struct StTex {\n    layer: i32,\n    inv_m: f32,\n    albedo: vec3<f32>,\n    flatten: f32,\n    saturation: f32,\n    tone: vec3<f32>,\n    shift: vec2<f32>,\n    joints: vec3<f32>,\n    joint_colour: vec3<f32>,\n    rough: vec2<f32>,\n    normal: f32,\n    extra0: vec4<f32>,\n    rough_scuff: f32,\n}\n";
    let lit = |x: &StationTexture| {
        let ex = extras.iter().find(|e| e.material == x.material).copied().unwrap_or(StationTextureExtra::DEFAULT);
        format!(
            "StTex({}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {})",
            x.layer as i32,
            f(1.0 / x.repeat_m.max(1e-3)),
            v3(x.albedo),
            f(x.flatten),
            f(x.saturation),
            v3(x.tile_tone),
            v2(x.tile_shift),
            v3(x.joints),
            v3(x.joint_colour),
            v2([x.rough_base, x.rough_gain]),
            f(x.normal),
            v4([ex.metalness, ex.grout_depth, ex.grout_rough, ex.ao]),
            f(ex.rough_scuff),
        )
    };
    s += "fn st_tex(mi: u32) -> StTex {\n    switch mi {\n";
    for x in textures {
        s += &format!("        case {}u: {{ return {}; }}\n", x.material, lit(x));
    }
    s += "        default: { return StTex(-1, 1.0, vec3<f32>(0.0), 0.0, 1.0, vec3<f32>(0.0), vec2<f32>(0.0), vec3<f32>(0.0), vec3<f32>(0.0), vec2<f32>(0.5, 0.0), 0.0, vec4<f32>(-1.0, 1.0, 0.92, 0.65), -1.0); }\n    }\n}\n";
    s += "struct StSign {\n    slice: i32,\n    kind: u32,\n    rot90: u32,\n    emissive: f32,\n}\n";
    s += "fn st_sign(mi: u32) -> StSign {\n    switch mi {\n";
    for (idx, sg) in signs.iter().enumerate() {
        s += &format!(
            "        case {}u: {{ return StSign({}, {}u, {}u, {}); }}\n",
            sg.material,
            idx as i32,
            sg.kind as u32,
            u32::from(sg.rot90()),
            f(sg.emissive),
        );
    }
    s += "        default: { return StSign(-1, 0u, 0u, 0.0); }\n    }\n}\n// sf:end\n";
    s
}

/// The station's layout constants, texture table, and UV0 sign lookup table as WGSL, inside
/// `// sf:STATION` markers (so `sf_select` drops it with the station off).
pub fn wgsl() -> String {
    format_wgsl(&STATE.lock().unwrap())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A painted floor shade needs a floor: over the shipped station's vertical walls, wherever the rule
    /// shades a point as standing on a deck, a level surface is in front of the wall at that height.
    #[test]
    fn floor_shade_on_a_wall_has_a_floor_under_it() {
        let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../public/assets/stations/embarcadero/embarcadero-station.glb");
        let (model, _) = eo_assets::glb::cook_glb_with_colors(&std::fs::read(path).unwrap()).unwrap();
        // the station art's own frame: the deck of `subway_deck::build` before the street's datum drop
        let layout = StationLayout {
            axis: [-0.710_185_4, 0.704_014_7],
            origin: [2065.095, -1726.329],
            level_y: [-3.264, -8.547, -13.805],
            trackbed_y: [-9.607, -14.995],
            ..StationLayout::default()
        };
        let anywhere = StationLayout { deck: [[-1e9, 1e9]; 2], ..layout };
        let across = [-layout.axis[1], layout.axis[0]];
        let sub = |a: [f32; 3], b: [f32; 3]| [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
        let mut level: std::collections::HashMap<(i32, i32), Vec<[[f32; 3]; 3]>> = Default::default();
        let mut walls = vec![];
        for t in model.indices.chunks_exact(3) {
            let v = [0, 1, 2].map(|k| model.positions[t[k] as usize]);
            let (e, f) = (sub(v[1], v[0]), sub(v[2], v[0]));
            let n = [e[1] * f[2] - e[2] * f[1], e[2] * f[0] - e[0] * f[2], e[0] * f[1] - e[1] * f[0]];
            let len = (n[0] * n[0] + n[1] * n[1] + n[2] * n[2]).sqrt();
            if len < 1e-8 {
                continue;
            }
            if (n[1] / len).abs() > 0.7 {
                let lo = |k: usize| v.iter().fold(f32::MAX, |m, p| m.min(p[k]));
                let hi = |k: usize| v.iter().fold(f32::MIN, |m, p| m.max(p[k]));
                for x in lo(0).floor() as i32..=hi(0).floor() as i32 {
                    for z in lo(2).floor() as i32..=hi(2).floor() as i32 {
                        level.entry((x, z)).or_default().push(v);
                    }
                }
            } else if (n[1] / len).abs() < 0.15 && len > 0.02 {
                walls.push((v, [n[0] / len, n[2] / len]));
            }
        }
        let holds = |x: f32, y: f32, z: f32| {
            level.get(&(x.floor() as i32, z.floor() as i32)).is_some_and(|tris| {
                tris.iter().any(|v| {
                    let d = (v[1][2] - v[2][2]) * (v[0][0] - v[2][0]) + (v[2][0] - v[1][0]) * (v[0][2] - v[2][2]);
                    let a = ((v[1][2] - v[2][2]) * (x - v[2][0]) + (v[2][0] - v[1][0]) * (z - v[2][2])) / d;
                    let b = ((v[2][2] - v[0][2]) * (x - v[2][0]) + (v[0][0] - v[2][0]) * (z - v[2][2])) / d;
                    let c = 1.0 - a - b;
                    a >= -0.01 && b >= -0.01 && c >= -0.01 && (a * v[0][1] + b * v[1][1] + c * v[2][1] - y).abs() < 0.12
                })
            })
        };
        // (samples shaded, shaded with nothing there) on the walls past the platform's edges
        let mut count = [[0u32; 2]; 2];
        for (v, n) in &walls {
            for w in [[0.34f32, 0.33, 0.33], [0.8, 0.1, 0.1], [0.1, 0.8, 0.1], [0.1, 0.1, 0.8]] {
                let p: [f32; 3] = std::array::from_fn(|k| w[0] * v[0][k] + w[1] * v[1][k] + w[2] * v[2][k]);
                let at = (p[0] - layout.origin[0]) * across[0] + (p[2] - layout.origin[1]) * across[1];
                if p[1] > layout.level_y[0] - 0.4 || (at > layout.deck[0][0] - 0.3 && at < layout.deck[0][1] + 0.3) {
                    continue;
                }
                for (rule, c) in [anywhere, layout].iter().zip(&mut count) {
                    let [floor, bed] = rule.floor_dy(p[1], at);
                    let dy = floor.min(bed);
                    if dy >= 0.42 {
                        continue;
                    }
                    c[0] += 1;
                    // (the track bed is a slab of the deck, not of the art: past the edges it lies at its own height)
                    let on_bed = bed <= floor;
                    let under = on_bed || [0.05f32, 0.2, 0.35].iter().any(|d| {
                        [-1.0f32, 1.0].iter().any(|side| holds(p[0] + n[0] * d * side, p[1] - dy, p[2] + n[1] * d * side))
                    });
                    c[1] += u32::from(!under);
                }
            }
        }
        let [old, new] = count;
        println!("walls past the platform edges, shaded / with no floor: deck anywhere {old:?}, deck where it is {new:?}");
        assert!(old[1] > 100, "the old rule's band must show: {old:?}");
        assert!(new[1] == 0 && new[0] > 1000, "floor shade over nothing: {new:?} (old {old:?})");
    }

    /// No cove where there is no ceiling: a point under an opening takes the ceiling above, so a wall that
    /// runs up through the void is not shaded at the lower storey's soffit height.
    #[test]
    fn a_void_has_no_ceiling_of_its_own() {
        let mut layout = StationLayout::default();
        layout.open[0][0] = [101.0, 137.5, 0.4, 5.4];
        let [conc, muni, bart] = layout.ceil_y;
        // by the void's edge, just over the platform storey's soffit height
        let y = muni + 0.2;
        assert_eq!(layout.ceil_at(y, 110.0, 5.5), conc);
        assert_eq!(layout.ceil_at(y, 90.0, 5.5), muni);
        assert_eq!(layout.ceil_at(layout.trackbed_y[0] - 1.0, 110.0, 3.0), bart);
        // the old rule shaded it as touching a ceiling (no room left over it)
        assert!(muni - y <= 0.0 && layout.ceil_at(y, 110.0, 3.0) - y > 0.42);
        let s = format_wgsl(&State { table: None, layout: Some(layout), extras: Vec::new(), signs: Vec::new() });
        assert!(s.contains("fn st_open_0") && s.contains("along >= 100.700 && along <= 137.800"), "{s}");
    }

    #[test]
    fn the_table_is_one_case_a_material_inside_its_markers() {
        let x = StationTexture {
            material: 7,
            layer: 34,
            repeat_m: 0.8,
            albedo: [0.42, 0.42, 0.46],
            flatten: 0.35,
            saturation: 1.0,
            tile_tone: [0.6, 0.6, 0.95],
            tile_shift: [0.6, 0.6],
            joints: [0.6, 0.6, 0.0096],
            joint_colour: [0.32, 0.32, 0.31],
            rough_base: 0.12,
            rough_gain: 1.6,
            normal: 1.0,
        };
        let state = State {
            table: Some(Table { axis: [0.7071, -0.7071], textures: vec![x] }),
            layout: Some(StationLayout {
                axis: [0.7071, -0.7071],
                origin: [1950.0, -1620.0],
                half_w: [13.57, 7.62],
                level_y: [-3.96, -9.24, -14.50],
                ceil_y: [-0.36, -4.86, -11.20],
                trackbed_y: [-10.30, -15.69],
                deck: [[-5.5, 4.9], [-5.5, 4.4]],
                open: [[[0.0; 4]; OPENINGS]; 2],
            }),
            extras: vec![StationTextureExtra {
                material: 7,
                metalness: -1.0,
                grout_depth: 1.25,
                grout_rough: 0.94,
                ao: 0.7,
                rough_scuff: 0.08,
            }],
            signs: Vec::new(),
        };
        let s = format_wgsl(&state);
        assert!(s.trim_start().starts_with("// sf:STATION+") && s.trim_end().ends_with("// sf:end"));
        assert_eq!(s.matches("case ").count(), 1);
        assert!(s.contains("case 7u: { return StTex(34, 1.250000,"));
        assert!(s.contains("const ST_LEVEL_Y: vec3<f32> = vec3<f32>(-3.960000, -9.240000, -14.500000);"));
        assert!(s.contains("const ST_CEIL_Y: vec3<f32> = vec3<f32>(-0.360000, -4.860000, -11.200000);"));
        assert!(s.contains("const ST_TRACKBED_Y: vec2<f32> = vec2<f32>(-10.300000, -15.690000);"));
        assert!(s.contains("vec4<f32>(-1.000000, 1.250000, 0.940000, 0.700000), 0.080000)"));
        assert!(s.contains("fn st_sign(mi: u32) -> StSign"));
    }

    #[test]
    fn clear_textures_preserves_dynamic_layout_for_no_station_textures_parity() {
        let state = State {
            table: None,
            layout: Some(StationLayout {
                axis: [0.6, -0.8],
                origin: [1900.0, -1600.0],
                half_w: [13.5, 7.5],
                level_y: [-3.95, -9.23, -14.49],
                ceil_y: [-0.35, -4.85, -11.19],
                trackbed_y: [-10.29, -15.68],
                deck: [[-5.5, 4.9], [-5.5, 4.4]],
                open: [[[0.0; 4]; OPENINGS]; 2],
            }),
            extras: Vec::new(),
            signs: Vec::new(),
        };
        let s = format_wgsl(&state);
        assert_eq!(s.matches("case ").count(), 0);
        assert!(s.contains("const ST_AXIS: vec2<f32> = vec2<f32>(0.600000, -0.800000);"));
        assert!(s.contains("const ST_LEVEL_Y: vec3<f32> = vec3<f32>(-3.950000, -9.230000, -14.490000);"));
    }

    #[test]
    fn sign_slices_emit_rot90_for_landscape_and_build_exact_mips() {
        let portrait = StationSignSlice {
            material: 10,
            kind: SignKind::Poster,
            emissive: 1.35,
            width: 4,
            height: 6,
            rgba: vec![200u8; 4 * 6 * 4],
        };
        // 8x2 landscape sign: left half red, right half blue; top row bright, bottom row dim.
        let mut land_rgba = vec![0u8; 8 * 2 * 4];
        for y in 0..2 {
            for x in 0..8 {
                let o = (y * 8 + x) * 4;
                let k = if y == 0 { 240 } else { 60 };
                land_rgba[o] = if x < 4 { k } else { 0 };
                land_rgba[o + 1] = 0;
                land_rgba[o + 2] = if x >= 4 { k } else { 0 };
                land_rgba[o + 3] = 255;
            }
        }
        let landscape = StationSignSlice {
            material: 11,
            kind: SignKind::Led,
            emissive: 3.2,
            width: 8,
            height: 2,
            rgba: land_rgba,
        };
        assert!(!portrait.rot90());
        assert!(landscape.rot90());
        let state = State { signs: vec![portrait, landscape.clone()], ..State::default() };
        let s = format_wgsl(&state);
        assert!(s.contains("case 10u: { return StSign(0, 0u, 0u, 1.350000); }"));
        assert!(s.contains("case 11u: { return StSign(1, 2u, 1u, 3.200000); }"));
        // Verify rot90 transpose maps uv_tex = uv.yx: top-left (dx=0, dy=0) is bright red,
        // top-right (dx=0, dy=7) is bright blue, bottom-left (dx=3, dy=0) is dim red.
        let s2l = srgb_to_lin_lut();
        let l2s = lin_to_srgb_lut();
        let mips = build_sign_mips(&landscape, 4, 8, &s2l, &l2s);
        assert_eq!(mips.len(), 4); // 4x8, 2x4, 1x2, 1x1
        let (w0, h0, ref px) = mips[0];
        assert_eq!((w0, h0), (4, 8));
        let at = |dx: usize, dy: usize| [px[(dy * 4 + dx) * 4], px[(dy * 4 + dx) * 4 + 2]];
        assert!(at(0, 0)[0] > 200 && at(0, 0)[1] < 20, "top-left should be bright red: {:?}", at(0, 0));
        assert!(at(0, 7)[1] > 200 && at(0, 7)[0] < 20, "top-right should be bright blue: {:?}", at(0, 7));
        assert!(at(3, 0)[0] < 100 && at(3, 0)[0] > 30, "bottom-left should be dim red: {:?}", at(3, 0));
    }

    #[test]
    fn station_with_running_and_static_escalators_validates_in_naga() {
        use crate::look::{CITY_GENERAL, CITY_LANDMARK, ShaderFeatures, city_shader_source, city_shader_source_blend, city_shader_source_class, with_shader_features};
        use wgpu::naga;

        let _held = crate::escalators::TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let validate = |label: &str, src: &str| {
            let m = naga::front::wgsl::parse_str(src).unwrap_or_else(|e| panic!("{label}: {}", e.emit_to_string(src)));
            naga::valid::Validator::new(naga::valid::ValidationFlags::all(), naga::valid::Capabilities::all())
                .validate(&m)
                .unwrap_or_else(|e| panic!("{label}: {}", e.emit_to_string(src)));
        };
        let belt = eo_landmarks::access::Conveyor {
            p: [1950.0, -1620.0],
            u: [0.7071, -0.7071],
            x: 0.0,
            half: 0.6,
            s0: 1.6,
            s1: 12.0,
            s_top: 2.8,
            s_foot: 10.8,
            top_y: -3.96,
            floor_y: -9.24,
            tan: 0.57735,
            pitch: 0.4,
            speed: -0.5,
        };
        for escalators in [false, true] {
            crate::escalators::set_belts(if escalators { vec![belt.clone()] } else { vec![] });
            let f = ShaderFeatures { station: true, escalators, ..ShaderFeatures::ALL };
            with_shader_features(f, || {
                for (label, src) in [
                    ("city", city_shader_source()),
                    ("city general", city_shader_source_class(CITY_GENERAL)),
                    ("city landmark", city_shader_source_class(CITY_LANDMARK)),
                    ("city blend", city_shader_source_blend()),
                ] {
                    let tag = format!("{label} (station=true, escalators={escalators})");
                    validate(&tag, &src);
                    assert!(src.contains("const ST_ESC_W: f32 = 26.0;"), "{tag}: ST_ESC_W present");
                    assert_eq!(src.contains("fn esc_move("), escalators, "{tag}: esc_move toggled cleanly");
                    assert_eq!(src.contains("esc_step_finish(&st_s,"), escalators, "{tag}: station interior esc_step_finish toggled cleanly");
                }
            });
        }
        crate::escalators::set_belts(vec![]);
    }
}
