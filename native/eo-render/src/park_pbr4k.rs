//! True 4K (`4096x4096`) CC0 photogrammetry PBR texture arrays for Golden Gate Park
//! bridges, Victorian masonry, stone walls, rockery, timber, paving, and woodland ground.
//!
//! Bound at `@group(0)` bindings `38, 39, 40` ONLY when `ShaderFeatures::park_aaa` is active
//! (reusing `@group(0) @binding(20) cc0_samp` — 0 new storage buffers, 0 new uniform buffers,
//! 0 new samplers, and 0 VRAM / bindings / shader IR when `--park-aaa-assets` is off).
//!
//! When `external/park-textures-4k/` is absent (e.g. `EO_PARK_TEXTURES_4K_ROOT=/nonexistent`),
//! bindings 38..40 keep a 1x1x1 Rgba8Unorm placeholder so `park_pbr4k_on()` returns `false`
//! (`textureDimensions(park_pbr4k_albedo).x > 1u`) and shaders fall back cleanly to Phase 6.

use crate::GpuContext;
use anyhow::{Result, bail, ensure};
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering};

/// Fixed 10-layer 4K park PBR array layout (matches `eo_assets::park_textures_4k`).
pub const LAYER_COUNT: usize = 10;
/// Canonical true-4K texture edge length (px).
pub const TEX_RES: u32 = 4096;
/// Smallest BC mip retained (one 4x4 block).
pub const MIN_MIP: u32 = 4;

/// Layer indices (`0..10`), exported as `PARK_4K_*` WGSL constants.
pub const LAYER_BRIDGE_RUSTIC: u32 = 0; // rock_wall_15 (1.85 m)
pub const LAYER_BRIDGE_ROMAN: u32 = 1; // old_stone_wall_02 (2.085 m)
pub const LAYER_BRIDGE_COBBLE: u32 = eo_assets::park_textures_4k::L_BRIDGE_COBBLE_DECK;
/// Existing material projection, shared by geometry and parallax.
pub(crate) const COBBLE_DEPTH_M: f32 = 0.020;
pub(crate) const COBBLE_LOW: f32 = 0.25;
pub(crate) const COBBLE_HIGH: f32 = 0.64;
pub(crate) const PLANAR_Y: f32 = 0.62;
// A vertex-coloured projected row has no kit texture layer.
pub(crate) const GEOMETRIC_HEIGHT: i32 = -2;
pub const LAYER_BRIDGE_BRICK: u32 = 3; // medieval_red_brick (2.00 m)
pub const LAYER_MOSSY_ROCK: u32 = 4; // mossy_rock (3.00 m)
pub const LAYER_WEATHERED_TIMBER: u32 = 5; // rough_wood (0.50 m)
pub const LAYER_AGED_CONCRETE: u32 = 6; // concrete_wall_008 (2.71 m)
pub const LAYER_HERRINGBONE: u32 = 7; // herringbone_pavement (2.00 m)
pub const LAYER_WOODLAND_FLOOR: u32 = 8; // brown_mud_leaves_01 (1.30 m)
pub const LAYER_CARVED_LIMESTONE: u32 = 9; // white_sandstone_blocks_02 (2.00 m)

/// Real-world repeat size (metres) for each of the 10 layers (Poly Haven physical dimensions).
pub const LAYER_SIZE_M: [f32; LAYER_COUNT] = [
    1.85,  // 0: rock_wall_15
    2.085, // 1: old_stone_wall_02
    2.00,  // 2: mossy_cobblestone
    2.00,  // 3: medieval_red_brick
    3.00,  // 4: mossy_rock
    0.50,  // 5: rough_wood
    2.71,  // 6: concrete_wall_008
    2.00,  // 7: herringbone_pavement
    1.30,  // 8: brown_mud_leaves_01
    2.00,  // 9: white_sandstone_blocks_02
];

/// GPU formats for `[albedo, normal, rhm]`: BC7 sRGB, BC5 OpenGL +Y tangent normal, BC7 RHM.
pub const FORMATS: [wgpu::TextureFormat; 3] = [
    wgpu::TextureFormat::Bc7RgbaUnormSrgb,
    wgpu::TextureFormat::Bc5RgUnorm,
    wgpu::TextureFormat::Bc7RgbaUnorm,
];

/// Mip levels from `res` down to `MIN_MIP` (`4096 -> 4` = 11 mips).
pub const fn mip_count(res: u32) -> u32 {
    if res < MIN_MIP {
        1
    } else {
        (res.trailing_zeros() - MIN_MIP.trailing_zeros()) + 1
    }
}

/// Exact byte length of one square BC7/BC5 mip of edge `r` px (16 bytes per 4x4 block).
pub const fn mip_bytes(r: u32) -> usize {
    let side = if r < MIN_MIP { MIN_MIP } else { r };
    let blocks = (side / 4) as usize;
    blocks * blocks * 16
}

/// Exact byte size of one `layers`-slice square BC7/BC5 texture array with mips down to `4x4`.
pub fn array_bytes(res: u32, layers: usize) -> u64 {
    let per_layer: u64 = (0..mip_count(res))
        .map(|m| mip_bytes((res >> m).max(MIN_MIP)) as u64)
        .sum();
    per_layer * layers as u64
}

/// One cooked 4K park PBR material layer ready for GPU upload.
/// `maps[0]` = BC7 sRGB albedo, `maps[1]` = BC5 OpenGL `+Y` tangent normal XY,
/// `maps[2]` = BC7 RHM (`R = rough`, `G = ao`, `B = height`, `A = metal`);
/// each map contains the mip chain from `res` down to `4x4`.
#[derive(Clone, Debug)]
pub struct ParkPbr4kLayer {
    pub layer: u32,
    pub res: u32,
    pub maps: [Vec<Vec<u8>>; 3],
}

impl From<eo_assets::park_textures_4k::CookedPark4kSet> for ParkPbr4kLayer {
    fn from(s: eo_assets::park_textures_4k::CookedPark4kSet) -> Self {
        Self {
            layer: s.layer,
            res: s.res,
            maps: s.maps,
        }
    }
}

struct Uploaded {
    textures: [wgpu::Texture; 3],
}

/// GPU handle for the 10-layer 4K park PBR arrays (bindings 38, 39, 40).
/// Starts on a 1x1x1 placeholder (`0` 4K VRAM) until `upload` succeeds.
pub struct ParkPbr4kGpu {
    placeholder: wgpu::Texture,
    uploaded: OnceLock<Uploaded>,
    bytes: AtomicU64,
}

fn array_view(tex: &wgpu::Texture) -> wgpu::TextureView {
    tex.create_view(&wgpu::TextureViewDescriptor {
        dimension: Some(wgpu::TextureViewDimension::D2Array),
        ..Default::default()
    })
}

impl ParkPbr4kGpu {
    /// Allocate only the 1x1x1 placeholder texture (safe when 4K textures are absent).
    pub fn placeholder(device: &wgpu::Device) -> Self {
        let placeholder = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("park-pbr4k-placeholder"),
            size: wgpu::Extent3d {
                width: 1,
                height: 1,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8Unorm,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });
        Self {
            placeholder,
            uploaded: OnceLock::new(),
            bytes: AtomicU64::new(0),
        }
    }

    /// Texture views to bind at `@group(0)` bindings `38, 39, 40` (`[albedo, normal, rhm]`).
    pub fn views(&self) -> [wgpu::TextureView; 3] {
        match self.uploaded.get() {
            Some(u) => [
                array_view(&u.textures[0]),
                array_view(&u.textures[1]),
                array_view(&u.textures[2]),
            ],
            None => [
                array_view(&self.placeholder),
                array_view(&self.placeholder),
                array_view(&self.placeholder),
            ],
        }
    }

    /// Whether the real 4K BC7/BC5 arrays have been uploaded.
    pub fn is_uploaded(&self) -> bool {
        self.uploaded.get().is_some()
    }

    /// Total GPU texture bytes allocated by `upload` (0 when on placeholder).
    pub fn bytes(&self) -> u64 {
        self.bytes.load(Ordering::Relaxed)
    }

    /// Upload cooked BC7/BC5 park PBR layers into 10-layer 2D texture arrays (`albedo`, `normal`, `rhm`).
    /// Returns the total VRAM bytes allocated (`0` if `layers` is empty, BC compression is unavailable,
    /// or already uploaded).
    pub fn upload(&self, ctx: &GpuContext, layers: &[ParkPbr4kLayer]) -> Result<u64> {
        if layers.is_empty() || !ctx.bc || self.uploaded.get().is_some() {
            return Ok(0);
        }
        let res = layers[0].res;
        ensure!(
            res >= MIN_MIP && res.is_power_of_two(),
            "park_pbr4k: invalid resolution {res} (must be power-of-two >= {MIN_MIP})"
        );
        let max_dim = ctx.device.limits().max_texture_dimension_2d;
        ensure!(
            res <= max_dim,
            "park_pbr4k: resolution {res} exceeds adapter max_texture_dimension_2d {max_dim}"
        );
        let mips = mip_count(res);
        for item in layers {
            ensure!(
                (item.layer as usize) < LAYER_COUNT,
                "park_pbr4k: layer index {} out of range 0..{LAYER_COUNT}",
                item.layer
            );
            ensure!(
                item.res == res,
                "park_pbr4k: layer {} res {} does not match array res {res}",
                item.layer,
                item.res
            );
            for (map_idx, chain) in item.maps.iter().enumerate() {
                ensure!(
                    chain.len() == mips as usize,
                    "park_pbr4k: layer {} map {map_idx} has {} mips, expected {mips}",
                    item.layer,
                    chain.len()
                );
                for (mip, bytes) in chain.iter().enumerate() {
                    let r = (res >> mip).max(MIN_MIP);
                    let expected = mip_bytes(r);
                    if bytes.len() != expected {
                        bail!(
                            "park_pbr4k: layer {} map {map_idx} mip {mip} ({r}x{r}) has {} B, expected {expected} B",
                            item.layer,
                            bytes.len()
                        );
                    }
                }
            }
        }

        let labels = ["park-pbr4k-albedo", "park-pbr4k-normal", "park-pbr4k-rhm"];
        let textures = [0usize, 1, 2].map(|k| {
            ctx.device.create_texture(&wgpu::TextureDescriptor {
                label: Some(labels[k]),
                size: wgpu::Extent3d {
                    width: res,
                    height: res,
                    depth_or_array_layers: LAYER_COUNT as u32,
                },
                mip_level_count: mips,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: FORMATS[k],
                usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
                view_formats: &[],
            })
        });

        for item in layers {
            for (map_idx, chain) in item.maps.iter().enumerate() {
                let tex = &textures[map_idx];
                for (mip, data) in chain.iter().enumerate() {
                    let r = (res >> mip).max(MIN_MIP);
                    let blocks = r / 4;
                    ctx.queue.write_texture(
                        wgpu::TexelCopyTextureInfo {
                            texture: tex,
                            mip_level: mip as u32,
                            origin: wgpu::Origin3d {
                                x: 0,
                                y: 0,
                                z: item.layer,
                            },
                            aspect: wgpu::TextureAspect::All,
                        },
                        data,
                        wgpu::TexelCopyBufferLayout {
                            offset: 0,
                            bytes_per_row: Some(blocks * 16),
                            rows_per_image: Some(blocks),
                        },
                        wgpu::Extent3d {
                            width: r,
                            height: r,
                            depth_or_array_layers: 1,
                        },
                    );
                }
            }
        }

        let total_bytes = 3 * array_bytes(res, LAYER_COUNT);
        if self.uploaded.set(Uploaded { textures }).is_err() {
            return Ok(0);
        }
        self.bytes.store(total_bytes, Ordering::Relaxed);
        Ok(total_bytes)
    }
}

/// WGSL module injected right after `cc0.wgsl` in `look.rs::city_shader_parts_ex`.
///
/// When `active == true` (ONLY `CITY_LANDMARK`, `CITY_GENERAL`, and `CITY_ALL` under `sf.park_aaa`),
/// declares `@group(0) @binding(38..40)` and samples them via `cc0_samp` (`@binding(20)`).
/// When `active == false`, emits zero `@binding(38..40)` declarations and constant-folded stubs
/// (`park_pbr4k_on() -> false`), allowing Metal/Naga to eliminate all 4K POM paths at compile time.
pub fn wgsl(active: bool) -> String {
    let mut inv_cases = String::new();
    for (i, &size_m) in LAYER_SIZE_M.iter().enumerate() {
        inv_cases.push_str(&format!("        case {i}: {{ return {:.8}; }}\n", 1.0 / size_m));
    }
    let header = format!(
        r#"
// generated by park_pbr4k.rs wgsl(active = {active})
const PARK_4K_BRIDGE_RUSTIC: i32 = {LAYER_BRIDGE_RUSTIC};
const PARK_4K_BRIDGE_ROMAN: i32 = {LAYER_BRIDGE_ROMAN};
const PARK_4K_BRIDGE_COBBLE: i32 = {LAYER_BRIDGE_COBBLE};
const PARK_4K_COBBLE_DEPTH_M: f32 = {COBBLE_DEPTH_M};
const PARK_4K_COBBLE_RANGE: vec2f = vec2f({COBBLE_LOW}, {COBBLE_HIGH});
const PARK_4K_PLANAR_Y: f32 = {PLANAR_Y};
const PARK_4K_GEOMETRIC_HEIGHT: i32 = {GEOMETRIC_HEIGHT};
const PARK_4K_BRIDGE_BRICK: i32 = {LAYER_BRIDGE_BRICK};
const PARK_4K_MOSSY_ROCK: i32 = {LAYER_MOSSY_ROCK};
const PARK_4K_WEATHERED_TIMBER: i32 = {LAYER_WEATHERED_TIMBER};
const PARK_4K_AGED_CONCRETE: i32 = {LAYER_AGED_CONCRETE};
const PARK_4K_HERRINGBONE: i32 = {LAYER_HERRINGBONE};
const PARK_4K_WOODLAND_FLOOR: i32 = {LAYER_WOODLAND_FLOOR};
const PARK_4K_CARVED_LIMESTONE: i32 = {LAYER_CARVED_LIMESTONE};
const PARK_4K_LAYER_COUNT: i32 = {LAYER_COUNT};

struct Park4kTap {{
    alb: vec3<f32>,
    n: vec2<f32>,
    rough: f32,
    ao: f32,
    h: f32,
    metal: f32,
}};

fn park_pbr4k_inv(layer: i32) -> f32 {{
    switch (layer) {{
{inv_cases}        default: {{ return 0.50000000; }}
    }}
}}
"#
    );
    let mut header = header;
    if crate::pbr_pipeline::material_parallax() {
        header.push_str("fn park_trace(uv: vec2f, gx: vec2f, gy: vec2f, layer: i32, ray: PomRay, span: vec2f) -> PomHit {\n");
        header.push_str(if active {
            "    return pom_trace(park_pbr4k_rhm, cc0_samp, layer, uv, gx, gy, ray, 2u, span, 0.);\n}\n"
        } else {
            "    return PomHit(uv, 0.);\n}\n"
        });
    }
    if active {
        format!(
            "{header}const SF_PARK_PBR4K: bool = true;\n\
@group(0) @binding(38) var park_pbr4k_albedo: texture_2d_array<f32>;\n\
@group(0) @binding(39) var park_pbr4k_normal: texture_2d_array<f32>;\n\
@group(0) @binding(40) var park_pbr4k_rhm: texture_2d_array<f32>;\n\
\n\
fn park_pbr4k_on() -> bool {{\n\
    return textureDimensions(park_pbr4k_albedo).x > 1u;\n\
}}\n\
\n\
fn park_pbr4k_height(uv: vec2<f32>, gx: vec2<f32>, gy: vec2<f32>, layer: i32) -> f32 {{\n\
    return textureSampleGrad(park_pbr4k_rhm, cc0_samp, uv, layer, gx, gy).b;\n\
}}\n\
\n\
fn park_pbr4k_tap(uv: vec2<f32>, gx: vec2<f32>, gy: vec2<f32>, layer: i32) -> Park4kTap {{\n\
    let a = textureSampleGrad(park_pbr4k_albedo, cc0_samp, uv, layer, gx, gy).rgb;\n\
    let n = textureSampleGrad(park_pbr4k_normal, cc0_samp, uv, layer, gx, gy).xy * 2.0 - 1.0;\n\
    let rhm = textureSampleGrad(park_pbr4k_rhm, cc0_samp, uv, layer, gx, gy);\n\
    return Park4kTap(a, n, rhm.r, rhm.g, rhm.b, rhm.a);\n\
}}\n"
        )
    } else {
        format!(
            "{header}const SF_PARK_PBR4K: bool = false;\n\
fn park_pbr4k_on() -> bool {{\n\
    return false;\n\
}}\n\
\n\
fn park_pbr4k_height(uv: vec2<f32>, gx: vec2<f32>, gy: vec2<f32>, layer: i32) -> f32 {{\n\
    return 0.5;\n\
}}\n\
\n\
fn park_pbr4k_tap(uv: vec2<f32>, gx: vec2<f32>, gy: vec2<f32>, layer: i32) -> Park4kTap {{\n\
    return Park4kTap(vec3<f32>(0.5), vec2<f32>(0.0), 0.8, 1.0, 0.5, 0.0);\n\
}}\n"
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mip_math_matches_4k_bc_chain() {
        assert_eq!(mip_count(TEX_RES), 11);
        assert_eq!(mip_bytes(4096), 4096 * 4096);
        assert_eq!(mip_bytes(4), 16);
        let one_array = array_bytes(TEX_RES, LAYER_COUNT);
        // 10 * sum_{k=2..=12} (2^k)^2 = 10 * (4096^2 * 4 - 16) / 3 = 223_696_160 B per array.
        assert_eq!(one_array, 223_696_160);
        assert_eq!(3 * one_array, 671_088_480);
    }

    #[test]
    fn wgsl_active_and_inactive_have_strict_binding_separation() {
        let on = wgsl(true);
        assert!(on.contains("const SF_PARK_PBR4K: bool = true;"));
        for b in 38..=40 {
            assert!(on.contains(&format!("@binding({b})")), "active wgsl missing @binding({b})");
        }
        assert!(on.contains("textureDimensions(park_pbr4k_albedo).x > 1u"));
        assert!(on.contains("fn park_pbr4k_tap("));
        assert!(on.contains("fn park_pbr4k_height("));
        assert!(on.contains("fn park_pbr4k_inv("));

        let off = wgsl(false);
        assert!(off.contains("const SF_PARK_PBR4K: bool = false;"));
        for b in 38..=40 {
            assert!(!off.contains(&format!("@binding({b})")), "inactive wgsl leaked @binding({b})");
        }
        assert!(off.contains("return false;"));
    }

    #[test]
    fn gpu_placeholder_and_upload_lifecycle() {
        let opts = crate::GpuOptions::default();
        let Ok(ctx) = GpuContext::new(GpuContext::create_instance(&opts), None, opts) else {
            return;
        };
        let gpu = ParkPbr4kGpu::placeholder(&ctx.device);
        assert!(!gpu.is_uploaded());
        assert_eq!(gpu.bytes(), 0);
        let _views = gpu.views();

        // Empty slice leaves placeholder untouched.
        assert_eq!(gpu.upload(&ctx, &[]).unwrap(), 0);
        assert!(!gpu.is_uploaded());

        if !ctx.bc {
            return;
        }
        // Upload a compact 16x16 BC7/BC5 mip chain (16, 8, 4 = 3 mips) across layers 0 and 9.
        let res = 16u32;
        let mk_chain = || -> Vec<Vec<u8>> {
            (0..mip_count(res))
                .map(|m| vec![0u8; mip_bytes((res >> m).max(MIN_MIP))])
                .collect()
        };
        let layers = [0u32, 9u32]
            .into_iter()
            .map(|layer| ParkPbr4kLayer {
                layer,
                res,
                maps: [mk_chain(), mk_chain(), mk_chain()],
            })
            .collect::<Vec<_>>();
        let allocated = gpu.upload(&ctx, &layers).unwrap();
        assert_eq!(allocated, 3 * array_bytes(res, LAYER_COUNT));
        assert!(gpu.is_uploaded());
        assert_eq!(gpu.bytes(), allocated);
        let _views = gpu.views();
    }
}
