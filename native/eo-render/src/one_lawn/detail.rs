//! Close material for the existing clump pass and the lawn below it.
//! No texture, layout change or extra shader code without the launch switch.
use super::swap;
use eo_assets::lawn_atlas;
use wgpu::util::DeviceExt;

pub const STRENGTH: &str = "grass/lawn.detail";

fn requested<S: AsRef<str>>(args: impl DoubleEndedIterator<Item = S>) -> bool {
    args.rev().find_map(|a| match a.as_ref() {
        "--lawn-detail" => Some(true),
        "--no-lawn-detail" => Some(false),
        _ => None,
    }) == Some(true)
}

fn relief_requested<S: AsRef<str>>(args: impl DoubleEndedIterator<Item = S>) -> bool {
    args.rev().find_map(|a| match a.as_ref() {
        "--lawn-relief" => Some(true),
        "--no-lawn-relief" => Some(false),
        _ => None,
    }) == Some(true)
}

fn fine_requested<S: AsRef<str>>(args: impl DoubleEndedIterator<Item = S>) -> bool {
    args.rev().find_map(|a| match a.as_ref() {
        "--lawn-fine" => Some(true),
        "--no-lawn-fine" => Some(false),
        _ => None,
    }) == Some(true)
}

pub fn fine() -> bool {
    static ACTIVE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    relief() && *ACTIVE.get_or_init(|| fine_requested(std::env::args()))
}

pub(super) const FILL: &str = "
fn ol_fill(d: f32, strength: f32) -> f32 {
    return 3. * strength * (1. - smoothstep(1.45, 3.45, d));
}
";

pub(super) fn fine_cull(src: &str) -> String {
    let anchor = "    let sub_max_d = lb.radii.y;";
    let s = swap(
        src,
        anchor,
        &format!("{}{anchor}", crate::wgsl!("infill.wgsl")),
    );
    format!("{s}{FILL}")
}

pub fn relief() -> bool {
    static ACTIVE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    on() && super::on() && *ACTIVE.get_or_init(|| relief_requested(std::env::args()))
}

pub fn on() -> bool {
    static ACTIVE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ACTIVE.get_or_init(|| requested(std::env::args()))
}

// Existing care is in [20,100.5]. A high part in strides of 128 fits 64
// strengths and preserves dryness to within 0.0005. Zero is the old lane.
pub(super) fn pack(care: f32, amount: f32) -> f32 {
    care + 128. * (amount.clamp(0., 1.) * 63.).round()
}

pub(super) fn scoped(src: &str) -> String {
    swap(
        src,
        "fn ol_care(w: f32) -> vec2<f32> {",
        "fn ol_detail(w: f32) -> f32 { return floor(w / 128.) / 63.; }
fn ol_care(packed: f32) -> vec2<f32> {
    let w = packed - floor(packed / 128.) * 128.;",
    )
}

/// Keep the normal view and velocity lists intact. Reject whole distant
/// tufts before posing any vertices in the close-up depth pass.
pub(crate) fn casters(src: &str) -> String {
    let start = "    let p = grass_live(vi, ii);\n    var clip = grass_shadow.vp";
    swap(
        src,
        start,
        &format!(
            "    let root = lb_tufts[ii];
    let near = 1. - smoothstep(2.4, 3.7, distance(root.pos_h.xyz, frame.cam_pos.xyz));
    if (fract(root.seed * 19.43) >= near * ol_detail(look.veil_tint.w)) {{
        return GrassDepth(vec4f(0., 0., 2., 1.), vec4f(0.), vec4f(0.));
    }}
{start}"
        ),
    )
}

pub(super) fn blades(src: &str) -> String {
    blade_shader(src, relief(), fine())
}

pub(crate) fn blade_shader(src: &str, close: bool, fine: bool) -> String {
    let mut s = scoped(src);
    if close {
        s = swap(&s, "    lk_no_contact_shadow = true;", "    let proximity = ol_detail(look.veil_tint.w) * (1. - smoothstep(1.6, 3.7, distance(in.world, frame.cam_pos.xyz)));
    lk_no_contact_shadow = proximity <= .001;");
        s = swap(
            &s,
            "    s.ao = gc.y;",
            "    s.ao = gc.y * (1. - .27 * proximity * (1. - smoothstep(0., .32, t_v)));",
        );
    }
    if fine {
        // Additional shoots are turf only. Use the same posed geometry for
        // sun, motion and colour, including during the transition to normal LOD.
        s = swap(
            &s,
            "let w_scale = tuft.w_scale;",
            "let w_scale = abs(tuft.w_scale);",
        );
        s = swap(
            &s,
            "let is_rosette_tuft = dist",
            "let is_rosette_tuft = tuft.w_scale >= 0. && dist",
        );
        s = swap(
            &s,
            "    var wind_stiff = 1.0;",
            "    if (blade_kind < 1.5 && dist < 3.45) {
        let amount = ol_detail(look.veil_tint.w) * (1. - smoothstep(1.45, 3.45, dist));
        half_w *= mix(1., .62, amount);
        p2_h += .065 * amount * arch_k;
    }
    var wind_stiff = 1.0;",
        );
    }
    // Screen derivatives have to precede the clover silhouette's early return.
    let margin = "    let margin = grass_margin(in.blade, in.extra);";
    let s = swap(
        &s,
        margin,
        &format!(
            "    let leaf_dx = dpdx(vec2f(side_u, t_v));
    let leaf_dy = dpdy(vec2f(side_u, t_v));
{margin}"
        ),
    );
    let s = swap(
        &s,
        "    s.n = n_terr;\n    s.alpha = 1.0;",
        "    s.n = n_terr;
    ol_leaf(&s, in, n_blade, leaf_dx, leaf_dy, ol_detail(look.veil_tint.w));
    s.alpha = 1.0;",
    );
    let s = swap(&s, " * in.leaf_alb * ol_trans(", " * s.albedo * ol_trans(");
    let leaf = crate::wgsl!("leaf.wgsl");
    if fine {
        let mapped = super::span(
            leaf,
            "        // Normalized inset",
            "    }\n    let fold =",
            crate::wgsl!("leaf_scan.wgsl"),
        );
        format!("{s}\n{mapped}")
    } else {
        format!("{s}\n{leaf}")
    }
}

pub(super) fn ground(src: &str) -> String {
    ground_shader(src, relief(), fine())
}

pub(super) fn ground_shader(src: &str, close: bool, fine: bool) -> String {
    let mut s = scoped(src);
    let field = "    let worn_w = cs_worn_weight(f);\n\n    if (has_pbr4k) {";
    s = swap(
        &s,
        field,
        &format!(
            "    var bed: OlBed;\n{field}
        let detail = ol_detail(look.veil_tint.w) * mask * (1. - smoothstep(.0025, .009, fw))
            * (1. - smoothstep(1.6, 3.7, dist));"
        ),
    );
    for (name, layer, angle, weight) in [
        ("lush", "LUSH", "0.0", "1. - smoothstep(.64, .85, worn_w)"),
        ("worn", "WORN", "1.7", "smoothstep(.15, .36, worn_w)"),
    ] {
        let tap = format!(
            "cc0_clump_sward_tap(world, dpx, dpy, CC0_L_CLUMP_SWARD_{layer}, CS_PBR_TILE_M, {angle})"
        );
        s = swap(
            &s,
            &format!("let t_{name} = {tap};"),
            &format!(
                "let t_{name} = ol_relief({tap}, world, n, dpx, dpy, CC0_L_CLUMP_SWARD_{layer}, {angle}, detail * ({weight}));"
            ),
        );
    }
    let normal = "(*s).n = normalize(mix((*s).n, n_scan, mask * 0.94));";
    s = swap(
        &s,
        normal,
        &format!(
            "{normal}
        let amount = detail * (1. - mulch_w);
        if (amount > .001) {{
            bed = ol_bed(p, fw, f, 1. - self_cover, p_alb, n_scan, scan_ao, scan_rough, amount);
        }}"
        ),
    );
    if close {
        let make_bed =
            "bed = ol_bed(p, fw, f, 1. - self_cover, p_alb, n_scan, scan_ao, scan_rough, amount);";
        s = swap(
            &s,
            make_bed,
            &format!(
                "{make_bed}
            bed = ol_soil(bed, world, n, dpx, dpy, fw, f, self_cover, scan_ao);"
            ),
        );
    }
    let emit = "    ol_emit = look.key.xyz";
    s = swap(
        &s,
        emit,
        &format!(
            "    if (bed.amount > .001) {{
        (*s).albedo = mix((*s).albedo, bed.color, bed.amount * .81);
        (*s).n = normalize(mix((*s).n, bed.slope, bed.amount * .55));
        (*s).rough = mix((*s).rough, bed.rough, bed.amount);
        (*s).ao = mix((*s).ao, bed.ao, bed.amount * .57);
    }}
{emit}"
        ),
    );
    let mut soil = crate::wgsl!("soil.wgsl").to_string();
    if close {
        // Replace the approximate two-layer march when the measured height is resident.
        soil = swap(
            &soil,
            "if (fade<.005){return base;}",
            "if (fade<.005 || textureDimensions(ol_soil_map,0).x>1u){return base;}",
        );
        let relief = crate::wgsl!("relief.wgsl");
        if fine {
            // Share the existing march and its two slope taps. Roughen only the
            // scoped bed, including its procedural fallback. Limit bright grit
            // in diffuse reflectance without modifying exposure or lighting.
            let mut turf = relief.replace("/ 3.", "/ 2.");
            turf = swap(&turf, "let texel = 3. / 8192.;", "let texel = 2. / 8192.;");
            turf = swap(
                &turf,
                "let bare = 1. - smoothstep(.18, .96, cover);",
                "let exposed = 1. - smoothstep(.18, .96, cover);
    soil.rough = max(soil.rough, .89 + .06 * exposed);
    let bare = .58 + .42 * exposed;",
            );
            turf = swap(&turf, "(.0032 / footprint)", "(.0015 / footprint)");
            turf = swap(
                &turf,
                "soil.color = mix(soil.color, sample_soil.rgb, .84 * bare);",
                "let lum = dot(sample_soil.rgb, vec3f(.2126, .7152, .0722));
    let bright = max(lum - .115, 0.);
    let matte = sample_soil.rgb * (1. - bright * (1. - 1. / (1. + 6. * bright)) / max(lum, .115));
    soil.color = mix(soil.color, matte, .88 - .22 * exposed);",
            );
            soil.push_str(&turf);
        } else {
            soil.push_str(relief);
        }
    }
    format!("{s}\n// sf:TURF&CLUMP_SWARD+\n{soil}\n// sf:end\n")
}

pub(crate) struct Soil {
    pub(crate) view: wgpu::TextureView,
    pub(crate) bytes: u64,
}

impl Soil {
    pub(crate) fn new(d: &wgpu::Device, queue: &wgpu::Queue) -> Self {
        let supported = d.limits().max_texture_dimension_2d >= lawn_atlas::SOIL_SIDE
            && d.features()
                .contains(wgpu::Features::TEXTURE_COMPRESSION_BC);
        let data = if supported {
            lawn_atlas::SET.root().and_then(|root| {
                (if fine() {
                    lawn_atlas::load_turf(&root)
                } else {
                    lawn_atlas::load_soil(&root)
                })
                .map_err(|e| eprintln!("lawn-relief: {e}"))
                .ok()
            })
        } else {
            None
        };
        if data.is_some() {
            if fine() {
                eprintln!("lawn-fine: verified 8192x8192 BC7 turf and displacement");
            } else {
                eprintln!("lawn-relief: verified 8192x8192 BC7 diffuse and displacement");
            }
        } else {
            eprintln!("lawn-relief: no compatible pack, retaining the base ground relief");
        }
        Self::upload(d, queue, data.as_deref())
    }

    fn upload(d: &wgpu::Device, queue: &wgpu::Queue, data: Option<&[u8]>) -> Self {
        let (format, side, levels, pixels) = match data {
            Some(raw) => (
                wgpu::TextureFormat::Bc7RgbaUnormSrgb,
                lawn_atlas::SOIL_SIDE,
                lawn_atlas::SOIL_LEVELS,
                raw,
            ),
            None => (wgpu::TextureFormat::Rgba8Unorm, 1, 1, &[0u8; 4][..]),
        };
        let texture = d.create_texture_with_data(
            queue,
            &wgpu::TextureDescriptor {
                label: Some("lawn soil and displacement"),
                size: wgpu::Extent3d {
                    width: side,
                    height: side,
                    depth_or_array_layers: 1,
                },
                mip_level_count: levels,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format,
                usage: wgpu::TextureUsages::TEXTURE_BINDING,
                view_formats: &[],
            },
            wgpu::util::TextureDataOrder::LayerMajor,
            pixels,
        );
        Self {
            view: texture.create_view(&Default::default()),
            bytes: pixels.len() as u64,
        }
    }
}

pub(crate) struct Atlas {
    view: wgpu::TextureView,
    sampler: wgpu::Sampler,
    pub(crate) bytes: u64,
}

impl Atlas {
    pub(crate) fn new(d: &wgpu::Device, queue: &wgpu::Queue) -> Self {
        let data = if d
            .features()
            .contains(wgpu::Features::TEXTURE_COMPRESSION_BC)
        {
            lawn_atlas::SET.root().and_then(|root| {
                (if fine() {
                    lawn_atlas::load_leaves(&root)
                } else {
                    lawn_atlas::load(&root)
                })
                .map_err(|err| {
                    eprintln!("lawn-detail: {err}, using analytic blades");
                })
                .ok()
            })
        } else {
            None
        };
        if fine() && data.is_some() {
            eprintln!("lawn-fine: verified 1024x1024 BC7 blade and leaflet crops");
        }
        Self::upload(d, queue, data.as_deref(), fine())
    }

    fn upload(d: &wgpu::Device, queue: &wgpu::Queue, data: Option<&[u8]>, fine: bool) -> Self {
        let (format, side, levels, pixels) = match data {
            Some(bytes) if fine => (
                wgpu::TextureFormat::Bc7RgbaUnorm,
                lawn_atlas::LEAF_SIDE,
                lawn_atlas::LEAF_LEVELS,
                bytes,
            ),
            Some(bytes) => (
                wgpu::TextureFormat::Bc7RgbaUnorm,
                lawn_atlas::SIDE,
                lawn_atlas::LEVELS,
                bytes,
            ),
            None => (
                wgpu::TextureFormat::Rgba8Unorm,
                1,
                1,
                &[128, 128, 128, 128][..],
            ),
        };
        let texture = d.create_texture_with_data(
            queue,
            &wgpu::TextureDescriptor {
                label: Some("lawn detail"),
                size: wgpu::Extent3d {
                    width: side,
                    height: side,
                    depth_or_array_layers: 1,
                },
                mip_level_count: levels,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format,
                usage: wgpu::TextureUsages::TEXTURE_BINDING,
                view_formats: &[],
            },
            wgpu::util::TextureDataOrder::LayerMajor,
            pixels,
        );
        let sampler = d.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("lawn detail"),
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            mipmap_filter: wgpu::MipmapFilterMode::Linear,
            anisotropy_clamp: 4,
            lod_max_clamp: 5.,
            ..Default::default()
        });
        Self {
            view: texture.create_view(&Default::default()),
            sampler,
            bytes: pixels.len() as u64,
        }
    }

    pub(crate) fn layout(&self) -> [wgpu::BindGroupLayoutEntry; 2] {
        let entry = |binding, ty| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::FRAGMENT,
            ty,
            count: None,
        };
        [
            entry(
                2,
                wgpu::BindingType::Texture {
                    sample_type: wgpu::TextureSampleType::Float { filterable: true },
                    view_dimension: wgpu::TextureViewDimension::D2,
                    multisampled: false,
                },
            ),
            entry(
                3,
                wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
            ),
        ]
    }

    pub(crate) fn bindings(&self) -> [wgpu::BindGroupEntry<'_>; 2] {
        [
            wgpu::BindGroupEntry {
                binding: 2,
                resource: wgpu::BindingResource::TextureView(&self.view),
            },
            wgpu::BindGroupEntry {
                binding: 3,
                resource: wgpu::BindingResource::Sampler(&self.sampler),
            },
        ]
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{GpuContext, GpuOptions};

    #[test]
    fn lawn_detail_is_opt_in_and_last_switch_wins() {
        assert!(!fine_requested(std::iter::empty::<&str>()));
        assert!(fine_requested(
            ["--no-lawn-fine", "--lawn-fine"].into_iter()
        ));
        assert!(!fine_requested(
            ["--lawn-fine", "--no-lawn-fine"].into_iter()
        ));
        assert!(!relief_requested(std::iter::empty::<&str>()));
        assert!(relief_requested(
            ["--no-lawn-relief", "--lawn-relief"].into_iter()
        ));
        assert!(!relief_requested(
            ["--lawn-relief", "--no-lawn-relief"].into_iter()
        ));
        assert!(!requested(std::iter::empty::<&str>()));
        assert!(requested(["--no-lawn-detail", "--lawn-detail"].into_iter()));
        assert!(!requested(
            ["--lawn-detail", "--no-lawn-detail"].into_iter()
        ));
    }

    #[test]
    fn lawn_detail_is_confined_to_the_settings_layer() {
        use eo_data::{
            material_live::LiveRecords,
            scoped::{Here, Layer},
        };
        let mut live = LiveRecords::default();
        live.add_settings().unwrap();
        live.set_drawn(super::super::RECORD);
        let layer = Layer::parse(include_str!(
            "../../../tools/critic/cards/lawn-detail.settings.json"
        ))
        .unwrap();
        let outline = layer.at.values().next().unwrap().outline.clone().unwrap();
        let resolve = |s: &LiveRecords, at| {
            s.resolve_number(
                STRENGTH,
                &Here {
                    at: Some(at),
                    ..Here::default()
                },
                0.,
            )
            .unwrap()
        };
        let center = [0, 1].map(|i| (outline[0][i] + outline[2][i]) * 0.5);
        assert_eq!(resolve(&live, center), 0.);
        live.set_layer(layer).unwrap();
        assert_eq!(resolve(&live, center), 1.);
        let edge = [center[0], outline[0][1] * 0.9 + center[1] * 0.1];
        let fade = resolve(&live, edge);
        assert!(fade > 0. && fade < 1.);
        assert_eq!(
            resolve(&live, [center[0], 2. * outline[0][1] - center[1]]),
            0.
        );
    }

    #[test]
    fn lawn_detail_uploads_both_neutral_and_optional_textures() {
        let opts = GpuOptions::default();
        let Ok(ctx) = GpuContext::new(GpuContext::create_instance(&opts), None, opts) else {
            eprintln!("skipping atlas upload without GPU adapter");
            return;
        };
        let d = &ctx.device;
        assert_eq!(Soil::upload(d, &ctx.queue, None).bytes, 4);
        let soil = Soil::new(d, &ctx.queue);
        let available = lawn_atlas::SET
            .root()
            .is_some_and(|dir| dir.join(lawn_atlas::SOIL_FILE).is_file())
            && d.limits().max_texture_dimension_2d >= lawn_atlas::SOIL_SIDE
            && d.features()
                .contains(wgpu::Features::TEXTURE_COMPRESSION_BC);
        assert_eq!(soil.bytes, if available { 89_478_480 } else { 4 });
        for atlas in [
            Atlas::upload(d, &ctx.queue, None, false),
            Atlas::new(d, &ctx.queue),
        ] {
            let layout = d.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: None,
                entries: &atlas.layout(),
            });
            let _group = d.create_bind_group(&wgpu::BindGroupDescriptor {
                label: None,
                layout: &layout,
                entries: &atlas.bindings(),
            });
            assert!(matches!(atlas.bytes, 4 | 5_592_400));
        }
    }
}
