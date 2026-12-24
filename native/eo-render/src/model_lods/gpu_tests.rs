//! `--model-lods` on a card: at a limit of 0 the picture is the one without the
//! switch, to the bit; at a pixel, fewer triangles are drawn and no outline
//! moves farther than about a pixel and a half.
use super::tests::ball;
use super::*;
use eo_props::model_lods::LEVELS;
use crate::camera::Camera;
use crate::city_bins::gpu_tests::{City, SIZE, frame, hold, materials};
use crate::look::{self, ShaderFeatures};
use crate::{CityClasses, Renderer, RendererInit};
use glam::Vec3;

struct Restore(bool);

impl Drop for Restore {
    fn drop(&mut self) {
        set_on(self.0);
        crate::lab::set_toggles(None);
    }
}

fn renderer(ctx: &crate::GpuContext, c: &City) -> Renderer {
    let r = Renderer::from_init(ctx, &RendererInit {
        vertices: &c.vertices, indices: &c.indices, objects: &c.objects, extra_vertices: 0, extra_indices: 0,
        materials: &materials(), groups: &[], hlod_enter_m: 0.0, hlod_exit_m: 0.0, kit_layers: 1, kit_res: 1,
        color_format: wgpu::TextureFormat::Rgba8UnormSrgb, sample_count: 1, multiplier: 1, debug_ids: false,
        blend_first_object: 0,
    })
    .unwrap();
    r.set_occlusion(true);
    r.look.set_time_of_day(13.0);
    r
}

fn limit(quarters: u32) {
    crate::lab::set_toggles(Some([("model_lods".to_string(), quarters.to_string())].into()));
}

fn triangles(status: &Value, key: &str) -> Vec<u64> {
    status[key].as_array().unwrap_or_else(|| panic!("{key}: {status}")).iter().flat_map(|v| {
        v.as_array().map_or_else(|| vec![v.as_u64().unwrap()], |a| a.iter().map(|v| v.as_u64().unwrap()).collect())
    }).collect()
}

#[test]
#[ignore = "builds the city shaders on a ray-query GPU; run it alone"]
fn model_lods_full_at_zero_and_within_a_pixel_at_four_gpu() {
    let _toggles = crate::lab::test_toggles();
    let Some(ctx) = crate::rt_scene::test_context() else { return };
    let _restore = Restore(on());
    // balls of goods' sizes at goods' distances, against the sky
    let mut c = City::default();
    for k in 0..24 {
        let d = 1.5 + k as f32 * 1.3;
        let x = ((k % 6) as f32 - 2.5) * 0.17 * d;
        let y = 2.0 + (k / 6) as f32 * 0.09 * d;
        ball(&mut c, ObjectKind::Model, 7, [x, y, -d], 0.05 + 0.03 * (k % 4) as f32, 48);
    }
    let cam = Camera::new(Vec3::new(0.0, 1.6, 0.0), 0.0, 0.12, SIZE.0 as f32 / SIZE.1 as f32);
    let features = ShaderFeatures { car_rt: true, uv0_maps: true, ..ShaderFeatures::NONE };
    crate::rt_scene::with_test_ray_queries(|| look::with_shader_features(features, || CityClasses::with(true, || {
        let shot = |r: &Renderer| {
            hold(r, false);
            frame(&ctx, r, &cam, 8);
            hold(r, true);
            frame(&ctx, r, &cam, 8)
        };
        set_on(false);
        limit(0);
        let plain = renderer(&ctx, &c);
        assert!(plain.model_lods.is_none());
        let without = shot(&plain);
        drop(plain);

        set_on(true);
        let r = renderer(&ctx, &c);
        let at_zero = shot(&r);
        for (t, (a, b)) in without.iter().zip(&at_zero).enumerate() {
            assert!(a.0 == b.0, "attachment {t} differs at a limit of 0");
        }
        limit(4);
        let at_four = shot(&r);
        let status = r.model_lods_status().unwrap();
        println!("{status}");
        let view = triangles(&status, "view_triangles_by_level");
        assert!(view[1..].iter().sum::<u64>() > 0, "no coarse level was drawn: {status}");
        let shadows = triangles(&status, "shadow_triangles_by_level");
        assert!(shadows.chunks(LEVELS + 1).any(|c| c[1..].iter().sum::<u64>() > 0), "no coarse level was cast: {status}");

        // reverse Z: a pixel of the sky has depth 0
        let covered = |run: &[(Vec<u8>, usize)]| run[0].0.chunks_exact(4).map(|d| d != [0; 4]).collect::<Vec<bool>>();
        let (full, coarse) = (covered(&at_zero), covered(&at_four));
        assert!(full.iter().filter(|&&c| c).count() > 500, "the balls are on screen");
        let (w, h) = (SIZE.0 as i32, SIZE.1 as i32);
        let (mut moved, mut far) = (0, 0);
        for y in 0..h {
            for x in 0..w {
                let p = (y * w + x) as usize;
                if full[p] == coarse[p] {
                    continue;
                }
                moved += 1;
                // the full picture has the new answer within a pixel and a half
                let near = (-1..=1).any(|dy| (-1..=1).any(|dx| {
                    let (a, b) = (x + dx, y + dy);
                    a >= 0 && a < w && b >= 0 && b < h && full[(b * w + a) as usize] == coarse[p]
                }));
                far += u32::from(!near);
            }
        }
        println!("{moved} pixels of coverage changed, {far} of them farther than a pixel and a half");
        assert_eq!(far, 0);
        limit(0);
        let again = shot(&r);
        assert!(again[0].0 == at_zero[0].0, "the full meshes are not back");
    })));
}
