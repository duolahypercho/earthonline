//! `--probe-aim-rays` on a card: the shader's plan keeps the rules of aim_tests.rs, traces no
//! more rays than the even plan, and the light a probe gathers stays the same on average.
use super::*;
use lumen::aim::tests::{check, direction};

const FRAMES: u32 = 96;

#[test]
#[ignore = "requires a hardware ray-query adapter"]
fn lumen_probe_aim_keeps_the_mean_and_the_ray_count_gpu() {
    lumen::aim::with(true, || play(false, 0., |p| {
        let gi = p.gather(None);
        let aim = gi.probes.as_ref().unwrap().aim.as_ref().expect("the aimed rays' pass");
        let view = p.view(&gi, &inputs(Surface::Flat, SIZE, 0, p.vp), 0);
        let d = &p.ctx.device;
        let grid = Sets::grid(&view);
        let waves = Sets::waves(&gi);
        let even = waves.targets(d, &view.probes.atlas, grid).unwrap();
        let aimed = aim.targets(d, &view.probes.atlas, grid).unwrap();
        // the probes' light along the flat surface's normal (+z), by frame
        let light = |atlas: &[u8]| -> f64 {
            let values: Vec<f32> = halves(atlas).map(half_to_f32).collect();
            let width = grid.0 as usize * 8;
            values.chunks(4).enumerate().map(|(texel, v)| {
                let cell = ((texel / width) % 8 * 8 + texel % width % 8) as u32;
                let cos = direction(cell, [0.5, 0.5]).z.max(0.);
                f64::from((v[0] + v[1] + v[2]) * cos)
            }).sum()
        };
        let frame = |number: u32, is_aimed: bool| {
            view.set_frame(p.vp, number);
            let mut enc = d.create_command_encoder(&Default::default());
            if is_aimed { aim.reset(&mut enc, &aimed) } else { waves.reset(&mut enc, &even) }
            {
                let mut pass = enc.begin_compute_pass(&Default::default());
                for (i, group) in [(0, view.bg), (1, &view.frame), (3, p.cache.sample_bind_group())] {
                    pass.set_bind_group(i, group, &[]);
                }
                if is_aimed {
                    aim.dispatch(&mut pass, &aimed, true, grid, u64::from(number));
                } else {
                    waves.dispatch(&mut pass, &even, true, grid);
                }
            }
            p.ctx.queue.submit([enc.finish()]);
            light(&read_texture(&p.ctx, &view.probes.atlas))
        };
        let (mut was, mut now) = (0., 0.);
        let (mut rays, mut shared, mut multi) = (0, 0, 0);
        for number in 1..=FRAMES {
            was += frame(number, false);
            now += frame(number, true);
            let words: Vec<u32> = read_buffer(&p.ctx, aimed.plan()).chunks(4).map(|b| u32::from_le_bytes(b.try_into().unwrap())).collect();
            let counts: Vec<u32> = read_buffer(&p.ctx, aimed.counts()).chunks(4).map(|b| u32::from_le_bytes(b.try_into().unwrap())).collect();
            let mut sum = (0, 0, 0);
            for probe in words.chunks(128) {
                let read = (0..64).fold(0u64, |m, i| m | u64::from(probe[64 + i] >> 6 & 7 > 0) << i);
                let seen = check(probe, read);
                sum = (sum.0 + seen.0, sum.1 + seen.1, sum.2 + seen.2);
            }
            assert_eq!(sum, (counts[0], counts[2], counts[3]), "frame {number}: {counts:?}");
            assert!(counts[0] <= counts[1], "frame {number}: more rays than the even plan {counts:?}");
            assert_eq!(counts[5] == counts[4], number == 1, "frame {number}: probes without a last frame {counts:?}");
            (rays, shared, multi) = (rays + sum.0, shared + sum.1, multi + sum.2);
        }
        eprintln!("probe aim: light {:.4} of the even plan's; a frame {} rays, {} shared blocks, {} cells with more rays",
            now / was, rays / FRAMES, shared / FRAMES, multi / FRAMES);
        assert!(was > 0. && (now / was - 1.).abs() < 0.03, "{now} {was}");
    }));
}

/// Run the real planning and filtering passes over a flat receiver. Keep all
/// 64 directions per probe eligible, including after a viewport change.
#[test]
fn lumen_probe_aim_rejects_stale_guides_at_fixed_budget_gpu() {
    lumen::aim::with(true, || lumen::probe_filter::with(true, || play(false, 0., |p| {
        let gi = p.gather(None);
        let probes = gi.probes.as_ref().unwrap();
        let aim = probes.aim.as_ref().unwrap();
        let filter = probes.filter.as_ref().unwrap();
        let mut wall = inputs(Surface::Flat, SIZE, 1, p.vp);
        wall.depth.fill(p.vp.project_point3(Vec3::new(0., 0., -0.3)).z);
        wall.normals.fill(encode_normal(Vec3::Z, 2));
        let view = p.view(&gi, &wall, 1);
        let d = &p.ctx.device;
        let grid = Sets::grid(&view);
        let target = aim.targets(d, &view.probes.atlas, grid).unwrap();
        let (filtered, group) = view.probes.filtered.as_ref().unwrap();
        let c = gi.config;
        let world = (p.vp * Mat4::from_translation(-EYE)).to_cols_array_2d();
        let submit = |number: u32, size: (u32, u32), history: bool, expect_cold: bool| {
            let trace = RtTrace {
                cam: EYE.extend(number as f32).to_array(), fwd: [0., 0., -1., c.reach_m],
                cur_vp: world, prev_vp: world,
                prev_cam: EYE.extend(if history { 1. } else { 0. }).to_array(), prev_fwd: [0., 0., -1., 0.],
                params: [c.origin_m, c.origin_per_m, c.hit_sky, c.max_frames],
                fade: [c.fade_start_m, c.fade_end_m, c.normal_power, c.plane_m],
                size: [size.0 / 2, size.1 / 2, size.0, size.1],
                jitter: [4.5, 0.5, 0., 0.],
            };
            p.ctx.queue.write_buffer(&gi.trace_buf, 0, bytemuck::bytes_of(&trace));
            let mut enc = d.create_command_encoder(&Default::default());
            aim.reset(&mut enc, &target);
            {
                let mut pass = enc.begin_compute_pass(&Default::default());
                pass.set_bind_group(0, view.bg, &[]);
                pass.set_bind_group(1, &view.frame, &[]);
                pass.set_bind_group(3, p.cache.sample_bind_group(), &[]);
                aim.dispatch(&mut pass, &target, false, grid, u64::from(number));
            }
            {
                let mut pass = enc.begin_compute_pass(&Default::default());
                pass.set_bind_group(0, view.bg, &[]);
                pass.set_bind_group(1, &view.frame, &[]);
                filter.encode(&mut pass, group, grid);
            }
            p.ctx.queue.submit([enc.finish()]);
            let counts: [u32; 6] = bytemuck::pod_read_unaligned(&read_buffer(&p.ctx, target.counts()));
            let [rays, budget, _, _, live, cold] = counts;
            assert_eq!(live, grid.0 * grid.1);
            assert_eq!(budget, 64 * live);
            assert!(rays <= budget);
            assert_eq!(cold == live, expect_cold, "frame {number}: {counts:?}");
            if expect_cold { assert_eq!(rays, budget); }
            assert!(halves(&read_texture(&p.ctx, filtered)).map(half_to_f32).all(f32::is_finite));
        };
        submit(1, SIZE, true, true);
        submit(2, SIZE, true, false);
        wall.normals.fill(encode_normal(-Vec3::Z, 2));
        write_texture(&p.ctx.queue, &view.gn, bytemuck::cast_slice(&wall.normals));
        submit(3, SIZE, true, true); // reverse face at the same world point
        submit(4, SIZE, true, false);
        let smaller = (SIZE.0 - 1, SIZE.1 - 1);
        submit(5, smaller, true, true); // same allocated grid
        submit(6, smaller, true, false);
        submit(7, smaller, false, true); // camera cut
        submit(9, smaller, true, true); // missed submission
        wall.normals.fill(encode_normal(Vec3::Z, 1));
        write_texture(&p.ctx.queue, &view.gn, bytemuck::cast_slice(&wall.normals));
        submit(10, SIZE, true, true); // a live person occupies every probe
        submit(11, SIZE, true, false);
    })));
}
