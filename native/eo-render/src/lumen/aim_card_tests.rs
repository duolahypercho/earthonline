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
