//! `--lumen-adaptive-probes` on the card: the election is the one the processor
//! makes, a still frame repeats its bits, and the light the probes give the
//! receivers is on average the light of their own rays.
use super::*;
use lumen::adaptive::{pixel, with_adaptive, word};

/// A wall 2 m ahead whose uniform probe pixels hold nothing, so every receiver
/// is refused and the adaptive probes have all of them to serve.
fn wall(frame: u32, vp: Mat4) -> Inputs {
    let mut out = inputs(Surface::Flat, SIZE, frame, vp);
    let jitter = lp_jitter(frame);
    let grid = (SIZE.0.div_ceil(16), SIZE.1.div_ceil(16));
    for t in 0..grid.0 * grid.1 {
        let p = ((t % grid.0 * 16 + jitter.0).min(SIZE.0 - 1), (t / grid.0 * 16 + jitter.1).min(SIZE.1 - 1));
        out.normals[(p.1 * SIZE.0 + p.0) as usize] &= 0x3fff_ffff;
    }
    out
}

/// One frame, with a recent frame's counts: refused by the uniform grid, probes,
/// and left to the receivers' own rays.
fn run(p: &Play, gi: &RtGi, inputs: &Inputs, frame: u32) -> (Vec<u8>, Option<([u32; 2], u32)>) {
    let view = p.view(gi, inputs, frame);
    let sets = Sets::new(&view, gi);
    let out = sets.run(&view, p.cache.sample_bind_group(), frame).out.gather;
    let list = gi.fallback_list.as_ref().expect("fallback list");
    let observe = || {
        let mut enc = p.ctx.device.create_command_encoder(&Default::default());
        let window = lumen::adaptive::PlacementWindow::at(frame.into(), None);
        let seen = (list.observe_adaptive(&mut enc, &sets.listed, window), list.observe(&mut enc, &sets.listed, view.half));
        p.ctx.queue.submit([enc.finish()]);
        seen
    };
    observe();
    read_texture(&p.ctx, &view.probes.atlas);
    let counts = match observe() {
        (Some(adaptive), Some(left)) => Some((adaptive, left)),
        _ => None,
    };
    (out, counts)
}

#[test]
#[ignore = "requires a hardware ray-query adapter"]
fn lumen_adaptive_probes_hold_the_mean_gpu() {
    const FRAMES: u32 = 64;
    play(false, 0., |p| {
        let was = p.gather(None);
        let new = with_adaptive(true, || p.gather(None));
        assert!(new.fallback_list.as_ref().is_some_and(|l| l.adaptive.is_some()), "built");
        let (mut old_sum, mut new_sum) = (0f64, 0f64);
        for frame in 1..=FRAMES {
            let inputs = wall(frame, p.vp);
            let (old, _) = run(p, &was, &inputs, frame);
            let (out, counts) = run(p, &new, &inputs, frame);
            let light = |bytes: &[u8]| halves(bytes).enumerate().filter(|(i, _)| i % 4 < 3)
                .map(|(_, h)| f64::from(half_to_f32(h))).sum::<f64>();
            old_sum += light(&old);
            new_sum += light(&out);
            let ([refused, probes], left) = counts.expect("counts read back");
            if frame == 1 {
                eprintln!("adaptive probes: {probes} probes for {refused} refused receivers, {left} left");
                // `wall` takes the surface from the uniform probes' pixels. Those are even
                // (lp_jitter), so each was a receiver too: one a tile is not shaded at all.
                let tiles = SIZE.0.div_ceil(16) * SIZE.1.div_ceil(16);
                assert_eq!(refused, SIZE.0 / 2 * (SIZE.1 / 2) - tiles, "no uniform probe serves anyone");
                assert!(probes > 0 && probes <= SIZE.0.div_ceil(16) * SIZE.1.div_ceil(16));
                assert!(left * 2 < refused, "the probes should serve most of a flat wall");
                let (again, _) = run(p, &new, &inputs, frame);
                assert!(again == out, "the same frame twice");
            }
        }
        // Eight rays a receiver a frame over 64 frames are the reference.
        eprintln!("adaptive probes: {:.4} of the light of the receivers' own rays", new_sum / old_sum);
        assert!(old_sum > 0.);
        assert!((new_sum / old_sum - 1.).abs() < 0.08, "{old_sum} {new_sum}");
    });
}

/// The elected receivers are the processor's (`word`), over the list the usual
/// pass wrote: read through the adaptive atlas, whose tiles with a probe hold light.
#[test]
#[ignore = "requires a hardware ray-query adapter"]
fn lumen_adaptive_probes_stand_in_the_elected_tiles_gpu() {
    play(false, 0., |p| {
        let new = with_adaptive(true, || p.gather(None));
        let frame = 3;
        let inputs = wall(frame, p.vp);
        let view = p.view(&new, &inputs, frame);
        let sets = Sets::new(&view, &new);
        sets.run(&view, p.cache.sample_bind_group(), frame);
        let adaptive = new.fallback_list.as_ref().unwrap().adaptive.as_ref().unwrap();
        let targets = sets.listed.adaptive.get().expect("made by the frame");
        let atlas = read_texture(&p.ctx, adaptive.atlas(targets));
        let grid = (SIZE.0.div_ceil(16), SIZE.1.div_ceil(16));
        let jitter = lp_jitter(frame);
        let words = read_buffer(&p.ctx, adaptive.marks(targets));
        for t in 0..grid.0 * grid.1 {
            let tile = (t % grid.0, t / grid.0);
            // Every shaded half-resolution receiver of the tile is in the list.
            let want = (tile.1 * 8..(tile.1 * 8 + 8).min(SIZE.1 / 2))
                .flat_map(|y| (tile.0 * 8..(tile.0 * 8 + 8).min(SIZE.0 / 2)).map(move |x| (x, y)))
                .filter(|&(x, y)| inputs.normals[(2 * y * SIZE.0 + 2 * x) as usize] >> 30 != 0)
                .map(|hp| word(hp, jitter)).max().unwrap_or(0);
            let got = u32::from_le_bytes(words[4 * t as usize..][..4].try_into().unwrap());
            assert_eq!(got, want, "tile {tile:?}");
            if got != 0 {
                let at = pixel(tile, got, SIZE);
                assert!(at.0 < SIZE.0 && at.1 < SIZE.1);
                let lit = (0..8).any(|y| (0..8).any(|x| {
                    let i = (((tile.1 * 8 + y) * grid.0 * 8 + tile.0 * 8 + x) * 8) as usize;
                    atlas[i..i + 8].iter().any(|&b| b != 0)
                }));
                assert!(lit, "tile {tile:?} has a probe without light");
            }
        }
    });
}
