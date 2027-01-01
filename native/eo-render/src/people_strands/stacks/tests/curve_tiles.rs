//! Admission check only. Use the existing scalp workload, compare all
//! fragments of projected piecewise linear curves with a bounded tile list.
//! Overflow invalidates the entire tile and falls back to visiting all knots.
const SIDE: usize = 96;
const TILE: usize = 8;
const COLS: usize = SIDE / TILE;
const CURVES: usize = 128;
const STRIDE: usize = 17;
const KNOTS: usize = 16;

const KERNEL: &str = r#"
@group(0) @binding(0) var<storage,read_write> result: array<vec4f>;
@group(0) @binding(1) var<storage,read> data: array<u32>;
fn point(k:u32) -> vec2f {
    return vec2f(bitcast<f32>(data[k*2]), bitcast<f32>(data[k*2+1]));
}
fn stroke(p:vec2f, line:u32) -> bool {
    var a = point(line*16);
    for (var i=1u; i<16; i++) {
        let b = point(line*16+i);
        let e = b-a;
        let q = p-a;
        let delta = q - e*clamp(dot(q,e)/max(dot(e,e),1e-10),0.,1.);
        if (dot(delta,delta) <= .5625) { return true; }
        a=b;
    }
    return false;
}
@compute @workgroup_size(1)
fn furnace(@builtin(global_invocation_id) pos:vec3u) {
    let p = vec2f(pos.xy)+.5;
    let at = pos.x+pos.y*96;
    let tile = (pos.y/8*12+pos.x/8)*17+4096;
    var all_hits = 0u;
    var local_hits = 0u;
    for (var i=0u; i<128u; i++) {
        if (stroke(p,i)) { all_hits++; }
    }
    let fallback = data[tile]>16u;
    let n = select(data[tile],128u,fallback);
    for (var i=0u; i<n; i++) {
        var line=i;
        if (!fallback) {line=data[tile+1+i];}
        if (stroke(p,line)) { local_hits++; }
    }
    result[2*at]=vec4f(f32(all_hits),f32(local_hits),f32(n),0.);
}
"#;

#[test]
#[ignore = "GPU coverage comparison against the complete curve list"]
fn nanite_tiled_curve_coverage_in_motion_gpu() {
    let groom = super::scalp(CURVES);
    assert_eq!(groom.control_verts.len(), CURVES * KNOTS);
    let mut previous = Vec::new();
    for (shift, crowded) in [(-9., false), (0., false), (9., false), (0., true)] {
        let mut words = Vec::new();
        let mut tiles = [[0u32; STRIDE]; COLS * COLS];
        for (i, curve) in groom.control_verts.chunks_exact(KNOTS).enumerate() {
            let mut lo = glam::Vec2::splat(f32::INFINITY);
            let mut hi = -lo;
            for (k, v) in curve.iter().enumerate() {
                let scale = if crowded { 7. } else { 455. };
                let p = glam::Vec2::new(
                    48. + scale * v[0] + shift * (1. + k as f32 / 60.),
                    48. - scale * v[1],
                );
                words.extend(p.to_array().map(f32::to_bits));
                lo = lo.min(p - 0.75);
                hi = hi.max(p + 0.75);
            }
            let start = (lo / TILE as f32).floor().max(glam::Vec2::ZERO).as_uvec2();
            let stop = (hi / TILE as f32)
                .floor()
                .min(glam::Vec2::splat(COLS as f32 - 1.))
                .as_ivec2();
            for row in start.y as i32..=stop.y {
                for col in start.x as i32..=stop.x {
                    let entry = &mut tiles[row as usize * COLS + col as usize];
                    let next = entry[0] as usize + 1;
                    if next < STRIDE {
                        entry[next] = i as u32;
                    }
                    entry[0] = next.min(STRIDE) as u32;
                }
            }
        }
        assert_eq!(words.len(), 4096);
        let overflow = tiles.iter().filter(|t| t[0] as usize == STRIDE).count();
        words.extend(tiles.into_iter().flatten());
        let rows = crate::metal_energy_tests::read_grid_with_input(
            KERNEL.into(),
            SIDE as u32,
            SIDE as u32,
            Some((1, bytemuck::cast_slice(&words))),
        )
        .expect("GPU required");
        let mut visits = 0usize;
        let mut covered = 0;
        let mask = rows
            .iter()
            .enumerate()
            .map(|(i, r)| {
                assert_eq!(r[0], r[1], "pixel {i}, shift {shift}");
                visits += r[2] as usize;
                covered += usize::from(r[1] > 0.);
                r[1] as u32
            })
            .collect::<Vec<_>>();
        assert!(covered > 0);
        if crowded {
            assert!(overflow > 0);
        } else {
            assert_eq!(overflow, 0);
            assert!(visits < SIDE * SIDE * CURVES / 4);
            if !previous.is_empty() {
                assert!(mask.iter().zip(&previous).filter(|(x, y)| x != y).count() > 200);
            }
        }
        previous = mask;
        eprintln!(
            "shift={shift}, crowded={crowded}, covered={covered}, curve tests={visits}/{}, fallback tiles={overflow}",
            SIDE * SIDE * CURVES
        );
    }
}
