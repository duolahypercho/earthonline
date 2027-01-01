    // Additional shoots share a cell's soil and growth sample. Preserve the
    // existing flower and weed population. No secondary list or cull dispatch.
    let fill = ol_fill(dist, fract(lb.ring0.w) * 2.);
    if (fill > 0. && is_ring0 && !near_edge && !wall_foot && trunk_clear > .16) {
        let rank = lb_hash_cell(wx_i, wz_i, ring_salt ^ 0x45fadbd7u);
        let count = u32(ceil(max(0., fill - .8 * rank)));
        if (count > 0u) {
            let first = atomicAdd(&lb_args[1], count);
            if (first + count > lb.grid_dims.z) {
                atomicMin(&lb_args[1], lb.grid_dims.z);
                return;
            }
            // Negative scale tags grass-only infill. Its magnitude still controls spread.
            var shoot = lb_make_tuft(vec4f(root, h), packed_n, out_lush, -w_scale, h2);
            for (var k = 0u; k < count; k++) {
                let f = f32(k);
                let jitter = fract(vec2f(h1, rank) + vec2f(.75487766, .56984029) * (f + 1.));
                // Remain in the parent's validated, unpaved mask cell.
                let low = root.xz - fract(local * mask_scale) / mask_scale;
                let candidate = (vec2f(f32(wx_i), f32(wz_i)) + .08 + .84 * jitter) * pitch;
                let xz = clamp(candidate, low + .001, low + (1. / mask_scale - .001));
                let offset = xz - root.xz;
                let sy = root.y - dot(n.xz, offset) / max(.35, n.y);
                shoot.seed = fract(h2 + .381966 * (f + 1.));
                shoot.pos_h = vec4f(xz.x, sy, xz.y, h * mix(.81, 1.14, jitter.y) * sqrt(ol_present(fill, f, rank)));
                lb_tufts[first+k] = shoot;
            }
        }
    }
