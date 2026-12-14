// scene-scale ground-contact occlusion and one diffuse bounce, the
// JS game's post-chain GTAO (`POST_CHAIN_DEFAULTS.ao`: half resolution, 4 m
// radius, 24 samples, at most 48 half-resolution texels of reach, intensity
// 0.9, multi-bounce albedo 0.7, consumer 'material') and its screen-space
// bounce (src/render/lighting/screen-space-bounce.js: the horizon search's
// hidden arcs charged with the radiance of the surface that hid them, as
// fractions of the cosine-weighted hemisphere). Appended to look_common.wgsl.
//
// Runs after the city pass on its depth and its lit HDR colour; the city pass
// of the NEXT frame reads the result through `ao_fetch` (look_light.wgsl),
// reprojected with the camera this pass ran with, and spends it on the
// indirect light only (diffuse x visibility, specular through the horizon
// term, + bounce x diffuse albedo), never on the sun. One frame of lag, as the
// JS (`occlusion-history.js`) has.

@group(0) @binding(0) var<uniform> look: Look;
@group(0) @binding(1) var ao_depth_in: texture_depth_2d;
@group(0) @binding(2) var ao_hdr_in: texture_2d<f32>;
@group(0) @binding(3) var ao_out: texture_storage_2d<rgba16float, write>;
@group(0) @binding(4) var ao_zout: texture_storage_2d<r32float, write>;

const AO_SLICES: i32 = 2;
const AO_STEPS: i32 = 6;
const AO_RADIUS_M: f32 = 4.0;
const AO_MAX_REACH_PX: f32 = 96.0; // 48 half-resolution texels, in full-resolution pixels
const AO_INTENSITY: f32 = 0.9;
// Per-sample radiance ceiling (the JS's exposure-relative clamp): x exposure-1.
const AO_RADIANCE_CAP: f32 = 4.0;
// the canyon-scale sky visibility (`look.ao_params.w`, `--no-sky-vis` keeps the 4 m
// contact term above): the same horizon search out to 30 m and up to 400 full-resolution
// pixels, 9 steps a side, an occluder counting in full to 0.7 of the reach and fading
// out by the reach (1 - (d / R)^4; the contact term's 1 - (d / R)^2 counted a wall 15 m
// away at half) (the t^2 spacing keeps the first ones within a few pixels, so the
// contact term stays), so a street between 20-40 m walls sees the third or half of the sky
// it does (sky view factors of 0.3-0.6 measured at street level in dense downtowns:
// Oke 1981, "Canyon geometry and the nocturnal urban heat island", J. Climatol. 1; Grimmond
// et al. 2001) and takes the light of the walls that hide the rest (the one-bounce term:
// the hidden arcs charged with the lit radiance of what hides them).
const AO_FAR_RADIUS_M: f32 = 30.0;
const AO_FAR_REACH_PX: f32 = 400.0;
const AO_FAR_STEPS: i32 = 9;

fn ao_pos(px: vec2<i32>, dims: vec2<i32>) -> vec4<f32> {
    let p = clamp(px, vec2<i32>(0), dims - 1);
    let d = textureLoad(ao_depth_in, p, 0);
    let uv = (vec2<f32>(p) + 0.5) / vec2<f32>(dims);
    let ndc = vec4<f32>(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0, d, 1.0);
    let w = look.inv_view_proj * ndc;
    // Camera-relative world position; w = raw depth (0 = sky, reverse-Z).
    return vec4<f32>(w.xyz / w.w, d);
}

// Integral of the cosine-weighted slice from the view vector to horizon angle h.
fn ao_arc(h: f32, n: f32) -> f32 {
    return 0.25 * (-cos(2.0 * h - n) + cos(n) + 2.0 * h * sin(n));
}

// sf:INTERIOR_PBR+
/// (`--interior-pbr`) Whether a world point is on the walkable market's ground floor (look.rs
/// `InteriorEnclosure`, its lanes of the look uniform; look_light.wgsl `lk_sm_enclosure`).
fn ao_sm_inside(world: vec3<f32>) -> bool {
    if (look.hemi_ground.w < 0.5 || world.y < look.house_sky.w - 0.3 || world.y > look.fog.w + 0.1) {
        return false;
    }
    let d = world.xz - look.house_sky.yz;
    let lx = dot(d, look.field.zw);
    let lz = dot(d, vec2<f32>(look.rim_dir.w, look.rim.w));
    return lx > -0.2 && lx < 24.2 && lz > -0.2 && lz < 24.2;
}

// sf:end
// sf:INTERIOR_VOLUMES_ALL+
/// (`--interior-volumes`) Whether a world point lies inside an interior volume with `IV_MICRO_AO`.
fn ao_iv_micro_inside(world: vec3<f32>) -> bool {
    let iv = iv_eval(world);
    return iv.weight > 0.05 && (iv.flags & IV_MICRO_AO) != 0u;
}
// sf:end
@compute @workgroup_size(8, 8)
fn ao_main(@builtin(global_invocation_id) gid: vec3<u32>) {
// sf:DRS-
    let half_dims = vec2<i32>(textureDimensions(ao_out));
    let hp = vec2<i32>(gid.xy);
    if (hp.x >= half_dims.x || hp.y >= half_dims.y) {
        return;
    }
    let dims = vec2<i32>(textureDimensions(ao_depth_in));
// sf:DRS+
    let dims = drs_active_dims(textureDimensions(ao_depth_in));
    let half_dims = min(max(dims / 2, vec2<i32>(1)), vec2<i32>(textureDimensions(ao_out)));
    let hp = vec2<i32>(gid.xy);
    if (hp.x >= half_dims.x || hp.y >= half_dims.y) {
        return;
    }
// sf:end
    let px = hp * 2;
    let c = ao_pos(px, dims);
    let fwd = look.cam_fwd.xyz;
    if (c.w <= 0.0) {
        textureStore(ao_out, hp, vec4<f32>(0.0, 0.0, 0.0, 1.0));
        textureStore(ao_zout, hp, vec4<f32>(-1.0));
        return;
    }
    let P = c.xyz;
    let vd = dot(P, fwd);
    textureStore(ao_zout, hp, vec4<f32>(vd));
    // (`--no-underground-cull`, bit 5) inside an enclosed baked station on the legacy path
    // (`--no-interior-volumes`): station pixels do not read `lk_ao` (only `lk_ao_z` is read
    // by `sky_ssr`), so skip the horizon search. When `interior_volumes` is active
    // (`look.lx[21].w > 0.5`), full GTAO + micro-GTAO runs underground.
    if ((u32(look.ao_params.w + 0.5) & 32u) != 0u && look.lx[21].w < 0.5) {
        textureStore(ao_out, hp, vec4<f32>(0.0, 0.0, 0.0, 1.0));
        return;
    }
    // Normal from the depth neighbours, the smaller step on each axis.
    let r = ao_pos(px + vec2<i32>(1, 0), dims).xyz - P;
    let l = P - ao_pos(px - vec2<i32>(1, 0), dims).xyz;
    let d = ao_pos(px + vec2<i32>(0, 1), dims).xyz - P;
    let u = P - ao_pos(px - vec2<i32>(0, 1), dims).xyz;
    let dx = select(l, r, dot(r, r) < dot(l, l));
    let dy = select(u, d, dot(d, d) < dot(u, u));
    var N = normalize(cross(dy, dx));
    let V = normalize(-P);
    if (dot(N, V) < 0.0) {
        N = -N;
    }
    let right = normalize(cross(fwd, vec3<f32>(0.0, 1.0, 0.0)));
    let up = cross(right, fwd);
    // Reach in pixels: 4 m at this depth, at most 48 half-res texels (or the sky visibility's).
    let far = (u32(look.ao_params.w + 0.5) & 8u) != 0u;
    let radius = select(AO_RADIUS_M, AO_FAR_RADIUS_M, far);
    let steps = select(AO_STEPS, AO_FAR_STEPS, far);
    let focal = 1.0 / look.ao_params.y; // tan(fov/2) inverse x half height in pixels (CPU)
    let reach = min(radius * focal / max(vd, 0.1), select(AO_MAX_REACH_PX, AO_FAR_REACH_PX, far));
    // (`--sun-bounce`) the sunlit surfaces' bounce from the far sun map
    // (surfaces_ao_sun.wgsl), beyond the near field the horizon search below
    // gathers where it runs; its own noise, turned per frame.
    var sun_b = vec3<f32>(0.0);
    if (SF_SUN_BOUNCE) {
        let sn = fract(52.9829189 * fract(dot(vec2<f32>(hp) + look.post2.w * 5.588238, vec2<f32>(0.00583715, 0.06711056))));
        sun_b = ao_sun_bounce(P + look.cam_pos.xyz, N, sn * 2.0 * LK_PI, fract(sn * 11.7 + 0.61), reach >= 2.0);
    }
// sf:GARAGE_LIGHTS+
    if (SF_REF_LOOKDEV && look.lx[17].w > 0.05) {
        // (`--ref-lookdev`) Suppress outdoor 2.5D far sun-map bounce inside covered garages so real
        // screen-space indoor color bounce (`bounce`) stands clean without exterior sunlight leaks.
        sun_b = sun_b * (1.0 - smoothstep(0.05, 0.35, look.lx[17].w));
    }
// sf:end
    if (reach < 2.0) {
        textureStore(ao_out, hp, vec4<f32>(sun_b, 1.0));
        return;
    }
    // Interleaved gradient noise, rotated per frame.
    let fi = look.post2.w;
    let noise = fract(52.9829189 * fract(dot(vec2<f32>(hp) + fi * 5.588238, vec2<f32>(0.06711056, 0.00583715))));
    let jitter = fract(noise * 7.13 + 0.37);
// sf:INTERIOR_PBR|INTERIOR_VOLUMES_ALL|GARAGE_LIGHTS+
    // (`--interior-pbr` / `--interior-volumes`) inside an interior with micro-GTAO within 10 m:
    // close-range 4 mm..45 cm crevices (shelf lips, stair treads, benches, fare-gate bases);
    // (`--garage-cinematic`) tyres, wheel stops, column plinths, curbs and bollards on covered decks.
    var interior_macro = false;
    var macro_far = 10.0;
// sf:end
// sf:INTERIOR_PBR+
    interior_macro = interior_macro || (vd < 10.0 && ao_sm_inside(P + look.cam_pos.xyz));
// sf:end
// sf:INTERIOR_VOLUMES_ALL+
    let iv_world_p = P + look.cam_pos.xyz;
    let iv_here = iv_eval(iv_world_p);
    let iv_in = iv_here.weight > 0.05;
    let iv_micro_reach_m = select(10.0, 14.0, SF_STATION_PATINA && iv_world_p.y < 1.8);
    interior_macro = interior_macro || (vd < iv_micro_reach_m && iv_in && (iv_here.flags & IV_MICRO_AO) != 0u);
    if (iv_here.seal_sun > 0.0) {
        sun_b = sun_b * (1.0 - iv_here.seal_sun);
    }
// sf:end
// sf:GARAGE_LIGHTS+
    if (SF_GARAGE_CINEMATIC && vd < 14.0 && look.lx[17].w > 0.05) {
        interior_macro = true;
        macro_far = select(14.0, 16.0, SF_REF_LOOKDEV);
    }
    if (SF_REF_LOOKDEV && !SF_PHOTOREAL && vd < 11.0 && !interior_macro) {
        // (`--ref-lookdev`) near-field 2.5 mm contact crevices outdoors too (tires, curbs, feet);
        // `--photoreal`'s own outdoor contact bias (below) takes precedence when on.
        interior_macro = true;
        macro_far = 11.0;
    }
// sf:INTERIOR_PBR|INTERIOR_VOLUMES_ALL|GARAGE_LIGHTS+
    // (`--photoreal` / `--optics-pbr`) 4 mm..30 mm over 1.5..16 m: tyre, shoe, kerb and arch-base contact crevices
    let gc_outdoor_bias = select(select(0.03, mix(0.005, 0.03, smoothstep(1.5, 22.0, vd)), SF_GAME_CINEMATIC), mix(0.004, 0.03, smoothstep(1.5, 16.0, vd)), SF_PHOTOREAL || SF_OPTICS_PBR);
    // (`--garage-cinematic`, `--ref-lookdev`) a tighter near bias and a 0.026 far end; both off: as before.
    let near_bias = select(0.004, 0.0022, SF_REF_LOOKDEV);
    let far_bias = select(0.03, 0.026, SF_GARAGE_CINEMATIC || SF_REF_LOOKDEV);
    let tan_bias = select(gc_outdoor_bias, mix(near_bias, far_bias, smoothstep(0.5, macro_far * 0.8, vd)), interior_macro);
    let macro_reach = select(0.0, min(0.45 * focal / max(vd, 0.1), 42.0), interior_macro);
    var macro_vis = 0.0;
// sf:end
// sf:INTERIOR_PBR|INTERIOR_VOLUMES_ALL|GARAGE_LIGHTS-
    let gc_tan_bias = select(select(0.03, mix(0.005, 0.03, smoothstep(1.5, 22.0, vd)), SF_GAME_CINEMATIC), mix(0.004, 0.03, smoothstep(1.5, 16.0, vd)), SF_PHOTOREAL || SF_OPTICS_PBR); // (`--photoreal` / `--optics-pbr`: 4 mm..30 mm over 1.5..16 m)
// sf:end
    var vis = 0.0;
    var bounce = vec3<f32>(0.0);
    var norm = 0.0;
    let ao_slices = select(AO_SLICES, 4, SF_REF_LOOKDEV && look.lx[17].w > 0.05);
    for (var s = 0; s < ao_slices; s = s + 1) {
        let phi = (f32(s) + noise) * (LK_PI / f32(ao_slices));
        let dir = vec2<f32>(cos(phi), sin(phi));
        // The slice direction in camera-relative world space (screen y is down).
        let D = normalize(right * dir.x - up * dir.y);
        let ortho = D - V * dot(D, V);
        let axis = normalize(cross(ortho, V));
        let pn = N - axis * dot(N, axis);
        let plen = length(pn);
        if (plen < 1e-4) {
            continue;
        }
        let cos_n = clamp(dot(pn / plen, V), -1.0, 1.0);
        let n = sign(dot(ortho, pn)) * acos(cos_n);
        var slice_vis = 0.0;
// sf:INTERIOR_PBR|INTERIOR_VOLUMES_ALL|GARAGE_LIGHTS+
        var slice_mvis = 0.0;
// sf:end
        var slice_b = vec3<f32>(0.0);
        for (var side = 0; side < 2; side = side + 1) {
            let sg = select(-1.0, 1.0, side == 1);
            // Horizon angle on this side, measured from V; starts fully open.
            var h = n + sg * 0.5 * LK_PI;
            for (var j = 0; j < steps; j = j + 1) {
                let t = (f32(j) + jitter) / f32(steps);
                let off = dir * sg * (t * t * reach + 1.0);
                let sp = px + vec2<i32>(round(off));
                let S = ao_pos(sp, dims);
                if (S.w <= 0.0) {
                    continue;
                }
                let delta = S.xyz - P;
                let dist = length(delta);
                if (dist < 1e-3) {
                    continue;
                }
                // Coplanar detail (paint lifted 12 mm, a kerb lip seen edge-on)
                // is not an occluder: under 3 cm above the tangent plane is open.
// sf:INTERIOR_PBR|INTERIOR_VOLUMES_ALL|GARAGE_LIGHTS-
                if (dot(delta, N) < gc_tan_bias) {
// sf:INTERIOR_PBR|INTERIOR_VOLUMES_ALL|GARAGE_LIGHTS+
                if (dot(delta, N) < tan_bias) { // (`--interior-pbr` / `--interior-volumes` / `--game-cinematic` / `--garage-cinematic`: 4-5 mm up close)
// sf:end
                    continue;
                }
                let q = (dist * dist) / (radius * radius);
                let fall = clamp(1.0 - select(q, q * q, far), 0.0, 1.0);
                if (fall <= 0.0) {
                    continue;
                }
                // The sample's angle from V within the slice.
                let cs = dot(delta / dist, V);
                let ang = sg * acos(clamp(cs, -1.0, 1.0));
                // Fade the far samples toward the open horizon.
                let open = n + sg * 0.5 * LK_PI;
                let cand = mix(open, ang, fall);
                let tighter = select(cand > h, cand < h, side == 1);
                if (tighter) {
                    let ch = clamp(cand, n - 0.5 * LK_PI, n + 0.5 * LK_PI);
                    let w = abs(ao_arc(h, n) - ao_arc(ch, n));
                    let hs = textureLoad(ao_hdr_in, clamp(sp, vec2<i32>(0), dims - 1), 0);
                    var rad = min(hs.rgb, vec3<f32>(AO_RADIANCE_CAP));
// sf:INTERIOR_VOLUMES_ALL+
                    if (iv_in) {
                        // Reject HDR emissive sources (ceiling tubes, LED arrival boards, lightboxes)
                        // from 2-slice stochastic GTAO color bounce and soft-clamp remaining diffuse
                        // bounce by exposure-relative peak RGB channel so ceilings, beams, and tile
                        // walls stay free of white/orange fireflies while crevice `ao_out.a` stays full.
                        let iv_inv_exp = 1.0 / max(look.key.w, 0.25);
                        let hs_pk = max(hs.r, max(hs.g, hs.b));
                        let em_keep = smoothstep(1.05 * iv_inv_exp, 0.65 * iv_inv_exp, hs_pk);
                        let iv_cap = 0.18 * iv_inv_exp;
                        let r_pk = max(rad.r, max(rad.g, rad.b));
                        if (r_pk > 1e-5) {
                            rad = rad * ((iv_cap / (r_pk + iv_cap)) * em_keep);
                        }
                    }
// sf:end
// sf:SUPERMARKET+
                    // (`--gas-station`, `--supermarket`) Exposure-relative bounce cap: marked opaque
                    // emissives (`hs.a ~ 0.25`: canopy LEDs, lightboxes, wall sconces, neon signs)
                    // stay at 3% display white (matching `SL_AO_CAP_HELD`), and all other pixels
                    // stay within 55% display white so 2-slice stochastic GTAO bounce never stamps
                    // white or colored salt-and-pepper fireflies onto walls, ceilings, or concrete.
                    let ao_white = 0.6 / max(look.key.w, 1e-4);
                    if (abs(hs.a - 0.25) < 0.01) {
                        rad = min(rad, vec3<f32>(0.03 * ao_white));
                    } else {
                        rad = min(rad, vec3<f32>(min(AO_RADIANCE_CAP, 0.55 * ao_white)));
                    }
// sf:end
                    if (SL_AO_BOUND && abs(hs.a - SL_AO_MARK) < 0.004) {
                        // (`--signal-light`, props.rs `SL_AO_MARK`) a signal's lens or lit visor: its light no
                        // brighter than SL_AO_CAP of the display's white (a few samples of a source many times
                        // it speckled the walls; the lens drawn as before reached them at about this)
                        rad = min(rad, vec3<f32>(SL_AO_CAP * 0.6 / max(look.key.w, 1e-6)));
                    }
                    if (SF_LANDMARK_ACCESS && deck_in_player(S.xyz + look.cam_pos.xyz)) {
                        rad = vec3<f32>(0.0); // the player's body on a landmark deck (landmarks_deck.wgsl)
                    }
                    slice_b = slice_b + w * rad;
                    h = ch;
                }
            }
            // The visible arc on this side (GTAO's IntegrateArc at the horizon).
            slice_vis = slice_vis + ao_arc(h, n);
// sf:INTERIOR_PBR|INTERIOR_VOLUMES_ALL|GARAGE_LIGHTS+
            if (interior_macro && macro_reach >= 2.0) {
                var hm = n + sg * 0.5 * LK_PI;
                let m_open = hm;
                for (var mj = 0; mj < 4; mj = mj + 1) {
                    let mt = (f32(mj) + jitter) / 4.0;
                    let moff = dir * sg * (mt * mt * macro_reach + 1.0);
                    let msp = px + vec2<i32>(round(moff));
                    let mS = ao_pos(msp, dims);
                    if (mS.w <= 0.0) {
                        continue;
                    }
                    let mdelta = mS.xyz - P;
                    let mdist = length(mdelta);
                    if (mdist < 1e-3 || dot(mdelta, N) < tan_bias) {
                        continue;
                    }
                    let mq = (mdist * mdist) / (0.45 * 0.45);
                    let mfall = clamp(1.0 - mq, 0.0, 1.0);
                    if (mfall <= 0.0) {
                        continue;
                    }
                    let mcs = dot(mdelta / mdist, V);
                    let mang = sg * acos(clamp(mcs, -1.0, 1.0));
                    let mcand = mix(m_open, mang, mfall);
                    let mtighter = select(mcand > hm, mcand < hm, side == 1);
                    if (mtighter) {
                        hm = clamp(mcand, n - 0.5 * LK_PI, n + 0.5 * LK_PI);
                    }
                }
                slice_mvis = slice_mvis + ao_arc(hm, n);
            }
// sf:end
        }
        // Normalised by the slice's own unoccluded integral, so visibility and
        // the bounce weights are fractions of the cosine-weighted hemisphere.
        let open_total = ao_arc(n + 0.5 * LK_PI, n) + ao_arc(n - 0.5 * LK_PI, n);
        vis = vis + plen * slice_vis;
// sf:INTERIOR_PBR|INTERIOR_VOLUMES_ALL|GARAGE_LIGHTS+
        if (interior_macro && macro_reach >= 2.0) {
            macro_vis = macro_vis + plen * slice_mvis;
        }
// sf:end
        bounce = bounce + plen * slice_b;
        norm = norm + plen * open_total;
    }
    if (norm > 1e-4) {
        vis = clamp(vis / norm, 0.0, 1.0);
// sf:INTERIOR_PBR|INTERIOR_VOLUMES_ALL|GARAGE_LIGHTS+
        if (interior_macro && macro_reach >= 2.0) {
            var mv = clamp(macro_vis / norm, 0.0, 1.0);
            if (SF_REF_LOOKDEV) {
                mv = pow(mv, 1.24);
            }
            var mw = 1.0 - smoothstep(macro_far * 0.4, macro_far, vd);
            if (SF_STATION_PATINA && (P.y + look.cam_pos.y) < 1.8) {
                // Darken close-range crevices in damp ground depressions, stair riser-tread corners,
                // wall-floor coves, and under-escalator pockets out to 14 m.
                mv = pow(mv, 1.38);
                mw = 1.0 - smoothstep(5.5, 14.0, vd);
            }
            vis = min(vis, mix(1.0, mv, mw));
        }
// sf:end
        bounce = bounce / norm;
    } else {
        vis = 1.0;
    }
    if (SF_PHOTOREAL) {
        // (`--photoreal`) a stronger contact occlusion, deeper under overcast
        let ph_ov = clamp(look.wx.x, 0.0, 1.0);
        let ao_int = min(AO_INTENSITY * mix(1.18, 1.36, ph_ov), 1.55);
        vis = pow(clamp(1.0 - ao_int * (1.0 - vis), 0.0, 1.0), mix(1.12, 1.55, ph_ov));
    } else {
        vis = 1.0 - AO_INTENSITY * (1.0 - vis);
    }
// sf:CANOPY_LIGHT+
    // (`--canopy-light`, canopy.rs) the crowns over the point: the sky they hide (where the
    // search above found the crown too, the stronger of the two, not their product) and the
    // sun they scatter down through their leaves on its bounce.
    let cn_over = ao_canopy(P + look.cam_pos.xyz, N);
    vis = min(vis, 1.0 - cn_over.w);
    sun_b = sun_b + cn_over.rgb;
// sf:end
    textureStore(ao_out, hp, vec4<f32>(bounce + sun_b, vis));
}
