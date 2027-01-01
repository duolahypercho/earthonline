// the landmark surfaces (src/render/materials/landmark-surface.js,
// `paintedSteel` and `concrete`) and the set's fog cap (landmark-set.js
// `landmarkFog`), appended to the city shader after draw.wgsl, look_light
// and facade_age (look.rs `city_shader_source`). Constants LM_* are
// generated from the JS tables (landmarks.rs `landmarks_constants_wgsl`).
//
// Every term is a function of the fragment's world position and face frame,
// with the landmark's anchor (material params.zw) as the noise origin. The
// JS takes the bump's height derivatives with dFdx / dFdy; the branch here is
// not in uniform control flow, so the height is differenced at the pixel's
// neighbours (world + dpdx, world + dpdy, taken by the caller).

fn lm_pcg(u: u32) -> u32 {
    let state = u * 747796405u + 2891336453u;
    let word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
    return (word >> 22u) ^ word;
}

fn lm_cell_hash(c: vec3<f32>) -> f32 {
    let x = u32(c.x + 32768.0);
    let y = u32(c.y + 32768.0);
    let z = u32(c.z + 32768.0);
    return f32(lm_pcg(x ^ lm_pcg(y ^ lm_pcg(z)))) * (1.0 / 4294967296.0);
}

// Value noise in [-1, 1] over unit cells, cubic between the corner hashes.
fn lm_noise(p: vec3<f32>) -> f32 {
    let i = floor(p);
    let f = fract(p);
    let u = f * f * (3.0 - 2.0 * f);
    let x00 = mix(lm_cell_hash(i + vec3<f32>(0.0, 0.0, 0.0)), lm_cell_hash(i + vec3<f32>(1.0, 0.0, 0.0)), u.x);
    let x10 = mix(lm_cell_hash(i + vec3<f32>(0.0, 1.0, 0.0)), lm_cell_hash(i + vec3<f32>(1.0, 1.0, 0.0)), u.x);
    let x01 = mix(lm_cell_hash(i + vec3<f32>(0.0, 0.0, 1.0)), lm_cell_hash(i + vec3<f32>(1.0, 0.0, 1.0)), u.x);
    let x11 = mix(lm_cell_hash(i + vec3<f32>(0.0, 1.0, 1.0)), lm_cell_hash(i + vec3<f32>(1.0, 1.0, 1.0)), u.x);
    return mix(mix(x00, x10, u.y), mix(x01, x11, u.y), u.z) * 2.0 - 1.0;
}

fn lm_ss(e0: f32, e1: f32, x: f32) -> f32 {
    let t = clamp((x - e0) / (e1 - e0), 0.0, 1.0);
    return t * t * (3.0 - 2.0 * t);
}

fn lm_line(c: f32, pitch: f32) -> f32 {
    let f = fract(c / pitch);
    return min(f, 1.0 - f) * pitch;
}

// `fadeByFootprint`: full strength until a quarter of the pitch per pixel, gone at 0.08.
fn lm_fade(footprint: f32, pitch: f32) -> f32 {
    return lm_ss(pitch * 0.25, pitch * 0.08, footprint);
}

fn lm_steel_height(uv: vec2<f32>) -> vec2<f32> {
    let seam_x = lm_line(uv.x, LM_PS_PLATE_U);
    let seam_y = lm_line(uv.y, LM_PS_PLATE_V);
    let seam = (1.0 - lm_ss(0.0, 0.02, min(seam_x, seam_y))) * -LM_PS_SEAM_DEPTH;
    let along = lm_line(uv.x, LM_PS_RIVET_PITCH);
    let across = abs(seam_y - 0.06);
    var rivet = lm_ss(LM_PS_RIVET_RADIUS, 0.0, length(vec2<f32>(along, across))) * LM_PS_RIVET_HEIGHT;
    if (LM_STEEL_PLATES) {
        // a row each side of the upright seams, where each course of plates has them.
        let ux = uv.x + LM_PS_PLATE_U * LM_SP_K * lm_cell_hash(vec3<f32>(floor(uv.y / LM_PS_PLATE_V), 3.0, 7.0));
        let up = vec2<f32>(abs(lm_line(ux, LM_PS_PLATE_U) - 0.06), lm_line(uv.y, LM_PS_RIVET_PITCH));
        rivet = max(rivet, lm_ss(LM_PS_RIVET_RADIUS, 0.0, length(up)) * LM_PS_RIVET_HEIGHT);
    }
    return vec2<f32>(seam, rivet);
}

fn lm_concrete_height(uv: vec2<f32>) -> f32 {
    let joint = min(lm_line(uv.y, LM_CO_LIFT_M), lm_line(uv.x, LM_CO_FORM_M));
    return (1.0 - lm_ss(0.0, 0.025, joint)) * -LM_CO_JOINT_DEPTH;
}

// Mikkelsen's surface-gradient bump in world space, from the height at the
// pixel and its two neighbours.
fn lm_bump(n: vec3<f32>, dpx: vec3<f32>, dpy: vec3<f32>, h: f32, hx: f32, hy: f32) -> vec3<f32> {
    let r1 = cross(dpy, n);
    let r2 = cross(n, dpx);
    let det = dot(dpx, r1);
    let grad = sign(det) * ((hx - h) * r1 + (hy - h) * r2);
    let b = abs(det) * n - grad;
    if (dot(b, b) < 1e-24) {
        return n;
    }
    return normalize(b);
}

// The surface of a landmark material (`lm_kind`), then its floodlights at
// night (LM_F_FLOOD).
fn lm_surface(s: ptr<function, Surface>, m: Material, world: vec3<f32>, n: vec3<f32>, dpx: vec3<f32>, dpy: vec3<f32>, bank_distance: f32) {
    lm_surface_kind(s, m, world, n, dpx, dpy, bank_distance);
// sf:CLADDING_FINISH+
    if (lm_kind(m.flags) == 6u && (*s).albedo.r - (*s).albedo.b <= LM_GC_WARM_FROM * max((*s).albedo.r, 1e-3)) {
        // Finish the scanned sheet before evaluating its projectors.
        lk_sheet = true;
        return;
    }
// sf:SKIP_CLADDING_FLOOD&!CLADDING_FINISH+
    if (lm_kind(m.flags) == 6u && (*s).albedo.r - (*s).albedo.b <= LM_GC_WARM_FROM * max((*s).albedo.r, 1e-3)) {
        return;
    }
// sf:end
    let before_flood = rm_emit;
    if (LM_V3) {
        lm_flood3(s, m, world); // projector rigs (eo-landmarks towers3.rs)
    } else {
        lm_flood(s, m, world, n);
    }
    if (CL_ON) {
        rm_emit = before_flood + cl_recolor(rm_emit - before_flood, world, n, max(length(dpx), length(dpy))); // (`--city-lights`)
    }
}

// A landmark material's surface kind: flag bits 25-27, and bit 31 its
// fourth (eo-render landmarks.rs `surface_flags`).
fn lm_kind(flags: u32) -> u32 {
    return ((flags >> LM_SURFACE_SHIFT) & 7u) | ((flags >> LM_SURFACE_HIGH_SHIFT) & 8u);
}

// The surface kinds: 1 painted steel, 2 cast concrete, 3 the seawall, 4-6
// the landmark buildings' (below), 7 the authored facade (`lm_authored`), 8
// the Golden Gate's far item. `n` faces the camera; `world` is the fragment.
fn lm_surface_kind(s: ptr<function, Surface>, m: Material, world: vec3<f32>, n: vec3<f32>, dpx: vec3<f32>, dpy: vec3<f32>, bank_distance: f32) {
    let kind = lm_kind(m.flags);
    if (kind == 1u) {
        (*s).env = ENV_PAINTED_METAL;
    }
    if (kind == 0u) {
        return;
    }
    if (kind == 3u) {
        lm_seawall(s, world, n);
        return;
    }
    if (kind == 7u) {
        if (LM_V4) {
            lm_authored4(s, m, world, n, dpx, dpy); // the fourth pass (eo-app --no-towers4: the third)
        } else if (LM_V3) {
            lm_authored3(s, m, world, n, dpx, dpy); // the third pass (eo-app --no-towers3: the previous)
        } else {
            lm_authored(s, m, world, n, dpx, dpy);
        }
        return;
    }
    if (kind == LM_GARDEN_SOIL && SF_PARK_MATERIALS) {
        park_garden_soil(s, world, dpx, dpy, bank_distance);
        return;
    }
    if (kind >= LM_LAKE && kind <= LM_LITTORAL) {
        if (kind == LM_LITTORAL) { park_littoral(s, world, dpx, dpy, bank_distance); return; }
        if (kind == LM_LAKE) { park_lake(s, world, dpx, dpy); return; }
        if (SF_PARK_MATERIALS) {
            if (kind == LM_PARK_TRAIL) {
                let canopy = (*s).albedo.b;
                let edge = min(bank_distance, (*s).albedo.g) * (16.0/0.48);
                if (m.thin_absorption > 0.5) { (*s).albedo = m.base.rgb; }
                if (SF_PARK_MARGINS) {
                    let mapped = park_margin_sample(world.xz);
                    let distance = select(select(max(0.0,-mapped.x),3.0,mapped.x>2.94),edge*0.48,m.thin_absorption>0.5);
                    park_tread(s,world,n,dpx,dpy,i32(m.rough_flatten),canopy,distance);
                    if (SF_PARK_UPPER_TRACK && mapped.w < 0.0 && (i32(m.rough_flatten) == 2 || i32(m.rough_flatten) == 3)) {
                        park_upper_track(s,world,n,dpx,dpy,mapped);
                    }
                } else {
                    park_trail(s, world, n, dpx, dpy, i32(m.rough_flatten));
                    if (SF_PARK_AERIAL_GROUND) { park_aerial_tread(s,world,dpx,dpy,i32(m.rough_flatten),canopy); }
                }
                if (!SF_PARK_MARGINS && m.thin_absorption > 0.5 && edge < 0.995) {
                    park_verge(s, world, dpx, dpy, edge, canopy);
                }
            }
            if (kind == LM_PARK_PATH) {
                let finish = i32(m.rough_flatten);
                if (SF_PARK_MARGINS) {
                    let m = park_margin_sample(world.xz);
                    if (finish == PARK_CYCLE_ASPHALT && m.w > 0.5) {
                        park_path(s,world,n,dpx,dpy,finish);
                        if (SF_PARK_AERIAL_GROUND) { park_aerial_tread(s,world,dpx,dpy,finish,0.2); }
                        park_mown_contact(s,world,dpx,dpy,m.x,false);
                    } else {
                        park_tread(s,world,n,dpx,dpy,finish,0.2,select(max(-m.x,0.0),3.0,m.x>2.94));
                    }
                } else {
                    park_path(s, world, n, dpx, dpy, finish);
                    if (SF_PARK_AERIAL_GROUND) { park_aerial_tread(s,world,dpx,dpy,finish,0.2); }
                }
            }
            if (kind == LM_LAKE_STONE) { park_lake_stone(s, world, n, dpx, dpy); }
            if (kind == LM_PARK_STONE) { park_masonry(s, world, n, dpx, dpy); }
        }
        return;
    }
// sf:LIFT_CAR+
    if (lift_finish(m) >= 0) {
        return; // a lift car's finishes (lift_car.wgsl `lift_surface`), carried on the far item's kind
    }
// sf:end
    if (kind == 8u) {
        // the Golden Gate's far item: only the towers' floodlighting (and, with
        // `finish`, the sea's light on its faces turned down).
        if (LM_AGE_MATTE_ON || LM_AGE_FADE_ON) {
            lm_gg_age_far(s, n);
        }
        rm_emit = rm_emit + lm_floodlit(world, n, (*s).albedo);
        if (LM_FINISH_ON) {
            (*s).ao = (*s).ao * lm_bridge_sky_vis(world, n);
            rm_emit = rm_emit + lm_bridge_bounce(world, n, (*s).albedo, (*s).ao);
            lm_rim_vis = lm_bridge_rim();
        }
        return;
    }
    if (kind >= 4u) {
        lm_building_surface(s, m, kind, world, n, dpx, dpy);
        return;
    }
    let local = world - vec3<f32>(m.params.z, 0.0, m.params.w);
    let fr = fa_frame(n);
    let uv = vec2<f32>(dot(world, fr.t), dot(world, fr.b));
    let du = vec2<f32>(dot(dpx, fr.t), dot(dpx, fr.b));
    let dv = vec2<f32>(dot(dpy, fr.t), dot(dpy, fr.b));
    let footprint = ((abs(du.x) + abs(dv.x)) + (abs(du.y) + abs(dv.y))) * 0.5;
    let up = n.y;
    let vertical = clamp(1.0 - abs(up), 0.0, 1.0);
    // a bridge's own coat (eo-landmarks suspension.rs `finish_material`).
    let bridge = m.rough_flatten > 0.5;
    if (kind == 1u) {
        let c0_raw = (*s).albedo;
        if (bridge) {
            if (lm_is_gg(world)) {
                // Golden Gate deck lamp lenses (amber acrylic `0xc2a146` & south-approach tall
                // luminaire `0xb9b7a6`): keep clean glass optics (no steel rust/rivets) and emit
                // subtle physically scaled HDR bloom at dusk/night (PNNL-21894).
                let c_gg = dot(world.xz - LM_GG_ORIGIN, LM_GG_AXIS);
                let above_deck = world.y - lm_gg_deck_top(c_gg);
                let is_amber_lens = above_deck > 4.0 && c0_raw.r > 0.40 && c0_raw.g > 0.25 && c0_raw.g > c0_raw.r * 0.50 && c0_raw.b < 0.14;
                let is_tall_lens = above_deck > 6.0 && c0_raw.r > 0.38 && c0_raw.g > 0.36 && c0_raw.b > 0.28 && abs(c0_raw.r - c0_raw.g) < 0.08;
                if (is_amber_lens || is_tall_lens) {
                    (*s).rough = 0.18;
                    (*s).metal = 0.0;
                    (*s).env = 0;
                    let lamps = skyu.night.x;
                    if (lamps > 0.001) {
                        let face_cd = select(LM_GG_LENS_CD.y, LM_GG_LENS_CD.x, n.y < -0.45);
                        let raw_hdr = face_cd * skyu.bloom_w2.z * 0.22;
                        let bloom_hdr = clamp(raw_hdr, select(0.85, 1.85, n.y < -0.45), select(1.80, 3.80, n.y < -0.45));
                        let lens_rgb = select(vec3<f32>(1.04, 0.98, 0.86), LM_GG_LENS_RGB, is_amber_lens);
                        rm_emit = rm_emit + lens_rgb * (bloom_hdr * lamps) * src_on();
                    }
                    return;
                }
            } else {
                // Bay Bridge West Span lower-deck linear LED luminaire diffusers (`0xe2e6e5`):
                // skip steel paint weathering and emit crisp HDR luminance for covered-deck bloom.
                let c_bay = dot(world.xz - LM_BAY_ORIGIN, LM_BAY_AXIS);
                let dh_bay = lm_bay_deck_top(c_bay) - world.y;
                let is_bay_lens = n.y < -0.75 && dh_bay > 0.35 && dh_bay < LM_BAY_DECK[6] - 1.2 && c0_raw.r > 0.55 && c0_raw.g > 0.55 && c0_raw.b > 0.55;
                if (is_bay_lens) {
                    (*s).rough = 0.22;
                    (*s).metal = 0.0;
                    (*s).env = 0;
                    let cov_on = max(skyu.night.x, 0.70);
                    let hdr = clamp(LM_BAY_LOWER_LENS_CD * skyu.bloom_w2.z * 0.30, 1.85, 3.60);
                    rm_emit = rm_emit + LM_BAY_LOWER_LENS_RGB * (hdr * cov_on) * src_on();
                    return;
                }
            }
        }
        // the bridges' paint is renewed panel by panel and touched up: its
        // tone wanders little over a member (a fifth of the landmark steel's
        // 9 m patches, half its 2.6 m ones), where the landmark mottle drew blotches.
        let kp = select(1.0, 0.2, bridge);
        let kf = select(1.0, 0.5, bridge);
        let tone = lm_noise(local / LM_PS_PATCH_M) * LM_PS_PATCH_TONE * kp
            + lm_noise(local / LM_PS_FINE_PATCH_M + vec3<f32>(13.1, 7.7, 3.3)) * LM_PS_FINE_PATCH_TONE * kf;
        // Salt grime: darkest at the water, gone by grimeHeightM over it.
        let grime = mix(LM_PS_GRIME_TONE, 1.0, lm_ss(0.0, LM_PS_GRIME_HEIGHT_M, world.y));
        var streak = lm_noise(vec3<f32>(uv.x * 1.7, uv.y * 0.07, 0.0)) * LM_PS_STREAK_TONE * vertical;
        if (LM_STEEL_PLATES) {
            streak = streak * (1.0 - LM_SP_CALM * LM_SP_K);
        }
        let chalk = lm_ss(0.4, 0.95, up) * LM_PS_CHALK_TONE;
        (*s).albedo = (*s).albedo * (vec3<f32>((1.0 + tone - abs(streak)) * grime) + chalk);
        if (bridge) {
            (*s).albedo = (*s).albedo * lm_bridge_plating(uv, du, dv, vertical);
            if (LM_STEEL_PLATES) {
                lm_steel_plates(s, world, uv, du, dv, footprint, vertical);
            }
            (*s).ao = (*s).ao * lm_gg_deck_contact(world) * lm_bridge_sky_vis(world, n);
            lm_key_vis = lm_deck_key(world);
            lm_rim_vis = lm_bridge_rim();
            if (LM_WEATHER_ON) {
                lm_weather(s, world, local, n, uv, du, dv, footprint, vertical);
            }
            if (LM_LEGCELLS_ON && lm_is_gg(world)) {
                let sh = lm_gg_self_shade(world, n, footprint);
                lm_key_vis = lm_key_vis * sh.x;
                (*s).ao = (*s).ao * sh.y;
            }
            if ((LM_AGE_FADE_ON || LM_AGE_GRIME_ON || LM_AGE_UNDER_ON) && lm_is_gg(world)) {
                let ud = lm_gg_under(world, n);
                if (LM_AGE_UNDER_ON) {
                    lm_key_vis = lm_key_vis * ud.y;
                    (*s).ao = (*s).ao * ud.z;
                }
                lm_gg_age_paint(s, world, n, uv, footprint, vertical, ud.x);
            }
            if (LM_STEEL_PLATES) {
                lm_paint_age(s, world, n, uv, footprint, vertical);
            }
        }
        if (LM_PAINT_WEATHER) {
            lm_paint_weather(s, world, n, uv, footprint, vertical);
        }
        let fs = lm_fade(footprint, LM_PS_PLATE_U);
        let fr2 = lm_fade(footprint, LM_PS_RIVET_PITCH);
        var h0 = vec2<f32>(0.0, 0.0);
        if (fs + fr2 > 0.0) {
            h0 = lm_steel_height(uv);
            let hx = lm_steel_height(uv + du);
            let hy = lm_steel_height(uv + dv);
            (*s).n = lm_bump(n, dpx, dpy, h0.x * fs + h0.y * fr2, hx.x * fs + hx.y * fr2, hy.x * fs + hy.y * fr2);
        }
        // (the bridges' coat a quarter of the landmark steel's roughness spread:
        // one film, renewed as one; its patches under 0.5 took the sky's sharp
        // reflection and drew the clouds on the struts.)
        let spread = LM_PS_ROUGH_SPREAD * select(1.0, 0.25, bridge);
        (*s).rough = clamp((*s).rough + lm_noise(local / (LM_PS_PATCH_M * 0.7) + vec3<f32>(5.1, 2.3, 9.4)) * spread
            + chalk / max(1e-3, LM_PS_CHALK_TONE) * LM_PS_CHALK_ROUGH, 0.2, 0.95);
        if (bridge && LM_AGE_MATTE_ON && lm_is_gg(world)) {
            // (`matte`) Distant chalked acrylic stays flat (`LM_AGE_ROUGH`), while close-range
            // riveted tower steel collars, cable bands, plate crevices, and stainless walkway
            // hardware retain crisp micro-specular contrast & directional sun glints.
            let is_bare_hw = c0_raw.b > c0_raw.r * 0.65 && abs(c0_raw.r - c0_raw.b) < 0.09;
            if (is_bare_hw) {
                (*s).rough = clamp(0.34 + 0.08 * clamp(tone * 4.0, -1.0, 1.0), 0.26, 0.48);
                (*s).metal = max((*s).metal, 0.65);
            } else {
                let rivet_crown = clamp(h0.y / max(LM_PS_RIVET_HEIGHT, 1e-4), 0.0, 1.0) * fr2;
                let seam_crev = clamp(-h0.x / max(LM_PS_SEAM_DEPTH, 1e-4), 0.0, 1.0) * fs;
                let c_gg = dot(world.xz - LM_GG_ORIGIN, LM_GG_AXIS);
                let deck_band = 1.0 - lm_ss(3.5, 10.0, abs(world.y - lm_gg_deck_top(c_gg)));
                let near_spec = lm_fade(footprint, 0.28);
                // (`--steel-plates`) an old coat, not a chalk board: 0.66.
                let aged_rough = select(LM_AGE_ROUGH, mix(LM_AGE_ROUGH, 0.66, LM_PA_K), LM_STEEL_PLATES);
                let collar_floor = mix(aged_rough, 0.56, near_spec * (0.60 * deck_band + 0.30 * lm_ss(0.35, 0.85, abs(n.y))));
                (*s).rough = clamp(max((*s).rough, collar_floor) - 0.38 * rivet_crown + 0.09 * seam_crev, 0.34, 0.96);
                (*s).ao = (*s).ao * (1.0 - 0.16 * seam_crev);
            }
        }
        rm_emit = rm_emit + lm_floodlit(world, (*s).n, (*s).albedo);
        if (bridge) {
            rm_emit = rm_emit + lm_bridge_bounce(world, (*s).n, (*s).albedo, (*s).ao);
            if (LM_PROBE != 0u && lm_is_gg(world)) {
                lm_probe(s, world, n);
            }
        }
    } else if (kind == 2u) {
        let tone = lm_noise(local / LM_CO_PATCH_M) * LM_CO_PATCH_TONE;
        let wet = mix(LM_CO_WET_TONE, 1.0, lm_ss(0.0, LM_CO_WET_BAND_M, world.y));
        let streak = lm_noise(vec3<f32>(uv.x * 2.3, uv.y * 0.11, 4.2)) * LM_CO_STREAK_TONE * vertical;
        (*s).albedo = (*s).albedo * vec3<f32>((1.0 + tone - abs(streak)) * wet);
        if (bridge && LM_CONCRETE2_ON) {
            lm_concrete_age(s, world, n, uv, du, dv, footprint, vertical);
            if (LM_AGE_CONCRETE_ON && lm_is_gg(world)) {
                lm_gg_age_concrete(s, world, n, uv, footprint, vertical);
            }
        }
        if (bridge) {
            (*s).ao = (*s).ao * lm_bridge_sky_vis(world, n);
            lm_key_vis = lm_deck_key(world);
            lm_rim_vis = lm_bridge_rim();
            lm_bridge_tide(s, world, vertical);
            rm_emit = rm_emit + lm_bridge_bounce(world, n, (*s).albedo, (*s).ao);
        }
        (*s).rough = clamp(((*s).rough + lm_noise(local / 3.1 + vec3<f32>(1.7, 8.2, 4.4)) * LM_CO_ROUGH_SPREAD)
            * mix(0.75, 1.0, lm_ss(0.0, LM_CO_WET_BAND_M, world.y)), 0.4, 1.0);
        let fj = lm_fade(footprint, LM_CO_LIFT_M);
        // (`pylons`) the Golden Gate's rough-board-formed concrete on its walls.
        let board = bridge && LM_BOARDFORM_ON && vertical > 0.7 && lm_is_gg(world);
        let fb = select(0.0, lm_fade(footprint, LM_GG_BOARD_M[0]), board);
        if (fb > 0.0) {
            (*s).albedo = (*s).albedo * (1.0 + lm_board(world, n).x * fb);
        }
        if (fj > 0.0 || fb > 0.0) {
            let h0 = lm_concrete_height(uv) * fj + lm_board(world, n).y * fb;
            let hx = lm_concrete_height(uv + du) * fj + lm_board(world + dpx, n).y * fb;
            let hy = lm_concrete_height(uv + dv) * fj + lm_board(world + dpy, n).y * fb;
            (*s).n = lm_bump(n, dpx, dpy, h0, hx, hy);
        }
    }
}

// The Golden Gate's concrete cast in "form lumber with the rough side
// against the concrete" (Strauss 1937; `pylons`): horizontal boards
// LM_GG_BOARD_M[0] wide and [1] long, their ends staggered row by row, each
// its own tone (the lumber's grain and its water take-up), the joints
// between rows a shallow ridge. Returns (tone, height) at a point of a wall.
fn lm_board(p: vec3<f32>, n: vec3<f32>) -> vec2<f32> {
    let side = normalize(vec2<f32>(-n.z, n.x) + vec2<f32>(1e-5, 0.0));
    let h = dot(p.xz, side);
    let row = floor(p.y / LM_GG_BOARD_M[0]);
    let seg = floor(h / LM_GG_BOARD_M[1] + fract(row * 0.618));
    let tone = (lm_cell_hash(vec3<f32>(row, seg, 11.0)) - 0.5) * 2.0 * LM_GG_BOARD_TONE;
    let joint = 1.0 - lm_ss(0.0, 0.008, lm_line(p.y, LM_GG_BOARD_M[0]));
    return vec2<f32>(tone, joint * LM_GG_BOARD_RIDGE_M);
}

// the Golden Gate towers' floodlighting at night (eo-landmarks lights.rs
// `gg_floodlit`): on the towers above the deck (the legs and the portal
// struts between them, inside the tower's plan box), the floods' mean
// illuminance LM_FLOOD_LUX from 1.4 x at the deck to 0.6 x at the top, on the
// vertical faces and the undersides (the floods stand below), none on the
// tops; diffuse, in the lamps' scale, with the lamps' switch-on.
fn lm_floodlit(p: vec3<f32>, n: vec3<f32>, albedo: vec3<f32>) -> vec3<f32> {
    if (LM_FLOODS2_ON) {
        return lm_floodlit2(p, n, albedo);
    }
    let lamps = skyu.night.x;
    if (!LM_FLOOD_ON || lamps <= 0.0 || p.y < LM_GG_DECK_Y || p.y > LM_GG_TOP_Y + 1.0) {
        return vec3<f32>(0.0);
    }
    let rel = p.xz - LM_GG_ORIGIN;
    let c = dot(rel, LM_GG_AXIS);
    let sl = dot(rel, vec2<f32>(-LM_GG_AXIS.y, LM_GG_AXIS.x));
    let ct = select(0.0, LM_GG_SPAN, c > LM_GG_SPAN * 0.5);
    if (abs(c - ct) > LM_GG_HALF_ALONG + 1.0 || abs(sl) > LM_GG_HP + LM_GG_HALF_ACROSS + 1.0) {
        return vec3<f32>(0.0);
    }
    let h = clamp((p.y - LM_GG_DECK_Y) / max(LM_GG_TOP_Y - LM_GG_DECK_Y, 1.0), 0.0, 1.0);
    let facing = max(1.0 - abs(n.y), -n.y);
    let e = LM_FLOOD_LUX * (1.4 - 0.8 * h) * facing;
    return albedo * (e / 3.14159265) * skyu.bloom_w2.z * lamps * LM_FLOOD_RGB * src_on();
}

// The box-filtered share of [x - f/2, x + f/2] that lines `w` wide at a
// `pitch` (centred on its multiples) cover: exact at any footprint, so a seam
// pattern goes to its mean (w / pitch) instead of aliasing as it recedes.
fn lm_lines_int(x: f32, pitch: f32, w: f32) -> f32 {
    let y = x + 0.5 * w;
    let k = floor(y / pitch);
    return k * w + clamp(y - k * pitch, 0.0, w);
}

fn lm_lines(x: f32, f: f32, pitch: f32, w: f32) -> f32 {
    let ff = max(f, 1e-4);
    return clamp((lm_lines_int(x + 0.5 * ff, pitch, w) - lm_lines_int(x - 0.5 * ff, pitch, w)) / ff, 0.0, 1.0);
}

// the bridges' plating (`finish`): each plate seam a dark line (the paint
// shadowed and dirt-filled in the joint, 4 cm), the rows of rivet heads 6 cm
// either side of the horizontal seams a lighter and a darker line (the heads'
// lit tops and their shadows, 3 cm each), on the landmark steel's plate grid
// (LM_PS_PLATE_U x LM_PS_PLATE_V; landmark-surface.js); filtered by the
// pixel's footprint. INFERRED: the line widths and tones.
fn lm_bridge_plating(uv: vec2<f32>, du: vec2<f32>, dv: vec2<f32>, vertical: f32) -> f32 {
    let fx = abs(du.x) + abs(dv.x);
    let fy = abs(du.y) + abs(dv.y);
    // (`--steel-plates`) each row of plates starts somewhere else: no seam
    // runs the height of a member (which read as cloth).
    var ux = uv.x;
    if (LM_STEEL_PLATES) {
        ux = uv.x + LM_PS_PLATE_U * LM_SP_K * lm_cell_hash(vec3<f32>(floor(uv.y / LM_PS_PLATE_V), 3.0, 7.0));
    }
    let seam = max(lm_lines(ux, fx, LM_PS_PLATE_U, 0.04), lm_lines(uv.y, fy, LM_PS_PLATE_V, 0.04));
    let lit_row = lm_lines(uv.y - 0.06, fy, LM_PS_PLATE_V, 0.03) + lm_lines(uv.y + 0.06, fy, LM_PS_PLATE_V, 0.03);
    let shade_row = lm_lines(uv.y - 0.085, fy, LM_PS_PLATE_V, 0.025) + lm_lines(uv.y + 0.035, fy, LM_PS_PLATE_V, 0.025);
    var rows = 0.10 * lit_row - 0.16 * shade_row;
    var line = seam;
    if (LM_STEEL_PLATES) {
        // a filtered line still beats with the pixel grid into a net: past a few
        // pixels a plate, each pattern goes to its own mean (rivets gone by 30 m).
        let fp = max(fx, fy);
        line = mix(seam, mix(0.04 / LM_PS_PLATE_U + 0.04 / LM_PS_PLATE_V, seam, lm_fade(fp, 0.7)), LM_SP_K);
        let row_mean = (0.10 * 0.06 - 0.16 * 0.05) / LM_PS_PLATE_V;
        rows = mix(rows, mix(row_mean, rows, lm_fade(fp, 0.25)), LM_SP_K);
    }
    return 1.0 - 0.38 * line + rows * vertical;
}

// (`--steel-plates`, surface_wear.rs) The strength, here so the lab can overlay
// it (0: the coat as before, its scan with it).
const LM_SP_K: f32 = 1.0;
// How much of the tall soft streaks goes: a painted plate is nearly even.
const LM_SP_CALM: f32 = 0.75;
// The lifts the members were erected in, a splice band at each joint.
// INFERRED: about 35 ft apart, the band 0.6 m, from photographs.
const LM_SP_LIFT_M: f32 = 10.7;
const LM_SP_BAND_M: f32 = 0.6;

// The share of a pixel `f` wide at `x` that the span [lo, hi] covers.
fn lm_sp_span(x: f32, f: f32, lo: f32, hi: f32) -> f32 {
    let ff = max(f, 1e-4);
    return clamp((min(x + 0.5 * ff, hi) - max(x - 0.5 * ff, lo)) / ff, 0.0, 1.0);
}

// Riveted plates on upright painted steel: each plate its own tone, splice
// bands with a lit lip, a shadow and two rows of rivets, run-off below them
// and a few spots where the coat has broken to rust.
fn lm_steel_plates(s: ptr<function, Surface>, world: vec3<f32>, uv: vec2<f32>, du: vec2<f32>, dv: vec2<f32>, footprint: f32, vertical: f32) {
    let c0 = (*s).albedo;
    let fx = abs(du.x) + abs(dv.x);
    let fy = abs(du.y) + abs(dv.y);
    let row = floor(uv.y / LM_PS_PLATE_V);
    let ux = uv.x + LM_PS_PLATE_U * lm_cell_hash(vec3<f32>(row, 3.0, 7.0));
    let plate = lm_cell_hash(vec3<f32>(floor(ux / LM_PS_PLATE_U), row, 29.0)) - 0.5;
    var c = c0 * (1.0 + select(0.15, 0.06, LM_PAINT_WEATHER) * plate * lm_fade(footprint, LM_PS_PLATE_U));
    // `b`: the height over the joint below, wrapped to +-half a lift.
    let b = fract(world.y / LM_SP_LIFT_M + 0.5) * LM_SP_LIFT_M - 0.5 * LM_SP_LIFT_M;
    let h = 0.5 * LM_SP_BAND_M;
    let band = lm_sp_span(b, fy, -h, h) * vertical;
    let lip = lm_sp_span(b, fy, h - 0.07, h) * vertical;
    let shade = lm_sp_span(b, fy, -h - 0.16, -h) * vertical;
    c = c * (1.0 + 0.07 * band + 0.30 * lip - 0.42 * shade);
    let heads = lm_lines(uv.x, fx, 0.16, 0.06) * (lm_sp_span(b, fy, 0.11, 0.17) + lm_sp_span(b, fy, -0.17, -0.11)) * vertical;
    c = c * (1.0 - 0.34 * heads);
    // run-off under each band: a few columns, rust-brown, fading within 4 m.
    let under = LM_SP_LIFT_M * fract((-b - h) / LM_SP_LIFT_M);
    let col = lm_noise(vec3<f32>(uv.x / 0.45, floor((world.y - h) / LM_SP_LIFT_M + 0.5) * 7.0, 33.0));
    let run = lm_ss(0.25, 0.7, col) * exp(-under / 2.2) * lm_fade(fx, 0.45) * vertical;
    c = mix(c, LM_WX_RUST_RGB, 0.45 * run);
    // the coat broken at a rivet or an edge.
    let chip = lm_ss(0.66, 0.8, lm_noise(vec3<f32>(uv.x / 0.21, uv.y / 0.13, 51.0))) * lm_fade(max(fx, fy), 0.13);
    c = mix(c, LM_WX_RUST_RGB, 0.7 * chip);
    // International Orange as it stands: a shade darker than new, dusty.
    let dust = dot(c, vec3<f32>(0.2126, 0.7152, 0.0722));
    c = mix(c, vec3<f32>(dust) * vec3<f32>(1.15, 0.98, 0.86), 0.10) * 0.86;
    // what rain washes off each ledge: rust and dirt, in narrow runs a few metres long.
    if (lm_is_gg(world)) {
        let drop = lm_gg_drop(world);
        let lane = floor(uv.x / 0.35);
        let wet = lm_ss(0.66, 0.9, lm_cell_hash(vec3<f32>(lane, 5.0, 61.0)));
        let long = 1.5 + 6.0 * lm_cell_hash(vec3<f32>(lane, 9.0, 13.0));
        let ledge = wet * exp(-drop / long) * lm_fade(fx, 0.35) * vertical * (0.6 + 0.4 * lm_noise(vec3<f32>(uv.x / 0.09, world.y / 0.8, 2.0)));
        c = mix(c, LM_WX_RUST_RGB * 0.8, clamp(0.75 * ledge, 0.0, 1.0));
        c = c * (1.0 - 0.22 * exp(-drop / 1.2) * vertical);
    }
    (*s).albedo = clamp(mix(c0, c, LM_SP_K), vec3<f32>(0.03), vec3<f32>(0.85));
}

// (`--steel-plates`) The coat years out in the salt and sun, at sizes that
// read across the strait: chalked and faded unevenly (most on the west and
// south faces, which take the wind, and on what faces the sky), stretches of
// newer, fuller paint, red-lead touch-ups, dirty run-off under the joints,
// rust weeping from them and a dirty underside. 0: the coat without it.
// Sizes and strengths INFERRED from photographs.
const LM_PA_K: f32 = 1.0;

fn lm_paint_age(s: ptr<function, Surface>, world: vec3<f32>, n: vec3<f32>, uv: vec2<f32>, footprint: f32, vertical: f32) {
    let c0 = (*s).albedo;
    let luma = vec3<f32>(0.2126, 0.7152, 0.0722);
    let gg = lm_is_gg(world);
    let big = lm_noise(world / 19.0);
    let mid = lm_noise(world / vec3<f32>(4.5, 7.0, 4.5) + vec3<f32>(11.0, 3.0, 5.0)) * lm_fade(footprint, 4.5);
    let small = lm_noise(world / 1.3 + vec3<f32>(37.0, 1.0, 9.0)) * lm_fade(footprint, 1.3);
    let weather = 0.35 + 0.65 * max(dot(n, vec3<f32>(-0.85, 0.2, 0.48)), 0.0) + 0.3 * max(n.y, 0.0);
    let fade = clamp(weather * (0.55 + 0.9 * big + 0.6 * mid), 0.0, 1.0);
    // chalk: the pigment loose on the face, paler and dustier than the coat.
    let chalk = vec3<f32>(dot(c0, luma)) * select(vec3<f32>(1.08, 1.05, 1.02), vec3<f32>(1.55, 1.04, 0.90), gg) * 1.25;
    var c = mix(c0, chalk, 0.62 * fade);
    c = c * (1.0 + 0.20 * mid + 0.16 * small);
    // a stretch of newer paint, its edges on the plate rows.
    let cell = floor(vec2<f32>(uv.x / 3.2, uv.y / 5.35));
    let fresh = select(0.0, 1.0, lm_cell_hash(vec3<f32>(cell.x, cell.y, 83.0)) < 0.14) * lm_fade(footprint, 3.2);
    c = mix(c, c0 * vec3<f32>(0.72, 0.58, 0.55), 0.85 * fresh);
    // red-lead touch-ups where rust was cut back.
    let tc = floor(vec2<f32>(uv.x / 0.85, uv.y / 0.6));
    let touch = select(0.0, 1.0, lm_cell_hash(vec3<f32>(tc.x, tc.y, 91.0)) < 0.035) * lm_fade(footprint, 0.6);
    c = mix(c, select(vec3<f32>(0.20, 0.20, 0.19), vec3<f32>(0.23, 0.075, 0.035), gg), 0.8 * touch);
    // run-off: thin dark columns under each lift joint, longer under some.
    let lift = floor(world.y / LM_SP_LIFT_M);
    let under = LM_SP_LIFT_M * fract(-world.y / LM_SP_LIFT_M);
    let col = lm_noise(vec3<f32>(uv.x / 0.42, lift * 13.0, 71.0)) + 0.5 * lm_noise(vec3<f32>(uv.x / 0.13, lift * 7.0, 17.0));
    let length_m = 2.0 + 5.0 * lm_cell_hash(vec3<f32>(floor(uv.x / 0.42), lift, 3.0));
    let run = mix(0.22, lm_ss(0.0, 0.7, col), lm_fade(footprint, 0.42)) * exp(-under / length_m) * vertical;
    c = c * (1.0 - 0.48 * run);
    // rust weeping from the joint itself.
    let at_joint = min(under, LM_SP_LIFT_M - under);
    let weep = lm_ss(0.05, 0.5, lm_noise(vec3<f32>(uv.x / 0.7, lift * 5.0, 23.0)));
    let seam = (1.0 - lm_ss(0.15, 0.45 + footprint, at_joint)) * weep;
    let bleed = weep * exp(-under / 1.6) * lm_ss(0.2, 0.6, col) * vertical;
    c = mix(c, LM_WX_RUST_RGB, clamp(0.7 * seam + 0.6 * bleed, 0.0, 0.85));
    // the underside, which no sun cleans.
    c = c * (1.0 - 0.28 * lm_ss(-0.2, -0.8, n.y));
    c = mix(vec3<f32>(dot(c, luma)), c, 0.90) * 0.92;
    (*s).albedo = clamp(mix(c0, c, LM_PA_K), vec3<f32>(0.03), vec3<f32>(0.85));
}

// (`--paint-weather`, surface_age.rs holds the sums) Painted steel out in the salt and sun,
// on any structure: bleached and chalky where the sun and the wind reach (south, west, the
// tops), stretches of fresh paint, dark run-off under the joints, rust bleeding from the
// plate seams, and soot by the Golden Gate's deck. Its brightness is one factor with a
// mean of 1; the colour changes keep their brightness. Amounts INFERRED from photographs.
const LM_PAINT_GAIN: f32 = 1.10;

fn lm_paint_weather(s: ptr<function, Surface>, world: vec3<f32>, n: vec3<f32>, uv: vec2<f32>, footprint: f32, vertical: f32) {
    let lw = vec3<f32>(0.2126, 0.7152, 0.0722);
    let c0 = (*s).albedo;
    let gg = lm_is_gg(world);
    let big = lm_noise(world / 17.0);
    let mid = lm_noise(world / vec3<f32>(3.5, 6.0, 3.5) + vec3<f32>(5.0, 9.0, 2.0)) * lm_fade(footprint, 3.5);
    let sun = clamp(0.25 + 0.75 * max(dot(n, vec3<f32>(-0.70, 0.0, 0.71)), 0.0) + 0.5 * max(n.y, 0.0), 0.0, 1.0);
    let fade = clamp(sun * (0.7 + 0.9 * big + 0.7 * mid), 0.0, 1.0);
    let cell = floor(uv / vec2<f32>(4.0, 6.0));
    // soft edges, a quarter of a metre wide, along the plate rows
    let at = fract(uv / vec2<f32>(4.0, 6.0));
    let edge = lm_ss(0.0, 0.07, at.x) * lm_ss(0.0, 0.07, 1.0 - at.x) * lm_ss(0.0, 0.045, at.y) * lm_ss(0.0, 0.045, 1.0 - at.y);
    let fresh = select(0.0, 1.0, lm_cell_hash(vec3<f32>(cell.x, cell.y, 211.0)) < 0.16) * edge * lm_fade(footprint, 4.0);
    // the hue: chalked toward a pale salmon (grey steel toward a pale grey), or newly painted.
    // a repainted plate is the same paint: its chalk goes on from its neighbours', a shade less,
    // and only its lightness differs (a few per cent); its hue never does.
    var hue = mix(c0, vec3<f32>(dot(c0, lw)) * select(vec3<f32>(1.05, 1.02, 1.0), vec3<f32>(1.75, 0.98, 0.82), gg), 0.55 * fade * (1.0 - 0.05 * fresh));
    // run-off under each joint, longer under some; rust weeping from the plate seams.
    let lift = floor(world.y / LM_SP_LIFT_M);
    let under = LM_SP_LIFT_M * fract(-world.y / LM_SP_LIFT_M);
    let col = lm_noise(vec3<f32>(uv.x / 0.55, lift * 13.0, 141.0));
    let run = mix(0.2, lm_ss(0.05, 0.65, col), lm_fade(footprint, 0.55)) * exp(-under / 4.5) * vertical;
    let row = floor(uv.y / LM_PS_PLATE_V);
    let below = fract(uv.y / LM_PS_PLATE_V);
    let weep = lm_ss(0.25, 0.7, lm_noise(vec3<f32>(uv.x / 0.3, row * 7.0, 57.0))) * (1.0 - lm_ss(0.0, 0.45, 1.0 - below));
    let seam = weep * lm_fade(footprint, 0.3) * vertical;
    hue = mix(hue, vec3<f32>(0.12, 0.045, 0.02), 0.75 * max(seam, 0.4 * run));
    var soot = 0.0;
    if (gg) {
        let deck = lm_gg_deck_top(dot(world.xz - LM_GG_ORIGIN, LM_GG_AXIS));
        soot = exp(-abs(world.y - deck) / 6.0);
    }
    let v = (1.0 + 0.20 * big + 0.16 * mid) * (1.0 + 0.12 * fade) * (1.0 - 0.05 * fresh) * (1.0 - 0.42 * run) * (1.0 - 0.45 * seam) * (1.0 - 0.22 * soot);
    let tone = hue * (dot(c0, lw) / max(dot(hue, lw), 1e-4));
    (*s).albedo = clamp(tone * v * LM_PAINT_GAIN, vec3<f32>(0.03), vec3<f32>(0.85));
    (*s).rough = clamp((*s).rough + 0.1 * fade - 0.04 * fresh, 0.45, 0.95);
}

// The key light's visibility a bridge's surface sets for look_light (1 for
// every other surface: the initialiser runs per invocation).
var<private> lm_key_vis: f32 = 1.0;
// The rig's rim light's share a bridge's surface takes (`finish`; 1 for every
// other surface): none at night. The rig's night rim (0.3-0.4 from the
// west-north-west, four times its daytime value) stands for no source on the
// bay: it lit the west span's anchorage and towers a daytime grey over the
// dark water. The bridges at night take their lamps, floods and the sky.
var<private> lm_rim_vis: f32 = 1.0;

fn lm_bridge_rim() -> f32 {
    return 1.0 - clamp(skyu.night.x, 0.0, 1.0);
}

fn lm_gg_deck_top(c: f32) -> f32 {
    let cs = LM_GG_DECK[0];
    let ys = LM_GG_DECK[1];
    let l = LM_GG_DECK[2];
    let yt = LM_GG_DECK[3];
    let ym = LM_GG_DECK[4];
    let cn = LM_GG_DECK[5];
    let yn = LM_GG_DECK[6];
    if (c <= 0.0) {
        return ys + (yt - ys) * clamp((c - cs) / max(-cs, 1e-3), 0.0, 1.0);
    }
    if (c <= l) {
        let t = (c - 0.5 * l) / (0.5 * l);
        return yt + (ym - yt) * (1.0 - t * t);
    }
    return yt + (yn - yt) * clamp((c - l) / max(cn - l, 1e-3), 0.0, 1.0);
}

fn lm_smin(a: f32, b: f32, k: f32) -> f32 {
    if (!LM_BRIDGE_SCALE_ON) {
        return (a + b - sqrt((a - b) * (a - b) + k * k)) * 0.5;
    }
    let overlap = max(0.0, k - abs(a - b));
    return min(a, b) - overlap * overlap / (4.0 * k);
}

fn lm_bay_deck_top(c: f32) -> f32 {
    let g = LM_BAY_DECK[5];
    return lm_smin(lm_smin(LM_BAY_DECK[4], LM_BAY_DECK[2] + g * (c - LM_BAY_DECK[0]), LM_BAY_ROUND_M), LM_BAY_DECK[3] + g * (LM_BAY_DECK[1] - c), LM_BAY_ROUND_M);
}

// The deck's shadow on what stands under it (`finish`): the sun's visibility
// at a point of a bridge, 0 where the ray toward the sun meets the deck
// plate above it (the Golden Gate's roadway; on the west span the lower
// deck for what is under it, else the upper) inside the deck's width and
// length, with a 0.8 m soft edge (the sun's half degree and the railings).
// The decks' lines are the builds' own (eo-landmarks suspension.rs
// `deck_line`), on each bridge's straight frame (the Golden Gate's
// approaches' curve is left out). The shadow maps reach 160 m from the eye:
// past them this is the only shadow the members under a deck receive.
fn lm_deck_key(p: vec3<f32>) -> f32 {
    let l = look.key_dir.xyz;
    if (!LM_DECKSHADE_ON || l.y < 0.02) {
        return 1.0;
    }
    let gg = distance(p.xz, LM_GG_ORIGIN) < distance(p.xz, LM_BAY_ORIGIN);
    let o = select(LM_BAY_ORIGIN, LM_GG_ORIGIN, gg);
    let ax = select(LM_BAY_AXIS, LM_GG_AXIS, gg);
    let across = vec2<f32>(-ax.y, ax.x);
    let rel = p.xz - o;
    let c = dot(rel, ax);
    let hw = select(LM_BAY_DECK[7], LM_GG_DECK[7], gg);
    if (abs(dot(rel, across)) > hw + 1.0) {
        return 1.0;
    }
    var c0 = LM_BAY_DECK[0];
    var c1 = LM_BAY_DECK[1];
    var top = lm_bay_deck_top(c);
    if (gg) {
        c0 = LM_GG_DECK[0];
        c1 = LM_GG_DECK[5];
        top = lm_gg_deck_top(c);
    } else if (p.y < top - LM_BAY_DECK[6] - 0.25) {
        top = top - LM_BAY_DECK[6];
    }
    let dh = top - 0.3 - p.y;
    if (c < c0 || c > c1 || dh < 0.05) {
        return 1.0;
    }
    let hit = rel + l.xz * (dh / l.y);
    let ch = dot(hit, ax);
    let inside = (1.0 - lm_ss(hw - 0.4, hw + 0.4, abs(dot(hit, across)))) * step(c0, ch) * step(ch, c1);
    return 1.0 - inside;
}

// The Golden Gate legs' occlusion where they pass through the deck
// (`finish`): the sky a leg's face sees within a couple of metres over the
// roadway is cut by the deck's railings, the sidewalk round the leg and the
// leg's own collar; the frame's screen-space occlusion misses it at a
// distance. A band from half the sky at the deck to all of it 2.5 m up.
// INFERRED: the band's height and depth.
fn lm_gg_deck_contact(p: vec3<f32>) -> f32 {
    let dy = p.y - LM_GG_DECK_Y;
    if (dy < -0.5 || dy > 2.5) {
        return 1.0;
    }
    let across = vec2<f32>(-LM_GG_AXIS.y, LM_GG_AXIS.x);
    let rel = p.xz - LM_GG_ORIGIN;
    let c0 = dot(rel, LM_GG_AXIS);
    let c = c0 - select(0.0, LM_GG_SPAN, c0 > LM_GG_SPAN * 0.5);
    let sl = abs(dot(rel, across));
    if (abs(c) > LM_GG_HALF_ALONG + 1.0 || abs(sl - LM_GG_HP) > LM_GG_HALF_ACROSS + 1.0) {
        return 1.0;
    }
    return mix(0.5, 1.0, lm_ss(0.0, 2.5, dy));
}

// The light the sea reflects onto a bridge's faces turned down (`finish`;
// eo-landmarks suspension.rs `SEA_ALBEDO`), irradiance in the rig's units:
// the sea as an isotropic reflector (the isotropic ground term of Liu and
// Jordan, Solar Energy 4, 1960), its albedo times the global horizontal
// irradiance (the key on the level times its cloud transmittance, and the
// sky's irradiance on the level: the rig's hemisphere, ambient and
// environment terms at n = up), over the share (1 - n.y) / 2 of the face's
// hemisphere the sea fills. The rig's hemisphere delivers its own ground
// colour over that share, so what is returned is the sea's light less it:
// by day the sea's reflection over the rig's ground, at night (no sun for the
// sea to reflect, the rig's ground lobe near its daytime value) the rig's
// unsourced ground light taken off again, so a bridge's concrete and steel
// stand dark over the dark bay. The deck's shadow on the water is left out
// (a few per cent of what a strut's underside sees).
fn lm_bridge_bounce_e(world: vec3<f32>, n: vec3<f32>) -> vec3<f32> {
    let up = vec3<f32>(0.0, 1.0, 0.0);
    let key = look.key.xyz * max(look.key_dir.y, 0.0) * sky_cloud_transmittance(world);
    var env_i = look.ambient.w * look.env_class.x;
    var ground = look.hemi_ground.xyz;
    if (LM_DIELECTRIC_ON && lm_bridge_over_water(world)) {
        // (`dielectric`, the Golden Gate) the physical daylight fades the rig's
        // ground out (eo-look phys.rs `apply`) and delivers the ground's light
        // in the environment's lower hemisphere instead (its sky light over the
        // land's albedo): the irradiance a face turned straight down takes from
        // it is lk_sh(-up), the share a face sees (1 - n.y) / 2 of it. That is
        // the light the sea's replaces, so it is what comes off, else the
        // ground was counted twice. The sky's irradiance on the level is the
        // environment's at its own intensity under the daylight (look_light's
        // `env_i`), as the paint's diffuse takes it.
        let w = lk_phys();
        env_i = mix(env_i, 1.0, w);
        ground = ground + lk_sh(-up) * w;
    }
    let sky = look.hemi_sky.xyz + look.ambient.xyz + lk_sh(up) * env_i;
    let share = clamp((1.0 - n.y) * 0.5, 0.0, 1.0);
    return (LM_SEA_ALBEDO * (key + sky) - ground) * share;
}

// A point belongs to the Golden Gate (not the west span): the nearer of the two frames' origins.
fn lm_is_gg(p: vec3<f32>) -> bool {
    return distance(p.xz, LM_GG_ORIGIN) < distance(p.xz, LM_BAY_ORIGIN);
}

// A Golden Gate point over the strait (between the shore-end pylon and the
// Marin anchorage): the sea under it is what its faces turned down see.
fn lm_bridge_over_water(p: vec3<f32>) -> bool {
    if (lm_is_gg(p)) {
        let c = dot(p.xz - LM_GG_ORIGIN, LM_GG_AXIS);
        return c > LM_GG_WATER_C.x && c < LM_GG_WATER_C.y;
    }
    let c = dot(p.xz - LM_BAY_ORIGIN, LM_BAY_AXIS);
    return c > LM_BAY_DECK[0] && c < LM_BAY_DECK[1];
}

// The view factor from a point to a rectangle in a plane parallel to the
// point's face, `c` away, with one corner on the face's normal and sides a
// and b (Howell, "A Catalog of Radiation Heat Transfer Configuration
// Factors", B-3: differential planar element to a parallel rectangle).
fn lm_vf_rect(a: f32, b: f32, c: f32) -> f32 {
    let x = max(a, 0.0) / max(c, 1e-3);
    let y = max(b, 0.0) / max(c, 1e-3);
    let sx = sqrt(1.0 + x * x);
    let sy = sqrt(1.0 + y * y);
    return (x / sx * atan(y / sx) + y / sy * atan(x / sy)) / (2.0 * 3.14159265);
}

// The share of the sky a Golden Gate face still sees (`shade2`): what the
// screen-space occlusion misses at the bridge's distances (it is near 1 past
// a few hundred metres), from the structure's own two large occluders, taken
// off the indirect light only (the albedo bake it replaces dimmed the sun on
// the face as well, and a face turned down twice: its environment irradiance
// holds no sky).
//  * The deck plate over a member under it (the truss, the floor beams, the
//    legs under the roadway): an infinitely long strip of the deck's half
//    width at the height over the point (Howell B-14 and B-15 for a
//    differential strip under, beside and facing a parallel strip); a face
//    turned up loses 0.5 (sin a + sin b) of its sky (a and b the edges'
//    angles off the vertical), a face turned across 0.5 (1 - sin e) (e the
//    near edge's elevation), a face turned along the span half the up face's.
//  * The opposite leg over a leg's inner face between the legs: a rectangle
//    the opposite leg's width along the span and the tower's height, facing
//    the face across the gap (lm_vf_rect over its four quadrants).
// The occluders' own reflected light (paint of a 0.14 albedo) is left out.
fn lm_bridge_sky_vis(p: vec3<f32>, n: vec3<f32>) -> f32 {
    if (!lm_is_gg(p)) {
        // Bay Bridge West Span: analytic Howell B-14/B-15 upper-deck and lower-deck
        // sky occlusion so the covered lower deck, stiffening truss interior, and
        // piers receive genuine upper-deck ambient/sky occlusion.
        if (!LM_BAY_SHADE2_ON) {
            return 1.0;
        }
        let ax = LM_BAY_AXIS;
        let across = vec2<f32>(-ax.y, ax.x);
        let rel = p.xz - LM_BAY_ORIGIN;
        let c = dot(rel, ax);
        let u = dot(rel, across);
        let hw = LM_BAY_DECK[7];
        if (c <= LM_BAY_DECK[0] || c >= LM_BAY_DECK[1] || abs(u) >= hw + 40.0) {
            return 1.0;
        }
        let upper_top = lm_bay_deck_top(c);
        let lower_top = upper_top - LM_BAY_DECK[6];
        let na = dot(n.xz, across);
        let nc = dot(n.xz, ax);
        let horiz = max(abs(na) + abs(nc), 1e-4);
        var f = 0.0;
        // Upper roadway slab + floor-beam soffit occluding the lower deck & truss interior.
        let dh_up = upper_top - 1.35 - p.y;
        if (dh_up > 0.05) {
            let ea = hw - u;
            let eb = hw + u;
            let f_up = 0.5 * (ea / sqrt(ea * ea + dh_up * dh_up) + eb / sqrt(eb * eb + dh_up * dh_up));
            let e = max(select(eb, ea, na > 0.0), 0.0);
            let f_side = 0.5 * (1.0 - dh_up / sqrt(dh_up * dh_up + e * e));
            let f_vert = (abs(na) * f_side + abs(nc) * 0.5 * f_up) / horiz;
            f = select((1.0 + n.y) * f_vert, n.y * f_up + (1.0 - n.y) * f_vert, n.y > 0.0);
            // Flanking stiffening truss planes attenuate remaining low-elevation side sky inside the lower deck.
            let in_corridor = (1.0 - lm_ss(hw - 0.4, hw + 0.8, abs(u)))
                * lm_ss(lower_top - 1.0, lower_top - 0.1, p.y);
            f = clamp(f + (1.0 - f) * 0.28 * in_corridor, 0.0, 0.88);
        }
        // Lower roadway slab occluding piers and underside chords below the lower deck.
        let dh_lo = lower_top - 0.35 - p.y;
        if (dh_lo > 0.05) {
            let ea = hw - u;
            let eb = hw + u;
            let f_up = 0.5 * (ea / sqrt(ea * ea + dh_lo * dh_lo) + eb / sqrt(eb * eb + dh_lo * dh_lo));
            let e = max(select(eb, ea, na > 0.0), 0.0);
            let f_side = 0.5 * (1.0 - dh_lo / sqrt(dh_lo * dh_lo + e * e));
            let f_vert = (abs(na) * f_side + abs(nc) * 0.5 * f_up) / horiz;
            let f_lo = select((1.0 + n.y) * f_vert, n.y * f_up + (1.0 - n.y) * f_vert, n.y > 0.0);
            f = max(f, f_lo);
        }
        return clamp(1.0 - f, 0.0, 1.0);
    }
    if (!LM_SHADE2_ON) {
        return 1.0;
    }
    let ax = LM_GG_AXIS;
    let across = vec2<f32>(-ax.y, ax.x);
    let rel = p.xz - LM_GG_ORIGIN;
    let c = dot(rel, ax);
    let u = dot(rel, across);
    let na = dot(n.xz, across);
    let nc = dot(n.xz, ax);
    let horiz = max(abs(na) + abs(nc), 1e-4);
    var f = 0.0;
    // the deck.
    let hw = LM_GG_DECK[7];
    let dh = lm_gg_deck_top(c) - 0.3 - p.y;
    if (c > LM_GG_DECK[0] && c < LM_GG_DECK[5] && dh > 0.05 && abs(u) < hw + 40.0) {
        let ea = hw - u;
        let eb = hw + u;
        let f_up = 0.5 * (ea / sqrt(ea * ea + dh * dh) + eb / sqrt(eb * eb + dh * dh));
        let e = max(select(eb, ea, na > 0.0), 0.0);
        let f_side = 0.5 * (1.0 - dh / sqrt(dh * dh + e * e));
        let f_vert = (abs(na) * f_side + abs(nc) * 0.5 * f_up) / horiz;
        f = select((1.0 + n.y) * f_vert, n.y * f_up + (1.0 - n.y) * f_vert, n.y > 0.0);
    }
    // the opposite leg, over a leg's inner face.
    let ct = select(0.0, LM_GG_SPAN, c > LM_GG_SPAN * 0.5);
    let inward = -sign(u) * na;
    if (abs(c - ct) < LM_GG_HALF_ALONG + 1.0 && abs(u) < LM_GG_HP && inward > 0.0) {
        var ha = LM_GG_STAGES[0].w;
        var hc = LM_GG_STAGES[0].z;
        for (var i = 0u; i < LM_GG_STAGE_N; i = i + 1u) {
            if (p.y >= LM_GG_STAGES[i].x) {
                ha = LM_GG_STAGES[i].w;
                hc = LM_GG_STAGES[i].z;
            }
        }
        let gap = abs(u) + LM_GG_HP - hc;
        let up_b = LM_GG_STAGES[LM_GG_STAGE_N - 1u].y - p.y;
        let down_b = p.y - LM_GG_STAGES[0].x;
        let a0 = ha + (c - ct);
        let a1 = ha - (c - ct);
        let leg = lm_vf_rect(a0, up_b, gap) + lm_vf_rect(a1, up_b, gap) + lm_vf_rect(a0, down_b, gap) + lm_vf_rect(a1, down_b, gap);
        f = max(f, leg * inward);
    }
    return clamp(1.0 - f, 0.0, 1.0);
}

// The sea's light as outgoing Lambert radiance (added on the emission slot,
// outside look_light's occlusion multiply): what it takes off is weighted by
// the occlusion the rig's ground term was (`ao`: the bake's and the contact
// band's; the screen-space term is near 1 at a bridge's distances).
fn lm_bridge_bounce(world: vec3<f32>, n: vec3<f32>, albedo: vec3<f32>, ao: f32) -> vec3<f32> {
    let e = lm_bridge_bounce_e(world, n);
    return albedo / 3.14159265 * (max(e, vec3<f32>(0.0)) + min(e, vec3<f32>(0.0)) * ao * 0.95);
}

// the intertidal band on the bridges' concrete (`finish`): the bay's tide
// (mean diurnal range 1.78 m at the Golden Gate, NOAA station 9414290) and
// its splash leave a ragged dark, brown-green band from the still sea to
// about 2 m over it, glossy in the splash (lm_seawall's band, taller).
fn lm_bridge_tide(s: ptr<function, Surface>, world: vec3<f32>, faceness: f32) {
    let sea = LM_SEA_LEVEL_Y;
    let ragged = lm_mx_noise(vec3<f32>(world.x * 0.35, 0.3, world.z * 0.35)) * 0.35 + lm_mx_noise(vec3<f32>(world.x * 2.1, 1.7, world.z * 2.1)) * 0.1;
    let tide = lm_ss(sea + 2.1 + ragged, sea + 1.7 + ragged, world.y) * faceness;
    let splash = lm_ss(sea + 0.9, sea + 0.1, world.y) * faceness;
    (*s).albedo = mix((*s).albedo, (*s).albedo * vec3<f32>(0.46, 0.47, 0.40), tide);
    (*s).albedo = mix((*s).albedo, (*s).albedo * vec3<f32>(0.55, 0.6, 0.5), splash * 0.7);
    (*s).rough = mix((*s).rough, 0.3, splash);
}

// A segment from `o` along unit `d` for `tmax` metres crosses the box
// [bmin, bmax] (slab test; the start outside it).
fn lm_ray_box(o: vec3<f32>, d: vec3<f32>, tmax: f32, bmin: vec3<f32>, bmax: vec3<f32>) -> bool {
    let dd = select(d, vec3<f32>(1e-6), abs(d) < vec3<f32>(1e-6));
    let inv = 1.0 / dd;
    let t0 = (bmin - o) * inv;
    let t1 = (bmax - o) * inv;
    let tn = max(max(min(t0.x, t1.x), min(t0.y, t1.y)), min(t0.z, t1.z));
    let tf = min(min(max(t0.x, t1.x), max(t0.y, t1.y)), max(t0.z, t1.z));
    return tf > max(tn, 0.0) && tn < tmax;
}

// the Golden Gate towers' floods as placed sources (`BridgeFeatures::floods`,
// eo-landmarks lights.rs `gg_tower_floods`): the nearer tower's 12 floods on
// the sidewalk round its legs, each lighting what faces it inside its beam
// (`LM_FLOOD_COS_*`) and what the leg it stands at and the portal struts
// above the deck leave in its view; the face illuminance laid by the
// floods' combined aim (`LM_FLOOD_PROFILE`, about half at the top), times
// the share of the face's two floods that reach it. So the faces the
// sidewalk passes are lit, the inner faces (toward the roadway) and the
// setbacks' tops stay dark, and the struts throw their shadows up the legs.
// Under the deck the 12 lights below the roadway (the list's last 12, on the
// pier) light the legs the same way, up to the deck's underside (the deck
// stands between the two sets: each lights only its own side of it).
fn lm_floodlit2(p: vec3<f32>, n: vec3<f32>, albedo: vec3<f32>) -> vec3<f32> {
    let lamps = skyu.night.x;
    let above = p.y > LM_GG_DECK_Y - 1.0;
    let below = p.y < LM_GG_UNDER_Y + 0.5 && p.y > LM_GG_BASE_Y - 1.0;
    if (!LM_FLOOD_ON || lamps <= 0.0 || !(above || below) || p.y > LM_GG_TOP_Y + 1.0) {
        return vec3<f32>(0.0);
    }
    let across = vec2<f32>(-LM_GG_AXIS.y, LM_GG_AXIS.x);
    let rel = p.xz - LM_GG_ORIGIN;
    let c0 = dot(rel, LM_GG_AXIS);
    let sl = dot(rel, across);
    let ct = select(0.0, LM_GG_SPAN, c0 > LM_GG_SPAN * 0.5);
    let c = c0 - ct;
    if (abs(c) > LM_GG_HALF_ALONG + 8.0 || abs(sl) > LM_GG_HP + LM_GG_HALF_ACROSS + 8.0) {
        return vec3<f32>(0.0);
    }
    let nl = vec3<f32>(dot(n.xz, LM_GG_AXIS), dot(n.xz, across), n.y);
    let q = vec3<f32>(c, sl, p.y) + nl * 0.05;
    var e = 0.0;
    let i0 = select(LM_GG_FLOOD_NA, 0u, above);
    let i1 = select(LM_GG_FLOOD_N, LM_GG_FLOOD_NA, above);
    for (var i = i0; i < i1; i = i + 1u) {
        let fp = LM_GG_FLOOD_POS[i];
        let to = fp - q;
        let d = length(to);
        let l = to / max(d, 1e-3);
        let facing = dot(nl, l);
        // (`--true-sources`) this flood's own lens (set.rs `gg_fittings`): a 400 W sodium
        // flood, about 60,000 cd (INFERRED beam) over its 0.03 m2
        if (TRUE_SOURCES && d < 0.2 && dot(nl, LM_GG_FLOOD_AIM[i]) > 0.8) {
            return vec3<f32>(60000.0 / 0.03) * skyu.bloom_w2.z * lamps * LM_FLOOD_RGB * src_on();
        }
        let beam = lm_ss(LM_FLOOD_COS_OUT, LM_FLOOD_COS_IN, dot(-l, LM_GG_FLOOD_AIM[i]));
        if (facing <= 0.0 || beam <= 0.0) {
            continue;
        }
        // the leg the flood stands at (unless the point is on it: its own faces turn from what they cannot see).
        let leg_s = select(-LM_GG_HP, LM_GG_HP, fp.y > 0.0);
        var vis = 1.0;
        let on_leg = abs(sl - leg_s) < LM_GG_HALF_ACROSS + 0.2 && abs(c) < LM_GG_HALF_ALONG + 0.2;
        if (!on_leg && lm_ray_box(q, l, d, vec3<f32>(-LM_GG_HALF_ALONG, leg_s - LM_GG_HALF_ACROSS, LM_GG_BASE_Y), vec3<f32>(LM_GG_HALF_ALONG, leg_s + LM_GG_HALF_ACROSS, LM_GG_TOP_Y))) {
            vis = 0.0;
        }
        for (var k = 0u; k < LM_GG_STRUT_N && vis > 0.0; k = k + 1u) {
            let st = LM_GG_STRUTS[k];
            if (lm_ray_box(q, l, d, vec3<f32>(-st.z, -st.w, st.x), vec3<f32>(st.z, st.w, st.y))) {
                vis = 0.0;
            }
        }
        e = e + beam * lm_ss(0.0, 0.3, facing) * vis;
    }
    var h = clamp((p.y - LM_GG_DECK_Y) / max(LM_GG_TOP_Y - LM_GG_DECK_Y, 1.0), 0.0, 1.0);
    var lux0 = LM_FLOOD_LUX;
    if (!above) {
        h = clamp((p.y - LM_GG_BASE_Y) / max(LM_GG_UNDER_Y - LM_GG_BASE_Y, 1.0), 0.0, 1.0);
        lux0 = LM_FLOOD_LUX_B;
    }
    let lux = lux0 * (LM_FLOOD_PROFILE.x + LM_FLOOD_PROFILE.y * h) * 0.5 * e;
    return albedo * (lux / 3.14159265) * skyu.bloom_w2.z * lamps * LM_FLOOD_RGB * src_on();
}

// sf:AAA_BUILDINGS+
// Procedural PBR weathering for all 131 landmarks (`--aaa-buildings` / `SF_AAA_DETAIL`):
//  * `lm_aaa_roof`: corrugated Spanish/Mediterranean barrel clay-tile courses + kiln variation + bump
//    on warm pitched terracotta roofs; rolled tar/gravel membrane seams, ballast/ponding stains &
//    strict matte roughness guard (`>= 0.80`, metal `>= 0.64`) on flat/cool landmark roofs.
//  * `lm_aaa_masonry`: weathered Colusa sandstone, Beaux-Arts limestone/stucco, granite & brick
//    micro-grain, ashlar/brick course joints, cornice/sill rain-drip streaks, base plinth soot, and
//    distance-filtered `lm_bump` normal micro-relief.
fn lm_aaa_roof(s: ptr<function, Surface>, world: vec3<f32>, n: vec3<f32>, dpx: vec3<f32>, dpy: vec3<f32>, seed: vec2<f32>) {
    let c = (*s).albedo;
    let fp = max(length(dpx.xz), length(dpy.xz));
    let is_terracotta = n.y < 0.965 && c.r > c.b * 1.32 && c.r > 0.05;
    if (is_terracotta) {
        // Slope-aligned coordinates: `u_eave` along eaves, `v_slope` down roof pitch.
        let horiz = normalize(vec2<f32>(n.x, n.z) + vec2<f32>(1e-5, 0.0));
        let eave = vec2<f32>(-horiz.y, horiz.x);
        let u_eave = dot(world.xz, eave);
        let slope_len = max(length(n.xz), 0.12);
        let v_slope = dot(world.xz, horiz) / max(n.y, 0.25) + world.y * slope_len;
        let barrel_p = 0.24;
        let lap_p = 0.44;
        let keep_tile = 1.0 - lm_ss(0.05, 0.30, fp);
        let keep_course = 1.0 - lm_ss(0.10, 0.55, fp);
        let b_phase = fract(u_eave / barrel_p + seed.x * 0.37);
        let c_idx = floor(v_slope / lap_p);
        let b_idx = floor(u_eave / barrel_p + seed.x * 0.37);
        let lap_f = fract(v_slope / lap_p);
        // Barrel rib profile (convex semicircular clay tile) + stepped course-lap overhang shadow.
        let rib = sin(b_phase * 3.14159265);
        let trough = 1.0 - lm_ss(0.0, 0.24, min(b_phase, 1.0 - b_phase));
        let lap_sh = 1.0 - lm_ss(0.0, 0.16, lap_f);
        // Kiln-fired terracotta tile-to-tile hue & value diversity (sienna, ochre, dusty coral, umber).
        let th = st_hash(vec2<f32>(b_idx * 1.73, c_idx * 2.19) + seed);
        let kiln_tint = mix(vec3<f32>(0.82, 0.72, 0.66), vec3<f32>(1.16, 1.04, 0.90), th);
        let broad = 0.88 + 0.24 * (lm_noise(world / 4.2 + vec3<f32>(seed, 1.3)) * 0.5 + 0.5);
        let lichen = lm_ss(0.58, 0.88, lm_noise(world / 1.9 + vec3<f32>(seed, 5.7)) * 0.5 + 0.5);
        var alb = c * mix(vec3<f32>(1.0), kiln_tint, 0.62 * keep_course + 0.22) * broad;
        alb = alb * (1.0 - (0.24 * trough + 0.22 * lap_sh) * keep_tile);
        alb = mix(alb, alb * vec3<f32>(0.68, 0.67, 0.58), lichen * 0.26);
        (*s).albedo = alb;
        (*s).rough = clamp(max((*s).rough, 0.78) + 0.08 * trough * keep_tile - 0.04 * rib * keep_tile, 0.74, 0.94);
        (*s).ao = clamp((*s).ao * (1.0 - (0.22 * trough + 0.18 * lap_sh) * keep_tile), 0.25, 1.0);
        if (keep_tile > 0.02) {
            let h0 = (0.045 * rib - 0.024 * lap_sh) * keep_tile;
            let du_e = dot(dpx.xz, eave);
            let dv_e = dot(dpy.xz, eave);
            let du_s = dot(dpx.xz, horiz) / max(n.y, 0.25) + dpx.y * slope_len;
            let dv_s = dot(dpy.xz, horiz) / max(n.y, 0.25) + dpy.y * slope_len;
            let bx = fract((u_eave + du_e) / barrel_p + seed.x * 0.37);
            let by = fract((u_eave + dv_e) / barrel_p + seed.x * 0.37);
            let lx = 1.0 - lm_ss(0.0, 0.16, fract((v_slope + du_s) / lap_p));
            let ly = 1.0 - lm_ss(0.0, 0.16, fract((v_slope + dv_s) / lap_p));
            let hx = (0.045 * sin(bx * 3.14159265) - 0.024 * lx) * keep_tile;
            let hy = (0.045 * sin(by * 3.14159265) - 0.024 * ly) * keep_tile;
            (*s).n = lm_bump(n, dpx, dpy, h0, hx, hy);
        }
    } else {
        // Flat or cool/slate/metal landmark roof: weathered built-up tar/gravel membrane seams,
        // aggregate ballast drift, ponding stains & strict matte roughness guard (zero blue pool roofs).
        let macro_p = st_noise(world.xz / 6.2 + seed * 1.7);
        let stain = lm_ss(0.56, 0.86, macro_p);
        var base_rough = max((*s).rough, select(0.80, 0.64, (*s).metal >= 0.25));
        var min_rough = 0.62;
// sf:AAA_BUILDINGS&SURFACE_LIGHTING+
        // Only a pure conductor with no coating class can use its smoother authored finish.
        // Keep the membrane guard on paint, aggregate, oxide and mixed materials.
        if ((*s).metal == 1.0 && (*s).env <= 0 && (*s).rough < 0.64) {
            base_rough = (*s).rough;
            min_rough = base_rough;
        }
// sf:AAA_BUILDINGS+
        if (fp > 0.85) {
            (*s).albedo = c * (1.0 - 0.18 * stain);
            (*s).rough = clamp(base_rough, min_rough, 0.96);
        } else {
            let keep_seam = 1.0 - lm_ss(0.04, 0.28, fp);
            let strip_d = lm_line(world.x + seed.x * 3.1, 1.15);
            let cross_d = lm_line(world.z + seed.y * 5.3, 6.4);
            let seam = max(1.0 - lm_ss(0.012, 0.045, strip_d), 1.0 - lm_ss(0.012, 0.040, cross_d)) * keep_seam;
            let drift_p = st_noise(world.xz / 2.4 + seed * 2.9);
            let grain_p = st_noise(world.xz * 2.8 + vec2<f32>(3.7, 1.9));
            let gravel = lm_ss(0.50, 0.84, drift_p);
            let roll_tone = (st_hash(vec2<f32>(floor((world.x + seed.x * 3.1) / 1.15), floor(seed.y * 31.0))) - 0.5) * 0.08 * keep_seam;
            (*s).albedo = c * (0.94 + 0.12 * grain_p * (1.0 - lm_ss(0.06, 0.35, fp)) + roll_tone)
                * (1.0 - 0.22 * stain) * (1.0 + 0.12 * gravel) * (1.0 - 0.24 * seam);
            (*s).rough = clamp(base_rough + 0.05 * gravel - 0.06 * stain, min_rough, 0.96);
            (*s).ao = clamp((*s).ao * (1.0 - 0.20 * seam), 0.25, 1.0);
        }
    }
    aaa_bldg_on = SF_AAA_SKYLINE_FIELD;
    aaa_glass_cov = 0.0;
}

fn lm_aaa_masonry(s: ptr<function, Surface>, world: vec3<f32>, n: vec3<f32>, dpx: vec3<f32>, dpy: vec3<f32>, seed: vec2<f32>, storey_m: f32, is_trim: bool) {
    let fr = fa_frame(n);
    let u = dot(world, fr.t);
    let v = dot(world, fr.b);
    let fp = max(length(dpx), length(dpy));
    let c = (*s).albedo;
    let is_polished = (*s).rough < 0.36;
    let broad = st_noise(vec2<f32>(u, v) / 9.0 + seed * 2.1) * 2.0 - 1.0;
    if (fp > 1.6) {
        // Distant skyline fast path (1.5-3+ km): keep subtle broad patina & plinth grounding at minimal ALU.
        let base_soot = (1.0 - lm_ss(0.5, 5.2, world.y)) * 0.14;
        (*s).albedo = mix(c * (1.0 + broad * 0.06), c * vec3<f32>(0.46, 0.44, 0.40), base_soot);
        return;
    }
    let keep_fine = 1.0 - lm_ss(0.015, 0.11, fp);
    let keep_block = 1.0 - lm_ss(0.05, 0.34, fp);
    let keep_med = 1.0 - lm_ss(0.18, 1.25, fp);
    let is_brick = c.r > c.b * 1.48 && c.r > c.g * 1.12 && c.r < 0.45;

    // Multi-scale mineral grain & broad weathered patina (breaks flat CAD polygons at 10 m - 1.5 km).
    let med = (st_noise(vec2<f32>(u, v) / 2.2 + seed * 5.3) * 2.0 - 1.0) * keep_med;
    let fine = select(0.0, (st_noise(vec2<f32>(u, v) * 5.2 + seed * 9.7) * 2.0 - 1.0) * keep_fine, keep_fine > 0.01);

    // Ashlar stone blocks (0.92 m x 0.46 m) on limestone/sandstone/stucco or running-bond brick courses.
    let bw = select(select(0.92, 0.68, is_trim), 0.24, is_brick);
    let bh = select(select(0.46, 0.34, is_trim), 0.08, is_brick);
    let row_i = floor(v / bh);
    let stagger = fract(row_i * 0.5) * bw;
    let col_i = floor((u + stagger) / bw);
    let block_h = st_hash(vec2<f32>(col_i * 1.31, row_i * 2.17) + seed);
    let block_var = (block_h - 0.5) * select(0.085, 0.145, is_brick) * (0.35 + 0.65 * keep_block);
    let block_hue = mix(vec3<f32>(1.03, 1.00, 0.96), vec3<f32>(0.96, 0.99, 1.03), fract(block_h * 7.3));

    // Distance-filtered ashlar / mortar joints (muted on smooth stucco/polished granite, crisp on stone/brick).
    let du_b = lm_line(u + stagger, bw);
    let dv_b = lm_line(v, bh);
    let j_w = select(0.014, 0.008, is_brick);
    let j_str = select(select(0.24, 0.16, is_trim), 0.30, is_brick) * select(1.0, 0.32, is_polished);
    var joint = max(1.0 - lm_ss(0.003, j_w, du_b), 1.0 - lm_ss(0.003, j_w, dv_b)) * keep_block * j_str;
    if (FJ_ON) {
        // (`--filtered-joints`) the joint's share of the pixel: a 14 mm line sampled at a
        // point on a 10 cm pixel drew dashes and speckle
        joint = max(lm_lines(u + stagger, fp, bw, 2.0 * j_w), lm_lines(v, fp, bh, 2.0 * j_w)) * j_str;
    }

    // Subtle vertical rain-drip streaks under cornices, stringcourses & storey window sills,
    // plus beveled architectural stringcourse ledge highlights & honed/polished ground plinths.
    let sp = max(storey_m, 3.6);
    let sy = fract(world.y / sp);
    let below_sill = (1.0 - sy) * sp;
    let streak_n = lm_ss(0.32, 0.86, st_noise(vec2<f32>(u / 0.58, floor(world.y / sp) * 1.9) + seed * 3.7));
    let sill_drip = streak_n * exp(-below_sill / 0.95) * (0.095 + 0.065 * keep_med) * select(1.0, 0.45, is_polished);
    // Beveled horizontal storey stringcourse / spandrel lip catching top sun and shadow crevice below.
    let ledge_top = (1.0 - lm_ss(0.0, 0.14, sy * sp)) * keep_med * select(1.0, 0.35, is_brick);
    let ledge_under = (1.0 - lm_ss(0.0, 0.18, below_sill)) * keep_med * select(1.0, 0.35, is_brick);
    // Subtle dark splash-back & urban plinth grounding near ground level.
    let base_soot = (1.0 - lm_ss(0.5, 5.2, world.y)) * 0.16;
    let patina = 1.0 + broad * 0.065 + med * 0.055 + fine * 0.045 + block_var;
    var alb = c * mix(vec3<f32>(1.0), block_hue, 0.55 * keep_block) * patina;
    alb = mix(alb, alb * vec3<f32>(0.46, 0.44, 0.40), clamp(sill_drip + base_soot, 0.0, 0.42));
    alb = alb * (1.0 - joint) * (1.0 + 0.10 * ledge_top - 0.18 * ledge_under);
    (*s).albedo = alb;
    if (!is_polished) {
        // High-contrast PBR micro-roughness breakup: honed/polished stone podium plinth (`world.y < 9 m`)
        // vs weathered matte stone/precast upper shafts.
        let plinth_w = (1.0 - lm_ss(4.2, 9.2, world.y)) * select(1.0, 0.25, is_brick);
        let base_r = clamp((*s).rough + broad * 0.065 + fine * 0.045 + joint * 0.16 - sill_drip * 0.06, 0.58, 0.95);
        (*s).rough = mix(base_r, 0.30, plinth_w * 0.72);
    }
    (*s).ao = clamp((*s).ao * (1.0 - 0.32 * joint - 0.14 * base_soot - 0.24 * ledge_under), 0.18, 1.0);
    if (ledge_top > 0.01 || ledge_under > 0.01) {
        (*s).n = normalize((*s).n + vec3<f32>(0.0, 0.34 * ledge_top - 0.28 * ledge_under, 0.0));
    }
    if (keep_fine > 0.02 && !is_polished && !(FJ_ON && fp > 2.0 * j_w)) {
        let j_amp = select(0.009, 0.005, is_brick) * keep_block * select(1.0, 0.65, is_trim);
        let g_amp = 0.0035 * keep_fine;
        let h0 = -j_amp * joint + g_amp * fine;
        let ux = dot(world + dpx, fr.t);
        let vx = dot(world + dpx, fr.b);
        let uy = dot(world + dpy, fr.t);
        let vy = dot(world + dpy, fr.b);
        let jx = max(1.0 - lm_ss(0.003, j_w, lm_line(ux + fract(floor(vx / bh) * 0.5) * bw, bw)), 1.0 - lm_ss(0.003, j_w, lm_line(vx, bh))) * keep_block * j_str;
        let jy = max(1.0 - lm_ss(0.003, j_w, lm_line(uy + fract(floor(vy / bh) * 0.5) * bw, bw)), 1.0 - lm_ss(0.003, j_w, lm_line(vy, bh))) * keep_block * j_str;
        let fx = (st_noise(vec2<f32>(ux, vx) * 5.2 + seed * 9.7) * 2.0 - 1.0) * keep_fine;
        let fy = (st_noise(vec2<f32>(uy, vy) * 5.2 + seed * 9.7) * 2.0 - 1.0) * keep_fine;
        (*s).n = lm_bump(n, dpx, dpy, h0, -j_amp * jx + g_amp * fx, -j_amp * jy + g_amp * fy);
    }
}
// sf:end

// the landmark buildings' surfaces (landmark-surface.js):
// 4 `precast` (panel joints at the bay and storey pitch, a per-panel tone,
// drip staining under each panel's top edge; the bay and storey ride in the
// material's `rough_flatten` and `thin_absorption`), 5 `finCurtain` (pale
// vertical fins over glass, box-filtered by the pixel footprint), 6
// `gildedCladding` (the gilt told from the cladding by the vertex colour's warmth).
fn lm_fin_integral(t: f32) -> f32 {
    return floor(t) * LM_FC_FIN_SHARE + max(fract(t) - (1.0 - LM_FC_FIN_SHARE), 0.0);
}

// Conservatory of Flowers glasshouse surface path (eo-landmarks conservatory.rs & conservatory_interior.rs).
// Dispatched via `precast` negative `bayM` sentinels (`m.rough_flatten < -0.5`):
//   -1.0: dual-sided curved dome / barrel / clerestory / fanlight greenhouse glass —
//         exterior keeps dark glossy specular emerald-teal glass with Fresnel sky glints & parallax palms;
//         interior underside / close enclosed clerestory transmits luminous misty daylight & soft outer park trees.
//   -2.0 / -2.2: white-painted Victorian redwood/cast-iron sash, ribs, columns & arches (-2.2 = interior bounce),
//         plus dark wrought-iron tie-rods, bronze pipe handrails & brushed brass pulls.
//   -3.0: coursed SF limestone/cast-stone plinth, carved interior planter curbs, basin rims & steps.
//   -4.0: terrace projection kiosks (glossy dark glass panes, white Victorian trim & dark slate metal roof).
//   -5.0: interior floors — damp weathered red herringbone brick w/ wet dome-reflecting puddles & foyer tile.
//   -6.0: mirror-glossy dark botanical lily-pool & central octagonal water basin surface.
//   -7.0: botanical interior collection (waxy sunlit tropical foliage, volcanic lava basalt & terracotta/wood).
fn lm_conservatory_glass(
    s: ptr<function, Surface>,
    world: vec3<f32>,
    n: vec3<f32>,
    ft: vec3<f32>,
    fb: vec3<f32>,
    uv: vec2<f32>,
    du: vec2<f32>,
    dv: vec2<f32>,
    floor_y: f32,
    kiosk: bool,
) {
    let pane_sz = select(vec2<f32>(0.55, 0.44), vec2<f32>(0.78, 0.92), kiosk);
    let pane_q = uv / pane_sz;
    let pane_c = floor(pane_q);
    let pane_f = fract(pane_q);
    let fp = max(length(du), length(dv));
    let near_w = 1.0 - lm_ss(0.05, 0.26, fp);
    let h1 = lm_cell_hash(vec3<f32>(pane_c.x, pane_c.y, 17.0)) - 0.5;
    let h2 = lm_cell_hash(vec3<f32>(pane_c.x, pane_c.y, 43.0)) - 0.5;
    let pane_v = lm_cell_hash(vec3<f32>(pane_c.x, pane_c.y, 71.0));
    let bow = (pane_f - vec2<f32>(0.5)) * 0.032;
    let gn = normalize(n + ft * (h1 * 0.044 + bow.x) * near_w + fb * (h2 * 0.036 + bow.y) * near_w);

    // Subtle horizontal lapped-glass course shadow & 4K Victorian linseed glazing-putty bead + dew mist.
    let keep_4k_g = 1.0 - lm_ss(0.0014, 0.014, fp);
    let lap_edge = min(pane_f.y, 1.0 - pane_f.y);
    let side_edge = min(pane_f.x, 1.0 - pane_f.x);
    let lap = select((1.0 - lm_ss(0.0, 0.034, lap_edge)) * near_w, 0.0, kiosk);
    let putty_bead = (1.0 - lm_ss(0.006, 0.026, min(lap_edge, side_edge))) * near_w;
    let dew_drop = lm_ss(0.42, 0.86, lm_noise(vec3<f32>(uv.x * 78.0, uv.y * 78.0, 5.3))) * keep_4k_g * (1.0 - lm_ss(0.0, 0.35, lap_edge));
    let edge_dust = (1.0 - lm_ss(0.0, 0.16, lap_edge)) * near_w * select(0.016, 0.008, kiosk) + putty_bead * 0.012 + dew_drop * 0.008;

    // Interior view of the glasshouse roof, dome, clerestory & cupola: luminous, misty,
    // warm sky-transmissive Victorian greenhouse glazing with soft sunlit haze & outer park foliage.
    let cam_dist_xz = length(world.xz - frame.cam_pos.xz);
    let inside_clerestory = abs(n.y) <= 0.08 && world.y > floor_y + 11.0 && cam_dist_xz < 17.0 && frame.cam_pos.y < world.y - 2.0;
    let inside_view = !kiosk && (n.y < -0.04 || inside_clerestory);
    if (inside_view) {
        let view_dir = normalize(world - frame.cam_pos.xyz);
        let sky_dir = normalize(vec3<f32>(view_dir.x, max(view_dir.y, 0.06), view_dir.z));
        let env_i = mix(look.ambient.w * look.env_class.y, 1.0, lk_phys());
        let sky_raw = lk_sky_sample(sky_dir) * env_i * (1.0 - look.sources.x); // (the sky: a source)
        let sky_l = max(lk_luma(sky_raw), 0.35 * ci_fill());
        // Authentic 1879 San Francisco Conservatory translucent whitewashed / humid greenhouse glass:
        // bright misty cream-silver daylight glowing overhead while preserving soft sky blue tint.
        let mist_col = vec3<f32>(sky_l * 1.48) * vec3<f32>(1.02, 1.01, 0.97);
        let mist_k = clamp(0.56 + 0.16 * pane_v + 0.14 * (1.0 - lm_ss(0.0, 0.28, lap_edge)) * near_w, 0.46, 0.84);
        var trans = mix(sky_raw * 1.18, mist_col, mist_k) * (0.92 + 0.14 * pane_v);
        // Warm forward-scattered California sunlight glowing through the cupola and curved vault.
        let sun_align = max(dot(view_dir, look.key_dir.xyz), 0.0);
        let sun_glow = (pow(sun_align, 4.0) * 0.22 + pow(sun_align, 1.8) * 0.08) * look.key.xyz;
        trans = trans + sun_glow;
        // On lower curved wing vaults, softly reveal sunlit Golden Gate Park trees veiled behind misty glass.
        let rel_h = clamp((world.y - floor_y) / 14.0, 0.0, 1.0);
        let low_side = (1.0 - lm_ss(0.24, 0.52, rel_h)) * (1.0 - lm_ss(0.20, 0.46, view_dir.y));
        if (low_side > 0.01) {
            let p_out = world + view_dir * 7.5;
            let canopy = lm_ss(-0.22, 0.44,
                lm_noise(p_out * vec3<f32>(0.24, 0.19, 0.24) + vec3<f32>(4.2, 1.3, 7.1)) * 0.65
                + lm_noise(p_out * vec3<f32>(0.78, 0.65, 0.78)) * 0.35);
            let outer_tree = mix(vec3<f32>(0.24, 0.38, 0.18), vec3<f32>(0.48, 0.64, 0.29), canopy) * sky_l * 1.15;
            trans = mix(trans, outer_tree, low_side * canopy * 0.58);
        }
        // Subtle horizontal lapped glass edge line.
        trans = trans * (1.0 - 0.15 * lap);
        // Smooth luminous shoulder so white Victorian ribs & dark iron tie-rods pop crisply.
        let cap = 2.65 / max(look.key.w, 0.05);
        let tl = lk_luma(trans);
        if (tl > cap) {
            trans = trans * (cap * (1.0 + 0.18 * log(tl / cap)) / max(tl, 1e-5));
        }
        rm_emit = rm_emit + trans;
        (*s).albedo = vec3<f32>(0.03, 0.036, 0.038);
        (*s).n = gn;
        (*s).rough = clamp(0.10 + 0.04 * pane_v, 0.06, 0.18);
        (*s).metal = 0.0;
// sf:AAA_BUILDINGS+
        aaa_bldg_on = true;
        aaa_glass_cov = 0.0;
// sf:end
        return;
    }

    var room = vec3<f32>(0.012, 0.025, 0.024);
    if (!kiosk) {
        // Two 3D-parallax depth layers inside the dome and wings for lush tropical palm/fern
        // silhouettes visible behind glossy greenhouse glass reflections.
        let view_in = normalize(world - frame.cam_pos.xyz);
        let p1 = world + view_in * 1.15;
        let p2 = world + view_in * 2.75;
        // Directional palm/banana frond waves + organic leaf clusters in world space.
        let frond_ang = p1.x * 1.35 + p1.z * 1.15 + sin(p1.y * 1.4) * 1.1;
        let frond_wave = 0.5 + 0.5 * sin(frond_ang * 2.2 + lm_noise(p1 * 0.72) * 3.4);
        let c1 = lm_noise(p1 * vec3<f32>(0.52, 0.38, 0.52) + vec3<f32>(3.1, 1.7, 5.4));
        let f1 = lm_noise(p1 * vec3<f32>(1.95, 1.05, 1.95) + vec3<f32>(11.3, 2.7, 7.9));
        let l1 = lm_noise(p1 * vec3<f32>(4.4, 3.1, 4.4) + vec3<f32>(21.1, 6.3, 13.7));
        let c2 = lm_noise(p2 * vec3<f32>(0.44, 0.34, 0.44) + vec3<f32>(7.4, 4.1, 9.2));
        let f2 = lm_noise(p2 * vec3<f32>(1.45, 0.85, 1.45) + vec3<f32>(15.2, 3.8, 6.1));
        let rel_h = clamp((world.y - floor_y) / 15.5, 0.0, 1.0);
        // Lush dense palms fill the lower/mid dome and barrel wings, thinning near the high cupola crown.
        let canopy_reach = 1.0 - lm_ss(0.58, 0.94, rel_h);
        let crown_palms = (1.0 - lm_ss(0.84, 0.98, rel_h)) * lm_ss(-0.08, 0.52, c1 * 0.65 + frond_wave * 0.55 - 0.15);
        let leaf1 = clamp(
            lm_ss(-0.22, 0.46, c1 * 0.52 + f1 * 0.34 + (frond_wave - 0.42) * 0.44 + l1 * 0.18) * mix(0.24, 0.96, canopy_reach)
                + crown_palms * 0.42,
            0.0,
            1.0,
        );
        let leaf2 = lm_ss(-0.14, 0.52, c2 * 0.65 + f2 * 0.35) * mix(0.22, 0.88, canopy_reach);
        let cav = vec3<f32>(0.011, 0.025, 0.026);
        let deep_leaf = vec3<f32>(0.020, 0.058, 0.024);
        let mid_leaf = vec3<f32>(0.036, 0.098, 0.030);
        let lit_leaf = vec3<f32>(0.082, 0.168, 0.044);
        let near_leaf = mix(mid_leaf, lit_leaf, lm_ss(-0.18, 0.62, f1 * 0.65 + l1 * 0.35 + frond_wave * 0.32));
        let sun_warm = max(dot(n, look.key_dir.xyz), 0.0);
        let sun_leaf = near_leaf * (1.0 + vec3<f32>(0.42, 0.58, 0.14) * sun_warm * (0.40 + 0.60 * canopy_reach));
        room = mix(cav, deep_leaf, leaf2);
        room = mix(room, sun_leaf, leaf1 * 0.88);
    } else {
        // Recessed shadowed interior behind terrace kiosk windows with faint interior structure.
        let shade_k = 0.80 + 0.34 * lm_noise(world * 1.6 + vec3<f32>(2.7, 5.1, 1.9));
        let depth_k = mix(0.76, 1.15, lm_ss(0.9, 2.2, world.y - floor_y));
        room = vec3<f32>(0.014, 0.028, 0.028) * shade_k * depth_k;
    }
    room = room * (1.0 - 0.34 * lap) + vec3<f32>(edge_dust * 0.85, edge_dust * 0.95, edge_dust * 0.92);

    (*s).albedo = room;
    (*s).n = gn;
    (*s).rough = clamp(0.028 + 0.026 * pane_v + 0.020 * lap, 0.022, 0.085);
    (*s).metal = 0.06;
    lm_glaze = 1.0;
// sf:AAA_BUILDINGS+
    if (SF_AAA_BRDF) {
        (*s).rough = 0.24;
        (*s).metal = 0.0;
        aaa_bldg_on = true;
        aaa_glass_cov = select(0.96, 0.98, kiosk);
        aaa_glass_rough = clamp(0.024 + 0.028 * pane_v + 0.022 * lap, 0.020, 0.078);
        aaa_glass_f0 = clamp(
            vec3<f32>(0.082, 0.102, 0.116) * (0.88 + 0.26 * pane_v),
            vec3<f32>(0.058),
            vec3<f32>(0.158),
        );
        aaa_glass_n = gn;
        aaa_glass_room = room;
    }
// sf:end
}

// Phase 6 cinematic surface-relief helpers: distance-, footprint-, and grazing-angle-gated
// Parallax Occlusion Mapping (POM) + directional self-shadowing + Conservatory vault reflection
// + 4K resolution-independent sub-centimeter micro-detail gate.
fn lm_4k_keep(fp: f32) -> f32 {
    return 1.0 - lm_ss(0.0014, 0.014, fp);
}

fn lm_pom_weight(world: vec3<f32>, n: vec3<f32>, fp: f32, d_near: f32, d_far: f32) -> f32 {
    let v_vec = frame.cam_pos.xyz - world;
    let dist = length(v_vec);
    let v = v_vec / max(dist, 1e-4);
    let nv = max(dot(v, n), 0.0);
    let dist_w = 1.0 - lm_ss(d_near, d_far, dist);
    let fp_w = 1.0 - lm_ss(0.008, 0.040, fp);
    let ang_w = lm_ss(0.14, 0.44, nv);
    return dist_w * fp_w * ang_w;
}

fn lm_pom_duv(world: vec3<f32>, n: vec3<f32>, ft: vec3<f32>, fb: vec3<f32>, depth_m: f32) -> vec2<f32> {
    let v = normalize(frame.cam_pos.xyz - world);
    let nv = max(dot(v, n), 0.36);
    return -vec2<f32>(dot(v, ft), dot(v, fb)) * (depth_m / nv);
}

fn lm_pom_sun_duv(n: vec3<f32>, ft: vec3<f32>, fb: vec3<f32>, depth_m: f32) -> vec2<f32> {
    let l = look.key_dir.xyz;
    let nl = max(dot(l, n), 0.30);
    return vec2<f32>(dot(l, ft), dot(l, fb)) * (depth_m / nl);
}

// Phase 8: True 4K (4096x4096) CC0 Photogrammetry Height-Map POM + Sun Self-Shadowing Engine.
// Drives park bridges, stonework, woodland floor, Conservatory & Windmill surfaces directly from
// real 4K scanned Albedo + OpenGL +Y Normal + Roughness/AO/Height (`park_pbr4k_*`) with zero
// competing synthetic grids, using per-layer calibrated displacement spans so POM traverses exact
// physical relief depth without dead-space lateral offset.
struct Park4kSample {
    alb: vec3<f32>,
    n: vec3<f32>,
    rough: f32,
    ao: f32,
    h: f32,
    metal: f32,
    self_sh: f32,
    world_p: vec3<f32>,
};

fn park_pbr4k_hrange(layer: i32) -> vec2<f32> {
    if (layer == PARK_4K_BRIDGE_RUSTIC) { return vec2<f32>(0.34, 0.74); }
    if (layer == PARK_4K_BRIDGE_ROMAN) { return vec2<f32>(0.36, 0.54); }
    if (layer == PARK_4K_BRIDGE_COBBLE) { return PARK_4K_COBBLE_RANGE; }
    if (layer == PARK_4K_BRIDGE_BRICK) { return vec2<f32>(0.44, 0.87); }
    if (layer == PARK_4K_MOSSY_ROCK) { return vec2<f32>(0.30, 0.86); }
    if (layer == PARK_4K_WEATHERED_TIMBER) { return vec2<f32>(0.42, 0.94); }
    if (layer == PARK_4K_AGED_CONCRETE) { return vec2<f32>(0.56, 0.62); }
    if (layer == PARK_4K_HERRINGBONE) { return vec2<f32>(0.36, 0.68); }
    if (layer == PARK_4K_WOODLAND_FLOOR) { return vec2<f32>(0.18, 0.40); }
    return vec2<f32>(0.56, 0.92); // PARK_4K_CARVED_LIMESTONE
}

fn park_pbr4k_norm_h(raw_h: f32, hr: vec2<f32>) -> f32 {
    return clamp((raw_h - hr.x) / max(hr.y - hr.x, 0.02), 0.0, 1.0);
}

fn park_pbr4k_frame_normal(n: vec3<f32>, te: vec3<f32>, be: vec3<f32>, tn: vec2<f32>, strength: f32) -> vec3<f32> {
    let t = clamp(tn * strength, vec2<f32>(-0.92), vec2<f32>(0.92));
    let z = sqrt(max(0.06, 1.0 - dot(t, t)));
    return normalize(te * t.x + be * t.y + n * z);
}

// Core raymarched 4K height-map POM + 2-tap directional sun self-shadowing on any tangent plane
// `(te, be)` where image `+u` aligns with `+te` and image `+v` aligns with `-be` (OpenGL +Y up).
fn park_pbr4k_pom_plane(
    world: vec3<f32>,
    n: vec3<f32>,
    te: vec3<f32>,
    be: vec3<f32>,
    q0: vec2<f32>,
    gx: vec2<f32>,
    gy: vec2<f32>,
    inv: vec2<f32>,
    fp: f32,
    layer: i32,
    depth_m: f32,
    d_near: f32,
    d_far: f32,
    shadow_str: f32,
    norm_str: f32,
) -> Park4kSample {
    let hr = park_pbr4k_hrange(layer);
    let v_vec = frame.cam_pos.xyz - world;
    let cam_dist = length(v_vec);
    let v_dir = v_vec / max(cam_dist, 1e-4);
    let nv = max(dot(v_dir, n), 0.0);
    let pom_w = (1.0 - lm_ss(d_near, d_far, cam_dist))
        * (1.0 - lm_ss(0.010, 0.045, fp))
        * lm_ss(0.12, 0.40, nv);
    let eff_depth = depth_m * pom_w;
    let vz = max(nv, 0.34);
    let px_shift = (eff_depth / vz) / max(fp, 1e-4);

    var q_hit = q0;
    var hit_h = 1.0;
    var d_world = vec3<f32>(0.0);
    var self_sh = 1.0;

    if (pom_w > 0.01 && eff_depth > 0.0004 && px_shift > 0.65) {
// sf:MATERIAL_PARALLAX+
        let delta = vec2f(-dot(v_dir,te), dot(v_dir,be)) * (eff_depth / vz) * inv;
        let hit = park_trace(q0, gx, gy, layer, pom_ray(delta,gx,gy,nv), hr);
        q_hit = hit.uv;
        hit_h = 1. - hit.depth;
        let shift = (q_hit - q0) / max(inv, vec2f(1e-4));
        d_world = te * shift.x - be * shift.y;
// sf:MATERIAL_PARALLAX-
        hit_h = park_pbr4k_norm_h(park_pbr4k_height(q0, gx, gy, layer), hr);
        let n_steps = clamp(i32(ceil(px_shift * 0.65)), 2, 6);
        let inv_st = 1.0 / f32(n_steps);
        let duv_view = vec2<f32>(-dot(v_dir, te), dot(v_dir, be)) * (eff_depth / vz) * inv;
        let step_q = duv_view * inv_st;

        var cur_l = 1.0;
        var cur_q = q0;
        var cur_h = hit_h;
        var prev_h = cur_h;
        var stepped = false;
        for (var i = 0; i < n_steps; i = i + 1) {
            if (cur_h >= cur_l) {
                break;
            }
            prev_h = cur_h;
            cur_l = cur_l - inv_st;
            cur_q = cur_q + step_q;
            cur_h = park_pbr4k_norm_h(park_pbr4k_height(cur_q, gx, gy, layer), hr);
            stepped = true;
        }
        if (stepped) {
            let after_d = cur_h - cur_l;
            let before_d = (cur_l + inv_st) - prev_h;
            let t_ref = clamp(before_d / max(after_d + before_d, 1e-4), 0.0, 1.0);
            q_hit = cur_q - step_q * (1.0 - t_ref);
            hit_h = clamp(mix(prev_h, cur_h, t_ref), 0.0, 1.0);
            let dq_m = (q_hit - q0) / max(inv, vec2<f32>(1e-4));
            d_world = te * dq_m.x - be * dq_m.y;
        }
// sf:end

        let l_dir = look.key_dir.xyz;
        let nl_g = dot(l_dir, n);
        if (pom_w > 0.08 && shadow_str > 0.01 && px_shift > 1.0 && nl_g > 0.06 && hit_h < 0.94) {
            let lz = max(nl_g, 0.28);
            let duv_sun = vec2<f32>(dot(l_dir, te), -dot(l_dir, be)) * (eff_depth / lz) * inv;
            let climb = 1.0 - hit_h;
            let h1 = park_pbr4k_norm_h(park_pbr4k_height(q_hit + duv_sun * (climb * 0.52), gx, gy, layer), hr);
            let occ = clamp((h1 - (hit_h + climb * 0.52)) * 2.7, 0.0, 1.0) * pom_w * lm_ss(0.06, 0.24, nl_g);
            self_sh = 1.0 - occ * shadow_str;
        }
    }

    let tap = park_pbr4k_tap(q_hit, gx, gy, layer);
    var out: Park4kSample;
    out.alb = tap.alb;
    out.n = park_pbr4k_frame_normal(n, te, be, tap.n, norm_str);
    out.rough = tap.rough;
    out.ao = tap.ao;
    out.h = park_pbr4k_norm_h(tap.h, hr);
    out.metal = tap.metal;
    out.self_sh = self_sh;
    out.world_p = world + d_world;
    return out;
}

// Architectural 4K PBR + Height-Map POM sampler:
// - Vertical/steep faces (`abs(n.y) < 0.62`): exact horizontal courses along `fa_frame(n)` at any yaw
//   using landmark-local coordinates so distant park coordinates (~5000 m) never jump across triangles.
// - Horizontal/gently arched decks & tops (`abs(n.y) >= 0.62`): continuous world `(X, Z)` projection
//   with zero 180-degree flip across arched bridge crests or sloped floors.
fn park_pbr4k_sample(
    world: vec3<f32>,
    local_p: vec3<f32>,
    n: vec3<f32>,
    ft: vec3<f32>,
    fb: vec3<f32>,
    dpx: vec3<f32>,
    dpy: vec3<f32>,
    layer: i32,
    uv_scale: vec2<f32>,
    uv_bias: vec2<f32>,
    rot90: bool,
    depth_m: f32,
    d_near: f32,
    d_far: f32,
    shadow_str: f32,
    norm_str: f32,
) -> Park4kSample {
    let inv = vec2<f32>(park_pbr4k_inv(layer)) * uv_scale;
    var te: vec3<f32>;
    var be: vec3<f32>;
    var q0: vec2<f32>;
    var gx: vec2<f32>;
    var gy: vec2<f32>;
    var fp: f32;
    if (abs(n.y) >= PARK_4K_PLANAR_Y) {
        let t0 = normalize(vec3<f32>(1.0, 0.0, 0.0) - n * n.x);
        let b0 = normalize(cross(n, t0));
        te = select(t0, b0, rot90);
        be = select(b0, -t0, rot90);
        let sy = select(1.0, -1.0, n.y < 0.0);
        let q_raw = vec2<f32>(world.x, world.z * sy);
        let dx_raw = vec2<f32>(dpx.x, dpx.z * sy);
        let dy_raw = vec2<f32>(dpy.x, dpy.z * sy);
        let q_rot = vec2<f32>(-world.z * sy, world.x);
        let dx_rot = vec2<f32>(-dpx.z * sy, dpx.x);
        let dy_rot = vec2<f32>(-dpy.z * sy, dpy.x);
        q0 = select(q_raw, q_rot, rot90) * inv + uv_bias;
        gx = select(dx_raw, dx_rot, rot90) * inv;
        gy = select(dy_raw, dy_rot, rot90) * inv;
        fp = max(length(dpx.xz), length(dpy.xz));
    } else {
        te = select(ft, fb, rot90);
        be = select(fb, -ft, rot90);
        let uv_e = vec2<f32>(dot(local_p, te), dot(local_p, be));
        let du_e = vec2<f32>(dot(dpx, te), dot(dpx, be));
        let dv_e = vec2<f32>(dot(dpy, te), dot(dpy, be));
        q0 = vec2<f32>(uv_e.x, -uv_e.y) * inv + uv_bias;
        gx = vec2<f32>(du_e.x, -du_e.y) * inv;
        gy = vec2<f32>(dv_e.x, -dv_e.y) * inv;
        fp = max(length(du_e), length(dv_e));
    }
    return park_pbr4k_pom_plane(world, n, te, be, q0, gx, gy, inv, fp, layer, depth_m, d_near, d_far, shadow_str, norm_str);
}

// Seamless 3D world-space triplanar 4K PBR + dominant-axis Height-Map POM for rounded boulders,
// craggy rockery, and curved vaulted bridge arch barrels (zero UV flips, stretching, or seams).
fn park_pbr4k_triplanar(
    world: vec3<f32>,
    n: vec3<f32>,
    dpx: vec3<f32>,
    dpy: vec3<f32>,
    layer: i32,
    uv_scale: vec2<f32>,
    depth_m: f32,
    d_near: f32,
    d_far: f32,
    shadow_str: f32,
    norm_str: f32,
) -> Park4kSample {
    let inv = vec2<f32>(park_pbr4k_inv(layer)) * uv_scale;
    let an = abs(n);
    let w3 = pow(an, vec3<f32>(8.0));
    let wn = w3 / max(w3.x + w3.y + w3.z, 1e-5);

    let sx = select(-1.0, 1.0, n.x >= 0.0);
    let sy = select(-1.0, 1.0, n.y >= 0.0);
    let sz = select(-1.0, 1.0, n.z >= 0.0);

    let tx_raw = vec3<f32>(0.0, 0.0, -sx);
    let ty_raw = vec3<f32>(1.0, 0.0, 0.0);
    let tz_raw = vec3<f32>(sz, 0.0, 0.0);

    let qx = vec2<f32>(-world.z * sx, -world.y) * inv;
    let gxx = vec2<f32>(-dpx.z * sx, -dpx.y) * inv;
    let gyx = vec2<f32>(-dpy.z * sx, -dpy.y) * inv;

    let qy = vec2<f32>(world.x, world.z * sy) * inv;
    let gxy = vec2<f32>(dpx.x, dpx.z * sy) * inv;
    let gyy = vec2<f32>(dpy.x, dpy.z * sy) * inv;

    let qz = vec2<f32>(world.x * sz, -world.y) * inv;
    let gxz = vec2<f32>(dpx.x * sz, -dpx.y) * inv;
    let gyz = vec2<f32>(dpy.x * sz, -dpy.y) * inv;

    let dom_x = an.x >= an.y && an.x >= an.z;
    let dom_y = !dom_x && an.y >= an.z;

    let t_raw = select(select(tz_raw, ty_raw, dom_y), tx_raw, dom_x);
    let te_v = t_raw - n * dot(t_raw, n);
    let te = te_v / max(length(te_v), 1e-4);
    let be = normalize(cross(n, te));
    let q0 = select(select(qz, qy, dom_y), qx, dom_x);
    let gx = select(select(gxz, gxy, dom_y), gxx, dom_x);
    let gy = select(select(gyz, gyy, dom_y), gyx, dom_x);
    let fp = max(length(dpx), length(dpy));

    var res = park_pbr4k_pom_plane(world, n, te, be, q0, gx, gy, inv, fp, layer, depth_m, d_near, d_far, shadow_str, norm_str);
    let w_dom = select(select(wn.z, wn.y, dom_y), wn.x, dom_x);
    if (w_dom < 0.88 && fp < 0.028) {
        let hr = park_pbr4k_hrange(layer);
        let rem = 1.0 - w_dom;
        // Blend the strongest secondary orthogonal plane smoothly across curved edges/arch haunches.
        var sec_x = false;
        var sec_y = false;
        if (dom_x) {
            sec_y = an.y >= an.z;
        } else if (dom_y) {
            sec_x = an.x >= an.z;
        } else {
            sec_x = an.x >= an.y;
            sec_y = !sec_x;
        }
        let qs = select(select(qz, qy, sec_y), qx, sec_x);
        let gxs = select(select(gxz, gxy, sec_y), gxx, sec_x);
        let gys = select(select(gyz, gyy, sec_y), gyx, sec_x);
        let ts_raw = select(select(tz_raw, ty_raw, sec_y), tx_raw, sec_x);
        let ts_v = ts_raw - n * dot(ts_raw, n);
        let ts = ts_v / max(length(ts_v), 1e-4);
        let bs = normalize(cross(n, ts));
        let tap_s = park_pbr4k_tap(qs, gxs, gys, layer);
        let ns = park_pbr4k_frame_normal(n, ts, bs, tap_s.n, norm_str);
        res.alb = mix(res.alb, tap_s.alb, rem);
        res.n = normalize(mix(res.n, ns, rem));
        res.rough = mix(res.rough, tap_s.rough, rem);
        res.ao = mix(res.ao, tap_s.ao, rem);
        res.h = mix(res.h, park_pbr4k_norm_h(tap_s.h, hr), rem);
    }
    return res;
}

// Resolve local lake water level (`floor_y` from bridge `surface_options`, else `park_margin_sample`).
fn park_bridge_water_level(world: vec3<f32>, floor_y: f32) -> vec2<f32> {
    if (abs(floor_y) > 0.01) {
        return vec2<f32>(floor_y, 1.0);
    }
    if (SF_PARK_MARGINS) {
        let mg = park_margin_sample(world.xz);
        if (mg.y < 10.0) {
            return vec2<f32>(mg.z, 1.0);
        }
    }
    return vec2<f32>(0.0, 0.0);
}

// Crisp mirror reflection of the Conservatory of Flowers glasshouse vault:
// deep moody glass panes, high-contrast razor-sharp curved white Victorian structural arch ribs & purlins,
// warm sunlit dome glow, and dark obsidian-emerald tropical palm/fern bank silhouettes.
fn lm_conservatory_vault_refl(world: vec3<f32>, r_dir: vec3<f32>) -> vec3<f32> {
    let r_up = normalize(vec3<f32>(r_dir.x, max(r_dir.y, 0.04), r_dir.z));
    let env_i = mix(look.ambient.w * look.env_class.y, 1.0, lk_phys());
    let sky_raw = lk_sky_sample(r_up) * env_i * (1.0 - look.sources.x); // (the sky: a source)
    let sky_l = max(lk_luma(sky_raw), 0.28 * ci_fill());

    // Deep atmospheric glassy vault panes (rich translucent slate-emerald reflection, never milky grey),
    // so sunlit white Victorian arch ribs pop crisply with high photographic contrast at noon & golden hour.
    let glass_tint = mix(sky_raw * vec3<f32>(0.54, 0.68, 0.74), vec3<f32>(sky_l * 0.58) * vec3<f32>(0.84, 0.94, 0.98), 0.38);
    var vault = glass_tint * (0.68 + 0.56 * lm_ss(0.10, 0.84, r_up.y));
    let sun_align = max(dot(r_up, look.key_dir.xyz), 0.0);
    vault = vault + (pow(sun_align, 7.0) * 0.34 + pow(sun_align, 2.2) * 0.09) * look.key.xyz;

    // Project reflection ray onto curved barrel/dome vault overhead (curved vault height ~6.8 m).
    let hit_p = world.xz + r_up.xz * (6.8 / max(r_up.y, 0.16));
    let horizon_aa = lm_ss(0.10, 0.34, r_up.y);

    // Bold sweeping curved Victorian white arch ribs (~2.45 m bays) & widely spaced ridge purlins (~1.55 m),
    // gently bent along the curved glasshouse vault so reflections read as overhead arches rather than floor tiles.
    let arch_warp = sin(hit_p.y * 0.28) * 0.42 + lm_noise(vec3<f32>(hit_p.x * 0.18, 1.1, hit_p.y * 0.18)) * 0.12;
    let arch_d = abs(fract((hit_p.x + arch_warp) / 2.45) - 0.5);
    let rib_arch = (1.0 - lm_ss(0.016, 0.052, arch_d)) * horizon_aa;
    let rib_edge = (1.0 - lm_ss(0.044, 0.082, arch_d)) * (1.0 - rib_arch) * horizon_aa;
    let purlin_d = abs(fract((hit_p.y + cos(hit_p.x * 0.22) * 0.25) / 1.55) - 0.5);
    let rib_purlin = (1.0 - lm_ss(0.009, 0.028, purlin_d)) * horizon_aa * 0.62;

    // Deep obsidian-emerald tropical palm & fern frond reflections framing oblique pool banks.
    let f1 = lm_noise(vec3<f32>(hit_p.x * 0.48, 2.3, hit_p.y * 0.48));
    let f2 = lm_noise(vec3<f32>(hit_p.x * 1.85, 5.1, hit_p.y * 1.85));
    let f3 = lm_noise(vec3<f32>(hit_p.x * 4.6, 8.7, hit_p.y * 4.6));
    let frond_n = f1 * 0.52 + f2 * 0.34 + f3 * 0.14;
    let bank_reach = 1.0 - lm_ss(0.16, 0.68, r_up.y);
    let canopy_ref = lm_ss(-0.14, 0.40, frond_n) * bank_reach;
    let frond_col = mix(
        vec3<f32>(0.006, 0.024, 0.012),
        vec3<f32>(0.028, 0.072, 0.020),
        lm_ss(0.12, 0.72, f2 * 0.6 + f3 * 0.4),
    ) * sky_l * 1.15;

    // Assemble crisp liquid mirror reflection: deep glassy panes -> iron shadow edge -> bright white arches -> emerald canopy.
    var refl = vault * (1.0 - 0.36 * rib_edge);
    let white_rib = vec3<f32>(sky_l * 1.92) * vec3<f32>(1.04, 1.02, 0.96);
    let rib_mask = clamp(rib_arch + rib_purlin, 0.0, 1.0);
    refl = mix(refl, white_rib, rib_mask * 0.92);
    refl = mix(refl, frond_col, canopy_ref * 0.86);

    // Smooth exposure-aware HDR shoulder matching `lm_conservatory_glass`.
    let cap = 2.65 / max(look.key.w, 0.05);
    let rl = lk_luma(refl);
    if (rl > cap) {
        refl = refl * (cap * (1.0 + 0.18 * log(rl / cap)) / max(rl, 1e-5));
    }
    return refl;
}

fn lm_conservatory_herringbone(p: vec2<f32>) -> vec4<f32> {
    // Exact seamless 2:1 interlocking herringbone brick at 45 degrees (brick W = 0.095 m, L = 0.19 m).
    // Returns (brick_id.x, brick_id.y, local_u in [0,1], local_v in [0,1]).
    let sc = vec2<f32>(p.x + p.y, p.y - p.x) * (0.70710678 / 0.095);
    let fl = floor(sc);
    let fr = fract(sc);
    let d = fl.x - fl.y;
    let m = d - floor(d * 0.25) * 4.0;
    if (m < 0.5) {
        return vec4<f32>(fl.x, fl.y, fr.x * 0.5, fr.y);
    }
    if (m < 1.5) {
        return vec4<f32>(fl.x - 1.0, fl.y, 0.5 + fr.x * 0.5, fr.y);
    }
    if (m < 2.5) {
        return vec4<f32>(fl.x, fl.y - 1.0, 0.5 + fr.y * 0.5, fr.x);
    }
    return vec4<f32>(fl.x, fl.y, fr.y * 0.5, fr.x);
}

// Normalized [0, 1] relief heightfield for Conservatory vestibule diagonal checkerboard tiles.
fn lm_vestibule_tile_h(uv: vec2<f32>) -> f32 {
    let t_sz = 0.42;
    let rot = vec2<f32>(uv.x + uv.y, uv.y - uv.x) * (0.70710678 / t_sz);
    let tc = floor(rot);
    let tf = fract(rot);
    let edge = min(min(tf.x, 1.0 - tf.x), min(tf.y, 1.0 - tf.y));
    let bevel = lm_ss(0.012, 0.048, edge);
    let tv = lm_cell_hash(vec3<f32>(tc.x, tc.y, 61.0));
    let micro = lm_noise(vec3<f32>(uv.x * 6.5, uv.y * 6.5, 4.1)) * 0.04;
    return clamp(bevel * (0.88 + 0.08 * tv + micro), 0.0, 1.0);
}

// Normalized [0, 1] relief heightfield for Conservatory red herringbone brick aisles:
// proud rounded/worn brick faces with subtle per-brick height variation dropping into recessed mortar joints.
fn lm_herringbone_h(uv: vec2<f32>) -> f32 {
    let hb = lm_conservatory_herringbone(uv);
    let edge_u = min(hb.z, 1.0 - hb.z);
    let edge_v = min(hb.w, 1.0 - hb.w);
    let bu = lm_ss(0.016, 0.068, edge_u);
    let bv = lm_ss(0.032, 0.130, edge_v);
    let brick_face = bu * bv;
    let h_jit = lm_cell_hash(vec3<f32>(hb.x, hb.y, 53.0));
    // Slight subtle worn hollow on old pedestrian-trafficked kiln bricks + fine clay grain.
    let dish = (1.0 - 4.0 * (hb.z - 0.5) * (hb.z - 0.5)) * (1.0 - 4.0 * (hb.w - 0.5) * (hb.w - 0.5));
    let clay_h = lm_noise(vec3<f32>(uv.x * 19.0, uv.y * 19.0, 7.4)) * 0.055;
    let face_h = 0.80 + 0.14 * h_jit - 0.06 * dish + clay_h;
    let mortar_h = 0.08 + 0.04 * lm_noise(vec3<f32>(uv.x * 34.0, uv.y * 34.0, 2.1));
    return clamp(mix(mortar_h, face_h, brick_face), 0.0, 1.0);
}

fn lm_conservatory_floor(
    s: ptr<function, Surface>,
    world: vec3<f32>,
    n: vec3<f32>,
    dpx: vec3<f32>,
    dpy: vec3<f32>,
    ft: vec3<f32>,
    fb: vec3<f32>,
    uv: vec2<f32>,
    du: vec2<f32>,
    dv: vec2<f32>,
) {
    let fp = max(length(du), length(dv));
    let lum = dot((*s).albedo, vec3<f32>(0.2126, 0.7152, 0.0722));
    if (lum > 0.42) {
        // South Entry Vestibule: diagonal warm cream limestone & Victorian terracotta-slate checkerboard tile
        // with adaptive 5/8-step POM recessed grout, directional self-shadowing, 4K stone micro-grain & damp sheen.
        let keep_4k_t = lm_4k_keep(fp);
        let pom_w = lm_pom_weight(world, n, fp, 4.0, 14.0);
        let depth_t = 0.008 * pom_w;
        var uv_p = uv;
        var hit_h = 1.0;
        if (pom_w > 0.01) {
            let n_steps = select(5, 8, fp < 0.0045);
            let inv_st = 1.0 / f32(n_steps);
            let step_uv = lm_pom_duv(world, n, ft, fb, depth_t) * inv_st;
            var cur_l = 1.0;
            var cur_uv = uv;
            var cur_h = lm_vestibule_tile_h(cur_uv);
            var prev_l = 1.0;
            var prev_h = cur_h;
            var prev_uv = cur_uv;
            for (var i = 0; i < n_steps; i = i + 1) {
                if (cur_h >= cur_l) {
                    break;
                }
                prev_l = cur_l;
                prev_h = cur_h;
                prev_uv = cur_uv;
                cur_l = cur_l - inv_st;
                cur_uv = cur_uv + step_uv;
                cur_h = lm_vestibule_tile_h(cur_uv);
            }
            let after_d = cur_h - cur_l;
            let before_d = prev_l - prev_h;
            let t_ref = clamp(before_d / max(after_d + before_d, 1e-4), 0.0, 1.0);
            uv_p = mix(prev_uv, cur_uv, t_ref);
            hit_h = clamp(mix(prev_h, cur_h, t_ref), 0.0, 1.0);
        }
        let d_off = uv_p - uv;
        let world_p = world + ft * d_off.x + fb * d_off.y;

        let t_sz = 0.42;
        let rot = vec2<f32>(uv_p.x + uv_p.y, uv_p.y - uv_p.x) * (0.70710678 / t_sz);
        let tc = floor(rot);
        let tf = fract(rot);
        let parity = abs((tc.x + tc.y) - floor((tc.x + tc.y) * 0.5) * 2.0);
        let tv = lm_cell_hash(vec3<f32>(tc.x, tc.y, 61.0)) - 0.5;
        let vein = lm_noise(world_p * 5.2 + vec3<f32>(1.4, 2.7, 3.9));
        let stone_4k = lm_noise(world_p * 92.0 + vec3<f32>(6.3, 1.7, 11.4)) * keep_4k_t;
        let near_t = 1.0 - lm_ss(0.012, 0.085, fp);
        let edge = min(min(tf.x, 1.0 - tf.x), min(tf.y, 1.0 - tf.y));
        let grout = (1.0 - lm_ss(0.0, 0.026, edge)) * near_t;
        let bevel_catch = (1.0 - lm_ss(0.022, 0.058, edge)) * (1.0 - grout) * near_t;
        let cream = vec3<f32>(0.64, 0.57, 0.46) * (1.0 + 0.06 * tv + 0.045 * vein + 0.032 * stone_4k);
        let slate = vec3<f32>(0.24, 0.14, 0.10) * (1.0 + 0.08 * tv + 0.055 * vein + 0.038 * stone_4k);
        let base_t = mix(cream, slate, step(0.5, parity)) * (1.0 + 0.035 * bevel_catch);
        let col_t = mix(base_t, vec3<f32>(0.095, 0.088, 0.078) * (1.0 + 0.12 * stone_4k), grout * 0.88);
        let damp_t = lm_ss(0.24, 0.72, lm_noise(world_p * 0.85 + vec3<f32>(2.1, 0.0, 4.4)));

        // 2-tap directional sun self-shadowing across depressed grout lines.
        var self_sh = 1.0;
        let nl_g = dot(look.key_dir.xyz, n);
        if (pom_w > 0.01 && nl_g > 0.06 && hit_h < 0.94) {
            let l_duv = lm_pom_sun_duv(n, ft, fb, depth_t);
            let climb = 1.0 - hit_h;
            let s1 = lm_vestibule_tile_h(uv_p + l_duv * (climb * 0.45)) - (hit_h + climb * 0.45);
            let s2 = lm_vestibule_tile_h(uv_p + l_duv * (climb * 0.88)) - (hit_h + climb * 0.88);
            let occ = clamp(max(s1 * 2.6, s2 * 2.0), 0.0, 1.0) * pom_w * lm_ss(0.06, 0.24, nl_g);
            self_sh = 1.0 - occ * 0.52;
        }

        var bn = n;
        let ft_fade = lm_fade(fp, t_sz);
        if (ft_fade > 0.0) {
            let eps = clamp(fp * 0.65, 0.00055, 0.020);
            let h_c = lm_vestibule_tile_h(uv_p) * (0.008 * ft_fade) + 0.00045 * stone_4k;
            let su = lm_noise((world_p + ft * eps) * 92.0 + vec3<f32>(6.3, 1.7, 11.4)) * keep_4k_t;
            let sv = lm_noise((world_p + fb * eps) * 92.0 + vec3<f32>(6.3, 1.7, 11.4)) * keep_4k_t;
            let h_u = lm_vestibule_tile_h(uv_p + vec2<f32>(eps, 0.0)) * (0.008 * ft_fade) + 0.00045 * su;
            let h_v = lm_vestibule_tile_h(uv_p + vec2<f32>(0.0, eps)) * (0.008 * ft_fade) + 0.00045 * sv;
            let du_h = clamp((h_u - h_c) / eps, -0.85, 0.85);
            let dv_h = clamp((h_v - h_c) / eps, -0.85, 0.85);
            bn = normalize(n - ft * du_h - fb * dv_h);
        }

        (*s).albedo = col_t * mix(1.0, 0.84, damp_t) * mix(1.0, self_sh, 0.65);
        (*s).ao = clamp((*s).ao * (1.0 - 0.34 * grout) * mix(1.0, self_sh, 0.50), 0.20, 1.0);
        (*s).rough = clamp(mix(0.32, 0.11, damp_t) + 0.38 * grout + 0.04 * vein + 0.04 * stone_4k - 0.05 * bevel_catch, 0.08, 0.88);
        (*s).n = bn;
        (*s).metal = 0.0;
        // Horizontal Conservatory floors do not route through vertical glass-RT; apply crisp vault sheen unconditionally.
        if (damp_t > 0.08) {
            let v_t = normalize(frame.cam_pos.xyz - world_p);
            let pn_t = normalize(mix(bn, n, damp_t * 0.65));
            let fres_t = 0.036 + 0.90 * pow(1.0 - max(dot(pn_t, v_t), 0.0), 4.2);
            rm_emit = rm_emit + lm_conservatory_vault_refl(world_p, reflect(-v_t, pn_t)) * (fres_t * damp_t * (1.0 - grout * 0.6) * 0.38);
        }
// sf:AAA_BUILDINGS+
        aaa_bldg_on = true;
        aaa_glass_cov = 0.0;
// sf:end
        return;
    }

    // Damp weathered red herringbone brick walkway (Palm Dome & West/East Wings):
    // True 4K photogrammetry herringbone brick (`herringbone_pavement`) with height-map POM,
    // 2-tap sun self-shadowing, authentic terracotta-brick warmth & physical greenhouse watering
    // puddles reflecting curved white Victorian roof ribs unconditionally across all backends.
    if (SF_PARK_PBR4K && park_pbr4k_on()) {
        let p4 = park_pbr4k_sample(
            world, world, n, ft, fb, dpx, dpy,
            PARK_4K_HERRINGBONE, vec2<f32>(1.0, 1.0), vec2<f32>(0.0), false,
            0.014, 4.5, 16.0, 0.62, 0.94,
        );
        let wp = p4.world_p;
        let hit_h = p4.h;
        let mortar = 1.0 - lm_ss(0.14, 0.42, hit_h);
        let wear = lm_noise(wp * 1.45 + vec3<f32>(5.4, 0.0, 2.8)) * 0.5 + 0.5;
        let warm_var = lm_noise(wp * 0.55 + vec3<f32>(2.1, 0.0, 7.9)) * 0.5 + 0.5;

        // Harmonize real 4K herringbone photogrammetry (`mean_rgb=[0.113,0.084,0.058]`) to authentic
        // Conservatory weathered kiln-fired terracotta red brick while keeping recessed mortar earthy grey.
        let brick_tint = mix(vec3<f32>(2.10, 1.18, 1.00), vec3<f32>(2.68, 1.54, 1.24), warm_var);
        let mortar_tint = vec3<f32>(0.78, 0.84, 0.88);
        let dry_col = p4.alb * mix(brick_tint, mortar_tint, mortar * 0.85) * (0.88 + 0.22 * wear);

        // Broad, smoothly feathered organic watering-runoff sheets pooling first in real scanned mortar joints.
        let wet_field = lm_noise(wp * vec3<f32>(0.28, 0.4, 0.42) + vec3<f32>(1.9, 0.0, 6.3)) * 0.70
            + lm_noise(wp * 1.15 + vec3<f32>(8.2, 0.0, 3.1)) * 0.30;
        let water_level = lm_ss(-0.02, 0.66, wet_field) * 0.94;
        let puddle = lm_ss(hit_h - 0.14, hit_h + 0.08, water_level);
        let meniscus = exp(-abs(water_level - hit_h) / 0.055) * lm_ss(0.10, 0.36, water_level);
        let mortar_damp = lm_ss(-0.28, 0.24, wet_field) * mortar * 0.82;
        let damp = clamp(lm_ss(-0.22, 0.46, wet_field) * 0.78 + puddle * 0.55 + mortar_damp * 0.35 + meniscus * 0.28, 0.0, 1.0);

        let wet_darken = mix(vec3<f32>(1.0), vec3<f32>(0.72, 0.62, 0.56), damp);
        let sh_eff = mix(1.0, p4.self_sh, 0.66 * (1.0 - puddle * 0.45));
        let final_col = dry_col * wet_darken * sh_eff;
        let bn = normalize(mix(p4.n, n, puddle * 0.94));

        let rough_dry = clamp(p4.rough + 0.08 * mortar, 0.66, 0.96);
        let rough_damp = clamp(0.24 + 0.20 * p4.rough + 0.12 * mortar - 0.08 * meniscus, 0.18, 0.52);
        let rough_puddle = clamp(0.046 + 0.045 * (1.0 - puddle), 0.044, 0.11);
        let final_rough = mix(mix(rough_dry, rough_damp, damp), rough_puddle, puddle);

        (*s).albedo = final_col;
        (*s).ao = clamp((*s).ao * mix(0.42, 1.0, p4.ao) * mix(1.0, p4.self_sh, 0.52), 0.18, 1.0);
// sf:MICRO_SHADOW+
        lk_mat_ao_set(mix(0.42, 1.0, p4.ao)); // (`--micro-shadow`)
// sf:end
        (*s).n = bn;
        (*s).rough = final_rough;
        (*s).metal = 0.0;

        let sheen_w = clamp(puddle + meniscus * 0.28 + damp * 0.18 * (1.0 - mortar), 0.0, 1.0);
        if (sheen_w > 0.02) {
            let v_b = normalize(frame.cam_pos.xyz - wp);
            let r_b = reflect(-v_b, bn);
            let vault_r = lm_conservatory_vault_refl(wp, r_b);
            let nv_b = max(dot(bn, v_b), 0.02);
            let fres_b = 0.042 + 0.92 * pow(1.0 - nv_b, 4.1);
            let pool_mask = clamp(mix(damp * 0.14 + meniscus * 0.18, 1.0, puddle * (1.0 - mortar * 0.25)), 0.0, 1.0);
            rm_emit = rm_emit + vault_r * (fres_b * pool_mask * 0.86);
        }
// sf:AAA_BUILDINGS+
        aaa_bldg_on = true;
        aaa_glass_cov = 0.0;
// sf:end
        return;
    }
    if (SF_PARK_PBR4K) {
        (*s).rough = 0.78;
        (*s).metal = 0.0;
        return;
    }

    // Fallback when 4K park PBR textures are not loaded: Phase 6 procedural herringbone POM + CC0 grain.
    let keep_4k_b = lm_4k_keep(fp);
    let pom_w = lm_pom_weight(world, n, fp, 4.5, 16.0);
    let depth_b = 0.014 * pom_w;
    var uv_p = uv;
    var hit_h = 0.90;
    if (pom_w > 0.01) {
        let n_steps = select(6, 10, fp < 0.0045);
        let inv_st = 1.0 / f32(n_steps);
        let step_uv = lm_pom_duv(world, n, ft, fb, depth_b) * inv_st;
        var cur_l = 1.0;
        var cur_uv = uv;
        var cur_h = lm_herringbone_h(cur_uv);
        var prev_l = 1.0;
        var prev_h = cur_h;
        var prev_uv = cur_uv;
        for (var i = 0; i < n_steps; i = i + 1) {
            if (cur_h >= cur_l) {
                break;
            }
            prev_l = cur_l;
            prev_h = cur_h;
            prev_uv = cur_uv;
            cur_l = cur_l - inv_st;
            cur_uv = cur_uv + step_uv;
            cur_h = lm_herringbone_h(cur_uv);
        }
        let after_d = cur_h - cur_l;
        let before_d = prev_l - prev_h;
        let t_ref = clamp(before_d / max(after_d + before_d, 1e-4), 0.0, 1.0);
        uv_p = mix(prev_uv, cur_uv, t_ref);
        hit_h = clamp(mix(prev_h, cur_h, t_ref), 0.0, 1.0);
    } else {
        hit_h = lm_herringbone_h(uv_p);
    }
    let d_off = uv_p - uv;
    let world_p = world + ft * d_off.x + fb * d_off.y;

    let hb = lm_conservatory_herringbone(uv_p);
    let near_b = 1.0 - lm_ss(0.008, 0.068, fp);
    let bv1 = lm_cell_hash(vec3<f32>(hb.x, hb.y, 11.0));
    let bv2 = lm_cell_hash(vec3<f32>(hb.x, hb.y, 37.0)) - 0.5;
    let clay = lm_noise(world_p * 18.0 + vec3<f32>(3.1, 1.2, 7.4));
    let grit_4k = lm_noise(world_p * 105.0 + vec3<f32>(11.4, 3.2, 17.8)) * keep_4k_b;
    let wear = lm_noise(world_p * 2.1 + vec3<f32>(5.4, 0.0, 2.8));
    let edge_u = min(hb.z, 1.0 - hb.z);
    let edge_v = min(hb.w, 1.0 - hb.w);
    let mu = 1.0 - lm_ss(0.0, 0.036, edge_u);
    let mv = 1.0 - lm_ss(0.0, 0.072, edge_v);
    let mortar = clamp(mu + mv - mu * mv, 0.0, 1.0) * near_b;
    let edge_chip = (1.0 - lm_ss(0.030, 0.078, min(edge_u * 2.0, edge_v))) * (1.0 - mortar) * near_b;

    // Warm Victorian kiln-fired brick palette: terracotta, burnt sienna, weathered rose-brown & dark clinker.
    let brick_a = vec3<f32>(0.34, 0.132, 0.084);
    let brick_b = vec3<f32>(0.22, 0.088, 0.058);
    let brick_c = vec3<f32>(0.44, 0.188, 0.114);
    var brick_col = mix(brick_a, brick_b, lm_ss(0.22, 0.84, bv1));
    brick_col = mix(brick_col, brick_c, lm_ss(0.66, 0.96, bv1) * 0.74);
    brick_col = brick_col * (1.0 + 0.12 * bv2 + 0.08 * clay + 0.08 * wear + 0.055 * grit_4k + 0.04 * edge_chip);
    let mortar_col = vec3<f32>(0.062, 0.058, 0.048) * (1.0 + 0.16 * clay + 0.14 * grit_4k);
    var dry_col = mix(brick_col, mortar_col, mortar * 0.90);

    // Physical depression-first greenhouse watering & condensation puddles:
    // broad, smoothly feathered organic watering runoff sheets filling depressed mortar & worn bricks first
    // (avoiding small dark polka-dot spots in raking golden-hour sunlight).
    let wet_field = lm_noise(world_p * vec3<f32>(0.28, 0.4, 0.42) + vec3<f32>(1.9, 0.0, 6.3)) * 0.70
        + lm_noise(world_p * 1.15 + vec3<f32>(8.2, 0.0, 3.1)) * 0.30;
    let water_level = lm_ss(-0.02, 0.66, wet_field) * 0.94;
    let puddle = lm_ss(hit_h - 0.14, hit_h + 0.08, water_level);
    let meniscus = exp(-abs(water_level - hit_h) / 0.055) * lm_ss(0.10, 0.36, water_level);
    let mortar_damp = lm_ss(-0.28, 0.24, wet_field) * mortar * 0.82;
    let damp = clamp(lm_ss(-0.22, 0.46, wet_field) * 0.78 + puddle * 0.55 + mortar_damp * 0.35 + meniscus * 0.28, 0.0, 1.0);

    // Subtle rich capillary darkening (warm glazed terracotta-sienna, never black oil stains in golden-hour sun).
    let wet_darken = mix(vec3<f32>(1.0), vec3<f32>(0.72, 0.62, 0.56), damp);
    var final_col = dry_col * wet_darken;

    // 2-tap directional sun self-shadowing across recessed mortar & brick shoulders (reduced where water fills recess).
    var self_sh = 1.0;
    let nl_g = dot(look.key_dir.xyz, n);
    if (pom_w > 0.01 && nl_g > 0.06 && hit_h < 0.95) {
        let l_duv = lm_pom_sun_duv(n, ft, fb, depth_b);
        let climb = 1.0 - hit_h;
        let s1 = lm_herringbone_h(uv_p + l_duv * (climb * 0.42)) - (hit_h + climb * 0.42);
        let s2 = lm_herringbone_h(uv_p + l_duv * (climb * 0.86)) - (hit_h + climb * 0.86);
        let occ = clamp(max(s1 * 2.8, s2 * 2.1), 0.0, 1.0) * pom_w * lm_ss(0.06, 0.24, nl_g);
        self_sh = 1.0 - occ * 0.62 * (1.0 - puddle * 0.45);
    }
    final_col = final_col * mix(1.0, self_sh, 0.65);

    // Consistent tangent-space normal derivation directly from `lm_herringbone_h` + 4K kiln grit
    // (0.55 mm min step unlocks razor-sharp 4K brick shoulders), flattening cleanly on standing puddles.
    var bn = n;
    let fb_fade = lm_fade(fp, 0.095);
    if (fb_fade > 0.0) {
        let eps = clamp(fp * 0.65, 0.00055, 0.018);
        let h_scale = 0.014 * fb_fade;
        let h_c = lm_herringbone_h(uv_p) * h_scale + 0.00065 * grit_4k;
        let gu = lm_noise((world_p + ft * eps) * 105.0 + vec3<f32>(11.4, 3.2, 17.8)) * keep_4k_b;
        let gv = lm_noise((world_p + fb * eps) * 105.0 + vec3<f32>(11.4, 3.2, 17.8)) * keep_4k_b;
        let h_u = lm_herringbone_h(uv_p + vec2<f32>(eps, 0.0)) * h_scale + 0.00065 * gu;
        let h_v = lm_herringbone_h(uv_p + vec2<f32>(0.0, eps)) * h_scale + 0.00065 * gv;
        let du_h = clamp((h_u - h_c) / eps, -1.15, 1.15);
        let dv_h = clamp((h_v - h_c) / eps, -1.15, 1.15);
        let brick_n = normalize(n - ft * du_h - fb * dv_h);
        bn = normalize(mix(brick_n, n, puddle * 0.94));
    }

    // High-contrast physical roughness: dry matte terracotta (0.78..0.92), damp brick (0.24..0.38), glossy puddles (0.045..0.11).
    let rough_dry = clamp(0.80 + 0.08 * clay + 0.06 * grit_4k + 0.12 * mortar - 0.05 * edge_chip, 0.68, 0.95);
    let rough_damp = clamp(0.28 + 0.08 * clay + 0.04 * grit_4k + 0.14 * mortar - 0.08 * meniscus, 0.18, 0.50);
    let rough_puddle = clamp(0.046 + 0.045 * (1.0 - puddle), 0.044, 0.11);
    var final_rough = mix(mix(rough_dry, rough_damp, damp), rough_puddle, puddle);
    // Reuse existing CC0 porous mineral grain (`CC0_L_WHITE_STUCCO`) on dry/damp bricks for photographic micro-roughness (zero competing mortar grid).
    if (cc0_on(CC0_RUN_WALLS)) {
        let tap = lm_cc0_tap(uv_p, du, dv, CC0_L_WHITE_STUCCO, vec2<f32>(2.8, 2.8), false);
        let dry_w = near_b * (1.0 - puddle * 0.85);
        final_col = final_col * mix(vec3<f32>(1.0), tap.alb.rgb, 0.16 * dry_w);
        final_rough = clamp(final_rough * mix(1.0, tap.rough, 0.24 * dry_w), 0.044, 0.96);
        bn = lm_blend_cc0_normal(bn, ft, fb, tap.n, 0.18 * dry_w);
    }

    (*s).albedo = final_col;
    (*s).ao = clamp((*s).ao * (1.0 - 0.42 * mortar * (1.0 - puddle * 0.35)) * mix(1.0, self_sh, 0.55), 0.18, 1.0);
    (*s).n = bn;
    (*s).rough = final_rough;
    (*s).metal = 0.0;

    // Crisp Fresnel reflection of the sunlit glasshouse dome & curved white Victorian ribs in standing water films.
    // Horizontal Conservatory floors do not route through vertical glass-RT (`abs(ng.y) < 0.72`), so keep full mirror
    // vault reflections active identically under both live Metal `SF_GLASS_RT=true` and raster/SSR.
    let sheen_w = clamp(puddle + meniscus * 0.28 + damp * 0.18 * (1.0 - mortar), 0.0, 1.0);
    if (sheen_w > 0.02) {
        let v_b = normalize(frame.cam_pos.xyz - world_p);
        let r_b = reflect(-v_b, bn);
        let vault_r = lm_conservatory_vault_refl(world_p, r_b);
        let nv_b = max(dot(bn, v_b), 0.02);
        let fres_b = 0.042 + 0.92 * pow(1.0 - nv_b, 4.1);
        let pool_mask = clamp(mix(damp * 0.14 + meniscus * 0.18, 1.0, puddle * (1.0 - mortar * 0.25)), 0.0, 1.0);
        rm_emit = rm_emit + vault_r * (fres_b * pool_mask * 0.86);
    }
// sf:AAA_BUILDINGS+
    aaa_bldg_on = true;
    aaa_glass_cov = 0.0;
// sf:end
}

// Gentle calm animated capillary ripple height for Conservatory interior water pools (amplitude ~0.52 mm):
// subtly undulates reflected overhead Victorian arches so the water reads unambiguously as calm liquid glass.
fn lm_pool_ripple_h(p_xz: vec2<f32>, t: f32) -> f32 {
    let w1 = sin(p_xz.x * 4.6 + p_xz.y * 3.4 - t * 0.72) * 0.48
        + cos(p_xz.x * 3.1 - p_xz.y * 5.6 + t * 0.54) * 0.36;
    let w2 = lm_noise(vec3<f32>(p_xz.x * 2.8 + t * 0.14, 1.2, p_xz.y * 3.1 - t * 0.11)) * 0.62;
    return (w1 * 0.45 + w2 * 0.55) * 0.00052;
}

fn lm_conservatory_water(
    s: ptr<function, Surface>,
    world: vec3<f32>,
    n: vec3<f32>,
    dpx: vec3<f32>,
    dpy: vec3<f32>,
) {
    // Mirror-dark obsidian-emerald Conservatory lily-pool & dome basin water:
    // calm capillary ripples coupled to live `LiquidGpu` ripples (drips, lily-pad disturbances),
    // physical water Fresnel reflecting live RT+SSR Victorian arches & palms at grazing angles,
    // and refracted shallow Victorian dressed-limestone basin floor + animated caustics at steep gaze.
    let t = skyu.wet.w;
    let fp_pool = max(length(dpx.xz), length(dpy.xz));
    let eps = clamp(fp_pool * 0.85, 0.004, 0.035);
    let h0 = lm_pool_ripple_h(world.xz, t);
    let hx = lm_pool_ripple_h(world.xz + vec2<f32>(eps, 0.0), t);
    let hz = lm_pool_ripple_h(world.xz + vec2<f32>(0.0, eps), t);
    var sx = clamp((hx - h0) / eps, -0.05, 0.05);
    var sz = clamp((hz - h0) / eps, -0.05, 0.05);
    var lq_energy = 0.0;
    // (`--liquid-physics`) Couple dynamic ripples from drips, lily pads, and splashes cleanly into
    // Conservatory pools so live RT+SSR glasshouse reflections undulate naturally.
    if (lq_active()) {
        let lq_w = lq_window_w(world.xz);
        if (lq_w > 0.01) {
            let lg = clamp(lq_grad_h(world.xz) * (1.15 * lq_w), vec2<f32>(-0.18), vec2<f32>(0.18));
            sx = sx + lg.x;
            sz = sz + lg.y;
            lq_energy = length(lg);
        }
    }
    let wn = normalize(vec3<f32>(n.x - sx, n.y, n.z - sz));

    let v = normalize(frame.cam_pos.xyz - world);
    let nv = max(dot(wn, v), 0.02);
    let r = reflect(-v, wn);
    let vault_refl = lm_conservatory_vault_refl(world, r);

    // Physical water Schlick Fresnel calibrated so both steep Palm Dome basin views and grazing West Wing
    // lily pool views reflect crisp luminous white Victorian arches across deep obsidian-emerald liquid glass.
    let fres = clamp(0.048 + 0.90 * pow(1.0 - nv, 3.8), 0.048, 0.94);

    // Shallow clear freshwater clarity (~0.48-0.62 m): Snell-refracted dressed Victorian limestone
    // basin slabs + mossy mortar patina + animated caustics visible at steep gaze, fading cleanly
    // into deep obsidian-emerald mirror reflections at grazing angles.
    let calm_v = 0.5 + 0.5 * lm_noise(vec3<f32>(world.x * 1.4, 0.6, world.z * 1.4));
    let depth_col = mix(vec3<f32>(0.0014, 0.0072, 0.0048), vec3<f32>(0.0036, 0.0145, 0.0088), calm_v);
    let cos_t = sqrt(max(1.0 - (1.0 - nv * nv) / (1.333 * 1.333), 0.08));
    let basin_depth = 0.48 + 0.14 * calm_v;
    let refr_xz = world.xz - v.xz * (basin_depth * 0.58 / cos_t) + vec2<f32>(sx, sz) * (basin_depth * 0.44);

    // Dressed submerged Victorian limestone masonry floor (running-bond 0.56 x 0.38 m slabs,
    // footprint-filtered so distant basin views stay smooth with zero aliasing).
    let slab_vis = 1.0 - lm_ss(0.014, 0.085, fp_pool);
    let row_i = floor(refr_xz.y / 0.38);
    let slab_q = vec2<f32>((refr_xz.x + fract(row_i * 0.5) * 0.28) / 0.56, refr_xz.y / 0.38);
    let slab_id = floor(slab_q);
    let slab_f = fract(slab_q);
    let seam_d = min(min(slab_f.x, 1.0 - slab_f.x) * 0.56, min(slab_f.y, 1.0 - slab_f.y) * 0.38);
    let seam_m = (1.0 - lm_ss(0.006, 0.022 + fp_pool * 0.55, seam_d)) * slab_vis;
    let slab_h = lm_cell_hash(vec3<f32>(slab_id.x, slab_id.y, 7.0));
    let stone_grain = 0.5 + 0.5 * lm_noise(vec3<f32>(refr_xz.x * 6.5, 1.3, refr_xz.y * 6.5));
    let algae_n = 0.5 + 0.5 * lm_noise(vec3<f32>(refr_xz.x * 2.1, 4.7, refr_xz.y * 2.1));
    let limestone = mix(vec3<f32>(0.11, 0.135, 0.112), vec3<f32>(0.21, 0.228, 0.178), slab_h)
                  * (0.82 + 0.34 * stone_grain);
    let mortar_moss = vec3<f32>(0.026, 0.052, 0.028) * (0.78 + 0.44 * algae_n);
    var basin_floor = mix(limestone, mortar_moss, clamp(seam_m * 0.82 + smoothstep(0.58, 0.88, algae_n) * 0.30, 0.0, 0.90));

    // Animated sunlit caustic web warped by both calm capillary ripples and live `LiquidGpu` slopes.
    let c_xz = refr_xz + vec2<f32>(sx, sz) * 0.65;
    let c1 = abs(lm_noise(vec3<f32>(c_xz.x * 3.6 + t * 0.24, 0.4, c_xz.y * 3.6 - t * 0.17)));
    let c2 = abs(lm_noise(vec3<f32>(c_xz.x * 6.2 - t * 0.19, 2.7, c_xz.y * 5.9 + t * 0.25)));
    let caustic_net = pow(1.0 - min(c1, c2), 4.2);
    let ripple_boost = clamp(1.0 + (sx + sz) * 2.8 + lq_energy * 2.2, 0.72, 1.55);
    let sun_up = lm_ss(0.05, 0.42, look.key_dir.y);
    let env_i = mix(look.ambient.w * look.env_class.y, 1.0, lk_phys());

    // Beer-Lambert emerald-jade transmission visible at steep gaze, vanishing toward grazing angles.
    let path_len = basin_depth / cos_t;
    let absorb = exp(-path_len * vec3<f32>(1.45, 0.68, 0.94));
    let steep_vis = lm_ss(0.16, 0.56, nv) * (1.0 - fres);
    let basin_trans = basin_floor * absorb * (0.85 + 0.75 * caustic_net * sun_up * ripple_boost);
    let caustic_emit = vec3<f32>(0.026, 0.072, 0.044) * look.key.xyz
        * (caustic_net * ripple_boost * sun_up * steep_vis * (1.0 - fres) * 0.14 * env_i);

    // Unified AAA indoor water tag (`ENV_INDOOR_WATER`): supplies `vault_refl` to `look_light.wgsl`
    // as the off-screen fallback behind real SSR (Medium / High no-RT) and hands 100% of specular
    // reflections to Hybrid SSR + Live Metal RT under `--play-look` so actual palm trunks, arching
    // fronds, Victoria lily pads, white columns, and Victorian glasshouse arches reflect in real time.
    lm_water_env = vault_refl;
    rm_emit = rm_emit + caustic_emit;

    (*s).albedo = mix(depth_col * 0.44, basin_trans, steep_vis * 0.78);
    (*s).ao = 0.90;
    (*s).n = wn;
    (*s).rough = clamp(0.022 + min(lq_energy * 0.055, 0.038), 0.020, 0.068);
    (*s).metal = 0.0;
    (*s).env = ENV_INDOOR_WATER;
// sf:AAA_BUILDINGS+
    aaa_bldg_on = true;
    aaa_glass_cov = 0.0;
// sf:end
}

// Triplanar/face-frame CC0 material tap for landmark PBR surfaces.
// Returns relative albedo in `.alb.rgb`, AO ratio in `.alb.a`, tangent-space
// normal slope in `.n`, and roughness ratio in `.rough`.
fn lm_cc0_tap(
    uv: vec2<f32>,
    du: vec2<f32>,
    dv: vec2<f32>,
    layer: i32,
    scale: vec2<f32>,
    rot90: bool,
) -> Cc0Tap {
    var out: Cc0Tap;
    out.alb = vec4<f32>(1.0);
    out.n = vec2<f32>(0.0);
    out.rough = 1.0;
    out.ao = 1.0;
    out.h = 0.5;
    out.metal = 0.0;
    if (layer < 0) {
        return out;
    }
    let inv = cc0_linv(layer) * scale;
    let q = select(vec2<f32>(uv.x, -uv.y), vec2<f32>(uv.y, uv.x), rot90) * inv;
    let gx = select(vec2<f32>(du.x, -du.y), vec2<f32>(du.y, du.x), rot90) * inv;
    let gy = select(vec2<f32>(dv.x, -dv.y), vec2<f32>(dv.y, dv.x), rot90) * inv;
    let t = cc0_tap(q, gx, gy, layer);
    let lm = cc0_lmean(layer);
    let lx = cc0_lmisc(layer);
    out.alb = vec4<f32>(
        clamp(t.alb.rgb / max(lm.rgb, vec3<f32>(1e-3)), vec3<f32>(0.48), vec3<f32>(1.58)),
        clamp(t.ao / max(lx.y, 0.05), 0.35, 1.0),
    );
    out.rough = clamp(t.rough / max(lx.x, 0.05), 0.55, 1.45);
    out.ao = out.alb.a;
    out.h = t.h;
    out.n = select(t.n, vec2<f32>(-t.n.y, t.n.x), rot90);
    return out;
}

fn lm_blend_cc0_normal(base_n: vec3<f32>, ft: vec3<f32>, fb: vec3<f32>, tn: vec2<f32>, strength: f32) -> vec3<f32> {
    let slope = clamp(tn * strength, vec2<f32>(-0.65), vec2<f32>(0.65));
    return normalize(base_n + ft * slope.x + fb * slope.y);
}

// -12.0 ("lm-forged-iron") & dark metal parts of -2.0:
// Micro-pitted forged/cast iron, brushed bronze/brass hardware, and painted
// architectural ironwork. Preserves the caller's base albedo, metalness & roughness.
fn lm_forged_iron(
    s: ptr<function, Surface>,
    world: vec3<f32>,
    n: vec3<f32>,
    dpx: vec3<f32>,
    dpy: vec3<f32>,
    ft: vec3<f32>,
    fb: vec3<f32>,
    uv: vec2<f32>,
    du: vec2<f32>,
    dv: vec2<f32>,
) {
    let fp = max(length(du), length(dv));
    let keep_med = 1.0 - lm_ss(0.015, 0.14, fp);
    let keep_fine = 1.0 - lm_ss(0.004, 0.045, fp);
    let keep_4k = lm_4k_keep(fp);
    let col = (*s).albedo;
    let lum = dot(col, vec3<f32>(0.2126, 0.7152, 0.0722));
    let warm_metal = col.r > col.b * 1.32 && col.g > col.b * 1.12;
    let is_dark_iron = lum < 0.24 && !warm_metal;

    let broad = lm_noise(world * 3.4 + vec3<f32>(2.7, 5.1, 1.9));
    let hammer = lm_noise(world * 19.0 + vec3<f32>(6.3, 1.4, 9.2)) * keep_med;
    let pit_n = lm_noise(world * 54.0 + vec3<f32>(11.2, 7.8, 3.5)) * keep_fine;
    let scale_4k = lm_noise(world * 128.0 + vec3<f32>(4.7, 13.1, 8.9)) * keep_4k;
    let brush = lm_noise(vec3<f32>(uv.x * 52.0, uv.y * 9.0, 2.3)) * keep_fine
        + lm_noise(vec3<f32>(uv.x * 145.0, uv.y * 22.0, 6.7)) * keep_4k * 0.45;
    let edge_wear = lm_ss(0.18, 0.72, hammer * 0.65 + broad * 0.35);
    let pit = lm_ss(0.32, 0.78, -pit_n) * keep_fine;

    // Preserve material metalness/roughness intent while enriching 4K micro-scale variation.
    var alb = col * (1.0 + 0.07 * broad + 0.08 * hammer + 0.05 * select(pit_n + 0.45 * scale_4k, brush, warm_metal));
    if (is_dark_iron) {
        // Forged iron scale & faint warm oxide patina in hammered dimples + bright burnished ridges.
        let oxide = lm_ss(0.28, 0.76, lm_noise(world * 8.5 + vec3<f32>(4.1, 9.3, 2.2))) * (0.45 + 0.55 * pit);
        alb = mix(alb, vec3<f32>(0.095, 0.052, 0.028), oxide * 0.24 * keep_med);
        alb = alb * (1.0 + 0.16 * edge_wear * keep_med - 0.18 * pit + 0.04 * scale_4k);
    } else if (warm_metal) {
        // Aged brushed bronze / brass hardware: warm burnished highlights and darker recessed tarnish.
        alb = alb * (1.0 + 0.14 * edge_wear * keep_med - 0.14 * pit + 0.03 * brush);
    } else {
        // Painted Victorian ironwork / skyline architectural metal.
        alb = alb * (1.0 + 0.07 * edge_wear * keep_med - 0.08 * pit + 0.025 * scale_4k);
    }

    var rough = clamp((*s).rough + 0.07 * broad - 0.10 * edge_wear * keep_med + 0.12 * pit + 0.04 * scale_4k, 0.14, 0.92);
    var ao = clamp((*s).ao * (1.0 - 0.18 * pit), 0.28, 1.0);
    var bn = n;
    if (keep_fine > 0.01) {
        let eps = clamp(fp * 0.65, 0.00055, 0.016);
        let h0 = 0.0022 * hammer - 0.0018 * pit + 0.00055 * scale_4k;
        let hu = 0.0022 * lm_noise((world + ft * eps) * 19.0 + vec3<f32>(6.3, 1.4, 9.2)) * keep_med
            - 0.0018 * lm_ss(0.32, 0.78, -lm_noise((world + ft * eps) * 54.0 + vec3<f32>(11.2, 7.8, 3.5)) * keep_fine) * keep_fine
            + 0.00055 * lm_noise((world + ft * eps) * 128.0 + vec3<f32>(4.7, 13.1, 8.9)) * keep_4k;
        let hv = 0.0022 * lm_noise((world + fb * eps) * 19.0 + vec3<f32>(6.3, 1.4, 9.2)) * keep_med
            - 0.0018 * lm_ss(0.32, 0.78, -lm_noise((world + fb * eps) * 54.0 + vec3<f32>(11.2, 7.8, 3.5)) * keep_fine) * keep_fine
            + 0.00055 * lm_noise((world + fb * eps) * 128.0 + vec3<f32>(4.7, 13.1, 8.9)) * keep_4k;
        let du_h = clamp((hu - h0) / eps, -0.90, 0.90);
        let dv_h = clamp((hv - h0) / eps, -0.90, 0.90);
        bn = normalize(n - ft * du_h - fb * dv_h);
    }
    if (cc0_on(CC0_RUN_WALLS)) {
        let tap = lm_cc0_tap(uv, du, dv, CC0_L_PAINTED_METAL_SHUTTER, vec2<f32>(1.6, 1.6), false);
        alb = alb * mix(vec3<f32>(1.0), tap.alb.rgb, 0.24 * keep_med);
        rough = clamp(rough * mix(1.0, tap.rough, 0.30 * keep_med), 0.16, 0.92);
        ao = clamp(ao * mix(1.0, tap.ao, 0.25 * keep_med), 0.25, 1.0);
// sf:MICRO_SHADOW+
        lk_mat_ao_set(mix(1.0, tap.ao, 0.25 * keep_med)); // (`--micro-shadow`)
// sf:end
        bn = lm_blend_cc0_normal(bn, ft, fb, tap.n, 0.22 * keep_med);
    }
    (*s).albedo = alb;
    (*s).rough = rough;
    (*s).ao = ao;
    (*s).n = bn;
    // Preserve metallic sheen: upgrade dark iron/bronze that arrived with near-zero metalness on -2.0 only.
    if ((*s).metal < 0.05 && (is_dark_iron || warm_metal)) {
        (*s).metal = select(0.68, 0.84, warm_metal);
    }
// sf:AAA_BUILDINGS+
    aaa_bldg_on = true;
    aaa_glass_cov = 0.0;
// sf:end
}

// -2.0 / -2.2 ("lm-victorian-woodwork"):
// Hand-painted Victorian white/ivory greenhouse redwood & cast-iron framing:
// subtle brushed-paint micro-roughness, warm-ivory highlight vs cool-crevice AO,
// condensation/weathering streaks near sills, and interior skylight bounce (-2.2).
fn lm_victorian_woodwork(
    s: ptr<function, Surface>,
    world: vec3<f32>,
    n: vec3<f32>,
    dpx: vec3<f32>,
    dpy: vec3<f32>,
    ft: vec3<f32>,
    fb: vec3<f32>,
    uv: vec2<f32>,
    du: vec2<f32>,
    dv: vec2<f32>,
    floor_y: f32,
    interior_bounce: bool,
) {
    let lum = dot((*s).albedo, vec3<f32>(0.2126, 0.7152, 0.0722));
    if (lum <= 0.35) {
        lm_forged_iron(s, world, n, dpx, dpy, ft, fb, uv, du, dv);
        return;
    }
    let fp = max(length(du), length(dv));
    let keep_med = 1.0 - lm_ss(0.025, 0.18, fp);
    let keep_fine = 1.0 - lm_ss(0.008, 0.065, fp);
    let keep_4k = lm_4k_keep(fp);

    // Subtle hand-brushed oil-paint bristles, timber grain beneath paint & 4K micro-craquelure (smooth continuous columns).
    let broad = lm_noise(world * vec3<f32>(2.4, 3.8, 2.4) + vec3<f32>(1.7, 3.3, 5.1));
    let brush = lm_noise(vec3<f32>(uv.x * 26.0, uv.y * 4.5, 3.7)) * keep_fine;
    let bristle_4k = lm_noise(vec3<f32>(uv.x * 115.0, uv.y * 16.0, 9.4)) * keep_4k;
    let fine = lm_noise(world * 34.0 + vec3<f32>(9.1, 2.4, 6.8)) * keep_fine;
    // Warm sunlit ivory on top/outer faces, slightly cooler shaded crevice tone underneath.
    let under = mix(0.87, 1.0, lm_ss(-0.70, 0.30, n.y));
    let crevice_tint = mix(vec3<f32>(0.95, 0.97, 1.02), vec3<f32>(1.01, 1.00, 0.98), lm_ss(-0.45, 0.55, n.y));
    var alb = (*s).albedo * crevice_tint * (1.0 + 0.036 * broad + 0.024 * brush + 0.016 * bristle_4k + 0.014 * fine) * under;
    var rough = clamp(0.38 + 0.08 * broad + 0.06 * brush + 0.045 * bristle_4k + 0.04 * fine, 0.26, 0.62);
    var ao = (*s).ao * mix(0.88, 1.0, lm_ss(-0.75, 0.15, n.y));

    // Condensation & greenhouse humidity streaks near lower sills / plinth contact.
    let has_floor = abs(floor_y) > 0.01;
    if (has_floor) {
        let h_rel = world.y - floor_y;
        let sill_zone = (1.0 - lm_ss(0.05, 1.05, h_rel)) * lm_ss(-0.35, 0.02, h_rel);
        let streak = lm_ss(0.15, 0.80, lm_noise(vec3<f32>(uv.x * 7.5, h_rel * 0.9, 5.2)));
        let damp = sill_zone * (0.35 + 0.65 * streak);
        alb = alb * mix(vec3<f32>(1.0), vec3<f32>(0.84, 0.86, 0.82), damp * 0.55);
        rough = clamp(rough - 0.10 * damp, 0.22, 0.65);
        ao = ao * (1.0 - 0.14 * sill_zone);
    }

    var bn = n;
    if (keep_fine > 0.01) {
        let eps = clamp(fp * 0.65, 0.00055, 0.016);
        let h0 = 0.0014 * brush + 0.00055 * bristle_4k + 0.0008 * fine;
        let hu = 0.0014 * lm_noise(vec3<f32>((uv.x + eps) * 26.0, uv.y * 4.5, 3.7)) * keep_fine
            + 0.00055 * lm_noise(vec3<f32>((uv.x + eps) * 115.0, uv.y * 16.0, 9.4)) * keep_4k
            + 0.0008 * lm_noise((world + ft * eps) * 34.0 + vec3<f32>(9.1, 2.4, 6.8)) * keep_fine;
        let hv = 0.0014 * lm_noise(vec3<f32>(uv.x * 26.0, (uv.y + eps) * 4.5, 3.7)) * keep_fine
            + 0.00055 * lm_noise(vec3<f32>(uv.x * 115.0, (uv.y + eps) * 16.0, 9.4)) * keep_4k
            + 0.0008 * lm_noise((world + fb * eps) * 34.0 + vec3<f32>(9.1, 2.4, 6.8)) * keep_fine;
        let du_h = clamp((hu - h0) / eps, -0.75, 0.75);
        let dv_h = clamp((hv - h0) / eps, -0.75, 0.75);
        bn = normalize(n - ft * du_h - fb * dv_h);
    }
    if (cc0_on(CC0_RUN_WALLS)) {
        let tap = lm_cc0_tap(uv, du, dv, CC0_L_WHITE_STUCCO, vec2<f32>(1.4, 1.4), false);
        alb = alb * mix(vec3<f32>(1.0), tap.alb.rgb, 0.16 * keep_med);
        rough = clamp(rough * mix(1.0, tap.rough, 0.22 * keep_med), 0.26, 0.64);
        bn = lm_blend_cc0_normal(bn, ft, fb, tap.n, 0.16 * keep_med);
    }

    (*s).albedo = alb;
    (*s).rough = rough;
    (*s).ao = clamp(ao, 0.25, 1.0);
    (*s).n = bn;
    (*s).metal = 0.0;
    if (interior_bounce) {
        let env_i = mix(look.ambient.w * look.env_class.y, 1.0, lk_phys());
        let sky_irr = look.hemi_sky.xyz + look.ambient.xyz * 0.5;
        let sun_irr = look.key.xyz * max(look.key_dir.y, 0.0) * 0.24;
        // Cool misty glasshouse skylight bounce + warm terracotta brick-floor radiosity rising onto
        // downward-facing Victorian arch soffits and lower columns, plus faint botanical green mid-bounce.
        var floor_rad = vec3<f32>(0.0);
        if (has_floor) {
            let h_rel = max(world.y - floor_y, 0.0);
            let low_reach = 1.0 - lm_ss(0.45, 5.2, h_rel);
            let soffit_w = lm_ss(-0.08, -0.78, bn.y);
            let brick_w = clamp(low_reach * 0.58 + soffit_w * 0.65, 0.0, 1.0);
            let flora_w = lm_ss(0.4, 2.4, h_rel) * (1.0 - lm_ss(2.8, 6.2, h_rel)) * (1.0 - abs(bn.y));
            floor_rad = (vec3<f32>(0.68, 0.34, 0.20) * (brick_w * 0.14)
                + vec3<f32>(0.20, 0.38, 0.16) * (flora_w * 0.045)) * (sky_irr + sun_irr);
        }
        rm_emit = rm_emit + (*s).albedo * (sky_irr * 0.16 + floor_rad) * (env_i / LK_PI) * ci_fill();
    }
// sf:AAA_BUILDINGS+
    aaa_bldg_on = true;
    aaa_glass_cov = 0.0;
// sf:end
}

// -3.0 ("lm-carved-limestone"):
// Dressed weathered SF limestone & cast stone: 6-step POM coursed ashlar mortar joints,
// directional self-shadowing, porous mineral grain, beveled shoulders, and mossy damp base.
fn lm_limestone_h(uv: vec2<f32>, coord_y: f32, is_cap: bool) -> f32 {
    let course_h = 0.29;
    let block_w = 0.78;
    let row = floor(coord_y / course_h);
    let stagger = select((row - floor(row * 0.5) * 2.0) * 0.5, 0.0, is_cap);
    let col = floor(uv.x / block_w + stagger);
    let fx = fract(uv.x / block_w + stagger);
    let fy = fract(coord_y / course_h);
    let bx = lm_ss(0.012, 0.052, min(fx, 1.0 - fx));
    let by = select(lm_ss(0.022, 0.095, min(fy, 1.0 - fy)), 1.0, is_cap);
    let face = bx * by;
    let blk_h = lm_cell_hash(vec3<f32>(col, row, 71.0));
    let tool = lm_noise(vec3<f32>(uv.x * 7.5, coord_y * 7.5, 4.1)) * 0.06
        + lm_noise(vec3<f32>(uv.x * 24.0, coord_y * 14.0, 9.2)) * 0.028;
    return clamp(mix(0.06, 0.84 + 0.12 * blk_h + tool, face), 0.0, 1.0);
}

fn lm_carved_limestone(
    s: ptr<function, Surface>,
    world: vec3<f32>,
    n: vec3<f32>,
    dpx: vec3<f32>,
    dpy: vec3<f32>,
    ft: vec3<f32>,
    fb: vec3<f32>,
    uv: vec2<f32>,
    du: vec2<f32>,
    dv: vec2<f32>,
    floor_y: f32,
) {
    let has_floor = abs(floor_y) > 0.01;
    if (SF_PARK_PBR4K && park_pbr4k_on()) {
        // True 4K photogrammetry weathered sandstone/limestone ashlar (`white_sandstone_blocks_02`)
        // with seamless 3D triplanar POM, sun self-shadowing, rising damp & greenhouse moss.
        let p4 = park_pbr4k_triplanar(
            world, n, dpx, dpy,
            PARK_4K_CARVED_LIMESTONE, vec2<f32>(1.0, 1.0),
            0.016, 4.5, 16.0, 0.58, 0.92,
        );
        let wp = p4.world_p;
        let rel_alb = clamp(p4.alb / vec3<f32>(0.464, 0.387, 0.294), vec3<f32>(0.34), vec3<f32>(1.60));
        let macro_s = lm_noise(wp * 0.45 + vec3<f32>(4.1, 2.3, 8.7)) * 0.5 + 0.5;
        let crevice = 1.0 - lm_ss(0.12, 0.46, p4.h);

        var alb = (*s).albedo * rel_alb * (0.91 + 0.16 * macro_s);
        // Calibrate dry limestone roughness matte (`0.70..0.96`; raw sandstone scan has mean 0.53).
        var rough = clamp(mix(0.70, 0.96, p4.rough) + 0.08 * crevice, 0.64, 0.97);
        var ao = (*s).ao * mix(0.46, 1.0, p4.ao);
// sf:MICRO_SHADOW+
        lk_mat_ao_set(mix(0.46, 1.0, p4.ao)); // (`--micro-shadow`)
// sf:end

        if (has_floor) {
            let y_ref = wp.y - floor_y;
            let damp_m = 1.0 - lm_ss(-0.10, 0.52, y_ref);
            let moss_n = lm_ss(0.02, 0.68, (macro_s * 2.0 - 1.0) * 0.55 + lm_noise(wp * 2.4 + vec3<f32>(1.9, 7.2, 4.4)) * 0.45 + crevice * 0.35);
            let moss = (1.0 - lm_ss(-0.08, 0.46, y_ref)) * moss_n;
            let moss_col = mix(vec3<f32>(0.036, 0.082, 0.020), vec3<f32>(0.078, 0.148, 0.030), macro_s);
            alb = alb * mix(1.0, 0.58, damp_m);
            alb = mix(alb, moss_col, moss * 0.54);
            rough = clamp(mix(rough, 0.34, damp_m * 0.65) + 0.14 * moss, 0.30, 0.97);
            ao = ao * (1.0 - 0.24 * damp_m);
        }

        (*s).albedo = alb * mix(1.0, p4.self_sh, 0.65);
        (*s).rough = rough;
        (*s).ao = clamp(ao * mix(1.0, p4.self_sh, 0.50), 0.20, 1.0);
        (*s).n = p4.n;
        (*s).metal = 0.0;
// sf:AAA_BUILDINGS+
        aaa_bldg_on = true;
        aaa_glass_cov = 0.0;
// sf:end
        return;
    }
    if (SF_PARK_PBR4K) {
        (*s).rough = 0.82;
        (*s).metal = 0.0;
        return;
    }

    let fp = max(length(du), length(dv));
    let near_s = 1.0 - lm_ss(0.025, 0.22, fp);
    let keep_fine = 1.0 - lm_ss(0.008, 0.075, fp);
    let keep_4k = lm_4k_keep(fp);
    let is_cap = abs(n.y) >= 0.70;
    let y_ref0 = select(world.y, world.y - floor_y, has_floor);
    let coord_y0 = select(y_ref0, uv.y, is_cap);

    // Adaptive 6/10-step Parallax Occlusion Mapping on dressed limestone ashlar blocks & planter curbs.
    let pom_w = lm_pom_weight(world, n, fp, 4.5, 16.0);
    let depth_s = 0.016 * pom_w;
    var uv_p = uv;
    var coord_y_p = coord_y0;
    var hit_h = 0.90;
    if (pom_w > 0.01) {
        let n_steps = select(6, 10, fp < 0.0045);
        let inv_st = 1.0 / f32(n_steps);
        let step_uv = lm_pom_duv(world, n, ft, fb, depth_s) * inv_st;
        let step_cy = select(ft.y * step_uv.x + fb.y * step_uv.y, step_uv.y, is_cap);
        var cur_l = 1.0;
        var cur_uv = uv;
        var cur_cy = coord_y0;
        var cur_h = lm_limestone_h(cur_uv, cur_cy, is_cap);
        var prev_l = 1.0;
        var prev_h = cur_h;
        var prev_uv = cur_uv;
        var prev_cy = cur_cy;
        for (var i = 0; i < n_steps; i = i + 1) {
            if (cur_h >= cur_l) {
                break;
            }
            prev_l = cur_l;
            prev_h = cur_h;
            prev_uv = cur_uv;
            prev_cy = cur_cy;
            cur_l = cur_l - inv_st;
            cur_uv = cur_uv + step_uv;
            cur_cy = cur_cy + step_cy;
            cur_h = lm_limestone_h(cur_uv, cur_cy, is_cap);
        }
        let after_d = cur_h - cur_l;
        let before_d = prev_l - prev_h;
        let t_ref = clamp(before_d / max(after_d + before_d, 1e-4), 0.0, 1.0);
        uv_p = mix(prev_uv, cur_uv, t_ref);
        coord_y_p = mix(prev_cy, cur_cy, t_ref);
        hit_h = clamp(mix(prev_h, cur_h, t_ref), 0.0, 1.0);
    } else {
        hit_h = lm_limestone_h(uv_p, coord_y_p, is_cap);
    }
    let d_off = uv_p - uv;
    let world_p = world + ft * d_off.x + fb * d_off.y;
    let y_ref = select(world_p.y, world_p.y - floor_y, has_floor);

    let course_h = 0.29;
    let block_w = 0.78;
    let row = floor(coord_y_p / course_h);
    let stagger = select((row - floor(row * 0.5) * 2.0) * 0.5, 0.0, is_cap);
    let col = floor(uv_p.x / block_w + stagger);
    let fx = fract(uv_p.x / block_w + stagger);
    let fy = fract(coord_y_p / course_h);
    let blk_v = lm_cell_hash(vec3<f32>(col, row, 29.0)) - 0.5;
    let blk_warm = lm_cell_hash(vec3<f32>(col, row, 53.0)) - 0.5;

    let mineral = lm_noise(world_p * 5.8 + vec3<f32>(4.1, 2.3, 8.7));
    let pores = lm_noise(world_p * 26.0 + vec3<f32>(13.2, 6.4, 2.9)) * keep_fine;
    let chisel = lm_noise(vec3<f32>(uv_p.x * 36.0, uv_p.y * 12.0, 7.1)) * keep_fine;
    let calcite_4k = lm_noise(world_p * 96.0 + vec3<f32>(5.7, 14.3, 9.8)) * keep_4k;

    let jx = 1.0 - lm_ss(0.0, 0.028, min(fx, 1.0 - fx));
    let jy = select(1.0 - lm_ss(0.0, 0.056, min(fy, 1.0 - fy)), 0.0, is_cap);
    let mortar = clamp(jx + jy - jx * jy, 0.0, 1.0) * near_s;
    let bx_bevel = 1.0 - lm_ss(0.024, 0.068, min(fx, 1.0 - fx));
    let by_bevel = select(1.0 - lm_ss(0.048, 0.120, min(fy, 1.0 - fy)), 0.0, is_cap);
    let edge_catch = clamp(max(bx_bevel, by_bevel), 0.0, 1.0) * (1.0 - mortar) * near_s;

    // 2-tap directional sun self-shadowing across ashlar joints & beveled shoulders.
    var self_sh = 1.0;
    let nl_g = dot(look.key_dir.xyz, n);
    if (pom_w > 0.01 && nl_g > 0.06 && hit_h < 0.95) {
        let l_duv = lm_pom_sun_duv(n, ft, fb, depth_s);
        let l_cy = select(ft.y * l_duv.x + fb.y * l_duv.y, l_duv.y, is_cap);
        let climb = 1.0 - hit_h;
        let s1 = lm_limestone_h(uv_p + l_duv * (climb * 0.42), coord_y_p + l_cy * (climb * 0.42), is_cap) - (hit_h + climb * 0.42);
        let s2 = lm_limestone_h(uv_p + l_duv * (climb * 0.86), coord_y_p + l_cy * (climb * 0.86), is_cap) - (hit_h + climb * 0.86);
        let occ = clamp(max(s1 * 2.8, s2 * 2.1), 0.0, 1.0) * pom_w * lm_ss(0.06, 0.24, nl_g);
        self_sh = 1.0 - occ * 0.58;
    }

    let tint_blk = vec3<f32>(1.0 + 0.048 * blk_warm, 1.0 + 0.014 * blk_warm, 1.0 - 0.048 * blk_warm);
    var alb = (*s).albedo * tint_blk * (1.0 + 0.15 * blk_v + 0.08 * mineral + 0.048 * pores + 0.028 * chisel + 0.042 * calcite_4k + 0.045 * edge_catch);
    let mortar_col = alb * vec3<f32>(0.48, 0.47, 0.43) * (1.0 + 0.10 * calcite_4k);
    alb = mix(alb, mortar_col, mortar * 0.82) * mix(1.0, self_sh, 0.65);
    var rough = clamp(0.84 + 0.07 * mineral + 0.05 * pores + 0.05 * calcite_4k + 0.09 * mortar - 0.08 * edge_catch, 0.62, 0.97);
    var ao = (*s).ao * (1.0 - 0.38 * mortar) * mix(1.0, self_sh, 0.50);

    // Capillary rising damp & lush greenhouse/coastal moss in lower courses and lily-pool basin rims.
    if (has_floor) {
        let damp_m = 1.0 - lm_ss(-0.10, 0.52, y_ref);
        let moss_n = lm_ss(0.02, 0.68, mineral * 0.58 + lm_noise(world_p * 2.4 + vec3<f32>(1.9, 7.2, 4.4)) * 0.42 + mortar * 0.25);
        let moss = (1.0 - lm_ss(-0.08, 0.46, y_ref)) * moss_n;
        let moss_col = mix(vec3<f32>(0.036, 0.082, 0.020), vec3<f32>(0.078, 0.148, 0.030), 0.5 + 0.5 * pores);
        alb = alb * mix(1.0, 0.58, damp_m);
        alb = mix(alb, moss_col, moss * 0.52);
        rough = clamp(mix(rough, 0.34, damp_m * 0.65) + 0.14 * moss, 0.30, 0.97);
        ao = ao * (1.0 - 0.24 * damp_m);
    }

    var bn = n;
    let fj = lm_fade(fp, course_h);
    if (fj > 0.0 || keep_fine > 0.01) {
        let eps = clamp(fp * 0.65, 0.00055, 0.022);
        let h_scale = 0.016 * max(fj, keep_fine * 0.5);
        let h_c = lm_limestone_h(uv_p, coord_y_p, is_cap) * h_scale + 0.00060 * calcite_4k;
        let cu = lm_noise((world_p + ft * eps) * 96.0 + vec3<f32>(5.7, 14.3, 9.8)) * keep_4k;
        let cv = lm_noise((world_p + fb * eps) * 96.0 + vec3<f32>(5.7, 14.3, 9.8)) * keep_4k;
        let h_u = lm_limestone_h(uv_p + vec2<f32>(eps, 0.0), coord_y_p + select(ft.y * eps, 0.0, is_cap), is_cap) * h_scale + 0.00060 * cu;
        let h_v = lm_limestone_h(uv_p + vec2<f32>(0.0, eps), coord_y_p + select(fb.y * eps, eps, is_cap), is_cap) * h_scale + 0.00060 * cv;
        let du_h = clamp((h_u - h_c) / eps, -1.10, 1.10);
        let dv_h = clamp((h_v - h_c) / eps, -1.10, 1.10);
        bn = normalize(n - ft * du_h - fb * dv_h);
    }
    if (cc0_on(CC0_RUN_WALLS)) {
        let tap = lm_cc0_tap(uv_p, du, dv, CC0_L_WHITE_SANDSTONE_BLOCKS_02, vec2<f32>(1.15, 1.15), false);
        alb = alb * mix(vec3<f32>(1.0), tap.alb.rgb, 0.36 * near_s);
        rough = clamp(rough * mix(1.0, tap.rough, 0.32 * near_s), 0.30, 0.97);
        ao = clamp(ao * mix(1.0, tap.ao, 0.35 * near_s), 0.20, 1.0);
// sf:MICRO_SHADOW+
        lk_mat_ao_set(mix(1.0, tap.ao, 0.35 * near_s)); // (`--micro-shadow`)
// sf:end
        bn = lm_blend_cc0_normal(bn, ft, fb, tap.n, 0.42 * near_s);
    }

    (*s).albedo = alb;
    (*s).rough = rough;
    (*s).ao = clamp(ao, 0.20, 1.0);
    (*s).n = bn;
    (*s).metal = 0.0;
// sf:AAA_BUILDINGS+
    aaa_bldg_on = true;
    aaa_glass_cov = 0.0;
// sf:end
}

// -8.0 ("lm-oak-vertical"):
// Vertical rough-sawn historic oak timber (Dutch & Murphy Windmill posts,
// central drive shaft, jambs, newels & stringers). 100% pure procedural
// vertical fiber/knots/seasoning checks + 6-step POM + directional self-shadowing
// + warm hearth/floor radiosity bounce (strictly ZERO horizontal CC0 plank seams).
fn lm_oak_vertical_sample(world: vec3<f32>, uv: vec2<f32>, end_grain: bool) -> vec3<f32> {
    if (end_grain) {
        let q = fract(world.xz * 2.2) - vec2<f32>(0.5);
        let r = length(q) * 24.0 + lm_noise(world * 5.0) * 1.4;
        let ring = 0.5 + 0.5 * sin(r * 6.2831853);
        let radial = abs(sin(atan2(q.y, q.x) * 7.0 + lm_noise(world * 3.0) * 2.0));
        let check_e = 1.0 - lm_ss(0.0, 0.07, radial);
        return vec3<f32>(ring, check_e, 0.0);
    }
    // Warp grain gently in 3D so adjacent faces of an octagonal/square post stay coherent.
    let warp = lm_noise(vec3<f32>(world.x * 1.8, world.y * 0.45, world.z * 1.8)) * 0.22
        + lm_noise(vec3<f32>(world.x * 5.2, world.y * 1.1, world.z * 5.2)) * 0.07;
    // Sparse organic wood knots bowing the vertical fibers.
    let kc = floor(vec2<f32>(uv.x / 0.34, world.y / 0.88));
    let k_has = step(0.68, lm_cell_hash(vec3<f32>(kc.x, kc.y, 19.0)));
    let k_off = vec2<f32>(lm_cell_hash(vec3<f32>(kc.x, kc.y, 31.0)), lm_cell_hash(vec3<f32>(kc.x, kc.y, 47.0))) * 0.54 + 0.23;
    let k_d = (fract(vec2<f32>(uv.x / 0.34, world.y / 0.88)) - k_off) * vec2<f32>(1.0, 2.35);
    let k_r = length(k_d);
    let knot = (1.0 - lm_ss(0.06, 0.24, k_r)) * k_has;
    let bow = exp(-k_r * k_r * 14.0) * 0.16 * k_has;

    // Strictly vertical growth rings & fibrous rough-sawn striations (stretched 14:1 vertically).
    let gx = uv.x * 18.0 + warp * 9.0 + bow * 12.0;
    let ring_wave = sin(gx * 3.14159265 + lm_noise(vec3<f32>(uv.x * 12.0, world.y * 0.9, 1.7)) * 2.2);
    let fiber = lm_noise(vec3<f32>(uv.x * 36.0 + warp * 4.0, world.y * 2.2, world.z * 36.0));
    let grain = clamp(0.5 + 0.32 * ring_wave + 0.30 * fiber, 0.0, 1.0);

    // Sparse thin vertical seasoning checks/cracks running purely vertically along the oak post.
    let cc = floor(vec2<f32>(uv.x / 0.11, world.y / 1.35));
    let c_has = step(0.74, lm_cell_hash(vec3<f32>(cc.x, cc.y, 67.0)));
    let c_pos = 0.22 + 0.56 * lm_cell_hash(vec3<f32>(cc.x, cc.y, 83.0));
    let c_u = abs(fract(uv.x / 0.11) - c_pos + warp * 0.12);
    let c_v = abs(fract(world.y / 1.35) - 0.5);
    let check_v = (1.0 - lm_ss(0.014, 0.048, c_u)) * (1.0 - lm_ss(0.18, 0.44, c_v)) * c_has;
    return vec3<f32>(grain, check_v, knot);
}

fn lm_oak_vertical_h(world: vec3<f32>, uv: vec2<f32>, end_grain: bool) -> f32 {
    let g = lm_oak_vertical_sample(world, uv, end_grain);
    return clamp(0.72 + 0.22 * g.x - 0.72 * g.y + 0.08 * g.z, 0.0, 1.0);
}

fn lm_oak_vertical(
    s: ptr<function, Surface>,
    world: vec3<f32>,
    n: vec3<f32>,
    dpx: vec3<f32>,
    dpy: vec3<f32>,
    ft: vec3<f32>,
    fb: vec3<f32>,
    uv: vec2<f32>,
    du: vec2<f32>,
    dv: vec2<f32>,
    floor_y: f32,
) {
    let fp = max(length(du), length(dv));
    let keep_med = 1.0 - lm_ss(0.025, 0.22, fp);
    let keep_fine = 1.0 - lm_ss(0.006, 0.068, fp);
    let keep_4k = lm_4k_keep(fp);
    let end_grain = abs(n.y) >= 0.80;
    let has_floor = abs(floor_y) > 0.01;

    // True 4K photogrammetry vertical rough-sawn weathered oak (`rough_wood`, strictly vertical grain,
    // ZERO horizontal plank seams): seamless 3D triplanar POM across cylindrical shafts, octagonal posts & jambs.
    if (SF_PARK_PBR4K && park_pbr4k_on() && !end_grain) {
        let p4 = park_pbr4k_triplanar(
            world, n, dpx, dpy,
            PARK_4K_WEATHERED_TIMBER, vec2<f32>(1.0, 0.52),
            0.013, 4.0, 14.0, 0.60, 0.92,
        );
        let wp = p4.world_p;
        let rel_alb = clamp(p4.alb / vec3<f32>(0.154, 0.130, 0.102), vec3<f32>(0.26), vec3<f32>(1.78));
        let broad = lm_noise(vec3<f32>(wp.x * 1.1, wp.y * 0.55, wp.z * 1.1) + vec3<f32>(3.2, 1.4, 7.8));
        let check_crevice = 1.0 - lm_ss(0.14, 0.48, p4.h);

        // Historic mortise-and-tenon oak joinery trunnel pegs near horizontal mortise levels.
        let peg_u = dot(wp, ft);
        let peg_cell = floor(vec2<f32>(peg_u / 0.42, wp.y / 1.65));
        let peg_has = step(0.58, lm_cell_hash(vec3<f32>(peg_cell.x, peg_cell.y, 91.0)));
        let peg_off = vec2<f32>(
            0.30 + 0.40 * lm_cell_hash(vec3<f32>(peg_cell.x, peg_cell.y, 97.0)),
            0.22 + 0.14 * lm_cell_hash(vec3<f32>(peg_cell.x, peg_cell.y, 103.0)),
        );
        let peg_delta = (fract(vec2<f32>(peg_u / 0.42, wp.y / 1.65)) - peg_off) * vec2<f32>(0.42, 1.65);
        let peg_r = length(peg_delta);
        let peg_face = (1.0 - lm_ss(0.011, 0.0145, peg_r)) * peg_has * keep_fine;
        let peg_ring = (1.0 - lm_ss(0.0115, 0.0175, peg_r)) * lm_ss(0.0085, 0.0125, peg_r) * peg_has * keep_fine;

        var alb = (*s).albedo * rel_alb * (1.0 + 0.08 * broad);
        alb = mix(alb, (*s).albedo * vec3<f32>(0.76, 0.64, 0.48), peg_face * 0.80);
        alb = alb * (1.0 - 0.52 * peg_ring) * mix(1.0, p4.self_sh, 0.66);

        // Calibrate oiled historic oak satin ridges vs matte dusty vertical seasoning checks.
        var rough = clamp(mix(0.48, 0.88, p4.rough) + 0.16 * check_crevice + 0.10 * peg_ring, 0.44, 0.96);
        var ao = (*s).ao * mix(0.40, 1.0, p4.ao) * (1.0 - 0.34 * peg_ring) * mix(1.0, p4.self_sh, 0.52);
// sf:MICRO_SHADOW+
        lk_mat_ao_set(mix(0.40, 1.0, p4.ao)); // (`--micro-shadow`)
// sf:end

        if (has_floor) {
            let base_d = 1.0 - lm_ss(-0.05, 0.48, wp.y - floor_y);
            alb = alb * mix(1.0, 0.70, base_d);
            ao = ao * (1.0 - 0.24 * base_d);
        }

        (*s).albedo = alb;
        (*s).rough = rough;
        (*s).ao = clamp(ao, 0.20, 1.0);
        (*s).n = p4.n;
        (*s).metal = 0.0;

        if (has_floor) {
            let h_rel = max(wp.y - floor_y, 0.0);
            let low_w = 1.0 - lm_ss(0.4, 4.4, h_rel);
            let under_w = lm_ss(-0.05, -0.75, p4.n.y);
            let bounce_w = clamp(low_w * 0.55 + under_w * 0.75, 0.0, 1.0);
            let env_i = mix(look.ambient.w * look.env_class.y, 1.0, lk_phys());
            let irr = look.hemi_sky.xyz + look.key.xyz * max(look.key_dir.y, 0.0) * 0.24;
            rm_emit = rm_emit + alb * vec3<f32>(0.64, 0.38, 0.19) * irr * (0.11 * bounce_w * (*s).ao * env_i / LK_PI) * ci_fill();
        }
// sf:AAA_BUILDINGS+
        aaa_bldg_on = true;
        aaa_glass_cov = 0.0;
// sf:end
        return;
    }
    if (SF_PARK_PBR4K) {
        let rings = sin(length(uv) * 46.0 + lm_noise(world * 5.0) * 2.2) * 0.5 + 0.5;
        (*s).albedo = (*s).albedo * (0.86 + 0.22 * rings);
        (*s).rough = 0.84;
        (*s).metal = 0.0;
        return;
    }

    // Adaptive 6/10-step POM carving vertical oak seasoning checks and hand-hewn fiber relief.
    let pom_w = lm_pom_weight(world, n, fp, 4.0, 14.0);
    let depth_o = 0.014 * pom_w;
    var uv_p = uv;
    var world_p = world;
    var hit_h = 0.85;
    if (pom_w > 0.01) {
        let n_steps = select(6, 10, fp < 0.0045);
        let inv_st = 1.0 / f32(n_steps);
        let step_uv = lm_pom_duv(world, n, ft, fb, depth_o) * inv_st;
        let step_w = ft * step_uv.x + fb * step_uv.y;
        var cur_l = 1.0;
        var cur_uv = uv;
        var cur_w = world;
        var cur_h = lm_oak_vertical_h(cur_w, cur_uv, end_grain);
        var prev_l = 1.0;
        var prev_h = cur_h;
        var prev_uv = cur_uv;
        var prev_w = cur_w;
        for (var i = 0; i < n_steps; i = i + 1) {
            if (cur_h >= cur_l) {
                break;
            }
            prev_l = cur_l;
            prev_h = cur_h;
            prev_uv = cur_uv;
            prev_w = cur_w;
            cur_l = cur_l - inv_st;
            cur_uv = cur_uv + step_uv;
            cur_w = cur_w + step_w;
            cur_h = lm_oak_vertical_h(cur_w, cur_uv, end_grain);
        }
        let after_d = cur_h - cur_l;
        let before_d = prev_l - prev_h;
        let t_ref = clamp(before_d / max(after_d + before_d, 1e-4), 0.0, 1.0);
        uv_p = mix(prev_uv, cur_uv, t_ref);
        world_p = mix(prev_w, cur_w, t_ref);
        hit_h = clamp(mix(prev_h, cur_h, t_ref), 0.0, 1.0);
    } else {
        hit_h = lm_oak_vertical_h(world_p, uv_p, end_grain);
    }

    let g0 = lm_oak_vertical_sample(world_p, uv_p, end_grain);
    let broad = lm_noise(vec3<f32>(world_p.x * 1.1, world_p.y * 0.55, world_p.z * 1.1) + vec3<f32>(3.2, 1.4, 7.8));
    let fine_splinter = lm_noise(vec3<f32>(uv_p.x * 64.0, world_p.y * 4.5, 4.1)) * keep_fine;
    // 4K sub-mm oak medullary rays & fine vertical saw-kerf fibers (pure procedural, strictly vertical).
    let fiber_4k = lm_noise(vec3<f32>(uv_p.x * 155.0, world_p.y * 9.0, 11.7)) * keep_4k;

    // Historic mortise-and-tenon oak joinery trunnel pegs (28 mm circular wooden dowels near horizontal mortise levels).
    let peg_cell = floor(vec2<f32>(uv_p.x / 0.42, world_p.y / 1.65));
    let peg_has = select(step(0.58, lm_cell_hash(vec3<f32>(peg_cell.x, peg_cell.y, 91.0))), 0.0, end_grain);
    let peg_off = vec2<f32>(
        0.30 + 0.40 * lm_cell_hash(vec3<f32>(peg_cell.x, peg_cell.y, 97.0)),
        0.22 + 0.14 * lm_cell_hash(vec3<f32>(peg_cell.x, peg_cell.y, 103.0)),
    );
    let peg_delta = (fract(vec2<f32>(uv_p.x / 0.42, world_p.y / 1.65)) - peg_off) * vec2<f32>(0.42, 1.65);
    let peg_r = length(peg_delta);
    let peg_face = (1.0 - lm_ss(0.011, 0.0145, peg_r)) * peg_has * keep_fine;
    let peg_ring = (1.0 - lm_ss(0.0115, 0.0175, peg_r)) * lm_ss(0.0085, 0.0125, peg_r) * peg_has * keep_fine;

    // 2-tap directional sun self-shadowing across vertical seasoning checks & fiber grooves.
    var self_sh = 1.0;
    let nl_g = dot(look.key_dir.xyz, n);
    if (pom_w > 0.01 && nl_g > 0.06 && hit_h < 0.94) {
        let l_duv = lm_pom_sun_duv(n, ft, fb, depth_o);
        let l_w = ft * l_duv.x + fb * l_duv.y;
        let climb = 1.0 - hit_h;
        let s1 = lm_oak_vertical_h(world_p + l_w * (climb * 0.42), uv_p + l_duv * (climb * 0.42), end_grain) - (hit_h + climb * 0.42);
        let s2 = lm_oak_vertical_h(world_p + l_w * (climb * 0.86), uv_p + l_duv * (climb * 0.86), end_grain) - (hit_h + climb * 0.86);
        let occ = clamp(max(s1 * 2.8, s2 * 2.1), 0.0, 1.0) * pom_w * lm_ss(0.06, 0.24, nl_g);
        self_sh = 1.0 - occ * 0.60;
    }

    // Rich aged earlywood vs deep heartwood contrast, dark knots, vertical seasoning splits, oak pegs & crisp close-up fibers.
    let wood_tone = mix(vec3<f32>(0.64, 0.58, 0.50), vec3<f32>(1.28, 1.18, 1.02), g0.x);
    var alb = (*s).albedo * mix(vec3<f32>(1.0), wood_tone, 0.88 * keep_med + 0.12) * (1.0 + 0.09 * broad + 0.075 * fine_splinter + 0.058 * fiber_4k);
    alb = mix(alb, alb * vec3<f32>(0.36, 0.29, 0.22), g0.z * 0.82 * keep_med);
    alb = mix(alb, (*s).albedo * vec3<f32>(0.76, 0.64, 0.48), peg_face * 0.82);
    alb = alb * (1.0 - 0.68 * g0.y * keep_med - 0.55 * peg_ring) * mix(1.0, self_sh, 0.65);

    // Hand-rubbed historic oak sheen on raised heartwood ridges vs matte dusty checks.
    let ridge_polish = lm_ss(0.58, 0.92, g0.x) * (1.0 - g0.y);
    var rough = clamp(0.76 - 0.20 * ridge_polish * keep_med + 0.18 * g0.y * keep_med - 0.06 * g0.z * keep_med + 0.05 * broad + 0.04 * fiber_4k + 0.10 * peg_ring, 0.48, 0.96);
    var ao = (*s).ao * (1.0 - 0.48 * g0.y * keep_med - 0.18 * g0.z * keep_med - 0.34 * peg_ring) * mix(1.0, self_sh, 0.50);

    // Damp darkening near brick/plank floor + warm Windmill hearth & plank-floor radiosity bounce.
    if (has_floor) {
        let base_d = 1.0 - lm_ss(-0.05, 0.48, world_p.y - floor_y);
        alb = alb * mix(1.0, 0.70, base_d);
        ao = ao * (1.0 - 0.24 * base_d);
    }

    var bn = n;
    if (keep_fine > 0.01) {
        let eps = clamp(fp * 0.65, 0.00055, 0.018);
        let h_scale = 0.014 * keep_med;
        let peg_h0 = (0.0024 * peg_face - 0.0028 * peg_ring);
        let h_c = lm_oak_vertical_h(world_p, uv_p, end_grain) * h_scale + 0.0018 * fine_splinter + 0.00065 * fiber_4k + peg_h0;
        let fx_s = lm_noise(vec3<f32>((uv_p.x + eps) * 64.0, (world_p.y + ft.y * eps) * 4.5, 4.1)) * keep_fine;
        let fy_s = lm_noise(vec3<f32>(uv_p.x * 64.0, (world_p.y + fb.y * eps) * 4.5, 4.1)) * keep_fine;
        let f4_u = lm_noise(vec3<f32>((uv_p.x + eps) * 155.0, (world_p.y + ft.y * eps) * 9.0, 11.7)) * keep_4k;
        let f4_v = lm_noise(vec3<f32>(uv_p.x * 155.0, (world_p.y + fb.y * eps) * 9.0, 11.7)) * keep_4k;
        let pr_u = length(peg_delta + vec2<f32>(eps, ft.y * eps));
        let pr_v = length(peg_delta + vec2<f32>(0.0, fb.y * eps));
        let peg_hu = (0.0024 * (1.0 - lm_ss(0.011, 0.0145, pr_u)) - 0.0028 * (1.0 - lm_ss(0.0115, 0.0175, pr_u)) * lm_ss(0.0085, 0.0125, pr_u)) * peg_has * keep_fine;
        let peg_hv = (0.0024 * (1.0 - lm_ss(0.011, 0.0145, pr_v)) - 0.0028 * (1.0 - lm_ss(0.0115, 0.0175, pr_v)) * lm_ss(0.0085, 0.0125, pr_v)) * peg_has * keep_fine;
        let h_u = lm_oak_vertical_h(world_p + ft * eps, uv_p + vec2<f32>(eps, 0.0), end_grain) * h_scale + 0.0018 * fx_s + 0.00065 * f4_u + peg_hu;
        let h_v = lm_oak_vertical_h(world_p + fb * eps, uv_p + vec2<f32>(0.0, eps), end_grain) * h_scale + 0.0018 * fy_s + 0.00065 * f4_v + peg_hv;
        let du_h = clamp((h_u - h_c) / eps, -1.15, 1.15);
        let dv_h = clamp((h_v - h_c) / eps, -1.15, 1.15);
        bn = normalize(n - ft * du_h - fb * dv_h);
    }

    (*s).albedo = alb;
    (*s).rough = rough;
    (*s).ao = clamp(ao, 0.20, 1.0);
    (*s).n = bn;
    (*s).metal = 0.0;

    if (has_floor) {
        let h_rel = max(world_p.y - floor_y, 0.0);
        let low_w = 1.0 - lm_ss(0.4, 4.4, h_rel);
        let under_w = lm_ss(-0.05, -0.75, bn.y);
        let bounce_w = clamp(low_w * 0.55 + under_w * 0.75, 0.0, 1.0);
        let env_i = mix(look.ambient.w * look.env_class.y, 1.0, lk_phys());
        let irr = look.hemi_sky.xyz + look.key.xyz * max(look.key_dir.y, 0.0) * 0.24;
        rm_emit = rm_emit + alb * vec3<f32>(0.64, 0.38, 0.19) * irr * (0.11 * bounce_w * (*s).ao * env_i / LK_PI) * ci_fill();
    }
// sf:AAA_BUILDINGS+
    aaa_bldg_on = true;
    aaa_glass_cov = 0.0;
// sf:end
}

// -9.0 ("lm-timber-plank"):
// Horizontal hardwood floorboards, wainscot, ceiling joists, 48-cog crown gearwheel,
// stair treads, gallery deck & sail lattice: 5-step POM plank seams, self-shadowing,
// directional grain, worn varnish, and warm indoor bounce on joists & ceiling beams.
fn lm_timber_plank_h(uv: vec2<f32>, is_floor: bool) -> f32 {
    let plank_w = select(0.19, 0.17, is_floor);
    let plank_l = 2.35;
    let row = floor(uv.y / plank_w);
    let stagger = lm_cell_hash(vec3<f32>(row, 13.0, 7.0)) * plank_l;
    let col = floor((uv.x + stagger) / plank_l);
    let f_across = fract(uv.y / plank_w);
    let f_along = fract((uv.x + stagger) / plank_l);
    let bevel_l = lm_ss(0.012, 0.058, min(f_across, 1.0 - f_across));
    let bevel_b = lm_ss(0.002, 0.010, min(f_along, 1.0 - f_along));
    let bh = lm_cell_hash(vec3<f32>(col, row, 59.0));
    let g_warp = lm_noise(vec3<f32>(uv.x * 0.85, uv.y * 6.5, row * 1.7)) * 0.45;
    let grain_h = 0.045 * sin((uv.y * 28.0 + g_warp * 8.0 + bh * 6.0) * 3.14159265);
    return clamp(mix(0.05, 0.84 + 0.10 * bh + grain_h, bevel_l * bevel_b), 0.0, 1.0);
}

fn lm_timber_plank(
    s: ptr<function, Surface>,
    world: vec3<f32>,
    n: vec3<f32>,
    dpx: vec3<f32>,
    dpy: vec3<f32>,
    ft: vec3<f32>,
    fb: vec3<f32>,
    uv: vec2<f32>,
    du: vec2<f32>,
    dv: vec2<f32>,
    floor_y: f32,
) {
    let fp = max(length(du), length(dv));
    let keep_med = 1.0 - lm_ss(0.02, 0.20, fp);
    let keep_fine = 1.0 - lm_ss(0.005, 0.06, fp);
    let keep_4k = lm_4k_keep(fp);
    let is_floor = abs(n.y) >= 0.65;

    // True 4K photogrammetry weathered timber (`rough_wood` rotated 90° along board length with
    // per-plank hash offset so adjacent boards never repeat) + carved plank bevels & rose-head nails.
    if (SF_PARK_PBR4K && park_pbr4k_on()) {
        let plank_w = select(0.19, 0.17, is_floor);
        let plank_l = 2.35;
        let p_along0 = select(uv.x, world.x, is_floor);
        let p_across0 = select(uv.y, world.z, is_floor);
        let row = floor(p_across0 / plank_w);
        let stagger = lm_cell_hash(vec3<f32>(row, 13.0, 7.0)) * plank_l;
        let col = floor((p_along0 + stagger) / plank_l);
        let f_across = fract(p_across0 / plank_w);
        let f_along = fract((p_along0 + stagger) / plank_l);

        let bv = lm_cell_hash(vec3<f32>(col, row, 23.0)) - 0.5;
        let bh = lm_cell_hash(vec3<f32>(col, row, 41.0)) - 0.5;
        let board_bias = vec2<f32>(
            lm_cell_hash(vec3<f32>(col, row, 53.0)),
            lm_cell_hash(vec3<f32>(col, row, 67.0)),
        );
        let p4 = park_pbr4k_sample(
            world, world, n, ft, fb, dpx, dpy,
            PARK_4K_WEATHERED_TIMBER, vec2<f32>(1.0, 0.50), board_bias, true,
            0.011, 4.0, 14.0, 0.58, 0.90,
        );
        let wp = p4.world_p;

        let seam_long = 1.0 - lm_ss(0.0, 0.028, min(f_across, 1.0 - f_across));
        let seam_butt = 1.0 - lm_ss(0.0, 0.0045, min(f_along, 1.0 - f_along));
        let groove = clamp(seam_long + seam_butt * 0.85, 0.0, 1.0) * keep_med;

        // Historic forged-iron rose-head nails in pairs near floorboard butt joints.
        let end_dist = min(f_along, 1.0 - f_along) * plank_l;
        let nail_y = min(abs(f_across - 0.24), abs(f_across - 0.76)) * plank_w;
        let nail_r = length(vec2<f32>(end_dist - 0.042, nail_y));
        let nail_head = select(0.0, (1.0 - lm_ss(0.0045, 0.0072, nail_r)) * keep_fine, is_floor);
        let nail_halo = select(0.0, (1.0 - lm_ss(0.007, 0.018, nail_r)) * (1.0 - nail_head) * keep_fine, is_floor);

        let rel_alb = clamp(p4.alb / vec3<f32>(0.154, 0.130, 0.102), vec3<f32>(0.28), vec3<f32>(1.72));
        let wear = lm_noise(wp * 0.72 + vec3<f32>(4.4, 1.1, 8.9)) * 0.5 + 0.5;
        let plank_tint = vec3<f32>(1.0 + 0.060 * bh, 1.0 + 0.020 * bh, 1.0 - 0.060 * bh);
        var alb = (*s).albedo * plank_tint * rel_alb * (1.0 + 0.14 * bv) * (0.90 + 0.18 * wear);
        alb = mix(alb, vec3<f32>(0.055, 0.052, 0.048), nail_head * 0.90);
        alb = alb * (1.0 - 0.54 * groove - 0.24 * nail_halo) * mix(1.0, p4.self_sh, 0.65);

        let base_r = select(mix(0.56, 0.86, p4.rough), mix(mix(0.54, 0.82, p4.rough), 0.36, lm_ss(0.32, 0.78, wear)), is_floor);
        var rough = clamp(mix(base_r + 0.22 * groove, 0.36, nail_head), 0.30, 0.96);
        var ao = (*s).ao * mix(0.45, 1.0, p4.ao) * (1.0 - 0.42 * groove - 0.35 * nail_head) * mix(1.0, p4.self_sh, 0.50);
// sf:MICRO_SHADOW+
        lk_mat_ao_set(mix(0.45, 1.0, p4.ao)); // (`--micro-shadow`)
// sf:end

        let has_floor = abs(floor_y) > 0.01;
        if (!is_floor && has_floor) {
            let base_d = 1.0 - lm_ss(-0.05, 0.35, wp.y - floor_y);
            alb = alb * mix(1.0, 0.78, base_d);
            ao = ao * (1.0 - 0.20 * base_d);
        }

        // Subtle physical chamfer tilt along board groove edges combined with real 4K wood normal.
        var bn = p4.n;
        if (groove > 0.02) {
            let edge_dir = select(-1.0, 1.0, f_across < 0.5);
            let across_v = select(fb, vec3<f32>(0.0, 0.0, 1.0), is_floor);
            bn = normalize(bn + across_v * (edge_dir * 0.32 * groove));
        }

        (*s).albedo = alb;
        (*s).rough = rough;
        (*s).ao = clamp(ao, 0.20, 1.0);
        (*s).n = bn;
        (*s).metal = 0.0;

        if (has_floor && bn.y < 0.25) {
            let under_w = lm_ss(0.25, -0.78, bn.y);
            let env_i = mix(look.ambient.w * look.env_class.y, 1.0, lk_phys());
            let irr = look.hemi_sky.xyz + look.key.xyz * max(look.key_dir.y, 0.0) * 0.24;
            rm_emit = rm_emit + alb * vec3<f32>(0.66, 0.39, 0.19) * irr * (0.12 * under_w * (*s).ao * env_i / LK_PI) * ci_fill();
        }
// sf:AAA_BUILDINGS+
        aaa_bldg_on = true;
        aaa_glass_cov = 0.0;
// sf:end
        return;
    }
    if (SF_PARK_PBR4K) {
        (*s).rough = 0.78;
        (*s).metal = 0.0;
        return;
    }

    // Adaptive 5/8-step POM on hardwood plank seams & hand-planed board height variation.
    let pom_w = lm_pom_weight(world, n, fp, 4.0, 14.0);
    let depth_p = 0.011 * pom_w;
    var uv_p = uv;
    var hit_h = 0.90;
    if (pom_w > 0.01) {
        let n_steps = select(5, 8, fp < 0.0045);
        let inv_st = 1.0 / f32(n_steps);
        let step_uv = lm_pom_duv(world, n, ft, fb, depth_p) * inv_st;
        var cur_l = 1.0;
        var cur_uv = uv;
        var cur_h = lm_timber_plank_h(cur_uv, is_floor);
        var prev_l = 1.0;
        var prev_h = cur_h;
        var prev_uv = cur_uv;
        for (var i = 0; i < n_steps; i = i + 1) {
            if (cur_h >= cur_l) {
                break;
            }
            prev_l = cur_l;
            prev_h = cur_h;
            prev_uv = cur_uv;
            cur_l = cur_l - inv_st;
            cur_uv = cur_uv + step_uv;
            cur_h = lm_timber_plank_h(cur_uv, is_floor);
        }
        let after_d = cur_h - cur_l;
        let before_d = prev_l - prev_h;
        let t_ref = clamp(before_d / max(after_d + before_d, 1e-4), 0.0, 1.0);
        uv_p = mix(prev_uv, cur_uv, t_ref);
        hit_h = clamp(mix(prev_h, cur_h, t_ref), 0.0, 1.0);
    } else {
        hit_h = lm_timber_plank_h(uv_p, is_floor);
    }
    let d_off = uv_p - uv;
    let world_p = world + ft * d_off.x + fb * d_off.y;

    let plank_w = select(0.19, 0.17, is_floor);
    let plank_l = 2.35;
    let p_across = uv_p.y;
    let p_along = uv_p.x;
    let row = floor(p_across / plank_w);
    let stagger = lm_cell_hash(vec3<f32>(row, 13.0, 7.0)) * plank_l;
    let col = floor((p_along + stagger) / plank_l);
    let f_across = fract(p_across / plank_w);
    let f_along = fract((p_along + stagger) / plank_l);

    let bv = lm_cell_hash(vec3<f32>(col, row, 23.0)) - 0.5;
    let bh = lm_cell_hash(vec3<f32>(col, row, 41.0)) - 0.5;
    let seam_long = 1.0 - lm_ss(0.0, 0.028, min(f_across, 1.0 - f_across));
    let seam_butt = 1.0 - lm_ss(0.0, 0.0045, min(f_along, 1.0 - f_along));
    let groove = clamp(seam_long + seam_butt * 0.85, 0.0, 1.0) * keep_med;

    // Historic forged-iron rose-head nails in subtle pairs near plank butt seams on oak floors.
    let end_dist = min(f_along, 1.0 - f_along) * plank_l;
    let nail_y = min(abs(f_across - 0.24), abs(f_across - 0.76)) * plank_w;
    let nail_r = length(vec2<f32>(end_dist - 0.042, nail_y));
    let nail_head = select(0.0, (1.0 - lm_ss(0.0045, 0.0072, nail_r)) * keep_fine, is_floor);
    let nail_halo = select(0.0, (1.0 - lm_ss(0.007, 0.018, nail_r)) * (1.0 - nail_head) * keep_fine, is_floor);

    // 2-tap directional sun self-shadowing across plank grooves.
    var self_sh = 1.0;
    let nl_g = dot(look.key_dir.xyz, n);
    if (pom_w > 0.01 && nl_g > 0.06 && hit_h < 0.94) {
        let l_duv = lm_pom_sun_duv(n, ft, fb, depth_p);
        let climb = 1.0 - hit_h;
        let s1 = lm_timber_plank_h(uv_p + l_duv * (climb * 0.44), is_floor) - (hit_h + climb * 0.44);
        let s2 = lm_timber_plank_h(uv_p + l_duv * (climb * 0.88), is_floor) - (hit_h + climb * 0.88);
        let occ = clamp(max(s1 * 2.7, s2 * 2.0), 0.0, 1.0) * pom_w * lm_ss(0.06, 0.24, nl_g);
        self_sh = 1.0 - occ * 0.56;
    }

    // Directional hardwood fiber grain + 4K sub-mm wood pores running strictly along each board's length.
    let g_warp = lm_noise(vec3<f32>(p_along * 0.85, p_across * 6.5, row * 1.7)) * 0.45;
    let grain = 0.5 + 0.34 * sin((p_across * 28.0 + g_warp * 8.0 + bv * 6.0) * 3.14159265)
        + 0.22 * lm_noise(vec3<f32>(p_along * 2.8, p_across * 44.0, row * 2.3)) * keep_fine;
    let pore_4k = lm_noise(vec3<f32>(p_along * 12.0, p_across * 145.0, row * 3.1)) * keep_4k;
    let wear = lm_noise(world_p * 0.72 + vec3<f32>(4.4, 1.1, 8.9)) * 0.5 + 0.5;

    let plank_tint = vec3<f32>(1.0 + 0.060 * bh, 1.0 + 0.020 * bh, 1.0 - 0.060 * bh);
    var alb = (*s).albedo * plank_tint * (1.0 + 0.17 * bv + 0.13 * (grain - 0.5) + 0.045 * pore_4k) * (0.90 + 0.18 * wear);
    alb = mix(alb, vec3<f32>(0.055, 0.052, 0.048), nail_head * 0.90);
    alb = alb * (1.0 - 0.54 * groove - 0.24 * nail_halo) * mix(1.0, self_sh, 0.65);

    // Worn satin varnish in foot-traffic floor centers vs matte dust in board grooves.
    let base_r = select(0.74, mix(0.72, 0.38, lm_ss(0.30, 0.78, wear)), is_floor);
    var rough = clamp(mix(base_r + 0.10 * (0.5 - grain) + 0.04 * pore_4k + 0.22 * groove, 0.36, nail_head), 0.32, 0.95);
    var ao = (*s).ao * (1.0 - 0.42 * groove - 0.35 * nail_head) * mix(1.0, self_sh, 0.50);
    let has_floor = abs(floor_y) > 0.01;
    if (!is_floor && has_floor) {
        let base_d = 1.0 - lm_ss(-0.05, 0.35, world_p.y - floor_y);
        alb = alb * mix(1.0, 0.78, base_d);
        ao = ao * (1.0 - 0.20 * base_d);
    }

    var bn = n;
    if (keep_fine > 0.01) {
        let eps = clamp(fp * 0.65, 0.00055, 0.018);
        let h_scale = 0.011 * keep_med;
        let h_c = lm_timber_plank_h(uv_p, is_floor) * h_scale + 0.00055 * pore_4k;
        let pu = lm_noise(vec3<f32>((p_along + eps) * 12.0, p_across * 145.0, row * 3.1)) * keep_4k;
        let pv = lm_noise(vec3<f32>(p_along * 12.0, (p_across + eps) * 145.0, row * 3.1)) * keep_4k;
        let h_u = lm_timber_plank_h(uv_p + vec2<f32>(eps, 0.0), is_floor) * h_scale + 0.00055 * pu;
        let h_v = lm_timber_plank_h(uv_p + vec2<f32>(0.0, eps), is_floor) * h_scale + 0.00055 * pv;
        let du_h = clamp((h_u - h_c) / eps, -1.05, 1.05);
        let dv_h = clamp((h_v - h_c) / eps, -1.05, 1.05);
        bn = normalize(n - ft * du_h - fb * dv_h);
    }
    if (cc0_on(CC0_RUN_WALLS)) {
        let tap = lm_cc0_tap(uv_p, du, dv, CC0_L_PLANKS010, vec2<f32>(0.95, 0.95), false);
        alb = alb * mix(vec3<f32>(1.0), tap.alb.rgb, 0.38 * keep_med);
        rough = clamp(rough * mix(1.0, tap.rough, 0.32 * keep_med), 0.32, 0.96);
        ao = clamp(ao * mix(1.0, tap.ao, 0.30 * keep_med), 0.20, 1.0);
// sf:MICRO_SHADOW+
        lk_mat_ao_set(mix(1.0, tap.ao, 0.30 * keep_med)); // (`--micro-shadow`)
// sf:end
        bn = lm_blend_cc0_normal(bn, ft, fb, tap.n, 0.40 * keep_med);
    }

    (*s).albedo = alb;
    (*s).rough = rough;
    (*s).ao = clamp(ao, 0.20, 1.0);
    (*s).n = bn;
    (*s).metal = 0.0;

    // Warm indoor floor/hearth radiosity bounce onto ceiling joists, rafters & crown gearwheel undersides.
    if (has_floor && bn.y < 0.25) {
        let under_w = lm_ss(0.25, -0.78, bn.y);
        let env_i = mix(look.ambient.w * look.env_class.y, 1.0, lk_phys());
        let irr = look.hemi_sky.xyz + look.key.xyz * max(look.key_dir.y, 0.0) * 0.24;
        rm_emit = rm_emit + alb * vec3<f32>(0.66, 0.39, 0.19) * irr * (0.12 * under_w * (*s).ao * env_i / LK_PI) * ci_fill();
    }
// sf:AAA_BUILDINGS+
    aaa_bldg_on = true;
    aaa_glass_cov = 0.0;
// sf:end
}

// -10.0 ("lm-lime-plaster"):
// Historic aged hand-troweled lime-plaster interior walls: warm plaster mottling,
// trowel sweep micro-relief, mineral sand grit, damp base & cornice patina, and
// warm timber/hearth radiosity bounce (strictly free of contour-ring crack artifacts).
fn lm_lime_plaster_height(world: vec3<f32>, uv: vec2<f32>, keep_fine: f32) -> f32 {
    let sweep_w = lm_noise(world * 0.85 + vec3<f32>(3.1, 7.4, 2.2));
    let trowel = lm_noise(vec3<f32>(uv.x * 2.6 + sweep_w * 0.9, uv.y * 1.9 - sweep_w * 0.7, 5.4));
    let sand = lm_noise(world * 24.0 + vec3<f32>(8.3, 1.7, 11.4)) * keep_fine;
    return 0.0055 * trowel + 0.0016 * sand;
}

fn lm_lime_plaster(
    s: ptr<function, Surface>,
    world: vec3<f32>,
    n: vec3<f32>,
    dpx: vec3<f32>,
    dpy: vec3<f32>,
    ft: vec3<f32>,
    fb: vec3<f32>,
    uv: vec2<f32>,
    du: vec2<f32>,
    dv: vec2<f32>,
    floor_y: f32,
) {
    let fp = max(length(du), length(dv));
    let keep_med = 1.0 - lm_ss(0.025, 0.22, fp);
    let keep_fine = 1.0 - lm_ss(0.008, 0.075, fp);

    // Warm creamy-ochre vs cool chalky lime-wash cloud mottling.
    let cloud1 = lm_noise(world * 0.48 + vec3<f32>(2.3, 4.7, 6.1)) * 0.5 + 0.5;
    let cloud2 = lm_noise(world * 1.65 + vec3<f32>(11.2, 3.4, 8.9)) * 0.5 + 0.5;
    let sweep = lm_noise(vec3<f32>(uv.x * 2.6 + cloud1 * 1.1, uv.y * 1.9 - cloud2 * 0.9, 5.4));
    let grit = lm_noise(world * 24.0 + vec3<f32>(8.3, 1.7, 11.4)) * keep_fine;

    let lime_tint = mix(vec3<f32>(0.91, 0.89, 0.84), vec3<f32>(1.04, 1.01, 0.95), cloud1 * 0.62 + cloud2 * 0.38);
    var alb = (*s).albedo * lime_tint * (1.0 + 0.052 * sweep * keep_med + 0.028 * grit);
    var rough = clamp(0.87 + 0.06 * (cloud2 - 0.5) - 0.05 * sweep * keep_med + 0.04 * grit, 0.74, 0.97);
    var ao = (*s).ao;

    // Baseboard/wainscot rising damp & upper cornice shadow patina.
    let has_floor = abs(floor_y) > 0.01;
    if (has_floor) {
        let h = world.y - floor_y;
        let base_damp = (1.0 - lm_ss(0.0, 1.55, h)) * (0.55 + 0.45 * cloud1);
        let wainscot_line = exp(-abs(h - 1.18) / 0.24) * 0.28;
        let cornice_patina = lm_ss(3.3, 4.4, h) * 0.16;
        alb = alb * mix(vec3<f32>(1.0), vec3<f32>(0.82, 0.79, 0.72), clamp(base_damp * 0.42 + wainscot_line + cornice_patina, 0.0, 0.55));
        ao = ao * (1.0 - 0.20 * base_damp - 0.14 * wainscot_line - 0.16 * cornice_patina);
    }

    var bn = n;
    if (keep_med > 0.01) {
        let eps = clamp(fp * 0.78, 0.0022, 0.026);
        let h0 = lm_lime_plaster_height(world, uv, keep_fine) * keep_med;
        let hu = lm_lime_plaster_height(world + ft * eps, uv + vec2<f32>(eps, 0.0), keep_fine) * keep_med;
        let hv = lm_lime_plaster_height(world + fb * eps, uv + vec2<f32>(0.0, eps), keep_fine) * keep_med;
        let du_h = clamp((hu - h0) / eps, -0.75, 0.75);
        let dv_h = clamp((hv - h0) / eps, -0.75, 0.75);
        bn = normalize(n - ft * du_h - fb * dv_h);
    }
    if (cc0_on(CC0_RUN_WALLS)) {
        let tap = lm_cc0_tap(uv, du, dv, CC0_L_WHITE_STUCCO, vec2<f32>(1.25, 1.25), false);
        alb = alb * mix(vec3<f32>(1.0), tap.alb.rgb, 0.42 * keep_med);
        rough = clamp(rough * mix(1.0, tap.rough, 0.34 * keep_med), 0.74, 0.98);
        ao = clamp(ao * mix(1.0, tap.ao, 0.35 * keep_med), 0.25, 1.0);
// sf:MICRO_SHADOW+
        lk_mat_ao_set(mix(1.0, tap.ao, 0.35 * keep_med)); // (`--micro-shadow`)
// sf:end
        bn = lm_blend_cc0_normal(bn, ft, fb, tap.n, 0.48 * keep_med);
    }

    (*s).albedo = alb;
    (*s).rough = rough;
    (*s).ao = clamp(ao, 0.25, 1.0);
    (*s).n = bn;
    (*s).metal = 0.0;

    // Warm golden-ochre indoor timber/floor radiosity bounce illuminating Windmill lime-plaster wall bays.
    if (has_floor) {
        let h_rel = max(world.y - floor_y, 0.0);
        let warm_reach = 1.0 - lm_ss(0.8, 5.2, h_rel);
        let env_i = mix(look.ambient.w * look.env_class.y, 1.0, lk_phys());
        let irr = look.hemi_sky.xyz + look.key.xyz * max(look.key_dir.y, 0.0) * 0.22;
        rm_emit = rm_emit + alb * vec3<f32>(0.74, 0.52, 0.31) * irr * (0.085 * (0.35 + 0.65 * warm_reach) * (*s).ao * env_i / LK_PI) * ci_fill();
    }
// sf:AAA_BUILDINGS+
    aaa_bldg_on = true;
    aaa_glass_cov = 0.0;
// sf:end
}

// -11.0 ("lm-cedar-shingle"):
// Overlapping staggered western red cedar shingles with 6-step POM stepped overlap depth,
// directional sun drop-shadows, vertical keyway splits, wedge-tilted normals, and
// rich weathered Pacific-coast silver-umber cedar patina.
fn lm_cedar_shingle_eval(uv: vec2<f32>) -> vec4<f32> {
    let course_h = 0.155;
    let base_w = 0.165;
    let row = floor(uv.y / course_h);
    let fy = fract(uv.y / course_h);
    let row_stagger = (row - floor(row * 0.5) * 2.0) * 0.5 + (lm_cell_hash(vec3<f32>(row, 11.0, 3.0)) - 0.5) * 0.35;
    let col_f = uv.x / base_w + row_stagger;
    let col = floor(col_f);
    let fx = fract(col_f);
    // Jitter shingle butt edge & thickness slightly per hand-split shingle.
    let butt_jit = (lm_cell_hash(vec3<f32>(col, row, 29.0)) - 0.5) * 0.11;
    let thick_jit = lm_cell_hash(vec3<f32>(col, row, 73.0)) * 0.14;
    let fy_j = clamp(fy + butt_jit, 0.0, 1.0);
    let drop_sh = 1.0 - lm_ss(0.0, 0.22, fy_j);
    let keyway = 1.0 - lm_ss(0.0, 0.048, min(fx, 1.0 - fx));
    // Normalized [0, 1] stepped wedge height: proud at bottom butt edge (fy_j -> 0), tapering toward top overlap.
    let wedge = clamp(0.24 + (1.0 - fy_j) * 0.62 + thick_jit, 0.0, 1.0);
    let h_norm = clamp(mix(wedge, 0.04, keyway), 0.0, 1.0);
    return vec4<f32>(col, row, max(drop_sh, keyway * 0.88), h_norm);
}

fn lm_cedar_shingle(
    s: ptr<function, Surface>,
    world: vec3<f32>,
    n: vec3<f32>,
    dpx: vec3<f32>,
    dpy: vec3<f32>,
    ft: vec3<f32>,
    fb: vec3<f32>,
    uv: vec2<f32>,
    du: vec2<f32>,
    dv: vec2<f32>,
    floor_y: f32,
) {
    let fp = max(length(du), length(dv));
    let keep_shingle = 1.0 - lm_ss(0.025, 0.22, fp);
    let keep_fine = 1.0 - lm_ss(0.006, 0.068, fp);
    let keep_4k = lm_4k_keep(fp);

    // Adaptive 6/10-step POM for physical stepped shingle overlaps (extended reach 6..22 m for Windmill tower views).
    let pom_w = lm_pom_weight(world, n, fp, 6.0, 22.0);
    let depth_c = 0.020 * pom_w;
    var uv_p = uv;
    var hit_h = 0.70;
    if (pom_w > 0.01) {
        let n_steps = select(6, 10, fp < 0.0045);
        let inv_st = 1.0 / f32(n_steps);
        let step_uv = lm_pom_duv(world, n, ft, fb, depth_c) * inv_st;
        var cur_l = 1.0;
        var cur_uv = uv;
        var cur_h = lm_cedar_shingle_eval(cur_uv).w;
        var prev_l = 1.0;
        var prev_h = cur_h;
        var prev_uv = cur_uv;
        for (var i = 0; i < n_steps; i = i + 1) {
            if (cur_h >= cur_l) {
                break;
            }
            prev_l = cur_l;
            prev_h = cur_h;
            prev_uv = cur_uv;
            cur_l = cur_l - inv_st;
            cur_uv = cur_uv + step_uv;
            cur_h = lm_cedar_shingle_eval(cur_uv).w;
        }
        let after_d = cur_h - cur_l;
        let before_d = prev_l - prev_h;
        let t_ref = clamp(before_d / max(after_d + before_d, 1e-4), 0.0, 1.0);
        uv_p = mix(prev_uv, cur_uv, t_ref);
        hit_h = clamp(mix(prev_h, cur_h, t_ref), 0.0, 1.0);
    } else {
        hit_h = lm_cedar_shingle_eval(uv_p).w;
    }
    let d_off = uv_p - uv;
    let world_p = world + ft * d_off.x + fb * d_off.y;

    let sh = lm_cedar_shingle_eval(uv_p);
    let h_val = lm_cell_hash(vec3<f32>(sh.x, sh.y, 7.0));
    let h_silver = lm_cell_hash(vec3<f32>(sh.x, sh.y, 43.0));
    let broad = lm_noise(world_p * 0.36 + vec3<f32>(2.1, 6.4, 9.3)) * 0.5 + 0.5;
    let grain = lm_noise(vec3<f32>(uv_p.x * 48.0 + sh.x * 3.1, uv_p.y * 5.2, sh.y * 1.7)) * keep_fine
        + lm_noise(vec3<f32>(uv_p.x * 135.0 + sh.x * 5.3, uv_p.y * 14.0, sh.y * 2.9)) * keep_4k * 0.55;

    // 2-tap directional sun self-shadowing: proud shingle butt edges cast real stepped course shadows.
    var self_sh = 1.0;
    let nl_g = dot(look.key_dir.xyz, n);
    if (pom_w > 0.01 && nl_g > 0.06 && hit_h < 0.94) {
        let l_duv = lm_pom_sun_duv(n, ft, fb, depth_c);
        let climb = 1.0 - hit_h;
        let s1 = lm_cedar_shingle_eval(uv_p + l_duv * (climb * 0.42)).w - (hit_h + climb * 0.42);
        let s2 = lm_cedar_shingle_eval(uv_p + l_duv * (climb * 0.86)).w - (hit_h + climb * 0.86);
        let occ = clamp(max(s1 * 2.8, s2 * 2.1), 0.0, 1.0) * pom_w * lm_ss(0.06, 0.24, nl_g);
        self_sh = 1.0 - occ * 0.66;
    }

    // Authentic Pacific-coast Ocean Beach weathered cedar patina: deeper driftwood umber,
    // warm cinnamon-red cedar, and coastal salt-bleached silver-grey shingles.
    let warm_cedar = vec3<f32>(1.04, 0.82, 0.64);
    let dark_cedar = vec3<f32>(0.54, 0.48, 0.43);
    let silver_cedar = vec3<f32>(0.84, 0.86, 0.90);
    var tile_tint = mix(dark_cedar, warm_cedar, h_val);
    tile_tint = mix(tile_tint, silver_cedar, lm_ss(0.40, 0.88, h_silver * 0.62 + broad * 0.38) * 0.58);

    var alb = (*s).albedo * mix(vec3<f32>(1.0), tile_tint, 0.84 * keep_shingle + 0.16)
        * (0.84 + 0.28 * broad + 0.08 * grain);
    // Crisp overlapping course drop-shadows & vertical keyway crevices.
    alb = alb * (1.0 - 0.60 * sh.z * keep_shingle) * mix(1.0, self_sh, 0.68);

    var rough = clamp(0.84 + 0.08 * (0.5 - h_val) + 0.06 * grain + 0.08 * sh.z * keep_shingle, 0.68, 0.97);
    var ao = (*s).ao * (1.0 - 0.48 * sh.z * keep_shingle) * mix(1.0, self_sh, 0.52);
    if (abs(floor_y) > 0.01) {
        let weather_band = 1.0 - lm_ss(0.0, 2.4, world_p.y - floor_y);
        alb = alb * mix(1.0, 0.80, weather_band * 0.50);
    }

    var bn = n;
    let f_bump = lm_fade(fp, 0.155);
    if (f_bump > 0.0) {
        let eps = clamp(fp * 0.65, 0.00055, 0.022);
        let h_scale = 0.020 * f_bump;
        let h_c = lm_cedar_shingle_eval(uv_p).w * h_scale + 0.0012 * grain * f_bump;
        let gx_c = lm_noise(vec3<f32>((uv_p.x + eps) * 48.0 + sh.x * 3.1, uv_p.y * 5.2, sh.y * 1.7)) * keep_fine
            + lm_noise(vec3<f32>((uv_p.x + eps) * 135.0 + sh.x * 5.3, uv_p.y * 14.0, sh.y * 2.9)) * keep_4k * 0.55;
        let gy_c = lm_noise(vec3<f32>(uv_p.x * 48.0 + sh.x * 3.1, (uv_p.y + eps) * 5.2, sh.y * 1.7)) * keep_fine
            + lm_noise(vec3<f32>(uv_p.x * 135.0 + sh.x * 5.3, (uv_p.y + eps) * 14.0, sh.y * 2.9)) * keep_4k * 0.55;
        let h_u = lm_cedar_shingle_eval(uv_p + vec2<f32>(eps, 0.0)).w * h_scale + 0.0012 * gx_c * f_bump;
        let h_v = lm_cedar_shingle_eval(uv_p + vec2<f32>(0.0, eps)).w * h_scale + 0.0012 * gy_c * f_bump;
        let du_h = clamp((h_u - h_c) / eps, -1.15, 1.15);
        let dv_h = clamp((h_v - h_c) / eps, -1.15, 1.15);
        bn = normalize(n - ft * du_h - fb * dv_h);
    }
    if (cc0_on(CC0_RUN_WALLS)) {
        let tap = lm_cc0_tap(uv_p, du, dv, CC0_L_WOODSIDING011, vec2<f32>(1.0, 1.0), false);
        alb = alb * mix(vec3<f32>(1.0), tap.alb.rgb, 0.34 * keep_shingle);
        rough = clamp(rough * mix(1.0, tap.rough, 0.30 * keep_shingle), 0.66, 0.98);
        ao = clamp(ao * mix(1.0, tap.ao, 0.30 * keep_shingle), 0.18, 1.0);
// sf:MICRO_SHADOW+
        lk_mat_ao_set(mix(1.0, tap.ao, 0.30 * keep_shingle)); // (`--micro-shadow`)
// sf:end
        bn = lm_blend_cc0_normal(bn, ft, fb, tap.n, 0.36 * keep_shingle);
    }

    (*s).albedo = alb;
    (*s).rough = rough;
    (*s).ao = clamp(ao, 0.18, 1.0);
    (*s).n = bn;
    (*s).metal = 0.0;
// sf:AAA_BUILDINGS+
    aaa_bldg_on = true;
    aaa_glass_cov = 0.0;
// sf:end
}

// -13.0 ("lm-basalt-rockery"):
// Mossy damp volcanic basalt/scoria lava rockery for Conservatory West Wing:
// 6-step POM deep vesicular lava crevices, directional self-shadowing, lush sunlit
// golden-emerald moss cushions, and glistening wet mist sheen on bare lava ridges.
fn lm_basalt_pom_h(world: vec3<f32>) -> f32 {
    let crag = lm_noise(world * 5.6 + vec3<f32>(2.1, 3.3, 5.7));
    let ridge = 1.0 - abs(lm_noise(world * 10.5 + vec3<f32>(5.4, 2.8, 9.1)));
    let vesicle = lm_noise(world * 19.5 + vec3<f32>(8.4, 1.9, 6.2));
    // Sharp vesicular crater depressions & fractured volcanic facets characteristic of scoria lava rock.
    let pits = lm_ss(0.14, 0.76, vesicle) * 0.42;
    return clamp(0.46 + 0.32 * crag + 0.24 * ridge - pits, 0.0, 1.0);
}

fn lm_basalt_rockery(
    s: ptr<function, Surface>,
    world: vec3<f32>,
    n: vec3<f32>,
    dpx: vec3<f32>,
    dpy: vec3<f32>,
    ft: vec3<f32>,
    fb: vec3<f32>,
    uv: vec2<f32>,
    du: vec2<f32>,
    dv: vec2<f32>,
) {
    // True 4K photogrammetry mossy boulder rock (`mossy_rock`) with seamless 3D triplanar POM,
    // deepened to West Wing volcanic charcoal basalt with lush sunlit emerald moss cushions & mist sheen.
    if (SF_PARK_PBR4K && park_pbr4k_on()) {
        let p4 = park_pbr4k_triplanar(
            world, n, dpx, dpy,
            PARK_4K_MOSSY_ROCK, vec2<f32>(1.6, 1.6),
            0.024, 4.0, 14.0, 0.62, 0.96,
        );
        let wp = p4.world_p;
        let scan_moss = lm_ss(0.006, 0.055, p4.alb.g - p4.alb.r * 0.92);
        let basalt_rock = p4.alb * vec3<f32>(0.42, 0.44, 0.48);
        let moss_n = lm_noise(wp * 2.8 + vec3<f32>(7.4, 2.2, 11.8)) * 0.58
            + lm_noise(wp * 9.2 + vec3<f32>(1.5, 6.9, 4.3)) * 0.42;
        let crevice = 1.0 - lm_ss(0.14, 0.48, p4.h);
        let up_moss = lm_ss(0.12, 0.72, p4.n.y) * lm_ss(-0.08, 0.48, moss_n + 0.30 * crevice);
        let moss_mask = clamp(max(scan_moss * 0.88, up_moss * 0.86), 0.0, 0.92);
        let moss_var = 0.5 + 0.5 * lm_noise(wp * 14.0 + vec3<f32>(3.3, 9.1, 5.5));
        let moss_col = mix(vec3<f32>(0.044, 0.116, 0.020), vec3<f32>(0.118, 0.220, 0.034), moss_var)
            * clamp(p4.ao * 1.15, 0.45, 1.15);

        let wet_mist = lm_ss(-0.18, 0.52, lm_noise(wp * 2.2 + vec3<f32>(9.2, 4.1, 2.7)) + 0.28 * p4.n.y);
        let alb = mix(basalt_rock * mix(1.0, 0.74, wet_mist), moss_col, moss_mask * 0.88) * mix(1.0, p4.self_sh, 0.64);
        let rough = clamp(mix(mix(p4.rough * 0.72, 0.20, wet_mist), 0.88, moss_mask), 0.18, 0.96);
        let ao = clamp((*s).ao * mix(0.42, 1.0, p4.ao) * mix(1.0, p4.self_sh, 0.52), 0.18, 1.0);
// sf:MICRO_SHADOW+
        lk_mat_ao_set(mix(0.42, 1.0, p4.ao)); // (`--micro-shadow`)
// sf:end

        (*s).albedo = alb;
        (*s).rough = rough;
        (*s).ao = ao;
        (*s).n = p4.n;
        (*s).metal = 0.0;

        if (moss_mask > 0.05) {
            let env_i = mix(look.ambient.w * look.env_class.y, 1.0, lk_phys());
            rm_emit = rm_emit + moss_col * (look.hemi_sky.xyz + look.key.xyz * max(look.key_dir.y, 0.0) * 0.12) * (0.055 * moss_mask * ao * env_i / LK_PI) * ci_fill();
        }
// sf:AAA_BUILDINGS+
        aaa_bldg_on = true;
        aaa_glass_cov = 0.0;
// sf:end
        return;
    }
    if (SF_PARK_PBR4K) {
        (*s).rough = 0.86;
        (*s).metal = 0.0;
        return;
    }

    let fp = max(length(du), length(dv));
    let keep_med = 1.0 - lm_ss(0.02, 0.18, fp);
    let keep_fine = 1.0 - lm_ss(0.005, 0.058, fp);
    let keep_4k = lm_4k_keep(fp);

    // Adaptive 6/10-step POM carving deep volcanic rockery crevices & vesicular lava pits.
    let pom_w = lm_pom_weight(world, n, fp, 4.0, 14.0);
    let depth_r = 0.024 * pom_w;
    var uv_p = uv;
    var world_p = world;
    var hit_h = 0.60;
    if (pom_w > 0.01) {
        let n_steps = select(6, 10, fp < 0.0045);
        let inv_st = 1.0 / f32(n_steps);
        let step_uv = lm_pom_duv(world, n, ft, fb, depth_r) * inv_st;
        let step_w = ft * step_uv.x + fb * step_uv.y;
        var cur_l = 1.0;
        var cur_uv = uv;
        var cur_w = world;
        var cur_h = lm_basalt_pom_h(cur_w);
        var prev_l = 1.0;
        var prev_h = cur_h;
        var prev_uv = cur_uv;
        var prev_w = cur_w;
        for (var i = 0; i < n_steps; i = i + 1) {
            if (cur_h >= cur_l) {
                break;
            }
            prev_l = cur_l;
            prev_h = cur_h;
            prev_uv = cur_uv;
            prev_w = cur_w;
            cur_l = cur_l - inv_st;
            cur_uv = cur_uv + step_uv;
            cur_w = cur_w + step_w;
            cur_h = lm_basalt_pom_h(cur_w);
        }
        let after_d = cur_h - cur_l;
        let before_d = prev_l - prev_h;
        let t_ref = clamp(before_d / max(after_d + before_d, 1e-4), 0.0, 1.0);
        uv_p = mix(prev_uv, cur_uv, t_ref);
        world_p = mix(prev_w, cur_w, t_ref);
        hit_h = clamp(mix(prev_h, cur_h, t_ref), 0.0, 1.0);
    } else {
        hit_h = lm_basalt_pom_h(world_p);
    }

    let crag = lm_noise(world_p * 5.6 + vec3<f32>(2.1, 3.3, 5.7));
    let vesicle = lm_noise(world_p * 19.5 + vec3<f32>(8.4, 1.9, 6.2));
    let pores = lm_noise(world_p * 48.0 + vec3<f32>(14.1, 7.2, 3.8)) * keep_fine;
    let tuft_4k = lm_noise(world_p * 118.0 + vec3<f32>(6.3, 12.7, 9.4)) * keep_4k;
    let pit_ao = 1.0 - 0.42 * lm_ss(0.18, 0.78, vesicle) * keep_med;

    // 2-tap directional sun self-shadowing across craggy lava ledges & vesicular pits.
    var self_sh = 1.0;
    let nl_g = dot(look.key_dir.xyz, n);
    if (pom_w > 0.01 && nl_g > 0.06 && hit_h < 0.94) {
        let l_duv = lm_pom_sun_duv(n, ft, fb, depth_r);
        let l_w = ft * l_duv.x + fb * l_duv.y;
        let climb = 1.0 - hit_h;
        let s1 = lm_basalt_pom_h(world_p + l_w * (climb * 0.42)) - (hit_h + climb * 0.42);
        let s2 = lm_basalt_pom_h(world_p + l_w * (climb * 0.86)) - (hit_h + climb * 0.86);
        let occ = clamp(max(s1 * 2.8, s2 * 2.1), 0.0, 1.0) * pom_w * lm_ss(0.06, 0.24, nl_g);
        self_sh = 1.0 - occ * 0.62;
    }

    // Readable dark charcoal-basalt ridges with subtle warm volcanic iron flecks.
    let basalt_base = max((*s).albedo, vec3<f32>(0.048, 0.050, 0.054));
    let warm_fleck = lm_ss(0.42, 0.85, lm_noise(world_p * 11.0 + vec3<f32>(4.9, 8.2, 1.3)));
    var rock = basalt_base * (0.72 + 0.48 * crag + 0.20 * pores + 0.14 * tuft_4k) * pit_ao;
    rock = mix(rock, vec3<f32>(0.102, 0.084, 0.066), warm_fleck * 0.30);

    // Lush bright sunlit golden-emerald velvet moss cushions thriving on upward ledges & crevices (~55% cover on horizontal ledges).
    let moss_w = lm_noise(world_p * 2.8 + vec3<f32>(7.4, 2.2, 11.8)) * 0.58
        + lm_noise(world_p * 9.2 + vec3<f32>(1.5, 6.9, 4.3)) * 0.42;
    let up_bias = lm_ss(0.10, 0.72, n.y) * 0.74;
    let crevice_bias = lm_ss(0.12, 0.68, -crag) * 0.30;
    let moss_mask = lm_ss(0.24, 0.60, moss_w + up_bias + crevice_bias);
    let moss_var = 0.5 + 0.5 * lm_noise(world_p * 14.0 + vec3<f32>(3.3, 9.1, 5.5));
    let moss_col = mix(vec3<f32>(0.044, 0.116, 0.020), vec3<f32>(0.118, 0.220, 0.034), moss_var) * (1.0 + 0.16 * tuft_4k);

    // Glistening greenhouse mist sheen on bare volcanic basalt vs soft velvety matte moss cushions.
    let wet_mist = lm_ss(-0.18, 0.52, lm_noise(world_p * 2.2 + vec3<f32>(9.2, 4.1, 2.7)) + 0.28 * n.y);
    var alb = mix(rock * mix(1.0, 0.72, wet_mist), moss_col, moss_mask * 0.90) * mix(1.0, self_sh, 0.62);
    var rough = mix(mix(0.56, 0.20, wet_mist), 0.88, moss_mask);
    var ao = (*s).ao * pit_ao * mix(1.0, self_sh, 0.52);

    var bn = n;
    if (keep_med > 0.01) {
        let eps = clamp(fp * 0.65, 0.00055, 0.022);
        let h_scale = 0.024 * keep_med;
        let h_c = lm_basalt_pom_h(world_p) * h_scale + 0.003 * pores + 0.0008 * tuft_4k;
        let pu = lm_noise((world_p + ft * eps) * 48.0 + vec3<f32>(14.1, 7.2, 3.8)) * keep_fine;
        let pv = lm_noise((world_p + fb * eps) * 48.0 + vec3<f32>(14.1, 7.2, 3.8)) * keep_fine;
        let tu = lm_noise((world_p + ft * eps) * 118.0 + vec3<f32>(6.3, 12.7, 9.4)) * keep_4k;
        let tv = lm_noise((world_p + fb * eps) * 118.0 + vec3<f32>(6.3, 12.7, 9.4)) * keep_4k;
        let h_u = lm_basalt_pom_h(world_p + ft * eps) * h_scale + 0.003 * pu + 0.0008 * tu;
        let h_v = lm_basalt_pom_h(world_p + fb * eps) * h_scale + 0.003 * pv + 0.0008 * tv;
        let du_h = clamp((h_u - h_c) / eps, -1.25, 1.25);
        let dv_h = clamp((h_v - h_c) / eps, -1.25, 1.25);
        bn = normalize(n - ft * du_h - fb * dv_h);
    }
    if (cc0_on(CC0_RUN_WALLS)) {
        let tap = lm_cc0_tap(uv_p, du, dv, CC0_L_GRANITE_WALL, vec2<f32>(1.8, 1.8), false);
        alb = alb * mix(vec3<f32>(1.0), tap.alb.rgb, 0.30 * keep_med * (1.0 - moss_mask * 0.65));
        bn = lm_blend_cc0_normal(bn, ft, fb, tap.n, 0.42 * keep_med * (1.0 - moss_mask * 0.55));
    }

    (*s).albedo = alb;
    (*s).rough = clamp(rough, 0.18, 0.96);
    (*s).ao = clamp(ao, 0.18, 1.0);
    (*s).n = bn;
    (*s).metal = 0.0;

    // Subtle skylight wrap sheen on velvety moss cushions so rockery stays lush inside fern shade.
    if (moss_mask > 0.05) {
        let env_i = mix(look.ambient.w * look.env_class.y, 1.0, lk_phys());
        rm_emit = rm_emit + moss_col * (look.hemi_sky.xyz + look.key.xyz * max(look.key_dir.y, 0.0) * 0.12) * (0.055 * moss_mask * (*s).ao * env_i / LK_PI) * ci_fill();
    }
// sf:AAA_BUILDINGS+
    aaa_bldg_on = true;
    aaa_glass_cov = 0.0;
// sf:end
}

// -14.0 ("lm-terracotta"):
// Porous kiln-fired terracotta pots & saucers: clay micro-grain, wheel-thrown
// striations, chalky mineral salt efflorescence rings & damp watering darkening.
fn lm_terracotta(
    s: ptr<function, Surface>,
    world: vec3<f32>,
    n: vec3<f32>,
    dpx: vec3<f32>,
    dpy: vec3<f32>,
    uv: vec2<f32>,
    du: vec2<f32>,
    dv: vec2<f32>,
) {
    let fp = max(length(du), length(dv));
    let keep_med = 1.0 - lm_ss(0.015, 0.14, fp);
    let keep_fine = 1.0 - lm_ss(0.004, 0.045, fp);

    let kiln = lm_noise(world * 5.2 + vec3<f32>(2.4, 6.1, 3.8));
    let clay_pore = lm_noise(world * 42.0 + vec3<f32>(9.1, 3.7, 14.2)) * keep_fine;
    // Fine horizontal potter's wheel throwing striations.
    let wheel = sin(world.y * 115.0 + kiln * 3.5) * keep_fine;

    // Irregular chalky white calcium/mineral salt efflorescence bands from greenhouse watering.
    let salt_band = sin(world.y * 16.0 + lm_noise(world * 4.5 + vec3<f32>(1.7, 8.3, 5.2)) * 4.2);
    let salt_patch = lm_noise(world * 9.5 + vec3<f32>(6.4, 2.8, 11.1));
    let salt = lm_ss(0.28, 0.78, salt_band * 0.55 + salt_patch * 0.55) * keep_med;

    // Dark damp watering saturation pockets near pot soil lines & saucers.
    let damp = lm_ss(0.20, 0.74, lm_noise(world * 6.8 + vec3<f32>(12.3, 1.4, 4.9)) - 0.35 * salt);

    var alb = (*s).albedo * (1.0 + 0.11 * kiln + 0.055 * clay_pore + 0.025 * wheel);
    alb = mix(alb, vec3<f32>(0.64, 0.60, 0.53), salt * 0.42);
    alb = alb * mix(1.0, 0.68, damp * 0.65);

    var bn = n;
    if (keep_fine > 0.01) {
        let h0 = (0.0012 * clay_pore + 0.0008 * wheel) * keep_med;
        let hx = (0.0012 * lm_noise((world + dpx) * 42.0 + vec3<f32>(9.1, 3.7, 14.2)) * keep_fine
            + 0.0008 * sin((world.y + dpx.y) * 115.0 + kiln * 3.5) * keep_fine) * keep_med;
        let hy = (0.0012 * lm_noise((world + dpy) * 42.0 + vec3<f32>(9.1, 3.7, 14.2)) * keep_fine
            + 0.0008 * sin((world.y + dpy.y) * 115.0 + kiln * 3.5) * keep_fine) * keep_med;
        bn = lm_bump(n, dpx, dpy, h0, hx, hy);
    }

    (*s).albedo = alb;
    (*s).rough = clamp(mix(0.86, 0.56, damp * 0.7) + 0.08 * salt + 0.05 * clay_pore, 0.50, 0.96);
    (*s).n = bn;
    (*s).metal = 0.0;
// sf:AAA_BUILDINGS+
    aaa_bldg_on = true;
    aaa_glass_cov = 0.0;
// sf:end
}

// -15.0 ("lm-redwood-bench"):
// Weathered wet coastal redwood staging benches & Vestibule redwood/mahogany desk:
// directional wood slat grain, knots, and greenhouse watering stains / pot rings.
fn lm_redwood_bench(
    s: ptr<function, Surface>,
    world: vec3<f32>,
    n: vec3<f32>,
    dpx: vec3<f32>,
    dpy: vec3<f32>,
    ft: vec3<f32>,
    fb: vec3<f32>,
    uv: vec2<f32>,
    du: vec2<f32>,
    dv: vec2<f32>,
) {
    let fp = max(length(du), length(dv));
    let keep_med = 1.0 - lm_ss(0.015, 0.16, fp);
    let keep_fine = 1.0 - lm_ss(0.005, 0.055, fp);
    let is_top = n.y > 0.65;

    let slat_w = 0.105;
    let row = floor(uv.y / slat_w);
    let fy = fract(uv.y / slat_w);
    let slat_gap = select(0.0, 1.0 - lm_ss(0.0, 0.036, min(fy, 1.0 - fy)), is_top) * keep_med;
    let sv = lm_cell_hash(vec3<f32>(row, 19.0, 4.0)) - 0.5;

    let warp = lm_noise(vec3<f32>(uv.x * 1.1, uv.y * 9.5, row * 2.1)) * 0.55;
    let grain = 0.5 + 0.35 * sin((uv.y * 36.0 + warp * 8.0 + sv * 5.0) * 3.14159265)
        + 0.22 * lm_noise(vec3<f32>(uv.x * 3.6, uv.y * 54.0, 2.7)) * keep_fine;

    // Damp watering blotches & circular clay-pot water rings on horizontal staging bench tops.
    var wet_ring = 0.0;
    if (is_top) {
        let cell = floor(world.xz / 0.42);
        let has_ring = step(0.45, lm_cell_hash(vec3<f32>(cell.x, cell.y, 73.0)));
        let r_off = vec2<f32>(lm_cell_hash(vec3<f32>(cell.x, cell.y, 17.0)), lm_cell_hash(vec3<f32>(cell.x, cell.y, 29.0))) * 0.36 + 0.32;
        let dist_r = length(fract(world.xz / 0.42) - r_off);
        let ring_edge = (1.0 - lm_ss(0.02, 0.08, abs(dist_r - 0.22))) * has_ring;
        let wet_pool = lm_ss(0.18, 0.68, lm_noise(world * 2.6 + vec3<f32>(4.2, 0.0, 8.7)));
        wet_ring = clamp(ring_edge * 0.85 + wet_pool * 0.65, 0.0, 1.0);
    }

    let rw_tint = mix(vec3<f32>(0.84, 0.72, 0.64), vec3<f32>(1.14, 1.04, 0.92), grain);
    var alb = (*s).albedo * mix(vec3<f32>(1.0), rw_tint, 0.78 * keep_med + 0.22) * (1.0 + 0.14 * sv);
    alb = alb * (1.0 - 0.45 * slat_gap) * mix(1.0, 0.64, wet_ring * 0.78);
    var rough = clamp(mix(0.74, 0.30, wet_ring * 0.82) + 0.08 * (0.5 - grain) + 0.18 * slat_gap, 0.24, 0.94);
    var ao = (*s).ao * (1.0 - 0.36 * slat_gap);

    var bn = n;
    if (keep_fine > 0.01) {
        let h0 = (-0.005 * slat_gap + 0.0018 * (grain - 0.5)) * keep_med;
        let fx_s = select(0.0, 1.0 - lm_ss(0.0, 0.036, min(fract((uv.y + du.y) / slat_w), 1.0 - fract((uv.y + du.y) / slat_w))), is_top);
        let fy_s = select(0.0, 1.0 - lm_ss(0.0, 0.036, min(fract((uv.y + dv.y) / slat_w), 1.0 - fract((uv.y + dv.y) / slat_w))), is_top);
        let gx = 0.5 + 0.35 * sin(((uv.y + du.y) * 36.0 + warp * 8.0 + sv * 5.0) * 3.14159265);
        let gy = 0.5 + 0.35 * sin(((uv.y + dv.y) * 36.0 + warp * 8.0 + sv * 5.0) * 3.14159265);
        bn = lm_bump(n, dpx, dpy, h0, (-0.005 * fx_s + 0.0018 * (gx - 0.5)) * keep_med, (-0.005 * fy_s + 0.0018 * (gy - 0.5)) * keep_med);
    }
    if (cc0_on(CC0_RUN_WALLS)) {
        let tap = lm_cc0_tap(uv, du, dv, CC0_L_PLANKS010, vec2<f32>(1.1, 1.1), false);
        alb = alb * mix(vec3<f32>(1.0), tap.alb.rgb, 0.32 * keep_med);
        rough = clamp(rough * mix(1.0, tap.rough, 0.28 * keep_med), 0.24, 0.95);
        bn = lm_blend_cc0_normal(bn, ft, fb, tap.n, 0.32 * keep_med);
    }

    (*s).albedo = alb;
    (*s).rough = rough;
    (*s).ao = clamp(ao, 0.22, 1.0);
    (*s).n = bn;
    (*s).metal = 0.0;
// sf:AAA_BUILDINGS+
    aaa_bldg_on = true;
    aaa_glass_cov = 0.0;
// sf:end
}

// -16.0 ("lm-park-concrete"):
// Weathered SF exposed-aggregate concrete for Conservatory Valley stairs & park
// steps: aggregate mottling, poured bay control joints, foot-traffic wear,
// damp riser crevices, and sparse hairline micro-cracks.
fn lm_park_concrete(
    s: ptr<function, Surface>,
    world: vec3<f32>,
    n: vec3<f32>,
    dpx: vec3<f32>,
    dpy: vec3<f32>,
    ft: vec3<f32>,
    fb: vec3<f32>,
    uv: vec2<f32>,
    du: vec2<f32>,
    dv: vec2<f32>,
    floor_y: f32,
) {
    let fp = max(length(du), length(dv));
    let keep_joint = 1.0 - lm_ss(0.03, 0.28, fp);
    let is_tread = n.y > 0.65;

    // True 4K photogrammetry weathered historic concrete (`concrete_wall_008`) with seamless 3D
    // triplanar POM, poured control joints, foot-traffic tread polish & damp darkened risers.
    if (SF_PARK_PBR4K && park_pbr4k_on()) {
        let p4 = park_pbr4k_triplanar(
            world, n, dpx, dpy,
            PARK_4K_AGED_CONCRETE, vec2<f32>(1.0, 1.0),
            0.010, 4.5, 16.0, 0.52, 0.90,
        );
        let wp = p4.world_p;
        let rel_alb = clamp(p4.alb / vec3<f32>(0.267, 0.238, 0.161), vec3<f32>(0.42), vec3<f32>(1.55));
        let macro_c = lm_noise(wp * 0.42 + vec3<f32>(3.7, 1.9, 8.2));
        let bay_w = 2.4;
        let bay_i = floor(uv.x / bay_w);
        let bay_v = (lm_cell_hash(vec3<f32>(bay_i, floor(wp.y * 2.5), 37.0)) - 0.5) * 0.08;
        let joint_d = lm_line(uv.x, bay_w);
        let joint = (1.0 - lm_ss(0.005, 0.022, joint_d)) * keep_joint;

        var alb = (*s).albedo * rel_alb * (1.0 + 0.08 * macro_c + bay_v);
        var rough = clamp(mix(0.70, 0.95, p4.rough) + 0.08 * joint, 0.60, 0.97);
        var ao = (*s).ao * mix(0.55, 1.0, p4.ao) * (1.0 - 0.34 * joint);
// sf:MICRO_SHADOW+
        lk_mat_ao_set(mix(0.55, 1.0, p4.ao)); // (`--micro-shadow`)
// sf:end

        if (is_tread) {
            let traffic = lm_ss(-0.25, 0.55, lm_noise(wp * vec3<f32>(0.55, 0.5, 0.55) + vec3<f32>(1.2, 0.0, 5.4)));
            alb = alb * mix(0.92, 1.04, traffic);
            rough = clamp(rough - 0.10 * traffic, 0.58, 0.97);
        } else {
            let drip = lm_ss(0.10, 0.78, lm_noise(vec3<f32>(uv.x * 4.8, wp.y * 0.75, 6.3)));
            let riser_damp = 0.45 + 0.55 * drip;
            alb = alb * mix(vec3<f32>(0.88, 0.88, 0.85), vec3<f32>(0.72, 0.73, 0.68), riser_damp * 0.65);
            ao = ao * (1.0 - 0.22 * riser_damp);
        }
        if (abs(floor_y) > 0.01) {
            let base_m = 1.0 - lm_ss(-0.08, 0.45, wp.y - floor_y);
            alb = alb * mix(1.0, 0.74, base_m);
            ao = ao * (1.0 - 0.20 * base_m);
        }

        (*s).albedo = alb * (1.0 - 0.36 * joint) * mix(1.0, p4.self_sh, 0.58);
        (*s).rough = rough;
        (*s).ao = clamp(ao * mix(1.0, p4.self_sh, 0.45), 0.22, 1.0);
        (*s).n = p4.n;
        (*s).metal = 0.0;
// sf:AAA_BUILDINGS+
        aaa_bldg_on = true;
        aaa_glass_cov = 0.0;
// sf:end
        return;
    }
    if (SF_PARK_PBR4K) {
        (*s).rough = 0.84;
        (*s).metal = 0.0;
        return;
    }

    let keep_med = 1.0 - lm_ss(0.015, 0.16, fp);
    let keep_fine = 1.0 - lm_ss(0.005, 0.055, fp);
    let keep_4k = lm_4k_keep(fp);

    // Multi-scale concrete weathering & 4K exposed salt-and-pepper quartz/sand aggregate.
    let macro_c = lm_noise(world * 0.42 + vec3<f32>(3.7, 1.9, 8.2));
    let med_c = lm_noise(world * 2.1 + vec3<f32>(9.4, 5.1, 2.6));
    let agg_m = lm_noise(world * 19.0 + vec3<f32>(4.2, 8.7, 13.1)) * keep_med;
    let agg_f = lm_noise(world * 56.0 + vec3<f32>(16.3, 2.4, 7.5)) * keep_fine;
    let agg_4k = lm_noise(world * 124.0 + vec3<f32>(7.8, 15.2, 3.9)) * keep_4k;

    // Poured concrete expansion/control joints every 2.4 m breaking long uniform stair stripes.
    let bay_w = 2.4;
    let bay_i = floor(uv.x / bay_w);
    let bay_v = (lm_cell_hash(vec3<f32>(bay_i, floor(world.y * 2.5), 37.0)) - 0.5) * 0.10;
    let joint_d = lm_line(uv.x, bay_w);
    let joint = (1.0 - lm_ss(0.005, 0.022, joint_d)) * keep_joint;
    let joint_bevel = (1.0 - lm_ss(0.018, 0.052, joint_d)) * (1.0 - joint) * keep_joint;

    // Sparse weathered hairline concrete cracks.
    let crack_n = lm_noise(world * 1.45 + vec3<f32>(med_c * 0.55, 0.0, macro_c * 0.55));
    let crack = (1.0 - lm_ss(0.003, 0.014, abs(crack_n))) * lm_ss(0.28, 0.72, macro_c) * keep_med;

    let warm_cool = mix(vec3<f32>(0.94, 0.94, 0.92), vec3<f32>(1.04, 1.01, 0.96), macro_c * 0.5 + 0.5);
    var alb = (*s).albedo * warm_cool * (1.0 + 0.11 * macro_c + 0.075 * med_c + bay_v + 0.065 * agg_m + 0.045 * agg_f + 0.042 * agg_4k + 0.035 * joint_bevel);
    var rough = clamp(0.84 + 0.06 * med_c + 0.05 * agg_m + 0.04 * agg_4k + 0.08 * joint - 0.05 * joint_bevel, 0.64, 0.96);
    var ao = (*s).ao * (1.0 - 0.34 * joint - 0.22 * crack);

    if (is_tread) {
        // Worn pedestrian foot-traffic tracks & subtle dust/lichen settling in step corners.
        let traffic = lm_ss(-0.25, 0.55, lm_noise(world * vec3<f32>(0.55, 0.5, 0.55) + vec3<f32>(1.2, 0.0, 5.4)));
        alb = alb * mix(0.92, 1.04, traffic);
        rough = clamp(rough - 0.10 * traffic, 0.62, 0.96);
    } else {
        // Damp darkened risers with subtle vertical runoff streaks & step-base crevice darkening.
        let drip = lm_ss(0.10, 0.78, lm_noise(vec3<f32>(uv.x * 4.8, world.y * 0.75, 6.3)));
        let riser_damp = 0.45 + 0.55 * drip;
        alb = alb * mix(vec3<f32>(0.88, 0.88, 0.85), vec3<f32>(0.72, 0.73, 0.68), riser_damp * 0.65);
        ao = ao * (1.0 - 0.22 * riser_damp);
    }
    if (abs(floor_y) > 0.01) {
        let base_m = 1.0 - lm_ss(-0.08, 0.45, world.y - floor_y);
        alb = alb * mix(1.0, 0.74, base_m);
        ao = ao * (1.0 - 0.20 * base_m);
    }
    alb = alb * (1.0 - 0.36 * joint - 0.28 * crack);

    var bn = n;
    if (keep_med > 0.01) {
        let eps = clamp(fp * 0.65, 0.00055, 0.020);
        let h0 = -0.008 * joint + 0.0030 * agg_m + 0.00065 * agg_4k;
        let ju = (1.0 - lm_ss(0.005, 0.022, lm_line(uv.x + eps, bay_w))) * keep_joint;
        let au = lm_noise((world + ft * eps) * 19.0 + vec3<f32>(4.2, 8.7, 13.1)) * keep_med;
        let av = lm_noise((world + fb * eps) * 19.0 + vec3<f32>(4.2, 8.7, 13.1)) * keep_med;
        let q4u = lm_noise((world + ft * eps) * 124.0 + vec3<f32>(7.8, 15.2, 3.9)) * keep_4k;
        let q4v = lm_noise((world + fb * eps) * 124.0 + vec3<f32>(7.8, 15.2, 3.9)) * keep_4k;
        let hu = -0.008 * ju + 0.0030 * au + 0.00065 * q4u;
        let hv = -0.008 * joint + 0.0030 * av + 0.00065 * q4v;
        let du_h = clamp((hu - h0) / eps, -1.00, 1.00);
        let dv_h = clamp((hv - h0) / eps, -1.00, 1.00);
        bn = normalize(n - ft * du_h - fb * dv_h);
    }
    if (cc0_on(CC0_RUN_WALLS)) {
        let lay = select(CC0_L_DIRTY_CONCRETE, CC0_L_CONCRETE_FLOOR_WORN_001, is_tread);
        let tap = lm_cc0_tap(uv, du, dv, lay, vec2<f32>(1.1, 1.1), false);
        alb = alb * mix(vec3<f32>(1.0), tap.alb.rgb, 0.42 * keep_med);
        rough = clamp(rough * mix(1.0, tap.rough, 0.34 * keep_med), 0.62, 0.97);
        ao = clamp(ao * mix(1.0, tap.ao, 0.36 * keep_med), 0.22, 1.0);
// sf:MICRO_SHADOW+
        lk_mat_ao_set(mix(1.0, tap.ao, 0.36 * keep_med)); // (`--micro-shadow`)
// sf:end
        bn = lm_blend_cc0_normal(bn, ft, fb, tap.n, 0.46 * keep_med);
    }

    (*s).albedo = alb;
    (*s).rough = rough;
    (*s).ao = clamp(ao, 0.22, 1.0);
    (*s).n = bn;
    (*s).metal = 0.0;
// sf:AAA_BUILDINGS+
    aaa_bldg_on = true;
    aaa_glass_cov = 0.0;
// sf:end
}

// -17.0 ("lm-aged-brick"):
// Historic weathered running-bond kiln-fired red brickwork & Windmill brick hearth:
// 6-step POM recessed sandy lime mortar, directional sun self-shadowing, per-brick kiln variation & hearth patina.
fn lm_aged_brick_h(uv: vec2<f32>, is_floor: bool) -> f32 {
    let bw = 0.21;
    let bh = select(0.072, 0.105, is_floor);
    let row = floor(uv.y / bh);
    let stagger = (row - floor(row * 0.5) * 2.0) * 0.5;
    let col = floor(uv.x / bw + stagger);
    let fx = fract(uv.x / bw + stagger);
    let fy = fract(uv.y / bh);
    let bx = lm_ss(0.020, 0.078, min(fx, 1.0 - fx));
    let by = lm_ss(select(0.055, 0.040, is_floor), select(0.185, 0.135, is_floor), min(fy, 1.0 - fy));
    let face = bx * by;
    let bh_v = lm_cell_hash(vec3<f32>(col, row, 83.0));
    let clay_h = lm_noise(vec3<f32>(uv.x * 22.0, uv.y * 22.0, 6.4)) * 0.055;
    return clamp(mix(0.08, 0.82 + 0.14 * bh_v + clay_h, face), 0.0, 1.0);
}

fn lm_aged_brick(
    s: ptr<function, Surface>,
    world: vec3<f32>,
    n: vec3<f32>,
    dpx: vec3<f32>,
    dpy: vec3<f32>,
    ft: vec3<f32>,
    fb: vec3<f32>,
    uv: vec2<f32>,
    du: vec2<f32>,
    dv: vec2<f32>,
    floor_y: f32,
) {
    let is_floor = abs(n.y) >= 0.65;

    // True 4K photogrammetry historic kiln-fired red brickwork (`medieval_red_brick`) with seamless
    // 3D triplanar POM, sun self-shadowing, hearth soot patina & damp base darkening. Zero synthetic grid.
    if (SF_PARK_PBR4K && park_pbr4k_on()) {
        let p4 = park_pbr4k_triplanar(
            world, n, dpx, dpy,
            PARK_4K_BRIDGE_BRICK, vec2<f32>(1.0, 1.0),
            0.015, 4.0, 14.0, 0.60, 0.94,
        );
        let wp = p4.world_p;
        let soot = lm_noise(wp * 1.2 + vec3<f32>(5.2, 2.3, 8.7)) * 0.5 + 0.5;
        let rel_alb = clamp(p4.alb / vec3<f32>(0.229, 0.134, 0.089), vec3<f32>(0.34), vec3<f32>(1.65));
        // Preserve pure real 4K red-brick & pale lime-mortar photography while harmonizing slightly with vertex tint.
        var alb = mix(p4.alb, (*s).albedo * rel_alb, 0.32) * (0.86 + 0.24 * soot);
        var rough = clamp(p4.rough - select(0.0, 0.12 * soot, is_floor), 0.56, 0.97);
        var ao = (*s).ao * mix(0.46, 1.0, p4.ao);
// sf:MICRO_SHADOW+
        lk_mat_ao_set(mix(0.46, 1.0, p4.ao)); // (`--micro-shadow`)
// sf:end

        if (!is_floor && abs(floor_y) > 0.01) {
            let base_d = 1.0 - lm_ss(-0.05, 0.45, wp.y - floor_y);
            alb = alb * mix(1.0, 0.76, base_d);
            ao = ao * (1.0 - 0.20 * base_d);
        }

        (*s).albedo = alb * mix(1.0, p4.self_sh, 0.66);
        (*s).rough = rough;
        (*s).ao = clamp(ao * mix(1.0, p4.self_sh, 0.50), 0.18, 1.0);
        (*s).n = p4.n;
        (*s).metal = 0.0;
// sf:AAA_BUILDINGS+
        aaa_bldg_on = true;
        aaa_glass_cov = 0.0;
// sf:end
        return;
    }
    if (SF_PARK_PBR4K) {
        (*s).rough = 0.82;
        (*s).metal = 0.0;
        return;
    }

    let fp = max(length(du), length(dv));
    let keep_b = 1.0 - lm_ss(0.010, 0.085, fp);
    let keep_fine = 1.0 - lm_ss(0.004, 0.045, fp);
    let keep_4k = lm_4k_keep(fp);

    // Adaptive 6/10-step POM on running-bond brick mortar joints & uneven kiln faces.
    let pom_w = lm_pom_weight(world, n, fp, 4.0, 14.0);
    let depth_k = 0.014 * pom_w;
    var uv_p = uv;
    var hit_h = 0.90;
    if (pom_w > 0.01) {
        let n_steps = select(6, 10, fp < 0.0045);
        let inv_st = 1.0 / f32(n_steps);
        let step_uv = lm_pom_duv(world, n, ft, fb, depth_k) * inv_st;
        var cur_l = 1.0;
        var cur_uv = uv;
        var cur_h = lm_aged_brick_h(cur_uv, is_floor);
        var prev_l = 1.0;
        var prev_h = cur_h;
        var prev_uv = cur_uv;
        for (var i = 0; i < n_steps; i = i + 1) {
            if (cur_h >= cur_l) {
                break;
            }
            prev_l = cur_l;
            prev_h = cur_h;
            prev_uv = cur_uv;
            cur_l = cur_l - inv_st;
            cur_uv = cur_uv + step_uv;
            cur_h = lm_aged_brick_h(cur_uv, is_floor);
        }
        let after_d = cur_h - cur_l;
        let before_d = prev_l - prev_h;
        let t_ref = clamp(before_d / max(after_d + before_d, 1e-4), 0.0, 1.0);
        uv_p = mix(prev_uv, cur_uv, t_ref);
        hit_h = clamp(mix(prev_h, cur_h, t_ref), 0.0, 1.0);
    } else {
        hit_h = lm_aged_brick_h(uv_p, is_floor);
    }
    let d_off = uv_p - uv;
    let world_p = world + ft * d_off.x + fb * d_off.y;

    let bw = 0.21;
    let bh = select(0.072, 0.105, is_floor);
    let row = floor(uv_p.y / bh);
    let stagger = (row - floor(row * 0.5) * 2.0) * 0.5;
    let col = floor(uv_p.x / bw + stagger);
    let fx = fract(uv_p.x / bw + stagger);
    let fy = fract(uv_p.y / bh);

    let bv1 = lm_cell_hash(vec3<f32>(col, row, 13.0));
    let bv2 = lm_cell_hash(vec3<f32>(col, row, 47.0)) - 0.5;
    let clay = lm_noise(world_p * 22.0 + vec3<f32>(3.1, 1.9, 6.4)) * keep_fine;
    let grit_4k = lm_noise(world_p * 110.0 + vec3<f32>(8.7, 2.3, 14.1)) * keep_4k;
    let soot = lm_noise(world_p * 1.4 + vec3<f32>(5.2, 2.3, 8.7)) * 0.5 + 0.5;

    let mx = 1.0 - lm_ss(0.0, 0.044, min(fx, 1.0 - fx));
    let my = 1.0 - lm_ss(0.0, select(0.118, 0.085, is_floor), min(fy, 1.0 - fy));
    let mortar = clamp(mx + my - mx * my, 0.0, 1.0) * keep_b;

    // 2-tap directional sun self-shadowing across recessed mortar lines.
    var self_sh = 1.0;
    let nl_g = dot(look.key_dir.xyz, n);
    if (pom_w > 0.01 && nl_g > 0.06 && hit_h < 0.95) {
        let l_duv = lm_pom_sun_duv(n, ft, fb, depth_k);
        let climb = 1.0 - hit_h;
        let s1 = lm_aged_brick_h(uv_p + l_duv * (climb * 0.42), is_floor) - (hit_h + climb * 0.42);
        let s2 = lm_aged_brick_h(uv_p + l_duv * (climb * 0.86), is_floor) - (hit_h + climb * 0.86);
        let occ = clamp(max(s1 * 2.8, s2 * 2.1), 0.0, 1.0) * pom_w * lm_ss(0.06, 0.24, nl_g);
        self_sh = 1.0 - occ * 0.60;
    }

    let kiln_t = mix(vec3<f32>(0.72, 0.64, 0.60), vec3<f32>(1.26, 1.09, 0.93), bv1);
    var brick_col = (*s).albedo * kiln_t * (1.0 + 0.15 * bv2 + 0.075 * clay + 0.055 * grit_4k) * (0.84 + 0.28 * soot);
    let mortar_col = vec3<f32>(0.21, 0.19, 0.165) * (0.82 + 0.28 * soot + 0.12 * clay + 0.14 * grit_4k);
    var alb = mix(brick_col, mortar_col, mortar * 0.88) * mix(1.0, self_sh, 0.65);
    var rough = clamp(0.84 + 0.06 * clay + 0.05 * grit_4k + 0.11 * mortar - select(0.0, 0.12 * soot, is_floor), 0.62, 0.97);
    var ao = (*s).ao * (1.0 - 0.42 * mortar) * mix(1.0, self_sh, 0.50);

    if (!is_floor && abs(floor_y) > 0.01) {
        let base_d = 1.0 - lm_ss(-0.05, 0.45, world_p.y - floor_y);
        alb = alb * mix(1.0, 0.76, base_d);
        ao = ao * (1.0 - 0.20 * base_d);
    }

    var bn = n;
    let fb_f = lm_fade(fp, bh);
    if (fb_f > 0.0) {
        let eps = clamp(fp * 0.65, 0.00055, 0.018);
        let h_scale = 0.014 * fb_f;
        let h_c = lm_aged_brick_h(uv_p, is_floor) * h_scale + 0.00060 * grit_4k;
        let gu = lm_noise((world_p + ft * eps) * 110.0 + vec3<f32>(8.7, 2.3, 14.1)) * keep_4k;
        let gv = lm_noise((world_p + fb * eps) * 110.0 + vec3<f32>(8.7, 2.3, 14.1)) * keep_4k;
        let h_u = lm_aged_brick_h(uv_p + vec2<f32>(eps, 0.0), is_floor) * h_scale + 0.00060 * gu;
        let h_v = lm_aged_brick_h(uv_p + vec2<f32>(0.0, eps), is_floor) * h_scale + 0.00060 * gv;
        let du_h = clamp((h_u - h_c) / eps, -1.15, 1.15);
        let dv_h = clamp((h_v - h_c) / eps, -1.15, 1.15);
        bn = normalize(n - ft * du_h - fb * dv_h);
    }
    if (cc0_on(CC0_RUN_WALLS)) {
        let tap = lm_cc0_tap(uv_p, du, dv, CC0_L_RED_BRICKS_04, vec2<f32>(1.1, 1.1), false);
        alb = alb * mix(vec3<f32>(1.0), tap.alb.rgb, 0.36 * keep_b);
        rough = clamp(rough * mix(1.0, tap.rough, 0.30 * keep_b), 0.60, 0.97);
        ao = clamp(ao * mix(1.0, tap.ao, 0.32 * keep_b), 0.18, 1.0);
// sf:MICRO_SHADOW+
        lk_mat_ao_set(mix(1.0, tap.ao, 0.32 * keep_b)); // (`--micro-shadow`)
// sf:end
        bn = lm_blend_cc0_normal(bn, ft, fb, tap.n, 0.42 * keep_b);
    }

    (*s).albedo = alb;
    (*s).rough = rough;
    (*s).ao = clamp(ao, 0.18, 1.0);
    (*s).n = bn;
    (*s).metal = 0.0;
// sf:AAA_BUILDINGS+
    aaa_bldg_on = true;
    aaa_glass_cov = 0.0;
// sf:end
}

// -18.0 ("lm-sail-canvas"):
// Heavy woven off-white windmill duck sailcloth: warp-weft micro-weave, stitched
// panel seam ribs, weathered Ocean Beach salt-cream patina & matte cloth sheen.
fn lm_sail_canvas(
    s: ptr<function, Surface>,
    world: vec3<f32>,
    n: vec3<f32>,
    dpx: vec3<f32>,
    dpy: vec3<f32>,
    uv: vec2<f32>,
    du: vec2<f32>,
    dv: vec2<f32>,
) {
    let fp = max(length(du), length(dv));
    let keep_seam = 1.0 - lm_ss(0.02, 0.22, fp);
    let keep_weave = 1.0 - lm_ss(0.003, 0.025, fp);

    let weather = lm_noise(world * 0.78 + vec3<f32>(4.1, 2.7, 8.3)) * 0.5 + 0.5;
    let billow = lm_noise(world * 2.1 + vec3<f32>(9.3, 5.2, 1.8));
    // Stitched canvas cloth panel seams every 0.65 m.
    let seam_d = lm_line(uv.y, 0.65);
    let seam = (1.0 - lm_ss(0.004, 0.020, seam_d)) * keep_seam;
    // Fine perpendicular duck-canvas warp & weft thread weave.
    let weave = (sin(uv.x * 165.0) * 0.5 + sin(uv.y * 165.0) * 0.5) * keep_weave;

    let patina_tint = mix(vec3<f32>(0.91, 0.88, 0.80), vec3<f32>(1.04, 1.02, 0.98), weather);
    var alb = (*s).albedo * patina_tint * (1.0 + 0.045 * billow + 0.032 * weave) * (1.0 - 0.18 * seam);
    var bn = n;
    if (keep_seam > 0.01) {
        let sx = (1.0 - lm_ss(0.004, 0.020, lm_line(uv.y + du.y, 0.65))) * keep_seam;
        let sy = (1.0 - lm_ss(0.004, 0.020, lm_line(uv.y + dv.y, 0.65))) * keep_seam;
        let h0 = 0.0035 * seam + 0.0025 * billow;
        let hx = 0.0035 * sx + 0.0025 * lm_noise((world + dpx) * 2.1 + vec3<f32>(9.3, 5.2, 1.8));
        let hy = 0.0035 * sy + 0.0025 * lm_noise((world + dpy) * 2.1 + vec3<f32>(9.3, 5.2, 1.8));
        bn = lm_bump(n, dpx, dpy, h0, hx, hy);
    }

    (*s).albedo = alb;
    (*s).rough = clamp(0.89 + 0.05 * (0.5 - weather) + 0.04 * seam, 0.80, 0.97);
    (*s).ao = clamp((*s).ao * (1.0 - 0.16 * seam), 0.30, 1.0);
    (*s).n = bn;
    (*s).metal = 0.0;
// sf:AAA_BUILDINGS+
    aaa_bldg_on = true;
    aaa_glass_cov = 0.0;
// sf:end
}

// Fine ribbed palm/fern leaf-vein + 4K secondary pinnate veinlet heightfield for Conservatory botanical foliage.
fn lm_botanical_vein_h(world: vec3<f32>, uv: vec2<f32>, keep_4k: f32) -> f32 {
    let rib = sin((uv.x * 46.0 + uv.y * 14.0) + lm_noise(world * 6.5 + vec3<f32>(1.7, 3.2, 5.4)) * 2.6);
    let cell = lm_noise(world * 24.0 + vec3<f32>(1.3, 4.7, 2.9));
    let sub_vein = sin((uv.x * 138.0 - uv.y * 52.0) + rib * 1.4) * keep_4k;
    return 0.0018 * rib + 0.0012 * cell + 0.00048 * sub_vein;
}

// Fibrous ringed tropical palm-trunk bark heightfield (horizontal leaf-base scar rings + vertical fibers).
fn lm_palm_bark_h(world: vec3<f32>, uv: vec2<f32>, keep_4k: f32) -> f32 {
    let ring_w = world.y * 8.8 + lm_noise(world * 3.4 + vec3<f32>(2.1, 0.7, 5.3)) * 0.65;
    let scar = 1.0 - lm_ss(0.0, 0.24, abs(fract(ring_w) - 0.5));
    let fiber = lm_noise(vec3<f32>(uv.x * 38.0, world.y * 4.5, world.z * 38.0));
    let strand_4k = lm_noise(vec3<f32>(uv.x * 118.0, world.y * 12.0, world.z * 118.0)) * keep_4k;
    return -0.0045 * scar + 0.0022 * fiber + 0.00075 * strand_4k;
}

fn lm_conservatory_botanical(
    s: ptr<function, Surface>,
    world: vec3<f32>,
    n: vec3<f32>,
    dpx: vec3<f32>,
    dpy: vec3<f32>,
    ft: vec3<f32>,
    fb: vec3<f32>,
    uv: vec2<f32>,
    du: vec2<f32>,
    dv: vec2<f32>,
) {
    // Rich Conservatory interior collection shading (-7.0):
    // physical backlit chlorophyll subsurface scattering (SSS), 4K leaf-vein micro-normals,
    // humid greenhouse dew sheen, Victoria amazonica pad shading, ringed fibrous palm-trunk bark,
    // plus neutral volcanic basalt, terracotta pots & redwood staging.
    let col = (*s).albedo;
    let lum = dot(col, vec3<f32>(0.2126, 0.7152, 0.0722));
    let is_foliage = col.g > col.r * 1.06 && col.g > col.b * 1.12;
    let is_palm_trunk = !is_foliage && abs(n.y) < 0.72 && lum < 0.16 && col.r > col.b * 1.38 && col.r >= col.g * 1.04 && col.r <= col.g * 1.42;
    let is_rock = !is_foliage && !is_palm_trunk && lum < 0.095 && abs(col.r - col.g) < 0.012 && abs(col.g - col.b) < 0.012;
    if (is_foliage) {
        let fp = max(length(du), length(dv));
        let keep_fine = 1.0 - lm_ss(0.005, 0.055, fp);
        let keep_4k = lm_4k_keep(fp);
        let vein = lm_noise(world * 24.0 + vec3<f32>(1.3, 4.7, 2.9));
        let vein_4k = sin((uv.x * 138.0 - uv.y * 52.0) + vein * 2.2) * keep_4k;
        let mottle = lm_noise(world * 4.6 + vec3<f32>(7.1, 2.3, 5.4));
        let frond_age = lm_noise(world * 1.65 + vec3<f32>(3.4, 8.2, 1.9)) * 0.5 + 0.5;
        let is_pad = n.y > 0.90 && col.g < 0.22;

        // Organic young-chartreuse vs mature deep-emerald frond variation (plus Victoria pad bronze hints).
        let young_tint = vec3<f32>(1.14, 1.18, 0.84);
        let deep_tint = vec3<f32>(0.78, 0.90, 0.86);
        var leaf_c = col * mix(deep_tint, young_tint, frond_age) * (0.90 + 0.16 * mottle + 0.07 * vein + 0.038 * vein_4k);
        if (is_pad) {
            // Subtle warm copper-bronze edge veining on floating Victoria amazonica lily pads.
            let pad_vein = lm_ss(0.32, 0.82, abs(vein));
            leaf_c = mix(leaf_c, leaf_c * vec3<f32>(1.38, 0.92, 0.76), pad_vein * 0.28);
        }

        // Leaf-vein micro-normal perturbation (0.55 mm min step unlocks razor-sharp 4K veinlets).
        var bn = n;
        if (keep_fine > 0.01) {
            let eps = clamp(fp * 0.65, 0.00055, 0.020);
            let h0 = lm_botanical_vein_h(world, uv, keep_4k) * keep_fine;
            let hu = lm_botanical_vein_h(world + ft * eps, uv + vec2<f32>(eps, 0.0), keep_4k) * keep_fine;
            let hv = lm_botanical_vein_h(world + fb * eps, uv + vec2<f32>(0.0, eps), keep_4k) * keep_fine;
            let du_h = clamp((hu - h0) / eps, -0.65, 0.65);
            let dv_h = clamp((hv - h0) / eps, -0.65, 0.65);
            bn = normalize(n - ft * du_h - fb * dv_h);
        }

        // Humid greenhouse waxy cuticle & 4K micro-dew droplet specular sheen.
        let dew_bead = lm_ss(0.48, 0.88, lm_noise(world * 112.0 + vec3<f32>(5.4, 9.2, 3.1))) * keep_4k;
        let dew = clamp(lm_ss(0.18, 0.72, lm_noise(world * 9.8 + vec3<f32>(2.3, 5.1, 8.7)) + 0.22 * bn.y) + dew_bead * 0.55, 0.0, 1.0);
        (*s).albedo = leaf_c;
        (*s).n = bn;
        (*s).rough = clamp(mix(0.44, 0.16, dew) + 0.08 * vein, 0.14, 0.56);
        (*s).metal = 0.0;

        // Physical backlit chlorophyll Subsurface Scattering (SSS) + overhead glasshouse translucency:
        // thin tropical palm fronds, ferns & water-lily pads glow warm translucent emerald-chartreuse
        // when backlit by the sunlit glass dome.
        let v = normalize(frame.cam_pos.xyz - world);
        let l = look.key_dir.xyz;
        let env_i = mix(look.ambient.w * look.env_class.y, 1.0, lk_phys());
        let sun_up = lm_ss(0.02, 0.35, l.y);
        let sss_h = normalize(-l - bn * 0.38);
        let back_lobe = pow(clamp(dot(v, sss_h), 0.0, 1.0), 2.4) * sun_up;
        let nl_raw = dot(bn, l);
        let wrap_trans = clamp((nl_raw + 0.55) / 1.55, 0.0, 1.0) * (1.0 - max(nl_raw, 0.0)) * sun_up;
        let dome_trans = 0.34 + 0.66 * lm_ss(-0.45, 0.65, bn.y);
        let chloro_tint = vec3<f32>(0.64, 1.14, 0.18);
        let sss_sun = look.key.xyz * (back_lobe * 0.22 + wrap_trans * 0.095);
        let sss_sky = look.hemi_sky.xyz * (dome_trans * 0.135);
        let thickness = select(0.85 + 0.30 * frond_age, 0.58, is_pad);
        var ci_sun = 1.0;
        if (TRUE_SOURCES) {
            ci_sun = lk_shadow(world, n);
        }
        rm_emit = rm_emit + leaf_c * chloro_tint * (sss_sun * ci_sun + sss_sky * ci_fill()) * (thickness * (*s).ao * env_i / LK_PI);
    } else if (is_palm_trunk) {
        // Dedicated 4K fibrous ringed tropical palm-trunk bark (horizontal leaf-base scars, vertical shredded fibers & warm organic bark).
        let fp = max(length(du), length(dv));
        let keep_med = 1.0 - lm_ss(0.018, 0.16, fp);
        let keep_fine = 1.0 - lm_ss(0.005, 0.055, fp);
        let keep_4k = lm_4k_keep(fp);
        let ring_w = world.y * 8.8 + lm_noise(world * 3.4 + vec3<f32>(2.1, 0.7, 5.3)) * 0.65;
        let ring_f = fract(ring_w);
        let scar = (1.0 - lm_ss(0.0, 0.22, abs(ring_f - 0.5))) * keep_med;
        let ring_band = lm_cell_hash(vec3<f32>(floor(ring_w), 7.0, 19.0)) - 0.5;
        let fiber = lm_noise(vec3<f32>(uv.x * 38.0, world.y * 4.5, world.z * 38.0)) * keep_fine;
        let strand_4k = lm_noise(vec3<f32>(uv.x * 118.0, world.y * 12.0, world.z * 118.0)) * keep_4k;
        let lichen = lm_ss(0.44, 0.86, lm_noise(world * 4.2 + vec3<f32>(9.1, 3.3, 6.4))) * keep_med;

        var bark = col * (1.0 + 0.18 * ring_band + 0.16 * fiber + 0.075 * strand_4k) * (1.0 - 0.38 * scar);
        bark = mix(bark, bark * vec3<f32>(1.18, 1.15, 1.05), lichen * 0.22);

        var bn = n;
        if (keep_med > 0.01) {
            let eps = clamp(fp * 0.65, 0.00055, 0.018);
            let h0 = lm_palm_bark_h(world, uv, keep_4k) * keep_med;
            let hu = lm_palm_bark_h(world + ft * eps, uv + vec2<f32>(eps, 0.0), keep_4k) * keep_med;
            let hv = lm_palm_bark_h(world + fb * eps, uv + vec2<f32>(0.0, eps), keep_4k) * keep_med;
            let du_h = clamp((hu - h0) / eps, -1.05, 1.05);
            let dv_h = clamp((hv - h0) / eps, -1.05, 1.05);
            bn = normalize(n - ft * du_h - fb * dv_h);
        }
        (*s).albedo = bark;
        (*s).n = bn;
        (*s).rough = clamp(0.86 + 0.08 * scar - 0.05 * fiber, 0.72, 0.97);
        (*s).ao = clamp((*s).ao * (1.0 - 0.32 * scar), 0.22, 1.0);
        (*s).metal = 0.0;
    } else if (is_rock) {
        lm_basalt_rockery(s, world, n, dpx, dpy, ft, fb, uv, du, dv);
        return;
    } else {
        let is_petal = lum > 0.40 || (col.r > 0.35 && col.b > 0.18);
        if (is_petal) {
            let grain = lm_noise(world * vec3<f32>(8.0, 18.0, 8.0) + vec3<f32>(3.1, 1.5, 6.2));
            let petal_c = col * (1.0 + 0.05 * grain);
            (*s).albedo = petal_c;
            (*s).rough = 0.38;
            (*s).metal = 0.0;
            // Delicate sunlit flower-petal subsurface glow (orchids, water lilies, hibiscus).
            let v_p = normalize(frame.cam_pos.xyz - world);
            let l_p = look.key_dir.xyz;
            let env_i = mix(look.ambient.w * look.env_class.y, 1.0, lk_phys());
            let back_p = pow(clamp(dot(v_p, normalize(-l_p - n * 0.35)), 0.0, 1.0), 2.2) * lm_ss(0.02, 0.35, l_p.y);
            var ci_sun = 1.0;
            if (TRUE_SOURCES) {
                ci_sun = lk_shadow(world, n);
            }
            rm_emit = rm_emit + petal_c * vec3<f32>(1.10, 0.98, 0.90) * (look.hemi_sky.xyz * 0.14 * ci_fill() + look.key.xyz * (back_p * 0.16 * ci_sun)) * (env_i / LK_PI);
        } else {
            let is_terra = col.r > col.g * 1.45 && col.r > 0.14;
            if (is_terra) {
                lm_terracotta(s, world, n, dpx, dpy, uv, du, dv);
            } else {
                lm_redwood_bench(s, world, n, dpx, dpy, ft, fb, uv, du, dv);
            }
            return;
        }
    }
// sf:AAA_BUILDINGS+
    aaa_bldg_on = true;
    aaa_glass_cov = 0.0;
// sf:end
}

// -19.0 ("park-bridge-rustic"):
// Historic 1893 Golden Gate Park Rustic Stone Bridge (Blue Heron Lake South):
// True 4K photogrammetry unhewn fieldstone (`rock_wall_15`) with height-map POM,
// 2-tap sun self-shadowing, SF red-chert warmth, real-crevice moss, and exact
// Blue Heron Lake capillary waterline darkening. Zero competing procedural grid.
fn lm_bridge_rustic(
    s: ptr<function, Surface>,
    m: Material,
    world: vec3<f32>,
    n: vec3<f32>,
    dpx: vec3<f32>,
    dpy: vec3<f32>,
    ft: vec3<f32>,
    fb: vec3<f32>,
    floor_y: f32,
) {
    if (!SF_PARK_PBR4K || !park_pbr4k_on()) {
        park_masonry(s, world, n, dpx, dpy);
// sf:AAA_BUILDINGS+
        aaa_bldg_on = true;
        aaa_glass_cov = 0.0;
// sf:end
        return;
    }
    let local_p = world - vec3<f32>(m.params.z, 0.0, m.params.w);
    let p4 = park_pbr4k_sample(
        world, local_p, n, ft, fb, dpx, dpy,
        PARK_4K_BRIDGE_RUSTIC, vec2<f32>(1.0, 1.0), vec2<f32>(0.0), false,
        0.030, 6.0, 20.0, 0.66, 0.95,
    );
    let wp = p4.world_p;

    // Preserve sculpted architectural value contrast across voussoirs, keystone, capstones & parapets
    // without crushing the real 4K photogrammetry fieldstone albedo.
    let v_lum = dot((*s).albedo, vec3<f32>(0.2126, 0.7152, 0.0722));
    let v_shade = clamp(v_lum / 0.25, 0.66, 1.30);
    // Gentle non-tiling macro mineral patina + subtle SF red-chert iron-oxide warmth.
    let macro_p = lm_noise(wp * 0.34 + vec3<f32>(3.1, 1.7, 5.4)) * 0.5 + 0.5;
    let med_p = lm_noise(wp * 1.25 + vec3<f32>(8.7, 4.2, 2.9)) * 0.5 + 0.5;
    let chert_tint = mix(vec3<f32>(0.97, 0.95, 0.93), vec3<f32>(1.10, 0.99, 0.90), macro_p);
    var alb = p4.alb * chert_tint * v_shade * (0.90 + 0.18 * med_p);
    var rough = clamp(p4.rough + (0.5 - med_p) * 0.06, 0.54, 0.98);
    var ao = (*s).ao * mix(0.45, 1.0, p4.ao);
// sf:MICRO_SHADOW+
    lk_mat_ao_set(mix(0.45, 1.0, p4.ao)); // (`--micro-shadow`)
// sf:end

    // Height-guided velvet coastal moss thriving inside real scanned mortar crevices & boulder capstone crowns.
    let crevice = 1.0 - lm_ss(0.10, 0.44, p4.h);
    let moss_n = lm_noise(wp * 1.15 + vec3<f32>(6.4, 2.3, 9.1)) * 0.58
        + lm_noise(wp * 4.8 + vec3<f32>(2.1, 7.6, 4.5)) * 0.42;
    let cap_moss = lm_ss(0.32, 0.84, p4.n.y) * lm_ss(0.08, 0.58, moss_n + 0.28 * crevice);
    let joint_moss = crevice * lm_ss(0.16, 0.68, moss_n + (1.0 - p4.ao) * 0.45);
    let moss_w = clamp(max(cap_moss * 0.72, joint_moss * 0.66), 0.0, 0.78);
    let moss_col = mix(vec3<f32>(0.026, 0.064, 0.017), vec3<f32>(0.064, 0.118, 0.026), med_p);
    alb = mix(alb, moss_col, moss_w);
    rough = mix(rough, 0.92, moss_w * 0.65);

    // Exact Blue Heron Lake capillary waterline darkening, wet sheen & lush damp shoreline moss.
    let wl = park_bridge_water_level(wp, floor_y);
    if (wl.y > 0.5) {
        let h_w = wp.y - wl.x;
        let wet_cap = 1.0 - lm_ss(-0.08, 0.52 + 0.22 * macro_p, h_w);
        let damp_shore = 1.0 - lm_ss(0.06, 1.45 + 0.38 * macro_p, h_w);
        let shore_moss = damp_shore * lm_ss(-0.05, 0.52, moss_n + 0.35 * crevice);
        alb = alb * mix(1.0, 0.48, wet_cap) * mix(1.0, 0.80, damp_shore * (1.0 - wet_cap));
        alb = mix(alb, moss_col * 0.82, shore_moss * 0.66);
        rough = clamp(mix(rough, 0.24, wet_cap * 0.82), 0.22, 0.98);
        ao = ao * (1.0 - 0.24 * wet_cap);
    }

    (*s).albedo = alb * mix(1.0, p4.self_sh, 0.68);
    (*s).n = p4.n;
    (*s).rough = rough;
    (*s).ao = clamp(ao * mix(1.0, p4.self_sh, 0.52), 0.18, 1.0);
    (*s).metal = 0.0;
// sf:AAA_BUILDINGS+
    aaa_bldg_on = true;
    aaa_glass_cov = 0.0;
// sf:end
}

// Bridge-aligned vaulted barrel-arch 4K PBR + Height-Map POM sampler:
// aligns brick/ashlar courses strictly parallel to the bridge's `side_v` width axis (zero diagonal
// skew on oblique bridges) while smoothly advancing courses along the curved `along_v` arch arc.
fn park_pbr4k_arch_barrel(
    world: vec3<f32>,
    local_p: vec3<f32>,
    n: vec3<f32>,
    dpx: vec3<f32>,
    dpy: vec3<f32>,
    along_v: vec3<f32>,
    side_v: vec3<f32>,
    layer: i32,
    uv_scale: vec2<f32>,
    uv_bias: vec2<f32>,
    depth_m: f32,
    d_near: f32,
    d_far: f32,
    shadow_str: f32,
    norm_str: f32,
) -> Park4kSample {
    let te_v = side_v - n * dot(side_v, n);
    let te = te_v / max(length(te_v), 1e-4);
    let be = normalize(cross(n, te));
    let inv = vec2<f32>(park_pbr4k_inv(layer)) * uv_scale;
    // Across width (`+side_v` = `+te`) drives texture `+u`; along arch (`+along_v` = `-be` at crown) drives `+v`.
    let q0 = vec2<f32>(dot(local_p, side_v), dot(local_p, along_v)) * inv + uv_bias;
    let gx = vec2<f32>(dot(dpx, side_v), dot(dpx, along_v)) * inv;
    let gy = vec2<f32>(dot(dpy, side_v), dot(dpy, along_v)) * inv;
    let fp = max(length(dpx), length(dpy));
    return park_pbr4k_pom_plane(world, n, te, be, q0, gx, gy, inv, fp, layer, depth_m, d_near, d_far, shadow_str, norm_str);
}

// -20.0 ("park-bridge-roman"):
// Historic Roman Bridge (Blue Heron Lake North):
// True 4K photogrammetry rough-cut classical coursed ashlar (`old_stone_wall_02`)
// with height-map POM, course-aligned incommensurate dual-tile anti-tiling & blotch leveling,
// arch-aligned soffit courses, warm sandstone patina, exact lake capillary waterline darkening,
// and gentle lake-water bounce on the vaulted soffit.
fn lm_bridge_roman(
    s: ptr<function, Surface>,
    m: Material,
    world: vec3<f32>,
    n: vec3<f32>,
    dpx: vec3<f32>,
    dpy: vec3<f32>,
    ft: vec3<f32>,
    fb: vec3<f32>,
    uv: vec2<f32>,
    du: vec2<f32>,
    dv: vec2<f32>,
    floor_y: f32,
) {
    if (!SF_PARK_PBR4K || !park_pbr4k_on()) {
        lm_carved_limestone(s, world, n, dpx, dpy, ft, fb, uv, du, dv, floor_y);
        return;
    }
    let local_p = world - vec3<f32>(m.params.z, 0.0, m.params.w);
    // Surveyed Roman Bridge span axis (OSM way 182780479) so vaulted soffit courses run squarely across the arch.
    let roman_along = vec3<f32>(-0.383717, 0.0, 0.923451);
    let roman_side = vec3<f32>(-0.923451, 0.0, -0.383717);
    let use_barrel = n.y < -0.35 && abs(dot(n, roman_side)) < 0.75;

    // Single-POM 4K ashlar sample (arch-aligned on vaulted barrel soffits, course-aligned on spandrels);
    // blotch contrast leveling + 3-scale quarry patina + rain-wash below breaks repetition without
    // dual-tile register spill in `CITY_LANDMARK`.
    var p4: Park4kSample;
    if (use_barrel) {
        p4 = park_pbr4k_arch_barrel(
            world, local_p, n, dpx, dpy, roman_along, roman_side,
            PARK_4K_BRIDGE_ROMAN, vec2<f32>(1.0, 1.0), vec2<f32>(0.0),
            0.020, 6.0, 18.0, 0.58, 0.92,
        );
    } else {
        p4 = park_pbr4k_sample(
            world, local_p, n, ft, fb, dpx, dpy,
            PARK_4K_BRIDGE_ROMAN, vec2<f32>(1.0, 1.0), vec2<f32>(0.0), false,
            0.022, 6.0, 20.0, 0.62, 0.94,
        );
    }
    let wp = p4.world_p;

    // Gentle outlier blotch contrast leveling around `old_stone_wall_02`'s mean luminance (0.192),
    // softening dark periodic blotches while preserving 100% of crisp mortar joints & stone grain.
    let raw_l = max(dot(p4.alb, vec3<f32>(0.2126, 0.7152, 0.0722)), 0.015);
    let eq_l = mix(raw_l, 0.192, 0.34);
    let leveled_alb = p4.alb * (eq_l / raw_l);

    let v_lum = dot((*s).albedo, vec3<f32>(0.2126, 0.7152, 0.0722));
    let v_shade = clamp(v_lum / 0.50, 0.68, 1.26);
    // Broad non-repeating sandstone quarry tone & coastal rain-wash patina across the 24 m span.
    let broad_p = lm_noise(wp * 0.13 + vec3<f32>(1.4, 3.9, 8.2)) * 0.5 + 0.5;
    let macro_p = lm_noise(wp * 0.36 + vec3<f32>(5.2, 2.8, 1.9)) * 0.5 + 0.5;
    let med_p = lm_noise(wp * 1.15 + vec3<f32>(11.4, 3.6, 7.2)) * 0.5 + 0.5;
    let rain_wash = lm_noise(vec3<f32>(dot(local_p, roman_along) * 0.58, wp.y * 0.18, 4.7)) * 0.5 + 0.5;
    let roman_tint = mix(vec3<f32>(1.06, 1.08, 1.05), vec3<f32>(1.24, 1.18, 1.08), broad_p * 0.60 + macro_p * 0.40);
    var alb = leveled_alb * roman_tint * v_shade * (0.86 + 0.16 * broad_p + 0.12 * med_p) * (0.93 + 0.14 * rain_wash);
    var rough = clamp(p4.rough + (0.5 - med_p) * 0.05, 0.58, 0.98);
    var ao = (*s).ao * mix(0.50, 1.0, p4.ao);
// sf:MICRO_SHADOW+
    lk_mat_ao_set(mix(0.50, 1.0, p4.ao)); // (`--micro-shadow`)
// sf:end

    // Subtle weathered coastal lichen/moss in real scanned ashlar joints and coping ledges.
    let crevice = 1.0 - lm_ss(0.12, 0.44, p4.h);
    let moss_n = lm_noise(wp * 1.35 + vec3<f32>(4.1, 6.3, 8.7)) * 0.6 + lm_noise(wp * 4.4) * 0.4;
    let moss_w = clamp((crevice * 0.52 + lm_ss(0.42, 0.88, p4.n.y) * 0.36) * lm_ss(0.20, 0.74, moss_n), 0.0, 0.55);
    let moss_col = mix(vec3<f32>(0.048, 0.084, 0.028), vec3<f32>(0.115, 0.132, 0.068), med_p);
    alb = mix(alb, moss_col, moss_w);

    // Exact Blue Heron Lake capillary waterline darkening along abutments & arch springings.
    let wl = park_bridge_water_level(wp, floor_y);
    if (wl.y > 0.5) {
        let h_w = wp.y - wl.x;
        let wet_cap = 1.0 - lm_ss(-0.08, 0.48 + 0.20 * macro_p, h_w);
        let damp_shore = 1.0 - lm_ss(0.05, 1.25 + 0.32 * macro_p, h_w);
        alb = alb * mix(1.0, 0.52, wet_cap) * mix(1.0, 0.84, damp_shore * (1.0 - wet_cap));
        alb = mix(alb, vec3<f32>(0.032, 0.068, 0.022), damp_shore * lm_ss(0.05, 0.58, moss_n + 0.30 * crevice) * 0.50);
        rough = clamp(mix(rough, 0.28, wet_cap * 0.78), 0.25, 0.98);
        ao = ao * (1.0 - 0.22 * wet_cap);
    }

    (*s).albedo = alb * mix(1.0, p4.self_sh, 0.66);
    (*s).n = p4.n;
    (*s).rough = rough;
    (*s).ao = clamp(ao * mix(1.0, p4.self_sh, 0.50), 0.20, 1.0);
    (*s).metal = 0.0;

    // Gentle upward emerald-slate lake-water reflection bounce illuminating the arched stone soffit.
    if (p4.n.y < -0.15) {
        let under_w = lm_ss(-0.15, -0.78, p4.n.y);
        let env_i = mix(look.ambient.w * look.env_class.y, 1.0, lk_phys());
        let irr = look.hemi_sky.xyz + look.key.xyz * max(look.key_dir.y, 0.0) * 0.24;
        rm_emit = rm_emit + (*s).albedo * vec3<f32>(0.34, 0.54, 0.46) * irr * (0.11 * under_w * (*s).ao * env_i / LK_PI) * ci_fill();
    }
// sf:AAA_BUILDINGS+
    aaa_bldg_on = true;
    aaa_glass_cov = 0.0;
// sf:end
}

// -21.0 ("park-bridge-cobble"):
// Bridge arched cobblestone walkways & shoreline stone approach aprons:
// True 4K photogrammetry worn mossy cobblestones (`mossy_cobblestone`) with height-map POM,
// 2-tap sun self-shadowing, satin foot-worn stone crowns, and damp lakeside approach patina.
fn lm_bridge_cobble(
    s: ptr<function, Surface>,
    m: Material,
    world: vec3<f32>,
    n: vec3<f32>,
    dpx: vec3<f32>,
    dpy: vec3<f32>,
    ft: vec3<f32>,
    fb: vec3<f32>,
    floor_y: f32,
) {
    if (!SF_PARK_PBR4K || !park_pbr4k_on()) {
        park_masonry(s, world, n, dpx, dpy);
// sf:AAA_BUILDINGS+
        aaa_bldg_on = true;
        aaa_glass_cov = 0.0;
// sf:end
        return;
    }
    let local_p = world - vec3<f32>(m.params.z, 0.0, m.params.w);
    let p4 = park_pbr4k_sample(
        world, local_p, n, ft, fb, dpx, dpy,
        PARK_4K_BRIDGE_COBBLE, vec2<f32>(1.0, 1.0), vec2<f32>(0.0), false,
        select(PARK_4K_COBBLE_DEPTH_M, 0.0, m.layer == PARK_4K_GEOMETRIC_HEIGHT && n.y >= PARK_4K_PLANAR_Y),
        5.0, 18.0, 0.60, 0.94,
    );
    let wp = p4.world_p;

    let v_lum = dot((*s).albedo, vec3<f32>(0.2126, 0.7152, 0.0722));
    let v_shade = clamp(v_lum / 0.24, 0.72, 1.24);
    let macro_p = lm_noise(wp * 0.36 + vec3<f32>(2.4, 0.0, 6.8)) * 0.5 + 0.5;
    let damp_p = lm_ss(0.18, 0.72, lm_noise(wp * 0.85 + vec3<f32>(9.1, 0.0, 3.7)));
    let crown = lm_ss(0.48, 0.84, p4.h);
    let joint = 1.0 - lm_ss(0.10, 0.38, p4.h);

    var alb = p4.alb * v_shade * (0.90 + 0.18 * macro_p);
    // Subtle satin foot-traffic polish on raised cobble crowns vs matte mossy damp earth in deep crevices.
    var rough = clamp(p4.rough - 0.18 * crown - 0.12 * damp_p * crown + 0.10 * joint, 0.42, 0.98);
    var ao = (*s).ao * mix(0.46, 1.0, p4.ao);
// sf:MICRO_SHADOW+
    lk_mat_ao_set(mix(0.46, 1.0, p4.ao)); // (`--micro-shadow`)
// sf:end

    let wl = park_bridge_water_level(wp, floor_y);
    if (wl.y > 0.5) {
        let h_w = wp.y - wl.x;
        let wet_apron = 1.0 - lm_ss(0.05, 0.85 + 0.25 * macro_p, h_w);
        alb = alb * mix(1.0, 0.62, wet_apron);
        rough = clamp(mix(rough, 0.30, wet_apron * 0.75), 0.26, 0.98);
        ao = ao * (1.0 - 0.16 * wet_apron);
    }

    (*s).albedo = alb * mix(1.0, p4.self_sh, 0.65);
    (*s).n = p4.n;
    (*s).rough = rough;
    (*s).ao = clamp(ao * mix(1.0, p4.self_sh, 0.50), 0.20, 1.0);
    (*s).metal = 0.0;
// sf:AAA_BUILDINGS+
    aaa_bldg_on = true;
    aaa_glass_cov = 0.0;
// sf:end
}

// -22.0 ("park-bridge-brick"):
// Historic Rustic Stone Bridge vaulted underside red-brick arch barrel soffit:
// Bridge-aligned vaulted barrel 4K photogrammetry historic red brickwork (`medieval_red_brick`,
// zero diagonal skew, bold historic scale `0.74`) with height-map POM, 2-tap sun self-shadowing,
// damp mineral efflorescence & waterline darkening, and soft emerald lake-water upward bounce.
fn lm_bridge_brick(
    s: ptr<function, Surface>,
    m: Material,
    world: vec3<f32>,
    n: vec3<f32>,
    dpx: vec3<f32>,
    dpy: vec3<f32>,
    ft: vec3<f32>,
    fb: vec3<f32>,
    uv: vec2<f32>,
    du: vec2<f32>,
    dv: vec2<f32>,
    floor_y: f32,
) {
    if (!SF_PARK_PBR4K || !park_pbr4k_on()) {
        lm_aged_brick(s, world, n, dpx, dpy, ft, fb, uv, du, dv, floor_y);
        return;
    }
    let local_p = world - vec3<f32>(m.params.z, 0.0, m.params.w);
    // Surveyed 1893 Rustic Stone Bridge span axis (OSM way 61154847) so brick courses run straight across the arch.
    let rustic_along = vec3<f32>(0.470128, 0.0, -0.882598);
    let rustic_side = vec3<f32>(0.882598, 0.0, 0.470128);
    var p4: Park4kSample;
    if (abs(dot(n, rustic_side)) < 0.75) {
        p4 = park_pbr4k_arch_barrel(
            world, local_p, n, dpx, dpy, rustic_along, rustic_side,
            PARK_4K_BRIDGE_BRICK, vec2<f32>(0.74, 0.74), vec2<f32>(0.0),
            0.017, 5.0, 16.0, 0.58, 0.94,
        );
    } else {
        p4 = park_pbr4k_triplanar(
            world, n, dpx, dpy,
            PARK_4K_BRIDGE_BRICK, vec2<f32>(0.74, 0.74),
            0.017, 5.0, 16.0, 0.58, 0.94,
        );
    }
    let wp = p4.world_p;

    let v_lum = dot((*s).albedo, vec3<f32>(0.2126, 0.7152, 0.0722));
    let v_shade = clamp(v_lum / 0.12, 0.72, 1.24);
    let broad_soot = lm_noise(wp * 0.22 + vec3<f32>(1.6, 4.3, 8.9)) * 0.5 + 0.5;
    let soot_n = lm_noise(wp * 0.75 + vec3<f32>(3.8, 1.9, 6.2)) * 0.5 + 0.5;
    let efflor = lm_ss(0.58, 0.88, lm_noise(wp * 2.2 + vec3<f32>(7.4, 4.1, 2.3))) * (1.0 - lm_ss(0.14, 0.48, p4.h));

    var alb = p4.alb * v_shade * (0.82 + 0.16 * broad_soot + 0.16 * soot_n);
    alb = mix(alb, vec3<f32>(0.42, 0.40, 0.36), efflor * 0.24);
    var rough = clamp(p4.rough + (0.5 - soot_n) * 0.06, 0.56, 0.98);
    var ao = (*s).ao * mix(0.48, 1.0, p4.ao);
// sf:MICRO_SHADOW+
    lk_mat_ao_set(mix(0.48, 1.0, p4.ao)); // (`--micro-shadow`)
// sf:end

    let wl = park_bridge_water_level(wp, floor_y);
    if (wl.y > 0.5) {
        let h_w = wp.y - wl.x;
        let wet_cap = 1.0 - lm_ss(-0.08, 0.50 + 0.20 * soot_n, h_w);
        alb = alb * mix(1.0, 0.52, wet_cap);
        rough = clamp(mix(rough, 0.30, wet_cap * 0.76), 0.26, 0.98);
        ao = ao * (1.0 - 0.22 * wet_cap);
    }

    (*s).albedo = alb * mix(1.0, p4.self_sh, 0.64);
    (*s).n = p4.n;
    (*s).rough = rough;
    (*s).ao = clamp(ao * mix(1.0, p4.self_sh, 0.48), 0.18, 1.0);
    (*s).metal = 0.0;

    // Reflected Blue Heron Lake water-surface bounce illuminating the vaulted red-brick arch soffit.
    if (p4.n.y < -0.10) {
        let under_w = lm_ss(-0.10, -0.78, p4.n.y);
        let env_i = mix(look.ambient.w * look.env_class.y, 1.0, lk_phys());
        let irr = look.hemi_sky.xyz + look.key.xyz * max(look.key_dir.y, 0.0) * 0.26;
        rm_emit = rm_emit + (*s).albedo * vec3<f32>(0.36, 0.56, 0.46) * irr * (0.14 * under_w * (*s).ao * env_i / LK_PI) * ci_fill();
    }
// sf:AAA_BUILDINGS+
    aaa_bldg_on = true;
    aaa_glass_cov = 0.0;
// sf:end
}

// (`--shop-depth`, BU7/IN7) An arcade storefront: clear float glass (`LM_SHOP_F0`, `LM_SHOP_TV`)
// over a sales floor lit to EN 12464-1's 300 lx (eo-landmarks shopfront.rs, every constant sourced
// there). The view ray is followed into the room (floor at `thin_absorption`, ceiling `base.x`,
// back wall `base.y` behind the glass, one island gondola run halfway): the surface it meets is
// drawn at its own luminance, E x rho / pi (troffer lenses at the lumen method's luminance), in
// cd/m2, turned into the frame's radiance units (`lm_shop_units`) and sent out through the pane.
// The pane itself reflects as a dielectric of F0 0.043 (look_light's glazing lobe).
fn lm_shop_units() -> f32 {
    let w = clamp(max(skyu.night.x, skyu.night.z), 0.0, 1.0);
    return LM_SHOP_DAY_UNITS * pow(max(skyu.bloom_w2.z / LM_SHOP_DAY_UNITS, 1.0), w) * src_on();
}

fn lm_shop_stock(i: f32) -> vec3<f32> {
    return LM_SHOP_STOCK[u32(clamp(i, 0.0, 23.0))];
}

// A shelved face (wall unit or island) at `x` along it, `y` above the floor, of height `top`: shelf
// lips, the stock's facings, the dark gap over each row; mean reflectance by `fp`.
fn lm_shop_shelves(x: f32, y: f32, top: f32, salt: f32, fp: f32) -> vec3<f32> {
    let wall = vec3<f32>(LM_SHOP_RHO_W);
    if (y > top) {
        return wall;
    }
    let section = floor(x / LM_SHOP_SECTION_M);
    if (y < LM_SHOP_DECK_M) {
        return LM_SHOP_SHELF * 0.6; // the base deck's kick plate, in its own shade
    }
    let row = floor((y - LM_SHOP_DECK_M) / LM_SHOP_PITCH_M);
    let fy = fract((y - LM_SHOP_DECK_M) / LM_SHOP_PITCH_M);
    let facing_w = mix(0.07, 0.32, st_hash(vec2<f32>(section * 1.7 + salt, row * 2.3)));
    let fx = x / facing_w;
    let k = st_hash(vec2<f32>(floor(fx) * 0.37 + section * 5.1 + salt, row * 3.1));
    let stock = lm_shop_stock(floor(k * 24.0));
    let fill = mix(0.55, 0.9, st_hash(vec2<f32>(floor(fx) * 1.13 + salt, row * 0.71 + section)));
    // the shelf lip at the foot of the row, the stock above it, the gap over the stock in the
    // shelf above's shade (a quarter of the lip's light: INFERRED, the shelf above cuts the
    // luminous ceiling's view from it)
    var goods = stock * (0.85 + 0.3 * fract(fx));
    if (SI_ON) {
        // (`--shop-interiors`) goods in packets and boxes are muted and uneven, not a chart of swatches
        let grey = vec3<f32>(dot(goods, vec3<f32>(0.2126, 0.7152, 0.0722)));
        goods = mix(goods, grey * vec3<f32>(1.08, 0.98, 0.84), 0.6) * (0.45 + 0.75 * wl_h(u32(i32(floor(fx)) + 4096), i32(floor(fx * 0.37 + fy * 11.0)), 405u));
    }
    var c = select(goods, LM_SHOP_SHELF * 0.25, fy > fill);
    c = select(c, LM_SHOP_SHELF, fy < 0.09);
    // past a facing a pixel: the row's mean (lip 0.09, stock to a mean fill of 0.725, the gap)
    let mean = LM_SHOP_SHELF * 0.09 + LM_SHOP_STOCK_MEAN * (0.725 - 0.09) + LM_SHOP_SHELF * 0.25 * 0.275;
    return mix(c, mean, lm_ss(0.04, 0.16, fp));
}

// The byte a pane's vertex colour carries (eo-landmarks shopfront.rs `meshes`: sRGB bytes, decoded by 2.2).
fn lm_shop_byte(c: f32) -> f32 {
    return round(pow(max(c, 0.0), 1.0 / 2.2) * 255.0);
}

// (`--ground-floors`) a tower lobby after dark at the ray's hit, luminance in cd/m2 before the
// lamps' colour: stone at a few cd/m2, a lift wall (three steel doors in lit jambs, two warm
// washes) on the back wall every 14 m, a reception desk halfway in with a lit top and a guard
// behind it. All sizes and levels INFERRED (EN 12464-1 gives an entrance hall 100 lx; a lobby
// after hours is lit well under that).
fn lm_lobby_night(hit: u32, hp: vec3<f32>, hy: f32, world: vec3<f32>, d: vec3<f32>, t: f32, depth: f32, dz: f32, tt: vec2<f32>, floor_y: f32, fp: f32) -> vec3<f32> {
    let far = lm_ss(0.12, 0.6, fp);
    let along = dot(hp.xz, tt);
    let q = fract(along / 14.0) * 14.0 - 7.0;
    var lum = vec3<f32>(0.45 * 25.0 / LK_PI);
    if (hit == 1u) {
        lum = vec3<f32>(0.25 * 45.0 / LK_PI);
    } else if (hit == 2u) {
        // small downlights every 3.6 m, their mean from far off
        let c = fract(vec2<f32>(along, dot(hp.xz, vec2<f32>(-tt.y, tt.x))) / 3.6) * 3.6 - 1.8;
        let lens = mix(1.0 - lm_ss(0.07, 0.07 + max(fp, 0.01), length(c)), 0.0016, far);
        lum = vec3<f32>(0.7 * 12.0 / LK_PI + 1500.0 * lens);
    } else {
        // the washes' pools on the stone, and the lift doors
        let w = exp(-pow(abs(q) - 4.6, 2.0) / 0.7) * exp(-pow(hy - 2.3, 2.0) / 1.6);
        lum = vec3<f32>(0.45 * (25.0 + 160.0 * w) / LK_PI);
        let door = abs(fract((q + 3.3) / 2.2) * 2.2 - 1.1);
        if (hit == 0u && abs(q) < 3.3 && hy < 2.45) {
            var lift = vec3<f32>(0.18 * 40.0 / LK_PI);
            if (door > 0.55 && door < 0.68 || hy > 2.3) { lift = vec3<f32>(0.6 * 70.0 / LK_PI); }
            if (door < 0.012) { lift = vec3<f32>(0.3); }
            lum = mix(lift, vec3<f32>(0.3 * 45.0 / LK_PI), far);
        }
    }
    // the desk and its guard, a plane 45 % of the way in
    let td = depth * 0.45 / dz;
    if (td < t) {
        let y = world.y + d.y * td - floor_y;
        let x = fract((dot(world.xz + d.xz * td, tt) - 1.5) / 14.0) * 14.0 - 7.0;
        if (abs(x) < 1.7 && y > 0.0 && y < 1.15) {
            lum = vec3<f32>(select(0.09 * 30.0 / LK_PI, 18.0, y > 1.07));
        }
        let g = vec2<f32>(x - 0.5, y);
        let head = length((g - vec2<f32>(0.0, 1.62)) / vec2<f32>(0.11, 0.14)) < 1.0;
        let body = abs(g.x) < 0.27 - 0.25 * max(g.y - 1.38, 0.0) && g.y >= 1.15 && g.y < 1.48;
        if (head || body) {
            lum = vec3<f32>(select(0.04, 0.14, head) * 30.0 / LK_PI);
        }
    }
    return lum;
}

fn lm_shopfront(s: ptr<function, Surface>, m: Material, world: vec3<f32>, n: vec3<f32>, dpx: vec3<f32>, dpy: vec3<f32>) {
    let floor_y = m.thin_absorption;
    let ceil_y = max(m.base.x, floor_y + 2.0);
    let depth = max(m.base.y, 1.0);
    let nh = normalize(n.xz + vec2<f32>(1e-5, 0.0));
    let tt = vec2<f32>(nh.y, -nh.x);
    let eye = frame.cam_pos.xyz;
    let d = normalize(world - eye);
    let dist = length(world - eye);
    let dz = max(dot(d.xz, -nh), 0.03);
    let dx = dot(d.xz, tt);
    let fp0 = max(length(dpx), length(dpy));
    // the pane's place in its tenancy (shopfront.rs `meshes`): red across the bay, green the bay's
    // width in dm, blue 16 x (tenancy bays - 1) + bays before + 1. The tenancy runs from its first
    // bay's mullion (x 0) to its last's (`ten_w`), a demising wall at each.
    // An open edge (blue 0) has no demising walls: its room runs on past the bay.
    let vc = (*s).albedo;
    let bay_w = max(lm_shop_byte(vc.g) * 0.1, 0.1);
    let open = lm_shop_byte(vc.b) < 0.5;
    let code = max(lm_shop_byte(vc.b) - 1.0, 0.0);
    let before = code - 16.0 * floor(code / 16.0);
    let ten_w = select((floor(code / 16.0) + 1.0) * bay_w, 1.0e5, open);
    let xw = dot(world.xz, tt);
    let x0 = select(clamp((before + clamp(vc.r, 0.0, 1.0)) * bay_w, 0.0, ten_w), 0.5e5 + xw - 1000.0 * floor(xw / 1000.0), open);
    // shop or lobby: the draw's (base.z, the record's split); the tenancy's lamp colour and floor by its place
    let shop = m.base.z > 0.5;
    let start = select(xw - x0, 0.0, open);
    let tid = vec2<f32>(round(start * 2.0) * 0.371 + m.params.z * 0.013, round(dot(world.xz, nh)) * 0.293 + m.params.w * 0.017);
    let cct = LM_SHOP_CCT[u32(clamp(floor(st_hash(tid) * 3.0), 0.0, 2.0))];
    let rho_f = LM_SHOP_RHO_F_SET[u32(clamp(floor(st_hash(tid + vec2<f32>(5.3, 1.1)) * 3.0), 0.0, 2.0))];
    let e_floor = select(LM_SHOP_E_LOBBY, LM_SHOP_E_FLOOR, shop);
    let e_k = e_floor / LM_SHOP_E_FLOOR; // the ceiling's bounce, the walls' and the troffers' luminance scale with it
    // the room's planes: back wall, the demising walls, floor, ceiling
    var t = depth / dz;
    var hit = 0u;
    if (open) {
    } else if (dx > 1e-4) {
        let ts = (ten_w - x0) / dx;
        if (ts < t) { t = ts; hit = 4u; }
    } else if (dx < -1e-4) {
        let ts = -x0 / dx;
        if (ts < t) { t = ts; hit = 4u; }
    }
    if (d.y < 0.0) {
        let tf = (world.y - floor_y) / -d.y;
        if (tf < t) { t = tf; hit = 1u; }
    }
    if (d.y > 0.0) {
        let tc = (ceil_y - world.y) / d.y;
        if (tc < t) { t = tc; hit = 2u; }
    }
    // the island runs halfway in (runs of `LM_SHOP_RUN` sections, a cross aisle at each wall and between)
    let run = LM_SHOP_SECTION_M * LM_SHOP_RUN;
    let tg = depth * 0.5 / dz;
    if (shop && tg < t) {
        let yg = world.y + d.y * tg - floor_y;
        let xg = x0 + dx * tg - LM_SHOP_AISLE_M;
        if (yg < LM_SHOP_ISLAND_M && xg > 0.0 && xg < ten_w - 2.0 * LM_SHOP_AISLE_M
            && fract(xg / (run + LM_SHOP_AISLE_M)) * (run + LM_SHOP_AISLE_M) < run) {
            t = tg;
            hit = 3u;
        }
    }
    let hp = world + d * t;
    let hx = x0 + dx * t;
    let hz = dz * t;
    let hy = hp.y - floor_y;
    let fp = fp0 * (dist + t) / max(dist, 0.1);
    var lum = vec3<f32>(0.0);
    if (hit == 1u) {
        // the floor: 12 in vinyl-composition tiles (half the ceiling module), a tone a tile
        let tile = floor(vec2<f32>(hx, hz) / (LM_SHOP_TILE_M * 0.5));
        let tone = mix(1.0, 0.9 + 0.2 * st_hash(tile + vec2<f32>(3.1, 7.7)), 1.0 - lm_ss(0.05, 0.2, fp));
        lum = vec3<f32>(rho_f * tone * e_floor / LK_PI);
    } else if (hit == 2u) {
        // the lay-in ceiling, a troffer every `LM_SHOP_TROFFER.z` each way (its long side across the
        // front), the grid centred in the tenancy
        let q = vec2<f32>(hx - 0.5 * ten_w, hz) / LM_SHOP_TROFFER.z + vec2<f32>(0.5 + 0.5 * LM_SHOP_TROFFER.y / LM_SHOP_TROFFER.z, 0.0);
        let fq = fract(q) * LM_SHOP_TROFFER.z;
        let in_lens = step(fq.x, LM_SHOP_TROFFER.y) * step(fq.y, LM_SHOP_TROFFER.x);
        let lens_share = LM_SHOP_TROFFER.x * LM_SHOP_TROFFER.y / (LM_SHOP_TROFFER.z * LM_SHOP_TROFFER.z);
        let far = lm_ss(0.15, 0.6, fp);
        let lens = mix(in_lens, lens_share, far);
        let ceil_l = LM_SHOP_RHO_C * LM_SHOP_E_CEIL / LK_PI;
        lum = vec3<f32>(mix(ceil_l, LM_SHOP_TROFFER_CD, lens) * e_k);
    } else if (hit == 3u) {
        lum = lm_shop_shelves(hx, hy, LM_SHOP_ISLAND_M, 17.0, fp) * (LM_SHOP_E_VERT / LK_PI);
    } else if (hit == 4u) {
        // a demising wall: a shop's wall units run along it (from the glass in), a lobby's is plain
        let side = select(0.0, 1.0, dx > 0.0);
        lum = select(vec3<f32>(LM_SHOP_RHO_W),
                     lm_shop_shelves(hz, hy, LM_SHOP_WALL_M, 9.0 + side * 4.0 + st_hash(tid) * 7.0, fp), shop)
            * (LM_SHOP_E_VERT * e_k / LK_PI);
    } else if (shop) {
        lum = lm_shop_shelves(hx, hy, LM_SHOP_WALL_M, 5.0 + st_hash(tid) * 7.0, fp) * (LM_SHOP_E_VERT / LK_PI);
    } else {
        // a lobby's back wall: plain, at the wall reflectance
        lum = vec3<f32>(LM_SHOP_RHO_W * LM_SHOP_E_VERT * e_k / LK_PI);
    }
    // the tenancy's lamps' colour (luminance 1: shopfront.rs `cct_rgb`)
    var lamp = cct;
    var deep = 1.0;
    if (GF_ON && look.rooms_env.x > 0.0) {
        // (`--ground-floors`) after dark by the hour. A shop closes at its trade's time (a third
        // dine, 22:00 +/- 1.25; the rest retail, 19:30 +/- 2: eo-sky shops.rs's rows) and then
        // half keep a night light at a fifth, half go out; a lobby is the dim stone hall.
        let h = look.rooms_work.w / 3600.0;
        let late = select(h, h + 24.0, h < 5.0);
        if (shop) {
            let dine = st_hash(tid + vec2<f32>(11.7, 3.1)) < 0.33;
            let roll = st_hash(tid + vec2<f32>(2.2, 9.4)) - 0.5;
            let close = select(19.5 + 4.0 * roll, 22.0 + 2.5 * roll, dine);
            if (late >= close || (h >= 5.0 && h < 9.0)) {
                lum = lum * select(0.012, 0.1, st_hash(tid + vec2<f32>(7.9, 1.3)) < 0.5);
            }
        } else {
            lum = lm_lobby_night(hit, hp, hy, world, d, t, depth, dz, tt, floor_y, fp) * select(1.0, 0.6, late >= 21.0);
            lamp = vec3<f32>(1.27, 0.955, 0.637);
        }
        // the room falls off toward its back and by bays of 5 m, and columns 6 m apart stand
        // 60 % of the way in, darker than what they hide (INFERRED); its lamps stay
        let tc = depth * 0.6 / dz;
        if (tc < t && fract(dot(world.xz + d.xz * tc, tt) / 6.0) < 0.1) {
            lum = vec3<f32>(0.35 * 40.0 / LK_PI);
        } else if (hit != 2u) {
            let bay = st_hash(vec2<f32>(floor(dot(hp.xz, tt) / 5.0), 17.3) + tid);
            deep = mix(1.25, 0.35, clamp(hz / depth, 0.0, 1.0)) * mix(0.3, 1.1, bay);
        }
    }
    lum = lum * lamp * deep;
    // through the pane: Schlick's Fresnel at the view's incidence, the glass's transmittance
    let f = LM_SHOP_F0 + (1.0 - LM_SHOP_F0) * pow(1.0 - dz, 5.0);
    let through = LM_SHOP_TV * (1.0 - f) / (1.0 - LM_SHOP_F0);
    var shop_light = lum * lm_shop_units() * through;
    if (SI_ON && look.rooms_env.x > 0.0 && !GF_ON) {
        // (`--shop-interiors`, rooms.wgsl `si_shade`) the same pools, shade and cap as the city's shop rooms
        let group = bitcast<u32>(m.params.z) ^ (bitcast<u32>(m.params.w) * 2654435761u);
        shop_light = si_shade(shop_light, group, n, world, clamp((world.y - floor_y) / max(ceil_y - floor_y, 0.5), 0.0, 1.0));
    }
    rm_emit = rm_emit + shop_light;
    (*s).albedo = vec3<f32>(0.0);
    (*s).metal = 0.0;
    (*s).rough = 0.02;
    lm_glaze = 1.0;
// sf:AAA_BUILDINGS+
    if (SF_AAA_BRDF) {
        aaa_bldg_on = true;
        aaa_glass_cov = 1.0;
        aaa_glass_rough = 0.02;
        aaa_glass_f0 = vec3<f32>(LM_SHOP_F0);
        aaa_glass_n = n;
        aaa_glass_room = vec3<f32>(0.0);
    }
// sf:end
}

// Ferry Building world plan unit axes derived from `ferry-building.json`
// (`northWest -> southWest` longitudinal Great Nave axis `u`, west-normal transverse axis `v`).
const LM_FERRY_U: vec2<f32> = vec2<f32>(0.5933, 0.8050);
const LM_FERRY_V: vec2<f32> = vec2<f32>(-0.8050, 0.5933);

fn lm_ferry_hash2(c: vec2<f32>) -> vec2<f32> {
    let xi = u32(max(floor(c.x) + 1048576.0, 0.0));
    let yi = u32(max(floor(c.y) + 1048576.0, 0.0));
    let h1 = lm_pcg(xi ^ lm_pcg(yi * 2654435761u));
    let h2 = lm_pcg(h1 ^ 0x9e3779b9u);
    return vec2<f32>(f32(h1), f32(h2)) * (1.0 / 4294967296.0);
}

fn lm_ferry_vnoise(p: vec2<f32>) -> f32 {
    let i = floor(p);
    let f = fract(p);
    let u = f * f * (3.0 - 2.0 * f);
    let a = lm_ferry_hash2(i + vec2<f32>(0.0, 0.0)).x;
    let b = lm_ferry_hash2(i + vec2<f32>(1.0, 0.0)).x;
    let c = lm_ferry_hash2(i + vec2<f32>(0.0, 1.0)).x;
    let d = lm_ferry_hash2(i + vec2<f32>(1.0, 1.0)).x;
    return mix(mix(a, b, u.x), mix(c, d, u.x), u.y);
}

struct LmFerryVor {
    d_edge: f32,
    edge_dir: vec2<f32>,
    cell_r: vec2<f32>,
};

// Exact two-pass 3x3 Voronoi returning uniform Euclidean distance to nearest cell border,
// unit vector pointing toward that border (for bevel/crack micro-normals), and cell randoms.
fn lm_ferry_voronoi(p: vec2<f32>, jitter: f32, need_edge: bool) -> LmFerryVor {
    let n = floor(p);
    let f = fract(p);
    var mg = vec2<f32>(0.0);
    var mr = vec2<f32>(0.0);
    var mc = vec2<f32>(0.0);
    var md = 8.0;
    for (var j = -1; j <= 1; j = j + 1) {
        for (var i = -1; i <= 1; i = i + 1) {
            let g = vec2<f32>(f32(i), f32(j));
            let cell = n + g;
            let o = vec2<f32>(0.5) + (lm_ferry_hash2(cell) - vec2<f32>(0.5)) * jitter;
            let r = g + o - f;
            let d = dot(r, r);
            if (d < md) {
                md = d;
                mr = r;
                mg = g;
                mc = cell;
            }
        }
    }
    var edge_d = 1.0;
    var edge_dir = vec2<f32>(0.0);
    if (need_edge) {
        edge_d = 8.0;
        for (var j = -1; j <= 1; j = j + 1) {
            for (var i = -1; i <= 1; i = i + 1) {
                let g = mg + vec2<f32>(f32(i), f32(j));
                let cell = n + g;
                let o = vec2<f32>(0.5) + (lm_ferry_hash2(cell) - vec2<f32>(0.5)) * jitter;
                let r = g + o - f;
                let diff = r - mr;
                let diff2 = dot(diff, diff);
                if (diff2 > 1e-5) {
                    let dir = diff * inverseSqrt(diff2);
                    let dist = dot(0.5 * (mr + r), dir);
                    if (dist < edge_d) {
                        edge_d = dist;
                        edge_dir = dir;
                    }
                }
            }
        }
    }
    let cr = lm_ferry_hash2(mc + vec2<f32>(17.3, 43.1));
    return LmFerryVor(max(edge_d, 0.0), edge_dir, cr);
}

// 1F Dark Honed Charcoal-Slate Concrete Floor (`LM_FERRY_CONCRETE_FLOOR`):
// Ferry-aligned 3.0 m x 3.0 m saw-cut control joints (~4 mm chamfer), organic meandering
// hairline shrinkage cracks (~35% of slabs, 0.6-2.2 mm branching), trowel mottling, and
// traffic-burnished slab roughness (0.18-0.30 along the central concourse aisle).
fn lm_ferry_concrete_floor(
    s: ptr<function, Surface>,
    m: Material,
    world: vec3<f32>,
    n: vec3<f32>,
    dpx: vec3<f32>,
    dpy: vec3<f32>,
) {
    let rel = world.xz - m.params.zw;
    let p_uv = vec2<f32>(dot(rel, LM_FERRY_U), dot(rel, LM_FERRY_V));
    let fp = max(length(dpx.xz), length(dpy.xz));
    let u3 = vec3<f32>(LM_FERRY_U.x, 0.0, LM_FERRY_U.y);
    let v3 = vec3<f32>(LM_FERRY_V.x, 0.0, LM_FERRY_V.y);

    // Keep flush dark-charcoal textile portal walk-off mats matte & ribbed (zero concrete cracks).
    let base_lum = dot((*s).albedo, vec3<f32>(0.2126, 0.7152, 0.0722));
    if (base_lum < 0.032) {
        let rib_fade = 1.0 - lm_ss(0.004, 0.022, fp);
        let rib = sin(p_uv.x * 220.0) * 0.5 + 0.5;
        (*s).albedo = (*s).albedo * (0.94 + 0.12 * rib * rib_fade);
        (*s).rough = 0.88;
        (*s).metal = 0.0;
        return;
    }

    // Calibrated deep cool charcoal-slate honed concrete (`#4a5258`-`#5e686f` rendered sheen,
    // matched 1:1 to real 4K Ferry Building `sheet_05 #02` & `sheet_07 #25-30`) with rich cloudy
    // multi-scale power-trowel mottling, speckled mineral aggregate & foot-traffic wear breakup!
    let slab_id = floor(p_uv / 3.0);
    let slab_h = lm_ferry_hash2(slab_id + vec2<f32>(3.1, 7.9));
    let m_macro = lm_ferry_vnoise(p_uv * 0.16 + vec2<f32>(5.7, 1.9));
    let m_broad = lm_ferry_vnoise(p_uv * 0.44 + vec2<f32>(2.3, 6.1));
    let m_med = lm_ferry_vnoise(p_uv * 1.65 + vec2<f32>(9.4, 3.7));
    let m_fine = lm_ferry_vnoise(p_uv * 6.80 + vec2<f32>(14.2, 8.5));
    let agg_h = lm_ferry_hash2(floor(p_uv * 38.0) + vec2<f32>(4.1, 9.7));
    let trowel = m_macro * 0.30 + m_broad * 0.36 + m_med * 0.22 + m_fine * 0.12;
    let fine_keep = 1.0 - lm_ss(0.014, 0.080, fp);
    let agg_keep = 1.0 - lm_ss(0.006, 0.036, fp);
    let mineral = mix(vec3<f32>(0.80, 0.92, 1.08), vec3<f32>(1.03, 1.01, 0.98), m_med);
    let slab_var = 1.0 + (slab_h.y - 0.5) * 0.16;
    let agg_grain = 1.0 + (agg_h.x - 0.5) * 0.16 * agg_keep + (m_fine - 0.5) * 0.18 * fine_keep;
    var alb = (*s).albedo * vec3<f32>(0.34, 0.46, 0.59) * mineral * slab_var
        * (0.58 + 0.78 * trowel) * agg_grain;

    // Localized foot-traffic burnished central concourse (`0.048..0.15` mottled gloss) grading to
    // scuffed satin (`0.14..0.28`) near piers & under the covered Central Crossing ceiling (suppressing
    // unphysical cool-blue overhead sky-IBL sheen under the solid crossing soffit!).
    let aisle_edge = lm_ss(1.3, 5.2, abs(p_uv.y));
    let in_cross_ceil = 1.0 - lm_ss(13.0, 18.5, abs(p_uv.x));
    let wear_cloud = (0.5 - m_broad) * 0.085 + (0.5 - m_med) * 0.045;
    let base_r = mix(0.056, 0.165, aisle_edge) + wear_cloud + (slab_h.y - 0.5) * 0.032;
    // Slightly higher roughness under covered crossing so raw sky-IBL does NOT paint a pale-blue stripe
    // across the floor in front of solid brick walls, while bespoke warm 2700K pendant streaks shine crisply!
    var rough = clamp(mix(base_r, max(base_r, 0.20), in_cross_ceil * 0.85), 0.046, 0.28);
    var ao = (*s).ao;
    var n_tilt = vec2<f32>(0.0);
    var joint_m = 0.0;
    var crack_m = 0.0;

    // 1. Ferry-Building-aligned 3.0 m x 3.0 m razor-crisp saw-cut control joints (~4 mm chamfer groove),
    //    kept clearly legible across both 1F open nave AND Central Crossing foregrounds (`r15_04`).
    let near_j = 1.0 - lm_ss(0.032, 0.18, fp);
    if (near_j > 0.005) {
        let fu = fract(p_uv.x / 3.0);
        let fv = fract(p_uv.y / 3.0);
        let du_j = min(fu, 1.0 - fu) * 3.0;
        let dv_j = min(fv, 1.0 - fv) * 3.0;
        let aa_j = max(fp * 0.80, 0.0008);
        let ju = 1.0 - lm_ss(0.0016 - aa_j * 0.30, 0.0024 + aa_j * 0.90, du_j);
        let jv = 1.0 - lm_ss(0.0016 - aa_j * 0.30, 0.0024 + aa_j * 0.90, dv_j);
        let cov_j = clamp(0.0046 / max(0.0046, fp * 0.85), 0.32, 1.0);
        joint_m = max(ju, jv) * near_j * cov_j;
        alb = alb * (1.0 - 0.44 * joint_m);
        ao = ao * (1.0 - 0.32 * joint_m);
        rough = mix(rough, 0.80, joint_m);
        // Symmetric chamfer bevel micro-normals along both lips of the saw-cut groove.
        let bu = (1.0 - lm_ss(0.0018, 0.0058 + aa_j, du_j)) * lm_ss(0.0004, 0.0020, du_j);
        let bv = (1.0 - lm_ss(0.0018, 0.0058 + aa_j, dv_j)) * lm_ss(0.0004, 0.0020, dv_j);
        let su = select(1.0, -1.0, fu < 0.5);
        let sv = select(1.0, -1.0, fv < 0.5);
        n_tilt = n_tilt + vec2<f32>(su * bu, sv * bv) * (0.22 * near_j);
    }

    // 2. Organic continuous meandering hairline shrinkage cracks (smooth stress-field distribution
    //    across slabs with ZERO sharp per-slab mud-crack patch boundary, crisp 1.8-4.2 mm jagged
    //    tensile fissures readable at both macro & split-screen scale).
    let near_cr = 1.0 - lm_ss(0.020, 0.095, fp);
    let stress_a = lm_ferry_vnoise(p_uv * 0.14 + vec2<f32>(11.4, 5.2));
    let stress_b = lm_ferry_vnoise(p_uv * 0.31 + vec2<f32>(3.1, 17.8));
    let slab_crack = lm_ss(0.34, 0.62, stress_a * 0.70 + stress_b * 0.30);
    if (near_cr > 0.005 && slab_crack > 0.005) {
        // Multi-scale FBM domain warp produces authentic meandering & jagged tensile fractures.
        let w1 = vec2<f32>(
            lm_ferry_vnoise(p_uv * 0.85 + vec2<f32>(4.2, 8.7)) - 0.5,
            lm_ferry_vnoise(p_uv * 0.85 + vec2<f32>(19.6, 2.4)) - 0.5,
        );
        let w2 = vec2<f32>(
            lm_ferry_vnoise(p_uv * 3.60 + vec2<f32>(7.1, 13.5)) - 0.5,
            lm_ferry_vnoise(p_uv * 3.60 + vec2<f32>(2.9, 21.8)) - 0.5,
        );
        let w3 = vec2<f32>(
            lm_ferry_vnoise(p_uv * 12.0 + vec2<f32>(15.3, 6.4)) - 0.5,
            lm_ferry_vnoise(p_uv * 12.0 + vec2<f32>(9.1, 17.2)) - 0.5,
        );
        let warp = w1 * 0.24 + w2 * 0.064 + w3 * 0.017;
        // Primary long meandering fracture corridors (2.85 m cell scale — authentic long hairline
        // shrinkage cracks spanning smoothly across slabs without dense mud-crack clusters!).
        let vc1 = lm_ferry_voronoi(p_uv / 2.85 + warp, 0.86, true);
        let d_c1 = vc1.d_edge * 2.85;
        // Continuity taper breaks closed loops into authentic tapering hairline cracks.
        let cont = lm_ss(0.30, 0.62, lm_ferry_vnoise(p_uv * 0.44 + vec2<f32>(9.3, 2.7)) * 0.65 + m_med * 0.35);
        let width_n = lm_ferry_vnoise(p_uv * 2.2 + vec2<f32>(3.8, 12.1));
        let half_w1 = mix(0.0010, 0.0022, width_n * cont) * slab_crack;
        let aa_c = max(fp * 0.78, 0.00045);
        let cov1 = clamp((half_w1 * 2.6) / max(half_w1 * 2.6, fp * 0.85), 0.38, 1.0);
        crack_m = (1.0 - lm_ss(half_w1 * 0.35, half_w1 + aa_c, d_c1)) * cont * slab_crack * near_cr * cov1;
        var cr_lip = (1.0 - lm_ss(half_w1, half_w1 * 3.2 + aa_c, d_c1)) * lm_ss(half_w1 * 0.25, half_w1 * 1.1, d_c1) * cont * slab_crack * near_cr;
        var cr_dir = vc1.edge_dir;

        // Delicate secondary hairline offshoots radiating sparsely off primary fractures.
        if (d_c1 < 0.36 && slab_crack > 0.30) {
            let vc2 = lm_ferry_voronoi(p_uv / 1.12 + warp * 1.50 + vec2<f32>(5.7, 11.2), 0.85, true);
            let d_c2 = vc2.d_edge * 1.12;
            let br_env = lm_ss(0.36, 0.03, d_c1) * lm_ss(0.48, 0.78, lm_ferry_vnoise(p_uv * 1.25 + vec2<f32>(16.2, 4.9)));
            let half_w2 = mix(0.00075, 0.0016, width_n) * br_env;
            let cov2 = clamp((half_w2 * 2.4) / max(half_w2 * 2.4, fp * 0.85), 0.30, 1.0);
            let cm2 = (1.0 - lm_ss(half_w2 * 0.30, half_w2 + aa_c, d_c2)) * br_env * slab_crack * near_cr * cov2;
            let lip2 = (1.0 - lm_ss(half_w2, half_w2 * 3.0 + aa_c, d_c2)) * lm_ss(half_w2 * 0.25, half_w2 * 1.1, d_c2) * br_env * slab_crack * near_cr;
            if (cm2 > crack_m) {
                crack_m = cm2;
            }
            if (lip2 > cr_lip) {
                cr_lip = lip2;
                cr_dir = vc2.edge_dir;
            }
        }
        alb = alb * (1.0 - 0.50 * crack_m) * (1.0 + 0.09 * cr_lip);
        ao = ao * (1.0 - 0.38 * crack_m);
        rough = mix(rough, 0.88, crack_m);
        n_tilt = n_tilt + cr_dir * (0.26 * cr_lip);
    }

    let n_fl = normalize(n + u3 * n_tilt.x + v3 * n_tilt.y);
    (*s).albedo = alb;
    (*s).rough = clamp(rough, 0.046, 0.88);
    (*s).ao = clamp(ao, 0.20, 1.0);
    (*s).metal = 0.0;
    (*s).n = n_fl;
    // Keep Central Crossing floor strictly inside indoor local-probe shading (`ENV_INTERIOR_FLOOR = 8` via
    // `rough` bump under crossing soffit + extended `ferry_building_nave_center` volume — ZERO outdoor blue band!).
    if (in_cross_ceil > 0.35) {
        (*s).rough = clamp(max((*s).rough, 0.24), 0.18, 0.88);
    }

    // 3. Physically Fresnel-weighted honed-concrete specular reflections:
    //    - Daytime open nave: rich dark charcoal-slate skylight & vertical arcade reflection sheen
    //    - Daytime Central Crossing: crisp specular warm 2700K golden orb reflections directly beneath
    //      the hanging milk-glass pendants (ZERO icy-blue band across solid rear walls!)
    //    - Evening/Night (`interior3`): dark charcoal slate with crisp glossy golden pools & elongated
    //      pendant/shopfront specular streaks rather than a diffuse tan haze (`sheet_07 #25`).
    let v_dir = normalize(frame.cam_pos.xyz - world);
    let nv = clamp(dot(n_fl, v_dir), 0.001, 1.0);
    let fres = 0.065 + 0.935 * pow(1.0 - nv, 3.6);
    let fres_warm = 0.20 + 0.80 * pow(1.0 - nv, 2.4);
    let r_fl = reflect(-v_dir, n_fl);
    let r_uv = vec2<f32>(dot(r_fl.xz, LM_FERRY_U), dot(r_fl.xz, LM_FERRY_V));
    let gloss_w = (1.0 - lm_ss(0.05, 0.30, base_r)) * (1.0 - 0.88 * crack_m) * (1.0 - 0.82 * joint_m);
    let night_w = clamp(skyu.night.x, 0.0, 1.0);
    let day_w = 1.0 - night_w;

    // Project reflected ray to vaulted skylight (`y_rel = 17.8 m`) strictly outside the Central Crossing.
    let t_sky = 17.8 / max(r_fl.y, 0.16);
    let hit_sky = p_uv + r_uv * t_sky;
    let aisle_sky = 1.0 - lm_ss(2.0, 5.6, abs(p_uv.y));
    let lobe_sky = 1.0 - lm_ss(4.8, 20.0, abs(hit_sky.y));
    let out_crossing = lm_ss(16.0, 22.5, abs(p_uv.x));
    let out_bridge = lm_ss(2.6, 5.8, abs(abs(p_uv.x) - 55.3));
    let truss_mod = 0.86 + 0.14 * cos(hit_sky.x * 0.8526);
    let sky_band = (0.54 * aisle_sky + 0.46 * lobe_sky) * out_crossing * out_bridge * truss_mod;

    // Project reflected ray to 1F pendant / shopfront plane (`y_rel = 4.0 m`).
    let t_low = 4.0 / max(r_fl.y, 0.08);
    let hit_low = p_uv + r_uv * t_low;
    let shop_flank = lm_ss(1.1, 4.4, abs(p_uv.y)) * (1.0 - lm_ss(6.8, 10.5, abs(p_uv.y)));
    let bay_spec = pow(clamp(0.5 + 0.5 * cos(hit_low.x * 0.8526), 0.0, 1.0), 2.2);
    let in_crossing = 1.0 - lm_ss(13.5, 19.5, abs(p_uv.x));

    // Distinct bright warm specular pendant orb reflections across the Central Crossing floor (`r15_04`)
    let orb_x = clamp(0.5 + 0.5 * cos(hit_low.x * 0.8526), 0.0, 1.0);
    let orb_y = clamp(0.5 + 0.5 * cos((hit_low.y + 0.4) * 0.54), 0.0, 1.0);
    let orb_streak = pow(orb_x * orb_y, 2.4);
    let cross_warm = in_crossing * (0.22 + 1.65 * orb_streak);

    // Evening sharp glossy golden pools & center-aisle pendant streak on rich dark slate (`r15_06`)
    let aisle_pend = (1.0 - lm_ss(0.6, 3.8, abs(hit_low.y))) * (0.28 + 0.72 * pow(clamp(0.5 + 0.5 * cos(hit_low.x * 0.8526), 0.0, 1.0), 2.4));
    let wear_mod = mix(0.62, 1.38, trowel);

    let day_sky_refl = vec3<f32>(0.26, 0.37, 0.50) * (fres * sky_band * day_w * gloss_w * wear_mod);
    let day_cross_refl = vec3<f32>(0.68, 0.44, 0.18) * (fres_warm * (shop_flank * bay_spec * 0.35 + cross_warm * 0.92) * day_w * gloss_w * wear_mod);
    let night_amber_refl = vec3<f32>(1.45, 0.74, 0.21) * (fres_warm * (0.14 + 0.95 * shop_flank * bay_spec + 0.88 * aisle_pend + 0.85 * cross_warm) * night_w * gloss_w * wear_mod);
    rm_emit = rm_emit + (day_sky_refl + day_cross_refl + night_amber_refl) * ci_fill();
}

// 2F 1898 Hand-Laid Speckled Venetian Marble Tesserae Mosaic Floor (`LM_FERRY_MOSAIC_FLOOR`):
// On upward-facing 2F promenade deck (`n.y > 0.7 && world.y > m.base.y + 4.8`), renders irregular
// 2.8 cm hand-laid marble tesserae (35 cells/m) with 2.2 mm warm-putty mortar grout, authentic
// 6-stone palette matching historic `#9e9695` median, preserved saturated decorative borders,
// subtle chip micro-tilt normals, and historic hairline settlement cracks. Below 2F or on
// non-upward faces (1F pier plinths, grand marble staircases, Carrara counters), renders honed
// veined Carrara marble/limestone (`rough 0.24-0.34`, zero tesserae).
fn lm_ferry_mosaic_floor(
    s: ptr<function, Surface>,
    m: Material,
    world: vec3<f32>,
    n: vec3<f32>,
    dpx: vec3<f32>,
    dpy: vec3<f32>,
) {
    let rel = world.xz - m.params.zw;
    let p_uv = vec2<f32>(dot(rel, LM_FERRY_U), dot(rel, LM_FERRY_V));
    let fp = max(length(dpx.xz), length(dpy.xz));
    let u3 = vec3<f32>(LM_FERRY_U.x, 0.0, LM_FERRY_U.y);
    let v3 = vec3<f32>(LM_FERRY_V.x, 0.0, LM_FERRY_V.y);

    if (n.y > 0.7 && world.y > m.base.y + 4.8) {
        let vc = (*s).albedo;
        let cmax = max(vc.r, max(vc.g, vc.b));
        let cmin = min(vc.r, min(vc.g, vc.b));
        let sat = (cmax - cmin) / max(cmax, 1e-4);
        // Decorative olive/terracotta/gold mosaic border bands have saturation >= 0.68, while
        // neutral cream promenade field has saturation ~0.28 (cleanly separated across 0.42..0.58).
        let border_w = lm_ss(0.42, 0.58, sat);

        // Anisotropic geometric-mean footprint keeps 2.8 cm Venetian marble tesserae resolved 3x further
        // down the grazing 2F mezzanine hall (eliminating the ~4 m mid-ground blur-out around the Great Seal!).
        let fp_iso = sqrt(max(length(dpx.xz) * length(dpy.xz), 1e-8));
        let tess_fade = 1.0 - lm_ss(0.008, 0.044, fp_iso);
        let mortar_col = vec3<f32>(0.345, 0.315, 0.280);
        // High-definition multi-scale Venetian marble granule speckle for mid/far grazing angles so
        // the 2F hall stays sparkly and granular all the way past the California Great Seal!
        let hi_keep = 1.0 - lm_ss(0.025, 0.11, fp_iso);
        let mid_keep = 1.0 - lm_ss(0.055, 0.24, fp_iso);
        let far_keep = 1.0 - lm_ss(0.12, 0.48, fp_iso);
        let sp_uh = lm_ferry_hash2(floor(p_uv * 28.0) + vec2<f32>(1.7, 4.3));
        let sp_hi = lm_ferry_vnoise(p_uv * 13.5 + vec2<f32>(3.1, 8.4));
        let sp_md = lm_ferry_vnoise(p_uv * 5.2 + vec2<f32>(12.7, 5.2));
        let sp_lo = lm_ferry_vnoise(p_uv * 1.9 + vec2<f32>(19.3, 14.6));
        var sp_col = mix(vec3<f32>(0.50, 0.46, 0.41), vec3<f32>(0.64, 0.58, 0.50), sp_md);
        // Crisp mid-field Venetian marble accent chips (terracotta, golden Siena ochre & dove charcoal)
        let sp_terra = lm_ss(0.84, 0.96, sp_uh.x) * hi_keep;
        let sp_ochre = lm_ss(0.76, 0.92, sp_uh.y) * hi_keep;
        let sp_slate = lm_ss(0.80, 0.94, sp_hi) * mid_keep;
        sp_col = mix(sp_col, vec3<f32>(0.36, 0.17, 0.11), sp_terra * 0.52);
        sp_col = mix(sp_col, vec3<f32>(0.46, 0.32, 0.16), sp_ochre * 0.44);
        sp_col = mix(sp_col, vec3<f32>(0.29, 0.27, 0.25), sp_slate * 0.34);
        let grain_mod = 1.0 + (sp_uh.x - 0.5) * 0.26 * hi_keep + (sp_hi - 0.5) * 0.22 * mid_keep + (sp_lo - 0.5) * 0.10 * far_keep;
        let field_far = sp_col * grain_mod;
        var alb = mix(field_far, vc * (0.86 + 0.22 * sp_md * mid_keep), border_w);
        var rough = clamp(0.24 + (0.5 - sp_md) * 0.06, 0.19, 0.30);
        var ao = (*s).ao;
        var n_tilt = vec2<f32>(0.0);

        if (tess_fade > 0.005) {
            let vor = lm_ferry_voronoi(p_uv * 35.0, 0.62, true);
            let d_edge_m = vor.d_edge / 35.0;
            let aa_g = max(fp_iso * 0.82, 0.00035);
            let grout_m = (1.0 - lm_ss(0.00080 - aa_g * 0.30, 0.00120 + aa_g * 0.80, d_edge_m)) * tess_fade;

            // Authentic 1898 luminous ivory-dominant Venetian marble tesserae palette (`sheet_05 #04, #05`):
            // 72% pale ivory/cream/alabaster marble speckled cleanly with soft ochre, terracotta & sage-grey!
            let pk = vor.cell_r.x;
            var field_chip = vec3<f32>(0.650, 0.595, 0.520); // luminous warm ivory (44%)
            if (pk > 0.95) {
                field_chip = vec3<f32>(0.355, 0.160, 0.105); // muted terracotta Rosso Verona (5%)
            } else if (pk > 0.90) {
                field_chip = vec3<f32>(0.285, 0.310, 0.255); // pale Venetian sage-olive (5%)
            } else if (pk > 0.82) {
                field_chip = vec3<f32>(0.445, 0.305, 0.148); // soft golden Siena ochre (8%)
            } else if (pk > 0.72) {
                field_chip = vec3<f32>(0.320, 0.298, 0.275); // pale warm dove-grey (10%)
            } else if (pk > 0.44) {
                field_chip = vec3<f32>(0.555, 0.495, 0.425); // pale cream-alabaster (28%)
            }
            field_chip = field_chip * (0.93 + 0.14 * vor.cell_r.y);

            // Preserve rich vertex-colored decorative border tesserae with hand-cut stone tonal jitter.
            let warm_j = (vor.cell_r.y - 0.5) * 0.08;
            let border_chip = vc * (0.85 + 0.30 * vor.cell_r.x) * vec3<f32>(1.0 + warm_j, 1.0, 1.0 - warm_j);
            let chip_col = mix(field_chip, border_chip, border_w);
            let near_col = mix(chip_col, mortar_col, grout_m);
            alb = mix(alb, near_col, tess_fade);

            let chip_rough = mix(0.18, 0.26, vor.cell_r.y);
            let near_rough = mix(chip_rough, 0.70, grout_m);
            rough = mix(rough, near_rough, tess_fade);
            ao = ao * (1.0 - 0.15 * grout_m);

            // Subtle per-chip hand-laid micro-tilt (+/-0.03) + delicate tumbled tessera edge bevel.
            let chip_tilt = (vor.cell_r - vec2<f32>(0.5)) * (0.055 * tess_fade * (1.0 - grout_m));
            let bevel = (1.0 - lm_ss(0.0012, 0.0046 + aa_g, d_edge_m)) * lm_ss(0.0005, 0.0015, d_edge_m);
            n_tilt = chip_tilt + vor.edge_dir * (0.08 * bevel * tess_fade);
        }

        // Broad historic traffic sheen variation across the 1898 2F promenade.
        let patina = lm_ferry_vnoise(p_uv * 0.34 + vec2<f32>(2.1, 6.4));
        alb = alb * (0.95 + 0.10 * patina);

        // Historic 1898 readable meandering hairline settlement cracks (~1.8-3.2 mm aged mortar fissures).
        let near_sc = 1.0 - lm_ss(0.016, 0.076, fp_iso);
        let settle_patch = lm_ss(0.22, 0.44, lm_ferry_vnoise(p_uv * 0.23 + vec2<f32>(4.7, 9.2)));
        if (near_sc > 0.005 && settle_patch > 0.005) {
            let sw = vec2<f32>(
                lm_ferry_vnoise(p_uv * 1.40 + vec2<f32>(3.5, 9.1)) - 0.5,
                lm_ferry_vnoise(p_uv * 1.40 + vec2<f32>(12.8, 1.9)) - 0.5,
            ) * 0.24;
            let vs = lm_ferry_voronoi(p_uv / 2.25 + sw, 0.86, true);
            let ds_m = vs.d_edge * 2.25;
            let sc_cont = lm_ss(0.22, 0.54, lm_ferry_vnoise(p_uv * 0.62 + vec2<f32>(5.1, 13.4)));
            let hw_s = 0.0020 * settle_patch;
            let aa_s = max(fp_iso * 0.80, 0.00045);
            let cov_s = clamp(0.0044 / max(0.0044, fp_iso * 0.85), 0.42, 1.0);
            let sc_m = (1.0 - lm_ss(hw_s * 0.30, hw_s + aa_s, ds_m)) * sc_cont * settle_patch * near_sc * cov_s;
            let sc_lip = (1.0 - lm_ss(hw_s, hw_s * 3.2 + aa_s, ds_m)) * lm_ss(hw_s * 0.25, hw_s * 1.1, ds_m) * sc_cont * settle_patch * near_sc;
            alb = alb * (1.0 - 0.58 * sc_m);
            ao = ao * (1.0 - 0.42 * sc_m);
            rough = mix(rough, 0.86, sc_m);
            n_tilt = n_tilt + vs.edge_dir * (0.28 * sc_lip);
        }

        let n_mos = normalize(n + u3 * n_tilt.x + v3 * n_tilt.y);
        (*s).albedo = alb;
        (*s).rough = clamp(rough * 0.66, 0.10, 0.86);
        (*s).ao = clamp(ao, 0.24, 1.0);
        (*s).metal = 0.0;
        (*s).n = n_mos;
        // Polished 1898 Venetian marble terrazzo sunlit grazing sheen (matching Real Vlog #04!)
        let v_m = normalize(frame.cam_pos.xyz - world);
        let nv_m = clamp(dot(n_mos, v_m), 0.001, 1.0);
        let fres_m = 0.04 + 0.96 * pow(1.0 - nv_m, 4.0);
        let day_m = 1.0 - clamp(skyu.night.x, 0.0, 1.0);
        let pol_m = 1.0 - lm_ss(0.14, 0.42, (*s).rough);
        rm_emit = rm_emit + vec3<f32>(0.16, 0.19, 0.23) * (fres_m * pol_m * day_m * (0.85 + 0.30 * patina)) * ci_fill();
        return;
    }

    // Below 2F (`world.y <= m.base.y + 4.8`) or non-upward faces (1F pier plinths, grand marble
    // staircases, Carrara merchant counters): crisp honed veined Carrara marble/limestone.
    let fp3 = max(length(dpx), length(dpy));
    let v_keep = 1.0 - lm_ss(0.012, 0.075, fp3);
    let q = vec3<f32>(p_uv.x * 0.85, world.y * 1.15, p_uv.y * 0.85);
    let vw1 = lm_noise(q * 1.45 + vec3<f32>(2.1, 4.7, 8.3));
    let vw2 = lm_noise(q * 4.20 + vec3<f32>(7.4, 1.9, 3.6));
    let vein_arg = (q.x * 2.4 + q.y * 1.9 + q.z * 1.1) + vw1 * 2.1 + vw2 * 0.45;
    let vein = pow(1.0 - abs(sin(vein_arg)), 5.0) * v_keep;
    let cloud = lm_noise(q * 0.75 + vec3<f32>(11.3, 6.2, 1.5)) * 0.5 + 0.5;
    let vein_col = (*s).albedo * vec3<f32>(0.86, 0.87, 0.89);
    (*s).albedo = mix((*s).albedo * (0.96 + 0.08 * cloud), vein_col, 0.42 * vein);
    let base_mr = mix(0.29, 0.25, lm_ss(0.4, 0.85, n.y));
    (*s).rough = clamp(base_mr + (0.5 - cloud) * 0.06 + 0.04 * vein, 0.24, 0.34);
    (*s).metal = 0.0;
    if (v_keep > 0.01) {
        let h0 = -0.0018 * vein;
        let qx = q + vec3<f32>(dot(dpx.xz, LM_FERRY_U) * 0.85, dpx.y * 1.15, dot(dpx.xz, LM_FERRY_V) * 0.85);
        let qy = q + vec3<f32>(dot(dpy.xz, LM_FERRY_U) * 0.85, dpy.y * 1.15, dot(dpy.xz, LM_FERRY_V) * 0.85);
        let vx = pow(1.0 - abs(sin((qx.x * 2.4 + qx.y * 1.9 + qx.z * 1.1) + vw1 * 2.1 + vw2 * 0.45)), 5.0) * v_keep;
        let vy = pow(1.0 - abs(sin((qy.x * 2.4 + qy.y * 1.9 + qy.z * 1.1) + vw1 * 2.1 + vw2 * 0.45)), 5.0) * v_keep;
        (*s).n = lm_bump(n, dpx, dpy, h0, -0.0018 * vx, -0.0018 * vy);
    }
}

// Luminous Warm ~2750K Frosted Milk-Glass Opal Pendants & 2F Clerestory Sky-Backing (`LM_FERRY_PENDANT_OPAL`):
// - Below `y = base_y + 8.2 m` (1F pendants, wall sconces, order-pass globes): glows softly warm
//   against the shaded crossing ceiling in daytime indoor shade and ramps smoothly with `skyu.night.x`
//   into evening/night `interior3`.
// - Above `y = base_y + 8.2 m` (2F arched clerestory sky-backing `8.35..14.80 m`): bright pale SF
//   daylight sky gradient by day, authentic deep-blue night sky reflection after sunset (zero orange wash).
fn lm_ferry_pendant_opal(s: ptr<function, Surface>, m: Material, world: vec3<f32>, n: vec3<f32>) {
    let lamps = clamp(skyu.night.x, 0.0, 1.0);
    let h_rel = world.y - m.base.y;
    if (h_rel > 8.2) {
        (*s).rough = 0.08;
        (*s).metal = 0.0;
        (*s).env = 0;
        // Luminous San Francisco coastal sky gradient with subtle sunlit cumulus cloud wisps so 2F
        // arched clerestory & lower panes read as bright open coastal daylight, not flat frosted cardboard!
        let grad = clamp((h_rel - 8.35) / 5.8, 0.0, 1.0);
        let cloud_n = lm_ferry_vnoise(vec2<f32>(world.x * 0.06 + world.z * 0.06, h_rel * 0.35)) * 0.65
            + lm_ferry_vnoise(vec2<f32>(world.x * 0.15 - world.z * 0.12, h_rel * 0.85)) * 0.35;
        let sky_base = mix(vec3<f32>(0.76, 0.85, 0.94), vec3<f32>(0.48, 0.72, 1.04), pow(grad, 0.85));
        let day_sky = mix(sky_base, vec3<f32>(0.96, 0.98, 1.00), lm_ss(0.48, 0.82, cloud_n) * (0.28 + 0.22 * (1.0 - grad)));
        let night_sky = vec3<f32>(0.024, 0.042, 0.082);
        // the skylight shows the sky's own radiance, nothing when there is none
        rm_emit = rm_emit + select(mix(day_sky, night_sky, lamps), look.hemi_sky.xyz / LK_PI, TRUE_SOURCES);
        return;
    }
    (*s).rough = 0.28;
    (*s).metal = 0.0;
    (*s).env = 0;
    // AgX-calibrated glowing warm ~2700K tungsten amber opal glass (luminous ivory-gold core in
    // daytime indoor shade so Central Crossing orbs glow unmistakably warm, ramping into rich
    // golden-amber evening radiance without bleaching white!).
    let bottom_core = clamp(0.5 - 0.5 * n.y, 0.0, 1.0);
    let day_opal = mix(vec3<f32>(1.55, 1.05, 0.42), vec3<f32>(2.10, 1.48, 0.68), bottom_core);
    let night_opal = mix(vec3<f32>(2.35, 1.08, 0.24), vec3<f32>(3.15, 1.72, 0.52), bottom_core);
    rm_emit = rm_emit + mix(day_opal, night_opal, lamps) * src_on();
}

// Ferry Building Great Nave Interior Brick & Vaulted Plaster Indirect Warmth (`LM_FERRY_INTERIOR_WARM`):
// - Preserves 4K CC0 `brick_wall_006` / `plastered_wall_02` micro-relief applied afterward by `cc0_surface`.
// - In daytime, leaves sunlit open-nave walls untouched while adding gentle warm pendant bounce on the
//   shaded Central Crossing ceiling soffit (`abs(p_uv.x) < 16.5`, `h_rel 4.2..5.15`, `n.y < -0.5`).
// - At evening/night (`skyu.night.x`), adds physically bay-modulated ~2700K golden-amber architectural
//   radiosity across 1F brick arches/piers and soaring vaulted ceiling coffers (`sheet_07 #25`).
fn lm_ferry_interior_warm(s: ptr<function, Surface>, m: Material, world: vec3<f32>, n: vec3<f32>) {
    let h_rel = world.y - m.base.y;
    let rel = world.xz - m.params.zw;
    let p_uv = vec2<f32>(dot(rel, LM_FERRY_U), dot(rel, LM_FERRY_V));
    let lamps = clamp(skyu.night.x, 0.0, 1.0);
    let day_w = 1.0 - lamps;

    // Rich warm ~2700K golden pendant uplight across the Central Crossing coffered ceiling soffit by day (`r15_04`)!
    if (day_w > 0.001 && n.y < -0.45 && h_rel > 4.2 && h_rel < 5.15) {
        let in_cross = 1.0 - lm_ss(13.5, 18.5, abs(p_uv.x));
        let pend_pool = 0.65 + 0.55 * pow(clamp(0.5 + 0.5 * cos(p_uv.x * 0.8526) * cos(p_uv.y * 0.54), 0.0, 1.0), 1.6);
        rm_emit = rm_emit + (*s).albedo * vec3<f32>(0.52, 0.31, 0.105) * (in_cross * pend_pool * day_w) * ci_fill();
    }

    // Warm ~2700K architectural evening radiosity across 1F buff brick arches, crossing walls, vaulted
    // ceiling coffers AND inviting warm practical spill inside 1F open shop alcoves (`tile-accent`/`wood`)!
    if (lamps > 0.001) {
        let bay_mod = 0.72 + 0.28 * cos(p_uv.x * 0.8526);
        let arch_1f = (1.0 - lm_ss(4.2, 6.4, h_rel)) * lm_ss(0.10, 0.90, h_rel);
        let gallery_2f = lm_ss(5.4, 7.2, h_rel) * (1.0 - lm_ss(12.5, 14.5, h_rel));
        let vault_hi = lm_ss(12.8, 15.8, h_rel);
        let in_shop_bay = lm_ss(4.4, 5.8, abs(p_uv.y)) * (1.0 - lm_ss(3.8, 5.0, h_rel));
        let soffit_boost = select(1.0, 1.38, n.y < -0.35);
        let warm_str = (arch_1f * 0.74 + in_shop_bay * 0.42 + gallery_2f * 0.18 + vault_hi * 0.42) * bay_mod * soffit_boost;
        var spill = (*s).albedo * vec3<f32>(1.42, 0.72, 0.23) * (warm_str * lamps);
        if (SI_ON && in_shop_bay > 0.0) {
            // (`--shop-interiors`) the open shop alcoves take the same shade and cap
            let alcove = si_shade(spill, 0x46455252u, n, world, clamp(h_rel / 4.4, 0.0, 1.0));
            spill = mix(spill, alcove, in_shop_bay);
        }
        rm_emit = rm_emit + spill * ci_fill(); // the hall's own lamps light it
    }
}

fn lm_conservatory_surface(
    s: ptr<function, Surface>,
    m: Material,
    world: vec3<f32>,
    n: vec3<f32>,
    dpx: vec3<f32>,
    dpy: vec3<f32>,
    ft: vec3<f32>,
    fb: vec3<f32>,
    uv: vec2<f32>,
    du: vec2<f32>,
    dv: vec2<f32>,
) {
    let tag = m.rough_flatten;
    let floor_y = m.thin_absorption;
    if (tag > -1.5) {
        lm_conservatory_glass(s, world, n, ft, fb, uv, du, dv, floor_y, false);
        return;
    }
    if (tag > -2.5) {
        lm_victorian_woodwork(s, world, n, dpx, dpy, ft, fb, uv, du, dv, floor_y, tag < -2.1);
        return;
    }
    if (tag > -3.5) {
        lm_carved_limestone(s, world, n, dpx, dpy, ft, fb, uv, du, dv, floor_y);
        return;
    }
    if (tag > -4.5) {
        // Kiosk multi-material dispatch (-4.0): white Victorian woodwork, standing-seam dark slate roof, or glossy dark glass.
        let fp = max(length(du), length(dv));
        let lum = dot((*s).albedo, vec3<f32>(0.2126, 0.7152, 0.0722));
        if (lum > 0.35) {
            lm_victorian_woodwork(s, world, n, dpx, dpy, ft, fb, uv, du, dv, floor_y, false);
        } else if (abs(n.y) > 0.35) {
            // Standing-seam dark weathered charcoal-slate sheet-metal canopy with crisp seam rib bump.
            let near_r = 1.0 - lm_ss(0.03, 0.22, fp);
            let seam = (1.0 - lm_ss(0.0, 0.032, lm_line(uv.x, 0.44))) * near_r;
            let patina = lm_noise(world * 3.8);
            (*s).albedo = (*s).albedo * (1.0 + 0.09 * patina - 0.18 * seam);
            (*s).rough = clamp(0.48 + 0.09 * patina + 0.06 * seam, 0.34, 0.68);
            (*s).ao = clamp((*s).ao * (1.0 - 0.16 * seam), 0.25, 1.0);
            (*s).metal = 0.22;
            if (near_r > 0.01) {
                let sx = (1.0 - lm_ss(0.0, 0.032, lm_line(uv.x + du.x, 0.44))) * near_r;
                let sy = (1.0 - lm_ss(0.0, 0.032, lm_line(uv.x + dv.x, 0.44))) * near_r;
                (*s).n = lm_bump(n, dpx, dpy, 0.012 * seam, 0.012 * sx, 0.012 * sy);
            }
// sf:AAA_BUILDINGS+
            aaa_bldg_on = true;
            aaa_glass_cov = 0.0;
// sf:end
        } else {
            lm_conservatory_glass(s, world, n, ft, fb, uv, du, dv, floor_y, true);
        }
        return;
    }
    if (tag > -5.5) {
        lm_conservatory_floor(s, world, n, dpx, dpy, ft, fb, uv, du, dv);
        return;
    }
    if (tag > -6.5) {
        lm_conservatory_water(s, world, n, dpx, dpy);
        return;
    }
    if (tag > -7.5) {
        lm_conservatory_botanical(s, world, n, dpx, dpy, ft, fb, uv, du, dv);
        return;
    }
    if (tag > -8.5) {
        lm_oak_vertical(s, world, n, dpx, dpy, ft, fb, uv, du, dv, floor_y);
        return;
    }
    if (tag > -9.5) {
        lm_timber_plank(s, world, n, dpx, dpy, ft, fb, uv, du, dv, floor_y);
        return;
    }
    if (tag > -10.5) {
        lm_lime_plaster(s, world, n, dpx, dpy, ft, fb, uv, du, dv, floor_y);
        return;
    }
    if (tag > -11.5) {
        lm_cedar_shingle(s, world, n, dpx, dpy, ft, fb, uv, du, dv, floor_y);
        return;
    }
    if (tag > -12.5) {
        lm_forged_iron(s, world, n, dpx, dpy, ft, fb, uv, du, dv);
        return;
    }
    if (tag > -13.5) {
        lm_basalt_rockery(s, world, n, dpx, dpy, ft, fb, uv, du, dv);
        return;
    }
    if (tag > -14.5) {
        lm_terracotta(s, world, n, dpx, dpy, uv, du, dv);
        return;
    }
    if (tag > -15.5) {
        lm_redwood_bench(s, world, n, dpx, dpy, ft, fb, uv, du, dv);
        return;
    }
    if (tag > -16.5) {
        lm_park_concrete(s, world, n, dpx, dpy, ft, fb, uv, du, dv, floor_y);
        return;
    }
    if (tag > -17.5) {
        lm_aged_brick(s, world, n, dpx, dpy, ft, fb, uv, du, dv, floor_y);
        return;
    }
    if (tag > -18.5) {
        lm_sail_canvas(s, world, n, dpx, dpy, uv, du, dv);
        return;
    }
    if (tag > LM_PARK_BRIDGE_RUSTIC - 0.5) {
        lm_bridge_rustic(s, m, world, n, dpx, dpy, ft, fb, floor_y);
        return;
    }
    if (tag > LM_PARK_BRIDGE_ROMAN - 0.5) {
        lm_bridge_roman(s, m, world, n, dpx, dpy, ft, fb, uv, du, dv, floor_y);
        return;
    }
    if (tag > LM_PARK_BRIDGE_COBBLE - 0.5) {
        lm_bridge_cobble(s, m, world, n, dpx, dpy, ft, fb, floor_y);
        return;
    }
    if (tag > LM_PARK_BRIDGE_BRICK - 0.5) {
        lm_bridge_brick(s, m, world, n, dpx, dpy, ft, fb, uv, du, dv, floor_y);
        return;
    }
    if (abs(tag - LM_FERRY_CONCRETE_FLOOR) < 0.45) {
        lm_ferry_concrete_floor(s, m, world, n, dpx, dpy);
        return;
    }
    if (abs(tag - LM_FERRY_MOSAIC_FLOOR) < 0.45) {
        lm_ferry_mosaic_floor(s, m, world, n, dpx, dpy);
        return;
    }
    if (abs(tag - LM_FERRY_PENDANT_OPAL) < 0.45) {
        lm_ferry_pendant_opal(s, m, world, n);
        return;
    }
    if (abs(tag - LM_FERRY_INTERIOR_WARM) < 0.45) {
        lm_ferry_interior_warm(s, m, world, n);
        return;
    }
    if (LM_SHOP_ON && tag < LM_SHOPFRONT + 0.5) {
        lm_shopfront(s, m, world, n, dpx, dpy);
        return;
    }
    if (tag > LM_FERRY_CLOCK_DIAL - 0.5) {
        // Ferry Building 22-ft clock dials & flagstaff (`LM_FERRY_CLOCK_DIAL`): crisp painted-white face by day,
        // even full-face backlit frosted white-ivory milk-glass glow on the four vertical dials at dusk/night.
        let fine = lm_noise(world * 3.5) * 0.03;
        (*s).albedo = (*s).albedo * (1.0 + fine);
        (*s).rough = 0.68;
        (*s).metal = 0.0;
        let lamps = skyu.night.x;
        if (lamps > 0.001 && abs(n.y) < 0.35 && world.y < floor_y) {
            rm_emit = rm_emit + vec3<f32>(2.35, 2.18, 1.82) * lamps * src_on();
        }
        return;
    }
    // Ferry Building nave roof monitor clerestory & wing 2F arched windows (`LM_FERRY_CLERESTORY`):
    // smooth reflective architectural glazing by day, subtle warm reflective interior ambience at
    // dusk/night (`Y ~ 48-70`, while the 3 central pavilion arches use transparent `pavilion-glass:clear-glass`).
    (*s).rough = 0.08;
    (*s).metal = 0.0;
    (*s).env = 0;
    let lamps_cl = skyu.night.x;
    if (lamps_cl > 0.001) {
        let is_vert = 1.0 - lm_ss(0.25, 0.55, abs(n.y));
        var vert_glow = vec3<f32>(0.94, 0.62, 0.26);
        if (WL_ON) {
            // (`--window-rule`) each arch its own: a few dark, the rest uneven and warm
            let arch = i32(floor(wl_along(world, n) / 5.0));
            let h = wl_h(0x46455252u, arch, 313u);
            let lamp = mix(vec3<f32>(1.0, 0.56, 0.24), vec3<f32>(1.0, 0.76, 0.50), wl_h(0x46455252u, arch, 314u));
            vert_glow = lamp * (select(0.1, mix(0.3, 0.95, wl_h(0x46455252u, arch, 315u)), h > 0.2) * WL_LEVEL);
        }
        let roof_glow = vec3<f32>(0.34, 0.25, 0.14);
        rm_emit = rm_emit + mix(roof_glow * ci_fill(), vert_glow * src_on(), is_vert) * lamps_cl;
    }
}

// (`--landmark-trim`, look.rs `landmark_class_source`) the landmark class (which folds
// `SF_AAA_DETAIL`) still draws the precast trim and roofs below as the one shader does.
const SF_LANDMARK_TRIM: bool = false;

// A zero bay is the skyline builder's tag for unpanelled precast.
// The landmark pipeline can compile out the detail lobes independently
// of the building family. A missing detail pass must not create joints.
// sf:CONTINUOUS_SURFACES+
const LM_CONTINUOUS_TRIM: bool = true;
// sf:end
// sf:CONTINUOUS_SURFACES-
const LM_CONTINUOUS_TRIM: bool = false;
// sf:end

fn lm_plain_precast(s: ptr<function, Surface>, local: vec3<f32>) {
    let tone = lm_noise(local / LM_PC_PATCH_M) * (LM_PC_PATCH_TONE * 0.65);
    (*s).albedo = (*s).albedo * (1.0 + tone);
    (*s).rough = clamp((*s).rough + tone * (LM_PC_ROUGH_SPREAD / max(1e-3, LM_PC_PATCH_TONE)), 0.4, 0.95);
}

fn lm_building_surface(s: ptr<function, Surface>, m: Material, kind: u32, world: vec3<f32>, n: vec3<f32>, dpx: vec3<f32>, dpy: vec3<f32>) {
    let local = world - vec3<f32>(m.params.z, 0.0, m.params.w);
    let fr = fa_frame(n);
    let uv = vec2<f32>(dot(world, fr.t), dot(world, fr.b));
    let du = vec2<f32>(dot(dpx, fr.t), dot(dpx, fr.b));
    let dv = vec2<f32>(dot(dpy, fr.t), dot(dpy, fr.b));
    let vertical = clamp(1.0 - abs(n.y), 0.0, 1.0);
    if (kind == 4u) {
        if (m.rough_flatten < -0.5) {
            lm_conservatory_surface(s, m, world, n, dpx, dpy, fr.t, fr.b, uv, du, dv);
            return;
        }
// sf:AAA_BUILDINGS-
        if (m.rough_flatten < 0.05) {
            // Contract with skyline.rs: `precast` with `bayM=0, storeyM=0` denotes landmark masonry
            // trim, corner piers, cornices & roofs (never clamp bayM to 0.1 m V-grooves).
            lm_plain_precast(s, local);
        } else {
            let cellm = vec2<f32>(max(m.rough_flatten, 0.1), max(m.thin_absorption, 0.1));
            let cell = floor(uv / cellm);
            let panel_tone = lm_noise(vec3<f32>(cell.x * 0.71, cell.y * 0.53, 0.3)) * LM_PC_PATCH_TONE;
            let drip = pow(1.0 - fract(uv.y / cellm.y), 6.0) * LM_PC_STREAK_TONE * vertical;
            let tone = lm_noise(local / LM_PC_PATCH_M) * LM_PC_PATCH_TONE;
            (*s).albedo = (*s).albedo * (1.0 + panel_tone + tone - drip);
            (*s).rough = clamp((*s).rough + tone * (LM_PC_ROUGH_SPREAD / max(1e-3, LM_PC_PATCH_TONE)), 0.4, 0.95);
            let footprint = ((abs(du.x) + abs(dv.x)) + (abs(du.y) + abs(dv.y))) * 0.5;
            if (LM_V3) {
                // the panels' chamfered joints (a 40 mm V-groove, its sealant and
                // the groove's own shadow reading about half the panel's tone,
                // INFERRED), box-filtered over the pixel so a far wall takes their share.
                let fu = max(abs(du.x) + abs(dv.x), 1e-4) / cellm.x;
                let fv = max(abs(du.y) + abs(dv.y), 1e-4) / cellm.y;
                let ju = 1.0 - mix(lm_pulse(uv.x / cellm.x, fu, 1.0 - 0.04 / cellm.x), 1.0 - 0.04 / cellm.x, lm_ss(0.5, 1.0, fu));
                let jv = 1.0 - mix(lm_pulse(uv.y / cellm.y, fv, 1.0 - 0.04 / cellm.y), 1.0 - 0.04 / cellm.y, lm_ss(0.5, 1.0, fv));
                let joint = clamp(ju + jv - ju * jv, 0.0, 1.0) * vertical;
                (*s).albedo = (*s).albedo * (1.0 - 0.5 * joint);
            }
            let fj = lm_fade(footprint, cellm.x);
            if (fj > 0.0) {
                let h0 = lm_precast_height(uv, cellm);
                let hx = lm_precast_height(uv + du, cellm);
                let hy = lm_precast_height(uv + dv, cellm);
                (*s).n = lm_bump(n, dpx, dpy, h0 * fj, hx * fj, hy * fj);
            }
        }
// sf:end
// sf:AAA_BUILDINGS+
        let lm_seed = vec2<f32>(m.params.z * 0.0131, m.params.w * 0.0173);
        let is_trim_or_roof = m.rough_flatten < 0.05;
        let trim_detail = SF_AAA_DETAIL || SF_LANDMARK_TRIM;
        if (trim_detail && n.y > 0.35) {
            lm_aaa_roof(s, world, n, dpx, dpy, lm_seed);
        } else if (trim_detail && is_trim_or_roof) {
            // Contract with skyline.rs: `precast` with `bayM=0, storeyM=0` denotes landmark masonry
            // trim, cornices, entablatures & pier walls (skip the 40 mm tower V-groove grid).
            lm_aaa_masonry(s, world, n, dpx, dpy, lm_seed, 4.2, true);
            aaa_bldg_on = true;
            aaa_glass_cov = 0.0;
        } else if (LM_CONTINUOUS_TRIM && is_trim_or_roof) {
            lm_plain_precast(s, local);
            // Keep the same lighting classification as the panel branch.
            aaa_bldg_on = true;
            aaa_glass_cov = 0.0;
        } else {
            let cellm = vec2<f32>(max(m.rough_flatten, 0.1), max(m.thin_absorption, 0.1));
            let cell = floor(uv / cellm);
            let panel_tone = lm_noise(vec3<f32>(cell.x * 0.71, cell.y * 0.53, 0.3)) * LM_PC_PATCH_TONE;
            let drip = pow(1.0 - fract(uv.y / cellm.y), 6.0) * LM_PC_STREAK_TONE * vertical;
            let tone = lm_noise(local / LM_PC_PATCH_M) * LM_PC_PATCH_TONE;
            (*s).albedo = (*s).albedo * (1.0 + panel_tone + tone - drip);
            (*s).rough = clamp((*s).rough + tone * (LM_PC_ROUGH_SPREAD / max(1e-3, LM_PC_PATCH_TONE)), 0.4, 0.95);
            let footprint = ((abs(du.x) + abs(dv.x)) + (abs(du.y) + abs(dv.y))) * 0.5;
            if (LM_V3) {
                let fu = max(abs(du.x) + abs(dv.x), 1e-4) / cellm.x;
                let fv = max(abs(du.y) + abs(dv.y), 1e-4) / cellm.y;
                let ju = 1.0 - mix(lm_pulse(uv.x / cellm.x, fu, 1.0 - 0.04 / cellm.x), 1.0 - 0.04 / cellm.x, lm_ss(0.5, 1.0, fu));
                let jv = 1.0 - mix(lm_pulse(uv.y / cellm.y, fv, 1.0 - 0.04 / cellm.y), 1.0 - 0.04 / cellm.y, lm_ss(0.5, 1.0, fv));
                let joint = clamp(ju + jv - ju * jv, 0.0, 1.0) * vertical;
                (*s).albedo = (*s).albedo * (1.0 - 0.5 * joint);
            }
            let fj = lm_fade(footprint, cellm.x);
            if (fj > 0.0) {
                let h0 = lm_precast_height(uv, cellm);
                let hx = lm_precast_height(uv + du, cellm);
                let hy = lm_precast_height(uv + dv, cellm);
                (*s).n = lm_bump(n, dpx, dpy, h0 * fj, hx * fj, hy * fj);
            }
            if (SF_AAA_DETAIL) {
                let fine_g = lm_noise(world * 4.5 + vec3<f32>(lm_seed, 3.1)) * (1.0 - lm_ss(0.02, 0.14, footprint));
                (*s).albedo = (*s).albedo * (1.0 + fine_g * 0.045);
            }
            aaa_bldg_on = true;
            aaa_glass_cov = 0.0;
        }
// sf:end
    } else if (kind == 5u) {
        let x = uv.x / LM_FC_MODULE_M;
        let fw = max(abs(du.x) + abs(dv.x), 1e-4 * LM_FC_MODULE_M) / LM_FC_MODULE_M;
        let filtered = (lm_fin_integral(x + fw * 0.5) - lm_fin_integral(x - fw * 0.5)) / fw;
        let fin = select(0.0, clamp(filtered, 0.0, 1.0), abs(n.y) < 0.5);
// sf:AAA_BUILDINGS-
        (*s).albedo = mix((*s).albedo, vec3<f32>(LM_FC_FIN_R, LM_FC_FIN_G, LM_FC_FIN_B), fin);
        (*s).rough = mix(LM_FC_GLASS_ROUGH, LM_FC_FIN_ROUGH, fin);
        (*s).metal = mix(LM_FC_GLASS_METAL, 0.0, fin);
// sf:end
// sf:AAA_BUILDINGS+
        if (SF_AAA_BRDF && abs(n.y) < 0.5) {
            // Fin curtain wall (e.g. Salesforce Tower): optically crisp mirror glass (`0.016-0.042`)
            // with distinct pane-by-pane fabrication bow/tilt faceting (`±1.5 deg`), layered interior
            // floor slabs/blinds behind deep dark glass, and bright anodized metallic aluminum fins.
            let base_c = (*s).albedo;
            let g_lum = max(dot(base_c, vec3<f32>(0.2126, 0.7152, 0.0722)), 1e-3);
            let g_hue = mix(vec3<f32>(1.0), clamp(base_c / g_lum, vec3<f32>(0.72), vec3<f32>(1.26)), 0.58);
            let raw_f0 = mix(vec3<f32>(0.06), base_c, LM_FC_GLASS_METAL);
            let seed_fc = vec2<f32>(m.params.z * 0.0131, m.params.w * 0.0173);
            let fy_fc = max(abs(du.y) + abs(dv.y), 1e-3) / 4.1;
            let c_near = floor(vec2<f32>(x, world.y / 4.1));
            let near_w = 1.0 - lm_ss(0.40, 1.35, max(fw, fy_fc));
            let jn = (vec2<f32>(st_hash(c_near * vec2<f32>(1.37, 2.11) + seed_fc), st_hash(c_near * vec2<f32>(2.71, 1.13) + seed_fc + 4.1)) * 2.0 - 1.0) * (0.028 * near_w);
            let wave_p = vec2<f32>(x * 0.24 + seed_fc.x * 5.0, world.y * 0.085);
            let jm = (vec2<f32>(st_noise(wave_p), st_noise(wave_p + vec2<f32>(7.3, 3.1))) * 2.0 - 1.0) * 0.011;
            let jt = jn + jm;
            let gn_fc = normalize((*s).n + fr.t * jt.x + vec3<f32>(0.0, jt.y + 0.044, 0.0));
            let batch_v = (st_noise(wave_p * 1.4 + vec2<f32>(2.1, 5.9)) * 2.0 - 1.0) * 0.10;
            let suite_v = st_hash(vec2<f32>(floor(world.y / 12.3) * 1.71, 5.3) + seed_fc);
            // Layered interior floor slab shadow & varied-height blinds visible inside crisp glass.
            let view_fc = normalize(frame.cam_pos.xyz - world);
            let vn_fc = max(dot(view_fc.xz, normalize(n.xz + vec2<f32>(1e-5, 0.0))), 0.14);
            let vy_int = fract((world.y / 4.1) + clamp(view_fc.y / vn_fc * 0.20, -0.35, 0.35));
            let slab_dark = 1.0 - 0.78 * (1.0 - lm_ss(0.06, 0.14, vy_int) * lm_ss(0.94, 0.84, vy_int)) * near_w;
            let blind_h = mix(0.25, 0.65, st_hash(c_near * vec2<f32>(0.33, 1.91) + seed_fc + 7.1));
            let blind_on = step(0.54, st_hash(c_near * vec2<f32>(0.25, 1.43) + seed_fc + 2.3)) * step(1.0 - blind_h, vy_int) * near_w;
            let room_fc = mix(base_c * (1.0 - LM_FC_GLASS_METAL) * mix(0.08, 0.22, suite_v) * slab_dark, vec3<f32>(0.24, 0.25, 0.26), blind_on * 0.42);
            (*s).albedo = vec3<f32>(LM_FC_FIN_R, LM_FC_FIN_G, LM_FC_FIN_B) * (0.94 + 0.08 * suite_v);
            (*s).rough = 0.22;
            (*s).metal = 0.76;
            aaa_bldg_on = true;
            aaa_glass_cov = 1.0 - fin;
            aaa_glass_rough = clamp(mix(0.016, 0.042, lm_ss(0.35, 1.6, fy_fc)), 0.015, 0.048);
            aaa_glass_f0 = clamp(max(raw_f0 * 1.68, vec3<f32>(0.31) * g_hue) * (1.0 + batch_v), vec3<f32>(0.18), vec3<f32>(0.46));
            aaa_glass_n = gn_fc;
            aaa_glass_room = room_fc;
            if (SF_GLASS_RT) {
                lm_glaze = max(lm_glaze, 1.0 - fin);
            }
        } else {
            (*s).albedo = mix((*s).albedo, vec3<f32>(LM_FC_FIN_R, LM_FC_FIN_G, LM_FC_FIN_B), fin);
            (*s).rough = mix(LM_FC_GLASS_ROUGH, LM_FC_FIN_ROUGH, fin);
            (*s).metal = mix(LM_FC_GLASS_METAL, 0.0, fin);
            if (SF_AAA_DETAIL && n.y > 0.35) {
                lm_aaa_roof(s, world, n, dpx, dpy, vec2<f32>(m.params.z * 0.0131, m.params.w * 0.0173));
            } else {
                aaa_bldg_on = true;
                aaa_glass_cov = 0.0;
            }
        }
// sf:end
    } else if (kind == 6u) {
        let c = (*s).albedo;
        let warmth = (c.x - c.z) / max(c.x, 1e-3);
        let gilt = lm_ss(LM_GC_WARM_FROM, LM_GC_WARM_TO, warmth);
        let tone = lm_noise(local / LM_GC_PATCH_M) * LM_GC_PATCH_TONE * (1.0 - gilt);
        (*s).albedo = (*s).albedo * (1.0 + tone);
        let gilt_scale = LM_GC_GILT_ROUGH / max(1e-3, m.params.x);
        (*s).rough = clamp((*s).rough * mix(1.0, gilt_scale, gilt), 0.05, 1.0);
        (*s).metal = mix((*s).metal, LM_GC_GILT_METAL, gilt);
        if (LM_V4) {
            // gold leaf a metal (eo-landmarks towers3.rs GILT4_*: its albedo gold's F0, its roughness).
            (*s).rough = mix((*s).rough, LM_GILT4_ROUGH, gilt);
            (*s).metal = mix((*s).metal, 1.0, gilt);
        }
    }
}

// ---- the authored facade (surface kind 7; eo-landmarks skyline.rs styles,
// LM_FACADES: three rows a style, the index in `rough_flatten`, the storey
// origin in `thin_absorption`) ----
//
// A window grid of `moduleM` x `storeyM`, the glazing `glazeX` x `glazeY` of
// each cell, box-filtered over the pixel's footprint (the exact integral of
// the periodic pulse, so a far wall takes the glass's share of its tone with
// no moire). The glass is a coated pane drawn as a near-mirror of its tint
// (metalness 0.85, its roughness): in the painted facades' environment class
// that reflects about a fifth of the sky, a coated curtain wall's visible
// reflectance. At night a window is lit as the far boxes' are
// (sky_far_windows: the city's occupancy, warm or cool, the same luminance),
// times the style's `nightLit`. The `screen` pattern is an open lattice over a
// dark interior; `led` the Salesforce crown's light sculpture.

// The integral of a unit-period pulse of width `duty` centred in each period.
fn lm_pulse_int(t: f32, duty: f32) -> f32 {
    return floor(t) * duty + clamp(fract(t) - 0.5 * (1.0 - duty), 0.0, duty);
}

// The share of [x - w/2, x + w/2] (periods) that lies in the pulses.
fn lm_pulse(x: f32, w: f32, duty: f32) -> f32 {
    let ww = max(w, 1e-3);
    return clamp((lm_pulse_int(x + 0.5 * ww, duty) - lm_pulse_int(x - 0.5 * ww, duty)) / ww, 0.0, 1.0);
}

// Day for Night (Jim Campbell, 2018): low-resolution moving figures on the
// top six of the crown's nine storeys, a colour wash on the three below.
// Luminance INFERRED: 14 cd/m2 at a figure's brightest, 2 between, the wash
// 4 cd/m2 (an LED field behind a perforated screen, read against the lit
// windows' 8 cd/m2).
// INFERRED: an office floor's lighting zone (a bay of the ceiling grid), 6 m.
// Skyline curtain-wall panes (lm_authored3/4): each module x storey cell's random tilt and the
// smooth wave over the wall, radians. Off: at least 0.8-1.26 degree a pane (and 0.23-0.57 of
// wave), so the per-pixel traced mirror broke a tower's picture into pane-sized pieces (60 % of
// Millennium Tower's joints showed a different piece on each side).
// sf:!WINDOW_GLASS&!PANE_GRID+
const LM_PANE_TILT_LO: f32 = 0.014;
const LM_PANE_TILT_HI: f32 = 0.022;
const LM_PANE_WAVE_LO: f32 = 0.004;
const LM_PANE_WAVE_HI: f32 = 0.010;
const LM_PANE_DATA_TILT: bool = true;
// sf:end
// sf:WINDOW_GLASS|PANE_GRID+
// (`--window-glass`, `--pane-grid`) set as kit glazing is (look_common.wgsl `GLASS_PANE_TILT`): a pane within
// ~0.13 degree of its neighbours' plane and a ~0.06 degree roller wave, whatever the facade's
// data jitter, so a tower reflects its street as one picture broken at the joints.
const LM_PANE_TILT_LO: f32 = GLASS_PANE_TILT;
const LM_PANE_TILT_HI: f32 = GLASS_PANE_TILT;
const LM_PANE_WAVE_LO: f32 = GLASS_WAVE_SLOPE;
const LM_PANE_WAVE_HI: f32 = GLASS_WAVE_SLOPE;
const LM_PANE_DATA_TILT: bool = false;
// sf:end
const LM_ZONE_M: f32 = 6.0;

// The crown's height over the top floor: 'the top 150 feet (46 m) above the
// 61st floor' (Wikipedia, Salesforce Tower).
const LM_LED_CROWN_M: f32 = 45.72;

// (`--true-sources`) the weight of a term that added light no source gives: a fill from the
// sun and sky that nothing checks reaches the point, or a painted glow. 0 under the switch.
fn ci_fill() -> f32 {
    return select(1.0, 0.0, TRUE_SOURCES);
}

fn lm_crown_led(u_m: f32, y_rel: f32, crown_m: f32) -> vec3<f32> {
    let px = floor(vec2<f32>(u_m, y_rel) / 1.2);
    let top = lm_ss(crown_m * 0.33 - 0.6, crown_m * 0.33 + 0.6, y_rel);
    let figure = lm_ss(0.18, 0.52, lm_noise(vec3<f32>(px.x * 0.13, px.y * 0.09, 3.7)))
        * (0.55 + 0.45 * lm_ss(-0.2, 0.4, lm_noise(vec3<f32>(px.x * 0.5, px.y * 0.5, 9.1))));
    let white = vec3<f32>(0.93, 0.96, 1.0) * (2.0 + 12.0 * figure);
    let wash = vec3<f32>(0.42, 0.55, 1.0) * 4.0;
    return mix(wash, white, top) * src_on();
}

// (`--window-rule`) a landmark tower's glazing by the one rule (rooms.wgsl `wl_far_light`);
// its building is told apart by where it stands (the style's `params`).
// (`--city-lights`) a glowing glass crown (`sf-crown-glow-glass`, its `nightLit` 0.85) falls
// off up each storey and stands between fins, not one flat slab
fn lm_crown_glow(world: vec3<f32>, n: vec3<f32>, night_lit: f32, v: f32, fv: f32, fx: f32) -> f32 {
    if (!CL_ON || night_lit < 0.8 || night_lit > 1.0) {
        return 1.0;
    }
    let fins = mix(wv_pulse(wl_along(world, n) / 1.5, 0.55, fx / 1.5), 0.55, smoothstep(0.6, 1.2, fx / 1.5)) / 0.55;
    return 0.6 * fins * mix(1.5, 0.3, mix(fract(v), 0.5, smoothstep(0.4, 1.0, fv)));
}

// (`--office-panes`) what a lit office window shows from the street: the view ray followed 5 m
// into the storey to its ceiling (strip lamps in rows 2.4 m apart), back wall or floor, a
// monitor or two, and a blind drawn to its own height; a factor of mean about 1 on the rule's
// light, gone to 1 as a pane's detail falls under a pixel. All sizes and levels INFERRED.
// `across`: metres along the pane; `up`: 0..1 up the glass of height `high`; `fp`: metres a pixel.
fn lm_office_pane(world: vec3<f32>, n: vec3<f32>, across: f32, up: f32, high: f32, fp: f32, key: vec2<f32>) -> vec3<f32> {
    let gone = lm_ss(0.2, 0.6, fp);
    if (gone >= 1.0) {
        return vec3<f32>(1.0);
    }
    let d = normalize(world - frame.cam_pos.xyz);
    let nh = normalize(n.xz + vec2<f32>(1e-5, 0.0));
    let dz = max(dot(d.xz, -nh), 0.08);
    let dx = dot(d.xz, vec2<f32>(-nh.y, nh.x));
    let py = 0.8 + up * high;
    let ceil_h = max(2.75, 0.85 + high);
    var t = 5.0 / dz;
    var hit = 0u;
    if (d.y > 0.0 && (ceil_h - py) / d.y < t) {
        t = (ceil_h - py) / d.y;
        hit = 2u;
    }
    if (d.y < 0.0 && py / -d.y < t) {
        t = py / -d.y;
        hit = 1u;
    }
    let x = across + dx * t;
    let y = py + d.y * t;
    let z = dz * t;
    var v = vec3<f32>(0.62);
    if (hit == 2u) {
        let row = wv_pulse(z / 2.4 + 0.4, 0.16, max(fp, 0.02) / 2.4);
        let run = wv_pulse(x / 1.5, 0.82, max(fp, 0.02) / 1.5);
        v = vec3<f32>(0.75 + 2.4 * row * run);
    } else if (hit == 1u) {
        v = vec3<f32>(0.22);
    } else {
        v = vec3<f32>(select(0.34, 0.66, y > 1.15) * mix(1.0, 0.75, lm_ss(1.8, 2.7, y)));
        let mx = fract(x / 1.8 + st_hash(key + 4.7)) * 1.8;
        if (st_hash(vec2<f32>(floor(x / 1.8), 3.1) + key) < 0.45 && mx < 0.55 && y > 0.9 && y < 1.3) {
            v = vec3<f32>(1.1, 1.5, 2.2);
        }
    }
    let drop = select(0.0, 0.12 + 0.68 * st_hash(key + 9.3), st_hash(key + 1.9) < 0.6);
    if (up > 1.0 - drop) {
        v = vec3<f32>(0.66, 0.6, 0.5) * (0.92 + 0.08 * sin(py * 90.0) * (1.0 - lm_ss(0.02, 0.05, fp)));
    }
    return mix(v / 0.8, vec3<f32>(1.0), gone);
}

fn lm_rule_light(m: Material, world: vec3<f32>, n: vec3<f32>, fx: f32, fy: f32) -> vec3<f32> {
    var group = bitcast<u32>(m.params.z) ^ (bitcast<u32>(m.params.w) * 2654435761u);
    if (!CL_ON) {
        return wl_far_light(group, n, world, true, fx, fy, look.rooms_env, look.rooms_work);
    }
    // (`--city-lights`) the facade's own module, storey and glass share, not the rule's grid;
    // its own draws by its storey origin and style
    let i = min(u32(round(max(m.rough_flatten, 0.0))), max(LM_FACADE_COUNT, 1u) - 1u) * LM_FACADE_ROWS;
    let r0 = LM_FACADES[i];
    group = group ^ (u32(abs(m.thin_absorption) * 37.0) + i * 2654435u);
    let module_m = max(r0.x, 0.5);
    let bay = module_m * max(1.0, round(2.2 / module_m));
    let front = WlFace(bay, clamp(r0.y, 2.8, 6.0), clamp(1.0 - r0.z, 0.12, 0.5), false);
    // (the caller's glass mask draws the piers itself while a module is over two pixels)
    // (`--one-window-rule`) storeys counted from the facade's own foot, as its glass is drawn
    let at = world - vec3<f32>(0.0, select(0.0, m.thin_absorption, OW_ON), 0.0);
    let rule = wl_far_light_of(group, n, at, true, fx, fy, look.rooms_env, look.rooms_work, front, smoothstep(0.4, 0.8, fx / module_m));
    if (!PN_ON) {
        return rule;
    }
    let tw = normalize(vec2<f32>(-n.z, n.x) + vec2<f32>(1e-5, 0.0));
    let u = dot(world.xz, tw) / module_m;
    let storey = max(r0.y, 0.05);
    let v = (world.y - m.thin_absorption) / storey;
    let gy = clamp(r0.w, 0.2, 1.0);
    return rule * lm_office_pane(world, n, fract(u) * module_m + floor(u) * module_m, clamp(fract(v) / gy, 0.0, 1.0), gy * storey, max(fx, fy), floor(vec2<f32>(u, v)) + m.params.zw * 0.013);
}

// The rule's light is a unit diffuser's share. With `--night-colors` it takes the far layer's 25 lux
// (hlod_draw.wgsl `hl_rule_night`), a style's own window luminance (`windowCd`, 3 cd/m2 for most) kept as a
// ratio, so a landmark tower stands as bright as the towers beside it.
fn lm_rule_unit(window_cd: f32) -> f32 {
    return select(max(window_cd, 0.1), 25.0 / LK_PI * clamp(window_cd / 3.0, 0.5, 1.8), skyu.fog2.z > 0.0);
}

fn lm_authored(s: ptr<function, Surface>, m: Material, world: vec3<f32>, n: vec3<f32>, dpx: vec3<f32>, dpy: vec3<f32>) {
    let i = min(u32(round(max(m.rough_flatten, 0.0))), max(LM_FACADE_COUNT, 1u) - 1u) * LM_FACADE_ROWS;
    let r0 = LM_FACADES[i];
    let r1 = LM_FACADES[i + 1u];
    let r2 = LM_FACADES[i + 2u];
    // walls only: a roof or a soffit keeps its own finish.
    let vertical = lm_ss(0.45, 0.25, abs(n.y));
    if (vertical <= 0.0) {
// sf:AAA_BUILDINGS+
        if (SF_AAA_DETAIL && n.y > 0.35) {
            lm_aaa_roof(s, world, n, dpx, dpy, vec2<f32>(m.params.z * 0.0131, m.params.w * 0.0173));
        }
// sf:end
        return;
    }
    let t = normalize(vec2<f32>(-n.z, n.x) + vec2<f32>(1e-5, 0.0));
    let module_m = max(r0.x, 0.05);
    let storey_m = max(r0.y, 0.05);
    let u = dot(world.xz, t) / module_m;
    let v = (world.y - m.thin_absorption) / storey_m;
    let fu = (abs(dot(dpx.xz, t)) + abs(dot(dpy.xz, t))) / module_m;
    let fv = (abs(dpx.y) + abs(dpy.y)) / storey_m;
    // The frame (fins, sunshades, reveals) stands `frame depth` proud of the
    // glass: seen at an angle it hides depth x tan(angle) of each pane.
    let view = normalize(frame.cam_pos.xyz - world);
    let nh = normalize(n.xz + vec2<f32>(1e-5, 0.0));
    let vn = max(dot(view.xz, nh), 0.08);
    let gx = max(r0.z - r2.w * abs(dot(view.xz, t)) / vn / module_m, 0.0);
    let gy = max(r0.w - r2.w * abs(view.y) / vn / storey_m, 0.0);
    let glass = lm_pulse(u, fu, gx) * lm_pulse(v, fv, gy) * vertical;
    (*s).albedo = mix((*s).albedo, r1.xyz, glass);
    (*s).rough = mix((*s).rough, r1.w, glass);
    if (r2.x < 0.5) {
        (*s).metal = mix((*s).metal, 0.85, glass);
    }
    let dusk = look.rooms_env.x;
    if (dusk <= 0.0 || !sky_on(skyu.flags.x, SKY_LIGHTS) || frame.copy_step.z > 0.5) {
        return;
    }
    let level = skyu.bloom_w2.z * dusk;
    if (r2.z > 0.5) {
        rm_emit = rm_emit + lm_crown_led(u * module_m, world.y - m.thin_absorption, LM_LED_CROWN_M) * level * vertical;
    }
    if (r2.y > 0.0) {
        // An office's lighting zone: whole modules at least LM_ZONE_M wide, a storey high.
        let zone = max(1.0, ceil(LM_ZONE_M / module_m));
        let cell = floor(vec2<f32>(u / zone, v));
        let seed = vec2<f32>(m.params.z * 0.0131, m.params.w * 0.0173);
        let occ = clamp(look.rooms_env.y * r2.y, 0.0, 1.0);
        // Floors light together: each floor's own share about the occupancy (mean kept), then its zones.
        let floor_share = clamp(occ * (0.35 + 1.3 * st_hash(vec2<f32>(cell.y * 3.17, 7.9) + seed)), 0.0, 1.0);
        let lit = step(st_hash(cell * vec2<f32>(1.37, 2.11) + seed), floor_share) * (0.6 + 0.8 * st_hash(cell + 5.1 + seed));
        let cool = step(1.0 - look.rooms_env.w, st_hash(cell + 17.3 + seed));
        let col = select(vec3<f32>(1.0, 0.62, 0.34), vec3<f32>(0.86, 0.93, 1.0), cool > 0.5);
        let a_lm0 = lm_ss(0.25, 0.6, max(fu / zone, fv));
        let k = mix(lit, occ, a_lm0);
        var pane_mod0 = 1.0;
        if (SF_PHOTOREAL) {
            let u_p0 = clamp((fract(u) - 0.5 * (1.0 - gx)) / max(gx, 0.15), 0.0, 1.0);
            let v_p0 = clamp((fract(v) - 0.5 * (1.0 - gy)) / max(gy, 0.15), 0.0, 1.0);
            let cg0 = (0.50 + 0.64 * lm_ss(0.08, 0.88, v_p0)) * (1.0 - 0.18 * lm_ss(0.88, 1.0, v_p0));
            let bd0 = select(0.0, mix(0.24, 0.72, st_hash(cell + 31.3 + seed)), st_hash(cell + 37.7 + seed) < 0.48);
            let ib0 = lm_ss(1.0 - bd0 - 0.04, 1.0 - bd0 + 0.04, v_p0) * step(0.05, bd0);
            let vb0 = mix(0.74, 1.0, lm_ss(0.0, 0.16, min(u_p0, 1.0 - u_p0)));
            let vs0 = 0.85 + 0.15 * sin((u_p0 * 7.0 + st_hash(cell + 43.1 + seed) * 3.14) * 6.2831853);
            pane_mod0 = mix(1.0, clamp(mix(cg0 * vb0, cg0 * 0.46 * vs0, ib0), 0.24, 1.24), 1.0 - a_lm0);
        }
        // The far boxes' window luminance: 25 lux on a diffuser (sky_far_windows).
        if (WL_ON) {
            let fw = abs(dpx) + abs(dpy);
            rm_emit = rm_emit + lm_rule_light(m, world, n, length(fw.xz), fw.y) * glass * level * 25.0 / LK_PI;
        } else {
            rm_emit = rm_emit + col * (k * pane_mod0) * glass * level * 25.0 / LK_PI * src_on();
        }
    }
}

// A floodlit landmark material at night (LM_F_FLOOD): `base.x` lux at the lit
// band's foot (`base.y`, world y), falling to a quarter of it at its head
// (`base.z`: the beams spread with height), on the walls (ground-mounted
// floodlights aim up: a third on faces turned up, none on faces turned
// down); the lit surface's diffuse radiance, E x albedo / pi, in the
// floodlights' colour, in the night lighting's units (lamp_k a lux).
fn lm_flood(s: ptr<function, Surface>, m: Material, world: vec3<f32>, n: vec3<f32>) {
    // (`--true-sources`) a band of light with no fitting anywhere: no flood
    if (TRUE_SOURCES || (m.flags & LM_F_FLOOD) == 0u) {
        return;
    }
    let dusk = look.rooms_env.x;
    if (dusk <= 0.0 || !sky_on(skyu.flags.x, SKY_LIGHTS) || frame.copy_step.z > 0.5) {
        return;
    }
    let y0 = m.base.y;
    let y1 = max(m.base.z, y0 + 1.0);
    let t = clamp((world.y - y0) / (y1 - y0), 0.0, 1.0);
    let band = lm_ss(y1 + 2.0, y1 - 1.0, world.y) * lm_ss(y0 - 1.0, y0 + 0.5, world.y);
    let facing = clamp(1.0 - abs(n.y), 0.0, 1.0) + max(n.y, 0.0) * 0.35;
    let e = m.base.x * mix(1.0, 0.25, pow(t, 0.7)) * band * facing;
    rm_emit = rm_emit + (*s).albedo * (1.0 - 0.6 * (*s).metal) * LM_TOWER_FLOOD_RGB * e * skyu.bloom_w2.z * dusk * src_on() / LK_PI;
}


// ---- the third pass (LM_V3; eo-app --no-towers3 draws the previous above) ----
//
// `lm_authored3`: the authored facade as `lm_authored` with
//  * the window grid's box filter faded to its mean once a period is under
//    two pixels (past Nyquist a box filter's ringing is the stripe moire);
//  * the glass a dielectric pane of the style's visible reflectance over a
//    dark room (skyline.rs `pane_albedo_metal`: albedo and metalness that
//    give F0 = the reflectance, diffuse = the room), drawn in the glazing's
//    environment class (look_light `lm_glaze`), each pane tilted by up to the
//    style's set-out angle (a curtain wall's broken reflections), the tilt
//    turning into roughness where panes fall under a pixel;
//  * at night, office bays (`bayModules` modules a storey) lit by floor and
//    by tenant run (floors cluster: some dark, some mostly lit, the mean the
//    occupancy x `nightLit`), each at a lit window's luminance (`windowCd`,
//    under the night exposure's clip) times a per-bay dimming;
//  * the crown's sculpture as a blue colour wash over the whole crown and
//    moving low-resolution figures over its top six storeys, seen through
//    the screen's openings (the members lit a third as much by the field behind).

const LM_CROWN_LED_PITCH_M: f32 = 1.6;

fn lm_led3(u_m: f32, y_rel: f32, crown_m: f32, open: f32, fp: f32) -> vec3<f32> {
    let t = skyu.wet.w;
    let p = vec2<f32>(u_m, y_rel) / LM_CROWN_LED_PITCH_M;
    // the figures: soft blobs drifting sideways and fading (Day for Night's walkers, INFERRED motion).
    let f0 = lm_noise(vec3<f32>(p.x * 0.11 - t * 0.09, p.y * 0.07, t * 0.05 + 3.7));
    let f1 = lm_noise(vec3<f32>(floor(p.x) * 0.31 + t * 0.13, floor(p.y) * 0.23, 9.1));
    // (`--night-steady`) a dot's own flicker and the figures go to their mean from far off.
    let still = select(0.0, lm_ss(0.4, 1.4, fp), NS_ON);
    let dot_own = mix(f1, 0.5, still);
    let figure = mix(lm_ss(0.15, 0.55, f0) * (0.7 + 0.3 * f1), 0.15, still);
    let upper = lm_ss(crown_m * 0.33 - 1.5, crown_m * 0.33 + 1.5, y_rel);
    let wash = vec3<f32>(0.32, 0.5, 1.0) / dot(vec3<f32>(0.32, 0.5, 1.0), vec3<f32>(0.2126, 0.7152, 0.0722));
    let white = vec3<f32>(0.9, 0.95, 1.0);
    let l = wash * LM_LED_WASH_CD * (0.8 + 0.2 * dot_own) + white * LM_LED_FIGURE_CD * figure * upper;
    return l * (open + 0.33 * (1.0 - open));
}

fn lm_authored3(s: ptr<function, Surface>, m: Material, world: vec3<f32>, n: vec3<f32>, dpx: vec3<f32>, dpy: vec3<f32>) {
    let i = min(u32(round(max(m.rough_flatten, 0.0))), max(LM_FACADE_COUNT, 1u) - 1u) * LM_FACADE_ROWS;
    let r0 = LM_FACADES[i];
    let r1 = LM_FACADES[i + 1u];
    let r2 = LM_FACADES[i + 2u];
    let r3 = LM_FACADES[i + 3u];
    let vertical = lm_ss(0.45, 0.25, abs(n.y));
    if (vertical <= 0.0) {
// sf:AAA_BUILDINGS+
        if (SF_AAA_DETAIL && n.y > 0.35) {
            lm_aaa_roof(s, world, n, dpx, dpy, vec2<f32>(m.params.z * 0.0131, m.params.w * 0.0173));
        }
// sf:end
        return;
    }
    let t = normalize(vec2<f32>(-n.z, n.x) + vec2<f32>(1e-5, 0.0));
    let module_m = max(r0.x, 0.05);
    let storey_m = max(r0.y, 0.05);
    let u = dot(world.xz, t) / module_m;
    let v = (world.y - m.thin_absorption) / storey_m;
    let fu = (abs(dot(dpx.xz, t)) + abs(dot(dpy.xz, t))) / module_m;
    let fv = (abs(dpx.y) + abs(dpy.y)) / storey_m;
    let view = normalize(frame.cam_pos.xyz - world);
    let nh = normalize(n.xz + vec2<f32>(1e-5, 0.0));
    let vn = max(dot(view.xz, nh), 0.08);
    let open_g = tg_opening(r0.zw);
    let gx = max(open_g.x - r2.w * abs(dot(view.xz, t)) / vn / module_m, 0.0);
    let gy = max(open_g.y - r2.w * abs(view.y) / vn / storey_m, 0.0);
    let pu = mix(lm_pulse(u, fu, gx), gx, lm_ss(0.5, 1.0, fu));
    let pv = mix(lm_pulse(v, fv, gy), gy, lm_ss(0.5, 1.0, fv));
    let glass = pu * pv * vertical;
    let seed = vec2<f32>(m.params.z * 0.0131, m.params.w * 0.0173);
    let cell = floor(vec2<f32>(u, v));
    // polished stone (the frame's own roughness under 0.35) reflects as the glazing does.
    let polish = lm_ss(0.35, 0.2, (*s).rough);
// sf:AAA_BUILDINGS-
    (*s).albedo = mix((*s).albedo, r1.xyz, glass);
    (*s).rough = mix((*s).rough, r1.w, glass);
    if (r2.x < 0.5) {
        (*s).metal = mix((*s).metal, r3.x, glass);
        lm_glaze = max(glass, polish * vertical);
        let tilt_eff = select(r3.y, max(select(0.0, r3.y, LM_PANE_DATA_TILT), mix(LM_PANE_TILT_LO, LM_PANE_TILT_HI, lm_ss(0.35, 0.68, r0.z * r0.w))), SF_GLASS_RT);
        if (tilt_eff > 0.0) {
            let j = (vec2<f32>(st_hash(cell * vec2<f32>(1.37, 2.11) + seed + 3.3), st_hash(cell * vec2<f32>(2.71, 1.13) + seed + 8.1)) * 2.0 - 1.0) * tilt_eff;
            let far_k = lm_ss(0.3, 1.0, max(fu, fv));
            let tt = vec3<f32>(t.x, 0.0, t.y);
            let nj = normalize((*s).n + (tt * j.x + vec3<f32>(0.0, j.y, 0.0)) * (1.0 - far_k));
            (*s).n = normalize(mix((*s).n, nj, glass));
            let r = (*s).rough;
            (*s).rough = mix(r, select(sqrt(r * r + 4.0 * r3.y * far_k), clamp(mix(0.024, 0.052, far_k), 0.018, 0.058), SF_GLASS_RT), glass);
        }
        if (SF_GLASS_RT && glass > 0.001) {
            // Coated commercial architectural glazing (`101 California`, `150 California` in medium + `--glass-rt`):
            // crisp coated Fresnel F0 (0.12-0.28) with subtle pane-to-pane batch variation so reflections never black out.
            let cw = lm_ss(0.35, 0.68, r0.z * r0.w);
            let gl_far = lm_ss(0.35, 1.15, max(fu, fv));
            let gl_l = max(dot(r1.xyz, vec3<f32>(0.2126, 0.7152, 0.0722)), 1e-3);
            let gl_hue = mix(vec3<f32>(1.0), clamp(r1.xyz / gl_l, vec3<f32>(0.70), vec3<f32>(1.26)), 0.55);
            let gl_var = 1.0 + (st_hash(cell * vec2<f32>(3.1, 1.7) + seed) - 0.5) * 0.14 * (1.0 - gl_far);
            let gl_f0 = clamp(max(mix(vec3<f32>(0.04), r1.xyz, r3.x) * mix(1.0, 1.2, cw), mix(0.18, 0.26, cw) * gl_hue) * gl_var, vec3<f32>(0.16), vec3<f32>(0.36));
            (*s).albedo = mix((*s).albedo, select(gl_f0, mix(TG_PLAIN, TG_COATED, cw) * gl_hue, TG_ON), glass);
            (*s).metal = mix((*s).metal, 0.90, glass);
            (*s).rough = mix((*s).rough, clamp(mix(0.022, 0.050, gl_far), 0.018, 0.055), glass);
        }
    }
// sf:end
// sf:AAA_BUILDINGS+
    if (SF_AAA_BRDF && r2.x < 0.5) {
        lm_glaze = polish * vertical;
        let curtain_w = lm_ss(0.35, 0.68, r0.z * r0.w);
        if (SF_AAA_DETAIL && curtain_w < 0.58) {
            let n_flat = (*s).n;
            lm_aaa_masonry(s, world, n, dpx, dpy, seed, storey_m, false);
            if (FJ_ON) {
                // the stone's relief is the wall's, not the pane's: a ray off the glass
                // from a joint's tilted normal drew noise in the reflection
                (*s).n = normalize(mix((*s).n, n_flat, glass));
            }
        }
        // Crisp anodized metallic mullions on glass curtain walls vs honed stone piers.
        if (curtain_w > 0.42) {
            (*s).rough = mix((*s).rough, 0.24, curtain_w * 0.85);
            (*s).metal = mix((*s).metal, 0.74, curtain_w * 0.85);
        }
        let tilt_amp = max(select(0.0, r3.y, LM_PANE_DATA_TILT), mix(LM_PANE_TILT_LO, LM_PANE_TILT_HI, curtain_w));
        let far_k = lm_ss(0.40, 1.35, max(fu, fv));
        let j = (vec2<f32>(st_hash(cell * vec2<f32>(1.37, 2.11) + seed + 3.3), st_hash(cell * vec2<f32>(2.71, 1.13) + seed + 8.1)) * 2.0 - 1.0) * (tilt_amp * (1.0 - far_k));
        let wave_a = vec2<f32>(u * 0.22 + seed.x * 5.0, v * 0.30);
        let jm = (vec2<f32>(st_noise(wave_a), st_noise(wave_a + vec2<f32>(7.1, 2.9))) * 2.0 - 1.0) * mix(LM_PANE_WAVE_LO, LM_PANE_WAVE_HI, curtain_w);
        let tt = vec3<f32>(t.x, 0.0, t.y);
        let gn = normalize(n + tt * (j.x + jm.x) + vec3<f32>(0.0, j.y + jm.y, 0.0));
        let g_lum = max(dot(r1.xyz, vec3<f32>(0.2126, 0.7152, 0.0722)), 1e-3);
        let g_hue = mix(vec3<f32>(1.0), clamp(r1.xyz / g_lum, vec3<f32>(0.68), vec3<f32>(1.28)), 0.55);
        let raw_f0 = mix(vec3<f32>(0.04), r1.xyz, r3.x);
        let min_f0 = select(mix(0.055, 0.14, curtain_w), mix(0.20, 0.28, curtain_w), SF_GLASS_RT) * g_hue;
        let mac_batch = (st_noise(wave_a * 1.35 + vec2<f32>(3.3, 1.9)) * 2.0 - 1.0) * 0.085;
        let pane_f0 = clamp(max(raw_f0 * mix(0.90, 1.15, curtain_w), min_f0) * (1.0 + mac_batch), vec3<f32>(select(0.055, 0.18, SF_GLASS_RT)), vec3<f32>(select(0.24, 0.38, SF_GLASS_RT)));
        let vy_int = fract(v + clamp(view.y / vn * 0.22, -0.32, 0.32));
        let slab_d = 1.0 - 0.78 * (1.0 - lm_ss(0.09, 0.20, vy_int) * lm_ss(0.92, 0.80, vy_int)) * (1.0 - far_k);
        let blind_on = step(0.54, st_hash(floor(vec2<f32>(u * 0.35, v)) + seed + 2.1)) * step(0.48, vy_int) * (1.0 - far_k);
        let room_c3 = mix(r1.xyz * (1.0 - r3.x) * mix(0.28, 0.16, curtain_w) * slab_d, vec3<f32>(0.24, 0.24, 0.25), blind_on * 0.42);
        aaa_bldg_on = true;
        aaa_glass_cov = glass;
        aaa_glass_rough = select(
            clamp(sqrt(max(r1.w, 0.045) * max(r1.w, 0.045) + 0.18 * tilt_amp * tilt_amp * far_k), 0.045, 0.095),
            clamp(mix(0.022, 0.052, far_k), 0.018, 0.060),
            SF_GLASS_RT,
        );
        aaa_glass_f0 = pane_f0;
        aaa_glass_n = gn;
        aaa_glass_room = room_c3;
        if (TG_ON) {
            // `--true-glass`: the pane's own reflectance, and each tower its own floors, plant
            // floors and tone (keyed by its storey origin and style)
            aaa_glass_f0 = mix(TG_PLAIN, TG_COATED, curtain_w) * g_hue;
            let own = u32(abs(m.thin_absorption) * 37.0) ^ (i * 2654435u);
            (*s).albedo = (*s).albedo * wv_wall(own, n, world, m.thin_absorption, m.thin_absorption + 300.0, curtain_w, fu * module_m, fv * storey_m);
            aaa_glass_room = aaa_glass_room * wv_glass(own, n, world, fu * module_m, fv * storey_m);
        }
        if (SF_GLASS_RT) {
            lm_glaze = max(glass, polish * vertical);
        }
    } else {
        (*s).albedo = mix((*s).albedo, r1.xyz, glass);
        (*s).rough = mix((*s).rough, r1.w, glass);
        if (r2.x < 0.5) {
            (*s).metal = mix((*s).metal, r3.x, glass);
            lm_glaze = max(glass, polish * vertical);
        }
        aaa_bldg_on = true;
        aaa_glass_cov = 0.0;
    }
// sf:end
    let dusk = look.rooms_env.x;
    if (dusk <= 0.0 || !sky_on(skyu.flags.x, SKY_LIGHTS) || frame.copy_step.z > 0.5) {
        return;
    }
    let level = skyu.bloom_w2.z * dusk;
    if (r2.z > 0.5) {
        rm_emit = rm_emit + cl_led(lm_led3(u * module_m, world.y - m.thin_absorption, LM_LED_CROWN_M, glass, max(fu * module_m, fv * storey_m)), world.y - m.thin_absorption, LM_LED_CROWN_M) * level * vertical;
    }
    if (r2.y > 0.0) {
        let bay = max(r3.z, 1.0);
        let bc = floor(vec2<f32>(u / bay, v));
        let occ = clamp(look.rooms_env.y * r2.y, 0.0, 1.0);
        // the floor's share (uniform over occ -/+ 0.8, clamped: about a quarter of floors dark, the mean about occ).
        let fh = st_hash(vec2<f32>(bc.y * 3.17, 7.9) + seed);
        let floor_share = clamp(occ + (fh - 0.5) * 1.6, 0.0, 1.0);
        // tenant runs of two to five bays along the floor, each lit or not.
        let run_len = 2.0 + floor(st_hash(vec2<f32>(bc.y * 1.91, 2.3) + seed) * 4.0);
        let run = floor((bc.x + 13.0 * st_hash(vec2<f32>(bc.y, 4.4) + seed)) / run_len);
        let lit = step(st_hash(vec2<f32>(run * 1.37, bc.y * 2.11) + seed), floor_share);
        // per bay: a lamp's spread and a few blinds down.
        let dim = (0.7 + 0.3 * st_hash(bc + 5.1 + seed)) * mix(1.0, 0.35, step(0.86, st_hash(bc + 11.7 + seed)));
        let cool = step(1.0 - look.rooms_env.w, st_hash(vec2<f32>(run, bc.y) + 17.3 + seed));
        let warm_c = vec3<f32>(1.0, 0.62, 0.34) / 0.6779;
        let cool_c = vec3<f32>(0.86, 0.93, 1.0) / 0.9200;
        let col = select(warm_c, cool_c, cool > 0.5);
        // past a bay a pixel, the mean (the floors' mean share x the mean dimming).
        let k = mix(lit * dim, occ * 0.78, lm_ss(0.25, 0.6, max(fu / bay, fv)));
        if (WL_ON) {
            let fw = abs(dpx) + abs(dpy);
            rm_emit = rm_emit + lm_rule_light(m, world, n, length(fw.xz), fw.y) * glass * level * lm_rule_unit(r3.w);
        } else {
            rm_emit = rm_emit + col * k * glass * level * max(r3.w, 0.1) * src_on();
        }
    }
}

// ---- the fourth pass (LM_V4; eo-app --no-towers4 draws the third above) ----
//
// `lm_authored4`: `lm_authored3` with
//  * the frame split into its vertical piers (between the glass columns) and
//    the spandrel band (under the glass columns, between one floor's glass and
//    the next) at the style's `spandrelTone` of the frame, so floor lines read
//    apart from fins and ribs;
//  * a pier's polished centre (`polishShare` of its width, `polishRoughness`)
//    and its honed rest (`honedTone`, `honedRoughness`): 555 California's
//    polished and rough carnelian granite;
//  * with `revealShadow`, the frame's depth (`finDepthM`) shading the glass
//    and its own reveals from the sun: of each pane, the share the fins and
//    the sunshade (or lintel) over it shadow at the sun's angles to the wall
//    (depth x tan of each), and of the reveals the view shows (the share the
//    depth hides of the glass), the side reveal turned from the sun and the
//    soffit seen from below: all exact shares of the cell, so a far wall takes
//    their mean (no moire); the key light is cut by that share
//    (look_light `lm_unlit`);
//  * at night the office bays lit by runs of one to three bays (tenants'
//    zones), and the crown's sculpture as figures on its LED grid (`lm_led4`).

// Day for Night (Jim Campbell, 2018): about 11,000 LEDs on the crown's top
// six floors (Wikipedia, Salesforce Tower; KQED, 2018: they point back at
// the building, their light coming out through the perforated aluminium
// panels). Over the six floors' face (about 170 m round, 27 m high) that is
// an LED every 0.69 m (INFERRED from the count and the face).
const LM_LED4_PITCH_M: f32 = 0.69;
// City Hall's gilding's roughness (eo-landmarks towers3.rs GILT4_ROUGHNESS).
const LM_GILT4_ROUGH: f32 = 0.38;
// The figures: people walking, about 19 m tall on the screen (most of the
// LED floors' height), one slot every 15 m, drifting 1.6 m/s; their LEDs
// read through the panels as soft dots (INFERRED: the work shows the city's
// walkers, filmed by day, at night).
const LM_LED4_FIGURE_M: f32 = 19.0;
const LM_LED4_SLOT_M: f32 = 15.0;
const LM_LED4_DRIFT: f32 = 1.6;

fn lm_seg_sdf(p: vec2<f32>, a: vec2<f32>, b: vec2<f32>, r: f32) -> f32 {
    let pa = p - a;
    let ba = b - a;
    let h = clamp(dot(pa, ba) / max(dot(ba, ba), 1e-6), 0.0, 1.0);
    return length(pa - ba * h) - r;
}

// A walker's silhouette (figure units: height 1, feet at y 0), its stride phase `ph`.
fn lm_walker_sdf(p: vec2<f32>, ph: f32) -> f32 {
    let sw = sin(ph);
    var d = length(p - vec2<f32>(0.0, 0.925)) - 0.068;
    d = min(d, lm_seg_sdf(p, vec2<f32>(0.0, 0.53), vec2<f32>(0.0, 0.81), 0.085));
    d = min(d, lm_seg_sdf(p, vec2<f32>(0.0, 0.53), vec2<f32>(0.24 * sw, 0.02), 0.05));
    d = min(d, lm_seg_sdf(p, vec2<f32>(0.0, 0.53), vec2<f32>(-0.24 * sw, 0.02), 0.05));
    d = min(d, lm_seg_sdf(p, vec2<f32>(0.0, 0.79), vec2<f32>(-0.15 * sw, 0.49), 0.035));
    d = min(d, lm_seg_sdf(p, vec2<f32>(0.0, 0.79), vec2<f32>(0.15 * sw, 0.49), 0.035));
    return d;
}

// The sculpture's luminance (cd/m2) at (u along the face, y over the top floor), the pixel's footprint `fp` (m).
fn lm_led4(u_m: f32, y_rel: f32, crown_m: f32, fp: f32) -> vec3<f32> {
    let t = skyu.wet.w;
    // the LED grid's dots while a dot is over a pixel; the image itself past it.
    let q = select(vec2<f32>(u_m, y_rel), (floor(vec2<f32>(u_m, y_rel) / LM_LED4_PITCH_M) + 0.5) * LM_LED4_PITCH_M, fp < LM_LED4_PITCH_M);
    let lower = crown_m / 3.0;
    var lum = 0.0;
    for (var lane = 0; lane < 2; lane = lane + 1) {
        let dir = select(-1.0, 1.0, lane == 0);
        let x = q.x - dir * t * LM_LED4_DRIFT + f32(lane) * LM_LED4_SLOT_M * 0.5;
        let k = floor(x / LM_LED4_SLOT_M);
        let present = step(st_hash(vec2<f32>(k * 1.73, f32(lane) * 7.1 + 3.3)), 0.85);
        let hscale = LM_LED4_FIGURE_M * (0.85 + 0.25 * st_hash(vec2<f32>(k, 11.0 + f32(lane))));
        let cx = (k + 0.5) * LM_LED4_SLOT_M + (st_hash(vec2<f32>(k, 5.0 + f32(lane))) - 0.5) * 6.0;
        let foot = lower + 0.5 + st_hash(vec2<f32>(k, 9.0 + f32(lane))) * 1.5;
        let p = vec2<f32>((x - cx) * dir, q.y - foot) / hscale;
        let ph = (t * LM_LED4_DRIFT / hscale) * 9.0 + st_hash(vec2<f32>(k, 2.0)) * 6.28;
        let d = lm_walker_sdf(p, ph) * hscale;
        // soft by about a dot (the LEDs' light reflected out through the panels), wider than a pixel.
        let w = max(LM_LED4_PITCH_M * 0.6, fp);
        let bright = 0.65 + 0.35 * st_hash(vec2<f32>(k, 13.0 + f32(lane)));
        lum = max(lum, present * bright * lm_ss(w, -w, d));
    }
    // (`--night-steady`) walkers a few pixels tall read as flashing: their mean from a distance.
    let still = select(0.0, lm_ss(0.25, 0.9, fp), NS_ON);
    lum = mix(lum, 0.2, still);
    let upper = lm_ss(lower - 1.5, lower + 1.5, y_rel);
    // the three floors below: a slow colour field (blue to violet to teal); the upper field's ground a dim grey-blue.
    let hue = 0.5 + 0.5 * sin(t * 0.05 + u_m * 0.01);
    let field = mix(vec3<f32>(0.32, 0.5, 1.0), mix(vec3<f32>(0.62, 0.42, 1.0), vec3<f32>(0.3, 0.85, 0.9), hue), 0.5);
    let fl = field / dot(field, vec3<f32>(0.2126, 0.7152, 0.0722));
    let ground = vec3<f32>(0.7, 0.8, 1.0) / 0.8;
    let white = vec3<f32>(0.95, 0.97, 1.0);
    // the figures on a dim ground, the colour field below.
    // the scene the walkers cross, dimmed (a filmed street at night's playback): about 0.4 of the wash.
    let scene = 0.3 + 0.2 * mix(lm_noise(vec3<f32>(q.x * 0.05 - t * 0.02, q.y * 0.08, 4.1)), 0.5, still);
    let top = mix(ground * LM_LED_WASH_CD * scene, white * LM_LED_FIGURE_CD, lum);
    let base_led = mix(fl * LM_LED_WASH_CD, top, upper);
// sf:AAA_BUILDINGS+
    if (SF_AAA_DETAIL) {
        // Refined luminous twilight-sapphire / deep-cobalt / soft-cyan / subtle-gold animated SF
        // art tapestry on Salesforce Tower (`06a_night_skyline`): avoids blown-out neon-magenta
        // luma division and softens distant blocky walker silhouettes into fine glowing video art.
        let y_norm = clamp(y_rel / max(crown_m, 1.0), 0.0, 1.0);
        let wave1 = 0.5 + 0.5 * sin(u_m * 0.048 - t * 0.07 + y_norm * 3.8);
        let wave2 = 0.5 + 0.5 * sin(u_m * 0.092 + t * 0.05 - y_norm * 5.2 + 1.4);
        let c_cobalt = vec3<f32>(0.14, 0.34, 0.96);
        let c_saph = vec3<f32>(0.18, 0.54, 1.05);
        let c_cyan = vec3<f32>(0.24, 0.78, 0.98);
        let c_gold = vec3<f32>(1.04, 0.76, 0.36);
        var art = mix(c_cobalt, c_saph, lm_ss(0.15, 0.75, wave1));
        art = mix(art, c_cyan, lm_ss(0.45, 0.92, wave2 * 0.72 + (1.0 - y_norm) * 0.35) * 0.62);
        art = mix(art, c_gold, lm_ss(0.68, 0.98, wave1 * wave2) * (0.28 + 0.16 * (1.0 - y_norm)));
        // Cap luminance normalization denominator (>= 0.55) so deep sapphire/cobalt never clips into neon magenta.
        let art_n = art / max(dot(art, vec3<f32>(0.2126, 0.7152, 0.0722)), 0.55);
        // Smooth subtle shimmer tapestry replacing blocky high-contrast white walker blobs at 1-3 km.
        let far_w = lm_ss(0.22, 0.75, fp);
        let soft_lum = lum * mix(0.68, 0.24, far_w);
        let shimmer = 0.78 + 0.22 * sin(u_m * 0.14 + y_norm * 9.0 - t * 0.12);
        let band_lo = art_n * (LM_LED_WASH_CD * 0.76 * shimmer);
        let fig_col = mix(vec3<f32>(0.78, 0.90, 1.04), vec3<f32>(1.06, 0.90, 0.66), wave1);
        let band_hi = mix(art_n * (LM_LED_WASH_CD * (0.44 + 0.26 * scene) * shimmer), fig_col * (LM_LED_FIGURE_CD * 0.56), soft_lum);
        return mix(band_lo, band_hi, upper);
    }
// sf:end
    return base_led;
}

// sf:AAA_BUILDINGS+
/// Multi-temperature SF night window color palette (`06a_night_skyline`): honors optional
/// `nightTemp` (`r5.z` in `[-1..+1]` from `skyline.rs`) and breaks monochrome pale-yellow
/// uniformity into authentic cool 5500K-6500K tech/glass towers, 4000K clean white corporate
/// offices, rich 2350K-2800K golden-amber residential/hotels, and subtle cyan/teal accents.
fn lm_aaa_night_col(bld_h: f32, suite_h: f32, curtain_w: f32, night_temp: f32) -> vec3<f32> {
    let c_ice = vec3<f32>(0.54, 0.84, 1.32) / 0.8105;   // 6500K crisp ice-blue LED office / tech
    let c_cool = vec3<f32>(0.76, 0.94, 1.18) / 0.9187;  // 5200K clean cool-white LED
    let c_neut = vec3<f32>(0.97, 0.98, 1.02) / 0.9807;  // 4000K neutral white commercial
    let c_warm = vec3<f32>(1.14, 0.74, 0.36) / 0.7975;  // 2900K warm office / lounge
    let c_amber = vec3<f32>(1.30, 0.56, 0.16) / 0.6884; // 2350K rich golden-amber residential
    let c_teal = vec3<f32>(0.36, 0.94, 1.16) / 0.8325;  // creative / lobby cyan-teal accent
    let is_tech = (night_temp < -0.25) || (abs(night_temp) <= 0.25 && (curtain_w > 0.52 || bld_h < 0.38));
    let is_res = (night_temp > 0.25) || (abs(night_temp) <= 0.25 && !is_tech && bld_h > 0.72);
    if (is_tech) {
        let sh = clamp(suite_h + min(night_temp, 0.0) * 0.18, 0.0, 1.0);
        if (sh < 0.34) { return c_ice; }
        if (sh < 0.60) { return c_cool; }
        if (sh < 0.78) { return c_neut; }
        if (sh < 0.92) { return c_warm; }
        if (sh < 0.97) { return c_amber; }
        return c_teal;
    }
    if (is_res) {
        let sh = clamp(suite_h - max(night_temp, 0.0) * 0.14, 0.0, 1.0);
        if (sh < 0.38) { return c_amber; }
        if (sh < 0.64) { return c_warm; }
        if (sh < 0.80) { return c_neut; }
        return c_ice;
    }
    // Classic corporate / stone / mixed towers: bold balance of cool white, clean white & rich gold.
    if (suite_h < 0.24) { return c_cool; }
    if (suite_h < 0.48) { return c_neut; }
    if (suite_h < 0.74) { return c_warm; }
    if (suite_h < 0.92) { return c_amber; }
    return c_ice;
}

/// Architectural night accent palette (`r5.w` 0..5 from `skyline.rs`, `#110`).
fn lm_aaa_night_accent(code: u32) -> vec3<f32> {
    if (code == 1u) { return vec3<f32>(1.30, 0.62, 0.18) / 0.7330; } // 2500K golden-amber uplight/arcade (Ferry belfry/arches)
    // (`--city-lights`) the Embarcadero Center's outlines burn in the holiday weeks only
    if (code == 2u) { return select(vec3<f32>(1.02, 0.98, 0.90) / 0.9827, vec3<f32>(0.0), CL_ON && !CL_HOLIDAY); } // 4800K champagne-white outline strip (Embarcadero 1-4)
    if (code == 3u) { return vec3<f32>(1.65, 0.14, 0.10) / 0.4581; } // maritime ruby-red pier beacon
    if (code == 4u) { return vec3<f32>(0.12, 1.38, 0.42) / 1.0428; } // maritime emerald-green pier beacon
    if (code == 5u) { return vec3<f32>(0.22, 0.68, 1.48) / 0.6401; } // luminous sapphire-cyan crown wash
    return vec3<f32>(1.04, 0.96, 0.82) / 0.9669;                     // 0u: warm-ivory clock dials (Ferry Building)
}
// sf:end

fn lm_authored4(s: ptr<function, Surface>, m: Material, world: vec3<f32>, n: vec3<f32>, dpx: vec3<f32>, dpy: vec3<f32>) {
    let i = min(u32(round(max(m.rough_flatten, 0.0))), max(LM_FACADE_COUNT, 1u) - 1u) * LM_FACADE_ROWS;
    let r0 = LM_FACADES[i];
    let r1 = LM_FACADES[i + 1u];
    let r2 = LM_FACADES[i + 2u];
    let r3 = LM_FACADES[i + 3u];
    let r4 = LM_FACADES[i + 4u];
    let r5 = LM_FACADES[i + 5u];
    let vertical = lm_ss(0.45, 0.25, abs(n.y));
    if (vertical <= 0.0) {
// sf:AAA_BUILDINGS+
        if (SF_AAA_DETAIL && n.y > 0.35) {
            lm_aaa_roof(s, world, n, dpx, dpy, vec2<f32>(m.params.z * 0.0131, m.params.w * 0.0173));
        }
// sf:end
        return;
    }
    let t = normalize(vec2<f32>(-n.z, n.x) + vec2<f32>(1e-5, 0.0));
    let module_m = max(r0.x, 0.05);
    let storey_m = max(r0.y, 0.05);
    let u = dot(world.xz, t) / module_m;
    let v = (world.y - m.thin_absorption) / storey_m;
    let fu = (abs(dot(dpx.xz, t)) + abs(dot(dpy.xz, t))) / module_m;
    let fv = (abs(dpx.y) + abs(dpy.y)) / storey_m;
    let view = normalize(frame.cam_pos.xyz - world);
    let nh = normalize(n.xz + vec2<f32>(1e-5, 0.0));
    let vn = max(dot(view.xz, nh), 0.08);
    let depth = r2.w;
    let open_g = tg_opening(r0.zw);
    let gx_raw = open_g.x - depth * abs(dot(view.xz, t)) / vn / module_m;
    let gy_raw = open_g.y - depth * abs(view.y) / vn / storey_m;
    let gx = max(gx_raw, 0.0);
    let gy = max(gy_raw, 0.0);
    let pu = mix(lm_pulse(u, fu, gx), gx, lm_ss(0.5, 1.0, fu));
    let pv = mix(lm_pulse(v, fv, gy), gy, lm_ss(0.5, 1.0, fv));
    let glass = pu * pv * vertical;
    let seed = vec2<f32>(m.params.z * 0.0131, m.params.w * 0.0173);
    let cell = floor(vec2<f32>(u, v));
    let frame_c = (*s).albedo;
    var frame_r = (*s).rough;
    // the piers' polished centre and honed rest (the piers centred on whole modules).
    var polished_share = 1.0;
    if (r4.z > 0.0) {
        let pw = (1.0 - r0.z) * r4.z;
        let pp = mix(lm_pulse(u + 0.5, fu, pw), pw, lm_ss(0.5, 1.0, fu)) / max(1.0 - pu, 1e-3);
        polished_share = clamp(pp, 0.0, 1.0);
    }
    let pier_c = frame_c * mix(r5.x, 1.0, polished_share);
    let pier_r = mix(select(frame_r, r5.y, r5.y > 0.0), select(frame_r, r4.w, r4.w > 0.0), polished_share);
    // piers, spandrels, glass by their shares of the pixel.
    let pier = (1.0 - pu) * vertical;
    let spandrel = pu * (1.0 - pv) * vertical;
    let rest = 1.0 - vertical;
// sf:AAA_BUILDINGS-
    let far_m = lm_ss(0.35, 1.15, max(fu, fv));
    let med_blind = step(0.55, st_hash(floor(vec2<f32>(u * 0.45, v)) + seed + 2.1)) * step(0.54, fract(v)) * (1.0 - far_m);
    let med_glass_c = mix(max(r1.xyz, vec3<f32>(0.045, 0.054, 0.062)), vec3<f32>(0.18, 0.19, 0.20), med_blind * 0.28);
    let med_pier_c = mix(pier_c, frame_c * 0.88, lm_ss(0.38, 0.60, dot(pier_c, vec3<f32>(0.2126, 0.7152, 0.0722))) * 0.28);
    (*s).albedo = frame_c * rest + med_pier_c * pier + frame_c * r4.x * spandrel + med_glass_c * glass;
    (*s).rough = frame_r * (rest + spandrel) + pier_r * pier + r1.w * glass;
    let polish = lm_ss(0.35, 0.2, (*s).rough);
    if (r2.x < 0.5) {
        (*s).metal = mix((*s).metal, r3.x, glass);
        lm_glaze = max(glass, polish * vertical);
        let tilt_eff = select(r3.y, max(select(0.0, r3.y, LM_PANE_DATA_TILT), mix(LM_PANE_TILT_LO, LM_PANE_TILT_HI, lm_ss(0.35, 0.68, r0.z * r0.w))), SF_GLASS_RT);
        if (tilt_eff > 0.0) {
            let j = (vec2<f32>(st_hash(cell * vec2<f32>(1.37, 2.11) + seed + 3.3), st_hash(cell * vec2<f32>(2.71, 1.13) + seed + 8.1)) * 2.0 - 1.0) * tilt_eff;
            let far_k = lm_ss(0.3, 1.0, max(fu, fv));
            let tt = vec3<f32>(t.x, 0.0, t.y);
            let nj = normalize((*s).n + (tt * j.x + vec3<f32>(0.0, j.y, 0.0)) * (1.0 - far_k));
            (*s).n = normalize(mix((*s).n, nj, glass));
            let r = (*s).rough;
            (*s).rough = mix(r, select(sqrt(r * r + 4.0 * r3.y * far_k), clamp(mix(0.024, 0.052, far_k), 0.018, 0.058), SF_GLASS_RT), glass);
        }
        if (SF_GLASS_RT && glass > 0.001) {
            // Coated commercial architectural glazing (`101 California`, `150 California` in medium + `--glass-rt`):
            // crisp coated Fresnel F0 (0.12-0.28) with subtle pane-to-pane batch variation so reflections never black out.
            let cw = lm_ss(0.35, 0.68, r0.z * r0.w);
            let gl_far = lm_ss(0.35, 1.15, max(fu, fv));
            let gl_l = max(dot(r1.xyz, vec3<f32>(0.2126, 0.7152, 0.0722)), 1e-3);
            let gl_hue = mix(vec3<f32>(1.0), clamp(r1.xyz / gl_l, vec3<f32>(0.70), vec3<f32>(1.26)), 0.55);
            let gl_var = 1.0 + (st_hash(cell * vec2<f32>(3.1, 1.7) + seed) - 0.5) * 0.14 * (1.0 - gl_far);
            let gl_f0 = clamp(max(mix(vec3<f32>(0.04), r1.xyz, r3.x) * mix(1.0, 1.2, cw), mix(0.18, 0.26, cw) * gl_hue) * gl_var, vec3<f32>(0.16), vec3<f32>(0.36));
            (*s).albedo = mix((*s).albedo, select(gl_f0, mix(TG_PLAIN, TG_COATED, cw) * gl_hue, TG_ON), glass);
            (*s).metal = mix((*s).metal, 0.90, glass);
            (*s).rough = mix((*s).rough, clamp(mix(0.022, 0.050, gl_far), 0.018, 0.055), glass);
        }
    }
// sf:end
// sf:AAA_BUILDINGS+
    if (SF_AAA_BRDF && r2.x < 0.5) {
        // True dual-lobe facade response on hero landmark towers & Beaux-Arts waterfront buildings:
        // optically razor-sharp mirror glass (`0.016-0.044`), distinct pane-by-pane bow/tilt faceting
        // (`±1.5 deg`), parallax-shifted interior floor slabs & blinds, anodized metallic mullions,
        // and deep 0.26-0.36 m recessed 3D window jamb/soffit/sill normal & AO catches.
        let op_w = max(rest + pier + spandrel, 1e-4);
        (*s).albedo = (frame_c * rest + pier_c * pier + frame_c * r4.x * spandrel) / op_w;
        (*s).rough = (frame_r * (rest + spandrel) + pier_r * pier) / op_w;
        let polish = lm_ss(0.35, 0.2, (*s).rough);
        lm_glaze = polish * vertical;
        let curtain_w = lm_ss(0.35, 0.68, r0.z * r0.w);
        if (SF_AAA_DETAIL && curtain_w < 0.58) {
            let n_flat = (*s).n;
            lm_aaa_masonry(s, world, n, dpx, dpy, seed, storey_m, false);
            if (FJ_ON) {
                // the stone's relief is the wall's, not the pane's: a ray off the glass
                // from a joint's tilted normal drew noise in the reflection
                (*s).n = normalize(mix((*s).n, n_flat, glass));
            }
        }
        if (curtain_w > 0.42) {
            (*s).rough = mix((*s).rough, 0.22, curtain_w * 0.85);
            (*s).metal = mix((*s).metal, 0.78, curtain_w * 0.85);
        }
        // (`--market-corridor-look`) Preserve deep shadowed punched window reveals on grazing
        // masonry/precast facades (e.g. Southern Pacific 1 Market) without promoting occluded
        // stone jambs into RT-traced mirror glass (`rough >= 0.72` stays above `rt_reflect`'s 0.60 cutoff).
        if (SF_MARKET_CORRIDOR_LOOK && curtain_w < 0.58 && (gx < r0.z * 0.66 || gy < r0.w * 0.66)) {
            let gx_o = max(gx, r0.z * 0.66);
            let gy_o = max(gy, r0.w * 0.66);
            let pu_o = mix(lm_pulse(u, fu, gx_o), gx_o, lm_ss(0.5, 1.0, fu));
            let pv_o = mix(lm_pulse(v, fv, gy_o), gy_o, lm_ss(0.5, 1.0, fv));
            let cavity = clamp(pu_o * pv_o * vertical - glass, 0.0, 1.0);
            if (cavity > 0.01) {
                let jamb_c = mix((*s).albedo * 0.18, r1.xyz * 0.35 + vec3<f32>(0.014, 0.018, 0.024), 0.55);
                (*s).albedo = mix((*s).albedo, jamb_c, cavity);
                (*s).rough = max((*s).rough, mix(0.0, 0.74, cavity));
                (*s).ao = clamp((*s).ao * mix(1.0, 0.34, cavity), 0.18, 1.0);
            }
        }
        // Recessed 3D window reveal jambs, top shadowed soffit & sunlit bottom sill normal catches
        // (breaks flat 2D painted rectangles on stone/precast/Beaux-Arts landmark towers!).
        let far_k = lm_ss(0.40, 1.35, max(fu, fv));
        let eff_d = max(depth, mix(0.32, 0.14, curtain_w));
        let tt = vec3<f32>(t.x, 0.0, t.y);
        if (SF_AAA_DETAIL && far_k < 0.98 && eff_d > 0.05) {
            let vt = dot(view.xz, t);
            let gx_r = max(r0.z - eff_d * abs(vt) / vn / module_m, 0.0);
            let gy_r = max(r0.w - eff_d * abs(view.y) / vn / storey_m, 0.0);
            let side_rev = clamp((r0.z - gx_r) * pv * (1.0 - far_k) * vertical, 0.0, 1.0);
            let vert_rev = clamp((r0.w - gy_r) * pu * (1.0 - far_k) * vertical, 0.0, 1.0);
            // Only tilt normal on visible jamb/soffit/sill band near window border (not solid pier centers).
            let u_edge = abs(fract(u) - 0.5);
            let v_edge = abs(fract(v) - 0.5);
            let near_side = (1.0 - lm_ss(0.5 * r0.z, 0.5 * r0.z + 0.14, u_edge)) * pv * (1.0 - pu);
            let near_vert = (1.0 - lm_ss(0.5 * r0.w, 0.5 * r0.w + 0.14, v_edge)) * pu * (1.0 - pv);
            let jamb_s = select(-1.0, 1.0, vt > 0.0);
            let sill_s = select(-1.0, 1.0, view.y > 0.0);
            let rev_w = clamp(near_side * (0.45 + 0.55 * side_rev) + near_vert * (0.45 + 0.55 * vert_rev), 0.0, 1.0) * (1.0 - far_k);
            if (rev_w > 0.01) {
                (*s).n = normalize((*s).n + tt * (jamb_s * 0.62 * near_side * (1.0 - far_k)) + vec3<f32>(0.0, sill_s * 0.58 * near_vert * (1.0 - far_k), 0.0));
                let rev_ao_lo = select(0.52, 0.40, SF_MARKET_CORRIDOR_LOOK);
                (*s).ao = clamp((*s).ao * mix(1.0, select(rev_ao_lo, 0.82, view.y > 0.0), rev_w * select(0.65, 0.82, SF_MARKET_CORRIDOR_LOOK)), 0.18, 1.0);
            }
        }
        let tilt_amp = max(select(0.0, r3.y, LM_PANE_DATA_TILT), mix(LM_PANE_TILT_LO, LM_PANE_TILT_HI, curtain_w));
        let j = (vec2<f32>(st_hash(cell * vec2<f32>(1.37, 2.11) + seed + 3.3), st_hash(cell * vec2<f32>(2.71, 1.13) + seed + 8.1)) * 2.0 - 1.0) * (tilt_amp * (1.0 - far_k));
        let wave_a = vec2<f32>(u * 0.22 + seed.x * 5.0, v * 0.30);
        let jm = (vec2<f32>(st_noise(wave_a), st_noise(wave_a + vec2<f32>(7.1, 2.9))) * 2.0 - 1.0) * mix(LM_PANE_WAVE_LO, LM_PANE_WAVE_HI, curtain_w);
        let gn = normalize(n + tt * (j.x + jm.x) + vec3<f32>(0.0, j.y + jm.y, 0.0));
        let g_lum = max(dot(r1.xyz, vec3<f32>(0.2126, 0.7152, 0.0722)), 1e-3);
        let g_hue = mix(vec3<f32>(1.0), clamp(r1.xyz / g_lum, vec3<f32>(0.68), vec3<f32>(1.28)), 0.55);
        let raw_f0 = mix(vec3<f32>(0.04), r1.xyz, r3.x);
        let min_f0 = select(mix(0.055, 0.14, curtain_w), mix(0.20, 0.28, curtain_w), SF_GLASS_RT) * g_hue;
        let mac_batch = (st_noise(wave_a * 1.35 + vec2<f32>(3.3, 1.9)) * 2.0 - 1.0) * 0.085;
        let pane_f0 = clamp(max(raw_f0 * mix(0.90, 1.15, curtain_w), min_f0), vec3<f32>(select(0.055, 0.18, SF_GLASS_RT)), vec3<f32>(select(0.24, 0.38, SF_GLASS_RT)));
        let suite_i = floor(v / 3.0);
        let suite_v = st_hash(vec2<f32>(suite_i * 1.93, 4.7) + seed);
        // Close-range architectural glazing breakup: footprint-filtered internal transom bar,
        // fine sub-mullion, parallax-shifted interior floor/ceiling slab shadows, office partitions
        // & Venetian blinds so canyon towers show real architectural depth instead of flat sky slabs.
        let near_k = 1.0 - far_k;
        let aa_v = max(fv * 1.15, 0.022);
        let aa_u = max(fu * 1.15, 0.020);
        let transom_bar = (1.0 - lm_ss(0.018, 0.018 + aa_v, abs(fract(v) - 0.72))) * near_k;
        let sub_mull = (1.0 - lm_ss(0.015, 0.015 + aa_u, abs(fract(u) - 0.50))) * select(0.0, 1.0, module_m >= 1.55) * near_k;
        let int_frame = clamp(max(transom_bar, sub_mull * 0.78), 0.0, 1.0);
        let eff_glass = glass * (1.0 - int_frame * 0.82);
        if (int_frame > 0.02) {
            let mul_c = mix((*s).albedo * 0.36, vec3<f32>(0.045, 0.048, 0.052), 0.68);
            (*s).albedo = mix((*s).albedo, mul_c, int_frame * glass);
            (*s).rough = mix((*s).rough, 0.34, int_frame * glass);
            (*s).metal = mix((*s).metal, 0.65, int_frame * glass);
        }
        let vy_int = fract(v + clamp(view.y / vn * 0.24, -0.34, 0.34));
        let ux_int = fract(u * 0.5 + clamp(dot(view.xz, t) / vn * 0.14, -0.25, 0.25));
        let slab_d = 1.0 - 0.80 * (1.0 - lm_ss(0.08, 0.20, vy_int) * lm_ss(0.92, 0.78, vy_int)) * near_k;
        let part_wall = 1.0 - 0.42 * (1.0 - lm_ss(0.04, 0.11, abs(ux_int - 0.5))) * near_k;
        let office_seed = floor(vec2<f32>(u * 0.40, v)) + seed;
        let office_h = st_hash(office_seed + vec2<f32>(4.3, 1.7));
        let blind_h = mix(0.24, 0.68, st_hash(office_seed + vec2<f32>(6.7, 2.9)));
        let blind_on = step(0.46, st_hash(office_seed + vec2<f32>(2.1, 8.3))) * step(1.0 - blind_h, vy_int) * near_k;
        let slat = 0.84 + 0.16 * sin(vy_int * 68.0);
        let ceil_band = lm_ss(0.68, 0.86, vy_int) * (0.35 + 0.65 * step(0.45, office_h)) * near_k;
        let office_tint = mix(vec3<f32>(0.88, 0.92, 0.98), vec3<f32>(1.08, 0.98, 0.84), office_h);
        let base_room = r1.xyz * (1.0 - r3.x) * mix(0.18, 0.42, suite_v) * mix(1.0, 0.55, curtain_w) * slab_d * part_wall * office_tint
            + vec3<f32>(0.11, 0.11, 0.10) * office_tint * (ceil_band * 0.28);
        let blind_col = mix(vec3<f32>(0.20, 0.20, 0.21), vec3<f32>(0.29, 0.28, 0.26), office_h) * slat;
        let pane_room = mix(base_room, blind_col, blind_on * 0.48);
        aaa_bldg_on = true;
        aaa_glass_cov = eff_glass;
        aaa_glass_rough = select(
            clamp(sqrt(max(r1.w, 0.045) * max(r1.w, 0.045) + 0.18 * tilt_amp * tilt_amp * far_k), 0.045, 0.095),
            clamp(mix(0.020, 0.050, far_k), 0.018, 0.058),
            SF_GLASS_RT,
        );
        aaa_glass_f0 = clamp(pane_f0 * (1.0 + (st_hash(cell * vec2<f32>(3.1, 1.7) + seed) - 0.5) * 0.16 * near_k + mac_batch + (suite_v - 0.5) * 0.10), vec3<f32>(select(0.050, 0.18, SF_GLASS_RT)), vec3<f32>(select(0.26, 0.40, SF_GLASS_RT)));
        aaa_glass_n = gn;
        aaa_glass_room = pane_room;
        if (TG_ON) {
            // `--true-glass`: the pane's own reflectance, and each tower its own floors, plant
            // floors and tone (keyed by its storey origin and style)
            aaa_glass_f0 = mix(TG_PLAIN, TG_COATED, curtain_w) * g_hue;
            let own = u32(abs(m.thin_absorption) * 37.0) ^ (i * 2654435u);
            (*s).albedo = (*s).albedo * wv_wall(own, n, world, m.thin_absorption, m.thin_absorption + 300.0, curtain_w, fu * module_m, fv * storey_m);
            aaa_glass_room = aaa_glass_room * wv_glass(own, n, world, fu * module_m, fv * storey_m);
        }
        if (SF_GLASS_RT) {
            lm_glaze = max(eff_glass, polish * vertical);
        }
    } else {
        (*s).albedo = frame_c * rest + pier_c * pier + frame_c * r4.x * spandrel + r1.xyz * glass;
        (*s).rough = frame_r * (rest + spandrel) + pier_r * pier + r1.w * glass;
        let polish = lm_ss(0.35, 0.2, (*s).rough);
        if (r2.x < 0.5) {
            (*s).metal = mix((*s).metal, r3.x, glass);
            lm_glaze = max(glass, polish * vertical);
        }
        if (SF_AAA_DETAIL) {
            lm_aaa_masonry(s, world, n, dpx, dpy, seed, storey_m, false);
        }
        aaa_bldg_on = true;
        aaa_glass_cov = 0.0;
    }
// sf:end
    // the frame's depth shading the glass and its reveals from the sun.
    let eff_sh_depth = select(depth, max(depth, mix(0.32, 0.14, lm_ss(0.35, 0.68, r0.z * r0.w))), SF_AAA_DETAIL);
    if ((r4.y > 0.5 || SF_AAA_DETAIL) && eff_sh_depth > 0.0) {
        let l = look.key_dir.xyz;
        let ln = dot(l.xz, nh);
        if (ln > 0.02) {
            let lt = dot(l.xz, t) / ln;
            let lv = max(l.y, 0.0) / ln;
            let pane_w = max(r0.z * module_m, 0.05);
            let pane_h = max(r0.w * storey_m, 0.05);
            let su = clamp(eff_sh_depth * abs(lt) / pane_w, 0.0, 1.0);
            let sv = clamp(eff_sh_depth * lv / pane_h, 0.0, 1.0);
            let glass_shade = 1.0 - (1.0 - su) * (1.0 - sv);
            // the reveals the view shows: the side one lit only from the sun's side, the soffit never.
            let vt = dot(view.xz, t);
            let gx_sh = max(r0.z - eff_sh_depth * abs(vt) / vn / module_m, 0.0);
            let gy_sh = max(r0.w - eff_sh_depth * abs(view.y) / vn / storey_m, 0.0);
            let side = max(r0.z - gx_sh, 0.0) * pv;
            let side_dark = select(1.0, 0.0, vt * dot(l.xz, t) > 0.0);
            let head = max(r0.w - gy_sh, 0.0) * pu;
            let head_dark = select(0.0, 1.0, view.y < 0.0);
            let sh_scale = select(1.0, 0.85, r4.y <= 0.5);
            lm_unlit = clamp((glass * glass_shade + (side * side_dark + head * head_dark) * vertical) * sh_scale, 0.0, 1.0);
        }
    }
    let dusk = look.rooms_env.x;
    if (dusk <= 0.0 || !sky_on(skyu.flags.x, SKY_LIGHTS) || frame.copy_step.z > 0.5) {
        return;
    }
    let level = skyu.bloom_w2.z * dusk;
    var in_far_crown = false;
    if (r2.z > 1.5) {
        // Salesforce Tower Role::Far (originY = base): Day for Night LED crown above 277.98 m.
        let y_crown = (world.y - m.thin_absorption) - 277.98;
        if (y_crown >= 0.0) {
            in_far_crown = true;
            let fp = max(fu * module_m, fv * storey_m);
            rm_emit = rm_emit + cl_led(lm_led4(u * module_m, y_crown, LM_LED_CROWN_M, fp), y_crown, LM_LED_CROWN_M) * (glass + 0.6 * (1.0 - glass)) * level * vertical;
        }
    } else if (r2.z > 0.5) {
        let fp = max(fu * module_m, fv * storey_m);
        // through the panels' perforation (the glass share here), the panels' faces lit 0.6 as much (the light reflected out through them).
        rm_emit = rm_emit + cl_led(lm_led4(u * module_m, world.y - m.thin_absorption, LM_LED_CROWN_M, fp), world.y - m.thin_absorption, LM_LED_CROWN_M) * (glass + 0.6 * (1.0 - glass)) * level * vertical;
    }
    if (r2.y > 0.0 && !in_far_crown) {
        let bay = max(r3.z, 1.0);
        let bc = floor(vec2<f32>(u / bay, v));
        let occ = clamp(look.rooms_env.y * r2.y, 0.0, 1.0);
        let fh = st_hash(vec2<f32>(bc.y * 3.17, 7.9) + seed);
        let floor_share = clamp(occ + (fh - 0.5) * 1.6, 0.0, 1.0);
        // tenants' zones of one to three bays.
        let run_len = 1.0 + floor(st_hash(vec2<f32>(bc.y * 1.91, 2.3) + seed) * 3.0);
        let run = floor((bc.x + 13.0 * st_hash(vec2<f32>(bc.y, 4.4) + seed)) / run_len);
        let lit = step(st_hash(vec2<f32>(run * 1.37, bc.y * 2.11) + seed), floor_share);
        let dim = (0.7 + 0.3 * st_hash(bc + 5.1 + seed)) * mix(1.0, 0.35, step(0.86, st_hash(bc + 11.7 + seed)));
        let cool = step(1.0 - look.rooms_env.w, st_hash(vec2<f32>(run, bc.y) + 17.3 + seed));
        let warm_c = vec3<f32>(1.0, 0.62, 0.34) / 0.6779;
        let cool_c = vec3<f32>(0.86, 0.93, 1.0) / 0.9200;
        let col = select(warm_c, cool_c, cool > 0.5);
// sf:AAA_BUILDINGS-
        let k = mix(lit * dim, occ * 0.78, lm_ss(0.25, 0.6, max(fu / bay, fv)));
        rm_emit = rm_emit + col * k * glass * level * max(r3.w, 0.1) * src_on();
// sf:end
// sf:AAA_BUILDINGS+
        if (SF_AAA_DETAIL) {
            // Architectural screen/beacon/crown accents (`r2.x >= 0.5` or `r5.w >= 0.5`, `#110`):
            // emit clean continuous architectural illumination (Ferry dials/arches, Embarcadero
            // outline strips, maritime pier beacons, glowing glass tower crowns).
            let accent_code = u32(round(max(r5.w, 0.0)));
            if (r2.x >= 0.5 || accent_code > 0u) {
                let col_acc = lm_aaa_night_accent(accent_code);
                let acc_gain = select(1.0, 1.45, accent_code == 1u);
                rm_emit = rm_emit + col_acc * glass * level * max(r3.w, 0.1) * acc_gain * src_on();
            } else if (WL_ON) {
                let fw = abs(dpx) + abs(dpy);
                rm_emit = rm_emit + lm_rule_light(m, world, n, length(fw.xz), fw.y) * glass * level * lm_rule_unit(r3.w) * lm_crown_glow(world, n, r2.y, v, fv, length(abs(dpx.xz) + abs(dpy.xz)));
            } else {
                // Multi-scale irregular office/residential tenant suites surviving at 1.5-4 km:
                // never collapses to a uniform per-floor neon blind at Bay Bridge distance.
                let face_s = seed + vec2<f32>(floor(atan2(n.z, n.x) * 2.546 + 0.5) * 1.31, 0.0);
                let wing_m = mix(14.0, 26.0, st_hash(vec2<f32>(bc.y * 2.31, 6.1) + face_s));
                let u_m = u * module_m;
                let fu_m = fu * module_m;
                let wing = floor(u_m / wing_m + st_hash(vec2<f32>(bc.y * 1.73, 9.7) + face_s) * 5.0);
                let wing_h = st_hash(vec2<f32>(wing * 1.49, bc.y * 2.77) + face_s);
                let f_act = smoothstep(0.18, 0.88, floor_share);
                let wing_lit = step(wing_h, clamp(f_act * 0.62 + 0.06, 0.04, 0.68));
                let sub_lit = wing_lit * step(st_hash(vec2<f32>(run * 1.37, bc.y * 2.11) + face_s), 0.76)
                    + (1.0 - wing_lit) * step(st_hash(vec2<f32>(run * 1.37, bc.y * 2.11) + face_s), 0.055 * f_act + 0.015);
                let b_dim = mix(0.32, 1.08, st_hash(bc + 5.1 + face_s) * (0.5 + 0.5 * st_hash(vec2<f32>(wing, bc.y) + 12.3 + face_s)))
                    * mix(1.0, 0.34, step(0.78, st_hash(bc + 11.7 + face_s)));
                let a_bay = lm_ss(0.25, 0.65, fu / bay);
                let a_run = lm_ss(0.35, 0.90, fu / (bay * run_len));
                let a_wing = lm_ss(0.75, 1.55, fu_m / wing_m);
                let a_fl = lm_ss(0.65, 1.35, fv);
                let v_run = sub_lit * 0.74;
                let v_wing = wing_lit * 0.56 + (1.0 - wing_lit) * (0.04 * f_act + 0.012);
                let v_fl = floor_share * 0.36 + 0.015;
                var ka = mix(mix(mix(sub_lit * b_dim, v_run, a_bay), v_wing, a_run), v_fl, a_wing);
                ka = mix(ka, occ * 0.38, a_fl);
                let bld_h = st_hash(seed * vec2<f32>(3.17, 5.71) + vec2<f32>(1.9, 4.3));
                let suite_h = mix(st_hash(vec2<f32>(run, bc.y) + 17.3 + face_s), st_hash(vec2<f32>(wing, bc.y) + 21.7 + face_s), a_run);
                let cw_n = lm_ss(0.35, 0.68, r0.z * r0.w);
                let col_a = lm_aaa_night_col(bld_h, suite_h, cw_n, r5.z);
                var lit_glazing = glass;
                // The landmark pipeline folds out the kit-room shader. Its shared
                // room-depth switch still controls these authored office facades.
                if ((skyu.flags.x & SKY_ROOM_DEPTH) != 0u && glass > 0.0) {
                    // Project through the glazing into one tenant bay. A low observer
                    // sees the ceiling, an oblique observer the nearer partition. Only
                    // transparent pane area can carry the light out of the room.
                    let size = vec2<f32>(bay * module_m, storey_m);
                    let origin = fract(vec2<f32>(u / bay, v)) * size;
                    let ray = -vec2<f32>(dot(view.xz, t), view.y) / vn;
                    let boundary = select(vec2<f32>(0.0), size, ray > vec2<f32>(0.0));
                    let wall_dist = abs(boundary - origin) / max(abs(ray), vec2<f32>(0.0001));
                    let travel = min(min(wall_dist.x, wall_dist.y), size.x);
                    let inside = clamp((origin + ray * travel) / size, vec2<f32>(0.0), vec2<f32>(1.0));
                    let ceiling = lm_ss(0.72, 0.98, inside.y);
                    let away_from_side = lm_ss(0.0, max(fu / bay, 0.04), min(inside.x, 1.0 - inside.x));
                    let room = mix(0.24, 0.76, inside.y) + ceiling * mix(0.14, 0.50, away_from_side);
                    let through = 1.0 - pow(1.0 - clamp(vn, 0.0, 1.0), 5.0);
                    let aperture = select(glass, aaa_glass_cov, SF_AAA_BRDF);
                    lit_glazing = aperture * through * mix(room, 0.72, max(a_bay, a_fl));
                }
                var pane_mod4 = 1.0;
                if (SF_PHOTOREAL) {
                    // Subtle ceiling-to-sill interior luminance gradient + partial horizontal/vertical
                    // blinds & desk-zone falloff on distant night tower office panes (card6 Pin 6).
                    let u_p4 = clamp((fract(u) - 0.5 * (1.0 - r0.z)) / max(r0.z, 0.15), 0.0, 1.0);
                    let v_p4 = clamp((fract(v) - 0.5 * (1.0 - r0.w)) / max(r0.w, 0.15), 0.0, 1.0);
                    let cg4 = (0.50 + 0.64 * lm_ss(0.08, 0.88, v_p4)) * (1.0 - 0.18 * lm_ss(0.88, 1.0, v_p4));
                    let run_s4 = vec2<f32>(run * 2.13, bc.y * 3.41) + face_s;
                    let bd4 = select(0.0, mix(0.24, 0.72, st_hash(run_s4 + 19.7)), st_hash(run_s4 + 27.3) < 0.48);
                    let ib4 = lm_ss(1.0 - bd4 - 0.04, 1.0 - bd4 + 0.04, v_p4) * step(0.05, bd4);
                    let vb4 = mix(0.74, 1.0, lm_ss(0.0, 0.16, min(u_p4, 1.0 - u_p4)));
                    let vs4 = 0.85 + 0.15 * sin((u_p4 * 7.0 + st_hash(bc + 41.9 + face_s) * 3.14) * 6.2831853);
                    let desk4 = mix(0.70 + 0.30 * st_hash(bc + 53.1 + face_s), 1.0, lm_ss(0.18, 0.42, v_p4));
                    let a_p4 = max(a_bay, a_fl);
                    pane_mod4 = mix(1.0, clamp(mix(cg4 * vb4, cg4 * 0.46 * vs4, ib4) * desk4, 0.24, 1.24), 1.0 - a_p4);
                }
                rm_emit = rm_emit + col_a * (ka * pane_mod4) * lit_glazing * level * max(r3.w, 0.1) * 0.92 * src_on();
            }
        } else if (WL_ON) {
            // the landmark class folds `SF_AAA_DETAIL` (look.rs `landmark_class_source`), so its towers land here
            let fw = abs(dpx) + abs(dpy);
            rm_emit = rm_emit + lm_rule_light(m, world, n, length(fw.xz), fw.y) * glass * level * lm_rule_unit(r3.w) * lm_crown_glow(world, n, r2.y, v, fv, length(abs(dpx.xz) + abs(dpy.xz)));
        } else {
            let k = mix(lit * dim, occ * 0.78, lm_ss(0.25, 0.6, max(fu / bay, fv)));
            rm_emit = rm_emit + col * k * glass * level * max(r3.w, 0.1) * src_on();
        }
// sf:end
    }
}

// `lm_flood3`: a floodlit material lit by its projector rig (`base`: first
// projector, the rig's origin y, count; LM_PROJ three rows a projector:
// offset from (anchor x, origin y, anchor z) and axis cd, aim and cos of
// the field angle, cos of the beam angle, spill share, interior flag,
// colour-temperature mode in `c.w`). Each projector gives E = I(theta) N.L / d^2
// lux, I full inside the beam, smoothstepped to none at the field, plus its
// spill over the forward hemisphere; the lit surface's radiance is
// E (albedo (1 - metal) / pi + GGX), tinted per projector (`c.w`: 0 default
// `LM_TOWER_FLOOD_RGB`, 1 5000K cool-neutral architectural LED white, 2 2800K
// golden-amber sunburst, 3 5200K crisp architectural white, 4 pure neutral
// white `[1, 1, 1]`), in the night lighting's units (lamp_k a lux), times the
// scene AO. An interior / two-sided projector (`c.z > 0.5`) lights a surface
// with |N.L|, E albedo / pi.
fn lm_flood3(s: ptr<function, Surface>, m: Material, world: vec3<f32>) {
    if ((m.flags & LM_F_FLOOD) == 0u) {
        return;
    }
    let dusk = look.rooms_env.x;
    if (dusk <= 0.0 || !sky_on(skyu.flags.x, SKY_LIGHTS) || frame.copy_step.z > 0.5) {
        return;
    }
    let first = u32(max(m.base.x, 0.0) + 0.5);
    let count = u32(max(m.base.z, 0.0) + 0.5);
    let origin = vec3<f32>(m.params.z, m.base.y, m.params.w);
    let nn = (*s).n;
    let v = normalize(frame.cam_pos.xyz - world);
    let diffuse = (*s).albedo * (1.0 - (*s).metal);
    let f0 = mix(vec3<f32>(0.04), (*s).albedo, (*s).metal);
    let rough = clamp((*s).rough, 0.05, 1.0);
    var lo = vec3<f32>(0.0);
    var lens = vec3<f32>(0.0);
    for (var k = first; k < min(first + count, LM_PROJ_COUNT); k = k + 1u) {
        let a = LM_PROJ[3u * k];
        let b = LM_PROJ[3u * k + 1u];
        let c = LM_PROJ[3u * k + 2u];
        let d = origin + a.xyz - world;
        // (`--true-sources`) this lamp's own lens (eo-landmarks set.rs `flood_fittings`):
        // its candela over 0.03 m2
        if (TRUE_SOURCES && dot(d, d) < 0.03 && dot(nn, b.xyz) > 0.8) {
            lens = LM_TOWER_FLOOD_RGB * (a.w / 0.03);
            continue;
        }
        // (`--night-balance`) a floodlight has a size and stands off its wall: nearer than some
        // 5 m its light no longer grows, and it throws none on a face turned up (the ground, a step)
        let own_flood = LM_CUTOFF && c.z < 0.5;
        if (own_flood && nn.y > 0.5) {
            continue;
        }
        let l = d * inverseSqrt(max(dot(d, d), 0.25));
        let d2 = max(dot(d, d), select(0.25, 25.0, own_flood));
        let ct = dot(-l, b.xyz);
        let beam = lm_ss(b.w, c.x, ct) + c.y * step(0.0, ct);
        if (beam <= 0.0) {
            continue;
        }
        let e = a.w * beam / d2;
        var rgb = LM_TOWER_FLOOD_RGB;
        if (c.w >= 0.5) {
            if (c.w < 1.5) {
                rgb = vec3<f32>(0.96, 1.00, 1.14);
            } else if (c.w < 2.5) {
                rgb = vec3<f32>(1.42, 0.80, 0.22);
            } else if (c.w < 3.5) {
                rgb = vec3<f32>(1.00, 1.04, 1.22);
            } else {
                rgb = vec3<f32>(1.0, 1.0, 1.0);
            }
        }
        if (c.z > 0.5) {
            lo = lo + e * abs(dot(nn, l)) * (*s).albedo * rgb / LK_PI;
            continue;
        }
        let nl = dot(nn, l);
        if (nl <= 0.0) {
            continue;
        }
        lo = lo + e * nl * (diffuse / LK_PI + lk_ggx(nn, v, l, f0, rough)) * rgb;
    }
    let ao = ao_multi_bounce(ao_fetch(world).a);
    rm_emit = rm_emit + (lo * ao + lens) * skyu.bloom_w2.z * dusk * src_on();
}

fn lm_precast_height(uv: vec2<f32>, cellm: vec2<f32>) -> f32 {
    let joint = min(lm_line(uv.x, cellm.x), lm_line(uv.y, cellm.y));
    return (1.0 - lm_ss(0.0, 0.02, joint)) * -LM_PC_JOINT_DEPTH;
}

// ---- three's MaterialX Perlin noise (mx_noise_float, the TSL `noise` the
// seawall's colour node samples), as water.wgsl ports it ----
fn lm_mx_rotl(x: u32, k: u32) -> u32 {
    return (x << k) | (x >> (32u - k));
}

fn lm_mx_hash3(x: i32, y: i32, z: i32) -> u32 {
    let seed = 0xdeadbeefu + (3u << 2u) + 13u;
    var a = seed + bitcast<u32>(x);
    var b = seed + bitcast<u32>(y);
    var c = seed + bitcast<u32>(z);
    c = c ^ b;
    c = c - lm_mx_rotl(b, 14u);
    a = a ^ c;
    a = a - lm_mx_rotl(c, 11u);
    b = b ^ a;
    b = b - lm_mx_rotl(a, 25u);
    c = c ^ b;
    c = c - lm_mx_rotl(b, 16u);
    a = a ^ c;
    a = a - lm_mx_rotl(c, 4u);
    b = b ^ a;
    b = b - lm_mx_rotl(a, 14u);
    c = c ^ b;
    c = c - lm_mx_rotl(b, 24u);
    return c;
}

fn lm_mx_grad(hash: u32, x: f32, y: f32, z: f32) -> f32 {
    let h = hash & 15u;
    let u = select(y, x, h < 8u);
    let v = select(select(z, x, h == 12u || h == 14u), y, h < 4u);
    return select(u, -u, (h & 1u) != 0u) + select(v, -v, (h & 2u) != 0u);
}

fn lm_mx_fade(t: f32) -> f32 {
    return t * t * t * (t * (t * 6.0 - 15.0) + 10.0);
}

fn lm_mx_noise(p: vec3<f32>) -> f32 {
    let fl = floor(p);
    let i = vec3<i32>(fl);
    let f = p - fl;
    let u = lm_mx_fade(f.x);
    let v = lm_mx_fade(f.y);
    let w = lm_mx_fade(f.z);
    let g000 = lm_mx_grad(lm_mx_hash3(i.x, i.y, i.z), f.x, f.y, f.z);
    let g100 = lm_mx_grad(lm_mx_hash3(i.x + 1, i.y, i.z), f.x - 1.0, f.y, f.z);
    let g010 = lm_mx_grad(lm_mx_hash3(i.x, i.y + 1, i.z), f.x, f.y - 1.0, f.z);
    let g110 = lm_mx_grad(lm_mx_hash3(i.x + 1, i.y + 1, i.z), f.x - 1.0, f.y - 1.0, f.z);
    let g001 = lm_mx_grad(lm_mx_hash3(i.x, i.y, i.z + 1), f.x, f.y, f.z - 1.0);
    let g101 = lm_mx_grad(lm_mx_hash3(i.x + 1, i.y, i.z + 1), f.x - 1.0, f.y, f.z - 1.0);
    let g011 = lm_mx_grad(lm_mx_hash3(i.x, i.y + 1, i.z + 1), f.x, f.y - 1.0, f.z - 1.0);
    let g111 = lm_mx_grad(lm_mx_hash3(i.x + 1, i.y + 1, i.z + 1), f.x - 1.0, f.y - 1.0, f.z - 1.0);
    let s1 = 1.0 - u;
    let t1 = 1.0 - v;
    let r1 = 1.0 - w;
    let res = r1 * (t1 * (g000 * s1 + g100 * u) + v * (g010 * s1 + g110 * u)) + w * (t1 * (g001 * s1 + g101 * u) + v * (g011 * s1 + g111 * u));
    return 0.982 * res;
}

// Submerged grains have a mineral-water boundary. The air-facing specular
// film on the wet beach belongs on the free water surface once the tide covers it.
fn lm_cove_sediment(s: ptr<function, Surface>, wp: vec3<f32>, normal: vec3<f32>, dx: vec3<f32>, dy: vec3<f32>) {
    let depth = LM_SEA_LEVEL_Y - wp.y;
    let cover = lk_cove_weight(wp.xz * look.cove.x) * smoothstep(-0.035, 0.08, depth);
    if (cover <= 0.0) { return; }
    let p = wp.xz;
    let footprint = max(length(dx.xz), length(dy.xz));
    let deposit = st_noise(p * 0.72);
    let strand = st_noise(p * 1.8 + vec2<f32>(deposit, 0.0));
    let ripple = dot(p, vec2<f32>(2.3, 16.0)) + 3.0 * deposit + strand * 1.6;
    let crest = sin(ripple) * (1.0 - smoothstep(0.035, 0.16, footprint));
    let fine = (st_noise(p * 68.0) - 0.5) * (1.0 - smoothstep(0.004, 0.018, footprint));
    // Fines settle in the low, sheltered hollows between sand ridges.
    let silt = smoothstep(0.05, 1.45, depth + 0.54 * (deposit - 0.5) - 0.18 * crest);
    let pocket = smoothstep(0.46, 0.79, deposit * 0.58 + strand * 0.42);
    let sand = mix(vec3<f32>(0.175, 0.142, 0.099), vec3<f32>(0.087, 0.080, 0.060), silt);
    (*s).albedo = mix((*s).albedo, sand * (1.04 - 0.31 * pocket + fine * 0.20 + crest * 0.055), cover);
    (*s).rough = mix((*s).rough, 0.82 + 0.12 * silt, cover);
    let slope = cos(ripple) * 0.065 * (1.0 - silt) * (1.0 - smoothstep(0.035, 0.16, footprint));
    (*s).n = normalize(mix((*s).n, normal + vec3<f32>(-0.14 * slope, 0.0, -slope), cover));
    if (cover > 0.5) { (*s).env = ENV_SUBMERGED; }
}

// landmark-set.js `landmarkFog`: a landmark takes the scene's range fog with
// its sight distance capped at fogCapM, so it never clears with distance and
// stands on the skyline past the fog's end.
fn lm_fog_depth(m: Material, vd: f32) -> f32 {
    if ((m.flags & LM_F_LANDMARK) != 0u) {
        return min(vd, LM_FOG_CAP_M);
    }
    return vd;
}

// ---- the fifth pass (round 3's bridge finish) ----

// The tower frame at a Golden Gate point: (chainage from the nearer tower's
// centre line, lateral offset, height).
fn lm_gg_tower_local(p: vec3<f32>) -> vec3<f32> {
    let rel = p.xz - LM_GG_ORIGIN;
    let c0 = dot(rel, LM_GG_AXIS);
    let ct = select(0.0, LM_GG_SPAN, c0 > LM_GG_SPAN * 0.5);
    return vec3<f32>(c0 - ct, dot(rel, vec2<f32>(-LM_GG_AXIS.y, LM_GG_AXIS.x)), p.y);
}

// The paint's weathering (`BridgeFeatures::weathering`). Facts (goldengate.org,
// "Painting the Bridge"): the coat is renewed continuously, "routine touch up
// painting on an on-going basis" where inspections find corrosion; salt-laden
// fog attacks the film; rust "attacked the rivet heads and surfaces" from the
// bases of the towers; failures start under loosened mill scale. Acrylic
// topcoats chalk under sunlight (the degree rated by ASTM D4214). INFERRED,
// every form and amount: touch-up patches over a few plates in fresher,
// glossier, more saturated paint (`LM_WX_TOUCH` of the plate groups); the rest
// chalked by its own age, more on faces turned up; rust bloom along the rivet
// rows beside the plate seams, densest at the towers' feet and in the splash
// zone; dirt on the ledges (faces turned up); run-off streaks under the legs'
// set-backs and under the deck's edge. Each is filtered by the pixel's
// footprint to its mean, so a far member takes the mean, not noise.
const LM_WX_TOUCH: f32 = 0.12;
const LM_WX_CHALK: f32 = 0.22;
const LM_WX_RUST_P: vec2<f32> = vec2<f32>(0.04, 0.35); // rivets blooming: mean, and at the towers' feet
const LM_WX_RUST_RGB: vec3<f32> = vec3<f32>(0.115, 0.048, 0.022); // iron oxide brown (linear)
const LM_WX_LEDGE: f32 = 0.45;
const LM_WX_RUN_M: f32 = 7.0;
const LM_WX_RUN_TONE: f32 = 0.22;

fn lm_weather(s: ptr<function, Surface>, world: vec3<f32>, local: vec3<f32>, n: vec3<f32>, uv: vec2<f32>, du: vec2<f32>, dv: vec2<f32>, footprint: f32, vertical: f32) {
    let c0 = (*s).albedo;
    let up = n.y;
    let plate = vec2<f32>(LM_PS_PLATE_U, LM_PS_PLATE_V);
    // (`--steel-plates`) a plate's own chalk goes with the plate, not three plates on.
    let fp = lm_fade(footprint, select(LM_PS_PLATE_U * 3.0, LM_PS_PLATE_U, LM_STEEL_PLATES));
    let fid = floor(dot(n, vec3<f32>(1.0, 3.0, 7.0)) * 2.0 + 0.5);
    let cell = floor(uv / plate);
    let age = mix(0.5, lm_cell_hash(vec3<f32>(cell.x, cell.y, fid + 17.0)), fp);
    let grp = floor(vec2<f32>(cell.x / 3.0, cell.y / 2.0));
    let touched = select(0.0, 1.0, lm_cell_hash(vec3<f32>(grp.x, grp.y, fid + 41.0)) < LM_WX_TOUCH);
    let touch = mix(LM_WX_TOUCH, touched, fp);
    // chalk: a lighter tint of the paint's own colour and a little white (the binder gone, the pigment and extender loose).
    let chalk = LM_WX_CHALK * (0.35 + 0.65 * age) * (0.65 + 0.35 * max(up, 0.0)) * (1.0 - touch);
    var c = mix(c0, c0 * 1.3 + vec3<f32>(0.010, 0.008, 0.007), chalk);
    // A fresh patch of grey paint keeps the west span's hue.
    let golden_gate = lm_is_gg(world);
    c = mix(c, c0 * select(vec3<f32>(0.88), vec3<f32>(0.95, 0.86, 0.82), golden_gate), touch);
    // (a fresher patch keeps the coat's roughness: a glossier one reflected the bright sky at grazing
    // views as pale blotches, and no gloss value for the touch-up coat was found)
    (*s).rough = clamp((*s).rough + 0.15 * chalk, 0.3, 0.95);
    // rust bloom on the rivet rows (6 cm either side of the horizontal seams), as stain bands 5 cm high.
    let fy = abs(du.y) + abs(dv.y);
    let fx = abs(du.x) + abs(dv.x);
    let rows = lm_lines(uv.y - 0.06, fy, LM_PS_PLATE_V, 0.05) + lm_lines(uv.y + 0.06, fy, LM_PS_PLATE_V, 0.05);
    let foot = 1.0 - lm_ss(LM_SEA_LEVEL_Y + 6.0, LM_SEA_LEVEL_Y + 40.0, world.y);
    let p_rust = mix(LM_WX_RUST_P.x, LM_WX_RUST_P.y, foot) * (1.0 - touch);
    let rivet = floor(uv.x / LM_PS_RIVET_PITCH);
    let is_on = select(0.0, 1.0, lm_cell_hash(vec3<f32>(rivet, floor(uv.y / LM_PS_PLATE_V * 2.0 + 0.5), fid + 5.0)) < p_rust);
    let spot = mix(p_rust, is_on, lm_fade(fx, LM_PS_RIVET_PITCH));
    let rust_seen = select(1.0, mix(1.0, lm_fade(fy, 0.5), LM_SP_K), LM_STEEL_PLATES);
    c = mix(c, LM_WX_RUST_RGB, clamp(rows * spot * 0.85 * vertical * rust_seen, 0.0, 1.0));
    // dirt on the ledges.
    let ledge = LM_WX_LEDGE * lm_ss(0.55, 0.95, up) * (0.65 + 0.35 * lm_noise(local / 1.7 + vec3<f32>(2.2, 0.0, 9.1)));
    c = mix(c, c * 0.5 + vec3<f32>(0.012, 0.010, 0.008), ledge);
    // run-off under the ledge above: a leg's set-back top (in a tower's plan box) or the deck's edge.
    var drop = 1e4;
    if (golden_gate) {
        drop = lm_gg_drop(world);
    } else {
        // Rain drains from the nearest deck edge above the member.
        let rel = world.xz - LM_BAY_ORIGIN;
        let c = dot(rel, LM_BAY_AXIS);
        let across = abs(dot(rel, vec2f(-LM_BAY_AXIS.y, LM_BAY_AXIS.x)));
        let dh = lm_bay_deck_top(c) - world.y;
        if (c > LM_BAY_DECK[0] && c < LM_BAY_DECK[1] && dh > 0.0 && abs(across - LM_BAY_DECK[7]) < LM_PS_PLATE_U) {
            drop = select(dh, dh - LM_BAY_DECK[6], dh > LM_BAY_DECK[6]);
        }
    }
    let fr = lm_fade(footprint, 1.2);
    let stripes = mix(0.5, lm_ss(-0.1, 0.6, lm_noise(vec3<f32>(uv.x * 0.9, world.y * 0.025, 6.3))), fr);
    let run = LM_WX_RUN_TONE * exp(-drop / LM_WX_RUN_M) * stripes * vertical * select(1.0, 1.0 - LM_SP_CALM * LM_SP_K, LM_STEEL_PLATES);
    c = c * (1.0 - run);
    (*s).albedo = c;
}

// The height of a Golden Gate steel point under the ledge above it: a leg's
// set-back top (in a tower's plan box) or the deck's edge (1e4 under neither).
fn lm_gg_drop(world: vec3<f32>) -> f32 {
    let t = lm_gg_tower_local(world);
    var drop = 1e4;
    if (abs(t.x) < LM_GG_HALF_ALONG + 1.0 && abs(abs(t.y) - LM_GG_HP) < LM_GG_HALF_ACROSS + 1.0) {
        for (var i = 0u; i + 1u < LM_GG_STAGE_N; i = i + 1u) {
            let top = LM_GG_STAGES[i].y;
            if (top > world.y) {
                drop = min(drop, top - world.y);
            }
        }
    } else {
        let deck = lm_gg_deck_top(dot(world.xz - LM_GG_ORIGIN, LM_GG_AXIS));
        if (deck > world.y) {
            drop = deck - world.y;
        }
    }
    return drop;
}

// The concrete's age (`BridgeFeatures::concrete2`): rough-board-formed
// (Strauss 1937) and cast in lifts, each lift's own tone (each pour's mix and
// its curing), lime leached at the lift joints and run down the face as pale
// streaks (efflorescence), and dark weathering streaks down the faces where
// the run-off from the tops carries dirt and the salt fog's growth.
// INFERRED: the lift height (`LM_CO_LIFT_M`, the export's), the tones and lengths.
// The cited albedo (golden_gate.rs `CONCRETE2_LUMINANCE`) is already a
// weathered concrete's, so every term here is zero-mean: each stain divides
// by its own mean (the value noise's, measured over 600,000 samples:
// `LM_CO_MEAN_*`), and so does the round-2 streak's darkening the caller laid
// down (its mean |noise| x `LM_CO_STREAK_TONE`); a face's mean albedo, near
// or far, is the cited one (the wet band at the tide stays the tide's).
const LM_CO_MEAN_DIRT: f32 = 0.286; // E[ss(-0.2, 0.7, noise)]
const LM_CO_MEAN_BROAD: f32 = 0.295; // E[ss(-0.3, 0.8, noise)]
const LM_CO_MEAN_LEACH: f32 = 0.295; // E[ss(0.35, 0.9, noise / 2 + 1 / 2)]
const LM_CO_MEAN_ABS_NOISE: f32 = 0.303; // E[|noise|]
fn lm_concrete_age(s: ptr<function, Surface>, world: vec3<f32>, n: vec3<f32>, uv: vec2<f32>, du: vec2<f32>, dv: vec2<f32>, footprint: f32, vertical: f32) {
    let lift = floor(world.y / LM_CO_LIFT_M);
    let fid = floor(dot(n, vec3<f32>(1.0, 3.0, 7.0)) * 2.0 + 0.5);
    let fl = lm_fade(footprint, LM_CO_LIFT_M);
    let lift_tone = mix(0.0, (lm_cell_hash(vec3<f32>(lift, fid, 23.0)) - 0.5) * 0.10, fl) * vertical;
    let below = mix(0.25, pow(fract(world.y / LM_CO_LIFT_M), 3.0), fl); // 1 just under a joint, 0 at the next; E = 1/4
    let fs = lm_fade(footprint, 0.6);
    let leach_k = 0.10 * vertical;
    let leach = (mix(LM_CO_MEAN_LEACH, lm_ss(0.35, 0.9, lm_noise(vec3<f32>(uv.x * 2.1, lift * 1.7, 12.5)) * 0.5 + 0.5), fs) * below - LM_CO_MEAN_LEACH * 0.25) * leach_k;
    let dirt_k = 0.22 * vertical;
    let dirt = mix(LM_CO_MEAN_DIRT, lm_ss(-0.2, 0.7, lm_noise(vec3<f32>(uv.x * 0.7, world.y * 0.018, 31.0))), lm_fade(footprint, 1.5)) * dirt_k;
    // the same weathering at the wall's scale (bands some 5-10 m across, faded with height over 40 m), so a
    // housing's wall seen from hundreds of metres keeps its staining where the fine streaks have gone to their mean.
    let broad_k = 0.16 * vertical;
    let broad = mix(LM_CO_MEAN_BROAD, lm_ss(-0.3, 0.8, lm_noise(vec3<f32>(uv.x * 0.12, world.y * 0.012, 47.0))), lm_fade(footprint, 8.0)) * broad_k;
    let norm = (1.0 - LM_CO_MEAN_DIRT * dirt_k) * (1.0 - LM_CO_MEAN_BROAD * broad_k) * (1.0 - LM_CO_MEAN_ABS_NOISE * LM_CO_STREAK_TONE * vertical);
    let c = (*s).albedo;
    (*s).albedo = max(c * (1.0 + lift_tone) * (1.0 - dirt) * (1.0 - broad) / norm + vec3<f32>(0.05, 0.05, 0.048) * leach, vec3<f32>(0.0));
}

// The share of a face's sky that two parallel fins `d` deep, standing `x0`
// and `x1` to either side of the point and as tall as the face, take
// (Howell's differential element to a perpendicular semi-infinite plate,
// each 0.5 (1 - x / sqrt(x^2 + d^2))).
fn lm_fin_occ(x: f32, d: f32) -> f32 {
    let xx = max(x, 0.0);
    return 0.5 * (1.0 - xx / sqrt(xx * xx + d * d));
}

// The light through a recess: a point `t` across a channel [a, b] on a face
// `depth` deep (the channel's walls standing out of the face), the key
// direction's components (along the face's normal `ln`, across the channel
// `lt`); a soft edge `ws` wide. 1 where the ray to the sun clears the walls.
fn lm_channel_key(t: f32, a: f32, b: f32, depth: f32, ln: f32, lt: f32, ws: f32) -> f32 {
    if (ln <= 1e-3) {
        return 1.0;
    }
    let te = t + lt / ln * depth;
    return lm_ss(a - ws, a + ws, te) * (1.0 - lm_ss(b - ws, b + ws, te));
}

// The legs' recessed panels (golden_gate/legs.rs `face_runs`, mirrored): the
// run of a face `hw` either side that holds `t` as (from, to, recessed).
fn lm_leg_run(t: f32, hw: f32) -> vec3<f32> {
    let w = 2.0 * hw;
    let n = max(round(w / LM_GG_CELL_M), 3.0);
    let m = w / n;
    let panels = max(ceil((n - 1.0) / (LM_GG_PANEL_MAX + 1.0)), 1.0);
    let wp = (n - (panels + 1.0)) / panels;
    let x = t + hw; // from the face's start
    let unitw = m + wp * m;
    let k = floor(x / unitw);
    let r = x - k * unitw;
    if (k >= panels || r < m) {
        return vec3<f32>(0.0, 0.0, 0.0);
    }
    let a = -hw + k * unitw + m;
    return vec3<f32>(a, a + wp * m, 1.0);
}

// A Golden Gate tower face's own sun shadow and sky occlusion past the
// shadow maps (`BridgeFeatures::leg_cells`): on a leg's recessed panel the
// panel's two pilasters; on a portal casing's face the legs standing proud of
// it, the lip over it and its ribs. (key visibility, sky visibility).
fn lm_gg_self_shade(p: vec3<f32>, n: vec3<f32>, footprint: f32) -> vec2<f32> {
    let t = lm_gg_tower_local(p);
    let ax = vec3<f32>(LM_GG_AXIS.x, 0.0, LM_GG_AXIS.y);
    let ac = vec3<f32>(-LM_GG_AXIS.y, 0.0, LM_GG_AXIS.x);
    let nc = dot(n, ax);
    let ns = dot(n, ac);
    let l = look.key_dir.xyz;
    let ws = max(footprint, 0.03);
    if (abs(t.x) > LM_GG_HALF_ALONG + 1.0 || abs(t.y) > LM_GG_HP + LM_GG_HALF_ACROSS + 1.0 || t.z < LM_GG_STAGES[0].x || t.z > LM_GG_STAGES[LM_GG_STAGE_N - 1u].y + 0.5) {
        return vec2<f32>(1.0);
    }
    // the portal casings (between the legs' inner faces, a face turned along the span).
    if (abs(nc) > 0.9) {
        for (var i = 0u; i < LM_GG_CASING_N; i = i + 1u) {
            let cs = LM_GG_CASINGS[i];
            if (t.z < cs.x || t.z > cs.y || abs(t.y) > cs.w || abs(t.x) > cs.z + LM_GG_RIB.x + 0.05) {
                continue;
            }
            let on_rib = abs(t.x) > cs.z + 0.5 * LM_GG_RIB.x;
            let ln = dot(l, ax) * sign(nc);
            let lt = dot(l, ac);
            let setb = select(LM_GG_CASE_SET, LM_GG_CASE_SET - LM_GG_RIB.x, on_rib);
            // the legs, either side.
            var key = lm_channel_key(t.y, -cs.w, cs.w, setb, ln, lt, ws);
            var occ = lm_fin_occ(cs.w - t.y, setb) + lm_fin_occ(cs.w + t.y, setb);
            // the lip over the face (its underside at cs.y - lip height, standing out lip proud).
            let under = cs.y - LM_GG_LIP.x;
            let lo = select(LM_GG_LIP.y + LM_GG_RIB.x, LM_GG_LIP.y, on_rib);
            if (t.z < under) {
                if (ln > 1e-3) {
                    key = key * (1.0 - lm_ss(under - ws, under + ws, t.z + l.y / ln * lo));
                }
                occ = occ + lm_fin_occ(under - t.z, lo);
            }
            if (!on_rib) {
                // the ribs (centred on the casing; laid as golden_gate.rs `portal_ribs`).
                let nr = max(floor((2.0 * cs.w - LM_GG_RIB.y) / LM_GG_RIB.z), 1.0);
                let first = -nr * LM_GG_RIB.z * 0.5;
                let k = clamp(floor((t.y - first) / LM_GG_RIB.z), 0.0, nr - 1.0);
                let a = first + k * LM_GG_RIB.z + 0.5 * LM_GG_RIB.y;
                let b = first + (k + 1.0) * LM_GG_RIB.z - 0.5 * LM_GG_RIB.y;
                if (t.y > a && t.y < b) {
                    key = key * lm_channel_key(t.y, a, b, LM_GG_RIB.x, ln, lt, ws);
                    occ = occ + lm_fin_occ(t.y - a, LM_GG_RIB.x) + lm_fin_occ(b - t.y, LM_GG_RIB.x);
                }
            }
            return vec2<f32>(key, clamp(1.0 - occ, 0.0, 1.0));
        }
    }
    // a leg's face: the stage the point is in.
    var st = LM_GG_STAGES[0];
    for (var i = 0u; i < LM_GG_STAGE_N; i = i + 1u) {
        if (t.z >= LM_GG_STAGES[i].x) {
            st = LM_GG_STAGES[i];
        }
    }
    let leg_s = select(-LM_GG_HP, LM_GG_HP, t.y > 0.0);
    let ls = t.y - leg_s;
    var tf = 0.0;
    var hw = 0.0;
    var depth = 0.0;
    var ln = 0.0;
    var lt = 0.0;
    if (abs(nc) > 0.9) {
        tf = ls;
        hw = st.z;
        depth = st.w - abs(t.x);
        ln = dot(l, ax) * sign(nc);
        lt = dot(l, ac);
    } else if (abs(ns) > 0.9) {
        tf = t.x;
        hw = st.w;
        depth = st.z - abs(ls);
        ln = dot(l, ac) * sign(ns);
        lt = dot(l, ax);
    } else {
        return vec2<f32>(1.0);
    }
    if (abs(tf) > hw + 0.05 || depth < 0.5 * LM_GG_RECESS_M || depth > LM_GG_RECESS_M + 0.05) {
        return vec2<f32>(1.0); // a pilaster's face, a wall of a recess, or not on the leg
    }
    let run = lm_leg_run(tf, hw);
    if (run.z < 0.5) {
        return vec2<f32>(1.0);
    }
    let key = lm_channel_key(tf, run.x, run.y, LM_GG_RECESS_M, ln, lt, ws);
    let occ = lm_fin_occ(tf - run.x, LM_GG_RECESS_M) + lm_fin_occ(run.y - tf, LM_GG_RECESS_M);
    return vec2<f32>(key, clamp(1.0 - occ, 0.0, 1.0));
}

// The radiance probe (EO_BRIDGE_PROBE = a mask; a debugging view, never on
// by default): a Golden Gate painted surface keeps only the terms its mask
// names, recomputed as look_light computes them (1 the sun's diffuse and
// rim, 2 the sun's specular, 4 the sky's diffuse (hemisphere, ambient,
// environment), 8 the sky's specular, 16 the sea's bounce, 32 the scene's
// bounce), the rest of the frame unchanged (the atmosphere still laid over
// it). Mask 63 redraws the surface as it is. look_light's own terms are
// zeroed (no albedo, no occlusion, no key or rim) and the kept ones ride on
// the emission slot.
fn lm_probe(s: ptr<function, Surface>, world: vec3<f32>, ng: vec3<f32>) {
    let mask = LM_PROBE;
    let sf = *s;
    let n = sf.n;
    let v = normalize(look.cam_pos.xyz - world);
    let diffuse = sf.albedo;
    let f0 = vec3<f32>(0.04);
    let rough = sf.rough;
    let env_i = mix(look.ambient.w * ST_ENV_PAINTED_METAL, 1.0, lk_phys());
    let l = look.key_dir.xyz;
    let nl = max(dot(n, l), 0.0);
    var key = vec3<f32>(0.0);
    if (nl > 0.0 && dot(ng, l) > -0.05) {
        key = look.key.xyz * nl * lk_shadow(world, ng) * sky_cloud_transmittance(world) * sky_contact_shadow(world, ng) * lm_key_vis;
    }
    let rim = look.rim.xyz * max(dot(n, look.rim_dir.xyz), 0.0) * lm_rim_vis;
    var out = vec3<f32>(0.0);
    if ((mask & 1u) != 0u) {
        out = out + (key + rim) * diffuse / LK_PI;
    }
    if ((mask & 2u) != 0u) {
        out = out + key * lk_ggx(n, v, l, f0, rough) + rim * lk_ggx(n, v, look.rim_dir.xyz, f0, rough);
    }
    let nv = max(dot(n, v), 1e-4);
    let dfg = lk_dfg(nv, rough);
    let fss = f0 * dfg.x + vec3<f32>(dfg.y);
    var ao4 = vec4<f32>(0.0, 0.0, 0.0, 1.0);
    if (frame.copy_step.z < 0.5) {
        ao4 = ao_fetch(world);
    }
    let ao = sf.ao * ao_multi_bounce(ao4.a);
    if ((mask & 4u) != 0u) {
        let hemi = mix(look.hemi_ground.xyz, look.hemi_sky.xyz, n.y * 0.5 + 0.5);
        var env_e = lk_sh(n);
        if (fa_probe_on() && (fa_run() & 16u) != 0u) {
            env_e = fa_probe_irradiance(n);
        }
        out = out + (hemi + look.ambient.xyz + env_e * env_i) * diffuse / LK_PI * (vec3<f32>(1.0) - fss) * ao;
    }
    if ((mask & 8u) != 0u) {
        let r = reflect(-v, n);
        var rad = lk_sh(r) / LK_PI;
        let sharp = 1.0 - lk_smooth(0.15, 0.5, rough);
        if (fa_probe_on()) {
            rad = fa_probe_sample(r, fa_probe_lod(rough));
        } else if (sharp > 0.0) {
            rad = mix(rad, lk_sky_spec(r, lk_sky_sample(r)), sharp);
        }
        let spec_occ = clamp(pow(nv + ao, exp2(-16.0 * rough - 1.0)) - 1.0 + ao, 0.0, 1.0);
        let ssr = sky_ssr(world, n, v, rough);
        out = out + mix(rad * env_i, ssr.rgb, ssr.a) * fss * spec_occ;
    }
    if ((mask & 32u) != 0u) {
        out = out + ao4.rgb * diffuse;
    }
    // the sea's bounce already sits on the emission slot (lm_surface): take it off unless kept.
    if ((mask & 16u) == 0u) {
        rm_emit = rm_emit - lm_bridge_bounce(world, n, diffuse, sf.ao);
    }
    rm_emit = rm_emit + out;
    (*s).albedo = vec3<f32>(0.0);
    (*s).ao = 0.0;
    lm_key_vis = 0.0;
    lm_rim_vis = 0.0;
}

// ---- the sixth pass: the Golden Gate's aging (eo-landmarks golden_gate/aging.rs,
// where every value's source is given; `BridgeFeatures::matte` .. `concrete_age`,
// `--no-gg-aging`). Every pattern is anchored in the world and filtered by the
// pixel's footprint to its mean before it could alias (`lm_fade`), so a member
// far off takes the mean, not noise; the sizes are a few metres, to read at
// 300-800 m. ----

// The means of the value noise's smoothsteps the patterns use (2,000,000 samples).
const LM_AGE_MEAN_SS_0_06: f32 = 0.2351; // E[ss(0.0, 0.6, noise)]
const LM_AGE_MEAN_SS_03_08: f32 = 0.0823; // E[ss(0.3, 0.8, noise)]

// Where a Golden Gate steel point stands under the roadway (`underside`):
// (x) how far it is inside the truss or sheltered under the deck (1 inside
// the two truss planes, on a plane's inner face or turned down under the
// deck; 0 in the open); (y) the sun's share the near truss plane's lattice
// lets through to it, where the ray to the sun leaves the truss through a
// side plane under the deck (the deck itself is `lm_deck_key`'s); (z) the
// sky's share the two planes leave it. The towers' legs, which pass through
// the deck, are in the open.
// The deck's centre line's offset across the straight frame at chainage c (the approaches' curve).
fn lm_gg_offset(c: f32) -> f32 {
    let x = clamp((c - LM_GG_OFFSET_C.x) / max(LM_GG_OFFSET_C.y - LM_GG_OFFSET_C.x, 1e-3), 0.0, 1.0) * 95.0;
    let i = min(u32(floor(x)), 94u);
    return mix(LM_GG_OFFSET[i], LM_GG_OFFSET[i + 1u], x - f32(i));
}

fn lm_gg_under(p: vec3<f32>, n: vec3<f32>) -> vec3<f32> {
    let open = vec3<f32>(0.0, 1.0, 1.0);
    let across = vec2<f32>(-LM_GG_AXIS.y, LM_GG_AXIS.x);
    let rel = p.xz - LM_GG_ORIGIN;
    let c = dot(rel, LM_GG_AXIS);
    let u = dot(rel, across) - lm_gg_offset(c);
    // (the members built off the deck's edge, the arch's ribs and the bents' columns, stand a few metres out)
    if (c < LM_GG_DECK[0] || c > LM_GG_DECK[5] || abs(u) > max(LM_GG_DECK[7], LM_GG_HP) + 4.0) {
        return open;
    }
    let deck = lm_gg_deck_top(c) - 0.3;
    if (deck - p.y < 0.3) {
        return open;
    }
    // (a leg's widest stage, its base, and the struts between the legs)
    let t = lm_gg_tower_local(p);
    let leg = max(LM_GG_STAGES[0].zw, vec2<f32>(LM_GG_HALF_ACROSS, LM_GG_HALF_ALONG)) + 0.5;
    if (abs(t.x) < leg.y && abs(t.y) < LM_GG_HP + leg.x) {
        return open;
    }
    let hp = LM_GG_HP;
    let inward = -sign(u) * dot(n.xz, across);
    let inside = 1.0 - lm_ss(hp - 0.9, hp - 0.2, abs(u));
    let inner_face = select(0.0, 1.0, inward > 0.3 && abs(u) < hp + 1.0);
    let down = lm_ss(-0.2, -0.7, n.y);
    // the outer faces under the deck's edge take part of it (the roadway's run-off drains over them).
    let shelter = max(max(max(inside, inner_face), down), LM_AGE_UNDER_OUTER);
    // the sun through a side plane.
    let l = look.key_dir.xyz;
    let lu = dot(l.xz, across);
    var key = 1.0;
    if (abs(lu) > 1e-3 && l.y > 0.02) {
        let tt = (sign(lu) * hp - u) / lu;
        if (tt * abs(lu) > 0.4 && p.y + l.y * tt < deck) {
            key = LM_AGE_LATTICE_T;
        }
    }
    let sky = mix(1.0, LM_AGE_UNDER_SKY, max(inside, inner_face));
    return vec3<f32>(shelter, key, sky);
}

// The Golden Gate coat's age (`fade`, `grime`, `underside`): the chalk by the
// coat's age and exposure, the age's wander over sections and its repainted
// stretches, the run-off streaks, the salt at the towers' feet and the dirt
// under the deck. `shelter` is lm_gg_under's (x).
fn lm_gg_age_paint(s: ptr<function, Surface>, world: vec3<f32>, n: vec3<f32>, uv: vec2<f32>, footprint: f32, vertical: f32, shelter_in: f32) {
    var c = (*s).albedo;
    let fid = floor(dot(n, vec3<f32>(1.0, 3.0, 7.0)) * 2.0 + 0.5);
    var age = 0.5;
    var tone = 0.0;
    if (LM_AGE_GRIME_ON) {
        // the age's wander, a section a few metres across; a stretch repainted (fresh, darker, fuller).
        let fa = lm_fade(footprint, LM_AGE_PATCH_M.x * 2.0);
        let na = lm_noise(vec3<f32>(uv.x / LM_AGE_PATCH_M.x, uv.y / LM_AGE_PATCH_M.y, fid * 1.37 + 3.1));
        age = 0.5 + 0.5 * clamp(na / 0.6, -1.0, 1.0) * fa;
        tone = lm_noise(vec3<f32>(uv.x / (LM_AGE_PATCH_M.x * 1.6), uv.y / (LM_AGE_PATCH_M.y * 0.7), fid * 2.11 + 9.7)) / 0.6 * LM_AGE_TONE * fa;
        let cell = floor(uv / LM_AGE_REPAINT_M);
        let fresh = select(0.0, 1.0, lm_cell_hash(vec3<f32>(cell.x, cell.y, fid + 71.0)) < LM_AGE_REPAINT_SHARE);
        let fr = mix(LM_AGE_REPAINT_SHARE, fresh, lm_fade(footprint, LM_AGE_REPAINT_M.x));
        age = mix(age, 0.05, fr);
        tone = tone + fr * LM_AGE_REPAINT_TONE;
    }
    if (LM_AGE_FADE_ON) {
        // chalk: most on faces in the open and turned up, least where sheltered; by the coat's age.
        let shelter = max(shelter_in, lm_ss(-0.2, -0.7, n.y));
        let expo = mix(1.0, LM_AGE_CHALK_SHELTER, shelter) * (0.85 + 0.3 * max(n.y, 0.0));
        let k = LM_AGE_CHALK * expo * (0.3 + 1.4 * age);
        c = mix(c, LM_AGE_CHALK_RGB, clamp(k, 0.0, 1.0));
    }
    if (LM_AGE_GRIME_ON) {
        // (`--steel-plates`) the soft section tone at a third: it read as stained cloth.
        c = c * (1.0 + tone * select(1.0, 1.0 - 0.65 * LM_SP_K, LM_STEEL_PLATES));
        // run-off streaks down the vertical faces, strongest under the ledge above, some rust-brown.
        let drop = lm_gg_drop(world);
        let fs = lm_fade(footprint, LM_AGE_STREAK_M.x);
        let sn = lm_noise(vec3<f32>(uv.x / LM_AGE_STREAK_M.x, world.y / LM_AGE_STREAK_M.y, fid + 23.0));
        let st = mix(LM_AGE_MEAN_SS_0_06, lm_ss(0.0, 0.6, sn), fs);
        let k = LM_AGE_STREAK_TONE * st * (0.5 + 0.5 * exp(-drop / LM_AGE_STREAK_DECAY_M)) * vertical * select(1.0, 1.0 - LM_SP_CALM * LM_SP_K, LM_STEEL_PLATES);
        let rn = lm_noise(vec3<f32>(uv.x / (LM_AGE_STREAK_M.x * 3.0), world.y / LM_AGE_STREAK_M.y, fid + 41.0));
        let rust = LM_AGE_STREAK_RUST * mix(0.5, lm_ss(-0.2, 0.4, rn), fs);
        c = mix(c * (1.0 - k), LM_WX_RUST_RGB, k * rust);
        // salt and soot at the feet.
        c = c * mix(LM_AGE_BASE_TONE, 1.0, lm_ss(LM_SEA_LEVEL_Y, LM_SEA_LEVEL_Y + LM_AGE_BASE_M, world.y));
    }
    if (LM_AGE_UNDER_ON) {
        // the dirt under the deck that no rain washes off.
        c = c * mix(1.0, LM_AGE_UNDER_DIRT, shelter_in);
    }
    (*s).albedo = c;
}

// The far item (the towers past the near items' range) at the coat's mean
// age: its paint (told from its concrete by the red) chalked, its finish flat.
fn lm_gg_age_far(s: ptr<function, Surface>, n: vec3<f32>) {
    let a = (*s).albedo;
    let paint = a.x > 2.0 * a.y;
    if (LM_AGE_MATTE_ON && paint) {
        (*s).rough = max((*s).rough, LM_AGE_ROUGH);
    }
    if (LM_AGE_FADE_ON && paint) {
        let k = LM_AGE_CHALK * (0.85 + 0.3 * max(n.y, 0.0));
        (*s).albedo = mix(a, LM_AGE_CHALK_RGB, k);
    }
}

// The Golden Gate concrete's age (`concrete_age`): run-off from the coping
// above (a pylon's top in its plan along the span, else the deck's edge over
// the point), a wall-scale tone, efflorescence and a dark foot (a pylon's own,
// else the sea's). Normalised so a face's mean stays the cited albedo (the
// foot, like the tide's band, is the foot's own).
fn lm_gg_age_concrete(s: ptr<function, Surface>, world: vec3<f32>, n: vec3<f32>, uv: vec2<f32>, footprint: f32, vertical: f32) {
    let fid = floor(dot(n, vec3<f32>(1.0, 3.0, 7.0)) * 2.0 + 0.5);
    let c0 = dot(world.xz - LM_GG_ORIGIN, LM_GG_AXIS);
    var drop = 1e4;
    var foot = LM_SEA_LEVEL_Y;
    for (var i = 0u; i < LM_GG_PYLON_N; i = i + 1u) {
        let py = LM_GG_PYLONS[i];
        if (abs(c0 - py.x) < py.z + 0.6) {
            drop = py.y - world.y;
            foot = py.w;
        }
    }
    if (drop > 1e3 && c0 > LM_GG_DECK[0] && c0 < LM_GG_DECK[5]) {
        let deck = lm_gg_deck_top(c0);
        if (deck > world.y) {
            drop = deck - world.y;
        }
    }
    drop = max(drop, 0.0);
    // run-off: dark grey-brown streaks, strongest under the coping.
    let fr = lm_fade(footprint, LM_AGE_RUNOFF.x);
    let rn = lm_noise(vec3<f32>(uv.x / LM_AGE_RUNOFF.x, world.y / 14.0, fid + 61.0));
    let run = mix(LM_AGE_MEAN_SS_0_06, lm_ss(0.0, 0.6, rn), fr);
    let k_run = LM_AGE_RUNOFF.y * (0.35 + 0.65 * exp(-drop / LM_AGE_RUNOFF.z)) * vertical;
    // the wall's own tone, a few metres across, zero-mean.
    let fw = lm_fade(footprint, LM_AGE_WALL.x);
    let wall = lm_noise(vec3<f32>(uv.x / LM_AGE_WALL.x, world.y / 30.0, fid + 67.0)) / 0.6 * LM_AGE_WALL.y * fw * vertical;
    // efflorescence: pale streaks.
    let fe = lm_fade(footprint, 0.8);
    let ef = mix(LM_AGE_MEAN_SS_03_08, lm_ss(0.3, 0.8, lm_noise(vec3<f32>(uv.x / 0.8, world.y / 6.0, fid + 71.0))), fe) * LM_AGE_EFFLOR * vertical;
    let c = (*s).albedo;
    let dirt = vec3<f32>(0.92, 1.0, 1.12); // the run-off's dirt is brown: the blue goes first
    var a = c * (1.0 + wall) * max(vec3<f32>(1.0) - dirt * (k_run * run), vec3<f32>(0.0));
    a = mix(a, LM_AGE_EFFLOR_RGB, ef);
    // the mean the staining moves a face by, taken off again (the run-off at its mean strength, the efflorescence at its mean).
    let km = LM_AGE_RUNOFF.y * 0.5 * vertical * LM_AGE_MEAN_SS_0_06;
    let em = LM_AGE_MEAN_SS_03_08 * LM_AGE_EFFLOR * vertical;
    let mean = (c * (1.0 - km) * (1.0 - em) + LM_AGE_EFFLOR_RGB * em) / max(c, vec3<f32>(1e-4));
    a = a / mean;
    // the foot: splash and soil at a pylon's, salt and the marine growth at the sea's.
    a = a * mix(LM_AGE_FOOT.y, 1.0, lm_ss(foot, foot + LM_AGE_FOOT.x, world.y));
    if (foot == LM_SEA_LEVEL_Y) {
        a = a * mix(LM_AGE_SEA_FOOT_RGB, vec3<f32>(1.0), lm_ss(LM_SEA_LEVEL_Y, LM_SEA_LEVEL_Y + LM_AGE_SEA_FOOT_M, world.y));
    }
    (*s).albedo = max(a, vec3<f32>(0.0));
}
// sf:LAWN_MIX+
const LB_LAWN_MIX: bool = true;
// sf:end
// sf:LAWN_MIX-
const LB_LAWN_MIX: bool = false;
// sf:end
// sf:LAWN_KINDS+
const LB_LAWN_KINDS: bool = true;
// sf:end
// sf:LAWN_KINDS-
const LB_LAWN_KINDS: bool = false;
// sf:end
// sf:LAWN_PHOTOREAL+
const LB_LAWN_PHOTOREAL: bool = true;
// sf:end
// sf:LAWN_PHOTOREAL-
const LB_LAWN_PHOTOREAL: bool = false;
// sf:end
// sf:TURF+

// ---- turf (`--turf`; this block is in the shader only with it): grass as a canopy ----
// A lawn or a field of grass is not a painted plane: it is a layer of blades over
// soil, and what the eye sees of it depends on where the sun and the eye stand.
// Its reflectance follows the RPV model fitted to grass canopies (Rahman, Pinty
// and Verstraete 1993): a Minnaert-like term (k < 1: brighter toward grazing, where
// only lit blade sides show), a backward-peaked Henyey-Greenstein phase (theta < 0:
// darker looking into the sun, where the shaded sides face the eye) and the hotspot
// (the sun at the eye's back hides every shadow). It scales the ground's albedo by
// its ratio to a Lambertian plane (1 at 45 degrees of sun and view, 90 degrees
// apart), by the sun's share of the light for the direct part. Over it a mown
// lawn's stripes (the mower's passes, the blades leaning along its path: light where
// they lean away from the eye, dark where they lean toward it) and its tones at
// every distance: irrigation patches, clumps, dry and worn patches.
const NT_TURF_K: f32 = 0.75;
const NT_TURF_THETA: f32 = -0.15;
const NT_TURF_RHO0: f32 = 0.1;
const NT_TURF_STRIPE_M: f32 = 1.6;
const NT_TURF_STRIPE: f32 = 0.14;
// (set by cc0.wgsl `cc0_ground` under LAWN_PHOTOREAL): x near soil/thatch weight (0..1 across 3.5..10.5 m, flatness-gated),
// y scanned soil-vs-thatch share (0 matted thatch .. 1 dark soil), z scanned RHM AO, w scanned RHM rough.
var<private> nt_lawn_floor: vec4<f32> = vec4<f32>(0.0);
// sf:end
// sf:TURF&LAWN_ALBEDO+
// (`--lawn-albedo`) a mown lawn's luminance: measured healthy turfgrass canopies
// (Kentucky bluegrass, perennial ryegrass, tall fescue; Trenholm, Carrow and Duncan
// 1999; USGS Spectral Library v7 lawn grass) sit around 0.05-0.075 linear luminance
// (strong blue chlorophyll absorption and deep self-shadowing between upright blades).
// Holding the pre-scan tone to this range keeps sunlit park lawns rich and grounded
// rather than washed-out pastel mint under midday sun + RPV canopy brightening.
const NT_TURF_LUM: vec2<f32> = vec2<f32>(0.039, 0.060);
var<private> nt_lawn_k: f32 = 1.0; // (set by `nt_turf_weight` from the tone) the lawn's scale to that range
// sf:end
// sf:TURF&LAWN_TONE+
var<private> nt_lawn_tint: vec3<f32> = vec3<f32>(1.0); // (set by `nt_turf_weight` from the pre-scan tone) chromaticity hold preserving scan blade variety
// sf:end
// sf:TURF+

// How much of a ground tone is grass (x mown lawn: bright green; y any grass:
// green or the dry summer straw), from the tone before the scans (cc0_ground_sets' kinds).
fn nt_turf_weight(c: vec3<f32>) -> vec2<f32> {
    let l = dot(c, vec3<f32>(0.2126, 0.7152, 0.0722));
// sf:end
// sf:TURF&LAWN_ALBEDO+
    nt_lawn_k = clamp(l, NT_TURF_LUM.x, NT_TURF_LUM.y) / max(l, 1e-4); // (`--lawn-albedo`)
// sf:end
// sf:TURF&LAWN_TONE+
    let lt_base = select(select(NT_LT_TURF, vec3<f32>(0.84, 1.0, 0.19), LB_LAWN_MIX), vec3<f32>(0.68, 1.0, 0.21), LB_LAWN_PHOTOREAL);
    let lt_turf = lt_base * (l / dot(lt_base, vec3<f32>(0.2126, 0.7152, 0.0722)));
    nt_lawn_tint = clamp(mix(c, lt_turf, NT_LT_HOLD) / max(c, vec3<f32>(1e-4)), vec3<f32>(0.4), vec3<f32>(2.5));
// sf:end
// sf:TURF+
    let green = smoothstep(1.03, 1.12, c.g / max(c.r, 1e-4)) * smoothstep(1.12, 1.3, c.g / max(c.b, 1e-4));
    let lawn = green * smoothstep(0.035, 0.06, l);
    let warm = c.r / max(c.b, 1e-4);
    let straw = max((1.0 - smoothstep(0.1, 0.16, abs(c.r - c.g) / max(c.g, 1e-4))) * smoothstep(1.2, 1.35, warm), hm_cured(c)); // (+ the aerial survey's cured grass)
    return vec2<f32>(lawn, max(green, straw) * smoothstep(0.012, 0.02, l));
}

// The RPV reflectance (up to rho0) for sun cosine mi, view cosine mv, phase cosine cg and relative azimuth cosine cp.
fn nt_rpv(mi: f32, mv: f32, cg: f32, cp: f32) -> f32 {
    let k = NT_TURF_K;
    let th = NT_TURF_THETA;
    let m = pow(mi * mv * (mi + mv), k - 1.0);
    let f = (1.0 - th * th) / pow(max(1.0 + 2.0 * th * cg + th * th, 1e-4), 1.5);
    let ti = sqrt(max(1.0 - mi * mi, 0.0)) / mi;
    let tv = sqrt(max(1.0 - mv * mv, 0.0)) / mv;
    let g = sqrt(max(ti * ti + tv * tv - 2.0 * ti * tv * cp, 0.0));
    return m * f * (1.0 + (1.0 - NT_TURF_RHO0) / (1.0 + g));
}

// sf:end
// sf:TURF&LAWN_PATTERN+
// (`--lawn-pattern`) a park lawn as the city's parks are photographed (Dolores Park,
// the Presidio's lawns, the Sunset's medians), not a striped pitch: the parks' rotary
// mowers leave faint stripes, a few per cent where a pass is fresh and none where the
// grass has grown out, each pass its own strength, its line wandering with the
// mower's path (the even 14 % square wave read as a striped carpet). The tones lie
// on a warped field turned off the noise lattice (value noise on the world's axes,
// thresholded, reads as tiles): broad irrigation patches at half the swing, clover
// in darker, bluer clumps a metre or two across, and the dry and worn patches graded
// into the green over metres with a ragged foot (a hard threshold drew a cut edge).
const NT_LP_STRIPE: f32 = 0.042; // gentle rotary-mower pass contour sheen
const NT_LP_LUSH: f32 = 0.17; // broad irrigation & sward vigor luminance swing
const NT_LP_CLOVER: vec3<f32> = vec3<f32>(0.70, 0.89, 0.78); // white clover's leaves over the grass's (darker, cooler lush green)
const NT_LP_DRY: f32 = 0.22; // subtle trampled / sun-stressed golden-olive tip thinning (never muddy khaki)

fn nt_lp_turn(q: vec2<f32>, a: f32) -> vec2<f32> {
    let c = cos(a);
    let s = sin(a);
    return vec2<f32>(q.x * c - q.y * s, q.x * s + q.y * c);
}

// two octaves (s0 and 0.37 s0), each on a lattice turned its own way, the finer
// faded to its mean where a pixel spans it.
fn nt_lp_field(q: vec2<f32>, s0: f32, fw: f32, seed: f32) -> f32 {
    let a = st_noise(nt_lp_turn(q / s0, 0.64 + seed) + vec2<f32>(seed * 3.1, seed * 1.7));
    let k = 1.0 - smoothstep(0.15 * s0, 0.5 * s0, fw);
    let b = mix(0.5, st_noise(nt_lp_turn(q / (s0 * 0.37), 1.07 + seed) + vec2<f32>(seed * 5.3, 2.9)), k);
    return a * 0.65 + b * 0.35;
}

// The lawn's tones and stripes over the tone `c` (x mown lawn, y any grass), at `p`
// seen along `v`, a pixel spanning `fw` metres.
fn nt_lawn_pattern(c: vec3<f32>, w: vec2<f32>, p: vec2<f32>, v: vec3<f32>, fw: f32) -> vec3<f32> {
    var alb = c;
    // the slow warp every field is carried on (up to 7 m over 29 m): no edge runs straight
    let wp = nt_lp_turn(p / 29.0, 0.4);
    let q = p + (vec2<f32>(st_noise(wp + vec2<f32>(1.7, 9.2)), st_noise(wp + vec2<f32>(6.3, 2.8))) - 0.5) * 14.0;
    // irrigation and soil vigor (34 m and 12 m): warm sun-kissed ryegrass crests vs deep olive/emerald swaths
    let lush = (nt_lp_field(q, 34.0, fw, 0.0) - 0.5) * 2.0;
    let lush_lo = select(vec3<f32>(1.12, 1.05, 0.78), vec3<f32>(1.18, 1.03, 0.70), LB_LAWN_MIX);
    let lush_hi = select(vec3<f32>(0.76, 1.03, 0.88), vec3<f32>(0.90, 0.99, 0.82), LB_LAWN_MIX);
    alb = alb * mix(vec3<f32>(1.0), select(lush_lo, lush_hi, lush > 0.0), abs(lush) * 0.72);
    alb = alb * (1.0 + NT_LP_LUSH * lush);
    // rolling 3.5-9.5 m hillside sward undulation (breaks flat mid-slope uniformity smoothly)
    let sw_roll = nt_lp_field(q, 9.5, fw, 3.2) - 0.5;
    let roll_lo = select(vec3<f32>(1.10, 1.04, 0.80), vec3<f32>(1.14, 1.02, 0.74), LB_LAWN_MIX);
    let roll_hi = select(vec3<f32>(0.80, 1.04, 0.90), vec3<f32>(0.92, 1.00, 0.84), LB_LAWN_MIX);
    alb = alb * (1.0 + sw_roll * 0.22) * mix(vec3<f32>(1.0), select(roll_lo, roll_hi, sw_roll > 0.0), abs(sw_roll) * 0.65);
    // organic turf tufts & dark-green lush nitrogen pockets (2.4 m, 0.78 m, 0.28 m), footprint-filtered
    let ck = 1.0 - smoothstep(0.45, 1.5, fw);
    let tk = 1.0 - smoothstep(0.14, 0.50, fw);
    let mk = 1.0 - smoothstep(0.04, 0.18, fw);
    let c_big = st_noise(nt_lp_turn(p / 2.4, 0.9) + vec2<f32>(4.4, 0.7));
    let c_sm = st_noise(nt_lp_turn(p / 0.78, 1.9) + vec2<f32>(9.2, 5.5));
    let c_mi = st_noise(nt_lp_turn(p / 0.28, 2.7) + vec2<f32>(1.8, 12.3));
    let clump = (c_big - 0.5) * ck * 0.95 + (c_sm - 0.5) * tk * 0.78 + (c_mi - 0.5) * mk * 0.58;
    alb = alb * (1.0 + 0.28 * clump);
    if (LB_LAWN_PHOTOREAL) {
        // Organic domain-warped multi-octave tuft clumping & soft inter-tuft crevices (zero grid/checkerboard).
        let tc_k = (1.0 - smoothstep(0.03, 0.20, fw)) * w.x;
        let tc_fine = 1.0 - smoothstep(0.015, 0.09, fw);
        let tuft_sp = st_noise(nt_lp_turn(p / 0.68, 0.41) + vec2<f32>(3.4, 7.1));
        alb = alb * mix(vec3<f32>(1.0), mix(vec3<f32>(0.91, 0.98, 0.93), vec3<f32>(1.07, 1.01, 0.82), tuft_sp), tk * 0.55);
        if (tc_k > 0.001) {
            let w0 = vec2<f32>(
                st_noise(nt_lp_turn(p / 0.83, 0.37) + vec2<f32>(4.1, 1.3)),
                st_noise(nt_lp_turn(p / 0.83, 1.94) + vec2<f32>(9.2, 5.7)),
            ) - 0.5;
            let pw = p + w0 * 0.24;
            let n1 = st_noise(nt_lp_turn(pw / 0.43, 0.52) + vec2<f32>(2.1, 6.4));
            let n2 = st_noise(nt_lp_turn(pw / 0.19, 1.87) + vec2<f32>(7.4, 3.1));
            let n3 = mix(0.5, st_noise(nt_lp_turn(pw / 0.085, 2.91) + vec2<f32>(8.3, 1.9)), tc_fine);
            let org = n1 * 0.48 + n2 * 0.34 + n3 * 0.18;
            let crevice = smoothstep(0.38, 0.74, 1.0 - org);
            let dark_spot = smoothstep(0.58, 0.86, 1.0 - org);
            let base_l = dot(alb, vec3<f32>(0.2126, 0.7152, 0.0722));
            let thatch_pocket = vec3<f32>(base_l) * vec3<f32>(1.06, 0.78, 0.36);
            alb = mix(alb, thatch_pocket, crevice * tc_k * 0.26);
            let crown_mod = mix(1.04, 0.92, crevice) * mix(1.0, 0.84, dark_spot);
            alb = alb * mix(1.0, crown_mod, tc_k);
        }
    }
    // scattered darker, richer lush-green grass spots (0.8-2.5 m organic pockets across park slopes)
    let rich_spot = smoothstep(0.57, 0.80, c_big * 0.55 + c_sm * 0.45) * ck * w.x;
    let rich_col = select(vec3<f32>(0.68, 0.85, 0.72), vec3<f32>(0.82, 0.88, 0.72), LB_LAWN_MIX);
    alb = alb * mix(vec3<f32>(1.0), rich_col, rich_spot * 0.76);
    // clover: darker lush green drifts a metre or two across (no flat terrain confetti dots)
    let cl_field = nt_lp_field(q, 4.8, fw, 2.0);
    let cl = smoothstep(0.56, 0.78, cl_field) * (1.0 - smoothstep(0.6, 1.8, fw)) * w.x;
    let cl_col = select(NT_LP_CLOVER, vec3<f32>(0.84, 0.91, 0.78), LB_LAWN_MIX);
    alb = alb * mix(vec3<f32>(1.0), cl_col, cl);
    // subtle sun-stressed / foot-worn park patches (with --lawn-mix: multi-scale warm tan straw,
    // bleached dry tips, and earthy brown thatch/soil targeting ~20-35% warm variation seamlessly)
    let rag = (nt_lp_field(q, 1.15, fw, 4.0) - 0.5) * 0.24 * (1.0 - smoothstep(0.2, 0.6, fw));
    var dry = smoothstep(0.66, 0.88, nt_lp_field(q, 21.0, fw, 6.0) + rag) * w.x;
    if (LB_LAWN_MIX || LB_LAWN_PHOTOREAL) {
        let base_lum = dot(alb, vec3<f32>(0.2126, 0.7152, 0.0722));
        // multi-scale vitality/straw map (6.5 m, 2.2 m, 0.65 m), drier where macro vitality is low
        let st_lo = nt_lp_field(q, 6.5, fw, 6.0);
        let st_mi = mix(0.5, st_noise(nt_lp_turn(p / 2.2, 1.3) + vec2<f32>(7.1, 3.4)), ck);
        let st_hi = mix(0.5, st_noise(nt_lp_turn(p / 0.65, 2.4) + vec2<f32>(2.9, 8.6)), tk);
        let straw_f = st_lo * 0.56 + st_mi * 0.28 + st_hi * 0.16 - 0.14 * lush;
        let straw_w = smoothstep(0.42, 0.78, straw_f) * w.x;
        let bleach_w = smoothstep(0.66, 0.90, straw_f) * w.x;
        let th_f = nt_lp_field(q, 1.8, fw, 9.1) * 0.68 + mix(0.5, st_noise(p / 0.55 + vec2<f32>(5.4, 1.2)), tk) * 0.32;
        let thatch_w = smoothstep(0.46, 0.82, th_f - 0.12 * lush) * w.x;
        let warm_straw = vec3<f32>(base_lum) * vec3<f32>(1.56, 1.26, 0.54);
        let bleached = vec3<f32>(base_lum) * vec3<f32>(1.82, 1.54, 0.78);
        let earth_thatch = vec3<f32>(base_lum) * vec3<f32>(1.24, 0.92, 0.44);
        alb = mix(alb, warm_straw, straw_w * select(0.46, 0.30, LB_LAWN_PHOTOREAL));
        alb = mix(alb, bleached, bleach_w * select(0.24, 0.14, LB_LAWN_PHOTOREAL));
        alb = mix(alb, earth_thatch, thatch_w * select(0.22, 0.14, LB_LAWN_PHOTOREAL));
        dry = clamp(max(dry, straw_w * 0.7), 0.0, 1.0);
    } else {
        let straw = vec3<f32>(dot(alb, vec3<f32>(0.2126, 0.7152, 0.0722))) * vec3<f32>(1.22, 1.04, 0.62);
        alb = mix(alb, straw, dry * NT_LP_DRY);
    }
    // gentle contour-following mower passes along the park/street axis, wandering smoothly
    let d = GF_AXIS;
    let pd = vec2<f32>(-d.y, d.x);
    let wander = (st_noise(vec2<f32>(dot(p, d) / 19.0, dot(p, pd) / 41.0) + vec2<f32>(3.3, 7.7)) - 0.5) * 1.6;
    let across = (dot(p, pd) + wander) / NT_TURF_STRIPE_M;
    let sk = (1.0 - smoothstep(0.25, 0.6, fw / NT_TURF_STRIPE_M)) * w.x * (1.0 - dry);
    if (sk > 0.0) {
        // how fresh the passes are (this week's, or grown out): subtle natural sheen
        let fresh = smoothstep(0.42, 0.84, nt_lp_field(q, 47.0, fw, 8.0));
        let pk = 0.55 + 0.45 * st_hash(vec2<f32>(floor(across * 0.5), 17.3));
        let lean = sin(across * 3.14159265);
        let toward = dot(vec2<f32>(v.x, v.z), d);
        alb = alb * (1.0 - NT_LP_STRIPE * lean * toward * sk * fresh * pk);
    }
    return alb;
}
// sf:end
// sf:TURF&LAWN_TONE+
// (`--lawn-tone`) A mown lawn's base colour held to a warm sunlit chlorophyll turf
// canopy's chromaticity (linear sRGB r/g 0.625, b/g 0.185: strong 450 nm blue
// absorption and warm golden-green sunlit reflection so lawns read rich natural
// California park grass under afternoon sun instead of cool blue-mint or khaki),
// computed from the pre-scan tone in `nt_turf_weight` so scanned blades keep full variety.
const NT_LT_TURF: vec3<f32> = vec3<f32>(0.625, 1.0, 0.185);
const NT_LT_HOLD: f32 = 0.88;

fn nt_lawn_tone(c: vec3<f32>, lawn: f32) -> vec3<f32> {
    return c * mix(vec3<f32>(1.0), nt_lawn_tint, lawn);
}
// sf:end
// sf:TURF&LAWN_KEEP&!TURF_SWARD+
// (`--lawn-keep`) The aerial survey's colour (`--no-aerial-ground`) is a 2 m summer
// image carrying baked-in tree shadows, footpaths, picnic blankets and blurred low-res
// texels over park lawns. Mapped irrigated lawns keep their own clean lawn tone so the
// cascaded grass scans and live shadows define the turf; unmown hills keep the survey.
fn nt_lawn_keep(tone: vec3<f32>, aerial: vec3<f32>) -> f32 {
    _ = aerial;
    let lawn = nt_turf_weight(tone).x;
    return 1.0 - lawn;
}
// sf:end
// sf:TURF&LAWN_KEEP&TURF_SWARD+
// (`--lawn-keep`) The aerial survey's colour (`--no-aerial-ground`) is a 2 m summer
// image carrying baked-in tree shadows, footpaths, picnic blankets and blurred low-res
// texels over park lawns. Mapped irrigated lawns keep their own clean lawn tone so the
// cascaded grass scans and live shadows define the turf; unmown hills keep the survey.
// (`--turf-sward`) The image's dry and worn share is kept as the lawn's wear mask (never
// its colour), and the pre-aerial tone's lawn weight gates the sward's terrain terms
// (turf_sward.wgsl `ts_lawn_w`, `ts_aerial_wear`): the hills reach `nt_turf` green too.
// Only the surveyed lawn tone (eo-landmarks ground_cover.rs LAWN_PAIR, luminance 0.15-0.20)
// counts, not the yards' measured green (ground2.rs YARD, 0.094): no lawn the map lacks.
fn nt_lawn_keep(tone: vec3<f32>, aerial: vec3<f32>) -> f32 {
    let lawn = nt_turf_weight(tone).x;
    ts_lawn_w = lawn * smoothstep(0.115, 0.14, dot(tone, vec3<f32>(0.2126, 0.7152, 0.0722)));
    ts_aerial_wear = ts_cover_wear(aerial) * 0.45;
    return 1.0 - lawn;
}
// sf:end
// sf:TURF+
const NT_MULCH_MEDIAN_PALMS = array<vec3<f32>, 34>(
    vec3<f32>(-585.60, 1850.60, 1.08), vec3<f32>(-583.30, 1866.00, 0.96),
    vec3<f32>(-583.40, 1879.80, 1.06), vec3<f32>(-583.50, 1891.90, 0.94),
    vec3<f32>(-583.54, 1910.14, 0.98), vec3<f32>(-581.60, 1910.20, 1.00),
    vec3<f32>(-581.94, 1929.42, 0.96), vec3<f32>(-580.00, 1931.60, 1.08),
    vec3<f32>(-582.89, 1945.48, 1.02), vec3<f32>(-580.40, 1947.20, 1.12),
    vec3<f32>(-578.10, 1959.96, 1.00), vec3<f32>(-576.20, 1961.80, 1.10),
    vec3<f32>(-580.58, 1975.03, 0.94), vec3<f32>(-577.80, 1976.30, 1.10),
    vec3<f32>(-577.40, 1991.50, 1.08), vec3<f32>(-575.30, 1992.20, 1.08),
    vec3<f32>(-574.92, 2027.20, 1.10), vec3<f32>(-572.60, 2029.10, 1.02),
    vec3<f32>(-574.86, 2039.39, 1.08), vec3<f32>(-572.00, 2040.90, 1.04),
    vec3<f32>(-572.56, 2050.88, 1.18), vec3<f32>(-570.70, 2052.00, 1.12),
    vec3<f32>(-571.74, 2063.42, 1.10), vec3<f32>(-569.60, 2064.90, 1.08),
    vec3<f32>(-570.62, 2077.32, 1.02), vec3<f32>(-568.30, 2078.90, 1.06),
    vec3<f32>(-573.50, 2090.50, 1.02), vec3<f32>(-570.50, 2098.00, 1.02),
    vec3<f32>(-567.50, 2105.50, 0.98), vec3<f32>(-565.50, 2116.30, 1.06),
    vec3<f32>(-565.70, 2129.20, 1.10), vec3<f32>(-563.10, 2142.20, 1.12),
    vec3<f32>(-562.80, 2155.10, 1.10), vec3<f32>(-561.00, 2166.70, 1.12),
);
const NT_MULCH_RIM_PALMS = array<vec3<f32>, 10>(
    vec3<f32>(-695.75, 2090.57, 0.86), vec3<f32>(-696.94, 2096.90, 0.86),
    vec3<f32>(-700.38, 2102.83, 0.92), vec3<f32>(-696.20, 2104.18, 0.92),
    vec3<f32>(-695.74, 2109.58, 0.86), vec3<f32>(-701.39, 2111.92, 0.86),
    vec3<f32>(-708.26, 2112.38, 0.84), vec3<f32>(-704.46, 2114.50, 0.84),
    vec3<f32>(-692.69, 2126.44, 0.86), vec3<f32>(-691.86, 2131.18, 0.88),
);
// Organic palm/tree root mulch collar weight `(collar_w, core_w)` for Dolores St median
// & Dolores Park foreground palms under `LB_LAWN_PHOTOREAL` (zero cost outside Dolores bbox).
fn nt_palm_mulch_collar(p: vec2<f32>, dist: f32) -> vec2<f32> {
    if (dist > 45.0 || p.x < -715.0 || p.x > -556.0 || p.y < 1845.0 || p.y > 2175.0) {
        return vec2<f32>(0.0);
    }
    var collar_w = 0.0;
    var core_w = 0.0;
    if (p.x > -588.0 && p.x < -556.0) {
        // Dolores St median & east-perimeter palms (matching `DOLORES_PARK_PLANTS`, 1:1 m): (wx, wz, base_r)
        // Expanded lobed radii (~0.95-1.18 m) so paired median palms merge into a shared root/mulch apron.
        for (var i = 0u; i < 34u; i = i + 1u) {
            let tr = NT_MULCH_MEDIAN_PALMS[i];
            let d_xz = p - tr.xy;
            if (abs(d_xz.x) > 2.35 || abs(d_xz.y) > 2.35) {
                continue;
            }
            let d = length(d_xz);
            let ang = atan2(d_xz.y, d_xz.x);
            let cn = st_noise(vec2<f32>(cos(ang), sin(ang)) * 1.9 + vec2<f32>(tr.x * 0.37, tr.y * 0.53)) * 0.62
                + st_noise(p / 0.34 + vec2<f32>(3.1, 7.7)) * 0.38;
            let r_outer = tr.z * mix(0.84, 1.24, cn);
            let cw = 1.0 - smoothstep(r_outer * 0.72, r_outer + 0.45, d);
            let kw = 1.0 - smoothstep(r_outer * 0.38, r_outer * 0.85, d);
            collar_w = clamp(collar_w + cw * (1.0 - collar_w * 0.32), 0.0, 1.0);
            core_w = max(core_w, kw);
        }
    } else if (p.x > -712.0 && p.x < -682.0 && p.y > 2088.0 && p.y < 2146.0) {
        // Foreground Dolores Park SW rim palms (`golden_park`)
        for (var i = 0u; i < 10u; i = i + 1u) {
            let tr = NT_MULCH_RIM_PALMS[i];
            let d_xz = p - tr.xy;
            if (abs(d_xz.x) > 2.0 || abs(d_xz.y) > 2.0) {
                continue;
            }
            let d = length(d_xz);
            let ang = atan2(d_xz.y, d_xz.x);
            let cn = st_noise(vec2<f32>(cos(ang), sin(ang)) * 1.9 + vec2<f32>(tr.x * 0.37, tr.y * 0.53)) * 0.62
                + st_noise(p / 0.34 + vec2<f32>(3.1, 7.7)) * 0.38;
            let r_outer = tr.z * 0.42 * mix(0.84, 1.16, cn);
            let cw = (1.0 - smoothstep(r_outer * 0.35, r_outer + 0.30, d)) * 0.28;
            let kw = (1.0 - smoothstep(r_outer * 0.15, r_outer * 0.48, d)) * 0.36;
            collar_w = clamp(collar_w + cw * (1.0 - collar_w * 0.35), 0.0, 0.34);
            core_w = max(core_w, kw);
        }
    }
    return vec2<f32>(collar_w, core_w);
}

// Organic bark-mulch / root-flare soil shading for palm/tree collars under `LB_LAWN_PHOTOREAL`.
fn nt_apply_palm_mulch(
    s: ptr<function, Surface>,
    world: vec3<f32>,
    n: vec3<f32>,
    dpx: vec3<f32>,
    dpy: vec3<f32>,
    collar: vec2<f32>,
    shade_boost: f32,
) {
    let cw = collar.x;
    if (cw <= 0.005) {
        return;
    }
    let kw = collar.y;
    let p = world.xz;
    let fw = max(length(dpx), length(dpy));
    let keep_chip = 1.0 - smoothstep(0.015, 0.12, fw);
    let n_broad = st_noise(p / 0.55 + vec2<f32>(2.4, 8.1));
    let n_chunk = st_noise(p * 11.5 + vec2<f32>(4.9, 6.2));
    let n_chip = st_noise(p * 21.0 + vec2<f32>(7.3, 1.9));
    let n_fine = mix(0.5, st_noise(p * 44.0 + vec2<f32>(11.2, 5.7)), keep_chip);
    let n_fiber = mix(0.5, st_noise(p * 78.0 + vec2<f32>(3.7, 13.4)), keep_chip);
    // Warm multi-value California redwood bark mulch, root-flare soil & pale dry palm-fiber debris
    // calibrated to read clearly (sRGB ~45-95) even under heavy cast palm-canopy shade (`shadow_curb`).
    let dark_humus = vec3<f32>(0.048, 0.035, 0.022);
    let root_earth = vec3<f32>(0.145, 0.108, 0.072);
    let bark_russet = vec3<f32>(0.245, 0.162, 0.092);
    let dry_fiber = vec3<f32>(0.365, 0.300, 0.215);
    var mulch = mix(dark_humus, root_earth, smoothstep(0.18, 0.72, n_broad * 0.52 + n_chunk * 0.48));
    let chip_mask = smoothstep(0.44, 0.78, n_chunk * 0.45 + n_chip * 0.55);
    mulch = mix(mulch, bark_russet, chip_mask * 0.74);
    let fiber_mask = smoothstep(0.60, 0.86, n_chip * 0.35 + n_fine * 0.40 + n_fiber * 0.25);
    mulch = mix(mulch, dry_fiber, fiber_mask * (0.50 + 0.42 * keep_chip));
    if (cc0_on(CC0_RUN_GROUND)) {
        let fr = fa_frame(n);
        let uv = vec2<f32>(dot(world, fr.t), dot(world, fr.b));
        let du = vec2<f32>(dot(dpx, fr.t), dot(dpx, fr.b));
        let dv = vec2<f32>(dot(dpy, fr.t), dot(dpy, fr.b));
        // `lm_cc0_tap` already returns mean-normalized albedo in [0.48, 1.58]; keep dark floor >= 0.68
        // so 4K dirt grain enhances chip relief without crushing cast-shadow mulch to black.
        let tap = lm_cc0_tap(uv, du, dv, CC0_L_PARK_DIRT, vec2<f32>(1.45, 1.45), false);
        mulch = mulch * mix(vec3<f32>(1.0), max(tap.alb.rgb, vec3<f32>(0.68)), 0.45);
        (*s).n = normalize(mix((*s).n, lm_blend_cc0_normal(n, fr.t, fr.b, tap.n, 0.56), cw));
    }
    // Preserve warm cast-shadow indirect bounce and clean collar AO (do not inherit crushed turf AO!).
    mulch = mulch * mix(1.0, 0.88, kw) * shade_boost;
    (*s).albedo = mix((*s).albedo, mulch, cw);
    (*s).rough = mix((*s).rough, 0.92, cw);
    (*s).ao = mix((*s).ao, mix(0.94, 0.84, kw), cw);
}

// Shared deterministic world-space aged lawn wear & bare-earth clearing field (mirrored bit-for-bit
// with `lawn_blades_cull.wgsl` & `lawn_blades_draw.wgsl` under `LB_LAWN_PHOTOREAL`).
fn nt_wear_hash2(p: vec2<f32>) -> f32 {
    let q = fract(p * vec2<f32>(0.1031, 0.1030));
    let d = dot(q, q.yx + 33.33);
    return fract((q.x + q.y) * d);
}

fn nt_wear_noise2(p: vec2<f32>) -> f32 {
    let i = floor(p);
    let f = fract(p);
    let u = f * f * (3.0 - 2.0 * f);
    let a = nt_wear_hash2(i);
    let b = nt_wear_hash2(i + vec2<f32>(1.0, 0.0));
    let c = nt_wear_hash2(i + vec2<f32>(0.0, 1.0));
    let d = nt_wear_hash2(i + vec2<f32>(1.0, 1.0));
    return mix(mix(a, b, u.x), mix(c, d, u.x), u.y);
}

fn nt_lawn_wear(p: vec2<f32>) -> vec2<f32> {
    let w_rot = vec2<f32>(p.x * 0.8660254 - p.y * 0.5, p.x * 0.5 + p.y * 0.8660254);
    let warp = vec2<f32>(
        nt_wear_noise2(w_rot / 2.1 + vec2<f32>(3.7, 11.3)),
        nt_wear_noise2(w_rot / 2.1 + vec2<f32>(14.1, 5.9)),
    ) - 0.5;
    let pw = p + warp * 0.65;
    let r1 = vec2<f32>(pw.x * 0.7583619 - pw.y * 0.6518338, pw.x * 0.6518338 + pw.y * 0.7583619);
    let r2 = vec2<f32>(pw.x * -0.3516244 - pw.y * 0.9361412, pw.x * 0.9361412 + pw.y * -0.3516244);
    let n_mac = nt_wear_noise2(r1 / 4.2 + vec2<f32>(4.2, 9.1));
    let n_mid = nt_wear_noise2(r2 / 1.55 + vec2<f32>(12.7, 3.4));
    let n_fin = nt_wear_noise2(pw / 0.56 + vec2<f32>(6.3, 15.8));
    let n_isl = nt_wear_noise2(pw / 0.30 + vec2<f32>(19.4, 7.2));
    let f = n_mac * 0.22 + n_mid * 0.42 + n_fin * 0.24 + n_isl * 0.12;
    let thin_w = smoothstep(0.568, 0.720, f);
    let bare_w = smoothstep(0.680, 0.785, f);
    return vec2<f32>(thin_w, bare_w);
}

const NT_GUARD_RIM_PALMS = array<vec2<f32>, 10>(
    vec2<f32>(-695.75, 2090.57), vec2<f32>(-696.94, 2096.90),
    vec2<f32>(-700.38, 2102.83), vec2<f32>(-696.20, 2104.18),
    vec2<f32>(-695.74, 2109.58), vec2<f32>(-701.39, 2111.92),
    vec2<f32>(-708.26, 2112.38), vec2<f32>(-704.46, 2114.50),
    vec2<f32>(-692.69, 2126.44), vec2<f32>(-691.86, 2131.18),
);
// Smoothly suppress open-hillside `bare_w` around Dolores Park foreground SW rim palm bases
// (`golden_park` & `golden_park_exact`; mirrored 1:1 with `lawn_blades_cull.wgsl` & `lawn_blades_draw.wgsl`).
fn nt_rim_palm_bare_guard(p: vec2<f32>) -> f32 {
    if (p.x < -716.0 || p.x > -682.0 || p.y < 2084.0 || p.y > 2144.0) {
        return 1.0;
    }
    var d_min = 100.0;
    for (var i = 0u; i < 10u; i = i + 1u) {
        d_min = min(d_min, distance(p, NT_GUARD_RIM_PALMS[i]));
    }
    return smoothstep(3.2, 6.2, d_min);
}

const NT_DOLORES_WALK_PTS = array<vec2<f32>, 13>(
    vec2<f32>(-668.77, 2147.14), vec2<f32>(-674.02, 2143.60),
    vec2<f32>(-678.47, 2139.82), vec2<f32>(-683.11, 2134.64),
    vec2<f32>(-686.87, 2128.81), vec2<f32>(-689.38, 2123.16),
    vec2<f32>(-690.45, 2117.55), vec2<f32>(-690.07, 2112.45),
    vec2<f32>(-687.81, 2107.40), vec2<f32>(-684.69, 2103.57),
    vec2<f32>(-680.27, 2100.73), vec2<f32>(-674.06, 2098.98),
    vec2<f32>(-663.54, 2098.65),
);
// Distance in metres from the concrete edge of Dolores Park's curving `PLAYGROUND_WEST_RIM_WALK`
// (zero cost outside its tight 42x56 m bbox; drives flush walkway seam wear & fallen leaf borders).
fn nt_dolores_walk_edge_dist(p: vec2<f32>, dist_t: f32) -> f32 {
    if (dist_t > 38.0 || p.x < -696.0 || p.x > -654.0 || p.y < 2094.0 || p.y > 2150.0) {
        return 10.0;
    }
    var d_min = 100.0;
    for (var i = 0u; i < 12u; i = i + 1u) {
        let a = NT_DOLORES_WALK_PTS[i];
        let b = NT_DOLORES_WALK_PTS[i + 1u];
        let ab = b - a;
        let t = clamp(dot(p - a, ab) / max(dot(ab, ab), 1e-4), 0.0, 1.0);
        d_min = min(d_min, length(p - (a + ab * t)));
    }
    return max(d_min - 1.55, 0.0);
}

// Fine-grained dry California packed earth + matted dry-straw fiber micro-relief (high-frequency
// fine silt grit & slender straw fibers, low amplitude — ZERO 2-4 cm lumpy cobbles).
fn nt_wear_micro_h(p: vec2<f32>, keep_fine: f32) -> f32 {
    let g_a = st_noise(p * 68.0 + vec2<f32>(3.1, 7.4));
    let g_b = st_noise(p * 138.0 + vec2<f32>(11.7, 2.3));
    let d1 = vec2<f32>(0.848, 0.530);
    let p1 = vec2<f32>(-0.530, 0.848);
    let d2 = vec2<f32>(-0.423, 0.906);
    let p2 = vec2<f32>(-0.906, -0.423);
    let f1 = smoothstep(0.68, 0.88, st_noise(vec2<f32>(dot(p, d1) * 16.0, dot(p, p1) * 95.0) + vec2<f32>(2.1, 6.7)));
    let f2 = smoothstep(0.70, 0.89, st_noise(vec2<f32>(dot(p, d2) * 18.0, dot(p, p2) * 102.0) + vec2<f32>(8.4, 3.2)));
    return ((g_a - 0.5) * 0.0022 + (g_b - 0.5) * 0.0014 + max(f1, f2) * 0.0018) * keep_fine;
}

// Subtle fine-grained dry California packed earth + matted tan dry-straw fibers + fine mineral
// silt grit under soft worn pockets & foot-trafficked sidewalk seams (`LB_LAWN_PHOTOREAL`).
fn nt_apply_lawn_wear(
    s: ptr<function, Surface>,
    world: vec3<f32>,
    n: vec3<f32>,
    dpx: vec3<f32>,
    dpy: vec3<f32>,
    wear: vec2<f32>,
    fw: f32,
    earth_scale: f32,
) {
    let thin_w = wear.x;
    let bare_w = wear.y;
    let wear_mix = clamp(bare_w * 0.78 + thin_w * 0.16, 0.0, 0.88);
    if (wear_mix <= 0.005) {
        return;
    }
    let p = world.xz;
    let keep_grit = 1.0 - smoothstep(0.012, 0.085, fw);
    let keep_fine = 1.0 - smoothstep(0.005, 0.042, fw);
    let n_broad = st_noise(p * 3.4 + vec2<f32>(5.1, 2.7));
    let n_thatch = st_noise(p * 11.5 + vec2<f32>(8.3, 4.9));
    let fine_a = mix(0.5, st_noise(p * 68.0 + vec2<f32>(3.1, 7.4)), keep_grit);
    let fine_b = mix(0.5, st_noise(p * 138.0 + vec2<f32>(11.7, 2.3)), keep_fine);
    let silt_speck = clamp(
        smoothstep(0.76, 0.94, st_noise(p * 95.0 + vec2<f32>(5.9, 14.6))) * keep_grit * 0.65
            + smoothstep(0.78, 0.95, st_noise(p * 165.0 + vec2<f32>(17.3, 9.1))) * keep_fine * 0.75,
        0.0,
        1.0,
    );
    // Crossed flattened dry-straw & thatch fibers woven smoothly into dry packed earth:
    let d1 = vec2<f32>(0.848, 0.530);
    let p1 = vec2<f32>(-0.530, 0.848);
    let d2 = vec2<f32>(-0.423, 0.906);
    let p2 = vec2<f32>(-0.906, -0.423);
    let s1 = smoothstep(0.68, 0.88, st_noise(vec2<f32>(dot(p, d1) * 16.0, dot(p, p1) * 95.0) + vec2<f32>(2.1, 6.7)));
    let s2 = smoothstep(0.70, 0.89, st_noise(vec2<f32>(dot(p, d2) * 18.0, dot(p, p2) * 102.0) + vec2<f32>(8.4, 3.2)));
    let fiber_w = max(s1, s2) * keep_fine * (0.50 + 0.50 * clamp(thin_w + 0.40 * bare_w, 0.0, 1.0));

    let compacted_dirt = vec3<f32>(0.096, 0.074, 0.044);
    let dry_dust = vec3<f32>(0.142, 0.114, 0.070);
    let matted_thatch = vec3<f32>(0.138, 0.110, 0.052);
    let straw_fiber = vec3<f32>(0.184, 0.148, 0.072);
    let mineral_silt = vec3<f32>(0.175, 0.145, 0.098);

    var earth = mix(compacted_dirt, dry_dust, smoothstep(0.20, 0.80, n_broad * 0.60 + fine_a * 0.40));
    earth = earth * (0.91 + 0.18 * (fine_a * 0.55 + fine_b * 0.45));
    let thatch_rim = clamp((thin_w * (1.0 - bare_w * 0.50) + bare_w * 0.25) * smoothstep(0.28, 0.74, n_thatch), 0.0, 1.0);
    earth = mix(earth, matted_thatch, thatch_rim * 0.68);
    earth = mix(earth, straw_fiber, fiber_w * 0.58);
    earth = mix(earth, mineral_silt, silt_speck * 0.24);
    if (cc0_on(CC0_RUN_GROUND)) {
        let fr = fa_frame(n);
        let uv = vec2<f32>(dot(world, fr.t), dot(world, fr.b));
        let du = vec2<f32>(dot(dpx, fr.t), dot(dpx, fr.b));
        let dv = vec2<f32>(dot(dpy, fr.t), dot(dpy, fr.b));
        let tap = lm_cc0_tap(uv, du, dv, CC0_L_PARK_DIRT, vec2<f32>(2.4, 2.4), false);
        earth = earth * mix(vec3<f32>(1.0), clamp(tap.alb.rgb, vec3<f32>(0.68), vec3<f32>(1.36)), 0.48);
        (*s).n = normalize(mix((*s).n, lm_blend_cc0_normal(n, fr.t, fr.b, tap.n, 0.36), wear_mix));
    }
    if (keep_fine > 0.01) {
        let h0 = nt_wear_micro_h(p, keep_fine);
        let hx = nt_wear_micro_h(p + dpx.xz, keep_fine);
        let hy = nt_wear_micro_h(p + dpy.xz, keep_fine);
        (*s).n = normalize(mix((*s).n, lm_bump((*s).n, dpx, dpy, h0, hx, hy), wear_mix * 0.38));
    }
    (*s).albedo = mix((*s).albedo, earth * earth_scale, wear_mix);
    (*s).rough = mix((*s).rough, clamp(0.94 + (fine_b - 0.5) * 0.03, 0.91, 0.97), wear_mix);
    let soil_ao = mix(0.84, 0.98, fine_a * 0.65 + fine_b * 0.35);
    (*s).ao = mix((*s).ao, soil_ao, wear_mix * 0.55);
}

// Single jittered rotated cell layer of crisp oval dried California fallen leaves (3-7 cm)
// with subtle dark contact shadow resting underneath (`LB_LAWN_PHOTOREAL`).
fn nt_leaf_layer(
    p: vec2<f32>,
    cs: f32,
    min_hx: f32,
    max_hx: f32,
    prob: f32,
    fw: f32,
    rot_c: f32,
    rot_s: f32,
    salt: vec2<f32>,
    col_out: ptr<function, vec3<f32>>,
    cov_out: ptr<function, f32>,
    sh_out: ptr<function, f32>,
    tilt_out: ptr<function, vec2<f32>>,
) {
    let pr = vec2<f32>(p.x * rot_c - p.y * rot_s, p.x * rot_s + p.y * rot_c) + salt;
    let cell = floor(pr / cs);
    let h0 = nt_wear_hash2(cell + vec2<f32>(4.7, 2.9));
    if (h0 >= prob) {
        return;
    }
    let jx = nt_wear_hash2(cell + vec2<f32>(1.3, 6.1));
    let jy = nt_wear_hash2(cell + vec2<f32>(8.7, 3.4));
    // Margin >= max_hx + shadow offset so leaves never clip against cell edges.
    let margin = clamp((max_hx + 0.008) / cs, 0.20, 0.34);
    let ctr = (cell + mix(vec2<f32>(margin), vec2<f32>(1.0 - margin), vec2<f32>(jx, jy))) * cs;
    let d_loc = pr - ctr;
    if (dot(d_loc, d_loc) > (max_hx + 0.012) * (max_hx + 0.012)) {
        return;
    }
    let ang = nt_wear_hash2(cell + vec2<f32>(6.2, 7.9)) * 6.2831853;
    let ca = cos(ang);
    let sa = sin(ang);
    let q = vec2<f32>(d_loc.x * ca - d_loc.y * sa, d_loc.x * sa + d_loc.y * ca);
    let hs = nt_wear_hash2(cell + vec2<f32>(2.6, 5.1));
    let hc = nt_wear_hash2(cell + vec2<f32>(9.8, 0.7));
    let hx = mix(min_hx, max_hx, hs);
    let hy = hx * mix(0.40, 0.58, fract(hc * 3.71));
    let xn = clamp(q.x / hx, -1.0, 1.0);
    let width_env = hy * (1.0 - xn * xn) * (1.0 - 0.14 * xn);
    let d_leaf = max(abs(q.y) - width_env, abs(q.x) - hx);
    let soft = max(fw * 0.75, 0.0012);
    let a_leaf = 1.0 - smoothstep(-soft * 0.5, soft, d_leaf);
    // Subtle dark contact shadow offset slightly beneath the curled dried leaf:
    let q_sh = q - vec2<f32>(0.004, 0.004);
    let xn_sh = clamp(q_sh.x / hx, -1.0, 1.0);
    let w_sh = hy * (1.0 - xn_sh * xn_sh) * (1.0 - 0.14 * xn_sh);
    let d_sh = max(abs(q_sh.y) - w_sh, abs(q_sh.x) - hx);
    let sh_k = (1.0 - smoothstep(-0.001, 0.008 + fw, d_sh)) * (1.0 - a_leaf);
    *sh_out = max(*sh_out, sh_k);
    if (a_leaf <= 0.01) {
        return;
    }
    let pick = fract(hc * 13.73);
    var lc = vec3<f32>(0.188, 0.102, 0.036); // dried russet-brown
    if (pick < 0.30) {
        lc = vec3<f32>(0.248, 0.158, 0.044); // warm golden-ochre
    } else if (pick > 0.76) {
        lc = vec3<f32>(0.268, 0.190, 0.088); // warm dry tan/buff
    } else if (pick > 0.62) {
        lc = vec3<f32>(0.118, 0.070, 0.030); // weathered chestnut-umber
    }
    let vein = 1.0 - smoothstep(0.0007, 0.0024 + fw * 0.5, abs(q.y));
    let mottle = 0.82 + 0.32 * st_noise(q * 110.0 + vec2<f32>(hs * 7.0, hc * 5.0));
    let leaf_rgb = lc * (1.0 - 0.24 * vein) * mottle;
    *col_out = mix(*col_out, leaf_rgb, a_leaf);
    *cov_out = max(*cov_out, a_leaf);
    let curl = clamp(q.y / max(hy, 0.004), -1.0, 1.0) * 0.32 * a_leaf;
    *tilt_out = mix(*tilt_out, vec2<f32>(-sa * curl, ca * curl), a_leaf);
}

// Multi-scale crisp oval dried fallen-leaf scatter concentrated along park-to-sidewalk seams
// (`0..1.1 m` from concrete), inside worn thin patches, and under tree canopy shadows (`LB_LAWN_PHOTOREAL`).
fn nt_apply_fallen_leaves(
    s: ptr<function, Surface>,
    world: vec3<f32>,
    n: vec3<f32>,
    dpx: vec3<f32>,
    dpy: vec3<f32>,
    leaf_zone: f32,
    fw: f32,
    leaf_scale: f32,
) {
    if (leaf_zone <= 0.03 || n.y < 0.70) {
        return;
    }
    let keep_leaf = 1.0 - smoothstep(0.010, 0.048, fw);
    let p = world.xz;
    if (keep_leaf <= 0.01) {
        // Distant smooth dried-litter warmth along sidewalk seams (zero aliasing past ~18 m):
        let far_w = leaf_zone * (1.0 - smoothstep(0.048, 0.22, fw)) * 0.10;
        (*s).albedo = mix((*s).albedo, vec3<f32>(0.195, 0.125, 0.048) * leaf_scale, far_w);
        return;
    }
    var col = vec3<f32>(0.0);
    var cov = 0.0;
    var sh = 0.0;
    var tilt = vec2<f32>(0.0);
    let z_k = clamp(leaf_zone, 0.0, 1.0);
    nt_leaf_layer(p, 0.145, 0.022, 0.033, clamp(z_k * 0.72, 0.0, 0.74), fw, 0.9089657, 0.4168708, vec2<f32>(1.7, 3.1), &col, &cov, &sh, &tilt);
    nt_leaf_layer(p, 0.112, 0.015, 0.024, clamp(z_k * 0.66, 0.0, 0.68), fw, -0.2174931, 0.9760619, vec2<f32>(8.3, 4.9), &col, &cov, &sh, &tilt);
    nt_leaf_layer(p, 0.175, 0.026, 0.036, clamp(z_k * 0.56, 0.0, 0.58), fw, -0.8908771, 0.4542444, vec2<f32>(14.2, 9.6), &col, &cov, &sh, &tilt);

    let sh_eff = sh * keep_leaf;
    if (sh_eff > 0.005) {
        (*s).albedo = (*s).albedo * (1.0 - 0.34 * sh_eff);
        (*s).ao = (*s).ao * (1.0 - 0.22 * sh_eff);
    }
    let cov_eff = cov * keep_leaf;
    if (cov_eff > 0.005) {
        (*s).albedo = mix((*s).albedo, col * leaf_scale, cov_eff);
        (*s).rough = mix((*s).rough, 0.76, cov_eff);
        (*s).ao = mix((*s).ao, max((*s).ao, 0.78), cov_eff * 0.65);
        let ln = normalize(vec3<f32>((*s).n.x + tilt.x, (*s).n.y, (*s).n.z + tilt.y));
        (*s).n = normalize(mix((*s).n, ln, cov_eff * 0.70));
    }
    _ = dpx;
    _ = dpy;
}

fn nt_turf(s: ptr<function, Surface>, w: vec2<f32>, world: vec3<f32>, n: vec3<f32>, dpx: vec3<f32>, dpy: vec3<f32>) {
    if (w.y <= 0.0 || (n.y < 0.5 && !(LB_LAWN_PHOTOREAL && w.x > 0.05 && n.y >= 0.02))) {
        return;
    }
    let v = normalize(frame.cam_pos.xyz - world);
    let l = look.key_dir.xyz;
    // (the fits hold to about 78 degrees of view and 84 of sun: no further)
    let mv = clamp(dot(n, v), 0.2, 1.0);
    let mi = clamp(dot(n, l), 0.1, 1.0);
    let lt = l - n * dot(n, l);
    let vt = v - n * dot(n, v);
    let cp = dot(lt, vt) / max(length(lt) * length(vt), 1e-4);
    // reference: sun and view at 45 degrees, 90 degrees of azimuth apart (cos g 0.5, G sqrt 2).
    let ref_rpv = nt_rpv(0.70710678, 0.70710678, 0.5, 0.0);
    let sun = nt_rpv(mi, mv, clamp(dot(l, v), -1.0, 1.0), cp) / ref_rpv;
    // the sky (an extended source): the view's part alone, the sky at 41 degrees, across.
    let sky = nt_rpv(0.75, mv, 0.75 * mv, 0.0) / ref_rpv;
    // the sun's share of the light where it reaches (its shadow: in the shade of a
    // building the grass takes the sky's ratio alone, not the hotspot's brightening)
    var key = dot(look.key.xyz, vec3<f32>(0.2126, 0.7152, 0.0722)) * max(dot(n, l), 0.0);
    if (key > 0.0) {
        key = key * lk_shadow_tent(world, n) * sky_cloud_transmittance(world);
    }
    let amb = dot(look.hemi_sky.xyz + look.ambient.xyz, vec3<f32>(0.2126, 0.7152, 0.0722));
    let share = key / max(key + amb, 1e-6);
    var canopy = clamp(mix(sky, sun, share), 0.68, 1.46);
    var alb = (*s).albedo;
// sf:end
// sf:TURF&LAWN_ALBEDO+
    alb = alb * mix(1.0, nt_lawn_k, w.x); // (`--lawn-albedo`) the tone's scale, the scans' detail kept
// sf:end
// sf:TURF&LAWN_TONE+
    alb = nt_lawn_tone(alb, w.x); // (`--lawn-tone`) the mown lawn's colour a turf canopy's
// sf:end
// sf:TURF+
    // The pixel's footprint (m): what is finer than it averages out.
    let fw = max(length(dpx), length(dpy));
    let p = world.xz;
// sf:end
// sf:TURF&!LAWN_PATTERN+
    // irrigation and soil patches (40 m and 13 m): lusher and bluer, or thinner and yellower.
    let patchy = st_noise(p / 41.0 + vec2<f32>(7.1, 3.9)) * 0.6 + st_noise(p / 13.0 + vec2<f32>(1.3, 8.4)) * 0.4;
    let lush = (patchy - 0.5) * 2.0;
    alb = alb * mix(vec3<f32>(1.0), select(vec3<f32>(1.1, 1.02, 0.78), vec3<f32>(0.9, 1.04, 1.06), lush > 0.0), abs(lush) * 0.5);
    alb = alb * (1.0 + 0.14 * lush);
    // clumps and tufts (2.2 m and 0.7 m), gone where a pixel spans them.
    let ck = 1.0 - smoothstep(0.4, 1.4, fw);
    let tk = 1.0 - smoothstep(0.12, 0.45, fw);
    let clump = (st_noise(p / 2.2 + vec2<f32>(4.4, 0.7)) - 0.5) * ck + (st_noise(p / 0.7 + vec2<f32>(9.2, 5.5)) - 0.5) * tk * 0.6;
    alb = alb * (1.0 + 0.26 * clump);
    // dry and worn patches (a mown lawn's under-watered spots, the trodden ground), ~15 %.
    let dry_f = st_noise(p / 23.0 + vec2<f32>(2.7, 6.1)) * 0.65 + st_noise(p / 6.5 + vec2<f32>(5.3, 1.9)) * 0.35;
    let dry = smoothstep(0.64, 0.8, dry_f) * w.x;
    let straw = vec3<f32>(dot(alb, vec3<f32>(0.2126, 0.7152, 0.0722))) * vec3<f32>(1.5, 1.12, 0.62);
    alb = mix(alb, straw, dry * 0.75);
    // the mower's stripes along the street grid's axis.
    let d = GF_AXIS;
    let across = dot(p, vec2<f32>(-d.y, d.x)) / NT_TURF_STRIPE_M;
    let sk = (1.0 - smoothstep(0.25, 0.6, fw / NT_TURF_STRIPE_M)) * w.x * (1.0 - dry);
    if (sk > 0.0) {
        let lean = clamp(sin(across * 3.14159265) * 4.0, -1.0, 1.0);
        let toward = dot(vec2<f32>(v.x, v.z), d); // + : the eye stands where the blades lean
        alb = alb * (1.0 - NT_TURF_STRIPE * lean * toward * sk);
    }
// sf:end
// sf:TURF&LAWN_PATTERN+
    alb = nt_lawn_pattern(alb, w, p, v, fw); // (`--lawn-pattern`) in place of the tones and stripes above
// sf:end
// sf:TURF&TURF_SWARD+
    // (`--turf-sward`) the mapped lawn's colour, wear and straw from the sward's field (turf_sward.wgsl)
    let ts_w = clamp(ts_lawn_w, 0.0, 1.0) * w.x;
    let ts_patch = TsPatch(TS_PRESET_IRRIGATED_PARK, ts_aerial_wear, 1.0e4);
    var ts_ao_mod = 1.0;
    if (ts_w > 0.0) {
        var ts_s = *s;
        ts_s.albedo = alb;
        ts_s.ao = 1.0;
        ts_surface(&ts_s, world, n, dpx, dpy, ts_patch);
        alb = mix(alb, ts_s.albedo, ts_w);
        let ts_rough = select(ts_s.rough, mix(ts_s.rough, nt_lawn_floor.w, 0.68), LB_LAWN_PHOTOREAL && nt_lawn_floor.w > 0.01);
        (*s).rough = mix((*s).rough, ts_rough, ts_w);
        ts_ao_mod = mix(1.0, ts_s.ao, ts_w);
    }
// sf:end
// sf:TURF&!TURF_SWARD+
    // Spectral chlorophyll canopy optics: dual-lobe sunlit golden-green transmission + grazing
    // waxy satin blade sheen on sunlit hillsides, keeping shaded slopes & wall shadows luminous
    // cool forest-emerald (never crushed coal black) via sky/grass indirect bounce lift.
    let graz = 1.0 - mv;
    let fwd = smoothstep(-0.2, 0.85, dot(-v, l));
    let half_v = normalize(l + v);
    let ndh = max(dot((*s).n, half_v), 0.0);
    let satin = share * pow(graz, 2.2) * pow(ndh, 6.0) * 0.16 * w.x;
    let sun_glow = share * (0.48 + 0.55 * graz + 0.38 * fwd);
    var sun_tint = mix(vec3<f32>(1.0), vec3<f32>(1.13, 1.06, 0.76), clamp(sun_glow * 0.76, 0.0, 1.0)) + vec3<f32>(1.05, 1.10, 0.78) * satin;
    let day_turf = select(1.0, smoothstep(-0.02, 0.12, look.sun.y), SF_PHOTOREAL);
    var moist_k = 0.0;
    var wall_lift = 1.0;
    var sky_v_t = 1.0;
    if (amb_on()) {
        let sky_v = amb_vis(amb_sample(world, n), n);
        sky_v_t = sky_v;
        // Only apply canopy moisture darkening on sunlit/dappled ground; in deep wall shadow,
        // lift albedo & AO gently to represent sunlit-hillside & open-sky indirect bounce
        // (strictly gated to daylight under `SF_PHOTOREAL` so night grass verges stay grounded).
        moist_k = (1.0 - smoothstep(0.56, 0.90, sky_v)) * w.x * smoothstep(0.15, 0.65, share);
        let wall_crush = 1.0 - smoothstep(0.15, 0.72, sky_v);
        wall_lift = 1.0 + 0.95 * wall_crush * (1.0 - share) * w.x * day_turf * ci_fill();
    }
    let canopy_tint = mix(vec3<f32>(1.0), select(vec3<f32>(0.76, 0.90, 0.80), vec3<f32>(0.88, 0.92, 0.76), LB_LAWN_MIX || LB_LAWN_PHOTOREAL), moist_k * 0.55);
    var shade_base_t = select(vec3<f32>(0.84, 1.05, 1.14), vec3<f32>(1.06, 1.01, 0.82), LB_LAWN_MIX);
    var ao_sh_floor = 0.66;
    var pr_crevice_ao = 1.0;
    var pr_trim_crease = 0.0;
    var pr_collar = vec2<f32>(0.0);
    var pr_mulch_boost = 1.0;
    var pr_sh_use = share;
    var pr_gold_cast = 0.0;
    var pr_wear = vec2<f32>(0.0);
    var pr_earth_scale = 1.0;
    var pr_leaf_zone = 0.0;
    var pr_leaf_scale = 1.0;
    if (LB_LAWN_PHOTOREAL) {
        let dist_t = length(frame.cam_pos.xyz - world);
        let env_i_pr = mix(look.ambient.w * look.env_class.x, 1.0, lk_phys());
        let sky_irr_pr = look.hemi_sky.xyz + look.ambient.xyz + lk_sh(n) * env_i_pr;
        let amb_len = max(length(sky_irr_pr), 0.05);
        let wx_ov_t = smoothstep(0.15, 0.65, clamp(look.wx.x, 0.0, 1.0));
        let sun_contrast = smoothstep(0.15, 1.2, length(look.key.xyz) / amb_len) * (1.0 - wx_ov_t);
        pr_mulch_boost = 1.0 + (1.0 - share) * sun_contrast * 0.65 * (0.55 + 0.45 * clamp(wall_lift - 1.0, 0.0, 1.0));
        let high_sun_t = smoothstep(0.45, 0.72, l.y);
        let low_sun_t = 1.0 - high_sun_t;
        // Smooth physical sky-ratio shadow share under low-sun golden hour so parallel palm shadow
        // penumbras never snap abruptly when `--phys-sky` reduces legacy `hemi_sky + ambient`.
        let amb_pr_l = dot(max(sky_irr_pr, vec3<f32>(0.0)), vec3<f32>(0.2126, 0.7152, 0.0722));
        let share_pr = key / max(key + amb_pr_l, 1e-6);
        pr_sh_use = mix(share, share_pr, low_sun_t * sun_contrast);
        // Fresh SF spring-green sunlit hillside parity with 3D blades across both low-sun & high-sun.
        if (sun_contrast > 0.01 && share > 0.005) {
            let pr_sun_rgb = mix(vec3<f32>(1.02, 1.10, 0.78), vec3<f32>(1.15, 1.18, 0.68), high_sun_t);
            let pr_sat_rgb = mix(vec3<f32>(1.02, 1.12, 0.78), vec3<f32>(1.10, 1.16, 0.70), high_sun_t);
            let pr_sun_tint = mix(vec3<f32>(1.0), pr_sun_rgb, clamp(sun_glow * 0.78, 0.0, 1.0)) + pr_sat_rgb * satin;
            sun_tint = mix(sun_tint, pr_sun_tint, sun_contrast);
        }

        // Completely replace planar-XZ stretched vertical ribbing from `cc0_ground` on sloped
        // median shoulders & near-vertical curb transitions (`n.y < 0.95`) with un-stretched
        // isotropic 3D turf/soil grain BEFORE any downstream mixing.
        let slope_bank = smoothstep(0.95, 0.72, n.y) * w.x;
        if (slope_bank > 0.005) {
            let fine_iso = 1.0 - smoothstep(0.03, 0.22, fw);
            let iso_a = lm_noise(world * 2.4 + vec3<f32>(1.7, 4.3, 9.1));
            let iso_b = lm_noise(world * 7.5 + vec3<f32>(6.2, 2.1, 3.7));
            let iso_c = lm_noise(world * 19.0 + vec3<f32>(11.3, 8.7, 2.9));
            let curb_seam = smoothstep(0.55, 0.18, n.y);
            let iso_mod = clamp(1.0 + iso_a * 0.14 + iso_b * 0.12 + iso_c * mix(0.06, 0.14, curb_seam) * fine_iso, 0.74, 1.24);
            let iso_base = mix(vec3<f32>(0.036, 0.054, 0.012), vec3<f32>(0.039, 0.062, 0.013), sun_contrast);
            // Steep curb-skirt transitions (`n.y < 0.55`, e.g. `shadow_curb` median edges) settle
            // into grounded dark root-shadow soil/thatch and tilt their shading normal upward so
            // low afternoon sun never turns a vertical curb skirt into a bright smooth yellow wedge.
            let iso_turf = mix(iso_base, vec3<f32>(0.025, 0.031, 0.011), curb_seam * 0.92) * iso_mod;
            alb = mix(alb, iso_turf, slope_bank * 0.96);
            let iso_ao = clamp((0.76 + iso_a * 0.14 + iso_b * 0.08) * mix(1.0, 0.66, curb_seam), 0.42, 0.96);
            (*s).ao = mix((*s).ao, iso_ao, slope_bank * 0.92);
            let bank_n = normalize(mix(n, vec3<f32>(0.0, 1.0, 0.0), curb_seam * 0.84));
            (*s).n = normalize(mix((*s).n, bank_n, slope_bank * 0.95));
            canopy = mix(canopy, clamp(canopy, 0.78, 1.00), slope_bank * 0.90);
            sun_tint = mix(sun_tint, mix(vec3<f32>(1.00, 1.06, 0.84), vec3<f32>(0.96, 0.94, 0.78), curb_seam), slope_bank * 0.80);
        }

        // Near-field root/soil/thatch floor right underneath 3D blades (`< 10.5 m`), extending
        // smoothly onto sloped median shoulders (`n.y >= 0.42`) with velvety dark crevices (`Crush < 1.5%`).
        let flat_k = smoothstep(0.42, 0.76, n.y);
        let synth_near = (1.0 - smoothstep(3.5, 10.5, dist_t)) * flat_k;
        let near_floor_w = max(nt_lawn_floor.x, synth_near * slope_bank);
        let soil_share = select(nt_lawn_floor.y, clamp(0.32 + 0.35 * st_noise(p / 0.55 + vec2<f32>(4.2, 8.7)), 0.0, 1.0), nt_lawn_floor.x < 0.05);
        let rhm_ao_val = select(nt_lawn_floor.z, 0.65, nt_lawn_floor.x < 0.05);
        let view_gap = smoothstep(0.08, 0.32, mv);
        let soil_floor_w = near_floor_w * w.x * flat_k * mix(0.60, 1.0, view_gap);
        if (soil_floor_w > 0.001) {
            let alb_l = dot(alb, vec3<f32>(0.2126, 0.7152, 0.0722));
            let rhm_crevice = 1.0 - smoothstep(0.46, 0.88, rhm_ao_val);
            let soil_crev = clamp(soil_share * (0.45 + 0.55 * rhm_crevice), 0.0, 1.0);
            let soil_sh_l = mix(0.66, 0.48, high_sun_t);
            let soil_su_l = mix(0.68, 0.56, high_sun_t);
            let soil_l_mul = mix(0.90, mix(soil_sh_l, soil_su_l, pr_sh_use), sun_contrast);
            let thatch_sh_l = mix(0.78, 0.66, high_sun_t);
            let thatch_su_l = mix(0.84, 0.78, high_sun_t);
            let thatch_l_mul = mix(0.98, mix(thatch_sh_l, thatch_su_l, pr_sh_use), sun_contrast);
            let soil_col = vec3<f32>(alb_l) * (vec3<f32>(1.24, 0.94, 0.48) * soil_l_mul);
            let thatch_col = vec3<f32>(alb_l) * (vec3<f32>(1.10, 0.98, 0.46) * thatch_l_mul);
            let floor_col = mix(thatch_col, soil_col, soil_crev);
            let floor_mix = soil_floor_w * mix(0.36, 0.60, soil_crev);
            alb = mix(alb, floor_col, floor_mix);
            sun_tint = mix(sun_tint, vec3<f32>(1.0), soil_floor_w * soil_crev * 0.55);
            let crev_sun_ao = mix(mix(0.76, 0.62, high_sun_t), mix(0.86, 0.72, high_sun_t), pr_sh_use);
            pr_crevice_ao = mix(1.0, mix(0.95, crev_sun_ao, sun_contrast), soil_floor_w * (0.45 + 0.55 * rhm_crevice));
        }

        // Tight 2–5 cm dark soil/thatch trim crease + damp contact AO where lawn meets curbs, retaining
        // walls & flush sidewalks (perturbed with fine organic noise so no synthetic line forms).
        var wall_foot_t = 0.0;
        let near_edge_fade = 1.0 - smoothstep(10.0, 26.0, dist_t);
        if (near_edge_fade > 0.005) {
            let margin_crease = smoothstep(0.03, 0.22, w.x) * (1.0 - smoothstep(0.42, 0.86, w.x));
            let curb_tuck = smoothstep(0.95, 0.74, n.y) * smoothstep(0.48, 0.66, n.y);
            wall_foot_t = select(0.0, 1.0 - smoothstep(0.24, 0.76, sky_v_t), amb_on()) * w.x;
            let crease_n = st_noise(p / 0.35 + vec2<f32>(3.4, 7.2)) * 0.65 + st_noise(p / 0.11 + vec2<f32>(9.1, 2.8)) * 0.35;
            pr_trim_crease = clamp(max(margin_crease * 0.96, max(curb_tuck * 0.52, wall_foot_t * 0.88)), 0.0, 1.0)
                * near_edge_fade * mix(0.68, 1.15, crease_n);
            if (pr_trim_crease > 0.005) {
                let trim_col = vec3<f32>(0.025, 0.020, 0.012);
                alb = mix(alb, trim_col, clamp(pr_trim_crease * 0.50, 0.0, 0.58));
                (*s).rough = mix((*s).rough, 0.94, pr_trim_crease * 0.72);
            }
        }

        // Shared world-space aged lawn wear & concentrated flush sidewalk/walkway seam wear
        // (1:1 aligned with `lawn_blades_cull.wgsl`: subtle ~3-4% small open-hillside worn pockets,
        // suppressed around foreground palm bases & strictly zero across `is_med_t` median turf).
        let is_med_t = p.x > -588.0 && p.x < -556.0 && p.y > 1845.0 && p.y < 2175.0;
        let walk_d_t = nt_dolores_walk_edge_dist(p, dist_t);
        let seam_margin_045 = max(
            smoothstep(0.04, 0.18, w.x) * (1.0 - smoothstep(0.24, 0.72, w.x)),
            1.0 - smoothstep(0.0, 0.48, walk_d_t),
        );
        let wear_slope_g = smoothstep(0.76, 0.93, n.y) * (1.0 - smoothstep(0.25, 0.70, wall_foot_t)) * w.x;
        if (wear_slope_g > 0.01 && !is_med_t) {
            let rw_t = nt_lawn_wear(p);
            let palm_g_t = nt_rim_palm_bare_guard(p);
            let seam_n_t = nt_wear_noise2(p / 0.85 + vec2<f32>(7.3, 4.1)) * 0.60
                + nt_wear_noise2(p / 0.32 + vec2<f32>(13.5, 2.9)) * 0.40;
            let seam_wear_t = seam_margin_045 * smoothstep(0.28, 0.78, seam_n_t);
            pr_wear = vec2<f32>(
                clamp(rw_t.x * wear_slope_g + seam_wear_t * 0.62 * wear_slope_g, 0.0, 1.0),
                clamp(rw_t.y * wear_slope_g * palm_g_t + seam_wear_t * 0.36 * wear_slope_g * palm_g_t, 0.0, 1.0),
            );
            pr_earth_scale = mix(1.24, 1.0 + (1.0 - pr_sh_use) * mix(0.58, 0.42, high_sun_t), sun_contrast);
        }

        pr_collar = nt_palm_mulch_collar(p, dist_t);

        // Fallen dried-leaf zone concentrated along flush sidewalk/walkway borders (`0..1.1 m`),
        // inside worn thin patches, and under tree canopy drip lines (`sky_v_t` + palm collars).
        let border_leaf_w = max(
            smoothstep(0.04, 0.22, w.x) * (1.0 - smoothstep(0.45, 0.985, w.x)),
            1.0 - smoothstep(0.0, 1.15, walk_d_t),
        );
        let canopy_leaf_raw = select(0.0, 1.0 - smoothstep(0.42, 0.86, sky_v_t), amb_on()) * w.x;
        let med_canopy_mul = select(1.0, mix(0.28, 0.72, smoothstep(5.5, 11.0, dist_t)), is_med_t);
        let leaf_drift_t = 0.45 + 0.75 * smoothstep(0.28, 0.78, st_noise(p / 1.45 + vec2<f32>(5.7, 9.3)));
        let wear_leaf_w = clamp(pr_wear.x * 0.55 + pr_wear.y * 0.85, 0.0, 1.0);
        pr_leaf_zone = clamp(
            border_leaf_w * 0.92 + wall_foot_t * 0.45 + wear_leaf_w * 0.68 + canopy_leaf_raw * 0.72 * med_canopy_mul + pr_collar.x * 0.55,
            0.0,
            1.0,
        ) * leaf_drift_t * smoothstep(0.70, 0.86, n.y) * smoothstep(0.03, 0.16, w.x);
        pr_leaf_scale = mix(1.18, mix(0.76, 1.0, pr_sh_use), sun_contrast);

        // Real SF Mission Dolores Park & Dolores St fresh medium green under overcast (`ov_hill_t`,
        // matching `dol_ov` 1:1 with preserved luminance), readable deep cool-emerald midday cast
        // shadow, and rich medium moss-green afternoon shadow (`golden_park` & `golden_park_exact`).
        let crest_tame = smoothstep(0.04, 0.28, mv);
        let high_shade_t = mix(vec3<f32>(0.96, 1.02, 0.82), vec3<f32>(0.88, 1.08, 1.02), pow(graz, 2.2) * crest_tame);
        let low_shade_t = mix(vec3<f32>(0.96, 1.08, 0.78), vec3<f32>(1.02, 1.16, 0.82), pow(graz, 1.6) * crest_tame);
        let canopy_shade_t = mix(low_shade_t, high_shade_t, high_sun_t);
        let ov_hill_t = vec3<f32>(2.02, 2.12, 1.98);
        let shade_base_raw = mix(ov_hill_t, canopy_shade_t, sun_contrast);
        let floor_sh_sun = mix(vec3<f32>(1.02, 1.04, 0.76), vec3<f32>(0.98, 0.96, 0.80), high_sun_t);
        let floor_shade_t = mix(ov_hill_t * vec3<f32>(0.95, 0.95, 0.92), floor_sh_sun, sun_contrast);
        shade_base_t = mix(shade_base_raw, floor_shade_t, soil_floor_w);
        let cast_sh = (1.0 - pr_sh_use) * sun_contrast * smoothstep(0.05, 0.25, l.y) * w.x;
        pr_gold_cast = low_sun_t * cast_sh;
        if (cast_sh > 0.001) {
            let mid_sh_lift = mix(vec3<f32>(1.38, 1.56, 1.12), vec3<f32>(1.36, 1.66, 1.54), high_sun_t);
            let floor_sh_lift = mix(vec3<f32>(1.14, 1.16, 0.82), vec3<f32>(0.68, 0.66, 0.54), high_sun_t);
            let target_lift = mix(mid_sh_lift, floor_sh_lift, soil_floor_w);
            let cast_lift = mix(vec3<f32>(1.0), target_lift, cast_sh * ci_fill());
            shade_base_t = shade_base_t * cast_lift;
        }
        let ao_mid_sun = mix(0.72, 0.68, high_sun_t);
        let ao_fl_sun = mix(0.58, 0.34, high_sun_t);
        ao_sh_floor = mix(mix(0.86, ao_mid_sun, sun_contrast), mix(0.84, ao_fl_sun, sun_contrast), soil_floor_w);
    }
    let shade_tint = mix(vec3<f32>(1.0), shade_base_t, (1.0 - pr_sh_use) * w.x);
    let spectral = mix(vec3<f32>(1.0), sun_tint * shade_tint * canopy_tint * wall_lift, w.x);
    // (`--photoreal`) the night turf (`day_turf`) over `--lawn-photoreal`'s terms.
    let canopy_eff = select(canopy, mix(0.62, canopy, day_turf), SF_PHOTOREAL);
    (*s).albedo = mix((*s).albedo, alb * canopy_eff * spectral, w.y);
    (*s).ao = mix((*s).ao, max((*s).ao, ao_sh_floor), (1.0 - pr_sh_use) * w.x * day_turf);
    if (LB_LAWN_PHOTOREAL) {
        (*s).ao = clamp((*s).ao * pr_crevice_ao * (1.0 - 0.44 * pr_trim_crease), 0.22, 1.0);
        nt_apply_lawn_wear(s, world, n, dpx, dpy, pr_wear, fw, pr_earth_scale);
        nt_apply_palm_mulch(s, world, n, dpx, dpy, pr_collar, pr_mulch_boost);
        nt_apply_fallen_leaves(s, world, n, dpx, dpy, pr_leaf_zone, fw, pr_leaf_scale);
        // Physical warm golden-hour sunlit-hillside bounce lifting parallel palm shadows smoothly
        // (matching `lawn_blades_draw.wgsl` `gold_bounce` 1:1; strictly 0 outside low-sun golden hour).
        if (pr_gold_cast > 0.001) {
            let gold_graz_t = 0.80 + 0.42 * graz;
            let gold_base = mix(alb * canopy_eff, (*s).albedo, clamp(pr_wear.y * 0.75, 0.0, 0.75));
            let gold_emit = gold_base * look.key.xyz * vec3<f32>(0.132, 0.128, 0.056) * (pr_gold_cast * gold_graz_t * (1.0 - pr_collar.x) / 3.14159265);
            rm_emit = rm_emit + gold_emit * ci_fill();
        }
    }
// sf:end
// sf:TURF&TURF_SWARD+
    // (`--turf-sward`) on a mapped lawn (the pre-aerial tone's weight, `nt_lawn_keep`) the
    // canopy's optics from the sward's material (turf_sward.wgsl `ts_canopy_tint`): toward the
    // sun the blades' transmitted green and a sheen, not a gold glow; no blue cast in the shade
    // and no lift of the shade; the forward lobe of the RPV capped. Elsewhere as before.
    let graz = 1.0 - mv;
    let fwd = smoothstep(-0.2, 0.85, dot(-v, l));
    let half_v = normalize(l + v);
    let ndh = max(dot((*s).n, half_v), 0.0);
    let satin = share * pow(graz, 2.2) * pow(ndh, 6.0) * 0.16 * w.x;
    let sun_glow = share * (0.48 + 0.55 * graz + 0.38 * fwd);
    var sun_tint = mix(vec3<f32>(1.0), vec3<f32>(1.13, 1.06, 0.76), clamp(sun_glow * 0.76, 0.0, 1.0)) + vec3<f32>(1.05, 1.10, 0.78) * satin;
    let day_turf = select(1.0, smoothstep(-0.02, 0.12, look.sun.y), SF_PHOTOREAL);
    var moist_k = 0.0;
    var wall_lift = 1.0;
    if (amb_on()) {
        let sky_v = amb_vis(amb_sample(world, n), n);
        moist_k = (1.0 - smoothstep(0.56, 0.90, sky_v)) * w.x * smoothstep(0.15, 0.65, share);
        let wall_crush = 1.0 - smoothstep(0.15, 0.72, sky_v);
        wall_lift = 1.0 + 0.95 * wall_crush * (1.0 - share) * w.x * mix(1.0, 0.55, ts_w) * day_turf;
    }
    let canopy_tint = mix(vec3<f32>(1.0), select(vec3<f32>(0.76, 0.90, 0.80), vec3<f32>(0.88, 0.92, 0.76), LB_LAWN_MIX || LB_LAWN_PHOTOREAL), moist_k * 0.55);
    let shade_tint = mix(vec3<f32>(1.0), select(vec3<f32>(0.84, 1.05, 1.14), vec3<f32>(1.06, 1.01, 0.82), LB_LAWN_MIX || LB_LAWN_PHOTOREAL), (1.0 - share) * w.x);
    let crest_tame_ts = smoothstep(0.04, 0.28, mv);
    var ts_shade_col = select(vec3<f32>(1.05, 1.01, 0.84), mix(vec3<f32>(1.06, 1.00, 0.82), vec3<f32>(0.96, 1.04, 1.10), pow(graz, 2.2) * crest_tame_ts), LB_LAWN_PHOTOREAL);
    var ts_ao_sh_floor = 0.66;
    var ts_soil_w = 0.0;
    if (LB_LAWN_PHOTOREAL) {
        let env_i_pr = mix(look.ambient.w * look.env_class.x, 1.0, lk_phys());
        let sky_irr_pr = look.hemi_sky.xyz + look.ambient.xyz + lk_sh(n) * env_i_pr;
        let amb_len = max(length(sky_irr_pr), 0.05);
        let sun_contrast = smoothstep(0.15, 1.2, length(look.key.xyz) / amb_len);
        let flat_k = smoothstep(0.85, 0.95, n.y);
        let soil_share = nt_lawn_floor.y;
        let view_gap = smoothstep(0.08, 0.32, mv);
        ts_soil_w = nt_lawn_floor.x * w.x * flat_k * mix(0.60, 1.0, view_gap);
        if (ts_soil_w > 0.001) {
            let alb_l = dot(alb, vec3<f32>(0.2126, 0.7152, 0.0722));
            let rhm_crevice = 1.0 - smoothstep(0.46, 0.88, nt_lawn_floor.z);
            let soil_crev = clamp(soil_share * (0.45 + 0.55 * rhm_crevice), 0.0, 1.0);
            let soil_l_mul = mix(0.74, 0.64, sun_contrast);
            let thatch_l_mul = mix(0.92, 0.88, sun_contrast);
            let soil_col = vec3<f32>(alb_l) * (vec3<f32>(1.26, 0.97, 0.50) * soil_l_mul);
            let thatch_col = vec3<f32>(alb_l) * (vec3<f32>(1.12, 1.02, 0.48) * thatch_l_mul);
            let floor_mix = ts_soil_w * mix(0.32, 0.55, soil_crev);
            alb = mix(alb, mix(thatch_col, soil_col, soil_crev), floor_mix);
            sun_tint = mix(sun_tint, vec3<f32>(1.0), ts_soil_w * soil_crev * 0.55);
        }
        ts_shade_col = mix(ts_shade_col, vec3<f32>(1.08, 0.98, 0.84), ts_soil_w);
        // Cohesive sunny-day open-sky cast-shadow luminosity lift (gated by sun_contrast so overcast stays 1:1 unchanged):
        // smoothly lifts mid/far shaded turf while keeping the near soil/thatch floor darker and warmer than upper blades.
        let cast_sh = (1.0 - share) * sun_contrast * smoothstep(0.05, 0.25, l.y);
        if (cast_sh > 0.001) {
            let cool_lift = mix(vec3<f32>(1.36, 1.56, 1.66), vec3<f32>(1.10, 0.98, 0.86), ts_soil_w);
            ts_shade_col = ts_shade_col * mix(vec3<f32>(1.0), cool_lift, cast_sh);
        }
        ts_ao_sh_floor = mix(0.66, mix(0.56, 0.44, sun_contrast), ts_soil_w);
    }
    let spectral_old = mix(vec3<f32>(1.0), sun_tint * shade_tint * canopy_tint * wall_lift, w.x);
    let ts_tint = ts_canopy_tint(alb, n, v, l, share, ts_patch);
    let ts_tint_eff = mix(ts_tint, vec3<f32>(1.0), ts_soil_w * 0.55);
    let ts_shade = mix(vec3<f32>(1.0), ts_shade_col, (1.0 - share) * ts_w);
    let spectral = mix(spectral_old, ts_tint_eff * ts_shade * canopy_tint * wall_lift, ts_w);
    let canopy_eff = select(canopy, mix(0.62, canopy, day_turf), SF_PHOTOREAL);
    let canopy_ts = mix(canopy_eff, min(canopy_eff, mix(1.46, 1.24, fwd)), ts_w);
    (*s).albedo = mix((*s).albedo, alb * canopy_ts * spectral, w.y);
    (*s).ao = mix((*s).ao, max((*s).ao, ts_ao_sh_floor), (1.0 - share) * w.x * day_turf);
    if (LB_LAWN_PHOTOREAL) {
        (*s).ao = clamp((*s).ao * ts_ao_mod, mix(0.45, 0.34, ts_soil_w), 1.10);
        let ts_dist = length(frame.cam_pos.xyz - world);
        nt_apply_palm_mulch(s, world, n, dpx, dpy, nt_palm_mulch_collar(p, ts_dist), 1.0);
    }
// sf:end
// sf:TURF+
}
// sf:end
// sf:COVER+

// ---- ground cover (`--ground-cover`; this block is in the shader only with it) ----
// The city's unbuilt hills and wild parks (ground2.rs `hill_tone`: dry summer
// grass through coyote brush to groves, by the measured vegetation share) are a
// mosaic with edges, not a smear of tones: golden annual grass, coyote brush and
// chaparral in clumps and up the steep faces, eucalyptus, cypress and oak groves
// (more on the north faces), and the Franciscan chert breaking through on the
// steep faces and the ridges (thin red-brown beds, weathered dull). The mosaic is
// fractal noise from 48 m down to the pixel round the tone's level (each octave
// faded where a pixel spans it), cut with a crisp edge as wide as the pixel.
//
// Brush and groves are crowns over grass. Where a pixel resolves them each crown
// is drawn: a spheroid in a jittered cell (groves: cells of 7 m, crowns 3.2-4.6 m
// across the radius, their base 2.5 m up; brush: cells of 2.4 m, 0.8-1.4 m, on the
// ground), its normal bent over the dome so the light finds its sunlit and shaded
// sides, leaf clumps in it, and the shadows the crowns cast along the sun's path
// (a ray from the pixel toward the sun tested against the crowns round where it
// crosses their height). Where a pixel spans them, Li and Strahler's
// geometric-optical shares (1992, as the far hills' `--hill-cover`): sunlit and
// shaded crown and grass seen in the proportions the sun's and the eye's gap
// probabilities give, with the hotspot. Direct and sky light are weighed by the
// sun's share of the light at the pixel (the building shadow taken).
const NC_WOOD_CELL: f32 = 7.0;
const NC_WOOD_BASE: f32 = 2.5;
const NC_BRUSH_CELL: f32 = 2.4;
// straw on the hills (ground2.rs DRY_A / DRY_B), coyote brush, a grove's crowns, chert
const NC_BRUSH: vec3<f32> = vec3<f32>(0.050, 0.056, 0.032);
const NC_WOOD: vec3<f32> = vec3<f32>(0.030, 0.042, 0.024);
const NC_CHERT: vec3<f32> = vec3<f32>(0.150, 0.092, 0.066);

fn nc_fbm(p: vec2<f32>, s0: f32, octaves: i32, fp: f32) -> f32 {
    var sum = 0.0;
    var norm = 0.0;
    var a = 1.0;
    var sc = s0;
    for (var i = 0; i < octaves; i = i + 1) {
        let k = 1.0 - smoothstep(0.6 * sc, 1.8 * sc, fp);
        sum = sum + a * mix(0.5, st_noise(p / sc + vec2<f32>(f32(i) * 7.31, f32(i) * 3.17)), k);
        norm = norm + a;
        a = a * 0.6;
        sc = sc * 0.37;
    }
    return sum / norm;
}

// How much of a ground tone (before the scans) is the hills' cover, and its level along
// ground2.rs's line: 0 straw, 1 coyote brush, 2 grove (x weight, y level).
fn nt_cover_weight(c: vec3<f32>) -> vec2<f32> {
    let lum = max(dot(c, vec3<f32>(0.2126, 0.7152, 0.0722)), 1e-5);
    let gr = c.g / max(c.r, 1e-5);
    let br = c.b / max(c.r, 1e-5);
    let x = log(lum);
    // the line in (ln luminance, g/r): straw (-1.24, 0.91), brush (-2.94, 1.29), grove (-3.44, 1.76)
    var t = clamp((-1.24 - x) / 1.70, 0.0, 1.0);
    var line = mix(0.91, 1.29, t);
    if (x < -2.94) {
        let u = clamp((-2.94 - x) / 0.5, 0.0, 1.0);
        t = 1.0 + u;
        line = mix(1.29, 1.76, u);
    }
    let br_max = mix(0.64, 0.8, clamp(t - 0.8, 0.0, 1.0));
    // (not the paler sand, bare earth and paving tones mapped on the flat: straw is ln 0.26-0.32;
    // and never bright irrigated mown park lawns, which belong to `nt_turf` rather than wild coyote brush)
    let mown_green = smoothstep(1.06, 1.16, gr) * smoothstep(1.18, 1.38, c.g / max(c.b, 1e-5)) * smoothstep(0.055, 0.085, lum);
    let w = (1.0 - smoothstep(0.12, 0.24, abs(gr - line))) * (1.0 - smoothstep(br_max, br_max + 0.06, br)) * smoothstep(-4.3, -3.9, x) * (1.0 - smoothstep(-1.08, -0.95, x)) * (1.0 - mown_green);
    return vec2<f32>(w, t);
}

// sec and tan of the equivalent sphere's angle for a spheroid of half height b over radius r.
fn nc_sec_eq(tan_t: f32, br: f32) -> vec2<f32> {
    let t = br * tan_t;
    return vec2<f32>(sqrt(1.0 + t * t), t);
}

// The geometric-optical shares (farshore.wgsl `fs_go`): x the ground sunlit and seen,
// y the ground seen, z the crowns seen, w the crowns seen sunlit.
fn nc_go(lam: f32, tan_i: f32, tan_v: f32, cos_phi: f32, sin_phi: f32, br: f32, hb: f32) -> vec4<f32> {
    let i = nc_sec_eq(tan_i, br);
    let v = nc_sec_eq(tan_v, br);
    let d2 = max(i.y * i.y + v.y * v.y - 2.0 * i.y * v.y * cos_phi, 0.0);
    let x = i.y * v.y * sin_phi;
    let cos_t = clamp(hb * sqrt(d2 + x * x) / (i.x + v.x), -1.0, 1.0);
    let t = acos(cos_t);
    let overlap = (t - sin(t) * cos_t) * (i.x + v.x) / 3.14159265;
    let pv = exp(-lam * v.x);
    let kg = exp(-lam * (i.x + v.x - overlap));
    let ci = 1.0 / i.x;
    let cv = 1.0 / v.x;
    let cos_xi = ci * cv + i.y * ci * v.y * cv * cos_phi;
    let lit = 0.5 * (1.0 + cos_xi) * mix(1.0, 0.55, 1.0 - exp(-lam * i.x));
    return vec4<f32>(kg, pv, 1.0 - pv, (1.0 - pv) * lit);
}

// One crown layer at p (m): the topmost crown over p in the 3 x 3 cells round it.
// x its cover (antialiased by fw), y its surface's height over its base (m), zw the
// offset from its centre (m); `r` the crown's radius out of its cell's.
struct NcCrown {
    cover: f32,
    z: f32,
    d: vec2<f32>,
    r: f32,
    seed: f32,
};

fn nc_crown_at(p: vec2<f32>, cell: f32, density: f32, rmin: f32, rmax: f32, hr: f32, salt: f32, fw: f32) -> NcCrown {
    var o: NcCrown;
    o.cover = 0.0;
    o.z = -1.0;
    o.d = vec2<f32>(0.0);
    o.r = 1.0;
    o.seed = 0.0;
    let g = p / cell;
    let i0 = floor(g);
    for (var y = -1; y <= 1; y = y + 1) {
        for (var x = -1; x <= 1; x = x + 1) {
            let id = i0 + vec2<f32>(f32(x), f32(y));
            if (st_hash(id + vec2<f32>(salt, 1.7)) >= density) {
                continue;
            }
            let c = (id + vec2<f32>(0.15) + 0.7 * vec2<f32>(st_hash(id + vec2<f32>(salt, 5.3)), st_hash(id + vec2<f32>(9.1, salt)))) * cell;
            let d = p - c;
            let seed = st_hash(id + vec2<f32>(salt, 13.0));
            let a = atan2(d.y, d.x);
            // a leafy outline: lobes round the crown
            let r = cell * mix(rmin, rmax, seed) * (1.0 + 0.1 * sin(a * 5.0 + seed * 40.0) + 0.06 * sin(a * 9.0 + seed * 71.0));
            let q = length(d) / r;
            let cov = clamp((1.0 - q) * r / max(fw, 1e-3) + 0.5, 0.0, 1.0);
            if (cov <= 0.0) {
                continue;
            }
            let z = r * hr * sqrt(max(1.0 - q * q, 0.0));
            if (z > o.z) {
                o.cover = max(o.cover, cov);
                o.z = z;
                o.d = d;
                o.r = r;
                o.seed = seed;
            }
        }
    }
    return o;
}

// The light the crowns of one layer leave on a point `p` at height `h` (m) on its
// way from the sun `l`: 1 open, down to `floor` through a crown.
fn nc_crown_shade(p: vec2<f32>, h: f32, l: vec3<f32>, cell: f32, density: f32, rmin: f32, rmax: f32, hr: f32, base: f32, salt: f32, floor_t: f32) -> f32 {
    let ly = max(l.y, 0.08);
    let lxz = l.xz / ly;
    var vis = 1.0;
    // where the sun's ray crosses the crowns' middle height, and a crown's height above and below it
    for (var k = -1; k <= 1; k = k + 1) {
        let hc = base + cell * rmax * hr * (0.5 + 0.45 * f32(k));
        if (hc <= h) {
            continue;
        }
        let q = p + lxz * (hc - h);
        let i0 = floor(q / cell);
        for (var y = -1; y <= 1; y = y + 1) {
            for (var x = -1; x <= 1; x = x + 1) {
                let id = i0 + vec2<f32>(f32(x), f32(y));
                if (st_hash(id + vec2<f32>(salt, 1.7)) >= density) {
                    continue;
                }
                let c = (id + vec2<f32>(0.15) + 0.7 * vec2<f32>(st_hash(id + vec2<f32>(salt, 5.3)), st_hash(id + vec2<f32>(9.1, salt)))) * cell;
                let r = cell * mix(rmin, rmax, st_hash(id + vec2<f32>(salt, 13.0)));
                // the spheroid as a sphere: heights scaled by 1 / hr
                let cy = base + r * hr * 0.35;
                let rel = vec3<f32>(c.x - p.x, (cy - h) / hr, c.y - p.y);
                let ld = normalize(vec3<f32>(l.x, l.y / hr, l.z));
                let t = dot(rel, ld);
                if (t <= 0.0) {
                    continue;
                }
                let d = sqrt(max(dot(rel, rel) - t * t, 0.0));
                vis = min(vis, mix(floor_t, 1.0, smoothstep(0.8 * r, 1.05 * r, d)));
            }
        }
    }
    return vis;
}

fn nt_cover(s: ptr<function, Surface>, wt: vec2<f32>, world: vec3<f32>, n: vec3<f32>, dpx: vec3<f32>, dpy: vec3<f32>) {
    let w = wt.x;
    if (w <= 0.0 || n.y < 0.3) {
        return;
    }
    let p = world.xz;
    let fw = max(length(dpx), length(dpy));
    let v = normalize(frame.cam_pos.xyz - world);
    let l = look.key_dir.xyz;
    let flat_n = max(length(n.xz), 1e-4);
    let slope = flat_n / max(n.y, 0.05); // rise over run
    let north = clamp(-n.z / flat_n, -1.0, 1.0) * smoothstep(0.05, 0.3, slope);
    // the mosaic round the tone's level: groves in the folds and on the north faces,
    // brush on the steep faces, chert on the steepest and the ridges
    let edge = clamp(fw / 8.0, 0.02, 0.3);
    let f1 = nc_fbm(p, 48.0, 5, fw);
    let f2 = nc_fbm(p + vec2<f32>(37.0, 91.0), 22.0, 4, fw);
    let lvl = wt.y + (f1 - 0.5) * 1.4 + 0.3 * north + 0.35 * smoothstep(0.25, 0.6, slope);
    let wood = smoothstep(1.45 - edge, 1.45 + edge, lvl + 0.25 * (f2 - 0.5));
    let brush = smoothstep(0.62 - edge, 0.62 + edge, lvl + 0.3 * (f2 - 0.5)) * (1.0 - wood);
    let rk = nc_fbm(p + vec2<f32>(13.0, 57.0), 30.0, 4, fw);
    // (the chert crops out where the slope sheds its soil: none on the flat)
    let rock = smoothstep(0.66 - edge, 0.66 + edge, rk + 0.45 * smoothstep(0.35, 0.9, slope)) * smoothstep(0.2, 0.45, slope) * (1.0 - wood);
    // the grass: its tone as the scans left it, drier on the south faces, greener in the swales
    let south = clamp(-north, 0.0, 1.0);
    var grass = (*s).albedo * (0.86 + 0.28 * nc_fbm(p + vec2<f32>(41.0, 5.0), 9.0, 3, fw));
    grass = grass * mix(vec3<f32>(1.0), vec3<f32>(1.08, 1.0, 0.86), south * 0.6);
    // chert: thin beds (4-12 cm) folded along the strike, red-brown to grey, dull
    let strike = vec2<f32>(0.83, 0.56);
    let beds = st_noise(vec2<f32>(dot(p, strike) * 9.0 + 2.0 * st_noise(p * 0.6), 0.5));
    let bk = 1.0 - smoothstep(0.03, 0.1, fw);
    var chert = NC_CHERT * mix(0.8, 1.15, rk) * mix(1.0, mix(0.7, 1.2, beds), bk);
    chert = mix(chert, vec3<f32>(0.11, 0.105, 0.095), smoothstep(0.55, 0.8, f2) * 0.6); // the greywacke and the lichen-grey faces
    let bg = mix(grass, chert, rock);
    // cover inside the patches: a closed grove ~0.85 with gaps, brush ~0.7
    let thin = nc_fbm(p + vec2<f32>(7.0, 29.0), 12.0, 3, fw);
    let f_wood = clamp(wood * (0.68 + 0.35 * thin), 0.0, 0.95);
    let f_brush = clamp(brush * (0.5 + 0.4 * thin), 0.0, 0.9);
    // the sun's share of the light here (its shadow taken), luminance-weighed
    let luma = vec3<f32>(0.2126, 0.7152, 0.0722);
    let nl_g = max(dot(n, l), 0.0);
    var key = dot(look.key.xyz, luma) * nl_g;
    if (key > 0.0) {
        key = key * lk_shadow_tent(world, n) * sky_cloud_transmittance(world);
    }
    let amb = dot(look.hemi_sky.xyz + look.ambient.xyz, luma);
    let share = key / max(key + amb, 1e-6);
    // the aggregate (a pixel spanning the crowns): geometric-optical shares in the ground's frame
    let ci = clamp(dot(n, l), 0.02, 1.0);
    let cv = clamp(dot(n, v), 0.02, 1.0);
    let tan_i = sqrt(1.0 - ci * ci) / ci;
    let tan_v = sqrt(1.0 - cv * cv) / cv;
    let lt = l - n * dot(n, l);
    let vt = v - n * dot(n, v);
    let cos_phi = clamp(dot(lt, vt) / max(length(lt) * length(vt), 1e-4), -1.0, 1.0);
    let sin_phi = sqrt(max(1.0 - cos_phi * cos_phi, 0.0));
    let lam_t = -log(1.0 - f_wood);
    let lam_s = -log(1.0 - f_brush);
    let go_t = nc_go(lam_t, tan_i, tan_v, cos_phi, sin_phi, 0.8, (NC_WOOD_BASE + 3.0) / 3.0);
    let go_s = nc_go(lam_s, tan_i, tan_v, cos_phi, sin_phi, 0.7, 1.0);
    let tone = 0.85 + 0.3 * f2;
    let brush_c = NC_BRUSH * tone;
    let wood_c = NC_WOOD * tone * mix(1.0, 0.8, clamp(north, 0.0, 1.0));
    // the brush over the grass (x sun, y sky as albedos), then the groves over that
    let lit_s = go_s.w / max(go_s.z, 1e-4);
    let b_sun = go_s.z * lit_s * brush_c + go_s.x * bg;
    let b_sky = go_s.z * brush_c + go_s.y * bg * (0.5 + 0.5 * exp(-lam_s));
    let lit_t = go_t.w / max(go_t.z, 1e-4);
    let t_sun = go_t.z * lit_t * wood_c + go_t.x * b_sun;
    let t_sky = go_t.z * wood_c + go_t.y * b_sky * (0.5 + 0.5 * exp(-lam_t));
    var alb = mix(t_sky, t_sun, share);
    // resolved crowns (groves to ~2.5 m a pixel, brush to ~0.8 m), drawn over the aggregate
    let k_wood = (1.0 - smoothstep(0.9, 2.6, fw)) * step(1e-3, f_wood);
    let k_brush = (1.0 - smoothstep(0.3, 0.8, fw)) * step(1e-3, f_brush);
    if (k_wood > 0.0 || k_brush > 0.0) {
        // the brush layer at the pixel: its crown, or the grass among them with their shadows
        var lb_sun = b_sun;
        var lb_sky = b_sky;
        var h = 0.0;
        if (k_brush > 0.0) {
            let tb = nc_crown_at(p, NC_BRUSH_CELL, f_brush * 1.3, 0.34, 0.6, 0.7, 5.0, fw);
            var r_sun = bg;
            var r_sky = bg * (0.5 + 0.5 * exp(-lam_s));
            if (tb.cover > 0.0) {
                let hz = tb.r * 0.7;
                let nn = normalize(vec3<f32>(tb.d.x / (tb.r * tb.r), max(tb.z, 0.05 * hz) / (hz * hz), tb.d.y / (tb.r * tb.r)));
                let clump = st_noise(p / 0.3 + vec2<f32>(tb.seed * 50.0)) - 0.5;
                let a = brush_c * mix(0.85, 1.2, tb.seed) * (1.0 + 0.4 * clump * (1.0 - smoothstep(0.1, 0.3, fw)));
                let c_sun = a * max(dot(nn, l), 0.0) / max(nl_g, 0.05);
                let c_sky = a * mix(0.6, 1.0, tb.z / max(hz, 1e-3));
                r_sun = mix(r_sun, c_sun, tb.cover);
                r_sky = mix(r_sky, c_sky, tb.cover);
                h = tb.z * tb.cover;
            }
            if (key > 0.0) {
                r_sun = r_sun * nc_crown_shade(p, h, l, NC_BRUSH_CELL, f_brush * 1.3, 0.34, 0.6, 0.7, 0.0, 5.0, 0.2);
            }
            lb_sun = mix(b_sun, r_sun, k_brush);
            lb_sky = mix(b_sky, r_sky, k_brush);
        }
        // the groves over it
        var lt_sun = go_t.z * lit_t * wood_c + go_t.x * lb_sun;
        var lt_sky = go_t.z * wood_c + go_t.y * lb_sky * (0.5 + 0.5 * exp(-lam_t));
        if (k_wood > 0.0) {
            let tw = nc_crown_at(p, NC_WOOD_CELL, f_wood * 1.25, 0.46, 0.66, 0.8, 3.0, fw);
            var r_sun = lb_sun;
            var r_sky = lb_sky * (0.5 + 0.5 * exp(-lam_t));
            var hw = h;
            if (tw.cover > 0.0) {
                let hz = tw.r * 0.8;
                let nn = normalize(vec3<f32>(tw.d.x / (tw.r * tw.r), max(tw.z, 0.05 * hz) / (hz * hz), tw.d.y / (tw.r * tw.r)));
                let clump = st_noise(p / 0.7 + vec2<f32>(tw.seed * 50.0)) - 0.5;
                let a = wood_c * mix(0.85, 1.2, tw.seed) * (1.0 + 0.5 * clump * (1.0 - smoothstep(0.2, 0.6, fw)));
                let c_sun = a * max(dot(nn, l), 0.0) / max(nl_g, 0.05);
                let c_sky = a * mix(0.55, 1.0, tw.z / max(hz, 1e-3));
                r_sun = mix(r_sun, c_sun, tw.cover);
                r_sky = mix(r_sky, c_sky, tw.cover);
                hw = mix(h, NC_WOOD_BASE + tw.z, tw.cover);
            }
            if (key > 0.0) {
                r_sun = r_sun * nc_crown_shade(p, hw, l, NC_WOOD_CELL, f_wood * 1.25, 0.46, 0.66, 0.8, NC_WOOD_BASE, 3.0, 0.1);
            }
            lt_sun = mix(lt_sun, r_sun, k_wood);
            lt_sky = mix(lt_sky, r_sky, k_wood);
        }
        alb = mix(lt_sky, lt_sun, share);
    }
    (*s).albedo = mix((*s).albedo, alb, w);
    (*s).rough = mix((*s).rough, 0.9, w);
}
// sf:end
// sf:BARE+

// ---- bare ground (`--bare-ground`; this block is in the shader only with it) ----
// The ground WorldCover calls bare or sparsely vegetated (never over a tenth
// green in a year: the city's lots, fills and works yards, the strips the
// paving and the landmarks leave, the waterfront's made land) and the bay's
// revetments, which the land cover's placeholder tones drew as flat beige and
// mint (ground2.rs `bare_ground` marks their vertices with alpha 254 and tells
// the two apart by the tone: rock under 1.35 in r/b; bare ground 0.71 in g/r,
// 0.93 at its weediest).
//
// Bare ground: compacted fines (silty fill and decomposed granite, dry, about
// 0.17 in luminance: Post et al. 2000 measured dry soils at 0.1-0.3) with gravel
// worked into it in drifts, each stone its own (Franciscan greywacke, sandstone,
// red chert, serpentine, a little quartz), darker humus in the low spots, and the
// ruderal weeds of the city's waste ground in clumps (wild oats and foxtail dried
// to straw by late summer, a few green mallow and dock), denser along the margins
// where the ground meets the paving (the run-off collects there and nothing
// treads them), where the fines also spill a little onto the paving. A clump is
// dark at its heart and casts its shadow along the sun's path. Every scale fades
// to its mean where a pixel spans it, so from the air the ground keeps its tone.
//
// A revetment: quarry rock of about a metre laid at the shore, blocky with
// rounded arrises and dark voids between the stones, in the bay's zones by
// height over the sea (Ricketts and Calvin's zonation for the outer coast, the
// bay's own species): wet and dark with green sea lettuce and brown rockweed up to
// about high water, white with acorn barnacles a little above it, a band of black
// tar lichen (Verrucaria) where the spray reaches, then dry grey stone with
// orange Xanthoria on the tops and the gulls' white streaks along the crest.
const NB_FINES: vec3<f32> = vec3<f32>(0.205, 0.168, 0.128);
const NB_HUMUS: vec3<f32> = vec3<f32>(0.098, 0.080, 0.060);
const NB_STONES: vec3<f32> = vec3<f32>(0.180, 0.152, 0.124); // the stones' mean (nb_stone_tone's mix)
const NB_STRAW: vec3<f32> = vec3<f32>(0.300, 0.245, 0.135);
const NB_WEED: vec3<f32> = vec3<f32>(0.055, 0.085, 0.032);
const NB_PEBBLE_CELL: f32 = 0.055;
const NB_TUFT_CELL: f32 = 0.9;
const NB_TUFT_H: f32 = 0.2; // a clump's mid height (m): where its shadow is cast from
const NB_TUFT_TALL: f32 = 0.35; // a clump's height (m), 0.6-1.4 of it
const NB_ROCK_CELL: f32 = 1.15;
const NB_ROCK_MEAN: vec3<f32> = vec3<f32>(0.165, 0.160, 0.148);
const NB_LUMA: vec3<f32> = vec3<f32>(0.2126, 0.7152, 0.0722);

// x how much of the pixel's vertex tone is marked (the vertex alpha 254 against 255),
// y rock (1) or bare ground (0), z how weedy the bare ground is; zero unmarked.
fn nt_bare_weight(c: vec3<f32>, a: f32) -> vec3<f32> {
    if (a < 253.5) {
        return vec3<f32>(0.0);
    }
    let w = clamp(255.0 - a, 0.0, 1.0);
    let rb = c.r / max(c.b, 1e-4);
    let gr = c.g / max(c.r, 1e-4);
    let rock = (1.0 - smoothstep(1.3, 1.45, rb)) * smoothstep(0.86, 0.9, gr);
    let weedy = clamp((gr - 0.71) / 0.22, 0.0, 1.0);
    return vec3<f32>(w, rock, weedy);
}

// a surface tilt `t` in the ground's plane (world x, z) bent onto the normal `n`
fn nb_bend(n: vec3<f32>, t: vec2<f32>, up: f32) -> vec3<f32> {
    let w = vec3<f32>(t.x, 0.0, t.y);
    return normalize(n * up + (w - n * dot(n, w)));
}

struct NbBlob {
    cover: f32, // 0..1, antialiased by the footprint
    q: f32, // distance from its centre in radii
    d: vec2<f32>, // offset from its centre (radii)
    seed: f32,
};

// The blob of a grid's cell at p (m): a stone or a clump, `density` of the cells
// holding one, each kept inside its own cell (so one cell is looked at), elongated
// by its own seed; `rmin`..`rmax` of the cell.
fn nb_blob(p: vec2<f32>, cell: f32, density: f32, rmin: f32, rmax: f32, salt: f32, fw: f32) -> NbBlob {
    var o: NbBlob;
    o.cover = 0.0;
    o.q = 9.0;
    o.d = vec2<f32>(0.0);
    o.seed = 0.0;
    let g = p / cell;
    let id = floor(g);
    if (st_hash(id + vec2<f32>(salt, 3.7)) >= density) {
        return o;
    }
    let seed = st_hash(id + vec2<f32>(salt * 2.0, 5.5));
    let r = mix(rmin, rmax, seed);
    let j = (vec2<f32>(st_hash(id + vec2<f32>(1.3, salt)), st_hash(id + vec2<f32>(salt, 8.1))) - 0.5) * (1.0 - 2.0 * r);
    let a = seed * 6.2831853;
    let ax = vec2<f32>(cos(a), sin(a));
    let rel = (g - id - vec2<f32>(0.5) - j) / r;
    let d = vec2<f32>(dot(rel, ax), dot(rel, vec2<f32>(-ax.y, ax.x)) * mix(1.0, 1.6, fract(seed * 13.7)));
    o.q = length(d);
    o.d = d;
    o.seed = seed;
    o.cover = clamp((1.0 - o.q) * r * cell / max(fw, 1e-4) + 0.5, 0.0, 1.0);
    return o;
}

// a stone's tone by its seed: greywacke, sandstone, red chert, serpentine, quartz
fn nb_stone_tone(h: f32) -> vec3<f32> {
    if (h < 0.45) {
        return vec3<f32>(0.170, 0.158, 0.140);
    }
    if (h < 0.7) {
        return vec3<f32>(0.235, 0.190, 0.140);
    }
    if (h < 0.85) {
        return vec3<f32>(0.190, 0.108, 0.078);
    }
    if (h < 0.98) {
        return vec3<f32>(0.080, 0.090, 0.078);
    }
    return vec3<f32>(0.330, 0.320, 0.300);
}

// the weed clumps at p: the two grids' (0.9 m and 1.3 m, the second turned) nearer clump
fn nb_tufts(p: vec2<f32>, density: f32, fw: f32) -> NbBlob {
    let a = nb_blob(p, NB_TUFT_CELL, density, 0.16, 0.3, 11.0, fw);
    let q = vec2<f32>(p.x * 0.8 - p.y * 0.6, p.x * 0.6 + p.y * 0.8) + vec2<f32>(17.3, 4.1);
    let b = nb_blob(q, NB_TUFT_CELL * 1.46, density * 0.7, 0.14, 0.26, 23.0, fw);
    if (b.cover > a.cover) {
        return b;
    }
    return a;
}

// A revetment's stones round p (m): x the distance to the nearest stone's edge
// (m), y its seed, zw the way to that edge (unit, world x z).
fn nb_rock(p: vec2<f32>) -> vec4<f32> {
    let g = p / NB_ROCK_CELL;
    let i0 = floor(g);
    var f1 = 1e9;
    var c1 = vec2<f32>(0.0);
    var id1 = vec2<f32>(0.0);
    for (var y = -1; y <= 1; y = y + 1) {
        for (var x = -1; x <= 1; x = x + 1) {
            let id = i0 + vec2<f32>(f32(x), f32(y));
            let c = id + vec2<f32>(0.2) + 0.6 * vec2<f32>(st_hash(id + vec2<f32>(4.1, 7.3)), st_hash(id + vec2<f32>(9.7, 1.9)));
            let d = dot(g - c, g - c);
            if (d < f1) {
                f1 = d;
                c1 = c;
                id1 = id;
            }
        }
    }
    // the edge: the nearest bisector with the stones round it
    var e = 1e9;
    var dir = vec2<f32>(1.0, 0.0);
    for (var y = -1; y <= 1; y = y + 1) {
        for (var x = -1; x <= 1; x = x + 1) {
            let id = id1 + vec2<f32>(f32(x), f32(y));
            if (x == 0 && y == 0) {
                continue;
            }
            let c = id + vec2<f32>(0.2) + 0.6 * vec2<f32>(st_hash(id + vec2<f32>(4.1, 7.3)), st_hash(id + vec2<f32>(9.7, 1.9)));
            let k = c - c1;
            let kl = length(k);
            if (kl < 1e-4) {
                continue;
            }
            let u = k / kl;
            let de = dot((c1 + c) * 0.5 - g, u);
            if (de < e) {
                e = de;
                dir = u;
            }
        }
    }
    return vec4<f32>(max(e, 0.0) * NB_ROCK_CELL, st_hash(id1 + vec2<f32>(2.9, 6.1)), dir);
}

fn nt_bare(s: ptr<function, Surface>, wt: vec3<f32>, world: vec3<f32>, n: vec3<f32>, dpx: vec3<f32>, dpy: vec3<f32>) {
    let p = world.xz;
    let fw = max(length(dpx), length(dpy));
    // the margin: an irregular edge where the bare ground meets the paving or the grass
    // (the vertices' 8 m blend broken by noise at 3 m and 0.8 m, cut a pixel wide)
    let en = 0.62 * st_noise(p / 3.1 + vec2<f32>(5.1, 2.3)) + 0.38 * st_noise(p / 0.83 + vec2<f32>(1.7, 9.2));
    let wv = wt.x + 0.5 * (en - 0.5);
    let ew = clamp(fw / 8.0, 0.01, 0.3);
    let w = smoothstep(0.5 - ew, 0.5 + ew, wv);
    let margin = 1.0 - smoothstep(0.55, 1.0, wv);
    // the sun's share of the light here (its shadow taken), for the shadows the clumps and
    // stones cast: only where a pixel resolves them (past that the sun's and the sky's albedos
    // are one, and the shadow lookup is saved)
    let l = look.key_dir.xyz;
    var key = dot(look.key.xyz, NB_LUMA) * max(dot(n, l), 0.0);
    if (key > 0.0 && fw < 0.52) {
        key = key * lk_shadow_tent(world, n) * sky_cloud_transmittance(world);
    }
    let amb = dot(look.hemi_sky.xyz + look.ambient.xyz, NB_LUMA);
    let share = key / max(key + amb, 1e-6);
    // the fines spilled onto the paving beyond the edge
    let stain = (1.0 - w) * smoothstep(0.2, 0.5, wv);
    if (w <= 0.0) {
        (*s).albedo = mix((*s).albedo, (*s).albedo * 0.8 + NB_FINES * 0.15, stain * 0.5);
        return;
    }
    var alb_sky: vec3<f32>;
    var alb_sun: vec3<f32>;
    var nn = n;
    var ao = 1.0;
    var rough = 0.95;
    let rock = smoothstep(0.4, 0.6, wt.y + 0.3 * (st_noise(p / 2.3 + vec2<f32>(3.0, 3.0)) - 0.5));
    if (rock >= 0.5) {
        // ---- a revetment ----
        let kr = 1.0 - smoothstep(0.12, 0.45, fw / NB_ROCK_CELL); // its stones resolved
        var rk = vec4<f32>(1.0, 0.5, 1.0, 0.0); // (where they are not: a stone's top, its mean)
        if (kr > 0.0) {
            rk = nb_rock(p);
        }
        let edge = rk.x;
        let seed = rk.y;
        // each stone: a block tilted its own way, its shoulders rounded over 35 cm down
        // into the voids between the stones (dark: the light does not reach them)
        let tilt = (vec2<f32>(st_hash(vec2<f32>(seed * 91.0, 2.0)), st_hash(vec2<f32>(5.0, seed * 77.0))) - 0.5) * 0.9;
        let bev = 0.35;
        let u = clamp(edge / bev, 0.0, 1.0);
        let fall = 1.0 - u; // 1 at the edge, 0 on the top
        // the shoulder's slope: a quarter circle (steep at the void, flat on the top)
        let sl = fall / max(sqrt(max(1.0 - fall * fall, 0.0)), 0.25);
        let slope = tilt * u + rk.zw * sl * 0.9;
        nn = normalize(mix(n, nb_bend(n, slope, 1.0), kr));
        let void_k = 1.0 - smoothstep(0.03, 0.1, edge);
        var tone: vec3<f32>;
        if (seed < 0.5) {
            tone = vec3<f32>(0.195, 0.192, 0.180); // granite
        } else if (seed < 0.8) {
            tone = vec3<f32>(0.150, 0.150, 0.128); // greywacke
        } else if (seed < 0.92) {
            tone = vec3<f32>(0.185, 0.155, 0.122); // sandstone
        } else {
            tone = vec3<f32>(0.075, 0.075, 0.072); // basalt
        }
        // weathered faces: blotched at 30 cm and 8 cm
        let kb = 1.0 - smoothstep(0.03, 0.12, fw);
        tone = tone * (0.85 + 0.3 * st_noise(p / 0.3 + vec2<f32>(seed * 40.0, 1.0))) * mix(1.0, 0.9 + 0.2 * st_noise(p / 0.08 + vec2<f32>(seed * 17.0, 3.0)), kb);
        var a = mix(tone, tone * 0.08, void_k);
        a = mix(NB_ROCK_MEAN * 0.8, a, kr);
        ao = mix(0.7, mix(0.15, 1.0, smoothstep(0.0, 0.25, edge)), kr);
        rough = 0.86;
        // the zones by height over the sea (game m), their edges broken over each stone
        let z = world.y - LM_SEA_LEVEL_Y + 0.35 * (st_noise(p / 1.7 + vec2<f32>(8.0, 2.0)) - 0.5) + 0.15 * (1.0 - fall);
        let top = smoothstep(0.6, 0.9, nn.y) * (1.0 - fall);
        // wet up to about high water, with sea lettuce and below it rockweed
        let wet = 1.0 - smoothstep(0.8, 1.2, z);
        let algae = (1.0 - smoothstep(0.5, 0.9, z)) * smoothstep(0.45, 0.65, st_noise(p / 0.6 + vec2<f32>(4.0, 9.0)));
        let weed = (1.0 - smoothstep(0.15, 0.45, z));
        a = mix(a, mix(vec3<f32>(0.045, 0.072, 0.030), vec3<f32>(0.062, 0.046, 0.022), weed), algae);
        // acorn barnacles a little above it: white specks on the stones (1.5 cm), their mean beyond
        let barn = smoothstep(0.5, 0.75, z) * (1.0 - smoothstep(1.2, 1.5, z)) * (1.0 - void_k);
        let kbn = 1.0 - smoothstep(0.006, 0.02, fw);
        let speck = step(0.62, st_hash(floor(p / 0.015) + vec2<f32>(seed * 31.0, 0.0)));
        a = mix(a, vec3<f32>(0.42, 0.41, 0.38), barn * mix(0.3, speck, kbn));
        a = a * mix(1.0, 0.55, wet);
        rough = mix(rough, 0.4, wet);
        // black tar lichen where the spray reaches
        let tar = smoothstep(1.2, 1.5, z) * (1.0 - smoothstep(2.2, 2.7, z)) * smoothstep(0.35, 0.55, st_noise(p / 0.45 + vec2<f32>(seed * 9.0, 7.0)));
        a = mix(a, vec3<f32>(0.040, 0.040, 0.037), tar * 0.85);
        // above it the dry stone's lichens on the tops: orange Xanthoria, grey-green crusts; the gulls' streaks on the crest
        let dry_z = smoothstep(2.1, 2.6, z);
        let lich = smoothstep(0.7, 0.78, st_noise(p / 0.05 + vec2<f32>(seed * 23.0, 4.0))) * smoothstep(0.5, 0.7, st_noise(p / 0.4 + vec2<f32>(1.0, seed * 5.0))) * top * dry_z;
        let crust = smoothstep(0.5, 0.7, st_noise(p / 0.35 + vec2<f32>(2.0, seed * 29.0))) * dry_z * (1.0 - void_k);
        a = mix(a, vec3<f32>(0.24, 0.25, 0.21), crust * 0.5);
        a = mix(a, vec3<f32>(0.30, 0.15, 0.045), lich * mix(0.15, 0.8, kb));
        let guano = smoothstep(3.0, 3.6, z) * top * smoothstep(0.7, 0.8, st_noise(vec2<f32>(p.x / 0.25, p.y / 0.9) + vec2<f32>(seed * 13.0, 0.0)));
        a = mix(a, vec3<f32>(0.55, 0.54, 0.50), guano * 0.7);
        alb_sky = a;
        // a low sun casts the next stone's shadow over the arris on the far side from it
        let toward = dot(normalize(l.xz + vec2<f32>(1e-5, 0.0)), rk.zw);
        let cast_sh = fall * smoothstep(0.0, 0.5, toward) * (1.0 - smoothstep(0.25, 0.7, l.y));
        alb_sun = a * (1.0 - 0.75 * cast_sh * kr);
    } else {
        // ---- bare ground ----
        // drifts of gravel and fines (6 m and 1.4 m); damp humus in the low spots
        let drift = 0.65 * st_noise(p / 6.0 + vec2<f32>(3.3, 8.8)) + 0.35 * st_noise(p / 1.4 + vec2<f32>(7.7, 0.4));
        let gravel = smoothstep(0.3, 0.75, drift);
        let hollow = smoothstep(0.55, 0.85, st_noise(p / 2.6 + vec2<f32>(4.2, 6.6)));
        let kg = 1.0 - smoothstep(0.03, 0.12, fw);
        let grit = mix(1.0, 0.82 + 0.36 * st_noise(p / 0.11 + vec2<f32>(2.0, 1.0)), kg);
        // Mid-range rocky scree / erosion-rill breakup (0.5 m -> 4 m) so bare hillside
        // earth past 80 m keeps granular soil/rock texture and sunlit micro-relief instead
        // of collapsing to a flat smooth orange patch once pebbles and tufts filter out.
        let km_mid = 1.0 - smoothstep(0.55, 1.8, fw);
        let km_sub = 1.0 - smoothstep(0.16, 0.55, fw);
        var a = mix(NB_FINES, NB_HUMUS, hollow * 0.55 + margin * 0.15) * grit;
        if (km_mid > 0.0) {
            let eps_b = clamp(fw * 1.25, 0.22, 1.8);
            let wp = p + (vec2<f32>(st_noise(p / 11.0 + vec2<f32>(2.1, 6.4)), st_noise(p / 11.0 + vec2<f32>(8.7, 1.3))) - 0.5) * 1.8;
            let n0 = (st_noise(wp / 3.2 + vec2<f32>(5.4, 9.1)) - 0.5) * 0.55 * km_mid
                + (st_noise(wp / 1.15 + vec2<f32>(12.7, 3.8)) - 0.5) * 0.45 * km_sub;
            let nx = (st_noise((wp + vec2<f32>(eps_b, 0.0)) / 3.2 + vec2<f32>(5.4, 9.1)) - 0.5) * 0.55 * km_mid
                + (st_noise((wp + vec2<f32>(eps_b, 0.0)) / 1.15 + vec2<f32>(12.7, 3.8)) - 0.5) * 0.45 * km_sub;
            let nz = (st_noise((wp + vec2<f32>(0.0, eps_b)) / 3.2 + vec2<f32>(5.4, 9.1)) - 0.5) * 0.55 * km_mid
                + (st_noise((wp + vec2<f32>(0.0, eps_b)) / 1.15 + vec2<f32>(12.7, 3.8)) - 0.5) * 0.45 * km_sub;
            let scree_w = smoothstep(0.84, 0.56, n.y);
            let scree_col = mix(vec3<f32>(0.155, 0.145, 0.128), vec3<f32>(0.178, 0.132, 0.102), smoothstep(-0.2, 0.25, n0));
            a = mix(a, scree_col, scree_w * 0.65) * clamp(1.0 + n0 * 0.72, 0.72, 1.30);
            ao = clamp(ao * (0.90 + 0.22 * n0), 0.72, 1.0);
            let slope_mid = vec2<f32>(-(nx - n0) / eps_b, -(nz - n0) / eps_b) * (0.95 * km_mid);
            nn = nb_bend(n, slope_mid, 1.0);
        }
        // the stones: two grids (5.5 cm and 3.7 cm, the second turned), their mean where a pixel spans them
        let dens = mix(0.2, 0.8, gravel) * (1.0 - 0.6 * hollow);
        let kp = 1.0 - smoothstep(0.012, 0.04, fw);
        let mean_cover = dens * 0.3;
        var stone_k = 0.0;
        if (kp > 0.0) {
            let s1 = nb_blob(p, NB_PEBBLE_CELL, dens, 0.26, 0.42, 1.0, fw);
            let q2 = vec2<f32>(p.x * 0.87 - p.y * 0.5, p.x * 0.5 + p.y * 0.87);
            let s2 = nb_blob(q2, NB_PEBBLE_CELL * 0.68, dens * 0.8, 0.26, 0.42, 2.0, fw);
            var pb = s1;
            if (s2.cover > s1.cover) {
                pb = s2;
            }
            let tone = nb_stone_tone(pb.seed) * (0.9 + 0.2 * fract(pb.seed * 7.3));
            a = mix(a, tone, pb.cover * kp);
            stone_k = pb.cover * kp;
            // a stone's dome, and the fines darkened round its foot
            let dome = sqrt(max(1.0 - pb.q * pb.q, 0.0));
            nn = nb_bend(n, pb.d * 0.9 * pb.cover * kp, max(dome, 0.35));
            ao = 1.0 - 0.35 * (1.0 - smoothstep(1.0, 1.35, pb.q)) * (1.0 - pb.cover) * kp;
        }
        a = mix(a, mix(a, NB_STONES, mean_cover), 1.0 - kp);
        rough = mix(0.95, 0.8, stone_k);
        // the weeds: sparse clumps, weedier with the measured share and along the margins
        let dens_t = clamp(mix(0.14, 0.42, wt.z) + 0.4 * margin, 0.0, 0.75);
        let green_f = mix(0.15, 0.4, wt.z);
        let kt = 1.0 - smoothstep(0.08, 0.3, fw);
        let mean_t = dens_t * 0.17;
        let mean_c = mix(NB_STRAW, NB_WEED, green_f) * 0.75;
        alb_sky = mix(a, mean_c, mean_t * (1.0 - kt));
        alb_sun = alb_sky;
        if (kt > 0.0) {
            // The clumps stand up: the eye's ray is marched down through their height
            // (relief mapping, six steps from 0.5 m to the ground, jittered per point for
            // the temporal resolve), so near the eye a clump shows its side and hides the
            // ground behind it instead of lying flat on it.
            let v = normalize(frame.cam_pos.xyz - world);
            let off = v.xz / max(dot(v, n), 0.03);
            let jit = st_hash(p * 731.0 + vec2<f32>(frame.cam_pos.x * 3.1, 0.0));
            var hit = vec4<f32>(0.0);
            var hit_d = vec2<f32>(0.0);
            for (var k = 0; k < 6; k = k + 1) {
                let h = NB_TUFT_TALL * 1.4 * (1.0 - (f32(k) + jit) / 6.0);
                let pk = p + off * h;
                let t = nb_tufts(pk, dens_t, fw);
                if (t.cover > 0.0) {
                    // a tussock: an ellipsoid of blades, ragged and gappy toward its rim and top
                    let tall = NB_TUFT_TALL * mix(0.6, 1.4, fract(t.seed * 3.3));
                    let rel = h / tall;
                    let ang = atan2(t.d.y, t.d.x);
                    let blade = st_noise(vec2<f32>(ang * 16.0 + t.seed * 40.0, rel * 3.0 + t.q));
                    let reach = sqrt(max(1.0 - rel * rel, 0.0)) * (0.55 + 0.55 * blade);
                    let inside = (1.0 - smoothstep(reach - 0.08, reach, t.q)) * mix(1.0, smoothstep(0.3, 0.55, blade), smoothstep(0.3, 0.8, max(rel, t.q)));
                    if (t.cover * inside * kt > 0.5) {
                        hit = vec4<f32>(1.0, rel, t.q, t.seed);
                        hit_d = t.d;
                        break;
                    }
                }
            }
            var t_sun = a;
            if (hit.x > 0.0) {
                // its blades: dark at the heart and the foot, lit toward the tips, straw or green
                let green = step(1.0 - green_f, fract(hit.w * 5.31));
                var c = mix(NB_STRAW * (0.8 + 0.4 * fract(hit.w * 3.7)), NB_WEED * (0.85 + 0.3 * fract(hit.w * 9.1)), green);
                let lit = smoothstep(0.0, 0.9, hit.y) * 0.6 + smoothstep(0.2, 0.9, hit.z) * 0.4;
                c = c * mix(0.3, 1.2, lit);
                alb_sky = c;
                t_sun = c;
                nn = nb_bend(n, hit_d * (0.4 + 0.6 * hit.y), 0.8);
                ao = mix(0.45, 1.0, lit);
                rough = 0.8;
            } else {
                t_sun = alb_sky;
            }
            // the clumps' shadows on the ground, cast along the sun's path from their mid height
            var sh = 1.0;
            if (key > 0.0 && hit.x <= 0.0) {
                let ly = max(l.y, 0.08);
                let ct = nb_tufts(p + l.xz / ly * NB_TUFT_H, dens_t, fw);
                sh = 1.0 - 0.65 * ct.cover * (1.0 - smoothstep(0.4, 0.75, ct.q)) * kt;
            }
            alb_sun = mix(alb_sky, t_sun * sh, kt);
            alb_sky = mix(mix(a, mean_c, mean_t), alb_sky, kt);
        }
    }
    let alb = mix(alb_sky, alb_sun, share);
    (*s).albedo = mix((*s).albedo * mix(1.0, 0.8, stain) + NB_FINES * 0.15 * stain, alb, w);
    (*s).n = normalize(mix((*s).n, nn, w));
    (*s).ao = (*s).ao * mix(1.0, ao, w);
    (*s).rough = mix((*s).rough, rough, w);
    (*s).metal = mix((*s).metal, 0.0, w);
}
// sf:end
