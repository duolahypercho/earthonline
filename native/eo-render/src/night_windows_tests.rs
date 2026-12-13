//! (`--shop-luminance`, `--lit-windows`) The two night-window switches, checked on the CPU:
//! the drive's lit rooms (rooms.rs `lit_windows_env`), the far homes' rooms (hlod_draw.wgsl
//! `lw_room`, `lw_night`, mirrored here on hlod.rs `night_hash3`), the hybrid shop room's light
//! rule (rooms.wgsl), and every shader they touch: composing with the bit in, and with it out
//! the text of a file that never held the block. No GPU.
use crate::hlod::{self, HlodOptions};
use crate::look::{self, LookOptions, ShaderFeatures};
use crate::rooms;
use wgpu::naga;

fn validate(label: &str, src: &str) {
    let m = naga::front::wgsl::parse_str(src).unwrap_or_else(|e| panic!("{label}: {}", e.emit_to_string(src)));
    naga::valid::Validator::new(naga::valid::ValidationFlags::all(), naga::valid::Capabilities::all())
        .validate(&m)
        .unwrap_or_else(|e| panic!("{label}: {}", e.emit_to_string(src)));
}

/// `const NAME: f32 = v;` of a WGSL text.
fn wgsl_f32(src: &str, name: &str) -> f32 {
    let key = format!("const {name}: f32 = ");
    let at = src.find(&key).unwrap_or_else(|| panic!("no {name}")) + key.len();
    let end = at + src[at..].find(';').unwrap();
    src[at..end].trim().parse().unwrap_or_else(|_| panic!("{name}: {}", &src[at..end]))
}

/// `const NAME: vec3<f32> = vec3<f32>(a, b, c);` of a WGSL text.
fn wgsl_vec3(src: &str, name: &str) -> [f32; 3] {
    let key = format!("const {name}: vec3<f32> = vec3<f32>(");
    let at = src.find(&key).unwrap_or_else(|| panic!("no {name}")) + key.len();
    let end = at + src[at..].find(')').unwrap();
    let v: Vec<f32> = src[at..end].split(',').map(|s| s.trim().parse().unwrap()).collect();
    [v[0], v[1], v[2]]
}

/// `src` without each block from an `open` marker line through the next `close` marker line:
/// the file as it was before the block was written into it.
fn without_blocks(src: &str, open: &str, close: &str) -> String {
    let mut out = String::with_capacity(src.len());
    let mut skipping = false;
    for line in src.split_inclusive('\n') {
        let t = line.trim();
        if !skipping && t == open {
            skipping = true;
        } else if skipping {
            skipping = t != close;
        } else {
            out.push_str(line);
        }
    }
    assert!(!skipping, "an unclosed {open} block");
    out
}

/// The far layer's draw as its pipelines compose it (hlod.rs).
fn far_draw() -> String {
    format!("{}\n{}{}", look::city_shader_source_far(), hlod::far_constants_wgsl(&HlodOptions::from_env()), hlod::draw_wgsl())
}

/// hlod_draw.wgsl `LW_*`.
struct Lw {
    room_m: f32,
    ev: f32,
    ev_mean: f32,
    tints: [[f32; 3]; 3],
    tint_mean: [f32; 3],
}

fn lw() -> Lw {
    let src = hlod::DRAW_WGSL.as_str();
    Lw {
        room_m: wgsl_f32(src, "LW_ROOM_M"),
        ev: wgsl_f32(src, "LW_EV"),
        ev_mean: wgsl_f32(src, "LW_EV_MEAN"),
        tints: [wgsl_vec3(src, "LW_TINT_A"), wgsl_vec3(src, "LW_TINT_B"), wgsl_vec3(src, "LW_TINT_C")],
        tint_mean: wgsl_vec3(src, "LW_TINT_MEAN"),
    }
}

/// hlod_draw.wgsl `lw_room`: whether the room is lit, its lamp's band (0 the warmest) and its level.
fn lw_room(k: &Lw, gf: u32, fl: i32, room: i32, occ: f32) -> (bool, usize, f32) {
    let key = fl.wrapping_mul(977).wrapping_add(room);
    let lit = hlod::night_hash3(gf, key, 8) <= occ;
    let rh = hlod::night_hash3(gf, key, 9);
    let band = if rh < 0.62 {
        0
    } else if rh < 0.88 {
        1
    } else {
        2
    };
    (lit, band, (-k.ev + 2.0 * k.ev * hlod::night_hash3(gf, key, 10)).exp2())
}

/// The room's light for a unit diffuser (`lw_room`'s value).
fn room_light(k: &Lw, gf: u32, fl: i32, room: i32, occ: f32) -> [f32; 3] {
    let (lit, band, level) = lw_room(k, gf, fl, room, occ);
    k.tints[band].map(|c| if lit { c * level } else { 0.0 })
}

/// hlod_draw.wgsl `lw_night`'s room along the wall (m): the whole bays nearest `LW_ROOM_M`.
fn room_width(k: &Lw, bay: f32) -> f32 {
    bay * (k.room_m / bay).round_ties_even().max(1.0)
}

/// hlod_draw.wgsl `lw_night` without its `glass * base`: the pixel at `along` (m along the wall)
/// whose footprint is `fx` m along the wall and `fy` m up it.
#[allow(clippy::too_many_arguments)]
fn lw_pixel(k: &Lw, gf: u32, fl: i32, occ: f32, bay: f32, storey: f32, along: f32, fx: f32, fy: f32) -> [f32; 3] {
    let room_m = room_width(k, bay);
    let u = along / room_m;
    let r = u.floor();
    let w = (fx / room_m).clamp(1e-3, 2.0);
    let (lo, hi) = ((u - r) - 0.5 * w, (u - r) + 0.5 * w);
    let ri = r as i32;
    let taps = [(ri - 1, (-lo).max(0.0)), (ri, hi.min(1.0) - lo.max(0.0)), (ri + 1, (hi - 1.0).max(0.0))];
    let mut sum = [0.0f32; 3];
    for (room, weight) in taps {
        let l = room_light(k, gf, fl, room, occ);
        for c in 0..3 {
            sum[c] += l[c] * weight;
        }
    }
    let ss = |a: f32, b: f32, x: f32| {
        let t = ((x - a) / (b - a)).clamp(0.0, 1.0);
        t * t * (3.0 - 2.0 * t)
    };
    let a = ss(2.0, 4.0, fx / room_m).max(ss(0.6, 1.2, fy / storey));
    std::array::from_fn(|c| sum[c] / w * (1.0 - a) + k.tint_mean[c] * (occ * k.ev_mean) * a)
}

/// The walls the footprint test reads: 80 buildings' faces by 20 floors (the face's key, the floor).
fn walls() -> Vec<(u32, i32)> {
    (0..80u32).flat_map(|b| (0..20).map(move |fl| ((b * 104729 + 1) ^ ((b & 7) << 24), fl))).collect()
}

/// Both switches are off until asked, in the options and in every feature set; the shop rooms'
/// rule compiles in only with the hybrid rooms it lights; a set compiled without them turns the
/// options off (`limit`).
#[test]
fn night_window_switches_are_off_until_asked() {
    let o = LookOptions::default();
    assert!(!o.shop_luminance && !o.lit_windows, "off by default");
    for f in [ShaderFeatures::ALL, ShaderFeatures::NONE, ShaderFeatures::of(&o, false, false, false)] {
        assert!(!f.shop_luminance && !f.lit_windows, "in no feature set unasked");
    }
    let asked = LookOptions { shop_luminance: true, lit_windows: true, ..o };
    let f = ShaderFeatures::of(&asked, false, false, false);
    assert!(f.lit_windows);
    assert!(!f.shop_luminance, "the hybrid shop rooms' code alone: nothing to compile in without them");
    let with_rooms = LookOptions { hybrid_rooms: true, ..asked };
    let f = ShaderFeatures::of(&with_rooms, false, false, false);
    assert!(f.hybrid_rooms && f.shop_luminance && f.lit_windows);
    let kept = f.limit(&with_rooms);
    assert!(kept.shop_luminance && kept.lit_windows);
    let out = ShaderFeatures::NONE.limit(&with_rooms);
    assert!(!out.shop_luminance && !out.lit_windows, "compiled out: the options go off with them");
}

/// (`--lit-windows`) The look's uniform takes the drive with the homes' occupancy as lit rooms
/// (x `LIT_ROOM_SHARE`) and nothing else changed; off, the drive itself. At the reference
/// photograph's hour (18:21) under the cinematic look the drive's 0.59 of homes awake is about
/// 0.35 of windows lit (the counted facades' mean, rooms.rs `LIT_ROOM_SHARE`).
#[test]
fn lit_windows_drive_scales_occupancy_only() {
    for (altitude, hour) in [(-20.0, 18.35), (-20.0, 22.0), (-20.0, 2.5), (-2.0, 17.4), (35.0, 12.0)] {
        for smooth in [false, true] {
            for cinematic in [false, true] {
                let env = rooms::drive_look(altitude, hour, smooth, cinematic).0;
                assert_eq!(rooms::lit_windows_env(env, false), env, "off: the drive's own");
                let on = rooms::lit_windows_env(env, true);
                assert_eq!([on[0], on[2], on[3]], [env[0], env[2], env[3]], "the dusk, the shops' share and the cool share as they were");
                assert_eq!(on[1], env[1] * rooms::LIT_ROOM_SHARE, "the occupancy as lit rooms");
            }
        }
    }
    let env = rooms::drive_look(-20.0, 18.35, false, true).0;
    assert!((env[1] - 0.590).abs() < 0.005, "the drive at 18:21 under the cinematic look: {}", env[1]);
    let lit = rooms::lit_windows_env(env, true)[1];
    assert!((0.33..0.37).contains(&lit), "lit windows at 18:21: {lit}");
    assert_eq!(rooms::lit_windows_env(rooms::drive_look(35.0, 12.0, false, true).0, true)[1], 0.0, "by day no room is lit");
}

/// (`--lit-windows`) A far home's rooms: lit at the share asked (over 100 000 rooms), their
/// levels the near pane's spread about its median (rooms.wgsl `wg_ev`: 2.5 stops wide, 2.0 from
/// the 10th to the 90th percentile), their lamps the near homes' three bands at the near rule's
/// shares and tints (rooms.wgsl `rm_atlas_lamp_tint` under `--window-glass`), and the far mean's
/// constants the means of these.
#[test]
fn lit_windows_share_level_and_tint() {
    let k = lw();
    let draw = hlod::DRAW_WGSL.as_str();
    let rooms_wgsl = crate::wgsl!("rooms.wgsl");
    // the shader holds what the mirror above mirrors, and the near rules it copies stand as copied
    for line in [
        "    let key = fl * 977 + room;\n",
        "    let lit = step(hl_h3(gf, key, 8u), occ);\n",
        "    let tint = select(select(LW_TINT_C, LW_TINT_B, rh < 0.88), LW_TINT_A, rh < 0.62);\n",
        "    return tint * (lit * exp2(mix(-LW_EV, LW_EV, hl_h3(gf, key, 10u))));\n",
    ] {
        assert!(draw.contains(line), "hlod_draw.wgsl lw_room: {line}");
    }
    assert!(
        rooms_wgsl.contains("wg_k = select(select(mix(3900.0, 4200.0, sub), mix(3300.0, 3600.0, sub), roll < 0.88), mix(2650.0, 3000.0, sub), roll < 0.62);")
            && rooms_wgsl.contains("return mix(vec3<f32>(1.0), fg_lamp(wg_k), 0.88);"),
        "the near homes' lamp bands"
    );
    assert!(rooms_wgsl.contains("let wg_ev = select(mix(-1.6, 0.9, rm_h(seed, 81.0)),"), "the near pane's spread");
    assert!((2.0 * k.ev - (0.9 + 1.6)).abs() < 1e-6, "the far spread is the near pane's width");

    for occ in [0.2f32, 0.354, 0.6] {
        let (mut rooms_n, mut lit_n) = (0u32, 0u32);
        let mut bands = [0u32; 3];
        let mut levels = vec![];
        for b in 0..100u32 {
            let gf = (b * 7919 + 13) ^ ((b & 7) << 24);
            for fl in 0..20 {
                for room in -25..25 {
                    let (lit, band, level) = lw_room(&k, gf, fl, room, occ);
                    rooms_n += 1;
                    if lit {
                        lit_n += 1;
                        bands[band] += 1;
                        levels.push(level);
                    }
                }
            }
        }
        assert_eq!(rooms_n, 100_000);
        let share = lit_n as f32 / rooms_n as f32;
        assert!((share - occ).abs() < 0.01, "lit share {share} of {occ}");
        levels.sort_by(f32::total_cmp);
        let q = |p: f32| levels[((levels.len() - 1) as f32 * p) as usize];
        assert!(q(0.5).log2().abs() < 0.06, "occ {occ}: the median level {} stops off 1", q(0.5).log2());
        let span = (q(0.9) / q(0.1)).log2();
        assert!((span - 0.8 * 2.0 * k.ev).abs() < 0.06, "occ {occ}: p10..p90 {span} stops");
        for (band, want) in [0.62f32, 0.26, 0.12].into_iter().enumerate() {
            let got = bands[band] as f32 / lit_n as f32;
            assert!((got - want).abs() < 0.012, "occ {occ}: band {band} share {got} of {want}");
        }
    }

    // the tints: `mix(1, fg_lamp(K), 0.88)` at each band's centre, `fg_lamp` the black body
    // against the night white (rooms.wgsl `fg_kelvin` is rooms.rs `kelvin_to_linear`)
    let white = rooms::kelvin_to_linear(wgsl_f32(rooms_wgsl, "FG_NIGHT_WHITE_K") as f64);
    for (tint, kelvin) in k.tints.iter().zip([2825.0, 3450.0, 4050.0]) {
        let c = rooms::kelvin_to_linear(kelvin);
        let r = [c[0] / white[0], c[1] / white[1], c[2] / white[2]];
        let m = r[0].max(r[1]).max(r[2]);
        for ch in 0..3 {
            let want = 1.0 + (r[ch] / m - 1.0) * 0.88;
            assert!((tint[ch] as f64 - want).abs() < 2e-3, "{kelvin} K channel {ch}: {} for {want}", tint[ch]);
        }
    }
    let ev = k.ev as f64;
    let ev_mean = (ev.exp2() - (-ev).exp2()) / (2.0 * ev * std::f64::consts::LN_2);
    assert!((k.ev_mean as f64 - ev_mean).abs() < 1e-4, "LW_EV_MEAN {} for {ev_mean}", k.ev_mean);
    for ch in 0..3 {
        let mean = 0.62 * k.tints[0][ch] + 0.26 * k.tints[1][ch] + 0.12 * k.tints[2][ch];
        assert!((k.tint_mean[ch] - mean).abs() < 1e-3, "LW_TINT_MEAN channel {ch}: {} for {mean}", k.tint_mean[ch]);
    }
}

/// (`--lit-windows`) A pixel carries the sum of its rooms' light whatever its footprint: up to
/// two rooms wide it is the box integral of the rooms under it (three taps, exact), so pixels
/// that tile a wall sum to the wall's rooms; past four rooms, or a storey, a pixel it is the
/// rooms' expected light, which the rooms' own mean matches. At one room a pixel a room keeps
/// its own choice and level (no even stripe).
#[test]
fn lit_windows_footprint_keeps_light() {
    let k = lw();
    assert!(hlod::DRAW_WGSL.contains("    let room_m = bay * max(round(LW_ROOM_M / bay), 1.0);\n"), "hlod_draw.wgsl lw_night's room");
    // a 2.6 m bay is one room, a curtain wall's 1.5 m modules two, a wide bay one, 1.2 m two (2.5 rounds to even)
    for (bay, want) in [(2.6f32, 2.6f32), (1.5, 3.0), (3.4, 3.4), (0.9, 2.7), (6.5, 6.5), (0.8, 3.2), (1.2, 2.4)] {
        assert!((room_width(&k, bay) - want).abs() < 1e-5, "a {bay} m bay's room: {}", room_width(&k, bay));
    }
    let occ = 0.354f32;
    let storey = 3.2f32;
    const ROOMS: i32 = 60;
    let walls = walls();
    let mut rooms_sum = [0.0f64; 3];
    for &(gf, fl) in &walls {
        for room in 0..ROOMS {
            let l = room_light(&k, gf, fl, room, occ);
            for ch in 0..3 {
                rooms_sum[ch] += l[ch] as f64;
            }
        }
    }
    for bay in [2.6f32, 1.5] {
        let room_m = room_width(&k, bay);
        // (rooms a pixel, how near the wall's summed pixels stay to its rooms' summed light)
        for (per_px, tolerance) in [(0.1f32, 1e-3), (0.5, 1e-3), (1.0, 1e-3), (2.0, 1e-3), (3.0, 0.03), (5.0, 0.03)] {
            let pixels = (ROOMS as f32 / per_px).round() as i32;
            let mut sum = [0.0f64; 3];
            for &(gf, fl) in &walls {
                for i in 0..pixels {
                    let along = (i as f32 + 0.5) * per_px * room_m;
                    let p = lw_pixel(&k, gf, fl, occ, bay, storey, along, per_px * room_m, 0.1 * storey);
                    for ch in 0..3 {
                        sum[ch] += p[ch] as f64 * per_px as f64;
                    }
                }
            }
            for ch in 0..3 {
                let off = (sum[ch] / rooms_sum[ch] - 1.0).abs();
                assert!(off < tolerance, "bay {bay} m, {per_px} rooms a pixel, channel {ch}: the wall's light {off} off its rooms'");
            }
        }
    }
    // far: the mean, and the mean is the rooms'
    let far = lw_pixel(&k, 77, 3, occ, 2.6, storey, 10.0, 4.5 * 2.6, 0.1 * storey);
    let low = lw_pixel(&k, 77, 3, occ, 2.6, storey, 10.0, 0.1, 1.25 * storey);
    for ch in 0..3 {
        let mean = k.tint_mean[ch] * (occ * k.ev_mean);
        assert!((far[ch] - mean).abs() < 1e-6 && (low[ch] - mean).abs() < 1e-6, "channel {ch}: {} and {} for the mean {mean}", far[ch], low[ch]);
        let rooms_mean = rooms_sum[ch] / (walls.len() as f64 * ROOMS as f64);
        assert!((rooms_mean / mean as f64 - 1.0).abs() < 0.02, "channel {ch}: the rooms' mean {rooms_mean} against the far mean {mean}");
    }
    // one room a pixel, at the room's centre: the room's own light, dark or lit at its level
    let room_m = room_width(&k, 2.6);
    let (mut dark, mut lit) = (0, 0);
    for &(gf, fl) in &walls {
        for room in 0..ROOMS {
            let p = lw_pixel(&k, gf, fl, occ, 2.6, storey, (room as f32 + 0.5) * room_m, room_m, 0.0);
            let own = room_light(&k, gf, fl, room, occ);
            for ch in 0..3 {
                assert!((p[ch] - own[ch]).abs() < 1e-4, "room {room}: {} for {}", p[ch], own[ch]);
            }
            if own[0] == 0.0 {
                dark += 1;
            } else {
                lit += 1;
            }
        }
    }
    assert!(dark > lit && lit > 0, "at dusk's share most rooms are dark: {dark} dark, {lit} lit");
    // any pixel up to two rooms wide, anywhere along the wall: the three taps are the box integral
    let mut state = 12345u32;
    let mut next = || {
        state = hlod::night_u(state);
        (state >> 8) as f32 / 16777216.0
    };
    for _ in 0..2000 {
        let (gf, fl) = walls[((next() * walls.len() as f32) as usize).min(walls.len() - 1)];
        let u = -30.0 + 90.0 * next();
        let w = 0.05 + 1.95 * next();
        let got = lw_pixel(&k, gf, fl, occ, 2.6, storey, u * 2.6, w * 2.6, 0.0);
        let (lo, hi) = (u as f64 - 0.5 * w as f64, u as f64 + 0.5 * w as f64);
        let mut want = [0.0f64; 3];
        for room in lo.floor() as i32..=hi.floor() as i32 {
            let cover = (hi.min(room as f64 + 1.0) - lo.max(room as f64)).max(0.0);
            let l = room_light(&k, gf, fl, room, occ);
            for ch in 0..3 {
                want[ch] += l[ch] as f64 * cover / w as f64;
            }
        }
        for ch in 0..3 {
            assert!((got[ch] as f64 - want[ch]).abs() < 5e-4, "at {u} rooms, {w} wide, channel {ch}: {} for {}", got[ch], want[ch]);
        }
    }
}

/// (`--lit-windows`) The far layer's draw composes and validates with the bit in (the play
/// set, the plain set, with the far city); with it out it holds none of the switch's code and
/// is the text of a file that never held the blocks, and the near city's shader is untouched
/// either way (the near rooms take the share through the uniform alone).
#[test]
fn lit_windows_far_draw_validates() {
    let raw = hlod::DRAW_WGSL.as_str();
    let never = without_blocks(raw, "// sf:LIT_WINDOWS+", "// sf:end");
    assert!(raw.len() > never.len() && !never.contains("LIT_WINDOWS") && !never.contains("lw_night"), "the blocks are the switch's whole text");
    let play = ShaderFeatures { aaa_buildings: look::AAA_ALL, window_depth: true, ..ShaderFeatures::ALL };
    for (label, base) in [("play", play), ("plain", ShaderFeatures::NONE), ("far city", ShaderFeatures { far_city: true, ..play })] {
        let off = look::with_shader_features(base, far_draw);
        assert!(!off.contains("fn lw_") && !off.contains("const LW_") && !off.contains("lw_night") && !off.contains("LIT_WINDOWS"), "{label}: off, none of the switch's code");
        look::with_shader_features(base, || assert!(look::sf_select(raw) == look::sf_select(&never), "{label}: off, the draw's text as before the switch"));
        let on = look::with_shader_features(ShaderFeatures { lit_windows: true, ..base }, far_draw);
        assert!(
            on.contains("fn lw_room(") && on.contains("fn lw_night(") && on.contains("        return lw_night(glass, fx, fy, bay, storey, along, fl, gf, hb, base);\n") && !on.contains("// sf:LIT_WINDOWS"),
            "{label}: on, the homes' rooms and their call"
        );
        validate(&format!("far draw, lit windows, {label}"), &on);
    }
    let near_off = look::with_shader_features(play, look::city_shader_source);
    let near_on = look::with_shader_features(ShaderFeatures { lit_windows: true, ..play }, look::city_shader_source);
    assert!(near_on == near_off, "the near city's shader holds none of the switch");
}

/// (`--shop-luminance`) The hybrid shop room takes `rm_room`'s own rule on the window's own
/// radiance: the room's light is the window's radiance over `RM_SHOP_ROOM_MEAN` (the share of
/// the window's mean luminance its lit surfaces carry), where it was the radiance compressed
/// toward 60 cd/m2 (`sr_adapt`) x `SR_GAIN` x `RD_SHOP_SURFACE` x 0.85: 0.07 - 0.29 of the
/// window's radiance over the trade table (eo-sky shops.rs), 2.5 - 4.6 stops under the rule.
/// The pane's soft shoulder stays. The pane's mean itself needs the baked room atlas (an asset
/// on disk) and is left to the captures.
#[test]
fn shop_luminance_room_at_table_level() {
    let raw = crate::wgsl!("rooms.wgsl");
    let room_mean = wgsl_f32(raw, "RM_SHOP_ROOM_MEAN") as f64;
    let surface = wgsl_f32(raw, "RD_SHOP_SURFACE") as f64;
    assert!(raw.contains("        light_radiance = rm_shop_override.rgb / RM_SHOP_ROOM_MEAN;\n"), "rm_room's rule");
    let hybrid = ShaderFeatures { hybrid_rooms: true, window_sunlight: true, ..ShaderFeatures::ALL };
    let off = look::with_shader_features(hybrid, || look::sf_select(raw));
    let on = look::with_shader_features(ShaderFeatures { shop_luminance: true, ..hybrid }, || look::sf_select(raw));
    let at = |text: &str| on.find(text).unwrap_or_else(|| panic!("on: no `{text}`"));
    // the shop pane hands the room its window's own radiance, after the adapted one it replaces
    assert!(at("        shop_rad = rm_shop_override.rgb * sr_adapt(f.lum);\n") < at("        shop_rad = rm_shop_override.rgb;\n"));
    // the room takes the rule after the old factors' lines and before the pane's shoulder
    let old = at("            light_rad = shop_rad * (SR_GAIN * shop_surf * select(0.85, 1.06, SF_PHOTOREAL));\n");
    let new = at("            light_rad = shop_rad / RM_SHOP_ROOM_MEAN;\n");
    let shoulder = at("        var shop_cap = 0.95 * max(lk_practical_gain(), 1.0);\n");
    assert!(old < new && new < shoulder, "the rule replaces the old factors and keeps the shoulder");
    assert!(!off.contains("light_rad = shop_rad / RM_SHOP_ROOM_MEAN;") && !off.contains("        shop_rad = rm_shop_override.rgb;\n"), "off: the old factors alone");
    for kind in eo_sky::shops::ShopKind::ALL {
        for key in [1u32, 77, 4242, 90001, 777_777] {
            let lum = eo_sky::shops::luminance(kind, key);
            assert!((10.0..=180.0).contains(&lum), "{kind:?} {key}: {lum} cd/m2");
            let was = crate::shop_lights::room_adapt(lum) * crate::shop_lights::ROOM_GAIN * surface * 0.85;
            let is = 1.0 / room_mean;
            assert!(was * room_mean < 0.2, "{kind:?} {key}: the old room carried {} of its window's level", was * room_mean);
            let stops = (is / was).log2();
            assert!((2.4..4.7).contains(&stops), "{kind:?} {key} ({lum} cd/m2): {stops} stops");
        }
    }
}

/// (`--shop-luminance`) Every city shader composes and validates with the bit in beside the
/// hybrid rooms (alone, with the traced glass and the AAA buildings, and the city's with the
/// window glass, whose own blocks sit beside the switch's); with it out, or without the hybrid
/// rooms, each is the text it was, and rooms.wgsl selects as a file that never held the blocks.
#[test]
fn shop_luminance_city_shader_validates() {
    let raw = crate::wgsl!("rooms.wgsl");
    let never = without_blocks(raw, "// sf:HYBRID_ROOMS&SHOP_LUMINANCE+", "// sf:HYBRID_ROOMS+");
    assert!(raw.len() > never.len() && !never.contains("SHOP_LUMINANCE"), "the blocks are the switch's whole text");
    let hybrid = ShaderFeatures { hybrid_rooms: true, window_sunlight: true, ..ShaderFeatures::ALL };
    let traced = ShaderFeatures { glass_rt: true, rt_reflect: true, unified_reflect: true, aaa_buildings: look::AAA_ALL, ..hybrid };
    let glass = ShaderFeatures { window_glass: true, ..traced };
    let sources: [(&str, fn() -> String); 6] = [
        ("city", look::city_shader_source),
        ("city general", || look::city_shader_source_class(look::CITY_GENERAL)),
        ("city street", || look::city_shader_source_class(look::CITY_STREET)),
        ("city landmark", || look::city_shader_source_class(look::CITY_LANDMARK)),
        ("city blend", look::city_shader_source_blend),
        ("far", look::city_shader_source_far),
    ];
    // off (and asked without the hybrid rooms): rooms.wgsl as before the switch
    for (label, f) in [
        ("hybrid rooms", hybrid),
        ("traced glass, AAA", traced),
        ("window glass", glass),
        ("all", ShaderFeatures::ALL),
        ("none", ShaderFeatures::NONE),
        ("asked without the hybrid rooms", ShaderFeatures { shop_luminance: true, ..ShaderFeatures::ALL }),
    ] {
        look::with_shader_features(f, || assert!(look::sf_select(raw) == look::sf_select(&never), "{label}: rooms.wgsl as before the switch"));
    }
    for (name, src) in sources {
        let base = look::with_shader_features(ShaderFeatures::ALL, src);
        let asked = look::with_shader_features(ShaderFeatures { shop_luminance: true, ..ShaderFeatures::ALL }, src);
        assert!(base == asked, "{name}: nothing of the switch without the hybrid rooms");
    }
    let rule = "            light_rad = shop_rad / RM_SHOP_ROOM_MEAN;\n";
    let own = "        shop_rad = rm_shop_override.rgb;\n";
    for (label, base) in [("hybrid rooms", hybrid), ("traced glass, AAA", traced)] {
        for (name, src) in sources {
            let off = look::with_shader_features(base, src);
            assert!(!off.contains("shop_rad / RM_SHOP_ROOM_MEAN") && !off.contains("SHOP_LUMINANCE"), "{name}, {label}: off, none of the switch's code");
            let on = look::with_shader_features(ShaderFeatures { shop_luminance: true, ..base }, src);
            assert!(!on.contains("// sf:HYBRID_ROOMS&SHOP_LUMINANCE"), "{name}, {label}: no marker left");
            validate(&format!("{name}, {label}, shop luminance"), &on);
            if matches!(name, "city" | "city general" | "city blend") {
                assert!(on.contains(rule) && on.contains(own), "{name}, {label}: the rule is in");
            }
            if name == "far" {
                assert!(on == off, "far, {label}: the far layer holds no hybrid room");
            }
        }
    }
    let on = look::with_shader_features(ShaderFeatures { shop_luminance: true, ..glass }, look::city_shader_source);
    assert!(on.contains(rule) && on.contains(own) && !on.contains("// sf:HYBRID_ROOMS&SHOP_LUMINANCE"), "city, window glass: the rule is in");
    validate("city, window glass, shop luminance", &on);
}
