// (`--car-lamps`; appended to the light gather's module by agents.rs
// `car_lamps_wgsl`, its constants there: `LT_CAR_LAMPS` false compiles it out)
// A lit car's rear lamps as the city's lights, and the wet street's streak
// pick by what a vehicle lamp sends toward the eye.
//
// Each moving or queued car (a parked one is dark: `lights_agents` returns
// before) whose lamps are on (the vehicle lamps' state, `lt.scale.y` > 0:
// dusk, night, rain, fog) adds its two rear lamps beside its two low beams:
// at the body's own tail lamps (eo-agents `vehicles::rear_lamp`, in the
// model's spare word `wheel[2].w`), aimed back along the body,
// each a red LED lamp of the regulations' intensity (the tail lamp's, or the
// stop lamp's while the car brakes) shaped as their photometric field (a lobe
// wider across than up and down over the lens's diffuse floor: agents.rs
// `rear_lamp_shape_fn`, read as `sf_rear_lamp_shape` wherever a light of the
// list is shaded; the record's cone only bounds it), its lens the size of a
// lamp's. They light the street and the car behind in red
// as every other light does (the clusters), and the wet street mirrors them
// in its streaks where they are among the frame's brightest toward the eye.

/// A lamp's place in one of a model's spare words (eo-agents `vehicles::lamp_word`):
/// x, y, z in metres, w 1 where the word holds a lamp.
fn lt_lamp_word(word: f32) -> vec4<f32> {
    let u = bitcast<u32>(word);
    return vec4<f32>(f32(u & 255u) / 100.0, f32((u >> 8u) & 511u) / 100.0, f32((u >> 17u) & 2047u) / 100.0 - 10.24, f32((u >> 28u) == 1u));
}

/// A body's left headlamp, where its low beam leaves (x from the centre line, y
/// up, z along: the right one mirrors it): the centre of its own lit lens, held no
/// deeper than 0.2 m behind the body's nose (light_shadow.wgsl `ls_headlamps`
/// keeps the same: the body's own parts inside that are not the beam's casters).
/// A body without headlamps: by its front wheels, as before.
fn lt_head_lamp_at(m: LtModel) -> vec3<f32> {
    let w = lt_lamp_word(m.wheel[3].w);
    if (w.w > 0.5) {
        var z = w.z;
        if (m.pad.y != 0u) {
            z = max(z, unpack2x16snorm(m.pad.y).y * 32.767 - 0.2);
        }
        return vec3<f32>(w.x, w.y, z);
    }
    let fl = m.wheel[0].xyz;
    if (abs(fl.x) * 0.78 < 0.2) {
        return vec3<f32>(0.62, 0.7, m.center.z + m.radius * 0.85);
    }
    return vec3<f32>(abs(fl.x) * 0.78, fl.y + 0.28, fl.z + 0.8);
}

/// A body's left rear lamp (x from the centre line, y up, z along: the right
/// one mirrors it), or a stand-in at the body's tail for a body without one.
/// The light leaves from just behind the body's tail (its occluder box's end,
/// eo-agents `vehicles::contact_words`, where the library carries it): the
/// centre of a lamp's lens lies inside the body where the lens wraps round the
/// corner, and a source there lit its own tailgate red from a few centimetres.
fn lt_rear_lamp_at(m: LtModel) -> vec3<f32> {
    var p = vec3<f32>(abs(m.wheel[2].x) * 0.85, m.wheel[2].y + LT_REAR_STAND_IN.y, m.wheel[2].z - LT_REAR_STAND_IN.z);
    if (abs(m.wheel[2].x) < 0.2) {
        p = vec3<f32>(0.62, 0.78, m.center.z - m.radius * 0.85);
    }
    let w = lt_lamp_word(m.wheel[2].w);
    if (w.w > 0.5) {
        p = w.xyz;
    }
    if (m.pad.y != 0u) {
        p.z = min(p.z, unpack2x16snorm(m.pad.y).x * 32.767);
    }
    p.z = p.z - LT_REAR_OUT_M;
    return p;
}

/// `lights_agents`' rear lamps for agent `a` of model `m` (lamps on, not parked).
fn lt_rear_lamps(a: LtAgent, m: LtModel, working: u32) {
    if (!LT_CAR_LAMPS) {
        return;
    }
    let p = lt_rear_lamp_at(m);
    let braking = (a.flags & LT_FLAG_BRAKING) != 0u;
    let cd = select(LT_TAIL_LAMP_CD, LT_STOP_LAMP_CD, braking);
    let axis = normalize(lt_rotate(a.rot, vec3<f32>(0.0, 0.0, -1.0)));
    for (var s = 0; s < 2; s = s + 1) {
        if ((working & (1u << u32(s))) == 0u) { continue; }
        let side = select(-1.0, 1.0, s == 0);
        var l: SkyLight;
        l.pos = a.pos + lt_rotate(a.rot, vec3<f32>(side * p.x, p.y, p.z) * a.scale);
        // the low beams' units per candela (`lt.scale.y` is that x LOW_BEAM_PEAK_CD)
        l.intensity = lt.scale.y / LT_LOW_BEAM_PEAK_CD * cd;
        l.color = LT_REAR_RED;
        l.range = sqrt(cd / LT_REAR_REACH_LUX);
        l.dir = axis;
        l.cos_outer = LT_REAR_COS_OUTER;
        l.cos_inner = LT_REAR_COS_INNER;
        l.kind = LT_REAR_KIND;
        l.size = LT_REAR_LENS_M2;
        l.pad = 0.0;
        if (lt_visible(l.pos, l.range)) {
            lt_push(l);
        }
    }
}

/// (`--car-lamps`, the streak pick) The share of a vehicle lamp's intensity
/// it sends toward the eye's side (1 for every other light): a low beam aimed
/// away from the eye leaves the wet street no streak toward it (its lens's
/// floor, as `sky_cine_streaks` bounds it), a rear lamp facing the eye its
/// whole field; `to_eye` from the light to the eye.
fn lt_car_toward_eye(l: SkyLight, to_eye: vec3<f32>) -> f32 {
    if (!LT_CAR_LAMPS) {
        return 1.0;
    }
    let h = normalize(vec2<f32>(to_eye.x, to_eye.z) + vec2<f32>(1e-6, 0.0));
    let ha = normalize(vec2<f32>(l.dir.x, l.dir.z) + vec2<f32>(1e-6, 0.0));
    let c = dot(h, ha);
    if (l.kind == 1u) {
        return max(smoothstep(l.cos_outer, l.cos_inner, c), LT_HEAD_LENS_SHARE * smoothstep(-0.2, 0.2, c));
    }
    if (l.kind == LT_REAR_KIND) {
        // its field toward the eye's side (`lt_rear_lamp_shape`, agents.rs, level): the lobe across, the lens's floor
        return lt_rear_lamp_shape(normalize(vec3<f32>(to_eye.x, 0.0, to_eye.z) + vec3<f32>(1e-6, 0.0, 0.0)), l.dir);
    }
    return 1.0;
}

/// (`--car-signals`, or decoupled compute `SkyOptions::vehicle_signal_lights`) Dynamic ground-spill
/// lights for emergency roof lightbars (police red/blue, ambulance red/white, tow amber,
/// fire red/amber), flashing turn/hazard indicators, and reverse backup lamps.
fn lt_signal_lights(a: LtAgent, m: LtModel, parked: bool, driver_spill: bool) {
    if (!LT_CAR_SIGNALS && !lt_signal_lights_on()) {
        return;
    }
    let scale_cd = lt.scale.y / LT_LOW_BEAM_PEAK_CD;
    if (scale_cd <= 0.0) {
        return;
    }
    let stagger = fract(f32(a.color & 0xffffu) * 0.000173 + f32(a.model) * 0.137 + f32((a.color >> 16u) & 255u) * 0.00391);
    let t = skyu.wet.w;

    // 1. Emergency roof lightbar strobe ground & facade spill (active even when parked).
    if ((a.flags & LT_FLAG_EMERGENCY_STROBE) != 0u) {
        var pl = 0.0;
        var pr = 0.0;
        if (t <= 0.01) {
            let right_on = (a.flags & LT_FLAG_STROBE_PHASE) != 0u;
            pl = select(1.0, 0.0, right_on);
            pr = select(0.0, 1.0, right_on);
        } else {
            let p = fract(t * 2.5 + stagger);
            let l1 = smoothstep(0.01, 0.04, p) * (1.0 - smoothstep(0.12, 0.16, p));
            let l2 = smoothstep(0.19, 0.22, p) * (1.0 - smoothstep(0.30, 0.34, p));
            let r1 = smoothstep(0.51, 0.54, p) * (1.0 - smoothstep(0.62, 0.66, p));
            let r2 = smoothstep(0.69, 0.72, p) * (1.0 - smoothstep(0.80, 0.84, p));
            pl = max(l1, l2);
            pr = max(r1, r2);
        }
        let peak = max(pl, pr);
        if (peak > 0.05) {
            let skind = (a.flags >> LT_FLAG_STROBE_KIND_SHIFT) & 3u;
            let use_left = pl >= pr;
            var col = LT_STROBE_AMBER;
            if (skind == 0u) {
                col = select(LT_STROBE_BLUE, LT_STROBE_RED, use_left);
            } else if (skind == 1u) {
                col = select(LT_STROBE_WHITE, LT_STROBE_RED, use_left);
            } else if (skind == 3u) {
                col = select(LT_STROBE_AMBER, LT_STROBE_RED, use_left);
            }
            var l: SkyLight;
            let roof_h = m.center.y + max(m.radius * 0.42, 0.65);
            l.pos = a.pos + lt_rotate(a.rot, vec3<f32>(select(-0.28, 0.28, use_left), roof_h, m.center.z) * a.scale);
            l.intensity = scale_cd * 1850.0 * peak;
            l.color = col;
            l.range = 15.0;
            l.dir = vec3<f32>(0.0, -1.0, 0.0);
            l.cos_outer = -2.0; // all round
            l.cos_inner = -1.5;
            l.kind = 2u;
            l.size = 0.04;
            l.pad = 0.0;
            if (lt_visible(l.pos, l.range)) {
                lt_push(l);
            }
        }
    }

    // 2. Flashing amber turn-signal / dual-hazard ground spill.
    // The player's per-lens records already own these and reverse. Keep the roof strobe above.
    if (driver_spill) { return; }
    let turn_l = (a.flags & LT_FLAG_TURN_LEFT) != 0u;
    let turn_r = (a.flags & LT_FLAG_TURN_RIGHT) != 0u;
    let hazards = turn_l && turn_r;
    if (hazards || (!parked && (turn_l || turn_r))) {
        var blink = 0.0;
        if (t <= 0.01) {
            blink = select(0.0, 1.0, (a.flags & LT_AGENT_BLINK_ON) != 0u);
        } else {
            let p = fract(t * 1.4 + stagger);
            blink = smoothstep(0.0, 0.06, p) * (1.0 - smoothstep(0.46, 0.54, p));
        }
        if (blink > 0.1) {
            let rp = lt_rear_lamp_at(m);
            // at the lamp itself: one side's, or for the hazards both, each with half
            let n = select(1, 2, hazards);
            var l: SkyLight;
            l.intensity = scale_cd * select(160.0, 240.0, hazards) * blink;
            l.color = LT_STROBE_AMBER;
            l.range = select(5.2, 6.5, hazards);
            // away from the car, tipped to the road: none of it falls back on its own body
            l.dir = normalize(lt_rotate(a.rot, vec3<f32>(0.0, -0.18, -1.0)));
            l.cos_outer = 0.0;
            l.cos_inner = 0.6;
            l.kind = 2u;
            l.size = 0.015;
            l.pad = 0.0;
            l.intensity = l.intensity / f32(n);
            for (var s = 0; s < n; s = s + 1) {
                let left = select(turn_l, s == 0, hazards);
                l.pos = a.pos + lt_rotate(a.rot, vec3<f32>(select(-rp.x, rp.x, left), rp.y, rp.z) * a.scale);
                if (skyu.extra.w > 0.0) {
                    l.pos += lt_rotate(a.rot, vec3<f32>(0.0, 0.0, -0.12) * a.scale);
                    l.cos_outer = 0.17;
                    l.cos_inner = 0.87;
                    l.kind = 3u;
                    l.size = 0.0;
                }
                if (lt_visible(l.pos, l.range)) {
                    lt_push(l);
                }
            }
        }
    }

    // 3. White reverse backup lamp ground spill behind the tail.
    if (!parked && (a.flags & LT_FLAG_REVERSE) != 0u) {
        let rp = lt_rear_lamp_at(m);
        var l: SkyLight;
        l.intensity = scale_cd * 340.0;
        l.color = LT_STROBE_WHITE;
        l.range = 7.0;
        l.dir = normalize(lt_rotate(a.rot, vec3<f32>(0.0, -0.18, -1.0)));
        l.cos_outer = 0.0;
        l.cos_inner = 0.6;
        l.kind = 2u;
        l.size = 0.015;
        l.pad = 0.0;
        l.intensity = l.intensity * 0.5;
        for (var s = 0; s < 2; s = s + 1) {
            l.pos = a.pos + lt_rotate(a.rot, vec3<f32>(select(-rp.x, rp.x, s == 0), rp.y, rp.z) * a.scale);
            if (lt_visible(l.pos, l.range)) {
                lt_push(l);
            }
        }
    }
}
