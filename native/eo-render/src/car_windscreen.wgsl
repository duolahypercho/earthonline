// (`--car-windscreen`; car_windscreen.rs) The windscreen seen from inside its car: a thin dust
// film with the wipers' cleaner arcs, lit forward so it shows only against the sun (the glare),
// the dash top's faint reflection low in the glass, and in rain the drops, their run up the
// glass with speed, and two wipers that clear their arcs.
//
// The glass's own place: x across (left +), s up the slope from the glass's foot, metres. The
// windscreen is taken as AG_WS_RISE_M high under the car's glass top and AG_WS_SLANT_M up
// the slope (a sedan's, measured by eye: estimate).
const AG_WS_RISE_M: f32 = 0.48;
const AG_WS_SLANT_M: f32 = 0.82;
// The wipers: pivots' x, blade lengths (from AG_WS_HUB_M out), sweep from the passenger's side
// up toward the driver's (radians), one wipe out and back (s). Estimates of a sedan's.
const AG_WS_PIVOT: vec2<f32> = vec2<f32>(0.30, -0.28);
const AG_WS_LENGTH: vec2<f32> = vec2<f32>(0.60, 0.48);
const AG_WS_HUB_M: f32 = 0.10;
const AG_WS_FOOT_M: f32 = 0.03;
const AG_WS_SWEEP: vec2<f32> = vec2<f32>(0.08, 1.75);
const AG_WS_PERIOD_S: f32 = 1.3;

fn ag_ws_noise(p: vec2<f32>) -> f32 {
    let i = floor(p);
    let f = fract(p);
    let u = f * f * (3.0 - 2.0 * f);
    return mix(mix(st_hash(i), st_hash(i + vec2<f32>(1.0, 0.0)), u.x),
        mix(st_hash(i + vec2<f32>(0.0, 1.0)), st_hash(i + vec2<f32>(1.0, 1.0)), u.x), u.y);
}

// x the angle round wiper `w`'s pivot, y the distance from it.
fn ag_ws_polar(p: vec2<f32>, w: u32) -> vec2<f32> {
    let q = p - vec2<f32>(AG_WS_PIVOT[w], AG_WS_FOOT_M);
    return vec2<f32>(atan2(q.y, -q.x), length(q));
}

fn ag_ws_swept(at: vec2<f32>, w: u32) -> bool {
    return (at.x > AG_WS_SWEEP.x) & (at.x < AG_WS_SWEEP.y) & (at.y > AG_WS_HUB_M) & (at.y < AG_WS_HUB_M + AG_WS_LENGTH[w]);
}

// The blade's angle at `t` seconds.
fn ag_ws_blade(t: f32) -> f32 {
    return mix(AG_WS_SWEEP.x, AG_WS_SWEEP.y, 0.5 - 0.5 * cos(t / AG_WS_PERIOD_S * 6.2831853));
}

// Seconds since a blade last passed `p` (10 where none does).
fn ag_ws_since(p: vec2<f32>, t: f32) -> f32 {
    var since = 10.0;
    let phase = fract(t / AG_WS_PERIOD_S);
    for (var w = 0u; w < 2u; w++) {
        let at = ag_ws_polar(p, w);
        if (ag_ws_swept(at, w)) {
            let u = (at.x - AG_WS_SWEEP.x) / (AG_WS_SWEEP.y - AG_WS_SWEEP.x);
            let up = acos(clamp(1.0 - 2.0 * u, -1.0, 1.0)) / 6.2831853;
            since = min(since, min(fract(phase - up), fract(phase - 1.0 + up)) * AG_WS_PERIOD_S);
        }
    }
    return since;
}

// Drops in cells of `cell` metres, `share` of them filled: x the drop's cover, y its rim.
fn ag_ws_drops(p: vec2<f32>, cell: vec2<f32>, share: f32, salt: f32) -> vec2<f32> {
    let i = floor(p / cell);
    let h = st_hash(i + vec2<f32>(salt, salt * 1.7));
    if (h >= share) {
        return vec2<f32>(0.0);
    }
    let j = vec2<f32>(st_hash(i + vec2<f32>(salt + 3.1, 11.0)), st_hash(i + vec2<f32>(salt + 7.7, 5.0)));
    let size = 0.2 + 0.2 * st_hash(i + vec2<f32>(salt + 13.0, 2.0));
    let d = length((p / cell - i - vec2<f32>(0.3) - j * 0.4) / size);
    let cover = 1.0 - smoothstep(0.75, 1.0, d);
    return vec2<f32>(cover, cover * smoothstep(0.35, 0.85, d));
}

fn ag_ws_glass(c: vec4<f32>, glass: bool, agent: u32, pane: u32, local: vec3<f32>, n: vec3<f32>, v: vec3<f32>) -> vec4<f32> {
    // the windscreen alone, its drawn face, from inside
    if (!glass || (pane & 7u) != 1u || c.a <= 0.021) {
        return c;
    }
    let a = ag_agents[agent];
    if (!ag_cg_eye_inside(a)) {
        return c;
    }
    let top = ag_cg_frame(a.model).y;
    let h = saturate((local.y - (top - AG_WS_RISE_M)) / AG_WS_RISE_M);
    let p = vec2<f32>(local.x, h * AG_WS_SLANT_M);
    let t = skyu.wet.w;
    let rain = select(0.0, skyu.wet.z, sky_on(skyu.flags.x, SKY_WET));
    var light = vec3<f32>(0.0);
    var alpha = c.a;

    // the dust: thinner in the arcs, smeared along them
    var wiped = 1.0;
    var smear = 0.0;
    for (var w = 0u; w < 2u; w++) {
        let at = ag_ws_polar(p, w);
        if (ag_ws_swept(at, w)) {
            wiped = 0.45;
            smear = max(smear, smoothstep(0.55, 0.95, ag_ws_noise(vec2<f32>(at.y * 90.0, at.x * 2.0 + f32(w) * 7.0))));
        }
    }
    let grain = ag_ws_noise(p * 14.0) * 0.6 + ag_ws_noise(p * 160.0) * 0.4;
    let dust = 0.010 * wiped * (0.4 + 1.2 * grain) + 0.006 * smear;
    // forward scattering (Henyey-Greenstein, g 0.82): 4 per steradian into the sun, 0.0003 at 60 degrees off it
    let ct = dot(-v, look.key_dir.xyz);
    let hg = 0.3276 / (12.566 * pow(max(1.6724 - 1.64 * ct, 0.02), 1.5));
    light += look.key.xyz * (dust * hg * lk_key_vis);

    // the dash top (albedo 0.045) in the glass's inner face, strongest at its foot
    let nv = saturate(abs(dot(n, v)));
    let fresnel = 0.04 + 0.96 * pow(1.0 - nv, 5.0);
    let sky = mix(look.hemi_ground.xyz, look.hemi_sky.xyz, 1.0) + look.ambient.xyz;
    let dash = 0.045 * (look.key.xyz * (max(look.key_dir.y, 0.0) * 0.6 * lk_key_vis) + sky * 0.5) / 3.14159265;
    light += dash * (fresnel * (1.0 - smoothstep(0.05, 0.55, h)));

    if (rain > 0.05) {
        let share = saturate(rain / 8.0) * 0.55 + 0.1;
        let since = ag_ws_since(p, t);
        // still drops, gathering again after a blade
        let run = smoothstep(9.0, 22.0, abs(a.speed));
        let still = ag_ws_drops(p, vec2<f32>(0.011), share * saturate(since / 1.2) * (1.0 - run), 1.0);
        // at speed the air runs them up the glass in streaks
        let flow = ag_ws_drops(p - vec2<f32>(0.0, t * 0.22), vec2<f32>(0.009, 0.05), share * saturate(since / 0.5) * run, 19.0);
        let small = ag_ws_drops(p, vec2<f32>(0.0045), share * saturate(since / 0.8) * 0.7, 41.0);
        let bead = max(still, max(flow, small));
        light += sky * (bead.y * 0.09);
        alpha = mix(alpha, min(alpha + 0.22, 1.0), bead.x);

        // the two blades: 7 mm of rubber along their arm
        var out = vec4<f32>(c.rgb, alpha);
        let angle = ag_ws_blade(t);
        for (var w = 0u; w < 2u; w++) {
            let q = p - vec2<f32>(AG_WS_PIVOT[w], AG_WS_FOOT_M);
            let dir = vec2<f32>(-cos(angle), sin(angle));
            let along = clamp(dot(q, dir), AG_WS_HUB_M, AG_WS_HUB_M + AG_WS_LENGTH[w]);
            let blade = 1.0 - smoothstep(0.005, 0.008, length(q - dir * along));
            out = mix(out, vec4<f32>(sky * 0.004, 1.0), blade);
        }
        // the glass blends by alpha: light added is divided by it
        return vec4<f32>(out.rgb + light / max(out.a, 0.02), out.a);
    }
    return vec4<f32>(c.rgb + light / max(alpha, 0.02), alpha);
}
