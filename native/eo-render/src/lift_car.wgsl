// The lift cars' finishes (lift_car.rs prepends the LIFT_* constants; eo-landmarks lift_car.rs builds the parts).
// Each is drawn in its car's own frame, from the car's pose this frame (`look.lift_cars`: its floor's middle, its
// heading): x to the car's right, y up off its floor, z out of its doors; a door leaf's across coordinate rides in
// its spare normal byte (`aux.y`). Inside the car its four downlights light it (each lens a Lambertian disc, as
// eo-landmarks `direct_lux`; the bounce between its walls `LIFT_BOUNCE_LUX`), onto the emission slot in the rig's
// lamp units (cd/m² times `skyu.bloom_w2.z`); the sun is shut out and the sky's light is the little the doors let in.

// The sky's share inside a car: none (a closed car underground or in a tower's core; through its open doors it
// sees a lit lobby, not the sky). The rig's other light is shut out too (`lift_surface`): the car's own lamps alone.
const LIFT_AMBIENT: f32 = 0.0;
// The studded rubber's studs (INFERRED from the trade's round-stud sheet: 27 mm studs at 50 mm centres).
const LIFT_STUD_PITCH: f32 = 0.05;
const LIFT_STUD_R: f32 = 0.0135;
// Neutral-warm 3800 K LED lamp spectrum (unit Rec. 709 luminance) and subtle cool #4 stainless reflectance tint.
const LIFT_LAMP_COL: vec3<f32> = vec3<f32>(1.035, 0.996, 0.935);
const LIFT_STEEL_TINT: vec3<f32> = vec3<f32>(0.975, 0.992, 1.015);

// A lift part's finish (landmarks.rs `LIFT_CARRIER`, `LIFT_FINISH_BASE`): its material on the carrier kind with
// its finish in `thin_absorption`; -1 for any other material.
const LIFT_STEEL: i32 = 0;
const LIFT_FLOOR: i32 = 1;
const LIFT_LAMP: i32 = 2;
const LIFT_PLAIN: i32 = 3;
fn lift_finish(m: Material) -> i32 {
    if (lm_kind(m.flags) != LIFT_CARRIER || m.thin_absorption > LIFT_FINISH_BASE + 0.5) {
        return -1;
    }
    return i32(round(LIFT_FINISH_BASE - m.thin_absorption));
}

struct LiftCar {
    found: bool,
    inside: bool,
    p: vec3<f32>,
    r: vec3<f32>,
    f: vec3<f32>,
    // its lamps' scale (`look.lift_light`: 1, or in a station's zone the station's)
    scale: f32,
}

// The car a point belongs to (within its shell), and whether it lies inside it.
fn lift_car_at(world: vec3<f32>) -> LiftCar {
    for (var i = 0u; i < LIFT_SLOTS; i = i + 1u) {
        let c = look.lift_cars[i];
        if (c.x > 1.0e8) {
            continue;
        }
        let f = vec3<f32>(sin(c.w), 0.0, cos(c.w));
        let r = vec3<f32>(-f.z, 0.0, f.x);
        let rel = world - c.xyz;
        let p = vec3<f32>(dot(rel, r), rel.y, dot(rel, f));
        if (abs(p.x) <= LIFT_HW + 0.06 && abs(p.z) <= LIFT_HD + 0.06 && p.y >= -0.07 && p.y <= LIFT_H + 0.07) {
            let inside = abs(p.x) <= LIFT_HW + 0.002 && p.z >= -LIFT_HD - 0.002 && p.z <= LIFT_HD + 0.06 && p.y >= -0.006 && p.y <= LIFT_H + 0.003;
            return LiftCar(true, inside, p, r, f, look.lift_light[i / 4u][i % 4u]);
        }
    }
    return LiftCar(false, false, vec3<f32>(0.0), vec3<f32>(1.0, 0.0, 0.0), vec3<f32>(0.0, 0.0, 1.0), 1.0);
}

// Signed value noise, -1..1.
fn lift_sn(p: vec2<f32>) -> f32 {
    return st_noise(p) * 2.0 - 1.0;
}

// A No. 4 brushed grain: streaks across `u` (m), long along `v` (m), at three widths, each fading to its mean as
// it nears the pixel's footprint across them (`fu`, m).
fn lift_grain(u: f32, v: f32, fu: f32) -> f32 {
    let fine = lift_sn(vec2<f32>(u / 0.0006, v / 0.09)) * (1.0 - smoothstep(0.0003, 0.0012, fu));
    let mid = lift_sn(vec2<f32>(u / 0.0035, v / 0.6) + vec2<f32>(17.0, 3.0)) * (1.0 - smoothstep(0.0018, 0.007, fu));
    let wide = lift_sn(vec2<f32>(u / 0.03, v / 2.0) + vec2<f32>(41.0, 7.0)) * (1.0 - smoothstep(0.015, 0.06, fu));
    return 0.45 * fine + 0.35 * mid + 0.2 * wide;
}

// A wall's wear at a point of its car (`p` local coords, `u` across coordinate, `nl` local normal):
// localized asymmetric hand-oil wear near the handrail, COP, and door edges (breaking up any uniform waist belt),
// fine directional bag/luggage hairline scratches, and heavier scuffed lower kickplate/baseboard wear.
fn lift_wall_wear(p: vec3<f32>, u: f32, y: f32, nl: vec3<f32>, fu: f32) -> vec2<f32> {
    // Asymmetric hand-oil mask: localized near handrails, COP & door jambs rather than an even belt across empty walls
    let rail_touch = exp(-pow((y - (LIFT_HANDRAIL_Y + 0.03)) / 0.14, 2.0));
    let cop_touch = exp(-pow((p.x - 0.65) / 0.35, 2.0)) * smoothstep(0.82, 1.05, y) * (1.0 - smoothstep(1.55, 1.85, y)) * smoothstep(0.25, 0.55, p.z);
    let q = vec2<f32>(0.8 * u + 0.6 * y, 0.6 * u - 0.8 * y);
    let q2 = vec2<f32>(0.5 * u - 0.866 * y, 0.866 * u + 0.5 * y);
    // Large asymmetric spatial gate so smudging appears in natural scattered patches instead of an even band
    let patch_gate = smoothstep(0.46, 0.82, st_noise(vec2<f32>(u * 1.15 + 1.9, y * 1.35 + 4.3)));
    let field = 0.55 * st_noise(q / 0.065 + vec2<f32>(5.3, 1.1)) + 0.45 * st_noise(q2 / 0.025 + vec2<f32>(2.2, 7.9));
    let blot = smoothstep(0.62, 0.88, field);
    let smudge = clamp(0.65 * rail_touch * patch_gate + cop_touch, 0.0, 1.0) * blot;
    // Fine diagonal/arcing bag & luggage scuffs at mid-lower wall
    let keep_sc = 1.0 - smoothstep(0.0008, 0.0035, fu);
    let q_sc = vec2<f32>(0.94 * u + 0.34 * y, -0.34 * u + 0.94 * y);
    let hair = smoothstep(0.76, 0.92, st_noise(vec2<f32>(q_sc.x / 0.085, q_sc.y / 0.0026) + vec2<f32>(11.4, 4.7)))
        * smoothstep(0.18, 0.42, y) * (1.0 - smoothstep(1.05, 1.40, y)) * keep_sc;
    // Stronger lower kickplate & baseboard shoe/suitcase scuffing (y < 0.30 m)
    let low = 1.0 - smoothstep(0.01, 0.32, y);
    let kick_boost = select(1.0, 1.45, y < LIFT_BASE_H + 0.01);
    let scuff = low * kick_boost * smoothstep(0.46, 0.82, st_noise(vec2<f32>(u / 0.048, y / 0.012) + vec2<f32>(3.7, 8.2)));
    let front_wear = select(1.0, 1.25, nl.z < -0.5);
    return vec2<f32>((0.028 * smudge + 0.16 * scuff - 0.05 * hair) * front_wear, (0.09 * smudge + 0.14 * scuff + 0.09 * hair) * front_wear);
}

// Micro-chamfered specular edge bevel along the car's stainless panel reveals (replacing flat CAD lines with
// real bent-metal grazing highlights along vertical panel edges). Returns (normal_tilt_u, edge_glint).
fn lift_panel_bevel(p: vec3<f32>, nl: vec3<f32>, fu: f32) -> vec2<f32> {
    var d_edge = 1.0;
    var sgn = 0.0;
    let bevel_w = max(0.007, fu * 2.2);
    if (abs(nl.z) > 0.7 && p.y > LIFT_BASE_H + 0.005) {
        if (nl.z > 0.0) {
            // Back wall: 3 panels split at x = -HW/3, +HW/3 (plus outer corners)
            let s1 = p.x - (-LIFT_HW * 0.333333);
            let s2 = p.x - (LIFT_HW * 0.333333);
            if (abs(s1) < abs(s2)) { d_edge = abs(s1); sgn = sign(s1); } else { d_edge = abs(s2); sgn = sign(s2); }
        } else {
            // Front wall: jamb & COP edges
            let e1 = p.x - (LIFT_DOOR_W + 0.035);
            let e2 = p.x - (-LIFT_DOOR_W - 0.035);
            if (abs(e1) < abs(e2)) { d_edge = abs(e1); sgn = sign(e1); } else { d_edge = abs(e2); sgn = sign(e2); }
        }
    } else if (abs(nl.x) > 0.7 && p.y > LIFT_BASE_H + 0.005) {
        // Side walls: 2 panels split at z = (-HD + FRONT) / 2
        let sz = p.z - (-LIFT_HD + LIFT_FRONT) * 0.5;
        d_edge = abs(sz);
        sgn = sign(sz);
    }
    let gap = 0.003;
    let in_bev = smoothstep(gap, gap + 0.0015, d_edge) * (1.0 - smoothstep(gap + 0.0015, gap + bevel_w, d_edge));
    return vec2<f32>(-sgn * 0.34 * in_bev, 0.14 * in_bev);
}

// Per-panel sheet finish variation across the walls' brushed stainless sheets (subtle batch/brush shift).
fn lift_panel_var(p: vec3<f32>, nl: vec3<f32>) -> vec2<f32> {
    var id = 0.0;
    if (abs(nl.z) > 0.7) {
        id = floor((p.x + LIFT_HW) / (2.0 * LIFT_HW / 3.0)) + select(10.0, 0.0, nl.z > 0.0);
    } else if (abs(nl.x) > 0.7) {
        id = floor((p.z + LIFT_HD) / ((LIFT_FRONT + LIFT_HD) * 0.5)) + select(20.0, 30.0, nl.x > 0.0);
    }
    let h = st_noise(vec2<f32>(id * 3.7 + 1.3, 7.1)) * 2.0 - 1.0;
    let h2 = st_noise(vec2<f32>(id * 5.1 + 4.9, 2.3)) * 2.0 - 1.0;
    return vec2<f32>(0.028 * h, 0.032 * h2);
}

// The studded rubber at a plan point of its car (`q`: x, z), the pixel's footprint `fw` (m): vulcanized rubber
// micro-grain, dust packed tightly round each stud's skirt, studs scuffed smoother on top with crisp shoulder glints;
// (albedo factor, roughness, tilt x, tilt z).
fn lift_studs(q: vec2<f32>, fw: f32) -> vec4<f32> {
    let cell = (fract(q / LIFT_STUD_PITCH) - 0.5) * LIFT_STUD_PITCH;
    let d = length(cell);
    let keep = 1.0 - smoothstep(LIFT_STUD_PITCH * 0.14, LIFT_STUD_PITCH * 0.38, fw);
    let e = max(fw, 0.0004);
    let on = 1.0 - smoothstep(LIFT_STUD_R - e, LIFT_STUD_R + e, d);
    let shoulder = smoothstep(LIFT_STUD_R - 0.0036, LIFT_STUD_R - 0.0005, d) * (1.0 - smoothstep(LIFT_STUD_R - 0.0005, LIFT_STUD_R + e, d));
    // packed grit collar right around each stud's base skirt
    let collar = smoothstep(LIFT_STUD_R - 0.0004, LIFT_STUD_R + 0.0018, d) * (1.0 - smoothstep(LIFT_STUD_R + 0.0018, LIFT_STUD_R + 0.0068, d));
    // fine vulcanized rubber micro-grain so the floor reads tactile and aged, never smooth plastic
    let keep_mg = 1.0 - smoothstep(0.0015, 0.006, fw);
    let mg = lift_sn(q / 0.0035 + vec2<f32>(13.1, 7.4)) * keep_mg;
    let sc = st_noise(vec2<f32>(q.x / 0.14, q.y / 0.035) + vec2<f32>(6.2, 1.9));
    let dir = cell / max(d, 1e-5);
    let base_k = mix(0.88, 1.12, on) + 0.065 * collar * (0.6 + 0.4 * sc) + 0.05 * mg;
    let k = mix(0.98 + 0.03 * mg, base_k, keep);
    let rough = mix(0.72, mix(0.85 + 0.06 * collar, 0.46, on), keep) + 0.04 * mg;
    return vec4<f32>(k, clamp(rough, 0.30, 0.94), dir * shoulder * 0.72 * keep);
}

// The bounce's corner darkening and analytical contact shadows at a point of its car (`n` in its frame):
// box corners, soft shadow behind each handrail tube, floor-to-kick-base crevice, and faint ceiling vent dust.
fn lift_corner(p: vec3<f32>, n: vec3<f32>) -> f32 {
    let dx = LIFT_HW - abs(p.x);
    let dy = min(p.y, LIFT_H - p.y);
    let dz = min(p.z + LIFT_HD, LIFT_FRONT - p.z);
    let fx = select(0.60 + 0.40 * smoothstep(0.0, 0.35, dx), 1.0, abs(n.x) > 0.7);
    let fy = select(0.60 + 0.40 * smoothstep(0.0, 0.35, dy), 1.0, abs(n.y) > 0.7);
    let fz = select(0.60 + 0.40 * smoothstep(0.0, 0.35, max(dz, 0.0)), 1.0, abs(n.z) > 0.7);
    var ao = fx * fy * fz;
    // soft shadow cast by the overhead downlights behind the back and side handrails
    let rail_dy = (p.y - (LIFT_HANDRAIL_Y - 0.025)) / 0.055;
    let rail_band = exp(-rail_dy * rail_dy);
    if (n.z > 0.7 && abs(p.x) < LIFT_HW - 0.18 && p.z < -LIFT_HD + 0.04) {
        ao = ao * (1.0 - 0.28 * rail_band);
    } else if (abs(n.x) > 0.7 && p.z > -LIFT_HD + 0.18 && p.z < LIFT_FRONT - 0.28 && abs(p.x) > LIFT_HW - 0.04) {
        ao = ao * (1.0 - 0.28 * rail_band);
    }
    // crisp crevice darkening right where the floor meets the walls/kick base
    if (n.y > 0.7) {
        let edge_d = min(dx, max(dz, 0.0));
        ao = ao * (0.70 + 0.30 * smoothstep(0.0, 0.055, edge_d));
    }
    // subtle exhaust dust halo on the powder-coated ceiling around the back vent
    if (n.y < -0.7 && p.y > LIFT_H - 0.02) {
        let vd = max(vec2<f32>(abs(p.x) - 0.22, abs(p.z - (-LIFT_HD + 0.20)) - 0.05), vec2<f32>(0.0));
        let vent_dust = exp(-dot(vd, vd) / (0.09 * 0.09)) * (0.7 + 0.3 * st_noise(p.xz / 0.04));
        ao = ao * (1.0 - 0.11 * vent_dust);
    }
    return ao;
}

// What the car's surfaces mirror from `p` along `rd` (the car's frame), cd/m²: ray-box hit against the car's
// powder-coated ceiling (with its 4 recessed downlights for smooth glass/dome reflections), brushed steel walls
// (with sharp reveals/vision panels only on smooth glass so rough brushed steel stays free of ghost stripes),
// and dark studded rubber floor, softened by the lobe width `w`.
fn lift_env(p: vec3<f32>, rd: vec3<f32>, w: f32) -> vec3<f32> {
    let floor_c = LIFT_LAMP_COL * (LIFT_RUBBER * LIFT_FLOOR_LUX / LK_PI);
    let wall_c = LIFT_LAMP_COL * LIFT_STEEL_TINT * (LIFT_STEEL_RHO * LIFT_WALL_LUX / LK_PI);
    let ceil_c = LIFT_LAMP_COL * (0.48 * LIFT_BOUNCE_LUX / LK_PI);
    // analytical box hit inside [-HW, HW] x [0, H] x [-HD, FRONT]
    let eps_d = select(rd, vec3<f32>(1e-5), abs(rd) < vec3<f32>(1e-5));
    let tx = select((-LIFT_HW - p.x) / eps_d.x, (LIFT_HW - p.x) / eps_d.x, rd.x >= 0.0);
    let ty = select((0.0 - p.y) / eps_d.y, (LIFT_H - p.y) / eps_d.y, rd.y >= 0.0);
    let tz = select((-LIFT_HD - p.z) / eps_d.z, (LIFT_FRONT - p.z) / eps_d.z, rd.z >= 0.0);
    let th = max(min(tx, min(ty, tz)), 0.02);
    let hit = p + rd * th;
    // crisp interior reflections only for glossy glass/dome (`w < 0.16`); brushed steel (`w ~ 0.32`) integrates smoothly
    let sharp = 1.0 - smoothstep(0.05, 0.16, w);
    var wall_mod = 0.88 + 0.24 * smoothstep(0.0, LIFT_H, hit.y);
    wall_mod = wall_mod * mix(1.0 - 0.16 * sharp, 1.0, smoothstep(LIFT_BASE_H - 0.02, LIFT_BASE_H + 0.05 + 0.15 * w, hit.y));
    if (sharp > 0.01) {
        let rev_x = min(abs(hit.x - (-LIFT_HW * 0.333)), min(abs(hit.x - (LIFT_HW * 0.333)), abs(hit.x)));
        let rev_z = abs(hit.z - (-LIFT_HD + LIFT_FRONT) * 0.5);
        let on_fb = abs(hit.z) > LIFT_FRONT - 0.06;
        let rev_d = select(rev_z, rev_x, on_fb);
        wall_mod = wall_mod * (1.0 - 0.55 * sharp * (1.0 - smoothstep(0.005, 0.02 + 0.05 * w, rev_d)));
        if (hit.z > LIFT_FRONT - 0.08) {
            let vx = abs(abs(hit.x) - LIFT_DOOR_W * 0.5);
            let in_v = (1.0 - smoothstep(0.045, 0.065 + 0.05 * w, vx))
                * smoothstep(LIFT_DOOR_H * 0.37, LIFT_DOOR_H * 0.41, hit.y)
                * (1.0 - smoothstep(LIFT_DOOR_H * 0.79, LIFT_DOOR_H * 0.83, hit.y));
            wall_mod = wall_mod * (1.0 - 0.82 * sharp * in_v);
        }
        let rail_r = abs(hit.y - LIFT_HANDRAIL_Y);
        wall_mod = wall_mod * (1.0 + 0.22 * sharp * exp(-(rail_r * rail_r) / (0.025 * 0.025)));
    }
    let w_col = wall_c * wall_mod;
    // ceiling panel + stainless perimeter + blurred ceiling downlight discs for glossy black glass & smoked dome
    let perim = min(LIFT_HW - abs(hit.x), min(hit.z + LIFT_HD, LIFT_FRONT - hit.z));
    var c_col = mix(wall_c * 0.48, ceil_c, smoothstep(0.04, 0.10 + 0.2 * w, perim));
    if (sharp > 0.01 && rd.y > 0.05) {
        var md = 10.0;
        md = min(md, length(hit.xz - LIFT_LAMP_0));
        md = min(md, length(hit.xz - LIFT_LAMP_1));
        md = min(md, length(hit.xz - LIFT_LAMP_2));
        md = min(md, length(hit.xz - LIFT_LAMP_3));
        let lamp_blur = LIFT_LAMP_R + 0.06 * w * th;
        let spot = 1.0 - smoothstep(LIFT_LAMP_R * 0.6, lamp_blur + 0.03, md);
        c_col = c_col + LIFT_LAMP_COL * (LIFT_LAMP_NITS * 0.045 * sharp * spot);
    }
    // smooth horizon blend: keep mid/lower walls reflecting opposite walls rather than prematurely dropping to black floor
    let to_floor = smoothstep(-0.24 + w * 0.5, -0.72 - w * 0.5, rd.y);
    let to_ceil = smoothstep(0.18 - w * 0.6, 0.56 + w * 0.6, rd.y);
    return mix(mix(w_col, floor_c, to_floor), c_col, to_ceil);
}

// One downlight's light at a point of its car on a face turned `n` (both in the car's frame): its direction and
// its illuminance, lux.
fn lift_lamp(p: vec3<f32>, n: vec3<f32>, lamp: vec2<f32>) -> vec4<f32> {
    let d = vec3<f32>(lamp.x - p.x, LIFT_LAMP_Y - p.y, lamp.y - p.z);
    let d2 = dot(d, d) + LIFT_LAMP_R * LIFT_LAMP_R;
    let l = d * inverseSqrt(d2);
    let down = max(l.y, 0.0);
    let facing = max(dot(n, l), 0.0);
    return vec4<f32>(normalize(d), LIFT_LAMP_CD * down * facing / d2);
}

// The specular lobe for a disc downlight (`alpha_s` = lamp radius / distance, representative-sphere widening so
// close upper-wall brushed reflections stay silky instead of point-light white-out): anisotropic GGX (`a_t` along
// `t`, `a_b` across it), Schlick's Fresnel on `f0`, Kelemen's visibility.
fn lift_spec(n: vec3<f32>, v: vec3<f32>, l: vec3<f32>, t: vec3<f32>, a_t: f32, a_b: f32, alpha_s: f32, f0: vec3<f32>) -> vec3<f32> {
    let ate = sqrt(a_t * a_t + alpha_s * alpha_s);
    let abe = sqrt(a_b * a_b + alpha_s * alpha_s);
    if (SF_ONE_BRDF) {
        let r_eq = sqrt(clamp(sqrt(ate * abe), 0.001, 1.0));
        return brdf_ggx_aniso(n, v, l, t, f0, ate, abe, r_eq);
    }
    let h = normalize(l + v);
    let b = normalize(cross(n, t));
    let tt = normalize(cross(b, n));
    let x = dot(h, tt) / ate;
    let y = dot(h, b) / abe;
    let z = max(dot(h, n), 0.0);
    let q = x * x + y * y + z * z;
    let d = 1.0 / (LK_PI * ate * abe * q * q);
    let lh = max(dot(l, h), 0.0);
    let fr = f0 + (vec3<f32>(1.0) - f0) * pow(1.0 - lh, 5.0);
    return d * fr * 0.25 / max(lh * lh, 0.1);
}

// A lift part's finish (`lift_finish`), and inside its car the
// car's light. `vcol` the vertex colour (linear), `aux` the vertex's alpha and spare normal byte, `n` the face's
// normal (world, towards the camera), `dpx`, `dpy` the pixel's world footprint.
fn lift_surface(s: ptr<function, Surface>, m: Material, world: vec3<f32>, vcol: vec3<f32>, aux: vec2<f32>, n: vec3<f32>, dpx: vec3<f32>, dpy: vec3<f32>) {
    let kind = lift_finish(m);
    if (kind < 0) {
        return;
    }
    let car = lift_car_at(world);
    let up = vec3<f32>(0.0, 1.0, 0.0);
    // the car's frame (a landing door, in no car: the world's, its face's own)
    var r = car.r;
    var f = car.f;
    var p = car.p;
    if (!car.found) {
        f = select(vec3<f32>(0.0, 0.0, 1.0), normalize(vec3<f32>(n.x, 0.0, n.z)), abs(n.y) < 0.9);
        r = vec3<f32>(-f.z, 0.0, f.x);
        p = vec3<f32>(dot(world, r), world.y, dot(world, f));
    }
    let nl = vec3<f32>(dot(n, r), n.y, dot(n, f));
    let to_eye = normalize(frame.cam_pos.xyz - world);
    let vl = vec3<f32>(dot(to_eye, r), to_eye.y, dot(to_eye, f));
    let lum = dot(vcol, vec3<f32>(0.2126, 0.7152, 0.0722));
    // the finish: albedo (or the metal's colour), roughness, its specular colour and lobe (along `t`, across)
    var albedo = vcol;
    var rough = 0.6;
    var metal = 0.0;
    var f0 = vec3<f32>(0.04);
    var t = vec3<f32>(0.0, 1.0, 0.0);
    var a = vec2<f32>(0.3, 0.3);
    var nb = nl;
    var diffuse_k = 1.0; // the share of the lamps' light the finish scatters as a diffuser
    var env_k = 0.0; // dielectric Fresnel reflection share of `lift_env` (glass, dome, permit glazing, worn rubber)
    var glow = vec3<f32>(0.0);
    if (kind == LIFT_LAMP) {
        var radial = 1.0;
        // frosted LED ceiling downlight lenses: soft radial diffuser falloff toward the recessed baffle rim
        if (car.inside && p.y > LIFT_H - 0.05) {
            var md = 1.0;
            md = min(md, length(p.xz - LIFT_LAMP_0));
            md = min(md, length(p.xz - LIFT_LAMP_1));
            md = min(md, length(p.xz - LIFT_LAMP_2));
            md = min(md, length(p.xz - LIFT_LAMP_3));
            let rn = clamp(md / LIFT_LAMP_R, 0.0, 1.0);
            radial = mix(1.06, 0.62, rn * rn);
        }
        glow = vcol * max(vcol.r, max(vcol.g, vcol.b)) * LIFT_LAMP_NITS * radial;
        albedo = vec3<f32>(0.0);
        rough = 0.3;
        diffuse_k = 0.0;
    } else if ((kind == LIFT_STEEL || kind == LIFT_PLAIN) && lum < 0.06) {
        // black smoked glass and dark anodized hardware (vision panels, display, camera dome, plaques, reveals)
        let in_reveal = (abs(nl.z) > 0.5 && p.z < -LIFT_HD + 0.008) || (abs(nl.x) > 0.5 && abs(p.x) > LIFT_HW - 0.008);
        let is_plaque = (kind == LIFT_PLAIN) && lum > 0.038;
        if (is_plaque) {
            // matte dark anodized tactile plaques (non-glare ADA contrast)
            albedo = vcol * 0.75;
            rough = 0.58;
            a = vec2<f32>(0.34, 0.34);
            env_k = 0.18;
        } else {
            // deep smoked laminated glass & glossy dark enamel: near-black tinted body + crisp Fresnel car reflection
            let is_gasket = (kind == LIFT_STEEL) && (vcol.b < 0.024);
            if (is_gasket) {
                // matte EPDM rubber vision-panel gaskets and full-height light-curtain parting astragal
                albedo = vcol * 1.05;
                f0 = vec3<f32>(0.035);
                rough = 0.68;
                a = vec2<f32>(0.42, 0.42);
                env_k = 0.14;
            } else {
                // smoked laminated vision glass & COP display glass: crisp interior + ceiling downlight Fresnel reflection
                albedo = vec3<f32>(0.005, 0.007, 0.008);
                f0 = vec3<f32>(0.075);
                rough = 0.038;
                a = vec2<f32>(0.028, 0.028);
                env_k = select(1.35, 0.12, in_reveal);
            }
        }
    } else if (kind == LIFT_STEEL) {
        // the grain: up a wall, along the car on a level face; a door leaf's across coordinate its own
        var u = p.x;
        var v = p.y;
        var tu = r;
        if (abs(nl.y) < 0.5) {
            let tag = aux.y * 127.0;
            if (tag >= 0.5) {
                u = (tag - 1.0) / LIFT_DOOR_TAG_SPAN * LIFT_DOOR_W;
            } else if (abs(nl.x) > abs(nl.z)) {
                u = p.z;
                tu = f;
            }
            t = up;
        } else {
            u = p.z;
            v = p.x;
            tu = f;
            t = r;
        }
        let fu = abs(dot(dpx, tu)) + abs(dot(dpy, tu));
        let g = lift_grain(u, v, fu);
        var wear = vec2<f32>(0.0);
        var pvar = vec2<f32>(0.0);
        var bevel = vec2<f32>(0.0);
        if (abs(nl.y) < 0.5 && car.inside) {
            wear = lift_wall_wear(p, u + 13.0 * nl.x + 29.0 * nl.z, p.y, nl, fu);
            pvar = lift_panel_var(p, nl);
            bevel = lift_panel_bevel(p, nl, fu);
            let bevel_axis = select(vec3<f32>(1.0, 0.0, 0.0), vec3<f32>(0.0, 0.0, 1.0), abs(nl.x) > 0.7);
            nb = normalize(nl + bevel_axis * bevel.x);
        }
        var sill_k = 1.0;
        var sill_r = 0.0;
        // extruded aluminium sill micro-grooves layered over the 3D sill ribs
        if (abs(nl.y) > 0.5 && p.y < 0.02 && p.z > LIFT_FRONT - 0.01) {
            let rib_keep = 1.0 - smoothstep(0.0014, 0.0050, fu);
            let rib = sin(p.z * 6.2831853 / 0.006);
            sill_k = 1.0 + 0.16 * rib * rib_keep;
            sill_r = -0.07 * rib * rib_keep;
            nb = normalize(nl + vec3<f32>(0.0, 0.0, 0.22 * cos(p.z * 6.2831853 / 0.006) * rib_keep));
        }
        // Richer #4 brushed stainless: distinct metallic sheen, directional anisotropic contrast, bright chamfer bevels
        albedo = LIFT_STEEL_F0 * LIFT_STEEL_TINT * vcol * (1.0 + 0.105 * g + pvar.x + bevel.y) * (1.0 - wear.x) * sill_k;
        f0 = albedo;
        metal = 0.92;
        rough = clamp(0.32 + 0.065 * g + wear.y + pvar.y + sill_r - 0.08 * bevel.y, 0.20, 0.72);
        // the lobe: tight along the brush grain, wide across it (grooves along `t` spread light horizontally)
        let tl = vec3<f32>(dot(t, r), t.y, dot(t, f));
        t = tl;
        a = vec2<f32>(0.068, 0.30 + 0.085 * g + wear.y + pvar.y);
        diffuse_k = 0.045;
    } else if (kind == LIFT_FLOOR) {
        let fw = length(dpx) + length(dpy);
        let st = lift_studs(p.xz, fw);
        // a wear path in from the doors, the dirt along the walls
        let path = exp(-p.x * p.x / (0.45 * 0.45)) * smoothstep(-0.6, 0.6, p.z);
        let edge = 1.0 - smoothstep(0.0, 0.15, min(LIFT_HW - abs(p.x), min(p.z + LIFT_HD, LIFT_FRONT - p.z)));
        // slight warm-dusty shift near wall edges, neutral dark vulcanized rubber in traffic path (target median 65-75)
        let dust_tint = mix(vec3<f32>(1.0, 0.99, 0.97), vec3<f32>(1.04, 1.01, 0.96), edge);
        albedo = (LIFT_RUBBER * 1.18) * vcol * dust_tint * st.x * (1.0 + 0.26 * path) * (1.0 - 0.24 * edge);
        rough = clamp(st.y - 0.12 * path + 0.08 * edge, 0.30, 0.92);
        nb = normalize(nl + vec3<f32>(st.z, 0.0, st.w));
        a = vec2<f32>(rough * rough * 0.85, rough * rough * 0.85);
        t = vec3<f32>(1.0, 0.0, 0.0);
        // worn rubber studs catch crisp rim glints & subtle grazing Fresnel reflections from the car interior
        env_k = 0.72 * (1.0 - rough * 0.60);
    } else {
        // plain matte (the ceiling's powder coat, the permit's paper and print, anodized plaques): fine orange peel
        let fw = length(dpx) + length(dpy);
        let peel = lift_sn(p.xz / 0.0015 + vec2<f32>(p.y * 31.0, 0.0)) * (1.0 - smoothstep(0.0008, 0.003, fw));
        albedo = vcol * (1.0 + 0.025 * peel);
        rough = 0.74;
        a = vec2<f32>(0.5, 0.5);
        // protective clear acrylic glazing over the operating permit on the left wall
        if (car.inside && nl.x > 0.7 && p.x < -LIFT_HW + 0.04 && p.y > 1.32 && p.y < 1.68 && abs(p.z - 0.02) < 0.13) {
            rough = 0.12;
            a = vec2<f32>(0.08, 0.08);
            env_k = 0.45;
        }
    }
    (*s).albedo = albedo;
    (*s).rough = rough;
    (*s).metal = metal;
    (*s).n = normalize(r * nb.x + up * nb.y + f * nb.z);
    if (!car.inside) {
        // Underground station outer landing doors & hoistway car exteriors: light analytically from the station
        // lobby's 4000 K fluorescent ceiling troughs & marble floor bounce (1 stop below the car interior) and shut
        // out outdoor sun/sky/CSM/SSR so landing doors never pick up outdoor sky clouds, shadow stripes, or SSR dots.
        if (world.y < -1.0) {
            var lobby_scale = car.scale;
            if (!car.found) {
                var best_d2 = 1.0e9;
                for (var i = 0u; i < LIFT_SLOTS; i = i + 1u) {
                    let lc = look.lift_cars[i];
                    if (lc.x > 1.0e8) {
                        continue;
                    }
                    let d2 = dot(world.xz - lc.xz, world.xz - lc.xz);
                    if (d2 < best_d2) {
                        best_d2 = d2;
                        lobby_scale = look.lift_light[i / 4u][i % 4u];
                    }
                }
            }
            let nv_l = max(dot(nb, vl), 0.0);
            let fr_l = f0 + (vec3<f32>(1.0) - f0) * pow(1.0 - nv_l, 5.0);
            let refl_l = reflect(-vl, nb);
            // Station lobby illuminance (~140 lx, ~1 stop under the bright LED car interior)
            let lobby_lux = LIFT_WALL_LUX * 0.52;
            let lobby_grad = mix(0.68, 1.32, smoothstep(-0.45, 0.55, refl_l.y)) + 0.22 * pow(max(refl_l.y, 0.0), 2.4);
            let lobby_env = LIFT_LAMP_COL * LIFT_STEEL_TINT * (LIFT_STEEL_RHO * lobby_lux / LK_PI) * lobby_grad;
            var lobby_lit = vec3<f32>(0.0);
            if (metal > 0.5) {
                // Overhead station fluorescent trough highlight on brushed landing doors
                let ov_dir = normalize(vec3<f32>(0.0, 0.62, 0.78));
                let ov_spec = lift_spec(nb, vl, ov_dir, t, a.x, a.y, 0.18, f0) * (lobby_lux * 0.55);
                lobby_lit = fr_l * lobby_env + LIFT_LAMP_COL * (ov_spec + f0 / LK_PI * lobby_lux * 0.10);
            } else {
                // Smoked vision glass & matte EPDM gasket on outer landing doors
                let env_d = select(vec3<f32>(0.0), fr_l * lobby_env * env_k * 0.55, env_k > 0.0);
                lobby_lit = LIFT_LAMP_COL * (albedo / LK_PI * lobby_lux * 0.65) + env_d;
            }
            rm_emit = rm_emit + lobby_lit * skyu.bloom_w2.z * lobby_scale;
            (*s).albedo = vec3<f32>(0.0);
            (*s).metal = 1.0;
            (*s).rough = 1.0;
            (*s).ao = LIFT_AMBIENT;
            lm_key_vis = 0.0;
            lm_rim_vis = 0.0;
        }
        return;
    }
    // inside the car: its own light, the sun shut out, the sky's little
    var light = glow;
    if (kind != LIFT_LAMP) {
        var e = 0.0;
        var spec = vec3<f32>(0.0);
        for (var i = 0u; i < 4u; i = i + 1u) {
            var lamp = LIFT_LAMP_0;
            switch i {
                case 1u: { lamp = LIFT_LAMP_1; }
                case 2u: { lamp = LIFT_LAMP_2; }
                case 3u: { lamp = LIFT_LAMP_3; }
                default: {}
            }
            let dvec = vec3<f32>(lamp.x - p.x, LIFT_LAMP_Y - p.y, lamp.y - p.z);
            let dist = sqrt(dot(dvec, dvec) + LIFT_LAMP_R * LIFT_LAMP_R);
            let alpha_s = clamp(LIFT_LAMP_R / dist, 0.0, 0.28);
            let q = lift_lamp(p, nb, lamp);
            e = e + q.w;
            if (q.w > 0.0) {
                spec = spec + lift_spec(nb, vl, q.xyz, t, a.x, a.y, alpha_s, f0) * q.w;
            }
        }
        // the bounce darkened in the corners, behind handrails, at crevices, and round the player's body
        let occ = lift_corner(p, nb) * deck_player_occlusion(world, (*s).n);
        let nv = max(dot(nb, vl), 0.0);
        let fr = f0 + (vec3<f32>(1.0) - f0) * pow(1.0 - nv, 5.0);
        if (metal > 0.5) {
            // the steel: what it mirrors of the car (Schlick's Fresnel at the view), the lamps' lobes, and the
            // little its scratches scatter
            light = fr * lift_env(p, reflect(-vl, nb), a.y) * occ + LIFT_LAMP_COL * (spec + f0 / LK_PI * e * diffuse_k);
        } else {
            let env_dielectric = select(vec3<f32>(0.0), fr * lift_env(p, reflect(-vl, nb), rough) * occ * env_k, env_k > 0.0);
            light = LIFT_LAMP_COL * (albedo / LK_PI * (e * diffuse_k + LIFT_BOUNCE_LUX * occ) + spec) + env_dielectric;
        }
    }
    rm_emit = rm_emit + light * skyu.bloom_w2.z * car.scale;
    // the rig's own light (the sun, the sky, the city's lamps through the car's walls, their reflections) none of it:
    // no albedo and no specular colour for it to take
    (*s).albedo = vec3<f32>(0.0);
    (*s).metal = 1.0;
    (*s).rough = 1.0;
    (*s).ao = LIFT_AMBIENT;
    lm_key_vis = 0.0;
    lm_rim_vis = 0.0;
}

// Moving 4-downlight interior shading for authored UV0-mapped (flag bit 19) elevator cab & car-door meshes:
// keeps their baked UV0 PBR albedo, normal, roughness, metalness and Cycles AO while lighting
// them strictly from the moving cab's four ceiling LED downlights + cab Fresnel reflections
// and shutting out outdoor sun/sky (transparent glass panes & outer landing doors are skipped).
fn lift_uv0_interior(s: ptr<function, Surface>, m: Material, world: vec3<f32>, n_geo: vec3<f32>) {
    let car = lift_car_at(world);
    if (!car.inside) {
        return;
    }
    let p = car.p;
    let r = car.r;
    let f = car.f;
    let up = vec3<f32>(0.0, 1.0, 0.0);
    let sn = (*s).n;
    let nb = normalize(vec3<f32>(dot(sn, r), sn.y, dot(sn, f)));
    let to_eye = normalize(frame.cam_pos.xyz - world);
    let vl = vec3<f32>(dot(to_eye, r), to_eye.y, dot(to_eye, f));
    let rough = clamp((*s).rough, 0.08, 0.96);
    let metal = clamp((*s).metal, 0.0, 1.0);
    let f0 = mix(vec3<f32>(0.04), (*s).albedo, metal);
    let a_iso = clamp(rough * rough, 0.025, 0.90);
    let a_t = mix(a_iso, max(0.065, rough * 0.24), metal);
    let a_b = mix(a_iso, clamp(rough * 1.05, 0.14, 0.65), metal);
    let t_dir = select(vec3<f32>(1.0, 0.0, 0.0), up, abs(nb.y) < 0.5);
    var e = 0.0;
    var spec = vec3<f32>(0.0);
    for (var i = 0u; i < 4u; i = i + 1u) {
        var lamp = LIFT_LAMP_0;
        switch i {
            case 1u: { lamp = LIFT_LAMP_1; }
            case 2u: { lamp = LIFT_LAMP_2; }
            case 3u: { lamp = LIFT_LAMP_3; }
            default: {}
        }
        let dvec = vec3<f32>(lamp.x - p.x, LIFT_LAMP_Y - p.y, lamp.y - p.z);
        let dist = sqrt(dot(dvec, dvec) + LIFT_LAMP_R * LIFT_LAMP_R);
        let alpha_s = clamp(LIFT_LAMP_R / dist, 0.0, 0.28);
        let q = lift_lamp(p, nb, lamp);
        e = e + q.w;
        if (q.w > 0.0) {
            spec = spec + lift_spec(nb, vl, q.xyz, t_dir, a_t, a_b, alpha_s, f0) * q.w;
        }
    }
    let occ = (*s).ao * lift_corner(p, nb) * deck_player_occlusion(world, n_geo);
    let nv = max(dot(nb, vl), 0.0);
    let fr = f0 + (vec3<f32>(1.0) - f0) * pow(1.0 - nv, 5.0);
    let env_c = lift_env(p, reflect(-vl, nb), a_b);
    let diff_albedo = (*s).albedo * (1.0 - metal);
    let light = fr * env_c * occ * mix(0.45, 1.0, metal)
        + LIFT_LAMP_COL * (diff_albedo / LK_PI * (e + LIFT_BOUNCE_LUX * occ) + spec + f0 / LK_PI * (e * 0.06 * metal));
    rm_emit = rm_emit + light * skyu.bloom_w2.z * car.scale;
    (*s).albedo = vec3<f32>(0.0);
    (*s).metal = 1.0;
    (*s).rough = 1.0;
    (*s).ao = LIFT_AMBIENT;
    lm_key_vis = 0.0;
    lm_rim_vis = 0.0;
}
