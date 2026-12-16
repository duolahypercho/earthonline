// Unified camera-local Dual-Cascade 2D GPU Fluid Solver + 4-channel Liquid Phase
// Memory compute shader (eo-render/src/liquid.rs).
//
// Cascade 0 (`liquid_step`, 256x256 @ 0.75 m cells = 192 m x 192 m sliding window):
//   - Coastal / beach / seawall regime (`shore_signed > -48 m`):
//     Well-balanced 2nd-order MUSCL (minmod) + Audusse et al. (2004) hydrostatic
//     reconstruction with true deep-water wave speed `sqrt(g * h)`, positivity-
//     preserving wet/dry fronts, implicit Manning-Chezy bed drag, supratidal porous
//     sand infiltration, wind stress + foam windage, deep-water obstacle walls, and
//     scale-aware short-crested crossing oblique wave-packet forcing.
//   - Inland liquid regime (`shore_signed <= -48 m`: lakes, ponds, rain puddles):
//     2nd-order MUSCL linear-Riemann wave solver with exact solid-wall reflection
//     off `obs_sdf <= 0` (eliminates collocated Forward-Euler instability & checkerboard).
//   - Coupled 4-channel phase memory (`wet, film, foam, strand`) with semi-Lagrangian
//     advection, slope-dependent film drainage, and retreat-only strandline deposition.
//
// Cascade 1 (`liquid_micro_step`, 256x256 @ 0.125 m cells = 32 m x 32 m window):
//   - Symplectic 2D isotropic 9-point wave solver for cm-scale raindrop rings,
//     shoe/duck/tire wakes, and crisp obstacle/curb reflections; precomputes
//     `(dh/dx, dh/dz)` in GB for 1-tap hardware bilinear normal reads in `lq_grad_h`.

const LQ_GRID: i32 = 256;
const LQ_GRID_F: f32 = 256.0;
const LQ_CELL: f32 = 0.75;
const LQ_G: f32 = 9.81;
const LQ_MAX_IMPULSES: u32 = 32u;

struct LiquidImpulse {
    // world x, y, z, radius_m
    pos_r: vec4<f32>,
    // velocity x, y, z (m/s), strength (0 = unused)
    vel_s: vec4<f32>,
};

struct LiquidStepU {
    // Cascade 0: origin_x, origin_z, cell_m, sea_level_y
    grid: vec4<f32>,
    // dt, sim_time, storm_01, rain_01
    time: vec4<f32>,
    // wind_x, wind_z, swell_hs_m, impulse_count (as f32)
    env: vec4<f32>,
    // shift_x, shift_z, reset_init (1/0), substep_idx
    shift: vec4<i32>,
    // toroidal bed_tex origin mod GRID: bed_mod_x, bed_mod_z, micro_enabled (1/0), active inlet count
    bed_mod: vec4<i32>,
    // scale-aware Pacific ramp: ocean_x_bay, ocean_x_pacific, ground_scale, available inlet column in m (<0: rain only)
    ocean: vec4<f32>,
    // Cascade 1 micro: origin_x, origin_z, cell_m (0.125), micro_dt
    micro_grid: vec4<f32>,
    // Cascade 1 micro: shift_x, shift_z, micro_reset (1/0), micro_substep_idx
    micro_shift: vec4<i32>,
    impulses: array<LiquidImpulse, 32>,
    // Per opening: world xz and tangent, then half-extents, grade and gutter drop.
    inlets: array<vec4<f32>, 8>,
};

@group(0) @binding(0) var<uniform> u: LiquidStepU;
@group(0) @binding(1) var bed_tex: texture_2d<f32>;
@group(0) @binding(2) var state_in: texture_2d<f32>;
@group(0) @binding(3) var phase_in: texture_2d<f32>;
@group(0) @binding(4) var state_out: texture_storage_2d<rgba16float, write>;
@group(0) @binding(5) var phase_out: texture_storage_2d<rgba16float, write>;
@group(0) @binding(6) var micro_in: texture_2d<f32>;
@group(0) @binding(7) var micro_out: texture_storage_2d<rgba16float, write>;

fn lq_hash21(p: vec2<f32>) -> f32 {
    let q = fract(p * vec2<f32>(123.34, 456.21));
    let d = dot(q, q + 45.32);
    return fract(d * (q.x + q.y));
}

fn lq_smooth(e0: f32, e1: f32, x: f32) -> f32 {
    let t = clamp((x - e0) / (e1 - e0), 0.0, 1.0);
    return t * t * (3.0 - 2.0 * t);
}

fn lq_minmod(a: f32, b: f32) -> f32 {
    if (a * b <= 0.0) {
        return 0.0;
    }
    return select(b, a, abs(a) < abs(b));
}

fn lq_world_xz(c: vec2<i32>) -> vec2<f32> {
    return u.grid.xy + (vec2<f32>(c) + 0.5) * u.grid.z;
}

// Scale-aware Bay-to-Pacific exposure weight driven by `eo_data::groundscale::scale()`.
fn lq_ocean_share(wx: f32) -> f32 {
    return lq_smooth(u.ocean.x, u.ocean.y, wx);
}

// Toroidal ring-buffer lookup into `bed_tex` (eliminates full 512 KB re-uploads on camera shift).
fn lq_bed_at(c: vec2<i32>) -> vec4<f32> {
    let q = clamp(c, vec2<i32>(0), vec2<i32>(LQ_GRID - 1));
    let t = (q + u.bed_mod.xy) & vec2<i32>(LQ_GRID - 1);
    return textureLoad(bed_tex, t, 0);
}

fn lq_bed_at_world(wxz: vec2<f32>) -> vec4<f32> {
    let fc = floor((wxz - u.grid.xy) / u.grid.z);
    return lq_bed_at(vec2<i32>(fc));
}

// Effective bed elevation including coastal obstacles (rocks, pier piles, seawalls).
// Rises cleanly above sea level even in deep (8 m+) water so obstacles genuinely block flow.
fn lq_eff_bed(bed: vec4<f32>) -> f32 {
    let wall_w = lq_smooth(0.45, -0.25, bed.w);
    if (wall_w <= 0.0) {
        return bed.x;
    }
    let wall_top = max(bed.x + 2.4, u.grid.w + 2.5);
    return mix(bed.x, wall_top, wall_w);
}

// Short-crested crossing oblique wave packets at the seaward forcing boundary.
// Returns (eta_offset_m, u_x, u_z). Returns exact 0 when `swell_hs_m <= 0.001` (calm / still test).
fn lq_seaward_forcing(wxz: vec2<f32>, shore_out: vec2<f32>, h_still: f32, t: f32) -> vec3<f32> {
    if (u.env.z <= 0.001) {
        return vec3<f32>(0.0);
    }
    let shore_in = -shore_out;
    let tang = vec2<f32>(-shore_in.y, shore_in.x);
    let ocean_share = lq_ocean_share(wxz.x);
    let hs_scale = clamp(u.env.z / 1.8, 0.0, 1.85);
    let storm_gain = 1.0 + 0.55 * u.time.z;
    // Pacific (Ocean Beach / Baker Beach): energetic surf; Bay (Crissy Field): gentle oblique wavelets
    let base_amp = mix(0.10, 0.38, ocean_share) * hs_scale * storm_gain;
    // Spatially uniform reference phase speed for `k = w / c_ref` so `dot(wxz, d) * k`
    // never scrambles phase via `wx * dk/dx` on sloped beds far from origin (e.g. Ocean Beach x = -8059 m).
    let c_ref = mix(2.8, 4.4, ocean_share);
    let c_local = sqrt(LQ_G * clamp(h_still, 0.35, 8.0));

    // Three crossing oblique directions (+14 deg, -19 deg, +32 deg) with along-crest group envelopes
    let d1 = normalize(shore_in * 0.970 + tang * 0.242);
    let d2 = normalize(shore_in * 0.946 - tang * 0.326);
    let d3 = normalize(shore_in * 0.848 + tang * 0.530);

    let T1 = mix(5.2, 9.2, ocean_share);
    let T2 = mix(3.9, 6.8, ocean_share);
    let T3 = mix(2.7, 4.9, ocean_share);
    let w1 = 6.2831853 / T1;
    let w2 = 6.2831853 / T2;
    let w3 = 6.2831853 / T3;
    let k1 = w1 / c_ref;
    let k2 = w2 / (c_ref * 0.88);
    let k3 = w3 / (c_ref * 0.76);

    let along = dot(wxz, tang);
    let cross_s = dot(wxz, shore_in);
    let g1 = 0.65 + 0.35 * sin(along * 0.047 - t * 0.19 + sin(cross_s * 0.025) * 1.4);
    let g2 = 0.62 + 0.38 * sin(along * 0.073 + t * 0.23 + 2.1);
    let g3 = 0.55 + 0.45 * sin(along * 0.115 - t * 0.31 + 4.3);

    let p1 = dot(wxz, d1) * k1 - w1 * t + 0.35 * sin(along * 0.031 + 0.8);
    let p2 = dot(wxz, d2) * k2 - w2 * t + 0.30 * sin(along * 0.053 + 2.4);
    let p3 = dot(wxz, d3) * k3 - w3 * t;

    let s1 = (sin(p1) + 0.24 * sin(2.0 * p1 - 0.35)) * g1 * 0.52;
    let s2 = (sin(p2) + 0.20 * sin(2.0 * p2 - 0.30)) * g2 * 0.32;
    let s3 = sin(p3) * g3 * 0.18;

    let eta = base_amp * (s1 + s2 + s3);
    let u_gain = c_local / max(h_still, 0.55);
    let vel = base_amp * u_gain * (d1 * s1 + d2 * s2 + d3 * s3);
    return vec3<f32>(eta, vel.x, vel.y);
}

fn lq_forcing_reach(bed: vec4<f32>) -> f32 {
    return lq_smooth(-8.0, 6.0, bed.y) * lq_smooth(-0.15, 0.35, bed.w);
}

fn lq_eq_state(c: vec2<i32>, bed: vec4<f32>) -> vec4<f32> {
    if (bed.y <= -48.0) {
        return vec4<f32>(0.0);
    }
    let b = lq_eff_bed(bed);
    let h_still = max(0.0, u.grid.w - b);
    if (u.env.z <= 0.001) {
        let eta_rel = select(min(b - 0.03, u.grid.w + 0.85) - u.grid.w, 0.0, h_still > 0.00005);
        return vec4<f32>(eta_rel, 0.0, 0.0, 0.0);
    }
    let wxz = lq_world_xz(c);
    let b_l = lq_bed_at(c + vec2<i32>(-1, 0));
    let b_r = lq_bed_at(c + vec2<i32>(1, 0));
    let b_d = lq_bed_at(c + vec2<i32>(0, -1));
    let b_u = lq_bed_at(c + vec2<i32>(0, 1));
    let gs = vec2<f32>(b_r.y - b_l.y, b_u.y - b_d.y);
    let gsl = length(gs);
    let shore_out = select(vec2<f32>(-1.0, 0.0), gs / gsl, gsl > 1e-4);
    let wv = lq_seaward_forcing(wxz, shore_out, max(h_still, 0.25), u.time.y);
    let reach = lq_forcing_reach(bed);
    let h = max(0.0, u.grid.w + wv.x * reach - b);
    let u_init = wv.yz * reach * lq_smooth(0.005, 0.08, h);
    let eta_rel = select(min(b - 0.03, u.grid.w + 0.85) - u.grid.w, (b + h) - u.grid.w, h > 0.00005);
    return vec4<f32>(eta_rel, u_init.x, u_init.y, 0.0);
}

fn lq_eq_phase(c: vec2<i32>, bed: vec4<f32>) -> vec4<f32> {
    if (bed.y <= -48.0) {
        return vec4<f32>(0.0);
    }
    let wxz = lq_world_xz(c);
    let rel = lq_eff_bed(bed) - u.grid.w;
    if (u.env.z <= 0.001) {
        let sub = lq_smooth(0.004, 0.024, max(0.0, -rel));
        return vec4<f32>(sub, sub, 0.0, 0.0);
    }
    let n = lq_hash21(floor(wxz * 0.35));
    let ocean_share = lq_ocean_share(wxz.x);
    let swash_reach = mix(0.18, 0.48, ocean_share);
    let wet = lq_smooth(swash_reach + 0.12 * n, -0.02, rel);
    let film = lq_smooth(swash_reach * 0.24 + 0.04 * n, -0.01, rel);
    let surf_foam = lq_smooth(32.0, 4.0, bed.y) * lq_smooth(-1.0, 4.0, bed.y) * mix(0.05, 0.24, ocean_share) * bed.z;
    return vec4<f32>(wet, film, surf_foam, 0.0);
}

fn lq_read_state(c: vec2<i32>, bed_c: vec4<f32>) -> vec4<f32> {
    if (u.shift.z != 0) {
        return lq_eq_state(c, bed_c);
    }
    let src = c + u.shift.xy;
    if (src.x < 0 || src.x >= LQ_GRID || src.y < 0 || src.y >= LQ_GRID) {
        return lq_eq_state(c, bed_c);
    }
    return textureLoad(state_in, src, 0);
}

fn lq_read_phase(c: vec2<i32>, bed_c: vec4<f32>) -> vec4<f32> {
    if (u.shift.z != 0) {
        return lq_eq_phase(c, bed_c);
    }
    let src = c + u.shift.xy;
    if (src.x < 0 || src.x >= LQ_GRID || src.y < 0 || src.y >= LQ_GRID) {
        return lq_eq_phase(c, bed_c);
    }
    return textureLoad(phase_in, src, 0);
}

// Bilinear phase fetch in continuous grid coordinates for semi-Lagrangian foam advection.
fn lq_sample_phase_bilerp(pos: vec2<f32>, c: vec2<i32>, bed_c: vec4<f32>) -> vec4<f32> {
    if (u.shift.z != 0) {
        return lq_eq_phase(c, bed_c);
    }
    let p = pos + vec2<f32>(u.shift.xy);
    if (p.x < 0.0 || p.x > f32(LQ_GRID - 1) || p.y < 0.0 || p.y > f32(LQ_GRID - 1)) {
        return lq_eq_phase(c, bed_c);
    }
    let f0 = floor(p);
    let fr = clamp(p - f0, vec2<f32>(0.0), vec2<f32>(1.0));
    let i0 = vec2<i32>(f0);
    let c00 = clamp(i0, vec2<i32>(0), vec2<i32>(LQ_GRID - 1));
    let c10 = clamp(i0 + vec2<i32>(1, 0), vec2<i32>(0), vec2<i32>(LQ_GRID - 1));
    let c01 = clamp(i0 + vec2<i32>(0, 1), vec2<i32>(0), vec2<i32>(LQ_GRID - 1));
    let c11 = clamp(i0 + vec2<i32>(1, 1), vec2<i32>(0), vec2<i32>(LQ_GRID - 1));
    let v00 = textureLoad(phase_in, c00, 0);
    let v10 = textureLoad(phase_in, c10, 0);
    let v01 = textureLoad(phase_in, c01, 0);
    let v11 = textureLoad(phase_in, c11, 0);
    return mix(mix(v00, v10, fr.x), mix(v01, v11, fr.x), fr.y);
}

// ---- 2nd-order MUSCL (minmod) + Audusse (2004) Hydrostatic Reconstruction ----

struct LqCell1D {
    h: f32,
    b: f32,
    eta: f32,
    un: f32,
    ut: f32,
    wet_ok: bool,
};

struct LqRecon {
    eta_m: f32,
    b_m: f32,
    un_m: f32,
    ut_m: f32,
    eta_p: f32,
    b_p: f32,
    un_p: f32,
    ut_p: f32,
};

fn lq_make_cell1d(s: vec4<f32>, bed: vec4<f32>, sea_y: f32, along_z: bool) -> LqCell1D {
    let b = lq_eff_bed(bed);
    let h = max(0.0, (sea_y + s.x) - b);
    let un = select(s.y, s.z, along_z);
    let ut = select(s.z, s.y, along_z);
    let ok = (bed.y > -48.0) && (bed.w > 0.45) && (h > 0.008);
    return LqCell1D(h, b, b + h, un, ut, ok);
}

fn lq_reconstruct(l: LqCell1D, c: LqCell1D, r: LqCell1D) -> LqRecon {
    var out = LqRecon(c.eta, c.b, c.un, c.ut, c.eta, c.b, c.un, c.ut);
    if (!(l.wet_ok && c.wet_ok && r.wet_ok)) {
        return out;
    }
    // Drop cleanly to 1st-order Audusse across vertical seawalls / steep ledges
    if (abs(r.b - c.b) > 0.65 || abs(c.b - l.b) > 0.65) {
        return out;
    }
    let s_eta = lq_minmod(r.eta - c.eta, c.eta - l.eta);
    let s_b = lq_minmod(r.b - c.b, c.b - l.b);
    let s_un = lq_minmod(r.un - c.un, c.un - l.un);
    let s_ut = lq_minmod(r.ut - c.ut, c.ut - l.ut);
    let em = c.eta - 0.5 * s_eta;
    let ep = c.eta + 0.5 * s_eta;
    let bm = c.b - 0.5 * s_b;
    let bp = c.b + 0.5 * s_b;
    if (em - bm < 0.002 || ep - bp < 0.002) {
        return out;
    }
    out.eta_m = em;
    out.b_m = bm;
    out.un_m = c.un - 0.5 * s_un;
    out.ut_m = c.ut - 0.5 * s_ut;
    out.eta_p = ep;
    out.b_p = bp;
    out.un_p = c.un + 0.5 * s_un;
    out.ut_p = c.ut + 0.5 * s_ut;
    return out;
}

// Local Lax-Friedrichs / Rusanov flux with true shallow-water wave speed `sqrt(g * h)`.
// Returns vec3(F_h, F_hu_normal, F_hv_tang).
fn lq_rusanov(hc: f32, u_cn: f32, u_ct: f32, hn: f32, u_nn: f32, u_nt: f32) -> vec3<f32> {
    let cc = sqrt(LQ_G * hc);
    let cn = sqrt(LQ_G * hn);
    let smax = max(abs(u_cn) + cc, abs(u_nn) + cn);
    let fh = 0.5 * (hc * u_cn + hn * u_nn) - 0.5 * smax * (hn - hc);
    let fhu = 0.5 * (hc * u_cn * u_cn + 0.5 * LQ_G * hc * hc + hn * u_nn * u_nn + 0.5 * LQ_G * hn * hn)
        - 0.5 * smax * (hn * u_nn - hc * u_cn);
    let fhv = 0.5 * (hc * u_cn * u_ct + hn * u_nn * u_nt) - 0.5 * smax * (hn * u_nt - hc * u_ct);
    return vec3<f32>(fh, fhu, fhv);
}

// ---- Inland 2nd-order MUSCL Linear-Riemann Wave Solver with Solid-Wall Reflection ----

struct LqInland1D {
    h: f32,
    un: f32,
    solid: bool,
};

struct LqInlandRecon {
    h_m: f32,
    un_m: f32,
    h_p: f32,
    un_p: f32,
};

fn lq_inland_cell(s: vec4<f32>, bed: vec4<f32>, along_z: bool) -> LqInland1D {
    let solid = bed.w <= 0.0;
    let un = select(s.y, s.z, along_z);
    return LqInland1D(select(s.x, 0.0, solid), select(un, 0.0, solid), solid);
}

fn lq_inland_recon(l: LqInland1D, c: LqInland1D, r: LqInland1D) -> LqInlandRecon {
    var out = LqInlandRecon(c.h, c.un, c.h, c.un);
    if (l.solid || c.solid || r.solid) {
        return out;
    }
    let sh = lq_minmod(r.h - c.h, c.h - l.h);
    let su = lq_minmod(r.un - c.un, c.un - l.un);
    out.h_m = c.h - 0.5 * sh;
    out.h_p = c.h + 0.5 * sh;
    out.un_m = c.un - 0.5 * su;
    out.un_p = c.un + 0.5 * su;
    return out;
}

// Exact 1D linear shallow-water Riemann flux for (dh/dt + H0 * du/dx = 0, du/dt + g * dh/dx = 0).
fn lq_inland_flux(h_l: f32, u_l: f32, h_r: f32, u_r: f32, h0: f32, c0: f32) -> vec2<f32> {
    let fh = 0.5 * h0 * (u_l + u_r) - 0.5 * c0 * (h_r - h_l);
    let fu = 0.5 * LQ_G * (h_l + h_r) - 0.5 * c0 * (u_r - u_l);
    return vec2<f32>(fh, fu);
}

@compute @workgroup_size(8, 8)
fn liquid_step(@builtin(global_invocation_id) id: vec3<u32>) {
    let c = vec2<i32>(id.xy);
    if (c.x >= LQ_GRID || c.y >= LQ_GRID) {
        return;
    }
    let dt = u.time.x;
    let sim_t = u.time.y;
    let dx = u.grid.z;
    let sea_y = u.grid.w;
    let wxz = lq_world_xz(c);
    let wind_xz = u.env.xy;
    let wind_spd = min(length(wind_xz), 28.0);

    // 9-point cross stencil (c, +-1, +-2 in X and Z) for 2nd-order MUSCL reconstruction
    let bed_c = lq_bed_at(c);
    let bed_l = lq_bed_at(c + vec2<i32>(-1, 0));
    let bed_r = lq_bed_at(c + vec2<i32>(1, 0));
    let bed_l2 = lq_bed_at(c + vec2<i32>(-2, 0));
    let bed_r2 = lq_bed_at(c + vec2<i32>(2, 0));
    let bed_d = lq_bed_at(c + vec2<i32>(0, -1));
    let bed_u = lq_bed_at(c + vec2<i32>(0, 1));
    let bed_d2 = lq_bed_at(c + vec2<i32>(0, -2));
    let bed_u2 = lq_bed_at(c + vec2<i32>(0, 2));

    let s_c = lq_read_state(c, bed_c);
    let s_l = lq_read_state(c + vec2<i32>(-1, 0), bed_l);
    let s_r = lq_read_state(c + vec2<i32>(1, 0), bed_r);
    let s_l2 = lq_read_state(c + vec2<i32>(-2, 0), bed_l2);
    let s_r2 = lq_read_state(c + vec2<i32>(2, 0), bed_r2);
    let s_d = lq_read_state(c + vec2<i32>(0, -1), bed_d);
    let s_u = lq_read_state(c + vec2<i32>(0, 1), bed_u);
    let s_d2 = lq_read_state(c + vec2<i32>(0, -2), bed_d2);
    let s_u2 = lq_read_state(c + vec2<i32>(0, 2), bed_u2);
    let p_c = lq_read_phase(c, bed_c);

    let coastal = bed_c.y > -48.0;
    let imp_count = min(u32(u.env.w + 0.5), LQ_MAX_IMPULSES);

    let edge_d = f32(min(min(c.x, LQ_GRID - 1 - c.x), min(c.y, LQ_GRID - 1 - c.y)));
    let edge_sponge = 1.0 - lq_smooth(0.0, 10.0, edge_d);

    var h_new = s_c.x;
    var out_r = s_c.x;
    var u_new = s_c.yz;
    var turb_new = s_c.w;
    var phase_new = p_c;

    if (coastal) {
        let cx_l2 = lq_make_cell1d(s_l2, bed_l2, sea_y, false);
        let cx_l = lq_make_cell1d(s_l, bed_l, sea_y, false);
        let cx_c = lq_make_cell1d(s_c, bed_c, sea_y, false);
        let cx_r = lq_make_cell1d(s_r, bed_r, sea_y, false);
        let cx_r2 = lq_make_cell1d(s_r2, bed_r2, sea_y, false);

        let cz_d2 = lq_make_cell1d(s_d2, bed_d2, sea_y, true);
        let cz_d = lq_make_cell1d(s_d, bed_d, sea_y, true);
        let cz_c = lq_make_cell1d(s_c, bed_c, sea_y, true);
        let cz_u = lq_make_cell1d(s_u, bed_u, sea_y, true);
        let cz_u2 = lq_make_cell1d(s_u2, bed_u2, sea_y, true);

        let b_c = cx_c.b;
        let h0 = cx_c.h;

        // 2nd-order MUSCL reconstruction along X
        let rcx = lq_reconstruct(cx_l, cx_c, cx_r);
        let rrx = lq_reconstruct(cx_c, cx_r, cx_r2);
        let rlx = lq_reconstruct(cx_l2, cx_l, cx_c);

        let bs_r = max(rcx.b_p, rrx.b_m);
        let hc_r_star = max(0.0, rcx.eta_p - bs_r);
        let hn_r_star = max(0.0, rrx.eta_m - bs_r);
        let f_r = lq_rusanov(hc_r_star, rcx.un_p, rcx.ut_p, hn_r_star, rrx.un_m, rrx.ut_m);

        let bs_l = max(rlx.b_p, rcx.b_m);
        let hn_l_star = max(0.0, rlx.eta_p - bs_l);
        let hc_l_star = max(0.0, rcx.eta_m - bs_l);
        let f_l = lq_rusanov(hn_l_star, rlx.un_p, rlx.ut_p, hc_l_star, rcx.un_m, rcx.ut_m);

        // 2nd-order MUSCL reconstruction along Z
        let rcz = lq_reconstruct(cz_d, cz_c, cz_u);
        let ruz = lq_reconstruct(cz_c, cz_u, cz_u2);
        let rdz = lq_reconstruct(cz_d2, cz_d, cz_c);

        let bs_u = max(rcz.b_p, ruz.b_m);
        let hc_u_star = max(0.0, rcz.eta_p - bs_u);
        let hn_u_star = max(0.0, ruz.eta_m - bs_u);
        let f_u = lq_rusanov(hc_u_star, rcz.un_p, rcz.ut_p, hn_u_star, ruz.un_m, ruz.ut_m);

        let bs_d = max(rdz.b_p, rcz.b_m);
        let hn_d_star = max(0.0, rdz.eta_p - bs_d);
        let hc_d_star = max(0.0, rcz.eta_m - bs_d);
        let f_d = lq_rusanov(hn_d_star, rdz.un_p, rdz.ut_p, hc_d_star, rcz.un_m, rcz.ut_m);

        // Exact 2nd-order well-balanced Audusse (2004) bed-slope source terms
        let h_cx_p = max(0.0, rcx.eta_p - rcx.b_p);
        let h_cx_m = max(0.0, rcx.eta_m - rcx.b_m);
        let sx_src = 0.5 * LQ_G * (hc_r_star * hc_r_star - h_cx_p * h_cx_p + h_cx_m * h_cx_m - hc_l_star * hc_l_star)
            - 0.5 * LQ_G * (h_cx_p + h_cx_m) * (rcx.b_p - rcx.b_m);

        let h_cz_p = max(0.0, rcz.eta_p - rcz.b_p);
        let h_cz_m = max(0.0, rcz.eta_m - rcz.b_m);
        let sz_src = 0.5 * LQ_G * (hc_u_star * hc_u_star - h_cz_p * h_cz_p + h_cz_m * h_cz_m - hc_d_star * hc_d_star)
            - 0.5 * LQ_G * (h_cz_p + h_cz_m) * (rcz.b_p - rcz.b_m);

        let inv_dx = dt / dx;
        h_new = max(0.0, h0 - inv_dx * ((f_r.x - f_l.x) + (f_u.x - f_d.x)));
        let qx_new = h0 * s_c.y - inv_dx * ((f_r.y - f_l.y) + (f_u.z - f_d.z) - sx_src);
        let qz_new = h0 * s_c.z - inv_dx * ((f_r.z - f_l.z) + (f_u.y - f_d.y) - sz_src);

        // Kurganov-Petrova smooth desingularization near dry bed: preserve thin advancing
        // swash depth (>= 0.05 mm) so 8 ms substeps accumulate cleanly up dry beach sand.
        if (h_new < 0.00005) {
            h_new = 0.0;
            u_new = vec2<f32>(0.0);
        } else {
            let denom = h_new * h_new + 0.0005;
            u_new = vec2<f32>(qx_new, qz_new) * (h_new / denom);
            if (h_new < 0.0005) {
                u_new = u_new * (h_new / 0.0005);
            }
        }

        // Surface wind stress (quadratic air-water drag; exact 0 when wind_xz == 0)
        if (wind_spd > 0.05 && h_new > 0.015 && bed_c.w > 0.25) {
            let shelter = lq_smooth(0.25, 1.0, bed_c.w) * lq_smooth(0.015, 0.08, h_new);
            let h_eff = max(h_new, 0.18);
            u_new = u_new + wind_xz * (wind_spd * 3.8e-4 * shelter * dt / h_eff);
        }

        // Seaward short-crested crossing wave-packet forcing (consistent with `lq_eq_state` reach)
        let h_still = sea_y - b_c;
        if (h_still > 0.12 && bed_c.w > 0.3) {
            let gs = vec2<f32>(bed_r.y - bed_l.y, bed_u.y - bed_d.y);
            let gsl = length(gs);
            let shore_out = select(vec2<f32>(-1.0, 0.0), gs / gsl, gsl > 1e-4);
            let wave = lq_seaward_forcing(wxz, shore_out, h_still, sim_t);
            let reach = lq_forcing_reach(bed_c);
            let seaward_w = lq_smooth(15.0, 34.0, bed_c.y) * 0.72 * select(0.0, 1.0, u.env.z > 0.001);
            let force_w = max(edge_sponge * lq_smooth(0.12, 0.55, h_still), seaward_w);
            if (force_w > 0.001) {
                let target_h = max(0.0, sea_y + wave.x * reach - b_c);
                let target_u = wave.yz * reach * lq_smooth(0.005, 0.08, target_h);
                let relax = clamp(dt * 4.2 * force_w, 0.0, 0.85);
                h_new = mix(h_new, target_h, relax);
                u_new = mix(u_new, target_u, relax);
            }
        }

        // Dynamic interactive impulses: zero-mean annular wave + directional Kelvin wake + thin rim aeration
        let surf_y = b_c + h_new;
        for (var i = 0u; i < imp_count; i = i + 1u) {
            let imp = u.impulses[i];
            if (imp.vel_s.w <= 0.0) {
                continue;
            }
            let dy = abs(imp.pos_r.y - surf_y);
            if (dy > 1.8) {
                continue;
            }
            let d = wxz - imp.pos_r.xz;
            let rad = max(imp.pos_r.w, 0.25);
            let r2 = dot(d, d);
            if (r2 > rad * rad * 9.0) {
                continue;
            }
            let r = sqrt(r2);
            let r_n = r / rad;
            let v_fade = 1.0 - lq_smooth(0.8, 1.8, dy);
            let w_core = exp(-r_n * r_n) * v_fade;
            let dir = select(vec2<f32>(1.0, 0.0), d / r, r > 0.04);
            let spd = length(imp.vel_s.xz);
            let stomp = max(-imp.vel_s.y, 0.0);
            let str = imp.vel_s.w;
            if (h_new > 0.004) {
                // Standing foot / hull acts as a flow splitter
                let flow_in = dot(u_new, -dir);
                if (flow_in > 0.0) {
                    u_new = u_new + dir * (flow_in * w_core * 0.72);
                }
                // Directional Kelvin/V-wake push (bow lateral diversion + stern entrainment) + radial stomp
                var wake_push = dir * (0.45 * spd + 1.15 * stomp);
                if (spd > 0.12) {
                    let fwd = imp.vel_s.xz / spd;
                    let lat = vec2<f32>(-fwd.y, fwd.x);
                    let along_f = dot(d, fwd) / rad;
                    let side_f = dot(d, lat) / rad;
                    let side_sgn = select(-1.0, 1.0, side_f >= 0.0);
                    let bow_w = lq_smooth(-0.4, 0.7, along_f);
                    let stern_w = lq_smooth(0.3, -1.2, along_f);
                    wake_push = wake_push + lat * (side_sgn * spd * (0.72 * bow_w + 0.28 * stern_w)) + fwd * (spd * 0.35 * stern_w);
                }
                u_new = u_new + wake_push * (w_core * str * dt * 10.5);

                // Mass-conserving 2D zero-mean annular displacement wave (depresses core, lifts crisp ring)
                let ring = (r_n * r_n - 0.74) * exp(-r_n * r_n * 1.35) * v_fade;
                let h_gain = (0.14 * spd + 0.20 * stomp) * str * dt * 5.2;
                h_new = max(0.0, h_new + ring * h_gain);

                // Localized thin splash-rim aeration only (zero solid Gaussian blob; gated by water depth & energy)
                let rim_w = exp(-pow(r_n - 0.88, 2.0) / 0.15) * v_fade;
                let depth_gate = lq_smooth(0.06, 0.20, h_new);
                let energy = clamp(0.18 * spd + 0.34 * stomp, 0.0, 0.55);
                let turb_add = rim_w * depth_gate * energy * str * dt * 2.8;
                turb_new = min(0.85, turb_new + min(turb_add, max(0.0, 0.32 - turb_new)));
            }
        }

        // Implicit Manning-Chezy bed friction
        let spd_u = length(u_new);
        let cf = mix(0.016, 0.045, bed_c.z);
        let drag = 1.0 + dt * (cf * spd_u / pow(max(h_new, 0.02), 1.333) + 0.12);
        u_new = u_new / drag;
        let max_u = 4.5;
        let su = length(u_new);
        if (su > max_u) {
            u_new = u_new * (max_u / su);
        }
        // Porous beach infiltration ONLY on receding unsaturated supratidal swash (`b_c > sea_y`)
        // so equilibrium subtidal water preserves Lake-at-Rest and advancing uprush fronts never stall.
        if (bed_c.z > 0.25 && b_c > sea_y && h_new > 0.0 && h_new < 0.045 && h_new <= h0) {
            h_new = max(0.0, h_new - dt * 0.004 * bed_c.z);
        }

        // Turbulence / wave-breaking aeration (convergent bores + steep lips + obstacle impact)
        let div_u = ((s_r.y - s_l.y) + (s_u.z - s_d.z)) / (2.0 * dx);
        let conv = max(0.0, -div_u);
        let slope_eta = length(vec2<f32>(cx_r.eta - cx_l.eta, cz_u.eta - cz_d.eta)) / (2.0 * dx);
        let bore_break = lq_smooth(0.55, 2.4, conv) * lq_smooth(0.08, 0.24, h_new) * lq_smooth(1.4, 0.25, h_new);
        let steep_break = lq_smooth(0.20, 0.48, slope_eta) * lq_smooth(0.08, 0.30, h_new);
        let obs_splash = lq_smooth(1.4, 0.05, bed_c.w) * lq_smooth(0.25, 1.5, length(u_new)) * lq_smooth(0.01, 0.12, h_new);
        let turb_inj = clamp(bore_break * 1.15 + steep_break * 0.85 + obs_splash * 1.3, 0.0, 1.0);
        turb_new = clamp(turb_new * exp(-dt * 1.45) + turb_inj * dt * 2.6, 0.0, 1.0);

        // ---- Coupled 4-channel liquid phase memory (wet, film, foam, strand) ----
        let prev_sub = lq_smooth(0.004, 0.024, h0);
        let now_sub = lq_smooth(0.004, 0.024, h_new);
        let pore_n = lq_hash21(floor(wxz * 0.65));
        let bed_slope = length(vec2<f32>(bed_r.x - bed_l.x, bed_u.x - bed_d.x)) / (2.0 * dx);

        // R: Porous sand wetness (instant saturation on cover/splash, 15-24 s patchy drying)
        let wet_tau = mix(15.0, 24.0, pore_n);
        let wet_decayed = p_c.r * exp(-dt / wet_tau);
        let wet_new = clamp(max(wet_decayed, max(now_sub, turb_new * 0.55)), 0.0, 1.0);

        // G: Receding mirror film (3.2-6.5 s gravity drainage, faster on steeper slopes)
        let film_tau = mix(6.5, 3.2, clamp(bed_slope * 8.0, 0.0, 1.0)) * mix(0.85, 1.18, pore_n);
        let film_decayed = p_c.g * exp(-dt / film_tau);
        let film_new = clamp(max(film_decayed, now_sub), 0.0, 1.0);

        // B: Semi-Lagrangian advected foam (water current + 2.5% wind drift)
        let foam_vel = u_new + wind_xz * (0.025 * now_sub);
        let adv_pos = vec2<f32>(c) - foam_vel * (dt / dx);
        let p_adv = lq_sample_phase_bilerp(adv_pos, c, bed_c);
        let foam_tau = mix(2.8, 6.2, now_sub);
        let bore_lip = lq_smooth(0.06, 0.18, h_new) * lq_smooth(0.34, 0.10, h_new) * lq_smooth(0.55, 1.95, length(u_new));
        let thin_film_damp = mix(0.20, 1.0, lq_smooth(0.02, 0.10, h_new));
        let foam_spawn = (turb_new * 0.78 * thin_film_damp + bore_lip * 0.62) * now_sub;
        let foam_new = clamp(p_adv.b * exp(-dt / foam_tau) + foam_spawn * dt * 2.1, 0.0, 1.0);

        // A: Retreat-only strandline meniscus bubble lace (timestep-independent; deposited strictly on retreat, washed by uprush)
        let retreat_rate = max(0.0, h0 - h_new) / max(dt, 1e-4);
        let retreating_step = max(0.0, prev_sub - now_sub);
        let retreat_gate = lq_smooth(0.004, 0.05, retreat_rate);
        let meniscus_band = retreat_gate * lq_smooth(0.045, 0.008, h_new) * lq_smooth(0.001, 0.010, h_new) * lq_smooth(0.08, 0.65, length(u_new));
        let wash = 1.0 - clamp(now_sub * lq_smooth(0.03, 0.12, h_new) * dt * 5.5, 0.0, 0.9);
        let strand_add = retreating_step * max(p_c.b, 0.35) * 0.85 + meniscus_band * dt * 1.1;
        let strand_new = clamp(p_c.a * exp(-dt / 7.5) * wash + strand_add, 0.0, 1.0);

        phase_new = vec4<f32>(wet_new, film_new, foam_new, strand_new);
        out_r = select(min(b_c - 0.03, sea_y + 0.85) - sea_y, (b_c + h_new) - sea_y, h_new > 0.00005);
    } else {
        // ---- Inland liquid regime (park lakes, city lagoons, ponds, rain puddles) ----
        // Solid wall mask (`obs_sdf <= 0`: lake banks, islands, piers, curbs)
        if (bed_c.w <= 0.0) {
            textureStore(state_out, c, vec4<f32>(0.0));
            textureStore(phase_out, c, vec4<f32>(0.0));
            return;
        }

        // 2nd-order MUSCL linear-Riemann shallow-water wave solver (H0 = 0.25 m, c0 = 1.566 m/s)
        // Strictly L2-stable and checkerboard-free with exact solid-wall reflection.
        let H0 = 0.25;
        let c0 = sqrt(LQ_G * H0);
        let inv_dx = dt / dx;

        let ix_l2 = lq_inland_cell(s_l2, bed_l2, false);
        let ix_l = lq_inland_cell(s_l, bed_l, false);
        let ix_c = lq_inland_cell(s_c, bed_c, false);
        let ix_r = lq_inland_cell(s_r, bed_r, false);
        let ix_r2 = lq_inland_cell(s_r2, bed_r2, false);

        let iz_d2 = lq_inland_cell(s_d2, bed_d2, true);
        let iz_d = lq_inland_cell(s_d, bed_d, true);
        let iz_c = lq_inland_cell(s_c, bed_c, true);
        let iz_u = lq_inland_cell(s_u, bed_u, true);
        let iz_u2 = lq_inland_cell(s_u2, bed_u2, true);

        let rcx = lq_inland_recon(ix_l, ix_c, ix_r);
        let rrx = lq_inland_recon(ix_c, ix_r, ix_r2);
        let rlx = lq_inland_recon(ix_l2, ix_l, ix_c);

        // Exact Neumann height + reversed normal velocity ghost state at solid wall faces
        let hr_in = select(rrx.h_m, rcx.h_p, ix_r.solid);
        let ur_in = select(rrx.un_m, -rcx.un_p, ix_r.solid);
        let fx_r = lq_inland_flux(rcx.h_p, rcx.un_p, hr_in, ur_in, H0, c0);

        let hl_in = select(rlx.h_p, rcx.h_m, ix_l.solid);
        let ul_in = select(rlx.un_p, -rcx.un_m, ix_l.solid);
        let fx_l = lq_inland_flux(hl_in, ul_in, rcx.h_m, rcx.un_m, H0, c0);

        let rcz = lq_inland_recon(iz_d, iz_c, iz_u);
        let ruz = lq_inland_recon(iz_c, iz_u, iz_u2);
        let rdz = lq_inland_recon(iz_d2, iz_d, iz_c);

        let hu_in = select(ruz.h_m, rcz.h_p, iz_u.solid);
        let uu_in = select(ruz.un_m, -rcz.un_p, iz_u.solid);
        let fz_u = lq_inland_flux(rcz.h_p, rcz.un_p, hu_in, uu_in, H0, c0);

        let hd_in = select(rdz.h_p, rcz.h_m, iz_d.solid);
        let ud_in = select(rdz.un_p, -rcz.un_m, iz_d.solid);
        let fz_d = lq_inland_flux(hd_in, ud_in, rcz.h_m, rcz.un_m, H0, c0);

        h_new = ix_c.h - inv_dx * ((fx_r.x - fx_l.x) + (fz_u.x - fz_d.x));
        u_new = vec2<f32>(
            ix_c.un - inv_dx * (fx_r.y - fx_l.y),
            iz_c.un - inv_dx * (fz_u.y - fz_d.y),
        );

        // Gentle wind surface drift on inland water when wind is blowing
        if (wind_spd > 0.25 && bed_c.w > 0.5) {
            u_new = u_new + wind_xz * (wind_spd * 1.4e-4 * dt);
        }

        // Raindrop macro-impulses (subtle low-frequency disturbance complementing Cascade 1 micro rings)
        let rain = u.time.w;
        if (rain > 0.02 && u.shift.w == 0) {
            let bucket = floor(sim_t * 14.0);
            let r_cell = lq_hash21(vec2<f32>(c) * 0.37 + vec2<f32>(bucket * 1.73, bucket * 3.19));
            if (r_cell > 1.0 - rain * 0.0018) {
                h_new = h_new - 0.018 * rain;
                turb_new = min(0.35, turb_new + 0.14 * rain);
            }
        }

        // Dynamic interactive impulses (ducks, boats, wading shoes, tires): crisp annular ring + wake, NO milky cloud
        let gnd_y = bed_c.x;
        for (var i = 0u; i < imp_count; i = i + 1u) {
            let imp = u.impulses[i];
            if (imp.vel_s.w <= 0.0) {
                continue;
            }
            let dy = abs(imp.pos_r.y - gnd_y);
            if (dy > 2.2) {
                continue;
            }
            let d = wxz - imp.pos_r.xz;
            let rad = max(imp.pos_r.w, 0.28);
            let r2 = dot(d, d);
            if (r2 > rad * rad * 9.0) {
                continue;
            }
            let r = sqrt(r2);
            let r_n = r / rad;
            let v_fade = 1.0 - lq_smooth(1.0, 2.2, dy);
            let w_core = exp(-r_n * r_n) * v_fade;
            let dir = select(vec2<f32>(1.0, 0.0), d / r, r > 0.04);
            let spd = length(imp.vel_s.xz);
            let stomp = max(-imp.vel_s.y, 0.0);
            let str = imp.vel_s.w;

            let pulse = (0.45 * spd + 1.05 * stomp + 0.05) * str;
            // Mass-conserving zero-mean annular splash wave
            let ring = (r_n * r_n - 0.74) * exp(-r_n * r_n * 1.35) * v_fade;
            h_new = h_new + ring * pulse * dt * 0.55;

            var wake_u = dir * (pulse * 0.65);
            if (spd > 0.12) {
                let fwd = imp.vel_s.xz / spd;
                let lat = vec2<f32>(-fwd.y, fwd.x);
                let along_f = dot(d, fwd) / rad;
                let side_sgn = select(-1.0, 1.0, dot(d, lat) >= 0.0);
                let bow_w = lq_smooth(-0.4, 0.7, along_f);
                wake_u = wake_u + lat * (side_sgn * spd * 0.65 * str * bow_w) + fwd * (spd * 0.30 * str * (1.0 - bow_w));
            }
            u_new = u_new + wake_u * (w_core * dt * 7.5);

            // Thin localized splash-rim aeration (capped strictly below milky blob saturation)
            let rim_w = exp(-pow(r_n - 0.88, 2.0) / 0.14) * v_fade;
            let energy = clamp(0.14 * spd + 0.30 * stomp, 0.0, 0.42);
            let turb_add = rim_w * energy * str * dt * 2.2;
            turb_new = min(0.45, turb_new + min(turb_add, max(0.0, 0.36 - turb_new)));
        }

        // Viscous decay + smooth outer boundary sponge
        let damp = exp(-dt * (0.55 + 5.5 * edge_sponge));
        h_new = clamp(h_new * damp, -0.18, 0.18);
        u_new = clamp(u_new * damp, vec2<f32>(-2.5), vec2<f32>(2.5));
        turb_new = clamp(turb_new * exp(-dt * 2.2), 0.0, 0.55);

        // Inland phase tracks subtle wake foam + wind drift
        let adv_pos = vec2<f32>(c) - (u_new + wind_xz * 0.02) * (dt / dx);
        let p_adv = lq_sample_phase_bilerp(adv_pos, c, bed_c);
        phase_new = vec4<f32>(
            clamp(max(p_c.r * exp(-dt / 12.0), turb_new * 0.6), 0.0, 1.0),
            clamp(max(p_c.g * exp(-dt / 4.0), turb_new * 0.4), 0.0, 1.0),
            clamp(p_adv.b * exp(-dt / 3.0) + turb_new * dt * 0.85, 0.0, 0.55),
            0.0,
        );
        out_r = h_new;
    }

    textureStore(state_out, c, vec4<f32>(out_r, u_new.x, u_new.y, turb_new));
    textureStore(phase_out, c, phase_new);
}

// ============================================================================
// Cascade 1: Micro-Ripple Solver (256x256 @ 0.125 m cell = 32 m x 32 m window)
// ============================================================================
// Stores RGBA16F: R = h_micro (m), G = dh/dx, B = dh/dz, A = v_y (dh/dt, m/s).
// Symplectic Euler + 9-point isotropic Mehrstellen Laplacian -> perfectly circular
// raindrop/footstep/duck/tire rings, solid-wall reflection, zero checkerboard, and
// 1-tap hardware bilinear gradient lookup in `look_light.wgsl::lq_grad_h`.

fn lq_micro_read(c: vec2<i32>) -> vec4<f32> {
    if (u.micro_shift.z != 0) {
        return vec4<f32>(0.0);
    }
    let src = c + u.micro_shift.xy;
    if (src.x < 0 || src.x >= LQ_GRID || src.y < 0 || src.y >= LQ_GRID) {
        return vec4<f32>(0.0);
    }
    return textureLoad(micro_in, src, 0);
}

fn lq_micro_solid(wxz: vec2<f32>) -> bool {
    let bed = lq_bed_at_world(wxz);
    return bed.w <= 0.0;
}

@compute @workgroup_size(8, 8)
fn liquid_micro_step(@builtin(global_invocation_id) id: vec3<u32>) {
    let c = vec2<i32>(id.xy);
    if (c.x >= LQ_GRID || c.y >= LQ_GRID) {
        return;
    }
    let dx = u.micro_grid.z;
    let dt = u.micro_grid.w;
    let sim_t = u.time.y;
    let wxz = u.micro_grid.xy + (vec2<f32>(c) + 0.5) * dx;
    let bed_c = lq_bed_at_world(wxz);

    if (bed_c.w <= 0.0) {
        textureStore(micro_out, c, vec4<f32>(0.0));
        return;
    }

    let mc = lq_micro_read(c);
    let h_c = mc.x;
    var v_c = mc.w;

    // 9-point isotropic Laplacian with Neumann reflection against solid walls (`obs_sdf <= 0`)
    let ml = lq_micro_read(c + vec2<i32>(-1, 0));
    let mr = lq_micro_read(c + vec2<i32>(1, 0));
    let md = lq_micro_read(c + vec2<i32>(0, -1));
    let mu = lq_micro_read(c + vec2<i32>(0, 1));
    let mld = lq_micro_read(c + vec2<i32>(-1, -1));
    let mrd = lq_micro_read(c + vec2<i32>(1, -1));
    let mlu = lq_micro_read(c + vec2<i32>(-1, 1));
    let mru = lq_micro_read(c + vec2<i32>(1, 1));

    let hl = select(ml.x, h_c, lq_micro_solid(wxz + vec2<f32>(-dx, 0.0)));
    let hr = select(mr.x, h_c, lq_micro_solid(wxz + vec2<f32>(dx, 0.0)));
    let hd = select(md.x, h_c, lq_micro_solid(wxz + vec2<f32>(0.0, -dx)));
    let hu = select(mu.x, h_c, lq_micro_solid(wxz + vec2<f32>(0.0, dx)));
    let hld = select(mld.x, h_c, lq_micro_solid(wxz + vec2<f32>(-dx, -dx)));
    let hrd = select(mrd.x, h_c, lq_micro_solid(wxz + vec2<f32>(dx, -dx)));
    let hlu = select(mlu.x, h_c, lq_micro_solid(wxz + vec2<f32>(-dx, dx)));
    let hru = select(mru.x, h_c, lq_micro_solid(wxz + vec2<f32>(dx, dx)));

    let lap = (4.0 * (hl + hr + hd + hu) + (hld + hrd + hlu + hru) - 20.0 * h_c) / (6.0 * dx * dx);

    // Capillary-gravity micro-ripple speed c_m = 0.65 m/s (CFL ~ 0.043 at 60 Hz -> 16x margin)
    let c_m = 0.65;
    let edge_d = f32(min(min(c.x, LQ_GRID - 1 - c.x), min(c.y, LQ_GRID - 1 - c.y)));
    let edge_sponge = 1.0 - lq_smooth(0.0, 14.0, edge_d);

    // Symplectic Euler: update velocity first, then advance height with updated velocity
    let damp_v = exp(-dt * (1.25 + 8.5 * edge_sponge));
    let damp_h = exp(-dt * (0.45 + 6.5 * edge_sponge));
    v_c = (v_c + dt * c_m * c_m * lap) * damp_v;
    var h_new = (h_c + dt * v_c) * damp_h;

    // Crisp cm-scale raindrop ring impacts (only on substep 0 so drops fire once per frame)
    let rain = u.time.w;
    if (rain > 0.02 && u.micro_shift.w == 0) {
        let bucket = floor(sim_t * 20.0);
        let r_cell = lq_hash21(vec2<f32>(c) * 0.43 + vec2<f32>(bucket * 2.17, bucket * 4.31));
        if (r_cell > 1.0 - rain * 0.0028) {
            v_c = v_c - 0.24 * rain;
            h_new = h_new - 0.006 * rain;
        }
    }

    // Crisp near-field shoe / duck / tire / hull ripples inside the 32 m micro window
    let imp_count = min(u32(u.env.w + 0.5), LQ_MAX_IMPULSES);
    let ref_y = select(bed_c.x, max(bed_c.x, u.grid.w), bed_c.y > -48.0);
    for (var i = 0u; i < imp_count; i = i + 1u) {
        let imp = u.impulses[i];
        if (imp.vel_s.w <= 0.0) {
            continue;
        }
        let dy = abs(imp.pos_r.y - ref_y);
        if (dy > 2.2) {
            continue;
        }
        let d = wxz - imp.pos_r.xz;
        let rad = clamp(imp.pos_r.w, 0.14, 1.15);
        let r2 = dot(d, d);
        if (r2 > rad * rad * 9.0) {
            continue;
        }
        let r = sqrt(r2);
        let r_n = r / rad;
        let v_fade = 1.0 - lq_smooth(1.0, 2.2, dy);
        let spd = length(imp.vel_s.xz);
        let stomp = max(-imp.vel_s.y, 0.0);
        let str = imp.vel_s.w;
        let energy = (0.35 * spd + 0.85 * stomp + 0.04) * str;
        // Zero-mean annular velocity kick radiates crisp circular wave trains
        let ring = (r_n * r_n - 0.74) * exp(-r_n * r_n * 1.45) * v_fade;
        v_c = v_c + ring * energy * dt * 8.0;
        h_new = h_new + ring * energy * dt * 0.14;
    }

    // The micro field is a displacement about the local undisturbed film.
    // Advect it with the pan current. The open fraction removes water up to
    // the available head. Retain the normal wave update outside each pan.
    for (var i = 0; i < u.bed_mod.w; i++) {
        let pose = u.inlets[2 * i];
        let pan = u.inlets[2 * i + 1];
        let q = wxz - pose.xy;
        if (dot(q, q) > 36.0 * pan.x * pan.x) { continue; }
        let normal = vec2f(-pose.w, pose.z);
        let along = dot(q, pose.zw);
        let across = dot(q, normal);
        let reach = (1.0 - smoothstep(3.0, 5.0, abs(along) / pan.x))
            * (1.0 - smoothstep(1.0, 2.3, abs(across) / pan.y))
            * (1.0 - smoothstep(pan.y, pan.y + dx, across));
        if (reach <= 0.0) { continue; }
        // Grade drives longitudinal transport. Crossfall feeds the gutter
        // from the road side, with no source on the raised pavement.
        let offset = vec2f(along, across) / pan.xy;
        let depression = exp(-0.55 * dot(offset, offset));
        let fall = vec2f(-pan.z, pan.w / (2.0 * pan.y) * (1.0 - smoothstep(-pan.y, pan.y, across)))
            - offset * (pan.w / pan.xy) * depression;
        let drift = (pose.zw * fall.x + normal * fall.y) * sqrt(9.81 * pan.y / max(length(fall), 0.01));
        let upstream = vec2f(select(hr, hl, drift.x >= 0.0), select(hu, hd, drift.y >= 0.0));
        let courant = min(abs(drift) * dt / dx, vec2f(0.45));
        h_new += reach * dot(courant, upstream - vec2f(h_c));
        let aperture = 1.0 - smoothstep(0.65, 1.15, max(abs(offset.x), abs(offset.y)));
        // Signed wave displacement is relative to the accumulated column.
        // A newly wet street cannot supply a full gutter on its first frame.
        let film = pan.w * sqrt(rain);
        let supply = select(film, min(film, u.ocean.w), u.ocean.w >= 0.0);
        let head = max(0.0, supply + h_new);
        let outflow = min(head, dt * 0.32 * sqrt(2.0 * 9.81 * head));
        h_new -= aperture * outflow;
        v_c *= exp(-dt * 16.0 * aperture);
        break;
    }

    h_new = clamp(h_new, -0.06, 0.06);
    v_c = clamp(v_c, -1.8, 1.8);

    // Precompute smooth spatial gradient (dh/dx, dh/dz) in GB for 1-tap `lq_grad_h` reads
    let grad = clamp(vec2<f32>(hr - hl, hu - hd) / (2.0 * dx), vec2<f32>(-1.4), vec2<f32>(1.4));
    textureStore(micro_out, c, vec4<f32>(h_new, grad.x, grad.y, v_c));
}
