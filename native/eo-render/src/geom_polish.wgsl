// Global geometry realism shaders:
//   Technique 2 (`--edge-round`, `SF_EDGE_ROUND`): Rounded-edge normal bevel & crease wear
//   Technique 3 (`--organic-warp`, `SF_ORGANIC_WARP`): Organic imperfection, glass oil-canning & slab settling
// Included via `look_wgsl` so buildings, streets, curbs, landmarks, props, vehicles, and all
// future GLB/Blender assets share the exact same physically grounded, fwidth-filtered math.

// sf:EDGE_ROUND_ALL|ORGANIC_WARP_ALL|SMOOTH_UV_ALL+
struct GeomPolishOut {
    n: vec3<f32>,
    albedo: vec3<f32>,
    rough: f32,
    ao: f32,
};

const GP_HASH_SCALE2 = vec2<f32>(123.34, 456.21);

fn gp_corner2(q: vec2<f32>) -> f32 {
    let r = q + dot(q, q + vec2<f32>(45.32, 45.32));
    return fract(r.x * r.y);
}

fn gp_hash21(p: vec2<f32>) -> f32 {
    return gp_corner2(fract(p * GP_HASH_SCALE2));
}

fn gp_corner3(q: vec3<f32>) -> f32 {
    let r = q + dot(q, q.yzx + vec3<f32>(33.33));
    return fract((r.x + r.y) * r.z);
}

// Each lattice coordinate takes only two values across the corners.
// Keep the original hash at each corner but share its per-axis inputs.
fn gp_noise2_grad(p: vec2<f32>) -> vec3<f32> {
    let i = floor(p);
    let f = fract(p);
    let u = f * f * (3.0 - 2.0 * f);
    let du = 6.0 * f * (1.0 - f);
    let lo = fract(i * GP_HASH_SCALE2);
    let hi = fract((i + vec2<f32>(1.0)) * GP_HASH_SCALE2);
    let a = gp_corner2(lo);
    let b = gp_corner2(vec2<f32>(hi.x, lo.y));
    let c = gp_corner2(vec2<f32>(lo.x, hi.y));
    let d = gp_corner2(hi);
    let ab = mix(a, b, u.x);
    let cd = mix(c, d, u.x);
    let val = mix(ab, cd, u.y);
    let dx = mix(b - a, d - c, u.y) * du.x;
    let dy = (cd - ab) * du.y;
    return vec3<f32>(val, dx, dy);
}

fn gp_noise2(p: vec2<f32>) -> f32 {
    return gp_noise2_grad(p).x;
}

fn gp_noise3_grad(p: vec3<f32>, gradient: bool) -> vec4<f32> {
    let i = floor(p);
    let f = fract(p);
    let u = f * f * (3.0 - 2.0 * f);
    let scale = vec3<f32>(0.1031, 0.1030, 0.0973);
    let lo = fract(i * scale);
    let hi = fract((i + vec3<f32>(1.0)) * scale);
    let n000 = gp_corner3(lo);
    let n100 = gp_corner3(vec3<f32>(hi.x, lo.yz));
    let n010 = gp_corner3(vec3<f32>(lo.x, hi.y, lo.z));
    let n110 = gp_corner3(vec3<f32>(hi.xy, lo.z));
    let n001 = gp_corner3(vec3<f32>(lo.xy, hi.z));
    let n101 = gp_corner3(vec3<f32>(hi.x, lo.y, hi.z));
    let n011 = gp_corner3(vec3<f32>(lo.x, hi.yz));
    let n111 = gp_corner3(hi);
    let nx00 = mix(n000, n100, u.x);
    let nx10 = mix(n010, n110, u.x);
    let nx01 = mix(n001, n101, u.x);
    let nx11 = mix(n011, n111, u.x);
    let nxy0 = mix(nx00, nx10, u.y);
    let nxy1 = mix(nx01, nx11, u.y);
    let val = mix(nxy0, nxy1, u.z);
    if (!gradient) {
        return vec4<f32>(val, 0.0, 0.0, 0.0);
    }
    let du = 6.0 * f * (1.0 - f);
    let dx = mix(mix(n100 - n000, n110 - n010, u.y), mix(n101 - n001, n111 - n011, u.y), u.z) * du.x;
    let dy = mix(nx10 - nx00, nx11 - nx01, u.z) * du.y;
    let dz = (nxy1 - nxy0) * du.z;
    return vec4<f32>(val, dx, dy, dz);
}

fn gp_noise3(p: vec3<f32>) -> f32 {
    return gp_noise3_grad(p, false).x;
}

fn gp_tangent_basis(n: vec3<f32>) -> mat2x3<f32> {
    let up = select(vec3<f32>(0.0, 1.0, 0.0), vec3<f32>(1.0, 0.0, 0.0), abs(n.y) > 0.92);
    let t = normalize(cross(up, n));
    let b = cross(n, t);
    return mat2x3<f32>(t, b);
}
// sf:end

// sf:EDGE_ROUND_ALL+
// Rounded-Edge Normal Shader: softens razor-sharp 90-deg box/corner/parapet/curb/prop
// arrises into light-catching micro-bevels with weathered edge-wear & concave corner AO.
fn geom_edge_round(
    sn: vec3<f32>,
    albedo: vec3<f32>,
    rough: f32,
    ao: f32,
    ng: vec3<f32>,
    world: vec3<f32>,
    bmin: vec3<f32>,
    bmax: vec3<f32>,
    fw: f32,
    dn_curv: f32,
    dist: f32,
    has_bounds: bool,
    is_glass: bool,
    is_water: bool,
) -> GeomPolishOut {
    var out = GeomPolishOut(sn, albedo, rough, ao);
    if (is_glass || is_water) {
        return out;
    }
    let fade = 1.0 - smoothstep(85.0, 190.0, dist);
    if (fade <= 0.005) {
        return out;
    }
    // Check screen-space crease & bounding-arris proximity BEFORE evaluating 3D chip noise so
    // ~95% of interior flat-wall/road pixels early-return with zero noise calls.
    let crease_w = smoothstep(0.020, 0.20, dn_curv) * (1.0 - smoothstep(0.35, 1.25, fw));
    let r_base = clamp(max(0.095, fw * 2.8), 0.095, 0.28);
    let r_max = r_base * 1.20;
    var ext = vec3<f32>(0.0);
    var near_bound = false;
    var dx0 = 1e6;
    var dx1 = 1e6;
    var dy0 = 1e6;
    var dy1 = 1e6;
    var dz0 = 1e6;
    var dz1 = 1e6;
    var ax = 0.0;
    var ay = 0.0;
    var az = 0.0;
    if (has_bounds) {
        ext = bmax - bmin;
        if (ext.x > 0.08 && ext.y > 0.08 && ext.z > 0.08) {
            ax = 1.0 - smoothstep(0.42, 0.78, abs(ng.x));
            ay = 1.0 - smoothstep(0.42, 0.78, abs(ng.y));
            az = 1.0 - smoothstep(0.42, 0.78, abs(ng.z));
            dx0 = max(world.x - bmin.x, 0.0);
            dx1 = max(bmax.x - world.x, 0.0);
            dy0 = max(world.y - bmin.y, 0.0);
            dy1 = max(bmax.y - world.y, 0.0);
            dz0 = max(world.z - bmin.z, 0.0);
            dz1 = max(bmax.z - world.z, 0.0);
            let lim_x = min(r_max, ext.x * 0.25);
            let lim_y1 = min(r_max * 1.25, ext.y * 0.25);
            let lim_y0 = min(r_max * 1.40, ext.y * 0.22);
            let lim_z = min(r_max, ext.z * 0.25);
            near_bound = (ax > 0.005 && (dx0 < lim_x || dx1 < lim_x))
                || (ay > 0.005 && (dy1 < lim_y1 || dy0 < lim_y0))
                || (az > 0.005 && (dz0 < lim_z || dz1 < lim_z));
        }
    }
    if (!near_bound && crease_w <= 0.005) {
        return out;
    }

    let chip_n = gp_noise3(world * 5.2 + vec3<f32>(1.7, 3.1, 2.3));
    let fine_chip = gp_noise3(world * 17.5 + vec3<f32>(4.2, 0.9, 7.1));
    let chip_k = 0.62 + 0.38 * (chip_n * 0.65 + fine_chip * 0.35);

    var bev_dir = vec3<f32>(0.0);
    var edge_w = 0.0;
    var base_concave = 0.0;
    if (near_bound) {
        let r_bev = r_base * (0.78 + 0.42 * chip_n);
        let wx0 = (1.0 - smoothstep(0.0, min(r_bev, ext.x * 0.25), dx0)) * ax;
        let wx1 = (1.0 - smoothstep(0.0, min(r_bev, ext.x * 0.25), dx1)) * ax;
        let wy1 = (1.0 - smoothstep(0.0, min(r_bev * 1.25, ext.y * 0.25), dy1)) * ay;
        let wz0 = (1.0 - smoothstep(0.0, min(r_bev, ext.z * 0.25), dz0)) * az;
        let wz1 = (1.0 - smoothstep(0.0, min(r_bev, ext.z * 0.25), dz1)) * az;
        // Bottom edge against ground/ledge is a concave meeting corner, not a convex overhang.
        base_concave = (1.0 - smoothstep(0.0, min(r_bev * 1.4, ext.y * 0.22), dy0)) * ay;

        bev_dir = vec3<f32>(wx1 - wx0, wy1, wz1 - wz0);
        edge_w = clamp(max(max(wx0, wx1), max(wy1, max(wz0, wz1))), 0.0, 1.0);
    }

    // Also catch interior architectural/prop creases, steps, curb lips, window surrounds, and curved facets
    // via screen-space normal curvature `dn_curv = |dpdx(ng)| + |dpdy(ng)|`.
    let combined_edge = clamp(max(edge_w, crease_w * 0.92), 0.0, 1.0) * fade;

    if (length(bev_dir) > 1e-4) {
        // Round the sharp 90-deg arris smoothly outward toward the meeting corner bisector (~40 deg max).
        let tilt_amt = (0.86 * chip_k) * fade;
        out.n = normalize(out.n + bev_dir * tilt_amt);
    } else if (crease_w > 0.02) {
        // Soften interior geometric crease normals upward/outward to catch a crisp beveled rim highlight.
        let tb = gp_tangent_basis(out.n);
        let jx = (fine_chip - 0.5) * 0.24 * crease_w * fade;
        let jy = (0.28 + (chip_n - 0.5) * 0.20) * crease_w * fade;
        out.n = normalize(out.n + tb[0] * jx + tb[1] * jy);
    }

    if (combined_edge > 0.01) {
        // Exposed convex arrises polish slightly smoother and lighten subtly (worn stone/concrete/paint).
        let wear_k = combined_edge * chip_k;
        out.albedo = out.albedo * (1.0 + 0.24 * wear_k);
        out.rough = mix(out.rough, clamp(out.rough * 0.54, 0.16, 0.52), wear_k * 0.80);
    }
    if (base_concave > 0.01) {
        // Soft concave contact darkening where walls/blocks seat into ledges or sidewalks.
        out.ao = out.ao * (1.0 - 0.28 * base_concave * fade);
    }
    return out;
}
// sf:end

// sf:ORGANIC_WARP_ALL+
// Organic Imperfection, Glass Oil-Canning & Micro-Settling Shader:
// Breaks up ruler-straight CG planes across glass panes, stucco/masonry walls, sidewalks,
// roads, and metal props with strictly continuous, fwidth-filtered normal & tone undulation.
fn geom_organic_warp(
    sn: vec3<f32>,
    albedo: vec3<f32>,
    rough: f32,
    ao: f32,
    ng: vec3<f32>,
    world: vec3<f32>,
    fw: f32,
    dist: f32,
    is_glass: bool,
    is_street: bool,
    is_water: bool,
    seed: f32,
) -> GeomPolishOut {
    var out = GeomPolishOut(sn, albedo, rough, ao);
    if (is_water) {
        return out;
    }
    let fw_fade = (1.0 - smoothstep(0.14, 0.75, fw)) * (1.0 - smoothstep(130.0, 260.0, dist));
    if (fw_fade <= 0.005) {
        return out;
    }
    let tb = gp_tangent_basis(ng);
    let t_ax = tb[0];
    let b_ax = tb[1];

    // Use constant world-axis coordinates (never `dot(world, varying_normal_tangent)` which
    // multiplies tiny normal variations by ~2000 m world distance and creates false ripples).
    let h_coord = select(world.x, world.z, abs(ng.x) > abs(ng.z));
    let v_coord = select(world.y, world.z, abs(ng.y) > 0.70);

    if (is_glass || rough < 0.22) {
        // Architectural glass & mirror-smooth cladding "oil-canning" (subtle physical 0.5-1.1 deg
        // thermal double-glazing pane pillowing + micro installation tilt — never funhouse ripples).
        let pu = h_coord / 1.65;
        let pv = v_coord / 2.95;
        let cell = floor(vec2<f32>(pu, pv));
        let f = fract(vec2<f32>(pu, pv));
        let h1 = gp_hash21(cell + vec2<f32>(seed * 17.3, 3.7));
        let h2 = gp_hash21(cell + vec2<f32>(9.1, seed * 29.1));
        let h3 = gp_hash21(cell + vec2<f32>(21.4, 11.8));
        // Analytical gradient of sin(pi*u)*sin(pi*v) thermal pillow (zero discontinuities at mullions).
        let pi = 3.14159265;
        let su = sin(pi * f.x);
        let cu = cos(pi * f.x);
        let sv = sin(pi * f.y);
        let cv = cos(pi * f.y);
        let bow = (h1 - 0.5) * 0.024;
        let tilt_u = (h2 - 0.5) * 0.011;
        let tilt_v = (h3 - 0.5) * 0.011;
        let du = (cu * sv * bow + tilt_u) * fw_fade;
        let dv = (su * cv * bow + tilt_v) * fw_fade;
        out.n = normalize(out.n + t_ax * du + b_ax * dv);
        return out;
    }

    if (is_street && abs(ng.y) > 0.70) {
        // Sidewalk 1.50 m slab micro-heave/settling + asphalt sub-base crown undulation.
        let slab_p = world.xz / 1.50;
        let slab_id = floor(slab_p);
        let slab_f = fract(slab_p);
        let joint_soft = smoothstep(0.0, 0.09, slab_f.x) * smoothstep(1.0, 0.91, slab_f.x)
                       * smoothstep(0.0, 0.09, slab_f.y) * smoothstep(1.0, 0.91, slab_f.y);
        let shx = (gp_hash21(slab_id + vec2<f32>(5.3, 1.9)) - 0.5) * 0.042;
        let shz = (gp_hash21(slab_id + vec2<f32>(13.7, 8.1)) - 0.5) * 0.042;
        let sht = (gp_hash21(slab_id + vec2<f32>(23.1, 4.7)) - 0.5);

        let ga = gp_noise2_grad(world.xz * 0.42);
        let gb = gp_noise2_grad(world.xz * 0.16 + vec2<f32>(7.2, 3.1));
        let w0 = ga.x * 0.65 + gb.x * 0.35;
        let dw = ga.yz * (0.65 * 0.42) + gb.yz * (0.35 * 0.16);
        let gx = dw.x * 0.052 + shx * joint_soft;
        let gz = dw.y * 0.052 + shz * joint_soft;

        out.n = normalize(out.n + vec3<f32>(gx, 0.0, gz) * fw_fade);
        out.albedo = out.albedo * (1.0 + (sht * 0.060 * joint_soft + (w0 - 0.5) * 0.055) * fw_fade);
        out.rough = clamp(out.rough + ((w0 - 0.5) * 0.075 + sht * 0.045 * joint_soft) * fw_fade, 0.04, 0.99);
        return out;
    }

    // Architectural walls, stucco, brick, concrete, and stamped-metal props:
    // Hand-troweled waviness (~1.2 m) + panel/stud bow (~3.5 m) so raking sun rolls organically.
    let p_a = vec2<f32>(h_coord, v_coord) * 0.85 + vec2<f32>(seed * 11.3, seed * 7.1);
    let p_b = vec2<f32>(h_coord, v_coord) * 0.29 + vec2<f32>(4.2, 9.7);
    let ga = gp_noise2_grad(p_a);
    let gb = gp_noise2_grad(p_b);
    let f0 = ga.x * 0.55 + gb.x * 0.45;
    let df = ga.yz * (0.55 * 0.85) + gb.yz * (0.45 * 0.29);
    let du = df.x * 0.044 * fw_fade;
    let dv = df.y * 0.044 * fw_fade;

    out.n = normalize(out.n + t_ax * du + b_ax * dv);
    out.albedo = out.albedo * (1.0 + (f0 - 0.5) * 0.068 * fw_fade);
    out.rough = clamp(out.rough + (f0 - 0.5) * 0.078 * fw_fade, 0.04, 0.99);
    return out;
}
// sf:end

// sf:SMOOTH_UV_ALL+
// One plane tap of a real scanned CC0 micro-detail / material map (used by
// `geom_scanned_triplanar_detail` in `props_draw.wgsl` and `draw.wgsl`).
struct GeomScanTap {
    dn: vec2<f32>,
    dr: f32,
    ao: f32,
    h: f32,
};

// Pre-sampled height-weighted 3-axis scanned micro-detail passed into `geom_untextured_pbr`
// so `geom_polish.wgsl` stays pure math and compiles cleanly in `agents`, `far`, and `farshore`.
struct GeomScanDetail {
    dn: vec3<f32>,
    drough: f32,
    ao: f32,
    weight: f32,
};

// Output of `geom_untextured_pbr`, including metalness so dielectric rust, verdigris & grime
// properly extinguish specular metalness on oxidized bronze, steel, and cast-iron fixtures.
struct GeomUntexturedOut {
    n: vec3<f32>,
    albedo: vec3<f32>,
    rough: f32,
    metal: f32,
    ao: f32,
};

// Canonical 4-bit physical substrate IDs mirrored from `eo_assets::material_tags::SurfaceTag`.
const GP_TAG_GENERIC: u32 = 0u;
const GP_TAG_PAINTED_METAL: u32 = 1u;
const GP_TAG_BARE_METAL: u32 = 2u;
const GP_TAG_CAST_IRON: u32 = 3u;
const GP_TAG_EMISSIVE_GLASS: u32 = 4u;
const GP_TAG_FABRIC: u32 = 5u;
const GP_TAG_WOOD: u32 = 6u;
const GP_TAG_FOLIAGE: u32 = 7u;
const GP_TAG_SOIL_MULCH: u32 = 8u;
const GP_TAG_STONE_CONCRETE: u32 = 9u;
const GP_TAG_GLASS_BLOCK: u32 = 10u;
const GP_TAG_BRONZE_COPPER: u32 = 11u;
const GP_TAG_RUSTED_METAL: u32 = 12u;
const GP_TAG_BRICK: u32 = 13u;
const GP_TAG_STUCCO_PLASTER: u32 = 14u;
const GP_TAG_RUBBER_PLASTIC: u32 = 15u;

// Earth-wide Tag-Driven Scanned PBR & Substrate Weathering (`--tag-materials`, `--smooth-uv`):
// 1. Applies real scanned CC0 triplanar micro-detail (matched by substrate tag across all 8
//    `DETAIL_SOURCES` slots) blended with procedural micro-relief fallback when scans are absent.
// 2. Uses cook-time baked signed geometric curvature (`baked_curv`: `+` convex edge wear / bevel
//    highlight, `-` concave collar/groove/flute crevice AO & grime) with `dn_curv` fallback.
// 3. Dispatches physically accurate aging per substrate tag & wear tier (`0=Auto, 1=Clean, 2=Aged, 3=Rusty`):
//    - PaintedMetal / CastIron / RustedMetal: multi-tone flaky dielectric iron-oxide rust & drips
//    - BronzeCopper: warm burnished rims, dark umber tarnish & coastal green verdigris crevices
//    - BareMetal: weathered stainless/galvanized grain + restrained seam tarnish
//    - Wood: matte weathered timber grain, UV silvering & damp ground rot (zero iron rust)
//    - StoneConcrete / Brick / StuccoPlaster: rain streaks, concave joint grime, moss & efflorescence
//    - Fabric / SoilMulch / RubberPlastic: matte UV fade, scuffing & sidewalk splash (zero iron rust)
fn geom_untextured_pbr(
    sn: vec3<f32>,
    albedo: vec3<f32>,
    rough: f32,
    metal: f32,
    ao: f32,
    ng: vec3<f32>,
    world: vec3<f32>,
    local: vec3<f32>,
    fw: f32,
    dn_curv: f32,
    dist: f32,
    is_prop: bool,
    scan: GeomScanDetail,
    baked_curv: f32,
    surface_tag: u32,
    wear_tier: u32,
    has_base_scan: bool,
) -> GeomUntexturedOut {
    var out = GeomUntexturedOut(sn, albedo, rough, metal, ao);
    let dist_fade = 1.0 - smoothstep(45.0, 115.0, dist);
    if (dist_fade <= 0.005) {
        return out;
    }

    // Resolve effective substrate (legacy untextured Generic falls back to metal vs painted cast iron).
    var tag = surface_tag;
    if (tag == GP_TAG_GENERIC) {
        tag = select(GP_TAG_PAINTED_METAL, GP_TAG_BARE_METAL, metal >= 0.35);
    }
    let is_ferrous = tag == GP_TAG_PAINTED_METAL || tag == GP_TAG_CAST_IRON || tag == GP_TAG_RUSTED_METAL;
    let is_bronze = tag == GP_TAG_BRONZE_COPPER;
    let is_bare_metal = tag == GP_TAG_BARE_METAL;
    let is_metal = is_bare_metal || is_bronze;
    let is_wood = tag == GP_TAG_WOOD;
    let is_mineral = tag == GP_TAG_STONE_CONCRETE || tag == GP_TAG_BRICK || tag == GP_TAG_STUCCO_PLASTER;

    // Wear modifier scalar: 1=Clean/New (0.16x), 0=Auto outdoor (1.00x), 2=Aged (1.24x), 3=Rusty/Heavy (1.75x).
    var wear_k = 1.0;
    if (wear_tier == 1u) {
        wear_k = 0.16;
    } else if (wear_tier == 2u) {
        wear_k = 1.24;
    } else if (wear_tier == 3u) {
        wear_k = 1.75;
    }

    // Use object-local coordinates on props (locked to the asset, zero 2000 m precision drift)
    // and world coordinates on static world meshes.
    let lp = select(world, local, is_prop);
    let fine_keep = (1.0 - smoothstep(0.004, 0.024, fw)) * dist_fade;
    let med_keep = (1.0 - smoothstep(0.018, 0.095, fw)) * dist_fade;
    let mac_keep = (1.0 - smoothstep(0.09, 0.38, fw)) * dist_fade;
    let scan_w = select(clamp(scan.weight, 0.0, 1.0) * dist_fade, 0.0, has_base_scan);

    // Deterministic per-asset / per-block aging seed so nearby props age individually.
    let cell_seed = gp_hash21(floor(world.xz * select(0.12, 0.35, is_prop)));
    let inst_age = mix(0.82, 1.24, cell_seed) * wear_k;
    let seed_off = vec3<f32>(cell_seed * 19.3, cell_seed * 7.1, cell_seed * 13.7);

    // 1. Macro weathering patina + cellular corrosion noise + real scanned triplanar micro-relief
    //    (analytical 3D gradients reuse the 8 corner hashes, cutting 10 noise calls -> 3-4 calls).
    let p_fine = lp * 54.0 + vec3<f32>(1.3, 4.7, 2.9) + seed_off * 0.25;
    let p_med = lp * 16.0 + vec3<f32>(7.1, 2.3, 5.4) + seed_off * 0.50;
    let p_mac = lp * 3.8 + vec3<f32>(11.2, 6.8, 3.1) + seed_off;
    let p_rust = lp * 9.5 + vec3<f32>(3.7, 14.2, 8.9) + seed_off * 1.15;

    // A base scan already supplied the normals. Only iron corrosion and
    // bronze patina can perturb them further with the procedural gradient.
    let need_gradient = med_keep > 0.01 && (!has_base_scan || is_ferrous || is_bronze);
    let gm_v = gp_noise3_grad(p_med, need_gradient);
    let n_med = gm_v.x;
    var gf_v = vec4<f32>(n_med, 0.0, 0.0, 0.0);
    if (fine_keep > 0.01) {
        gf_v = gp_noise3_grad(p_fine, need_gradient);
    }
    let n_fine = gf_v.x;
    let n_mac = gp_noise3(p_mac);
    // Timber and mineral surfaces use the corrosion field only for
    // crevice moss, damp prop bases and chalk on upward-facing minerals.
    let sun_face = smoothstep(0.26, 0.86, ng.y);
    let can_moss = (is_mineral || is_wood) && (is_prop || baked_curv < 0.0);
    var n_rust = 0.0;
    if (is_ferrous || is_metal || can_moss || (is_mineral && sun_face > 0.0)) {
        n_rust = gp_noise3(p_rust) * 0.58 + n_med * 0.27 + n_fine * 0.15;
    }
    let patina = clamp(n_mac * 0.54 + n_med * 0.31 + n_fine * 0.15, 0.0, 1.0);

    var n_delta = vec3<f32>(0.0);
    if (!has_base_scan && scan_w > 0.005) {
        let scan_tan = scan.dn - sn * dot(scan.dn, sn);
        let scan_ns = select(select(0.74, 0.88, is_wood || is_mineral), 0.56, is_metal) * scan_w;
        n_delta = n_delta + scan_tan * scan_ns;
    }
    let proc_scale = select(1.0 - 0.72 * scan_w, 0.0, has_base_scan);
    var g_rust_tan = vec3<f32>(0.0);
    if (need_gradient) {
        let ef = 0.24;
        let g_f = gf_v.yzw * ef;
        let g_m = gm_v.yzw * ef;
        let g_raw = g_f * fine_keep + g_m * med_keep * 0.65;
        g_rust_tan = g_raw - sn * dot(g_raw, sn);
        if (proc_scale > 0.04) {
            let sf = select(0.68, 0.50, is_metal) * fine_keep * proc_scale;
            let sm = select(0.42, 0.32, is_metal) * med_keep * proc_scale;
            let g3 = g_f * sf + g_m * sm;
            n_delta = n_delta - (g3 - sn * dot(g3, sn));
        }
    }

    // 2. Vertical rain-runoff & gravity drip streaks + upward sun/salt-air chalking.
    let az = atan2(lp.z, lp.x);
    let streak_u = select(world.x * 2.8 + world.z * 2.8, az * 4.6, is_prop) + cell_seed * 9.7;
    let vert_face = 1.0 - abs(ng.y);
    let wear_cap = clamp(wear_k, 0.16, 1.45);
    var rain_streak = 0.0;
    var rust_drip = 0.0;
    if (vert_face != 0.0 && mac_keep > 0.0) {
        let streak_n = gp_noise2(vec2<f32>(streak_u, lp.y * 1.25 + 3.2)) * 0.62
                     + gp_noise2(vec2<f32>(streak_u * 2.9, lp.y * 2.8 + 7.4)) * 0.38;
        rain_streak = smoothstep(0.48, 0.84, streak_n) * vert_face * mac_keep * wear_cap;
        if (is_ferrous || is_metal) {
            let drip_fine = gp_noise2(vec2<f32>(streak_u * 2.1 + 4.3, lp.y * 0.72 + 1.9)) * 0.65
                          + gp_noise2(vec2<f32>(streak_u * 5.2 + 1.1, lp.y * 1.95 + 5.7)) * 0.35;
            rust_drip = smoothstep(0.54, 0.85, drip_fine) * smoothstep(0.32, 0.78, n_mac) * vert_face * mac_keep;
        }
    }
    let up_chalk = sun_face * (0.45 + 0.55 * patina) * mac_keep * wear_cap;

    // 3. Substrate-calibrated weathered roughness, scanned cavity pores & macro tone breakup.
    let scan_dr = scan.drough * select(0.56, 0.46, is_metal) * scan_w;
    let scan_ao = mix(1.0, clamp(scan.ao, 0.48, 1.05), 0.78 * scan_w);
    let scan_grain = 1.0 + clamp(scan.drough, -0.45, 0.45) * 0.18 * scan_w;
    let cav_hint = clamp((0.92 - scan.ao) * 1.8, 0.0, 1.0) * scan_w;
    let base_mix = select(0.88, 0.34, has_base_scan) * dist_fade;

    if (is_bronze) {
        // Aged coastal bronze / brass / copper: warm metallic sheen dulled to 0.34..0.74 with dark umber tarnish.
        let r_base = mix(0.34, 0.74, patina) + scan_dr + (n_fine - 0.5) * 0.12 * fine_keep * proc_scale + rain_streak * 0.18 + up_chalk * 0.16;
        out.rough = clamp(mix(out.rough, r_base, base_mix), 0.22, 0.94);
        out.metal = max(out.metal, 0.72);
        let tarnish = mix(0.64, 1.08, smoothstep(0.16, 0.84, patina));
        out.albedo = out.albedo * scan_grain * mix(1.0, tarnish, 0.82 * mac_keep * wear_cap) * (1.0 - 0.24 * rain_streak);
        out.ao = out.ao * scan_ao * mix(1.0, 0.84 + 0.18 * patina, 0.58 * med_keep);
    } else if (is_bare_metal) {
        // Weathered stainless, aluminum, zinc & galvanized fixtures: brushed sheen (0.26..0.62) + light tarnish.
        let r_base = mix(0.26, 0.62, patina) + scan_dr + (n_fine - 0.5) * 0.10 * fine_keep * proc_scale + rain_streak * 0.16 + up_chalk * 0.14;
        out.rough = clamp(mix(out.rough, r_base, base_mix), 0.18, 0.88);
        let tarnish = mix(0.76, 1.06, smoothstep(0.18, 0.84, patina));
        out.albedo = out.albedo * scan_grain * mix(1.0, tarnish, 0.68 * mac_keep * wear_cap) * (1.0 - 0.18 * rain_streak);
        out.ao = out.ao * scan_ao * mix(1.0, 0.86 + 0.14 * patina, 0.50 * med_keep);
    } else if (is_ferrous) {
        // Painted metal, cast iron, or rusted steel: rougher coastal matte-satin (0.46..0.88)
        // with weathered pigment fading, salt-fog chalking on shoulders, and gritty rain runs.
        let r_lo = select(0.46, 0.50, tag == GP_TAG_CAST_IRON);
        let r_hi = select(0.84, 0.88, tag == GP_TAG_CAST_IRON);
        let r_base = mix(r_lo, r_hi, patina) + scan_dr + (n_fine - 0.5) * 0.14 * fine_keep * proc_scale + up_chalk * 0.20 + rain_streak * 0.16;
        out.rough = clamp(mix(out.rough, r_base, base_mix), 0.34, 0.96);
        let tone_var = mix(0.78, 1.08, patina);
        let luma = dot(out.albedo, vec3<f32>(0.2126, 0.7152, 0.0722));
        let weathered = mix(out.albedo, vec3<f32>(luma * 1.06 + 0.03), (0.14 + up_chalk * 0.34) * mac_keep * clamp(wear_k, 0.2, 1.35));
        out.albedo = weathered * scan_grain * mix(1.0, tone_var, 0.72 * mac_keep) * (1.0 - 0.24 * rain_streak);
        out.ao = out.ao * scan_ao * mix(1.0, 0.85 + 0.16 * patina, 0.54 * med_keep);
    } else if (is_wood) {
        // Weathered outdoor timber (benches, utility poles, cedar trims): matte grain (0.68..0.94),
        // UV sun-silvering on upward surfaces & rain streaks, strictly dielectric (zero iron rust).
        out.metal = 0.0;
        let r_base = mix(0.68, 0.94, patina) + scan_dr + (n_fine - 0.5) * 0.12 * fine_keep * proc_scale + up_chalk * 0.10;
        out.rough = clamp(mix(out.rough, r_base, base_mix), 0.58, 0.97);
        let silver = vec3<f32>(0.28, 0.265, 0.245);
        let sun_bleach = up_chalk * smoothstep(0.25, 0.82, patina) * 0.42;
        let grain_tone = mix(0.76, 1.12, patina);
        out.albedo = mix(out.albedo * scan_grain * mix(1.0, grain_tone, 0.72 * mac_keep), silver, sun_bleach) * (1.0 - 0.22 * rain_streak);
        out.ao = out.ao * scan_ao * mix(1.0, 0.82 + 0.18 * patina, 0.56 * med_keep);
    } else if (is_mineral) {
        // Concrete, stone, granite, brick & stucco: matte mineral tooth (0.72..0.96),
        // rain-runoff stains & subtle salt efflorescence, strictly dielectric (zero iron rust).
        out.metal = 0.0;
        let r_base = mix(0.72, 0.96, patina) + scan_dr + (n_fine - 0.5) * 0.12 * fine_keep * proc_scale + rain_streak * 0.12;
        out.rough = clamp(mix(out.rough, r_base, base_mix), 0.62, 0.98);
        let efflor = smoothstep(0.60, 0.92, n_rust) * up_chalk * 0.24;
        let tone_var = mix(0.80, 1.10, patina);
        out.albedo = mix(out.albedo * scan_grain * mix(1.0, tone_var, 0.65 * mac_keep), vec3<f32>(0.58, 0.57, 0.54), efflor) * (1.0 - 0.26 * rain_streak);
        out.ao = out.ao * scan_ao * mix(1.0, 0.82 + 0.18 * patina, 0.55 * med_keep);
    } else {
        // Fabric, soil/mulch, rubber & plastic: strictly non-metallic, UV fade & scuffing (zero iron rust).
        out.metal = 0.0;
        let r_lo = select(0.46, 0.84, tag == GP_TAG_FABRIC || tag == GP_TAG_SOIL_MULCH);
        let r_hi = select(0.82, 0.97, tag == GP_TAG_FABRIC || tag == GP_TAG_SOIL_MULCH);
        let r_base = mix(r_lo, r_hi, patina) + scan_dr + up_chalk * 0.12;
        out.rough = clamp(mix(out.rough, r_base, base_mix), 0.36, 0.98);
        let luma = dot(out.albedo, vec3<f32>(0.2126, 0.7152, 0.0722));
        out.albedo = mix(out.albedo, vec3<f32>(luma * 1.04 + 0.02), up_chalk * 0.26) * scan_grain * (1.0 - 0.16 * rain_streak);
        out.ao = out.ao * scan_ao;
    }

    // 4. Cook-time baked signed geometric curvature & crevice AO (`baked_curv` primary truth;
    //    smoothly falls back to screen-space `dn_curv` on unbaked/legacy vertices where `abs(baked_curv) < 0.01`).
    let has_baked = smoothstep(0.008, 0.032, abs(baked_curv));
    let fallback_convex = smoothstep(0.025, 0.24, dn_curv) * (1.0 - has_baked) * med_keep;
    let convex = clamp(max(baked_curv, 0.0) + fallback_convex * 0.72, 0.0, 1.0) * dist_fade;
    let concave = clamp(max(-baked_curv, 0.0), 0.0, 1.0) * dist_fade;

    var edge_rust = 0.0;
    if (convex > 0.01) {
        let edge_k = convex * (0.62 + 0.38 * n_med);
        if (is_metal) {
            // Worn metallic bronze/steel rims stay slightly smoother & warmer than tarnished flats.
            out.albedo = out.albedo * (1.0 + 0.22 * edge_k);
            out.rough = clamp(out.rough - 0.15 * edge_k, 0.18, 0.86);
            edge_rust = smoothstep(0.56, 0.86, n_rust) * edge_k * 0.45;
        } else if (is_ferrous) {
            // Chipped paint along exposed beveled corners/flutes reveals dark oxidized iron & crusty rust edge.
            let wear_sig = mix(n_fine * 0.55 + n_med * 0.45, clamp(0.52 + scan.drough * 1.5, 0.0, 1.0), scan_w);
            let chip = smoothstep(0.36, 0.74, wear_sig) * edge_k * clamp(wear_k, 0.25, 1.4);
            let bare_iron = vec3<f32>(0.10, 0.095, 0.09);
            out.albedo = mix(out.albedo * (1.0 + 0.10 * edge_k), bare_iron, chip * 0.58);
            out.rough = mix(clamp(out.rough - 0.06 * edge_k, 0.34, 0.94), 0.72, chip * 0.65);
            out.metal = max(out.metal, chip * 0.30);
            edge_rust = smoothstep(0.34, 0.72, n_rust) * edge_k * 0.82;
        } else if (is_wood) {
            // Sun-worn timber corners/arrises lighten and roughen slightly.
            out.albedo = out.albedo * (1.0 + 0.16 * edge_k);
            out.rough = clamp(out.rough + 0.08 * edge_k, 0.62, 0.98);
        } else {
            // Worn mineral/fabric edges dust slightly lighter.
            out.albedo = out.albedo * (1.0 + 0.12 * edge_k);
            out.rough = clamp(out.rough + 0.06 * edge_k, 0.50, 0.98);
        }
    }
    if (concave > 0.01) {
        // Concave collar grooves, bolt seats, flute valleys & flange creases: deep crevice AO & grime.
        out.ao = out.ao * (1.0 - 0.46 * concave);
        out.rough = clamp(out.rough + 0.20 * concave, 0.24, 0.98);
        let crevice_tint = select(vec3<f32>(0.50, 0.46, 0.40), vec3<f32>(0.46, 0.42, 0.34), is_metal);
        out.albedo = out.albedo * mix(vec3<f32>(1.0), crevice_tint, concave * 0.68);
    }

    // 5. Substrate-specific physical corrosion / verdigris patina / damp moss & rot layer:
    if (is_ferrous) {
        // Photographically calibrated SF iron-oxide corrosion:
        // - `:painted-metal` (Auto wear): causal & localized (crevice/seam bleed, micro-chipped
        //   convex edges, restrained 0..28 cm damp sidewalk base rust & thin drip streaks; avoids
        //   unrealistic giant mid-panel cow-spot blobs on maintained municipal paint).
        // - `:cast-iron`, `:aged`, and `:rusted-metal` / `:rusty`: progressively fuller pitted scale.
        let is_painted_auto = tag == GP_TAG_PAINTED_METAL && wear_tier <= 1u;
        let base_cap_h = select(0.26, 0.14, is_painted_auto);
        let base_var_h = select(0.36, 0.16, is_painted_auto);
        let base_rust_h = select(0.0, base_cap_h + base_var_h * gp_noise2(vec2<f32>(az * 2.8 + cell_seed * 4.0, 6.3)) + 0.08 * n_med, is_prop);
        let base_rust = select(
            0.0,
            (1.0 - smoothstep(0.02, base_rust_h, max(local.y, 0.0))) * smoothstep(0.34, 0.76, n_rust) * dist_fade,
            is_prop && local.y >= -0.05 && local.y < 0.72,
        );
        let iron_boost = select(select(0.84, 1.0, !is_painted_auto), 1.24, tag == GP_TAG_CAST_IRON);
        let seam_rust = concave * (0.42 + 0.66 * smoothstep(0.30, 0.76, n_rust));
        let drip_w = select(0.68, 0.34, is_painted_auto);
        let patch_w = select(0.58, 0.14, is_painted_auto);
        let patch_rust = smoothstep(0.60, 0.86, n_rust * 0.82 + cav_hint * 0.28) * (0.45 + 0.55 * patina) * mac_keep;
        let corten_floor = select(0.0, 0.64 * (0.65 + 0.35 * n_rust), tag == GP_TAG_RUSTED_METAL);
        let rust_raw = clamp(
            corten_floor
                + (seam_rust * 0.92 + edge_rust * 0.74 + rust_drip * drip_w + base_rust * 0.86 + patch_rust * patch_w)
                    * inst_age
                    * iron_boost,
            0.0,
            1.0,
        );
        let rust_halo = smoothstep(0.18, 0.64, rust_raw) * dist_fade;
        let rust_core = smoothstep(0.38, 0.78, rust_raw + (n_fine - 0.5) * 0.20) * dist_fade;

        if (rust_halo > 0.005) {
            // Multi-tone linear iron oxide: dark flaky scale -> warm burnt-sienna iron rust -> stained bleed halo.
            let rust_dark = vec3<f32>(0.055, 0.019, 0.009);
            let rust_mid = vec3<f32>(0.175, 0.052, 0.015);
            let rust_ochre = vec3<f32>(0.240, 0.095, 0.028);
            var ox_col = mix(rust_dark, rust_mid, smoothstep(0.22, 0.72, n_rust));
            ox_col = mix(ox_col, rust_ochre, smoothstep(0.64, 0.92, n_med) * 0.55);
            let stained = mix(out.albedo, out.albedo * vec3<f32>(0.88, 0.66, 0.50), rust_halo * 0.52);
            out.albedo = mix(stained, ox_col, rust_core * 0.86);
            // Rust is strictly rough matte dielectric: high roughness (0.86..0.97) and near-zero metalness.
            out.rough = mix(out.rough, clamp(0.86 + 0.11 * n_fine, 0.84, 0.97), clamp(rust_halo * 0.45 + rust_core * 0.88, 0.0, 1.0));
            out.metal = out.metal * (1.0 - rust_core * 0.95);
            out.ao = out.ao * (1.0 - 0.28 * rust_core);
            n_delta = n_delta - g_rust_tan * (0.95 * rust_core);
        }
    } else if (is_bronze) {
        // Bronze / brass / copper coastal oxidation: dark umber tarnish + green verdigris in grooves & rain drips.
        let seam_pat = concave * (0.48 + 0.62 * smoothstep(0.26, 0.74, n_rust));
        let patch_pat = smoothstep(0.56, 0.86, n_rust * 0.80 + cav_hint * 0.25) * (0.45 + 0.55 * patina) * mac_keep * 0.65;
        let pat_raw = clamp((seam_pat * 1.05 + rust_drip * 0.70 + edge_rust * 0.45 + patch_pat) * inst_age, 0.0, 1.0);
        let pat_core = smoothstep(0.22, 0.72, pat_raw + (n_fine - 0.5) * 0.18) * dist_fade;
        if (pat_core > 0.005) {
            let bronze_umber = vec3<f32>(0.072, 0.042, 0.018);
            let verdigris_deep = vec3<f32>(0.055, 0.145, 0.105);
            let verdigris_pale = vec3<f32>(0.105, 0.255, 0.185);
            let verd_t = smoothstep(0.16, 0.70, concave * 0.85 + rust_drip * 0.65) * smoothstep(0.30, 0.78, patina);
            let verd_col = mix(verdigris_deep, verdigris_pale, smoothstep(0.35, 0.82, n_med));
            let pat_col = mix(bronze_umber, verd_col, clamp(verd_t * 1.15, 0.0, 0.92));
            out.albedo = mix(out.albedo, pat_col, pat_core * 0.84);
            out.rough = mix(out.rough, clamp(0.84 + 0.12 * n_fine, 0.82, 0.96), pat_core * 0.88);
            out.metal = out.metal * (1.0 - pat_core * 0.92);
            out.ao = out.ao * (1.0 - 0.22 * pat_core);
            n_delta = n_delta - g_rust_tan * (0.65 * pat_core);
        }
    } else if (is_bare_metal) {
        // Stainless / aluminum / galvanized steel: restrained oxidation blotches & fastener seam tarnish.
        let seam_ox = concave * smoothstep(0.34, 0.78, n_rust) * inst_age;
        let ox_k = smoothstep(0.22, 0.74, seam_ox + rust_drip * 0.35 * inst_age) * dist_fade;
        if (ox_k > 0.005) {
            let steel_ox = vec3<f32>(0.14, 0.095, 0.065);
            out.albedo = mix(out.albedo, steel_ox, ox_k * 0.58);
            out.rough = mix(out.rough, 0.84, ox_k * 0.76);
            out.metal = out.metal * (1.0 - ox_k * 0.72);
        }
    } else if (is_mineral || is_wood) {
        // Concrete / stone / brick / stucco / timber: damp coastal moss or dark organic rot in crevices & low zones.
        let base_damp = select(0.0, 1.0 - smoothstep(0.04, 0.55, max(local.y, 0.0)), is_prop && local.y >= -0.05);
        let moss_sig = clamp((concave * 0.82 + base_damp * 0.75) * smoothstep(0.38, 0.80, n_rust) * inst_age, 0.0, 1.0);
        let moss_k = smoothstep(0.28, 0.76, moss_sig) * dist_fade;
        if (moss_k > 0.005) {
            let damp_col = select(vec3<f32>(0.065, 0.092, 0.042), vec3<f32>(0.085, 0.072, 0.052), is_wood);
            out.albedo = mix(out.albedo, damp_col, moss_k * 0.62);
            out.rough = mix(out.rough, 0.94, moss_k * 0.80);
            out.ao = out.ao * (1.0 - 0.24 * moss_k);
        }
    }

    if (dot(n_delta, n_delta) > 1e-8) {
        let n_cand = normalize(sn + n_delta);
        out.n = select(sn, n_cand, all(n_cand == n_cand));
    }

    // 6. Street-level base grounding (sidewalk splash mud/salt dust & dark flange contact AO).
    if (is_prop && local.y >= -0.05 && local.y < 0.60) {
        let splash_h = 0.22 + 0.28 * gp_noise2(vec2<f32>(az * 2.5, 4.1)) + 0.10 * n_med;
        let splash = (1.0 - smoothstep(0.02, splash_h, max(local.y, 0.0))) * (0.58 + 0.42 * patina) * dist_fade * clamp(wear_k, 0.25, 1.35);
        let grit_col = vec3<f32>(0.18, 0.165, 0.14);
        out.albedo = mix(out.albedo, grit_col, splash * 0.58);
        out.rough = mix(out.rough, 0.93, splash * 0.86);
        out.metal = out.metal * (1.0 - splash * 0.80);
        let foot_ao = mix(0.42, 1.0, smoothstep(0.0, 0.14, max(local.y, 0.0)));
        out.ao = out.ao * mix(1.0, foot_ao, dist_fade);
    }

    return out;
}

// (`--indoor-finish`) The same surface in a room: no rain runs there, nothing rusts, bleaches or
// grows moss. Paint keeps its own colour and roughness, a little uneven as a hand lays it on (2.5 %
// each way over some 0.6 m), and a tagged substrate keeps its scan's relief.
fn geom_indoor_pbr(sn: vec3<f32>, albedo: vec3<f32>, rough: f32, metal: f32, ao: f32, world: vec3<f32>, fw: f32, dist: f32, scan: GeomScanDetail) -> GeomUntexturedOut {
    var out = GeomUntexturedOut(sn, albedo, rough, metal, ao);
    let keep = (1.0 - smoothstep(0.09, 0.38, fw)) * (1.0 - smoothstep(45.0, 115.0, dist));
    out.albedo = albedo * (1.0 + (gp_noise3(world * 1.7 + vec3<f32>(11.2, 6.8, 3.1)) - 0.5) * 0.05 * keep);
    let w = clamp(scan.weight, 0.0, 1.0) * (1.0 - smoothstep(45.0, 115.0, dist));
    if (w > 0.005) {
        let bent = normalize(sn + (scan.dn - sn * dot(scan.dn, sn)) * 0.74 * w);
        out.n = select(sn, bent, all(bent == bent));
        out.rough = clamp(rough + scan.drough * 0.28 * w, 0.18, 0.98);
        out.ao = ao * mix(1.0, clamp(scan.ao, 0.48, 1.05), 0.78 * w);
    }
    return out;
}
// sf:end
