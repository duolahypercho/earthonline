// Project screen-space position derivatives onto the smooth shading tangent
// plane so pixel footprints and aerial mip selection stay continuous across
// 2 m terrain triangles instead of jumping in 2x2-pixel quad steps.
fn park_smooth_deriv(p: vec3<f32>, n: vec3<f32>, d: vec3<f32>) -> vec2<f32> {
    let v = normalize(frame.cam_pos.xyz - p);
    let perp = d - v * dot(d, v);
    let nv = dot(v, n);
    let denom = select(-max(-nv, 0.35), max(nv, 0.35), nv >= 0.0);
    return (perp - v * (dot(perp, n) / denom)).xz;
}

fn park_iso_footprint(p: vec3<f32>, dx: vec3<f32>, dy: vec3<f32>) -> f32 {
    let v = normalize(frame.cam_pos.xyz - p);
    let px = dx - v * dot(dx, v);
    let py = dy - v * dot(dy, v);
    return max(length(px), length(py));
}

// Value noise (x) and its analytic gradient (yz) in a single 4-corner lookup.
fn park_noise_vg(q: vec2<f32>) -> vec3<f32> {
    let cell = floor(q);
    let f = fract(q);
    let u = f * f * (3.0 - 2.0 * f);
    let du = 6.0 * f * (1.0 - f);
    let a = st_hash(cell);
    let b = st_hash(cell + vec2<f32>(1.0, 0.0));
    let c = st_hash(cell + vec2<f32>(0.0, 1.0));
    let d = st_hash(cell + vec2<f32>(1.0, 1.0));
    let val = mix(mix(a, b, u.x), mix(c, d, u.x), u.y);
    let grad = du * vec2<f32>(mix(b - a, d - c, u.y), mix(c - a, d - b, u.x));
    return vec3<f32>(val, grad);
}

fn park_perturb_normal(n: vec3<f32>, grad_xz: vec2<f32>, strength: f32) -> vec3<f32> {
    let t = clamp(grad_xz * strength, vec2<f32>(-0.55), vec2<f32>(0.55));
    return normalize(n - vec3<f32>(t.x, 0.0, t.y));
}

// Procedural micro-grain, tonal breakup, and analytic bump when optional CC0
// ground scans are not installed. Every octave is footprint-filtered.
fn park_turf_procedural(s: ptr<function, Surface>, p: vec3<f32>, n: vec3<f32>, px: f32, amount: f32, litter: f32) {
    if (amount <= 0.001) { return; }
    let q1 = vec2<f32>(p.x * 0.80 - p.z * 0.60, p.x * 0.60 + p.z * 0.80);
    let q2 = vec2<f32>(p.x * 0.52 + p.z * 0.85, -p.x * 0.85 + p.z * 0.52);
    let w1 = (1.0 - smoothstep(0.18, 0.65, px)) * amount;
    let w2 = (1.0 - smoothstep(0.038, 0.16, px)) * amount;
    let w3 = (1.0 - smoothstep(0.010, 0.044, px)) * amount;
    let w4 = (1.0 - smoothstep(0.003, 0.014, px)) * amount;
    var tint = vec3<f32>(1.0);
    var grad = vec2<f32>(0.0);
    var rough_d = 0.0;
    if (w1 > 0.0) {
        let m1 = st_noise(q1 * 1.35 + vec2<f32>(2.4, 7.1));
        let turf_patch = mix(vec3<f32>(0.91, 0.96, 0.87), vec3<f32>(1.11, 1.04, 0.88), m1);
        let leaf_patch = mix(vec3<f32>(0.86, 0.82, 0.76), vec3<f32>(1.16, 1.08, 0.92), m1);
        tint *= mix(vec3<f32>(1.0), mix(turf_patch, leaf_patch, litter), w1);
    }
    if (w2 > 0.0) {
        let g2 = park_noise_vg(q1 * 6.4 + vec2<f32>(3.7, 11.2));
        let clump = 1.0 + (g2.x - 0.5) * 0.15 * w2;
        let warm_trough = mix(vec3<f32>(1.04, 0.99, 0.91), vec3<f32>(0.97, 1.01, 0.96), smoothstep(0.25, 0.75, g2.x));
        tint *= clump * mix(vec3<f32>(1.0), warm_trough, 0.45 * w2);
        let g2_w = vec2<f32>(g2.y * 0.80 + g2.z * 0.60, -g2.y * 0.60 + g2.z * 0.80);
        grad += g2_w * (0.07 * w2);
        rough_d += (0.5 - g2.x) * 0.06 * w2;
    }
    if (w3 > 0.0) {
        let g3 = park_noise_vg(q2 * 22.0 + vec2<f32>(17.4, 6.1));
        let micro_ao = 1.0 - 0.14 * (1.0 - g3.x) * w3;
        tint *= (1.0 + (g3.x - 0.5) * 0.32 * w3) * micro_ao;
        let g3_w = vec2<f32>(g3.y * 0.52 - g3.z * 0.85, g3.y * 0.85 + g3.z * 0.52);
        grad += g3_w * (0.18 * w3);
        rough_d -= (g3.x - 0.5) * 0.05 * w3;
    }
    if (w4 > 0.0) {
        let g4 = park_noise_vg(p.xz * 54.0 + vec2<f32>(9.2, 27.5));
        tint *= 1.0 + (g4.x - 0.5) * 0.28 * w4;
        grad += g4.yz * (0.18 * w4);
    }
    (*s).albedo *= tint;
    (*s).rough = clamp((*s).rough + rough_d, 0.80, 0.98);
    if (dot(grad, grad) > 1e-6) {
        (*s).n = park_perturb_normal(n, grad, 1.0);
    }
}

fn park_asphalt_procedural(s: ptr<function, Surface>, p: vec3<f32>, n: vec3<f32>, px: f32, amount: f32) {
    if (amount <= 0.001) { return; }
    let q1 = vec2<f32>(p.x * 0.80 - p.z * 0.60, p.x * 0.60 + p.z * 0.80);
    let q2 = vec2<f32>(p.x * 0.52 + p.z * 0.85, -p.x * 0.85 + p.z * 0.52);
    let w1 = (1.0 - smoothstep(0.16, 0.65, px)) * amount;
    let w2 = (1.0 - smoothstep(0.020, 0.085, px)) * amount;
    let w3 = (1.0 - smoothstep(0.005, 0.024, px)) * amount;
    var tint = vec3<f32>(1.0);
    var grad = vec2<f32>(0.0);
    var rough_d = 0.0;
    if (w1 > 0.0) {
        let m1 = st_noise(q1 * 0.62 + vec2<f32>(5.3, 1.9));
        let m2 = st_noise(q2 * 2.1 + vec2<f32>(14.2, 8.7));
        let patch_v = (m1 - 0.5) * 0.14 + (m2 - 0.5) * 0.11;
        tint *= (1.0 + patch_v * w1) * mix(vec3<f32>(1.0), mix(vec3<f32>(0.97, 0.97, 0.99), vec3<f32>(1.03, 1.01, 0.98), m2), w1);
        rough_d += (0.5 - m1) * 0.10 * w1;
    }
    if (w2 > 0.0) {
        let g2 = park_noise_vg(q1 * 15.0 + vec2<f32>(4.1, 13.7));
        let mineral = mix(vec3<f32>(0.94, 0.95, 0.96), vec3<f32>(1.06, 1.04, 1.01), g2.x);
        tint *= mix(vec3<f32>(1.0), mineral, w2);
        let g2_w = vec2<f32>(g2.y * 0.80 + g2.z * 0.60, -g2.y * 0.60 + g2.z * 0.80);
        grad += g2_w * (0.07 * w2);
        rough_d += (0.5 - g2.x) * 0.05 * w2;
    }
    if (w3 > 0.0) {
        let g3 = park_noise_vg(q2 * 44.0 + vec2<f32>(19.3, 8.4));
        let grit = park_grit(p.xz, px, 0.022);
        tint *= 1.0 + (g3.x - 0.5) * 0.30 * w3 + grit.x * 0.38 * amount;
        let g3_w = vec2<f32>(g3.y * 0.52 - g3.z * 0.85, g3.y * 0.85 + g3.z * 0.52);
        grad += g3_w * (0.18 * w3);
        rough_d -= (g3.x - 0.5) * 0.07 * w3;
    }
    (*s).albedo *= tint;
    (*s).rough = clamp((*s).rough + rough_d, 0.72, 0.96);
    if (dot(grad, grad) > 1e-6) {
        (*s).n = park_perturb_normal(n, grad, 1.0);
    }
}

fn park_dirt_procedural(s: ptr<function, Surface>, p: vec3<f32>, n: vec3<f32>, px: f32, amount: f32) {
    if (amount <= 0.001) { return; }
    let q1 = vec2<f32>(p.x * 0.80 - p.z * 0.60, p.x * 0.60 + p.z * 0.80);
    let q2 = vec2<f32>(p.x * 0.52 + p.z * 0.85, -p.x * 0.85 + p.z * 0.52);
    let w1 = (1.0 - smoothstep(0.18, 0.75, px)) * amount;
    let w2 = (1.0 - smoothstep(0.026, 0.12, px)) * amount;
    let w3 = (1.0 - smoothstep(0.007, 0.032, px)) * amount;
    var tint = vec3<f32>(1.0);
    var grad = vec2<f32>(0.0);
    var rough_d = 0.0;
    if (w1 > 0.0) {
        let m1 = st_noise(q1 * 1.45 + vec2<f32>(6.4, 3.2));
        tint *= mix(vec3<f32>(1.0), mix(vec3<f32>(0.90, 0.87, 0.82), vec3<f32>(1.11, 1.07, 1.00), m1), w1);
        rough_d += (0.5 - m1) * 0.06 * w1;
    }
    if (w2 > 0.0) {
        let g2 = park_noise_vg(q1 * 7.2 + vec2<f32>(8.3, 2.9));
        tint *= 1.0 + (g2.x - 0.5) * 0.24 * w2;
        let g2_w = vec2<f32>(g2.y * 0.80 + g2.z * 0.60, -g2.y * 0.60 + g2.z * 0.80);
        grad += g2_w * (0.14 * w2);
        rough_d += (0.5 - g2.x) * 0.05 * w2;
    }
    if (w3 > 0.0) {
        let g3 = park_noise_vg(q2 * 28.0 + vec2<f32>(14.6, 21.1));
        let sparkle = mix(vec3<f32>(0.88, 0.85, 0.80), vec3<f32>(1.14, 1.10, 1.02), g3.x);
        tint *= mix(vec3<f32>(1.0), sparkle, w3);
        let g3_w = vec2<f32>(g3.y * 0.52 - g3.z * 0.85, g3.y * 0.85 + g3.z * 0.52);
        grad += g3_w * (0.19 * w3);
    }
    (*s).albedo *= tint;
    (*s).rough = clamp((*s).rough + rough_d, 0.84, 0.98);
    if (dot(grad, grad) > 1e-6) {
        (*s).n = park_perturb_normal(n, grad, 1.0);
    }
}

// Survey-classified park turf, meadow and forest litter. The mask is carried
// by ordinary inland terrain vertices only. Noise coordinates are game metres.
fn park_soil(s: ptr<function, Surface>, p: vec3<f32>, n: vec3<f32>, dx: vec3<f32>, dy: vec3<f32>, cover: f32) {
    let field = 0.65 * st_noise(p.xz / 17.0) + 0.35 * st_noise(p.xz / 3.8 + 5.2);
    let forest = smoothstep(0.65, 0.93, cover);
    let meadow = smoothstep(0.27, 0.57, cover) * (1.0 - forest);
    let dry = clamp(meadow * 0.65 + (field - 0.37) * 1.25 + (1.0 - n.y) * 0.4, 0.0, 1.0);
    // Mix in linear reflectance. Keep existing mapped lawn colour at the edge.
    let lawn = (*s).albedo * vec3<f32>(0.83, 0.78, 0.64);
    let grass = mix(lawn, vec3<f32>(0.19, 0.145, 0.064), dry);
    let floor = mix(vec3<f32>(0.052, 0.038, 0.021), vec3<f32>(0.088, 0.103, 0.041), smoothstep(0.36, 0.66, field));
    let mask = smoothstep(0.0, 0.23, cover);
    (*s).albedo = mix((*s).albedo, mix(grass, floor, forest) * (0.77 + 0.46 * field), mask);
    (*s).rough = 0.94;
    let near = 1.0 - smoothstep(65.0, 165.0, distance(frame.cam_pos.xyz, p));
    if (near <= 0.0) { return; }
    if (!cc0_on(CC0_RUN_GROUND)) {
        let px = max(length(park_smooth_deriv(p, n, dx)), length(park_smooth_deriv(p, n, dy)));
        park_turf_procedural(s, p, n, px, near * mask, forest);
        return;
    }
    let turf = select(CC0_L_LEAFY_GRASS, CC0_L_WITHERED_GRASS, dry > 0.58);
    let layer = select(turf, CC0_L_FOREST_FLOOR, forest > 0.5);
    let tap = cc0_ground_tap(p, dx, dy, layer, 0.27, true);
    cc0_ground_apply(s, n, tap.alb.rgb, tap.rough, tap.ao, tap.n * near * mask, near * mask);
}

// Open-ground colour is derived from the local relative vegetation index.
// A crown margin gradually changes the texture from turf to fallen leaves.
fn park_observed_soil(s: ptr<function, Surface>, p: vec3<f32>, n: vec3<f32>, dx: vec3<f32>, dy: vec3<f32>, canopy: f32) {
    let field = 0.60 * st_noise(p.xz / 5.7) + 0.40 * st_noise(p.xz / 1.3 + 4.8);
    let litter = smoothstep(0.20, 0.87, canopy + 0.48 * (field - 0.5));
    let floor = mix(vec3<f32>(0.058, 0.042, 0.026), vec3<f32>(0.083, 0.099, 0.043),
                    smoothstep(0.33, 0.69, field));
    (*s).albedo = mix((*s).albedo, floor, 0.84 * litter) * (0.82 + 0.36 * field);
    let near = 1.0 - smoothstep(65.0, 165.0, distance(frame.cam_pos.xyz,p));
    (*s).rough = 0.94;
    if (near <= 0.0) { return; }
    if (!cc0_on(CC0_RUN_GROUND)) {
        let px = max(length(park_smooth_deriv(p, n, dx)), length(park_smooth_deriv(p, n, dy)));
        park_turf_procedural(s, p, n, px, near, litter);
        return;
    }
    let green = (*s).albedo.g / max((*s).albedo.r,0.001);
    let live = smoothstep(0.84,1.44,green);
    let ground_layer = select(CC0_L_WITHERED_GRASS,CC0_L_LEAFY_GRASS,live>=0.5);
    // No extra scan in a closed stand. Two scans only where materials meet.
    let first = select(ground_layer,CC0_L_FOREST_FLOOR,litter>0.98);
    var tap = cc0_ground_tap(p,dx,dy,first,0.27,true);
    if (litter>0.02 && litter<=0.98) {
        let other=cc0_ground_tap(p,dx,dy,CC0_L_FOREST_FLOOR,0.27,true);
        tap.alb=mix(tap.alb,other.alb,litter);
        tap.n=mix(tap.n,other.n,litter);
        tap.rough=mix(tap.rough,other.rough,litter);
        tap.ao=mix(tap.ao,other.ao,litter);
    } else if (litter<=0.02 && live>0.02 && live<0.98) {
        let second=select(CC0_L_LEAFY_GRASS,CC0_L_WITHERED_GRASS,live>=0.5);
        let other=cc0_ground_tap(p,dx,dy,second,0.27,true);
        let blend=min(live,1.0-live);
        tap.alb=mix(tap.alb,other.alb,blend);
        tap.n=mix(tap.n,other.n,blend);
        tap.rough=mix(tap.rough,other.rough,blend);
        tap.ao=mix(tap.ao,other.ao,blend);
    }
    cc0_ground_apply(s,n,tap.alb.rgb,tap.rough,tap.ao,tap.n*near,near);
}

// At aerial footprints a single pixel integrates many blades and stones.
// Use the observed ground response at that footprint. A shaded forest floor
// takes its colour from the mapped cover and terrain aspect where views from
// above cannot observe the soil. Shadows still come from the scene lighting.
fn park_aerial_soil(s: ptr<function, Surface>, p: vec3<f32>, n: vec3<f32>, dx: vec3<f32>, dy: vec3<f32>, cover: f32) {
    let sdx = park_smooth_deriv(p, n, dx);
    let sdy = park_smooth_deriv(p, n, dy);
    let px = max(length(sdx), length(sdy));
    let px_iso = park_iso_footprint(p, dx, dy);
    let weight = smoothstep(0.034, 0.155, px);
    if (weight <= 0.0) { return; }
    let field = park_observation(p.xz, sdx, sdy);
    let interleave = (st_noise(vec2<f32>(p.x*0.29 + p.z*0.12, p.z*0.52 - p.x*0.21)) - 0.5)
                   * (1.0 - smoothstep(0.7, 2.3, px));
    let wood = smoothstep(0.24, 0.87, cover);
    let aspect = clamp(0.5 + 0.70*n.z - 0.45*n.x + interleave*0.18, 0.0, 1.0);
    let floor = mix(vec3<f32>(0.065,0.048,0.031), vec3<f32>(0.074,0.092,0.045), aspect);
    let background = mix(mix((*s).albedo, vec3<f32>(0.115,0.147,0.075), 0.76), floor, wood);
    let live = smoothstep(-0.06, 0.88, field.r);
    let straw = vec3<f32>(0.211,0.207,0.127);
    let soil = vec3<f32>(0.159,0.107,0.060);
    let thin = mix(straw, soil, smoothstep(0.62,0.94,field.b));
    let turf = mix(thin,vec3<f32>(0.086,0.186,0.076),live);
    let density = clamp(1.0 + (field.g-0.5)*0.69 + interleave*0.06,0.60,1.43);
    // Keep eye-level tree-shaded slopes on their local soil tint until the
    // isotropic camera footprint reaches true aerial scale.
    let bg_blend = mix((*s).albedo, background, smoothstep(0.10, 0.28, px_iso));
    (*s).albedo = mix((*s).albedo, mix(bg_blend, turf*density, smoothstep(0.02,0.88,field.a)), weight);
}

fn park_aerial_tread(s: ptr<function, Surface>, p: vec3<f32>, dx: vec3<f32>, dy: vec3<f32>, finish: i32, canopy: f32) {
    let sdx = park_smooth_deriv(p, (*s).n, dx);
    let sdy = park_smooth_deriv(p, (*s).n, dy);
    let px = max(length(sdx), length(sdy));
    let weight = smoothstep(0.034, 0.15, px);
    if (weight <= 0.0) { return; }
    let field = park_observation(p.xz, sdx, sdy);
    let grains = (st_noise(p.xz*0.31)-0.5) * (1.0-smoothstep(1.2,3.0,px));
    let minerals = (finish == 2 || finish == 3 || finish == 4);
    let deposit = mix(grains*0.37 - clamp(canopy,0.0,1.0)*0.12,(field.g-0.5)*0.78,field.a);
    (*s).albedo *= 1.0 + weight * select(0.22,1.0,minerals) * deposit;
}

// The distance is measured on the trail mesh; 1 is 48 cm inland.
// Bare grit breaks up a mown edge. Organic deposits gather at wooded edges.
// Footprint filtering removes leaf shapes smaller than the pixel.
fn park_verge(s: ptr<function, Surface>, p: vec3<f32>, dx: vec3<f32>, dy: vec3<f32>, distance: f32, canopy: f32) {
    let patches = st_noise(p.xz*2.1) * 0.67 + st_noise(p.xz*8.7)*0.33;
    let reach = (0.14 + 0.82*canopy) * smoothstep(0.20,0.78,patches);
    let deposit = 1.0 - smoothstep(0.0,max(reach,0.012),distance);
    let humus = mix(vec3<f32>(0.105,0.085,0.055),vec3<f32>(0.045,0.034,0.021),canopy);
    (*s).albedo = mix((*s).albedo,humus * (0.75+0.5*patches), deposit * (0.25+0.47*canopy));
    (*s).rough = mix((*s).rough,0.95,deposit*0.8);
    let footprint=max(length(dx.xz),length(dy.xz));
    if (canopy < 0.13 || distance > reach + 0.12 || footprint > 0.045) { return; }
    let grid=p.xz/0.092;
    let cell=floor(grid);
    let seed=st_hash(cell);
    let probability=canopy*(0.22+0.66*patches)*(1.0-smoothstep(0.0,reach+0.12,distance));
    if (seed > probability) {return;}
    let angle=6.2831853*st_hash(cell+vec2<f32>(1.3,9.7));
    let axis=vec2<f32>(cos(angle),sin(angle));
    let centre=vec2<f32>(st_hash(cell+7.1),st_hash(cell+23.4))*0.44+0.28;
    let delta=fract(grid)-centre;
    let leaf=vec2<f32>(dot(delta,axis),dot(delta,vec2<f32>(-axis.y,axis.x)));
    let length=0.16+0.17*st_hash(cell+41.0);
    let width=0.025+0.08*st_hash(cell+59.1);
    let along=leaf.x/length;
    let edge=max(abs(along)-1.0,abs(leaf.y)/width + along*along - 1.0);
    let aa=clamp(footprint/(0.092*width),0.06,1.0);
    let cover=(1.0-smoothstep(-aa,aa,edge))*(1.0-smoothstep(0.015,0.045,footprint));
    let leaf_tone=mix(vec3<f32>(0.085,0.047,0.019),vec3<f32>(0.27,0.165,0.069),st_hash(cell-3.4));
    (*s).albedo=mix((*s).albedo,leaf_tone,cover);
}

// All six restored footways and track segments are tagged asphalt in sf-city.
const PARK_CYCLE_ASPHALT: i32 = 6;
fn park_path(s: ptr<function, Surface>, p: vec3<f32>, n: vec3<f32>, dx: vec3<f32>, dy: vec3<f32>, finish: i32) {
    let age = st_noise(p.xz / 6.3 + 31.0);
    (*s).albedo = mix(vec3<f32>(0.061, 0.058, 0.053), vec3<f32>(0.111, 0.104, 0.091), age);
    if (finish == PARK_CYCLE_ASPHALT) {
        // Sun-weathered neutral asphalt on the open Polo Fields cycling oval.
        (*s).albedo = vec3<f32>(0.172, 0.170, 0.165) * mix(0.92, 1.08, age);
    }
    (*s).rough = 0.86;
    let near = 1.0 - smoothstep(65.0, 140.0, distance(frame.cam_pos.xyz, p));
    if (near <= 0.0) { return; }
    if (cc0_on(CC0_RUN_GROUND)) {
        let tap = cc0_ground_tap(p, dx, dy, CC0_L_WORN_ASPHALT, 0.11, true);
        cc0_ground_apply(s, n, tap.alb.rgb, tap.rough, tap.ao, tap.n * near, near);
    } else {
        let px = max(length(park_smooth_deriv(p, n, dx)), length(park_smooth_deriv(p, n, dy)));
        park_asphalt_procedural(s, p, n, px, near);
    }
}

// Shipped OSM finishes on the restored trail network. Vertex reflectance also
// identifies the surface when the optional scans have not been installed.
fn park_trail(s: ptr<function, Surface>, p: vec3<f32>, n: vec3<f32>, dx: vec3<f32>, dy: vec3<f32>, finish: i32) {
    if (finish == 0 || finish == PARK_CYCLE_ASPHALT) { park_path(s, p, n, dx, dy, finish); return; }
    let near = 1.0 - smoothstep(65.0, 140.0, distance(frame.cam_pos.xyz, p));
    (*s).rough = 0.89;
    if (near <= 0.0) { return; }
    if (!cc0_on(CC0_RUN_GROUND)) {
        let px = max(length(park_smooth_deriv(p, n, dx)), length(park_smooth_deriv(p, n, dy)));
        if (finish == 1 || finish == 5) {
            park_asphalt_procedural(s, p, n, px, near * 0.85);
        } else {
            park_dirt_procedural(s, p, n, px, near);
        }
        return;
    }
    let layers = array<i32, 6>(CC0_L_WORN_ASPHALT, CC0_L_CONCRETE_FLOOR_WORN_001, CC0_L_PARK_DIRT,
        CC0_L_GRAVEL_FLOOR_03, CC0_L_FOREST_FLOOR, CC0_L_PATTERNED_CONCRETE_PAVERS);
    let tap = cc0_ground_tap(p, dx, dy, layers[clamp(finish, 0, 5)], 0.17, true);
    cc0_ground_apply(s, n, tap.alb.rgb, tap.rough, tap.ao, tap.n * near, near);
}

// Slopes of three wind-driven wave bands. The footprint removes unresolved
// waves from the normal and transfers their variance into the reflection lobe.
fn park_lake(s: ptr<function, Surface>, p: vec3<f32>, dx: vec3<f32>, dy: vec3<f32>) {
    let wind = skyu.wind.xy;
    let along = select(vec2<f32>(0.8, 0.6), wind / max(length(wind), 0.001), length(wind) > 0.01);
    let side = vec2<f32>(-along.y, along.x);
    let q = vec2<f32>(dot(p.xz, along), dot(p.xz, side));
    let t = skyu.wet.w;
    let px = max(length(dx.xz), length(dy.xz));
    let wind_field = st_noise(p.xz * 0.12 + 4.3);
    let k = vec3<f32>(5.6, 14.2, 38.0);
    let visible = vec3<f32>(1.0) - smoothstep(vec3<f32>(0.8), vec3<f32>(3.14), k * px);
    // Wind ripples break into short crests as the wind varies across the lake.
    let phase_warp = vec2<f32>(st_noise(q * 0.57), st_noise(q.yx * 0.48 + 9.2)) - 0.5;
    let wave = q + 0.65 * phase_warp;
    let phase = vec3<f32>(wave.x + 0.23 * wave.y, 0.76 * wave.x - 0.65 * wave.y, 0.86 * wave.x + 0.51 * wave.y) * k;
    let slope = cos(phase + wind_field * vec3<f32>(2.2, 4.0, 1.1) - t * vec3<f32>(3.2, 5.8, 9.1)) * visible * vec3<f32>(0.041, 0.025, 0.016);
    let h = along * (slope.x + 0.76 * slope.y + 0.86 * slope.z) + side * (0.23 * slope.x - 0.65 * slope.y + 0.51 * slope.z);
    let v = h * (0.45 + 0.75 * wind_field) * clamp(0.55 + length(wind) * 0.13, 0.55, 1.45);
    (*s).n = normalize(vec3<f32>(-v.x, 1.0, -v.y));
    (*s).albedo = vec3<f32>(0.012, 0.032, 0.025);
    (*s).rough = 0.095 + 0.035 * (1.0 - visible.y);
    (*s).metal = 0.0;
    (*s).env = ENV_PARK_LAKE;
}

// Staggered, individually weathered blocks in the rustic stone bridge.
fn park_blocks(uv: vec2<f32>) -> vec2<f32> {
    let warped = uv + vec2<f32>(st_noise(uv * 4.4), st_noise(uv.yx * 3.8 + 7.1)) * 0.11;
    let row = floor(warped.y * 2.45);
    let q = vec2<f32>(warped.x * 1.53 + st_hash(vec2<f32>(row, 5.0)), warped.y * 2.45);
    let f = fract(q);
    let edge = min(min(f.x, 1.0 - f.x), min(f.y, 1.0 - f.y));
    let stone = smoothstep(0.025, 0.12, edge);
    let wear = st_noise(uv * 13.2);
    return vec2<f32>(stone * (0.031 + 0.013 * wear), mix(0.37, 0.84 + 0.32 * st_hash(floor(q)) + 0.12 * wear, stone));
}

fn park_masonry(s: ptr<function, Surface>, world: vec3<f32>, n: vec3<f32>, dpx: vec3<f32>, dpy: vec3<f32>) {
    let frame = fa_frame(n);
    let p = vec2<f32>(dot(world, frame.t), dot(world, frame.b));
    let dx = vec2<f32>(dot(dpx, frame.t), dot(dpx, frame.b));
    let dy = vec2<f32>(dot(dpy, frame.t), dot(dpy, frame.b));
    let sample = park_blocks(p);
    let amount = 1.0 - smoothstep(0.06, 0.29, max(length(dx), length(dy)));
    (*s).albedo *= mix(1.0, sample.y, amount);
    (*s).n = lm_bump(n, dpx, dpy, sample.x * amount, park_blocks(p + dx).x * amount, park_blocks(p + dy).x * amount);
    (*s).rough = 0.84;
}

// Gradient of a bicubic value-noise height band. The analytic slope stays
// continuous as a wave packet crosses a lattice boundary.
fn park_wave_gradient(q: vec2<f32>) -> vec2<f32> {
    let cell = floor(q);
    let f = fract(q);
    let u = f * f * (3.0 - 2.0 * f);
    let du = 6.0 * f * (1.0 - f);
    let a = st_hash(cell);
    let b = st_hash(cell + vec2<f32>(1.0, 0.0));
    let c = st_hash(cell + vec2<f32>(0.0, 1.0));
    let d = st_hash(cell + vec2<f32>(1.0, 1.0));
    return du * vec2<f32>(mix(b - a, d - c, u.y), mix(c - a, d - b, u.x));
}

// Gravity-capillary dispersion in fresh water, omega² = gk + (sigma/rho)k³.
// Each band has its own orientation, wavelength and group of finite crests.
fn park_wave_band(p: vec2<f32>, dir: vec2<f32>, wavelength: f32, t: f32, px: f32, offset: vec2<f32>) -> vec2<f32> {
    let across = vec2<f32>(-dir.y, dir.x);
    let k = 6.2831853 / wavelength;
    let phase_speed = sqrt(9.80665 / k + 0.0000728 * k);
    let q = vec2<f32>(dot(p, dir) - phase_speed * t, dot(p, across) * 0.53) / wavelength + offset;
    let slope = park_wave_gradient(q);
    let visible = 1.0 - smoothstep(0.20, 0.55, px / wavelength);
    return (dir * slope.x + across * (0.53 * slope.y)) * visible;
}

fn park_littoral(s: ptr<function, Surface>, world: vec3<f32>, dx: vec3<f32>, dy: vec3<f32>, bank_fraction: f32) {
    let p = world.xz;
    let wind = skyu.wind.xy;
    let along = select(vec2<f32>(0.8, 0.6), wind / max(0.001, length(wind)), length(wind) > 0.01);
    let side = vec2<f32>(-along.y, along.x);
    let t = skyu.wet.w;
    let px = max(length(dx.xz), length(dy.xz));
    let bank_m = 15.0 * bank_fraction;
    let shelter = mix(0.50, 1.0, smoothstep(0.0, 12.0, bank_m));
    let gust = 0.45 + 0.85 * st_noise(p * 0.085 - along * t * 0.045);
    let h = 0.094 * park_wave_band(p, along, 0.96, t, px, vec2<f32>(2.8, 41.4))
          + 0.067 * park_wave_band(p, 0.82*along + 0.57236*side, 0.38, t, px, vec2<f32>(12.6, 3.5))
          + 0.040 * park_wave_band(p, 0.67*along - 0.74236*side, 0.14, t, px, vec2<f32>(23.9, 5.6));
    let strength = shelter * gust * clamp(0.38 + 0.20 * length(wind), 0.38, 1.6);
    (*s).n = normalize(vec3<f32>(-h.x * strength, 1.0, -h.y * strength));
    // Bank distance is surveyed. Effective optical depth and bottom colours
    // are inferred. The transmitted bed contribution vanishes offshore.
    var bottom = mix(vec3<f32>(0.053, 0.055, 0.024), vec3<f32>(0.137, 0.106, 0.061), st_noise(p * 1.1));
    var wrack = 0.0;
    if (SF_PARK_MARGINS && bank_m<9.0) {
        let margin=park_margin_sample(p);
        let silt=st_noise(p*0.72)*0.72+st_noise(p*4.9)*0.28;
        wrack=(1.0-smoothstep(0.1,1.3+2.6*silt,margin.y))*(1.0-smoothstep(0.10,0.65,abs(world.y-margin.z)));
        let grit=park_grit(p,px,0.095);
        let bed=mix(vec3<f32>(0.039,0.031,0.021),vec3<f32>(0.112,0.084,0.047),silt);
        bottom=mix(bottom,bed*(0.85+0.35*st_noise(p*8.8)+grit.x),wrack);
    }
    let body = vec3<f32>(0.011, 0.032, 0.023);
    let cosine = max(0.0, normalize(frame.cam_pos.xyz-world).y);
    let transmitted_cosine = sqrt(1.0 - (1.0 - cosine*cosine)/(1.333*1.333));
    let transmission = exp(-min(bank_m * 0.30, 4.5) * vec3<f32>(1.65, 0.97, 1.19) / transmitted_cosine);
    (*s).albedo = mix(body, bottom, transmission);
    // Unresolved slope variance broadens the reflection without flicker.
    (*s).rough = sqrt(0.008 + strength*strength*(0.002*smoothstep(0.028,0.077,px)
                   + 0.005*smoothstep(0.076,0.209,px) + 0.009*smoothstep(0.192,0.528,px)));
    (*s).rough=mix((*s).rough,0.22,wrack);
    (*s).metal = 0.0;
    (*s).env = ENV_PARK_LAKE;
}

// Loose grains in a compacted tread. The texture footprint removes relief before
// individual pebbles become subpixel. Scattered coarse stones remain at the edge.
fn park_grit(p: vec2<f32>, px: f32, spacing: f32) -> vec2<f32> {
    let detail = 1.0-smoothstep(spacing*0.18,spacing*0.8,px);
    if (detail <= 0.0) { return vec2<f32>(0.0); }
    let grid = p/spacing;
    let cell = floor(grid);
    let centre = vec2<f32>(st_hash(cell+0.7),st_hash(cell+31.0))*0.36+0.32;
    let q = fract(grid)-centre;
    let spin = 6.2831853*st_hash(cell+5.3);
    let cs = vec2<f32>(cos(spin),sin(spin));
    let local = vec2<f32>(dot(q,cs),dot(q,vec2<f32>(-cs.y,cs.x)));
    let radius = mix(0.14,0.37,st_hash(cell+7.1));
    let d = length(local*vec2<f32>(1.0,1.56))/radius;
    let aa = clamp(px/(spacing*radius),0.07,0.65);
    let stone = (1.0-smoothstep(1.0-aa,1.0+aa,d))*detail;
    return vec2<f32>(stone*(st_hash(cell+14.7)-0.44),stone*clamp(-local.y/radius,-1.0,1.0));
}

fn park_tread(s: ptr<function, Surface>, p: vec3<f32>, n: vec3<f32>, dx: vec3<f32>, dy: vec3<f32>, finish: i32, canopy: f32, edge: f32) {
    let px=max(length(dx.xz),length(dy.xz));
    if (finish == 2 || finish == 3 || finish == 4) {
        let wear=0.70*st_noise(p.xz*0.44)+0.30*st_noise(p.xz*2.4+9.1);
        var base=mix(vec3<f32>(0.135,0.100,0.064),vec3<f32>(0.25,0.206,0.145),wear);
        if (finish == 2) { base *= vec3<f32>(0.80,0.76,0.70); }
        if (finish == 4) { base *= vec3<f32>(0.65,0.54,0.43); }
        (*s).albedo = base*(1.0-0.13*canopy);
        park_trail(s,p,n,dx,dy,finish);
        if (finish == 3) {
            let grit=park_grit(p.xz,px,0.037);
            (*s).albedo *= 1.0+1.05*grit.x+0.19*grit.y;
        }
    } else { park_trail(s,p,n,dx,dy,finish); }
    if (SF_PARK_AERIAL_GROUND) { park_aerial_tread(s,p,dx,dy,finish,canopy); }
    let grit=park_grit(p.xz+1.7,px,0.069);
    let reach=mix(0.30,0.97,st_noise(p.xz*0.86)+0.13*canopy);
    let transition=1.0-smoothstep(0.0,reach,edge + 0.13*(st_noise(p.xz*8.1)-0.5));
    let loam=mix(vec3<f32>(0.112,0.088,0.060),vec3<f32>(0.072,0.055,0.036),canopy);
    (*s).albedo=mix((*s).albedo,loam*(0.68+0.58*st_noise(p.xz*3.3)+grit.x+0.18*grit.y),transition);
    park_verge(s,p,dx,dy,edge/0.85,canopy);
}

// The cycling oval meets cut athletic turf. Keep the turf scan and asphalt
// aggregate visible through intermittent straw and dust. The aerial constrains
// the mean response; the centimetre-scale wear within its pixels is inferred.
fn park_mown_contact(s: ptr<function, Surface>, p: vec3<f32>, dx: vec3<f32>, dy: vec3<f32>, signed_edge: f32, lawn: bool) {
    let distance_to_edge = abs(signed_edge);
    if (distance_to_edge > 0.52) { return; }
    let up = vec3<f32>(0.0, 1.0, 0.0);
    let sdx = park_smooth_deriv(p, up, dx);
    let sdy = park_smooth_deriv(p, up, dy);
    let pixel = max(length(sdx), length(sdy));
    let wear = smoothstep(0.42, 0.78, st_noise(p.xz * 0.93));
    let tuft = (st_noise(p.xz * 19.0) - 0.5) * (1.0 - smoothstep(0.018, 0.09, pixel));
    let reach = select(0.045 + 0.11 * wear, 0.045 + 0.26 * wear, lawn);
    let footprint = min(0.16, pixel * 0.5);
    let cover = (1.0 - smoothstep(0.0, reach + footprint, max(0.0, distance_to_edge + 0.036 * tuft)))
              * reach / (reach + footprint);
    if (!lawn) {
        // Cancel the shallow bevel quad's geometric tilt across the seated lip
        // while preserving surface micro-bump, erasing the crease at left_top.
        let raw_face = cross(dx, dy);
        let face_len = length(raw_face);
        if (face_len > 1e-8) {
            let fn_up = raw_face * (select(-1.0, 1.0, raw_face.y >= 0.0) / face_len);
            let bevel_fix = 1.0 - smoothstep(0.42, 0.52, distance_to_edge);
            (*s).n = normalize(vec3<f32>(
                (*s).n.x - fn_up.x * bevel_fix,
                max((*s).n.y, 0.85),
                (*s).n.z - fn_up.z * bevel_fix,
            ));
        }
    }
    if (lawn) {
        // Sun-bleached blades retain their lighting, grain and contact shadows.
        let straw = (*s).albedo * vec3<f32>(1.24, 1.04, 0.86);
        let dry_soil = vec3<f32>(0.148, 0.118, 0.074) * (0.90 + 0.20 * st_noise(p.xz * 4.8));
        (*s).albedo = mix((*s).albedo, mix(straw, dry_soil, wear * 0.55), cover * (0.30 + 0.52 * wear));
    } else {
        let grains = park_grit(p.xz + 1.7, pixel, 0.037);
        let dust = vec3<f32>(0.168, 0.144, 0.104) * (1.0 + grains.x + 0.15 * grains.y);
        (*s).albedo = mix((*s).albedo, dust, cover * (0.20 + 0.48 * wear));
    }
    (*s).rough = mix((*s).rough, 0.93, cover * (0.35 + 0.65 * wear));

    // Break the straight raster edge organically without stamping bare asphalt
    // puddles out into the lawn: clipped sod and root-zone soil creep gently
    // onto the outermost rim of the pavement bevel while the lawn side keeps
    // only a narrow, dust-cushioned root margin right at the lip.
    let close = 1.0 - smoothstep(0.055, 0.18, pixel);
    if (close <= 0.0 || distance_to_edge > 0.28) { return; }
    let sod_growth = st_noise(p.xz * 2.6 + 7.5) - 0.5;
    let tuft_shape = st_noise(p.xz * 8.9 + vec2<f32>(5.7, 1.8)) - 0.5;
    let tips = (st_noise(p.xz * vec2<f32>(46.0, 68.0) + tuft_shape * 2.4) - 0.5)
             * (1.0 - smoothstep(0.009, 0.040, pixel));
    let broken_edge = signed_edge + 0.082 + 0.115 * sod_growth + 0.058 * tuft_shape + 0.034 * tips;
    let aa = 0.026 + min(pixel * 0.72, 0.075);
    let grass = smoothstep(-aa, aa, broken_edge);
    let opposite = select(
        close * grass,
        close * (1.0 - grass) * 0.35 * (1.0 - smoothstep(0.0, 0.06, max(signed_edge, 0.0))),
        lawn,
    );
    let fray = SF_PARK_TURF_FIBRES && distance_to_edge < 0.26;
    if (!fray && opposite <= 0.002) { return; }

    if (opposite > 0.002) {
        var other = *s;
        other.n = up;
        other.ao = 1.0;
        if (lawn) {
            park_path(&other, p, up, dx, dy, PARK_CYCLE_ASPHALT);
            let lip_dust = vec3<f32>(0.152, 0.128, 0.088) * (0.90 + 0.20 * st_noise(p.xz * 7.4));
            other.albedo = mix(other.albedo, lip_dust, 0.55);
        } else {
            other.albedo = mix(LM_LAWN_0, LM_LAWN_1, st_noise(p.xz * 0.23));
            park_observed_soil(&other, p, up, dx, dy, 0.0);
            if (SF_PARK_AERIAL_GROUND) {
                park_aerial_soil(&other, p, up, dx, dy, 0.0);
            }
        }
        (*s).albedo = mix((*s).albedo, other.albedo, opposite);
        (*s).n = normalize(mix((*s).n, other.n, opposite));
        (*s).rough = mix((*s).rough, other.rough, opposite);
        (*s).ao = mix((*s).ao, other.ao, opposite);
    }
    if (fray) {
        let ground_side = smoothstep(-0.08, 0.04, signed_edge);
        let width = mix(0.048, 0.082 + 0.095 * wear, ground_side);
        let locus = (1.0 - smoothstep(0.012, width + aa, abs(broken_edge))) * close;
        let obs = park_observation(p.xz, sdx, sdy);
        let stress = mix(wear, 1.0 - smoothstep(0.22, 0.82, obs.r), obs.a);
        let exposed = smoothstep(0.24, 0.72, 0.48 * wear + 0.32 * stress + 0.20 * (tuft_shape + 0.5));
        let contact = locus * exposed;
        let grains = park_grit(p.xz + 1.7, pixel, 0.037);
        let earth = vec3<f32>(0.148, 0.118, 0.077) * (0.85 + 0.23 * grains.x + 0.18 * st_noise(p.xz * 16.0));
        let luminance = vec3<f32>(0.2126, 0.7152, 0.0722);
        let brightness = mix(0.94, mix(0.88, 1.00, obs.g), obs.a);
        let local_earth = earth * brightness * dot((*s).albedo, luminance) / max(dot(earth, luminance), 0.001);
        (*s).albedo = mix((*s).albedo, local_earth, contact * (0.42 + 0.30 * ground_side));
        let straw = park_turf_fibres(p.xz, pixel) * contact;
        (*s).albedo = mix((*s).albedo, vec3<f32>(0.238, 0.202, 0.130), straw * 0.70);
        (*s).rough = mix((*s).rough, 0.93, contact * 0.65);
    }
}

fn park_grass_margin(s: ptr<function, Surface>, p: vec3<f32>, dx: vec3<f32>, dy: vec3<f32>, margin: vec4<f32>, canopy: f32) {
    let px=max(length(dx.xz),length(dy.xz));
    let shoulder=margin.x;
    if (margin.w > 0.5) {
        park_mown_contact(s,p,dx,dy,shoulder,true);
    } else if (abs(shoulder)<2.25) {
        let broken=0.65*st_noise(p.xz*1.8)+0.35*st_noise(p.xz*9.3);
        let width=0.19+0.83*broken+0.17*canopy;
        let influence=1.0-smoothstep(0.02,width,max(0.0,shoulder)+0.16*(0.50-broken));
        let grit=park_grit(p.xz+1.7,px,0.069);
        let loam=mix(vec3<f32>(0.112,0.088,0.060),vec3<f32>(0.072,0.055,0.036),canopy);
        (*s).albedo=mix((*s).albedo,loam*(0.68+0.58*st_noise(p.xz*3.3)+grit.x+0.18*grit.y),influence);
        (*s).rough=mix((*s).rough,0.90,influence);
    }
    // Elevation above the local lake limits saturation on steep banks.
    if (margin.y<6.75) {
        let wrack=0.72*st_noise(p.xz*0.72)+0.28*st_noise(p.xz*4.9);
        let fringe=(1.0-smoothstep(0.12,1.15+2.1*wrack,margin.y))*
                   (1.0-smoothstep(0.05,0.85+0.4*wrack,p.y-margin.z));
        let silt=mix(vec3<f32>(0.039,0.031,0.021),vec3<f32>(0.112,0.084,0.047),wrack);
        (*s).albedo=mix((*s).albedo,silt*(0.78+0.52*st_noise(p.xz*8.8)),fringe);
        (*s).rough=mix((*s).rough,0.43+0.22*wrack,fringe);
    }
}

// Loam in the Conservatory carpet beds. The clipped sod beside the cutting
// line exposes finer roots and drier crumbs. All grain sizes are in metres.
fn park_garden_soil(s: ptr<function, Surface>, p: vec3<f32>, dx: vec3<f32>, dy: vec3<f32>, rim: f32) {
    let px=max(length(dx.xz),length(dy.xz));
    let normal=(*s).n;
    let mottle=(*s).albedo.g;
    let distance_to_turf=0.45*rim;
    let patches=st_noise(p.xz*1.45)+0.36*st_noise(p.xz*5.7+9.3);
    let humus=mix(vec3<f32>(0.052,0.037,0.024),vec3<f32>(0.112,0.080,0.048),smoothstep(0.22,0.96,patches));
    let crumbs=park_grit(p.xz,px,0.026);
    let near=1.0-smoothstep(65.0,165.0,length(p-frame.cam_pos.xyz));
    (*s).albedo=humus*(1.0+0.40*crumbs.x);
    (*s).rough=0.94;
    (*s).metal=0.0;
    if (near>0.0 && cc0_on(CC0_RUN_GROUND)) {
        let soil=cc0_ground_tap(p,dx,dy,CC0_L_PARK_DIRT,0.0,true);
        cc0_ground_apply(s,normal,soil.alb.rgb,soil.rough,soil.ao,soil.n*near,near);
    }
    if (distance_to_turf >= 0.17) { return; }
    // Remnant grass fingers have a direction and a finite reach. At large
    // pixel sizes the fine fingers give way to their mean coverage.
    let broad=st_noise(p.xz*8.1+5.7);
    let fine=st_noise(p.xz*vec2<f32>(62.0,32.0)+broad*1.7);
    let reach=0.057+(broad-0.5)*0.094+(fine-0.5)*0.085*(1.0-smoothstep(0.008,0.048,px));
    let band=0.009+min(px,0.038);
    let turf=1.0-smoothstep(reach-band,reach+band,distance_to_turf);
    if (turf<=0.0) {return;}
    var lawn=*s;
    lawn.albedo=mix(LM_LAWN_0,LM_LAWN_1,clamp(mottle,0.0,1.0));
    lawn.n=normal;
    lawn.ao=1.0;
    // Sample the lawn's own scan, normal and roughness with its world-space
    // coordinates. A blade entering the bed keeps its registration to the turf.
    park_observed_soil(&lawn,p,normal,dx,dy,0.0);
    (*s).albedo=mix((*s).albedo,lawn.albedo,turf);
    (*s).n=normalize(mix((*s).n,lawn.n,turf));
    (*s).rough=mix((*s).rough,lawn.rough,turf);
    (*s).ao=mix((*s).ao,lawn.ao,turf);
}

// The elevated running and riding track is compacted mineral soil. Local
// metre-scale variation comes from unshadowed cells of the public survey.
// Sand grain and scattered fine aggregate are inferred below that footprint.
// The worn shoulder has a third component. Crushed blades and exposed root
// mat show through the thin grass and trap fines at individual tuft bases.
fn park_turf_fibres(p: vec2<f32>, px: f32) -> f32 {
    let q = p * 16.0;
    let cell = floor(q);
    let offset = fract(q) - vec2<f32>(0.5) - (vec2<f32>(st_hash(cell+1.3),st_hash(cell+5.8))-0.5)*0.28;
    let angle = st_hash(cell+12.7)*6.2831853;
    let axis = vec2<f32>(cos(angle),sin(angle));
    let along = dot(offset,axis);
    let across = dot(offset,vec2<f32>(-axis.y,axis.x)) + 0.31*along*along;
    let width = max(0.0,1.0-abs(along)*2.75)*(0.018+0.037*st_hash(cell+23.1));
    let aa = max(px*12.0,0.007);
    return (1.0-smoothstep(width-aa,width+aa,abs(across))) *
        (1.0-smoothstep(0.28,0.37,abs(along))) * (1.0-smoothstep(0.007,0.024,px));
}

fn park_upper_track(s: ptr<function, Surface>, p: vec3<f32>, n: vec3<f32>, dx: vec3<f32>, dy: vec3<f32>, margin: vec4<f32>) {
    let px = max(length(park_smooth_deriv(p, n, dx)), length(park_smooth_deriv(p, n, dy)));
    let edge = -margin.w;
    let disturbance = (st_noise(p.xz*3.3)-0.5)*0.23 + (st_noise(p.xz*14.7)-0.5)*0.12;
    let fine_edge = smoothstep(0.32,0.68,edge + disturbance);
    var coverage = mix(fine_edge,edge,smoothstep(0.05,0.65,px));
    if (SF_PARK_UPPER_WEAR) {
        // A survey cell with 25% soil still contains live turf. Preserve its
        // fractional mixture from above and resolve clusters at walking scale.
        let aerial_taper = smoothstep(0.08, 0.94, edge);
        coverage = mix(edge, aerial_taper, smoothstep(0.06, 0.28, px));
        if (edge > 0.002 && edge < 0.998 && px < 0.19) {
            let bend = vec2<f32>(st_noise(p.xz*1.19),st_noise(p.zx*1.43+2.7));
            let tufts = st_noise(p.xz*4.7+bend*2.3);
            let blades = st_noise(p.xz*vec2<f32>(27.0,44.0)+bend);
            let rank = clamp(0.5+(tufts-0.5)*1.31+(blades-0.5)*0.58,0.0,1.0);
            let threshold = 0.043+0.914*smoothstep(0.05,0.95,rank);
            let detail = smoothstep(threshold-0.068,threshold+0.068,edge);
            coverage = mix(coverage,detail,0.90*(1.0-smoothstep(0.032,0.19,px)));
        }
    }
    if (coverage < 0.002 && !(SF_PARK_TURF_FIBRES && edge > 0.008)) { return; }
    var soil = *s;
    let tone = 0.84 + 0.30*margin.z;
    // Warm compacted decomposed granite (buff-tan earth) on the tread, easing
    // to darker root-zone loam in partial-coverage grass wear margins so slopes
    // never show a pale grey halo.
    let macro_var = 0.62 * st_noise(p.xz * 0.22 + vec2<f32>(3.1, 7.4))
                  + 0.38 * st_noise(p.xz * 0.85 + vec2<f32>(11.2, 2.6));
    let warm_dg = mix(vec3<f32>(0.172, 0.141, 0.098), vec3<f32>(0.214, 0.181, 0.132), macro_var);
    let worn_loam = vec3<f32>(0.124, 0.100, 0.068) * (0.86 + 0.28 * macro_var);
    soil.albedo = mix(worn_loam, warm_dg * tone, smoothstep(0.18, 0.86, edge));
    soil.n = n;
    soil.ao = 1.0;
    soil.rough = 0.92;
    let near = 1.0-smoothstep(32.0,135.0,distance(frame.cam_pos.xyz,p));
    if (near > 0.0) {
        let grit = park_grit(p.xz,px,0.027);
        soil.albedo *= 1.0 + near*(grit.x*0.48+grit.y*0.08);
        if (cc0_on(CC0_RUN_GROUND)) {
            let sand = cc0_ground_tap(p,dx,dy,CC0_L_PARK_DIRT,0.13,true);
            cc0_ground_apply(&soil,n,sand.alb.rgb,sand.rough,sand.ao,sand.n*0.58*near,0.66*near);
        } else {
            park_dirt_procedural(&soil, p, n, px, near);
        }
    }
    if (SF_PARK_TURF_FIBRES && edge > 0.008 && edge < 0.995 && near > 0.0) {
        // Resolve three nested surfaces. The broad survey fraction stays
        // continuous as grass clusters break up. Only their margins carry duff.
        let mixed = 4.0*edge*(1.0-edge);
        let resolve = near*(1.0-smoothstep(0.025,0.13,px));
        let fine = st_noise(p.xz*21.0);
        let mat = resolve*mixed*(0.52+0.32*fine);
        let dry = vec3<f32>(0.148,0.114,0.068)*(0.73+0.43*fine);
        (*s).albedo = mix((*s).albedo,dry,mat*0.73);
        soil.albedo = mix(soil.albedo,dry,mat*0.60);
        coverage = mix(coverage,edge,resolve*0.41);
        let fibre = park_turf_fibres(p.xz,px)*mixed*resolve;
        let straw = vec3<f32>(0.235,0.195,0.120);
        soil.albedo = mix(soil.albedo,straw,fibre*0.81);
        (*s).albedo = mix((*s).albedo,straw,fibre*0.59);
    }
    (*s).albedo = mix((*s).albedo,soil.albedo,coverage);
    (*s).n = normalize(mix((*s).n,soil.n,coverage));
    (*s).rough = mix((*s).rough,soil.rough,coverage);
    (*s).ao = mix((*s).ao,soil.ao,coverage);
}
