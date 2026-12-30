// stage 4, distant trees (hlod_trees.rs), appended to draw.wgsl and the
// look's WGSL. One camera-facing card per tree (turned about the vertical),
// its canopy an ellipsoid silhouette with a lobed, world-keyed edge, its
// normal the ellipsoid's (so the sun and sky light the crown as a volume), lit
// by the city's `look_light`. Drawn from where the street props' trees end
// (faded in by the far layer's screen-door dither) to the far plane.

// Interleaved gradient noise: the screen-door dither of the far layer's cross-fades.
fn hlod_dither(p: vec2<f32>) -> f32 {
    return fract(52.9829189 * fract(dot(p, vec2<f32>(0.06711056, 0.00583715))));
}

struct FarTree {
    pos: vec3<f32>,
    height: f32,
    crown: f32,
    tint: u32,
    seed: u32,
    // the card's form (FT_FORM_MASK: 0 the round park crown, 1 cypress, 2 pine,
    // 3 blue gum), FT_BAKED with the baked Black Point canopy, and that canopy's
    // one-based model from FT_MODEL_SHIFT up (hlod_trees.rs `FarTree::species`)
    species: u32,
};

struct FtParams {
    // x near (none closer), y full (faded in), z on (2: on, with `--tree-crowns`),
    // w 0 (round 2's light and dither) or 1 + the frame's dither phase (the leaf-volume light)
    range: vec4<f32>,
};

@group(2) @binding(0) var<storage, read> ft_trees: array<FarTree>;
@group(2) @binding(1) var<uniform> ft: FtParams;
@group(2) @binding(2) var ft_canopy: texture_2d_array<f32>;

struct FtOut {
    @builtin(position) clip: vec4<f32>,
    @location(0) world: vec3<f32>,
    @location(1) uv: vec2<f32>,
    @location(2) @interpolate(flat) tint: vec3<f32>,
    @location(3) @interpolate(flat) fade: f32,
    @location(4) @interpolate(flat) seed: f32,
    @location(5) @interpolate(flat) right: vec3<f32>,
    // the baked canopy's two nearest views (layers) and their blend; x < 0 none
    @location(6) @interpolate(flat) view: vec3<f32>,
    // crown half width, height (m), form
    @location(7) @interpolate(flat) dims: vec3<f32>,
    // Surveyed trees only: sine/cosine of the measured rotation, minor / major,
    // and the relative vertical scale for the inverse-transpose normal.
    @location(8) @interpolate(flat) axes: vec4<f32>,
    // High elevation ring layer offset, interpolation and linear tint.
    @location(9) @interpolate(flat) ring: vec3<f32>,
// volume:on+
    // Stem and horizontal radius for object-space intersections.
    @location(11) stem: vec4<f32>,
// volume:end
// sf:CROWN|FAR_PALMS+
    // (`--crown-light`, `--far-palms`) the crown's half width and the tree's height (m), its species.
    @location(10) @interpolate(flat) size: vec3<f32>,
// sf:end
};

@vertex
fn far_tree_vs(@builtin(vertex_index) vi: u32, @builtin(instance_index) ii: u32) -> FtOut {
    var out: FtOut;
    out.clip = vec4<f32>(2.0, 2.0, 2.0, 1.0);
    if (ft.range.z < 0.5) {
        return out;
    }
    let t = ft_trees[ft_index(ii)];
// volume:on+
    out.stem = vec4<f32>(t.pos, max(t.crown, 0.3));
// volume:end
// ti:on+
    if ((t.species & FT_IMPOSTOR) != 0u && ft_ti.x > 0.5) {
        return out; // (`--tree-impostors`) drawn as its impostor (tree_impostors.wgsl)
    }
// ti:end
    let rel = t.pos - frame.cam_pos.xyz;
    // `--tree-crowns`: the hand-over at the props' own measure, the 3D distance to the crown.
    let crowns = ft.range.z > 1.5;
    let survey = (t.species & FT_SURVEY) != 0u;
    var d = select(length(rel.xz), length(rel), survey);
    if (crowns && !survey) {
        d = ft_crown_distance(t);
    }
// sf:FAR_PALMS-
    if (d < ft.range.x || dot(rel, look.cam_fwd.xyz) < 0.0) {
        return out;
    }
// sf:end
// sf:FAR_PALMS+
    // (`--far-palms`) a palm's card takes over where the street props' palm fades out.
    var near = ft.range.xy;
    if ((t.species & FT_FORM_MASK) == FT_PALM) {
        near = vec2<f32>(FT_PALM_NEAR_M, FT_PALM_FULL_M);
    }
    if (d < near.x || dot(rel, look.cam_fwd.xyz) < 0.0) {
        return out;
    }
// sf:end
    var k = array<vec2<f32>, 6>(vec2<f32>(-1.0, 0.0), vec2<f32>(1.0, 0.0), vec2<f32>(1.0, 1.0), vec2<f32>(-1.0, 0.0), vec2<f32>(1.0, 1.0), vec2<f32>(-1.0, 1.0));
    let c = k[vi % 6u];
    if (survey) {
        // Place the same normalized mesh under the near instance's anisotropic
        // scale. The sightline through that space selects its two neighbouring
        // azimuths and elevations. This also gives a finite footprint at nadir.
        let yaw = f32(t.seed >> 20u) * (6.283185307 / 4096.0);
        let x_axis = vec2<f32>(cos(yaw), -sin(yaw));
        let z_axis = vec2<f32>(-x_axis.y, x_axis.x);
        let ratio = max(1.0 / 1023.0, f32((t.seed >> 10u) & 1023u) / 1023.0);
        let scale = vec3<f32>(t.crown, 0.5 * t.height, t.crown * ratio);
        let bend=select(0.0,f32(t.seed & 1023u)*(1.02/1023.0)-0.51,SF_PARK_MARGINS);
        let shift=0.5*bend*scale.x*x_axis;
        let centre = t.pos + vec3<f32>(shift.x, scale.y, shift.y);
        let eye = frame.cam_pos.xyz - centre;
        let v=vec3<f32>(dot(eye.xz,x_axis),eye.y,dot(eye.xz,z_axis))/scale;
        let sight=normalize(vec3<f32>((v.x-0.5*bend*v.y)/(1.0-abs(bend)),v.y,v.z));
        let az = atan2(sight.z, sight.x + 1e-8);
        let right = vec3<f32>(-sin(az), 0.0, cos(az));
        let up = normalize(cross(right, sight));
        let billboard=right*c.x+up*((2.0*c.y-1.0)*(length(sight.xz)+abs(sight.y)));
        let local=vec3<f32>((1.0-abs(bend))*billboard.x+0.5*bend*billboard.y,billboard.yz)*scale;
        out.seed=bend;
        let planar = local.x * x_axis + local.z * z_axis;
        let world = centre + vec3<f32>(planar.x, local.y, planar.y);
        let sp = t.species & FT_FORM_MASK;
        let habitat = (t.species & FT_HABITAT) != 0u;
        let views = select(FT_VIEWS, FT_VIEWS / 2u, habitat);
        let slot = select(sp - 1u, 2u * (sp - 1u) + u32((t.species & FT_FORKED) != 0u), habitat);
        let a = fract(az / 6.283185307 + 1.0) * f32(views);
        let e = clamp(asin(clamp(sight.y, 0.0, 1.0)) / 0.7853981634, 0.0, 2.0);
        let ring = min(u32(e), 1u);
        let base = FT_PARK_FIRST + (slot * 3u + ring) * views;
        out.clip = zstab_project(world, frame.view_proj, look.view_proj_rel, frame.cam_pos.xyz, frame.copy_step.z > 0.5, 7u, 0u);
        out.world = world;
        out.uv = c;
        let h0 = fract(sin(dot(t.pos.xz, vec2<f32>(12.9898, 78.233))) * 43758.5453);
        let h1 = fract(sin(dot(t.pos.xz, vec2<f32>(39.346, 11.135)) + f32(t.seed & 1023u) * 0.73) * 28461.713);
        out.tint = vec3<f32>(h0, h1, length(centre - frame.cam_pos.xyz));
        out.fade = smoothstep(ft.range.x, ft.range.y, d);
        out.right = right;
        out.dims = vec3<f32>(t.crown, t.height, f32(sp));
        out.view = vec3<f32>(f32(base + u32(a)), f32(base + (u32(a) + 1u) % views), fract(a));
        out.ring = vec3<f32>(f32(views), e - f32(ring), unpack4x8unorm(t.tint).a * 2.0);
        let model = FT_TREE_SIZE[sp - 1u];
        out.axes = vec4<f32>(x_axis, ratio, (t.height / model.x) / (t.crown / model.y));
// sf:CROWN|FAR_PALMS+
        out.size = vec3<f32>(t.crown, t.height, f32(sp));
// sf:end
        return out;
    }
    let to_cam = normalize(vec2<f32>(-rel.x, -rel.z) + vec2<f32>(1e-5, 0.0));
    let right = vec3<f32>(-to_cam.y, 0.0, to_cam.x);
    let raw_tint = unpack4x8unorm(t.tint).rgb;
    let sp0 = t.species & FT_FORM_MASK;
    let is_baked = (t.species & FT_BAKED) != 0u;
    let aaa_palm_vs = SF_AAA_DETAIL && sp0 == 0u && !is_baked && raw_tint.r > 0.29 && raw_tint.r < 0.32 && abs(raw_tint.g - 96.0 / 255.0) < 0.016 && abs(raw_tint.b - 52.0 / 255.0) < 0.016;
    var crown_w = t.crown;
    var tree_h = t.height;
    if (aaa_palm_vs) {
        // Widen Embarcadero & street palm cards to natural Canary palm frond reach when `--far-palms` is off.
        crown_w = max(t.crown, 0.44 * t.height);
    } else if (SF_AAA_DETAIL && !is_baked) {
        // Widen narrow vertical tree quads (park pines, columnar/tall street trees) and cap skinny vertical
        // aspect ratios so canopies read as broad spreading California trees rather than vertical eggs.
        crown_w = max(t.crown * 1.28, min(t.height * 0.56, t.crown * 1.85));
        tree_h = min(t.height, crown_w * 2.10);
    }
// sf:WEATHER_FX+
    var sway = vec3<f32>(0.0);
    if (sky_weather_fx_on(skyu.cirrus) && c.y > 0.0) {
        let wx_spd = length(skyu.wind.xy);
        let wd = select(vec2<f32>(0.94, 0.34), skyu.wind.xy / max(wx_spd, 1e-4), wx_spd > 0.25);
        let eff_spd = select(1.8, wx_spd, wx_spd > 0.25) * clamp(skyu.wind.z, 0.5, 1.6);
        let ws = clamp((eff_spd - 1.2) / 11.8, 0.0, 1.0);
        let amp = (0.07 + 0.50 * pow(ws, 1.15)) * (tree_h / 8.0);
        let wt = skyu.wet.w;
        let adv = dot(t.pos.xz, wd) * 0.042;
        let ph = f32(t.seed & 1023u) * 0.37;
        let squall = 0.5 + 0.5 * sin(adv * 0.45 - wt * (0.42 + 0.65 * ws));
        let wave = (0.30 + 0.58 * squall) * (0.55 * ws) + sin(adv - wt * (1.15 + 2.35 * ws) + ph * 0.35) * 0.72;
        let d_xz = wd * (wave * amp * c.y * c.y);
        sway = vec3<f32>(d_xz.x, -dot(d_xz, d_xz) / max(2.0 * tree_h, 2.0), d_xz.y);
    }
    var p = t.pos + right * (c.x * crown_w) + vec3<f32>(0.0, c.y * tree_h, 0.0) + sway;
// volume:on+
    out.stem = vec4f(t.pos + sway, out.stem.w);
// volume:end
// sf:end
// sf:WEATHER_FX-
    var p = t.pos + right * (c.x * crown_w) + vec3<f32>(0.0, c.y * tree_h, 0.0);
// sf:end
    // `--tree-crowns`: a plain crown's card faces the eye (`ft_crown_card`), uv the crown's unit disc.
    var card_uv = c;
    var card_right = right;
    var card_rise = -1.0;
    if (crowns && (t.species & FT_FORM_MASK) == 0u && (t.species & FT_BAKED) == 0u) {
        let k = ft_crown_card(t, c);
        p = k.p + (p - (t.pos + right * (c.x * crown_w) + vec3<f32>(0.0, c.y * tree_h, 0.0))); // (the sway kept)
        card_uv = k.uv;
// volume:on+
        tree_h = t.height;
        crown_w = t.crown;
// volume:end
        card_right = k.right;
        card_rise = k.rise;
    }
    out.clip = zstab_project(p, frame.view_proj, look.view_proj_rel, frame.cam_pos.xyz, frame.copy_step.z > 0.5, 7u, 0u);
    out.world = p;
    out.uv = card_uv;
    out.tint = srgb_decode(raw_tint);
// sf:FAR_PALMS-
    out.fade = smoothstep(ft.range.x, ft.range.y, d);
// sf:end
// sf:FAR_PALMS+
    out.fade = smoothstep(near.x, near.y, d);
// sf:end
// sf:CROWN|FAR_PALMS+
    out.size = vec3<f32>(crown_w, tree_h, f32(t.species & FT_FORM_MASK));
// sf:end
    if (crowns) {
        // whole from the start of the props' fade-out band: the card stands inside
        // the fading prop's crown, so no screen-door fade-in.
        out.fade = 1.0;
    }
    out.seed = f32(t.seed & 1023u);
    out.right = card_right;
    out.view = vec3<f32>(-1.0);
    if (card_rise >= 0.0) {
        out.view = vec3<f32>(-2.0, card_rise, 0.0); // (the crown card: x -2, y its up axis' rise)
    }
    let model = t.species >> FT_MODEL_SHIFT;
    if ((t.species & FT_BAKED) != 0u && model != 0u) {
        // A stable rotation per stem. The projected view blends continuously
        // through north when a swimmer moves sideways along the shore.
        let turns = atan2(to_cam.y, to_cam.x) / 6.2831853 + f32(t.seed & 65535u) / 65536.0;
        let azimuth = fract(turns) * f32(FT_VIEWS);
        let base = (model - 1u) * FT_VIEWS;
        let view = u32(azimuth);
        out.view = vec3<f32>(f32(base + view), f32(base + ((view + 1u) % FT_VIEWS)), fract(azimuth));
    }
    out.dims = vec3<f32>(crown_w, tree_h, f32(t.species & FT_FORM_MASK));
    return out;
}

// The prevailing wind's downwind direction in the strait (from the west-north-west,
// toward 110 degrees; x east, z south): the coastal cypress crowns are sheared
// that way (INFERRED from the westerly sea breeze through the Golden Gate).
const FT_DOWNWIND: vec2<f32> = vec2<f32>(0.940, 0.342);
// A leaf's diffuse transmittance over its reflectance in the visible: green
// leaves pass light of the same order as they reflect (Jacquemoud and Ustin,
// Leaf Optical Properties, 2019, ch. 1: the PROSPECT spectra), needles
// less; one half, INFERRED.
const FT_VOL_LEAF_T_OVER_R: f32 = 0.5;
// Ross's G-function of a spherical leaf-angle distribution (see ft_shade).
const FT_ROSS_G: f32 = 0.5;
// Leaf area per crown volume, m2 per m3 (INFERRED: a dense coastal conifer or
// eucalypt crown; with the crown radius it sets how far sun reaches into the shade side).
const FT_LAD: f32 = 1.0;

fn ftv_hash(seed: f32, k: f32) -> f32 {
    return fract(sin(seed * 12.9898 + k * 78.233) * 43758.5453);
}

// One ellipsoidal clump of the crown at c (m) with radii r (m), an edge lobed by
// `lobe`: keeps the clump nearest the eye (largest depth z) in `best`
// (q.x, q.y, z in the clump's unit sphere, 1 when hit).
fn ftv_clump(p: vec2<f32>, c: vec2<f32>, r: vec2<f32>, lobe: f32, flat_top: f32, best: ptr<function, vec4<f32>>) {
    var q = (p - c) / max(r, vec2<f32>(0.05));
    if (q.y > 0.0) {
        q.y = q.y * (1.0 + flat_top);
    }
    let ang = atan2(q.y, q.x);
    let edge = 1.0 + lobe * (0.6 * sin(ang * 6.0 + c.x * 3.1) + 0.4 * sin(ang * 13.0 + c.y * 1.7));
    let d2 = dot(q, q) / (edge * edge);
    if (d2 < 1.0) {
        let z = sqrt(1.0 - d2);
        if ((*best).w < 0.5 || z > (*best).z) {
            *best = vec4<f32>(q.x / edge, q.y / edge, z, 1.0);
        }
    }
}

// A species' crown on the card (p in metres from the trunk base, card plane):
// (q.x, q.y, z, hit) of the clump the pixel shows, and in .w of the second
// result the trunk (1) or nothing.
fn ftv_species_crown(p: vec2<f32>, crown: f32, height: f32, sp: u32, seed: f32, lean: f32) -> vec4<f32> {
    var best = vec4<f32>(0.0);
    if (sp == 1u) {
        // Monterey cypress: broad, flat-topped and layered, sheared downwind.
        for (var k = 0; k < 4; k = k + 1) {
            let kf = f32(k);
            let y = height * (0.42 + 0.15 * kf);
            let x = lean * crown * (y / height - 0.3) + (ftv_hash(seed, kf) - 0.5) * 0.4 * crown;
            let rx = min(crown * (0.95 - 0.15 * kf) * (0.85 + 0.25 * ftv_hash(seed, kf + 7.0)), crown - abs(x));
            ftv_clump(p, vec2<f32>(x, y), vec2<f32>(rx, height * (0.11 + 0.05 * ftv_hash(seed, kf + 2.0))), 0.14, 0.3, &best);
        }
    } else if (sp == 2u) {
        // Monterey pine: a rounded, irregular dome of dense clumps on a long bole.
        for (var k = 0; k < 6; k = k + 1) {
            let kf = f32(k);
            let a = mix(-1.1, 1.1, (kf + 0.5) / 6.0) + (ftv_hash(seed, kf) - 0.5) * 0.35;
            let r = crown * 0.42 * (0.8 + 0.4 * ftv_hash(seed, kf + 3.0));
            let c = vec2<f32>(sin(a) * 0.55 * crown, height * (0.6 + 0.22 * cos(a)));
            let rx = min(r, crown - abs(c.x));
            ftv_clump(p, c, vec2<f32>(rx, min(r * 0.9, height - c.y)), 0.12, 0.0, &best);
        }
    } else {
        // blue gum: tall and open, a few drooping clumps high on a pale trunk, sky between.
        for (var k = 0; k < 5; k = k + 1) {
            let kf = f32(k);
            let c = vec2<f32>((ftv_hash(seed, kf) - 0.5) * 1.1 * crown, height * (0.5 + 0.34 * ftv_hash(seed, kf + 5.0)));
            let rx = min(crown * 0.36 * (0.8 + 0.4 * ftv_hash(seed, kf + 9.0)), crown - abs(c.x));
            let ry = min(height * 0.14 * (0.8 + 0.4 * ftv_hash(seed, kf + 11.0)), height - c.y);
            ftv_clump(p, c, vec2<f32>(rx, ry), 0.14, -0.3, &best);
        }
    }
    return best;
}

// Where a species' trunk ends (m over its base): at its lowest clump's centre,
// so no bare bole shows in the gaps between the clumps above it.
fn ftv_trunk_top(height: f32, sp: u32, seed: f32) -> f32 {
    if (sp == 1u) {
        return height * 0.42;
    }
    var lo = height;
    if (sp == 2u) {
        for (var k = 0; k < 6; k = k + 1) {
            let kf = f32(k);
            let a = mix(-1.1, 1.1, (kf + 0.5) / 6.0) + (ftv_hash(seed, kf) - 0.5) * 0.35;
            lo = min(lo, height * (0.6 + 0.22 * cos(a)));
        }
    } else {
        for (var k = 0; k < 5; k = k + 1) {
            lo = min(lo, height * (0.5 + 0.34 * ftv_hash(seed, f32(k) + 5.0)));
        }
    }
    return lo;
}

// A clump's radius over the crown's half width, for the chord the sun crosses
// in it (the species forms above: about 0.36-0.5 for pine and gum clumps, the
// cypress's flat layers wider but as thin; INFERRED).
const FT_CLUMP_R: f32 = 0.4;

// Coastal California foliage calibration (`SF_AAA_DETAIL`): respects each tree's
// surveyed `tint` luminance (so dark coastal cypress/pine on Crissy bluff & Presidio
// stay dark and grounded in shadow) while adding subtle muted olive/cypress/eucalyptus
// chromatic variety across individual trees.
fn ft_ca_palette(seed: f32, tint: vec3<f32>, world_xz: vec2<f32>) -> vec3<f32> {
    let h0 = fract(sin(seed * 12.9898 + dot(floor(world_xz * 0.08), vec2<f32>(78.233, 37.719))) * 43758.5453);
    let h1 = fract(seed * 0.6180339 + 0.19);
    let h2 = fract(seed * 1.3247179 + 0.41);
    let luma_w = vec3<f32>(0.2126, 0.7152, 0.0722);
    let tint_l = max(dot(tint, luma_w), 1e-4);
    var ref_c: vec3<f32>;
    if (h0 < 0.28) {
        ref_c = vec3<f32>(0.068, 0.084, 0.054); // Mediterranean olive / holm oak
    } else if (h0 < 0.56) {
        ref_c = vec3<f32>(0.052, 0.072, 0.048); // Monterey cypress / coast live oak
    } else if (h0 < 0.76) {
        ref_c = vec3<f32>(0.068, 0.084, 0.074); // silvery blue-gum eucalyptus
    } else {
        ref_c = vec3<f32>(0.062, 0.080, 0.052); // Monterey pine / coastal conifer
    }
    let ref_l = max(dot(ref_c, luma_w), 1e-4);
    let chroma = mix(tint / tint_l, ref_c / ref_l, 0.45);
    let warm = mix(vec3<f32>(0.95, 0.99, 1.04), vec3<f32>(1.05, 1.00, 0.92), h2);
    return chroma * warm * clamp(tint_l, 0.025, 0.095) * (0.88 + 0.24 * h1);
}

// Identify far palm cards (`hlod_trees.rs:94` sets `rgb(78, 96, 52)` exclusively on palms)
// even when `--far-palms` is disabled, so Embarcadero palms render as feathered crowns.
fn ft_is_aaa_palm(tint: vec3<f32>, sp: u32, baked: bool) -> bool {
    return SF_AAA_DETAIL && sp == 0u && !baked
        && tint.r > 0.068 && tint.r < 0.085
        && tint.g > 0.105 && tint.g < 0.130
        && tint.b > 0.028 && tint.b < 0.042;
}

struct FtAaaPalm {
    frond: bool,
    trunk: bool,
    n: vec3<f32>,
    albedo: vec3<f32>,
    ao: f32,
    open: f32,
};

// Compact feathered Canary Island date palm for far cards under `SF_AAA_DETAIL`.
fn ft_aaa_palm(uv: vec2<f32>, dims: vec2<f32>, seed: f32, right: vec3<f32>, toward: vec3<f32>, px: f32) -> FtAaaPalm {
    var o: FtAaaPalm;
    let rc = max(dims.x, 1.5);
    let h = max(dims.y, 4.0);
    let x = uv.x * rc;
    let y = uv.y * h;
    let yh = h - 0.50 * rc;
    let rt = clamp(0.030 * h, 0.20, 0.38) * (1.0 + 0.25 * exp(-y / 0.7));
    o.trunk = y < yh + 0.08 * rc && abs(x) < max(rt, 0.45 * px);
    let q = vec2<f32>(x, y - yh) / rc;
    let w_min = 0.45 * px / rc;
    var best = 1e9;
    var bt = vec2<f32>(0.0, 1.0);
    var bh = 0.0;
    var hang = 0.0;
    for (var i = 0u; i < 18u; i = i + 1u) {
        let fi = f32(i);
        let hs = fract(sin(fi * 12.9898 + seed * 0.731) * 43758.5453);
        let th = (fi + 0.55 * hs) / 18.0 * 6.2831853 + seed;
        let dir = vec2<f32>(cos(th), 0.78 * sin(th) + 0.26);
        let len = 0.96 * (0.54 + 0.46 * abs(cos(th * 1.37 + seed * 2.1)));
        let s0 = clamp(dot(q, dir) / max(dot(dir, dir), 1e-4), 0.0, len);
        let p0 = s0 * dir - vec2<f32>(0.0, 0.52 * s0 * s0);
        let tg0 = dir - vec2<f32>(0.0, 1.04 * s0);
        let s1 = clamp(s0 + dot(q - p0, tg0) / max(dot(tg0, tg0), 1e-4), 0.0, len);
        let p1 = s1 * dir - vec2<f32>(0.0, 0.52 * s1 * s1);
        let f = s1 / max(len, 1e-4);
        let feather = 0.88 + 0.14 * sin(f * 28.0 + fi * 1.9);
        let w = max(0.165 * sin(3.14159 * clamp(f * 0.9 + 0.06, 0.0, 1.0)) * (0.48 + 0.52 * f) * feather, w_min);
        let d = length(q - p1) / w;
        if (d < best) {
            best = d;
            bt = normalize(dir - vec2<f32>(0.0, 1.04 * s1));
            bh = hs;
            hang = smoothstep(0.0, -0.45, dir.y);
        }
    }
    let petticoat = length(vec2<f32>(x / max(rt * 1.68, 0.55 * px), (y - (yh - 0.12 * rc)) / max(0.28 * rc, 0.55 * px))) < 1.0;
    o.frond = best < 1.0 || length(q * vec2<f32>(1.0, 1.5)) < 0.19;
    let tone = 0.90 + 0.22 * fract(seed * 0.377);
    if (o.frond && !petticoat) {
        let up = vec3<f32>(0.0, 1.0, 0.0);
        o.n = normalize(right * (0.40 * bt.x) + up * 0.88 + toward * (0.26 + 0.22 * bh));
        let dead = hang * step(0.54, bh);
        let tip = smoothstep(0.25, 0.88, length(q));
        let live_c = mix(vec3<f32>(0.072, 0.104, 0.050), vec3<f32>(0.112, 0.148, 0.064), tip);
        o.albedo = mix(live_c, vec3<f32>(0.21, 0.155, 0.085), dead) * tone;
        o.open = smoothstep(0.08, 0.75, length(q));
        o.ao = mix(0.76, 1.0, o.open);
    } else if (petticoat) {
        o.trunk = true;
        o.frond = false;
        let xn = clamp(x / max(rt * 1.68, 0.55 * px), -1.0, 1.0);
        o.n = normalize(right * xn + vec3<f32>(0.0, 0.25, 0.0) + toward * sqrt(max(1.0 - xn * xn, 0.0)));
        o.albedo = vec3<f32>(0.22, 0.145, 0.082) * tone;
        o.open = 0.52;
        o.ao = 0.82;
    } else {
        let xn = clamp(x / max(rt, 0.45 * px), -1.0, 1.0);
        o.n = normalize(right * xn + toward * sqrt(max(1.0 - xn * xn, 0.0)));
        let top_warm = smoothstep(yh - 0.55 * rc, yh - 0.08 * rc, y);
        o.albedo = mix(vec3<f32>(0.17, 0.14, 0.11), vec3<f32>(0.22, 0.15, 0.09), top_warm) * tone;
        o.open = 0.45;
        o.ao = mix(0.94, 0.74, smoothstep(yh - 1.8, yh, y));
    }
    return o;
}

// Multi-bough organic crown silhouette for generic far trees (`sp == 0u`) when
// `SF_AAA_DETAIL` is on: returns (nx, ny, nz, open_ao) with open_ao >= 0 inside crown.
// Uses separated asymmetric sub-boughs, ragged leaf-sprig edges, and porous outer-rim
// sky peep-holes so silhouettes read as airy California trees instead of eggs or balls.
fn ft_aaa_crown(uv: vec2<f32>, seed: f32) -> vec4<f32> {
    let habit = u32(floor(fract(seed * 0.371 + 0.13) * 4.0));
    let flip = select(-1.0, 1.0, fract(seed * 0.831 + 0.07) > 0.5);
    var best_z = -1.0;
    var best_n = vec3<f32>(0.0, 0.4, 0.9);
    var best_open = 0.5;
    let p = vec2<f32>(uv.x, uv.y);
    let edge_n = st_noise(uv * vec2<f32>(8.5, 10.5) + vec2<f32>(seed * 3.1, seed * 1.9)) - 0.5;
    let fine_n = st_noise(uv * vec2<f32>(21.0, 25.0) + vec2<f32>(seed * 7.3, 2.1)) - 0.5;
    let peep_n = st_noise(uv * vec2<f32>(28.0, 32.0) + vec2<f32>(seed * 4.3, 9.7));
    for (var k = 0; k < 6; k = k + 1) {
        let kf = f32(k);
        let jx = ftv_hash(seed, kf * 3.1 + 1.0) - 0.5;
        let jy = ftv_hash(seed, kf * 3.1 + 2.0) - 0.5;
        let jr = ftv_hash(seed, kf * 3.1 + 3.0);
        var c: vec2<f32>;
        var rad: vec2<f32>;
        if (habit == 0u) {
            // Wide spreading Coast Live Oak / London Plane: flat-topped asymmetric broad umbrella
            var ox = array<f32, 6>(-0.62, -0.32, 0.14, 0.54, 0.66, -0.10);
            var oy = array<f32, 6>(0.55, 0.72, 0.75, 0.67, 0.53, 0.56);
            c = vec2<f32>(ox[k] * flip + jx * 0.14, oy[k] + jy * 0.06);
            rad = vec2<f32>(0.30 + 0.10 * jr, 0.14 + 0.045 * jr);
        } else if (habit == 1u) {
            // Wind-sculpted Monterey Cypress / Coastal Pine: flat separated horizontal plates
            let tier = floor(kf * 0.5) / 2.0; // 3 horizontal tiers, 2 plates each
            let side = select(-0.38, 0.38, (k & 1) == 1);
            let shear = flip * (tier * 0.24 - 0.10);
            c = vec2<f32>(side + shear + jx * 0.18, 0.46 + tier * 0.34 + jy * 0.04);
            rad = vec2<f32>(0.36 + 0.11 * jr, 0.09 + 0.025 * jr);
        } else if (habit == 2u) {
            // Open airy Blue-Gum Eucalyptus: wide separated billowing tufts high on a pale bole
            var ox = array<f32, 6>(-0.54, 0.48, -0.26, 0.30, -0.02, -0.52);
            var oy = array<f32, 6>(0.54, 0.58, 0.74, 0.78, 0.64, 0.69);
            c = vec2<f32>(ox[k] * flip + jx * 0.16, oy[k] + jy * 0.06);
            rad = vec2<f32>(0.26 + 0.09 * jr, 0.125 + 0.04 * jr);
        } else {
            // Asymmetric stepped Mediterranean broadleaf: twin offset shoulders + sprig tufts
            var ox = array<f32, 6>(-0.56, -0.22, 0.36, 0.60, 0.16, -0.36);
            var oy = array<f32, 6>(0.52, 0.74, 0.64, 0.54, 0.77, 0.63);
            c = vec2<f32>(ox[k] * flip + jx * 0.14, oy[k] + jy * 0.06);
            rad = vec2<f32>(0.29 + 0.09 * jr, 0.135 + 0.04 * jr);
        }
        let q = (p - c) / rad;
        let rr = length(q) + edge_n * 0.34 + fine_n * 0.22;
        let pore = select(0.0, smoothstep(0.36, 0.14, peep_n) * 0.28, rr > 0.68);
        if (rr + pore < 0.94) {
            let z = sqrt(max(0.0, 1.0 - min(rr * rr, 1.0)));
            let open = clamp(0.42 * clamp(q.y * 0.5 + 0.5, 0.0, 1.0) + 0.38 * (1.0 - z) + 0.20 * clamp((c.y - 0.38) / 0.48, 0.0, 1.0), 0.0, 1.0);
            let depth_score = z + c.y * 0.24;
            if (depth_score > best_z) {
                best_z = depth_score;
                best_n = normalize(vec3<f32>(q.x * 0.78 + fine_n * 0.50, q.y * 0.78 + 0.32 + edge_n * 0.38, max(z, 0.22)));
                best_open = open;
            }
        }
    }
    if (best_z < 0.0) {
        return vec4<f32>(0.0, 1.0, 0.0, -1.0);
    }
    return vec4<f32>(best_n, best_open);
}

fn ft_park_tap(in: FtOut, uv: vec2<f32>, gx: vec2<f32>, gy: vec2<f32>, offset: i32) -> vec4<f32> {
    let a = i32(in.view.x) + offset;
    let b = i32(in.view.y) + offset;
    let step = i32(in.ring.x);
    let low = mix(textureSampleGrad(ft_canopy, kit_sampler, uv, a, gx, gy), textureSampleGrad(ft_canopy, kit_sampler, uv, b, gx, gy), in.view.z);
    let high = mix(textureSampleGrad(ft_canopy, kit_sampler, uv, a + step, gx, gy), textureSampleGrad(ft_canopy, kit_sampler, uv, b + step, gx, gy), in.view.z);
    return mix(low, high, in.ring.y);
}

// Reconstruct world-space normal for a surveyed Golden Gate Park crown, applying
// the inverse-transpose anisotropic/bend mapping plus gentle sky-dome softening
// so baked leaf-card normals never crush crown interiors to black.
fn ft_survey_normal(in: FtOut, atlas_uv: vec2<f32>, gx: vec2<f32>, gy: vec2<f32>) -> vec3<f32> {
    let packed = ft_park_tap(in, atlas_uv, gx, gy, FT_PARK_NORMALS);
    let raw = packed.xyz / max(packed.w, 0.01) * 2.0 - 1.0;
    let nx = raw.x / max(1.0 - abs(in.seed), 0.15);
    let sp_idx = max(u32(in.dims.z + 0.5), 1u) - 1u;
    let model = FT_TREE_SIZE[sp_idx];
    let normal = vec3<f32>(nx, raw.y - in.seed * (model.y / model.x) * nx, raw.z)
        / vec3<f32>(1.0, max(in.axes.w, 0.1), max(in.axes.z, 0.1));
    let planar = normal.x * in.axes.xy + normal.z * vec2<f32>(-in.axes.y, in.axes.x);
    let world_n = normalize(vec3<f32>(planar.x, normal.y + 1e-5, planar.y));
    let sky_lift = 0.14 + 0.14 * clamp(in.uv.y, 0.0, 1.0);
    return normalize(vec3<f32>(world_n.x, max(world_n.y, -0.35) + sky_lift, world_n.z));
}

// Coastal San Francisco woodland albedo calibration for surveyed park crowns:
// subtle species diversity across Monterey cypress (deep blue-olive), Monterey
// pine (warmer sunlit pine green), and blue gum eucalyptus (silvery sage-green),
// plus distance-faded anti-aliased leaf-sprig micro-texture so mid-distance
// 64x64 views read with crisp organic foliage detail rather than blurry blobs.
fn ft_survey_albedo(in: FtOut, leaf: vec4<f32>, n: vec3<f32>, fw: f32) -> vec3<f32> {
    var alb = srgb_decode(leaf.rgb / max(leaf.a, 0.01)) * max(in.ring.z, 0.5);
    let sp = u32(in.dims.z + 0.5);
    let h0 = in.tint.x;
    let h1 = in.tint.y;
    var sp_tint = vec3<f32>(0.92, 1.00, 1.03); // Monterey cypress: deep cool blue-olive
    if (sp == 2u) {
        sp_tint = vec3<f32>(1.10, 1.05, 0.84); // Monterey pine: warmer pine green
    } else if (sp == 3u) {
        sp_tint = vec3<f32>(0.99, 1.08, 1.20); // blue gum eucalyptus: silvery sage-green
    }
    let luma_w = vec3<f32>(0.2126, 0.7152, 0.0722);
    let lum = max(dot(alb, luma_w), 1e-4);
    // Match close `PR_LEAF_CHROMA` pull gently so near 3D trees and far cards match in hue.
    let chroma_pull = select(0.18, 0.10, sp == 3u);
    alb = mix(alb, FT_LEAF_CHROMA * lum, chroma_pull);
    if (sp == 3u) {
        // Slight silvery glaucous desaturation characteristic of SF blue gum eucalyptus.
        let gl = dot(alb, luma_w);
        alb = mix(alb, vec3<f32>(gl * 0.94, gl * 1.03, gl * 1.08), 0.16);
    }
    let detail_w = 1.0 - smoothstep(0.08, 0.58, fw);
    let uv_seed = vec2<f32>(h0 * 17.3, h1 * 13.7);
    let clump_n = st_noise(in.uv * vec2<f32>(16.0, 20.0) + uv_seed);
    let sprig_n = st_noise(in.uv * vec2<f32>(36.0, 44.0) + uv_seed * 1.9);
    let micro = mix(1.0, 0.88 + 0.16 * clump_n + 0.13 * sprig_n, detail_w);
    let tree_warm = mix(vec3<f32>(0.94, 0.99, 1.05), vec3<f32>(1.06, 1.01, 0.93), h0);
    let tree_val = 0.92 + 0.18 * h1;
    let crown_open = clamp(in.uv.y * 0.62 + clamp(n.y * 0.5 + 0.5, 0.0, 1.0) * 0.38, 0.0, 1.0);
    let grad = mix(vec3<f32>(0.95, 1.00, 1.07), vec3<f32>(1.09, 1.06, 0.92), crown_open);
    return alb * sp_tint * tree_warm * tree_val * grad * micro;
}

// Anti-aliased micro-lace edge modulation for surveyed park canopies so outer
// silhouettes break cleanly into fine leafy boughs at 1080p and 4K without dither speckle.
fn ft_survey_covered(in: FtOut, leaf_a: f32, dither: f32, fw: f32) -> bool {
    let detail_w = 1.0 - smoothstep(0.08, 0.62, fw);
    let uv_seed = vec2<f32>(in.tint.x * 19.1, in.tint.y * 11.3);
    let lace = (st_noise(in.uv * vec2<f32>(36.0, 42.0) + uv_seed) - 0.5) * 0.095 * detail_w;
    return leaf_a + lace >= mix(0.32, 0.39, dither);
}

// Photographic distant park canopy lighting: soft wrap sun-scatter across the
// crown terminator, golden backlit leaf-rim scatter, cool-sky shadow contrast
// inside cavities, and airy 35mm SF coastal marine atmospheric depth fade.
fn ft_survey_post_light(
    lit: vec3<f32>,
    albedo: vec3<f32>,
    n: vec3<f32>,
    v: vec3<f32>,
    world: vec3<f32>,
    leaf_a: f32,
    uv_y: f32,
    dist: f32,
) -> vec3<f32> {
    let l = look.key_dir.xyz;
    let nl = dot(n, l);
    let fringe = 1.0 - smoothstep(0.32, 0.88, leaf_a);
    let crown_top = clamp(smoothstep(0.36, 0.94, uv_y) * 0.65 + smoothstep(0.08, 0.85, n.y) * 0.35, 0.0, 1.0);
    var sun_vis = lk_key_vis;
    if (nl <= 0.02) {
        let sh_n = normalize(n + vec3<f32>(0.0, 0.55, 0.0));
        sun_vis = lk_shadow(world + l * 1.5, sh_n) * sky_cloud_transmittance(world);
    }
    sun_vis = clamp(sun_vis, 0.0, 1.0);

    // Soft wrap sun-scatter + golden backlit leaf-rim scatter through porous outer foliage.
    let low_sun = smoothstep(0.45, 0.08, look.sun.y);
    let wrap_nl = clamp((nl + 0.44) / 1.44, 0.0, 1.0);
    let wrap_fill = max(wrap_nl - max(nl, 0.0), 0.0);
    let cb = max(dot(-v, l), 0.0);
    let fwd = cb * cb * cb;
    let back_through = max(dot(-n, l), 0.0);
    let trans_col = albedo * mix(vec3<f32>(1.02, 1.16, 0.54), vec3<f32>(1.28, 1.06, 0.42), low_sun);
    let rim_term = (0.30 * back_through + (0.58 + 0.55 * low_sun) * fwd) * (0.36 * crown_top + 0.64 * fringe);
    let sun_scatter = look.key.xyz * trans_col * sun_vis * (wrap_fill * 0.36 + rim_term) / LK_PI;

    // Rich cool-sky ambient & subtle ground bounce inside shadowed foliage cavities
    // (sharper warm-sun vs cool-shadow separation for 3D woodland depth).
    let shade_w = 1.0 - smoothstep(-0.15, 0.60, nl) * sun_vis;
    let sky_bounce = look.hemi_sky.xyz * vec3<f32>(0.72, 0.89, 1.16) * (0.20 + 0.14 * crown_top)
        + look.hemi_ground.xyz * 0.09;
    let interior_fill = albedo * sky_bounce * (0.38 + 0.62 * shade_w) / LK_PI;

    let clear = 1.0 - lk_fog_out;
    var col = lit + (sun_scatter + interior_fill) * clear * select(1.0, 0.0, TRUE_SOURCES); // (`--true-sources`)

    // Airy San Francisco coastal marine-air atmospheric depth fade & soft optical edge
    // feathering so distant treelines read like 35mm cinema photography rather than CG cards
    // (damped when looking steep down so aerial canopy views remain crisp).
    let aerial_damp = 1.0 - 0.68 * smoothstep(0.28, 0.82, v.y);
    let dist_veil = smoothstep(95.0, 680.0, dist);
    let edge_veil = fringe * smoothstep(42.0, 210.0, dist);
    let haze = clamp((0.24 * dist_veil + 0.17 * edge_veil) * aerial_damp, 0.0, 0.35);
    let mist_col = (look.hemi_sky.xyz * vec3<f32>(0.80, 0.90, 1.07)
        + look.ambient.xyz * 0.40
        + look.key.xyz * mix(vec3<f32>(1.04, 0.99, 0.90), vec3<f32>(1.24, 0.94, 0.62), low_sun) * (0.044 + (0.095 + 0.075 * low_sun) * fwd)) / LK_PI;
    col = mix(col, mist_col, haze * clear);
    return col;
}

fn ft_shade(in: FtOut) -> vec4<f32> {
    let dpx = dpdx(in.world);
    let dpy = dpdy(in.world);
    let atlas_uv = vec2<f32>(in.uv.x * 0.5 + 0.5, 1.0 - in.uv.y);
    let gx = dpdx(atlas_uv);
    let gy = dpdy(atlas_uv);
    let light3 = ft.range.w >= 1.0;
    let sp = u32(in.dims.z + 0.5);
    let v = normalize(frame.cam_pos.xyz - in.world);
    var crown = false;
    var trunk = false;
    var n = vec3<f32>(0.0, 1.0, 0.0);
    var cy = 0.0;
    var r = 0.0;
    var aaa_open = 0.5;
    let baked = in.view.x >= 0.0;
    // `--tree-crowns`: the crown card facing the eye (`ft_crown_card`), uv the crown's unit disc.
    let card = in.view.x < -1.5;
    let toward_h = normalize(vec3<f32>(v.x, 0.0, v.z) + vec3<f32>(1e-5, 0.0, 0.0));
    let survey = in.axes.z > 0.0;
    let aaa_palm = ft_is_aaa_palm(in.tint, sp, baked) || (!survey && !baked && sp == FT_PARK_PALM);
    var aaa_ph: FtAaaPalm;
// volume:on+
    if (in.view.x == -3.0) {
        crown = in.view.y > 0.0;
        trunk = in.view.y < 0.0;
        aaa_open = in.view.z;
    } else
// volume:end
    if (survey) {
        crown = true; // Coverage and normal come from the mesh projection below.
    } else if (aaa_palm) {
        aaa_ph = ft_aaa_palm(in.uv, in.dims.xy, in.seed, in.right, toward_h, max(length(dpx), length(dpy)));
        crown = aaa_ph.frond;
        trunk = aaa_ph.trunk;
        n = aaa_ph.n;
        aaa_open = aaa_ph.open;
    } else if (sp == 0u) {
        if (SF_AAA_DETAIL && !card) {
            let ac = ft_aaa_crown(in.uv, in.seed);
            crown = ac.w >= 0.0;
            aaa_open = max(ac.w, 0.0);
            cy = ac.y;
            r = length(ac.xy);
            if (crown) {
                let up = vec3<f32>(0.0, 1.0, 0.0);
                let toward = select(toward_h, v, light3);
                let upp = normalize(up - toward * dot(up, toward));
                n = normalize(in.right * ac.x + upp * ac.y + toward * ac.z);
            }
            let trunk_w = mix(0.056, 0.030, clamp(in.uv.y / 0.48, 0.0, 1.0));
            let main_bole = in.uv.y < 0.46 && abs(in.uv.x) < trunk_w;
            let fork_t = clamp((in.uv.y - 0.30) / 0.24, 0.0, 1.0);
            let limb_l = in.uv.y >= 0.30 && in.uv.y < 0.54 && abs(in.uv.x + fork_t * 0.22) < mix(0.028, 0.014, fork_t);
            let limb_r = in.uv.y >= 0.32 && in.uv.y < 0.56 && abs(in.uv.x - fork_t * 0.20) < mix(0.026, 0.013, fork_t);
            trunk = main_bole || limb_l || limb_r;
        } else {
            // The crown: an ellipse over the upper 70 % of the card, a lobed edge.
            cy = select((in.uv.y - 0.62) / 0.38, in.uv.y, card);
            r = length(vec2<f32>(in.uv.x, cy));
            let ang = atan2(cy, in.uv.x);
            let lobes = 0.08 * sin(ang * 5.0 + in.seed) + 0.05 * sin(ang * 11.0 + in.seed * 1.7);
            crown = r < 0.92 + lobes;
            // The trunk: the lower part, a narrow column.
            trunk = in.uv.y < 0.3 && abs(in.uv.x) < 0.07;
            if (card) {
                // seen from well above (the eye more than 37 degrees up) the crown and
                // the ground cover beneath it hide the trunk: none, no lollipops.
                trunk = in.uv.y < 0.0 && abs(in.uv.x) < 0.07 && in.view.y > FT_CROWN_TRUNK_RISE;
            }
        }
    } else {
        let p = vec2<f32>(in.uv.x * in.dims.x, in.uv.y * in.dims.y);
        let lean = select(0.0, dot(vec2<f32>(in.right.x, in.right.z), FT_DOWNWIND) * 0.35, sp == 1u);
        let b = ftv_species_crown(p, in.dims.x, in.dims.y, sp, in.seed, lean);
        crown = b.w > 0.5;
        let tx = lean * in.dims.x * (in.uv.y - 0.3) * select(0.0, 1.0, in.uv.y > 0.3);
        let top = select(select(0.62, 0.5, sp == 3u) * in.dims.y, ftv_trunk_top(in.dims.y, sp, in.seed), light3);
        trunk = p.y < top && abs(p.x - tx) < max(0.25, 0.012 * in.dims.y);
        cy = b.y;
        r = length(b.xy);
        aaa_open = clamp(0.45 * (b.y * 0.5 + 0.5) + 0.35 * (1.0 - b.z) + 0.20 * in.uv.y, 0.0, 1.0);
        if (crown) {
            // the clump's sphere, seen from the eye
            let up = vec3<f32>(0.0, 1.0, 0.0);
            let toward = select(toward_h, v, light3);
            let upp = normalize(up - toward * dot(up, toward));
            n = normalize(in.right * b.x + upp * b.y + toward * b.z);
        }
    }
    // the card's outline and the fade's screen door (with the leaf-volume light the
    // door's phase steps each frame, so the temporal resolve averages it).
// sf:LOD_FADE-
    let door = select(hlod_dither(floor(in.clip.xy)), fract(hlod_dither(floor(in.clip.xy)) + fract(ft.range.w)), light3);
// sf:end
// sf:LOD_FADE+
    // (`--temporal-lod-fade`) the pattern moves every frame, so the temporal
    // anti-aliasing resolves the fade-in to a blend.
    let door = hlod_dither(floor(in.clip.xy) + vec2<f32>(5.588238 * look.post2.w));
// sf:end
    // the baked Black Point canopy (`FarTree::species` FT_BAKED): its two nearest
    // views blended, their coverage the card's outline in place of the form's.
    var leaf = vec4<f32>(0.0);
    let view_a = max(i32(in.view.x), 0);
    let view_b = max(i32(in.view.y), 0);
    let view_blend = smoothstep(0.0, 1.0, in.view.z);
    var covered = crown || trunk;
    let fw = max(length(dpx), length(dpy));
    if (survey) {
        leaf = ft_park_tap(in, atlas_uv, gx, gy, 0);
        covered = ft_survey_covered(in, leaf.a, door, fw);
    } else if (baked) {
        leaf = mix(textureSampleGrad(ft_canopy, kit_sampler, atlas_uv, view_a, gx, gy),
                   textureSampleGrad(ft_canopy, kit_sampler, atlas_uv, view_b, gx, gy), view_blend);
        covered = leaf.a >= 0.34;
    }
    let cut = !covered || (in.fade < 0.999 && door >= in.fade);
    if (!FT_LATE_DISCARD && cut) {
        discard;
    }
    var albedo = in.tint;
    if (survey) {
        n = ft_survey_normal(in, atlas_uv, gx, gy);
        albedo = ft_survey_albedo(in, leaf, n, fw);
    } else if (baked) {
        let surface = mix(textureSampleGrad(ft_canopy, kit_sampler, atlas_uv, view_a + FT_NORMALS, gx, gy),
                          textureSampleGrad(ft_canopy, kit_sampler, atlas_uv, view_b + FT_NORMALS, gx, gy), view_blend);
        let local = surface.xyz / max(surface.a, 0.01) * 2.0 - 1.0;
        let toward = vec3<f32>(in.right.z, 0.0, -in.right.x);
        n = normalize(in.right * local.x + vec3<f32>(0.0, local.y, 0.0) + toward * local.z + vec3<f32>(0.0, 1e-4, 0.0));
        albedo = srgb_decode(leaf.rgb / max(leaf.a, 0.01));
    } else if (aaa_palm) {
        albedo = aaa_ph.albedo;
    } else if (crown) {
        if (sp == 0u && (!SF_AAA_DETAIL || card)) {
            let z = sqrt(max(0.0, 1.0 - min(r * r, 1.0)));
            if (card) {
                // the card's own axes: across, up it (toward the sky as far as it tilts), toward the eye.
                n = normalize(in.right * in.uv.x + normalize(cross(in.right, v)) * cy + v * z);
            } else if (light3) {
                // the crown's sphere seen from the eye (its view from above shows the lit top)
                let up = vec3<f32>(0.0, 1.0, 0.0);
                let upp = normalize(up - v * dot(up, v));
                n = normalize(in.right * in.uv.x + upp * cy + v * z);
            } else {
                n = normalize(in.right * in.uv.x + vec3<f32>(0.0, cy, 0.0) + toward_h * z);
            }
        }
        if (SF_AAA_DETAIL) {
            let base_c = ft_ca_palette(in.seed, in.tint, in.world.xz);
            let cluster = st_noise(in.uv * vec2<f32>(9.5, 11.5) + vec2<f32>(in.seed * 2.3, in.seed * 4.1));
            let sprig = st_noise(in.uv * vec2<f32>(24.0, 28.0) + vec2<f32>(in.seed * 5.7, 1.3));
            let dapple = 0.84 + 0.26 * cluster + 0.14 * (sprig - 0.5);
            // Sunlit outer crown shoots read slightly warmer yellow-olive; deep crevices retain cool green depth
            let depth_tint = mix(vec3<f32>(0.84, 0.92, 0.98), vec3<f32>(1.08, 1.04, 0.92), aaa_open);
            albedo = base_c * dapple * depth_tint;
        } else {
            albedo = in.tint * (0.75 + 0.25 * st_hash(floor(in.world.xz * 0.7) + in.seed));
        }
    } else {
        n = toward_h;
        // bark: the park trees' dark brown; the blue gum's smooth pale trunk (Cal-IPC: peels to a pale trunk; INFERRED albedo)
        albedo = select(vec3<f32>(0.09, 0.07, 0.05), vec3<f32>(0.22, 0.20, 0.16), sp == 3u);
    }
// volume:on+
    if (in.view.x == -3.0) {
        n = in.ring;
        if (crown) { albedo *= 0.58 + 0.84 * in.view.z; }
    }
// volume:end
    var s: Surface;
    s.albedo = albedo;
    s.rough = 0.92;
    s.metal = 0.0;
    s.ao = select(
        select(1.0, aaa_ph.ao, aaa_palm),
        select(0.7 + 0.3 * in.uv.y, select(mix(0.72, 1.0, clamp(0.42 * in.uv.y + 0.58 * aaa_open, 0.0, 1.0)), aaa_ph.ao, aaa_palm), SF_AAA_DETAIL && !baked),
        crown
    );
    if (card && crown) {
        s.ao = 0.7 + 0.3 * clamp(0.5 + 0.5 * n.y, 0.0, 1.0);
    }
    if (survey) {
        s.ao = clamp(mix(0.80, 1.0, clamp(in.uv.y * 0.65 + max(n.y, 0.0) * 0.35, 0.0, 1.0)), 0.76, 1.0);
    }
    s.n = n;
    s.alpha = 1.0;
    s.env = -1;
    var m: Material;
    m.base = vec4<f32>(1.0);
    m.emissive = vec4<f32>(0.0);
    m.params = vec4<f32>(0.92, 0.0, 0.0, 0.0);
    m.layer = -1;
    m.flags = 0u;
    m.rough_flatten = 0.0;
    m.thin_absorption = 0.0;
    rm_emit = vec3<f32>(0.0);
    let face = normalize(cross(dpx, dpy));
    let fn_ = select(-face, face, dot(face, v) > 0.0);
    // the leaf-volume light reads the shadow once per tree: at the crown's centre
    // (its base recovered from the card point), moved a crown's half width toward
    // the sun. A card is a flat stand-in for the crown, and the shadow read at each
    // of its points drew the shadow map's texel rows across it as stripes. So the
    // key light is left out of look_light (a geometric normal facing from the sun
    // turns it off there) and added below with that one shadow.
    let l = look.key_dir.xyz;
    let vol_light = light3 && crown && !baked && !aaa_palm && !card; // (a crown card's uv is the crown's disc, not the card's place)
    let crown_ng = select(fn_, normalize(mix(n, vec3<f32>(0.0, 1.0, 0.0), 0.35)), survey || baked);
    var ng = select(crown_ng, -l, vol_light);
// volume:on+
    // A derivative spanning two different hits crosses empty space.
    // Use the analytic normal for the receiver as well as the lighting.
    if (in.view.x == -3.0) { ng = n; }
// volume:end
    var lit = look_light(s, m, v, in.world, ng, 0u);
    if (survey) {
        lit = vec4<f32>(ft_survey_post_light(lit.rgb, albedo, n, v, in.world, leaf.a, in.uv.y, in.tint.z), lit.a);
    } else if (vol_light) {
        // the leaf volume's light through it: the sun on the far side of the clump,
        // passed by its leaves (a diffuse transmission, FT_VOL_LEAF_T_OVER_R of the
        // reflectance), the term a sphere of opaque leaves leaves out. Shadowed
        // and fogged as the key light, the props' back-lit leaves' form (props_draw.wgsl).
        let through = max(dot(-n, l), 0.0);
        let base = in.world - in.right * (in.uv.x * in.dims.x) - vec3<f32>(0.0, in.uv.y * in.dims.y, 0.0);
        let centre = base + vec3<f32>(0.0, 0.68 * in.dims.y, 0.0);
        let sh = lk_shadow(centre + l * in.dims.x, l) * sky_cloud_transmittance(in.world);
        let vd = dot(in.world - look.cam_pos.xyz, look.cam_fwd.xyz);
        let fog = select(lk_smooth(look.fog.x, look.fog.y, vd), lk_fog_out, SF_AAA_DETAIL);
        let trans = look.key.xyz * s.albedo * FT_VOL_LEAF_T_OVER_R * through * s.ao * sh / LK_PI;
        // a crown is a leaf volume, not an opaque sphere: with leaves of every
        // orientation the sun reaches the leaves at the surface with a mean
        // projection G (Ross's G-function, 0.5 for a spherical leaf-angle
        // distribution: J. Ross, The Radiation Regime and Architecture of Plant
        // Stands, 1981), on the far side of the crown too, thinned by the leaf
        // area on the way in (Beer's law over the chord 2 R cos to the sun, leaf
        // area density FT_LAD). The opaque sphere's n.l (look_light) becomes
        // G P + (1 - G) n.l on the lit side and G P on the far side.
        let nl = dot(n, l);
        let chord = 2.0 * FT_CLUMP_R * in.dims.x * max(-nl, 0.0);
        let pen = exp(-FT_ROSS_G * FT_LAD * chord);
        let vol = look.key.xyz * s.albedo * FT_ROSS_G * (pen - max(nl, 0.0)) * s.ao * sh / LK_PI;
        // the key light look_light left out: the opaque sphere's n.l (no specular on
        // leaves this rough), with the tree's one shadow.
        let key = look.key.xyz * s.albedo * max(nl, 0.0) * sh / LK_PI;
        lit = vec4<f32>(lit.rgb + key * (1.0 - fog) + (trans + vol) * (1.0 - fog), lit.a);
    } else if (SF_AAA_DETAIL && crown && !baked && look.sun.y > 0.0) {
        // Subtle sunlit/backlit crown rim translucency, strictly shadow-masked so shaded bluffs stay dark.
        let rim = clamp(aaa_open * 0.72 + 0.28 * (1.0 - max(dot(n, v), 0.0)), 0.0, 1.0);
        let through = max(dot(-n, l), 0.0) * 0.45 + pow(max(dot(-v, l), 0.0), 3.0) * 0.55;
        let sh = lk_shadow(in.world + l * 0.5, l) * sky_cloud_transmittance(in.world);
        let sss = look.key.xyz * (s.albedo * vec3<f32>(0.76, 0.86, 0.42)) * (through * rim * 0.26 * sh / LK_PI);
        lit = vec4<f32>(lit.rgb + sss * (1.0 - lk_fog_out), lit.a);
    }
// sf:FOLIAGE+
    if ((crown || baked) && !vol_light && !survey) {
        // (`--foliage-light`) the crown passes light: what reaches its far side
        // comes through the leaves toward the eye, most where the view's chord
        // through the crown is short (its edge: the backlit rim), little through its depth.
        lit = vec4<f32>(lit.rgb + ft_foliage(albedo, n, v, in.world), lit.a);
    }
// sf:end
    // FT_LATE_DISCARD (the fallback path, set by hlod_trees.rs): the discards
    // after the lighting. The light reads screen derivatives, which are
    // undefined after a discard on backends where discard ends the invocation
    // (Metal), and the whole dithered band then shaded black.
    if (FT_LATE_DISCARD && cut) {
        discard;
    }
// sf:TREE_TONE+
    lit = tree_tone(lit, look.key.w, look.sun.y, lk_fog_out);
// sf:end
    return lit;
}
// sf:FOLIAGE+

// (`--foliage-light`) light through a far crown toward the eye (radiance, fogged
// as look_light fogs): the leaves' transmittance (props_draw.wgsl
// `PR_LEAF_T_OVER_R`, the same mesophytic ratio) of the sun on the far side (a
// forward lobe, Henyey-Greenstein g 0.5) and of the sky and ground light there,
// times the crown's own transmittance along the view's chord, exp(-2 z) with z
// the crown normal's share toward the eye (1 at its centre, 0 at its edge).
fn ft_foliage(albedo: vec3<f32>, n: vec3<f32>, v: vec3<f32>, world: vec3<f32>) -> vec3<f32> {
// sf:end
// sf:FOLIAGE&!LEAF_SHADE+
    let t = albedo * vec3<f32>(0.55, 0.85, 0.3);
// sf:end
// sf:FOLIAGE&LEAF_SHADE+
    let t = albedo * vec3<f32>(0.8, 0.95, 0.35); // (`--leaf-shade`) over each primary's band (props_draw.wgsl PR_LEAF_T_OVER_R)
// sf:end
// sf:FOLIAGE+
    let b = -n;
    let chord = exp(-2.0 * max(dot(n, v), 0.0));
    let l = look.key_dir.xyz;
    var e = vec3<f32>(0.0);
    let bl = dot(b, l);
    if (bl > 0.0) {
        let g = 0.5;
        let cs = dot(-v, l);
        let hg = (1.0 - g * g) / (4.0 * LK_PI * pow(max(1.0 + g * g - 2.0 * g * cs, 1e-4), 1.5));
        e = look.key.xyz * bl * lk_shadow(world, b) * sky_cloud_transmittance(world) * (0.7 / LK_PI + 0.3 * hg) * LK_PI;
    }
    let irr = mix(look.hemi_ground.xyz, look.hemi_sky.xyz, b.y * 0.5 + 0.5) + look.ambient.xyz + lk_sh(b) * look.ambient.w * look.env_class.x;
    var vd = dot(world - look.cam_pos.xyz, look.cam_fwd.xyz);
    if (skyu.flags.x != 0u) {
        let u = max(abs(world.y - look.cam_pos.y) - 20.0, 0.0) / 400.0;
        if (u > 1e-2) {
            vd = vd * (1.0 - exp(-u)) / u;
        }
    }
    let fog = lk_smooth(look.fog.x, look.fog.y, vd);
    return t * (e + irr) / LK_PI * chord * (1.0 - fog);
}
// sf:end

// sf:CROWN+

// ---- (`--crown-light`) a far crown as a volume of leaves ----
// Seen from afar a tree's crown is a cloud of leaves, not a shell: the light
// leaving it toward the eye is scattered by the leaves along the eye's ray
// inside it, each lit by the sun through the leaves between it and the sun
// and by the sky through the leaves above it. The crown is the card's
// spheroid (its half width across, 0.38 of the height up, centred at 0.62 of
// it), a turbid medium of leaves (Ross 1981): extinction sigma = G u, G 0.5
// (leaves facing every way), u the leaf area density. Single scattering of
// the sun along the eye's ray, s metres in:
//   L = E Gamma(beta) / (pi G) x integral of sigma e^(-sigma s) T_sun(s) ds,
// Gamma Ross's area scattering phase function of bi-Lambertian leaves
// (reflectance rho, transmittance tau, omega = rho + tau) facing every way,
// beta the angle between the sun's photons (-l) and the ray to the eye (v):
//   Gamma(beta) = omega / (3 pi) (sin beta - beta cos beta) + tau / 3 cos beta
// (Shultis and Myneni 1988): bright with the sun behind the eye (the lit
// faces), dark side-lit, and with the sun behind the crown only what the
// leaves pass, a thin rim where the sun's path through the crown is short.
// T_sun = e^(-sigma d), d the path to the crown's surface toward the sun,
// less what it shares with the eye's path near the hotspot (Kuusk). The
// integral is a three-point quadrature (0.3, 1 and 2.2 free paths in). The
// sky's light is the same medium's under a uniform sky: a Lambertian albedo
// of omega / 2 (look_light) times the sky's visibility through the leaves
// above (the zenith and four directions 35 degrees up, uniform over the
// hemisphere as leaves facing every way see it), at the same depths.
// Multiple scattering adds about omega / (2 (1 - omega)) in the visible.
// (r2i3) A city tree's crown is open-grown: its leaf area density is about
// 1 m2/m3 (0.6-1.2 for street and park trees, Peper and McPherson 2003), and
// its leaves gather on shoots and branches with gaps between the clumps, so
// the light goes further in (Nilson's clumping index, 0.5-0.8 for broadleaf
// crowns, Chen and Black 1992: 0.6 here, on every path). The leaf
// reflectance is a measured leaf's (LOPEX93 broadleaf and conifer: luminance
// 0.07-0.11; the tint only sets the tree's own shade of it, where it had run
// down to the tints' 0.045: the park pines read black from the air), and the
// sky's light takes the same multiple scattering as the sun's.
const FT_SIGMA: f32 = 0.3; // 1/m: clumping 0.6 x G 0.5 x leaf area density 1.0 m2/m3
// FT_LEAF_LUM (0.07, 0.11): hlod_trees.rs `LEAF_LUM`
// sf:end
// sf:CROWN&!LEAF_SHADE+
const FT_LEAF_T_OVER_R: vec3<f32> = vec3<f32>(0.55, 0.85, 0.3); // props_draw.wgsl PR_LEAF_T_OVER_R
// sf:end
// sf:CROWN&LEAF_SHADE+
const FT_LEAF_T_OVER_R: vec3<f32> = vec3<f32>(0.8, 0.95, 0.35); // (`--leaf-shade`) props_draw.wgsl PR_LEAF_T_OVER_R
// sf:end
// sf:CROWN+
// FT_LEAF_CHROMA, FT_LEAF_PULL: a mature broadleaf leaf's reflectance over its
// luminance, and how far a tint's own chroma is pulled to it (hlod_trees.rs `LEAF_CHROMA`, `LEAF_PULL`)
// the hotspot's angular width (rad): a leaf's size over the crown's depth
const FT_HOTSPOT_RAD: f32 = 0.08;

// The path (m) from q (m from the crown's centre, inside it) along the unit
// w to the spheroid's surface (semi-axes 1 / inv).
fn ft_exit(q: vec3<f32>, w: vec3<f32>, inv: vec3<f32>) -> f32 {
    let qn = q * inv;
    let wn = w * inv;
    let a = max(dot(wn, wn), 1e-6);
    let b = dot(qn, wn);
    let c = dot(qn, qn) - 1.0;
    return max((-b + sqrt(max(b * b - a * c, 0.0))) / a, 0.0);
}

// A crown's leaf reflectance: the tree's tint pulled most of the way to a
// measured leaf's chroma, its luminance held in a leaf's range
// (FT_LEAF_LUM), each tree a little its own.
fn ft_leaf_r(tint: vec3<f32>, seed: f32) -> vec3<f32> {
    let lum = max(dot(tint, vec3<f32>(0.2126, 0.7152, 0.0722)), 1e-4);
    let c = mix(tint / lum, FT_LEAF_CHROMA, FT_LEAF_PULL);
    return c * clamp(lum, FT_LEAF_LUM.x, FT_LEAF_LUM.y) * (0.85 + 0.3 * fract(seed * 0.6180339));
}

// The crown's light at a card pixel: xyz the sun's scattered radiance per unit
// of the key's irradiance (before its shadow), w the sky's visibility.
fn ft_crown(uv: vec2<f32>, size: vec2<f32>, right: vec3<f32>, v: vec3<f32>, rho: vec3<f32>) -> vec4<f32> {
    let ax = max(vec3<f32>(size.x, 0.38 * size.y, size.x), vec3<f32>(0.3));
    let inv = vec3<f32>(1.0) / ax;
    // the pixel's point on the card, in the crown
    var pn = vec2<f32>(uv.x, (uv.y - 0.62) / 0.38);
    let lp = length(pn);
    if (lp > 0.96) {
        pn = pn * (0.96 / lp);
    }
    let p = right * (pn.x * ax.x) + vec3<f32>(0.0, pn.y * ax.y, 0.0);
    // where the eye's ray enters the crown, and its chord through it
    let t_in = ft_exit(p, v, inv);
    let e = p + v * t_in;
    let chord = t_in + ft_exit(p, -v, inv);
    let l = look.key_dir.xyz;
    let cb = clamp(dot(-l, v), -1.0, 1.0);
    let hot = exp(-acos(clamp(dot(l, v), -1.0, 1.0)) / FT_HOTSPOT_RAD);
    let depth = vec3<f32>(0.3, 1.0, 2.2);
    let wt = vec3<f32>(0.45, 0.35, 0.2);
    var sun = 0.0;
    var sky = 0.0;
    for (var k = 0; k < 3; k = k + 1) {
        let s = min(depth[k] / FT_SIGMA, chord * 0.98);
        let q = e - v * s;
        let d = max(ft_exit(q, l, inv) - hot * s, 0.0);
        sun = sun + wt[k] * exp(-FT_SIGMA * d);
        var vs = exp(-FT_SIGMA * ft_exit(q, vec3<f32>(0.0, 1.0, 0.0), inv));
        for (var j = 0; j < 4; j = j + 1) {
            let az = f32(j) * 1.5707963 + 0.4;
            vs = vs + exp(-FT_SIGMA * ft_exit(q, vec3<f32>(0.819 * cos(az), 0.574, 0.819 * sin(az)), inv));
        }
        sky = sky + wt[k] * vs * 0.2;
    }
    let tau = rho * FT_LEAF_T_OVER_R;
    let omega = rho + tau;
    let beta = acos(cb);
    // (r2i3: tau / 3, Shultis and Myneni's; it read tau / pi, a few per cent low forward)
    let gamma = max(omega / (3.0 * LK_PI) * (sin(beta) - beta * cb) + tau / 3.0 * cb, vec3<f32>(0.0));
    let ms = vec3<f32>(1.0) + 0.5 * omega / (vec3<f32>(1.0) - omega);
    return vec4<f32>(gamma / (LK_PI * 0.5) * sun * ms, sky);
}
// sf:end
// sf:FAR_PALMS+

// ---- (`--far-palms`) a far palm ----
const FT_PALM: u32 = 7u; // hlod_trees.rs `FAR_PALM`: the survey's palms
// The street props draw their palms to 450 m (props_lib.rs `Model::Palm`),
// fading out over the last PR_FADE_BAND (0.12) of it: the card fades in there.
const FT_PALM_FULL_M: f32 = 450.0;
const FT_PALM_NEAR_M: f32 = 396.0;
// (r2i3) a Canary Island date palm carries 50-80 live fronds; drawn as 24
// (each a few of them overlapping at this distance), their leaflets' spread
// 0.17 of the reach (leaflets 40-45 cm each side of a 5 m rachis), round a
// heart dense with the fronds' bases (13 thin fronds read as a sapling's).
const FT_PALM_FRONDS: u32 = 24u;
const FT_PALM_SPREAD: f32 = 0.17;
const FT_PALM_HEART: f32 = 0.2;

struct FtPalm {
    frond: bool,
    trunk: bool,
    n: vec3<f32>,
    albedo: vec3<f32>,
    ao: f32,
};

// A palm on its card (x across in crown reaches, y up the height), the
// survey's palms being mostly Canary Island date palms: a column to the
// crown's heart (0.55 of the reach under the top), a little swollen at the
// foot, and FT_PALM_FRONDS fronds from the heart, each a feather that rises and bends
// under its own weight (s along its bearing, 0.55 s^2 down), its leaflets'
// spread widest past mid length; a frond turned toward or away from the eye
// is seen shorter, the oldest hang. The fronds take the palm leaflets' tones
// (props_draw.wgsl `pr_palm`: a mature leaflet about 0.062 / 0.098 / 0.046),
// some hanging ones dying straw; the trunk the weathered leaf bases' mean.
// Every width is at least half a pixel, so a palm 450 m off keeps its star.
fn ft_palm(uv: vec2<f32>, size: vec2<f32>, seed: f32, right: vec3<f32>, toward: vec3<f32>, px: f32) -> FtPalm {
    var o: FtPalm;
    let rc = max(size.x, 1.2);
    let h = max(size.y, 3.0);
    let x = uv.x * rc;
    let y = uv.y * h;
    let yh = h - 0.55 * rc;
    let rt = clamp(0.035 * h, 0.22, 0.42) * (1.0 + 0.3 * exp(-y / 0.6));
    o.trunk = y < yh + 0.1 * rc && abs(x) < max(rt, 0.5 * px);
    let q = vec2<f32>(x, y - yh) / rc;
    let w_min = 0.5 * px / rc;
    var best = 1e9;
    var bt = vec2<f32>(0.0, 1.0);
    var bh = 0.0;
    var hang = 0.0;
    for (var i = 0u; i < FT_PALM_FRONDS; i = i + 1u) {
        let fi = f32(i);
        let hs = fract(sin(fi * 12.9898 + seed * 0.731) * 43758.5453);
        let th = (fi + 0.6 * hs) / f32(FT_PALM_FRONDS) * 6.2831853 + seed;
        let dir = vec2<f32>(cos(th), 0.8 * sin(th) + 0.25);
        let len = 0.95 * (0.5 + 0.5 * abs(cos(th * 1.37 + seed * 2.1)));
        let s0 = clamp(dot(q, dir) / dot(dir, dir), 0.0, len);
        let p0 = s0 * dir - vec2<f32>(0.0, 0.55 * s0 * s0);
        let tg0 = dir - vec2<f32>(0.0, 1.1 * s0);
        let s1 = clamp(s0 + dot(q - p0, tg0) / max(dot(tg0, tg0), 1e-4), 0.0, len);
        let p1 = s1 * dir - vec2<f32>(0.0, 0.55 * s1 * s1);
        let f = s1 / len;
        let w = max(FT_PALM_SPREAD * sin(3.14159 * clamp(f * 0.9 + 0.06, 0.0, 1.0)) * (0.45 + 0.55 * f), w_min);
        let d = length(q - p1) / w;
        if (d < best) {
            best = d;
            bt = normalize(dir - vec2<f32>(0.0, 1.1 * s1));
            bh = hs;
            hang = smoothstep(0.0, -0.5, dir.y);
        }
    }
    o.frond = best < 1.0 || length(q * vec2<f32>(1.0, 1.6)) < FT_PALM_HEART;
    let tone = 0.88 + 0.24 * fract(seed * 0.377);
    if (o.frond) {
        let up = vec3<f32>(0.0, 1.0, 0.0);
        o.n = normalize(right * (0.45 * bt.x) + up * 0.85 + toward * (0.25 + 0.3 * bh));
        let dead = hang * step(0.45, bh);
        o.albedo = mix(vec3<f32>(0.062, 0.098, 0.046), vec3<f32>(0.17, 0.13, 0.07), dead) * tone;
        o.ao = 0.5 + 0.5 * smoothstep(0.05, 0.6, length(q));
    } else {
        let xn = clamp(x / max(rt, 0.5 * px), -1.0, 1.0);
        o.n = normalize(right * xn + toward * sqrt(max(1.0 - xn * xn, 0.0)));
        o.albedo = vec3<f32>(0.15, 0.115, 0.082) * tone;
        o.ao = mix(0.92, 0.55, smoothstep(yh - 1.8, yh, y));
    }
    return o;
}
// sf:end
// sf:CROWN|FAR_PALMS+

// (`--crown-light`, `--far-palms`) The far card's shading with these bits in:
// `ft_shade`'s, with the crown lit as a volume of leaves (`--crown-light`,
// `ft_crown`) and the palms drawn as palms (`--far-palms`, `ft_palm`).
fn ft_shade2(in: FtOut) -> vec4<f32> {
    let dpx = dpdx(in.world);
    let dpy = dpdy(in.world);
    let atlas_uv = vec2<f32>(in.uv.x * 0.5 + 0.5, 1.0 - in.uv.y);
    let gx = dpdx(atlas_uv);
    let gy = dpdy(atlas_uv);
    let cy = (in.uv.y - 0.62) / 0.38;
    let r = length(vec2<f32>(in.uv.x, cy));
    let ang = atan2(cy, in.uv.x);
    let lobes = 0.08 * sin(ang * 5.0 + in.seed) + 0.05 * sin(ang * 11.0 + in.seed * 1.7);
    var crown = r < 0.92 + lobes;
    var trunk = in.uv.y < 0.3 && abs(in.uv.x) < 0.07;
    var aaa_c = vec4<f32>(0.0, 1.0, 0.0, -1.0);
    let baked = in.view.x >= 0.0;
    let survey = in.axes.z > 0.0;
    let sp2 = u32(in.dims.z + 0.5);
    let v = normalize(frame.cam_pos.xyz - in.world);
    let toward = normalize(vec3<f32>(v.x, 0.0, v.z) + vec3<f32>(1e-5, 0.0, 0.0));
    let aaa_palm2 = ft_is_aaa_palm(in.tint, sp2, baked) || (!survey && !baked && sp2 == FT_PARK_PALM);
    var aaa_ph2: FtAaaPalm;
// volume:on+
    if (in.view.x == -3.0) {
        crown = in.view.y > 0.0;
        trunk = in.view.y < 0.0;
        aaa_c = vec4<f32>(in.ring, in.view.z);
    } else
// volume:end
    if (survey) {
        crown = true;
        trunk = false;
    } else if (aaa_palm2) {
        aaa_ph2 = ft_aaa_palm(in.uv, in.dims.xy, in.seed, in.right, toward, max(length(dpx), length(dpy)));
        crown = aaa_ph2.frond;
        trunk = aaa_ph2.trunk;
    } else if (SF_AAA_DETAIL) {
        aaa_c = ft_aaa_crown(in.uv, in.seed);
        crown = aaa_c.w >= 0.0;
        let tw = mix(0.056, 0.030, clamp(in.uv.y / 0.48, 0.0, 1.0));
        let fork_t = clamp((in.uv.y - 0.30) / 0.24, 0.0, 1.0);
        let limb_l = in.uv.y >= 0.30 && in.uv.y < 0.54 && abs(in.uv.x + fork_t * 0.22) < mix(0.028, 0.014, fork_t);
        let limb_r = in.uv.y >= 0.32 && in.uv.y < 0.56 && abs(in.uv.x - fork_t * 0.20) < mix(0.026, 0.013, fork_t);
        trunk = (in.uv.y < 0.46 && abs(in.uv.x) < tw) || limb_l || limb_r;
    }
// sf:end
// sf:CROWN&!LOD_FADE|FAR_PALMS&!LOD_FADE+
    let shift = vec2<f32>(0.0);
// sf:end
// sf:CROWN&LOD_FADE|FAR_PALMS&LOD_FADE+
    let shift = vec2<f32>(5.588238 * look.post2.w); // (`--temporal-lod-fade`) the pattern moves every frame
// sf:end
// sf:CROWN|FAR_PALMS+
    let dither = hlod_dither(floor(in.clip.xy) + shift);
    var leaf = vec4<f32>(0.0);
    let a = max(i32(in.view.x), 0);
    let b = max(i32(in.view.y), 0);
    let blend = smoothstep(0.0, 1.0, in.view.z);
    var covered = crown || trunk;
    let fw2 = max(length(dpx), length(dpy));
    if (survey) {
        leaf = ft_park_tap(in, atlas_uv, gx, gy, 0);
        covered = ft_survey_covered(in, leaf.a, dither, fw2);
    } else if (baked) {
        leaf = mix(textureSampleGrad(ft_canopy, kit_sampler, atlas_uv, a, gx, gy),
                   textureSampleGrad(ft_canopy, kit_sampler, atlas_uv, b, gx, gy), blend);
        covered = leaf.a >= 0.34;
    }
    var palm = aaa_palm2;
// sf:end
// sf:FAR_PALMS+
    var ph: FtPalm;
    if (u32(in.size.z + 0.5) == FT_PALM && !baked) {
        palm = true;
        ph = ft_palm(in.uv, in.size.xy, in.seed, in.right, toward, max(length(dpx), length(dpy)));
        crown = ph.frond;
        trunk = ph.trunk;
        covered = crown || trunk;
    }
// sf:end
// sf:CROWN|FAR_PALMS+
    if (!FT_LATE_DISCARD && !covered) {
        discard;
    }
    // discarded after the lighting (see `ft_shade`)
    let faded_out = (FT_LATE_DISCARD && !covered) || (in.fade < 0.999 && dither >= in.fade);
    var n = vec3<f32>(0.0, 1.0, 0.0);
    var albedo = in.tint;
    var ao = select(1.0, 0.7 + 0.3 * in.uv.y, crown);
    if (survey) {
        n = ft_survey_normal(in, atlas_uv, gx, gy);
        albedo = ft_survey_albedo(in, leaf, n, fw2);
        ao = clamp(mix(0.80, 1.0, clamp(in.uv.y * 0.65 + max(n.y, 0.0) * 0.35, 0.0, 1.0)), 0.76, 1.0);
    } else if (baked) {
        let surface = mix(textureSampleGrad(ft_canopy, kit_sampler, atlas_uv, a + FT_NORMALS, gx, gy),
                          textureSampleGrad(ft_canopy, kit_sampler, atlas_uv, b + FT_NORMALS, gx, gy), blend);
        let local = surface.xyz / max(surface.a, 0.01) * 2.0 - 1.0;
        n = normalize(in.right * local.x + vec3<f32>(0.0, local.y, 0.0) + toward * local.z + vec3<f32>(0.0, 1e-4, 0.0));
        albedo = srgb_decode(leaf.rgb / max(leaf.a, 0.01));
    } else if (aaa_palm2) {
        n = aaa_ph2.n;
        albedo = aaa_ph2.albedo;
        ao = aaa_ph2.ao;
    } else if (crown) {
        if (SF_AAA_DETAIL) {
            let up = vec3<f32>(0.0, 1.0, 0.0);
            let upp = normalize(up - toward * dot(up, toward));
            n = normalize(in.right * aaa_c.x + upp * aaa_c.y + toward * aaa_c.z);
            let cluster = st_noise(in.uv * vec2<f32>(9.5, 11.5) + vec2<f32>(in.seed * 2.3, in.seed * 4.1));
            albedo = ft_ca_palette(in.seed, in.tint, in.world.xz) * (0.86 + 0.26 * cluster);
            ao = mix(0.72, 1.0, clamp(0.42 * in.uv.y + 0.58 * max(aaa_c.w, 0.0), 0.0, 1.0));
        } else {
            let z = sqrt(max(0.0, 1.0 - min(r * r, 1.0)));
            n = normalize(in.right * in.uv.x + vec3<f32>(0.0, cy, 0.0) + toward * z);
            albedo = in.tint * (0.75 + 0.25 * st_hash(floor(in.world.xz * 0.7) + in.seed));
        }
    } else {
        n = toward;
        albedo = vec3<f32>(0.09, 0.07, 0.05);
    }
// volume:on+
    if (in.view.x == -3.0) {
        n = in.ring;
        if (crown) {
            albedo *= 0.58 + 0.84 * in.view.z;
            ao = mix(0.64, 1.0, in.view.z);
        }
    }
// volume:end
    var vol = false;
    var sun = vec3<f32>(0.0);
// sf:end
// sf:FAR_PALMS+
    if (u32(in.size.z + 0.5) == FT_PALM && !baked) {
        n = ph.n;
        albedo = ph.albedo;
        ao = ph.ao;
    }
// sf:end
// sf:CROWN+
// volume:off+
    if (!baked && !palm) {
// volume:on+
    // A reconstructed clump already has a surface and a normal. Use
    // look_light and ft_foliage directly, without integrating a second
    // spherical crown along the ray from the old plane.
    if (!baked && !palm && in.view.x != -3.0) {
// volume:end
        if (crown) {
            // (`--crown-light`) the crown as a volume of leaves: its sky light at
            // a leaf medium's albedo (omega / 2) through the leaves above, its sun
            // added after `look_light` (which lays none on it: `lk_leaf_sun`).
            vol = true;
            let base_rho = ft_leaf_r(in.tint, in.seed);
            let rho = select(base_rho, mix(base_rho, ft_ca_palette(in.seed, in.tint, in.world.xz), 0.35), SF_AAA_DETAIL);
            let cv = ft_crown(in.uv, in.size.xy, in.right, v, rho);
            let om = rho * (vec3<f32>(1.0) + FT_LEAF_T_OVER_R);
            albedo = 0.5 * om * (vec3<f32>(1.0) + 0.5 * om / (vec3<f32>(1.0) - om)); // omega / 2, and its multiple scattering
            ao = select(cv.w, cv.w * mix(0.60, 1.0, max(aaa_c.w, 0.0)), SF_AAA_DETAIL);
            sun = cv.xyz;
            lk_leaf_sun = 0.0;
            lk_vis_wrap = 2.0;
        } else {
            ao = 0.65; // the trunk under the crown
        }
    }
// sf:end
// sf:CROWN|FAR_PALMS+
    var s: Surface;
    s.albedo = albedo;
    s.rough = 0.92;
    s.metal = 0.0;
    s.ao = ao;
// sf:end
// sf:CROWN&CLUMP_SWARD|FAR_PALMS&CLUMP_SWARD+
    // (`--clump-sward`) Match distant hill trees, surveyed park woodland & far palms to the
    // grounded DSLR olive-cypress palette so horizon trees never pop neon lime above far turf.
    if (crown || baked || palm) {
        let cs_ft_l = dot(s.albedo, vec3<f32>(0.2126, 0.7152, 0.0722));
        let cs_ft_k = mix(vec3<f32>(0.74, 0.76, 0.92), vec3<f32>(0.54, 0.58, 0.82), smoothstep(0.04, 0.14, cs_ft_l));
        s.albedo = s.albedo * cs_ft_k;
        albedo = s.albedo;
        sun = sun * cs_ft_k * 0.72;
        s.ao = pow(clamp(s.ao, 0.06, 1.0), 1.32);
    }
// sf:end
// sf:CROWN|FAR_PALMS+
    s.n = n;
    s.alpha = 1.0;
    s.env = -1;
    var m: Material;
    m.base = vec4<f32>(1.0);
    m.emissive = vec4<f32>(0.0);
    m.params = vec4<f32>(0.92, 0.0, 0.0, 0.0);
    m.layer = -1;
    m.flags = 0u;
    m.rough_flatten = 0.0;
    m.thin_absorption = 0.0;
    rm_emit = vec3<f32>(0.0);
    let face = normalize(cross(dpx, dpy));
    let fn2 = select(-face, face, dot(face, v) > 0.0);
    var ng2 = select(fn2, normalize(mix(n, vec3<f32>(0.0, 1.0, 0.0), 0.35)), survey || baked);
// volume:on+
    if (in.view.x == -3.0) { ng2 = n; }
// volume:end
    var lit = look_light(s, m, v, in.world, ng2, 0u);
    if (survey) {
        lit = vec4<f32>(ft_survey_post_light(lit.rgb, albedo, n, v, in.world, leaf.a, in.uv.y, in.tint.z), lit.a);
    }
// sf:end
// sf:CROWN+
    if (vol) {
        // the sun through the crown, at the key's shadow and clouds where look_light looked, fogged as it fogged
        lit = vec4<f32>(lit.rgb + look.key.xyz * sun * lk_key_vis * (1.0 - lk_fog_out), lit.a);
        lk_leaf_sun = 1.0;
        lk_vis_wrap = 0.0;
    }
// sf:end
// sf:FOLIAGE&CROWN|FOLIAGE&FAR_PALMS+
    if ((crown || baked) && !vol && !survey) {
        // (`--foliage-light`) the light through the leaves (a volume's crown has it in its phase function)
        lit = vec4<f32>(lit.rgb + ft_foliage(albedo, n, v, in.world), lit.a);
    }
// sf:end
// sf:CROWN|FAR_PALMS+
    if (faded_out) {
        discard;
    }
// sf:end
// sf:TREE_TONE&CROWN|TREE_TONE&FAR_PALMS+
    lit = tree_tone(lit, look.key.w, look.sun.y, lk_fog_out);
// sf:end
// sf:CROWN|FAR_PALMS+
    return lit;
}
// sf:end
// volume:off+
@fragment
fn far_tree_fs(in: FtOut) -> @location(0) vec4<f32> {
// sf:CROWN|FAR_PALMS-
    return ft_shade(in);
// sf:end
// sf:CROWN|FAR_PALMS+
    return ft_shade2(in);
// sf:end
}

@fragment
fn far_tree_fs_ids(in: FtOut) -> IdsOut {
    var out: IdsOut;
// sf:CROWN|FAR_PALMS-
    out.color = ft_shade(in);
// sf:end
// sf:CROWN|FAR_PALMS+
    out.color = ft_shade2(in);
// sf:end
    out.ids = vec2<u32>(0xfffffffeu, 0u);
    return out;
}
// volume:end
// volume:on+
// The two triangles bound the rays only. Intersect a stem and a cluster
// of lobes fixed in the tree's frame, writing their actual surface depth.
// Trees with octahedral depth use their own reconstruction in tree_impostors.
fn ft_lobe(o: vec3f, d: vec3f, centre: vec3f, radii: vec3f) -> vec4f {
    let q = (o - centre) / radii;
    let u = d / radii;
    let a = max(dot(u, u),1e-10);
    let b = dot(q, u);
    let h = b*b - a*(dot(q, q) - 1.0);
    let t = (-b - sqrt(max(0.0, h))) / a;
    return vec4f((q + u*t) / radii, select(1e8, t, h >= 0.0));
}

fn ft_surface(input: FtOut) -> FtOut {
    var out = input;
    let h = max(input.dims.y, 0.3);
    let r = input.stem.w;
    let origin = input.stem.xyz + vec3f(0.0, 0.62*h, 0.0);
    let ray = normalize(input.world - frame.cam_pos.xyz);
    let axes = vec3f(r, max(0.38*h, 0.3), r);
    let o = (input.world-origin) / axes;
    let d = ray / axes;
    let sp = u32(input.dims.z + 0.5);
    let baked = input.view.x >= 0.0;
    if (baked || sp != 0u || ft_is_aaa_palm(input.tint, sp, baked)) {
        // Retain the photographed shape, azimuth blend, measured aspect and
        // species-specific fronds. Give that silhouette the near surface of
        // its ellipsoid, tapering to the stem below the crown.
        var p = o;
        var v = d;
        if (input.axes.z > 0.0) {
            let x = input.axes.xy;
            let z = vec2f(-x.y, x.x);
            p = vec3f(dot(o.xz,x),o.y,dot(o.xz,z)/input.axes.z);
            v = vec3f(dot(d.xz,x),d.y,dot(d.xz,z)/input.axes.z);
        }
        let hit = ft_lobe(p, v, vec3f(0.0), vec3f(1.0));
        if (hit.w < 1e8) { out.world += ray*hit.w; }
        return out;
    }
    let phase = input.seed * 2.39996323;
    let u = vec2f(cos(phase), sin(phase));
    let a = vec3f(u.x,0.0,u.y);
    let b = vec3f(-u.y,0.0,u.x);
    let variation = fract(input.seed * vec4f(0.371,0.712,0.219,0.873));
    // Warp the whole cluster, never discard the nearest lobe after it
    // has hidden another one. A gap can then expose the sky only where
    // the ray misses every part of the crown.
    let plane = o - d * (dot(o,d)/dot(d,d));
    let coord = plane.xy + vec2f(0.47,-0.73)*plane.z + variation.xy;
    let edge = st_noise(coord*7.0);
    let fine = st_noise(coord*27.0);
    let warped = o + plane * (0.14*edge + 0.06*fine - 0.08);
    var hit = ft_lobe(warped,d,0.13*a+vec3f(0.0,0.24,0.0),vec3f(0.69,0.74,0.69));
    let arms = array<vec3f,4>(a,b,-a,-b);
    for (var j=0u; j<4u; j++) {
        let radius = 0.47 + 0.13 * variation[(j+1u)%4u];
        let centre = arms[j]*(0.95-radius) + vec3f(0.0,0.49*variation[j]-0.32,0.0);
        let side = ft_lobe(warped,d,centre,vec3f(radius,0.59,radius));
        if (side.w < hit.w) { hit = side; }
    }
    // Taper upwards. The trunk reaches the ground at its full width.
    let radius = mix(0.054,0.028,clamp((o.y*0.38+0.62)/0.55,0.0,1.0));
    var trunk = ft_lobe(vec3f(o.x,0.0,o.z),vec3f(d.x,0.0,d.z),vec3f(0.0),vec3f(radius,1.0,radius));
    let height = (o.y + d.y*trunk.w)*0.38+0.62;
    if (height < 0.0 || height > 0.56) { trunk.w = 1e8; }
    let bark = trunk.w < hit.w;
    if (bark) { hit = trunk; }
    let found = hit.w < 1e8;
    let s = select(0.0, hit.w, found);
    out.world += ray*s;
    let local = o + d*s;
    // Generic forms have no atlas. Supply the surface to both lighting
    // profiles using the otherwise unused view and normal channels.
    out.ring = normalize(select(vec3f(0.0,1.0,0.0),hit.xyz/axes,found));
    if (found && !bark) {
        let outer = normalize(local/axes + vec3f(0.0,1e-5,0.0));
        out.ring = normalize(mix(out.ring, outer, 0.68));
    }
    let light = clamp(0.48*edge + 0.36*fine + 0.16*max(out.ring.y,0.0),0.0,1.0);
    out.view = vec3f(-3.0,select(0.0,select(1.0,-1.0,bark),found),light);
    out.uv = vec2f(dot(local,input.right),local.y*0.38+0.62);
    return out;
}

struct FtHit { @location(0) color: vec4f, @builtin(frag_depth) depth: f32 };
struct FtHitIds { @location(0) color: vec4f, @location(1) ids: vec2u, @builtin(frag_depth) depth: f32 };
fn ft_lit_surface(input: FtOut) -> FtHit {
    let surface = ft_surface(input);
    let clip = zstab_project(surface.world, frame.view_proj, look.view_proj_rel, frame.cam_pos.xyz, frame.copy_step.z > 0.5, 7u, 0u);
// sf:CROWN|FAR_PALMS-
    let color = ft_shade(surface);
// sf:end
// sf:CROWN|FAR_PALMS+
    let color = ft_shade2(surface);
// sf:end
    return FtHit(color, clamp(clip.z / clip.w, 0.0, 1.0));
}
@fragment
fn far_tree_fs(input: FtOut) -> FtHit { return ft_lit_surface(input); }
@fragment
fn far_tree_fs_ids(input: FtOut) -> FtHitIds {
    let hit = ft_lit_surface(input);
    return FtHitIds(hit.color, vec2u(0xfffffffeu,0u), hit.depth);
}
// volume:end

// ---- `--tree-crowns` (hlod_trees.rs: `CROWN_NEAR_M`, `CROWN_FAR_M`) ----

// The crown card's trunk shows only while its up axis rises at least this
// much (cos of the eye's elevation over the crown: 37 degrees).
const FT_CROWN_TRUNK_RISE: f32 = 0.8;

// The street props' measure of a tree's distance: the 3D distance to its
// bounding sphere (props_cull.wgsl `classify`), the sphere estimated from the
// card's crown and height (an ez-tree's box centre, half its height up, and
// the box's half diagonal) so the hand-over follows the props' own fade.
fn ft_crown_distance(t: FarTree) -> f32 {
    let half = 0.5 * t.height;
    return max(length(t.pos + vec3<f32>(0.0, half, 0.0) - frame.cam_pos.xyz) - length(vec2<f32>(half, t.crown)), 0.0);
}

struct FtCrownCorner {
    p: vec3<f32>,
    uv: vec2<f32>,
    right: vec3<f32>,
    // the card's up axis' rise (1 seen level, 0 from straight above).
    rise: f32,
};

// A card facing the eye about the crown's centre (the old card's crown: an
// ellipsoid of the crown's half width, 0.38 of the height half high, its
// centre 0.62 of the height up). Across: the crown's half width; up the
// card: the ellipsoid's outline seen from the eye's elevation, and below it
// the trunk as far as it shows. uv: the crown's unit disc (below -1 the trunk).
fn ft_crown_card(t: FarTree, c: vec2<f32>) -> FtCrownCorner {
    let centre = t.pos + vec3<f32>(0.0, 0.62 * t.height, 0.0);
    let a = max(t.crown, 0.3);
    let b = max(0.38 * t.height, 0.3);
    let e = normalize(frame.cam_pos.xyz - centre);
    let hl = length(e.xz);
    var right = vec3<f32>(1.0, 0.0, 0.0);
    if (hl > 1e-4) {
        right = vec3<f32>(-e.z, 0.0, e.x) / hl;
    }
    let up = cross(right, e);
    let half_h = sqrt(b * b * hl * hl + a * a * e.y * e.y);
    let trunk = 0.62 * t.height * up.y;
    let y = mix(-max(half_h, trunk), half_h, c.y);
    var k: FtCrownCorner;
    k.p = centre + right * (c.x * a) + up * y;
    k.uv = vec2<f32>(c.x, y / half_h);
    k.right = right;
    k.rise = up.y;
    return k;
}
