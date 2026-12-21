// sf:TRIM_SHEETS+
// Priority 8 (`--trim-sheets`): Shared 4K Architectural Trim Sheet evaluation.
//
// Applies the exact beveled 8-strip architectural trim profile (eo-assets `trim_sheet.rs`)
// across building base plinths, floor-to-floor limestone cornices / belt courses, roof
// parapet coping with recessed water-drip reveal, and chamfered granite street kerbs.
// Anti-aliased smoothly by pixel footprint `fw` so zero moire appears at distance.

fn trim_bevel_eval(v_raw: f32, bv: f32, drip: bool, u_m: f32, joint_span_m: f32, fw: f32) -> vec4<f32> {
    // Returns (slope_y, slope_x, curvature 0..1, ao 0.25..1.0).
    let v = clamp(v_raw, 0.0, 1.0);
    let aa = clamp(1.0 - smoothstep(0.015, 0.14, fw), 0.0, 1.0);
    var sy = 0.0;
    var curv = 0.5;
    var occ = 1.0;
    if (v < bv) {
        let t = v / bv;
        let sm = t * t * (3.0 - 2.0 * t);
        let peak = clamp(1.0 - abs(t - 0.85) / 0.25, 0.0, 1.0);
        sy = 0.72 * (1.0 - sm * 0.55);
        curv = 0.55 + 0.42 * peak;
        occ = 0.88 + 0.12 * sm;
    } else if (v > 1.0 - bv) {
        let t = (1.0 - v) / bv;
        let sm = t * t * (3.0 - 2.0 * t);
        let peak = clamp(1.0 - abs(t - 0.85) / 0.25, 0.0, 1.0);
        sy = -0.72 * (1.0 - sm * 0.55);
        curv = 0.55 + 0.42 * peak;
        occ = 0.66 + 0.34 * sm;
    }
    if (drip) {
        let g_center = 1.0 - bv - 0.09;
        let dv = (v - g_center) / 0.055;
        if (abs(dv) < 1.0) {
            let d2 = 1.0 - dv * dv;
            sy = sy + dv * 0.85;
            curv = clamp(0.5 - 0.46 * d2, 0.02, 1.0);
            occ = clamp(occ * (1.0 - 0.62 * d2), 0.28, 1.0);
        }
    }
    var sx = 0.0;
    if (joint_span_m > 0.2) {
        let jt = fract(u_m / joint_span_m);
        let jd = min(jt, 1.0 - jt);
        let jw = (1.0 - smoothstep(0.004, 0.018 + fw * 0.06, jd)) * aa;
        if (jw > 0.005) {
            sx = select(0.55, -0.55, jt < 0.5) * jw;
            occ = clamp(occ * (1.0 - 0.38 * jw), 0.25, 1.0);
            curv = clamp(curv - 0.30 * jw, 0.02, 1.0);
        }
    }
    return vec4<f32>(sy * aa, sx * aa, mix(0.5, curv, aa), mix(1.0, occ, aa));
}

// sf:end
// sf:PCG_OPENING_TRIM+
// See eo-kit::pcg::opening_trim. A positive origin denotes an ordinary
// appearance. For tagged plans the low 20 bits still hold the origin.
// Only the building's own stored floor and certified courses may drive
// the middle profile. The terrain height still controls the plinth.
fn trim_kit_age(kind: u32, role: u32, group_index: u32, flags: u32, dist: f32) -> vec4<f32> {
    // Only the physical near and mid kit rungs. The facade-test envelope
    // can borrow the near role and paint a different grid later in draw.
    if (dist <= 180.0 && kind == 5u && (role == 4u || role == 5u)
        && (flags & (F_GLASS | F_BLEND | F_STREET | F_VERTEX_COLOUR)) == 0u
        && (fa_run() & 256u) == 0u && group_index < arrayLength(&fa_ages)) {
        let packed = fa_ages[group_index];
        if (fa_trim_tagged(packed.w) && packed.y >= 0.0 && packed.y < 512.0) {
            return packed;
        }
    }
    return vec4<f32>(0.0);
}

fn trim_ledge_offset(age: vec4<f32>, y: f32) -> f32 {
    let code = (bitcast<u32>(age.w) - 0xa0000000u) >> 20u;
    let first = 2.75 + 0.25 * f32(code >> 7u);
    let pitch = 2.5 + 0.125 * f32((u32(age.y) >> 4u) & 15u);
    let height = y - age.z - first;
    let i = round(height / pitch);
    if (i < 0.0 || i > 6.0) { return 1.0; }
    if ((code & (1u << u32(i))) == 0u) {
        return 1.0;
    }
    return height - i * pitch;
}

// sf:end
// sf:TRIM_SHEETS+
fn trim_sheet_apply_wall(
    s: ptr<function, Surface>,
    world: vec3<f32>,
    n: vec3<f32>,
    fr: FaFrame,
    dpx: vec3<f32>,
    dpy: vec3<f32>,
    bldg_base_y: f32,
    bldg_top_y: f32,
    dist: f32,
// sf:end
// sf:PCG_OPENING_TRIM+
    age: vec4<f32>,
    ground_y: f32,
// sf:end
// sf:TRIM_SHEETS+
) {
    if (abs(n.y) > 0.55 || dist > 180.0) {
        return;
    }
    let fade = 1.0 - smoothstep(110.0, 180.0, dist);
    let fw = max(length(dpx), length(dpy));
    let h_above = max(world.y - bldg_base_y, 0.0);
    let h_below_top = max(bldg_top_y - world.y, 0.0);
    let u_m = dot(world, fr.t);

    // 1. Chamfered honed dark California granite building plinth (0.02..1.08 m above sidewalk).
    if (h_above > 0.02 && h_above < 1.10) {
        let v = (1.10 - h_above) / 1.08;
        let tv = trim_bevel_eval(v, 0.16, true, u_m, 1.20, fw);
        let mask = smoothstep(0.02, 0.07, h_above) * (1.0 - smoothstep(1.02, 1.10, h_above)) * fade;
        let granite = vec3<f32>(0.12, 0.125, 0.13) * (0.86 + 0.28 * st_noise(world.xz * 3.8));
        let edge_wear = clamp((tv.z - 0.50) * 2.6, 0.0, 1.0);
        (*s).albedo = mix((*s).albedo, mix(granite, granite * 1.65 + vec3<f32>(0.08), edge_wear * 0.72), mask * 0.92);
        (*s).rough = mix((*s).rough, mix(0.42, 0.24, edge_wear * 0.65), mask * 0.88);
        (*s).ao = (*s).ao * mix(1.0, tv.w * 0.82, mask * 0.96);
        (*s).n = normalize((*s).n + (fr.t * tv.y + fr.b * tv.x) * (0.95 * mask));
        return;
    }

    // 2. Precast roof parapet coping + deep drip reveal (top 0.72 m of facade).
    if (bldg_top_y > bldg_base_y + 3.2 && h_below_top < 0.72) {
        let v = h_below_top / 0.72;
        let tv = trim_bevel_eval(v, 0.18, true, u_m, 1.35, fw);
        let mask = (1.0 - smoothstep(0.62, 0.72, h_below_top)) * fade;
        let coping = vec3<f32>(0.34, 0.31, 0.27);
        let edge_wear = clamp((tv.z - 0.50) * 2.6, 0.0, 1.0);
        (*s).albedo = mix((*s).albedo, coping * (1.0 + 0.42 * edge_wear), mask * 0.90);
        (*s).rough = mix((*s).rough, mix(0.56, 0.34, edge_wear * 0.60), mask * 0.84);
        (*s).ao = (*s).ao * mix(1.0, tv.w * 0.80, mask * 0.96);
        (*s).n = normalize((*s).n + (fr.t * tv.y + fr.b * tv.x) * (0.95 * mask));
        return;
    }

// sf:end
// sf:PCG_OPENING_TRIM+
    // Planned infill uses the authored slab-ledge section. Reuse the
    // shared bevel and block joints on the scanned finish. Retain the
    // physical pigment, roughness, existing AO and all aperture geometry.
    if (age.w < 0.0) {
        // Skip the old 3.65 m pattern even on a protected wall. A
        // zero-payload stamp issues no replacement courses anywhere.
        if ((bitcast<u32>(age.w) & 0x07f00000u) == 0u || (*s).rough <= 0.35) { return; }
        let dy = trim_ledge_offset(age, world.y);
        if (dy >= -0.12 && dy <= 0.07) {
            // Keep the entire relief above the existing 2.4 m clearance
            // on rising ground. The course itself remains level.
            let clearance = world.y - dy - max(age.z, max(bldg_base_y, ground_y));
            let relief = fade * smoothstep(2.52, 2.71, clearance);
            if (dy < -0.08) {
                // A 40 mm shadow strip vanishes by a one-pixel footprint.
                let fy = max(abs(dpx.y), abs(dpy.y));
                let contact = smoothstep(-0.12, -0.095, dy) * (1.0 - smoothstep(-0.095, -0.08, dy))
                    * (1.0 - smoothstep(0.015, 0.04, fy)) * relief;
                (*s).ao = (*s).ao * (1.0 - 0.46 * contact);
            } else {
                let tv = trim_bevel_eval((0.07 - dy) / 0.15, 0.20, true, u_m, 1.10, fw);
                let mask = smoothstep(-0.08, -0.065, dy) * (1.0 - smoothstep(0.055, 0.07, dy)) * relief;
                (*s).ao = (*s).ao * mix(1.0, tv.w, mask);
                (*s).n = normalize((*s).n + (fr.t * tv.y + fr.b * tv.x) * (0.98 * mask));
            }
        }
        return;
    }

// sf:end
// sf:TRIM_SHEETS+
    // 3. Floor-to-floor sculpted beveled limestone cornice / stringcourse belt every 3.65 m
    // with bright top bevel, ashlar block joints, and deep recessed cast-shadow drip reveal below.
    // Guard `(*s).rough > 0.35` keeps cornices strictly on masonry spandrels (never across procedural glass).
    if (h_above > 2.4 && (*s).rough > 0.35) {
        let storey_f = fract((h_above - 3.15) / 3.65) * 3.65;
        if (storey_f < 0.54) {
            let v = 1.0 - storey_f / 0.54;
            let tv = trim_bevel_eval(v, 0.20, true, u_m, 1.10, fw);
            let mask = smoothstep(0.0, 0.03, storey_f) * (1.0 - smoothstep(0.49, 0.54, storey_f)) * fade;
            let warm_stone = mix(vec3<f32>(0.24, 0.22, 0.19), vec3<f32>(0.54, 0.49, 0.41), clamp(tv.w, 0.0, 1.0));
            let edge_wear = clamp((tv.z - 0.50) * 2.6, 0.0, 1.0);
            (*s).albedo = mix((*s).albedo, warm_stone * (1.0 + 0.36 * edge_wear), mask * 0.90);
            (*s).rough = mix((*s).rough, mix(0.54, 0.32, edge_wear * 0.62), mask * 0.82);
            (*s).ao = (*s).ao * mix(1.0, tv.w * 0.72, mask * 0.98);
            (*s).n = normalize((*s).n + (fr.t * tv.y + fr.b * tv.x) * (0.98 * mask));
        } else if (storey_f < 0.78) {
            // Soft cast-shadow reveal directly beneath each projecting cornice ledge.
            let under_sh = (1.0 - smoothstep(0.54, 0.78, storey_f)) * fade;
            (*s).ao = (*s).ao * (1.0 - 0.46 * under_sh);
            (*s).albedo = (*s).albedo * (1.0 - 0.28 * under_sh);
        }
    }
}

fn trim_sheet_apply_kerb(s: ptr<function, Surface>, world: vec3<f32>, n: vec3<f32>, dpx: vec3<f32>, dpy: vec3<f32>, dist: f32) {
    // Chamfered California granite kerb face (vertical / beveled curb faces on streets).
    if (abs(n.y) > 0.72 || dist > 95.0) {
        return;
    }
    let fade = 1.0 - smoothstep(55.0, 95.0, dist);
    let fw = max(length(dpx), length(dpy));
    let fr = fa_frame(n);
    let u_m = dot(world, fr.t);
    let v = clamp(fract(world.y * 5.2), 0.0, 1.0);
    let tv = trim_bevel_eval(v, 0.22, false, u_m, 1.50, fw);
    let edge_wear = clamp((tv.z - 0.55) * 2.2, 0.0, 1.0);
    (*s).albedo = (*s).albedo * (1.0 + 0.14 * edge_wear * fade);
    (*s).rough = clamp((*s).rough - 0.14 * edge_wear * fade, 0.32, 0.96);
    (*s).ao = (*s).ao * mix(1.0, tv.w, fade * 0.75);
    (*s).n = normalize((*s).n + (fr.t * tv.y + fr.b * tv.x) * (0.48 * fade));
}
// sf:end
