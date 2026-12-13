
// sf:PALACE_LAGOON+
// A folded blade or speck of seed fluff from palace/drift.rs. All six
// vertices use the same cell, age and wind displacement. Integer cycles
// per hour keep the motion continuous when the sky clock wraps.
fn palace_drift(pos: vec3<f32>) -> vec3<f32> {
    let cell = round(pos * 4.0);
    let anchor = cell * 0.25;
    let local = pos - anchor;
    let leaf = dot(local, local) > 0.008 * 0.008;
    let seed = st_hash(cell.xz + cell.y * vec2<f32>(7.0, 11.0));
    let rate = st_hash(cell.zx + vec2<f32>(13.0, cell.y));
    let cycles = floor(select(250.0 + 210.0 * rate, 580.0 + 330.0 * rate, leaf));
    let age = fract(fract(skyu.wet.w / 3600.0 * cycles) + seed);
    let phase = 6.2831853 * (age + rate);
    let wind = skyu.wind.xy;
    let breeze = wind * inverseSqrt(9.0 + dot(wind, wind));
    let eddy = vec2<f32>(sin(phase * 2.0), cos(phase * 3.0));
    let drift = breeze * (2.3 * (age - 0.5)) + eddy * select(0.09, 0.20, leaf);
    let fall = select(0.28, 2.24, leaf) * (0.5 - age) + 0.075 * sin(phase * 3.0);
    let centre = anchor + vec3<f32>(drift.x, fall, drift.y);
    // Roll each blade as it falls. Collapse each particle before it
    // returns to its source, and let the smallest motes show in backlight.
    let roll = sin(phase * 5.0) * 0.58;
    let piece = vec3<f32>(local.x, local.y * cos(roll) - local.z * sin(roll),
                          local.z * cos(roll) + local.y * sin(roll));
    let to_mote = centre - frame.cam_pos.xyz;
    let distance_m = max(length(to_mote), 0.001);
    let into_sun = smoothstep(0.28, 0.97, dot(to_mote / distance_m, look.sun.xyz));
    let scale = smoothstep(0.0, 0.15, min(age, 1.0 - age))
              * smoothstep(0.30, 1.10, distance_m)
              * select(0.52 + 0.48 * into_sun, 1.0, leaf);
    return centre + piece * scale;
}
// sf:end
