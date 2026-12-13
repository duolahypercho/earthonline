// World-space smoke for the inspection camera. Stop each ray at opaque scene depth.
struct Lab {
    eye: vec4f,
    forward: vec4f,
    right: vec4f,
    up: vec4f,
    source: vec4f,
    key: vec4f,
}
@group(0) @binding(0) var<uniform> lab: Lab;
@group(0) @binding(1) var depth: texture_depth_2d;

@vertex fn vs(@builtin(vertex_index) i: u32) -> @builtin(position) vec4f {
    return vec4f(vec2f(f32((i << 1u) & 2u), f32(i & 2u)) * 2.0 - 1.0, 0.0, 1.0);
}

fn hash(p: vec3f) -> f32 {
    var q = fract(p * vec3f(0.1031, 0.1030, 0.0973));
    q += dot(q, q.yzx + 33.33);
    return fract((q.x + q.y) * q.z);
}

fn noise(p: vec3f) -> f32 {
    let a = floor(p);
    let f = fract(p);
    let u = f*f*(3.0-2.0*f);
    let x = vec3f(1,0,0);
    let y = vec3f(0,1,0);
    let z = vec3f(0,0,1);
    return mix(mix(mix(hash(a), hash(a+x), u.x), mix(hash(a+y), hash(a+y+x), u.x), u.y),
               mix(mix(hash(a+z), hash(a+z+x), u.x), mix(hash(a+z+y), hash(a+z+y+x), u.x), u.y), u.z);
}

@fragment fn fs(@builtin(position) px: vec4f) -> @location(0) vec4f {
    let uv = px.xy / vec2f(textureDimensions(depth));
    let v = lab.forward.xyz + (2.0*uv.x-1.0)*lab.right.xyz + (1.0-2.0*uv.y)*lab.up.xyz;
    let ray = normalize(v);
    let eye = lab.eye.xyz - lab.source.xyz;
    let b = dot(ray,eye);
    let disc = b*b - dot(eye,eye) + 16.0;
    if (disc <= 0.0) { discard; }
    let d = textureLoad(depth, vec2i(px.xy), 0);
    let far = lab.forward.w;
    let near = lab.eye.w;
    let stop = length(v)*near*far / (near + d*(far-near));
    let start = max(0.0, -b-sqrt(disc));
    let step_m = (min(stop, -b+sqrt(disc))-start)/24.0;
    if (step_m <= 0.0) { discard; }
    let t = lab.source.w;
    var optical = 0.0;
    let jitter = fract(52.982 * fract(dot(px.xy, vec2f(0.06711,0.005837))));
    for (var i = 0; i < 24; i++) {
        let p = eye + ray*(start+(f32(i)+jitter)*step_m);
        let h = p.y+1.3;
        let axis = vec2f(0.28*h + 0.23*sin(h*2.0-t), 0.23*cos(h-t*0.6));
        let r = length(p.xz-axis);
        let shape = smoothstep(0.0,0.45,h)*(1.0-smoothstep(2.2,4.1,h))*
            (1.0-smoothstep(0.05,0.55+0.32*h,r));
        if (shape > 0.0) {
            let q = p*1.65 - vec3f(0.25,1.1,0.13)*t;
            let n = noise(q)*0.65 + noise(q*2.41)*0.25 + noise(q*5.1)*0.1;
            optical += shape*smoothstep(0.28,0.74,n)*step_m;
        }
    }
    let back = pow(max(0.0,dot(ray,lab.key.xyz)),4.0);
    let tint = mix(vec3f(0.12,0.155,0.22),vec3f(0.55,0.53,0.51),lab.key.w);
    return vec4f(tint*(0.75+0.65*back), 1.0-exp(-optical*lab.right.w));
}
