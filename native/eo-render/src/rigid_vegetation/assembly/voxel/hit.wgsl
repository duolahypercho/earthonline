// Copyright Epic Games, Inc. All Rights Reserved.
// Use of this file is governed by the Unreal Engine End User License Agreement in ../LICENSE.md
// (https://www.unrealengine.com/eula), unless a custom license from Epic governs your use.
// Modified for Earth Online. See ../UPSTREAM.json for upstream files, changes and licence details.


// Source adaptation of NaniteDataDecode.ush 819-838 and
// NaniteVertexDeformation.ush 512-598. Pose data and material remap belong
// to the caller. This interface assumes prevalidated input records.

struct FigVoxPose {
    row0: vec4<f32>,
    row1: vec4<f32>,
    row2: vec4<f32>,
}
struct FigVoxBlock {
    mask: vec2<u32>,
    start: vec3<i32>,
    maximum: vec3<u32>,
    first: u32,
    bone: u32,
}
struct FigVoxAddress {
    local: vec3<f32>,
    vertex_id: u32,
    previous: vec3<f32>,
    valid: u32,
}
fn fig_vox_signed19(word:u32)->i32 {
    return bitcast<i32>(word << 13u) >> 13u;
}
fn fig_vox_block(w:vec4<u32>, tail:u32)->FigVoxBlock {
    let origin=vec3<i32>(fig_vox_signed19(w.z >> 6u),fig_vox_signed19((w.z >> 25u) | (w.w << 7u)),fig_vox_signed19(w.w >> 12u));
    let hi=vec3<u32>(w.z, w.z >> 2u, w.z >> 4u) & vec3<u32>(3u);
    return FigVoxBlock(reverseBits(w.yx),origin,hi,tail & 65535u, tail >> 16u);
}
fn fig_vox_apply(t:FigVoxPose, pos:vec3<f32>)->vec3<f32> {
    let p=vec4<f32>(pos,1.0);
    return vec3<f32>(dot(t.row0,p),dot(t.row1,p),dot(t.row2,p));
}
fn fig_vox_cofactors(t:FigVoxPose)->mat3x3<f32> {
    return mat3x3<f32>(cross(t.row1.xyz,t.row2.xyz),cross(t.row2.xyz,t.row0.xyz),cross(t.row0.xyz,t.row1.xyz));
}

// Use the winning traversal's checked ordinal for address selection. The
// continuous position stays on the ray in both frames. Depth quantization can
// move an otherwise valid face crossing by up to 1/1024 cell in this fixture.
fn fig_vox_resolve(b:FigVoxBlock, point:vec3f, pitch:f32, now:FigVoxPose, old:FigVoxPose, voxel:u32, traced:bool)->FigVoxAddress {
    var miss:FigVoxAddress;
    let cof=fig_vox_cofactors(now);
    let det=dot(now.row0.xyz,cof[0]);
    if !(abs(det)>1.0e-12 && abs(det)<3.4e38 && pitch>0.0 && pitch<3.4e38) {return miss;}
    let p=cof*(point-vec3f(now.row0.w,now.row1.w,now.row2.w))/det;
    let q=p/pitch-vec3f(b.start);
    var c:vec3u;
    if traced {
        if voxel>=64u {return miss;}
        c=vec3u(voxel,voxel>>2u,voxel>>4u)&vec3u(3u);
        let delta=q-vec3f(c);
        let eps=1.0/1024.0;
        if !all(delta>=vec3f(-eps)) || !all(delta<=vec3f(1.0+eps)) {return miss;}
    } else {
        let cell=floor(p/pitch)-vec3f(b.start);
        if !all(cell>=vec3f(0.0)) || !all(cell<=vec3f(b.maximum)) {return miss;}
        c=vec3u(cell);
    }
    if any(c>b.maximum) {return miss;}
    let bit=c.x+(c.y<<2u)+(c.z<<4u);
    let lane=bit>>5u;
    let mark=1u<<(bit&31u);
    let m=b.mask[lane];
    if (m&mark)==0u {return miss;}
    let lower=countOneBits(m&(mark-1u))+select(0u,countOneBits(b.mask.x),lane==1u);
    let previous=fig_vox_apply(old,p);
    if !all(abs(previous)<vec3f(3.4e38)) {return miss;}
    return FigVoxAddress(p,b.first+lower,previous,1u);
}
fn fig_vox_address_traced(b:FigVoxBlock,point:vec3f,pitch:f32,now:FigVoxPose,old:FigVoxPose,voxel:u32)->FigVoxAddress {
    return fig_vox_resolve(b,point,pitch,now,old,voxel,true);
}
fn fig_vox_address(b:FigVoxBlock,point:vec3f,pitch:f32,now:FigVoxPose,old:FigVoxPose)->FigVoxAddress {
    return fig_vox_resolve(b,point,pitch,now,old,0u,false);
}

struct FigVoxSample {
    // Original triangle and material, occupancy and joint links, weights and counts.
    ids: vec4<u32>,
    distribution: vec4<f32>,
    hit_normal: vec4<f32>,
}
struct FigVoxSurface {
    barycentric: vec3<f32>,
    source_triangle: u32,
    normal: vec3<f32>,
    local_material: u32,
    analytic: vec3<f32>,
    coverage: f32,
    source_joint: u32,
    rank_one: u32,
    valid: u32,
}
fn fig_vox_surface(sampled:FigVoxSample, pose:FigVoxPose, toward_eye:vec3<f32>)->FigVoxSurface {
    var s:FigVoxSurface;
    let hits=sampled.ids.w & 65535u;
    let count=sampled.ids.w >> 16u;
    let cof=fig_vox_cofactors(pose);
    let det=dot(pose.row0.xyz,cof[0]);
    if hits==0u || hits>count || count>1024u || !(abs(det)>0.0) {return s;}
    if (sampled.ids.y & 63u)>=6u || (sampled.ids.y & 0xff80u)!=0u {return s;}
    if !(sampled.distribution.w>=0.0 && sampled.distribution.w<=1.0) {return s;}
    let q=vec2<u32>(sampled.ids.z & 65535u,sampled.ids.z >> 16u);
    if q.x+q.y>65535u {return s;}
    let w=vec2<f32>(q)/65535.0;
    s.barycentric=vec3<f32>(w,1.0-w.x-w.y);
    s.source_triangle=sampled.ids.x;
    s.local_material=sampled.ids.y & 63u;
    s.rank_one=(sampled.ids.y>>6u)&1u;
    s.source_joint=sampled.ids.y>>16u;
    s.coverage=f32(hits)/f32(count);
    let inverse_transpose=transpose(cof)*(1.0/det);
    let n=inverse_transpose*sampled.distribution.xyz;
    let f=inverse_transpose*sampled.hit_normal.xyz;
    if !(dot(n,n)>0.0 && dot(n,n)<3.4e38 && dot(f,f)>0.0 && dot(f,f)<3.4e38) {return s;}
    let axis=normalize(n);
    let face=normalize(f);
    // The CPU treats a tangent dot as front-facing. Allow for roundoff
    // from the inverse-transpose normalization and three-term dot product.
    let tol=4.7683716e-7*dot(abs(axis),abs(toward_eye));
    let facing=select(1.0,-1.0,dot(axis,toward_eye)< -tol);
    s.analytic=axis*(facing*(1.0-2.0*sampled.distribution.w));
    s.normal=face;
    s.valid=1u;
    return s;
}

struct FigVoxMapped {
    uv_meta: vec4f, // uv0, physical metres per UV, handedness
    normal: vec4f,
    tangent: vec4f,
    tint: vec4f,
}
struct FigVoxShading {
    uv: vec2f, dx: vec2f, dy: vec2f,
    normal: vec3f, tangent: vec4f, tint: vec4f, valid: bool,
}
fn fig_vox_mapped(a: FigVoxMapped, posed: FigVoxPose, pixel_m: f32, density_scale: f32) -> FigVoxShading {
    var out: FigVoxShading;
    let cf = fig_vox_cofactors(posed);
    let det = dot(posed.row0.xyz, cf[0]);
    let density = a.uv_meta.z * density_scale;
    if !(abs(det)>1.0e-12 && abs(det)<3.4e38 && density>0.0 && density<3.4e38 && density_scale>0.0 && pixel_m>=0.0 && pixel_m<3.4e38 && abs(a.uv_meta.w)==1.0 && all(abs(a.uv_meta.xy)<vec2f(3.4e38)) && all(abs(a.tint)<vec4f(3.4e38))) { return out; }
    if a.tangent.w!=a.uv_meta.w || a.normal.w!=0.0 || a.tint.w!=1.0 { return out; }
    let parity = select(-1.0,1.0,det>0.0);
    let n = transpose(cf) * a.normal.xyz * parity;
    let nn = dot(n,n);
    if !(nn > 1.0e-24 && nn < 3.4e38) { return out; }
    let normal = n * inverseSqrt(nn);
    let linear = transpose(mat3x3f(posed.row0.xyz,posed.row1.xyz,posed.row2.xyz));
    let t = linear * a.tangent.xyz;
    let tangent = t - normal * dot(normal,t);
    let tt = dot(tangent,tangent);
    if !(tt > 1.0e-20 && tt < 3.4e38) { return out; }
    // A neighbouring pixel may belong to another plant, material or brick.
    let d = min(pixel_m / (density * 1.4142135623730951), 0.125);
    out.uv = a.uv_meta.xy;
    out.dx = vec2f(d,d);
    out.dy = vec2f(-d,d);
    out.normal = normal;
    out.tangent = vec4f(tangent * inverseSqrt(tt),parity * a.uv_meta.w);
    out.tint = a.tint;
    out.valid = true;
    return out;
}

// Return negative for an invalid projection so the mapped decoder rejects the hit.
fn fig_vox_pixel_m(depth_m:f32, pyy:f32, height_px:u32, ortho:bool) -> f32 {
    if !(depth_m>0.0 && depth_m<3.4e38 && abs(pyy)>0.0 && abs(pyy)<3.4e38 && height_px>0u) { return -1.0; }
    let view_pixels=abs(pyy)*f32(height_px)*0.5;
    let pixel_m=select(depth_m,1.0,ortho)/view_pixels;
    if !(pixel_m>0.0 && pixel_m<3.4e38 && view_pixels<3.4e38) { return -1.0; }
    return pixel_m;
}
fn fig_vox_density_scale(t:FigVoxPose)->f32 {
    let linear=transpose(mat3x3f(t.row0.xyz,t.row1.xyz,t.row2.xyz));
    return max(max(length(linear[0]),length(linear[1])),length(linear[2]));
}

// Shading only. The selected depth, material, shadow caster and hit coverage
// are independent of the sampled visible normal.
struct FigVoxFrame {
    normal: vec3f,
    tangent: vec4f,
    valid: u32,
}

// Upper 16 bits of the two sequential PCG mixing rounds. The caller supplies
// the integer viewport pixel and the render view's temporal phase.
fn fig_vox_noise(pixel: vec2u, phase: u32) -> vec2u {
    var p = vec3u(pixel, phase) * 1664525u + vec3u(1013904223u);
    for (var i = 0; i < 2; i++) {
        p.x += p.y * p.z;
        p.y += p.z * p.x;
        p.z += p.x * p.y;
    }
    return p.xy >> vec2u(16u);
}

fn fig_vox_length_ok(n: vec3f) -> bool {
    let q = dot(n, n);
    return q > 1.0e-20 && q < 3.4e38;
}

// Keep the original UV orientation as the normal changes. Exactly opposite
// normals have no unique shortest rotation. Rotate around the old tangent
// there, then reproject to remove residual error.
fn fig_vox_transport(t: vec3f, from_n: vec3f, to_n: vec3f) -> vec3f {
    // A squared bisector avoids cancellation near the opposed-pole cutoff.
    let halfway = from_n + to_n;
    let denom = 0.5 * dot(halfway, halfway);
    var rotated = t;
    if denom > 1.0e-5 {
        rotated -= halfway * (dot(t, halfway) / denom);
    }
    return rotated - to_n * dot(to_n, rotated);
}

// SGGX visible-normal sample in the distribution frame. The density is not
// needed for material evaluation. Zero-width limits can collapse either
// projection, in which case the sampled geometric normal supplies the face.
fn fig_vox_dvis(e: vec2f, widths: vec3f, v: vec3f, fallback: vec3f) -> vec3f {
    let stretched = v * widths;
    if !fig_vox_length_ok(stretched) { return fallback; }
    let azimuth = 6.283185307179586 * e.x;
    let z = 1.0 - 2.0 * e.y;
    let r = sqrt(max(0., 1.0 - z * z));
    let hemisphere = normalize(stretched) + vec3f(r * cos(azimuth), r * sin(azimuth), z);
    if !fig_vox_length_ok(hemisphere) { return fallback; }
    let m = widths * normalize(hemisphere);
    if !fig_vox_length_ok(m) { return fallback; }
    return normalize(m);
}

// Resolve a selected camera hit in the site's scaled frame. Both the view ray
// and the poses are tree-local. The common proper site rotation cancels. Return
// a local frame for the standard prop transform. The caller owns winding.
fn fig_vox_visible_scaled(sampled: FigVoxSample, surf: FigVoxSurface, mapped: FigVoxShading,
                          now: FigVoxPose, view_dir: vec3f, scale: vec3f,
                          pixel: vec2u, phase: u32) -> FigVoxFrame {
    let invalid = FigVoxFrame(vec3f(0.,1.,0.), vec4f(1.,0.,0.,1.), 0u);
    if surf.valid == 0u || !mapped.valid || !all(scale > vec3f(0.)) { return invalid; }
    let cf = fig_vox_cofactors(now);
    let det = dot(now.row0.xyz, cf[0]);
    let raw_axis = (transpose(cf) * sampled.distribution.xyz) * select(-1., 1., det > 0.) / scale;
    let raw_v = view_dir * scale;
    let raw_nt = mapped.normal / scale;
    let raw_tt = mapped.tangent.xyz * scale;
    let raw_face = surf.normal / scale;
    if !fig_vox_length_ok(raw_axis) || !fig_vox_length_ok(raw_v) ||
       !fig_vox_length_ok(raw_nt) || !fig_vox_length_ok(raw_tt) ||
       !fig_vox_length_ok(raw_face) { return invalid; }
    let axis = normalize(raw_axis);
    let nt = normalize(raw_nt);
    let tt = normalize(raw_tt);
    let t = fig_vox_transport(tt, nt, axis);
    if !fig_vox_length_ok(t) { return invalid; }
    let x = normalize(t);
    let basis = mat3x3f(x, cross(axis, x) * mapped.tangent.w, axis);
    let v = normalize(raw_v);
    let face = normalize(raw_face) * select(1., -1., dot(surf.normal,view_dir) < 0.);
    let ratio = sampled.distribution.w;
    let widths = min(vec3f(1.), 2.0 * vec3f(ratio,ratio,1.0-ratio));
    let e = vec2f(fig_vox_noise(pixel, phase)) / 65535.0;
    let local = fig_vox_dvis(e, widths, transpose(basis) * v, transpose(basis) * face);
    let raw_n = basis * local;
    if !fig_vox_length_ok(raw_n) { return invalid; }
    let n = normalize(raw_n);
    let normal = n * scale;
    // The ordinary two-sided material turns its normal toward the eye and
    // retains +U. Face only this transport's source, leaving the sampled
    // distribution axis and the handedness unchanged.
    let source_n = select(nt, -nt, dot(mapped.normal, view_dir) < 0.);
    let tangent = fig_vox_transport(tt, source_n, n) / scale;
    if !fig_vox_length_ok(normal) || !fig_vox_length_ok(tangent) { return invalid; }
    return FigVoxFrame(normalize(normal), vec4f(normalize(tangent), mapped.tangent.w), 1u);
}

fn fig_vox_visible_decoded(sampled: FigVoxSample, surf: FigVoxSurface, mapped: FigVoxShading,
                           now: FigVoxPose, view_dir: vec3f, pixel: vec2u, phase: u32) -> FigVoxFrame {
    return fig_vox_visible_scaled(sampled, surf, mapped, now, view_dir, vec3f(1.), pixel, phase);
}

// Standalone equivalent for callers without an existing decoded PBR frame.
fn fig_vox_visible_frame(sampled: FigVoxSample, mapped: FigVoxMapped, now: FigVoxPose,
                         view_dir: vec3f, pixel: vec2u, phase: u32) -> FigVoxFrame {
    let surface = fig_vox_surface(sampled, now, view_dir);
    let material = fig_vox_mapped(mapped, now, 0., 1.);
    return fig_vox_visible_decoded(sampled, surface, material, now, view_dir, pixel, phase);
}
