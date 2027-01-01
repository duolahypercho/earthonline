// Copyright Epic Games, Inc. All Rights Reserved.
// Modified Code under the Unreal Engine EULA (LICENSE.txt).
// Unreal Engine 5.9.0, 3eff67728f3af055923319b71972e86b39cc77bd.
// MonteCarlo.ush:157–214 (Clarberg equal-area sphere mapping).
// LumenRadianceCacheInterpolation.ush:109–204,256–305,344–365,
// 412–414,440–504. LumenIrradianceFieldInterpolation.ush:30–47,
// 80–156,196–315,375–385. Earth keeps three rectangular, wrapped grids.
// Missing resident data is ineligible; callers receive a zero confidence.
// The equal-area map's equator is z=0. Sixteen of its 8x8 centers
// lie on that diamond. With Y up, the original centers miss the horizon
// by at least 11.25 degrees (80 m at 404 m). Orient that same diamond
// toward distant walls. Swapping Y/Z preserves solid angles, is its own
// inverse, and leaves the atlas border and filtering in map space.
fn lrc_basis(v: vec3f, far_bits: i32) -> vec3f {
    return select(v, v.xzy, far_bits != 0);
}
fn lrc_direction(uv: vec2f) -> vec3f {
    let q = uv * 2. - 1.;
    let d = 1. - (abs(q.x) + abs(q.y));
    let r = 1. - abs(d);
    let phi = 0.7853981633974483 * (1. + (abs(q.y)-abs(q.x))/max(r, 1e-20));
    let f = r * sqrt(2. - r*r);
    return vec3f(f * sign(q) * abs(vec2f(cos(phi), sin(phi))), sign(d)*(1.-r*r));
}
fn lrc_uv(v: vec3f) -> vec2f {
    let n = lrc_basis(v, rc.scroll_offset[1].w) * inverseSqrt(max(dot(v,v),1e-20));
    let a = abs(n);
    let r = sqrt(max(1.-a.z,0.));
    let x = min(a.x,a.y)/(max(a.x,a.y)+5.42101086243e-20);
    var phi = .0419038818 - .0251390972*x;
    phi = .0881770665 + phi*x;
    phi = -.2473337333 + phi*x;
    phi = .00615720179 + phi*x;
    phi = .6362265453 + phi*x;
    phi = .00000406758566 + phi*x;
    phi = select(phi,1.-phi,a.x<a.y);
    var q = vec2f(r-phi*r,phi*r);
    if (n.z<0.) { q = 1.-q.yx; }
    return .5 + .5*select(q,-q,n.xy<vec2f(0.));
}

fn lrc_edge(g:vec3f,dims:vec3u)->f32 {
    let t=min(g,vec3f(dims)-1.-g);
    return saturate(min(min(t.x,t.y),t.z));
}
fn lrc_corner(t: u32) -> vec3i {
    return vec3i(i32(t&1u),i32((t>>1u)&1u),i32((t>>2u)&1u));
}
fn lrc_weight(f:vec3f,q:vec3i)->f32 {
    let w=select(1.-f,f,q!=vec3i(0));
    return w.x*w.y*w.z;
}
fn lrc_moments(c:u32,slot:vec3u,dir:vec3f)->vec4f {
    let size=vec2f(f32(RC_VIS_ATLAS_W),f32(RC_VIS_ATLAS_H));
    let uv=rc_probe_atlas_uv(slot,rc.dims_pad[c].xyz,dir,
        f32(RC_VIS_OCT),f32(RC_VIS_TILE),size);
    return textureSampleLevel(rc_vis_tex,rc_samp,uv,i32(c),0.);
}
fn lrc_light(c:u32,slot:vec3u,d:vec3f,directional:bool)->vec4f {
    let size=vec2f(f32(RC_IRR_ATLAS_W),f32(RC_IRR_ATLAS_H));
    let uv=rc_probe_atlas_uv(slot,rc.dims_pad[c].xyz,d,
        f32(RC_IRR_OCT),f32(RC_IRR_TILE),size);
    let layer=i32(c+select(0u,RC_CASCADES,directional));
    return textureSampleLevel(rc_irr_tex,rc_samp,uv,layer,0.);
}
fn lrc_weighted_visibility(delta:vec3f,n:vec3f,distance:f32,m:vec4f)->f32 {
    let wrap = .5+.5*dot(delta*inverseSqrt(max(dot(delta,delta),1e-16)),n);
    var weight=wrap*wrap+.2;
    if (distance>m.x) {
        let variance=abs(m.x*m.x-m.y);
        let gap=distance-m.x;
        let p=variance/max(variance+gap*gap,1e-20);
        weight *= max(p*p*p,.05);
    }
    if (weight<.2) {weight *= (weight*weight)/.04;}
    return max(weight,.0001);
}

// Earth binds the scene only on ray-consuming stages. All other stages
// must defer to their existing non-cache source for the native field.
fn lrc_connected(origin:vec3f, probe:vec3f)->bool{
    /* lrc:visibility */ return false;
}

fn rc_eval_cascade(c:u32, world:vec3f, n:vec3f, v:vec3f)->vec4f {
    let os=rc.origin_spacing[c];
    if (!(os.w>0.)) {return vec4f(0.);}
    let dims=rc.dims_pad[c].xyz;
    let view=rc.frame_rot.xyz-world;
    let bias=.8*saturate(length(view)/os.w);
    let normal=n*inverseSqrt(max(dot(n,n),1e-12));
    let offset=(.2*normal+v*bias)*(.75*os.w*.8);
    let sample_pos=world+offset;
    let g=(sample_pos-os.xyz)/os.w;
    let coverage=lrc_edge(g,dims);
    if (coverage<=0.) {return vec4f(0.);}
    let f=clamp(fract(g),vec3f(.001),vec3f(.999));
    let base=vec3i(floor(g));
    var total=0.;
    var value=vec3f(0.);
    var valid=0.;
    for(var i=0u;i<8u;i++){
        let q=lrc_corner(i);
        let coord=base+q;
        let slot=rc_toroidal_coord(coord+rc.scroll_offset[c].xyz,dims);
        let state=rc_probe_state[rc_probe_flat_idx(c,slot)].published;
        // (-1 revoked by motion, -4 kept from under a mover: still the last whole irradiance)
        if(state.w<.5 && state.w!=-1. && state.w!=-4.){continue;}
        let pos=os.xyz + vec3f(coord)*os.w + state.xyz;
        if(!lrc_connected(world,pos)){continue;}
        let delta=pos-sample_pos;
        let dist=max(length(delta),1e-6);
        let moments=lrc_moments(c,slot,-delta/dist);
        if(!(moments.w>0.)){continue;}
        let sample=lrc_light(c,slot,normal,false);
        if(!(sample.w>0.)){continue;}
        let tri=lrc_weight(f,q);
        let weight=tri*lrc_weighted_visibility(pos-world,normal,dist/os.w,moments);
        value+=weight*sqrt(max(sample.rgb,vec3f(0.)));
        total+=weight;
        valid+=tri;
    }
    if(total<.0001*8.*1.5){return vec4f(0.);}
    let normalized=value/total;
    return vec4f(normalized*normalized,clamp(coverage*valid,0.,1.));
}

fn rc_sample_irradiance(world:vec3f,n:vec3f,v:vec3f)->vec4f {
    var light=vec3f(0.);
    var coverage=0.;
    for(var c=0u;c<RC_CASCADES;c++){
        let tap=rc_eval_cascade(c,world,n,v);
        let w=(1.-coverage)*tap.w;
        light+=w*tap.rgb;
        coverage+=w;
        if(coverage>=1.){break;}
    }
    return vec4f(light/max(coverage,1e-8),coverage);
}

// For the combined irradiance and radiance permutation ProbeTMin is zero.
// UE substitutes 1000 cm before multiplying by the 1.5 reprojection scale.
fn lrc_reproject(world:vec3f,dir:vec3f,probe:vec3f)->vec4f {
    let radius=10.*1.5;
    let p=world-probe;
    let b=dot(p,dir);
    let disc=b*b-dot(p,p)+radius*radius;
    if(disc<=0.){return vec4f(0.);}
    let t=sqrt(disc)-b;
    let ray=p+t*dir;
    let jacobian=radius*dot(ray,dir);
    if(t<=0. || jacobian<=0.){return vec4f(0.);}
    return vec4f(ray,t*t/jacobian);
}
