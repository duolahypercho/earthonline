// Ray through the scan's mineral fraction. The two rotated charts share a
// physical travel distance. Use the engine's resident RHM mip and VT policy.
fn ol_intersection(uv:vec2f, gx:vec2f, gy:vec2f, travel:vec2f, layer:i32, rand:f32, steps:u32) -> f32 {
    var t0=0.;
    var diff0=0.;
    let inc = .58 / f32(steps);
    for(var i=0u;i<=steps;i++){
        let t = select(.20 + (f32(i) + .22 + .56 * rand) * inc, .80, i == steps);
        // The original texture baker computes AO from height differences
        // at two scales (1.35 and 0.85). Recover local relief around the
        // midplane, with a smaller substrate term from roughness.
        let material=cc0_sample_rhm(uv+travel*t,layer,gx,gy).xy;
        let h=clamp(.50+(material.y-.84)/2.20+.18*(.93-material.x),.21,.78);
        let diff=1.-h-t;
        if (diff<=0.) {
            if (i==0u) {return clamp(1.-h,0.,t);}
            let frac=diff0/max(diff0-diff,.00001);
            return mix(t0,t,clamp(frac,0.,1.));
        }
        t0=t;
        diff0=diff;
    }
    return .80;
}

fn ol_chart_hit(uv:vec2f,gx:vec2f,gy:vec2f,travel:vec2f,layer:i32,jitter:f32,steps:u32)->f32 {

// sf:HEX_TILING+
    if (max(length(gx), length(gy)) >= .095) {
        return ol_intersection(uv, gx, gy, travel, layer, jitter, steps);
    }
    let st = uv * (3.4641016 / 1.65);
    let sk = vec2<f32>(st.x, -0.57735027 * st.x + 1.15470054 * st.y);
    let b = floor(sk);
    let fr = fract(sk);
    let z = 1.0 - fr.x - fr.y;
    var v0 = b;
    var v1 = b + vec2<f32>(0.0, 1.0);
    var v2 = b + vec2<f32>(1.0, 0.0);
    var bw = vec3<f32>(z, fr.y, fr.x);
    if (z <= 0.0) {
        bw = vec3<f32>(-z, 1.0 - fr.y, 1.0 - fr.x);
        v0 = b + vec2<f32>(1.0, 1.0);
        v1 = b + vec2<f32>(1.0, 0.0);
        v2 = b + vec2<f32>(0.0, 1.0);
    }

    let share=cc0_hex_weights(vec3f(.5),bw);
    let ids=array<vec2f,3>(v0,v1,v2);
    var hit=0.;
    for(var cell=0u;cell<3u;cell++){
        if(share[cell]<=0.){continue;}
        let offset=cc0_hex_hash2(ids[cell]);
        let spin=u32(floor(offset.x*3.))%3u;
        hit+=share[cell]*ol_intersection(cc0_rot2(uv,spin)+offset,cc0_rot2(gx,spin),cc0_rot2(gy,spin),cc0_rot2(travel,spin),layer,jitter,steps);
    }
    return hit;
// sf:HEX_TILING-
    return ol_intersection(uv, gx, gy, travel, layer, jitter, steps);
// sf:end

}
fn ol_relief(base:Cc0Tap,world:vec3f,normal:vec3f,dx:vec3f,dy:vec3f,layer:i32,off:f32,fade:f32) -> Cc0Tap {
    if (fade<.005){return base;}
    let bare=1.-cs_classify_pbr(base.alb.rgb,base.rough).grass_cover;
    // Keep full parallax in visible openings. Fade work on a
    // sub-pixel ray and on the secondary layer near a pure substrate.
    let k=fade*smoothstep(.30,.86,bare);
    if(k<.012){return base;}
    let v=normalize(frame.cam_pos.xyz-world);
    let nv=max(.18,dot(normal,v));
    // 4.8 mm total relief. Bound horizontal travel on grazing slopes.
    let travel=(normal*nv-v).xz*(.0048*k/nv);
    let footprint=max(1e-8,max(dot(dx.xz,dx.xz),dot(dy.xz,dy.xz)));
    let resolved=smoothstep(.25,2.25,dot(travel,travel)/footprint);
    if(resolved<=.002){return base;}
    let drift=travel*resolved;
    let p=world.xz;
    let w = select(0., cs_pbr_blend_w(p, CS_PBR_TILE_M, off), cc0_on(CC0_RUN_TILING));
    let hcell=vec2u(vec2i(floor(p*840.)));
    var bits=(hcell.x*0x9e3779b9u)^(hcell.y*0x85ebca6bu);
    bits=(bits^(bits>>16u))*0x7feb352du;
    let jitter=f32((bits^(bits>>15u))&65535u)/65536.;
    let steps=3u+u32(3.*(1.-min(nv,1.)));
    var hit=0.;
    let phase_base=select(0u,1u,1.-w<=.001);
    let phase_end=select(2u,1u,w<=.001);
    for (var i=phase_base;i<phase_end;i++){
        let phase=i==1u;
        let weight=select(1.-w,w,phase);

        let period=CS_PBR_TILE_M*select(1.,1.23,phase);
        let angle=off*1.31+select(0.,.68,phase);
        let shift=vec2f(off*.37,off*.71)+select(vec2f(0.),vec2f(.43,.29),phase);
        let rot=mat2x2f(vec2f(cos(angle),sin(angle)),vec2f(-sin(angle),cos(angle)));
        let uv=cs_pbr_oct_uv(p,period,angle,shift);
        let grad = cc0_grad_scale() / period;
        hit+=weight*ol_chart_hit(uv,(rot*dx.xz)*grad,(rot*dy.xz)*grad,(rot*drift)/period,layer,jitter,steps);
    }
    // The same hit displaces color, normal, occlusion, roughness and height.
    let result = cc0_sward_chart_tap(p + drift * hit, dx.xz, dy.xz, layer, CS_PBR_TILE_M, off, distance(frame.cam_pos.xyz, world));
    return result;
}

// Local to cs_apply_ground so the conventional canopy blend can run first.
struct OlBed {
    color: vec3f,
    slope: vec3f,
    ao: f32,
    rough: f32,
    amount: f32,
}

fn ol_bed(p:vec2f, fw:f32, field:CsField, earth:f32, scan:vec3f, slope:vec3f,
                     cavity:f32, roughness:f32, amount:f32) -> OlBed {
    let fine=1.-smoothstep(.00068,.0026,fw);
    let fleck=cs_noise2(cs_turn(p*12.8,.61),0xa2c1u)-.5;
    let grain=cs_noise2(cs_turn(p*107.,.29)+fleck*.74,0x1bc1u)-.5;
    var grit=vec2f(0.);
    if(fine>.001){grit=cs_noise2(cs_turn(p*409.,.83)+grain*.86,0x89fu)-.5;}
    let micro=(.65*grain.x+.44*grit.x*fine);
    let open=smoothstep(.16,.83,earth+.33*fleck.y+.47*(.74-cavity)+.22*grain.y);
    let dry=clamp(.44+.66*fleck.x+.15*field.stress-.24*field.moisture,0.,1.);
    let woody=smoothstep(.20,.52,.67*grain.y+fleck.x+.34*grit.y*fine);
    let lum=dot(scan,vec3f(.21,.72,.07));
    let value=clamp(.72+lum*3.47+.47*(cavity-.74)+micro*.76,.50,1.57);
    let soil=mix(vec3f(.056,.035,.019),vec3f(.134,.094,.052),dry);
    let roots=mix(vec3f(.044,.062,.021),vec3f(.102,.082,.037),clamp(dry*.54+woody*.55,0.,1.));
    var color=mix(roots,soil,open)*value;
    color=mix(color,scan*vec3f(1.04,.93,.77),.13+.10*open);
    var relief=vec2f(grain.y-grit.x*fine,grain.x+grit.y*fine)*(.096+.096*open);
    // Small fragments of cut blades resting in the thatch. Randomly
    // oriented, curled and antialiased in millimetres at the surface.
    if (fine>.002) {
        let u=cs_turn(p*30.,.59);
        let cell=floor(u);
        let seed=cs_corner2(vec2i(cell),0x7ffabu);
        let z=cs_corner2(vec2i(cell),0x9de21u);
        let axis=normalize(seed-vec2f(.5)+vec2f(.0001,.0003));
        let dir=vec2f(-axis.y,axis.x);
        let offset=fract(u)-.5-(z-.5)*.30;
        let t=dot(offset,axis)/(.155+.18*z.x);
        let crosswise=dot(offset,dir)+(.068*(z.y-.5))*(t*t-.45);
        let halfw=(.012+.020*seed.y)*clamp(1.-.55*t*t,0.,1.);
        let aa=max(.003,fw*19.);
        let ends=1.-smoothstep(.78,1.,abs(t));
        let exposed=fine*ends*smoothstep(.09,.7,seed.x+fleck.y*.48);
        let stem=(1.-smoothstep(halfw-aa,halfw+aa,abs(crosswise)))*exposed;
        let contact=(1.-smoothstep(halfw,halfw+.03+aa,abs(crosswise-.024)))*exposed;
        let fiber=mix(vec3f(.054,.083,.020),vec3f(.24,.166,.069),smoothstep(.03,.97,z.y));
        color=mix(color*(1.-.38*contact),fiber*(.86+.31*seed.y+.19*t),stem*.91);
        relief+=cs_turn(dir,-.59)*stem*clamp(crosswise*12.,-.25,.25);
    }
    return OlBed(color, normalize(slope + vec3f(relief.x, 0., relief.y)),
        clamp(cavity + .06 + .18 * micro, .48, 1.),
        clamp(roughness * .55 + .365 + .08 * open - .04 * micro, .61, .97), amount);
}
