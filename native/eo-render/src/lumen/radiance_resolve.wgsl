// Copyright Epic Games, Inc. All Rights Reserved.
// Modified Code under the Unreal Engine EULA (LICENSE.txt).
// Unreal Engine 5.9.0, 3eff67728f3af055923319b71972e86b39cc77bd.
// LumenRadianceCacheInterpolation.ush:109–204,256–305,344–365,
// 412–414,440–504. Full eight-corner reprojection, zero clipmap dither.
// UE uses the unshifted receiver and consumes all remaining transparency
// (:511–524). Earth keeps its full primary TLAS lighting, so unallocated
// trilinear weight can use that existing response. Never normalize surviving
// probes. A blocker, stale owner, failed projection or incompatible class
// still vetoes the entire replacement. Keep the trace offset for visibility.
fn lrc_observe(i:u32) {
    // lrc:observe
}
// Earth adapter. RGB already contains the accepted trilinear weights and
// parallax Jacobians. Only spatial weight, not the Jacobian, consumes coverage.
fn lrc_apply(hardware:vec3f,tap:vec4f)->vec3f{
    let residual=hardware*(1.-tap.w);
    // lrc:applied
    return tap.rgb+residual;
}
// An interpolated owner tag can lose a small positive weight. Verify every
// contributing texel before reading a filtered direction from the same tile.
// Keep the hardware depth-class check below as an independent guard.
fn lrc_direction_veto(c:u32,slot:vec3u,d:vec3f,hit:bool)->u32{
    let grid=vec2f(1.)+lrc_uv(d)*f32(RC_IRR_OCT)-.5;
    let start=vec2i(vec2u(slot.y*rc.dims_pad[c].x+slot.x,slot.z)*RC_IRR_TILE)+vec2i(floor(grid));
    for(var j=0u;j<4u;j++){
        let q=vec2i(i32(j&1u),i32(j>>1u));
        let w=select(1.-fract(grid),fract(grid),q!=vec2i(0));
        if(w.x*w.y<=0.){continue;}
        if(textureLoad(rc_irr_tex,start+q,i32(c),0).w>1.5){return 57u;}
        let z=textureLoad(rc_irr_tex,start+q,i32(c+RC_CASCADES),0).w;
        if((hit && (!(z>0.)||z>rc.frame_rot.w))||(!hit && z!=65504.)){return 44u;}
    }
    return 0u;
}
fn lrc_gather(world:vec3f,o:vec3f,d:vec3f,h:RtHit)->vec4f{
    lrc_observe(38u);
    if(h.lrc_dynamic){lrc_observe(57u);return vec4f(0.);}
    if(h.hit && ((h.flags&(RT_F_GLASS|RT_HF_WATER|RT_HF_PERSON|RT_HF_FOLIAGE))!=0u || any(h.emissive>vec3f(0.)))){
        lrc_observe(40u);
        return vec4f(0.);
    }
    for(var c=0u;c<RC_CASCADES;c++){
        let os=rc.origin_spacing[c];
        if(!(os.w>0.)){continue;}
        let dims=rc.dims_pad[c].xyz;
        let g=(world-os.xyz)/os.w;
        if(lrc_edge(g,dims)<=0.){continue;}
        let distance=sqrt(3.)*os.w;
        if(h.hit&&h.t<distance){lrc_observe(41u);return vec4f(0.);}
        let f=fract(g);
        let base=vec3i(floor(g));
        var light=vec3f(0.);
        var coverage=0.;
        var partial=false;
        // Every corner's tests before any corner's ray: a later veto would throw the rays
        // away, and every veto gives the same zero.
        var probes=array<vec3f,8>();
        var shoot=0u;
        for(var i=0u;i<8u;i++){
            let q=lrc_corner(i);
            let weight=lrc_weight(f,q);
            if(weight<=0.){continue;}
            let coord=base+q;
            let slot=rc_toroidal_coord(coord+rc.scroll_offset[c].xyz,dims);
            let state=rc_probe_state[rc_probe_flat_idx(c,slot)].published;
            if(state.w == -1.){lrc_observe(56u);return vec4f(0.);}
            if(state.w<.5){
                // The cell is empty or ordinary geometric coverage failed.
                // Do not read any texel or position from its previous owner.
                lrc_observe(select(select(58u,59u,state.w == -2.),60u,state.w == -3.));
                partial=true;
                continue;
            }
            let probe=os.xyz+vec3f(coord)*os.w+state.xyz;
            let ray=lrc_reproject(world,d,probe);
            if(!(ray.w>0.)){lrc_observe(43u);return vec4f(0.);}
            let veto=lrc_direction_veto(c,slot,ray.xyz,h.hit);
            if(veto!=0u){lrc_observe(veto);return vec4f(0.);}
            let sample=lrc_light(c,slot,ray.xyz,true);
            let depth=sample.w;
            if((h.hit && (!(depth>0.)||depth>rc.frame_rot.w))||(!h.hit&&depth<65504.)){
                lrc_observe(44u);
                return vec4f(0.);
            }
            probes[i]=probe;
            shoot|=1u<<i;
            light+=sample.rgb*(weight*ray.w);
            coverage+=weight;
        }
        while(shoot!=0u){
            let i=firstTrailingBit(shoot);
            shoot&=shoot-1u;
            let delta=probes[i]-o;
            let span=length(delta);
            if(span>1e-5&&rt_blocked(o,delta/span,0.,span)){
                lrc_observe(45u);
                return vec4f(0.);
            }
        }
        if(!(coverage>0.)){lrc_observe(42u);return vec4f(0.);}
        if(partial){lrc_observe(61u);}
        lrc_observe(39u);
        if(h.hit){lrc_observe(47u);}
        return vec4f(light,select(1.,saturate(coverage),partial));
    }
    lrc_observe(46u);
    return vec4f(0.);
}
