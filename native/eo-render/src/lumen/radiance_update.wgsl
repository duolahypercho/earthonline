// Copyright Epic Games, Inc. All Rights Reserved.
// Modified Code under the Unreal Engine EULA (LICENSE.txt).
// Unreal Engine 5.9.0, 3eff67728f3af055923319b71972e86b39cc77bd.
// LumenRadianceCacheHardwareRayTracing.usf:311–443 (uniform ray tile),
// LumenRadianceCache.usf:148–302,1197–1286,1305–1460 (relocation,
// cosine convolution, depth moments and backface validity).
// Earth has a TLAS and no global distance field. Estimate clearance with
// six axial queries. Reject offsets reached only by crossing a surface.
fn lrc_observe(i:u32) {
    // lrc:observe
}

// A state with a whole value in the atlas: traced, revoked by motion (-1), or kept (-4).
fn lrc_held(w:f32)->bool{return w>=.5||w==-1.||w==-4.;}
// The share of a new trace a held probe takes. `rc.params.x` is one frame's share
// (radiance_host.rs `ease`). A revoked probe is traced again the next frame; any other comes
// round after all the probes have.
fn lrc_ease(w:f32)->f32{
    let one=rc.params.x;
    if(!(one>0.)){return 1.;}
    if(w==-1.){return one;}
    return 1.-pow(max(1.-one,0.),ceil(16128./max(f32(rc.update_counts.x),1.)));
}

// (movers do not move a probe: a car driving past would empty its history each time)
fn lrc_clearance(o:vec3f,limit:f32)->f32 {
    var nearest=limit;
    for(var i=0u;i<6u;i++){
        var d=vec3f(0.);
        d[i/2u]=select(-1.,1.,(i&1u)!=0u);
        let h=rt_hit_ex(o,d,0.,limit,false,limit+1.);
        if(h.hit&&!h.lrc_dynamic){nearest=min(nearest,h.t);}
    }
    return nearest;
}
fn lrc_shift(i:u32,cell:f32)->vec3f {
    let c=vec3u(i%4u,(i/4u)%4u,i/16u);
    return (vec3f(c)*(2./3.)-1.)*(.25*cell);
}
var<workgroup> lrc_dist:array<f32,64>;
var<workgroup> lrc_move:u32;
@compute @workgroup_size(64)
fn lrc_relocate(@builtin(workgroup_id) wid:vec3u,@builtin(local_invocation_index) i:u32){
    let entry=rc_update_list[wid.x];
    let index=rc_probe_flat_idx_u(rc_stage_u,entry.x,entry.yzw);
    let cell=rc_stage_u.origin_spacing[entry.x].w;
    let o=rc_probe_base_world_u(rc_stage_u,entry.x,entry.yzw);
    let minimum=.05*cell;
    if(i==0u){lrc_move=u32(lrc_clearance(o,cell)<minimum);}
    workgroupBarrier();
    if(lrc_move!=0u){
        let shift=lrc_shift(i,cell);
        let len=length(shift);
        var distance=0.;
        if(!rt_blocked(o,shift/len,0.,len)){distance=lrc_clearance(o+shift,cell);}
        lrc_dist[i]=distance;
    }
    workgroupBarrier();
    if(i==0u){
        var next=vec3f(0.);
        if(lrc_move!=0u){
            var best=minimum;
            for(var q=0u;q<64u;q++){
                if(lrc_dist[q]>best){best=lrc_dist[q]; next=lrc_shift(q,cell);}
            }
            if(any(next!=vec3f(0.))){lrc_observe(35u);}
        }
        var probe=rc_state_rw[index];
        if(any(probe.published.xyz!=next)){
            probe.published=vec4f(next,0.);
// sf:DYNAMIC_LIGHTING+
            probe.queued=probe.published;
// sf:end
            rc_state_rw[index]=probe;
        }
    }
}
// Trace and revalidation bind the same uniform in different groups.
// Each sets its invocation's orientation before tracing. Convolution
// and visibility use only dot products, so both stay in map space.
var<private> lrc_far_bits: i32;
fn lrc_ray(i:u32)->vec3f {
    let uv=(vec2f(f32(i%8u),f32(i/8u))+.5)/8.;
    return lrc_basis(lrc_direction(uv),lrc_far_bits);
}
fn lrc_trace_ray(i:u32)->vec3f {
    lrc_far_bits=rc.scroll_offset[1].w;
    return lrc_ray(i);
}
fn lrc_shade(h:RtHit,o:vec3f,d:vec3f,reach:f32)->vec3f {
    // lrc:card
// sf:RT_REFINE-
    return rt_hit_light_ex(h,o,d,0.,reach,false);
// sf:RT_REFINE&!SURFACE_LIGHTING+
    return rt_hit_light_ex(h,o,d,0.,reach,.55,false);
// sf:RT_REFINE&SURFACE_LIGHTING+
    return rt_hit_light_ex(h,o,d,0.,reach,1.,false);
// sf:end
}
fn lrc_radiance(h:RtHit,o:vec3f,d:vec3f)->vec3f {
    // lrc:miss
    let hit_p=o+d*h.t;
    var rad=lrc_shade(h,o,d,rc.frame_rot.w);
    // lrc:attenuate
    return rad;
}

// One mask per 32-ray group. Directional depth and backface classification
// retain their own representation at every distance, including misses.
var<workgroup> lrc_moving_mask: atomic<u32>;
@compute @workgroup_size(32)
fn rc_trace(@builtin(workgroup_id) wid:vec3u,@builtin(local_invocation_index) i:u32){
    let entry=rc_update_list[wid.x];
    let pidx=rc_probe_flat_idx(entry.x,entry.yzw);
    let o=rc_probe_base_world_u(rc,entry.x,entry.yzw)+rc_probe_state[pidx].published.xyz;
    let index=wid.y*32u+i;
    let d=lrc_trace_ray(index);
    let out=wid.x*64u+index;
// sf:SOURCE_LIGHTING+
    rt_lamp_sequence=rt_pcg(pidx^rt_pcg(index^rt_pcg(rc.update_counts.z)));
// sf:end
    let h=rt_hit_ex(o,d,0.,rc.frame_rot.w,true,0.);
    if(h.lrc_dynamic){atomicOr(&lrc_moving_mask,1u<<i);}
    workgroupBarrier();
    if(i==0u){
        let bits=atomicLoad(&lrc_moving_mask);
        let offset=rc.update_counts.x*64u+wid.x*2u+wid.y;
        rc_ray_scratch[offset]=vec4f(f32(bits&65535u),f32(bits>>16u),0.,0.);
    }
    lrc_observe(32u);
    if(h.hit&&(h.flags&RT_HF_BACKFACE)!=0u){
        lrc_observe(36u);
        rc_ray_scratch[out]=vec4f(0.,0.,0.,-max(h.t,1e-4));
        return;
    }
    if(!h.hit){lrc_observe(33u);}
    var lighting=rc_sanitize_rgb(lrc_radiance(h,o,d));
    // (`--true-sources`) the sky through a crown: what a miss along the ray brings, its share.
    if(h.hit){
        let through=rt_crown_sky(o,d,rc.frame_rot.w,h.flags);
        if(through>0.){
            var sky=h;
            sky.hit=false;
            lighting+=through*rc_sanitize_rgb(lrc_radiance(sky,o,d));
        }
    }
    // Finite sentinel for the visibility class in RGBA16F. Occlusion
    // moments use the actual world-space horizon.
    rc_ray_scratch[out]=vec4f(lighting,select(65504.,h.t,h.hit));
}

// Revalidation rejects a whole tile for directional reads. On retrace,
// each ray can independently regain history. A mover may have replaced
// another owner at the same depth, so check both generations' motion.
fn lrc_refine(now:vec4f,old:vec4f,tag:f32,moving:bool,alpha:f32)->vec4f{
    if(moving||tag>1.5){lrc_observe(110u);return now;}
    if(tag!=1.||alpha>=1.){lrc_observe(108u);return now;}
    if(!(now.w>0.)||old.w!=now.w){lrc_observe(111u);return now;}
    lrc_observe(109u);
    return vec4f(mix(old.rgb,now.rgb,alpha),now.w);
}

// Derive both outputs from the same refined rays. Blending a previous
// irradiance texel here would reintroduce light from rejected directions.
var<workgroup> lrc_temporal:array<vec3f,64>;
fn lrc_convolve(i:u32,light:vec3f)->vec3f{
    lrc_temporal[i]=light;
    workgroupBarrier();
    let n=lrc_ray(i);
    var sum=vec3f(0.);
    var weight=0.;
    for(var j=0u;j<64u;j++){
        let w=max(dot(n,lrc_ray(j)),0.);
        sum+=lrc_temporal[j]*w;
        weight+=w;
    }
    // Earth consumers expect irradiance before the BRDF's 1/pi.
    return rc_sanitize_rgb(sum*(LK_PI/max(weight,1e-8)));
}

@compute @workgroup_size(8,8)
fn rc_blend_irr(@builtin(workgroup_id) wid:vec3u,@builtin(local_invocation_index) i:u32){
    let offset=rc.update_counts.x*64u+wid.x*2u+i/32u;
    let bits=vec2u(rc_ray_in[offset].xy);
    let dynamic_hit=(bits[(i/16u)%2u]&(1u<<(i%16u)))!=0u;
    var value=rc_ray_in[wid.x*64u+i];
    // Normalize the stored depth before the RGBA16F write, using the exact
    // same conversion as revalidation even on a truncating texture store.
    value.w=unpack2x16float(pack2x16float(vec2f(value.w,0.))).x;
    let entry=rc_update_list[wid.x];
    let was=rc_probe_state[rc_probe_flat_idx(entry.x,entry.yzw)].published.w;
    var tag=0.;
    var previous=vec4f(0.);
    var alpha=1.;
    if(lrc_held(was)&&!dynamic_hit){
        let dims=rc.dims_pad[entry.x].xyz;
        let at=vec2i(vec2u(entry.z*dims.x+entry.y,entry.w)*10u+vec2u(i%8u,i/8u)+1u);
        tag=textureLoad(rc_irr_tex,at,i32(entry.x),0).w;
        previous=textureLoad(rc_irr_tex,at,i32(entry.x+RC_CASCADES),0);
        alpha=lrc_ease(was);
    }
    let refined=lrc_refine(value,previous,tag,dynamic_hit,alpha);
    let irr=lrc_convolve(i,refined.rgb);
    rc_irr_scratch[wid.x*128u+i]=vec4f(irr,select(1.,2.,dynamic_hit));
    rc_irr_scratch[wid.x*128u+64u+i]=refined;
}

@compute @workgroup_size(12,12)
fn rc_blend_vis(@builtin(workgroup_id) wid:vec3u,@builtin(local_invocation_index) i:u32){
    let entry=rc_update_list[wid.x];
    let index=rc_probe_flat_idx_u(rc_stage_u,entry.x,entry.yzw);
    let cell=rc_stage_u.origin_spacing[entry.x].w;
    let n=lrc_direction((vec2f(f32(i%12u),f32(i/12u))+.5)/12.);
    var depth=vec2f(0.);
    var total=0.;
    var closest=rc_stage_u.frame_rot.w;
    var back=0u;
    for(var j=0u;j<64u;j++){
        let t=rc_ray_in[wid.x*64u+j].w;
        if(t<0.){back++;}else{closest=min(closest,t);}
        let w=pow(max(dot(n,lrc_ray(j)),0.),128.);
        if(w>.001){
            let normalized=min(abs(t),rc_stage_u.frame_rot.w)/cell;
            depth+=vec2f(normalized,normalized*normalized)*w;
            total+=w;
        }
    }
    let valid=back<7u&&closest>.01*cell;
    rc_vis_scratch[wid.x*144u+i]=vec4f(min(depth/max(total,1e-20),vec2f(65504.)),f32(back)/64.,select(0.,1.,valid&&total>0.));
    if(i==0u){
        var probe=rc_state_rw[index];
        if(valid){lrc_observe(37u);}
        // Zero means unallocated, -1 revoked by motion, -2 backfacing,
        // -3 too close. A successful fresh trace always starts at age one.
        let absent=select(-3.,-2.,back>=7u);
        var moved=0u;
        let masks=rc_stage_u.update_counts.x*64u+wid.x*2u;
        for(var q=0u;q<2u;q++){
            let bits=vec2u(rc_ray_in[masks+q].xy);
            moved+=countOneBits(bits.x)+countOneBits(bits.y);
        }
        // Something moving sits on the probe (24 of its 64 rays, or enough to spoil the trace):
        // it keeps its last clear value (-4; the commit writes nothing) until a clear one.
        if(lrc_held(probe.published.w)&&(moved>=24u||(!valid&&moved>0u))){
            probe.published.w=-4.;
        }else{
            probe.published.w=select(absent,min(max(0.,probe.published.w)+1.,255.),valid);
        }
// sf:DYNAMIC_LIGHTING+
        probe.queued=probe.published;
// sf:end
        rc_state_rw[index]=probe;
    }
}
