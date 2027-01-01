// Earth motion guard. Verify resident directions only when the submitted
// moving set changes. A dynamic hit always invalidates the previous tile,
// even if another owner happens to have the same quantized depth. A newly
// occupied or vacated static segment is rejected independently. A later
// bounds list may narrow this dispatch while retaining that contract.
var<workgroup> lrc_changed: atomic<u32>;
@compute @workgroup_size(64)
fn lrc_revalidate(@builtin(workgroup_id) wid:vec3u,@builtin(local_invocation_index) i:u32){
    let index=wid.x;
    let c=select(select(0u,1u,index>=rc_stage_u.dims_pad[1].w),2u,index>=rc_stage_u.dims_pad[2].w);
    let dims=rc_stage_u.dims_pad[c];
    let t=index-dims.w;
    let slot=vec3u(t%dims.x,(t/dims.x)%dims.y,t/(dims.x*dims.y));
    let probe=rc_state_rw[index];
    if(probe.published.w>.5) {
        let origin=rc_probe_base_world_u(rc_stage_u,c,slot)+probe.published.xyz;
        let pixel=vec2i(vec2u(slot.y*dims.x+slot.x,slot.z)*10u+vec2u(i%8u,i/8u)+1u);
        let old=textureLoad(rc_vis_prev,pixel,i32(c+RC_CASCADES),0).w;
        let moving=textureLoad(rc_vis_prev,pixel,i32(c),0).w>1.5;
        let reach=rc_stage_u.frame_rot.w;
        lrc_far_bits=rc_stage_u.scroll_offset[1].w;
        let h=rt_hit_ex(origin,lrc_ray(i),0.,reach,false,reach+1.);
        // Negative depths mark prior backfaces. Replay the writer's nonzero
        // clamp there. Changed dynamic owners are rejected independently.
        let depth=select(h.t,max(h.t,1e-4),old<0.);
        let now=select(65504.,unpack2x16float(pack2x16float(vec2f(depth,0.))).x,h.hit);
        if(moving||h.lrc_dynamic||now!=abs(old)){
            atomicOr(&lrc_changed,1u);
            if(moving){lrc_observe(50u);}
            if(h.lrc_dynamic){lrc_observe(51u);}
            if(now!=abs(old)){
                lrc_observe(52u);
                if(!h.hit){lrc_observe(53u);}
                else if(old==65504.){lrc_observe(54u);}
                else if(!moving&&!h.lrc_dynamic){lrc_observe(55u);}
            }
        }
    }
    workgroupBarrier();
    if(i==0u && probe.published.w>.5) {
        lrc_observe(48u);
        if(atomicLoad(&lrc_changed)!=0u){
            // State -1: the stored directions are vetoed (radiance_resolve.wgsl) until a fresh
            // trace owns the slot. Its place and its irradiance stay whole, and the irradiance
            // field keeps reading them: an emptied probe took the bounce out of the roads and
            // walls round it for the frames until its turn came.
            var revoked=probe;
            revoked.published.w=-1.;
// sf:DYNAMIC_LIGHTING+
            revoked.queued=revoked.published;
// sf:end
            rc_state_rw[index]=revoked;
            lrc_observe(49u);
        }
    }
}
