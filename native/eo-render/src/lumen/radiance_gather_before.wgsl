// (tests only, radiance_gather_tests.rs) `lrc_gather` as it was: each corner's ray before the
// next corner's tests. The live one must give the same bits.
fn lrc_gather_before(world:vec3f,o:vec3f,d:vec3f,h:RtHit)->vec4f{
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
            let delta=probe-o;
            let span=length(delta);
            if(span>1e-5&&rt_blocked(o,delta/span,0.,span)){
                lrc_observe(45u);
                return vec4f(0.);
            }
            light+=sample.rgb*(weight*ray.w);
            coverage+=weight;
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
