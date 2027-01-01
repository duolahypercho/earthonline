// The discrete proposal domain is the four offsets of the receiver's
// visibility-tested stencil. Store its distribution, with the selected
// element negated. No previous light or geometry can enter this frame.
fn lrg_uniform(seed:u32)->f32 {
    return f32(rt_pcg(seed)>>8u)/16777216.;
}
fn lrg_fresh(p:vec4f,seed:u32)->u32 {
    var total=0.;
    var winner=0u;
    for(var i=0u;i<4u;i++){
        total+=p[i];
        if(p[i]>0. && lrg_uniform(seed+i)*total<p[i]){winner=i;}
    }
    return winner;
}

// Two-proposal reservoir with conditional resampling. For i drawn from
// current weights p, j from previous weights q, the two possible source
// assignments have masses p[i]*q[j] and p[j]*q[i]. Choosing between them
// in this ratio preserves p exactly, even if support has changed. A
// blocked donor has p[j]==0. Each donor is shaded in the current atlas.
fn lrg_resample(p:vec4f,i:u32,old:vec4f,u:f32)->u32 {
    for(var j=0u;j<4u;j++){
        if(old[j]<0.){
            let keep=p[i]*abs(old[j]);
            let reuse=p[j]*abs(old[i]);
            if(u*(keep+reuse)<reuse){return j;}
            break;
        }
    }
    return i;
}

@group(2) @binding(22) var<storage,read_write> lrg_history:array<vec4f>;
fn lrg_clear(hp:vec2i) {
    let index=u32(hp.y)*rt.size.x+u32(hp.x);
    if(index<arrayLength(&lrg_history)){lrg_history[index]=vec4f(0.);}
}
fn lrg_receiver(hp:vec2i,p:vec4f)->vec4f {
    let index=u32(hp.y)*rt.size.x+u32(hp.x);
    let seed=rt_pcg(index^rt_pcg(u32(rt.cam.w)));
    let fresh=lrg_fresh(p,seed);
    var winner=fresh;
    // A single invocation owns this slot for both read and write. Cuts,
    // size changes and revoked receivers discard the previous proposal.
    if(rt.size.x*rt.size.y<=arrayLength(&lrg_history)){
        if(rt.prev_cam.w>0.){
            winner=lrg_resample(p,fresh,lrg_history[index],lrg_uniform(seed+4u));
        }
        var next=p;
        next[fresh]=-next[fresh];
        lrg_history[index]=next;
    }
    var weights=vec4f(0.);
    weights[winner]=1.;
    return weights;
}
