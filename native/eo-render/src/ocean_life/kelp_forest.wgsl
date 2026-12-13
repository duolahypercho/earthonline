// (`--kelp-forest`) Bull kelp (Nereocystis luetkeana), each plant bent from
// the templates of kelp-forest.glb (ocean_life/kelp_forest.rs places them).
// Vertex `blade` = (role, s, id, param): 0 holdfast, 1 stipe, 2 float, 3 blade.
// Instance: at = (holdfast, fan turn), size = (stipe length, column to the
// canopy, plant size, seed), traits = (kind, dither from, dither to, packed
// longest-blade share and pigment).
fn kf_smin(a:f32,b:f32,k:f32)->f32 { let h=max(k-abs(a-b),0.)/k; return min(a,b)-h*h*k*0.25; }
// The direction a plant's canopy drifts in still water (kelp_forest.rs `rest_dir`).
fn kf_rest(seed:f32)->vec2f { let a=fract(seed*0.381966)*6.2831853; return vec2f(cos(a),sin(a)); }
// An orthonormal pair across a direction that never points straight down
// (Duff et al. 2017, "Building an orthonormal basis, revisited", with y as the pole).
fn kf_frame(n:vec3f)->mat2x3f {
    let m=vec3f(n.x,n.z,n.y);
    let a=-1./(1.+m.z);
    let b=m.x*m.y*a;
    let b1=vec3f(1.+m.x*m.x*a,b,-m.x);
    let b2=vec3f(b,1.+m.y*m.y*a,-m.y);
    return mat2x3f(vec3f(b1.x,b1.z,b1.y),vec3f(b2.x,b2.z,b2.y));
}
struct KfPlant {
    L:f32, H:f32, g:f32, seed:f32,
    // The straight run from the holdfast to where the stipe meets the canopy
    // (or to the float below it), its length, the drift of the slack stipe
    // across the surface, the fillet at the bend (share of the run).
    T:vec3f, l1:f32, tail:vec2f, kfil:f32,
    bow:vec3f, canopy:f32, flex:vec2f,
    // The water's flow at the plant now (m/s) and the surge's terms for a lag.
    flow:vec2f, amp:f32, ph1:f32, ph2:f32, d1:vec2f, d2:vec2f,
};
fn kf_plant(at:vec4f,size:vec4f)->KfPlant {
    let t=view.eye_time.w;
    var p:KfPlant;
    p.L=size.x; p.H=size.y; p.g=size.z; p.seed=size.w;
    // The swell's surge at the plant: the orbital excursion of linear waves
    // at mid-column, H/2 cosh(kh/2)/sinh(kh) for the swell's rms height, with
    // Eckart's (1952) approximation of the dispersion relation for k.
    let h=max(SEA_Y-at.y,0.5);
    let x0=SWELL_OMEGA*SWELL_OMEGA*h/9.81;
    let kh=x0/sqrt(tanh(x0));
    let k=kh/h;
    let excursion=min(KF_HRMS*0.5*cosh(0.5*kh)/sinh(kh),1.8);
    let r1=hash1(p.seed*1.37);
    let r2=hash1(p.seed*2.11+0.3);
    // INFERRED: a tethered, buoyant stipe follows 70-95 % of the water's
    // excursion, each plant a little behind or ahead of its neighbours, a long
    // slack one further behind.
    p.amp=excursion*(0.7+0.25*r1);
    let lag=1.35*(r2-0.5)+0.30*min(p.L/max(p.H,1.),1.5);
    p.d1=vec2f(cos(SWELL_DIR),sin(SWELL_DIR));
    p.d2=vec2f(cos(SWELL_DIR+0.6),sin(SWELL_DIR+0.6));
    p.ph1=t*SWELL_OMEGA-k*dot(at.xz,p.d1)-lag;
    p.ph2=0.77*t*SWELL_OMEGA-0.6*k*dot(at.xz,p.d2)+6.28*r1;
    if KF_WAVE_OPTICS {
        // Only the slack part of a stipe can follow the vertical surge.
        // Stay inside the canopy band, without losing the original tether.
        let slack_share = smoothstep(0., 0.55, p.L - p.H);
        // Reserve space for the float's upper lip and the rooted end
        // of each blade below the canopy, even on an upward surge.
        p.H += slack_share * (0.12*cos(p.ph1) + 0.04*cos(p.ph2) - 0.24 - 0.18*r2);
    }
    var D=p.amp*(p.d1*sin(p.ph1)+0.32*p.d2*sin(p.ph2));
    // The tidal current leans the stipe down it (habitat.wgsl LEAN_U2: tan(lean) = u^2/LEAN_U2).
    // Individual surge swirl around reef outcrops breaks up parallel alignment.
    let u=view.current.xz;
    let speed=length(u);
    let lean=atan(speed*speed/LEAN_U2)*(0.40+0.85*r2);
    let turn=1.25*(hash1(p.seed*3.7+1.1)-0.5);
    let along=u/max(speed,1e-4);
    let slack=sqrt(max(p.L*p.L-p.H*p.H,0.));
    let reach=select(0.38*p.L,0.9*slack+0.12*p.H,p.L>=p.H);
    D+=vec2f(along.x*cos(turn)-along.y*sin(turn),along.x*sin(turn)+along.y*cos(turn))*min(min(p.H,p.L)*tan(lean),reach);
    // Natural individual resting drift so plants never form parallel ruler-straight lines.
    let rest=kf_rest(p.seed);
    D+=rest*min(p.L,p.H)*(0.06+0.11*r1);
    // The middle of the stipe lags its top through each surge, so it bows organically.
    p.flex=0.65*p.amp*(p.d1*(sin(p.ph1-1.0)-sin(p.ph1))+0.35*p.d2*(sin(p.ph2-1.0)-sin(p.ph2)));
    let Dl=length(D);
    if Dl>0.97*p.L { D*=0.97*p.L/Dl; }
    let vt=min(p.H,sqrt(max(p.L*p.L-dot(D,D),0.)));
    p.T=vec3f(D.x,vt,D.y);
    p.l1=max(length(p.T),1e-3);
    p.canopy=select(0.,1.,vt>=p.H-1e-3);
    p.tail=normalize(rest*0.9+u*1.5+D*0.5/max(p.amp,0.3)+vec2f(1e-4,0.));
    p.kfil=clamp(0.85/p.l1,0.03,0.42);
    // Organic S-curve & helical slack amplitude so stipes sway sinuously, never as taut cables.
    let side=normalize(vec2f(-p.T.z,p.T.x)+rest*0.45+vec2f(1e-4,0.));
    let bow_mag=p.l1*(0.045+0.065*r1)*(0.60+0.40*sin(0.37*t+p.seed));
    p.bow=vec3f(side.x,0.,side.y)*bow_mag;
    if KF_WAVE_OPTICS {
        // Ease into the surface rather than flipping a whole fan on one
        // frame. Limit mid-stipe lag for short plants growing near rock.
        p.canopy = smoothstep(0., 0.65, 0.65 + vt - p.H);
        p.flex *= min(1., 0.12*p.l1 / max(1e-5, length(p.flex)));
    }
    p.flow=u+p.amp*SWELL_OMEGA*(p.d1*cos(p.ph1)+0.25*p.d2*cos(p.ph2));
    return p;
}
// The stipe's centreline at share s of its length, from the closed holdfast collar.
fn kf_stipe(p:KfPlant,s:f32)->vec3f {
    let v=s*p.L/p.l1;
    let a=kf_smin(v,1.,p.kfil);
    let lying=p.l1*(v-a);
    let mid=clamp(a,0.,1.);
    // Rise cleanly out of the gnarled holdfast collar (y=0.14*p.g)
    // vertically before smoothly curving into the lean direction.
    let collar=0.14*p.g;
    let ease_h=smoothstep(0.0,0.14,mid);
    let h_scale=mix(mid*mid*3.0,1.0,ease_h);
    var c=vec3f(p.T.x*a*h_scale,collar+(p.T.y-collar)*a,p.T.z*a*h_scale)+vec3f(p.tail.x,0.,p.tail.y)*lying;
    // The floating stretch snakes across the surface.
    c+=vec3f(-p.tail.y,0.,p.tail.x)*0.22*sin(1.6*lying+p.seed)*smoothstep(0.,1.5,lying);
    // Multi-mode sinuous S-curve and gentle helical slack along the rising stipe.
    let arch=sin(3.14159*mid);
    let perp=vec3f(-p.bow.z,0.,p.bow.x);
    let scurve=p.bow*arch + perp*(0.62*sin(6.28318*mid+p.seed*0.73)*arch);
    let curl_ang=5.5*mid+p.seed*1.3+0.25*view.eye_time.w;
    let curl=vec3f(cos(curl_ang),0.,sin(curl_ang))*(0.09*smoothstep(0.35,0.95,mid)*arch*p.g);
    c+=scurve+curl+vec3f(p.flex.x,0.,p.flex.y)*(4.*mid*(1.-mid));
    return c;
}
// A blade's centreline at share a of its length from the float's top (m).
fn kf_blade(p:KfPlant,a:f32,len:f32,d0:vec3f,droop:f32,surface:f32,id:f32)->vec3f {
    let t=view.eye_time.w;
    let r=hash1(id*0.7071+p.seed*0.013);
    // Downstream along the blade: the current and the surge's flow, the tip
    // lagging the base; a fan's own drift in still water. INFERRED weights.
    let lagged=p.amp*SWELL_OMEGA*(p.d1*cos(p.ph1-1.3*a)+0.25*p.d2*cos(p.ph2-1.3*a))+view.current.xz;
    let f=lagged*0.9+kf_rest(p.seed)*0.6+vec2f(d0.x,d0.z)*0.5*(1.-a);
    let F=normalize(vec3f(f.x,-droop,f.y)+d0*0.2+vec3f(1e-4,0.,0.));
    let P1=d0*len*0.3;
    let P2=P1+F*len*0.72;
    var q=2.*a*(1.-a)*P1+a*a*P2;
    // A wave runs out along the strap (INFERRED: about 2.4 m long, a 1.6 s period).
    let ph=6.2831853*a*len/2.4-4.*t*(0.85+0.3*r)+r*6.28;
    let side=normalize(vec3f(-F.z,0.,F.x)+vec3f(1e-4,0.,0.));
    q+=side*(0.035*len*a*sin(0.7*ph+1.))+vec3f(0.,(0.008+0.03*(1.-p.canopy))*len*a*sin(ph),0.);
    // A canopy plant's blades lie in the canopy, each at its own depth.
    if p.canopy>0.5 { q.y=kf_smin(q.y,surface-0.11*r,0.25); }
    return q;
}
fn kf_vs(pos:vec3f,normal:vec3f,color:vec4f,at:vec4f,size:vec4f,traits:vec4f,blade:vec4f)->Out {
    let kind=u32(traits.x+.5);
    let role=u32(blade.x+.5);
    let p=kf_plant(at,size);
    let eye=view.eye_time.xyz;
    let share=floor(traits.w)/1000.;
    let pigment=fract(traits.w)+0.5;
    // A pixel's width at the holdfast's distance (60 degrees over 900 rows).
    let pixel=0.0012*max(distance(at.xyz,eye),1.);
    var local=pos;
    var n=normal;
    var dropped=false;
    var surface_coord=vec3f(blade.y,blade.w,blade.x);
    var grain_coord=vec2f(0.);
    if KF_WAVE_OPTICS && (role==1u || role==2u) {
        // Use the template cylinder for a material frame carried by the plant.
        surface_coord.y = pos.x / max(length(pos.xz), 1e-4);
        grain_coord = vec2f(6.2831853 * fract(p.seed), select(p.L, 0.242*p.g, role==2u));
    }
    if role==0u {
        local=pos*p.g; // the holdfast, rigid on the rock
    } else if role==1u {
        let s=blade.y;
        let c=kf_stipe(p,s);
        let tan=normalize(kf_stipe(p,min(s+0.01,1.))-kf_stipe(p,max(s-0.01,0.)));
        let f=kf_frame(tan);
        let r=max(length(pos.xz),1e-4);
        // Keep distant stipes smoothly visible without turning into bloated dark wires.
        let here=0.0012*max(distance(at.xyz+c,eye),1.);
        var widen=max(p.g,0.28*here/r);
        if KF_WAVE_OPTICS {
            // Mature shafts thicken unevenly towards the hollow neck.
            // Meet the original float and collar radii at both ends.
            let girth = (0.16 + 0.28*fract(p.seed*0.73)) * smoothstep(0.,0.28,s) * (1.-smoothstep(0.85,1.,s));
            widen = max(p.g * (1. + girth), 0.48*here/r);
        }
        local=c+(pos.x*f[0]+pos.z*f[1])*widen;
        n=normal.x*f[0]+normal.z*f[1];
    } else {
        let top=kf_stipe(p,1.);
        let tan=normalize(top-kf_stipe(p,0.98));
        let f=kf_frame(tan);
        if role==2u {
            let gf=max(p.g,0.55*pixel/0.05);
            local=top+(pos.x*f[0]+pos.y*tan+pos.z*f[1])*gf;
            n=normal.x*f[0]+normal.y*tan+normal.z*f[1];
        } else {
            let id=blade.z;
            let a=blade.y;
            let keep=(0.62+0.38*fract(p.seed*0.618))*mix(0.32,1.,smoothstep(0.30,0.85,p.g));
            dropped=kind==KF_NEAR && hash1(id*0.618+p.seed*0.1)>keep;
            let len=KF_BLADE_MAX*share*pos.x*(0.8+0.4*hash1(id*1.3+p.seed*0.07));
            let az=pos.y+at.w;
            let fan=vec2f(cos(az),sin(az));
            if KF_WAVE_OPTICS {
                let phase = 6.2831853 * hash1(p.seed + id*1.87);
                let scale = max(p.g, 0.55*pixel/0.05);
                let base = top + tan * (0.235*scale);
                let length_m = min(len, KF_BLADE_MAX);
                // The float's bearing follows the surge more slowly than
                // the local water. A flow reversal bends the fan through
                // a finite angle instead of swinging its tips 180 degrees.
                let flow = p.tail + p.flow * (0.58 * inverseSqrt(0.35 + dot(p.flow,p.flow)));
                let limits = vec2f(KF_CANOPY_Y - at.y - base.y, base.y - 0.14*p.g);
                // Shift the last rings towards the worn tip, where a
                // tapered strip otherwise ends in a long triangular point.
                let u = a + 0.42*a*a*(1.-a);
                let leaf = kf_strap(u, length_m, fan, tan, flow, phase, view.eye_time.w, p.canopy, limits.x, limits.y);
                let face = cross(leaf.span, leaf.axis);
                let side = blade.w;
                let folded = smoothstep(0.02, 0.42, u);
                let corrugation = 0.08 * folded * sin(13.*u + phase);
                let rim = 0.085 * folded * sin(18.*u + phase*1.85);
                let breadth = 0.85 + 0.15*sin(phase*1.68);
                // The template narrows to one tenth of its width on the
                // final ring. Leave a blunt end on the shortened segment.
                let tip = 1. + 3.5*smoothstep(0.94,1.,a);
                let width = max(pos.z*p.g*breadth*tip*(1. + side*rim), 0.45*pixel);
                let crown = (0.16 + corrugation) * folded;
                local = base + leaf.offset + width * (side*leaf.span + ((1.-side*side)*crown + side*rim)*face);
                n = normalize(face + leaf.span*(2.*side*crown - rim));
                surface_coord.x = u;
                grain_coord = vec2f(phase, length_m);
            } else {
                let flow=normalize(view.current.xz*1.5+kf_rest(p.seed)*0.6+p.flow*0.3+vec2f(1e-4,0.));
                let bunch=normalize(fan*0.45+flow);
                let d0=normalize(mix(vec3f(bunch.x*0.5,0.15,bunch.y*0.5)+tan*1.2,vec3f(bunch.x,0.04,bunch.y)+tan*0.6,p.canopy));
                let droop=mix(2.2,0.22,p.canopy);
                let base=top+tan*0.235*p.g;
                let surface=KF_CANOPY_Y-at.y-base.y;
                let q=kf_blade(p,a,len,d0,droop,surface,id);
                let qt=kf_blade(p,min(a+0.03,1.),len,d0,droop,surface,id)-kf_blade(p,max(a-0.03,0.),len,d0,droop,surface,id);
                let tb=normalize(qt+vec3f(0.,1e-5,0.));
                var across=normalize(cross(tb,vec3f(0.,1.,0.))+vec3f(-sin(az),0.,cos(az))*0.05);
                let tw=(1.-0.85*p.canopy)*0.7*sin(2.1*a+hash1(id+p.seed)*6.28+0.3*view.eye_time.w);
                across=across*cos(tw)+cross(tb,across)*sin(tw);
                let w=max(pos.z*p.g,0.45*pixel);
                let n0=normalize(cross(across,tb));
                // Organic cross-blade cupping and ruffled margins on 3-column near blades.
                let cup=(1.-blade.w*blade.w)*0.16*w;
                let ruffle=0.12*w*sin(19.*a+id*2.3+p.seed)*abs(blade.w)*smoothstep(0.08,0.35,a);
                local=base+q+across*w*blade.w+n0*(cup+ruffle);
                n=normalize(n0-across*(blade.w*0.30));
            }
        }
    }
    var world=at.xyz+local;
    var out:Out;
    out.clip=view.vp*vec4f(world,1.);
    if dropped { out.clip=vec4f(2.,2.,2.,1.); } // a blade this plant lacks: off screen, no area
    out.world=world-eye;
    out.normal=n;
    out.color=color.rgb*pigment;
    out.local=surface_coord;
    out.kind=kind;
    out.fade=vec4f(traits.y,traits.z,grain_coord);
    return out;
}
// Interleaved gradient noise (Jimenez 2014): the screen dither between templates.
fn kf_dither(px:vec2f)->f32 { return fract(52.9829189*fract(dot(px,vec2f(0.06711056,0.00583715)))); }
// Animated sunlit refracted caustic shimmer on submerged kelp fronds.
fn kf_caustic(world:vec3f,sun:vec3f,depth:f32)->f32 {
    let t=view.eye_time.w;
    let p=world.xz+sun.xz*(depth/max(sun.y,0.25));
    let w1=sin(p.x*2.1+p.y*1.4+t*1.6+0.9*sin(p.y*1.7-t*1.1));
    let w2=sin(-p.x*1.6+p.y*2.3-t*1.35+0.8*sin(p.x*2.0+t*0.9));
    let web=pow(max(0.,0.5+0.25*(w1+w2)),3.0);
    return 1.0+0.65*web*exp(-0.10*depth);
}
// Screen-space micro-bump perturbation for leathery kelp floats and bullated blades.
fn kf_bump(n:vec3f,h:f32,w:vec3f)->vec3f {
    let px=dpdx(w); let py=dpdy(w);
    let tx=cross(py,n); let ty=cross(n,px); let det=dot(px,tx);
    return normalize(n-sign(det)*(dpdx(h)*tx+dpdy(h)*ty)/max(abs(det),1e-8));
}
// A kelp blade is a thin sheet. Light on the viewed side is reflected,
// light on the reverse side can pass through. Entry loss, canopy shade,
// wave focusing and the path back to the diver are in underwater.wgsl.
fn kf_sheet_light(i: Out, role: u32, n0: vec3f, v: vec3f, sun: vec3f) -> vec3f {
    let s = i.local.x;
    let edge = i.local.y;
    let phase = i.fade.z;
    let metres = s * i.fade.w;
    let blade = role == 3u;
    let bulb = role == 2u;
    let age = clamp(0.41 + 0.21*sin(phase) + 0.33*s, 0., 1.);
    let hollow = 0.11 + 0.20*smoothstep(0.3, 0.91, s);
    let thin = select(select(hollow, 0.39, bulb), 0.73 + 0.25*edge*edge, blade);
    // Keep the skin on the plant as it rolls. Filter each corrugation
    // against its own pixel footprint, including oblique and far views.
    let rib_phase = 13.*edge + phase + 1.75*sin(4.6*metres + phase);
    let ripple_phase = 28.*metres + 4.2*edge + 0.85*sin(10.*edge + phase);
    let rib = sin(rib_phase) * (1. - smoothstep(1.45, 3.1, fwidth(rib_phase)));
    let ripple = sin(ripple_phase) * (1. - smoothstep(1.45, 3.1, fwidth(ripple_phase)));
    let uv = vec3f(metres*4.1, edge*1.35, phase*2.);
    let detail = 1. - smoothstep(0.24, 0.98, length(fwidth(uv)));
    var spot = 0.;
    if detail > 0.01 { spot = (stone_noise(uv) - 0.5)*detail; }
    let mottled = 0.96 + 0.06*rib + 0.06*ripple + 0.45*spot;
    let relief = (0.00052*rib + 0.0013*ripple + 0.004*spot) * detail;
    // Keep derivatives outside the detail branch. Bound the perturbation
    // on edge-on triangles whose projected area approaches zero.
    let n = normalize(mix(n0, kf_bump(n0, relief, i.world), 0.62));
    let skin = kf_pigment(i.color*mottled, thin, age);
    let mix_up = clamp(.52 + .46*n.y, 0., 1.);
    var front = mix(light.ground.rgb, light.sky.rgb, mix_up) + light.ambient.rgb;
    var back = mix(light.sky.rgb, light.ground.rgb, mix_up) + light.ambient.rgb;
    if CANOPY_LIGHT {
        let sky_weight = light.ambient.w * light.environment.w;
        front += reef_sky(n) * sky_weight;
        if blade || bulb { back += reef_sky(-n) * sky_weight; }
    }
    let mu = dot(n, sun);
    front += light.key.rgb*max(mu, 0.);
    let forward = kf_forward_scatter(dot(-sun,v));
    back += light.key.rgb * (max(-mu, 0.) * forward);
    // A half-vector belongs to a glint on the lit side. It degenerates
    // when looking at the sun through the blade. Use the actual angle
    // of the emerging ray for the transmission and diffuse exit losses.
    let exit_loss = 0.002 + 0.998*pow(1.-min(abs(dot(n,v)),1.),5.);
    let h = normalize(v + sun + vec3f(0., 1e-5, 0.));
    let fresnel = 0.002 + 0.998*pow(1.-clamp(dot(h, v), 0., 1.), 5.);
    let rough_power = mix(7., 24., detail);
    let glint = (rough_power+2.)*pow(max(dot(n,h), 0.), rough_power)/(8.*3.14159265);
    let diffuse = (skin.reflection*front + skin.transmission*back) / 3.14159265;
    return max(vec3f(0.), (1.-exit_loss)*diffuse + light.key.rgb * (max(mu,0.) * fresnel * glint));
}

fn kf_fs(i:Out)->vec4f {
    let dither=kf_dither(floor(i.clip.xy));
    if dither<i.fade.x || dither>=i.fade.y { discard; }
    let to_eye=-i.world;
    let dist=length(to_eye);
    // Thin out only right against the lens (<0.38 m) so close touch shots stay solid.
    if dither<smoothstep(0.38,0.10,dist) { discard; }
    // Seen from above the surface the water paints contact foam over anything
    // within 2.5 m under it (water.wgsl's shore collar, `column < 2.5`).
    if view.eye_time.y > SEA_Y - 0.2 && i.world.y + view.eye_time.y > SEA_Y - 2.6 { discard; }
    let world=i.world+view.eye_time.xyz;
    let depth=max(SEA_Y-world.y,0.0);
    let v=normalize(to_eye+vec3f(0.,1e-6,0.));
    var n=normalize(i.normal+vec3f(0.,1e-6,0.));
    n=faceForward(n,-v,n);
    var sun=light.dir.xyz;
    if CANOPY_LIGHT { sun=-refract(-sun,vec3f(0.,1.,0.),1./1.333); }
    let role=u32(i.local.z+.5);
    if KF_WAVE_OPTICS && role != 0u {
        return vec4f(kf_sheet_light(i, role, n, v, sun), 1.);
    }
    let fp=max(length(dpdx(i.world)),length(dpdy(i.world)));
    let near_detail=exp(-60.*fp);
    // Natural golden-olive-amber Monterey bull kelp chlorophyll-fucoxanthin balance
    // (never pastel salmon-peach or flat cartoon orange).
    var alb=i.color*vec3f(1.18,0.92,0.34);
    var thin=0.;
    var sheen=0.024;
    var spec_pow=14.;
    var bump_h=0.;
    if role==3u {
        // Lengthwise bullations, rippled corrugation normal relief, organic olive-brown
        // mottling and faint bryozoan/worn edge patina on close-up kelp straps.
        let a=i.local.x; let e=i.local.y;
        let streak=0.5+0.5*sin(e*22.+6.*a+3.5*sin(11.*a));
        var bull=0.5;
        if near_detail>.04 { bull=stone_noise(world*28.+vec3f(0.,a*8.,0.)); }
        let resolved=1.-smoothstep(0.4,1.6,fwidth(e*22.));
        let mottle=0.78+0.36*stone_noise(world*11.)+0.16*(bull-0.5);
        alb*=mottle*(0.86+0.24*streak*resolved)*mix(vec3f(0.92,0.96,0.88),vec3f(1.12,1.06,0.86),smoothstep(0.55,1.,abs(e)));
        bump_h=(0.0032*(streak-0.5)*resolved+0.0024*(bull-0.5))*near_detail;
        thin=1.0;
        sheen=0.036*(0.55+0.8*bull);
        spec_pow=14.;
    } else if role==1u || role==2u {
        // Leathery wet olive-brown mottling, organic dimple bump & subtle bryozoan patina
        // on stipe and pneumatocyst float (zero smooth glossy plastic balloon look).
        let s=select(i.local.x,1.,role==2u);
        let b_mottle=stone_noise(world*34.);
        var b_fine=0.5;
        if near_detail>.04 { b_fine=stone_noise(world*110.); }
        let rib=sin(world.x*55.+world.z*55.+4.*b_mottle);
        if near_detail>.04 {
            let speck=smoothstep(0.72,0.92,stone_noise(world*85.+vec3f(5.1,2.3,7.9)));
            alb=mix(alb,vec3f(0.36,0.34,0.26),speck*0.32*near_detail);
        }
        alb*=0.72+0.40*b_mottle+0.18*(b_fine-0.5);
        bump_h=(0.0038*(b_mottle-0.5)+0.0018*(b_fine-0.5)+0.0014*rib)*near_detail;
        thin=mix(0.20,0.52,smoothstep(0.15,0.95,s));
        sheen=select(0.026,0.020*(0.35+0.90*b_mottle),role==2u);
        spec_pow=select(14.,9.,role==2u);
    } else {
        // Gnarled woody olive-brown holdfast root-knot bark texture
        let hf_n=stone_noise(world*42.);
        alb*=vec3f(0.68,0.62,0.48)*(0.76+0.44*hf_n);
        bump_h=0.0042*(hf_n-0.5)*near_detail;
    }
    if abs(bump_h)>1e-4 && near_detail>.04 { n=kf_bump(n,bump_h,i.world); }
    var caustic=1.0;
    if depth<18.0 { caustic=kf_caustic(world,sun,depth); }
    let lambert=max(dot(n,sun),0.);
    var ambient=mix(light.ground.rgb,light.sky.rgb,clamp(.52+.46*n.y,0.,1.))+light.ambient.rgb;
    if CANOPY_LIGHT { ambient+=reef_sky(n)*light.ambient.w*light.environment.w; }
    var radiance=alb*(ambient+light.key.rgb*lambert*caustic)/3.14159;
    // Translucent golden-olive-amber subsurface scattering through bull kelp blades & upper stipes.
    let back=max(-dot(n,sun),0.);
    let wrap_sun=0.26*max(0.35+0.65*dot(n,sun),0.);
    let golden=vec3f(1.48,1.04,0.14);
    radiance+=thin*alb*golden*((1.22*back+wrap_sun)*light.key.rgb*caustic+0.50*(0.35+0.65*abs(n.y))*light.sky.rgb)/3.14159;
    // Subtle matte-wet organic mucilage glint catching overhead refracted sun.
    let hv=normalize(sun+v);
    radiance+=light.key.rgb*vec3f(1.12,0.98,0.52)*sheen*pow(max(dot(n,hv),0.),spec_pow)*caustic;
    return vec4f(max(radiance,vec3f(0.)),1.);
}
