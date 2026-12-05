// (`--reef-life`, `--bay-bed-life`) Rock families and the life on them
// (ocean_life/reef_life.rs), appended to the habitat module: the same view,
// light and reef scans, the same lighting and far fade as habitat.wgsl.
struct LifeOut {
    @builtin(position) clip:vec4f,
    @location(0) world:vec3f,                       // relative to the eye
    @location(1) normal:vec3f,
    @location(2) color:vec4f,
    @location(3) local:vec3f,                       // metres in the form's frame
    @location(4) @interpolate(flat) mesh:u32,
    @location(5) @interpolate(flat) traits:vec4f,   // palette, region, flags, barren share
    @location(6) height:f32,                        // metres over the form's base
};
fn quat_rotate(q:vec4f,v:vec3f)->vec3f { let t=2.*cross(q.xyz,v); return v+q.w*t+cross(q.xyz,t); }
fn rl_sways(m:u32)->bool { return m==RL_METRIDIUM || m==RL_CORALLINE || m==RL_RED_TUFT || m==RL_PTERYGOPHORA || m==RL_LAMINARIA; }
fn rl_rock(m:u32)->bool { return m<RL_COBBLE+3u; }
// Small life's fade by distance from the eye (m): (start, end). Past the end
// the vertex shader drops the instance before it is rasterised, so a clump of
// centimetre polyps or a far urchin never costs sub-pixel triangles.
fn rl_fade(m:u32)->vec2f {
    if m==RL_URCHIN_PURPLE || m==RL_URCHIN_RED { return vec2f(2.5,2.5); }   // its coarse level beyond (vs_life)
    if m==RL_CORYNACTIS || m==RL_MUSSELS || m==RL_BARNACLES { return vec2f(2.5,3.5); }
    if m==RL_SHELL_CLAM || m==RL_SHELL_MUSSEL { return vec2f(3.,4.5); }
    if m==RL_CORALLINE || m==RL_RED_TUFT { return vec2f(3.5,5.); }
    return vec2f(4.5,6.);
}

@vertex fn vs_life(@location(0) pos:vec3f,@location(1) normal:vec3f,@location(2) color:vec4f,
                   @location(3) at:vec4f,@location(4) rot:vec4f,@location(5) size:vec4f,@location(6) traits:vec4f)->LifeOut {
    let mesh=u32(traits.x+.5);
    let t=view.eye_time.w;
    let local=pos*size.xyz;
    var world=quat_rotate(rot,local)+at.xyz;
    if rl_sways(mesh) {
        // Algae and the anemone's crown move with the surge (the habitat's
        // swell and its short surge), more toward their free ends (vertex
        // alpha: the share of the way out from the attachment).
        let w=color.a*color.a;
        let p=at.xz;
        let dir=vec3f(cos(SWELL_DIR),0.,sin(SWELL_DIR));
        let wave=sin(t*SWELL_OMEGA-.029*dot(p,dir.xz)+.3*size.w);
        let surge=sin(t*1.16+.34*p.x+.19*p.y+size.w)+.32*sin(t*1.83-.15*p.x+.22*p.y);
        let reach=abs(size.y)*select(.16,.04,mesh==RL_METRIDIUM);
        world+=(dir*(.6*wave+.25*surge)+vec3f(-dir.z,0.,dir.x)*.2*sin(t*.96+size.w))*w*reach;
        world.y-=.05*w*reach*abs(wave);
    }
    var out:LifeOut;
    out.clip=view.vp*vec4f(world,1.);
    if (u32(traits.w+.5)&1u)!=0u {
        let d=distance(at.xyz,view.eye_time.xyz);
        let fade=rl_fade(mesh);
        let coarse=mesh==RL_URCHIN_PURPLE+RL_URCHIN_COARSE || mesh==RL_URCHIN_RED+RL_URCHIN_COARSE;
        let fine=mesh==RL_URCHIN_PURPLE || mesh==RL_URCHIN_RED;
        // The fine urchin hands over to its coarse level at 2.5 m (one or the
        // other, never both); everything small leaves at its fade's end.
        if (coarse && d<2.5) || (fine && d>=2.5) || d>fade.y+.3 { out.clip=vec4f(2.,2.,2.,1.); }
    }
    out.world=world-view.eye_time.xyz;
    out.normal=quat_rotate(rot,normal/size.xyz);
    out.color=color;
    // A per-instance offset so two stones of one family never share a pattern.
    out.local=local+select(vec3f(0.),vec3f(fract(at.x*.137+at.z*.071)*50.),rl_rock(mesh));
    out.mesh=mesh;
    out.traits=vec4f(traits.y,traits.z,traits.w,at.w);
    out.height=local.y;
    return out;
}

fn rl_bump(n:vec3f,h:f32,w:vec3f)->vec3f {
    let px=dpdx(w); let py=dpdy(w);
    let tx=cross(py,n); let ty=cross(n,px); let det=dot(px,tx);
    return normalize(n-sign(det)*(dpdx(h)*tx+dpdy(h)*ty)/max(abs(det),1e-8));
}
fn rl_hash3(c:vec3f)->vec3f { return vec3f(grain(c),grain(c+vec3f(17.,3.,5.)),grain(c+vec3f(7.,29.,11.))); }
// A packed layer of round bodies of `cell` metres (polyps, barnacles):
// x the body (1 at its centre, 0 between), y its rim, z the cell's hash.
fn rl_cells(p:vec3f,cell:f32,fill:f32)->vec3f {
    // The lattice turned off the rock's axes; clamp radius <= 0.47 and keep the cell centre
    // strictly inside [rad, 1-rad] so every body falls C1-smoothly to 0 BEFORE any cube wall
    // (zero discontinuous step edges under screen-space dpdx/dpdy normal bump).
    let turn=mat3x3f(vec3f(.788,.497,-.363),vec3f(-.401,.862,.310),vec3f(.467,-.098,.879));
    let q=turn*p/cell; let c=floor(q);
    let rad=min(fill*(.75+.25*grain(c+vec3f(3.,1.,9.))),0.47);
    let j=rad+(1.-2.*rad)*rl_hash3(c);
    let r=length(q-c-j)/max(rad,1e-4);
    return vec3f(1.-smoothstep(.55,1.,r),smoothstep(.55,.8,r)*(1.-smoothstep(.85,1.,r)),grain(c));
}
// Smooth organic 2-octave FBM noise (no cell borders or polygonal steps).
fn rl_fbm(p:vec3f)->f32 {
    return 0.65*stone_noise(p)+0.35*stone_noise(p*2.17+vec3f(11.3,7.1,19.7));
}
// Desaturate by `k` toward the luminance: the reef's pigments stay matte.
fn rl_matte(c:vec3f,k:f32)->vec3f { return mix(c,vec3f(dot(c,vec3f(.2126,.7152,.0722))),k); }

// Strawberry anemone clone colours (Corynactis californica): smooth organic
// transitions across salmon-pink, warm coral-orange, crimson-rose and pale pink
// (zero violet-blue channel spike that turns electric indigo under water).
fn rl_clone_smooth(t:f32)->vec3f {
    let a=vec3f(.66,.20,.17); // warm salmon-rose
    let b=vec3f(.66,.27,.08); // coral-orange
    let c=vec3f(.58,.11,.13); // deep crimson
    let d=vec3f(.68,.38,.32); // pale warm pink
    let u=clamp(t,0.,1.)*3.;
    if u<1. { return mix(a,b,smoothstep(0.,1.,u)); }
    if u<2. { return mix(b,c,smoothstep(0.,1.,u-1.)); }
    return mix(c,d,smoothstep(0.,1.,u-2.));
}
fn rl_clone(h:f32)->vec3f { return rl_clone_smooth(h); }
fn rl_sponge_smooth(t:f32)->vec3f {
    let a=vec3f(.64,.42,.07); // vibrant yellow-ochre
    let b=vec3f(.72,.28,.055); // bright Pacific orange sponge
    let c=vec3f(.50,.10,.065); // crimson Acarnus
    let d=vec3f(.56,.46,.30); // warm cream
    let u=clamp(t,0.,1.)*3.;
    if u<1. { return mix(a,b,smoothstep(0.,1.,u)); }
    if u<2. { return mix(b,c,smoothstep(0.,1.,u-1.)); }
    return mix(c,d,smoothstep(0.,1.,u-2.));
}
fn rl_sponge_colour(h:f32)->vec3f { return rl_sponge_smooth(h); }

// Fast dual-scale warped cellular caustic web dancing across sunlit Pacific reef surfaces.
fn rl_caustic_layer(p:vec2f,t:f32)->f32 {
    let q=p+0.34*vec2f(sin(p.y*1.32+t*1.18),cos(p.x*1.24-t*0.94));
    let a=abs(sin(q.x*1.90+q.y*1.08+t*1.35));
    let b=abs(sin(-q.x*1.24+q.y*1.82-t*1.10));
    let c=abs(sin(q.x*0.74-q.y*1.54+t*0.86));
    let r=min(min(a,b),c);
    return pow(1.0-r,5.0);
}
fn rl_caustic(world:vec3f,sun:vec3f,depth:f32,up:f32)->f32 {
    let t=view.eye_time.w;
    let p=world.xz+sun.xz*(depth/max(sun.y,0.25));
    let web=0.65*rl_caustic_layer(p*1.12,t)+0.45*rl_caustic_layer(p*1.82+vec2f(4.3,-2.7),-t*0.82);
    let mask=smoothstep(-0.08,0.60,up)*exp(-0.075*depth);
    return clamp(1.0+(web-0.24)*1.65*mask,0.62,2.65);
}

struct RockCover { alb:vec3f, n:vec3f, ao:f32, rough:f32 };
// The reef's cover by facing, shelter and depth on one rock fragment.
fn rl_rock_cover(i:LifeOut,world:vec3f,n0:vec3f,footprint:f32,d:f32)->RockCover {
    let region=u32(i.traits.y+.5);
    let barren=i.traits.w;
    let cobble=i.mesh>=RL_COBBLE;
    let p=i.local;
    let pm=select(p,p*2.4,cobble);
    let ao=i.color.a;
    // Rocks past 16 m attenuate rapidly into Pacific blue-green water: skip expensive
    // 9-tap triplanar scans and sub-centimetre micro-noise on distant silhouettes.
    if d>16.0 {
        let base_m=stone_noise(pm*2.6+vec3f(3.7,1.9,8.3));
        var far_alb=i.color.rgb*vec3f(0.84,0.88,0.82)*(0.80+0.34*base_m);
        if region==0u {
            let far_crust=smoothstep(.35,.65,stone_noise(p*2.3+9.));
            far_alb=mix(far_alb,vec3f(.30,.10,.11),far_crust*0.35);
        }
        let foot_ao=mix(0.68,1.0,smoothstep(0.0,0.16,i.height));
        return RockCover(rl_matte(far_alb,.14),n0,mix(1.,ao,.78)*foot_ao,0.68);
    }
    // Use 2.2x triplanar coastal rock scan scale on outcrops (3.8x on small cobbles)
    // so upward-facing rock crowns show razor-crisp pores, cracks & mineral relief.
    let scan_mul=select(2.2,3.8,cobble);
    var m=ReefSurface(i.color.rgb,n0,1.,0.72);
    m=reef_material(14u,world*scan_mul,i.local*scan_mul,dpdx(i.world)*scan_mul,dpdy(i.world)*scan_mul,m,1.);
    let scan_luma=clamp(dot(m.colour,vec3f(.3,.5,.2))*3.4,.35,1.85);
    var bare=select(i.color.rgb*1.08,mix(m.colour*0.98,i.color.rgb*scan_luma*1.12,0.46),REEF_MATERIALS);
    // Screen-space micro-detail filter: razor crisp across 1-7 m touch/close views while fading
    // smoothly past ~20 m instead of evaluating sub-pixel noise on distant reefs.
    let fine=exp(-125.*footprint);
    let mid=exp(-36.*footprint);
    // Multi-scale wet Franciscan basalt/greywacke pores, mineral speckles and hairline fissures.
    let mineral_m=stone_noise(pm*6.8+vec3f(3.7,1.9,8.3));
    var mineral_f=0.5;
    if mid>.04 { mineral_f=mix(0.5,stone_noise(pm*26.0+mineral_m*2.4),mid); }
    var mineral_g=0.5;
    if fine>.04 { mineral_g=mix(0.5,stone_noise(pm*68.0),fine); }
    var fracture=0.0;
    if mid>.04 {
        fracture=1.0-smoothstep(0.0,0.11,abs(rl_fbm(pm*4.4+vec3f(2.3,7.1,4.9))-0.5));
        let vein=smoothstep(0.68,0.92,abs(stone_noise(pm*9.5+vec3f(14.1,5.3,2.7))-0.5)*2.0);
        bare=mix(bare,bare*vec3f(1.18,1.16,1.08),vein*0.26*mid);
    }
    bare*=(0.72+0.34*mineral_m+0.28*(mineral_f-0.5)+0.18*(mineral_g-0.5))*(1.0-0.42*fracture*mid);
    var n=m.n;
    let up=n0.y;
    let top=smoothstep(.3,.75,up);
    let under=smoothstep(-.1,-.55,up);
    let wall=max(1.-top-under,0.);
    let depth=max(SEA_Y-world.y,0.);
    let foot=1.-smoothstep(.02,.22,i.height);         // sand-scoured rock burial foot
    let n1=stone_noise(p*1.7);
    let n2=stone_noise(p*3.1+17.);
    let n3=stone_noise(p*1.4+41.);
    let sand=vec3f(.27,.225,.145);
    var alb=bare;
    let bump_s=select(1.0,0.25,cobble);
    var h=(0.015*(mineral_m-0.5)*mid+0.0095*(mineral_f-0.5)*fine+0.005*(mineral_g-0.5)*fine-0.013*fracture*mid)*bump_s;
    var rough=m.rough;
    if region==2u {
        // The Bay: barnacles and mussels near the surface, silt over upper faces.
        let silt=smoothstep(.1,.6,up)*(.55+.45*n1);
        let cells=rl_cells(p,.016,.62);
        let barnacle=(1.-.85*silt)*smoothstep(.3,.5,n2+.25*(1.-smoothstep(1.,6.,depth)));
        let plates=mix(vec3f(.30,.28,.24),mix(vec3f(.44,.42,.37),vec3f(.10,.09,.08),smoothstep(.8,1.,cells.x)),smoothstep(0.,.3,cells.x));
        let shell=mix(vec3f(.33,.31,.27),plates,fine)*(1.-.3*cells.y*fine);
        let mussel=smoothstep(.52,.66,n1)*(1.-smoothstep(2.5,4.,depth))*(1.-silt*.5);
        let mus=vec3f(.035,.040,.052)*(.7+.6*stone_noise(p*vec3f(40.,90.,40.))*mid);
        alb=mix(alb,shell,barnacle*select(.8,.5,fine<.2));
        alb=mix(alb,mus,mussel);
        let film=smoothstep(.4,.8,up)*(1.-smoothstep(.8,2.5,depth))*smoothstep(.4,.6,n3);
        alb=mix(alb,vec3f(.07,.12,.03),film*.65);
        alb=mix(alb,vec3f(.14,.115,.085)*(.8+.4*n2),silt*.85);
        h+=.004*cells.x*barnacle*(1.-silt)+.006*mussel*stone_noise(p*60.)*fine;
    } else if region==1u {
        // Surf-scoured shallow Pacific stone (e.g. Ocean Beach): keep rich weathered
        // Franciscan granite/greywacke mineral contrast without harsh bump squiggles.
        let pit=stone_noise(pm*vec3f(11.,19.,11.)+mineral_m*2.1);
        let dark_speck=smoothstep(0.62,0.88,stone_noise(pm*30.0));
        let quartz_speck=smoothstep(0.68,0.88,stone_noise(pm*38.0+vec3f(7.3,2.9,11.1)));
        alb=bare*mix(vec3f(1.04,1.00,0.92),vec3f(0.58,0.55,0.50),dark_speck*0.58)*(0.82+0.36*pit);
        alb=mix(alb,vec3f(0.44,0.40,0.33),quartz_speck*0.26);
        let algae_film=smoothstep(.48,.78,n2)*top*.26;
        alb=mix(alb,vec3f(.10,.105,.055),algae_film);
        alb=mix(alb,sand*(.85+.3*n1),foot*.46);
        h+=(0.006*(pit-0.5)*mid-0.0025*dark_speck*fine)*bump_s;
        rough=mix(rough,0.62,0.35);
    } else {
        // Pacific rocky reef at 5-15 m: dark wet Franciscan basalt/greywacke with crisp
        // bumpy calcified crustose coralline plates, barnacle rosettes, velvety crimson
        // algal turf, strawberry anemones & porous sponges across ALL crowns and flanks.
        let turf_w=smoothstep(.42,.66,n1+.10-.52*barren-.25*wall-.5*under)*(1.-foot*.75)*(top+.42*wall)*0.52;
        let fol_w=smoothstep(.60,.80,n2)*(1.-barren)*top*0.60;
        let carpet_w=smoothstep(.48,.66,n3+.12*(1.-ao))*(wall+under+top*.20)*smoothstep(2.5,4.,depth);
        let sponge_w=smoothstep(.58,.78,n2+.14*under)*(wall*.62+under+top*.40);
        let crust_w=smoothstep(.32,.62,stone_noise(p*2.3+9.)+.20*barren);
        // Authentic dark wet Franciscan grey-olive basalt (zero flat pastel mauve).
        alb=bare*vec3f(0.84,0.88,0.82);
        rough=mix(0.42,0.78,mineral_m);
        if crust_w>.01 {
            // Calcified crustose coralline: continuous organic scalloped lobes & crusty mineral
            // texture (100% C1-continuous FBM/noise — zero cube-grid seams or tiled scales).
            var mottle=0.5; var lobe=0.5; var knob=0.5;
            if mid>.04 {
                mottle=mix(0.5,stone_noise(p*7.5+vec3f(3.1,7.4,1.9)),mid);
                lobe=mix(0.5,0.5+0.5*sin(rl_fbm(p*5.2+vec3f(8.3,2.1,13.7))*11.5+mottle*3.0),mid);
            }
            if fine>.04 { knob=mix(0.5,stone_noise(p*58.+mottle*2.0),fine); }
            let rim=smoothstep(0.62,0.92,lobe)*(1.-smoothstep(0.92,1.0,lobe));
            var crust=mix(vec3f(.28,.09,.10),vec3f(.44,.15,.16),smoothstep(0.25,0.78,mottle))*(.80+.28*lobe+.18*rim)*(.82+.34*scan_luma);
            crust=mix(crust,vec3f(.26,.12,.13),barren*.22)*(1.-.10*barren);
            alb=mix(alb,crust,crust_w*0.56);
            h+=(.0075*(lobe-0.5)*mid+.0070*(knob-0.5)*fine)*crust_w;
            rough=mix(rough,0.68,crust_w*0.55);
        }
        // Scattered rocky-reef barnacle rosettes & encrusting calcareous bumps on rock crowns.
        let barn_patch=smoothstep(.58,.80,n3)*(top*0.75+wall*0.65)*(1.-foot);
        if barn_patch>.01 && mid>.04 {
            let b_cells=rl_cells(p,.024,.44);
            let b_alb=mix(vec3f(.24,.23,.19),vec3f(.06,.055,.05),smoothstep(.72,1.,b_cells.x));
            alb=mix(alb,b_alb,b_cells.x*barn_patch*0.64*mid);
            h+=.0065*b_cells.x*barn_patch*mid;
        }
        if turf_w>.01 {
            // Red algal turf: dark wet crimson-maroon velvety moss preserving crisp rock bump.
            var fuzz=.5;
            if fine>.04 { fuzz=mix(.5,stone_noise(p*vec3f(95.,75.,95.)),fine); }
            var mottle=.5;
            if mid>.04 { mottle=mix(.5,stone_noise(p*11.+23.),mid); }
            alb=mix(alb,vec3f(.22,.075,.055)*(.68+.58*scan_luma)*(.64+.72*fuzz)*(.76+.48*mottle)*(.85+.3*n3),turf_w);
            h+=.0085*(fuzz-.5)*2.*fine*turf_w;
            rough=mix(rough,0.78,turf_w*0.60);
        }
        if fol_w>.01 {
            // Foliose reds: deep wet burgundy-crimson blades.
            alb=mix(alb,vec3f(.28,.062,.068)*(.8+.4*stone_noise(p*13.)),fol_w);
        }
        if carpet_w>.01 {
            // Corynactis: smooth FBM-blended warm Pacific clones (zero polygonal/vertical seams).
            let clone=rl_clone_smooth(stone_noise(p*1.15+41.));
            var polyp=clone*.80;
            if fine>.04 {
                let poly=rl_cells(p,.017,.58);
                polyp=mix(polyp,mix(clone*.48,mix(clone,vec3f(.52,.44,.40),.32*poly.y),poly.x),fine);
                h+=.004*poly.x*fine*carpet_w;
            }
            alb=mix(alb,polyp,carpet_w*0.85);
        }
        if sponge_w>.01 {
            // Encrusting sponges: smooth organic colonies with dark oscula pores.
            var sp=rl_sponge_smooth(stone_noise(p*1.4+17.));
            if mid>.04 {
                let osc=rl_cells(p,.035,.22);
                var pores=.5;
                if fine>.04 { pores=mix(.5,stone_noise(p*140.),fine); }
                sp*=(.85+.25*pores)*(1.-.75*osc.x*mid);
                h+=.003*(pores-.5)*2.*fine*sponge_w;
            }
            alb=mix(alb,sp,sponge_w*0.85);
        }
        // Sand burial blending smoothly round the rock foot and flat shelves.
        let flat_top=smoothstep(.86,.97,up);
        var dust=0.;
        if flat_top>.01 { dust=flat_top*smoothstep(.60,.82,stone_noise(p*4.3+5.)); }
        alb=mix(alb,sand*(.82+.36*n2),max(dust*.45,foot*.52));
    }
    if abs(h)>1e-5 && mid>.02 { n=rl_bump(n,h,i.world); }
    // Combine baked mesh crevice AO, triplanar scan AO, and grounded foot contact AO.
    let foot_ao=mix(0.68,1.0,smoothstep(0.0,0.16,i.height));
    let final_ao=mix(1.,ao*m.ao,.78)*foot_ao;
    return RockCover(rl_matte(alb,.14),n,final_ao,rough);
}

// The attached life's pigments (linear), by mesh and the instance's pick.
fn rl_life_albedo(i:LifeOut,footprint:f32)->vec3f {
    let h=i.traits.x;
    let a=i.color.a;
    let p=i.local;
    let fine=exp(-180.*footprint);
    switch i.mesh {
        case RL_URCHIN_PURPLE, RL_URCHIN_PURPLE+RL_URCHIN_COARSE: { return i.color.rgb*mix(vec3f(.85,1.,.9),vec3f(1.1,.9,1.1),h); }
        case RL_URCHIN_RED, RL_URCHIN_RED+RL_URCHIN_COARSE: { return i.color.rgb*(.8+.4*h); }
        case RL_BAT_STAR: {
            // Patiria miniata: organically mottled burnt-orange, terracotta-crimson, plum or ochre,
            // modulated by baked Blender dorsal ridge & grounded rim AO (fleshy leather look).
            var c=vec3f(.66,.16,.042);
            if h>.3 { c=vec3f(.72,.29,.048); }
            if h>.55 { c=vec3f(.42,.10,.16); }
            if h>.75 { c=vec3f(.58,.32,.075); }
            if h>.88 { c=mix(vec3f(.62,.18,.048),vec3f(.40,.10,.16),smoothstep(0.38,0.62,stone_noise(p*45.))); }
            let mottle=0.74+0.40*stone_noise(p*65.)+0.16*mix(.5,stone_noise(p*260.),fine);
            return c*i.color.rgb*mottle;
        }
        case RL_OCHRE_STAR: {
            let c=select(vec3f(.28,.075,.17),vec3f(.64,.22,.048),h>.62);
            let spines=rl_cells(p,.009,.4);
            return mix(c,vec3f(.55,.50,.45),spines.x*.6*fine)*i.color.rgb;
        }
        case RL_METRIDIUM: {
            // Giant plumose anemone: warm apricot-cream / peach-salmon tones calibrated
            // to stay softly warm ivory & salmon even after 8-10 m Pacific red attenuation.
            var c=vec3f(1.08,.68,.36);
            if h>.50 { c=vec3f(1.15,.48,.22); }
            if h>.82 { c=vec3f(.96,.58,.30); }
            let ang=atan2(p.z,p.x);
            let feather=0.5+0.5*sin(ang*64.+length(p.xz)*135.+5.*stone_noise(p*32.));
            let soft_fringe=mix(0.84,1.10+0.18*mix(0.5,feather,fine),smoothstep(0.18,0.95,a));
            return c*i.color.rgb*soft_fringe;
        }
        case RL_CORYNACTIS: {
            let c=rl_clone(h);
            return mix(c*.48,mix(c,vec3f(.58,.48,.44),.38*a),smoothstep(.2,.6,a));
        }
        case RL_SPONGE: {
            let osc=rl_cells(p,.03,.22);
            return rl_sponge_colour(h)*(.85+.25*stone_noise(p*140.)*fine)*(1.-.75*osc.x);
        }
        case RL_CORALLINE: { return mix(vec3f(.44,.08,.09),vec3f(.70,.22,.20),a*a); }
        case RL_RED_TUFT: {
            // Rich wet burgundy-crimson Monterey foliose red algae on bushy 24-frond cluster
            // (modulated by baked inner-base cushion AO, never bright lavender origami stars).
            let c=select(vec3f(.36,.048,.055),vec3f(.46,.075,.085),h>.5);
            let rib=0.80+0.34*sin(p.y*110.+p.x*65.+3.*stone_noise(p*24.));
            return c*i.color.rgb*rib*(.75+.45*a);
        }
        case RL_PTERYGOPHORA, RL_LAMINARIA: {
            // Earthy woody stipe and leathery mottled golden-olive-chestnut corrugated kelp blades.
            if i.height<.14 || i.color.b<.6 { return vec3f(.22,.13,.024)*(.82+.36*stone_noise(p*32.)); }
            let bull=0.78+0.34*sin((p.x+p.z)*145.+4.*stone_noise(p*22.));
            let mottle=0.78+0.44*stone_noise(p*28.+vec3f(3.1,1.7,5.3));
            return mix(vec3f(.38,.24,.024),vec3f(.52,.35,.034),a)*bull*mottle*(.85+.3*h);
        }
        case RL_MUSSELS: { return vec3f(.032,.036,.048)*(.8+.6*stone_noise(p*70.)); }
        case RL_BARNACLES: { return mix(vec3f(.44,.42,.37),vec3f(.10,.09,.08),smoothstep(.75,1.,a)); }
        case RL_SHELL_CLAM: { return vec3f(.24,.21,.16)*(.8+.3*h); }
        case RL_SHELL_MUSSEL: { return mix(vec3f(.038,.044,.058),vec3f(.32,.31,.33),step(.7,h)); }
        default: { return i.color.rgb; }
    }
}

@fragment fn fs_life(i:LifeOut,@builtin(front_facing) front:bool)->@location(0) vec4f {
    let eye=view.eye_time.xyz;
    let world=i.world+eye;
    let d=length(i.world);
    // The habitat window's far fade (habitat.wgsl); small life fades out
    // before the window's outer ring drops it (reef_life.rs `upload`).
    let flags=u32(i.traits.z+.5);
    let far_rock=(flags&RL_FAR_ROCK)!=0u;
    if far_rock {
        if d>KF_FAR_FADE.x && grain(floor(world*74.))<smoothstep(KF_FAR_FADE.x,KF_FAR_FADE.y,d) { discard; }
    } else if d>10. && grain(floor(world*74.))<smoothstep(10.,15.,d) { discard; }
    let small=(flags&1u)!=0u;
    let fade=rl_fade(i.mesh);
    if small && fade.y-fade.x>.2 && grain(floor(world*97.)+3.)<smoothstep(fade.x,fade.y,d) { discard; }
    if i.mesh==RL_METRIDIUM && i.color.a>0.55 {
        // Silky feathery marginal cilia cutout on outer plume tips (keeps lush velvety fullness).
        let ang=atan2(i.local.z,i.local.x);
        let r_cyl=length(i.local.xz);
        let cilia=0.5+0.5*sin(ang*95.+i.local.y*160.+4.5*stone_noise(i.local*45.))*cos(r_cyl*140.-i.local.y*85.);
        let edge_fade=smoothstep(0.58,0.98,i.color.a);
        if cilia<edge_fade*0.45 { discard; }
    }
    let footprint=max(length(dpdx(i.world)),length(dpdy(i.world)));
    var n=normalize(i.normal+vec3f(0.,1e-6,0.));
    var alb:vec3f;
    var ao=1.;
    var rough=0.85;
    let rock=rl_rock(i.mesh);
    if rock {
        let c=rl_rock_cover(i,world,n,footprint,d);
        alb=c.alb; n=c.n; ao=c.ao; rough=c.rough;
    } else {
        if !front { n=-n; }
        if i.mesh==RL_PTERYGOPHORA || i.mesh==RL_LAMINARIA {
            // Corrugated bullation normal relief on understory kelp blades (kills smooth plastic look).
            let rib_h=0.0045*sin((i.local.x+i.local.z)*145.+4.*stone_noise(i.local*22.))*exp(-60.*footprint);
            n=rl_bump(n,rib_h,i.world);
        }
        alb=rl_matte(rl_life_albedo(i,footprint),.14)*.88;
    }
    let v=normalize(-i.world);
    var sun=light.dir.xyz;
    if CANOPY_LIGHT { sun=-refract(-sun,vec3f(0.,1.,0.),1./1.333); }
    let depth=max(SEA_Y-world.y,0.);
    let region=u32(i.traits.y+.5);
    var caustic=1.0;
    if region<2u && n.y>-0.08 && depth<22.0 { caustic=rl_caustic(world,sun,depth,n.y); }
    let lambert=max(dot(n,sun),0.);
    var ambient=mix(light.ground.rgb,light.sky.rgb,clamp(.52+.46*n.y,0.,1.))+light.ambient.rgb;
    if CANOPY_LIGHT { ambient+=reef_sky(n)*light.ambient.w*light.environment.w; }
    var radiance=alb*(ambient*ao+light.key.rgb*lambert*caustic*mix(1.,ao,.5))/3.14159;
    if rock && REEF_MATERIALS {
        // Dielectric reflection at the water/mineral boundary (matches habitat.wgsl).
        let hv=normalize(sun+v); let nv=max(dot(n,v),0.001); let nh=max(dot(n,hv),0.);
        let a2=pow(clamp(rough,0.32,1.),4.);
        let g=nh*nh*(a2-1.)+1.;
        let distribution=a2/(3.14159*g*g);
        let visibility=0.5/max(nv*sqrt(a2+(1.-a2)*lambert*lambert)+lambert*sqrt(a2+(1.-a2)*nv*nv),0.001);
        let fresnel=0.0043+0.9957*pow(1.-clamp(dot(v,hv),0.,1.),5.);
        radiance+=light.key.rgb*(lambert*caustic*distribution*visibility*fresnel);
    }
    if i.mesh==RL_METRIDIUM {
        // Warm pearlescent feathery subsurface glow through delicate anemone plumes.
        let tip=i.color.a;
        radiance+=alb*vec3f(1.32,1.06,0.74)*(0.30*max(-dot(n,sun),0.)*light.key.rgb*caustic+0.20*tip*light.sky.rgb)/3.14159;
    } else if i.mesh==RL_PTERYGOPHORA || i.mesh==RL_LAMINARIA {
        // Rich honey-amber translucency through understory kelp blades.
        radiance+=alb*vec3f(1.55,0.85,0.14)*(0.44*max(-dot(n,sun),0.)*light.key.rgb*caustic+0.16*light.sky.rgb)/3.14159;
    } else if i.mesh==RL_RED_TUFT {
        // Soft ruby translucency through thin foliose red algae blades.
        radiance+=alb*vec3f(1.35,0.65,0.75)*(0.45*max(-dot(n,sun),0.)*light.key.rgb*caustic+0.22*light.sky.rgb)/3.14159;
    } else if rl_sways(i.mesh) || i.mesh==RL_CORYNACTIS {
        radiance+=alb*light.key.rgb*.14*max(-dot(n,sun),0.)*caustic;
    }
    if i.mesh==RL_MUSSELS || i.mesh==RL_SHELL_MUSSEL || i.mesh==RL_BAT_STAR {
        let hv=normalize(sun+v); radiance+=light.key.rgb*.05*pow(max(dot(n,hv),0.),36.)*caustic;
    }
    return vec4f(max(radiance,vec3f(0.)),1.);
}
