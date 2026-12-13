// The first seven rows are shared with the city's Look uniform. The opaque
// output is scene-linear; the existing water pass transports it to the eye.
struct Light { dir:vec4f, key:vec4f, rim_dir:vec4f, rim:vec4f, sky:vec4f, ground:vec4f, ambient:vec4f, environment:vec4f, sh:array<vec4f,9> };
// The same cosine-convolved sky coefficients used by the water lighting.
fn reef_sky(n:vec3f)->vec3f {
    let x=n.x; let y=n.y; let z=n.z;
    return max(vec3f(0.), light.sh[0].xyz*0.282095
        + 0.488603*(light.sh[1].xyz*y + light.sh[2].xyz*z + light.sh[3].xyz*x)
        + 1.092548*(light.sh[4].xyz*x*y + light.sh[5].xyz*y*z + light.sh[7].xyz*x*z)
        + light.sh[6].xyz*(0.315392*(3.*z*z-1.)) + light.sh[8].xyz*(0.546274*(x*x-y*y)));
}
struct View { vp:mat4x4f, eye_time:vec4f, diver:vec4f, drift:vec4f, current:vec4f, ripple_origin:vec4f, ripples:array<vec4f,64> };
@group(0) @binding(0) var<uniform> view:View;
@group(1) @binding(0) var<uniform> light:Light;
struct Out {
    @builtin(position) clip:vec4f,
    @location(0) world:vec3f,
    @location(1) normal:vec3f,
    @location(2) color:vec3f,
    @location(3) local:vec3f,
    @location(4) @interpolate(flat) kind:u32,
    // A pile's deck (`--pier-piles`): out-edge direction, distance to it, underside, pigment.
    @location(5) @interpolate(flat) pile:vec4f,
    // (`--kelp-forest`, kelp_forest.wgsl) a plant's dither band (x, y), or a far
    // rock copy's (x: 1 alone, 2 beside the window's own rock).
    @location(6) @interpolate(flat) fade:vec4f,
};
fn rotate_xz(p:vec3f,a:f32)->vec3f {
    let c=cos(a);let s=sin(a);
    return vec3f(c*p.x-s*p.z,p.y,s*p.x+c*p.z);
}
fn hash1(x:f32)->f32 { return fract(sin(x*12.9898+4.1414)*43758.5453); }
// Turn angle `a` toward `b` by the share `k` along the shorter way.
fn turn_toward(a:f32,b:f32,k:f32)->f32 { return a+k*atan2(sin(b-a),cos(b-a)); }
// The tilt of a buoyant stipe in a steady current: drag (~u^2) against its
// floats' lift, tan(lean) = u^2 / LEAN_U^2. INFERRED: 45 degrees at 0.6 m/s,
// the speed at which a bull-kelp canopy starts to be pulled under.
const LEAN_U2: f32 = 0.36;
// The fouling on a pile at height y (the zonation in ocean_life/piles.rs):
// barnacles, mussels, low-tide algae and the subtidal anemones, as weights.
fn pile_zones(y:f32,jitter:f32)->vec4f {
    let b_top=MHHW_Y+0.04+jitter; let mid=SEA_Y+0.22+jitter; let low=MLLW_Y-0.12+jitter;
    let barnacle=smoothstep(mid-0.06,mid+0.08,y)*(1.-smoothstep(b_top-0.08,b_top+0.06,y));
    let mussel=smoothstep(low-0.08,low+0.10,y)*(1.-smoothstep(mid-0.06,mid+0.10,y));
    let algae=smoothstep(MLLW_Y-1.10+jitter,MLLW_Y-0.55+jitter,y)*(1.-smoothstep(low-0.05,low+0.15,y));
    let anemone=1.-smoothstep(MLLW_Y-0.95+jitter,MLLW_Y-0.40+jitter,y);
    return vec4f(barnacle,mussel,algae,anemone);
}
@vertex fn vs(@location(0) pos:vec3f,@location(1) normal:vec3f,@location(2) color:vec4f,
              @location(3) at:vec4f,@location(4) size:vec4f,@location(5) traits:vec4f,@location(6) blade:vec4f)->Out{
    let kind=u32(traits.x+.5);
    if KELP_FOREST && kind>=KF_NEAR && kind<=KF_FAR { return kf_vs(pos,normal,color,at,size,traits,blade); }
    var loc=pos;let t=view.eye_time.w;
    var root=at.xyz;
    var yaw=at.w;
    var norm=normal;
    var surface_coord=pos;
    var pile=vec4f(0.);
    var dropped=false;
    if PIER_PILES && kind==PILE_KIND {
        // Fouling thickens the pile: thin barnacles, a lumpy mussel bed,
        // clumped anemones below, silt and little growth at the foot.
        yaw=0.;
        let y=at.y+pos.y*size.y;
        let q=vec3f(pos.x*size.x,y,pos.z*size.z);
        let zone=pile_zones(y,0.10*(stone_noise(q*1.7+traits.z*9.)-0.5));
        let lump=stone_noise(q*4.6+vec3f(traits.z*17.,0.,0.));
        let clump=stone_noise(q*2.2+vec3f(0.,0.,traits.z*13.));
        let foot=smoothstep(at.y+0.3,at.y+0.9,y);
        let grow=(0.012*zone.x + (0.045+0.075*lump)*zone.y + 0.02*zone.z + (0.015+0.11*smoothstep(0.45,0.8,clump))*zone.w)*foot;
        let r=size.x+grow;
        loc=vec3f(pos.x*r/size.x,pos.y,pos.z*r/size.z);
        surface_coord=vec3f(pos.x*r,y,pos.z*r);
        pile=vec4f(at.w,size.w,traits.y,traits.z);
    } else if FISH_FLIGHT && (kind<=2u || kind==12u || kind==20u) {
        // Each school keeps its own pace and turning sense; every fish gives
        // way to the diver, a school splitting either side of the diver's
        // path and closing again behind (the fountain effect: Hall, Wardle
        // and MacLennan 1986, Mar. Biol. 91, 143-148).
        let bottom=kind==2u || kind==12u;
        var fear=0.;
        var pitch=0.;
        if !bottom {
            let school=hash1(traits.y*3.7+f32(kind));
            let sense=select(1.,-1.,hash1(traits.y*5.3+1.7)>.5);
            var lap=sense*.37*(.6+.8*school)*t+traits.y;
            if DIVE_DETAIL {
                lap += 0.24*sin(size.w) + 0.10*sin(0.71*t + size.w);
                root.y += 0.075*sin(lap*1.8 + 0.55*size.w) + 0.027*sin(1.43*t + size.w);
                pitch = sense*0.16*cos(lap*1.8 + 0.55*size.w);
            }
            root+=rotate_xz(vec3f(cos(lap)*traits.z,.04*sin(lap*2.+size.w),.62*sin(lap)*traits.z),at.w);
            yaw+=atan2(.62*cos(lap)*sense,-sin(lap)*sense);
            if view.diver.w>0. {
                var away=root-view.diver.xyz;
                away.y*=.45;
                let dist=length(away);
                let reach=view.diver.w*select(1.,.7,kind==0u);
                fear=1.-smoothstep(.45*reach,1.35*reach,dist);
                if fear>0. {
                    var flee=away/max(dist,1e-3);
                    let drift=view.drift.xz;
                    let speed=length(drift);
                    if speed>.05 {
                        let side=vec2f(-drift.y,drift.x)/speed;
                        let s=select(-1.,1.,dot(away.xz,side)>=0.);
                        flee=normalize(mix(flee,vec3f(side.x*s,0.,side.y*s),.7*smoothstep(.05,.5,speed)));
                    }
                    flee.y*=.3;
                    root+=flee*(fear*reach*(.75+.5*hash1(size.w*7.1)));
                    root.y=min(root.y,SEA_Y-.15);
                    yaw=turn_toward(yaw,atan2(flee.z,flee.x),fear);
                }
            }
        } else if view.diver.w>0. {
            // Flatfish and sculpins hold still until nearly touched, then dart off along the bed.
            var away=root-view.diver.xyz;
            fear=1.-smoothstep(.5,1.3,length(away));
            away.y=0.;
            let flee=away/max(length(away),1e-3);
            root+=flee*fear*.7;
            yaw=turn_toward(yaw,atan2(flee.z,flee.x),fear);
        }
        let tail=pow(clamp((.34-loc.x)/.84,0.,1.),2.);
        let f=select(10.1,3.3,bottom);
        let beat=mix(sin(t*f+size.w-5.7*loc.x),sin(t*f*2.4+size.w-5.7*loc.x),fear);
        loc.z+=beat*tail*select(.083,.029,bottom)*(1.+.35*fear);
        if !bottom && DIVE_DETAIL {
            let c = cos(pitch); let s = sin(pitch);
            loc = vec3f(c*loc.x - s*loc.y, s*loc.x + c*loc.y, loc.z);
            norm = vec3f(c*norm.x - s*norm.y, s*norm.x + c*norm.y, norm.z);
        }
    } else if kind<=2u || kind==12u || kind==20u {
        let tail=pow(clamp((.34-loc.x)/.84,0.,1.),2.);
        let beat=sin(t*select(10.1,3.3,(kind==2u || kind==12u))+size.w-5.7*loc.x);
        loc.z+=beat*tail*select(.083,.029,(kind==2u || kind==12u));
        if kind<2u || kind==20u {
            // Neighbours follow one orbit, with individual body beats and spacing.
            var lap=.37*t+traits.y;
            if DIVE_DETAIL {
                // Neighbours keep the same school orbit with individual lag and heave.
                let phase = 0.24 * sin(size.w) + 0.10 * sin(0.71*t + size.w);
                lap += phase;
                let heave = 0.075*sin(lap*1.8 + 0.55*size.w) + 0.027*sin(1.43*t + size.w);
                root.y += heave;
                let pitch = 0.16*cos(lap*1.8 + 0.55*size.w);
                let c = cos(pitch); let s = sin(pitch);
                loc = vec3f(c*loc.x - s*loc.y, s*loc.x + c*loc.y, loc.z);
                norm = vec3f(c*norm.x - s*norm.y, s*norm.x + c*norm.y, norm.z);
            }
            root+=rotate_xz(vec3f(cos(lap)*traits.z,.04*sin(lap*2.+size.w),.62*sin(lap)*traits.z),at.w);
            yaw+=atan2(.62*cos(lap),-sin(lap));
        }
    } else if (kind>=3u && kind<=6u) || kind==11u || kind==13u || kind==19u {
        if KELP_VARIETY && (kind==11u || kind==19u) {
            // Each plant carries its own share of the mesh's blades, each blade
            // its own length; crowns turn their blades down the current.
            let plant=hash1(size.w*1.618+at.w*.37);
            if blade.w>.5 {
                let b=hash1(blade.w*.6180339+plant*13.1);
                dropped=b>.45+.5*plant;
                loc=blade.xyz+(loc-blade.xyz)*(.62+.55*hash1(b*31.7+plant));
            }
            let speed=length(view.current.xz);
            if kind==11u && speed>1e-3 {
                yaw=turn_toward(yaw,atan2(view.current.z,view.current.x),.8*smoothstep(.05,.4,speed));
            }
        }
        let height=clamp(pos.y,0.,1.2);
        let p=at.xz;
        let surge=sin(t*1.16+.34*p.x+.19*p.y)+.32*sin(t*1.83-.15*p.x+.22*p.y+pos.y*1.7);
        let bend=height*height;
        loc.x+=bend*(.09+.095*surge);loc.z+=bend*.057*sin(t*.96+.20*p.y+size.w*.13);
        norm=normalize(normal+vec3f(-.08*height*surge,0.,0.));
        if (DIVE_DETAIL && kind==19u) || (COASTAL_HABITAT && (kind==3u || kind==11u)) {
            // Alpha stores distance along an individual blade. Stipes, bladders
            // and the attached end have zero weight. Short waves lag toward the tip.
            let coord = u32(round(color.a*255.));
            let along = f32(coord >> 4u) / 15.;
            if COASTAL_HABITAT && kind==11u {
                let h = clamp(pos.y,0.,1.04);
                let bow = 0.088*sin(4.3*h + 0.26*t + size.w) + 0.054*cos(2.8*h + size.w);
                loc += h*vec3f(bow, -0.23*abs(bow)*h, 0.056*sin(4.7*h + size.w));
            }
            let across = (f32(coord & 15u) - 8.) / 7.;
            surface_coord = vec3f(along, across, select(0., 1., coord != 0u));
            let phase = t*1.48 + size.w + 4.6*pos.y + 2.9*pos.z - 2.8*along;
            let bend_tip = sin(phase)*along*along;
            var flutter = vec3f(0.014*bend_tip, 0.022*bend_tip, 0.017*cos(phase)*along*along);
            if COASTAL_HABITAT {
                // A wave runs from the attachment along each free ribbon.
                // Let the clump trail the same world-space current at any yaw.
                let travel = dot(p,vec2f(cos(SWELL_DIR),sin(SWELL_DIR)));
                let wave = sin(t*SWELL_OMEGA - 0.029*travel - 1.2*along);
                flutter += rotate_xz(vec3f(cos(SWELL_DIR),0.,sin(SWELL_DIR)),-yaw)
                    * (0.083*wave*height*height + 0.037*wave*along*along);
            }
            loc += flutter;
            norm = normalize(norm + vec3f(0., -0.12*bend_tip, 0.07*bend_tip));
        }
    }
    if COASTAL_HABITAT && kind==255u { surface_coord.z = color.a; }
    if REEF_MATERIALS && ((kind>=7u && kind<=9u) || kind==14u || kind==15u || kind==24u || kind==25u) {
        surface_coord=pos*size.xyz;
    }
    var world=rotate_xz(loc*size.xyz,yaw)+root;
    if KELP_VARIETY && (kind==11u || kind==19u) {
        // The stipe bows down the tidal current from its holdfast.
        let u=view.current.xz;
        let speed=length(u);
        let s=clamp(pos.y,0.,1.05);
        let lean=atan(speed*speed/LEAN_U2)*(.65+.7*hash1(size.w*9.7+at.w));
        let dir=u/max(speed,1e-4);
        world+=vec3f(dir.x,0.,dir.y)*(size.y*sin(lean)*pow(s,1.5))-vec3f(0.,size.y*(1.-cos(lean))*s*s,0.);
    }
    var out:Out;out.clip=view.vp*vec4f(world,1.);out.world=world;
    if dropped { out.clip=vec4f(2.,2.,2.,1.); } // a blade this plant lacks: off screen, no area
    out.pile=pile;
    if KELP_FOREST && (kind==14u || kind==15u) { out.fade=vec4f(traits.y,0.,0.,0.); } // a far rock copy (kelp_forest.rs)
    if REEF_ROCKS || CANOPY_LIGHT || REEF_MATERIALS { out.world=world-view.eye_time.xyz; }
    out.normal=rotate_xz(norm/max(size.xyz,vec3f(.001)),yaw);out.color=color.rgb*traits.w;out.kind=kind;out.local=surface_coord;
    return out;
}
fn grain(p:vec3f)->f32{
    var a=fract(p*vec3f(.1081,.1037,.0953));a+=dot(a,a.yzx+19.31);
    return fract((a.x+a.y)*a.z);
}
// Smooth mineral variation in object space avoids flickering where the stone
// recedes below a pixel. The fracture faces keep their own geometric normals.
fn stone_noise(p:vec3f)->f32 {
    let cell=floor(p); let v=fract(p); let u=v*v*(3.-2.*v);
    let a=mix(grain(cell),grain(cell+vec3f(1,0,0)),u.x);
    let b=mix(grain(cell+vec3f(0,1,0)),grain(cell+vec3f(1,1,0)),u.x);
    let c=mix(grain(cell+vec3f(0,0,1)),grain(cell+vec3f(1,0,1)),u.x);
    let e=mix(grain(cell+vec3f(0,1,1)),grain(cell+vec3f(1,1,1)),u.x);
    return mix(mix(a,b,u.y),mix(c,e,u.y),u.z);
}
// (`--bed-ripples`) The lattice node at index c (ocean_life/ripples.rs).
fn ripple_node(c:vec2f)->vec4f {
    let q=clamp(vec2i(c-view.ripple_origin.xy),vec2i(0),vec2i(RIPPLE_SIDE-1));
    return view.ripples[q.y*RIPPLE_SIDE+q.x];
}
// One grain's ripples blended over the four nodes round p: each node a train
// of constant wavenumber, so the phase holds where length or direction change.
// Returns the crest (-1..1 scaled by the node's amplitude) and the height's
// gradient. Height 0.15 of the length (orbital ripples' steepness; Wiberg
// and Harris 1994); crests meander along their length. INFERRED meander.
fn ripple_train(p:vec2f,d50:f32,footprint:f32)->vec3f {
    let g=p/view.ripple_origin.z; let c=floor(g); let f=g-c; let w=f*f*(3.-2.*f);
    var acc=vec3f(0.);
    for (var k=0u; k<4u; k++) {
        let o=vec2f(f32(k&1u),f32(k>>1u));
        let wk=mix(1.-w.x,w.x,o.x)*mix(1.-w.y,w.y,o.y);
        let node=ripple_node(c+o);
        let lambda=clamp(min(ORBITAL_RATIO*node.y,ANORBITAL_D50*d50),0.04,1.5);
        let amp=node.z*wk*(1.-smoothstep(.10*lambda,.35*lambda,footprint));
        if amp<=0. { continue; }
        let d=vec2f(cos(node.x),sin(node.x));
        let x=p-(c+o)*view.ripple_origin.z;
        let along=dot(x,vec2f(-d.y,d.x));
        let kn=6.2831853/lambda;
        let ph=kn*dot(x,d)+node.w+1.2*sin(.35*along+node.w)+.45*sin(.83*along+1.7*node.w);
        let crest=sin(ph)+.22*sin(2.*ph+.8);
        let slope=(cos(ph)+.44*cos(2.*ph+.8))*kn*0.061*lambda;
        acc+=amp*vec3f(crest,d*slope);
    }
    return acc;
}
struct ReefSurface { colour:vec3f, n:vec3f, ao:f32, rough:f32 };
@fragment fn fs(i:Out,@builtin(front_facing) front:bool)->@location(0) vec4f {
    if KELP_FOREST && i.kind>=KF_NEAR && i.kind<=KF_FAR { return kf_fs(i); }
    let eye=view.eye_time.xyz;
    // Interpolating positions relative to the swimmer preserves derivatives
    // on small rock faces several kilometres from the city origin.
    let world=select(i.world, i.world+eye, REEF_ROCKS || CANOPY_LIGHT || REEF_MATERIALS);
    let to_eye=select(eye-i.world, -i.world, REEF_ROCKS || CANOPY_LIGHT || REEF_MATERIALS);
    let d=length(to_eye);
    let up=normalize(cross(dpdy(i.world),dpdx(i.world))+vec3f(0.,.00000001,0.));
    let footprint=max(length(dpdx(i.world)),length(dpdy(i.world)));
    var n=normalize(i.normal+vec3f(0.,.000001,0.));var alb=i.color;
    let v=normalize(to_eye);var sun=light.dir.xyz;
    if CANOPY_LIGHT { sun=-refract(-sun,vec3f(0.,1.,0.),1./1.333); }
    var sky_k=1.;
    var sun_k=1.;
    var bed_crest=0.;
    var coverage=1.;
    if i.kind==255u {
        // Fine sediment and asymmetric crests use world metres. An irregular
        // phase and patches of quiet mud break up the wave trains.
        let p=world.xz;
        let mud=.5+.5*sin(.44*p.x+.25*p.y+.89*sin(.25*p.y));
        var crest=0.;
        var relief=0.;
        if BED_RIPPLES {
            // Ripples sized and turned by the waves working the bed; coarse
            // shell-sand deposits (as materials.wgsl lays them) carry longer ones.
            let deposit=smoothstep(0.23,0.72,stone_noise(vec3f(p*0.43,1.8))+0.10*(1.-i.color.g));
            var r=vec3f(0.);
            if deposit<.98 { r+=(1.-deposit)*ripple_train(p,D50_FINE,footprint); }
            if deposit>.02 { r+=deposit*ripple_train(p,D50_COARSE,footprint); }
            crest=r.x;
            relief=.15;
            bed_crest=r.x;
            n=normalize(select(-up,up,up.y>=0.)-vec3f(r.y,0.,r.z));
        } else {
            let phase=dot(p,vec2f(13.,7.5))+1.13*sin(.86*p.y)+.56*sin(1.38*p.x-.52*p.y);
            crest=sin(phase)+.22*sin(2.*phase+.8);
            relief=(.038+.12*mud)*mix(.6,1.,i.color.g)*exp(-18.*footprint);
            n=normalize(select(-up,up,up.y>=0.)+vec3f(-.89,0.,-.49)*crest*relief);
        }
        if PIER_PILES {
            // A deck overhead takes the sun and most of the sky (piles.rs `shade_bed`).
            sun_k=1.-i.normal.x;
            sky_k=1.-i.normal.z;
        }
        let sand=mix(vec3f(.16,.145,.098),vec3f(.34,.291,.183),clamp(i.color.g*.60+i.color.b*.29,0.,1.));
        let grain_band=exp(-78.*footprint);
        alb=sand*(.76+.22*mud+.10*crest*relief*4.+.36*grain_band*(grain(floor(world*290.))-.5));
        // The red channel marks terrain backed by the city grid. Offshore
        // the sediment itself is the floor, so it must remain opaque.
        if i.color.r>.5 && d>7. {
            let fade=smoothstep(7.,15.,d);
            if SEDIMENT_BLEND {
                // The mean coverage of the old 1/21 m dither, evaluated
                // continuously so grazing rays cannot resolve its cells.
                coverage=1.-fade;
                if coverage<=0. { discard; }
            } else if grain(floor(world*21.))<fade { discard; }
        }
    } else {
        let dither=grain(floor(world*74.));
        if KELP_FOREST && i.fade.x>.5 {
            // (`--kelp-forest`) a far rock copy: where the window's own rock dissolves, then out at the far layer's end.
            if (i.fade.x>1.5 && dither>=smoothstep(10.,15.,d)) || dither<smoothstep(KF_FAR_FADE.x,KF_FAR_FADE.y,d) {discard;}
        } else if d>10. && dither<smoothstep(10.,15.,d){discard;}
        if (i.kind>=7u && i.kind<=10u) || i.kind==14u || i.kind==15u {
            let p=i.local;
            alb*=.86+.10*sin(20.*p.x+6.*p.y+sin(12.*p.z))+.10*grain(floor(p*60.))*exp(-25.*footprint);
        }
    }
    if REEF_ROCKS && !REEF_MATERIALS && ((i.kind>=7u && i.kind<=9u) || i.kind==14u || i.kind==15u || i.kind==24u || i.kind==25u) {
        let p=i.local;
        let inclusion=stone_noise(p*5.6);
        let cleft=stone_noise(p*vec3f(5.,17.,6.)+inclusion*2.8);
        let pit=stone_noise(p*27.);
        let growth=smoothstep(0.47,0.80,inclusion+0.17*n.y-0.08*cleft);
        let weathered=mix(alb,vec3f(0.13,0.075,0.087),0.65*growth);
        alb=weathered*(0.62+0.51*cleft+0.31*pit);
        let relief=0.013*cleft + 0.004*pit;
        let px=dpdx(i.world); let py=dpdy(i.world);
        let tx=cross(py,n); let ty=cross(n,px); let det=dot(px,tx);
        n=normalize(n-sign(det)*(dpdx(relief)*tx+dpdy(relief)*ty)/max(abs(det),1e-8));
    }
    if (DIVE_DETAIL && i.kind==19u) || (COASTAL_HABITAT && i.kind==11u) {
        // Midrib and lengthwise corrugations track the blade as it flexes.
        let t = i.local.x;
        let side = i.local.y;
        let midrib = exp(-18.*abs(side))*(1.-t);
        let phase = 25.*side + 3.8*sin(5.*t+2.7*side);
        let resolved = 1.-smoothstep(0.3,2.,fwidth(phase));
        let groove = 0.5 + 0.5*cos(phase);
        let tissue = alb * select(vec3f(1.19,0.84,0.72),vec3f(1.05,0.99,0.93),COASTAL_HABITAT) * (0.94 + 0.12*groove*resolved)
            + vec3f(0.092,0.036,0.010)*midrib;
        alb = mix(alb,tissue,i.local.z);
        if REEF_MATERIALS && i.local.z>0.5 {
            // The ribbon folds across its midrib. Recover its cross-blade
            // direction from the mesh coordinates after bending in the current.
            let dx=dpdx(i.world); let dy=dpdy(i.world);
            let a=cross(dy,n); let b=cross(n,dx); let det=dot(dx,a);
            let across=sign(det)*(dpdx(side)*a+dpdy(side)*b);
            let axis=across*inverseSqrt(max(dot(across,across),1e-16));
            n=normalize(n+axis*(0.12*sin(phase)*resolved+0.06*side));
        }
    }
    if DIVE_DETAIL && i.kind==20u {
        let belly = 1.-smoothstep(-0.10,0.08,i.local.y);
        alb *= mix(vec3f(0.29,0.41,0.43),vec3f(1.0),belly);
        let eye_dist = length(i.local.xy - vec2f(0.29,0.034));
        alb *= mix(0.11,1.,smoothstep(0.021,0.041,eye_dist));
    }
    if COASTAL_HABITAT && i.kind==11u {
        let t=i.local.x;
        let side=i.local.y;
        let fold=13.*t+2.7*side+1.5*sin(4.8*t+4.*side);
        let tissue=0.5+0.5*sin(21.*t+3.3*side+1.85*sin(fold));
        let resolved=1.-smoothstep(0.37,2.1,fwidth(fold));
        // Smooth millimetre-scale corrugations perturb the lit normal, while
        // irregular amber and olive pigment varies independently across it.
        let relief=0.0018*sin(fold)*resolved*i.local.z;
        let px=dpdx(i.world); let py=dpdy(i.world);
        let tx=cross(py,n); let ty=cross(n,px);
        let det=dot(px,tx);
        n=normalize(n-sign(det)*(dpdx(relief)*tx+dpdy(relief)*ty)/max(abs(det),1.e-9));
        let pigment=mix(vec3f(0.80,0.89,0.75),vec3f(1.07,1.0,0.95),tissue);
        alb*=mix(vec3f(1.),pigment,resolved*i.local.z);
    }
    if COASTAL_HABITAT && i.kind==3u {
        let along=i.local.x; let across=abs(i.local.y);
        let rib=exp(-8.*across);
        let fibre=0.5+0.5*sin(23.*across+2.3*sin(5.*along));
        let resolved=1.-smoothstep(0.05,0.23,fwidth(i.local.y));
        alb *= 0.91+0.12*rib + 0.07*fibre*resolved;
    }
    if i.kind==19u && !DIVE_DETAIL {
        // Midrib and ruffled margins catch light differently as a frond turns.
        alb*=0.87+0.13*sin(i.local.y*70.+i.local.x*26.);
    }
    if i.kind>=16u && i.kind<=18u {
        alb*=0.84+0.25*grain(floor(i.local*64.))*exp(-8.*footprint);
    }
    var mussel=0.;
    if PIER_PILES && i.kind==PILE_KIND {
        // Concrete above the tide's reach, a dark splash band, then the
        // fouling zones: pale barnacles, blue-black mussels, sea lettuce and
        // red algae at the lowest tides, plumose anemones and sponges below.
        let q=i.local; let y=q.y;
        let zone=pile_zones(y,0.10*(stone_noise(q*1.7+i.pile.w*9.)-0.5));
        let fade=exp(-60.*footprint);
        let speck=stone_noise(q*60.+vec3f(i.pile.w*5.,0.,0.));
        var c=vec3f(.40,.39,.36)*(.82+.25*stone_noise(q*vec3f(3.,.6,3.)));
        let splash=smoothstep(MHHW_Y-.05,MHHW_Y+.15,y)*(1.-smoothstep(MHHW_Y+.35,MHHW_Y+.8,y))*smoothstep(.35,.6,stone_noise(q*vec3f(5.,1.5,5.)));
        c=mix(c,vec3f(.07,.07,.065),.85*splash);
        let cone=stone_noise(q*72.);
        let barnacle=mix(vec3f(.50,.48,.43),mix(vec3f(.66,.64,.57),vec3f(.16,.15,.13),smoothstep(.62,.75,cone)),fade);
        let shell=stone_noise(q*vec3f(26.,58.,26.)+vec3f(0.,i.pile.w*3.,0.));
        let mussels=mix(vec3f(.05,.055,.068),mix(vec3f(.03,.035,.05),vec3f(.17,.13,.08),smoothstep(.55,.78,shell)),fade);
        let weed=stone_noise(q*vec3f(6.,3.,6.)+11.);
        let algae=mix(vec3f(.30,.075,.065),vec3f(.17,.38,.09),smoothstep(.4,.6,weed));
        let clump=stone_noise(q*2.2+vec3f(0.,0.,i.pile.w*13.));
        let polyp=stone_noise(q*9.+3.);
        let anemone=mix(vec3f(.70,.66,.58),vec3f(.70,.40,.16),smoothstep(.45,.7,stone_noise(q*1.1+i.pile.w*21.)));
        let crust=mix(vec3f(.21,.17,.12),vec3f(.38,.27,.12),smoothstep(.6,.8,speck)*fade);
        let sub=mix(crust,anemone*(.80+.25*polyp*fade),smoothstep(.45,.8,clump));
        c=mix(c,barnacle,zone.x);
        c=mix(c,mussels,zone.y);
        c=mix(c,algae,zone.z*smoothstep(.35,.55,weed));
        c=mix(c,sub,zone.w);
        alb=c*i.color;
        mussel=zone.y;
        // Shells, cones and polyps raise the surface at centimetres.
        let relief=(.004*zone.x*cone+.010*zone.y*shell+.008*zone.w*polyp)*fade;
        let px=dpdx(i.world); let py=dpdy(i.world);
        let tx=cross(py,n); let ty=cross(n,px); let det=dot(px,tx);
        n=normalize(n-sign(det)*(dpdx(relief)*tx+dpdy(relief)*ty)/max(abs(det),1e-8));
        // The deck over the pile: its nearest edge as a straight line.
        let out_dir=vec2f(cos(i.pile.x),sin(i.pile.x));
        let e=i.pile.y-dot(q.xz,out_dir);
        let rise=i.pile.z-y;
        if rise>0. {
            sky_k=max(UNDER_DECK_FLOOR,.5*(1.-e/max(sqrt(e*e+rise*rise),1e-3)));
            let reach=rise/max(sun.y,.05);
            sun_k=smoothstep(-.25,.25,dot(sun.xz*reach,out_dir)-e);
        }
    }
    var material=ReefSurface(alb,n,1.,1.);
    let mineral=(i.kind>=7u && i.kind<=9u) || i.kind==14u || i.kind==15u || i.kind==24u || i.kind==25u;
    if REEF_MATERIALS && (mineral || i.kind==255u) {
        material=reef_material(i.kind,world,i.local,dpdx(i.world),dpdy(i.world),material,i.color.g);
        n=material.n; alb=material.colour;
    }
    if BED_RIPPLES && i.kind==255u {
        // Troughs hold the coarse lag and detritus, crests the clean fine sand:
        // the albedo follows the crest over the scans too (INFERRED, about +-15 %).
        alb*=1.+.13*bed_crest;
    }
    if !front && i.kind!=255u {n=-n;}
    let lambert=max(dot(n,sun),0.)*sun_k;
    var ambient=(mix(light.ground.rgb,light.sky.rgb,clamp(.52+.46*n.y,0.,1.))+light.ambient.rgb)*sky_k;
    if CANOPY_LIGHT {
        ambient += reef_sky(n)*light.ambient.w*light.environment.w*sky_k; // a deck overhead cuts this sky too (`--pier-piles`)
    }
    if COASTAL_HABITAT && i.kind==255u { ambient *= i.local.z; }
    var radiance=alb*(ambient*material.ao+light.key.rgb*lambert)/3.14159;
    if REEF_MATERIALS && (mineral || i.kind==255u) {
        // Dielectric reflection at the water/mineral boundary (1.333 and 1.52).
        let h=normalize(sun+v); let nv=max(dot(n,v),0.001); let nh=max(dot(n,h),0.);
        let a2=pow(clamp(material.rough,0.28,1.),4.);
        let g=nh*nh*(a2-1.)+1.;
        let distribution=a2/(3.14159*g*g);
        let visibility=0.5/max(nv*sqrt(a2+(1.-a2)*lambert*lambert) + lambert*sqrt(a2+(1.-a2)*nv*nv),0.001);
        let fresnel=0.0043+0.9957*pow(1.-clamp(dot(v,h),0.,1.),5.);
        radiance+=light.key.rgb*(lambert*distribution*visibility*fresnel);
    }
    if i.kind<=1u || i.kind==20u {
        let h=normalize(sun+v);radiance+=light.key.rgb*.11*pow(max(dot(n,h),0.),24.)*(.32+.68*alb);
    }
    if PIER_PILES && i.kind==PILE_KIND {
        // Wet mussel shells glint.
        let h=normalize(sun+v);radiance+=light.key.rgb*sun_k*.06*mussel*pow(max(dot(n,h),0.),40.);
    }
    if (i.kind>=3u && i.kind<=6u) || i.kind==11u || i.kind==19u {
        radiance+=alb*light.key.rgb*.095*max(-dot(n,sun),0.);
    }
    if (DIVE_DETAIL && i.kind==19u) || (COASTAL_HABITAT && i.kind==11u) {
        // A thin lamina receives diffuse sky on both faces. Its backlit warm
        // pigment goes through the same water transport as its reflected light.
        let backside = max(-dot(n,sun), 0.);
        if REEF_MATERIALS && i.local.z>0.5 {
            let thin=smoothstep(0.16,0.89,abs(i.local.y));
            radiance+=vec3f(0.038,0.025,0.006)*thin*backside*light.key.rgb;
        }
        radiance += alb * vec3f(1.0, 0.80, 0.43)
            * (0.11*light.sky.rgb + 0.18*backside*light.key.rgb);
    }
    return vec4f(max(radiance,vec3f(0.)),coverage);
}
