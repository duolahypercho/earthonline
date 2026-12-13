// (`--fish-life`) Reef, kelp-bed and Bay fish (ocean_life/fish.rs): each fish's
// path, heading and body wave as functions of the water's clock, so the window
// never stores a fish's state. The output is scene-linear like the habitat's;
// the water pass carries it to the eye.
struct Light { dir:vec4f, key:vec4f, rim_dir:vec4f, rim:vec4f, sky:vec4f, ground:vec4f, ambient:vec4f, environment:vec4f, sh:array<vec4f,9> };
struct FishView {
    vp:mat4x4f,
    eye_time:vec4f,
    // The threat the fish read (`--fish-flight`): the diver's lagged position, w the reach (0: none).
    diver:vec4f,
    drift:vec4f,
    // The fade's start and end (m), the personal space kept from the eye without flight (m).
    fade:vec4f,
};
@group(0) @binding(0) var<uniform> view:FishView;
@group(1) @binding(0) var<uniform> light:Light;
fn reef_sky(n:vec3f)->vec3f {
    let x=n.x; let y=n.y; let z=n.z;
    return max(vec3f(0.), light.sh[0].xyz*0.282095
        + 0.488603*(light.sh[1].xyz*y + light.sh[2].xyz*z + light.sh[3].xyz*x)
        + 1.092548*(light.sh[4].xyz*x*y + light.sh[5].xyz*y*z + light.sh[7].xyz*x*z)
        + light.sh[6].xyz*(0.315392*(3.*z*z-1.)) + light.sh[8].xyz*(0.546274*(x*x-y*y)));
}
struct Out {
    @builtin(position) clip:vec4f,
    // World position less the eye (precision several kilometres from the origin).
    @location(0) rel:vec3f,
    @location(1) normal:vec3f,
    @location(2) color:vec3f,
    // The mesh's rest position (mesh units: length 1), the markings' frame.
    @location(3) local:vec3f,
    // Species, part, fin flex, the fish's distance from the eye (m).
    @location(4) @interpolate(flat) tag:vec4f,
    // The part's root (mesh units) and the fish's length (m).
    @location(5) extra:vec4f,
};
const TAU:f32=6.2831853;
fn rotate_xz(p:vec3f,a:f32)->vec3f { let c=cos(a); let s=sin(a); return vec3f(c*p.x-s*p.z,p.y,s*p.x+c*p.z); }
fn h1(x:f32)->f32 { return fract(sin(x*12.9898+4.1414)*43758.5453); }
fn turn_toward(a:f32,b:f32,k:f32)->f32 { return a+k*atan2(sin(b-a),cos(b-a)); }
// Rotate v about the unit axis a by angle t (Rodrigues).
fn about(v:vec3f,a:vec3f,t:f32)->vec3f { let c=cos(t); let s=sin(t); return v*c+cross(a,v)*s+a*dot(a,v)*(1.-c); }

// The state a habit gives a fish at time t.
struct Swim {
    at:vec3f,      // where its centre is (m)
    yaw:f32,       // heading (rotate_xz: local +x, the snout, to (cos, sin))
    pitch:f32,     // nose up (rad)
    roll:f32,
    beats:f32,     // tail beats completed (the body wave's phase / 2 pi)
    amp:f32,       // tail-beat amplitude (share of the length)
    fin:f32,       // pectoral beats completed
    fin_amp:f32,   // pectoral sweep (rad)
    bottom:bool,   // a fish that holds the bed (flight: darts off when nearly touched)
};

// Tail beats over a swim at mean speed u (body lengths per second) for time
// t, by Bainbridge's (1958) relation U = L/4 (3f - 4): f = 4/3 + 4U/(3L).
// `rest` scales the 4/3 Hz intercept, the beat a hovering fish keeps.
fn bainbridge(t:f32,distance_bl:f32,rest:f32)->f32 { return 4./3.*rest*t + 4./3.*distance_bl; }
// Bainbridge's amplitude is 0.2 L at full caudal swimming; a fish cruising
// slowly on its fins beats the tail far less (INFERRED ramp to 1.5 L/s).
fn tail_amp(u:f32)->f32 { return 0.2*(0.12+0.88*smoothstep(0.05,1.5,u)); }
// Burst and coast (Videler and Weihs 1982): the beat stops for a glide now and
// then, on the fish's own cycle (INFERRED 2.5-5 s, about a quarter gliding).
fn glide(t:f32,seed:f32)->f32 {
    let period=2.5+2.5*h1(seed*3.1);
    return 0.2+0.8*smoothstep(-0.55,-0.1,sin(TAU*t/period+seed*19.));
}

@vertex fn vs(@location(0) pos:vec3f,@location(1) normal:vec3f,@location(2) color:vec4f,@location(6) blade:vec4f,
              @location(3) home:vec4f,@location(4) body:vec4f,@location(5) path:vec4f,@location(7) pace:vec4f)->Out {
    let t=view.eye_time.w;
    let L=body.x;
    let species=body.y;
    let habit=u32(body.z+.5);
    let seed=body.w;
    var s:Swim;
    var hidden=false;
    s.at=home.xyz; s.yaw=home.w; s.pitch=0.; s.roll=0.; s.beats=0.; s.amp=0.; s.fin=0.; s.fin_amp=0.; s.bottom=false;
    let swell=vec2f(cos(SWELL_DIR),sin(SWELL_DIR));
    let surge=SURGE_M*sin(t*SWELL_OMEGA-0.029*dot(home.xz,swell));
    if habit==0u {
        // A mid-water aggregation (blue and black rockfish): the school hovers or
        // mills slowly round its place, heads together, carried by the surge;
        // each member keeps its own place in it, wanders and turns a little.
        let school=pace.x;
        let w=pace.y; let r=pace.z;
        var heading=home.w;
        var centre=home.xyz;
        var cruise=0.;
        if abs(w)>1e-5 {
            let u=w*t+school*TAU;
            centre+=vec3f(r*cos(u),0.,r*sin(u));
            heading=u+sign(w)*1.5707963;
            cruise=abs(w)*r/L;
        }
        heading+=0.35*sin((0.05+0.04*h1(school*7.3))*t+school*11.)+0.18*sin((0.11+0.06*h1(school*3.9))*t+school*5.);
        centre+=vec3f(swell.x*surge,0.30*sin(0.09*t+school*5.),swell.y*surge);
        let f=pace.w;
        let wander=L*vec3f(0.35*sin((0.25+0.3*h1(f*1.3))*t+f*9.),0.18*sin((0.3+0.3*h1(f*2.9))*t+f*4.),0.35*sin((0.2+0.35*h1(f*5.1))*t+f*7.));
        s.at=centre+rotate_xz(path.xyz+wander,heading);
        s.yaw=heading+0.16*sin((0.3+0.4*h1(f*8.3))*t+f*3.)+0.09*sin((0.7+0.5*h1(f*6.7))*t+f*13.);
        s.pitch=0.07*sin((0.2+0.3*h1(f*4.4))*t+f*2.);
        let u=cruise+0.12*path.w;
        s.beats=bainbridge(t,cruise*t,0.85+0.3*h1(f*9.1))+f*7.;
        s.amp=tail_amp(u)*glide(t,f);
        s.fin=(1.6+0.8*h1(f*3.3))*t+f*5.;
        s.fin_amp=0.05+0.35*(1.-smoothstep(0.5,2.,u));
    } else if habit==1u {
        // The habitat's small schooling fish (shiner perch, topsmelt, anchovy-sized
        // baitfish): its orbit round its own place, each school its own pace and
        // turning sense, each fish its own lag, heave and heading.
        let f=pace.w;
        let w=pace.y;
        let rx=path.x; let rz=path.y;
        let lap=w*t+pace.x+0.24*sin(f*TAU)+0.10*sin(0.71*t+f*TAU);
        let heave=0.075*sin(lap*1.8+0.55*f*TAU)+0.027*sin(1.43*t+f*TAU);
        s.at=home.xyz+rotate_xz(vec3f(cos(lap)*rx,heave+0.04*sin(lap*2.+f*TAU),sin(lap)*rz),home.w);
        s.at+=vec3f(swell.x*surge,0.,swell.y*surge)*0.6;
        let sense=sign(w);
        s.yaw=home.w+atan2(rz*cos(lap)*sense,-rx*sin(lap)*sense)+0.08*sin((0.4+0.5*h1(f*2.3))*t+f*17.);
        s.pitch=0.16*cos(lap*1.8+0.55*f*TAU)*sense*0.6;
        let u=abs(w)*0.5*(rx+rz)/L;
        s.beats=bainbridge(t,u*t,1.)+f*7.;
        s.amp=tail_amp(u)*glide(t,f);
        s.fin=2.*t+f*3.;
        s.fin_amp=0.12;
    } else if habit==2u {
        // Foragers near the bed (surfperches, kelp greenling): a loose group on
        // one irregular loop, each in its own lane a fixed lag behind the
        // next, stopping now and then to pick at the rock.
        let f=pace.w;
        let w=pace.x; let period=pace.y; let k=pace.z;
        let a=path.x; let b=path.y; let lane=path.z;
        let g=fract(abs(w)*13.7+home.w);
        // Stop and go: u's rate falls to (1 - k) of the mean once a period.
        let cycle=TAU*t/period+g*TAU;
        let u=w*(t-k*period/TAU*sin(cycle))-path.w;
        let dudt=abs(w)*(1.-k*cos(cycle));
        let r=lane*(1.+0.18*sin(2.*u+g*9.)+0.10*sin(3.*u+g*5.));
        let dr=lane*(0.36*cos(2.*u+g*9.)+0.30*cos(3.*u+g*5.));
        let p=vec3f(a*r*cos(u),0.10*sin(2.*u+g*3.)+0.06*sin(0.37*t+f*9.),b*r*sin(u));
        var tangent=vec2f(a*(dr*cos(u)-r*sin(u)),b*(dr*sin(u)+r*cos(u)))*sign(w);
        s.at=home.xyz+rotate_xz(p,home.w)+vec3f(swell.x*surge,0.,swell.y*surge)*0.4;
        s.yaw=home.w+atan2(tangent.y,tangent.x)+0.10*sin((0.5+0.5*h1(f*3.7))*t+f*11.);
        let speed=length(tangent)*dudt/L;
        // Surfperches tip head-down to pick at the rock while stopped.
        let picking=1.-smoothstep(0.15,0.5,dudt/max(abs(w),1e-4));
        s.pitch=-0.38*picking*select(0.3,1.,species<5.5)+0.05*sin(0.8*t+f*5.);
        s.at.y-=0.12*picking*select(1.,0.3,species<5.5);
        let mean=abs(w)*lane*0.5*(a+b)/L;
        let distance=mean*(t-k*period/TAU*sin(cycle));
        s.beats=bainbridge(t,distance,0.9+0.2*h1(f*5.3))+f*7.;
        s.amp=tail_amp(speed)*select(1.,0.45,species<5.5);
        // Labriform rowing (Drucker and Jensen 1996): the pectorals carry the
        // slow swim, beating faster with speed (INFERRED 1.4 Hz + 1 per L/s).
        s.fin=1.4*t+distance+f*5.;
        s.fin_amp=select(0.25,0.55,species<5.5);
    } else if habit==3u {
        // Hovering beside rock or kelp (kelp rockfish): still, often at an odd
        // angle, drifting a hand's breadth and slowly turning.
        let f=pace.w;
        let d=path.z;
        s.at=home.xyz+d*vec3f(0.5*sin((0.11+0.1*h1(f*2.1))*t+f*9.),0.3*sin((0.13+0.1*h1(f*4.3))*t+f*3.),0.5*sin((0.09+0.1*h1(f*6.2))*t+f*6.));
        s.at+=vec3f(swell.x*surge,0.,swell.y*surge)*0.25;
        s.yaw=home.w+0.30*sin((0.04+0.04*h1(f*5.5))*t+f*7.);
        s.pitch=path.x+0.05*sin(0.3*t+f*4.);
        s.roll=path.y;
        s.beats=bainbridge(t,0.,0.7)+f*7.;
        s.amp=0.012;
        s.fin=1.1*t+f*5.;
        s.fin_amp=0.22;
        s.bottom=true;
    } else if habit==5u {
        // (`--harbor-seals`) A harbor seal passing on a straight course, weaving
        // a little and rising and sinking; it beats its hind flippers side to
        // side together (phocid swimming), about once a second (INFERRED).
        var tt=t-pace.x;
        if tt< -2048. { tt+=4096.; }
        hidden=tt<0. || tt>path.w;
        let dir=vec2f(path.x,path.y);
        let across=vec3f(-dir.y,0.,dir.x);
        let weave=0.4*tt+seed*6.;
        let rise=0.25*tt+seed*9.;
        s.at=home.xyz+vec3f(dir.x,0.,dir.y)*path.z*tt+across*0.25*sin(weave)+vec3f(0.,0.35*sin(rise),0.);
        s.yaw=home.w+atan(0.1*cos(weave)/max(path.z,0.1));
        s.pitch=atan(0.0875*cos(rise)/max(path.z,0.1));
        s.beats=1.05*t+seed*7.;
        s.amp=0.10;
        s.fin=0.4*t;
        s.fin_amp=0.03;
    } else {
        // Resting on rock or the bed (lingcod, cabezon, gopher rockfish,
        // sculpins, sanddabs): still but for the fins and the gills; now and
        // then a short twitch that turns the fish a little (INFERRED timing).
        let f=pace.w;
        let period=pace.x;
        let cycle=t/period+f*31.;
        let k=floor(cycle);
        let tau=fract(cycle);
        let twitch=sin(3.14159*clamp(tau/0.08,0.,1.));
        let before=0.3*(h1(k-1.+f*17.)-0.5);
        let now=0.3*(h1(k+f*17.)-0.5);
        s.yaw=home.w+mix(before,now,smoothstep(0.,0.08,tau));
        s.pitch=path.x; s.roll=path.y;
        s.beats=bainbridge(t,0.,1.3)+f*7.;
        s.amp=0.004+0.10*twitch;
        s.fin=0.7*t+f*5.;
        s.fin_amp=0.07+0.25*twitch;
        s.bottom=true;
    }
    // Flight (`--fish-flight`): every fish gives way to the diver; a school
    // splits either side of the diver's path and closes behind (the fountain
    // effect: Hall, Wardle and MacLennan 1986, Mar. Biol. 91, 143-148); bottom
    // fish hold still until nearly touched, then dart off along the bed.
    var fear=0.;
    if habit==5u {
        // The seal is not afraid of the diver.
    } else if view.diver.w>0. {
        if !s.bottom {
            var away=s.at-view.diver.xyz;
            away.y*=.45;
            let dist=length(away);
            let reach=view.diver.w;
            fear=1.-smoothstep(.45*reach,1.35*reach,dist);
            if fear>0. {
                var flee=away/max(dist,1e-3);
                let drift=view.drift.xz;
                let speed=length(drift);
                if speed>.05 {
                    let side=vec2f(-drift.y,drift.x)/speed;
                    let sgn=select(-1.,1.,dot(away.xz,side)>=0.);
                    flee=normalize(mix(flee,vec3f(side.x*sgn,0.,side.y*sgn),.7*smoothstep(.05,.5,speed)));
                }
                flee.y*=.3;
                s.at+=flee*(fear*reach*(.75+.5*h1(seed*7.1)));
                s.at.y=min(s.at.y,SEA_Y-.15);
                s.yaw=turn_toward(s.yaw,atan2(flee.z,flee.x),fear);
                s.pitch*=1.-fear;
            }
        } else {
            var away=s.at-view.diver.xyz;
            fear=1.-smoothstep(.5,1.3,length(away));
            away.y=0.;
            let flee=away/max(length(away),1e-3);
            s.at+=flee*fear*.7;
            s.yaw=turn_toward(s.yaw,atan2(flee.z,flee.x),fear);
        }
    } else if view.fade.z>0. {
        // Without flight a fish still keeps out of the diver's face (INFERRED,
        // inside the 1-5 m flight distances measured for divers).
        var away=s.at-view.eye_time.xyz;
        let dist=length(away);
        let push=1.-smoothstep(.3*view.fade.z,view.fade.z,dist);
        if push>0. {
            let flee=away/max(dist,1e-3);
            s.at+=flee*push*.6*view.fade.z;
            if !s.bottom { s.yaw=turn_toward(s.yaw,atan2(flee.z,flee.x),.6*push); }
            fear=.5*push;
        }
    }
    s.amp=max(s.amp,0.16*fear);
    // The body wave runs from snout to tail about one length long, its
    // amplitude rising toward the tail (carangiform; Videler 1993, Fish Swimming).
    var loc=pos;
    var n=normal;
    let along=clamp(0.5-pos.x,0.,1.);
    // A seal bends only its hind body and flippers.
    let seal=habit==5u;
    let env=select(0.10+0.90*along*along,0.02+0.98*pow(smoothstep(0.35,1.,along),1.6),seal);
    let denv=select(1.8*along,(0.98*pow(smoothstep(0.35,1.,along+.01),1.6)-0.98*pow(smoothstep(0.35,1.,along-.01),1.6))/.02,seal);
    let phase=TAU*s.beats-TAU*along*select(1.,0.6,seal);
    let beat=mix(sin(phase),sin(2.4*phase),fear*.6);
    let lateral=s.amp*env*beat;
    // The bend's slope along the body (d lateral / d along) turns the normals round y.
    let slope=s.amp*(denv*beat-env*TAU*select(1.,0.6,seal)*cos(phase));
    let part=u32(blade.w+.5);
    let flex=blade.z;
    if part==3u || part==4u {
        // Pectoral and pelvic fins row about their bases.
        let side=select(-1.,1.,pos.z>=0.);
        let root=vec3f(blade.x,blade.y,pos.z*select(0.15,0.6,part==3u));
        let sweep=s.fin_amp*select(0.5,1.,part==3u)*(0.55+0.45*sin(TAU*s.fin+select(1.3,0.,part==3u)));
        let axis=normalize(vec3f(0.25,side,0.));
        let d=about(loc-root,vec3f(0.,1.,0.),-side*(sweep-0.25*s.fin_amp));
        loc=root+about(d,axis,0.35*sweep*sin(TAU*s.fin+1.6));
        n=about(about(n,vec3f(0.,1.,0.),-side*(sweep-0.25*s.fin_amp)),axis,0.35*sweep*sin(TAU*s.fin+1.6));
    } else if part==1u {
        // The soft rays of the median fins ripple.
        loc.z+=flex*0.018*sin(TAU*(s.fin*0.7)+8.*along+seed*9.);
    } else if part==2u {
        // The caudal fin's rays trail the stroke.
        loc.z-=flex*0.35*s.amp*cos(phase);
    } else if part==6u {
        loc.x-=flex*0.01*sin(t*1.3+seed*7.);
    }
    loc.z+=lateral;
    // x runs against `along`: the tangent (1, 0, -slope).
    let tilt=-atan(slope);
    n=vec3f(n.x*cos(tilt)-n.z*sin(tilt),n.y,n.x*sin(tilt)+n.z*cos(tilt));
    // Roll about the body's axis, pitch, then the heading.
    let cr=cos(s.roll); let sr=sin(s.roll);
    loc=vec3f(loc.x,cr*loc.y-sr*loc.z,sr*loc.y+cr*loc.z);
    n=vec3f(n.x,cr*n.y-sr*n.z,sr*n.y+cr*n.z);
    let cp=cos(s.pitch); let sp=sin(s.pitch);
    loc=vec3f(cp*loc.x-sp*loc.y,sp*loc.x+cp*loc.y,loc.z);
    n=vec3f(cp*n.x-sp*n.y,sp*n.x+cp*n.y,n.z);
    let world=rotate_xz(loc*L,s.yaw)+s.at;
    var out:Out;
    out.clip=view.vp*vec4f(world,1.);
    if hidden { out.clip=vec4f(2.,2.,2.,1.); } // outside its pass: off screen, no area
    out.rel=world-view.eye_time.xyz;
    out.normal=rotate_xz(n,s.yaw);
    out.color=color.rgb*(0.88+0.24*h1(seed*5.7));
    out.local=pos;
    out.tag=vec4f(species,f32(part),flex,length(s.at-view.eye_time.xyz));
    out.extra=vec4f(blade.x,blade.y,L,0.);
    return out;
}

fn grain(p:vec3f)->f32 { var a=fract(p*vec3f(.1081,.1037,.0953)); a+=dot(a,a.yzx+19.31); return fract((a.x+a.y)*a.z); }
fn vnoise(p:vec3f)->f32 {
    let c=floor(p); let v=fract(p); let u=v*v*(3.-2.*v);
    let a=mix(grain(c),grain(c+vec3f(1,0,0)),u.x); let b=mix(grain(c+vec3f(0,1,0)),grain(c+vec3f(1,1,0)),u.x);
    let d=mix(grain(c+vec3f(0,0,1)),grain(c+vec3f(1,0,1)),u.x); let e=mix(grain(c+vec3f(0,1,1)),grain(c+vec3f(1,1,1)),u.x);
    return mix(mix(a,b,u.y),mix(d,e,u.y),u.z);
}
// Round spots on a jittered lattice (cell size in mesh units): 1 inside a spot.
fn spots(p:vec2f,cell:f32,radius:f32,seed:f32,blur:f32)->f32 {
    let g=p/cell; let c=floor(g);
    var best=9.;
    for (var j=-1; j<=1; j++) { for (var i=-1; i<=1; i++) {
        let k=c+vec2f(f32(i),f32(j));
        let o=vec2f(grain(vec3f(k,seed)),grain(vec3f(k.yx,seed+7.)));
        let size=0.6+0.8*grain(vec3f(k,seed+3.));
        best=min(best,length(g-k-o)/size);
    } }
    return 1.-smoothstep(radius-blur,radius+blur,best);
}

@fragment fn fs(i:Out,@builtin(front_facing) front:bool)->@location(0) vec4f {
    let d=i.tag.w;
    // The window's far fish fade out, dithered (the temporal pass smooths it).
    if d>view.fade.x && grain(vec3f(floor(i.clip.xy),floor(view.eye_time.w*60.)%16.))<smoothstep(view.fade.x,view.fade.y,d) { discard; }
    let species=u32(i.tag.x+.5);
    let part=u32(i.tag.y+.5);
    var n=normalize(i.normal+vec3f(0.,1e-6,0.));
    if !front { n=-n; }
    let p=i.local;
    // A pixel's footprint in mesh units (the fish's length is one).
    let footprint=max(length(dpdx(i.rel)),length(dpdy(i.rel)))/max(i.extra.z,0.01);
    var alb=i.color;
    if part==0u {
        // Species markings the vertices cannot carry (the fish's own frame),
        // faded to their mean where a pixel would alias them.
        let fine=1.-smoothstep(0.004,0.012,footprint);
        if species==4u {
            // Striped seaperch: vivid copper-orange flanks with iridescent electric-blue stripes.
            alb=mix(alb,alb*vec3f(1.55,1.10,0.72),0.65);
            let band=0.5+0.5*sin(TAU*(p.y+0.012*sin(9.*p.x))/0.024);
            let lower=smoothstep(0.08,0.0,p.y)*smoothstep(-0.16,-0.10,p.y)*smoothstep(-0.32,-0.18,p.x)*smoothstep(0.42,0.32,p.x);
            let stripe=smoothstep(0.52,0.8,band)*lower;
            alb=mix(alb,vec3f(.08,.28,.62),stripe*mix(.45,.90,fine));
            // Electric blue cheek scribbles.
            let cheek=smoothstep(0.30,0.36,p.x)*smoothstep(0.46,0.40,p.x);
            alb=mix(alb,vec3f(.09,.30,.64),cheek*smoothstep(.58,.8,vnoise(vec3f(p.x*60.,p.y*60.,1.)))*fine);
        } else if species==6u || species==7u {
            // Kelp greenling: male's electric turquoise spots ringed in rust, female's warm gold spots.
            let male=species==6u;
            let reach=select(1.,smoothstep(-0.05,0.15,p.x),male);
            let s=spots(vec2f(p.x,p.y+0.3*p.z),0.035,0.42,select(5.,2.,male),0.06);
            let ring=spots(vec2f(p.x,p.y+0.3*p.z),0.035,0.55,select(5.,2.,male),0.06)-s;
            let spot=select(vec3f(.52,.26,.06),vec3f(.10,.36,.62),male);
            alb=mix(alb*1.22,spot,s*reach*mix(.45,.92,fine));
            if male { alb=mix(alb,vec3f(.34,.14,.04),ring*reach*fine*.7); }
        } else if species==18u {
            // Harbor seal: dark spots and rings over the grey (fine, scattered).
            let s=spots(vec2f(p.x,p.y+0.4*p.z),0.028,0.32,17.,0.10);
            alb=mix(alb,alb*vec3f(.35,.34,.33),s*mix(.5,.9,fine)*smoothstep(-.07,-.02,p.y));
        } else if species==8u {
            // Lingcod: dark copper blotches and spots over the mottle.
            let s=spots(vec2f(p.x,p.y+0.2*p.z),0.05,0.5,11.,0.12);
            alb=mix(alb,alb*vec3f(.45,.38,.30),s*.8*smoothstep(-.06,0.,p.y));
        } else if species<=3u || species==5u || species==9u || species==15u || species==16u || species==17u {
            // Pacific rockfish, perch & greenling: crisp mottled flanks & bright countershaded bellies.
            let m=vnoise(vec3f(p.x*45.,p.y*45.,p.z*20.+f32(species)));
            alb*=1.22+(m-.5)*.38*fine;
            // Bright silvery-cream ventral flank countershading so 3D bodies pop off dark reef rock.
            let belly=smoothstep(0.03,-0.12,p.y);
            alb=mix(alb,max(alb*1.45,vec3f(.38,.44,.48)),belly*0.52);
            if species==3u || species==15u {
                // Gopher & black-and-yellow rockfish: warm golden-ochre dorsal saddles.
                let saddle=smoothstep(0.55,0.78,vnoise(vec3f(p.x*16.,p.y*12.,f32(species))));
                alb=mix(alb,vec3f(.68,.46,.08),saddle*smoothstep(-0.04,0.08,p.y)*0.72);
            } else if species==2u {
                // Kelp rockfish: warm olive-gold camouflage over kelp gallery.
                alb*=vec3f(1.25,1.18,0.78);
            }
        }
        if species==13u {
            // Sanddabs take the sand's tone, speckled (camouflage; INFERRED).
            alb*=0.72*(0.85+0.3*vnoise(vec3f(p.x*90.,p.z*90.,3.)));
        }
        if species<9u || (species>=15u && species<=17u) {
            // Scales: a fine diamond lattice, only while resolved.
            let q=vec2f(p.x*0.7071-p.y*0.7071,p.x*0.7071+p.y*0.7071)*110.;
            let sc=abs(fract(q.x)-.5)+abs(fract(q.y)-.5);
            let resolved=1.-smoothstep(0.0015,0.004,footprint);
            alb*=1.-0.07*smoothstep(.35,.5,sc)*resolved;
        }
    }
    if part>=1u && part<=3u && species!=18u {
        // Fin rays: dark lines through a paler membrane, radiating from the
        // fin's base (the median fins' rays lean back), while resolved.
        var ray=0.;
        if part==1u { ray=p.x*55.+p.y*22.; }
        else if part==2u { ray=atan2(p.y,-0.5-p.x+0.32)*14.; }
        else { ray=atan2(p.y-i.extra.y,p.x-i.extra.x)*13.; }
        let resolved=1.-smoothstep(0.006,0.02,footprint);
        let line=smoothstep(0.55,0.95,0.5+0.5*cos(TAU*ray));
        alb*=mix(1.,1.18-0.30*line,resolved*(0.4+0.6*i.tag.z));
    }
    var gloss=0.;
    if part==5u {
        // The eye: a dark pupil in its iris, a wet cornea.
        let e=clamp(i.tag.z,0.,1.);
        alb=mix(alb,vec3f(.006,.006,.007),1.-smoothstep(.50,.62,e));
        gloss=1.;
    }
    let to_eye=-i.rel;
    let v=normalize(to_eye);
    var sun=light.dir.xyz;
    if CANOPY_LIGHT { sun=-refract(-sun,vec3f(0.,1.,0.),1./1.333); }
    let fin=part>=1u && part<=4u && species!=18u;
    if FISH_WAVE_OPTICS {
        // Use the same hemispherical irradiance and diffuse sky as the reef.
        var fill=mix(light.ground.rgb,light.sky.rgb,clamp(.52+.46*n.y,0.,1.))+light.ambient.rgb;
        if CANOPY_LIGHT { fill+=reef_sky(n)*light.ambient.w*light.environment.w; }
        let silvery=species==0u || species==4u || species==5u || species==10u || species==11u || species==14u;
        let lit=fish_surface_light(alb,fill,light.key.rgb,dot(n,sun),dot(reflect(-sun,n),v),
                                   footprint,silvery,fin,part==5u);
        return vec4f(max(lit,vec3f(0.0)),1.0);
    }
    let world=i.rel+view.eye_time.xyz;
    let depth=max(SEA_Y-world.y,0.);
    let t_c=view.eye_time.w;
    let cp=world.xz+sun.xz*(depth/max(sun.y,0.25));
    let cw=min(abs(sin(cp.x*1.9+cp.y*1.1+t_c*1.4)),abs(sin(-cp.x*1.3+cp.y*1.8-t_c*1.1)));
    let caustic=1.0+0.95*pow(1.0-cw,4.0)*smoothstep(-0.1,0.6,n.y)*exp(-0.08*depth);
    let lambert=max(dot(n,sun),0.);
    // Sculptural 3D countershading: sunlit dorsal ridge, curved flank & sandy reef bounce.
    var ambient=mix(light.ground.rgb*1.85+light.sky.rgb*0.30,light.sky.rgb*1.25,clamp(.52+.46*n.y,0.,1.))+light.ambient.rgb;
    if CANOPY_LIGHT { ambient+=reef_sky(n)*light.ambient.w*light.environment.w; }
    var radiance=alb*(ambient*1.32+light.key.rgb*lambert*caustic*1.48)/3.14159;
    if fin {
        // Thin fin membranes glow softly with transmitted sunlight and skylight.
        radiance+=alb*light.key.rgb*0.44*max(-dot(n,sun),0.)*caustic/3.14159+alb*light.sky.rgb*0.26/3.14159;
    }
    // Wet iridescent fish scales: distinct 3D cylindrical specular highlight & grazing rim.
    let h=normalize(sun+v);
    let fres=pow(1.-clamp(dot(n,v),0.,1.),2.6);
    let silver=select(1.15,2.6,species==0u || species==4u || species==5u || species==10u || species==11u || species==14u);
    radiance+=light.key.rgb*caustic*(0.13*silver*pow(max(dot(n,h),0.),14.)*select(1.,0.,fin)+0.35*gloss*pow(max(dot(n,h),0.),90.));
    radiance+=light.sky.rgb*0.11*silver*fres*select(1.,0.35,fin);
    if species==10u || species==11u || species==14u {
        // Silvery schooling baitfish flash brightly as they bank in the current.
        radiance+=light.key.rgb*caustic*.22*pow(max(dot(n,h),0.),20.)*(.42+.58*alb);
    }
    return vec4f(max(radiance,vec3f(0.)),1.);
}
