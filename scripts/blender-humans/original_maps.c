/* Offline skin shading fields. Evaluate at the final texel centres in bind
 * millimetres, independently of chart seams, atlas packing and expression.
 * Called on disjoint row intervals, with a single shared set of output planes. */
#include <math.h>
#include <stdint.h>
#include <string.h>

typedef struct { float x,y,z; } V;
typedef struct { V p; float u,v,s,t,lip,ear; } Corner;
typedef struct { float h; V d; } Field;

static V add(V a, V b) { return (V){a.x+b.x,a.y+b.y,a.z+b.z}; }
static V mul(V a, float b) { return (V){a.x*b,a.y*b,a.z*b}; }
static V sub(V a, V b) { return add(a,mul(b,-1)); }
static float dot(V a,V b) { return a.x*b.x+a.y*b.y+a.z*b.z; }
static V unit(V a) { return mul(a,1.0f/sqrtf(fmaxf(dot(a,a),1e-18f))); }
static float clamp(float a) { return fminf(1.f,fmaxf(0.f,a)); }
static float mix(float a,float b,float t) { return a+t*(b-a); }
static float smooth(float t) { return t*t*(3.f-2.f*t); }
static float fade(float a,float b,float x) { return smooth(clamp((x-a)/(b-a))); }
static float spot(float x,float y,float w,float h) {
    return smooth(clamp(1.f-(x*x)/(w*w)-(y*y)/(h*h)));
}
static uint8_t pack(float x) { return (uint8_t)(255.f*clamp(x)+.5f); }

static float lobe(float u,float c,float w) {
    float t=(u-c)/w;
    return expf(-t*t);
}

static float cell(uint32_t i) {
    i ^= i>>16; i *= 0x7feb352du; i ^= i>>15; i *= 0x846ca68bu; i ^= i>>16;
    return (i>>8)*(2.f/16777216.f)-1.f;
}

/* C1 value field and its analytic derivative in rest space. Rotate the
 * lattice away from the facial axes to avoid axial bands on the nose. */
static Field field(V p, V freq, uint32_t seed) {
    const V a={.48f,-.60f,.64f}, b={.8f,0.f,-.6f}, c={.36f,.8f,.48f};
    V q={p.x*freq.x,p.y*freq.y,p.z*freq.z};
    V xyz={dot(a,q),dot(b,q),dot(c,q)};
    int ix=(int)floorf(xyz.x),iy=(int)floorf(xyz.y),iz=(int)floorf(xyz.z);
    float x=xyz.x-ix,y=xyz.y-iy,z=xyz.z-iz;
    const uint32_t X=0x9e3779b9u,Y=0x85ebca6bu,Z=0xc2b2ae35u;
    uint32_t i=X*ix + Y*iy + Z*iz + seed;
    float u=smooth(x),v=smooth(y),w=smooth(z);
    float h00=cell(i),h10=cell(i+X),h01=cell(i+Y),h11=cell(i+X+Y);
    float k00=cell(i+Z),k10=cell(i+Z+X),k01=cell(i+Z+Y),k11=cell(i+Z+X+Y);
    float h0=mix(h00,h10,u),h1=mix(h01,h11,u),k0=mix(k00,k10,u),k1=mix(k01,k11,u);
    float lo=mix(h0,h1,v),hi=mix(k0,k1,v);
    float dx=mix(mix(h10-h00,h11-h01,v),mix(k10-k00,k11-k01,v),w);
    V d=add(mul(a,6*x*(1-x)*dx),mul(b,6*y*(1-y)*mix(h1-h0,k1-k0,w)));
    d=add(d,mul(c,6*z*(1-z)*(hi-lo)));
    return (Field){mix(lo,hi,w),{d.x*freq.x,d.y*freq.y,d.z*freq.z}};
}
static Field iso(V p,float f,uint32_t seed) { return field(p,(V){f,f,f},seed); }

/* Smoothly cut a recess, retaining the slope where the wall catches light.
 * The amplitude is in mm. Gradients of the much wider regional masks are
 * intentionally excluded from the high-frequency normal. */
static float cut(Field *relief,Field sample,float low,float high,float depth) {
    float t=clamp((sample.h-low)/(high-low));
    relief->h-=depth*smooth(t);
    relief->d=sub(relief->d,mul(sample.d,depth*6*t*(1-t)/(high-low)));
    return smooth(t);
}

static V pixel(const uint8_t *src, int i) {
    return (V){src[i*3],src[i*3+1],src[i*3+2]};
}
static V pigment(const uint8_t *src,int width,float s,float t) {
    float x=fmaxf(0,fminf(s*width-.5f,width-1.f));
    float y=fmaxf(0,fminf(t*width-.5f,width-1.f));
    int i=(int)x,j=(int)y;
    int k=i+j*width,dx=(i+1<width),dy=(j+1<width)*width;
    V low=add(mul(pixel(src,k),1-(x-i)),mul(pixel(src,k+dx),x-i));
    V high=add(mul(pixel(src,k+dy),1-(x-i)),mul(pixel(src,k+dx+dy),x-i));
    return add(mul(low,1-(y-j)),mul(high,y-j));
}

static void shade(V p,V base,V neutral,float lip,float ear,float pitch,V tu,V tv,
                  uint8_t *albedo,uint8_t *normal,uint8_t *rough,uint16_t *height) {
    float x=fabsf(p.x),y=p.y;
    float front=fade(22,76,p.z);
    float orbit=front*spot(x-33,y-1657,26,15);
    float cheek=front*spot(x-36,y-1628,34,25);
    float nose=front*spot(x,y-1625,20,39);
    float brow=front*spot(x,y-1697,59,31);
    float chin=front*spot(x,y-1562,34,22);
    float under=front*spot(x-35,y-1643,30,11);
    float oil=iso(p,.19f,2059).h;
    float redness=iso(p,.115f,292).h+.53f*iso(p,.43f,853).h;
    float freckle=fade(.62f,.90f,iso(p,1.25f,3221).h)*(.16f+.69f*cheek+.27f*nose);
    float fine=1.f-fade(.05f,.22f,pitch);
    float mid=1.f-fade(.13f,.46f,pitch);
    Field ridges=iso(p,5.8f,173);
    Field pits=iso(p,2.85f,1832);
    Field grain=iso(p,1.21f,247);
    Field skin={0,{0,0,0}};
    float line=0,pore=0;
    base=add(neutral,mul(sub(base,neutral),.8f*front));
    if (lip>.5f) {
        /* Vertical clefts stop before reaching the dry outer margin. */
        float t=x/27.2f;
        float seal=1585.6f-2.3f*t*t+.62f*p.x/27.2f-.8f*spot(t,0,.28f,1);
        if (lip>1.5f) {
            float u=p.x/lip;
            t=fabsf(u);
            seal=1585.14f-1.20f*u*u+.34f*u+.27f*u*u*u
                -.42f*lobe(u,-.027f,.21f)+.22f*lobe(u,.338f,.19f)
                +.16f*lobe(u,-.285f,.21f)-.14f*lobe(u,.74f,.18f)+.10f*lobe(u,-.79f,.16f);
        }
        float border=fabsf(y-seal)/(y>seal ? 8.3f:10.1f)+t*t;
        if (lip>1.5f)
            border=fabsf(y-seal)/(y>seal ? 8.8f:10.5f)+t*t*(.74f+.26f*t*t);
        float wet=1.f-fade(.39f,.94f,border);
        /* Flow outward from the contact line and separate the lower
         * pads. Restore cheek pores as the furrows end in dry skin. */
        V flow=p;
        if (lip>1.5f) {
            float u=p.x/lip;
            flow.x-=.14f*u*fabsf(y-seal)+.20f*oil;
            flow.y+=.24f*redness;
            pore=cut(&skin,pits,.15f,.78f,.017f*(1.f-wet)*mid);
        }
        Field clefts=field(flow,(V){1.67f,.30f,.56f},3293);
        line=cut(&skin,clefts,.03f,.65f,mid*(.006f+.024f*wet));
        *rough=pack(.502f-.118f*wet+.041f*line+.04f*oil);
        float dye=.988f-.037f*line+.012f*grain.h;
        if (lip>1.5f) {
            /* Short secondary clefts interrupt the broad vertical folds.
             * Thin the film as the rolls flatten into the corners. */
            Field breaks=field(flow,(V){3.1f,.72f,.93f},7207);
            float wrinkle=cut(&skin,breaks,.13f,.70f,.020f*fine*wet);
            float film=wet*((y>seal?.58f:.93f)+.16f*oil-.15f*line);
            *rough=pack(.519f-.14f*film+.058f*line+.047f*oil+.037f*wrinkle+.05f*pore);
            dye=1.f-.057f*line-.029f*wrinkle-.036f*pore+.018f*grain.h+.024f*redness*wet;
        }
        /* A white multiplier next to a skin-coloured texel creates a
         * bright outline under bilinear filtering. Use the same pigment
         * range on both sides, retaining the complexion at the dry rim. */
        V tint=add(base,mul(sub(neutral,base),1.f-fade(.51f,.90f,border)));
        albedo[0]=pack(tint.x*dye/255.f);
        albedo[1]=pack(tint.y*dye*.995f/255.f);
        albedo[2]=pack(tint.z*dye*.996f/255.f);
    } else {
        float openness=.69f+.29f*cheek+.22f*nose+.1f*brow-.42f*orbit;
        pore=cut(&skin,pits,.22f-.1f*openness,.78f,.024f*openness*mid);
        /* Shallow horizontal folds curve up towards the outer canthus. */
        float mask=fmaxf(.7f*brow,under);
        if (mask>.001f) {
            V flow=p;
            flow.y+=6.1f*spot(x-31,y-1647,25,33);
            Field folds=field(flow,(V){.25f,1.38f,.22f},945);
            line=cut(&skin,folds,.14f,.73f,.017f*mask*mid);
        }
        float gloss=.09f*nose+.065f*brow+.029f*cheek+.052f*orbit+.04f*chin;
        *rough=pack(.519f-gloss+.057f*oil+.031f*grain.h+.053f*pore+.018f*fine*ridges.h);
        /* Original colour carries broad complexion and stubble. New marks
         * are pigment only. Do not put light direction or specular in RGB. */
        float tone=1.f-.105f*freckle-.036f*pore+.012f*grain.h+.008f*fine*ridges.h;
        albedo[0]=pack((base.x*tone+2.3f*redness+1.6f*ear)/255.f);
        albedo[1]=pack((base.y*tone+4.8f*redness-5.7f*ear-4.1f*freckle)/255.f);
        albedo[2]=pack((base.z*tone+4.2f*redness-3.8f*ear-3.2f*freckle)/255.f);
    }
    float ridge_depth=.0037f*fine;
    float grain_depth=.0063f*mid;
    skin.h+=ridge_depth*ridges.h+grain_depth*grain.h;
    skin.d=add(skin.d,add(mul(ridges.d,ridge_depth),mul(grain.d,grain_depth)));
    V n=unit((V){-dot(skin.d,tu),-dot(skin.d,tv),1});
    normal[0]=pack(.5f+.5f*n.x); normal[1]=pack(.5f+.5f*n.y); normal[2]=pack(.5f+.5f*n.z);
    *height=(uint16_t)(65535.f*clamp(.5f+skin.h/.24f)+.5f);
}

/* Barycentric mapping sampled at pixel centres. Array row zero is bottom,
 * matching Blender image memory. The writer reverses rows for PNG. */
void raster(int first,int end,int size,int count,const Corner *corners,
            const uint8_t *src,int sw,uint8_t *albedo,uint8_t *normal,
            uint8_t *rough,uint16_t *height,uint8_t *distance) {
    /* The plate's unpainted border carries the selected skin tone.
     * Use it under both the facial detail and the relative lip tint. */
    V neutral=pixel(src,0);
    for(int k=0;k<count;k++) {
        Corner a=corners[3*k],b=corners[3*k+1],c=corners[3*k+2];
        int bottom=(int)floorf(size*fminf(a.v,fminf(b.v,c.v)));
        int top=(int)ceilf(size*fmaxf(a.v,fmaxf(b.v,c.v)));
        if(top<=first || bottom>=end) continue;
        if(bottom<first)bottom=first;
        if(top>end)top=end;
        int left=(int)floorf(size*fminf(a.u,fminf(b.u,c.u)));
        int right=(int)ceilf(size*fmaxf(a.u,fmaxf(b.u,c.u)));
        if(left<0)left=0;
        if(right>size)right=size;
        float bu=(b.u-a.u)*size,bv=(b.v-a.v)*size;
        float cu=(c.u-a.u)*size,cv=(c.v-a.v)*size;
        float det=bu*cv-bv*cu;
        if(fabsf(det)<1.e-8f) continue;
        float inv=1.f/det;
        V ab=sub(b.p,a.p),ac=sub(c.p,a.p);
        V du=mul(sub(mul(ab,cv),mul(ac,bv)),inv);
        V dv=mul(sub(mul(ac,bu),mul(ab,cu)),inv);
        V tu=unit(du),tv=unit(sub(dv,mul(tu,dot(dv,tu))));
        float pitch=sqrtf(fmaxf(dot(du,du),dot(dv,dv)));
        for(int y=bottom;y<top;y++) {
            float v=y+.5f-a.v*size;
            for(int x=left;x<right;x++) {
                float u=x+.5f-a.u*size;
                float wb=(cv*u-cu*v)*inv,wc=(bu*v-bv*u)*inv;
                if(wb<0 || wc<0 || wb+wc>1.f) continue;
                int i=y*size+x;
                if(distance[i]==0) continue;
                distance[i]=0;
                V p=add(a.p,add(mul(ab,wb),mul(ac,wc)));
                float s=a.s+(b.s-a.s)*wb+(c.s-a.s)*wc;
                float t=a.t+(b.t-a.t)*wb+(c.t-a.t)*wc;
                float ear=a.ear+(b.ear-a.ear)*wb+(c.ear-a.ear)*wc;
                shade(p,pigment(src,sw,s,t),neutral,a.lip,ear,pitch,tu,tv,
                      albedo+3*i,normal+3*i,rough+i,height+i);
            }
        }
    }
}

/* A two-pass distance transform extends the nearest valid texel without
 * modifying the inside of a chart, including the borders of cutouts. */
void gutters(int n,int width,uint8_t *albedo,uint8_t *normal,uint8_t *rough,
             uint16_t *height,uint8_t *distance) {
    for(int d=1;d>=-1;d-=2) {
        for(int y=d>0?0:n-1;y>=0 && y<n;y+=d) {
            for(int x=d>0?0:n-1;x>=0 && x<n;x+=d) {
                int i=y*n+x,j=i;
                if(distance[i]==0)continue;
                if(x-d>=0 && x-d<n && distance[i-d]<distance[j])j=i-d;
                if(y-d>=0 && y-d<n && distance[i-n*d]<distance[j])j=i-n*d;
                if(distance[j]>=width || distance[j]+1>=distance[i])continue;
                distance[i]=distance[j]+1;
                memcpy(albedo+i*3,albedo+j*3,3);
                memcpy(normal+i*3,normal+j*3,3);
                rough[i]=rough[j];
                height[i]=height[j];
            }
        }
    }
}
