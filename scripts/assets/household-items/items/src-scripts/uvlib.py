import numpy as np
def raster(tris_uv, res=2048):
    """coverage count per texel; strict centre-inside so shared edges do not count twice."""
    cnt=np.zeros((res,res),np.uint16)
    for t in tris_uv:
        p=t*res
        x0,y0=np.floor(p.min(0)).astype(int); x1,y1=np.ceil(p.max(0)).astype(int)
        x0=max(x0,0); y0=max(y0,0); x1=min(x1,res); y1=min(y1,res)
        if x1<=x0 or y1<=y0: continue
        (ax,ay),(bx,by),(cx,cy)=p
        d=(bx-ax)*(cy-ay)-(by-ay)*(cx-ax)
        if abs(d)<1e-9: continue
        X,Y=np.meshgrid(np.arange(x0,x1)+0.5,np.arange(y0,y1)+0.5)
        w0=((bx-X)*(cy-Y)-(by-Y)*(cx-X))/d
        w1=((cx-X)*(ay-Y)-(cy-Y)*(ax-X))/d
        w2=1-w0-w1
        m=(w0>1e-6)&(w1>1e-6)&(w2>1e-6)
        cnt[y0:y1,x0:x1]+=m
    return cnt
def stats(tris_uv, tris_pos, res=2048, texres=2048):
    cnt=raster(tris_uv,res)
    used=int((cnt>0).sum()); over=int((cnt>1).sum())
    a=tris_uv[:,1]-tris_uv[:,0]; b=tris_uv[:,2]-tris_uv[:,0]
    ua=0.5*np.abs(a[:,0]*b[:,1]-a[:,1]*b[:,0])
    pa=0.5*np.linalg.norm(np.cross(tris_pos[:,1]-tris_pos[:,0],tris_pos[:,2]-tris_pos[:,0]),axis=1)
    ok=(pa>1e-10)&(ua>0)
    d=np.sqrt(ua[ok]/pa[ok])*texres; w=pa[ok]; o=np.argsort(d); c=np.cumsum(w[o])/w.sum()
    q=lambda f: float(d[o][min(np.searchsorted(c,f),len(o)-1)])
    return dict(overlap_pct=round(100*over/max(used,1),3), used_pct=round(100*used/res**2,1),
        px_per_m_p05=round(q(.05)), px_per_m_p50=round(q(.5)), px_per_m_p95=round(q(.95)),
        uv_min=[round(float(x),3) for x in tris_uv.reshape(-1,2).min(0)], uv_max=[round(float(x),3) for x in tris_uv.reshape(-1,2).max(0)],
        zero_uv_area_tris=int(((ua<=1e-12)&(pa>1e-10)).sum()), zero_area_tris=int((pa<=1e-10).sum()))
