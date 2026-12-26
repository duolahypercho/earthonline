"""Cook the native level-sections datum on the regular patch grid.

Sample station elevations at the existing one metre spacing and use their
normal sections to make the height field common across each run. Compact
crossing streets share nodes. Curvature and measured approach elevations
keep their adjustment continuous through the mouths and out to terrain.
The native section applies crown, gutter and footway crossfall afterwards.
"""
import argparse
from pathlib import Path
import json,hashlib,shutil
import numpy as np
import scipy.sparse as sparse
import scipy.sparse.linalg as sla
from scipy.ndimage import distance_transform_edt
from scipy.spatial import cKDTree

root=Path(__file__).resolve().parents[1]
def digest(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def read(path):return json.loads(path.read_bytes())

def controls(folder, *, include_paths=False):
    net=read(folder/'network.json')['corridors']
    sections={s['corridor_idx']:s for s in read(folder/'sections.json')}
    trim={s['corridor_idx']:s for s in read(folder/'layout.json')['trimmed_corridors']}
    stations=[]
    for i,c in enumerate(net):
        if c['level_kind']!='Ground' or c['stairway'] or i not in trim:continue
        if c['highway'] in ('steps','construction','proposed'): continue
        path=c['highway'] in ('footway','pedestrian','path','cycleway')
        if path and not include_paths:continue
        s=sections[i];t=trim[i]
        if path and (len(t['centerline'])<2 or not t['carriageway_polygon']):continue
        line=np.asarray(c['points'],float)
        if len(line)<2:continue
        line=line[np.r_[True,np.linalg.norm(np.diff(line,axis=0),axis=1)>.005]]
        if len(line)<2:continue
        chain=np.r_[0.,np.cumsum(np.linalg.norm(np.diff(line,axis=0),axis=1))]
        length=chain[-1]
        if length<.25:continue
        # Sample half a step in from both ends to avoid double-counting shared endpoints.
        d=np.linspace(0.,length,int(np.ceil(length))+1)
        d=.5*(d[1:]+d[:-1])
        def at(q):return np.column_stack([np.interp(q,chain,k) for k in line.T])
        mid=at(d);vec=at(d+1.)-at(d-1.)
        scale=np.linalg.norm(vec,axis=1)
        good=scale>.01
        vec=vec[good]/scale[good,None];d=d[good];mid=mid[good]
        side=np.column_stack((-vec[:,1],vec[:,0]))
        core=np.array([s['carriage_'+k+'_m']*t[k+'_scale'] for k in ['left','right']])
        width=core+np.array([s['walk_'+k+'_m']+s['kerb_width_'+k+'_m'] for k in ['left','right']])
        # At a crossing both datums reach the common centre. Ease section
        # constraints toward that shared control as the road enters the pad.
        inside=np.minimum(d-t['trim_start_m'],length-d-t['trim_end_m'])
        ease=np.clip(.5+inside/np.maximum(width.max(),3.),0.,1.)
        ease=ease*ease*(3.-2.*ease)
        wt=np.ones(len(mid))
        if c['highway'] in ('service','living_street'):wt*=.6
        if path:
            # A detached path has no kerb. Level only its own two edges,
            # without grading a service shoulder into the adjacent bank.
            wt*=.8
        stations.append(np.column_stack([mid,side,wt,ease,
                        np.broadcast_to(core,(len(d),2)),np.broadcast_to(width,(len(d),2)),d*0+i]))
    return np.concatenate(stations)

class Grid:
    def __init__(self,source):
        self.origin=np.array([source['x0'],source['z0']])
        self.dx=source['step_m']
        self.n=source['dim'];self.raw=np.array(source['y'])
        self.points=self.origin+np.indices((self.n,self.n))[::-1].reshape(2,-1).T*self.dx
    def map(self,p):
        local=(p-self.origin)/self.dx
        c=np.clip(np.floor(local).astype(int),0,self.n-2)
        u,v=np.clip(local-c,0.,1.).T
        weights=np.column_stack([(1.-u)*(1.-v),u*(1.-v),(1.-u)*v,u*v])
        ids=c[:,0]+c[:,1]*self.n
        j=ids[:,None]+[0,1,self.n,self.n+1]
        out=sparse.csr_matrix((weights.ravel(),j.ravel(),np.arange(len(j)+1)*4),shape=(len(p),self.n**2))
        out.eliminate_zeros()
        return out
    def curvature(self, active=None):
        idx=np.arange(self.n**2).reshape(self.n,self.n)[1:-1,1:-1].ravel()
        def basis(offset):
            return sparse.coo_matrix((np.ones(len(idx)),(np.arange(len(idx)),idx+offset)),shape=(len(idx),self.n**2)).tocsr()
        cen=basis(0)
        def rows(d):
            diff=(basis(d)+basis(-d)-2*cen)/(2 if d>self.n/2 and d!=self.n else 1)
            if active is None:return diff
            cover=np.minimum(np.minimum(active[idx-d],active[idx]),active[idx+d])
            return diff.multiply(cover[:,None])
        return sparse.vstack([rows(d) for d in [1,self.n,self.n-1,self.n+1]],format='csr')

def solve(folder,dst,stiff=18.,bend=10.,mouth=.16,station_weight=7.,confidence=.2,*,survey=True,resolution=1,segmented=False,include_paths=False):
    from scipy.ndimage import gaussian_filter
    from road_dem import stations,profiles
    from cvxopt import cholmod,spmatrix,matrix as dense
    meta=read(folder/'metadata.json')
    source=read(folder/'elevation.json')
    base=Grid(source)
    if resolution>1:
        source['step_m']/=resolution
        source['dim']=(source['dim']-1)*resolution+1
        g=Grid(source)
        g.raw=base.map(g.points)@base.raw
    else:
        g=base
    c=controls(folder,include_paths=include_paths)
    center=np.array(meta['origin_game_xyz'])[::2]
    ok=np.linalg.norm(c[:,:2]-center,axis=1)<=meta['halo_m']+10.
    c=c[ok]
    p=c[:,:2];side=c[:,2:4];main=c[:,4];ease=c[:,5]
    orig=g.raw.copy()
    w=np.zeros(len(g.raw))
    mid=g.map(p)
    # One connected grid for the street and for the grade behind the walk.
    # The measured sample at every centre station is the vertical anchor.
    def add_width(p0):
        h=g.map(p0)
        w[h.indices]=1.
        return h
    def weighted(A,factor):return A.multiply(factor[:,None]).tocsr()
    links=[]
    metrics=[]
    for sign,k in [(-1,0),(1,1)]:
        span=c[:,8+k]
        reach=span+np.where((span-c[:,6+k])<.75,.86,.79) if segmented else span+1.25
        if include_paths:
            net=read(folder/'network.json')['corridors']
            detached=np.array([net[int(i)]['highway'] in ('footway','pedestrian','path','cycleway') for i in c[:,-1]])
            reach=np.where(detached,span,reach)
        for i in range(int(np.ceil(reach.max()/1.5))):
            u=np.minimum((i+1)*1.5,reach)
            valid=(u>1.5*i+.05)
            a=add_width(p[valid]+sign*side[valid]*u[valid,None])
            # Ignore a padded fringe where a junction still owns the road
            # across the end of the run.
            distance_weight=np.where(u[valid]>span[valid],.45,1.)
            weight=main[valid]*distance_weight*(mouth+(1.-mouth)*ease[valid])
            D=a-mid[valid]
            links.append(weighted(D,weight))
        boundary=g.map(p+sign*side*c[:,6+k,None])
        metrics.append(weighted(boundary-mid,1./np.maximum(c[:,6+k],.5)))
    dist=distance_transform_edt(1-w.reshape(g.n,g.n)).ravel()*g.dx
    ii=np.flatnonzero(dist<(8. if segmented else 20.))
    q=np.clip((dist-2.)/10.,0,1)
    ground=confidence+q*q*(3.-2.*q)*2.
    road_base=mid@orig
    ground_base=orig
    survey_info=None
    if survey:
        h,survey_info=stations(p,c,folder.name)
        land,survey_grid=profiles(folder.name,g.points)
        # eo_data::NAVD88_TO_GAME_Y, coincident with the native city grid.
        datum=-(.969+.55)
        assert survey_info['files'] and np.isfinite(h).mean()>.98
        survey_info.update(files={**survey_info['files'],**survey_grid['files']},navd88_to_game_y=datum)
        h+=datum;land+=datum
        road_base=np.where(np.isfinite(h),h,road_base)
        # Keep the underlying elevation grid outside the fitted right of way.
        # Ease across the buffer behind the effective pavement edge.
        q=np.clip((dist-2.)/5.,0,1.) if segmented else np.clip((dist-7.)/12.,0,1.)
        gauss=gaussian_filter(np.where(np.isfinite(land),land,orig).reshape(g.n,g.n),.85 if not segmented else .45).ravel()
        ground_base=gauss+q*q*(3.-2.*q)*(orig-gauss)
    if segmented:
        # At a cut slope or retaining wall do not join two carriageways
        # into a transverse ramp. Only couple curvature through pavement.
        from spatial import load_glb_meshes
        from scipy.ndimage import gaussian_filter
        import shapely as sp
        surfaces=[]
        for file in ["street.glb","horizon.glb"]:
            for k,m in load_glb_meshes(folder/file).items():
                tag=m['tag'].removeprefix('halo_')
                if tag.startswith(('asphalt','junction_pad','curb_top','curb_ramp','sidewalk','gutter','median','bike_lane','bus_lane','driveway')):
                    t=m['pos'][m['tris']][:,:,:2].astype(float)
                    surfaces.append(t)
        pavement=np.concatenate(surfaces)
        shape=sp.polygons(pavement)
        ix=sp.area(shape)>1.e-8
        lookup=sp.STRtree(shape[ix])
        samples=(g.points-center)*[1.,-1.]
        pts=sp.points(samples)
        cover=np.zeros(len(samples))
        idx,j=lookup.query(pts,predicate="intersects")
        cover[idx]=1.
        # Keep the continuous tangent at the last paved sample. Outside
        # it, allow a short sharp bank rather than rolling both lanes.
        nearness=distance_transform_edt(1.-cover.reshape(g.n,g.n)).ravel()*g.dx
        C=g.curvature(np.where(cover>0,1.,np.where(nearness<=1.1,.12,.04)))
    else:C=g.curvature()
    matrix=sparse.vstack([sparse.diags(ground),weighted(mid,main*station_weight),C*bend,sparse.vstack(links)*stiff],format='csr')
    # Minimize the motion of surveyed stations, not their absolute elevation.
    targets=np.r_[ground_base*ground,road_base*main*station_weight,np.zeros(matrix.shape[0]-len(orig)-len(p))]
    live=matrix[:,ii]
    A=(live.T@live).tocsc()
    b=live.T@(targets-matrix@orig)
    T=sparse.tril(A).tocoo()
    ch=spmatrix(T.data,T.row,T.col,size=A.shape)
    result=dense(b)
    cholmod.linsolve(ch,result)
    delta=np.array(result).ravel()
    assert np.max(abs(A@delta-b))<1e-5
    y=orig.copy();y[ii]+=delta
    assert np.isfinite(y).all()
    def report(arr):
        mag=np.maximum(*[np.abs(M@arr) for M in metrics])
        near=np.linalg.norm(c[:,:2]-center,axis=1)<=meta['radius_m']
        full=near&(ease>.95)
        dev=np.abs(mid@arr-road_base)
        return dict(core=np.round(100*np.percentile(mag[full],[50,95,100]),2).tolist(),
                    mouth=np.round(100*np.percentile(mag[near&~full],[50,95,100]),2).tolist(),
                    shift=np.round(np.percentile(dev[near],[50,95,100]),3).tolist())
    proof=dict(site=folder.name,sections=len(c),spacing_m=g.dx,source=meta["measurement_audit"]["ground_elevation"],
            inputs={name:digest(folder/(name+'.json'))for name in ['network','sections','layout','elevation']},
            before=report(orig),after=report(y),
            method="native centre stations with joint regularized grid fit",
            survey=survey_info,segmented=segmented,include_paths=include_paths,subdivision=resolution,weights=[stiff,bend,mouth,station_weight,confidence])
    print(folder.name, 'core p50 p95 max',proof['before']['core'],'to',proof['after']['core'],'mouth',proof['after']['mouth'],'centre error',proof['after']['shift'],flush=True)
    diff=np.flatnonzero(abs(y-orig)>1e-7)
    data=dict(proof=proof,x0=g.origin[0],z0=g.origin[1],step_m=g.dx,dim=g.n,
              positions=diff.tolist(),prior=orig[diff].tolist(),fitted=y[diff].tolist())
    (dst/(folder.name+'.level.json')).write_text(json.dumps(data,separators=(',',':'),allow_nan=False)+'\n')

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('label');ap.add_argument('source');ap.add_argument('target')
    ap.add_argument('ids',nargs='*',type=int);ap.add_argument('--params',nargs=5,type=float,default=[])
    ap.add_argument('--base-only',action='store_true')
    ap.add_argument('--subdivide',type=int,default=1)
    ap.add_argument('--segmented',action='store_true')
    ap.add_argument('--include-paths',action='store_true')
    a=ap.parse_args()
    target=root/'records'/a.target;src=root/'records'/a.source
    assert target!=src
    target.mkdir(exist_ok=True)
    for n in a.ids or range(1,7):
        site=f'place_{n:02}'
        for p in src.glob(site+'*.json'):
            if p.name.endswith(('.level.json','.frontage.json')):continue
            shutil.copy2(p,target/p.name)
        solve(root/'check'/a.label/site,target,*a.params,survey=not a.base_only,resolution=a.subdivide,segmented=a.segmented,include_paths=a.include_paths)
