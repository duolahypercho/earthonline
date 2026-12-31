"""Low-speed car fit on emitted native street surfaces, metres.

The test vehicle follows VehicleSpec::sedan in eo-player. Curve controls
act at the rear axle so each pose is kinematically consistent with the
wheelbase. Use the convex hull between successive full body footprints
and compute outer and inner wheel tracks. A feasible manoeuvre through
an approach tests road space, separately from the nominal turn arc.
"""
from pathlib import Path
import argparse, json, math
from collections import Counter
import numpy as np
import shapely as sp
from spatial import root, load_glb_meshes

LENGTH, WIDTH = 4.85, 1.84
AXLE, FRONT, REAR = 2.82, 1.465, -1.355
TRACK = (1.58, 1.57)
LOCK = 0.5
RM = AXLE / math.tan(LOCK)
HALF = WIDTH/2
NOSE, TAIL = LENGTH/2-REAR, LENGTH/2+REAR
BODY = np.array([[NOSE,HALF],[NOSE,-HALF],[-TAIL,-HALF],[-TAIL,HALF]])
WHEELS=np.array([[AXLE,TRACK[0]/2],[AXLE,-TRACK[0]/2],[0.,TRACK[1]/2],[0.,-TRACK[1]/2]])
DRIVE = {"asphalt","junction_pad","gutter"}
BANK = {"curb_top","curb_top_red","median","curb_ramp","sidewalk","plaza","verge","park"}
def read(p,key):
    return json.loads((p/(key+".json")).read_bytes())
def length(v):return np.linalg.norm(v,axis=-1)
def unit(v):return v/np.maximum(length(v)[...,None],1.e-12)
def cross(a,b):return a[...,0]*b[...,1]-a[...,1]*b[...,0]
def normal(v):return np.stack((-v[...,1],v[...,0]),axis=-1)

def footprints(point,direction,shape=BODY):
    return (point[...,None,:]+direction[...,None,:]*shape[:,0:1]+normal(direction)[...,None,:]*shape[:,1:2])

def swept(point,direction):
    rect=footprints(point,direction)
    outlines=np.concatenate((rect[:-1],rect[1:]),axis=1)
    return sp.union_all(sp.convex_hull(sp.multipoints(outlines)))

def pavement(folder):
    group={}
    for stem in ("street","horizon"):
        for mesh in load_glb_meshes(folder/(stem+".glb")).values():
            tag=mesh['tag'].removeprefix("halo_")
            if tag not in DRIVE|BANK|{'bike_lane','driveway_apron','parking_lot'}:continue
            tri=mesh['pos'][mesh['tris']][:,:,:2].astype(float)
            a=sp.polygons(tri)
            group.setdefault(tag,[]).extend(a[sp.area(a)>1.e-8])
    result={t:sp.union_all(v,grid_size=.0001) for t,v in group.items()}
    # Subsequent widths are measured on the actual triangles. Close only
    # sub-millimetre raster-free cracks at independently quantised tile edges.
    road=sp.union_all([g for t,g in result.items() if t in DRIVE])
    bank=sp.union_all([g for t,g in result.items() if t in BANK])
    road=road.buffer(.00055,join_style='mitre').buffer(-.00055,join_style='mitre')
    return road.difference(bank),result

def curve(a,b,va,vb,lengths,samples):
    t=np.linspace(0,1,samples)[None,:,None];s=1.-t
    h=lengths[:,None,:]
    p=a+va*h[:,:,0:1];q=b-vb*h[:,:,1:2]
    pos=s*s*s*a+3*s*s*t*p+3*s*t*t*q+t*t*t*b
    der=3*s*s*(p-a)+6*s*t*(q-p)+3*t*t*(b-q)
    sec=6*s*(q-2*p+a)+6*t*(b-2*q+p)
    k=cross(der,sec)/np.maximum(length(der)**3,1.e-10)
    return pos,unit(der),k

class Street:
    def __init__(self,label,site):
        self.folder=root/'check'/label/f'place_{site:02}'
        self.metadata=read(self.folder,'metadata')
        self.origin=np.asarray(self.metadata["origin_game_xyz"])
        self.road,self.groups=pavement(self.folder)
        self.radius=self.metadata["radius_m"]
        graph=read(self.folder,'contract')['traffic_graph']
        self.lanes={l["id"]:l for l in graph['lanes']}
        self.arc=graph['turn_arcs']
        self.paths={i:self.local(l['centerline_3d']) for i,l in self.lanes.items()}
        self.posts={}
        for o in read(self.folder,'props')['props']:
            if o.get('mast_attachment') or 'pos_xyz' not in o:continue
            center=sp.Point(o['pos_xyz'][:2]);r=o.get('radius_m',.065)
            self.posts[o["id"]]=center.buffer(max(r,.025))
        self.allowed=self.road.difference(sp.union_all(list(self.posts.values())))
        sp.prepare(self.allowed)
    def local(self,p):
        return (np.asarray(p)-self.origin)[:,[0,2]]*[1,-1]
    def motion(self,arc):
        a,b=self.paths[arc['from_lane_id']],self.paths[arc['to_lane_id']]
        return a[-1],b[0],unit(a[-1]-a[-2]),unit(b[1]-b[0])
    def find(self,arc,precise=True):
        a,b,va,vb=self.motion(arc)
        d=length(b-a)
        inp=self.paths[arc['from_lane_id']]
        out=self.paths[arc['to_lane_id']]
        approach,departure=sp.LineString(inp),sp.LineString(out)
        def along(l,s):
            s=min(max(0,s),l.length)
            p=np.asarray(l.interpolate(s).coords[0])
            v=np.asarray(l.interpolate(min(s+.10,l.length)).coords[0])-np.asarray(l.interpolate(max(0,s-.10)).coords[0])
            return p,unit(v)
        def station(u,v):
            if u>0:pa,da=along(approach,approach.length-u)
            else:pa,da=a,va
            if v<0:pb,db=along(departure,-v)
            else:pb,db=b-v*vb,vb
            return pa,pb,da,db
        # Place both nose and tail on the tangent while turning. Give the
        # rear axle room to start a turn before the end of an entry lane.
        modes=[(1.355,1.355),(0,0),(2.82,2.82),(1.355,2.82),(0.,1.355)]
        # Through seams can have zero length. The turning motion occupies
        # the adjacent lanes as well as the junction itself. Never extrapolate
        # the input tangent beyond the measured geometry of those lanes.
        modes.extend((m,-m) for m in (3.,6.,9.,12.))
        modes.extend([(4.,0.),(0.,-4.),(2.,-6.),(6.,-2.),(1.,-9.),(9.,-1.)])
        results=[]
        visited=set()
        for u,v in modes:
            ra,rb,da,db=station(u,v)
            key=tuple(np.round(np.r_[ra,rb,da,db],4))
            if key in visited:continue
            visited.add(key)
            chord=length(rb-ra)
            if chord<.20:continue
            ratios=np.linspace(.10,1.0,19 if precise else 10)
            lengths=np.stack(np.meshgrid(ratios,ratios),axis=-1).reshape(-1,2)*chord
            p,h,k=curve(ra,rb,da,db,lengths,49)
            good=(np.max(np.abs(k),axis=1)<=1./RM)&(np.min(length(h),axis=1)>.99)
            ix=np.flatnonzero(good)
            if not len(ix):continue
            # Corner and mid-body broad phase. Final test is exact polygon
            # containment; a kerb can sit between any two samples.
            body=footprints(p[ix,::4],h[ix,::4])
            inside=np.all(sp.contains_xy(self.allowed,body[...,0],body[...,1]),axis=(1,2))
            ix=ix[inside]
            if not len(ix):continue
            priority=np.abs(k).max(axis=1)+.1*np.sum(np.abs(np.diff(k,axis=1)),axis=1)
            ix=ix[np.argsort(priority[ix])]
            for j in ix[:24]:
                pp,hh,kk=curve(ra,rb,da,db,lengths[[j]],max(180,int(chord*18)))
                pp,hh=pp[0],hh[0]
                kmax=float(np.max(np.abs(kk)))
                if kmax>1./RM:continue
                area=swept(pp,hh)
                if not sp.covers(self.allowed,area):continue
                gap=area.distance(self.allowed.boundary)
                best=dict(min_radius=round(1/max(kmax,1.e-9),4),max_steer=round(float(np.arctan(AXLE*kmax)),6),
                          clearance=round(float(gap),4),rear_offsets=[u,v],handles=lengths[j].tolist(),
                          path=pp.tolist(),tangent=hh.tolist(),area=area)
                results.append(best)
                if gap>=.18:break
            if results and results[-1]['clearance']>=.18:break
        return max(results,key=lambda r:r['clearance'],default=None)
    def test(self,target=None,precise=True):
        cert=[]
        for arc in self.arc:
            a=self.lanes[arc['from_lane_id']];b=self.lanes[arc['to_lane_id']]
            if target and b['way_id']!=target:continue
            if not arc["legal"] or any(l["kind"] in ("BikeOnly","TwoWayLeftTurn","Rail","LightRail") or l['level_id']!=0 for l in (a,b)):continue
            path=self.local(arc["points_3d"])
            if length(path).min()>self.radius:continue
            rec=dict(id=str(arc["id"]),src=a['way_id'],dst=b['way_id'],src_id=str(a['id']),dst_id=str(b['id']),turn=arc['movement'])
            candidate=self.find(arc,precise=precise)
            if candidate:
                del candidate['area']
                rec.update(candidate)
            cert.append(rec)
        return cert

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("label")
    ap.add_argument("sites",type=int,nargs="+")
    ap.add_argument("--to")
    ap.add_argument("--fast",action="store_true")
    args=ap.parse_args()
    for site in args.sites:
        x=Street(args.label,site)
        cert=x.test(args.to,not args.fast)
        fails=[c for c in cert if 'path' not in c]
        print(x.folder.name,'swept sedan',len(cert)-len(fails),'/',len(cert),
              'min side clearance',min((r['clearance'] for r in cert if 'path' in r),default=None),
              'm','failed',[(c['src'],c['dst'],c['turn']) for c in fails[:10]],flush=True)
        path=root/'logs'/f'sedan-{args.label}-{site:02}{("-"+args.to) if args.to else ""}.json'
        path.write_text(json.dumps(cert,separators=(',',':'),allow_nan=False))
if __name__=="__main__":main()
