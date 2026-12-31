"""Map local GTFS geometry to directed lane sequences and explicitly legal joins."""
import sys, json, heapq
from collections import defaultdict
from pathlib import Path
import numpy as np
import shapely as sp
from route_crosscheck_muni import window
from swept_vehicle import root, read, unit, length


def local(p,origin):
    return (np.asarray(p)-origin)[:,[0,2]]*[1,-1]


def segment(v,limit):
    r=sp.LineString(v).intersection(sp.Point(0,0).buffer(limit,quad_segs=64))
    if r.is_empty:return []
    return [np.asarray(s.coords) for s in sp.get_parts(r) if s.geom_type=="LineString" and s.length>.1]


def interpolate(p,step):
    station=np.r_[0,np.cumsum(length(np.diff(p,axis=0)))]
    s=np.linspace(0,station[-1],max(3,int(station[-1]/step)+1))
    pts=np.column_stack([np.interp(s,station,v) for v in p.T])
    return pts,unit(np.gradient(pts,axis=0))


class Map:
    def __init__(self,site,label=None):
        self.folder,m,_=window(site)
        if label is not None:
            self.folder=root/"check"/label/f"place_{site:02}"
            m=read(self.folder,"metadata")
        self.origin=np.array(m['origin_game_xyz'])
        g=read(self.folder,"contract")["traffic_graph"]
        self.lanes={l['id']:l for l in g['lanes'] if l['level_id']==0 and l['kind'] not in ('BikeOnly','Rail','Tramway','LightRail','TwoWayLeftTurn','Alley')}
        self.bus_corridors={(l["corridor_id"],l["direction"]) for l in self.lanes.values() if l["kind"]=="BusOnly"}
        self.arcs=defaultdict(dict)
        for a in g['turn_arcs']:
            k,j=a['from_lane_id'],a['to_lane_id']
            if k in self.lanes and j in self.lanes and a['legal'] and a['movement']!='UTurn':
                self.arcs[k][j]=a
        self.path={k:local(l['centerline_3d'],self.origin) for k,l in self.lanes.items()}
        self.arcp={(k,j):local(a['points_3d'],self.origin) for k,out in self.arcs.items() for j,a in out.items()}
        self.samples={k:interpolate(p,2.) for k,p in self.path.items() if sp.LineString(p).distance(sp.Point(0,0))<170}
        self.cloud=np.vstack([p for p,t in self.samples.values()])
        self.head=np.vstack([t for p,t in self.samples.values()])
        self.keys=np.concatenate([np.full(len(p),k,dtype=np.uint64) for k,(p,t) in self.samples.items()])

    def route(self,v):
        pts,d=interpolate(v,3.)
        # A shape encodes a path down the center of a street. Match route
        # bearing and true travel direction before considering nearby lanes.
        costs=length(pts[:,None,:]-self.cloud[None,:,:])+12*np.maximum(0.,.8-d@self.head.T)
        nearest=np.argmin(costs,axis=1)
        hint=[int(self.keys[i]) for i in nearest]
        weights={}
        for k,(p,h) in self.samples.items():
            dist=length(p[:,None,:]-pts[None,:,:])
            a=np.argmin(dist,axis=1)
            value=np.maximum(0.,dist[np.arange(len(p)),a]-1.2)+7.*np.maximum(0.,.8-(h*d[a]).sum(axis=1))
            lane=self.lanes[k]
            if lane['kind']=='BusOnly':value*=.12
            elif (lane['corridor_id'],lane["direction"]) in self.bus_corridors:value+=12.
            weights[k]=float(np.mean(value))*max(1.,length(np.diff(p,axis=0)).sum())+1.
        starts,ends=set(),set()
        for n in (0,-1):
            dst=starts if n==0 else ends
            for i in np.argsort(costs[n]):
                extra=costs[n,i]-costs[n,nearest[n]]
                if extra>10.:break
                k=int(self.keys[i])
                if extra>5. and self.lanes[k]["kind"]!="BusOnly":continue
                dst.add(k)
        queue=[(min(20.,weights[i]),(i,)) for i in starts]
        heapq.heapify(queue)
        visited=set()
        while queue:
            cost,path=heapq.heappop(queue)
            k=path[-1]
            if k in visited:continue
            visited.add(k)
            if k in ends:
                joined=[]
                for i,a in enumerate(path):
                    if i:joined.append(self.arcp[path[i-1],a])
                    joined.append(self.path[a])
                line=np.vstack(joined)
                pos=sp.line_locate_point(sp.LineString(line),sp.points(pts))
                diff=sp.distance(sp.LineString(line),sp.points(pts))
                if np.max(diff)<18. and np.min(np.diff(pos))>-.5:return path,line,round(float(np.max(diff)),2)
            for other in self.arcs[k]:
                if other not in weights or other in visited:continue
                heapq.heappush(queue,(cost+weights[other],path+(other,)))
        return None,hint,round(float(np.max(costs[np.arange(len(pts)),nearest])),2)

    def describe(self,ids):
        return [(self.lanes[k]["way_id"],self.lanes[k]["direction"],self.lanes[k]["kind"]) for k in ids]


def audits():
    data=json.loads((root/"logs/route-crosscheck-muni.json").read_bytes())
    for site,groups in data["sites"].items():
        if not groups:continue
        m=Map(int(site))
        for i,item in enumerate(groups):
            for v in segment(item['path'],139.):
                path,line,offset=m.route(v)
                desc=m.describe(path) if path else list(dict.fromkeys(m.describe(line)))
                print(site,i,">" if path else "?",offset,' '.join(str(k)+("+" if d>0 else "-")+("b" if t=="BusOnly" else "") for k,d,t in desc),flush=True)


if __name__=="__main__":
    audits()
