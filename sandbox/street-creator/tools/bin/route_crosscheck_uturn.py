"""Intermediate lane-station search for unresolved opposing movements."""
import argparse, json
from math import pi
import numpy as np
import shapely as sp
from route_crosscheck_reversal import candidates, path
from swept_vehicle import RM, Street, unit, normal, footprints, swept, root
def lane_sites(x, lane, incoming):
 line=sp.LineString(x.paths[lane["id"]])
 lengths=np.unique(np.minimum(line.length, np.array([0.,.2,.4,.6,1.,1.355,2.,3.,5.,7.,9.])))
 if line.length<1.0: lengths=np.unique([0.,line.length/2.,line.length])
 for dist in lengths:
  s=(line.length-dist if incoming else dist)
  p=np.array(line.interpolate(s).coords[0])
  d=unit(np.array(line.interpolate(min(line.length,s+.1)).coords[0])-np.array(line.interpolate(max(0.,s-.1)).coords[0]))
  for offset in (0.,.5,-.5,.25,-.25):
   if abs(offset)+.92>lane["width_m"]/2.:continue
   a=p+normal(d)*offset
   if sp.covers(x.allowed,sp.Polygon(footprints(a,d))):
    yield a,d,float(dist),offset

def fit(x,arc):
 one=x.lanes[arc["from_lane_id"]]
 two=x.lanes[arc["to_lane_id"]]
 starts=list(lane_sites(x,one,True));ends=list(lane_sites(x,two,False))
 for rad in (RM+.005,5.25,5.4,5.6,6.,6.5,7.,8.,9.,10.):
  for q,da,sd,sl in starts:
   for r,db,ed,el in ends:
    for sign in (-1,1):
     for parts in candidates(q,r,da,db,rad,sign):
      if any(val is not None and abs(val)>pi*1.43 for _,_,val in parts):continue
      z,h=path(parts,rad,.85)
      rect=footprints(z,h)
      if not np.all(sp.contains_xy(x.allowed,rect[...,0],rect[...,1])):continue
      z,h=path(parts,rad,.05)
      area=swept(z,h)
      if sp.covers(x.allowed,area):
       return dict(stations=(sd,ed),offsets=(sl,el),radius=round(rad,4),clearance=round(area.distance(x.allowed.boundary),5))
 return None

def audit(label,i):
 x=Street(label,i)
 file=root/f"logs/route-crosscheck-{label}-{i:02}.json"
 data=json.loads(file.read_text())
 for rec in data["motions"]:
  if rec["status"]!="unresolved" or rec["movement"]!="UTurn":continue
  a=next(q for q in x.arc if q["id"]==int(rec["id"]))
  result=fit(x,a)
  if result:
   rec.update(status="certified",method="short_lane_circle",trajectory=result)
   rec.pop("cause",None)
  print(i,rec["id"],result,flush=True)
 file.write_text(json.dumps(data,separators=(",",":"),allow_nan=False))

if __name__=="__main__":
 parser=argparse.ArgumentParser()
 parser.add_argument("label")
 parser.add_argument("sites",nargs="+",type=int)
 args=parser.parse_args()
 for site in args.sites:audit(args.label,site)
