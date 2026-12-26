import sys,json,numpy as np,shapely as sp
from pathlib import Path
sys.path.insert(0,"../bin")
from spatial import load_glb_meshes
from shapely.ops import substring
raw={w["id"]:w for w in json.loads(Path("../logs/reference_nodes_01.json").read_text())["ways"]}
line=sp.LineString(raw["1516631661"]["xy"]+raw["8922372"]["xy"][1:])
line=substring(line,0,24.)
for label in sys.argv[1:]:
 f=Path("../check/"+label+"/place_01")
 src=json.loads((f/"source.json").read_text())
 net=json.loads((f/"network.json").read_text())
 graph=json.loads((f/"contract.json").read_text())["traffic_graph"]
 origin=np.array(json.loads((f/"metadata.json").read_text())["origin_game_xyz"])[[0,2]]
 marks=[]
 drive=[]
 for m in load_glb_meshes(f/"street.glb").values():
  t=m["pos"][m["tris"]]
  keep=np.min(np.linalg.norm(t[:,:,:2]-[-8.,-7.],axis=2),axis=1)<30.
  if not keep.any():continue
  tri=sp.polygons(t[keep,:,:2])
  g=sp.union_all(tri[sp.area(tri)>1.e-8],grid_size=.0001)
  if m["tag"] in ("asphalt","bike_lane","junction_pad","gutter"):drive.append(g)
  if "marking" in m["tag"]:marks.append(g)
 cover=sp.union_all(drive)
 print(label,"shared centerline",line.intersection(cover).length,"of",line.length,"gap",line.difference(cover).length)
 print("axis missing",[(a.length,np.round(a.bounds,3).tolist())for a in sp.get_parts(line.difference(cover))if a.length>.001])
 centerline=sp.LineString([[0,0],[-6.,-5.1],[-20.7,-17.9]])
 print("simplified gap",centerline.difference(cover).length)
 source_axis=sp.LineString(np.vstack([(np.array(next(w["points"]for w in src["ways"]if w["id"]==key))-origin)*[1,-1] for key in ("1516631661","8922372")]))
 source_axis=substring(source_axis,0,24.)
 print("source length uncovered",source_axis.difference(cover).length)
 print("source width samples",[(s,round(float(cover.distance(source_axis.interpolate(s))),5))for s in range(24)])
 print("clear width samples at oblique seam")
 direction=np.array([-.755,-.656])
 normal=np.array([-.656,.755])
 for d in (-2.,-1.,0.,1.,2.,3.,4.,6.,8.,10.):
  p=np.array([-6.,-5.1])+d*direction
  axis=sp.LineString([p-6*normal,p+6*normal])
  parts=[a for a in sp.get_parts(axis.intersection(cover))if a.distance(sp.Point(p))<.001]
  print(d,round(sum(a.length for a in parts),3))
 for w in src["ways"]:
  if w["id"]in ("1516631661","8922372"):print("surface",w["id"],w["surface"])
 cluster=next(j for j in net["clusters"]if {s for a in j["legs"] for s in net["corridors"][a["corridor_idx"]]["source_way_ids"]}=={"1516631661","8922372"})
 print("legs",[(net["corridors"][a["corridor_idx"]]["source_way_ids"])for a in cluster["legs"]])
 for a in graph["turn_arcs"]:
  if a["junction_id"]==cluster["id"]:print("movement",a["legal"],a["from_lane_id"],a["to_lane_id"],a["movement"])
 for l in graph["lanes"]:
  if l["way_id"] in ("1516631661","8922372"):print("lane",l["way_id"],l["kind"],l["direction"],np.round((np.array(l["centerline_3d"])[[0,-1]][:,[0,2]]-origin)*[1,-1],2).tolist())
 print("all joints",[(j["kind"],len(j["leg_mouths"]),round(len(j["polygon"]),2))for j in json.loads((f/"layout.json").read_text())["junctions"]if j["cluster_id"]==cluster["id"]])
 print("camera hash",__import__("hashlib").sha256((f/"camera_path.json").read_bytes()).hexdigest())
 print("gates",json.loads((f/"cpu_verify.json").read_text())["failures"])
 source_ids={l["id"]:l["way_id"] for l in graph["lanes"]}
 assert all(not a["legal"] or not ({"1516631661","8922372"} <= {source_ids[a["from_lane_id"]],source_ids[a["to_lane_id"]]})
            for a in graph["turn_arcs"])
 assert all(l["kind"]=="BikeOnly" for l in graph["lanes"] if l["way_id"]=="8922372")
 walk=json.loads((f/"camera_path.json").read_text())["frames"]
 before=json.loads(Path("../check/liveOne/place_01/camera_path.json").read_text())["frames"]
 delta=np.linalg.norm(np.array([r["eye_xyz"]for r in walk])-np.array([r["eye_xyz"]for r in before]),axis=1)
 print("camera frames",len(walk),"peak difference",float(delta.max()),"median",float(np.median(delta)))
 local=[]
 for m in json.loads((f/"contract.json").read_text())["markings"]:
  if not m.get("points"):continue
  q=(np.array(m["points"])-origin)*[1,-1]
  if np.min(np.linalg.norm(q-[-6,-5.1],axis=1))<4:local.append(m["kind"])
 print("markings",local,"excluded",src.get("unmarked_way_ids",[]))
 print("DONE")
