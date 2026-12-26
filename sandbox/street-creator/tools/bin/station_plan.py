"""Project the verified native bus replay onto the same street triangles."""
import json,sys
import numpy as np
import shapely as sp
from route_crosscheck_bus import vehicle
from vehicle_plan import WALKS,Street,path,unit,footprints,load_glb_meshes
from vehicle_inputs import export, bus_source, digest, read
from stage_walks import save

def create(label):
    folder=export(label,3)
    model=read(WALKS/'checks/place_03.motion.json')
    m=model['motion']
    source,route,_=bus_source(label,folder)
    dimensions,body,outline,tyres=vehicle()
    assert dimensions==route['vehicle'] and dimensions['sha256']==model['sha256']
    assert digest(folder/'street.glb')==m['street_sha256']
    assert m['source_sha256']==digest(source)
    frames=np.asarray(m['frames'])
    assert frames.shape==(450,23) and m['fps']==30 and np.isfinite(frames).all()
    road=Street(label,3)
    assert np.allclose(model['origin'],road.origin)
    p=frames[:,6:8]
    h=unit(frames[:,9:11])
    steer=np.degrees(frames[:,13])
    axis=dimensions['wheelbase']
    heading=unit(p[-1]-p[0])
    basis=np.stack((heading,[heading[1],-heading[0]])).T
    proj=lambda q:np.round((q-p[0])@basis,6)
    rear=proj(p)
    front=proj(p+axis*h)
    headings=h@basis
    angle=np.degrees(np.arctan2(headings[:,1],headings[:,0]))
    wheels=footprints(p,h,tyres)
    assert sp.contains_xy(road.allowed,*wheels.reshape(-1,2).T).all()
    polygon=footprints(p,h,body)
    swept=sp.convex_hull(sp.multipoints(np.concatenate([polygon[:-1],polygon[1:]],axis=1)))
    assert sp.covers(road.allowed,swept).all()
    clearance=sp.distance(road.allowed.boundary,swept)
    pts=proj(polygon.reshape(-1,2))
    left,top=pts.min(axis=0)-[16,9]
    right,bottom=pts.max(axis=0)+[16,9]
    region=sp.box(left,top,right,bottom)
    def crop(g):
        return path(sp.intersection(sp.transform(g,proj),region).simplify(.01))
    markings=[]
    for mesh in load_glb_meshes(folder/'street.glb').values():
        if mesh['tag'] not in ('marking_crosswalk','marking_white','marking_yellow'):continue
        shapes=sp.polygons(mesh["pos"][mesh["tris"],:2])
        markings.extend(shapes[sp.area(shapes)>1.e-6])
    follow=proj(p+h*(-dimensions['rear_z']))
    records=np.column_stack([rear,front,angle,steer,follow])
    clearance_m = {k:v["clearance_m"] for k,v in route["body"].items()}
    assert set(clearance_m) == {"body","low_body","outer_wheels"}
    assert all(v > 0 for v in clearance_m.values())
    assert abs(m["clearance_m"] - clearance_m["body"]) < 1.e-9
    values=dict(asphalt=crop(road.road),paint=crop(sp.union_all(markings)),
                clearance_m=clearance_m,
                hull=path(sp.Polygon(outline*[1.,-1.])),body=path(sp.Polygon(body*[1.,-1.])),
                wheelbase=axis,steepest=int(np.abs(steer).argmax()),island=int(clearance.argmin()),
                distance=m["distance_m"],fps=m["fps"],frames=np.round(records,5).tolist(),
                sha256=m['street_sha256'])
    target=WALKS/'station.js'
    save(target,("window.stationPass="+json.dumps(values,allow_nan=False,separators=(",",":"))+";\n").encode())
    print(len(p),'frames,',int(wheels.size/2),'wheel envelope points, peak',round(float(abs(steer).max()),2),
          'degrees, min body',float(clearance.min()),'m at',values['island'],'sharpest',values['steepest'],target.stat().st_size)
if __name__=='__main__':create(sys.argv[1])
