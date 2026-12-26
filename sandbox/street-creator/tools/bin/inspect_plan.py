"""Offline plan layers derived from the accepted street mesh and contact data."""
from walk_map import *
from collections import Counter
import re

KEYS = {
    'walk':{'curb_ramp','driveway_apron','curb_top','curb_top_red','sidewalk','plaza'},
    'road':{'junction_pad','asphalt','gutter','bus_lane','parking_lot'},
    'bike':{'bike_lane'},'median':{'median'},'rails':{'rail'},
    'zebra':{'marking_crosswalk'},'paint':{'marking_white','marking_yellow'}
}
def human(k):
    return re.sub('([a-z])([A-Z])',r'\1 \2',k)
def enu(pt):
    return [round(float(pt[0]),3),round(float(-pt[1]),3)]
def paths(p,bounds,g):
    mesh=load_glb_meshes(p/'street.glb')
    layers={}
    layers['walls']=path_for(sp.intersection(sp.union_all([
        sp.make_valid(sp.Polygon(b['footprint_xy']))for b in g('buildings')['buildings']
    ], grid_size=.002),bounds).simplify(.05))
    for name,matches in KEYS.items():
        bag=[]
        for m in mesh.values():
            if m['tag'] not in matches:continue
            xy=m['pos'][m['tris']][:,:,:2]
            tri=sp.polygons(xy)
            mask=(sp.area(tri)>1.e-7)&sp.intersects(tri,bounds)
            if mask.any():bag.extend(tri[mask])
        if not bag:continue
        obj=sp.union_all(bag,grid_size=.003)
        vis=sp.intersection(obj,bounds,grid_size=.003).simplify(.015 if name in ('rails','paint') else .055)
        layers[name]=path_for(vis)
    return layers

def condition(label,site):
    file=BOX/"records"/label/(site+".json")
    records=json.loads(file.read_bytes())
    signs={s["asset_id"]:s for s in records["survey_signs"]}
    raw=json.loads((BOX/"records/pedestrian/signals.json").read_bytes())
    signals={s["cnn"]:s for s in raw if s.get("type")=="SIGNAL"}
    def describe(plate):
        k=plate.get("from_plaque_id") or plate["id"]
        row=signs.get(k)
        if not row or row.get("sign_category") not in ("STOP","ALL WAY"):return None
        signal=signals.get(row.get("cnn"))
        if not signal:return None
        yr=signal.get("startyear","")
        status=row.get("status_date","")[:4]
        if status.isdigit() and yr.isdigit() and int(status)<int(yr):
            return f"The sign record dates to {status}. The signal started in {yr}. The signal controls traffic here. The plate may have been removed."
        return "A signal controls this intersection. The sign record alone does not establish which lane or path it serves."
    return describe

def steps_for(row):
    base=np.asarray(row["origin"])
    unit=np.asarray(row["direction"])
    side=np.array([-unit[1],unit[0]])*row["half_width_m"]
    edges=row["edges"]
    pos=[base+unit*k for k in edges]
    levels=np.diff(row["heights"])
    return dict(lines=[[enu(q-side),enu(q+side)] for q in pos],width=round(2*row["half_width_m"],3),
                flights=len(row["flight_bands"]),rise_mm=round(float(abs(levels[0]))*1000),
                height=round(float(abs(sum(levels))),2))

def collect(label,i):
    p=BOX/'check'/label/('place_%02d'%i)
    g=lambda f:json.loads((p/(f+'.json')).read_bytes())
    assert g("cpu_verify")['verdict']=='PASS' and not g('validation')['defects']
    meta=g('metadata')
    x0,_,z0=meta['origin_game_xyz']
    r=float(meta['radius_m'])
    bound=sp.box(-r,-r,r,r)
    names={v["id"]:(v.get('name') or human(v['highway'].replace('_',' ')).capitalize()) for v in g('network')['corridors']}
    contract=g('contract')
    lanes=[]
    xy=lambda pts: [[round(float(x-x0),3),round(float(z-z0),3)] for x,y,z in pts]
    for lane in contract["traffic_graph"]["lanes"]:
        line=xy(lane['centerline_3d'])
        if len(line)<2:continue
        path=sp.LineString(line)
        shape=path.intersection(bound)
        if shape.is_empty or shape.length<.1:continue
        for part in sp.get_parts(shape):
            if part.geom_type!='LineString' or part.length<.1:continue
            # Keep each arrow facing the compiler's ordered centerline.
            if path.project(sp.Point(part.coords[0]))>path.project(sp.Point(part.coords[-1])):
                part=part.reverse()
            coords=[[round(x,3),round(z,3)]for x,z in part.simplify(.02).coords]
            kind=lane['kind']
            role=human(lane['role'])
            width=float(lane['width_m'])
            assert width>0. and math.isfinite(width)
            lanes.append([names[lane['corridor_id']],kind,role,round(width,3),coords,str(lane['way_id'])])
    describe=condition(label,p.name)
    signs=[]
    for post in g('props')['props']:
        if not post.get('plates'):continue
        panels=[]
        for panel in sorted(post['plates'],key=lambda a:-a['center_m']):
            panels.append([panel['label'],str(panel['id']),panel['record'],round(panel['center_m'],3),
                           [round(v,3)for v in panel['size']],panel.get('street',''),
                           panel.get('corner',''),panel.get('support_offset_m'),enu(panel['face']),describe(panel),
                           panel.get('arrow_dir')])
        mount = post.get("mast_attachment") or post.get("ped_attachment")
        if post.get("mast_attachment"):
            location,kind = post["mast_attachment"]["beam_xyz"], "Overhead signal arm"
        elif post.get("ped_attachment"):
            location,kind = post["pos_xyz"], "Pedestrian signal pole"
        elif any(p.get("support")=="DELINEATOR BASE SAFE HIT" for p in post['plates']):
            location,kind = post["pos_xyz"], "Flexible island base"
        else:
            location,kind = post["pos_xyz"], "Signpost"
        signs.append([enu(location),panels,kind,mount.get("signal_id") if mount else None])
    entrances=[]
    buildings={v['id']:v for v in g('buildings')['buildings']}
    hardscape=g("frontage")
    steps={q["building"]:steps_for(q)for q in hardscape.get("access_flights",[])}
    for key,items in hardscape['entrances'].items():
        assert key in buildings
        for e in items:
            entrances.append([key,e['kind'],[enu(a)for a in e['axis']],round(e['width'],3),round(e['length'],3),steps.get(key)])
    frames=g('camera_path')['frames']
    guide=[enu(f['foot_xyz']) for f in frames[::8]+frames[-1:]]
    layers=paths(p,bound,g)
    check=g('entry_check')
    assert check['totals']['pass']==len(entrances) and not check['defects']
    # Public flights cross the walking network independently of any door.
    # The shared handrail of a paired flight is shown once.
    entries=entrances.copy()
    for f in hardscape.get("access_flights",[]):
        if f["building"] in buildings:continue
        assert f["building"].startswith("osm:") and len(f["edges"])>=2
        detail=steps_for(f)
        detail["paired"]=bool(f.get("shared_center"))
        detail["ways"]=f.get("source_ways",f["building"][4:].split("+"))
        extension=np.asarray(f["direction"])*(f["edges"][-1]-f["edges"][-2])*.5
        ends=[np.asarray(f["origin"])+np.asarray(f["direction"])*f["edges"][i]+step*extension
              for i,step in ((0,-1),(-1,1))]
        entries.append([f["building"],"public",[enu(v) for v in ends],detail["width"],
                        round(float(np.linalg.norm(ends[1]-ends[0])),3),detail])
    data=dict(layers=layers,guide=guide,roads=lanes,signs=signs,entries=entries,doors=len(entrances),radius=r,
              mesh=hashlib.sha256((p/'street.glb').read_bytes()).hexdigest())
    dest=OUT/'plans'/(p.name+'.js')
    dest.parent.mkdir(exist_ok=True)
    content='window.streetPlans.'+p.name+'='+json.dumps(data,ensure_ascii=False,separators=(',',':'),allow_nan=False)+';\n'
    save(dest,content.encode())
    print(p.name,len(lanes),len(signs),sum(len(v[1])for v in signs),len(entrances),len(content))
if __name__=='__main__':
    for n in sys.argv[2:] or '123456':
        collect(sys.argv[1],int(n))
