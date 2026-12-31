"""Compare exported street triangles with all outer-ring building footprints."""
from spatial import *
def inspect(folder, site, rendered=False):
    batch=json.loads((folder/"scene_audit.json").read_bytes())
    lots=batch["horizon"]["halo_lots"]
    if rendered:
        walls=json.loads((folder/"rendered_walls.json").read_text())
        if walls["gaps"]:
            print(site.name,"open loops",len(walls["gaps"]),flush=True)
        lots=walls["loops"]
    halos=np.array([clean(b) for b in lots],dtype=object)
    core=np.array([clean(b['footprint_xy']) for b in json.loads((site/'buildings.json').read_bytes())['buildings']],dtype=object)
    tree=sp.STRtree(halos)
    touched=[]
    for group in [halos,core]:
        i,j=tree.query(group,predicate="intersects")
        if group is halos:
            subset=(i<j)
            i,j=i[subset],j[subset]
        pieces=sp.area(sp.intersection(group[i],halos[j]))
        touched.append(float(sum(pieces)))
    broken=[]
    for file in [site/'street.glb',site/'horizon.glb']:
        if not file.exists():continue
        for name,mesh in load_glb_meshes(file).items():
            shapes=sp.polygons(mesh['pos'][mesh['tris']][:,:,:2])
            shapes=shapes[sp.area(shapes)>1e-8]
            a,b=tree.query(shapes,predicate='intersects')
            if not len(a):continue
            common=sp.intersection(shapes[a],halos[b])
            for k in np.nonzero(sp.area(common)>1e-7)[0]:
                broken.append({"lot":int(b[k]),"tag":mesh["tag"],"area":common[k].area,"coords":list(common[k].centroid.coords)[0]})
    print(site.name,"halo buildings",len(halos),"overlap m2",np.round(touched,4).tolist(),"street",len(broken),
          "area",round(sum(t['area'] for t in broken),4),"by tag",dict(collections.Counter(b["tag"] for b in broken)),flush=True)
    (root/"logs"/(folder.parent.name+"-"+site.name+("-walls.json" if rendered else "-halo.json"))).write_text(json.dumps(broken))
    return not broken and max(touched)<1e-5 and (not rendered or (len(lots)>0 and not walls["gaps"]))
if __name__=="__main__":
    results=[]
    for folder in sorted((root/"render"/sys.argv[2]).glob("place_??")):
        if (folder/"scene_audit.json").is_file():
            results.append(inspect(folder,root/"check"/sys.argv[1]/folder.name, "--walls" in sys.argv[3:]))
    sys.exit(len(results)!=6 or not all(results))
