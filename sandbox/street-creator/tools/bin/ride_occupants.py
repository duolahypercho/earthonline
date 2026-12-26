"""Use the same registered LOD0 drivers and seated joint rows as the native ride."""
from pathlib import Path
import json,hashlib,sys
import numpy as np

def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def seat(batches,folder,kind):
    folder=Path(folder).resolve()
    root=Path(__file__).resolve().parents[1]
    assert root in folder.parents
    sys.path.insert(0,str(folder))
    from offline_actor import actor
    from native_mesh import actors
    names=[name for name,role in actors if role==kind]
    assert len(names)==len(batches)
    records=[]
    for batch,name in zip(batches,names):
        fingerprints={suffix:digest(folder/(name+"."+suffix)) for suffix in
                      ("skin","indices","rows","origin","0.rgba","1.rgba","2.rgba")}
        obj=actor(name)
        assert np.allclose(np.array(obj.matrix_world),np.eye(4))
        if kind=="bus":
            batch.append((obj,np.eye(4),None,False))
        elif kind=="sedan":
            batch.append((obj,None,"SeatedDriver",np.eye(4)))
        else:
            raise ValueError(kind)
        records.append(dict(name=name,assets=fingerprints,triangles=len(obj.data.polygons)))
    print("DRIVERS",[(r["name"],r["triangles"])for r in records],flush=True)
    return records

def paint_sedans(actors):
    # Match the native per-instance paint slot. The source pigment, metal,
    # glass and roughness of every other part stay untouched.
    colors=["293548","8c4232"]
    for car,color in zip(actors,colors):
        def linear(v):
            return v/12.92 if v<=.04045 else ((v+.055)/1.055)**2.4
        pigment=[linear(v/255.) for v in bytes.fromhex(color)]+[1.]
        paints={}
        for obj,_,_,_ in car:
            for slot in obj.material_slots:
                mat=slot.material
                if mat is None or mat.name.split(".")[0]!="VehiclePaint":continue
                if mat.name not in paints:
                    dup=mat.copy()
                    bsdf=next(n for n in dup.node_tree.nodes if n.type=='BSDF_PRINCIPLED')
                    base=bsdf.inputs["Base Color"]
                    assert not base.is_linked
                    base.default_value=pigment
                    dup.diffuse_color=pigment
                    paints[mat.name]=dup
                slot.link="OBJECT"
                slot.material=paints[mat.name]
        assert paints
    return colors
