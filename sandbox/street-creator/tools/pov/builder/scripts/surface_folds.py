"""A road can have continuous coverage from above and still contain a vertical flap."""
import numpy as np
def find_folds(street_meshes):
    findings=[]
    for name,mesh in street_meshes.items():
        tag=name.removeprefix("street_")
        if tag not in ("junction_pad","asphalt","sidewalk","crosswalk","bike_lane","bus_lane","gutter","curb_ramp"):
            continue
        triangles=mesh['pos'][mesh['tris']].astype(np.float64)
        if not triangles.size: continue
        normals=np.cross(triangles[:,1]-triangles[:,0],triangles[:,2]-triangles[:,0])
        vertical_extent=np.ptp(triangles[:,:,2],axis=1)
        # A pavement face steeper than 45 degrees is a wall. Horizontal
        # slivers with normal walking grades are harmless. Raised median
        # walls, kerb faces and ramp cheeks are separate mesh classes.
        abnormal=np.linalg.norm(normals[:,:2],axis=1)>np.abs(normals[:,2])
        invalid=abnormal & (np.linalg.norm(normals,axis=1)>0.010) & (vertical_extent>0.035)
        for ix in np.where(invalid)[0]:
            x,y,_=triangles[ix].mean(0)
            findings.append((float(x),float(y),f"folded_pavement:{tag}:triangle_{ix}"))
    return findings
