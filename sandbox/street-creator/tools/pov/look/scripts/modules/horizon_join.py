"""Join distant terrain and budget measured canopy in the existing CPU projection."""
from pathlib import Path
from types import SimpleNamespace
import io
import json
import subprocess
import numpy as np

ROOT=Path(__file__).resolve().parents[4]
NAVD88_TO_GAME_Y=-(.969+.55)


def bridge(script, folder, **arrays):
    src=io.BytesIO()
    np.savez(src,**arrays)
    command=[str(ROOT/"qa-py/bin/python"),"-B",str(ROOT/"bin/far_research"/script),str(folder)]
    payload=subprocess.check_output(command,input=src.getvalue())
    with np.load(io.BytesIO(payload),allow_pickle=False) as result:
        return {key:result[key] for key in result.files}


def marine_cells(xy, origin, marine_grid):
    """Locate points on the topobathymetric grid, independent of the world DEM."""
    x0, z0, cell, mask = marine_grid
    col = np.rint((origin[0] + xy[..., 0] - x0) / cell).astype(int)
    row = np.rint((origin[2] - xy[..., 1] - z0) / cell).astype(int)
    inside = (row >= 0) & (row < mask.shape[0]) & (col >= 0) & (col < mask.shape[1])
    marine = np.zeros(inside.shape, dtype=bool)
    marine[inside] = mask[row[inside], col[inside]]
    return marine


def surface_inputs(terrain, dem, origin, sample, marine_grid):
    """Sample each grid in its own coordinate frame. Topobathy is the only
    marine evidence; its registration may differ from the world land grid.
    """
    x,ref,z=origin
    xy=terrain.vertices[:,:,:2]
    raw=sample(dem,x,z,ref,xy[:,:,0],xy[:,:,1])
    marine=np.zeros_like(raw,dtype=bool)
    if marine_grid is not None:
        marine=marine_cells(xy, origin, marine_grid)
        raw[marine]=-ref
    return raw,marine


def marine_faces(vertices, triangles, materials, origin, marine_grid):
    """Classify finished terrain only, including triangles split by distant roads."""
    # The exported sea plane is specified to the millimetre. Reject the land
    # side of a shoreline, and never paint an asphalt or pedestrian surface.
    at_sea = np.abs(vertices[:, 2].astype(float) + origin[1]) < 0.001
    submerged = at_sea & marine_cells(vertices[:, :2], origin, marine_grid)
    eligible = (materials == 0) & submerged[triangles].all(axis=1)
    corners = vertices[triangles[eligible], :2].astype(float)
    centers = corners.mean(axis=1)
    midpoints = (corners + np.roll(corners, 1, axis=1)) * 0.5
    eligible[eligible] = (marine_cells(centers, origin, marine_grid)
                          & marine_cells(midpoints, origin, marine_grid).all(axis=1))
    return eligible


def join(folder, terrain, origin, radius, raw_elevation, marine=None, world=False):
    """Keep the radial height field available for buildings and use the
    clipped ground where the existing ROW projector consumes the triangles.
    """
    if marine is None:
        marine=np.zeros_like(raw_elevation,dtype=bool)
    response=bridge("soil.py",folder,vertices=terrain.vertices,faces=terrain.faces,
                    elevation=raw_elevation,origin=np.asarray(origin),inner=np.asarray(radius),
                    marine=marine,world=np.asarray(world))
    adjusted,joined=response["vertices"],response["joined"]
    assert adjusted.shape==terrain.vertices.shape and joined.shape[1:]==(3,3)
    assert np.isfinite(adjusted).all() and np.isfinite(joined).all()
    terrain.vertices[:]=adjusted
    target=SimpleNamespace(vertices=joined,faces=np.arange(len(joined)*3).reshape(-1,3),
                           cover=terrain.cover)
    info=json.loads(response["info"].tobytes())
    return target,info


def select(folder, near, city, cover, measured, lots):
    """Existing inventory, measured cover and confirmed supplementary points."""
    samples=np.asarray(measured,dtype=float).reshape(-1,3)
    groups=[samples[:,:2],np.asarray(near,dtype=float).reshape(-1,2),
            np.asarray(city,dtype=float).reshape(-1,2),np.asarray(cover,dtype=float).reshape(-1,2)]
    payload={f"group{i}":v for i,v in enumerate(groups)}
    payload["lots"]=np.frombuffer(json.dumps(lots,allow_nan=False).encode(),np.uint8)
    response=bridge("canopy.py",folder,**payload)
    xy=np.concatenate(groups)
    index=response["indices"]
    assert len(index)<=660 and np.all((index>=0)&(index<len(xy)))
    chosen=[(float(xy[i,0]),float(xy[i,1]),float(samples[i,2]) if i<len(samples) else None)
            for i in index]
    return chosen,json.loads(response["info"].tobytes())
