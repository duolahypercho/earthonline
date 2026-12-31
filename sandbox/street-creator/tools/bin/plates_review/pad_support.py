"""Verify an extended sign footing against the actual lower median and bevel."""
import math
import numpy as np

def verify_return(grid, xy, top):
    # Keep the original flat top checks. A high curb may need an extended
    # return, but must still be continuous and touching the median all around.
    directions=np.column_stack((np.cos(np.arange(24)*math.tau/24),np.sin(np.arange(24)*math.tau/24)))
    cap_radius=.301/math.cos(math.pi/24)
    heights=[]
    for radius in (0.,.12,.24,.36,.42):
        values=[]
        for d in directions:
            hits=grid.hits_at(*(xy+radius*d))
            bed=[h for h,tag in hits if tag=='median']
            if not bed or any(tag not in ('sidewalk','median') for _,tag in hits):return False
            values.append(max(bed))
            # Legacy callers lack the game origin and can only compare the nominal ring.
            if radius==.42 and not hasattr(grid,'origin_game_xyz'):
                if any(abs(h-max(bed))>.0001 for h,tag in hits if tag=='sidewalk'):return False
        heights.append(np.array(values))
    base=heights[0][0]
    if any(np.max(abs(h-base))>.0501 for h in heights):return False
    expected=max(map(np.max,heights))+.018
    if abs(expected-top)>.0001:return False
    if expected-min(base,min(heights[-2]))<=.053:return False
    bed=heights[-1]
    if expected-min(base,min(bed))>=.42-cap_radius:return False
    for i,d in enumerate(directions):
        j=(i+1)%24
        # Interior samples of the sloped return must match the physical
        # interpolated profile, not a flat sidewalk overlapping the median.
        for r in (cap_radius,.36,.40):
            hit=grid.hits_at(*(xy+r*d))
            if not hit or hit[0][1]!='sidewalk':return False
            z=top+(bed[i]-top)*(r-cap_radius)/(.42-cap_radius)
            if abs(hit[0][0]-z)>.0005:return False
        hits=grid.hits_at(*(xy+.21*(d+directions[j])))
        surface=[h for h,tag in hits if tag=='median']
        if not surface or abs(max(surface)-.5*(bed[i]+bed[j]))>.001:return False
    # Check the actual 24 outer vertices and the 24 sides, including
    # their contact with the slope. A missing return cannot pass on rays alone.
    requested=xy+.42*directions
    cells=[grid.cells.get(tuple(int(math.floor(q/grid.cell_m)) for q in pt),[]) for pt in requested]
    ids={i for group in cells for i in group if grid.tags[i]=='sidewalk'}
    triangle=grid.all_tris[sorted(ids)]
    if not len(triangle):return False
    if hasattr(grid,'origin_game_xyz'):
        x,_,z=grid.origin_game_xyz
        origin=np.array([x,-z])
        # The renderer emits vertices in single precision game coordinates,
        # then subtracts the patch origin before writing the local GLB.
        projected=(requested+origin).astype(np.float32).astype(float)-origin
        vertices=triangle.reshape(-1,3)
        actual=np.array([vertices[np.argmin(np.linalg.norm(vertices[:,:2]-u,axis=1))] for u in projected])
        if np.max(np.linalg.norm(actual[:,:2]-projected,axis=1))>.00001:return False
        for pt in actual:
            hits=grid.hits_at(*pt[:2])
            heights=[h for h,tag in hits if tag=='median']
            if not heights or abs(pt[2]-max(heights))>.0001:return False
        expected_edges=actual
        tolerance=.00001
    else:
        expected_edges=np.column_stack((requested,bed))
        tolerance=.00025
    for i,v in enumerate(expected_edges):
        w=expected_edges[(i+1)%24]
        first=np.linalg.norm(triangle-v,axis=2).min(axis=1)<tolerance
        second=np.linalg.norm(triangle-w,axis=2).min(axis=1)<tolerance
        if not np.any(first&second):return False
    return True
