"""Keep separate bays for surveyed approaches sharing a straight facade."""
import math
from typing import List, Tuple

def _poly_signed_area(pts: List[Tuple[float, float]]) -> float:
    s = 0.0
    n = len(pts)
    for i in range(n):
        x1, y1 = pts[i]
        x2, y2 = pts[(i + 1) % n]
        s += x1 * y2 - x2 * y1
    return 0.5 * s


def _simplify_dense_curve(pts: List[Tuple[float, float]], eps_m: float = 0.008, max_seg_m: float = 0.55) -> List[Tuple[float, float]]:
    """Collapse redundant sub-centimetre collinear arc vertices within `eps_m` (8 mm) tolerance.

    Preserves all corners and smooth curve silhouette to < 8 mm while eliminating 1 mm micro-slivers
    on 400+ vertex footprints so meshes stay lean and watertight.
    """
    if len(pts) <= 20:
        return pts
    out: List[Tuple[float, float]] = [pts[0]]
    n = len(pts)
    i = 0
    while i < n - 1:
        j = i + 1
        while j + 1 < n:
            cand = j + 1
            dx = pts[cand][0] - pts[i][0]
            dy = pts[cand][1] - pts[i][1]
            chord = math.hypot(dx, dy)
            if chord > max_seg_m:
                break
            inv_c = 1.0 / max(chord, 1e-9)
            max_err = 0.0
            for k in range(i + 1, cand):
                err = abs((pts[k][0] - pts[i][0]) * dy - (pts[k][1] - pts[i][1]) * dx) * inv_c
                if err > max_err:
                    max_err = err
                    if max_err > eps_m:
                        break
            if max_err > eps_m:
                break
            j = cand
        out.append(pts[j])
        i = j
    if len(out) < 3:
        return pts
    return out


def _clean_ccw_footprint(raw_pts: List[Tuple[float, float]]) -> List[Tuple[float, float]]:
    """Deduplicate sub-0.1 mm coincident vertices, simplify < 8 mm dense micro-chords, and guarantee CCW."""
    if len(raw_pts) < 3:
        return []
    pts: List[Tuple[float, float]] = [raw_pts[0]]
    for p in raw_pts[1:]:
        if math.hypot(p[0] - pts[-1][0], p[1] - pts[-1][1]) >= 1e-4:
            pts.append(p)
    while len(pts) >= 2 and math.hypot(pts[0][0] - pts[-1][0], pts[0][1] - pts[-1][1]) < 1e-4:
        pts.pop()
    if len(pts) < 3:
        return []
    pts = _simplify_dense_curve(pts, eps_m=0.008, max_seg_m=0.55)
    if _poly_signed_area(pts) < 0.0:
        pts.reverse()
    return pts




def distinct_bays(points, approaches):
    """Split an existing wall at the midpoint between neighbouring doors.

    Each facade bay can host one primary opening. Inserting vertices here
    preserves the original polygon and directs the facade cook to build all
    public doors, even when they were registered against the same wall.
    """
    doors = [r for r in approaches if r["kind"] != "garage"]
    if len(doors)<2:
        return points
    result=[]
    for a,b in zip(points,points[1:]+points[:1]):
        result.append(a)
        dx,dy=b[0]-a[0],b[1]-a[1]
        span=math.hypot(dx,dy)
        if span<2.4:
            continue
        ux,uy=dx/span,dy/span
        along=[]
        for d in doors:
            x,y=d["at"][0]-a[0],d["at"][1]-a[1]
            u=x*ux+y*uy
            if (.59<u<span-.59 and abs(x*uy-y*ux)<.026
                    and uy*d["out"][0]-ux*d["out"][1]>.98):
                along.append(u)
        along.sort()
        for u,v in zip(along,along[1:]):
            if v-u>1.35:
                mid=.5*(u+v)
                result.append((a[0]+mid*ux,a[1]+mid*uy))
    return result

def exposed_bays(points, approaches):
    """Consolidate submillimetre survey fragments only at narrow openings."""
    for door in approaches:
        if door["kind"]=="garage":
            continue
        runs=[]
        x,y=door["at"]
        n=len(points)
        for i,(ax,ay) in enumerate(points):
            for span in range(1,min(8,n-1)):
                j=(i+span)%n
                bx,by=points[j]
                dx,dy=bx-ax,by-ay
                size=math.hypot(dx,dy)
                if size<1.22: continue
                if span>1 and size>3.5: break
                ux,uy=dx/size,dy/size
                if uy*door["out"][0]-ux*door["out"][1] < .98: continue
                h=abs((x-ax)*uy-(y-ay)*ux)
                u=(x-ax)*ux+(y-ay)*uy
                if h>.026 or not -.25<=u<=size+.25:continue
                if span==1:
                    if .59<u<size-.59:
                        runs=[(0.,i,1)]
                        break
                    continue
                # Never smooth a real corner, bridge a recess, or reach out
                # beyond the 1.5 mm skin separating footways and walls.
                over=False
                for b in range(1,span):
                    xx,yy=points[(i+b)%n]
                    r=(xx-ax)*ux+(yy-ay)*uy
                    if not 0.<r<size or abs((xx-ax)*uy-(yy-ay)*ux)>.00025:
                        over=True
                        break
                if not over and size>=1.65:
                    runs.append((max(.84-u,u-size+.84,0.)+.002*span,i,span))
            if runs and runs[0][0]==0.:
                break
        if not runs:continue
        loss,i,span=min(runs)
        if span>1:
            omit={(i+b)%n for b in range(1,span)}
            if n-len(omit)>=3:
                points=[p for j,p in enumerate(points) if j not in omit]
    return distinct_bays(points, approaches)
