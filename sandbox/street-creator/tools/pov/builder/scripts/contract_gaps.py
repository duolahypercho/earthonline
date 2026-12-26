"""Second check for missing asphalt and center stripes. Work in the local metric frame."""
import json, math
import numpy as np


def _stations(points, origin, interval):
    if len(points) < 2:
        return []
    line = (np.array(points)[:, :2] - origin) * [1., -1.]
    arc = np.r_[0., np.cumsum(np.linalg.norm(np.diff(line, axis=0), axis=1))]
    ss = np.arange(interval, arc[-1], interval)
    return np.c_[np.interp(ss, arc, line[:, 0]), np.interp(ss, arc, line[:, 1])]


def missing_geometry(folder, meta, frames, ground, paint, inside):
    # Authored continuous stripes must actually appear in the mesh. This catches
    # missing spans even at curved ribbons with unpaired or nonparallel end caps.
    origin = [meta['origin_game_xyz'][i] for i in (0, 2)]
    lane_faults, road_faults = [], []
    if (folder/'contract.json').exists():
        contract = json.loads((folder/'contract.json').read_bytes())
        for m in contract['markings']:
            if m['level_id'] or m['kind'] not in ('CenterLineDouble','CenterLineSolid') or m['dashed']:
                continue
            blank = 0
            for x,y in _stations(m['points'], origin, .5):
                if x*x + y*y > 95**2:
                    blank = 0
                    continue
                tags = {tag for z,tag in ground.hits_at(x,y)}
                marked = any(tag in ('marking_yellow','marking_crosswalk') for z,tag in paint.hits_at(x,y))
                if not marked and 'median' not in tags and 'asphalt' in tags:
                    blank += 1
                    if blank == 6:
                        lane_faults.append((float(x),float(y),'o2_missing_declared_stripe'))
                else:
                    blank = 0
    if len(frames) < 180 or not (folder/'layout.json').exists():
        return lane_faults,road_faults
    start = np.array(frames[-1]['foot_xyz'][:2])
    tangent = start - np.array(frames[-180]['foot_xyz'][:2])
    tangent /= max(float(np.linalg.norm(tangent)), 1e-9)
    normal = np.array([-tangent[1], tangent[0]])
    # Track each continuous road through the actual view wedge. A wall in
    # front of the pedestrian doesn't excuse losing an adjacent city street.
    layout = json.loads((folder/'layout.json').read_bytes())
    for r in layout['trimmed_corridors']:
        if r['level_id'] or len(r['centerline']) < 2 or not r['carriageway_polygon']:
            continue
        local = _stations(r['centerline'], origin, .5)
        if not len(local):
            continue
        dist = (local-start) @ tangent
        width = (local-start) @ normal
        relevant = (dist>=0.) & (dist<=50.) & (np.abs(width)<=12.) & (np.sum(local**2,axis=1)<=100**2)
        void = 0
        for (x,y),forward,ok in zip(local,dist,relevant):
            if not ok or ground.hits_at(x,y) or not any(inside(x+origin[0], origin[1]-y, p)
                for p in [r['carriageway_polygon']]+r.get('extra_carriageway_polygons',[])):
                void = 0
                continue
            void += 1
            if void >= (6 if forward<=30. else 10):
                road_faults.append((float(x),float(y),'m2_missing_declared_road'))
                break
    return lane_faults,road_faults
