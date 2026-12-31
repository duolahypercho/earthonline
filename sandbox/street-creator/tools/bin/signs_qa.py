"""Independent check of mounted signs against native triangles and inventory records."""
from collections import Counter
from pathlib import Path
import argparse
import hashlib
import json
import math
import re
import sys
import numpy as np
import shapely as sp
from spatial import clean, load_glb_meshes, root
from cpu_verifier import CpuTriGrid


def island_record(row):
    text = ' '.join(str(row.get(key) or '') for key in ('corner_side_facing', 'loc_spec')).upper()
    return bool(re.search(r'\b(?:CENTER|CENTRE)\s+ISLAND\b|\bCI\s+[NSEW][ -]LINE\b', text))


def registered_bay_support(post, original):
    """An accessible stall is corroborated by its numbered wheel stop.

    The parking plate faces the curb transversely, unlike a traffic control.
    Use that bearing for the island transect only when both survey rows agree.
    """
    if len(post["plates"]) != 1:
        return False
    plate = post["plates"][0]
    row = original.get(plate["id"], {})
    if (plate.get("record") != "SFMTA" or row.get("sign_code") != "R99C(CA).0001"
            or row.get("status_code") != "IS" or plate.get("point") != row.get("point")
            or not row.get("cnn") or not row.get("streetname")):
        return False

    def stall(item):
        text = (item.get("loc_spec") or "").upper()
        if not island_record(item) and not re.search(r"\bCI\b", text):
            return None
        match = re.search(r"(?:#(\d+)|(\d+)(?:ST|ND|RD|TH))\s+H/C STALL\b", text)
        return int(match[1] or match[2]) if match else None

    number = stall(row)
    if not number:
        return False
    matching = [stop for stop in original.values()
                if stop.get("legend") == "WHEEL STOP" and stop.get("status_code") == "IS"
                and stop.get("cnn") == row["cnn"] and stop.get("streetname") == row["streetname"]
                and stall(stop) == number and 0.1 <= math.dist(row["point"], stop["point"]) <= 2.]
    return len(matching) == 1


def island_pad(grid, xy, post, original):
    """Verify a level concrete pad and surrounding median within the original inventory."""
    if not (all(island_record(original.get(p['id'], {})) for p in post['plates'])
            or registered_bay_support(post, original)):
        return False
    center = grid.hits_at(*xy)
    if not center or center[0][1] != 'sidewalk':
        return False
    top = center[0][0]
    grade = []
    extended = False
    for angle in np.arange(24) * (math.tau / 24):
        vec = np.array([math.cos(angle), math.sin(angle)])
        cap = grid.hits_at(*(xy + .30 * vec))
        edge = grid.hits_at(*(xy + .42 * vec))
        if not cap or cap[0][1] != 'sidewalk' or abs(cap[0][0] - top) > .0005:
            return False
        if not edge or edge[0][1] not in ('median','sidewalk'):
            return False
        bed = [z for z,tag in edge if tag=='median']
        if not bed:
            return False
        # A tiled border may round inward so no vertex is exactly at .42 m.
        # The .41 m ring is inside only an extended return.
        extended |= any(tag=='sidewalk' for _,tag in edge)
        extended |= any(tag=='sidewalk' for _,tag in grid.hits_at(*(xy+.41*vec)))
        grade.append(max(bed))
    if abs(top - max(grade) - .018) > .003:
        return False
    if extended:
        from plates_review.pad_support import verify_return
        return verify_return(grid,xy,top)
    return True


def valid_support(grid, xy, post, original, allow_unbuilt=False):
    """A raised island needs an inventory match and a physical curb on each side."""
    ground = grid.hits_at(*xy)
    if not ground:
        return False
    tag = ground[0][1]
    if tag in ('sidewalk', 'verge', 'plaza'):
        if any(h[1] == 'median' for h in ground[1:]):
            return island_pad(grid, xy, post, original)
        return True
    if not allow_unbuilt or tag != 'median':
        return False
    parking = registered_bay_support(post, original)
    if not parking and not all(island_record(original.get(p['id'], {})) for p in post['plates']):
        return False
    direction = np.array(post['plates'][0]['face'])
    # A kerb-facing plate's normal already crosses its carriageway.
    # Along-road signs require the perpendicular curb transect.
    kerb = all(q.get('facing_method') == 'kerb_side' for q in post['plates'])
    across = direction if parking or kerb else np.array([-direction[1], direction[0]])
    for side in (-1, 1):
        last = ground[0][0]
        for distance in np.arange(.1, 8.1, .1):
            hits = grid.hits_at(*(xy + across * (side * distance)))
            if not hits:
                return False
            height, surface = hits[0][:2]
            if surface == 'median':
                last = height
                continue
            if surface in ('asphalt', 'gutter', 'junction_pad', 'bike_lane'):
                if distance < .5 or last - height < .08:
                    return False
                break
            if surface not in ('curb_top', 'curb_top_red', 'marking_white', 'marking_yellow'):
                return False
        else:
            return False
    return True


def check_attachment(post, placed, grid, actual, original, contract):
    attachment=placed['mast_attachment']
    assert attachment['inferred'] is True
    assert len(post['plates'])==len(placed['plates'])==1
    before,plate=post['plates'][0],placed['plates'][0]
    assert original[plate['id']]['sign_support']=='OVERHEAD MAST ARM'
    assert before['support']==plate['support']=='OVERHEAD MAST ARM'
    assert all(before[k]==plate[k] for k in before if k not in ('center_m','support_offset_m'))
    assert placed['source_xz']==post['anchor']
    assert abs(placed['offset_m']-math.dist(placed['placed_xz'],post['anchor']))<1e-6
    assert abs(plate['support_offset_m']-math.dist(placed['placed_xz'],plate['point']))<1e-6
    signal=next(p for p in actual if p['id']==attachment['signal_id'])
    assert signal['kind']=='signal_mast_arm' and signal['pos_xyz']==placed['pos_xyz']
    assert signal['radius_m']==placed['radius_m'] and placed['height_m']>0
    base=np.array(signal['pos_xyz'])
    ground=grid.hits_at(*base[:2])
    assert ground and ground[0][1] in ('sidewalk','verge','plaza') and abs(base[2]-ground[0][0])<.003
    axis=np.array(attachment['axis_xy'])
    assert abs(np.linalg.norm(axis)-1)<1e-7
    direction=np.array(signal['head_offset_xyz'][:2])
    assert math.dist(axis,direction/np.linalg.norm(direction))<.00001
    beam=np.array(attachment['beam_xyz'])
    station=attachment['station_m']
    width,height=plate['size']
    assert math.dist(beam[:2],base[:2]+axis*station)<.00001
    assert abs(beam[2]-base[2]-plate['center_m'])<.00001
    assert abs(placed['height_m']-plate['center_m']-height/2)<.00001
    group=[p for p in actual if p['kind']=='signal_mast_arm' and p['pos_xyz']==signal['pos_xyz']]
    top=max(p['head_xyz'][2]+(.792 if p['subtype']=='ProtectedArrow4' else .617) for p in group)+.18
    assert abs(top-beam[2])<1e-5
    assert station-width/2>.25 and station+width/2<min(p['arm_length_m'] for p in group)-.35
    normal=np.array(plate['face'])
    assert abs(axis@normal)<.20
    head=contract['signal_heads'][int(signal['id'].split('_')[-1])]
    lanes={p['id']:p for p in contract['traffic_graph']['lanes']}
    for lane in head['lane_ids']:
        last=lanes[lane]['centerline_3d'][-2:]
        dx=last[1][0]-last[0][0]
        dy=last[0][2]-last[1][2]
        assert (dx*normal[0]+dy*normal[1])/math.hypot(dx,dy)<-.8
    side=np.array([-normal[1],normal[0]])
    offset=attachment['face_offset_m']
    assert abs(offset-.18)<1e-6
    clearances=[]
    for u in np.linspace(-width/2,width/2,25):
        for depth in (offset-.004,offset):
            face_xy=beam[:2]+normal*depth+side*u
            hits=grid.hits_at(*face_xy)
            assert hits, (plate['id'],face_xy)
            clearances.append(beam[2]-height/2-hits[0][0])
    assert min(clearances)>5.0, (plate['id'],min(clearances))
    print('mast',plate['id'],signal['id'],'minimum panel clearance',round(min(clearances),3),'m')


def check(site, output, records='paired', before_export=False):
    path = root/'check'/output/site
    record = root/'records'/records/(site+'.json')
    d = json.loads(record.read_text())
    measured = json.loads((root/'records/measured'/record.name).read_text())
    assert d['survey_signs']==measured['survey_signs']
    original = {e['asset_id']:e for e in d['survey_signs']}
    assert len(original)==len(d['survey_signs'])
    def read(name):
        return json.loads((path/(name+'.json')).read_text())
    x, _, z = read('metadata')['origin_game_xyz']
    actual = read('props')['props']
    if not before_export and read('props').get('inventory_version') and output!='collar1':
        rendered = {p['id']:p for p in actual if p['kind']=='sign'}
        assert set(rendered)=={p['id'] for p in d['posts']}
    else:
        rendered = {}
    grid = CpuTriGrid()
    grid.origin_game_xyz = read('metadata')['origin_game_xyz']
    for g in load_glb_meshes(path/'street.glb').values():
        grid.add_mesh(g['pos'],g['tris'],g['tag'])
    grid.finalize()
    from plates_review.halo_evidence import validate
    authorized, halo = validate(path,record,grid,exported=not before_export)
    assert all(p["id"] in authorized for p in d["posts"] if "ped_attachment" in p)
    buildings = sp.union_all([clean(b['footprint_xy']) for b in read('buildings')['buildings']])
    obstacles = [(p['id'],sp.Point(p['pos_xyz'][:2]),p['radius_m'])
                 for p in actual if p['kind']!='sign']
    hardware = d['hardware']
    all_ids = [p['id'] for p in hardware]
    counts = Counter()
    gaps = []
    min_wall = min_obstacle = min_neighbor = float('inf')
    positions=[]
    errors=[]
    for post in d['posts']:
        plates = post['plates']
        mounted=rendered.get(post['id'],{})
        if mounted.get('mast_attachment'):
            check_attachment(post,mounted,grid,actual,original,read('contract'))
            counts['mast_attachments']+=1
        else:
            xy = np.array([post['point'][0]-x,z-post['point'][1]])
            pos = sp.Point(xy)
            radius = max(0.5*q['size'][0]+.086 for q in plates)
            for ident, pt, r in positions:
                spacing = pt.distance(pos)-r-radius
                min_neighbor = min(spacing,min_neighbor)
                if spacing<0:
                    errors.append(('nearby post',post['id'],ident,round(spacing,3)))
            positions.append((post['id'],pos,radius))
            gap = buildings.distance(pos)-radius
            min_wall = min(min_wall,gap)
            if gap<=0:
                errors.append(('wall',post['id'],round(gap,3)))
            for ident, pt, r in obstacles:
                if post.get("ped_attachment", {}).get("signal_id") == ident:
                    assert post["id"] in authorized and pt.distance(pos) < 1e-8
                    counts["ped_attachments"] += 1
                    continue
                gap = pt.distance(pos)-r-radius
                min_obstacle = min(gap,min_obstacle)
                if gap<=0:
                    errors.append(('prop',post['id'],ident,round(gap,3)))
            support_grid = halo if post['id'] in authorized and not authorized[post["id"]].get("core") else grid
            ground = support_grid.hits_at(*xy)
            if not valid_support(support_grid, xy, post, original, allow_unbuilt=before_export):
                errors.append(('ground',post['id'],ground[:1]))
            elif rendered:
                p = rendered[post['id']]
                panels=[]
                for q in plates:
                    arrow=(original.get(q["id"],{}).get("arrow_dir") or "").strip()
                    panels.append(dict(q,arrow_dir=arrow) if arrow else q)
                assert p['plates']==panels,(post["id"],"incorrect panel or arrow")
                assert math.dist(p['pos_xyz'][:2],xy)<.00001
                assert abs(p['pos_xyz'][2]-ground[0][0])<.003
        stops = [q for q in plates if q['category']=='STOP']
        plaques = [q for q in plates if q['category']=='ALL WAY']
        if stops:
            assert len(stops)==1 and len(plates)==1+len(plaques)
        if plaques:
            assert len(plaques)==len(stops)==1
            q, s = plaques[0], stops[0]
            assert q['parent_id']==s['id'] and q['face']==s['face']
            assert q['corner']==s['corner']
            gap = s['center_m']-s['size'][1]/2-q['center_m']-q['size'][1]/2
            assert abs(gap-.05)<.00001
            gaps.append(gap)
            if s['record']=='INFERRED_STOP':
                assert s['from_plaque_id']==q['id'] and s['point']==q['point']
                assert s['id'] not in original
                counts['inferred']+=1
            else:
                assert original[q['id']]['cnn']==original[s['id']]['cnn']
                counts['observed']+=1
        previous_top=0
        for p in plates:
            bottom=p['center_m']-p['size'][1]/2
            assert bottom>=previous_top and bottom<post['height_m']
            previous_top=bottom+p['size'][1]
            assert abs(math.hypot(*p['face'])-1)<1e-7
            counts['plates']+=1
            for q in [p]+p.get('aliases',[]):
                if q['record']!='SFMTA':
                    continue
                all_ids.append(q['id'])
                e=original[q['id']]
                assert e['point']==q['point'] and e['legend'].strip()==q['label']
                assert e.get('sign_code','')==q['code'] and e['sign_category']==q['category']
                if q is not p:
                    assert q['face']==p['face'] and q['center_m']==p['center_m']
                    assert math.dist(q['point'],p['point'])<=2
                    if post.get("ped_attachment"):
                        from plates_review.junction_halo import same_pedestrian_face
                        assert same_pedestrian_face(p, q, original)
                    else:
                        assert q['support']==p['support'] and q['corner']==p['corner']
                    assert original[p['id']]['cnn']==e['cnn']
                    counts['aliases']+=1
    assert Counter(all_ids)==Counter(original.keys())
    assert not d['unplaced']
    assert len(gaps)==sum(e['sign_category']=='ALL WAY' for e in original.values())
    counts['records']=len(all_ids)
    counts['posts']=len(positions)+counts['mast_attachments']
    if not before_export:
        assert counts["ped_attachments"] == sum("ped_attachment" in p for p in d["posts"])
    counts['pairs']=len(gaps)
    print(site,dict(counts),'min clearance m',*(round(v,3) for v in (min_wall,min_obstacle,min_neighbor)),'issues',len(errors))
    for error in errors[:20]:
        print(error)
    return counts,errors


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('output',nargs='?',default='collar1')
    parser.add_argument('--records', default='paired')
    parser.add_argument('--before-export', action='store_true')
    args=parser.parse_args()
    total=Counter()
    issues=[]
    for p in sorted((root/'records'/args.records).glob('place_[0-9][0-9].json')):
        counts, errors=check(p.stem,args.output,args.records,args.before_export)
        total.update(counts)
        issues.extend(errors)
    print('TOTAL',dict(total),'issues',len(issues))
    sys.exit(bool(issues))
