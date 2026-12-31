#!/usr/bin/env python3
"""Check lane, multimodal, sign and structure evidence against each exported patch."""
import json,math,sys,collections
from pathlib import Path
root=Path(__file__).resolve().parents[1]
motor=set("Travel TurnOnly BusOnly SharedStreet SharedYield Alley Ramp BridgeDeck TunnelBore TwoWayLeftTurn AccelerationLane".split())
ped=set("footway path steps pedestrian bridleway cycleway corridor platform track sidewalk crossing".split())
def transit_inventory(mounts, evidence, expected):
 """Verify timetabled records attached to measured municipal flags."""
 import re
 stops={"gtfs-"+s["id"]:s for s in evidence["gtfs"]}
 flags={s["asset_id"]:s for s in evidence["survey_signs"]}
 osm={s["id"]:s for s in evidence["osm"]}
 ids=collections.Counter()
 errors=[]
 attached=0
 def name(value):
  words=re.findall(r"[A-Z0-9]+",value.upper())
  substitutions={"ST":"STREET","BLVD":"BOULEVARD","AVE":"AVENUE","STATION":"STA"}
  return [substitutions.get(w,w) for w in words if w not in ("IFO","STA","STATION")]
 def witness(node,kind,mode):
  tags=node.get("tags",{})
  return (tags.get("public_transport")==kind and tags.get(mode)=="yes"
          and tags.get("network")=="Muni" and bool(tags.get("name")))
 for mount in mounts:
  for flag in mount["plates"]:
   if flag["record"]=="GTFS":
    ids[flag["id"]]+=1
   if "transit_stop" not in flag:
    continue
   link=flag["transit_stop"]
   if not isinstance(link,dict):
    errors.append(dict(id=flag["id"],issues=["invalid stop association"]))
    continue
   plate=link.get("plate",{})
   key=plate.get("id")
   stop=stops.get(key,{})
   row=flags.get(flag["id"],{})
   road_stop=osm.get(link.get("stop_position_id"),{})
   platform=osm.get(link.get("platform_id"),{})
   rail_stop=osm.get(link.get("rail_stop_position_id"),{})
   location=mount.get("placed_xz",mount.get("point",[]))
   side=link.get("side")
   stop_words=name(stop.get("name",""))
   station_words=name(road_stop.get("tags",{}).get("name",""))
   platform_words=name(platform.get("tags",{}).get("name",""))
   street=name(row.get("streetname",""))
   cross=[name(row.get(k) or "") for k in ("from_st","to_st")]
   loc=name(row.get("loc_spec") or "")
   modes={v[1] for v in stop.get("routes",[])}
   def in_stop(words):
    return all(v in stop_words or v in ("STREET","AVENUE","BOULEVARD") for v in words)
   location_ok=(bool(street) and in_stop(street)
                and in_stop(station_words) and bool(station_words)
                and station_words==platform_words
                and (all(v in loc for v in station_words) or any(
                    c and all(v in station_words for v in c) for c in cross)))
   reference=platform.get("tags",{}).get("ref")
   exact_ref=bool(reference and reference==stop.get("code") and sum(
       item.get("tags",{}).get("ref")==reference for item in osm.values())==1)
   axis={"WEST SIDE":(0,1),"EAST SIDE":(0,-1),"NORTH SIDE":(1,1),"SOUTH WEST CORNER":(1,-1)}.get(side)
   if not (flag["record"]=="SFMTA" and row and stop and plate.get("record")=="GTFS"
           and flag["id"]==link.get("flag_id") and "MUNI" in row["legend"] and "FLAG" in row["legend"]
           and row["corner_side_facing"]==side==flag.get("corner") and axis and location
           and math.dist(location,row["point"])<=(4. if side.endswith("CORNER") else .75)
           and location_ok and modes in ({"3"},{"0","3"})
           and witness(road_stop,"stop_position","bus") and witness(platform,"platform","bus")
           and math.dist(row["point"],road_stop["point"])<=(20. if exact_ref else 14.)
           and math.dist(row["point"],platform["point"])<=14.
           and math.dist(row["point"],stop["point"])<=(20. if exact_ref else 16.)
           and (not reference or exact_ref)
           and (road_stop["point"][axis[0]]-row["point"][axis[0]])*axis[1]>0
           and ("0" not in modes or (witness(platform,"platform","light_rail")
                and witness(rail_stop,"stop_position","light_rail")
                and name(rail_stop["tags"]["name"])==station_words
                and math.dist(rail_stop["point"],row["point"])<=20.
                and road_stop["tags"].get("short_name")==rail_stop["tags"].get("short_name")
                and bool(road_stop["tags"].get("short_name"))
                and all(v in stop_words for v in name(road_stop["tags"]["short_name"]))))
           and plate.get("point")==stop["point"] and plate.get("code")==stop["code"]
           and plate.get("label")==stop["name"] and plate.get("category")=="TRANSIT STOP"
           and (math.dist(flag["face"],plate["face"])<.02 or (exact_ref and math.dist(row["point"],platform["point"])<=4.))
           and flag.get("routes")==plate.get("routes")==[v[0] for v in stop["routes"]]):
    errors.append(dict(id=flag["id"],issues=["detached or unverified stop association"]))
    continue
   ids[key]+=1
   attached+=1
 if ids!=expected:
  errors.append(dict(issues=["transit mismatch"],missing=list(expected-ids),extra=list(ids-expected)))
 return ids,attached,errors

def audit(path):
 g=lambda n:json.load(open(path/(n+'.json')))
 meta=g('metadata')
 x,y,z=meta['origin_game_xyz']
 r=meta['radius_m']
 def dist(points):
  def d(a,b):
   dx,dz=b[0]-a[0],b[1]-a[1]
   t=max(0,min(1,((x-a[0])*dx+(z-a[1])*dz)/max(1e-12,dx*dx+dz*dz)))
   return math.hypot(a[0]+t*dx-x,a[1]+t*dz-z)
  return min([d(a,b) for a,b in zip(points,points[1:])] or [1e8])
 s,n,h,c,p=g("source"),g("network"),g("sections"),g("contract"),g("props")
 lanes=collections.defaultdict(list)
 for l in c["traffic_graph"]["lanes"]:lanes[l['corridor_id']].append(l)
 raw={v['id']:v for v in s['ways']}
 stats=collections.Counter(); issues=[]; records=[]
 for i,(e,a) in enumerate(zip(n['corridors'],h)):
  if dist(e['points'])>r:continue
  ms=[k for k in a['strips'] if k['kind'] in motor]
  ds={k['direction'] for k in lanes[e['id']] if k['kind'] in motor}
  if e["highway"] in ped and not ms:
   if e['highway']=='cycleway':
    stats['cycleways']+=1
    if not any(q['kind']=='BikeOnly' for q in a['strips']):
     issues.append({'id':i, 'issues':['missing dedicated cycleway']})
   else:stats['walking_links']+=1
   continue
  stats['roads']+=1
  if e['lanes']!=None:stats['lane_tags']+=1
  if e['oneway']=='Both':stats['two_way']+=1
  else:stats['one_way']+=1
  problems=[]
  if e['lanes'] and len(ms)!=e['lanes']:problems.append('lanes')
  dirs={"Both":{-1,1},"Forward":{1},"Reverse":{-1}}[e['oneway']]
  if ds-{0}!=dirs:problems.append('direction')
  for direction,key in [(1,'lanes_forward'),(-1,'lanes_backward')]:
   if e[key] and sum(1 for k in ms if k['direction']==direction or k['kind']=='SharedYield')!=e[key]:problems.append(key)
  bike=[k for k in a['strips'] if k['kind']=='BikeOnly']
  if e['bike_left'] or e['bike_right']:
   stats['bike']+=1
   if not bike:problems.append('bike')
  if e['bus_lane']:
   stats['bus']+=1
   if not any(m['kind']=='BusOnly' for m in ms):problems.append('bus')
  if e['level_kind']!='Ground':stats[e['level_kind']]+=1
  rec=dict(id=i,name=e['name'],source_ids=e['source_way_ids'],highway=e['highway'],level=e['level_kind'],location_m=round(dist(e['points']),2),flow=e['oneway'],requested=e['lanes'],forward=e['lanes_forward'],backward=e['lanes_backward'],actual=len(ms),traffic=sorted(ds),kinds=[(k['kind'],k['direction'],k['role']) for k in ms],bike=len(bike),issues=problems)
  records.append(rec)
  if problems:issues.append(rec)
 ids={a['id'] for a in p['props']}
 extra_signals=set()
 if any(a.get('ped_attachment') for a in p['props']):
  from plates_review.halo_evidence import verified_signals
  extra_signals=verified_signals(path)
 for nm,k,pre in [('signs','pos_3d','sign'),('signal_heads','pole_pos_3d','signal')]:
  eligible=[(i,h) for i,h in enumerate(c[nm]) if math.hypot(h[k][0]-x,h[k][2]-z)<=r
            or (nm=="signal_heads" and f"signal_{i}" in extra_signals)]
  if nm=="signs" and p.get('inventory_version')==1:
   stats['procedural_sign_candidates']=len(eligible)
   continue
  stats[nm]=len(eligible)
  stats['missing_'+nm]=sum(pre+'_'+str(i) not in ids for i,h in eligible)
  if stats['missing_'+nm]:issues.append({"issues":["missing "+nm]})
 if p.get("inventory_version")==1:
  d=json.load(open(root/"records/measured"/(path.name+'.json')))
  required={e['asset_id']:e for e in d['survey_signs']}
  mounts=[a for a in p['props'] if a.get("plates")]
  plates=[q for a in mounts for q in a["plates"]]
  surface=[q for q in plates if q["record"]=="SFMTA"]
  aliases=[v for q in surface for v in q.get('aliases',[])]
  inferred=[q for q in plates if q['record']=='INFERRED_STOP']
  stats['duplicate_ids']=len(aliases)
  stats['inferred_stop']=len(inferred)
  stats['physical_plates']=len(plates)
  hardware=p['other_inventory_hardware']
  stats["supports"]=len(mounts)
  stats["signs"]=len(surface)
  stats["hardware"]=len(hardware)
  want=collections.Counter(e['asset_id']for e in d['survey_signs'])
  got=collections.Counter(q['id']for q in surface+aliases+hardware)
  stats['missing_signs']=sum((want-got).values())
  if want!=got:issues.append(dict(issues=['inventory mismatch'],missing=list(want-got),extra=list(got-want)))
  for q in surface+aliases:
   e=required[q['id']]
   if (q.get("arrow_dir") or "").strip()!=(e.get('arrow_dir') or '').strip():
    issues.append(dict(id=q['id'],issues=['changed arrow direction']))
   if q['label']!=e.get('legend','').strip() or q['code']!=e.get('sign_code','') or math.dist(e['point'],q['point'])>.0001:
    issues.append(dict(id=q['id'],issues=['changed sign record']))
  signals={a['id']:a for a in p['props'] if a['kind']=='signal_mast_arm'}
  stats['mast_attachments']=sum(bool(a.get('mast_attachment')) for a in mounts)
  for a in mounts:
   attachment=a.get('mast_attachment')
   if attachment:
    source=a["plates"][0]
    head=signals.get(attachment['signal_id'])
    if (not head or len(a['plates'])!=1 or source.get('support')!='OVERHEAD MAST ARM'
        or required[source['id']].get('sign_support')!='OVERHEAD MAST ARM'
        or head['pos_xyz']!=a['pos_xyz'] or not attachment.get('inferred')):
     issues.append(dict(id=a['id'],issues=['invalid mast identity or recorded support']))
    else:
     seat=head['pos_xyz']
     axis=attachment['axis_xy']
     distance=attachment['station_m']
     point=attachment['beam_xyz']
     arm=head['head_offset_xyz'][:2]
     reach=math.hypot(*arm)
     expected=[seat[i]+distance*arm[i]/reach for i in range(2)]
     if (abs(math.hypot(*axis)-1)>.0001 or math.dist(axis,[v/reach for v in arm])>.0001
         or math.dist(point[:2],expected)>.0001
         or abs(seat[2]+source['center_m']-point[2])>.0001
         or distance-source['size'][0]/2<=0 or distance+source['size'][0]/2>=reach):
      issues.append(dict(id=a['id'],issues=['mast face outside registered arm']))
   elif stats['mast_attachments'] and any(t.get('support')=='OVERHEAD MAST ARM' for t in a['plates']):
    issues.append(dict(id=a['id'],issues=['missing registered arm']))
   siblings={q['id']:q for q in a['plates']}
   for q in a['plates']:
    bottom=q['center_m']-.5*q['size'][1];top=bottom+q['size'][1]
    if bottom<=0 or a['height_m']<=bottom or abs(math.hypot(*q['face'])-1.)>.0001:
     issues.append(dict(id=q['id'],issues=['plate detached']))
    if q["label"]=="ALL WAY" and not q.get('parent_id'):issues.append(dict(id=q['id'],issues=['unpaired ALL WAY']))
    if q.get("parent_id"):
     parent=siblings.get(q['parent_id'])
     if not parent or parent['label']!='STOP' or math.dist(q['face'],parent['face'])>.001 or abs(top+.05-(parent['center_m']-.5*parent['size'][1]))>.001:
      issues.append(dict(id=q['id'],issues=['separated plaques']))
     stats["paired_plaques"]+=1
  def eligible(stop):
   if stop['d_m']>r:return False
   modes={kind for _,kind in stop['routes']}
   if modes & {'3','5','11'}:return True
   if '0' not in modes:return False
   from shapely.geometry import Point,LineString
   return any(rail['level']==0 and Point(stop['point']).distance(LineString(rail['points']))<20 for rail in d['rails'])
  want=collections.Counter("gtfs-"+v['id'] for v in d['gtfs'] if eligible(v))
  got,attached,problems=transit_inventory(mounts,d,want)
  issues.extend(problems)
  stats['transit_flags']=sum(got.values())
  stats['attached_transit_records']=attached
  tracks={a['id']:a for a in s['rail_tracks']}
  for line in d['rails']:
   if line['d_m']>r:continue
   tr=tracks.get(line['id'])
   mm=line["tags"].get("gauge","").split(';')[0]
   if tr is None or tr['level_id']!=line['level'] or (mm.isdigit() and abs(tr['gauge_m']*1000-int(mm))>.001):
    issues.append(dict(id=line['id'],issues=['rail grade or gauge']))
   stats['surface_rail' if line['level']==0 else 'separated_rail']+=1
 stats["rail_alignments"]=sum(dist(a["points"])<=r for a in s['rail_tracks'])
 stats["rail_source_halo"]=len(s["rail_tracks"])
 stats['issues']=len(issues)
 (path/'coverage.json').write_text(json.dumps(dict(totals=stats,records=records,issues=issues),indent=2))
 print(path.name,' '.join(f'{k}={v}' for k,v in sorted(stats.items()) if v))
 for v in issues[:5]:print(v.get("id"),v.get("name"),v["issues"])
 return stats
if __name__=='__main__':
 all_stats=[audit(p) for p in sorted((root/'check'/sys.argv[1]).glob('place_*'))]
 sys.exit(len(all_stats)!=6 or any(t['issues'] or t['missing_signs'] or t['missing_signal_heads'] for t in all_stats))
