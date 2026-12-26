"""Merge per-tile offline diagnostics into a deduplicated, evidence-bound queue.

Use on cooked tiles independently. The raw OSM way/node/relation references
are kept as strings. No review state is allowed back into geometry.
"""
from collections import defaultdict,Counter
from pathlib import Path
import json, argparse, hashlib, math, os, re, subprocess
import shapely as sp
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
LOG=ROOT/'logs'
from stage_walks import OUT as GALLERY
def read(p): return json.loads(p.read_bytes())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def canonical(o):return json.dumps(o,ensure_ascii=False,sort_keys=True,separators=(',',':'),allow_nan=False)
def digest(o):return hashlib.sha256(canonical(o).encode()).hexdigest()
def safe(p,s,prefix=''):
    p.parent.mkdir(parents=True,exist_ok=True)
    stage=p.with_suffix(p.suffix+'.new')
    stage.write_text(prefix+canonical(s)+(';' if prefix else '')+'\n')
    os.replace(stage,p)
def equal(source,expected,field):
    if source!=expected:raise ValueError(f'Stale or missing evidence for {field}')
def ids(values):return sorted(set(str(x)for x in values if x is not None and str(x)))
def record_keys(kind,ways,nodes,rels,source_refs,extra):
    # Include physical identity, never a floating-point position or a tile name
    # for an OSM feature. The evidence digest invalidates obsolete resolutions.
    primary=[kind,ids(rels),ids(nodes),ids(ways),ids(source_refs),extra]
    if not any(primary[1:]):raise ValueError('Flag without a source identity')
    return digest(primary)[:24]
def planar(p):return [float(round(x,3))for x in p]
def unique_tags(tag):
    return {k:v for k,v in sorted(tag.items()) if k.split(':',1)[0] in {
        'highway','name','ref','service','construction','opening_date','access','vehicle','motor_vehicle','motorcar','maxheight','oneway',
        'lanes','lane_markings','placement','turn','change','restriction','foot','footway','sidewalk',
        'cycleway','cycleway_left','cycleway_right','bicycle','junction','psv','bus','busway','railway','layer',
        'bridge','maxspeed','surface','tunnel','covered','width','smoothness','parking','segregated','public_transport'}}
TEXT={
'lane_count_missing':('Lane count missing from import','Check each directional count and the shared center lane before assigning lane widths.'),
'turn_role_disagreement':('Lane arrows differ','Compare the arrows in travel order and confirm the permitted departure for each lane.'),
'turn_role_unrepresented':('Lane instruction needs a closer look','Check the next lane section and actual lane connections. A merge instruction and a straight arrow convey different movements.'),
'transit_lane_assignment':('Transit lane allocation','Verify the direction, lane, time of day and other vehicles allowed to use this space.'),
'transit_lane_access':('Confirm transit exclusivity','Check vehicle access tags and posted exceptions. A bus designation alone does not prohibit other traffic.'),
'building_passage_check':('Covered passage','Check the roof opening, clear height and vertical profile before modeling a portal.'),
'cycle_separation_review':('Bike separation','Verify a protected lane, a separated track or a nearby mapped cycle path.'),
'missing_tags':('Missing source tags','Check how the imported feature relates to the source map.'),
'way_class':('Road type disagreement','Check the source classification and any municipal override.'),
'direction_conflict':('Travel direction differs','Check the original node order and whether this road was reversed during import.'),
'variable_direction':('Direction can change','Check operating hours and the control used to switch directions.'),
'structure_conflict':('Structure tag differs','Verify the deck, passage or tunnel against the layer and mapped approaches.'),
'structure_overlap':('Bridge and tunnel coincide','Check the vertical ordering of the ways and their entrances.'),
'layer_conflict':('Layer mismatch','Check the level identifier and the two approaches independently.'),
'invalid_dimension':('Unclear dimension','Verify the units, physical clearance and limits before setting a width.'),
'conditional_use':('Access changes by time','Check when each exception applies before using a permanent rule.'),
'invalid_lane_count':('Unusable lane count','Confirm the count. A fractional or mixed value cannot determine a lane layout.'),
'directional_sum':('Directional counts disagree','Count the two driving directions and include the shared center lane once.'),
'count_reconciled':('OSM lane count restored','Verify the number of travel lanes and the turn pockets against an independent street plan.'),
'count_unconfirmed':('Lane record needs review','Check the way endpoints and traffic table revision before changing lane geometry.'),
'lane_count_conflict':('Lane count disagreement','Check survey dates and look for a turn pocket, a shared lane or a split.'),
'lane_slots':('Lane arrows or use differ','Check each blank and each occupied lane position against the signed direction.'),
'oneway_width_only':('Unconfirmed lane count','The model allows multiple lanes. Confirm the count before using the width as evidence.'),
'shared_or_unsplit':('Directional split unknown','Check for a shared surface, passing places, or a center turn lane.'),
'cycle_space_conflict':('Bike lane or shared road','Check bike markings, side of travel and any more recent survey.'),
'cycle_alignment':('Separate bike alignment','Check for a parallel way before adding any painted bike space.'),
'no_lane_markings':('No marked lanes','Check for an invented centerline or a divider. Crosswalks, shared bicycle symbols and turn arrows are independent.'),
'signal_stop_inventory':('Stop sign near a signal','Compare the inventory dates and approach directions. Keep bicycle and service controls separate.'),
'opposing_oneway_shared_phase':('Opposing movements share a green','Check the signal phases for the opposing approaches, including separate transit indications.'),
'signal_unmatched':('Unmatched signal plan','Check the nearby crossing and any offset signal heads.'),
'transition_at_built_intersection':('Turn pocket at a junction','Check whether the turn pocket changes sides inside the junction.'),
'turn_unmapped':('Turn not matched','Check the from, via and to members, including the selected carriageway.'),
'restricted_arc_open':('Restriction and legal turn disagree','Check the via node, the two arms and any vehicle exceptions.'),
'conditional_turn':('Time-dependent turn','Check the hours and exemptions.'),
'route_arc_unresolved':('Bus route continuity','Check the connection between the route members.'),
'route_lane_direction_missing':('Bus travel direction','Check the marked lanes and contraflow provisions.'),
'platform_access_uncertain':('Platform approach','Check the boarding side and its connection to the sidewalk.'),
'platform_level_unverified':('Platform elevation','Check the level and step-free access.'),
'station_access_uncertain':('Station entrance','Check the pedestrian connection and entrance level.'),
'gtfs_access_uncertain':('Stop access','Check the route from the measured stop to the paved walk.'),
'stop_match_uncertain':('Boarding position','Verify which pole, platform or island serves the route.'),
'complex_restriction':('Turn with exceptions','Check each vehicle class and the allowed movements.'),
'uncooked_turn_member':('Missing turn member','Check if a required road falls outside this tile.'),
'folded_path':('Possible gap in a mapped path','Check whether the nearby walk follows the same route before extending it.'),
'outlying_entry':('Private or isolated approach','Check parcel access and connected paving. A private courtyard may share a street entrance.'),
'unknown_depth':('Vertical profile missing','An OSM layer gives the order of crossings. It does not supply a measured depth or headroom.'),
'close_turn':('Tight vehicle turn','Check the actual curb, vehicle overhang and permitted path. This is a simulated clearance.'),
}
def family(kind):
    if kind in ('signal_stop_inventory','opposing_oneway_shared_phase','signal_unmatched'):return 'Controls'
    if kind in ('outlying_entry','folded_path'):return 'Walking'
    if 'cycle' in kind:return 'Cycling'
    if kind in ('unknown_depth','building_passage_check','layer_conflict','structure_conflict','structure_overlap'):return 'Levels'
    if kind in ('turn_role_disagreement','turn_role_unrepresented','restricted_arc_open','turn_unmapped','complex_restriction','conditional_turn','uncooked_turn_member'):return 'Turns'
    if kind.startswith(('transit_lane_','platform','station','gtfs','route','stop_','close_')):return 'Transit'
    return 'Lanes'
def load_receipt(label, rec, folder):
    p=ROOT/'records'/rec/(folder.name+'.json')
    seal=read(folder/'record_hashes.json')
    equal(sha(p),seal[p.name],p.name)
    for k,h in seal.items():
        if Path(k).name!=k:raise ValueError('Unexpected evidence path')
        equal(sha(p.parent/k),h,k)
    return p,read(p)
def assess(folder,record):
    from osm_tiles import REVIEWER
    cli=[REVIEWER,folder/'source.json',record]
    if (folder/'osm_review.json').is_file():
        original=json.loads(subprocess.check_output(cli+['--source-pass']))
        equal(original,read(folder/'osm_review.json'),'native review at cook')
    return json.loads(subprocess.check_output(cli))
def meta(rows):
    return {k:dict(sorted(Counter(r[k]for r in rows).items()))for k in ('severity','family','site')}
class Tile:
    def __init__(self,folder,label,rec):
        self.folder=folder
        self.name=folder.name;self.label=label
        self.record,self.obs=load_receipt(label,rec,folder)
        self.audit={}
        self.issues={}
        self.revision=sha(folder/'street.glb')
        self.verified=[]
        self.stats={}
        self.context={}
        self.origin=np.array(self.get('metadata')['origin_game_xyz'])[::2]
        self.radius=self.get('metadata')['radius_m']
        self.cam=np.array([s['eye_xyz'][:2]for s in self.get('camera_path')['frames']])*[1,-1]
        self.ways={w['id']:w for w in self.get('source')['ways']}
        self.raw=self.obs['ways']
        self.trace={k:np.asarray(w['points'])-self.origin for k,w in self.ways.items() if w['points']}
        self.nodes={str(v['id']):np.asarray(v['point'])-self.origin for v in self.obs['osm']}
        self.ref=LOG/('reference_nodes_'+self.name.rsplit('_',1)[1]+'.json')
        ref=read(self.ref)
        self.hash=ref['sha256']
        if self.obs.get('alignment_source'):equal(self.obs['alignment_source']['sha256'],self.hash,'alignment')
        for v in ref['ways']:
            for key,xy in zip(v['refs'],v['xy']):
                if xy and all(k is not None for k in xy):
                    self.nodes.setdefault(str(key),np.asarray(xy)*[1,-1])
        for t in self.obs.get('rails',[]):
            k=t['id'].removeprefix('rail-')
            self.raw.setdefault(k,t['tags'])
            self.trace.setdefault(k,np.array(t['points'])-self.origin)
    def get(self,f):return read(self.folder/(f+'.json'))
    def report(self,source,required=True):
        p=LOG/source/self.label/(self.name+'.json')
        if not p.is_file() and not required:return None
        self.audit[source]=sha(p)
        return read(p)
    def emit(self,kind,severity,ways=(),nodes=(),rels=(),refs=(),*,extra='',pos=None,detail='',reason='',data=None,short=None):
        w,n,r,s=map(ids,(ways,nodes,rels,refs))
        if kind not in TEXT and not detail:raise ValueError('Empty evidence for '+kind)
        key=record_keys(kind,w,n,r,s,extra)
        lines=[self.trace[k] for k in w if k in self.trace and len(self.trace[k])>=2]
        if pos is None:pos=next((self.nodes[k]for k in n if k in self.nodes),None)
        if pos is None and lines:
            line=sp.union_all([sp.LineString(line)for line in lines])
            # Pick a real point of the line near the walk, not its off-road centroid.
            from shapely.ops import nearest_points
            pos=nearest_points(line,sp.LineString(self.cam))[0].coords[0]
        point=planar(pos) if pos is not None else None
        near={}
        if point is not None:
            delta=np.linalg.norm(self.cam-point,axis=1)
            near.update(at=int(np.argmin(delta))+1,distance=round(float(min(delta)),1),
                        area='core' if np.linalg.norm(point)<=self.radius else 'context')
        else:near['area']='unlocated'
        title,hint=TEXT.get(kind,(kind.replace('_',' ').capitalize(),''))
        if kind=='restricted_arc_open':
            turn=(data or {}).get('tags',{}).get('restriction','')
            wording={'no_u_turn':'U-turn','no_left_turn':'left turn','no_right_turn':'right turn','no_straight_on':'through movement'}.get(turn)
            if wording:
                title='Check the '+wording+' restriction'
                detail='OpenStreetMap prohibits this '+wording+'. The driving graph still allows it.'
                reason='Confirm which approaches the rule connects and whether any vehicles are exempt.'
        if kind=='opposing_oneway_shared_phase':
            detail='The driving graph gives both one-way approaches a green light at the same time. Their turning paths cross.'
        if kind=='signal_stop_inventory':
            detail=f'{len(s)} sign records are close to a signalized intersection. Check which ones still apply to vehicles.'
        if kind=='way_class':
            t=self.raw.get(w[0],{}).get('highway','unspecified')
            detail=f'OpenStreetMap lists {t}. The model uses {self.ways[w[0]]["highway"]}.'
        row=dict(id=key,site=self.name,severity=severity,kind=kind,family=family(kind),title=title,ways=w,nodes=n,
                 relations=r,refs=s,point=point,detail=detail,reason=reason or hint,summary=short or '',**near)
        selected={}
        for k in w:
            if k not in self.context:
                v=self.ways.get(k,{})
                model={i:v[i]for i in ['oneway','lanes','lanes_forward','lanes_backward','lanes_both_ways','turn_lanes_forward','turn_lanes_backward','transit_counts','bus_lane','bike_left','bike_right','bike_separated','width_m','layer','provenance'] if v.get(i)!=None}
                self.context[k]=dict(tags=unique_tags(self.raw.get(k,{})),model=model,
                    line=np.round(self.trace[k],2).tolist()if k in self.trace else [])
            selected[k]=self.context[k]
        street_names=list(dict.fromkeys(self.raw[k].get("name")for k in w if k in self.raw and self.raw[k].get("name")))
        if street_names:row['location']=" / ".join(street_names)
        if data is not None:row['evidence']=data
        row['version']=digest(dict(key=key,data=data,raw={k:dict(tags=v['tags'],model=v['model'])for k,v in selected.items()},detail=detail))[:24]
        if key in self.issues:
            prev=self.issues[key]
            if prev['version']==row['version']:return
            raise ValueError(f'Would overwrite unresolved evidence {key} {kind}')
        self.issues[key]=row
    def lane_receipts(self):
        witness=self.record.with_suffix('.lane_counts.json')
        result=self.folder/'lane_count_review.json'
        if not witness.exists() and not result.exists():return
        data=read(result)
        original=read(witness)
        skipped=set(data['unresolved'])
        equal(sorted(original),sorted(set(data['applied'])|skipped),'count evidence coverage')
        if skipped.intersection(data['applied']):raise ValueError("Duplicate count decisions")
        self.audit['lane_counts']=dict(input=sha(witness),decisions=sha(result))
        for k,old in original.items():
            change=data['applied'].get(k)
            if not change:
                if not any(k in row['ways']and row['kind']=='lane_count_conflict'for row in self.issues.values()):
                    self.emit('count_unconfirmed','review',[k],detail='The lane override could not be reconciled with this export. Previous observations are pending review.',data=old)
                continue
            equal(change['tags'],self.raw[k],'raw count record')
            equal(change['tags'],old['tags'],'stored count record')
            equal(change['osm_nodes'],old['osm_nodes'],'count way ends')
            equal(change['legacy_total'],old['legacy']['f']+old['legacy']['b'],'old directional sum')
            equal(change['osm_total'],int(self.raw[k]['lanes']),'OSM count')
            equal(change['osm_total'],self.ways[k]['lanes'],'resolved total')
            for side in ('forward','backward'):
                if change['osm_'+side] is not None:
                    equal(change['osm_'+side],self.ways[k]['lanes_'+side],side+' count')
            self.emit('count_reconciled','review',[k],nodes=change['osm_nodes'],
               short=f"OSM {change['osm_total']} · earlier layout {change['legacy_total']}",
               detail=f"The earlier layout drew {change['legacy_total']} motor lanes. Its directional counts disagree with the total in that same record. The model now follows the {change['osm_total']} lanes tagged in OpenStreetMap.",
               data={'import':old['legacy'],'decision':change})
    def assess(self):
        facts=assess(self.folder,self.record)
        equal(sorted(facts),sorted(self.ways),'OSM evidence keys')
        self.stats['ways']=len(facts)
        self.stats['tags']=sum(k in self.obs['ways']for k in facts)
        self.stats['mapped_counts']=sum(f['mapped_total'] is not None for f in facts.values())
        self.stats['motor']=sum(f['lane_count']!='not_motor' and k in self.raw for k,f in facts.items())
        self.stats['material']=sum(f['surface']=='tag' for f in facts.values())
        self.stats['directions']=sum(f['direction']!='unspecified' for f in facts.values())
        self.stats['lane_counts']=dict(Counter(f['lane_count']for f in facts.values()))
        self.stats['lane_types']=dict(Counter(l['kind']for l in self.get('contract')['traffic_graph']['lanes']))
        self.stats['unmarked']=0
        recognized=set(self.get('source').get('unmarked_way_ids',[]))
        for k,report in facts.items():
            tags=self.raw.get(k,{}); w=self.ways[k]
            if not tags and k.startswith('survey-'):continue
            for issue in report['issues']:
                typ=issue['kind']; keys=issue['keys']
                detail='';short=''
                if typ=='lane_count_conflict':
                    short=f'OSM {report["mapped_total"]} · model {w["lanes"]}'
                    detail=f'OpenStreetMap records {report["mapped_total"]} lanes. The generator used {w["lanes"]} from its {w["provenance"].lower()} input.'
                elif typ.startswith(('turn_role_','transit_lane_')) or typ in ('building_passage_check','cycle_separation_review','lane_count_missing'):
                    detail=' · '.join(f'{key}={tags[key]}' for key in keys if key in tags)
                    if typ=='turn_role_unrepresented' and 'merge_to_' in detail:
                        detail='A mapped merge is stored as a generic movement. '+detail
                elif typ=='oneway_width_only':
                    detail=f'The one-way road has {w["lanes"]} lanes in the model. OpenStreetMap does not specify a total.'
                self.emit(typ,issue['severity'],[k],extra='|'.join(keys),detail=detail,short=short,
                        data={'tags':{key:tags[key]for key in keys if key in tags},'model_source':w['provenance']})
            if tags.get('lane_markings')=='no':
                self.stats['unmarked']+=1
                if k not in recognized:
                    self.emit('no_lane_markings','review',[k],detail='The export did not carry the explicit no-markings tag into the paint instructions.')
            if w.get('layer',0)<0 and w['highway']in ('footway','path','steps','pedestrian'):
                self.emit('unknown_depth','review',[k],detail='This lower-level pedestrian way lacks a surveyed height profile.')
        for rail in self.obs.get('rails',[]):
            if rail['level']<0 or rail['tags'].get('tunnel') not in (None,'no'):
                self.emit('unknown_depth','review',[rail['id'].removeprefix('rail-')],detail='Subsurface rail is separated from street-level tracks. Depth and tunnel clearance are unverified.')
        self.stats["rails"]=len(self.obs.get('rails',[]))
    def links(self):
        traffic=self.report('transit_conflicts')
        equal(traffic['label'],self.label,'transit label')
        equal(traffic['source']['osm']['sha256'],self.hash,'transit OSM')
        for file in ('contract','source','metadata','network'):
            equal(traffic['source'][file+'_sha256'],sha(self.folder/(file+'.json')),file)
        equal(traffic['source']['reference_sha256'],sha(self.ref),'OSM reference')
        self.stats["transit"]=traffic['coverage']
        for f in traffic['findings']:
            ev=f['evidence'];stop=ev.get('stop',{})
            xz=ev.get('xz',stop.get('xz'))
            pos=np.array(xz)-self.origin if xz else None
            refs=[stop["id"]]if stop.get('id') else []
            self.emit(f['code'],'conflict' if f['severity']=='high'else 'review',
                      f['way_ids'],f['node_ids'],f['relation_ids'],refs,
                      detail=f['detail'],reason=f['reason'],pos=pos,
                      data=dict(ev,lanes=f['lane_ids'],turns=f['turn_ids']))
        geometry=self.report('transition_conflicts')
        equal(geometry['osm_sha256'],self.hash,'turn OSM')
        equal(geometry['label'],self.label,'transition label')
        self.stats['transitions']=geometry['coverage']
        self.verified=geometry['verified_examples']
        for f in geometry['flags']:
            detail=f['detail']
            pos=np.asarray(detail['reference_xy'])*[1,-1] if detail.get('reference_xy')else None
            info=f"The built junction is {detail['joint_offset_m']:.1f} m from the OSM change in lane layout." if 'joint_offset_m'in detail else ''
            self.emit(f['kind'],'review',f['osm_way_ids'],f['osm_node_ids'],detail=info,reason=f['reason'],pos=pos,data=detail)
        controls=self.report('control_conflicts')
        equal(controls['export'],self.label,'controls label')
        equal(controls['inventory_sha256'],sha(self.record),'controls inventory')
        self.stats['signals']={k:controls[k]for k in ('signalized_junctions','junctions_with_osm_signals')}
        for f in controls['flags']:
            ev=f['evidence']; typ=f['kind']
            summary=f"{len(f['sign_ids'])} dated signs coincide with a signalized junction. Each inventory record stays available for inspection."
            if typ=='opposing_oneway_shared_phase':summary=f"{len(ev['conflicting_arc_pairs'])} pairs of crossing vehicle movements share a phase."
            self.emit(typ,'conflict' if typ=='opposing_oneway_shared_phase' else 'review',
                    f['osm_way_ids'],f['osm_node_ids'],refs=f['sign_ids'],extra=f['junction_id'],
                    detail=summary,pos=np.asarray(f['center_xz'])-self.origin,data=f)
        for f in controls['unmatched_signalized_junctions']:
            self.emit('signal_unmatched','review',f['osm_way_ids'],extra=f['junction_id'],
                   detail='No corresponding OSM signal node was found within the search distance.',
                   pos=np.asarray(f['center_xz'])-self.origin,data=f)
    def pedestrian(self):
        rows=self.report('walk_coverage')
        support={}
        supplement=LOG/'walk_support'/(self.label+'.json')
        if supplement.is_file():
            study=read(supplement)
            equal((study['label'],study['schema'],study['review_only']),(self.label,1,True),'walk evidence')
            for finding in study['results']:
                if finding['place']!=self.name:continue
                for name,source_hash in finding['inputs_sha256'].items():
                    inp=(ROOT/name).resolve()
                    if not inp.is_relative_to(ROOT):raise ValueError("Walk evidence outside sandbox")
                    equal(sha(inp),source_hash,'walk evidence '+name)
                equal(finding['inputs_sha256'][str((self.folder/'street.glb').relative_to(ROOT))],self.revision,'walk mesh')
                if finding['osm_id']in support:raise ValueError('Ambiguous walk evidence')
                support[finding['osm_id']]=finding
            if support:self.audit['walk_support']=sha(supplement)
        for a in rows:
            if a['status']!='folded' or not a['missing']:continue
            start,end=a['missing'][0]
            if end-start<1.5:continue
            path=sp.LineString(a["points"])
            point=path.interpolate((start+end)/2)
            message=f"{end-start:.1f} m of the mapped centerline is away from the exported paving."
            proof={k:v for k,v in a.items()if k!='points'}
            study=support.get(str(a['id']))
            if study:
                equal(study['raw_flag'],a,'walk span')
                proof['support']=study
                if study['status']=='offset_supported':
                    width=study['evidence']['min_clear_width_m']
                    message+=f" A continuous route beside it measures at least {math.floor(width*100)/100:.2f} m wide in the model. Its real alignment still needs review."
                else:message+=" A continuous nearby route could not be confirmed."
            else:message+=" An offset sidewalk may still serve it."
            self.emit("folded_path","review",[a['id']],pos=[point.x,-point.y],detail=message,data=proof)
        arrivals=self.report('public_access')
        arrival=next(batch for batch in arrivals if batch['radius']==.35)
        full=next(batch for batch in arrivals if batch['radius']==.6095)
        self.stats["connected_wide"]=len(full['records'])-len(full['isolated'])
        evidence=LOG/'entrance_review'/(self.label+'.json')
        review={}
        if evidence.is_file():
            doc=read(evidence)
            equal((doc['label'],doc['schema'],doc['review_only'],doc['radii_m']),(self.label,1,True,[.35,.6095]),'entrance review version')
            equal(doc["osm_source"]["sha256"],self.hash,"entrance source")
            for name,digest in doc["inputs_sha256"][self.name].items():
                source=(ROOT/name).resolve()
                if not source.is_relative_to(ROOT):raise ValueError('Unsupported input')
                equal(sha(source),digest,'entrance study '+name)
            self.audit['entrance_review']=sha(evidence)
            for g in doc['groups']:
                if g['place']==self.name:
                    if g['component'] in review:raise ValueError("Duplicate entrance group")
                    review[g['component']]=g
            def points(rows):
                return sorted((r['id'],r['kind'],r['end'])for r in rows)
            equal(points([a for item in review.values() for a in item['approaches']]),points(arrival['isolated']),'small-diameter access')
            equal(points([a for item in review.values() for a in item['approaches']]),points(full['isolated']),'full-width access')
        self.stats["connections"]=len(arrival['records'])
        self.stats["connected"]=len(arrival['records'])-len(arrival['isolated'])
        groups=defaultdict(list)
        for v in arrival['isolated']:groups[v['component']].append(v)
        for targets in groups.values():
            p=targets[0]['end']
            m=len(targets)
            info={'radius_m':arrival['radius'],'approaches':targets}
            message=(f'{m} approaches share' if m>1 else 'One approach has')+' paving with no confirmed public curb connection.'
            group=review.get(targets[0]['component'])
            if group:
                equal(points(targets),points(group['approaches']),'entrance group')
                info['inspection']=group
                message=group['summary']
                conflicts=[s for r in group['approaches'] for s in r['osm_outline_overlap_m'].values()]
                if conflicts:
                    message+=f" The approach crosses a different OSM footprint for up to {max(conflicts):.2f} m. Compare the outlines before changing the path."
            self.emit('outlying_entry','review',refs=[r['id']for r in targets],pos=[p[0],-p[1]],
                # One footprint can have distinct rear and side approaches.
                extra=canonical(sorted([planar(t['end'])for t in targets])),
                detail=message,data=info)
    def close_turn(self):
        policy=LOG/f'bus-proof-{self.label}.json'
        if not policy.is_file():return
        pick=read(policy);equal(pick['label'],self.label,'vehicle street set')
        route=LOG/f'route-crosscheck-playback-{pick["series"]}-{self.label}-{int(self.name.rsplit("_",1)[1]):02}.json'
        if not route.is_file():return
        equal(sha(route),pick['sha256'],'vehicle proof')
        check=read(route);equal(check['site'],self.name,'vehicle site')
        equal(check['street_sha256'],self.revision,'vehicle pavement')
        closest=check['body']['low_body'];gap=closest['clearance_m']
        if gap<.05:
            pos=check['poses'][closest['nearest_interval']]['rear_axle_xyz']
            self.emit('close_turn','review',refs=[check['vehicle']['sha256'][:16]],pos=[pos[0],-pos[1]],
                detail=f"The lower body passes within {100*gap:.1f} cm of the modeled curb. The review threshold is 5 cm.",
                data={'vehicle':check['vehicle'],'tested_clearance':check['body'],'proof':pick['sha256']})
    def compile(self):
        self.assess()
        self.lane_receipts()
        self.links()
        self.pedestrian()
        self.close_turn()
        return dict(site=self.name,label=self.label,radius=self.radius,mesh=self.revision,osm=self.hash,inventory=sha(self.record),
                    sources=self.audit,stats=self.stats,context=self.context,verified=self.verified,
                    issues=sorted(self.issues.values(),key=order))
def order(row):
    return ({'conflict':0,'review':1,'estimate':2}[row['severity']],
            {'core':0,'context':1,'unlocated':2}[row['area']],
            row.get('distance',1e10),row['site'],row['id'])
def collect(label,rec,gallery=False):
    path=ROOT/'check'/label
    dest=LOG/'review'/label
    import dated_evidence
    files=sorted((ROOT/'records/research').glob('*.dated.json'))
    for p in files:
        witness=p.with_name(p.name.removesuffix('.dated.json')+'.measurements.json')
        equal(sha(witness),read(p)['research_sha256'],'dated research')
    dated=dated_evidence.load_index(files)
    rows=[];index={};public=GALLERY/'review'
    if gallery:
        walks=json.loads((GALLERY/'streets.js').read_text().split('=',1)[1].strip().rstrip(';'))
        places={x['id']:x['name'] for x in walks}
        equal(sorted(places),[p.name for p in sorted(path.glob('place_??'))],'gallery sites')
    for folder in sorted(path.glob('place_??')):
        tile=Tile(folder,label,rec)
        d=tile.compile();site=d["site"]
        for i,row in enumerate(d["issues"]):
            linked=dated_evidence.enrich(row,tile.raw,tile.hash,dated)
            if 'dated_evidence' in linked:
                linked['version']=digest([linked['version'],linked['dated_evidence']])[:24]
                d['issues'][i]=linked
        if gallery:
            active=read(GALLERY/'patches'/site/'manifest.json')
            equal(active['source_sha256']['street.glb'],d['mesh'],'staged mesh')
            plan=json.loads((GALLERY/'plans'/(site+'.js')).read_text().split('=',1)[1].strip().rstrip(';'))
            equal(plan['mesh'],d['mesh'],'map mesh')
        safe(dest/(site+'.json'),d)
        rows.extend(d['issues'])
        index[site]=dict(name=places.get(site,site)if gallery else site,stats=d['stats'],mesh=d['mesh'],osm=d['osm'])
        print(site,d['stats']['ways'],'ways',len(d['issues']),'flags',Counter(v['severity']for v in d['issues']),flush=True)
    if not rows and not index:raise ValueError('No tiles')
    ids_seen=defaultdict(set)
    for row in rows:ids_seen[row['id']].add(row['site'])
    # Retain every tile occurrence, but export one research ticket per physical identity.
    occurrences={};unique=[]
    for row in sorted(rows,key=order):
        if row['id'] in occurrences:continue
        occurrences[row['id']]=sorted(ids_seen[row['id']])
        unique.append(row)
    output=dict(version=1,attribution='© OpenStreetMap contributors · ODbL 1.0',label=label,sites=index,counts=meta(unique),
                issues=unique,occurrences=occurrences)
    safe(dest/'queue.json',output)
    if gallery:
        for site in index:
            d=read(dest/(site+'.json'))
            safe(public/(site+'.js'),d,'window.reviewTiles.'+site+'=')
        lite=[{k:v for k,v in f.items()if k not in ('evidence','dated_evidence','reason','detail')} for f in unique]
        safe(public/'index.js',dict(output,issues=lite),'window.streetReview=')
    print('Total',len(rows),'occurrences',len(unique),'unique',output['counts']['severity'])
if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('label')
    ap.add_argument('--records')
    ap.add_argument('--publish',action='store_true')
    opts=ap.parse_args()
    for k in (opts.label,opts.records or opts.label):
        if re.fullmatch(r'[A-Za-z0-9_-]+',k)is None:ap.error("Use a local batch name")
    collect(opts.label,opts.records or opts.label,opts.publish)
