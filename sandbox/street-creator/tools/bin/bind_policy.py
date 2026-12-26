"""Validate and attach source-backed OSM turn policies at export time."""
from pathlib import Path
import argparse,hashlib,json,shutil
def read(path):return json.loads(path.read_bytes())
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def validate(root,path,name):
    d=read(path)
    base=root/'check'/d['label']/name
    if not base.resolve().is_relative_to((root/'check').resolve()):raise ValueError('Unexpected check path')
    if d['site']!=name or d['osm'] not in read(root/'records/sources.json'):raise ValueError('Unknown survey')
    for item in ('contract','source','network'):
        if sha(base/(item+'.json'))!=d[item+'_sha256']:raise ValueError('Stale baseline '+item)
    raw=read(root/'logs/transit_conflicts'/d['label']/(name+'.json'))
    if raw['source']['osm']!=d['osm']:raise ValueError('Source records disagree')
    policy=root/'logs/turn_policy'/d['label']/path.name.replace('.osm_turns','')
    if sha(path)!=sha(policy):raise ValueError('Turn policy changed')
    for item in d['entries']:
        if item['status']!='apply':continue
        if len(item['members'])!=3 or set(item['tags'])-{'type','restriction','implicit','source','source:restriction'}:
            raise ValueError('Not a simple turn policy')
        lookup=[r for r in raw['restrictions'] if str(r['relation_id'])==str(item['relation_id'])]
        # The transit index retains only operational tags, omitting e.g. implicit=yes.
        required={key:item["tags"][key]for key in ("type","restriction")}
        if (len(lookup)!=1 or lookup[0].get("bus_status")!="active" or lookup[0]['tags']!=required
                or not all(lookup[0][k]==item[k] for k in ('stamp','way_ids','node_ids'))):
            raise ValueError('Unverified relation')
def attach(root,source,dest,label):
    src=root/'records'/source;out=root/'records'/dest
    assert src!=out and not out.exists()
    shutil.copytree(src,out)
    for f in sorted((root/'logs/turn_policy'/label).glob('place_??.json')):
        if not any(r['status']=='apply'for r in read(f)['entries']):continue
        p=out/(f.stem+'.osm_turns.json')
        shutil.copyfile(f,p)
        validate(root,p,f.stem)
        print(p.name,sha(p)[:12])
if __name__=='__main__':
    a=argparse.ArgumentParser()
    for key in ('source','destination','policy'):a.add_argument(key)
    x=a.parse_args()
    attach(Path(__file__).resolve().parents[1],x.source,x.destination,x.policy)
