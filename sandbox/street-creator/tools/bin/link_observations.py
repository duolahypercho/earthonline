"""Join evidence for embedded service ways and verified lane-count disputes."""
from pathlib import Path
import argparse, json, shutil, hashlib, tempfile
from stage_walks import BOX, save

def read(p): return json.loads(p.read_bytes())
def digest(p): return hashlib.file_digest(p.open("rb"),"sha256").hexdigest()
def one_dir(root,k):
    if not k or Path(k).name != k or k in ('.','..'): raise ValueError(k)
    return root/k

def create(source,label,target,fixtures):
    old=one_dir(BOX/"records",source)
    output=one_dir(BOX/"records",target)
    if output.exists(): raise FileExistsError(output)
    pin=next(x for x in read(BOX/'records/sources.json')if x['source']=='osm/SanFrancisco.osm.gz')
    changes=[]
    with tempfile.TemporaryDirectory(dir=output.parent)as tmp:
        dest=Path(tmp)/"records"
        shutil.copytree(old,dest)
        for folder in sorted(one_dir(BOX/"check",label).glob("place_*")):
            site=folder.name
            original=old/(site+'.json')
            recorded=read(folder/'record_hashes.json')
            assert all(Path(k).name==k and digest(old/k)==v for k,v in recorded.items())
            item=read(original)
            way_map={w['id']:w for w in read(folder/'source.json')['ways']}
            extract=BOX/'logs'/('reference_nodes_'+site.rsplit('_',1)[1]+'.json')
            raw=read(extract)
            assert raw['sha256']==pin['sha256']
            survey={w['id']:w for w in raw['ways']}
            edits={}
            aisles=original.with_suffix(".aisles.json")
            if aisles.is_file():
                extra=read(aisles)
                assert extra['osm_sha256']==pin['sha256'] and extra['extract_sha256']==digest(extract)
                for aisle in extra["aisles"]:
                    key=aisle["way_id"]
                    path=survey[key]
                    assert list(map(str,aisle["node_ids"]))==path["refs"] and path["xy"]==aisle["raw_xy"]
                    assert path["tags"]==aisle["tags"] and way_map[key]["points"]==aisle["points"]
                    for edge in ["from","to"]:
                        assert item["ways"][aisle[edge+"_way"]]==aisle[edge+"_tags"]
                    if key in item["ways"]:
                        assert item["ways"][key]==path["tags"]
                    else:edits[key]=path["tags"]
            if edits:
                item["ways"].update(edits)
                target_file=dest/original.name
                target_file.write_text(json.dumps(item,sort_keys=True,separators=(',',':'),ensure_ascii=False,allow_nan=False)+'\n')
                for k,v in read(original).items():
                    if k!='ways':assert v==read(target_file)[k],k
                assert not any(original.with_suffix(x).exists() for x in ['.stop_controls.json','.osm_turns.json','.service_turns.json'])
                halo=original.with_suffix('.halo_supports.json')
                if halo.exists():
                    extra=read(halo)
                    assert extra["inventory_sha256"]==digest(original)
                    extra["inventory_sha256"]=digest(target_file)
                    (dest/halo.name).write_text(json.dumps(extra,sort_keys=True,separators=(',',':'))+'\n')
                changes.append(dict(site=site,ways=sorted(edits),sample=digest(extract),source=digest(original),result=digest(target_file)))
            if fixtures:
                test=fixtures/(site+".lane_counts.json")
                if not test.is_file():continue
                for key,case in read(test).items():
                    obs=survey[key]
                    assert case["tags"]==obs['tags']==item["ways"][key]
                    assert list(map(str,case["osm_nodes"]))==[obs["refs"][0],obs["refs"][-1]]
                    assert way_map[key]['id']==case["legacy"]["id"]
                changes.append(dict(site=site,ways=sorted(read(test)),sample=digest(extract),input=test.name,sha256=digest(test)))
                shutil.copy2(test,dest/test.name)
        if not changes: raise ValueError("No matching records")
        dest.rename(output)
        save(BOX/'logs'/(target+'-links.json'),(json.dumps(changes,indent=2)+'\n').encode())
        for f in changes:print(f['site'],f['ways'],f.get('input','full embedded way'))
if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument('source');p.add_argument('label');p.add_argument('target')
    p.add_argument('--counts',type=Path)
    opt=p.parse_args();create(opt.source,opt.label,opt.target,opt.counts)
