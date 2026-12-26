"""Bind a measured bus route to the audited road, not a directory nickname."""
from pathlib import Path
import json,hashlib,re
from route_crosscheck_station_treads import contact,root

LOG=root/'logs'
REVIEW=LOG/'path_audit'
TRACE=REVIEW/'bus-shift-padBound-03.json'
def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def station_for(key,label):
    if key=="fit10":return "branch"
    if key!="centerLock":return label
    path=LOG/f"route-crosscheck-station-{key}-{label}-03.json"
    return label if path.is_file() else "safeWalk"

def solve(label):
    # Preserve the measured source file byte for byte. Re-run contact and
    # overhead on each export, even if two snapshots have identical meshes.
    assert re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_-]*',label)
    ref=json.loads(TRACE.read_bytes())
    source=REVIEW/ref['motion']
    assert source.parent==REVIEW and digest(source)==ref['motion_sha256']
    old=LOG/'route-crosscheck-station-centerLock-safeWalk-03.json'
    assert digest(old)==ref['original_sha256']
    initial=json.loads(old.read_bytes())
    trace=json.loads(source.read_bytes())
    base=root/trace['road']
    current=root/'check'/label/'place_03'
    assert digest(current/'street.glb')==ref["street_sha256"]
    for name in ("street.glb","props.json","contract.json","horizon.glb","source.json"):
        assert digest(base/name)==digest(current/name),name
    assert len(trace['rear_axles'])==len(trace['headings'])==435
    assert trace['robot']==initial['robot']
    for key in ('rear_axles','headings'):
        for i in (0,96,218,434):
            assert trace[key][i]==initial[key][i]
    dense=ref['continuous']
    assert dense['samples']==3473 and dense['peak_steering_deg']<45
    for sweep in (dense['sweep'], trace['sweep']):
        assert set(sweep)=={'body','low_body','outer_wheels'}
        for result in sweep.values():
            assert result['outside_m2']==0 and result['clearance_m']>0
    target=LOG/f"route-crosscheck-station-centerLock-{label}-03.json"
    with target.open('xb') as out:out.write(source.read_bytes())
    assert digest(target)==ref['motion_sha256']
    contact(label,"centerLock",source_label=label)
    samples=json.loads((LOG/f'route-crosscheck-contacts-centerLock-{label}-03.json').read_bytes())
    assert samples['source']==target.name
    assert max(map(max,samples["gaps_m"]))<=.012
    assert samples['ground_contacts']==json.loads((REVIEW/('route-crosscheck-contacts-rightFit-'+base.parent.name+'-03.json')).read_bytes())['ground_contacts']
    print("PASS",target.name,"measured and independently traced")

if __name__=="__main__":
    import sys
    solve(sys.argv[1])
