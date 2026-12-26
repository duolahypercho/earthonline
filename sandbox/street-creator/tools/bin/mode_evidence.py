"""Check the evidence links before admitting a lane-specific control."""
import hashlib
import json

def _sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def _json_hash(value, ascii_only):
    data=json.dumps(value, sort_keys=True, separators=(',',':'), ensure_ascii=ascii_only)
    return hashlib.sha256(data.encode()).hexdigest()

def check_evidence(root,observations,stops,service):
    if stops.is_file():
        controls=json.loads(stops.read_bytes())
        if controls['site'] not in (observations.stem, int(observations.stem.rsplit('_',1)[-1])) or controls['inventory_sha256']!=_sha(observations):
            raise ValueError('STOP evidence does not describe this exact inventory')
    if not service.is_file():return
    records=json.loads(observations.read_bytes())
    sources=json.loads((root/'records/sources.json').read_bytes())
    transit=json.loads(service.read_bytes())
    f=transit['feed']
    if not any(item['source'].split('/')[-1]==f['source'] and item['sha256']==f['sha256']
               for item in sources):
        raise ValueError('Unverified service feed')
    for t in transit['turns']:
        e=t['evidence']
        if (_json_hash(records['survey_signs'],False)!=e['survey_signs_sha256']
                or _json_hash(records['ways'],True)!=e['surveyed_ways_sha256']):
            raise ValueError('Turn was reviewed against a different way or sign inventory')
        proof=(root/e['swept_proof']).resolve()
        if proof.parent!=(root/'logs').resolve() or _sha(proof)!=e['swept_proof_sha256']:
            raise ValueError('Motion proof for this service has changed')
        sweep=json.loads(proof.read_bytes())
        run=sweep['linked_hypothesis']
        if (sweep['from_lane']!=t['from_lane_id'] or sweep['to_lane']!=t['to_lane_id']
                or sweep['station']!=t['rear_stations_m'] or sweep['handles']!=t['handles_m']
                or run['model']['outside_m2']!=0 or run['body']['outside_m2']!=0
                or run['model']['clearance_m']!=e['physical_hull_clearance_m']
                or run['peak_steer_deg']!=e['peak_steer_deg']
                or not run['tyres_m'] or any(run['tyres_m'])
                or len(run['positions'])<2 or len(run['positions'])!=len(run['directions'])):
            raise ValueError('Route evidence does not match the accepted physical bus path')
