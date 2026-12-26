"""Package independent bus station proofs into a playback-local motion sidecar."""
from pathlib import Path
import hashlib, json, sys
import numpy as np
from route_crosscheck_station import root


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def package(label,key):
    from route_crosscheck_station_source import station_for
    source_label=station_for(key,label)
    motion=root/f"logs/route-crosscheck-station-{key}-{source_label}-03.json"
    contact=root/f"logs/route-crosscheck-contacts-{key}-{label}-03.json"
    ceiling=root/f"logs/route-crosscheck-overhangs-{key}-{label}-03.json"
    vehicle,ground,upper=[json.loads(p.read_bytes()) for p in (motion,contact,ceiling)]
    assert ground["source"]==motion.name
    refs=ground["refs"]
    poses=[]
    for i,(xy,heading) in enumerate(zip(vehicle["rear_axles"],vehicle["headings"])):
        travel=ground["suspension_m"][i]
        gaps=ground["gaps_m"][i]
        tags=ground["ground_tags"][i]
        assert max(gaps)<=.012 and max(map(abs,travel))<=.075
        assert set(tags)<={"asphalt","gutter","junction_pad"}
        poses.append(dict(index=i,rear_axle_xyz=xy+[ground["rear_axle_z"][i]],heading_xy=heading,
                    grade_xy=ground["grade_xy"][i],steering_deg=ground["steer_deg"][i],
                    rear_roll_deg=ground["rear_roll_deg"][i],
                    axle_suspension_m={name.rsplit("_",1)[-1]:value for name,value in zip(refs,travel)},
                    tread_gap_m=dict(zip(refs,gaps)),ground_tags=dict(zip(refs,tags))))
    assert len(poses)==435 and min(row["margin_m"] for row in upper)>0
    old=json.loads((root/"logs/route-crosscheck-station-fit10-branch-03.json").read_bytes())
    for i in (96,218):
        assert poses[i]["rear_axle_xyz"][:2]==old["rear_axles"][i]
        assert poses[i]["heading_xy"]==old["headings"][i]
    report=dict(label=label,site="place_03",vehicle=vehicle["robot"],poses=poses,
                motion_file=motion.name,motion_sha256=digest(motion),contact_sha256=digest(contact),
                overhang_sha256=digest(ceiling),street_sha256=digest(root/"check"/label/"place_03"/"street.glb"),
                minimum_vertical_clearance_m=min(row["margin_m"] for row in upper),
                peak_steering_deg=max(abs(v["steering_deg"])for v in poses),body=vehicle["sweep"])
    path=root/f"logs/route-crosscheck-playback-{key}-{label}-03.json"
    path.write_text(json.dumps(report,separators=(",",":"),allow_nan=False)+"\n")
    print(path.name,digest(path),len(poses),"poses","first",poses[0]["rear_axle_xyz"],"last",poses[-1]["rear_axle_xyz"])


if __name__=="__main__":package(*sys.argv[1:])
