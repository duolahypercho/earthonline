"""Play the patch's exported lane and crossing schedules on the walk clock."""
import json
import math


def dist(a,b):
    return math.hypot(a[0]-b[0],a[2]-b[2])


def schedule(exp, props, camera):
    signals = [p for p in props["props"] if "head_offset_xyz" in p]
    if not signals:
        return {}
    contract = json.loads((exp/"contract.json").read_bytes())
    plans = {p["junction_id"]: p for p in contract["signal_plans"]}
    arcs = {a["id"]: a for a in contract["traffic_graph"]["turn_arcs"]}
    x,_,z = json.loads((exp/"metadata.json").read_bytes())["origin_game_xyz"]
    events = camera["walk_events_s"]
    t0,t1 = (events[k] for k in ("crosswalk_start_s","crosswalk_end_s"))
    mid = camera["frames"][round((t0+t1)*camera["fps"]*.5)]["foot_xyz"]
    pivot = [x + mid[0], 0., z - mid[1]]
    crossing = {}
    for junction, plan in plans.items():
        offset = 0.
        options = []
        for ph in plan["phases"]:
            ph["start"] = offset
            offset += ph["green_s"] + ph["yellow_s"] + ph["all_red_s"]
            for d in ph["ped_heads"]:
                center = [(a+b)/2 for a,b in zip(*d["ends_3d"])]
                options.append((dist(pivot,center), ph["start"],d))
        plan["offset"] = 0.
        if options:
            delta, start, timing = min(options,key=lambda q:q[0])
            if delta < 2 and timing["walk_s"]+timing["fdw_s"] >= t1-t0:
                # Set only the initial clock. Leave phase lengths and walking speed intact.
                lead = min(1.0, .5*(timing["walk_s"]+timing["fdw_s"]-(t1-t0)))
                plan["offset"] = start - t0 + lead
                crossing = dict(junction=junction,crosswalk_id=timing["crosswalk_id"],
                                start_s=t0-lead,end_s=t0-lead+timing["walk_s"]+timing["fdw_s"],
                                walk_in_s=t0,walk_out_s=t1,center_error_m=round(delta,3))
    for p in signals:
        h = contract["signal_heads"][int(p["id"].split("_")[-1])]
        plan = plans[h["junction_id"]]
        p["junction"] = h["junction_id"]
        assert p["subtype"] == h["kind"]
        pedestrian = h["kind"]=="PedCountdown"
        active = {}
        if pedestrian:
            # Match the original, pre-snap pole to the crossing it faces.
            candidates = []
            heading = (math.sin(h["face_yaw_rad"]),math.cos(h["face_yaw_rad"]))
            for ph in plan["phases"]:
                for walk in ph["ped_heads"]:
                    a,b = walk["ends_3d"]
                    along = ((b[0]-a[0])*heading[0]+(b[2]-a[2])*heading[1])/max(.01,dist(a,b))
                    gap = min(dist(h["pole_pos_3d"],e) for e in (a,b))
                    if abs(along)>.88 and gap < 6.:
                        candidates.append((gap,walk["crosswalk_id"]))
            # New packets identify both poles by their original band ID.
            # A close parallel refuge must not borrow its neighbour's clock.
            if "crosswalk_id" in p or candidates:
                if "crosswalk_id" not in p:
                    p["crosswalk_id"] = min(candidates)[1]
                for ph in plan["phases"]:
                    for walk in ph["ped_heads"]:
                        if walk["crosswalk_id"]==p["crosswalk_id"]:
                            active[ph["id"]]=walk
        else:
            for ph in plan["phases"]:
                def governs(keys):
                    return any(k in arcs and arcs[k]["from_lane_id"] in h["lane_ids"] for k in keys)
                left = governs(ph["protected_turns"])
                through = governs([k for k in ph["vehicle_movements"]+ph["permissive_turns"] if k not in ph["protected_turns"]])
                if through or (not left and ph["id"] in h["phase_ids"]):
                    active[ph["id"]]="green"
                if h["kind"]=="ProtectedArrow4" and left:
                    active[ph["id"]]="green_arrow" if through else "arrow"
        changes = []
        for frame,row in enumerate(camera["frames"],1):
            local = (row["t_s"] + plan["offset"]) % plan["cycle_s"]
            phase = next(q for q in reversed(plan["phases"]) if q["start"]<=local)
            age = local - phase["start"]
            action = active.get(phase["id"])
            state = "red"
            if action and pedestrian:
                left = action["walk_s"] + action["fdw_s"] - age
                if age < action["walk_s"]:
                    state = "walk"
                elif left > 0:
                    state = "clear:%d" % math.ceil(left)
            elif action:
                if age < phase["green_s"]:
                    state = action
                elif age < phase["green_s"] + phase["yellow_s"]:
                    state = "amber_arrow" if action=="arrow" else "amber"
            if not changes or state != changes[-1][1]:
                changes.append([frame,state])
        p["states"] = changes
    return {"selected_crossing":crossing,"heads":[{k:p[k] for k in ("id","subtype","junction","states","crosswalk_id") if k in p} for p in signals]}
