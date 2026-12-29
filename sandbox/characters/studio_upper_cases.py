# SPDX-License-Identifier: Apache-2.0
"""Synthetic regression for the two fitted casts. Run this file directly."""
import math

from studio_group_check import _check_cast, _cuts_passed
from studio_upper_checks import _compare


ACTIONS = (("WarmGreet", 22, 99, 1), ("BriefNod", 51, 110, 0),
           ("WarmGreet", 85, 202, 3), ("BriefNod", 159, 242, 2))
Q = [0., 0., 0., 1.]
ZERO = [0., 0., 0.]


def turn(deg, axis=0):
    a = math.radians(deg) / 2
    q = [0., 0., 0., math.cos(a)]
    q[axis] = math.sin(a)
    return q


def fixture(acted):
    routes = [dict(id=f"actor-{i+1}", performance=dict(citizen_key=i+10),
                   heading=90., pace=1.3) for i in range(5)]
    for r, (kind, a, b, target) in zip(routes, ACTIONS):
        r["cue"] = dict(kind=kind if acted else "None", begin=a, end=b, target=target)
    spec = dict(live_motion=True, studio_poses_only=True,
                studio_group=dict(routes=routes, biomechanics=True, player_slot=4))
    names = [f"J{j}" for j in range(55)]
    names[0], names[5], names[31] = "Hips", "Head", "RightHand"
    names[10], names[29], names[30] = "LeftArm", "RightArm", "RightForeArm"
    names[47:] = [s+j for s in ("Left", "Right") for j in ("UpLeg","Leg","Foot","ToeBase")]
    record = dict(hz=60, models=list(range(5)), fit="f"*64, manifest="a"*64,
                  names=names, parents=[None,0,1,2,3,4]+[0]*49, frames=[])
    for t in range(361):
        people = []
        record["frames"].append(dict(tick=t, people=people))
        for i, r in enumerate(routes):
            soles = {lod:dict(touching=[[[1, ZERO]], []], low_m=[0., .05])
                     for lod in ("lod0", "lod1")}
            p = dict(id=r["id"], key=i+10, model=i, bind_sha256=str(i)*64, origin=ZERO,
                     heading=90., speed=1.3, phase=t%60/60, rotation=Q, position_scale=Q,
                     xyz=[ZERO]*55, local_xyzw=[Q]*55, soles=soles)
            p["xyz"][10], p["xyz"][29] = [0.,.18,-.36], [0.,.18,0.]
            people.append(p)
            if i == 4:
                match = dict(clip="walk", sha256="c"*64, db_frame=t, mirrored=t>=180)
                p.update(player=dict(matched=match, regime="Walk", controller="hero_locomotion"),
                         walk_transfer="player")
                continue
            p.update(telemetry={}, weight=1., idle=0, walk_anim=t%60, gait={}, recovery=None,
                     walk_transfer=None)
            kind, a, b, target = ACTIONS[i]
            u = max(0., min(1., (t-a)/12, (b-t)/12))
            w = u*u*(3.-2.*u)
            p["scripted_reaction"] = dict(kind=r["cue"]["kind"] if a<=t<=b else "None",
                weight=w, partner=target if w else None, target_tick=t-1 if w else None,
                target=ZERO if w else None)
            if acted and w:
                if kind == "WarmGreet":
                    p["xyz"][31] = [0., .25*w, -.05*w*math.sin(.2*t)]
                else:
                    p["local_xyzw"][5] = turn(4*w*math.sin(math.pi*(t-a)/(b-a)))
    return spec, record


def main():
    a, base = fixture(False)
    b, acted = fixture(True)
    routes = b["studio_group"]["routes"]
    def compare():
        return _compare(base, acted, routes)
    def row(t, i=0, record=acted):
        return record["frames"][t]["people"][i]
    def cast():
        return all(_cuts_passed(_check_cast(s, r)) for s,r in ((a,base),(b,acted)))
    assert cast()
    result = compare()
    assert len(result)==5 and all(x["matched_lower"]==361 for x in result.values())
    assert [v["reaction"] for v in result.values()]==[x[0] for x in ACTIONS]+["None"]
    for i,(kind,a0,b0,_) in enumerate(ACTIONS):
        track = result[routes[i]["id"]]
        common = track["common_reversal"]
        assert a0 < common["before"] <= common["tick"]-4
        assert common["tick"]+4 <= common["after"] < b0
        if kind == "WarmGreet":
            assert track["shoulder_sweep"]["mm"] >= common["value"] > 20.
        else:
            assert track["acted_dip"]["degrees"] >= common["value"] > 2.
    gaps = []
    rejected = screened = 0
    def attack(label, *changes):
        nonlocal rejected, screened
        # Assign whole values, never modify aliases inside a shared vector.
        saved = [(obj, k, obj[k]) for obj,k,_ in changes]
        try:
            for obj,k,v in changes:
                obj[k] = v
            try:
                compare()
            except (KeyError, IndexError, ValueError, TypeError, AssertionError):
                rejected += 1
                return
            try:
                assert cast()
            except (KeyError, IndexError, ValueError, TypeError, AssertionError):
                screened += 1
                print("cast rejects only:", label)
                return
            gaps.append(label)
            print("ACCEPTED:", label)
        finally:
            for obj,k,v in reversed(saved):
                obj[k] = v
    attack("wrong Hz", (acted,"hz",30))
    attack("dropped tick", (acted,"frames",acted["frames"][:-1]))
    attack("repeated tick", (acted["frames"][240],"tick",239))
    attack("cast reorder", (row(200),"id","actor-2"))
    attack("phase", (row(100),"phase",.75))
    attack("altered hips", (row(32)["xyz"],0,[.001,0.,0.]))
    attack("altered knee", (row(360,3)["xyz"],52,[.001,0.,0.]))
    attack("altered toe rotation", (row(0,1)["local_xyzw"],50,turn(.01)))
    attack("truncated leg array", (row(29),"xyz",row(29)["xyz"][:-1]))
    attack("player changed", (row(180,4)["xyz"],49,[0.,.001,0.]))
    attack("player match changed", (row(181,4)["player"]["matched"],"db_frame",181.1))
    for lod in ("lod0","lod1"):
        attack("shifted contact "+lod, (row(3)["soles"][lod],"touching",[[[1,[.001,0.,0.]]],[]]))
        attack("missing resident support "+lod, *((row(3,0,r)["soles"][lod],"touching",[[],[]])
                                                  for r in (base,acted)))
    attack("inactive scripted input", (row(34)["scripted_reaction"],"kind","None"))
    attack("missing Player provenance", *((row(56,4,r),"player",None) for r in (base,acted)))
    for i, (kind, a0, b0, _) in enumerate(ACTIONS[:2]):
        field,j,zero = ("xyz",31,ZERO) if i==0 else ("local_xyzw",5,Q)
        def replace(make):
            return [(row(t,i)[field],j,make(t)) for t in range(a0,b0+1)]
        attack("absent "+kind,*replace(lambda t: zero))
        if i:
            attack("antipodal identity",*replace(lambda t:[0.,0.,0.,-1.]))
        attack("out of window only "+kind,*replace(lambda t: zero),
               (row(b0+10,i)[field],j,[0.,.3,0.] if not i else turn(5)))
        attack("zero-weight endpoint only "+kind,*replace(lambda t:
               ([0.,.3,0.] if not i else turn(5)) if t==a0 else zero))
        # Direction, a reversal of the elevated wrist and a real skull dip all matter.
        attack("head yaw only" if i else "hand lowered only", *replace(lambda t:
               turn(4*math.sin(math.pi*(t-a0)/(b0-a0)),1) if i else
               [0.,-.25*math.sin(math.pi*(t-a0)/(b0-a0)),0.]))
        if i:
            attack("cancelled neck nod", *((row(t,i)["local_xyzw"],4,
                                           [-x for x in row(t,i)["local_xyzw"][5][:3]] +
                                           [row(t,i)["local_xyzw"][5][3]])
                                          for t in range(a0,b0+1)))
            y, r = math.radians(18), math.radians(4)
            a1, b1 = math.sin(y), math.cos(y)
            a2, b2 = math.sin(r), math.cos(r)
            attack("combined yaw and roll", *replace(lambda t:[a1*a2, a1*b2, b1*a2, b1*b2]))
            attack("no recovery", *replace(lambda t:turn(5*(t-a0)/(b0-a0))))
        else:
            attack("reach only", *replace(lambda t:[.4,.32,0.]))
            attack("raising before cue", (row(a0-1)["xyz"],31,[.12,.3,0.]))
            attack("no hand reversal", *replace(lambda t:[0.,.26,.001*t]))
            attack("sweep below elbow", *((row(t)["xyz"],30,[0.,.36,0.])
                                           for t in range(a0,b0+1)))
    attack("elbow moves under a still wrist",
           *((row(t)["xyz"],31,[.13,.32,0.]) for t in range(22,100)),
           *((row(t)["xyz"],30,[.08,.12,.04*math.sin(t*.2)]) for t in range(22,100)))
    # A rigid raised arm follows the chest through seven degrees of yaw.
    # This reverses in both route projections, but never across the chest.
    swivel = []
    for t in range(23,99):
        angle = math.radians(7.) * math.cos(2*math.pi*(t-60)/54.)
        c, s = math.cos(angle), math.sin(angle)
        xyz = row(t)["xyz"]
        swivel.extend(((xyz,10,[-.36*s,.18,-.36*c]),
                       (xyz,30,[.18*c,.10,-.18*s]),
                       (xyz,31,[.36*c,.30,-.36*s])))
    attack("fixed arm follows turning chest", *swivel)
    attack("missing shoulder axis", (row(44)["xyz"],10,row(44)["xyz"][29]))
    attack("only the control looks up",
           *((row(t,1)["local_xyzw"],5,Q) for t in range(52,110)),
           *((row(t,1,base)["local_xyzw"],5,turn(-4*math.sin(math.pi*(t-51)/59)**2))
             for t in range(52,110)))
    # The elbow moves twice as far as the wrist, in the same direction.
    # Their individual projections both reverse but always in opposition.
    attack("opposed reversals", *((row(t)["xyz"],30,[0.,0.,2*row(t)["xyz"][31][2]])
                                  for t in range(23,99)))
    attack("nonfinite wave", (row(44)["xyz"],31,[math.inf,0.,0.]))
    attack("matched null knee", *((row(43,1,r)["xyz"],48,None) for r in (base,acted)))
    attack("matched empty leg rotation", *((row(43,2,r)["local_xyzw"],51,[]) for r in (base,acted)))
    attack("matched missing Player local pose", *((row(43,4,r),"local_xyzw",[]) for r in (base,acted)))
    attack("matched missing Player tread", *((row(43,4,r),"soles",{}) for r in (base,acted)))
    attack("matched empty Player support", *((row(43,4,r)["soles"]["lod1"],"touching",[[],[]])
                                               for r in (base,acted)))
    attack("matched malformed support", *((row(43,2,r)["soles"]["lod0"],"touching",[[None],[]])
                                            for r in (base,acted)))
    attack("matched null phase", *((row(43,2,r),"phase",None) for r in (base,acted)))
    print("valid pair accepted;", rejected, "rejected;", screened, "by cast only;", len(gaps), "gaps")
    return int(bool(gaps))


if __name__ == "__main__":
    raise SystemExit(main())
