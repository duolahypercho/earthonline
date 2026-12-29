# SPDX-License-Identifier: Apache-2.0
"""Offline checks of the prop selector, clock, transforms and native receipt."""
import copy
import hashlib
import struct
import unittest

import studio_prop_story as props


def _fixture(request, tick, walk):
    cue = dict(kind=request, begin=5, end=11)
    kind = request if 5 <= tick <= 11 else "None"
    on = kind != "None"
    speed = 1.30 if walk else 0.
    mode = {"None":"control", "FilmPhone":"paired_filming", "CartPush":"rolling_cart",
            "CoffeeSip":"carry_only"}[request]
    p = dict(cue, requested_kind=request, kind=kind, active=on, mode=mode,
             phase=(tick-5)/6 if on else 0., held_prop="None", item=None,
             reaction="PauseInspectOrFilm" if kind == "FilmPhone" else "None")
    perf = dict(citizen_key="9031", start_tick=12, sample_tick=tick+72,
                initial_stride_phase=.25, clip=1, clip_phase=.12)
    motion = dict(controller="player_body_loco", walk_weight=float(walk), performance=perf, scripted_prop=p)
    raw = dict(joints=[{} for _ in range(55)], tick=tick, model=4, scale=1., motion=motion,
               live_motion=True, speed_m_s=speed, heading_deg=0.)
    if walk:
        motion["second"] = dict(slot=0, loop="Neutral")
    else:
        motion["first"] = dict(slot=1, phase=.12, loop="idle")
    if on:
        slot = 3 if kind == "FilmPhone" else 1
        held, role = {"FilmPhone":("Phone", "photo"), "CoffeeSip":("CoffeeCup","drink-sip"),
                      "CartPush":("ShoppingCart","trolley-idle")}[kind]
        perf["clip"] = slot
        if not walk:
            motion["first"].update(slot=slot, loop=role)
        wrists = [[.19,1.08,.32],[-.19,1.18,.33]]
        for i, name, point in zip([12,31], ["LeftHand","RightHand"], wrists):
            raw["joints"][i] = dict(name=name, xyz=point[:])
        xyz = [0.,0.,.44] if walk else [-.14,1.21,.37]
        state = (struct.pack("<3fI", *xyz, 8) + struct.pack("<4f", 0.,0.,0.,1.)
                 + struct.pack("<II", 0xffffffff,65536) + struct.pack("<fffffI",0.,0.,speed,1.,0.,0))
        item = dict(model=8, pos_m=xyz, scale=1., rot_xyzw=[0.,0.,0.,1.],
                    attachment="floor" if walk else "live_hands",
                    gpu_agent_sha256=hashlib.sha256(state).hexdigest())
        p.update(item=item, role=role, clip=slot, clip_phase=.12, held_prop=held, wrists_m=wrists)
    return cue, raw, speed


class PropChecks(unittest.TestCase):
    def test_selection_and_controls(self):
        wait = dict(family="NPC", name="Wait", speed=0.)
        walk = dict(family="NPC", name="Walk", speed=1.30)
        q = dict(terrain="Flat", hips=[0,0], elbows=[0,0], knees=[0,0], stair_pace=True)
        self.assertIsNone(props.selection(q, wait, False))
        for kind in props.KINDS:
            cue = dict(kind=kind, begin=5, end=11)
            req = dict(q, prop_story=cue)
            base = walk if kind=="CartPush" else wait
            self.assertEqual(props.selection(req, base, True), cue)
            with self.assertRaises(ValueError):
                props.selection(req, base, False)
            if kind == "None":
                self.assertEqual(props.selection(req, walk, True), cue)
            else:
                with self.assertRaises(ValueError):
                    props.selection(req, wait if kind == "CartPush" else walk, True)
            for k,v in (("tracked", True), ("route", "steady"), ("pace", 1.3), ("upper", 0),
                        ("story", cue), ("partner", {}), ("cycle_ticks", 8), ("source_wave", True),
                        ("terrain", "Uphill"), ("floor", True), ("knees", [False, 0]),
                        ("align_cycle", True), ("reaction", cue)):
                with self.assertRaises(ValueError):
                    props.selection(dict(req, **{k:v}), base, True)
            for bad in (dict(begin=True),dict(end=901),dict(begin=11),dict(role="fake"),dict(kind="Wave")):
                with self.assertRaises(ValueError):
                    props.window(dict(cue, **bad))

    def test_native_clock_and_emission(self):
        perf = dict(citizen_key=9031, start_tick=12, stride_phase=.25)
        for kind in props.KINDS:
            for t in (4, 5, 8, 11, 12):
                cue, raw, speed = _fixture(kind,t,kind=="CartPush")
                result = props.proof(cue,t,raw,speed,perf)
                self.assertEqual(result, raw["motion"]["scripted_prop"])
                with self.assertRaises(ValueError):
                    props.proof(None,t,raw,speed,perf)
                with self.assertRaises(ValueError):
                    props.proof(cue,t,raw,speed,dict(perf,citizen_key=308))
                changes = {"kind":"?", "mode":"?", "phase":.9, "held_prop":"?", "active":None,
                           "begin":False, "reaction":"?", "private_path":"x", "item":{}}
                if result["active"]:
                    changes.update(clip=0, role="idle", clip_phase=.07, wrists_m=[[0.]*3]*2)
                    for name,value in (("model",4), ("attachment","?"), ("pos_m",[0.,0.,.22]),
                                       ("gpu_agent_sha256","a"*64), ("rot_xyzw",[0.,0.,0.,-1.])):
                        changes["item"] = dict(result["item"], **{name:value})
                        bad = copy.deepcopy(raw)
                        bad["motion"]["scripted_prop"]["item"] = changes["item"]
                        with self.assertRaises(ValueError):
                            props.proof(cue,t,bad,speed,perf)
                for key,v in changes.items():
                    bad = copy.deepcopy(raw)
                    bad["motion"]["scripted_prop"][key] = v
                    with self.assertRaises(ValueError):
                        props.proof(cue,t,bad,speed,perf)
                raw["motion"]["performance"]["sample_tick"] += 1
                with self.assertRaises(ValueError):
                    props.proof(cue,t,raw,speed,perf)
        cue, raw, speed = _fixture("None",8,True)
        self.assertEqual(props.proof(cue,8,raw,speed,perf)["mode"],"control")


if __name__ == "__main__":
    unittest.main()
