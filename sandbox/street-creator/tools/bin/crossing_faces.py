"""Reconstruct measured crossing and curb regulation signs using shared vector geometry."""
from pathlib import Path
import json,hashlib,math

box=Path(__file__).resolve().parents[1]
path=box/"native/eo-render/examples/street_frame/crossing_faces.json"
def rect(a,b,c,d):return [[a,b],[c,b],[c,d],[a,d]]
def walker(strokes,x,y,width,height,color):
    def add(points):
        strokes.append([color,[[round(x+(u-.5)*width,6),round(y+(v-.5)*height,6)] for u,v in points]])
    add([[.594+.099*math.cos(t*math.pi/14),.901+.077*math.sin(t*math.pi/14)]for t in range(28)])
    # Head, broad torso, two bent arms and the split stride in a single silhouette.
    add([[.457,.804],[.591,.793],[.685,.635],[.863,.555],[.896,.51],[.866,.47],
         [.81,.477],[.626,.558],[.586,.626],[.523,.417],[.63,.312],[.71,.09],
         [.706,.04],[.652,.023],[.603,.058],[.504,.265],[.385,.356],[.286,.198],
         [.113,.028],[.058,.02],[.021,.059],[.037,.112],[.202,.301],[.311,.483],
         [.36,.674],[.216,.61],[.188,.48],[.137,.445],[.08,.477],[.126,.677]])
def face(code,src,bg):
    return dict(code=code,legend=src,background=bg,marks=[],lines=[])
def row(q,word,y,w,h,col="black"):
    q["lines"].append([word,col,.5,y,w,h])
a=face("R1-6.0001","STATE LAW YIELD TO PEDS (SYM)","fluorescent")
a["marks"] += [["black",rect(.063,.18,.937,.830)],["ivory",rect(.085,.188,.915,.822)]]
row(a,"STATE",.925,.75,.058)
row(a,"LAW",.86,.63,.053)
a["marks"] += [["red",[[.137,.791],[.863,.791],[.5,.581]]],
               ["ivory",[[.25,.77],[.75,.77],[.5,.631]]]]
row(a,"YIELD",.737,.305,.024,"red")
row(a,"TO",.532,.43,.064)
walker(a["marks"],.5,.345,.625,.255,"black")
row(a,"WITHIN",.128,.77,.052)
row(a,"CROSSWALK",.063,.81,.043)
b=face("R62(SF).0002","START CROSSING ONLY ON (PED SYM)SIGNAL/CHINESE SAME MESSAGE","ivory")
row(b,"START CROSSING",.864,.88,.12)
row(b,"ONLY ON",.725,.55,.105)
b["marks"].append(["black",rect(.394,.39,.606,.661)])
walker(b["marks"],.5,.53,.16,.24,"ivory")
row(b,"SIGNAL",.326,.52,.084)
row(b,"僅在行人通行",.216,.75,.092)
row(b,"信號亮時起步",.107,.75,.092)
d=[a,b]
def arrow(q,direction,center,width,height,ink):
    points=[(-.5,-.15),(.12,-.15),(.12,-.50),(.5,0.),(.12,.50),(.12,.15),(-.5,.15)]
    def vector(x,y):
        if direction=="DOWN ARROW":x,y=y,-x
        elif direction=="LEFT ARROW":x=-x
        else:assert direction=="RIGHT ARROW"
        return [center[0]+width*x,center[1]+height*y]
    q["marks"].append([ink,[vector(*p)for p in points]])

def curb(code,legend,direction):
    q=face(code,legend,"ivory")
    q.update(arrow_dir=direction,kind="curb_direction",border="red")
    if code.startswith("R49("):
        q["border"]="black"
        for word,y in [("NO PEDESTRIAN",.795),("CROSSING",.59),("USE CROSSWALK",.394)]:
            row(q,word,y,.85,.153)
        arrow(q,direction,(.5,.181),.45,.155,"black")
    elif code=="R10-15.0003":
        q["border"]="black"
        arrow(q,direction,(.5,.872),.49,.116,"black")
        row(q,"TURNING VEHICLES",.737,.84,.099)
        q["marks"] += [["red", [[.235,.655],[.765,.655],[.5,.226]]],
                       ["ivory",[[.317,.605],[.683,.605],[.5,.31]]]]
        row(q,"YIELD",.548,.226,.055,"red")
        row(q,"TO PEDESTRIANS",.187,.83,.088)
        row(q,"AND BICYCLES",.092,.76,.077)
    else:
        q["marks"].append(["red",rect(.065,.772,.935,.934)])
        row(q,"TOW AWAY",.853,.755,.10,"ivory")
        if legend=="TANSAT":
            for txt,cy,height in [("NO",.665,.123),("STOPPING",.517,.115),("ANY TIME",.364,.104)]:
                row(q,txt,cy,.81,height,"red")
        else:
            schedule={
                "TA (SYM) PLO AT ALL TIMES (5 MIN)":["AT ALL TIMES"],
                "TA (SYM) PLO 7AM-6PM SCHOOL DAYS (5 MIN)":["7 AM – 6 PM","SCHOOL DAYS"],
                "TA (SYM) PLO 10AM-5PM EVERYDAY (5 MIN)":["10 AM – 5 PM","EVERY DAY"],
            }[legend]
            row(q,"PASSENGER",.701,.803,.073)
            row(q,"LOADING ONLY",.611,.815,.077)
            row(q,"5 MINUTES",.510,.774,.077,"red")
            for text,y in zip(schedule,[.367] if len(schedule)==1 else [.416,.33]):row(q,text,y,.803,.066)
        if direction=="DOWN ARROW":
            arrow(q,direction,(.5,.18),.217,.175,"red")
        else:
            arrow(q,direction,(.5,.171),.64,.148,"red")
    return q

ids=[]; variants={}
for i in range(1,7):
    r=json.loads((box/"records/sixWalks"/("place_%02d.json"%i)).read_bytes())
    for sign in r["survey_signs"]:
        code=sign["sign_code"];legend=sign["legend"].strip()
        if direction:=sign.get("arrow_dir"):
            key=(code,legend,direction)
            if key not in variants:
                variants[key]=curb(*key)
            ids.append(sign["asset_id"])
        elif code==a["code"] or code==b["code"]:
            assert any(v["code"]==code and v["legend"]==legend for v in d)
            ids.append(sign["asset_id"])
d.extend(variants[k] for k in sorted(variants))
assert len(set(ids))==29
blob=(json.dumps(d,allow_nan=False,separators=(",",":"),ensure_ascii=False)+"\n").encode()
path.write_bytes(blob)
path.with_name(path.name+".NOTICE.txt").write_text(
    "Street sandbox crossing signs\n"
    "Original vector layout and walking pictogram by the sandbox builder. Generated by bin/crossing_faces.py.\n"
    "Source for legends, nominal sizes and codes is SFMTA via DataSF. See records/sfmta/ for source notices and terms.\n"
    "Recorded sign identifiers "+", ".join(sorted(ids))+".\n"
    "Colors, graphic layout and Chinese translation are reconstructions. No municipal artwork or system font file is bundled.\n"
    "SHA-256 "+hashlib.sha256(blob).hexdigest()+"\n")
print(path,len(blob),len(ids))
