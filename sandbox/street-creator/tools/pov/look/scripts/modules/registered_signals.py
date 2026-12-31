"""Draw exactly one real mount per exported post. GLB space is east, up, south."""
import math
import bpy
import bmesh
from mathutils import Euler, Vector
import asset_catalog as cat
import pbr_materials as pbr


def _light(name, rgb, strength):
    if name in bpy.data.materials:
        return bpy.data.materials[name]
    mat, _, shader, _ = pbr._new_material(name)
    shader.inputs["Base Color"].default_value = (*[v*.055 for v in rgb],1.)
    shader.inputs["Roughness"].default_value = .145
    shader.inputs["Emission Color"].default_value = (*rgb,1.)
    shader.inputs["Emission Strength"].default_value = strength
    return mat


def _display(mesh_name, outline, material):
    mesh = bpy.data.meshes.new(mesh_name)
    verts, faces = [], []
    for points in outline:
        start = len(verts)
        verts.extend((x,0.,z) for x,z in points)
        faces.append(tuple(range(start,len(verts))))
    mesh.from_pydata(verts,[],faces)
    mesh.update()
    uv = mesh.uv_layers.new(name="UVMap")
    for f in mesh.loops:
        v=mesh.vertices[f.vertex_index].co
        uv.data[f.index].uv=(v.x+.5,v.z+.5)
    mesh.materials.append(material)
    return mesh


def _four_lenses(col, state):
    # Two overlapping three-section parts share a common horizontal cut. The bottom
    # lens gets its own smoked glass and arrow, rather than stretching three bulbs.
    source = next(o for o in col.objects if o.type=="MESH")
    source.data.materials.append(_light("sf_arrow_backing",(.03,.075,.07),0.))
    for lower in (True,False):
        obj=source.copy() if lower else source
        if lower:
            obj.data=source.data.copy()
            col.objects.link(obj)
        obj.location.z=0.
        bm=bmesh.new()
        bm.from_mesh(obj.data)
        bmesh.ops.bisect_plane(bm,geom=list(bm.verts)+list(bm.edges)+list(bm.faces),
            plane_co=(0.,0.,.175 if lower else -.175),plane_no=(0.,0.,1.),
            dist=.00001,clear_outer=lower,clear_inner=not lower)
        if lower:
            for f in bm.faces:
                if f.material_index==3:
                    f.material_index=4
                elif f.material_index==2:
                    f.material_index=3
        for v in bm.verts:
            v.co.z += -.175 if lower else .175
        bm.normal_update()
        bm.to_mesh(obj.data)
        bm.free()
    rgb=(1.,.37,.012) if state=="amber_arrow" else (.055,1.,.46)
    on=state in ("arrow","amber_arrow","green_arrow")
    shape=[(-.11,0.),(-.019,-.089),(.008,-.062),(-.035,-.021),(.098,-.021),
           (.098,.021),(-.035,.021),(.008,.062),(-.019,.089)]
    led=_light("sf_turn_indicator_"+state,rgb,16. if on else .003)
    plate=bpy.data.objects.new("protected_left_"+state,_display("turn_lens",[shape],led))
    plate.location=(0.,-.024,-.525)
    col.objects.link(plate)


def _digit(n):
    key="sf_countdown_"+str(n)
    if key in bpy.data.meshes:
        return bpy.data.meshes[key]
    parts=("abcdef","bc","abdeg","abcdg","bcfg","acdfg","acdefg","abc","abcdefg","abcdfg")
    coords={"a":(0.,.078,True),"b":(.030,.039,False),"c":(.030,-.039,False),
            "d":(0.,-.078,True),"e":(-.030,-.039,False),"f":(-.030,.039,False),"g":(0.,0.,True)}
    strokes=[]
    for bit in parts[n]:
        x,z,horiz=coords[bit]
        w,h=(.027,.006) if horiz else (.006,.034)
        strokes.append([(x-w,z-h),(x+w,z-h),(x+w,z+h),(x-w,z+h)])
    return _display(key,strokes,_light("sf_timer_led",(1.,.24,.015),9.))


def _timed(obj, changes):
    # Keys select complete solid prototypes. No position interpolation or fades.
    for frame,show in changes:
        obj.hide_render=not show
        obj.keyframe_insert("hide_render",frame=frame)
        obj.hide_viewport=not show
        obj.keyframe_insert("hide_viewport",frame=frame)


def _switches(states, key, token):
    result=[]
    for frame,state in states:
        flag=key(state)==token
        if not result or result[-1][1]!=flag:
            result.append((frame,flag))
    return result


def _states(p):
    states=[]
    for i,(frame,state) in enumerate(p["states"]):
        if not state.startswith("clear:"):
            states.append((frame,state))
        else:
            # During clearance the hand flashes and the remaining seconds stay on.
            digits=state.split(":")[1]
            states.append((frame,"red:"+digits))
            if (i+1==len(p["states"]) or p["states"][i+1][0]>frame+15):
                states.append((frame+15,"dark:"+digits))
    return states


def _heads(lib, p, target, pivot):
    ped=p["subtype"]=="PedCountdown"
    four=p["subtype"]=="ProtectedArrow4"
    # The contract's yaw has been negated by the game-to-ENU exporter. A glTF
    # light faces +Z, which imports as Blender -Y before this rotation.
    angle=-p["yaw_rad"]
    rot=Euler((0.,0.,angle))
    states=_states(p)
    token=lambda state:state.split(":")[0]
    for state in sorted(set(token(s) for _,s in states)):
        family = "pedestrian" if ped else "turn4" if four else "traffic3"
        code=f"sig_{family}_{state}"
        proto=lib.cache.get(code)
        if proto is None:
            glb=cat.signal_part_glb("pedHead" if ped else "signalHead")
            shading={"green_arrow":"green","walk":"green","arrow":"red","amber_arrow":"red"}.get(state,state)
            col,base,size=lib.load_glb_prototype(code,glb,signal_phase=shading)
            if four:
                _four_lenses(col,state)
                base=0.
                lib.cache[code]=(col,0.,size)
            proto=lib.cache[code]
        col,base,_=proto
        obj=lib.spawn_instance("sig_head_"+p["id"]+"_"+state,col,target,pivot+Vector((0.,0.,base)),rot)
        obj["anchor_xyz"]=list(pivot)
        obj["head_id"]=p["id"]
        obj["aspect"]=state
        _timed(obj,_switches(states,token,state))
    if ped:
        for place in (0,1):
            def digit(s):
                if ":" not in s:return None
                t=s.split(":")[1].rjust(2)
                return int(t[place]) if t[place].isdigit() else None
            for n in sorted(set(digit(s) for _,s in states)-{None}):
                digit_obj=bpy.data.objects.new(f"sig_timer_{p['id']}_{place}_{n}",_digit(n))
                target.objects.link(digit_obj)
                offset=Vector((.065+.098*place,-.002,0.))
                offset.rotate(rot)
                digit_obj.location=pivot+offset
                digit_obj.rotation_euler=rot
                _timed(digit_obj,_switches(states,digit,n))


def place(lib, signals, target, occupied, finish, seed):
    posts={}
    for p in signals:
        posts.setdefault(tuple(p["pos_xyz"]),[]).append(p)
    masts,peds,heads=0,0,0
    for seat,group in posts.items():
        primary=max(group,key=lambda h:h["arm_length_m"])
        pivot=Vector(seat)
        pid=primary["id"]
        galv=(seed(pid)%3==0)
        finish_name="galvanized" if galv else "olive_charcoal"
        def part(name,kind,loc,angle,scale=(1.,1.,1.),file=None):
            path=file or cat.signal_part_glb(kind,galvanised=galv)
            assert path,(kind,pid)
            col,minimum,size=lib.load_glb_prototype("mounted_"+path.stem,path)
            finish(col,style=finish_name)
            # The library aligns prototypes to min_z. Restore the original GLB
            # datum for the mounting hardware, pole feet and pole clamps.
            datum=loc+Vector((0.,0.,minimum*scale[2]))
            return lib.spawn_instance(name+"_"+pid,col,target,datum,Euler((0.,0.,angle)),scale)
        occupied.append(seat[:2])
        if primary["arm_length_m"]>0:
            axis=Vector(primary["head_offset_xyz"])
            angle=math.atan2(axis.y,axis.x)
            arm_top=max(p["head_xyz"][2]+(.792 if p["subtype"]=="ProtectedArrow4" else .617) for p in group)+.18
            pos=Vector((seat[0],seat[1],arm_top))
            pole=part("sig_mast_pole","mastPole",pivot,angle)
            pole["seat_xyz"]=list(seat)
            arm,nominal=cat.signal_arm_glb(primary["arm_length_m"],galvanised=galv)
            reach=primary["arm_length_m"]+.30
            part("sig_mast_arm","armTube",pos,angle,(reach/nominal,1.,1.),file=arm)
            part("sig_root","armRoot",pos,angle)
            part("sig_cap","armTip",pos+Vector((math.cos(angle),math.sin(angle),0.))*reach,angle)
            masts+=1
            for p in group:
                anchor=Vector(p["head_xyz"])
                clamp=Vector((anchor.x,anchor.y,arm_top))
                height=arm_top-anchor.z-(.792 if p["subtype"]=="ProtectedArrow4" else .617)
                part("sig_mount_"+p["id"],"mastMount0",clamp,angle,(1.,1.,height/.18))
                _heads(lib,p,target,anchor)
                heads+=1
        else:
            assert all(p["subtype"]=="PedCountdown" for p in group)
            pole=part("sig_ped_pole","pedPost",pivot,-primary["yaw_rad"])
            pole["seat_xyz"]=list(seat)
            peds+=1
            for p in group:
                # A short reach carries the back of the enclosure off the pipe.
                angle=-p["yaw_rad"]-math.pi*.5
                face=Vector((math.cos(angle),math.sin(angle),0.))
                bracket=Vector(p["head_xyz"])
                part("sig_ped_mount_"+p["id"],"pedMountPipe",bracket,angle)
                part("sig_ped_reach_"+p["id"],"pedReach",bracket+face*.066,angle,(.084,1.,1.))
                _heads(lib,p,target,bracket+face*.342)
                heads+=1
    assert heads==len(signals)
    return masts,peds,heads
