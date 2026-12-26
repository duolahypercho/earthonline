"""Place each recorded face on an anchored support using the shared sign library."""
import bpy, blf, math, hashlib, json
from mathutils import Euler,Vector
from math import sin,cos,pi
from pathlib import Path

from modules.inventory_sign_art import appearance, layout
from modules.inventory_mast import clamp

def add_inventory(scene,col,props,lib,post,channel,bolts,occupied,swp):
    mats={}
    art_manifest = swp.cat.REPO_ROOT / 'native/eo-props/data/sign-art-manifest.json'
    art = json.loads(art_manifest.read_text())
    source = next(f for f in art['files'] if f['id'] == art['fonts']['bold'])
    font_path = swp.cat.EXT_ROOT / 'sign-art' / source['path']
    font = None
    font_id = 0
    # As in the native sign atlas, resolve an installed CJK face only
    # for a recorded bilingual legend. No system fonts are copied.
    cjk=None
    if any("CHINESE SAME MESSAGE" in p["label"] for sign in props for p in sign["plates"]):
        for folder,name in [
            ("/System/Library/Fonts","Hiragino Sans GB.ttc"),
            ("/System/Library/Fonts/Supplemental","Songti.ttc"),
            ("/usr/share/fonts/opentype/noto","NotoSansCJK-Regular.ttc"),
            ("C:/Windows/Fonts","msjh.ttc")]:
            file=Path(folder,name)
            if file.is_file():
                cjk=bpy.data.fonts.load(str(file),check_existing=True)
                break
    if font_path.is_file():
        if hashlib.sha256(font_path.read_bytes()).hexdigest() != source['sha256']:
            raise ValueError('Sign lettering does not match the approved Overpass font')
        font = bpy.data.fonts.load(str(font_path),check_existing=True)
        font_id = blf.load(str(font_path))
    blf.size(font_id, 256)
    cap = blf.dimensions(font_id, 'H')[1]
    if cap <= 0:
        raise ValueError('Missing sign font metrics')
    def mat(key,marker=False):
        # Sign lettering and borders are black masking film. Giving them
        # the glossy white backing's clearcoat erases the legend in sun.
        marker = key == 'black' or (marker and key == 'yellow')
        style=(key,marker)
        if style not in mats:
            rgba={'ivory':(.76,.765,.72),'black':(.012,.015,.018),'green':(.009,.14,.057),'signal_green':(.008,.31,.081),
                'yellow':(.94,.56,.018),'fluorescent':(.68,.878,.018),'red':(.51,.014,.009),'blue':(.006,.10,.31),'zinc':(.37,.379,.388)}[key]
            m=bpy.data.materials.new("Plate "+key)
            m.use_nodes=True
            bs=m.node_tree.nodes.get("Principled BSDF")
            bs.inputs["Base Color"].default_value=(*rgba,1)
            bs.inputs["Roughness"].default_value=.37 if key=='zinc' else .43
            bs.inputs["Metallic"].default_value=.92 if key=='zinc' else 0.
            noise=m.node_tree.nodes.new('ShaderNodeTexNoise')
            noise.inputs['Scale'].default_value=85.
            noise.inputs['Detail'].default_value=3.
            bump=m.node_tree.nodes.new('ShaderNodeBump')
            bump.inputs['Strength'].default_value=.18
            bump.inputs['Distance'].default_value=.0006
            m.node_tree.links.new(noise.outputs['Fac'],bump.inputs['Height'])
            m.node_tree.links.new(bump.outputs['Normal'],bs.inputs['Normal'])
            if key=='zinc':
                swp.apply_aged_sign_materials(m,is_pole=True,wear_seed=17)
            elif marker:
                # Microprismatic yellow and matte black film. Avoid the clear
                # enamel coat that bleaches both colours under raking sunlight.
                ink,rough,spec=(
                    ((.34,.263,.001),.66,.065) if key=='yellow' else
                    ((.003,.003,.004),.73,.07))
                bs.inputs["Base Color"].default_value=(*ink,1.)
                bs.inputs["Roughness"].default_value=rough
                bs.inputs["Specular IOR Level"].default_value=spec
                bs.inputs["Coat Weight"].default_value=0.
            else:
                bs.inputs['Coat Weight'].default_value=.11
                bs.inputs['Coat Roughness'].default_value=.26
            mats[style]=m
        return mats[style]
    texts={}
    def legend(p,base,angle):
        id=p['id']; w,h=p['size']
        face = layout(p)
        bg,ink=face.background,face.border
        rot=Euler((0,0,angle));axis=rot.to_matrix()
        geom=[];faces=[];codes=[]
        def ring(x,y,r):
            return [(cx+r*cos(pi/2*(i+k/4)),cy+r*sin(pi/2*(i+k/4))) for i,(cx,cy) in enumerate(((x-r,y-r),(-x+r,y-r),(-x+r,-y+r),(x-r,-y+r))) for k in range(5)]
        border=min(w,h)*(.055 if face.kind=='street_name' else .032)
        radius=min(.036,min(w,h)*.075)
        layers = [(.064,0,'zinc'),(.068,0,'zinc')]
        if not face.outline:
            layers.extend([(.068,.002,bg),(.068,border,ink),(.068,border*1.55,bg)])
        for j,(depth,inset,color) in enumerate(layers):
            if face.outline:
                loop=[((u-.5)*w,(v-.5)*h) for u,v in face.outline]
            else:
                loop=ring(w/2-inset,h/2-inset,max(.002,radius-inset*.65))
            start=len(geom); n=len(loop)
            geom.extend((x,-depth,y)for x,y in loop)
            if j==0:faces.append(tuple(reversed(range(n))));codes.append('zinc')
            else:
                for i in range(n):
                    k=(i+1)%n
                    faces.append((start-n+i,start-n+k,start+k,start+i))
                    codes.append(color)
        faces.append(tuple(range(start,start+n)));codes.append(bg)
        # Printed marks share the original metal blank. The thin red slash
        # over a street-cleaning P sits in front of the glyph at 0.0686 m.
        for index,(color,points) in enumerate(face.marks):
            start=len(geom)
            depth=.069 if face.kind=='street_cleaning' and index==len(face.marks)-1 else .0682
            if face.kind in ('yield','signal','turn_yield') and index>0:
                depth=.0684
            if face.kind in ('no_u_turn','no_left_or_u_turn','restricted_left_turn'):
                # Keep the arrow, circular ring and diagonal on distinct
                # ink layers to avoid coplanar overlap at their crossings.
                depth=.0682 if color=='black' else .0684
                if index==len(face.marks)-1:
                    depth=.0686
            if face.kind in ('crossing_marker','bilingual','curb_direction'):
                depth=.06810+index*.00006
            geom.extend(((u-.5)*w,-depth,(v-.5)*h) for u,v in points)
            faces.append(tuple(range(start,len(geom))))
            codes.append(color)
        mesh=bpy.data.meshes.new('Aluminium '+id);mesh.from_pydata(geom,[],faces);mesh.update()
        colors=list(dict.fromkeys(codes))
        for code in colors:
            mesh.materials.append(mat(code,face.kind in ('type_p_left','type_p_right')))
        uv=mesh.uv_layers.new()
        for f,code in zip(mesh.polygons,codes):
            f.material_index=colors.index(code)
            for j in f.loop_indices:
                x,y,z=geom[mesh.loops[j].vertex_index]
                uv.data[j].uv=(x/w+.5-y*.42,z/h+.5-y*.34)
        obj=bpy.data.objects.new('sf_sign_plate_'+id,mesh);col.objects.link(obj)
        obj.location=base;obj.rotation_euler=rot
        obj['inventory_id']=id
        obj['legend_source']=p['label']
        obj['face_provenance']='missing_legend' if face.kind=='unresolved' else 'reconstructed_from_inventory'
        obj['art_variant']=face.kind
        for i,(word,color,u,v,max_width,max_height) in enumerate(face.lines):
            chinese=not word.isascii() and face.kind=='bilingual'
            if chinese and cjk is None:continue
            k=(word,color)
            if k not in texts:
                curve=bpy.data.curves.new('Face '+id+'_'+str(i),'FONT')
                curve.body=word
                if chinese:curve.font=cjk
                elif font:curve.font=font
                curve.align_x='CENTER';curve.align_y='CENTER'
                curve.resolution_u=4;curve.fill_mode='FRONT'
                curve.materials.append(mat(color))
                texts[k]=curve
            txt=bpy.data.objects.new('Legend '+id+' '+str(i),texts[k]);col.objects.link(txt)
            txt.location=base+axis@Vector(((u-.5)*w,-.0686,(v-.5)*h))
            txt.rotation_euler=Euler((pi/2,0,angle))
            # Fit to the actual font's ink extents, preserving glyph aspect.
            extent_x,extent_y=blf.dimensions(font_id,word)
            width=max(.001,extent_x/cap)
            height=max(1.,extent_y/cap)
            factor=min(w*max_width/width,h*max_height/height)
            size=factor*256/cap
            if face.kind in ("bus_exemption","bilingual","crossing_marker","curb_direction") or (face.kind=="street_name" and ped):
                # Blender text geometry and BLF raster metrics use different
                # em sizes. Center the actual ink and fit it at uniform scale.
                bpy.context.view_layer.update()
                xy = [Vector(c) for c in txt.bound_box]
                x0, x1 = min(c.x for c in xy), max(c.x for c in xy)
                y0, y1 = min(c.y for c in xy), max(c.y for c in xy)
                size = min(w*max_width/(x1-x0), h*max_height/(y1-y0))
                center = Vector(((x0+x1)*.5, (y0+y1)*.5, 0.))
                txt.location -= txt.rotation_euler.to_matrix() @ (center*size)
            txt.scale=(size,size,1)
            txt.visible_shadow=False
        return face
    def delineator_shoe(pid,pos,rotation):
        from modules.vehicles_detail import build_tire_rubber_material
        rubber="Delineator rubber"
        if rubber not in mats:mats[rubber]=build_tire_rubber_material(rubber)
        # The rigid concrete footing is already part of the walking mesh.
        # Recess the molded shoe 3 mm into the cap and seat the blank at 60 mm.
        verts=[(x,y,z) for z in (-.003,.060) for x,y in
               ((-.135,-.090),(.135,-.090),(.135,.090),(-.135,.090))]
        faces=[(3,2,1,0),(4,5,6,7)]+[(i,(i+1)%4,(i+1)%4+4,i+4) for i in range(4)]
        mesh=bpy.data.meshes.new("Marker base "+pid)
        mesh.from_pydata(verts,[],faces);mesh.update()
        uv=mesh.uv_layers.new()
        for f in mesh.polygons:
            for j,coord in zip(f.loop_indices,[(0.,0.),(1.,0.),(1.,1.),(0.,1.)]):
                uv.data[j].uv=coord
        mesh.materials.append(mats[rubber])
        obj=bpy.data.objects.new("Delineator shoe "+pid,mesh);col.objects.link(obj)
        obj.location=pos;obj.rotation_euler=rotation
        bevel=obj.modifiers.new("Molded edge","BEVEL")
        bevel.width=.012;bevel.segments=3;bevel.harden_normals=True
        obj.modifiers.new("Area normals","WEIGHTED_NORMAL")
    placed=[]; active=[]; channels=0; screw_count=0; fixed=0
    overhead=[]; crossing=[]
    unresolved=[]; reconstructed=[]; stock=[]
    if not post:raise RuntimeError('Missing engine sign support')
    for item in props:
        pos=Vector(item['pos_xyz']);pid=item['id']
        top=max(p['center_m']+p['size'][1]/2 for p in item['plates'])
        mount=item.get('mast_attachment')
        ped=item.get('ped_attachment')
        if ped and (mount or len(item["plates"])!=1 or abs(ped['face_offset_m']-item["radius_m"]-.034)>1.e-6):
            raise ValueError("Invalid shared countdown sign mounting")
        if not mount and not ped:
            rot=Euler((0.,0.,item['yaw_rad']+pi*.5))
            support=swp._spawn_collection_instance('sf_sign_post_'+pid,post[0],col,pos-Vector((0,0,.045)),rot,
                (1.,1.,(top-.045+.045)/post[2].z),lib=lib)
            occupied.append((pos.x,pos.y))
            placed.append(dict(name=support.name,category='sign_post',kind='sign_post',zone='sidewalk',pos_xyz=list(pos),
                radius_m=.045,post_top_z_rel=top-.045,top_plate_top_z_rel=top))
        for p in item['plates']:
            f=Vector((*p['face'],0.))
            zrot=math.atan2(f.y,f.x)+pi*.5
            rotation=Euler((0.,0.,zrot))
            w,h=p['size'];base=pos+Vector((0,0,p['center_m']))
            if p['support']=="DELINEATOR BASE SAFE HIT" and p['code']=="R1-6.0001":
                if abs(p['center_m']-h/2-.060)>.001 or mount or ped:
                    raise ValueError('Inconsistent marker height')
                delineator_shoe(pid,pos,rotation)
            if mount:
                base=Vector(mount['beam_xyz'])+f*(mount['face_offset_m']-.068)
            elif ped:
                base+=f*(ped['face_offset_m']-.068)
            fid=p['id'];active.append(fid)
            key=appearance(p)
            if key:
                stock.append(fid)
                asset=swp.cat.PUB_ROOT/'street-signs'/(key+'.glb')
                pr=swp._load_glb_proto_standalone(scene,'inventory_'+key,asset,lib=lib)
                if pr is None:raise RuntimeError('Missing sign '+key)
                swp.apply_aged_sign_materials(pr[0],is_pole=False,allow_sticker_residue=True,wear_seed=swp._h(fid))
                item_art=swp._spawn_collection_instance('sf_sign_plate_'+fid,pr[0],col,base+f*.020-Vector((0,0,h/2)),rotation,(w/pr[2].x,1.,h/pr[2].z),lib=lib)
                item_art['inventory_id']=fid
                item_art['legend_source']=p['label']
                item_art['face_provenance']='stock_art'
                item_art['art_variant']=key
                fixed+=1
            else:
                face=legend(p,base,zrot)
                if face.kind=='unresolved':
                    unresolved.append(fid)
                else:
                    reconstructed.append(fid)
                if face.stock_inset:
                    # The accessible symbol occupies the upper 18 inches.
                    # Bike guide panels use the stock marker without a route arrow.
                    key=face.stock_inset
                    asset=swp.cat.PUB_ROOT/'street-signs'/(key+'.glb')
                    pr=swp._load_glb_proto_standalone(scene,'inventory_'+key,asset,lib=lib)
                    if pr is None:raise RuntimeError('Missing sign '+key)
                    swp.apply_aged_sign_materials(pr[0],is_pole=False,allow_sticker_residue=True,wear_seed=swp._h(fid))
                    height = h*.75 if face.kind=='accessible' else min(h*.76,w*pr[2].z/pr[2].x)
                    width = w if face.kind=='accessible' else height*pr[2].x/pr[2].z
                    bottom = h*.25 if face.kind=='accessible' else height*.5
                    swp._spawn_collection_instance('sf_sign_inset_'+fid,pr[0],col,base+f*.020-Vector((0,0,bottom)),rotation,(width/pr[2].x,1.,height/pr[2].z),lib=lib)
            # Stock GLBs already carry their own saddles, bands and bolts.
            # The same is true for a stock inset supporting a composite plate.
            if key:
                continue
            if mount:
                overhead.append(fid)
                obj=bpy.data.objects['sf_sign_plate_'+fid]
                obj['mast_id']=mount['signal_id']
                obj['mount_inferred']=True
                side=Vector((-f.y,f.x,0.))
                for i,lateral in enumerate((-.28*w,.28*w)):
                    clamp('sf_sign_chan_'+fid+'_'+str(i),col,mat('zinc'),mount,f,lateral)
                    channels+=1
                    if bolts:
                        swp._spawn_collection_instance('sf_sign_bolt_'+fid+'_'+str(i),bolts,col,
                            base+f*.0675+side*lateral,rotation,lib=lib)
                        screw_count+=1
                continue
            if ped:
                obj=bpy.data.objects['sf_sign_plate_'+fid]
                obj['ped_id']=ped['signal_id']
                obj['mount_inferred']=True
                crossing.append(fid)
            mounts=[-.27*h,.27*h] if h>.29 else [0.]
            if face.kind in ('type_p_left','type_p_right'):
                # Three bolts are specified at 3, 18 and 33 inches.
                mounts=[-.381,0.,.381]
            for i,z0 in enumerate(mounts):
                bolt=base+Vector((0.,0.,z0))
                if channel:
                    # Its local Y runs toward the shaft. Seat the channel's
                    # front inside the 64–68 mm blank and its rear flange
                    # inside the 30.2 mm radius post, preserving the plate pose.
                    depth=.037
                    swp._spawn_collection_instance('sf_sign_chan_'+fid+'_'+str(i),channel[0],col,bolt+f*.0646,rotation,(.79*w,depth/channel[2].y,1.),lib=lib)
                    channels+=1
                if bolts:
                    swp._spawn_collection_instance('sf_sign_bolt_'+fid+'_'+str(i),bolts,col,bolt+f*.0675,rotation,lib=lib)
                    screw_count+=1
    if font_id:
        blf.unload(str(font_path))
    return dict(sign_posts=len(placed),sign_plates=len(active),plate_ids=active,stock_plates=fixed,
                record_legends=len(reconstructed),unresolved_plate_ids=unresolved,stock_plate_ids=stock,
                reconstructed_plate_ids=reconstructed,lettering_font=source['id'] if font else 'Blender builtin',
                backing_channels=channels,bolt_heads=screw_count,placed_records=placed,
                mast_plate_ids=overhead,ped_plate_ids=crossing)
