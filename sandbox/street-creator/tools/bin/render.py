#!/usr/bin/env python3
"""Render one local patch at a time. All files stay under this sandbox."""
import os,sys,argparse,json,time,subprocess,fcntl,hashlib
from pathlib import Path
root=Path(__file__).resolve().parents[1]
scripts=root/'pov/look/scripts'
sys.path.insert(0,str(scripts))
from run_stage2_exam import wait_for_shared_gpu_clear, BLENDER_BIN
ap=argparse.ArgumentParser()
ap.add_argument("label")
ap.add_argument("batch")
ap.add_argument("sites",nargs="+")
ap.add_argument("--mode",choices=["assemble","stills","preview","walk"],default="stills")
ap.add_argument("--frames",default="1,360,720,1080,1440,1750")
ap.add_argument("--start",type=int,default=720)
ap.add_argument("--end",type=int,default=809)
ap.add_argument("--samples",type=int,default=32)
ap.add_argument("--threshold",type=float,default=.025)
ap.add_argument("--exposure",type=float,default=-2.57)
ap.add_argument("--width",type=int,default=1920)
ap.add_argument("--blend")
ap.add_argument("--cpu",action="store_true")
ap.add_argument('--threads',type=int,default=24)
args=ap.parse_args()
target=root/'render'/args.batch
target.mkdir(parents=True,exist_ok=True)
lock_name = '.cpu_motion.lock' if args.cpu and args.mode in ('preview','walk') else '.cpu.lock' if args.cpu or args.mode=='assemble' else '.render.lock'
lock=(root/'render'/lock_name).open('w')
fcntl.flock(lock,fcntl.LOCK_EX)
for num in args.sites:
    site='place_'+num.zfill(2)
    source=root/'check'/args.label/site
    dest=target/site
    dest.mkdir(exist_ok=True)
    data=json.loads((source/'cpu_verify.json').read_text())
    assert data["verdict"]=="PASS",data["failures"]
    cmd=[BLENDER_BIN,'-b','-t',str(args.threads),'--factory-startup','--python-exit-code','1','-P',str(scripts/'assemble_and_render.py'),'--','--cpu-threads',str(args.threads),'--export-dir',str(source),'--out-dir',str(dest),'--mode',args.mode,'--frames',args.frames,'--frame-start',str(args.start),'--frame-end',str(args.end),'--device','CPU' if args.cpu else 'METAL','--samples',str(args.samples),'--adaptive-threshold',str(args.threshold),'--width',str(args.width),'--height',str(round(args.width*9/16)),'--exposure',str(args.exposure)]
    if args.blend:
        previous=root/'render'/args.blend/site
        patch=Path(json.loads((previous/'scene_audit.json').read_bytes())["export_dir"])
        visual=("street.glb","terrain_skirt.glb","camera_path.json","props.json","buildings.json","horizon.glb","frontage.json","trail_surfaces.json")
        for file in visual:
            if not (patch/file).exists() and not (source/file).exists():continue
            assert (patch/file).read_bytes()==(source/file).read_bytes(), (site,file)
        blend=root/'render'/args.blend/site/'scene.blend'
        assert blend.is_file()
        cmd+=['--blend',str(blend)]
        if args.mode=='walk':
            def digest(p):
                with p.open("rb") as src:
                    h=hashlib.sha256()
                    for block in iter(lambda:src.read(2**20),b""):
                        h.update(block)
                    return h.hexdigest()
            recipe={"blend":digest(blend),"sources":{k:digest(source/k) for k in visual if (source/k).is_file()},
                "samples":args.samples,"width":args.width,"exposure":args.exposure,
                "threshold":args.threshold,"device":"CPU" if args.cpu else "METAL"}
            receipt=dest/"film-input.json"
            if any((dest/"walk_frames").glob("frame_*.jpg")):
                if not receipt.is_file() or json.loads(receipt.read_bytes()) != recipe:
                    raise RuntimeError("The existing sequence belongs to another camera, scene or render quality")
            else:
                receipt.write_text(json.dumps(recipe,sort_keys=True,indent=2)+"\n")
    else:
        cmd+=['--save-blend',str(dest/'scene.blend')]
    if not args.cpu and args.mode!='assemble':
        guard=wait_for_shared_gpu_clear()
        (dest/'guard.json').write_text(json.dumps(guard,indent=2))
    (dest/'command.json').write_text(json.dumps(cmd,indent=2))
    start=time.time()
    log=dest/(args.mode+'.log')
    print('Starting',site,args.batch,args.mode,flush=True)
    with log.open('w') as f:
        r=subprocess.Popen(cmd,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,cwd=root/'native',text=True,errors="replace")
        for line in r.stdout:
            f.write(line)
            if line.startswith(("[walk] frame", "[preview] frame", "[guard]")):
                f.flush()
                print('PROGRESS',site,line.strip(),flush=True)
        r.wait()
    if r.returncode:
        print('FAILED',site,r.returncode,log.read_text(errors='replace')[-1650:],flush=True)
        sys.exit(1)
    if args.mode=='walk' and args.blend:
        assert digest(blend)==recipe["blend"],"Scene changed during film"
        recipe["video"]=digest(dest/"walk_60s_1080p.mp4")
        receipt.write_text(json.dumps(recipe,sort_keys=True,indent=2)+"\n")
    report=json.loads((dest/'scene_audit.json').read_text())
    print(site,'ready',round(time.time()-start,2),'s',report.get('render_seconds'),'render',report.get('rendered',[])[:3],'rss',report.get('final_peak_rss_mb'),flush=True)
print('RENDER_COMPLETE',args.batch,flush=True)
