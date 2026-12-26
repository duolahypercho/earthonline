"""Decode the final H.264 file and check its timeline before local playback."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import os

os.environ.setdefault("OPENCV_FFMPEG_THREADS","3")
import cv2
import numpy as np

from stage_walks import BOX, OUT, save, write_json
cv2.setNumThreads(2)

def check(path,frames,clip):
    cap=cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise ValueError(path)
    fps=cap.get(cv2.CAP_PROP_FPS)
    meta_count=int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    assert abs(fps-30.)<1.e-5 and meta_count==frames,(fps,meta_count)
    previous=None
    intensity=[]
    delta=[]
    ts=[]
    jump=[]
    strip=[]
    probes=set(np.linspace(0,frames-1,12,dtype=int))
    for i in range(frames):
        ok,pix=cap.read()
        assert ok and pix.shape==(1080,1920,3),(path,i,ok)
        t=cap.get(cv2.CAP_PROP_POS_MSEC)
        assert abs(t - 1000*i/fps)<1.0,(i,t)
        ts.append(t)
        if i in probes:
            strip.append(cv2.resize(pix,(448,252),interpolation=cv2.INTER_AREA))
        gray=cv2.cvtColor(cv2.resize(pix,(480,270),interpolation=cv2.INTER_AREA),cv2.COLOR_BGR2GRAY)
        lum,contrast=cv2.meanStdDev(gray)
        intensity.append((float(lum.item()),float(contrast.item())))
        if previous is not None:
            diff=cv2.absdiff(previous,gray)
            d=cv2.mean(diff)[0]
            delta.append(d)
            if d>24. or np.count_nonzero(diff)==0:
                jump.append([i, float(d)])
        previous=gray
    assert not cap.read()[0],"unexpected extra frame"
    cap.release()
    sheet=np.vstack([np.hstack(strip[k:k+3]) for k in range(0,12,3)])
    assert cv2.imwrite(str(BOX/"logs"/(clip+"-sample.jpg")),sheet,[cv2.IMWRITE_JPEG_QUALITY,96])
    data=np.asarray(intensity)
    out=dict(frames=frames, fps=fps, first_pts_ms=ts[0], last_pts_ms=ts[-1], duration_s=frames/fps,
             width=1920,height=1080, mean_brightness=np.round([data[:,0].min(),data[:,0].max()],2).tolist(),
             min_contrast=round(float(data[:,1].min()),2),
             cuts_or_freezes=jump, largest_frame_change=round(float(max(delta)),3),
             inspect_frames=(np.argsort(delta)[-8:][::-1]+1).tolist(),file_bytes=path.stat().st_size,
             sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    write_json(BOX/"logs"/(clip+"-decode.json"),out)
    if jump or data[:,1].min()<2. or data[:,0].min()<3. or data[:,0].max()>252.:
        raise ValueError(("Review temporal anomalies",clip,out))
    return out

def publish(n):
    clip=f"place_{n:02d}"
    source=BOX/"render"/("finalFilms" if OUT.name=="street-creator" else "films")/clip
    report=json.loads((source/"scene_audit.json").read_bytes())
    path=source/"walk_60s_1080p.mp4"
    assert report['rendered']==[dict(mp4=path.name,frames=[1,1800])]
    recipe=json.loads((source/"film-input.json").read_bytes())
    assert recipe["video"]==hashlib.sha256(path.read_bytes()).hexdigest()
    scene=Path(report["loaded_blend"])
    with scene.open("rb") as f:
        check_scene=hashlib.sha256()
        for block in iter(lambda:f.read(2**20),b""):
            check_scene.update(block)
        assert recipe["blend"]==check_scene.hexdigest()
    assert scene.is_file() and scene.parent.name==clip
    assert (scene.parent/"blend_audit.json").is_file()
    assert json.loads((scene.parent/"blend_audit.json").read_bytes())["verdict"]=="PASS"
    actual=json.loads((scene.parent/"scene_audit.json").read_bytes())
    original=Path(actual["export_dir"])
    manifest=json.loads((OUT/"patches"/clip/"manifest.json").read_bytes())
    for name,digest in manifest["source_sha256"].items():
        assert digest==recipe["sources"][name]==hashlib.sha256((original/name).read_bytes()).hexdigest(),(clip,name)
    out=check(path,1800,clip)
    dest=OUT/"media"/(clip+".mp4")
    pending=dest.with_suffix(".partial")
    shutil.copyfile(path,pending)
    assert hashlib.sha256(pending.read_bytes()).hexdigest()==out["sha256"]
    pending.replace(dest)
    print(clip,"decoded",out["frames"],"frames",out["duration_s"],"s",
          out["file_bytes"],"bytes, max frame change",out["largest_frame_change"],flush=True)

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("sites",nargs="+",type=int,choices=range(1,7))
    for i in p.parse_args().sites:publish(i)
