"""Package a measured vehicle fit sequence, checking the actual film before installing it."""
import argparse,hashlib,json,shutil,subprocess
from pathlib import Path
import numpy as np
from accept_film import check,BOX,OUT,write_json
def read(p):
    return json.loads(p.read_bytes())
def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def run(ff,folder,kind,expect_patch=True):
    moving_cars=kind=="passing"
    place="place_01" if moving_cars else "place_03"
    src=BOX/"render"/folder/place
    data=read(src/("passage.json" if moving_cars else "bus_motion.json"))
    street=BOX/data["export"]
    motion=read(OUT/"checks"/(place+".motion.json"))
    manifest=read(OUT/"patches"/place/"manifest.json") if expect_patch else None
    model_hash=data["sha256"] if moving_cars else data["vehicle"]["sha256"]
    assert motion["sha256"]==model_hash
    street_hash=sha(street/"street.glb")
    assert street_hash==data["geometry_sha256" if moving_cars else "street_sha256"]
    if manifest:
        assert manifest["source_sha256"]["street.glb"]==street_hash
        filename=place+".motion.json"
        assert sha(OUT/"checks"/filename)==manifest["vehicle_sha256"][filename]
    poses=data['poses']
    count=301 if moving_cars else 450
    assert data["fps"]==30 and data["width"]==1920 and len(poses)==count
    assert [r['frame'] for r in poses]==list(range(count))
    assert len(list(src.glob("frame_*.png")))==count
    for i in range(count):
        assert (src/f"frame_{i:04}.png").stat().st_size > 10000
    gaps=np.array([r["wheel_gap_m"] if moving_cars else list(r["tread_gap_m"].values()) for r in poses])
    assert gaps.shape==(count,8 if moving_cars else 6)
    peak=float(np.abs(gaps).max())
    assert peak < (.005 if moving_cars else .012),peak
    assert max(r["max_ndc"] for r in poses)<1.
    film=src/(kind+".mp4")
    args=[ff,"-hide_banner","-loglevel","error","-nostdin","-y","-threads","4"]
    subprocess.run(args+["-framerate","30","-start_number","0","-i",str(src/"frame_%04d.png"),
        "-frames:v",str(count),"-an","-c:v","libx264","-crf","15","-pix_fmt","yuv420p",
        "-preset","medium","-threads","8","-movflags","+faststart","-colorspace","bt709","-color_trc","bt709",
        "-color_primaries","bt709","-vf","scale=out_color_matrix=bt709",str(film)],check=True)
    result=check(film,count,kind)
    result.update({"source":str(street),"street_sha256":street_hash,"vehicle_sha256":model_hash,
                   "peak_gap_mm":round(peak*1000,5),"verified_tire_positions":gaps.size})
    write_json(BOX/"logs"/(kind+"-decode.json"),result)
    photo=src/(kind+".jpg")
    subprocess.run(args+["-i",str(src/("frame_0150.png" if moving_cars else "frame_0110.png")),
        "-frames:v","1","-q:v","2",str(photo)],check=True)
    if manifest:
        for f in [photo,film]:
            dest=OUT/"media"/f.name
            temp=dest.with_suffix(".partial")
            shutil.copyfile(f,temp)
            assert sha(temp)==sha(f)
            temp.replace(dest)
    print(kind,"decoded",count,"frames",gaps.size,"contacts",round(peak*1000,3),"mm peak",result["sha256"],flush=True)
if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("ffmpeg")
    parser.add_argument("folder")
    parser.add_argument("name",choices=("passing","bus"))
    parser.add_argument("--preview",action="store_true",help="Keep in the work folder. Do not publish a different geometry revision.")
    args=parser.parse_args()
    run(args.ffmpeg,args.folder,args.name,not args.preview)
