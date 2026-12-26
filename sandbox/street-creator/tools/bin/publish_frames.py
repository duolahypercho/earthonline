"""Prepare local media for the synchronized route player. No web dependency."""
from pathlib import Path
import argparse, subprocess, json, hashlib, shutil
root=Path(__file__).resolve().parents[1]
images=root/'render'
from stage_walks import OUT
dest=OUT/'media'
creator=OUT.name=='street-creator'
dest.mkdir(parents=True,exist_ok=True)
poses={"02":"stone","01":"framecitysix-1470","03":"framecollar1-1700","04":"framegrade3-1730","05":"frameapron-590","06":"frameplates1-1480"}
def jpg(src,out,thumb=False):
    assert src.exists(),src
    target=dest/(out+".jpg")
    cmd=[opt.ffmpeg,'-y','-v','error','-threads','2','-i',str(src),'-frames:v','1','-filter_threads','2']
    if thumb:cmd+=['-vf','scale=560:-2:flags=lanczos']
    cmd+=['-pix_fmt','yuvj444p','-q:v','2','-threads','2',str(target)]
    subprocess.run(cmd,check=True)
    print(target.name,target.stat().st_size)
def pair(src,name):
    jpg(src,name)
    jpg(src,name+'-thumb',True)
def standing(site):
    label=poses[site]
    a,b=[images/batch/('place_'+site) for batch in ['matchedBefore','flowStanding'if creator else 'standingAfter']]
    before=json.loads((a/'poses.json').read_bytes())[label]
    after=json.loads((b/'poses.json').read_bytes())[label]
    anchored=json.loads((images/'standingAnchors'/('place_'+site)/'poses.json').read_bytes())[label]
    assert after==anchored and before['eye'][:2]==after['eye'][:2]
    assert before['euler']==after['euler'] and before['lens']==after['lens']
    jpg(b/(label+'.png'),'detail-'+site+'-standing')
def compare(site):
    label=poses[site]
    a,b=[images/batch/('place_'+site) for batch in ['matchedBefore','flowAfter'if creator else 'exactAfter']]
    assert json.loads((a/'poses.json').read_bytes())[label]==json.loads((b/'poses.json').read_bytes())[label],label
    jpg(a/(label+'.png'),'detail-'+site+'-before')
    jpg(b/(label+'.png'),'detail-'+site+'-after')

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('ffmpeg')
    parser.add_argument('--compare',nargs='*',default=[])
    parser.add_argument('--standing',nargs='*',default=[])
    parser.add_argument('--posters',nargs='*',default=[])
    parser.add_argument('--detail',nargs='*',default=[])
    opt=parser.parse_args()
    for site in opt.compare:compare(site)
    for site in opt.standing:standing(site)
    for poster in opt.posters:
        site,n=poster.split('=')
        name='place_'+site
        pair(images/('releasePhotos'if creator else 'galleryStills')/name/('still_f'+n.zfill(4)+'.png'),name)
    for item in opt.detail:
        name,pth=item.split('=')
        pair(images/pth,name)
