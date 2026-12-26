"""Read the licensed USGS 3DEP bare earth that backs sf-elevation.bin.gz.
Keep every cell in the native horizontal frame. No image data or height
guesses. A missing cell remains missing for the existing ground fallback.
"""
from pathlib import Path
from hashlib import sha256
import json,sys,re
from functools import lru_cache
import numpy as np
import rasterio
from rasterio.windows import Window
from pyproj import Transformer
from scipy.ndimage import map_coordinates

ROOT=Path(__file__).resolve().parents[1]
NOTICE=ROOT/'public/data/sf/sf-elevation.NOTICE.txt'

@lru_cache(maxsize=None)
def verify(file):
    with open(file,'rb') as f:
        import hashlib
        digest=hashlib.file_digest(f,"sha256").hexdigest()
    assert f"{file.name}  sha256 {digest}" in NOTICE.read_text()
    return digest

def profiles(site,points):
    data=Path(json.loads((ROOT/'repo.local.json').read_text())['asset_root'])/'external/dem/1m'
    f=json.loads((ROOT/'records'/(site+'.json')).read_bytes())['frame']
    lon=f['center_lon']+points[:,0]/(f['m_per_deg_lon']*f['scale'])
    lat=f['center_lat']-points[:,1]/(f['m_per_deg_lat']*f['scale'])
    x,y=Transformer.from_crs('EPSG:4326','EPSG:26910',always_xy=True).transform(lon,lat)
    z=np.full(len(x),np.nan)
    inputs={}
    for name,digest in re.findall(r'  (USGS_1M_10_\w+_SanFrancisco_B23.tif)  sha256 (\w+)',NOTICE.read_text()):
        file=data/name
        if not file.is_file():continue
        with rasterio.open(file) as tif:
            assert tif.crs.to_epsg()==26910
            a,b=~tif.transform*(x,y)
            a-=.5;b-=.5
            keep=np.isfinite(a)&np.isfinite(b)&(a>=1)&(b>=1)&(a<tif.width-2)&(b<tif.height-2)&~np.isfinite(z)
            if not keep.any():continue
            inputs[name]=verify(file)
            a=a[keep];b=b[keep]
            u=int(a.min())-1;v=int(b.min())-1
            win=Window(u,v,int(a.max())-u+3,int(b.max())-v+3)
            h=tif.read(1,window=win,masked=True).astype('float64').filled(np.nan)
            z[keep]=map_coordinates(h,[b-v,a-u],order=1,mode='constant',cval=np.nan,prefilter=False)
    return z,dict(files=inputs,crs="EPSG:26910",vertical="NAVD88",cell_m=1,
        credit="USGS 3D Elevation Program 1 meter DEM, public domain",url="https://www.usgs.gov/3d-elevation-program",
        pixel_center=True,sampling="bilinear in UTM zone 10N; voids retain the underlying survey")

def stations(p,corridors,site):
    # Take the median of three traces to suppress isolated pole/curb samples.
    u=np.minimum(.85,np.min(corridors[:,6:8],axis=1)*.5)
    poses=np.vstack([p+offset*u[:,None]*corridors[:,2:4] for offset in [-1.,0.,1.]])
    z,proof=profiles(site,poses)
    z=np.median(z.reshape(3,-1),axis=0)
    proof['valid_stations']=int(np.count_nonzero(np.isfinite(z)))
    return z,proof

if __name__=='__main__':
    from level_sections import Grid,controls,read
    for i in sys.argv[1:] or '123456':
        name=f'place_{int(i):02}'
        folder=ROOT/'check/wing7'/name
        grid=Grid(read(folder/'elevation.json'))
        center=np.array(read(folder/'metadata.json')['origin_game_xyz'])[::2]
        c=controls(folder);c=c[np.linalg.norm(c[:,:2]-center,axis=1)<220.]
        measured,proof=stations(c[:,:2],c,name)
        orig=grid.map(c[:,:2])@grid.raw
        d=measured-orig
        print(name,len(d),proof['valid_stations'],np.round(np.nanpercentile(d,[0,5,50,95,100]),3),flush=True)
        if i=='3':
            for idx in [2,19,41,52,53,56]:
                sel=(c[:,-1]==idx);z=measured[sel];r=orig[sel]
                print(idx,len(z),np.round([z[0],z[-1],np.min(z),np.max(z),r[0],r[-1]],2),flush=True)
