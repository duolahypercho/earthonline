"""Paths, picture IO (top row first) and the scans' board layout."""
import os, sys
import numpy as np
import OpenImageIO as oiio
FLOOR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ROOT = os.path.dirname(FLOOR)
DL = os.path.join(FLOOR, 'downloads'); W = os.path.join(FLOOR, 'work'); OUT = os.path.join(FLOOR, 'out'); R = os.path.join(FLOOR, 'renders')
SCANS = {'old_wooden_floor_01': 2.00, 'old_wooden_floor_02': 2.03}     # scanned width in metres, from the asset's page
LUMA = np.array([0.2126, 0.7152, 0.0722], np.float32)

def args(): return sys.argv[sys.argv.index('--') + 1:] if '--' in sys.argv else []

def load(path):
    buf = oiio.ImageBuf(path)
    a = buf.get_pixels(oiio.FLOAT)
    return np.ascontiguousarray(a[..., :3], np.float32)

def save(path, a, quality=95, sub='4:4:4'):
    h, w, n = a.shape
    spec = oiio.ImageSpec(w, h, n, 'uint8')
    spec.attribute('Compression', f'jpeg:{quality}'); spec.attribute('jpeg:subsampling', sub)
    out = oiio.ImageOutput.create(path)
    assert out.open(path, spec), oiio.geterror()
    assert out.write_image((np.clip(a, 0, 1) * 255 + 0.5).astype(np.uint8)), out.geterror()
    out.close()

def resize(a, w, h):
    a = np.ascontiguousarray(a, np.float32)
    spec = oiio.ImageSpec(a.shape[1], a.shape[0], a.shape[2], 'float')
    src = oiio.ImageBuf(spec); src.set_pixels(oiio.ROI(0, a.shape[1], 0, a.shape[0]), a)
    dst = oiio.ImageBufAlgo.resize(src, filtername='lanczos3', roi=oiio.ROI(0, w, 0, h, 0, 1, 0, a.shape[2]))
    return dst.get_pixels(oiio.FLOAT)

def lin(a): return np.where(a <= 0.04045, a / 12.92, ((a + 0.055) / 1.055) ** 2.4)
def srgb(a):
    a = np.clip(a, 0, 1)
    return np.where(a <= 0.0031308, a * 12.92, 1.055 * a ** (1 / 2.4) - 0.055)
