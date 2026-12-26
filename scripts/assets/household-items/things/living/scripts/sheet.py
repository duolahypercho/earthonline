"""sheet.py out.jpg cell cols in... : a contact sheet (Blender's OpenImageIO)."""
import sys, OpenImageIO as oiio
a = sys.argv[sys.argv.index('--') + 1:]
out, cell, cols, files = a[0], int(a[1]), int(a[2]), a[3:]
rows = (len(files) + cols - 1) // cols
S = oiio.ImageBuf(oiio.ImageSpec(cols * cell + (cols - 1) * 8, rows * cell + (rows - 1) * 8, 3, 'uint8'))
oiio.ImageBufAlgo.fill(S, (1, 1, 1))
for i, f in enumerate(files):
    b = oiio.ImageBuf(f); s = b.spec()
    k = cell / max(s.width, s.height)
    b = oiio.ImageBufAlgo.channels(b, (0, 1, 2) if s.nchannels >= 3 else (0, 0, 0))
    r = oiio.ImageBufAlgo.resize(b, roi=oiio.ROI(0, int(s.width * k), 0, int(s.height * k), 0, 1, 0, 3))
    oiio.ImageBufAlgo.paste(S, (i % cols) * (cell + 8), (i // cols) * (cell + 8), 0, 0, r)
S.write(out)
