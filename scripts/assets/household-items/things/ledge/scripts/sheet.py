"""Contact sheet: sh blender.sh sheet.py OUT.jpg COLS IMG..."""
import os, sys, OpenImageIO as oiio
a = sys.argv[sys.argv.index('--') + 1:]
out, cols, fs = a[0], int(a[1]), a[2:]
W, H, LAB = 480, 360, 22
S = oiio.ImageBuf(oiio.ImageSpec(W * cols, ((len(fs) + cols - 1) // cols) * (H + LAB), 3, 'uint8'))
oiio.ImageBufAlgo.fill(S, (1, 1, 1))
for i, f in enumerate(fs):
    x, y = (i % cols) * W, (i // cols) * (H + LAB)
    b = oiio.ImageBuf(f); b = oiio.ImageBufAlgo.channels(b, (0, 1, 2)); s = b.spec()
    q = min(W / s.width, H / s.height); w, h = int(s.width * q), int(s.height * q)
    b = oiio.ImageBufAlgo.resize(b, roi=oiio.ROI(0, w, 0, h, 0, 1, 0, 3))
    oiio.ImageBufAlgo.paste(S, x, y + LAB, 0, 0, b)
    oiio.ImageBufAlgo.render_text(S, x + 4, y + 16, os.path.basename(f), 15, '', (0, 0, 0))
S.specmod().attribute('Compression', 'jpeg:88')
S.write(out)
