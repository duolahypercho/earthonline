"""Every scanned board the atlas can draw from, numbered by its place in the list, for choosing by eye. -> work/boards_N.jpg"""
import os, sys, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *
from spec import *
from scans import cut_boards
boards = cut_boards()
# 5 x 7 pixel digits
D = {'0': '111101101101111', '1': '010110010010111', '2': '111001111100111', '3': '111001111001111', '4': '101101111001001',
     '5': '111100111001111', '6': '111100111101111', '7': '111001001001001', '8': '111101111101111', '9': '111101111001111'}
def stamp(img, x, y, text):
    for k, ch in enumerate(text):
        g = np.array([int(c) for c in D[ch]]).reshape(5, 3)
        g = np.kron(g, np.ones((5, 5)))
        img[y:y + 25, x + k * 20:x + k * 20 + 15] = g[..., None]
PER = 30
for page in range((len(boards) + PER - 1) // PER):
    img = np.full((PER * 72, 1860, 3), 0.25, np.float32)
    for i, b in enumerate(boards[page * PER:(page + 1) * PER]):
        a = b['a']
        # one tone for looking: only the figure differs
        a = a * (np.array([0.17, 0.08, 0.03], np.float32) / a.mean((0, 1)))
        w = min(a.shape[1], 1780)
        img[i * 72 + 2:i * 72 + 2 + a.shape[0], 70:70 + w] = srgb(a[:, :w])
        stamp(img, 4, i * 72 + 22, str(page * PER + i))
    save(f'{W}/boards_{page}.jpg', img, 90)
print('boards', len(boards), 'pages', (len(boards) + PER - 1) // PER)
