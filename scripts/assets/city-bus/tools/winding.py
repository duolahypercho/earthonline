"""Pieces whose triangles face against their own shading normals (a game that culls back faces would lose them).
.venv/bin/python tools/winding.py        reads game/bus.npz
"""
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
J = json.loads((ROOT / "game/bus.json").read_text())
Z = np.load(ROOT / "game/bus.npz")
bad = 0
for k, i in enumerate(J["pieces"]):
    p, n = Z[f"p{k}"], Z[f"n{k}"]
    g = np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0])
    a = np.linalg.norm(g, axis=1)
    against = ((g / np.maximum(a, 1e-12)[:, None] * n.mean(1)).sum(1) < -.05) & (a > 1e-10)
    share = a[against].sum() / max(a.sum(), 1e-12)
    if share > .002:
        bad += 1
        m = sorted({J["materials"][x] for x in np.unique(Z[f"m{k}"][against])})
        print(f"AGAINST {i['name']} [{i['part']}] {int(against.sum())} of {len(p)} triangles, {share * 100:.1f}% of the area", m[:4])
print("pieces with inside-out triangles:", bad, "of", len(J["pieces"]))
