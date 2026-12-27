"""Sectional garage door with a row of small panes in the top section. blender -b ... --python door_glazed.py"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.dont_write_bytecode = True
from common import *
import door as D

if __name__ == '__main__':
    run('garage_door_glazed', [spec('garage_door_glazed', lambda m: D.make(m, glazed=True), lambda c: D.paint(c, glazed=True, item='garage_door_glazed', seed=2300), D.box,
        'modelled from scratch: the sectional door with eight small dark panes across the top section, neutral pale paint',
        dict(leaf='2.44 x 2.13 m (8 x 7 ft), refs/REFS.md [E] https://www.homedepot.com/c/ab/what-are-the-standard-garage-door-sizes/9ba683603be9fa5395fab901c8f64dae',
             panes='eight, about %.3f x %.3f m; manufacturer pane size not found, arrangement from refs a_fronts l68332860 (look only)' % (D.PANE_W, D.PANE_Z[1] - D.PANE_Z[0])),
        dict(sag_mm=7, sheet_wave_mm=1.6, dent_mm=20, crease_mm=6),
        'door_glazed.py', 'floor centre; the face of the leaf is at z = 0 in GLB, trim stands 45 mm proud (+Z)', parts=D.parts,
        extra=dict(panes='opaque dark glossy material, no see-through', tint='paint is neutral pale; multiply by the house colour'), scans=['rust'])])
