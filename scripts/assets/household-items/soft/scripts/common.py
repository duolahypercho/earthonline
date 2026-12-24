"""Shared paths and Cycles-on-processor setup for the soft items."""
import bpy, os, sys, math
import numpy as np
from mathutils import Vector
SOFT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ROOT = os.path.dirname(SOFT)
ITEMS_SRC = os.path.join(ROOT, 'items', 'src-scripts')
W = os.path.join(SOFT, 'work'); R = os.path.join(SOFT, 'renders'); OUT = os.path.join(SOFT, 'out'); BL = os.path.join(SOFT, 'blend')
FAB = os.path.join(ROOT, 'pieces', 'fabrics')
def args(): return sys.argv[sys.argv.index('--') + 1:] if '--' in sys.argv else []
def cpu(samples=48, res=(1280, 800)):
    S = bpy.context.scene
    S.render.engine = 'CYCLES'; S.cycles.device = 'CPU'; S.cycles.samples = samples; S.cycles.use_denoising = True
    S.render.threads_mode = 'FIXED'; S.render.threads = 8
    S.render.resolution_x, S.render.resolution_y = res
    S.view_settings.view_transform = 'AgX'
    return S
