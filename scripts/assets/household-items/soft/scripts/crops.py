import bpy, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *
from tex import *
a = load(f'{ROOT}/pieces/surfaces/weathered_brown_planks/weathered_brown_planks_diff_4k.jpg')
save(area_down(a, 700, 700), W + '/planks.png')
