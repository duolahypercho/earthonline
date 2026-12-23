"""Writes the camera and part settings for render.py: python3 -I make.py"""
import json, os
H = os.path.dirname(os.path.abspath(__file__))


def v(name, eye, target, lens=50, amounts=None, res=(900, 900)):
    return dict(name=name, eye=eye, target=target, lens=lens, amounts=amounts or {}, res=list(res))


def put(item, views, **cfg):
    json.dump(dict(views=views, **cfg), open(f'{H}/{item}.json', 'w'), indent=1)


plate = lambda amounts=None, name='closed': v(name, [-0.13, -0.33, 0.06], [0, 0, 0], 105, amounts)
put('switch_plate', [plate(), plate({'toggle': 0.5}, 'half'), plate({'toggle': 1.0}, 'open'),
                     v('near', [0.22, -0.43, 0.13], [0, 0, 0], 50)], floor_z=-1.22, wall_y=0.0, light=0.9)
put('outlet_plate', [plate(), v('near', [0.22, -0.43, 0.13], [0, 0, 0], 50)], floor_z=-0.4, wall_y=0.0, light=0.9)


def doors(ids, t):
    return {i: t for i in ids}


def cab(item, ids, eye, target, lens, near_eye, near_target, **cfg):
    views = [v('closed', eye, target, lens), v('half', eye, target, lens, doors(ids, 0.5)), v('open', eye, target, lens, doors(ids, 1.0)),
             v('near', near_eye, near_target, 38)]
    put(item, views, **cfg)


cab('base_cabinet', ['door_L', 'door_R', 'drawer_L', 'drawer_R'], [-0.75, -1.75, 1.42], [0, -0.1, 0.43], 46,
    [0.30, -0.78, 0.98], [0.11, -0.3, 0.64], wall_y=0.31)
cab('sink_base', ['door_L', 'door_R'], [-0.8, -1.95, 1.42], [0, -0.1, 0.43], 46, [0.6, -0.75, 0.6], [0.36, -0.3, 0.2], wall_y=0.31)
cab('drawer_base', ['drawer_1', 'drawer_2', 'drawer_3', 'drawer_4'], [-0.65, -1.7, 1.42], [0, -0.15, 0.43], 50,
    [0.3, -0.76, 0.6], [0.1, -0.3, 0.3], wall_y=0.31)
cab('wall_cabinet', ['door_L', 'door_R'], [-0.7, -1.65, 0.20], [0, -0.05, 0.37], 46, [0.28, -0.63, -0.03], [0.07, -0.15, 0.13],
    wall_y=0.155, floor_z=-1.372)
put('counter_run', [v('closed', [-0.8, -1.65, 1.6], [0, 0, 0.92], 50), v('near', [0.85, -0.72, 1.2], [0.55, -0.27, 0.90], 40)], wall_y=0.31)
put('counter_sink', [v('closed', [-0.8, -1.65, 1.75], [0, 0, 0.92], 50)], wall_y=0.31)

fridge_ids = ['door_fresh', 'door_freezer']
put('fridge', [v('closed', [-1.35, -2.55, 1.50], [0.02, -0.1, 0.84], 55, res=(720, 960)),
               v('half', [-1.35, -2.55, 1.50], [0.05, -0.2, 0.84], 46, doors(fridge_ids, 0.45), res=(720, 960)),
               v('open', [-1.05, -2.65, 1.55], [0.10, -0.3, 0.84], 44, doors(fridge_ids, 1.0), res=(720, 960)),
               v('near', [-0.50, -0.90, 1.12], [-0.16, -0.385, 0.95], 34, res=(800, 800))], wall_y=0.40, light=1.1)
knobs = [f'knob_{k}' for k in range(5)]
half = dict(doors(knobs, 0.5), oven_door=0.5, drawer=0.5)
full = dict(doors(knobs, 1.0), oven_door=1.0, drawer=1.0)
put('range', [v('closed', [-0.95, -1.75, 1.50], [0, -0.05, 0.60], 50), v('half', [-0.95, -2.05, 1.50], [0, -0.2, 0.55], 48, half),
              v('open', [-0.95, -2.05, 1.50], [0, -0.25, 0.50], 46, full), v('near', [-0.50, -0.55, 1.26], [-0.14, -0.08, 0.91], 34)],
    wall_y=0.335, light=1.0)
Z, Y = 0.914, -0.008
sv = lambda name, eye, target, lens, amounts=None, **kw: v(name, [eye[0], eye[1] + Y, eye[2] + Z], [target[0], target[1] + Y, target[2] + Z], lens, amounts, **kw)
turned = {'lever': 1.0, 'spout': 1.0}
put('sink', [sv('closed', [-0.10, -0.80, 0.72], [0, 0.02, -0.03], 40, res=(1100, 800)),
             sv('half', [-0.10, -0.80, 0.72], [0, 0.02, -0.03], 40, {'lever': 0.5, 'spout': 0.5}, res=(1100, 800)),
             sv('open', [-0.10, -0.80, 0.72], [0, 0.02, -0.03], 40, turned, res=(1100, 800)),
             sv('near', [-0.22, -0.18, 0.42], [0.0, 0.08, 0.0], 36)], light=0.9)

tilts = {f'tilt_{i:02d}': 1.0 for i in range(48)}
bv = lambda name, amounts=None, eye=(-0.75, -2.0, 0.15), target=(0, 0, -0.02), lens=55: v(name, list(eye), list(target), lens, amounts, res=(850, 850))
put('mini_blind_122x107', [bv('closed', tilts), bv('rest'), bv('half', {'raise': 0.5}), bv('open', {'raise': 1.0}),
                           bv('near', None, (0.62, -0.52, -0.05), (0.40, -0.02, -0.22), 45)], floor_z=-1.6, wall_y=0.02, light=1.0)

# the second list
still = lambda item, eye, target, lens, near, ntarget, **cfg: put(item, [v('closed', eye, target, lens), v('near', near, ntarget, 45)], **cfg)
still('counter_short', [-0.6, -1.6, 1.6], [0, 0, 0.93], 60, [0.45, -0.68, 1.2], [0.1, -0.2, 0.91], wall_y=0.31)
still('cabinet_filler', [-0.55, -1.7, 1.3], [0, -0.2, 0.45], 50, [-0.2, -0.75, 0.55], [0, -0.28, 0.25], wall_y=0.31)
still('furnace_grille', [-1.1, -2.6, 0.35], [0, 0, 0], 55, [-0.25, -0.55, 0.52], [0.02, 0, 0.36], wall_y=0.0, floor_z=-0.94)
still('dish_rack', [-0.55, -0.75, 0.58], [0, 0, 0.08], 55, [-0.28, -0.42, 0.34], [-0.02, 0, 0.09])
still('kettle', [-0.30, -0.75, 0.45], [0, 0, 0.10], 65, [-0.22, -0.40, 0.28], [-0.02, 0, 0.10])
still('mail_pile', [-0.06, -0.48, 0.66], [0, -0.01, 0], 55, [0.02, -0.29, 0.30], [0.01, -0.055, 0.005])
still('books_stack', [-0.42, -0.75, 0.42], [0, 0, 0.07], 65, [-0.16, -0.42, 0.20], [-0.01, -0.08, 0.075])

# the last items
lv = lambda name, amounts=None: v(name, [-0.55, -1.35, 0.72], [0.02, 0, 0.31], 55, amounts, res=(850, 850))
put('table_lamp_cloth_shade', [lv('closed'), lv('half', {'switch': 0.5}), lv('open', {'switch': 1.0}), v('near', [-0.05, -0.52, 0.56], [0.03, 0, 0.38], 45)])
still('laundry_line', [-1.7, -4.3, 1.55], [0, 0, 0.98], 50, [-1.20, -0.55, 1.78], [-0.92, 0, 1.76])
still('area_drain', [-0.10, -0.24, 0.30], [0, 0, 0], 60, [0.02, -0.08, 0.14], [-0.01, -0.005, 0])
still('stool', [-0.75, -1.15, 0.85], [0, 0, 0.22], 60, [-0.22, -0.40, 0.66], [0, -0.02, 0.42])
still('ladder', [-1.9, -2.9, 1.45], [0, 0.15, 0.90], 50, [-0.50, -0.60, 0.80], [-0.02, 0.05, 0.56], wall_y=0.47)

# bathroom, grill, cord
def moving(item, ids, eye, target, lens, near, ntarget, **cfg):
    put(item, [v('closed', eye, target, lens), v('half', eye, target, lens, doors(ids, 0.5)), v('open', eye, target, lens, doors(ids, 1.0)), v('near', near, ntarget, 45)], **cfg)


moving('bathtub_alcove', ['valve_hot', 'valve_cold'], [-1.25, -1.85, 1.50], [0.02, 0, 0.28], 48, [0.05, -0.55, 1.05], [0.55, 0.05, 0.28], wall_y=0.381)
still('shower_rail_curtain', [-0.5, -3.4, 1.45], [0, -0.2, 1.05], 55, [-0.15, -0.95, 0.60], [-0.40, -0.21, 0.30], wall_y=0.381)
moving('toilet_two_piece', ['seat', 'lid', 'lever'], [-0.95, -1.45, 1.20], [0, 0, 0.36], 55, [-0.35, -0.85, 1.00], [0, -0.05, 0.36], wall_y=0.359)
moving('basin_wall_or_pedestal', ['tap_hot', 'tap_cold'], [-0.85, -1.60, 1.45], [0, 0, 0.55], 50, [-0.22, -0.50, 1.27], [0.0, 0.05, 0.88], wall_y=0.223)
moving('medicine_cabinet', ['mirror_door'], [-0.55, -1.30, 0.15], [0, -0.05, 0], 60, [0.10, -0.50, -0.12], [-0.02, -0.11, -0.22], wall_y=0.0, floor_z=-1.45)
still('towel_on_bar', [-0.65, -1.25, 0.25], [0, -0.06, 0], 60, [-0.20, -0.55, 0.20], [-0.05, -0.1, -0.03], wall_y=0.0, floor_z=-1.0)
still('bath_mat', [-0.45, -0.80, 0.70], [0, 0, 0], 60, [0.10, -0.45, 0.28], [0.22, -0.14, 0])
still('toilet_roll_holder', [-0.22, -0.48, 0.14], [0, -0.05, 0], 70, [0.16, -0.34, 0.08], [0, -0.07, 0], wall_y=0.0, floor_z=-0.66)
moving('grill', ['lid'], [-1.25, -2.10, 1.45], [0, 0, 0.58], 55, [-0.45, -0.75, 1.25], [0, 0, 0.64])
put('cord_lamp_to_socket', [v('closed', [-0.75, -0.55, 0.12], [0, 0.14, -0.20], 55), v('near', [-0.22, -0.02, -0.20], [0, 0.2, -0.33], 45)], wall_y=0.22, floor_z=-0.616)
