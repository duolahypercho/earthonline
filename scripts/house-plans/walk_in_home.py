"""One walk-in home for two-storey 1930s-40s stucco row houses: garage below, living floor above.

A `fixed`, `opt_in` record for build-house-plans.py (which appends it to the drafted plans).
Plan metres: x along the front from the left party wall seen from the street, y back from the
front face, heights above the storey's floor. Every place is derived from the named sizes
below. It is a typical layout, not a survey of any house.

Sources: [A] SF Planning Sunset historic context statement (lot 25 x 120 ft, storeys);
[B] California Residential Code R311 (stairs); [C] bobvila.com / angi.com door sizes;
[I] a WM 623 stock baseboard; [J] homeguide.com switch height; [K] bobvila.com cabinet sizes;
[L] maytag.com refrigerator widths; [O] UNC Charlotte housing guide (sofa, table heights);
[KIT] the facade the game draws (eo-kit archetypes/stucco_row.rs, the open-stair front);
FTC consumer guide "Shopping for light bulbs" (60 W incandescent = 800 lm);
M. Charity's blackbody table (2700 K, 2 deg, linear RGB).
"""
import math

# ---- the three numbers a fit count may change --------------------------------------------
WIDTH = 7.40          # plan width; 95 % of the measured outlines are at least this wide
DEPTH = 14.30         # plan depth; the back wall must land within EXIT_TOL of the house's
LOT_WIDTH = 7.62      # [A] 25 ft lot: places the front window, which the facade draws

# ---- the facade the game draws [KIT] -----------------------------------------------------
END_PIER = 0.14                   # DOELGER_END_PIER_M
ENTRY_BAY = 1.94                  # min(1.94, 0.34 * (front - 2 * END_PIER))
STAIR_OPENING = 1.52              # DOELGER_OPEN_STAIR_W_M
CHEEK = 0.12                      # enterable_plans CHEEK_M
DOOR_DEPTH = 14 * 0.255 + 0.85    # fit_doelger_stair: 14 treads and the landing
SILL = 2.78                       # DOELGER_GROUND_STOREY_M: the porch rise
FRONT_LEAF = 0.96                 # add_sunset_open_stair_alcove leaf width
GARAGE_DOOR = 2.70                # DOELGER_GARAGE_WIDTH_M
BAY_DEPTH = 0.50                  # middle of the canted bay's 0.36-0.65 m
BAY_PANE = 3.90                   # its centre pane, 3.70-4.16 m over those depths
BAY_SILL, BAY_HEAD = 0.55, 2.55   # 0.52 / 2.58 and half of the 0.06 m sash

# ---- building sizes ----------------------------------------------------------------------
EXT = 0.28                        # outer wall (the other plans and the kit shell)
PART = 0.12                       # partition
LIVING_H = 2.67                   # [A] living storey floor to floor
DOOR_W = 0.813                    # [C] 32 in interior door
CLOSET_W = 0.711                  # [C] 28 in (validate.py takes no door under 0.70)
DOOR_H = 2.03                     # [C] 80 in
BASEBOARD = 0.083                 # [I]
SWITCH_H = 1.22                   # [J] 48 in
STAIR_W = 0.95                    # [B] at least 0.914
RISERS = 15                       # [B] riser at most 0.197: 15 for SILL
TREAD = 0.264                     # [B] at least 0.254
LANDING = 1.00                    # [B] at least 0.914
HALL_W = 1.04                     # [B] at least 0.914
EXIT_TOL = 0.35                   # an exit's hole reaches 0.63 m in from the outline (add_plan_exits)

# ---- derived places ----------------------------------------------------------------------
X0, X1 = EXT, WIDTH - EXT
Y1 = DEPTH - EXT
DOOR_X = END_PIER + ENTRY_BAY / 2
PORCH_X1 = DOOR_X + STAIR_OPENING / 2 + CHEEK      # left column: porch, entry, bath, closet
FRONT_X0 = PORCH_X1 + PART                         # living room and hall start here
ENTRY_Y0 = DOOR_DEPTH + PART
LIVING_Y1 = ENTRY_Y0 + 1.16
MID_Y0 = LIVING_Y1 + PART
HALL_X1 = FRONT_X0 + HALL_W
STAIR_X0 = X1 - STAIR_W
FLIGHT_Y1 = MID_Y0 + (RISERS - 1) * TREAD
CROSS_Y1 = FLIGHT_Y1 + LANDING + 0.08              # the hall's crosspiece behind the dining room
BACK_Y0 = CROSS_Y1 + PART                          # kitchen and bedroom
KITCHEN_X1 = X0 + 3.62
BATH_Y1 = MID_Y0 + 2.40
EXIT_X = X0 + 0.70                                 # both back doors
BAY_X = END_PIER + ENTRY_BAY + (LOT_WIDTH - 2 * END_PIER - ENTRY_BAY) / 2
assert STAIR_X0 - PART - (HALL_X1 + PART) >= 2.4, 'too narrow for the dining room'
assert Y1 - BACK_Y0 >= 3.0, 'too shallow for the kitchen'

# ---- items: (x, y, height) from items/out and hard/out meta, floor-centre origin ----------
SIZES = {
    'base_cabinet': (0.762, 0.639, 0.876),
    'switch_plate': (0.070, 0.0173, 0.114),
    'table_low_wood': (0.916, 0.440, 0.533),
    'chair_wood_white': (0.432, 0.540, 0.957),
    'chair_wood_ladderback_blue': (0.503, 0.520, 0.993),
    'nightstand_painted': (0.505, 0.509, 0.616),
    'picture_frame_white_wide': (0.752, 0.033, 0.500),
    'cardboard_box_taped': (0.387, 0.516, 0.342),
    'basket_wicker_shallow': (0.383, 0.295, 0.117),
    'broom_push_leaning': (0.416, 0.567, 1.198),
    'alarm_clock_twin_bell': (0.132, 0.067, 0.174),
    'cutting_board_wood': (0.450, 0.247, 0.041),
    'pot_enamel': (0.263, 0.181, 0.178),
    'watering_can_galvanised': (0.191, 0.452, 0.197),
    'dustpan_painted': (0.332, 0.368, 0.100),
}
CABINET_BACK = 0.305              # base_cabinet bounds: origin to its back
# Not made yet: room kept for them. Range width, fridge depth: not found (nearest [K]/[L]).
WAITING = {
    'couch': (2.13, 0.86, 0.85),          # [O]
    'tv_stand': (1.10, 0.45, 0.55),       # not found
    'table_lamp': (0.30, 0.30, 0.55),     # not found
    'ceiling_lamp': (0.30, 0.30, 0.15),   # not found
    'dining_table': (1.20, 0.80, 0.74),   # height [O]; top not found
    'fridge': (0.762, 0.635, 1.65),       # width [L]; depth [K] counter; height not found
    'range': (0.762, 0.635, 0.914),       # height [K] counter
}

# hard/out/base_cabinet/parts.json: id, nodes, motion, handle, prompt, seconds
CABINET_PARTS = [
    ('door_L', {'type': 'hinge', 'pivot': [-0.357, -0.291, 0.117], 'axis': [0, 0, 1], 'open_deg': -95.0},
     [-0.053, -0.335, 0.588], 'Open cupboard', 0.6),
    ('door_R', {'type': 'hinge', 'pivot': [0.357, -0.291, 0.117], 'axis': [0, 0, 1], 'open_deg': 95.0},
     [0.059, -0.335, 0.581], 'Open cupboard', 0.6),
    ('drawer_L', {'type': 'slide', 'offset': [0, -0.38, 0]}, [-0.184, -0.335, 0.7745], 'Open drawer', 0.55),
    ('drawer_R', {'type': 'slide', 'offset': [0, -0.38, 0]}, [0.184, -0.335, 0.7745], 'Open drawer', 0.55),
]
# hard/out/switch_plate/parts.json
TOGGLE = ({'type': 'hinge', 'pivot': [0, -0.0022, 0], 'axis': [1, 0, 0], 'open_deg': -48.0}, [0, -0.0155, -0.0075])

LUMENS = 800.0                    # FTC: a 60 W incandescent
WARM_2700K = [1.0, 0.425, 0.0889]
BULB_R = 0.030                    # A19: 19/8 in across


def r(v):
    return round(v, 4)


def rect(x0, y0, x1, y1):
    return [r(x0), r(y0), r(x1), r(y1)]


def room(id_, kind, box, *extra):
    q = {'id': id_, 'kind': kind, 'rect': box}
    if extra:
        q['extra_rects'] = list(extra)
    return q


def door(id_, frm, to, at, width, axis, face, kind='interior', into=None, height=DOOR_H):
    """`face`: the wall's near face across the doorway; the far one is a partition on."""
    d = {'id': id_, 'from': frm, 'to': to, 'at': [r(at[0]), r(at[1])], 'width_m': r(width), 'type': kind,
         'axis': axis, 'wall_faces_m': [r(face), r(face + PART)], 'height_m': height}
    if into:
        d['swing_into'] = into
    return d


def window(id_, room_, wall, at, width, sill, head):
    return {'id': id_, 'room': room_, 'wall': wall, 'at': [r(at)], 'width_m': width, 'sill_m': sill,
            'head_m': head, 'faces': 'outside'}


def levels():
    # no room stands in the porch recess (x < PORCH_X1, y < DOOR_DEPTH): it is outdoors, the facade's
    flight = rect(STAIR_X0, MID_Y0, X1, FLIGHT_Y1)
    garage = {
        'height_m': SILL,
        'rooms': [
            room('garage', 'garage', rect(FRONT_X0, X0, X1, ENTRY_Y0 + 0.16),
                 rect(X0, ENTRY_Y0, FRONT_X0, Y1), rect(FRONT_X0, ENTRY_Y0 + 0.16, STAIR_X0 - PART, Y1),
                 rect(STAIR_X0 - PART, FLIGHT_Y1 + PART, X1, Y1)),
            room('stair_bottom', 'landing', rect(STAIR_X0, MID_Y0 - LANDING, X1, MID_Y0)),
            room('stair', 'stair', flight),
        ],
        'doors': [
            door('garage_door', 'outside', 'garage', (BAY_X, EXT / 2), GARAGE_DOOR, 'y', 0.0, 'vehicle'),
            door('stair_door_below', 'garage', 'stair_bottom', (STAIR_X0 - PART / 2, MID_Y0 - LANDING / 2), DOOR_W, 'x',
                 STAIR_X0 - PART, into='garage'),
        ],
        'stairs': [{'id': 'inside_stair', 'rect': flight, 'rises_from_level': 0, 'to_level': 1, 'run': '+y',
                    'risers': RISERS, 'riser_m': SILL / RISERS, 'tread_m': TREAD, 'width_m': STAIR_W,
                    'from_room': 'stair', 'bottom_landing': 'stair_bottom', 'top_landing': 'stair_top',
                    'upper_void': 'stair_void'}],
        'windows': [],
    }
    living = {
        'height_m': LIVING_H,
        'rooms': [
            room('living', 'living', rect(FRONT_X0, X0, X1, LIVING_Y1)),
            room('entry', 'entry', rect(X0, ENTRY_Y0, PORCH_X1, LIVING_Y1)),
            room('bath', 'bath', rect(X0, MID_Y0, PORCH_X1, BATH_Y1)),
            room('closet', 'storage', rect(X0, BATH_Y1 + PART, PORCH_X1, CROSS_Y1)),
            room('hall', 'hall', rect(FRONT_X0, MID_Y0, HALL_X1, CROSS_Y1),
                 rect(HALL_X1, FLIGHT_Y1, STAIR_X0 - PART, CROSS_Y1)),
            room('dining', 'dining', rect(HALL_X1 + PART, MID_Y0, STAIR_X0 - PART, FLIGHT_Y1 - PART)),
            room('stair_void', 'stair', flight),
            room('stair_top', 'landing', rect(STAIR_X0, FLIGHT_Y1, X1, CROSS_Y1)),
            room('kitchen', 'kitchen', rect(X0, BACK_Y0, KITCHEN_X1, Y1)),
            room('bedroom', 'bedroom', rect(KITCHEN_X1 + PART, BACK_Y0, X1, Y1)),
        ],
        'doors': [
            door('front_door', 'outside', 'entry', (DOOR_X, DOOR_DEPTH), FRONT_LEAF, 'y', DOOR_DEPTH, 'entry'),
            door('entry_living', 'entry', 'living', (FRONT_X0 - PART / 2, ENTRY_Y0 + 0.58), 1.0, 'x', PORCH_X1,
                 'open_passage'),
            door('living_hall', 'living', 'hall', (FRONT_X0 + HALL_W / 2, LIVING_Y1 + PART / 2), 0.92, 'y',
                 LIVING_Y1, 'open_passage'),
            door('living_dining', 'living', 'dining', ((HALL_X1 + PART + STAIR_X0 - PART) / 2, LIVING_Y1 + PART / 2),
                 1.8, 'y', LIVING_Y1, 'open_passage'),
            door('bath_door', 'hall', 'bath', (PORCH_X1 + PART / 2, MID_Y0 + 0.75), DOOR_W, 'x', PORCH_X1, into='bath'),
            door('closet_door', 'hall', 'closet', (PORCH_X1 + PART / 2, BATH_Y1 + PART + 0.9), CLOSET_W, 'x',
                 PORCH_X1, into='closet'),
            door('kitchen_door', 'hall', 'kitchen', (FRONT_X0 + HALL_W / 2, CROSS_Y1 + PART / 2), DOOR_W, 'y',
                 CROSS_Y1, into='kitchen'),
            door('bedroom_door', 'hall', 'bedroom', (KITCHEN_X1 + PART + 0.62, CROSS_Y1 + PART / 2), DOOR_W, 'y',
                 CROSS_Y1, into='bedroom'),
            door('stair_door', 'hall', 'stair_top', (STAIR_X0 - PART / 2, (FLIGHT_Y1 + CROSS_Y1) / 2), DOOR_W, 'x',
                 STAIR_X0 - PART, into='hall'),
        ],
        'stairs': [],
        'windows': [
            window('living_window', 'living', 'front', BAY_X, BAY_PANE, BAY_SILL, BAY_HEAD),
            # rear windows: the facade decides; sizes not found
            window('kitchen_window', 'kitchen', 'back', KITCHEN_X1 - 1.10, 0.90, 1.07, 2.07),
            window('bedroom_window', 'bedroom', 'back', (KITCHEN_X1 + X1) / 2, 1.20, 0.90, 2.07),
        ],
    }
    return [garage, living]


def furnish():
    """Placements (a fixed list, set the way people leave things), lamps and moving parts."""
    placements, lamps, parts = [], [], []

    def put(id_, asset, level, room_, x, y, z=0.0, yaw=0.0):
        q = {'id': id_, 'asset': 'items/' + asset, 'level': level, 'at': [r(x), r(y), r(z)], 'room': room_}
        if yaw:
            q['yaw_deg'] = yaw
        if asset in WAITING:
            q['state'] = 'waiting'
        placements.append(q)

    # living room: seating on the right party wall, the way in along the left
    sofa_x = X1 - WAITING['couch'][1] / 2 - 0.03
    put('sofa', 'couch', 1, 'living', sofa_x, 2.75, yaw=-88.5)
    put('coffee_table', 'table_low_wood', 1, 'living', sofa_x - 1.02, 2.88, yaw=83.0)
    put('table_basket', 'basket_wicker_shallow', 1, 'living', sofa_x - 1.05, 3.08, 0.533, 61.0)
    put('lamp_table', 'nightstand_painted', 1, 'living', X1 - 0.29, 1.28, yaw=-84.0)
    put('living_table_lamp', 'table_lamp', 1, 'living', X1 - 0.30, 1.30, 0.616)
    put('wall_picture', 'picture_frame_white_wide', 1, 'living', X1 - 0.02, 2.66, 1.42, -90.0)
    put('tv', 'tv_stand', 1, 'living', FRONT_X0 + 0.25, 2.55, yaw=93.0)
    put('window_chair', 'chair_wood_white', 1, 'living', FRONT_X0 + 0.85, 1.05, yaw=148.0)
    put('window_box', 'cardboard_box_taped', 1, 'living', FRONT_X0 + 0.27, 0.62, yaw=12.0)
    # entry: the front door's swing takes most of it
    put('entry_basket', 'basket_wicker_shallow', 1, 'entry', X0 + 0.16, LIVING_Y1 - 0.22, yaw=94.0)
    # dining, seen from the living room
    put('table', 'dining_table', 1, 'dining', HALL_X1 + PART + 1.35, MID_Y0 + 1.75, yaw=92.0)
    put('dining_chair_a', 'chair_wood_ladderback_blue', 1, 'dining', HALL_X1 + PART + 0.53, MID_Y0 + 1.45, yaw=64.0)
    put('dining_chair_b', 'chair_wood_white', 1, 'dining', HALL_X1 + PART + 2.10, MID_Y0 + 2.05, yaw=-101.0)
    # kitchen: sink run and range on the back wall beside the back door
    back = Y1 - CABINET_BACK
    cab_w = SIZES['base_cabinet'][0]
    cab_a = EXIT_X + 0.60 + cab_w / 2
    cabinets = [('cabinet_a', cab_a), ('cabinet_b', KITCHEN_X1 - cab_w / 2 - 0.01)]
    for id_, x in cabinets:
        put(id_, 'base_cabinet', 1, 'kitchen', x, back)
    put('range', 'range', 1, 'kitchen', cab_a + cab_w + 0.006, Y1 - WAITING['range'][1] / 2)
    put('pot', 'pot_enamel', 1, 'kitchen', cab_a + cab_w - 0.14, Y1 - 0.42, 0.914, 23.0)
    put('board', 'cutting_board_wood', 1, 'kitchen', cab_a - 0.06, back - 0.08, 0.876, -7.0)
    put('fridge', 'fridge', 1, 'kitchen', X0 + WAITING['fridge'][1] / 2 + 0.02, BACK_Y0 + 0.44, yaw=90.0)
    put('kitchen_chair', 'chair_wood_ladderback_blue', 1, 'kitchen', KITCHEN_X1 - 0.42, BACK_Y0 + 1.05, yaw=-58.0)
    put('broom', 'broom_push_leaning', 1, 'kitchen', X0 + 0.30, BACK_Y0 + 1.45, yaw=90.0)
    put('can', 'watering_can_galvanised', 1, 'kitchen', X0 + 0.14, BACK_Y0 + 1.95, yaw=16.0)
    # bedroom and garage: only what already exists
    put('nightstand', 'nightstand_painted', 1, 'bedroom', X1 - 0.30, Y1 - 0.29, yaw=-4.0)
    put('clock', 'alarm_clock_twin_bell', 1, 'bedroom', X1 - 0.34, Y1 - 0.30, 0.616, -27.0)
    put('garage_box_a', 'cardboard_box_taped', 0, 'garage', X1 - 0.34, Y1 - 0.40, yaw=8.0)
    put('garage_box_b', 'cardboard_box_taped', 0, 'garage', X1 - 0.31, Y1 - 0.43, 0.342, -14.0)
    put('garage_dustpan', 'dustpan_painted', 0, 'garage', X1 - 0.90, Y1 - 0.30, yaw=31.0)
    # fixtures: switches and ceiling lamps
    put('switch_entry', 'switch_plate', 1, 'entry', X0, ENTRY_Y0 + 0.55, SWITCH_H, 90.0)
    put('switch_kitchen', 'switch_plate', 1, 'kitchen', FRONT_X0 + HALL_W / 2 - 0.62, BACK_Y0, SWITCH_H, 180.0)
    put('switch_hall', 'switch_plate', 1, 'hall', FRONT_X0, MID_Y0 + 1.55, SWITCH_H, 90.0)
    ceiling = LIVING_H - 0.22
    put('hall_fixture', 'ceiling_lamp', 1, 'hall', FRONT_X0 + HALL_W / 2, MID_Y0 + 2.2, ceiling)
    put('kitchen_fixture', 'ceiling_lamp', 1, 'kitchen', (X0 + KITCHEN_X1) / 2, (BACK_Y0 + Y1) / 2, ceiling)

    at = {p['id']: p['at'] for p in placements}
    candela = round(LUMENS / (4 * math.pi), 1)
    for id_, owner, lift in (('living_light', 'living_table_lamp', 0.40), ('hall_light', 'hall_fixture', 0.0),
                             ('kitchen_light', 'kitchen_fixture', 0.0)):
        x, y, z = at[owner]
        lamps.append({'id': id_, 'level': 1, 'at': [x, y, r(z + lift)], 'color': WARM_2700K, 'candela': candela,
                      'radius_m': BULB_R, 'belongs_to': owner})

    for id_, _ in cabinets:
        for node, motion, handle, prompt, seconds in CABINET_PARTS:
            parts.append({'id': f'{id_}_{node}', 'level': 1, 'placement': id_, 'nodes': [node], 'motion': motion,
                          'handle': handle, 'prompt': prompt, 'seconds': seconds, 'collider': True})
    for plate, lamp in (('switch_entry', 'living_light'), ('switch_hall', 'hall_light'),
                        ('switch_kitchen', 'kitchen_light')):
        parts.append({'id': f'{plate}_toggle', 'level': 1, 'placement': plate, 'nodes': ['toggle'],
                      'motion': TOGGLE[0], 'handle': TOGGLE[1], 'prompt': 'Flip switch', 'seconds': 0.12,
                      'drives': [lamp]})
    # the back doors' leaves (the game draws a plain 0.9 m leaf mid-wall), swinging in
    for id_, level, prompt in (('back_door', 1, 'Open back door'), ('yard_door', 0, 'Open yard door')):
        hinge = [r(EXIT_X - 0.45), r(DEPTH - EXT / 2), 0.0]
        parts.append({'id': id_, 'level': level, 'motion': {'type': 'hinge', 'pivot': hinge, 'open_deg': -93.0},
                      'handle': [r(EXIT_X + 0.34), r(DEPTH - EXT / 2 - 0.05), 0.914], 'prompt': prompt,
                      'seconds': 0.9, 'collider': True})
    return placements, lamps, parts


def needs():
    return {
        'clear_width_m': WIDTH,
        'clear_depth_m': r(DEPTH - EXT),
        'sill_m': [r(SILL - 0.08), r(SILL + 0.08)],
        'door_offset_m': [-0.05, 0.05],     # the plan stands against the party wall on the door's side
        'door_depth_m': [-0.1, 0.1],
        'openings': [{'id': 'living_bay', 'level': 1, 'at': [r(BAY_X), -BAY_DEPTH], 'width_m': BAY_PANE,
                      'sill_m': BAY_SILL, 'head_m': BAY_HEAD, 'position_tolerance_m': 0.25, 'size_tolerance_m': 0.35}],
        'exits': [{'id': 'kitchen_exit', 'level': 1, 'at': [r(EXIT_X), DEPTH], 'position_tolerance_m': EXIT_TOL,
                   'part': 'back_door'},
                  {'id': 'yard_exit', 'level': 0, 'at': [r(EXIT_X), DEPTH], 'position_tolerance_m': EXIT_TOL,
                   'part': 'yard_door'}],
    }


def finishes():
    # floors by use; wall paint sampled (uncalibrated) from a lit painted wall in the reference set
    floors = {'living': 'oak strip, 57 mm', 'dining': 'oak strip, 57 mm', 'hall': 'oak strip, 57 mm',
              'bedroom': 'fir plank, 76 mm', 'entry': 'oak strip, 57 mm', 'landing': 'fir plank, 76 mm',
              'stair': 'fir plank, 76 mm', 'kitchen': 'sheet linoleum', 'bath': 'unglazed hexagonal tile, 25 mm',
              'storage': 'fir plank, 76 mm', 'garage': 'sealed concrete'}
    by_kind = {k: {'floor': v, 'wall_color_srgb': '#C2C0BC',
                   'base_trim_height_m': 0.0 if k in ('garage', 'stair') else BASEBOARD}
               for k, v in floors.items()}
    return [{'name': 'repainted, old floors', 'by_kind': by_kind}]


def plans():
    placements, lamps, parts = furnish()
    return [{
        'id': 'walk-in-stucco-home', 'name': 'Stucco row home over its garage', 'archetype': 'stucco-row',
        'era': '1930s-40s, altered', 'storeys': 2, 'front_width_m': WIDTH, 'depth_m': DEPTH,
        'exterior_wall_m': EXT, 'partition_m': PART, 'selection_weight': 0.0, 'opt_in': True, 'fixed': True,
        'needs': needs(), 'levels': levels(), 'finishes': finishes(),
        'placements': placements, 'lamps': lamps, 'parts': parts,
    }]
