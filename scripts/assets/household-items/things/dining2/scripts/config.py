import os

# The working root holds pieces/ and items/. Set ITEMS_ROOT; else two folders above this script.
ROOT = os.environ.get('ITEMS_ROOT') or os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
MODELS = os.path.join(ROOT, 'pieces', 'models')
OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'out')

# item -> source scan, scale, material names (source material -> shared-engine tag name), and words for the table.
def cfg(src, mats, scale=1.0, size_note='not verified (scan size kept)', loader='prop', collide='box', extra=None):
    d = dict(src=src, mats=mats, scale=scale, size_note=size_note, loader=loader, collide=collide)
    d.update(extra or {})
    return d

ITEMS = {
    'cardboard_box_taped': cfg('cardboard_box_01', {'cardboard_box_01': 'box_cardboard:interior'}),
    'chair_wood_white': cfg('painted_wooden_chair_01', {'painted_wooden_chair_01': 'chair_paint:wood:interior'},
        size_note='kept: seat 0.45 m matches the 18 in (0.457 m) typical dining seat (Wayfair size guide)', collide='chair'),
    'chair_wood_ladderback_blue': cfg('painted_wooden_chair_02', {'painted_wooden_chair_02': 'chair_paint:wood:interior'}, scale=0.786,
        size_note='corrected x0.786: scan seat top 0.585 m, now 0.46 m, typical dining seat 18 in (Wayfair size guide)', collide='chair'),
    'table_low_wood': cfg('small_wooden_table_01', {'small_wooden_table_01': 'table:wood:interior'}),
    'nightstand_painted': cfg('painted_wooden_nightstand', {'painted_wooden_nightstand': 'nightstand:wood:interior'}, loader='hero',
        size_note='kept: 0.62 m high, near the 26 in (0.66 m) bedside table (Bassett size guide)',
        extra={'parts': {'drawer': ['painted_wooden_nightstand_drawer']}}),
    'pot_enamel': cfg('pot_enamel_01', {'pot_enamel_01': 'pot:painted-metal:interior'}, loader='hero', extra={'parts': {'lid': ['pot_enamel_01_lid']}}),
    'alarm_clock_twin_bell': cfg('alarm_clock_01', {'alarm_clock_01': 'clock_body:painted-metal:interior', 'alarm_clock_01_Glass': 'clock_face:clear-glass'},
        loader='hero', size_note='kept: 0.13 x 0.17 x 0.07 m, listed twin-bell clocks are 0.10-0.12 x 0.11-0.15 m (retail listings); slightly large',
        extra={'parts': {'hour_hand': ['houd_hand'], 'minute_hand': ['minute_hand'], 'second_hand': ['second_hand']}}),
    'dustpan_painted': cfg('dustpan', {'dustpan': 'dustpan:painted-metal:interior'},
        size_note='kept: 0.33 m wide, listed pans 10-13.5 in (0.25-0.34 m)'),
    'broom_push_leaning': cfg('plastic_broom', {'plastic_broom': 'broom:plastic:interior', 'plastic_broom_bristles': 'broom_bristles:plastic:interior'}, loader='hero',
        size_note='kept: handle about 1.2 m, listed brooms 36-55 in (0.9-1.4 m)', extra={'shared_uv': ['plastic_broom_bristles'], 'erase': [(1466, 1650, 1552, 1852)]}),
    'picture_frame_white_wide': cfg('hanging_picture_frame_02', {'hanging_picture_frame_02': 'frame:wood:interior', 'hanging_picture_frame_02_artwork': 'art_print:interior', 'hanging_picture_frame_02_glass': 'frame_glazing:clear-glass'}, loader='hero', collide='box'),
    'chair_plastic_garden': cfg('plastic_monobloc_chair_01', {'plastic_monobloc_chair_01': 'chair:plastic'},
        size_note='kept: 0.88 m high, listed monobloc chairs 0.76-0.88 m (Kave Home, Wham listings)', collide='chair'),
    'cutting_board_wood': cfg('wooden_cutting_board', {'wooden_cutting_board': 'board:wood:interior'}),
    'basket_wicker_shallow': cfg('wicker_basket_01', {'wicker_basket_01': 'basket:wood:interior'}),
    'watering_can_galvanised': cfg('watering_can_metal_01', {'watering_can_metal_01': 'can:metal'}),
}


# ---------------------------------------------------------------- batch 2
# nodes: object names of the source that make the item (None = all). parts: name -> dict(nodes, motion, ...).
# paint: (source material, texture side the rect was measured on, x0, y0, x1, y1): printed maker names painted out.
def b2(src, sub, nodes=None, **kw):
    d = cfg(src, {}, loader=kw.pop('loader', 'hero'), extra=kw)
    d.update(nodes=nodes, sub=sub)
    return d

LID = lambda nodes, travel=0.08: {'lid': dict(nodes=nodes, motion='slide', axis=[0, 1, 0], travel_m=[0, travel])}
HAND = lambda node: dict(nodes=[node], motion='turn', axis=[0, 0, -1], range_deg='free')
B2 = {
    # living
    'television_tube_small': b2('Television_01', 'painted-metal:interior', paint=[('Television_01', 2048, 778, 1420, 945, 1460), ('Television_01', 2048, 1030, 1524, 1064, 1690), ('Television_01', 2048, 1709, 104, 1758, 232)]),
    'cabinet_low_long': b2('modern_wooden_cabinet', 'wood:interior', parts={'door_left': dict(nodes=['modern_wooden_cabinet_door_l'], motion='track'), 'door_right': dict(nodes=['modern_wooden_cabinet_door_r'], motion='track')}),
    'side_table_wood': b2('side_table_01', 'wood:interior', loader='prop'),
    'picture_frame_stand_black': b2('standing_picture_frame_01', 'wood:interior'),
    'picture_frame_tall_poster': b2('hanging_picture_frame_01', 'wood:interior'),
    'picture_frame_oval': b2('hanging_picture_frame_03', 'wood:interior'),
    'wall_clock_steel': b2('wall_clock', 'painted-metal:interior', parts={'hour_hand': HAND('wall_clock_hours_hand'), 'minute_hand': HAND('wall_clock_minute_hand'), 'second_hand': HAND('wall_clock_second_hand')}),
    'desk_lamp_jointed': b2('desk_lamp_arm_01', 'painted-metal:interior'),
    'game_pad_wired': b2('gamepad', 'plastic:interior'),
    'hat_cloth': b2('fishermans_hat', 'fabric:interior', paint=[('fishermans_hat', 4096, 2196, 1568, 2428, 1862)]),
    # kitchen
    'table_wood_plain': b2('wooden_table_02', 'wood:interior'),
    'jug_enamel_flowered': b2('jug_01', 'painted-metal:interior'),
    'teapot_china': b2('tea_set_01', 'ceramic:interior', ['tea_set_01_teapot_01', 'tea_set_01_teapot_01_lid'], parts=LID(['tea_set_01_teapot_01_lid'], 0.05)),
    'sugar_bowl_china': b2('tea_set_01', 'ceramic:interior', ['tea_set_01_sugar_cup_01', 'tea_set_01_sugar_cup_01_lid'], parts=LID(['tea_set_01_sugar_cup_01_lid'], 0.04)),
    'cup_china': b2('tea_set_01', 'ceramic:interior', ['tea_set_01_cup_small_01'], loader='prop'),
    'saucer_china': b2('tea_set_01', 'ceramic:interior', ['tea_set_01_saucer_circular_03'], loader='prop'),
    'plate_china_round': b2('tea_set_01', 'ceramic:interior', ['tea_set_01_plate_large_circular_03'], loader='prop'),
    'plate_china_square': b2('tea_set_01', 'ceramic:interior', ['tea_set_01_plate_large_square_01'], loader='prop'),
    'bowl_wood_carved': b2('wooden_bowl_01', 'wood:interior', loader='prop'),
    'spoon_wood': b2('wooden_spoon', 'wood:interior', loader='prop'),
    'tin_beans': b2('long_life_food', 'painted-metal:interior', ['long_life_food_beans'], loader='prop'),
    'tin_tomatoes': b2('long_life_food', 'painted-metal:interior', ['long_life_food_tomatoes'], loader='prop'),
    'tin_sardines': b2('long_life_food', 'painted-metal:interior', ['long_life_food_sardines'], loader='prop'),
    'carton_milk': b2('long_life_food', 'plastic:interior', ['long_life_food_milk'], loader='prop'),
    'cleaner_spray_bottle': b2('all_purpose_cleaner', 'plastic:interior', loader='prop'),
    'cleaner_bottle_round': b2('multi_cleaner_bottle', 'plastic:interior', loader='prop'),
    'banana_bunch': b2('bananas', 'interior', ['bananas_bunch'], loader='prop', shared_uv=['Material.008']),
    'banana_single_a': b2('bananas', 'interior', ['bananas_a'], loader='prop'),
    'banana_single_b': b2('bananas', 'interior', ['bananas_b'], loader='prop'),
    'onion_yellow': b2('yellow_onion', 'interior', loader='prop'),
    'apple_red': b2('3DApple001', 'interior', loader='prop'),
    'bread_piece': b2('3DBread011', 'interior', loader='prop'),
    # entry and yard
    'boots_rubber_pair': b2('rubber_boots', 'rubber', ['rubber_boots_l', 'rubber_boots_r'], pair=0.12, paint=[('rubber_boots', 2048, 890, 100, 1010, 145), ('rubber_boots', 2048, 1290, 800, 1415, 848)]),
    'boots_rubber_pair_muddy': b2('rubber_boots', 'rubber', ['rubber_boots_dirty_l', 'rubber_boots_dirt_r'], pair=0.12, paint=[('rubber_boots_dirty', 2048, 890, 100, 1010, 145), ('rubber_boots_dirty', 2048, 1290, 800, 1415, 848)]),
    'pot_clay_stained': b2('planter_pot_clay', 'stone', loader='prop'),
    'planter_box_wood': b2('planter_box_01', 'wood', loader='prop'),
    'crate_plastic': b2('plastic_crate_01', 'plastic', loader='prop', paint=[('plastic_crate_01', 2048, 1258, 556, 1402, 792), ('plastic_crate_01', 2048, 1288, 1922, 1522, 2042)]),
    'hose_wall_reel': b2('garden_hose_wall_mounted_01', 'rubber'),
    'spade_rusted': b2('rusted_spade_01', 'rusted-metal', loader='prop'),
    'trowel_used': b2('trowel_01', 'metal', loader='prop'),
    'gloves_garden': b2('garden_gloves_01', 'fabric', loader='prop'),
    'trash_can_metal': b2('metal_trash_can', 'metal', ['metal_trash_can', 'metal_trash_can_handle_left', 'metal_trash_can_handle_right', 'metal_trash_can_lid'],
                          parts={'lid': dict(nodes=['metal_trash_can_lid'], motion='slide', axis=[0, 1, 0], travel_m=[0, 0.1])}),
    'trash_can_metal_rusty': b2('metal_trash_can', 'rusted-metal', ['metal_trash_can_rust', 'metal_trash_can_rust_handle_left', 'metal_trash_can_rust_handle_right', 'metal_trash_can_rust_lid'],
                                parts={'lid': dict(nodes=['metal_trash_can_rust_lid'], motion='slide', axis=[0, 1, 0], travel_m=[0, 0.1])}),
    'trash_bag_full': b2('trashbag', 'plastic', loader='prop'),
    'toolbox_metal': b2('metal_toolbox', 'painted-metal', parts={'lid': dict(nodes=['metal_toolbox_lid', 'metal_toolbox_handle', 'metal_toolbox_handle_latch_l', 'metal_toolbox_handle_latch_r'], motion='hinge', axis=[1, 0, 0]),
                                                                 'tray': dict(nodes=['metal_toolbox_tray'], motion='slide', axis=[0, 1, 0], travel_m=[0, 0.15])}),
    'plant_leafy_urn': b2('potted_plant_01', 'planting', shared_uv=['potted_plant_01_leaves', 'potted_plant_01_pot']),
    'plant_broadleaf_pot': b2('potted_plant_02', 'planting', shared_uv=['potted_plant_02_leaves', 'potted_plant_02_pot']),
}
for _n in ('02', '06', '08', '24', '48', '51', '87'):
    B2[f'book_hard_{_n}'] = b2('decorative_book_set_01', 'fabric:interior', [f'book_hardcover_01_cover{_n}'])
for _n in ('04', '09', '31', '33', '38', '61'):
    B2[f'book_soft_{_n}'] = b2('decorative_book_set_01', 'fabric:interior', [f'book_softcover_01_cover{_n}'], shared_uv=[f'book_softcover_01_cover{_n}'])
BATCH1 = list(ITEMS)
ITEMS.update(B2)
# priority items (lamps, stove)
_dials = {f'dial_{i}': dict(nodes=[f'dial_{i}'], motion='turn', axis=[0, 0, 1], range_deg='not verified') for i in range(1, 7)}
ITEMS['ceiling_lamp_globe'] = b2('modern_ceiling_lamp_01', 'painted-metal:interior')
ITEMS['stove_electric_narrow'] = b2('electric_stove', 'painted-metal:interior', parts=dict(
    oven_door=dict(nodes=['door_top', 'hinge_top_rotator_left', 'hinge_top_rotator_right'], motion='hinge', axis=[1, 0, 0], range_deg=[0, 90]),
    lower_door=dict(nodes=['handle_bottom_attachment', 'hinge_bottom_rotator_left', 'hinge_bottom_rotator_right'], motion='hinge', axis=[1, 0, 0], range_deg=[0, 90]),
    **_dials), size_note='kept: 0.50 x 0.62 x 0.86 m, a 20 in freestanding range is about 0.51 x 0.64 x 0.91 m (retail listings)')

# ceiling socket with a bulb screwed in (two scans), and the desk lamp's joints
ITEMS['ceiling_socket_bulb_pull_chain'] = b2('pull_chain_light_socket', 'painted-metal:interior', add='lightbulb_01', shared_uv=['pull_chain_light_socket_chain'])
ITEMS['desk_lamp_jointed']['split'] = {      # connected pieces by centre (scan frame: y up, z front), first match wins
    'shade': dict(y=(0.675, 9), z=(-9, -0.05), material='desk_lamp_arm_01_light', motion='hinge'),
    'arm_upper': dict(y=(0.42, 9), motion='hinge'),
    'arm_lower': dict(y=(0.095, 0.42), motion='hinge')}
ITEMS['desk_lamp_jointed']['bulb'] = 'desk_lamp_arm_01_light'
ITEMS['ceiling_lamp_globe'].update(bulb='modern_ceiling_globe', shorten=0.36, split={'shade': dict(material='modern_ceiling_lamp_01_glass', motion=None)})
ITEMS['ceiling_socket_bulb_pull_chain']['bulb'] = 'lightbulb_01_glass'
ITEMS['stove_electric_narrow']['paint'] = [('electric_stove', 2048, 1352, 1976, 1382, 2030)]

# how the item is held: origin on the floor (default), on the wall (middle of the back) or on the ceiling (top centre)
MOUNT = {n: 'wall' for n in ('picture_frame_white_wide', 'picture_frame_tall_poster', 'picture_frame_oval', 'wall_clock_steel', 'hose_wall_reel')}
MOUNT.update({n: 'ceiling' for n in ('ceiling_lamp_globe', 'ceiling_socket_bulb_pull_chain')})

# turn about +Y in degrees so the used side faces +Z, and one word for what that side is
YAW = {'cardboard_box_taped': 90, 'crate_plastic': 90, 'desk_lamp_jointed': 180}
FRONT = {
    'cardboard_box_taped': 'long-side', 'chair_wood_white': 'open-side', 'chair_wood_ladderback_blue': 'open-side', 'table_low_wood': 'long-side',
    'nightstand_painted': 'drawer', 'pot_enamel': 'side', 'alarm_clock_twin_bell': 'face', 'dustpan_painted': 'mouth', 'broom_push_leaning': 'room-side',
    'picture_frame_white_wide': 'image', 'chair_plastic_garden': 'open-side', 'cutting_board_wood': 'long-side', 'basket_wicker_shallow': 'long-side',
    'watering_can_galvanised': 'spout', 'television_tube_small': 'screen', 'cabinet_low_long': 'doors', 'side_table_wood': 'long-side',
    'picture_frame_stand_black': 'image', 'picture_frame_tall_poster': 'image', 'picture_frame_oval': 'image', 'wall_clock_steel': 'face',
    'desk_lamp_jointed': 'lit-side', 'game_pad_wired': 'buttons', 'hat_cloth': 'side', 'table_wood_plain': 'long-side', 'jug_enamel_flowered': 'flowers',
    'teapot_china': 'side', 'sugar_bowl_china': 'side', 'cup_china': 'side', 'saucer_china': 'any', 'plate_china_round': 'any', 'plate_china_square': 'side',
    'bowl_wood_carved': 'side', 'spoon_wood': 'side', 'tin_beans': 'label', 'tin_tomatoes': 'label', 'tin_sardines': 'long-side', 'carton_milk': 'label',
    'cleaner_spray_bottle': 'label', 'cleaner_bottle_round': 'label', 'banana_bunch': 'side', 'banana_single_a': 'long-side', 'banana_single_b': 'long-side',
    'onion_yellow': 'any', 'apple_red': 'any', 'bread_piece': 'long-side', 'boots_rubber_pair': 'toes', 'boots_rubber_pair_muddy': 'toes',
    'pot_clay_stained': 'any', 'planter_box_wood': 'long-side', 'crate_plastic': 'long-side', 'hose_wall_reel': 'coil', 'spade_rusted': 'blade-face',
    'trowel_used': 'side', 'gloves_garden': 'side', 'trash_can_metal': 'side', 'trash_can_metal_rusty': 'side', 'trash_bag_full': 'any', 'toolbox_metal': 'latches',
    'plant_leafy_urn': 'any', 'plant_broadleaf_pot': 'any', 'ceiling_lamp_globe': 'any', 'stove_electric_narrow': 'knobs', 'ceiling_socket_bulb_pull_chain': 'chain',
}
for _n in ITEMS:
    if _n.startswith('book_'):
        FRONT[_n] = 'spine'
        ITEMS[_n]['bulb'] = None

# how worn the scan already is, and whether use-wear is painted on (strength 0..1)
_clean = dict.fromkeys(('chair_wood_white', 'chair_plastic_garden', 'alarm_clock_twin_bell', 'cabinet_low_long', 'side_table_wood', 'picture_frame_stand_black',
    'picture_frame_tall_poster', 'picture_frame_oval', 'wall_clock_steel', 'jug_enamel_flowered', 'cleaner_spray_bottle', 'cleaner_bottle_round',
    'boots_rubber_pair', 'trash_bag_full', 'ceiling_lamp_globe'), 1.0)
_clean.update(dict.fromkeys(('teapot_china', 'sugar_bowl_china', 'cup_china', 'saucer_china', 'plate_china_round', 'plate_china_square'), 0.6))
_clean.update(dict.fromkeys([n for n in ITEMS if n.startswith('book_')], 0.7))
_worn = ('chair_wood_ladderback_blue', 'nightstand_painted', 'dustpan_painted', 'cutting_board_wood', 'watering_can_galvanised', 'television_tube_small',
    'bowl_wood_carved', 'spoon_wood', 'pot_clay_stained', 'planter_box_wood', 'crate_plastic', 'spade_rusted', 'trowel_used', 'trash_can_metal_rusty',
    'toolbox_metal', 'stove_electric_narrow', 'boots_rubber_pair_muddy')
WEAR = {n: ('clean', _clean[n]) if n in _clean else ('worn', 0) if n in _worn else ('used', 0) for n in ITEMS}

# small texel reuse that comes with the scan (mirrored hardware, repeated slats): declared, so check.py records it
for _n, _m in (('desk_lamp_jointed', 'desk_lamp_arm_01'), ('cabinet_low_long', 'modern_wooden_cabinet'), ('game_pad_wired', 'gamepad')):
    ITEMS[_n]['shared_uv'] = [_m]
ITEMS['stove_electric_narrow'].update(shared_uv=['electric_stove'], glass_color=[0.03, 0.03, 0.035, 0.82])
ITEMS['ceiling_socket_bulb_pull_chain']['shared_uv'] = ['pull_chain_light_socket', 'lightbulb_01_base']

# The loader shares materials by name, so every name starts with its item's name.
for _n in BATCH1:
    _m = ITEMS[_n]['mats']
    ITEMS[_n]['mats'] = {k: ':'.join([_n if len(_m) == 1 else f'{_n}_{v.split(":")[0]}'] + v.split(':')[1:]) for k, v in _m.items()}

# materials whose repeated pieces stay on one patch (identical strands, leaves, stones, chain links)
KEEP_SHARED = ('plastic_broom_bristles', 'potted_plant_01_leaves', 'potted_plant_01_pot', 'potted_plant_02_leaves', 'potted_plant_02_pot', 'Material.008', 'pull_chain_light_socket')

# printed maker names found on a second look; (material, size the rect was measured on, rect[, how])
ITEMS['wall_clock_steel']['paint'] = [('wall_clock', 2048, 495, 1228, 630, 1322)]
ITEMS['toolbox_metal']['paint'] = [('metal_toolbox', 2048, 396, 110, 488, 198, 'disc')]
ITEMS['desk_lamp_jointed']['paint'] = [('desk_lamp_arm_01', 2048, 1140, 1668, 1230, 1760)]
ITEMS['gloves_garden']['paint'] = [('garden_gloves_01', 4096, 690, 2780, 1105, 3055, ('clone', 0, -285))]
ITEMS['trowel_used']['paint'] = [('trowel_01', 2048, 1325, 1155, 1515, 1255, ('clone', -200, 0)), ('trowel_01', 2048, 1650, 1555, 1900, 1690, ('clone', 0, 150))]

YAW['picture_frame_stand_black'] = -90
# clock dials are aged by an even yellowing toward the rim, with no noise: (dial centre height above the origin or None for the origin, radius)
DIAL = {'wall_clock_steel': (0.0, 0.146), 'alarm_clock_twin_bell': ('hands', 0.052)}

# the surface a person looks at, checked to face +Z: (source material, rect on the 2048 px source map or None for all of it)
FRONT_SURFACE = {
    'picture_frame_white_wide': ('hanging_picture_frame_02_artwork', None), 'picture_frame_tall_poster': ('hanging_picture_frame_01_artwork', None),
    'picture_frame_stand_black': ('standing_picture_frame_01_artwork', None), 'picture_frame_oval': ('hanging_picture_frame_03_artwork', None),
    'alarm_clock_twin_bell': ('alarm_clock_01_Glass', None), 'wall_clock_steel': ('wall_clock_glass', None),
    'television_tube_small': ('Television_01', (80, 1440, 720, 1940)),
    'tin_beans': ('long_life_food', (900, 420, 1150, 720)), 'tin_tomatoes': ('long_life_food', (540, 1740, 670, 1870)),
    'carton_milk': ('long_life_food', (60, 880, 350, 1400)), 'cleaner_spray_bottle': ('all_purpose_cleaner', (1075, 1210, 1290, 1600)),
    'cleaner_bottle_round': ('multi_cleaner_bottle', (140, 1335, 455, 1575)),
}
