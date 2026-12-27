"""One walk-in home for two-storey 1930s-40s stucco row houses: garage below, living floor above.

Two `fixed`, `opt_in` records of one family for build-house-plans.py (which appends them to the
drafted plans), one for each front the facade draws: open stairs up to a door set back 4.42 m,
and a tunnel entry with the door 5.75 m back. Only the entry, bath and closet differ.
Plan metres: x along the front from the left party wall seen from the street, y back from the
front face, heights above the storey's floor. Every place is derived from the named sizes
below. It is a typical layout, not a survey of any house.

Sources: [A] SF Planning Sunset historic context statement (lot 25 x 120 ft, storeys);
[B] California Residential Code R311 (stairs); [C] bobvila.com / angi.com door sizes;
[I] a WM 623 stock baseboard; [J] homeguide.com switch height; [K] bobvila.com cabinet sizes;
[L] maytag.com refrigerator widths; [O] UNC Charlotte housing guide (sofa, table heights);
[S] SF Planning, Sunset District Residential Builders 1925-1950 (wood sash, wood floors,
coloured ceramic tile in kitchens and baths);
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
FAMILY = 'walk-in-stucco-home'
END_PIER = 0.14                   # DOELGER_END_PIER_M
CHEEK = 0.12                      # enterable_plans CHEEK_M
SILL = 2.78                       # DOELGER_GROUND_STOREY_M: the porch rise
UNDER_SLAB = 0.21                 # eo-render enterable_plans.rs UNDER_SLAB_M: from a floor down to the ceiling under it
FRONT_LEAF = 0.96                 # the front door's leaf, both fronts
GARAGE_DOOR = 2.70                # DOELGER_GARAGE_WIDTH_M
BAY_DEPTH = 0.50                  # near the bay's panes at its shallowest and deepest
BAY_SILL, BAY_HEAD = 0.55, 2.55   # 0.52 / 2.58 and half of the sash
# eo-render level_bay_boards: the panes' sill (0.52 and half of the sash, 60 mm canted, 52 mm barrel) and 2 mm
LEDGE_TOP = {FAMILY: 0.552, FAMILY + '-tunnel': 0.548}
BAY_STOOL = 0.046                 # add_doelger_bay_interior_jambs: how far its sill board stands into the room
BLIND_TOP = 2.07                  # the bedroom window's head (the facade's rear windows: not found)
# fit_doelger_stair: 14 treads and the landing; the tunnel adds its flat vestibule
OPEN_DOOR = 14 * 0.255 + 0.85
TUNNEL_DOOR = 1.85 + 14 * 0.25 + 0.40
# by door depth: record id, entry bay, stair opening, window pane, its position tolerance
FRONTS = {
    # ENTRY_BAY = min(1.94, 0.34 * front); DOELGER_OPEN_STAIR_W_M; canted bay centre pane 3.70-4.16
    OPEN_DOOR: (FAMILY, 1.94, 1.52, 3.90, 0.25),
    # min(2.06, 0.36 * front); DOELGER_TUNNEL_PORTAL_W_M; barrel bay, three front panes 4.12-4.40
    TUNNEL_DOOR: (FAMILY + '-tunnel', 2.06, 1.65, 4.25, 0.30),
}

# ---- building sizes ----------------------------------------------------------------------
EXT = 0.28                        # outer wall (the other plans and the kit shell)
PART = 0.12                       # partition
LIVING_H = 2.67                   # [A] living storey floor to floor
DOOR_W = 0.813                    # [C] 32 in interior door
CLOSET_W = 0.711                  # [C] 28 in (validate.py takes no door under 0.70)
DOOR_H = 2.03                     # [C] 80 in
BASEBOARD = 0.083                 # [I]
SWITCH_H = 1.22                   # [J] 48 in
OUTLET_Z = 0.319                  # the living outlet's height; the corded outlet's run was made for it
STAIR_W = 0.95                    # [B] at least 0.914
RISERS = 15                       # [B] riser at most 0.197: 15 for SILL
TREAD = 0.264                     # [B] at least 0.254
LANDING = 1.00                    # [B] at least 0.914
HALL_W = 1.04                     # [B] at least 0.914
EXIT_TOL = 0.35                   # an exit's hole reaches 0.63 m in from the outline (add_plan_exits)

# ---- derived places shared by both fronts --------------------------------------------------
X0, X1 = EXT, WIDTH - EXT
Y1 = DEPTH - EXT


def porch_x1(door_depth):
    """The porch recess's far side (the recess reaches CHEEK past the stair opening)."""
    _, bay, opening, _, _ = FRONTS[door_depth]
    return END_PIER + bay / 2 + opening / 2 + CHEEK


FRONT_X0 = max(map(porch_x1, FRONTS)) + PART       # living room, hall and all behind them
COLUMN_X1 = FRONT_X0 - PART                        # left column: entry, bath, closet
ENTRY_D = 1.16
LIVING_Y1 = OPEN_DOOR + PART + ENTRY_D
MID_Y0 = LIVING_Y1 + PART
HALL_X1 = FRONT_X0 + HALL_W
HALL_CX = FRONT_X0 + HALL_W / 2
STAIR_X0 = X1 - STAIR_W
FLIGHT_Y1 = MID_Y0 + (RISERS - 1) * TREAD
CROSS_Y1 = FLIGHT_Y1 + LANDING + 0.08              # the hall's crosspiece behind the dining room
BACK_Y0 = CROSS_Y1 + PART                          # kitchen and bedroom
KITCHEN_X1 = X0 + 3.62
EXIT_X = X0 + 0.68                                 # both back doors
GARAGE_SPLIT = MID_Y0 - LANDING - PART             # the garage's front part ends before the stair's foot
# the counter: two 1.219 m tops against the kitchen's partition corner
COUNTER_L = 1.219
RUN_X0 = KITCHEN_X1 - 2 * COUNTER_L
SINK_X = KITCHEN_X1 - COUNTER_L / 2
assert STAIR_X0 - PART - (HALL_X1 + PART) >= 2.4, 'too narrow for the dining room'
assert Y1 - BACK_Y0 >= 3.0, 'too shallow for the kitchen'
assert RUN_X0 >= EXIT_X + 0.5, 'the counter runs into the back door'


class Front:
    """What follows from the house's front door standing `door_depth` back."""

    def __init__(self, door_depth):
        self.id, bay, _, self.pane, self.pane_tol = FRONTS[door_depth]
        self.door_depth = door_depth
        self.door_x = END_PIER + bay / 2
        self.porch_x1 = porch_x1(door_depth)
        self.entry_y0 = door_depth + PART
        self.entry_y1 = self.entry_y0 + ENTRY_D
        self.bath_y0 = max(MID_Y0, self.entry_y1 + PART)
        self.bath_y1 = self.bath_y0 + 2.40
        self.closet_y0 = self.bath_y1 + PART
        assert CROSS_Y1 - self.closet_y0 >= 0.6, 'no room left for the closet'
        # the middle of the garage bay, where the facade draws the living room's window
        self.bay_x = END_PIER + bay + (LOT_WIDTH - 2 * END_PIER - bay) / 2

# ---- items: (x, y, height) from items/out and hard/out meta, floor-centre origin ----------
SIZES = {
    'base_cabinet': (0.762, 0.639, 0.876),
    'sink_base': (0.914, 0.639, 0.876),
    'drawer_base': (0.457, 0.639, 0.876),
    'wall_cabinet': (0.762, 0.334, 0.762),
    'counter_run': (COUNTER_L, 0.635, 0.140),
    'counter_sink': (COUNTER_L, 0.635, 0.140),
    'couch_three_seat_worn': (2.130, 0.931, 0.840),
    'sink': (0.838, 0.559, 0.410),             # drops into the top's cut; its tap with it
    'range': (0.762, 0.680, 1.170),
    'cabinet_low_long': (2.440, 0.520, 0.680),
    'television_tube_small': (0.600, 0.471, 0.457),
    'desk_lamp_jointed': (0.392, 0.614, 1.510),   # with the cord, which hangs to the floor
    'table_wood_plain': (1.134, 0.706, 0.800),
    'ceiling_lamp_globe': (0.432, 0.432, 0.592),
    'ceiling_socket_bulb_pull_chain': (0.110, 0.110, 0.165),
    'fridge': (0.762, 0.823, 1.697),
    'mini_blind_122x107': (1.226, 0.045, 1.073),
    'cushion_loose_faded_print': (0.495, 0.291, 0.382),
    'cushion_loose_green': (0.411, 0.230, 0.352),
    'throw_blanket_dark_fringed': (1.247, 0.876, 0.752),   # shares the couch's origin
    'armchair_wood_leather_worn': (0.820, 0.987, 1.023),
    'rug_worn_bordered': (2.412, 1.714, 0.020),
    'curtain_faded_gathered': (0.460, 0.107, 2.274),
    'curtain_faded_drawn': (0.991, 0.103, 2.274),
    'curtain_rod_long': (4.190, 0.142, 0.043),
    'counter_short': (0.457, 0.635, 0.140),    # the top over one drawer base
    'cabinet_filler': (0.153, 0.088, 0.876),   # a counter less the sink cabinet, halved
    'dish_rack': (0.448, 0.351, 0.287),
    'kettle': (0.232, 0.192, 0.233),
    'books_stack': (0.249, 0.176, 0.161),
    'mail_pile': (0.444, 0.331, 0.014),
    'stool': (0.330, 0.330, 0.459),
    'ladder': (0.533, 0.516, 1.865),            # folded, leaning back 12 degrees
    'laundry_line': (3.060, 0.875, 1.946),
    'area_drain': (0.159, 0.159, 0.008),
    'grill': (0.533, 0.514, 0.914),
    'bed_double_slept_in': (1.626, 1.969, 1.050),
    'coat_on_hook': (0.549, 0.124, 0.880),
    'table_lamp_cloth_shade': (0.380, 0.382, 0.641),
    'cord_lamp_to_socket': (0.075, 0.159, 0.448),  # shares the lamp's origin
    'outlet_plate': (0.070, 0.0074, 0.114),
    'bathtub_alcove': (1.524, 0.762, 0.701),
    'shower_rail_curtain': (1.524, 0.095, 1.918),  # shares the tub's origin
    'toilet_two_piece': (0.438, 0.709, 0.733),
    'basin_wall_or_pedestal': (0.559, 0.444, 1.043),
    'medicine_cabinet': (0.410, 0.114, 0.660),
    'towel_on_bar': (0.680, 0.136, 0.434),
    'bath_mat': (0.618, 0.438, 0.023),
    'toilet_roll_holder': (0.178, 0.133, 0.156),
    'furnace_grille': (0.406, 0.035, 1.670),
    'chair_plastic_garden': (0.642, 0.628, 0.880),
    'hose_wall_reel': (0.467, 0.250, 0.557),
    'trash_can_metal': (0.651, 0.558, 0.994),
    'trash_can_metal_dented': (0.645, 0.552, 1.017),
    'pot_clay_stained': (0.266, 0.264, 0.222),
    'planter_box_wood': (0.913, 0.414, 0.425),
    'crate_plastic': (0.408, 0.298, 0.264),
    'boots_rubber_pair': (0.211, 0.266, 0.373),
    'switch_plate': (0.070, 0.0173, 0.114),
    'table_low_wood': (0.916, 0.440, 0.533),
    'chair_wood_white': (0.432, 0.540, 0.957),
    'chair_wood_ladderback_blue': (0.503, 0.520, 0.993),
    'nightstand_painted': (0.505, 0.509, 0.616),
    'picture_frame_white_wide': (0.752, 0.033, 0.500),
    'cardboard_box_taped': (0.523, 0.386, 0.350),
    'basket_wicker_shallow': (0.383, 0.295, 0.117),
    'broom_push_leaning': (0.416, 0.567, 1.198),
    'alarm_clock_twin_bell': (0.132, 0.067, 0.174),
    'cutting_board_wood': (0.450, 0.247, 0.041),
    'pot_enamel': (0.263, 0.181, 0.178),
    'watering_can_galvanised': (0.191, 0.452, 0.197),
    'dustpan_painted': (0.332, 0.368, 0.100),
    # oak strips, each room's own rectangle; two hold the board across the doorway in front of them
    'floor_oak_living': (4.885, 5.420, 0.002),
    'floor_oak_dining': (2.655, 3.696, 0.002),
    'floor_oak_hall_long': (1.040, 4.896, 0.002),
    'floor_oak_hall_cross': (2.775, 1.080, 0.002),
    'floor_oak_entry': (1.835, 1.160, 0.002),
    'floor_oak_threshold_100': (1.000, 0.120, 0.002),
    # the other rooms' floors, and the oak boards across a doorway of that width
    'floor_vinyl_kitchen': (3.620, 3.304, 0.002),
    'floor_tile_bath': (1.835, 2.400, 0.002),
    'floor_fir_bedroom': (3.100, 3.304, 0.002),
    'floor_fir_closet': (1.835, 2.256, 0.002),
    'floor_fir_closet_tunnel': (1.835, 0.926, 0.002),
    'floor_fir_landing': (0.950, 1.080, 0.002),
    'floor_threshold_oak_081': (0.813, 0.120, 0.002),
    'floor_threshold_oak_071': (0.711, 0.120, 0.002),
    # what people leave about, each a group made as one piece
    'things_coffee_table': (0.675, 0.391, 0.163),
    'bookcase_low_filled': (0.934, 0.300, 1.141),
    'frames_wall_mixed': (1.168, 0.028, 0.667),
    'things_cabinet_top': (0.630, 0.338, 0.191),
    'things_window_ledge': (2.359, 0.382, 0.356),
    'cord_extension_floor': (1.733, 0.136, 0.029),
    'slippers_cloth_pair': (0.326, 0.298, 0.062),
    'things_counter_back': (0.433, 0.192, 0.287),
    'toaster_two_slot': (0.255, 0.240, 0.214),
    'things_sink_side': (0.160, 0.431, 0.245),
    'things_beside_stove': (0.372, 0.439, 0.340),
    'things_cutting_board': (0.365, 0.169, 0.079),
    'papers_magnets_panel': (0.450, 0.011, 0.779),
    'bin_swing_top': (0.299, 0.249, 0.619),
    'mat_woven_small': (0.773, 0.465, 0.050),
    'wall_clock_steel': (0.321, 0.047, 0.321),
    'plant_broadleaf_small': (0.720, 0.683, 0.789),
    'plant_leafy_tall': (0.577, 0.608, 1.349),
    'jacket_over_chair': (0.521, 0.364, 0.725),   # shares the white chair's origin
    'bag_cloth_slumped': (0.434, 0.406, 0.485),
    'laundry_basket_full': (0.663, 0.495, 0.398),
    'towel_dish_on_hook': (0.299, 0.127, 0.711),
    'towel_hand_crumpled': (0.289, 0.233, 0.048),
    'outlet_plate_with_plug_cord': (0.636, 0.054, 0.373),
    'ceiling_light_dining': (0.330, 0.330, 0.158),
    'wall_calendar_paper': (0.282, 0.023, 0.440),
    'papers_table_pile': (0.503, 0.375, 0.095),
    'picture_frame_thin_print': (0.435, 0.016, 0.564),
    # inner doors and their frames; origin: middle of the doorway, floor, the wall face it swings to
    'room_door_32': (0.815, 0.156, 2.015),
    'room_door_28': (0.713, 0.156, 2.015),
    'door_frame_081_a': (0.940, 0.159, 2.094),
    'door_frame_081_b': (0.941, 0.159, 2.094),
    'door_frame_071': (0.840, 0.159, 2.094),
    'door_frame_092': (1.048, 0.159, 2.094),
    'door_frame_100': (1.128, 0.159, 2.093),
    'door_frame_180': (1.929, 0.159, 2.094),
}
CABINET_BACK = 0.305              # floor cabinets and tops: origin to their back
RANGE_BACK = 0.33
FRIDGE_BACK = 0.385
WALL_CABINET_BACK = 0.1525
# items whose origin is not their middle: (front y, back y, lowest z)
BOUNDS = {
    'base_cabinet': (-0.334, CABINET_BACK, 0.0), 'sink_base': (-0.334, CABINET_BACK, 0.0),
    'drawer_base': (-0.334, CABINET_BACK, 0.0), 'wall_cabinet': (-0.182, WALL_CABINET_BACK, 0.0),
    'counter_run': (-0.33, CABINET_BACK, 0.876), 'counter_sink': (-0.33, CABINET_BACK, 0.876),
    'counter_short': (-0.33, CABINET_BACK, 0.876),
    'sink': (-0.288, 0.272, 0.698), 'range': (-0.35, RANGE_BACK, 0.0),
    'fridge': (-0.438, FRIDGE_BACK, 0.0), 'mini_blind_122x107': (-0.045, 0.0, -0.537),
    'hose_wall_reel': (-0.250, 0.0, -0.279), 'throw_blanket_dark_fringed': (-0.388, 0.488, 0.093),
    'cabinet_filler': (-0.286, -0.198, 0.0), 'furnace_grille': (-0.035, 0.0, -0.835),
    'bed_double_slept_in': (-0.984, 0.985, 0.0), 'laundry_line': (-0.448, 0.427, 0.0),
    'laundry_basket_full': (-0.261, 0.234, 0.0), 'coat_on_hook': (-0.124, 0.0, -0.857),
    'ladder': (-0.062, 0.454, 0.0), 'grill': (-0.278, 0.236, 0.0),
    'cord_lamp_to_socket': (0.055, 0.214, -0.432), 'outlet_plate': (-0.0074, 0.0, -0.057),
    'shower_rail_curtain': (-0.266, -0.171, 0.066), 'toilet_two_piece': (-0.350, 0.359, 0.0),
    'medicine_cabinet': (-0.114, 0.0, -0.330), 'towel_on_bar': (-0.136, 0.0, -0.216),
    'toilet_roll_holder': (-0.133, 0.0, -0.078),
    'ceiling_lamp_globe': (-0.216, 0.216, -0.592), 'ceiling_socket_bulb_pull_chain': (-0.055, 0.055, -0.165),
    'floor_oak_dining': (-1.908, 1.788, 0.0), 'floor_oak_hall_long': (-2.508, 2.388, 0.0),
    'frames_wall_mixed': (-0.028, 0.0, -0.333), 'cord_extension_floor': (-0.138, -0.002, 0.0),
    'toaster_two_slot': (-0.100, 0.140, 0.0), 'things_sink_side': (-0.222, 0.209, 0.0),
    'things_beside_stove': (-0.244, 0.195, 0.0), 'things_cutting_board': (-0.092, 0.077, 0.0),
    'things_window_ledge': (0.033, 0.415, 0.0),
    'papers_magnets_panel': (-0.012, -0.001, -0.388), 'wall_clock_steel': (-0.047, 0.0, -0.160),
    'jacket_over_chair': (-0.011, 0.353, 0.253), 'towel_dish_on_hook': (-0.127, 0.0, -0.688),
    'bag_cloth_slumped': (-0.115, 0.291, 0.0),
    'outlet_plate_with_plug_cord': (-0.0545, -0.0000, -0.3164),
    'ceiling_light_dining': (-0.1650, 0.1650, -0.1580),
    'wall_calendar_paper': (-0.0229, 0.0001, -0.2201),
    'papers_table_pile': (-0.2038, 0.1715, -0.0000), 'desk_lamp_jointed': (-0.3288, 0.2851, -0.6765),
    'picture_frame_thin_print': (-0.0157, -0.0000, -0.2819),
    'plant_broadleaf_small': (-0.269, 0.414, 0.0), 'plant_leafy_tall': (-0.254, 0.354, 0.0),
    'room_door_32': (-0.0957, 0.0607, 0.0),
    'room_door_28': (-0.0957, 0.0607, 0.0),
    'door_frame_081_a': (-0.1394, 0.0195, 0.0),
    'door_frame_081_b': (-0.1394, 0.0195, 0.0),
    'door_frame_071': (-0.1395, 0.0195, 0.0),
    'door_frame_092': (-0.1394, 0.0195, 0.0),
    'door_frame_100': (-0.1394, 0.0195, 0.0),
    'door_frame_180': (-0.1392, 0.0193, 0.0),
}
LAID_Z = 0.003                    # a laid floor's underside: the game's plain floor face lies this high
LAID_TOP = LAID_Z + 0.002         # thin things lie on it
ROD_Z = 2.585                     # the curtain rod's underside: just over BAY_HEAD, under the ceiling
COUNTER_TOP = 0.914               # [K]
WALL_UNIT_Z = 1.371               # [K] 457 mm above the counter
WAITING = {}                      # item: size. Not made yet, room kept for it

# ---- the yard: the things of the team's lot plan (yard/lot.json), INFERRED places -------------
# (id, item, plan x, metres out from the back wall, height above the ground there, yaw)
YARD = [
    ('yard_chair_white', 'chair_plastic_garden', 4.55, 3.05, 0.0, 208.0),
    ('yard_chair_wood', 'chair_wood_white', 3.30, 3.60, 0.0, 71.0),
    ('yard_stool', 'stool', 3.88, 3.12, 0.0, 14.0),
    ('yard_hose', 'hose_wall_reel', 6.55, 0.0, 0.40, 180.0),
    ('yard_can', 'watering_can_galvanised', 6.75, 0.55, 0.0, 118.0),
    ('yard_broom', 'broom_push_leaning', 7.19, 1.80, 0.0, -90.0),
    ('yard_dustpan', 'dustpan_painted', 7.08, 2.30, 0.0, -63.0),
    ('yard_trash_a', 'trash_can_metal', 6.55, 5.45, 0.0, -82.0),
    ('yard_trash_b', 'trash_can_metal_dented', 6.62, 6.17, 0.0, -108.0),
    ('yard_pot_a', 'pot_clay_stained', 0.22, 2.80, 0.0, 33.0),
    ('yard_pot_b', 'pot_clay_stained', 0.34, 3.22, 0.0, 190.0),
    ('yard_planter', 'planter_box_wood', 7.12, 8.10, 0.0, 93.0),
    ('yard_crate', 'crate_plastic', 0.25, 7.00, 0.0, 12.0),
    ('yard_ladder', 'ladder', 0.35, 9.20, 0.0, 88.0),
    ('yard_pot_enamel', 'pot_enamel', 5.00, 14.30, 0.0, 40.0),
    ('yard_grill', 'grill', 6.55, 3.90, 0.0, -105.0),
    ('yard_laundry_line', 'laundry_line', 3.70, 9.70, 0.0, 0.0),
    ('yard_drain', 'area_drain', 1.80, 1.30, 0.0, 7.0),
]
YARD_DEPTH = 17.26                # the lot behind this plan: 36.53 m lot, 4.97 m in front


def yard_area():
    """The back yard: its old board fence on the lot lines and its ground, from the team's
    lot plan (yard/lot.json, yard/plantings.json). INFERRED layout: no real back yard was
    measured or copied (the grounds' tones, factors on the engine's own, too). Heights at or under 1.83 m, San Francisco's no-permit limit; the
    ages (0 sound, 1 falling apart) and every outline, species and cover are chosen."""
    left = round((WIDTH - LOT_WIDTH) / 2, 2)
    right = round(left + LOT_WIDTH, 2)
    back = round(DEPTH + YARD_DEPTH, 2)
    spans = [('left_near', [left, DEPTH], [left, 21.6], 1.83, 0.3),
             ('left_far', [left, 21.6], [left, back], 1.72, 0.7),
             ('right_near', [right, DEPTH], [right, 23.9], 1.78, 0.15),
             ('right_far', [right, 23.9], [right, back], 1.70, 0.6),
             ('back', [left, back], [right, back], 1.80, 0.5)]

    def grown(id_, shape, points, plants, cover, patch, **more):
        return dict({'id': id_, shape: points, 'plants': plants, 'cover': cover, 'patch_m': patch}, **more)

    # A lawn nobody waters: short worn grass, two mats of clover and one of oxalis that close over
    # the soil, taller tufts only where no mower goes, dead leaves where the wind leaves them.
    lawn = [[1.45, 19.2], [6.3, 19.2], [6.1, 26.0], [1.75, 26.4]]
    plantings = [
        grown('lawn', 'outline', lawn, [['poa', 9], ['dandelion', 1], ['plantain', 1]], 0.4, 1.7, height_m=[0.05, 0.11]),
        grown('clover_near', 'outline', [[4.1, 19.4], [5.7, 19.3], [6.2, 20.4], [5.9, 21.0], [4.9, 20.7], [4.0, 20.9], [3.7, 20.1]],
              [['white-clover', 5], ['poa', 2]], 0.66, 0.9, height_m=[0.09, 0.15]),
        grown('clover_far', 'outline', [[2.9, 24.6], [3.8, 24.0], [4.0, 25.0], [4.6, 25.6], [4.4, 26.2], [3.1, 26.0], [2.4, 25.6]],
              [['white-clover', 4], ['plantain', 1], ['poa', 1]], 0.62, 0.8, height_m=[0.08, 0.14]),
        grown('oxalis_mat', 'outline', [[5.3, 22.5], [6.1, 22.2], [6.35, 23.4], [6.2, 24.6], [5.5, 24.2], [5.1, 23.3]],
              [['oxalis', 5], ['poa', 1]], 0.62, 0.8, height_m=[0.09, 0.18]),
        {'id': 'worn_path', 'outline': [[1.4, 19.2], [2.6, 19.3], [3.3, 23.9], [2.2, 24.2]], 'bare': True},
        grown('rough_back', 'outline', [[0.45, 26.4], [7.2, 26.0], [7.2, 30.4], [0.45, 30.4]],
              [['poa', 3], ['california-oatgrass', 2], ['plantain', 1], ['dandelion', 1]], 0.25, 1.4),
        grown('slab_crack', 'line', [[2.45, 15.4], [3.1, 16.4], [2.9, 18.0], [3.8, 19.2]],
              [['poa', 3], ['plantain', 1], ['dandelion', 1]], 0.35, 0.5, width_m=0.05),
        grown('slab_edge_moss', 'line', [[left, 15.3], [left, 24.0]], [['moss', 1]], 0.5, 0.6, width_m=0.15),
        grown('fence_foot_left', 'outline', [[left, 24.0], [0.45, 24.0], [0.45, 31.5], [left, 31.5]],
              [['california-oatgrass', 2], ['sowthistle', 1], ['oxalis', 1]], 0.6, 0.9),
        grown('fence_foot_back', 'outline', [[left, 30.4], [right, 30.4], [right, back], [left, back]],
              [['california-oatgrass', 2], ['sowthistle', 1.5], ['poa', 1]], 0.65, 1.0),
        grown('old_bed', 'outline', [[4.65, 28.25], [6.85, 28.25], [6.85, 29.35], [4.65, 29.35]],
              [['sowthistle', 2], ['poa', 2], ['oxalis', 1]], 0.5, 0.7),
        grown('fence_foot_right', 'outline', [[7.12, 19.0], [right, 19.0], [right, 30.4], [7.2, 30.4], [6.95, 26.0], [7.2, 22.5]],
              [['poa', 3], ['california-oatgrass', 1.5], ['oxalis', 1.5], ['sowthistle', 0.7]], 0.55, 1.2),
        grown('leaves_left', 'outline', [[left, 19.1], [0.5, 19.2], [0.35, 23.8], [left, 24.0]], [['litter', 1]], 0.35, 1.0),
        grown('leaves_corner', 'outline', [[6.3, 29.2], [right, 28.6], [right, back], [5.6, back]], [['litter', 1]], 0.4, 1.1),
    ]
    # What the ground is, a later shape over an earlier one: soil to the fences, a worn lawn
    # with bare patches, an old slab at the house and a broken path beside the lawn.
    def bare(id_, *outline, tone=(1.0, 1.0, 1.0)):
        return {'id': id_, 'kind': 'soil', 'outline': [list(p) for p in outline], 'tone': list(tone)}

    def paved(id_, tone, *outline):
        return {'id': id_, 'kind': 'paving', 'outline': [list(p) for p in outline], 'tone': [tone] * 3}

    ground = [
        bare('earth', (left, DEPTH), (right, DEPTH), (right, back), (left, back)),
        {'id': 'lawn', 'kind': 'lawn', 'tone': [1.12, 1.0, 0.86],
         'outline': [[1.62, 19.0], [6.25, 19.0], [6.42, 20.9], [6.18, 22.6], [6.33, 24.3], [5.9, 25.9],
                     [4.7, 26.5], [3.3, 26.2], [2.1, 26.6], [1.7, 25.2], [1.85, 23.0], [1.58, 21.2]]},
        {'id': 'rough_grass', 'kind': 'lawn', 'tone': [1.3, 1.12, 0.8],
         'outline': [[0.6, 27.2], [2.4, 26.9], [3.9, 27.5], [3.7, 28.9], [2.2, 29.8], [0.8, 29.3]]},
        bare('worn_way', (1.7, 19.0), (2.75, 19.0), (3.05, 20.6), (3.5, 22.3), (3.35, 23.9), (2.7, 24.1), (2.45, 22.4), (2.05, 20.7)),
        bare('bare_patch_a', (4.55, 21.1), (5.2, 20.95), (5.5, 21.5), (5.15, 22.05), (4.6, 21.8)),
        bare('bare_patch_b', (4.1, 24.6), (4.75, 24.45), (5.0, 24.95), (4.5, 25.35), (3.95, 25.1)),
        paved('slab', 0.86, (left, DEPTH), (right, DEPTH), (right, 18.88), (6.32, 18.95), (6.3, 19.2),
              (1.62, 19.22), (1.6, 19.05), (left, 19.1)),
        paved('path_a', 0.78, (0.58, 19.22), (1.44, 19.26), (1.5, 21.3), (0.66, 21.34)),
        paved('path_b', 0.84, (0.68, 21.42), (1.52, 21.4), (1.6, 23.2), (1.2, 23.46), (0.76, 23.38)),
        paved('path_c', 0.74, (0.82, 23.58), (1.3, 23.6), (1.66, 23.36), (1.72, 25.5), (0.9, 25.6)),
        bare('old_bed', (4.6, 28.2), (6.9, 28.2), (6.9, 29.4), (4.6, 29.4), tone=(0.7, 0.68, 0.66)),
    ]
    return {'id': 'yard', 'from': 'back', 'rect': [0.0, 0.0, WIDTH, YARD_DEPTH], 'ground': ground,
            'fences': [{'id': i, 'a': a, 'b': b, 'height_m': h, 'age': age} for i, a, b, h, age in spans],
            'plantings': plantings}

# hard/out/<unit>/parts.json: (node, motion, handle, prompt, seconds)
def hinge(node, pivot, open_deg, handle):
    motion = {'type': 'hinge', 'pivot': pivot, 'axis': [0, 0, 1], 'open_deg': open_deg}
    return (node, motion, handle, 'Open cupboard', 0.6)


def drawer(node, x, z):
    return (node, {'type': 'slide', 'offset': [0, -0.38, 0]}, [x, -0.335, z], 'Open drawer', 0.55)


def knob(node, x, effect):
    motion = {'type': 'turn', 'pivot': [x, -0.296, 0.842], 'axis': [0, -1, 0], 'open_deg': 90.0}
    return (node, motion, [x, -0.335, 0.842], 'Turn knob', 0.35, 'effect:' + effect)


UNIT_PARTS = {
    'range': [('oven_door', {'type': 'hinge', 'pivot': [0.0, -0.28, 0.235], 'axis': [1, 0, 0], 'open_deg': 90.0},
               [0.0, -0.336, 0.752], 'Open oven', 0.9),
              ('drawer', {'type': 'slide', 'offset': [0, -0.36, 0]}, [0.0, -0.322, 0.174], 'Open drawer', 0.6),
              *[knob(f'knob_{i}', x, e) for i, (x, e) in enumerate(
                  ((-0.3, 'burner_front_left'), (-0.215, 'burner_rear_left'), (0.0, 'oven'),
                   (0.215, 'burner_front_right'), (0.3, 'burner_rear_right')))]],
    'sink': [('lever', {'type': 'hinge', 'pivot': [0.0, 0.204, 1.074], 'axis': [0, 1, 0], 'open_deg': -24.0},
              [0.09, 0.176, 1.104], 'Run tap', 0.3, 'effect:tap_water'),
             ('spout', {'type': 'turn', 'pivot': [0.0, 0.204, 0.984], 'axis': [0, 0, 1], 'open_deg': 55.0},
              [0.0, 0.014, 1.034], 'Swing spout', 0.5)],
    'base_cabinet': [hinge('door_L', [-0.357, -0.291, 0.117], -95.0, [-0.053, -0.335, 0.588]),
                     hinge('door_R', [0.357, -0.291, 0.117], 95.0, [0.059, -0.335, 0.581]),
                     drawer('drawer_L', -0.184, 0.7745), drawer('drawer_R', 0.184, 0.7745)],
    'sink_base': [hinge('door_L', [-0.433, -0.291, 0.117], -95.0, [-0.053, -0.335, 0.588]),
                  hinge('door_R', [0.433, -0.291, 0.117], 95.0, [0.059, -0.335, 0.581])],
    'drawer_base': [drawer(f'drawer_{i + 1}', 0.0, z) for i, z in enumerate((0.783, 0.6088, 0.4085, 0.2082))],
    'wall_cabinet': [hinge('door_L', [-0.357, -0.1385, 0.028], -100.0, [-0.056, -0.1825, 0.123]),
                     hinge('door_R', [0.357, -0.1385, 0.028], 100.0, [0.052, -0.1825, 0.116])],
}
# hard/out/<item>/parts.json: the bathroom and the living room's lamp
def tap(node, pivot, axis, open_deg, handle, prompt, effect):
    motion = {'type': 'turn', 'pivot': pivot, 'axis': axis, 'open_deg': open_deg}
    return (node, motion, handle, prompt, 0.5, 'effect:' + effect)


UNIT_PARTS['bathtub_alcove'] = [
    tap('valve_hot', [0.748, 0.117, 0.665], [-1, 0, 0], 180.0, [0.71, 0.117, 0.665], 'Hot tap', 'tub_water'),
    tap('valve_cold', [0.748, -0.087, 0.665], [-1, 0, 0], 180.0, [0.71, -0.087, 0.665], 'Cold tap', 'tub_water')]
UNIT_PARTS['basin_wall_or_pedestal'] = [
    tap('tap_hot', [-0.102, 0.152, 0.89], [0, 0, 1], 200.0, [-0.102, 0.152, 0.928], 'Hot tap', 'basin_water'),
    tap('tap_cold', [0.102, 0.152, 0.89], [0, 0, 1], 200.0, [0.102, 0.152, 0.928], 'Cold tap', 'basin_water')]
UNIT_PARTS['toilet_two_piece'] = [
    ('seat', {'type': 'hinge', 'pivot': [0.0, 0.128, 0.398], 'axis': [1, 0, 0], 'open_deg': -90.0},
     [0.0, -0.34, 0.4], 'Lift seat', 0.6, 'lid'),
    ('lid', {'type': 'hinge', 'pivot': [0.0, 0.128, 0.406], 'axis': [1, 0, 0], 'open_deg': -92.0},
     [0.0, -0.343, 0.418], 'Lift lid', 0.6),
    ('lever', {'type': 'turn', 'pivot': [-0.15, 0.168, 0.645], 'axis': [0, -1, 0], 'open_deg': -32.0},
     [-0.064, 0.138, 0.638], 'Flush', 0.3, 'effect:flush')]
UNIT_PARTS['medicine_cabinet'] = [
    ('mirror_door', {'type': 'hinge', 'pivot': [-0.2042, -0.0973, 0.0], 'axis': [0, 0, 1], 'open_deg': -100.0},
     [0.1832, -0.1183, -0.02], 'Open cabinet', 0.6)]
UNIT_PARTS['table_lamp_cloth_shade'] = [
    ('switch', {'type': 'turn', 'pivot': [0.02, 0, 0.372], 'axis': [1, 0, 0], 'open_deg': 90.0},
     [0.046, 0.0, 0.372], 'Turn lamp on', 0.3, 'living_light', 'switch_entry_toggle')]
# hard/out/switch_plate/parts.json
# things/doors/out/<door>/parts.json; the leaf is centred on its own width (an item is never mirrored)
for _door, _leaf in (('room_door_32', 0.807), ('room_door_28', 0.705)):
    UNIT_PARTS[_door] = [
        ('leaf', {'type': 'hinge', 'pivot': [round(-_leaf / 2 - 0.002, 4), 0.005, 0.0], 'axis': [0, 0, 1], 'open_deg': 92.0},
         [round(_leaf / 2 - 0.065, 4), 0.05, 0.93], 'Open door', 0.9)]
DOOR_CLEAR = 0.01                 # under a leaf
FRAMED = ('interior', 'open_passage')
# the frame a doorway takes, by its width, or by its name where two alike would stand side by side
FRAMES = {DOOR_W: 'door_frame_081_a', 0.711: 'door_frame_071', 0.92: 'door_frame_092', 1.0: 'door_frame_100', 1.8: 'door_frame_180',
          'bedroom_door': 'door_frame_081_b', 'stair_door': 'door_frame_081_b'}
# how the people who live here leave them, 0 shut to 1; the way to the kitchen stands open
LEFT_OPEN = {'bath_door': 0.72, 'closet_door': 0.09, 'kitchen_door': 1.0, 'bedroom_door': 0.58}

TOGGLE = ({'type': 'hinge', 'pivot': [0, -0.0022, 0], 'axis': [1, 0, 0], 'open_deg': -48.0}, [0, -0.0155, -0.0075])

# hard/out/fridge/parts.json and lamps.json
UNIT_PARTS['fridge'] = [
    ('door_fresh', {'type': 'hinge', 'pivot': [0.381, -0.385, 0.11], 'axis': [0, 0, 1], 'open_deg': 105.0},
     [-0.341, -0.425, 0.93], 'Open fridge', 0.8, 'fridge_bulb'),
    ('door_freezer', {'type': 'hinge', 'pivot': [0.381, -0.385, 1.154], 'axis': [0, 0, 1], 'open_deg': 105.0},
     [-0.341, -0.425, 1.3], 'Open freezer', 0.8),
]
FRIDGE_BULB = {'at': [0.0, 0.287, 1.0575], 'color': [1.0, 0.72, 0.45], 'candela': 6.0, 'radius_m': 0.02}

# hard/out/mini_blind_122x107/parts.json
SLATS = 48


def blind_parts(id_):
    """The blind's own parts: raise (slats, ladders, rail, cord) and the wand. The slats do not
    tilt: a node takes its motion from one part."""
    def part(name, nodes, motion, handle, prompt, seconds, drives=()):
        q = {'id': f'{id_}_{name}', 'level': 1, 'placement': id_, 'nodes': nodes, 'motion': motion,
             'handle': handle, 'prompt': prompt, 'seconds': seconds, 'collider': False}
        if drives:
            q['drives'] = [f'{id_}_{d}' for d in drives]
        return q

    fold = {'type': 'raise', 'folds': SLATS, 'height_m': 1.032, 'stack_m': 0.0025}
    cord = [0.56, -0.04, -0.0735]
    out = [part('raise', [f'slat_{i:02}' for i in range(SLATS)], fold, cord, 'Raise blinds', 2.0,
                ('raise_ladders', 'raise_rail', 'pull_tug')),
           part('raise_ladders', [f'ladder_{i:02}' for i in range(SLATS)], fold, [0.0, -0.017, 0.235],
                'Raise blinds', 2.0),
           part('raise_rail', ['bottom_rail'], {'type': 'slide', 'offset': [0, 0, 0.912]}, [0.0, -0.017, -0.523],
                'Raise blinds', 2.0),
           part('pull_tug', ['pull'], {'type': 'press', 'offset': [0, 0, -0.02]}, cord, 'Pull cord', 0.4),
           part('tilt_wand', ['wand'], {'type': 'turn', 'pivot': [-0.555, -0.04, 0.509], 'axis': [0, 0, 1],
                                        'open_deg': 360.0}, [-0.555, -0.045, -0.1984], 'Turn wand', 1.2)]
    return out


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
    if kind in FRAMED:
        d['style'] = 'plain'         # its boards are the frame's (things/frames), not the game's
    return d


def window(id_, room_, wall, at, width, sill, head):
    return {'id': id_, 'room': room_, 'wall': wall, 'at': [r(at)], 'width_m': width, 'sill_m': sill,
            'head_m': head, 'faces': 'outside'}


def levels(front):
    # no room stands in the porch recess (x < porch_x1, y < door_depth): it is outdoors, the facade's
    flight = rect(STAIR_X0, MID_Y0, X1, FLIGHT_Y1)
    garage = {
        'height_m': SILL,
        'rooms': [
            room('garage', 'garage', rect(FRONT_X0, X0, X1, GARAGE_SPLIT),
                 rect(X0, front.entry_y0, FRONT_X0, Y1), rect(FRONT_X0, GARAGE_SPLIT, STAIR_X0 - PART, Y1),
                 rect(STAIR_X0 - PART, FLIGHT_Y1 + PART, X1, Y1)),
            room('stair_bottom', 'landing', rect(STAIR_X0, MID_Y0 - LANDING, X1, MID_Y0)),
            room('stair', 'stair', flight),
        ],
        'doors': [
            door('garage_door', 'outside', 'garage', (front.bay_x, EXT / 2), GARAGE_DOOR, 'y', 0.0, 'vehicle'),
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
            room('entry', 'entry', rect(X0, front.entry_y0, COLUMN_X1, front.entry_y1)),
            room('bath', 'bath', rect(X0, front.bath_y0, COLUMN_X1, front.bath_y1)),
            room('closet', 'storage', rect(X0, front.closet_y0, COLUMN_X1, CROSS_Y1)),
            room('hall', 'hall', rect(FRONT_X0, MID_Y0, HALL_X1, CROSS_Y1),
                 rect(HALL_X1, FLIGHT_Y1, STAIR_X0 - PART, CROSS_Y1)),
            room('dining', 'dining', rect(HALL_X1 + PART, MID_Y0, STAIR_X0 - PART, FLIGHT_Y1 - PART)),
            room('stair_void', 'stair', flight),
            room('stair_top', 'landing', rect(STAIR_X0, FLIGHT_Y1, X1, CROSS_Y1)),
            room('kitchen', 'kitchen', rect(X0, BACK_Y0, KITCHEN_X1, Y1)),
            room('bedroom', 'bedroom', rect(KITCHEN_X1 + PART, BACK_Y0, X1, Y1)),
        ],
        'doors': [
            door('front_door', 'outside', 'entry', (front.door_x, front.door_depth), FRONT_LEAF, 'y', front.door_depth,
                 'entry'),
            # the entry opens to what stands beside it: the living room, or with the door far back the hall
            door('entry_way', 'entry', 'living' if front.entry_y1 <= LIVING_Y1 else 'hall',
                 (COLUMN_X1 + PART / 2, front.entry_y0 + ENTRY_D / 2), 1.0, 'x', COLUMN_X1, 'open_passage'),
            door('living_hall', 'living', 'hall', (HALL_CX, LIVING_Y1 + PART / 2), 0.92, 'y',
                 LIVING_Y1, 'open_passage'),
            door('living_dining', 'living', 'dining', ((HALL_X1 + PART + STAIR_X0 - PART) / 2, LIVING_Y1 + PART / 2),
                 1.8, 'y', LIVING_Y1, 'open_passage'),
            door('bath_door', 'hall', 'bath', (COLUMN_X1 + PART / 2, front.bath_y0 + 0.75), DOOR_W, 'x', COLUMN_X1,
                 into='bath'),
            door('closet_door', 'hall', 'closet', (COLUMN_X1 + PART / 2, (front.closet_y0 + CROSS_Y1) / 2), CLOSET_W,
                 'x', COLUMN_X1, into='closet'),
            door('kitchen_door', 'hall', 'kitchen', (HALL_CX, CROSS_Y1 + PART / 2), DOOR_W, 'y',
                 CROSS_Y1, into='kitchen'),
            door('bedroom_door', 'hall', 'bedroom', (KITCHEN_X1 + PART + 0.62, CROSS_Y1 + PART / 2), DOOR_W, 'y',
                 CROSS_Y1, into='bedroom'),
            door('stair_door', 'hall', 'stair_top', (STAIR_X0 - PART / 2, (FLIGHT_Y1 + CROSS_Y1) / 2), DOOR_W, 'x',
                 STAIR_X0 - PART, into='hall'),
        ],
        'stairs': [],
        'windows': [
            window('living_window', 'living', 'front', front.bay_x, front.pane, BAY_SILL, BAY_HEAD),
            # rear windows: the facade decides; sizes not found
            window('kitchen_window', 'kitchen', 'back', SINK_X, 0.90, 1.12, 2.07),
            # sized to the blind that hangs in it
            window('bedroom_window', 'bedroom', 'back', (KITCHEN_X1 + X1) / 2, 1.20, BLIND_TOP - 1.07, BLIND_TOP),
        ],
    }
    return [garage, living]


def furnish(front):
    """Placements (a fixed list, set the way people leave things), lamps and moving parts."""
    placements, lamps, parts, units = [], [], [], []

    def put(id_, asset, level, room_, x, y, z=0.0, yaw=0.0):
        q = {'id': id_, 'asset': 'items/' + asset, 'level': level, 'at': [r(x), r(y), r(z)], 'room': room_}
        if yaw:
            q['yaw_deg'] = yaw
        if asset in WAITING:
            q['state'] = 'waiting'
        placements.append(q)

    def unit(id_, asset, x, y, z=0.0, yaw=0.0, room_='kitchen'):
        """An item with moving parts, on the living floor."""
        put(id_, asset, 1, room_, x, y, z, yaw)
        units.append((id_, asset))

    # a frame in every inner doorway and a leaf where it has a door, flush with the face of the wall on
    # the side it swings to
    for k, storey in enumerate(levels(front)):
        for d in storey['doors']:
            if d['type'] not in FRAMED:
                continue
            into = d.get('swing_into', d['to'])
            rect = next(q['rect'] for q in storey['rooms'] if q['id'] == into)
            i = 0 if d['axis'] == 'x' else 1
            inward = (rect[i] + rect[i + 2]) / 2 > d['at'][i]
            at = list(d['at'])
            at[i] = d['wall_faces_m'][1 if inward else 0]
            yaw = {(1, True): 0.0, (0, False): 90.0, (1, False): 180.0, (0, True): -90.0}[(i, inward)]
            put('frame_' + d['id'], FRAMES.get(d['id']) or FRAMES[d['width_m']], k, into, *at, 0.0, yaw)
            if d['type'] == 'interior':
                asset = 'room_door_32' if d['width_m'] == DOOR_W else 'room_door_28'
                put('room_' + d['id'], asset, k, into, *at, DOOR_CLEAR, yaw)
                units.append(('room_' + d['id'], asset))

    # the oak floors (`finishes`), board by board over the plain ones; symmetric left and right, for mirrored houses
    dining_x = (HALL_X1 + PART + STAIR_X0 - PART) / 2
    put('floor_living', 'floor_oak_living', 1, 'living', (FRONT_X0 + X1) / 2, (X0 + LIVING_Y1) / 2, LAID_Z)
    put('floor_dining', 'floor_oak_dining', 1, 'dining', dining_x, (MID_Y0 + FLIGHT_Y1 - PART) / 2, LAID_Z)
    put('floor_hall', 'floor_oak_hall_long', 1, 'hall', HALL_CX, (MID_Y0 + CROSS_Y1) / 2, LAID_Z)
    put('floor_hall_back', 'floor_oak_hall_cross', 1, 'hall', (HALL_X1 + STAIR_X0 - PART) / 2, (FLIGHT_Y1 + CROSS_Y1) / 2, LAID_Z)
    put('floor_entry', 'floor_oak_entry', 1, 'entry', (X0 + COLUMN_X1) / 2, front.entry_y0 + ENTRY_D / 2, LAID_Z)
    put('floor_entry_way', 'floor_oak_threshold_100', 1, 'entry', COLUMN_X1 + PART / 2, front.entry_y0 + ENTRY_D / 2, LAID_Z, 90.0)
    # the other rooms' floors, each made for its room's rectangle, and oak boards in the doorways between
    plan = levels(front)[1]
    for room_, *made in (('kitchen', 'floor_vinyl_kitchen'), ('bath', 'floor_tile_bath'), ('bedroom', 'floor_fir_bedroom'),
                         ('closet', 'floor_fir_closet', 'floor_fir_closet_tunnel'), ('stair_top', 'floor_fir_landing')):
        x0, y0, x1, y1 = next(q['rect'] for q in plan['rooms'] if q['id'] == room_)
        asset = next(a for a in made if max(abs(SIZES[a][0] - x1 + x0), abs(SIZES[a][1] - y1 + y0)) < 0.001)
        put('floor_' + room_, asset, 1, room_, (x0 + x1) / 2, (y0 + y1) / 2, LAID_Z)
    for d in plan['doors']:
        if d['type'] == 'interior':
            asset = next(a for a in ('floor_threshold_oak_081', 'floor_threshold_oak_071') if SIZES[a][0] == d['width_m'])
            put('floor_' + d['id'], asset, 1, d['to'], *d['at'], LAID_Z, 90.0 if d['axis'] == 'x' else 0.0)
    # living room: seating on the right party wall, the way in along the left
    sofa_x = X1 - SIZES['couch_three_seat_worn'][1] / 2 - 0.03
    put('sofa', 'couch_three_seat_worn', 1, 'living', sofa_x, 2.75, yaw=-88.5)
    c, sn = math.cos(math.radians(-88.5)), math.sin(math.radians(-88.5))

    def on_couch(id_, asset, u, v, z, turn=0.0, lean=0.0):
        """`u` along the couch from its middle, `v` toward its back, in the couch's own frame."""
        put(id_, asset, 1, 'living', sofa_x + c * u - sn * v, 2.75 + sn * u + c * v, z, -88.5 + turn)
        if lean:
            placements[-1]['pitch_deg'] = lean

    # leaning on the back cushions, neither square nor a pair
    on_couch('sofa_cushion_a', 'cushion_loose_faded_print', -0.63, -0.04, 0.46, 9.0, -16.0)
    on_couch('sofa_cushion_b', 'cushion_loose_green', 0.57, -0.01, 0.45, -17.0, -11.0)
    put('sofa_throw', 'throw_blanket_dark_fringed', 1, 'living', sofa_x, 2.75, yaw=-88.5)
    put('rug', 'rug_worn_bordered', 1, 'living', sofa_x - 1.25, 2.62, LAID_TOP, -97.0)   # the walked side toward the hall
    put('coffee_table', 'table_low_wood', 1, 'living', sofa_x - 1.02, 2.88, yaw=83.0)
    put('table_things', 'things_coffee_table', 1, 'living', sofa_x - 1.012, 2.770, SIZES['table_low_wood'][2], 83.0)
    # the wall past the sofa: a bookcase clear of the baseboard, frames over it, slippers, a cord run behind both
    put('bookcase', 'bookcase_low_filled', 1, 'living', X1 - SIZES['bookcase_low_filled'][1] / 2 - 0.02, 4.78, yaw=-90.0)
    put('wall_frames', 'frames_wall_mixed', 1, 'living', X1, 4.73, 1.62, -90.0)
    put('slippers', 'slippers_cloth_pair', 1, 'living', X1 - 0.55, 4.08, LAID_TOP, -112.0)
    put('living_cord', 'cord_extension_floor', 1, 'living', X1, 4.60, LAID_TOP, -90.0)
    put('lamp_table', 'nightstand_painted', 1, 'living', X1 - 0.29, 1.28, yaw=-84.0)
    # plugged in behind the table: the cord was made for these distances
    unit('living_table_lamp', 'table_lamp_cloth_shade', X1 - 0.22, 1.37, 0.616, -90.0, 'living')
    put('living_lamp_cord', 'cord_lamp_to_socket', 1, 'living', X1 - 0.22, 1.37, 0.616, -90.0)
    put('living_outlet', 'outlet_plate', 1, 'living', X1, 1.37, 0.319, -90.0)
    put('table_books', 'books_stack', 1, 'living', X1 - 0.40, 1.145, 0.616, 17.0)
    put('wall_picture', 'picture_frame_white_wide', 1, 'living', X1, 2.66, 1.42, -90.0)
    # the television's socket: the cord runs 0.60 and its last 0.05 goes under the cabinet's end
    put('living_tv_cord', 'outlet_plate_with_plug_cord', 1, 'living', FRONT_X0,
        2.68 - SIZES['cabinet_low_long'][0] / 2 - 0.55, OUTLET_Z, 90.0)
    put('living_outlet_b', 'outlet_plate', 1, 'living', X1, 4.10, OUTLET_Z, -90.0)
    stand_x = FRONT_X0 + SIZES['cabinet_low_long'][1] / 2 + 0.02
    top = SIZES['cabinet_low_long'][2]
    put('tv_cabinet', 'cabinet_low_long', 1, 'living', stand_x, 2.68, yaw=90.0)
    put('tv', 'television_tube_small', 1, 'living', stand_x, 2.25, top, 93.0)
    put('cabinet_things', 'things_cabinet_top', 1, 'living', stand_x, 2.90, top, 90.0)
    # on its round foot (0.18 across) at the cabinet's far end, the cord down behind the cabinet
    put('cabinet_lamp', 'desk_lamp_jointed', 1, 'living', stand_x, 2.68 + SIZES['cabinet_low_long'][0] / 2 - 0.11, top)
    put('armchair', 'armchair_wood_leather_worn', 1, 'living', HALL_X1 + 0.62, 4.12, yaw=38.0)
    put('window_chair', 'chair_wood_white', 1, 'living', FRONT_X0 + 1.02, 1.45, yaw=148.0)
    put('window_jacket', 'jacket_over_chair', 1, 'living', FRONT_X0 + 1.02, 1.45, yaw=148.0)
    put('window_plant_tall', 'plant_leafy_tall', 1, 'living', FRONT_X0 + 0.39, 0.80, LAID_TOP, 25.0)
    put('window_plant', 'plant_broadleaf_small', 1, 'living', front.bay_x + 0.55, 0.78, LAID_TOP, 200.0)
    # its origin lies on the wall's inner face, everything behind it on the bay's board
    put('ledge_things', 'things_window_ledge', 1, 'living', front.bay_x, EXT, LEDGE_TOP[front.id], 180.0)
    # one rod over the window, a curtain pushed to its left end and one left half drawn on the right
    rod = SIZES['curtain_rod_long']
    folds = max(SIZES[a][1] for a in ('curtain_faded_gathered', 'curtain_faded_drawn'))
    rod_y = r(EXT + BAY_STOOL + 0.015 + folds / 2)   # the folds hang clear of the sill board
    put('curtain_rod', 'curtain_rod_long', 1, 'living', front.bay_x, rod_y, ROD_Z)
    for id_, asset, side in (('curtain_left', 'curtain_faded_gathered', -1), ('curtain_right', 'curtain_faded_drawn', 1)):
        x = front.bay_x + side * (rod[0] / 2 - 0.045 - SIZES[asset][0] / 2)
        put(id_, asset, 1, 'living', x, rod_y, ROD_Z - 2.236)   # its rings lie on the rod (`rod` in its meta.json)
    # entry: the front door's swing takes most of it
    put('entry_basket', 'basket_wicker_shallow', 1, 'entry', X0 + 0.16, front.entry_y1 - 0.22, yaw=94.0)
    put('entry_boots', 'boots_rubber_pair', 1, 'entry', X0 + 0.17, front.entry_y0 + 0.19, yaw=74.0)
    put('entry_mail', 'mail_pile', 1, 'entry', front.door_x + 0.12, front.entry_y0 + 0.24, LAID_TOP, 27.0)
    put('entry_coat', 'coat_on_hook', 1, 'entry', X0, front.entry_y1 - 0.29, 1.65, 90.0)
    # hall
    put('hall_furnace', 'furnace_grille', 1, 'hall', HALL_X1, MID_Y0 + 2.45, BASEBOARD - BOUNDS['furnace_grille'][2], -90.0)
    # bath: the tub across the back, its taps on the hall wall; basin and toilet on the party wall
    b0, tub_y = front.bath_y0, front.bath_y1 - SIZES['bathtub_alcove'][1] / 2
    tub_x = COLUMN_X1 - SIZES['bathtub_alcove'][0] / 2
    unit('tub', 'bathtub_alcove', tub_x, tub_y, room_='bath')
    put('tub_curtain', 'shower_rail_curtain', 1, 'bath', tub_x, tub_y)
    unit('toilet', 'toilet_two_piece', X0 + BOUNDS['toilet_two_piece'][1], b0 + 1.215, yaw=90.0, room_='bath')
    unit('basin', 'basin_wall_or_pedestal', X0 + SIZES['basin_wall_or_pedestal'][1] / 2, b0 + 0.46, yaw=90.0, room_='bath')
    unit('mirror_cabinet', 'medicine_cabinet', X0, b0 + 0.46, 1.56, 90.0, 'bath')
    put('towel', 'towel_on_bar', 1, 'bath', X0 + 0.82, b0, 1.22, 180.0)
    put('toilet_roll', 'toilet_roll_holder', 1, 'bath', X0, b0 + 0.868, 0.66, 90.0)
    put('bath_mat', 'bath_mat', 1, 'bath', X0 + 1.10, b0 + 1.40, LAID_TOP, 3.0)
    put('bath_towel', 'towel_hand_crumpled', 1, 'bath', X0 + 1.21, b0 + 1.35, LAID_TOP + 0.018, 40.0)
    # dining, seen from the living room
    put('table', 'table_wood_plain', 1, 'dining', HALL_X1 + PART + 1.33, MID_Y0 + 1.75, yaw=92.0)
    put('table_bag', 'bag_cloth_slumped', 1, 'dining', HALL_X1 + PART + 1.29, MID_Y0 + 1.96, SIZES['table_wood_plain'][2], 24.0)
    put('dining_chair_a', 'chair_wood_ladderback_blue', 1, 'dining', HALL_X1 + PART + 0.50, MID_Y0 + 1.30, yaw=38.0)
    put('dining_chair_b', 'chair_wood_white', 1, 'dining', HALL_X1 + PART + 2.16, MID_Y0 + 1.98, yaw=-128.0)
    dine_w, dine_e, dine_n = HALL_X1 + PART, STAIR_X0 - PART, FLIGHT_Y1 - PART
    # flat on the floor, square to the wall behind it, clear of the baseboard
    put('dining_box', 'cardboard_box_taped', 1, 'dining', dine_w + SIZES['cardboard_box_taped'][0] / 2 + 0.02,
        dine_n - SIZES['cardboard_box_taped'][1] / 2 - 0.016, LAID_TOP)
    put('table_papers', 'papers_table_pile', 1, 'dining', dining_x, MID_Y0 + 1.38, SIZES['table_wood_plain'][2], 88.0)
    put('dining_calendar', 'wall_calendar_paper', 1, 'dining', dining_x - 0.55, dine_n, 1.50)
    put('dining_outlet', 'outlet_plate', 1, 'dining', dine_e - 0.45, dine_n, OUTLET_Z)
    put('dining_print', 'picture_frame_thin_print', 1, 'dining', dine_e, MID_Y0 + 1.95, 1.50, -90.0)
    # on the stub of wall beside the wide opening from the living room
    put('switch_dining', 'switch_plate', 1, 'dining', dining_x - 1.8 / 2 - 0.12, MID_Y0, SWITCH_H, 180.0)
    put('dining_fixture', 'ceiling_light_dining', 1, 'dining', dining_x, MID_Y0 + 1.75, LIVING_H)

    # kitchen: the sink under the back window, one counter line to the partition corner
    width = lambda asset: SIZES[asset][0]
    back = Y1 - CABINET_BACK
    unit('drawers_a', 'drawer_base', RUN_X0 + width('drawer_base') / 2, back)
    unit('cabinet_a', 'base_cabinet', RUN_X0 + width('drawer_base') + width('base_cabinet') / 2, back)
    unit('sink_cabinet', 'sink_base', SINK_X, back)
    filler = width('cabinet_filler')
    put('filler_a', 'cabinet_filler', 1, 'kitchen', SINK_X - (width('sink_base') + filler) / 2, back)
    put('filler_b', 'cabinet_filler', 1, 'kitchen', SINK_X + (width('sink_base') + filler) / 2, back)
    put('counter_a', 'counter_run', 1, 'kitchen', RUN_X0 + COUNTER_L / 2, back)
    put('counter_b', 'counter_sink', 1, 'kitchen', SINK_X, back)
    unit('sink_bowls', 'sink', SINK_X, back)
    unit('wall_unit_a', 'wall_cabinet', RUN_X0 + 0.61, Y1 - WALL_CABINET_BACK, WALL_UNIT_Z)
    # the range on the partition wall, drawers and their top beside it
    range_y = BACK_Y0 + 1.25
    drawers_y = range_y + (width('range') + width('drawer_base')) / 2 + 0.006
    unit('stove', 'range', KITCHEN_X1 - RANGE_BACK, range_y, yaw=-90.0)
    unit('drawers_b', 'drawer_base', KITCHEN_X1 - CABINET_BACK, drawers_y, yaw=-90.0)
    put('counter_c', 'counter_short', 1, 'kitchen', KITCHEN_X1 - CABINET_BACK, drawers_y, yaw=-90.0)
    unit('wall_unit_b', 'wall_cabinet', KITCHEN_X1 - WALL_CABINET_BACK, drawers_y + 0.16, WALL_UNIT_Z, -90.0)
    # what is used, where it is used
    put('dish_rack', 'dish_rack', 1, 'kitchen', SINK_X - 0.84, back - 0.02, COUNTER_TOP, -4.0)
    board = (RUN_X0 + 0.28, back - 0.09)
    put('board', 'cutting_board_wood', 1, 'kitchen', *board, COUNTER_TOP, -7.0)
    put('board_things', 'things_cutting_board', 1, 'kitchen', *board, COUNTER_TOP + 0.037, -7.0)
    put('counter_things', 'things_counter_back', 1, 'kitchen', RUN_X0 + 0.25, back + 0.175, COUNTER_TOP)
    # the toaster's plug meets the plate's lower socket: the cord was made for these distances
    toaster_x = RUN_X0 + 0.615
    plate = SIZES['outlet_plate'][1]
    put('toaster', 'toaster_two_slot', 1, 'kitchen', toaster_x, Y1 - plate - BOUNDS['toaster_two_slot'][1], COUNTER_TOP)
    put('counter_outlet', 'outlet_plate', 1, 'kitchen', toaster_x - 0.06, Y1, COUNTER_TOP + 0.213)
    put('sink_things', 'things_sink_side', 1, 'kitchen', KITCHEN_X1 - 0.09, back, COUNTER_TOP)
    put('stove_things', 'things_beside_stove', 1, 'kitchen', KITCHEN_X1 - 0.217, drawers_y - 0.026, COUNTER_TOP, -90.0)
    put('kitchen_towel', 'towel_dish_on_hook', 1, 'kitchen', KITCHEN_X1, Y1 - 0.90, 1.33, -90.0)
    put('kitchen_mat', 'mat_woven_small', 1, 'kitchen', SINK_X - 0.04, back - 0.65, LAID_TOP, 3.0)
    put('kitchen_clock', 'wall_clock_steel', 1, 'kitchen', SINK_X, Y1, 2.32)
    put('kitchen_bin', 'bin_swing_top', 1, 'kitchen', X0 + 0.15, BACK_Y0 + 2.31, LAID_TOP, 87.0)
    put('kettle', 'kettle', 1, 'kitchen', KITCHEN_X1 - 0.45, range_y - 0.18, COUNTER_TOP, -118.0)
    put('pot', 'pot_enamel', 1, 'kitchen', KITCHEN_X1 - 0.24, range_y + 0.17, COUNTER_TOP, 23.0)
    fridge_y = BACK_Y0 + 0.44
    unit('fridge', 'fridge', X0 + FRIDGE_BACK + 0.01, fridge_y, yaw=90.0)
    put('fridge_papers', 'papers_magnets_panel', 1, 'kitchen', X0 + 0.38, fridge_y + SIZES['fridge'][0] / 2, 1.20, 180.0)
    put('kitchen_chair', 'chair_wood_ladderback_blue', 1, 'kitchen', KITCHEN_X1 - 0.38, BACK_Y0 + 0.40, yaw=-20.0)
    put('broom', 'broom_push_leaning', 1, 'kitchen', X0 + 0.30, BACK_Y0 + 1.45, yaw=90.0)
    put('can', 'watering_can_galvanised', 1, 'kitchen', X0 + 0.14, BACK_Y0 + 1.90, yaw=16.0)
    # bedroom: the bed's head on the party wall, its blanket hanging off the far side; garage
    put('bed', 'bed_double_slept_in', 1, 'bedroom', X1 - BOUNDS['bed_double_slept_in'][1] - 0.02, Y1 - 1.42, yaw=-90.0)
    put('laundry', 'laundry_basket_full', 1, 'bedroom', KITCHEN_X1 + PART + 0.40, Y1 - 0.33, LAID_TOP, 94.0)
    window_x = (KITCHEN_X1 + X1) / 2
    put('bedroom_blind', 'mini_blind_122x107', 1, 'bedroom', window_x, Y1, BLIND_TOP + BOUNDS['mini_blind_122x107'][2])
    put('nightstand', 'nightstand_painted', 1, 'bedroom', X1 - 0.30, Y1 - 0.29, yaw=-4.0)
    put('clock', 'alarm_clock_twin_bell', 1, 'bedroom', X1 - 0.34, Y1 - 0.30, 0.616, -27.0)
    # the cord's end, 0.60 along, goes in behind the nightstand
    put('bedroom_cord', 'outlet_plate_with_plug_cord', 1, 'bedroom', X1 - 0.30 - 0.60, Y1, OUTLET_Z)
    put('bedroom_outlet', 'outlet_plate', 1, 'bedroom', window_x - 0.50, Y1, OUTLET_Z)
    put('garage_box_a', 'cardboard_box_taped', 0, 'garage', X1 - 0.34, Y1 - 0.40, yaw=98.0)
    put('garage_box_b', 'cardboard_box_taped', 0, 'garage', X1 - 0.36, Y1 - 1.01, yaw=76.0)   # beside it: an open flap carries nothing
    put('garage_dustpan', 'dustpan_painted', 0, 'garage', X1 - 0.90, Y1 - 0.30, yaw=31.0)
    # fixtures: switches and ceiling lamps
    put('switch_entry', 'switch_plate', 1, 'entry', X0, front.entry_y0 + 0.55, SWITCH_H, 90.0)
    put('switch_kitchen', 'switch_plate', 1, 'kitchen', HALL_CX - 0.62, BACK_Y0, SWITCH_H, 180.0)
    put('switch_hall', 'switch_plate', 1, 'hall', FRONT_X0, MID_Y0 + 1.55, SWITCH_H, 90.0)
    put('switch_bath', 'switch_plate', 1, 'bath', COLUMN_X1, front.bath_y0 + 1.33, SWITCH_H, -90.0)
    put('switch_bedroom', 'switch_plate', 1, 'bedroom', KITCHEN_X1 + PART + 1.24, BACK_Y0, SWITCH_H, 180.0)
    put('switch_garage', 'switch_plate', 0, 'garage', STAIR_X0 - PART, GARAGE_SPLIT + 0.10, SWITCH_H, -90.0)
    # the top storey's ceiling stands at the plan's height, the one below a floor's thickness lower
    put('bath_fixture', 'ceiling_lamp_globe', 1, 'bath', X0 + 0.95, front.bath_y0 + 1.05, LIVING_H)
    put('hall_fixture', 'ceiling_socket_bulb_pull_chain', 1, 'hall', HALL_CX, MID_Y0 + 2.2, LIVING_H)
    put('kitchen_fixture', 'ceiling_lamp_globe', 1, 'kitchen', (X0 + KITCHEN_X1) / 2, (BACK_Y0 + Y1) / 2, LIVING_H)
    put('bedroom_fixture', 'ceiling_lamp_globe', 1, 'bedroom', (KITCHEN_X1 + PART + X1) / 2, (BACK_Y0 + Y1) / 2, LIVING_H)
    put('garage_fixture', 'ceiling_socket_bulb_pull_chain', 0, 'garage', (FRONT_X0 + X1) / 2, 3.4, SILL - UNDER_SLAB)

    for id_, asset, x, out, z, yaw in YARD:
        put(id_, asset, 0, 'yard', x, DEPTH + out, z, yaw)

    at = {p['id']: p['at'] for p in placements}
    level = {p['id']: p['level'] for p in placements}
    candela = round(LUMENS / (4 * math.pi), 1)
    for id_, owner, lift in (('living_light', 'living_table_lamp', 0.455), ('hall_light', 'hall_fixture', -0.12),
                             ('kitchen_light', 'kitchen_fixture', -0.44), ('bath_light', 'bath_fixture', -0.44),
                             ('bedroom_light', 'bedroom_fixture', -0.44), ('garage_light', 'garage_fixture', -0.12),
                             ('dining_light', 'dining_fixture', -0.08)):
        x, y, z = at[owner]
        lamps.append({'id': id_, 'level': level[owner], 'at': [x, y, r(z + lift)], 'color': WARM_2700K, 'candela': candela,
                      'radius_m': BULB_R, 'belongs_to': owner})
    # left on: the table lamp and the dining room, which gets its daylight through another room
    for lamp in lamps:
        if lamp['id'] in ('living_light', 'dining_light'):
            lamp['lit'] = True

    # the fridge's own bulb, lit by its fresh-food door
    fx, fy, fz = at['fridge']
    bx, by, bz = FRIDGE_BULB['at']
    turn = math.radians(next(q for q in placements if q['id'] == 'fridge')['yaw_deg'])
    lamps.append(dict(FRIDGE_BULB, id='fridge_bulb', level=1, belongs_to='fridge_door_fresh',
                      at=[r(fx + math.cos(turn) * bx - math.sin(turn) * by),
                          r(fy + math.sin(turn) * bx + math.cos(turn) * by), r(fz + bz)]))
    parts.extend(blind_parts('bedroom_blind'))
    for id_, asset in units:
        own = {p[0] for p in UNIT_PARTS[asset]}
        for node, motion, handle, prompt, seconds, *drives in UNIT_PARTS[asset]:
            level_ = next(q['level'] for q in placements if q['id'] == id_)
            part = {'id': f'{id_}_{node}', 'level': level_, 'placement': id_, 'nodes': [node], 'motion': motion,
                    'handle': handle, 'prompt': prompt, 'seconds': seconds,
                    'collider': motion['type'] != 'turn' and node != 'lever'}
            if drives:
                part['drives'] = [f'{id_}_{d}' if d in own else d for d in drives]
            if LEFT_OPEN.get(id_.removeprefix('room_')):
                part['open_at_first'] = LEFT_OPEN[id_.removeprefix('room_')]
            parts.append(part)
    # the wall switch and the lamp's own work each other, so either one turns it off
    for plate, *works in (('switch_entry', 'living_light', 'living_table_lamp_switch'), ('switch_hall', 'hall_light'),
                          ('switch_kitchen', 'kitchen_light'), ('switch_bath', 'bath_light'),
                          ('switch_bedroom', 'bedroom_light'), ('switch_garage', 'garage_light'),
                          ('switch_dining', 'dining_light')):
        parts.append({'id': f'{plate}_toggle', 'level': level[plate], 'placement': plate, 'nodes': ['toggle'],
                      'motion': TOGGLE[0], 'handle': TOGGLE[1], 'prompt': 'Flip switch', 'seconds': 0.12,
                      'drives': works})
    # the back doors' leaves (the game draws a plain 0.9 m leaf mid-wall), swinging in
    for id_, level, prompt in (('back_door', 1, 'Open back door'), ('yard_door', 0, 'Open yard door')):
        hinge = [r(EXIT_X - 0.45), r(DEPTH - EXT / 2), 0.0]
        parts.append({'id': id_, 'level': level, 'motion': {'type': 'hinge', 'pivot': hinge, 'open_deg': -93.0},
                      'handle': [r(EXIT_X + 0.34), r(DEPTH - EXT / 2 - 0.05), 0.914], 'prompt': prompt,
                      'seconds': 0.9, 'collider': True})
    return placements, lamps, parts


def needs(front):
    return {
        'clear_width_m': WIDTH,
        'clear_depth_m': r(DEPTH - EXT),
        'sill_m': [r(SILL - 0.08), r(SILL + 0.08)],
        'door_offset_m': [-0.05, 0.05],     # the plan stands against the party wall on the door's side
        'door_depth_m': [-0.1, 0.1],     # about the plan's own front door
        'openings': [{'id': 'living_bay', 'level': 1, 'at': [r(front.bay_x), -BAY_DEPTH], 'width_m': front.pane,
                      'sill_m': BAY_SILL, 'head_m': BAY_HEAD, 'position_tolerance_m': front.pane_tol,
                      'size_tolerance_m': 0.35}],
        'exits': [{'id': 'kitchen_exit', 'level': 1, 'at': [r(EXIT_X), DEPTH], 'position_tolerance_m': EXIT_TOL,
                   'along_wall': True, 'part': 'back_door'},
                  {'id': 'yard_exit', 'level': 0, 'at': [r(EXIT_X), DEPTH], 'position_tolerance_m': EXIT_TOL,
                   'part': 'yard_door'}],
    }


def finishes():
    # floors by use, wood as built [S], the bath's mosaic and the kitchen's later vinyl chosen; wall paint sampled (uncalibrated) from a lit painted wall in the reference set
    floors = {'living': 'oak strip, 57 mm', 'dining': 'oak strip, 57 mm', 'hall': 'oak strip, 57 mm',
              'bedroom': 'fir plank, 76 mm', 'entry': 'oak strip, 57 mm', 'landing': 'fir plank, 76 mm',
              'stair': 'fir plank, 76 mm', 'kitchen': 'sheet vinyl', 'bath': 'white hexagonal tile, 25 mm',
              'storage': 'fir plank, 76 mm', 'garage': 'sealed concrete'}
    by_kind = {k: {'floor': v, 'wall_color_srgb': '#C2C0BC',
                   'base_trim_height_m': 0.0 if k in ('garage', 'stair') else BASEBOARD}
               for k, v in floors.items()}
    return [{'name': 'repainted, old floors', 'by_kind': by_kind}]


def home(door_depth):
    """The record for a house whose front door stands `door_depth` back."""
    front = Front(door_depth)
    placements, lamps, parts = furnish(front)
    return {
        'id': front.id, 'family': FAMILY, 'name': 'Stucco row home over its garage', 'archetype': 'stucco-row',
        'era': '1930s-40s, altered', 'storeys': 2, 'front_width_m': WIDTH, 'depth_m': DEPTH,
        'exterior_wall_m': EXT, 'partition_m': PART, 'selection_weight': 0.0, 'opt_in': True, 'fixed': True, 'true_lux': True,
        'needs': needs(front), 'levels': levels(front), 'finishes': finishes(),
        'areas': [yard_area()],
        'placements': placements, 'lamps': lamps, 'parts': parts,
    }


def plans():
    return [home(d) for d in FRONTS]
