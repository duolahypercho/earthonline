"""The floor's sizes, the atlas layout and the finish. Rooms are read from house-plans/walk_in_home.py by pieces.py."""
RES = 4096
DENSITY = 1175.0                     # texels/m: under the installer's 1200, so the set stays 4096
BOARD = 0.057
PITCH, GAP_PX, WOOD_PX = 73, 3, 67
NROWS = RES // PITCH                 # 56
PAD = 4
LEN_PX = RES - 2 * PAD
TOP = 0.002                          # top surface over the origin
PART = 0.12

# rows by finish: at the walls (old varnish), between, the worn middle of a room, and rows whose two ends are
# wall finish running into middle finish
OUTER, HALF, MIDDLE, END = 0, 1, 2, 3
ROWS = [OUTER] * 10 + [HALF] * 6 + [MIDDLE] * 24 + [END] * 16
DARK_ROWS = {OUTER: 2, HALF: 1, MIDDLE: 3, END: 2}    # the rows of each kind that are clearly darker
DARK_SHARE = 1 / 10                                   # boards that draw from them
END_FULL, END_GONE = 0.25, 0.45      # m from a row's end: wall finish up to here, middle finish beyond there

# one species, one varnish: Oklab hue (degrees), chroma over lightness and lightness of the scanned boards themselves
# (scripts/true_colour.py, work/true_colour.json: 63.1, 0.164, 0.552). Not the photo's: a camera's contrast is in its
# pixels already and the game adds its own, which made the first floor half as bright as the wood and dark red.
HUE = 63.1
# 12-24, after two critic rounds ("very orange"): old_wooden_floor_01 is an unusually red old floor. The strength lies half way
# to an ordinary oak's scan (oak_veneer_01, 0.111). Sent through the game's camera (r41, view 09 and 07) that shows a chroma
# of 28 to 33; the photographed floor c8267168 shows 29 to 31, the old value 37 to 44, 0.111 itself only 16 to 19.
# The hue stays the floor scans'. 0.141 here gives 0.138 over all boards.
CHROMA_L = 0.141
LIGHT = 0.555                        # Oklab L of an ordinary board's albedo
# the ranges do come from the photo (work/photo.json), over 1.4, the slope of the game's tone curve at a floor's light
ROW_L_SD = 0.034                     # board to board, on top of the darker ones and the wear zones
DARK_L = 0.885
INSIDE_SD = 0.077                    # light-dark range inside a board

# scanned boards used (numbers as on work/boards_N.jpg): straight and cathedral oak without cracks, knots,
# pale or black streaks, paint or blotches
KEEP = sorted(set(range(0, 75)) - {0, 6, 7, 9, 11, 16, 19, 20, 25, 26, 27, 31, 41, 42, 44, 50, 51} | {94, 95, 97, 100, 102, 104, 121, 173, 174})
