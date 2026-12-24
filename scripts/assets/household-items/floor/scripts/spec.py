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

# one species, one varnish: Oklab hue (degrees) and chroma over lightness, both from work/photo.json
HUE = 58.3
CHROMA_L = 0.178
LIGHT = 0.445                        # Oklab L of an ordinary board's albedo
ROW_L_SD = 0.048                     # board to board, on top of the darker ones and the wear zones
DARK_L = 0.83
INSIDE_SD = 0.108                    # light-dark range inside a board, work/photo.json inside_sd

# scanned boards used (numbers as on work/boards_N.jpg): straight and cathedral oak without cracks, knots,
# pale or black streaks, paint or blotches
KEEP = sorted(set(range(0, 75)) - {0, 6, 7, 9, 11, 16, 19, 20, 25, 26, 27, 31, 41, 42, 44, 50, 51} | {94, 95, 97, 100, 102, 104, 121, 173, 174})
