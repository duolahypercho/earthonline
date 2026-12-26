"""What each soft item is made of. Names say what the thing is, not where it goes."""
def couch_boxes(lo, hi):
    return [((lo[0], 0.0, -0.25), (hi[0], 0.44, hi[2])),                       # seat
            ((lo[0], 0.0, lo[2]), (hi[0], hi[1], -0.14)),                      # back with cushions
            ((lo[0], 0.0, -0.14), (-0.84, 0.62, hi[2])),                       # arms
            ((0.84, 0.0, -0.14), (hi[0], 0.62, hi[2]))]
ITEMS = {
    'couch_three_seat_worn': dict(
        blend='low.blend', object='low', npz='low.npz', tag='couch', res=4096, loader='hero', boxes=couch_boxes,
        materials={'cloth': 'couch_cloth:fabric:interior'}, lods=[14000, 5200],
        title='worn three-seat couch', author='shape: generated mesh (AI, Tripo Studio), rebuilt by script', ai=True,
        licence='project generation; fabric and wood scans CC0-1.0', source='generated/raw/couch/couch.glb',
        local=['generated/raw/couch/couch.glb'], fabrics=['hessian_380'], surfaces=['weathered_brown_planks_diff', 'weathered_brown_planks_nor_gl'],
        scripts=['prep.py', 'low.py', 'bake.py', 'compose.py', 'tex.py', 'export.py', 'glbw.py', 'items_cfg.py'],
        changes=['scaled to 2.13 m wide, front +Z, origin on the floor at the footprint centre', 'flat chamfered backrest ends rounded',
                 'retopologised to one closed mesh, one UV chart per cloth panel', 'generated weave, normal and roughness maps dropped',
                 'cloth is a scanned CC0 fabric at true size; generated colour kept only as soft stains, baked light fitted out',
                 'wear, pilling, dust, lint and crumbs added by script']),
}

def one_box(lo, hi): return [(lo, hi)]
def throw_boxes(lo, hi): return [((lo[0], lo[1], lo[2]), (hi[0], hi[1], min(hi[2], lo[2] + 0.04)))]   # only the cloth hanging outside the back
ITEMS['throw_blanket_dark_fringed'] = dict(
    blend='throw.blend', object='throw', tag='throw', res=4096, loader='hero', boxes=throw_boxes, double=True,
    materials={'cloth': 'throw_cloth:fabric:interior'}, lods=[6000, 2200], title='thin dark fringed throw with a woven border',
    author='made by script; fabric scan by colormass and Rico Cilliers', licence='CC0-1.0', source='https://polyhaven.com/a/poly_wool_herringbone',
    fabrics=['poly_wool_herringbone'], pivot="same origin and facing as couch_three_seat_worn: place both with one transform",
    scripts=['throw.py', 'drape.py', 'cloth.py', 'tex.py', 'export.py', 'glbw.py', 'items_cfg.py'],
    changes=['1.27 x 1.52 m sheet (50 x 60 in) settled on the couch by a position-based cloth solve, held within 3 cm of the back plane', 'fringe as single-sided ribbons, drawn double sided',
             'scanned CC0 weave at true size, dyed dark, border stripes, lint'])
ITEMS['couch_three_seat_worn']['front_is'] = 'the side people sit on'
PLACED = {'cushion_print': dict(u=-0.63, v=-0.04, z=0.46, turn_deg=9, pitch_deg=16), 'cushion_green': dict(u=0.57, v=-0.01, z=0.45, turn_deg=-17, pitch_deg=11)}
for tag, note in (('cushion_print', 'the printed cover faded, sun bleached and soiled'), ('cushion_green', 'a plain dusty green cover')):
    ITEMS[tag.replace('cushion_print', 'cushion_loose_faded_print').replace('cushion_green', 'cushion_loose_green')] = dict(
        blend=f'{tag}.blend', object=tag, tag=tag, res=4096, loader='prop', boxes=one_box, materials={'cloth': tag + ':fabric:interior'},
        lods=[1500, 600], title='loose square cushion', placed=PLACED[tag], author='Serhii Khromov (scan); covers by script', licence='CC0-1.0',
        source='https://polyhaven.com/a/throw_pillows_01', models=['throw_pillows_01'],
        fabrics=['poly_wool_herringbone' if tag == 'cushion_print' else 'hessian_380'],
        scripts=['pillows.py', 'cloth.py', 'tex.py', 'export.py', 'glbw.py', 'items_cfg.py'],
        changes=['one cushion of the scanned pair, turned to face +Z, sized, on the floor', 'own UV atlas', note, 'scanned CC0 weave added at true size'])

def thin_box(lo, hi): return [(lo, hi)]
for name, extra in (('curtain_faded_gathered', 'pushed well back'), ('curtain_faded_drawn', 'drawn further across, pulled toward one side')):
    ITEMS[name] = dict(blend=name + '.blend', object=name, tag=name, res=4096, loader='prop', boxes=thin_box, double=True,
        materials={'cloth': name + ':fabric:interior'}, lods=[7000, 2500], title='faded curtain panel, ' + extra,
        author='made by script; fabric scan by colormass and Rico Cilliers', licence='CC0-1.0', source='https://polyhaven.com/a/rough_linen', fabrics=['rough_linen'],
        scripts=['flat.py', 'drape.py', 'cloth.py', 'tex.py', 'export.py', 'glbw.py', 'items_cfg.py'], pivot='bottom centre of the panel; front +Z is the room side',
        changes=['2.25 m panel on wooden rings, ' + extra, 'hung from uneven gathers and settled by a cloth solve, hem crooked', 'scanned CC0 linen at true size, sun faded at the free edge and glass-side folds'],
        rod=dict(centre_above_origin_m=2.258, rod_item='curtain_rod_long', rod_origin_above_origin_m=2.236))
ITEMS['curtain_rod_long'] = dict(blend='curtain_rod_long.blend', object='curtain_rod_long', tag='curtain_rod_long', res=4096, loader='prop', boxes=thin_box,
    materials={'wood': 'curtain_rod:wood:interior'}, lods=[900, 450], title='long wooden curtain rod with end knobs and brackets', author='made by script; wood scan by Dimitrios Savva and Rico Cilliers',
    licence='CC0-1.0', source='https://polyhaven.com/a/weathered_brown_planks', surfaces=['weathered_brown_planks_diff', 'weathered_brown_planks_nor_gl'],
    scripts=['flat.py', 'cloth.py', 'tex.py', 'export.py', 'glbw.py', 'items_cfg.py'], pivot='underside centre of the rod', changes=['4.10 m rod, 22 mm, end knobs, dust on top', 'three wall brackets, the wall 0.1165 m behind the centre', 'grain along the rod'])
ITEMS['rug_worn_bordered'] = dict(blend='rug_worn_bordered.blend', object='rug_worn_bordered', tag='rug_worn_bordered', res=4096, loader='prop', boxes=thin_box,
    materials={'cloth': 'rug_worn:fabric:interior'}, lods=[3500, 900], title='worn bordered rug', author='made by script; carpet scan from Poly Haven',
    licence='CC0-1.0', source='https://polyhaven.com/a/dirty_carpet', fabrics=['dirty_carpet'],
    scripts=['flat.py', 'cloth.py', 'tex.py', 'export.py', 'glbw.py', 'items_cfg.py'], pivot='floor centre; long side along X',
    changes=['2.40 x 1.70 m, one corner lifted', 'woven border and lozenges by script', 'scanned CC0 carpet pile, trodden path, fading, stains, crumbs'])

def chair_boxes(lo, hi):
    w, h = hi[0], hi[1]
    return [((lo[0], 0.0, -0.22), (w, 0.45, hi[2])), ((lo[0], 0.0, lo[2]), (w, h, -0.22)),
            ((lo[0], 0.45, -0.22), (-w + 0.07, 0.62, hi[2])), ((w - 0.07, 0.45, -0.22), (w, 0.62, hi[2]))]
ITEMS['armchair_wood_leather_worn'] = dict(blend='armchair_wood_leather.blend', object='armchair_wood_leather', tag='armchair_wood_leather', res=4096, loader='prop', boxes=chair_boxes,
    materials={'cloth': 'armchair_worn:wood:interior'}, lods=[5000, 2000], title='worn wooden armchair with leather cushions', author='Vibrant Nordic (scan); wear by script',
    licence='CC0-1.0', source='https://polyhaven.com/a/modern_arm_chair_01', models=['modern_arm_chair_01'], fabrics=['brown_leather'], extern=['american_walnut_veneer'], front_is='the side people sit on',
    scripts=['chair.py', 'cloth.py', 'tex.py', 'export.py', 'glbw.py', 'items_cfg.py'],
    changes=['both scan materials packed into one atlas', 'leather browned and paled where sat on; grain and cracking from a scanned CC0 leather at true size, strongest at the seat front and arm sides; wood rubbed; dust and lint',
             'back board: straight-grained CC0 walnut veneer scan at its real size, grain level, finish worn at the top edge and corners'])

def coat_boxes(lo, hi): return [((lo[0], lo[1], 0.0), (hi[0], hi[1], hi[2]))]
ITEMS['coat_on_hook'] = dict(blend='coat.blend', object='coat', tag='coat', res=4096, loader='prop', boxes=coat_boxes, double=False,
    materials={'cloth': 'coat_canvas:fabric:interior'}, lods=[9000, 3500], title='waxed canvas jacket and cloth tote on a two-hook rail',
    author='made by script; fabric scans by colormass and Rico Cilliers, wood scan by Dimitrios Savva and Rico Cilliers', licence='CC0-1.0', source='https://polyhaven.com/a/hessian_380',
    fabrics=['hessian_380', 'rough_linen', 'ribbed_corduroy'], surfaces=['weathered_brown_planks_diff', 'weathered_brown_planks_nor_gl'],
    front_is='the side seen from the room', pivot='on the wall, middle of the item, at the hooks (hang at 1.65 m above the floor)',
    scripts=['coat.py', 'softsim.py', 'cloth.py', 'tex.py', 'export.py', 'glbw.py', 'items_cfg.py'],
    changes=['closed body and sleeve tubes shaped as they hang, settled in the cloth solver; collar, placket, buttons and flaps as separate pieces; tote with sagging mouth and two straps', 'scanned CC0 cloth at true size, wax wear, stitching, snaps, cord collar'])

def bed_boxes(lo, hi):
    return [((-0.73, 0.0, lo[2]), (0.73, 0.55, 0.965)),          # frame and mattress
            ((-0.73, 0.0, -0.985), (0.73, hi[1], -0.93)),        # headboard
            ((-0.66, 0.55, -0.93), (0.66, 0.68, -0.45))]         # pillows
ITEMS['bed_double_slept_in'] = dict(blend='bed.blend', object='bed', tag='bed_cloth', res=4096, loader='prop', boxes=bed_boxes, materials={},
    atlases={'a0': ('bed_cloth', 'bed_cloth:fabric:interior'), 'a1': ('bed_base', 'bed_base:fabric:interior')},
    lods=[18000, 7000], title='slept-in full size bed with a wooden headboard', front_is='the foot end',
    author='made by script; fabric scans by colormass and Rico Cilliers, wood scan by Dimitrios Savva and Rico Cilliers', licence='CC0-1.0',
    source='https://www.sleepfoundation.org/mattress-sizes/full-size-bed', fabrics=['rough_linen', 'poly_wool_herringbone'], surfaces=['weathered_brown_planks_diff', 'weathered_brown_planks_nor_gl'],
    scripts=['bed.py', 'c1/blanket.py', 'drape.py', 'softsim.py', 'cloth.py', 'tex.py', 'export.py', 'glbw.py', 'items_cfg.py'],
    changes=['54 x 75 in mattress; frame and plank headboard made by script', 'quilt with a thrown-back corner and wool blanket settled by the cloth solver',
             'two unequal pillows, one with a head dent', 'scanned CC0 cloth and wood at true size',
             '1.52 x 1.27 m wool blanket, 6 mm, with a stitched binding, thrown back over the foot corner'])
