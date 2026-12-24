# Fewer triangles for made items

A made item often has far more triangles than its shape needs: a curtain from a cloth solver is a regular grid, also where it
hangs flat. `simplify.py` collapses edges of the installed GLB and leaves everything else in the file as it is. It works on
any item with one `POSITION`, `NORMAL` and `TEXCOORD_0` per part; nothing in it knows an item by name.

## Limits a thin file has to meet
- 99.9 % of the surface within 0.5 mm and all of it within 1 mm, from the old to the new and from the new to the old.
- Texture coordinates slide by at most one texel of a 2048 map at the 99th percentile. Islands, seams, hard edges and open
  borders stay. Points that two materials share do not move.
- The same nodes, materials, names and picture bytes. No empty triangle, no face turned over.
- The picture: rendered from 0.5 and 1.5 m, original beside thin, the mean over any 12 x 12 pixels differs by at most 8 of 255
  (`patch.py`). Distance alone does not show a changed shade: the thin coat was inside every limit above, and the front of its
  bag still went 33 of 255 darker.

## Running
From this folder, on the processor, about ten minutes an item and trial:

    sh scripts/blender.sh search.py <item> 0.5,1.1,30        # mm, texels, degrees a shaded normal may turn; several allowed
    sh scripts/blender.sh assemble.py <item>                 # the strongest trial that passes -> out/<item>/<item>.glb
    sh scripts/blender.sh render.py <item>                   # needs the views in scripts/spots.json
    python scripts/patch.py <item>                           # needs Pillow
    python3 scripts/record.py <item>                         # out/<item>/thin.json, or why not

Then `install.py` puts the thin file in place of the one it was made from. It stops if that one has changed since. The old
file stays in the shared folder for the builds that list it, and the provenance names it under `thinnedFrom`.

## Results
| item | triangles | as drawn (cloth: both sides) | farthest | largest patch |
|---|---|---|---|---|
| `bed_double_slept_in` | 51,290 to 30,353 | the same | 0.55 mm | 4 |
| `boots_rubber_pair` | 28,064 to 7,096 | the same | 0.61 mm | 6 |
| `curtain_faded_drawn` | 17,966 to 3,568 | 35,932 to 7,136 | 0.55 mm | 6 |
| `curtain_faded_gathered` | 9,580 to 1,899 | 19,160 to 3,798 | 0.56 mm | 4 |
| `throw_blanket_dark_fringed` | 17,394 to 11,297 | 34,788 to 22,594 | 0.55 mm | 3 |

`broom_push_leaning` was left alone: its bristles are 26,304 of the 31,888 triangles drawn, and none could go within the limit.
`coat_on_hook` too: with shaded normals held to 30 and to 6 degrees (33,398 to 10,084 and 10,801 triangles) the rolled rim of its
bag and the hem of the coat still changed by 29 to 33 of 255. Why is not known.

## Not proven
- The pictures are plain Blender renders, not the game's. What the game saves was not measured.
- The rubber boots' normals turn by up to 14.5 degrees at the 99th percentile, so a sparkle on them can move by a pixel.
- Blender's own search for the nearest face was wrong by up to 1.4 mm on long sliver triangles; `geom.py` checks every distance
  over 0.3 mm again.
