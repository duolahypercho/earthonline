# Household items

Scripts that build the ordinary things in and around a home: kitchen, bathroom, fridge, lamps and plates (`hard/`),
and what hangs on a house front, such as doors, gates, lights, meters and pipes (`front/`). Nothing in them belongs to
one house. A plan or a rules file places the items by name. `items/` turns openly licensed scans (chairs, a television,
bins, pots, books, food) into the same format. `soft/` makes the cloth things: couch, armchair, bed, curtains, rug,
cushions, throw and jacket, mostly with a cloth solver. `floor/` lays strip floors board by board for a plan's rooms, `floor2/` the kitchen's, bath's and bedroom's.
`things/` makes what people leave about: mugs, mail, books, tins, towels, plants.
`things/thin/` takes triangles out of made items where they do not show (`things/thin/THIN.md`).

- `hard/HARD.md`, `front/FRONT.md`, `soft/SOFT.md`, `floor/FLOOR.md`, `floor2/FLOOR.md`, `things/THINGS.md`: how to run, size sources, checks, and what is still a guess or looks fake.
- `<set>/scripts/run.sh <script.py>`: one script in headless Blender, on the processor. `all.sh` builds the whole set.
- Output goes beside `scripts/`: `out/<item>/` with GLBs in metres, separate moving parts, detail levels, collision
  boxes and provenance. It is not kept in Git. `hard/FILES.sha256` lists the files this version made.
- Surfaces are scanned CC0 materials at their true size. `hard/scripts/fetch_surfaces.py`
  and `fetch_fonts.py` download the ones that set uses; `front/FRONT.md` lists the others.
- `items/ITEMS.md`: commands, loader limits and results; `items/table.md`: each scan's size, checks and wear;
  `items/FILES.md`: file hashes. `LICENCES.md`: author, page and licence of everything, written by `licences.py`. `install.py <folder>` copies checked items
  into `external/household-items/` and their records into `public/assets/items/` (`Docs/ASSET-STORE.md`); `check_installed.py` checks both.
- The couch's shape comes from an AI generator (Tripo Studio) and its record says so. Its cloth and wood are CC0 scans.
- Real maker names found on scans were painted out. Invented food and cleaner labels were kept.
- Maker names in comments are size sources only. No item carries a name or a logo.

Items made from pictures are described in `../generated-items/README.md`.
