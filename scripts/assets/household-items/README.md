# Household items modelled by hand

Scripts that build the ordinary things in and around a home: kitchen, bathroom, fridge, lamps and plates (`hard/`),
and what hangs on a house front, such as doors, gates, lights, meters and pipes (`front/`). Nothing in them belongs to
one house. A plan or a rules file places the items by name.

- `hard/HARD.md`, `front/FRONT.md`: how to run, size sources, checks, and what is still a guess or looks fake.
- `<set>/scripts/run.sh <script.py>`: one script in headless Blender, on the processor. `all.sh` builds the whole set.
- Output goes beside `scripts/`: `out/<item>/` with GLBs in metres, separate moving parts, detail levels, collision
  boxes and provenance. It is not kept in Git. `hard/FILES.sha256` lists the files this version made.
- Surfaces are scanned CC0 materials at their true size. `hard/scripts/fetch_surfaces.py`
  and `fetch_fonts.py` download the ones that set uses; `front/FRONT.md` lists the others.
- Maker names in comments are size sources only. No item carries a name or a logo.

Items made from pictures are described in `../generated-items/README.md`.
