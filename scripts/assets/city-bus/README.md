# San Francisco city bus: how the model is built

Everything in `public/assets/vehicles/city-bus/` comes from these scripts: nine part builders, then the three game levels.
They write `parts/`, `game/`, `renders/` and `final/` beside themselves, so run them in a copy of this folder outside the repository.

1. `BUS_CPU=1 BLENDER=/path/to/Blender-4.5.3 zsh tools/ship.sh cabin cockpit doors front outfit roof sides tail wheels` builds the
   parts, turns every skin the right way out and writes `game/cityBus-lod0.glb` to `-lod2.glb`. It needs `.venv/bin/python`
   with numpy and meshoptimizer.
2. `tools/sweep.py` opens the doors and steers the wheels and lists what touches. `tools/shade.py` measures how far each level's
   shading turns away from the full model's.
3. `python3 tools/notice.py CHECKOUT` copies the files and these scripts into a checkout. There run
   `python3 scripts/assets/pin-city-bus.py`, and `python3 scripts/assets/bus-liveries.py scripts/assets/city-bus/liveries.json`
   after a change to the paint schemes.

Axes in Blender: nose at -Y, street side +X, Z up, metres. The model carries no logo, lettering, advertisement or fleet number.
