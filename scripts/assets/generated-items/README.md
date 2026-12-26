# Items made from pictures

Four aligned views of one ordinary object, a generated heavy model, then clean-up in Blender.

1. `align_views.py`: puts front, back, left and right on one scale and one floor line.
2. `studio_job.py`: uploads the views, starts the job, exports and downloads it. Works in the folder it is run from
   (or `ITEMS_ROOT`). Links and keys stay in that folder's `state/`, readable by the owner only, never printed.
3. `finish.sh`: waits, exports once, downloads.
4. `look.py`: neutral pictures of the result, Cycles on the processor.

What we learned on the first item, a couch:
- The shape is good: sagging cushions, folds, piping. Large stains are usable.
- The small surface detail is invented. At half a metre the cloth looked like cracked plaster. Replace it with a scanned
  CC0 surface at the scan's real size, and never ship the generated normal map.
- Model anything with doors, drawers, knobs, lids or slats by hand: a generated model fuses them.
- No vehicles this way (see AGENTS.md).
