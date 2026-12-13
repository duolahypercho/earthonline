# Blender buildings

## Preview an existing exterior

Run from the repository root with Blender on your path. Use the tracked
`spec.json` for the footprint, height and edge roles. The adjacent
`style.json` overrides `DEFAULT_STYLE` in [build_building.py](build_building.py).
Keep the city scope exterior and reserve full interiors for approved buildings.
The direct Blender script defaults to `full`, so pass the scope explicitly.
For a house style (`"builder": "house"`), use [build_house.py](build_house.py).

```sh
building=artifacts/buildings/sf-building-243356623
out=$(mktemp -d)
glass=$(python3 -c '
import json
specs = json.load(open("native/eo-assets/data/kit-material-specs.json"))["specs"]
print(",".join(k for k, v in specs.items() if v.get("physical", {}).get("transparent")))
')
blender --background --factory-startup --python-exit-code 1 \
  --python scripts/blender-buildings/build_building.py -- \
  --spec "$building/spec.json" --style "$building/style.json" \
  --scope exterior --seethrough-glass "$glass" --out "$out"
```

Check `$out/report.json` for exterior triangle counts and
`parts.exteriorScopeGlass`. This example replaces clear and low-iron glass
with opaque `glass-shell`, closes doors and writes `exterior.glb` and
`physics.json`. There should be no interior or fine storey files.
For preview stills add `--render "$out/stills"`.

## Native placement and verification

This command produces a local preview. The old browser installer is gone.
The native [manifest loader](../../native/eo-assets/src/manifest.rs) reads
[placement modules](../../native/assets/blender-buildings) such as
[b243356623.js](../../native/assets/blender-buildings/b243356623.js).
Keep these inputs even though they have a JavaScript extension.
Only install through a deterministic pipeline that updates the shipped
files, placement, digests and provenance together. Never patch a hash by hand.

Run these checks from `native/` against the installed assets. They do
not read the preview directory.

```sh
cargo test --release -p eo-assets placement_matches_the_js_registry
cargo test --release -p eo-assets every_exterior_glb_matches_its_manifest_digest
```

## Sources

Geometry, height and storey count come from open survey data only: DataSF
building footprints, DataSF LiDAR, and the Assessor roll (via the civic
sidecar). Use only [approved open references](../../AGENTS.md#real-world-open-references-for-11-streets-and-sidewalks)
for visual comparison when setting `style.json`.

## Contract

- **Frame.** Authored in the footprint frame used by
  [placement.rs](../../native/eo-assets/src/placement.rs): +X along the front edge, +Z out
  of it, y up. Blender is Z-up, so a frame point (x, y, z) is written as
  Blender (x, -z, y); the glTF +Y-up export hands back frame coordinates. The
  runtime refuses a GLB whose frame drifted more than 5 cm from the live
  record (rebuild it).
- **Materials.** Exterior materials use authored-kit names
  from the [kit registry](../../native/eo-assets/data/kit-material-specs.json). Interior materials are `int-*`
  plain PBR.
- **Envelope.** Nothing past the world-axis footprint AABB + 0.45 m except
  parts named awning/canopy/sign/marquee/blade (2.5 m). Projections on a
  rotated building cost `p * (|cos| + |sin|)` of the heading; the builder caps
  cornices accordingly.
- **Budgets.** 60k exterior / 40k interior triangles, instances counted
  (the interior budget applies to full-scope builds only).
- **Physics.** A full build includes walls with door openings, walkable slabs,
  stairs, partitions and furniture solids in `physics.json`.
- **Style positions.** Fractions in `style.json` are measured from the
  viewer's left, standing in the street facing that face. The builder derives
  which end of an edge that is from the ring's winding and the spec's
  `frameMirrored`.
- **Street faces.** `streetEdges: { "<edge index>": { ...overrides } }` dresses
  more faces than the front (corners, jogged frontages); `edgeRoles` corrects a
  mis-detected role. Facade systems (all off by default): `pilasters`,
  `spandrels`, `stripes`, `coping`, `frameGrid` (exposed concrete frame with
  glass / balcony / screen-panel bays), storefront `garage | glazed-garage |
  blank | gate` infills, `transomPaneM`, and steel-sash `sashRows/sashCols`.
  The option list is at "facade systems" in `build_building.py`.
- **Storeys.** When the roll's storey count does not fit under the LiDAR
  height at 2.6 m a storey, the height wins and the count drops (a counted
  mezzanine). Check `storeys` and `levels` in the report.
- **Fine furniture tier.** A full build can export `fine-s<k>.glb` per storey.
  Each fine storey carries the interior budget on its own. See the builder’s
  `--library`, `--furniture-lib` and `--textures` options for CC0 assets.

## 21 Beaver Street in Blender

The furnished three-storey house has a Blender-only authoring mode. Its shell follows
the installed game footprint. Furniture keeps its physical dimensions and the
individual assemblies appear as collection assets. The private lot follows the
city parcel polygon. The street mesh and its supporting terrain come from the
same `eo-street` plan as the game. The surrounding roofs use the city footprint
and height records, and distant trees follow the street-tree inventory. Bay
windows, garage joinery and courtyard wall finishes on adjoining buildings are
reconstructions from the design references.

Use Blender 5.1 with Cargo on the executable path and choose a directory outside the checkout for the scene and
its renders. Set `EO_CC0_ROOT` to the optional scanned-material library to pack
the corresponding siding, soil and roof textures into the scene.

```sh
blender --background --factory-startup --python-exit-code 1 \
  --python scripts/blender-buildings/build_beaver_terrace.py -- \
  --house-photo --blend-only --blend "$BEAVER_STUDY/21-beaver.blend"
blender --background "$BEAVER_STUDY/21-beaver.blend" --python-exit-code 1 \
  --python scripts/blender-buildings/render_beaver_studies.py -- "$BEAVER_STUDY/renders"
```

Timeline frames 1 through 6 select the roof, courtyard, dining room, upstairs
bedroom, front entry and kitchen detail cameras. Each includes its daylight
direction and exposure. The `front-door` object's **Open angle** property
controls the leaf and attached hardware, in degrees. Its saved value is zero.
The render command tests its swing, checks the furniture dimensions and packed
images and writes a verification manifest. It also renders a standing view
from the opposite sidewalk and a second upper view for studying the facade.
In that last image the frontage tree keeps its shadows and reflections while
camera rays pass through it. The regular upper view shows the inventoried tree.
