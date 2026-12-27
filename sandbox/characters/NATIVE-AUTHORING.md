# Native character authoring

Run the Rust tools from `native/`. This is offline work. The game loads a verified cast with its own bind table and shares the existing animation library. It never loads an editor, the calibration dictionaries or a third-party evaluator. See the [rig comparison](RIG-STUDY.md) and the [source notices](../../THIRD_PARTY_NOTICES.md#optional-metahuman-tools-and-character-data).

## Source boundary

Keep every input and output private. Use a matching face DNA, a registered actor, its fit, and a fresh output directory. Never overwrite an installed cast. An ordinary transferred portrait can receive the sampled expressions alone. Editing rest geometry also needs the registered Creator neutral head, face state, body DNA and the matching local 5.9 calibration data. The original transfer by itself lacks the two additional Creator studies.

The two study anchors are authored on the same face topology and share the same underlying expression rig. They have distinct measured body surfaces and joint centres. Neither body file's demographic descriptor identifies sex. The study labels describe the requested builds. A derived face is a fitted shape on that source. Keep source DNA, fitted identity, look and population seed counts separate.

## Build and compare

```sh
cargo build --release -j1 -p eo-agents --example body_fit --example face_fit --example cook_expressions
target/release/examples/body_fit "$BODY_MODEL" "$A_CONSTRAINTS" "$A_BODY" "$B_CONSTRAINTS" "$B_BODY"
target/release/examples/face_fit "$PLUGIN_ROOT" "$A_STATE" "$A_HEAD" "$B_STATE" "$B_HEAD"
target/release/examples/cook_expressions "$FACE_DNA" "$A_ACTOR" "$A_FIT" "$OUTPUT"
```

Use the `MetaHuman` plugin directory for `PLUGIN_ROOT`. The facial rig is `MetaHumanCoreTechLib/Content/ArchetypeDNA/SKM_Face.dna` and the combined body model is `MetaHumanCharacter/Content/Body/IdentityTemplate/body_model.dna`. Each study supplies `constraints.json`, `Body.dna`, `face-state.json` and `Head.mesh`. Supply the complete matching paths with any study name prefix.

`body_fit` compares the constraints-only solve and a projection of the actual source. The projection includes the joint centres. `face_fit` verifies that an unedited face comes back unchanged and reports the regional study shapes, neck closure, fitted eye radii and mouth measurements. The source files are checked against their registered digests during the cook.

## Edit an existing rest

Append a private recipe path as the fifth argument to `cook_expressions`. The paths inside the JSON resolve relative to that file. The destination must be new and its parent must exist.

```json
{
  "name": "Study A",
  "plugin_root": "/private/MetaHuman",
  "source_state": "A_face-state.json",
  "source_mesh": "A_Head.mesh",
  "donor_state": "B_face-state.json",
  "study": "jaw",
  "body_dna": "A_Body.dna",
  "physique": "strong",
  "dye": "clay",
  "complexion": { "crowd": "/private/metahuman-crowd", "resident": 8 }
}
```

| Control | Interpretation |
| --- | --- |
| `study` | Optional `jaw`, `brow` or `cheek` recipe. Each combines several regions from the donor and local landmark edits. |
| `regions` | Optional named donor weights after the study, for example `{"jaw_L":0.3,"jaw_R":0.3}`. |
| `region_offsets_mm` | Optional translations of registered region centres, such as `{"jaw_L":[2,0,0],"jaw_R":[-2,0,0]}`. Use after the donor blend and before point fitting. Offsets up to 5 mm must remain in the calibrated bounds. The receiver keeps the neck seam. |
| `offsets_mm` | Optional landmark displacements such as `{"pt_mouth_corner_l":[1,0,0]}`. The matched `landmarks_config.json` adds 79 numbered points and 21 region controls such as `gizmo_chin` and `gizmo_cheekbone_L`. Use the exact names, including leading zeroes. Request up to 64 distinct vertices with at most 5 mm per vector. Positive X is the actor's left, Y is up and Z is forward. The solve is regularized and the resulting distances need measuring. |
| `brow_offsets_mm` | A second vertical fit at the measured brow controls after the main landmark fit. Use only `landmark_8`, `landmark_9`, `landmark_10`, `landmark_31`, `landmark_32` or `landmark_33` with `[0,y,0]` and y between −2 and 2 mm. Check the resulting contours, skin contact and blink. |
| `physique` | Optional `lean`, `strong` or `full` study preset relative to the registered body. |
| `measurements` | Absolute named pins override the preset. Tape measurements, including `Height`, `Across Shoulder`, `Chest`, `Waist` and `Hip`, use centimetres. `Fat`, `Muscularity` and `Masculine/Feminine` are calibration scores. |
| `Glute Projection` | A measurement pin in centimetres. Fit the mean posterior depth of the gluteus region from the two femoral pivots. Pinning the hips as well can conflict with the outfit. |
| `Body Volume` | A measurement pin in litres for the closed combined neutral surface, including the head. It does not measure weight in kilograms. |
| `mass_kg` | An optional pair such as `{"reference":70,"target":71.4}` supplied by the author. At constant average density this asks for 1.02 times the measured template volume. The ratio must stay in the calibrated 0.94–1.06 interval. The source and adjusted heights may differ. The rest report includes requested and achieved litres. Use this with registered body DNA and omit `Body Volume`. The solver rejects conflicting targets. The input provides a relative shape control with no effect on simulation mass. |
| `toe_allowance_mm` | Outer toe margin from the body’s registered forward limit in millimetres. Use 32 through 48 with the matching body DNA. The transfer preserves the opening, heel, ball width, heights and skin weights. This measurement includes the thickness of the shoe. Rebuild the motion palette from the finished soles. |
| `skin_detail` | Optional measured geometric detail for the registered smooth head and its original skin. Disabled by default. |
| `local_skin` | Optional same-source adjustment to one or two local marks. Supply a private recipe with the chart and donor checks below. This preserves the input head, UV coordinates and pore residual. |
| `complexion` | One-based resident slot 1 through 8 in the original private crowd. Slot 2 is the matched baseline. The low-frequency colour difference transfers onto the registered skin maps. Pores, anatomical marks and normal maps are shared. |
| `lip_contrast` | Optional object with `crowd` and `registration` paths relative to the recipe. The private reference chart must match the registered source. With no complexion selection the donor is resident 2. Otherwise the same resident supplies skin and lip contrast. |
| `hair_color` | Optional `{"crowd":"../metahuman-crowd","resident":3}`. Use that row's linear hair colour for fitted locks, brows and the curl underlay. Four authored swatches are available across eight slots. This leaves the iris, skin, haircut and original maps alone. |
| `iris` | Optional registered optical request. Apply the measured mask and normal with the original pigment response after the local and global skin edits. See the material workflow below. |
| `dye` | Optional `clay`, `indigo` or `oat`. Recolour the registered shirt, shorts and shoe upper in the compressed chart and crowd atlas. Omission preserves the original mint. All three share the same cut and piping. |

The body transfer follows the original skeleton, keeps the neck seam together and carries the head rigidly with that seam. A 5 cm target change on the combined template moved the rendered crown about 4.4 cm. Use the fitted stature reported by the game for camera and clearance work. The solver and garment checks can reject an incompatible combination. Never silently retry with fewer pins.

## Recover fitted surface detail

Set `"skin_detail": true` in a private rest recipe only for one of the two registered smooth body fits. Place the matching `hf_variants.binary` beside the calibration masks. No other template or download is required for this option. The unedited control has a different detail state. The cooker rejects already sampled inputs, a changed source hash, a mismatched skin and an existing strong detail signature.

The input skin names a measured field. Its 17,060 rows must match the positive mask in a 24,049-position head. The CPU pass works on quad edges before UV splitting. Ten smoothing steps retain the source boundary. The measurement replaces fine relief over the smoothed area, subject to the original body blend. The fitted result may differ from a full editor solve because this pass operates on the final registered rest.

The cooker rebinds brow and lash strips, updates the hair attachment, checks the lips and blinks and resamples facial actions. Preserve the source head ID and seed for a detail-only edit. The head, attached geometry and expression digests change. The provenance records the model digest, reference, displacement and measured correlation. Compare the original and changed cast in the same camera and lighting before adopting either one. Both studies use the same base skin, so this operation supplies no new identities.

## Vary a local skin mark

`local_skin` operates on the verified input charts before the global complexion step. Keep the recipe and artwork together in private storage. Its keys are as follows.

* `version` is 1. `source` maps the six part names `head.eom`, `head.bc3`, `head.bc5`, `skin.bc3`, `crowd.rgba` and `provenance.json` to the input actor’s SHA-256 values.
* `origin` is the upper left corner of a 512 by 512 window in the 4096 by 4096 face chart. Both coordinates must be multiples of 256.
* `marks` contains one or two objects. Each has `target` and `donor` coordinates in the same chart and a `core` radius of 8 to 48 texels. Choose a nearby area of the same facial surface under similar tension. The donor must be within 256 texels. Allow 20 texels for the transition and room for the 8-texel filter. The tool rejects overlapping or unregistered samples.

The cooker transfers the local low-frequency difference in colour, normal slope and surface response. It propagates the correction through the compressed levels and projects the pigment change onto the ordinary atlas. Inspect the temple, forehead and brow in grazing light and at distance. The report records the original input, affected blocks and output digests. A derived complexion still represents one source face.

Local marks and global complexion can share one recipe. The local step validates the original six parts and binds the resulting individual maps. The global step checks the original skin and atlas identities, the exact modified bytes, and the unchanged body colour page. The final record names both the intermediate and final digests.

## Match the resident’s lip contrast

The optional `lip_contrast` pass runs after local skin and complexion edits and before clothing dye and iris transfer. The cooker reads a private 1024 by 1024 byte plane from the red accent channel. Three tables follow in the upper lip, lower lip and adjacent skin order. Each has a little-endian 32-bit count, then unsigned normalized 16-bit UV pairs in source order. The registered table contains 283, 315 and 137 samples respectively. The cooker checks its digest and verifies that both heads carry the sampled chart positions.

The correction uses the donor’s difference from nearby skin, preserving the target’s BC3 alpha block and index pattern. Inspect `native_fit.lip_contrast` for the donor hashes, chart digest, measured contrasts and per-level block counts. Verify the close and ordinary maps separately. Keep the input chart, fitted maps and capture evidence outside Git.

## Vary the registered iris

The material-only path works on an existing single portrait with a measured fit and matching notice. A combined head and body recipe uses the same request under `iris`. Use the combined path only on the original registered source. Neither path can apply a second iris edit to the same input.

```sh
target/release/examples/cook_expressions --iris "$ACTOR" "$FIT" "$FRESH_DIRECTORY" "$IRIS_REQUEST"
```

Use `version` 1, `pattern` `D`, a `registry` path to the pinned private extraction record, and `source_cast_sha256` and `source_fit_sha256` for the two input manifests. The record needs its five adjacent decoded source maps in `sources/`. Those files are authoring inputs. They are outside the original transfer and the game repository. The material-only path requires the original pretty-printed manifest layout to preserve numeric fields exactly.

The optional pattern changes the interior of the iris using the registered D mask and normal. The colour is estimated from the original A pigment within rings. It carries no independent source-face credit. Pupil, sclera, mixed blocks, coverage and the four coarsest levels retain the control data. Check `inputs.iris_adaptation` for the source, registration, held-out fit, measured changes and affected levels. Compare the eye in daylight, shade and low light. Paired residents still borrow the shared optical chart. Full cast members each use their own bound layers.

## Bind live knee corrections

For an unedited Creator solve, pass the exact body DNA registered in the actor’s provenance. Use a new private output path.

```sh
target/release/examples/cook_expressions "$FACE_DNA" "$A_ACTOR" "$A_FIT" "$OUTPUT" --body-dna "$A_BODY_DNA"
```

With an edit recipe, supply its `body_dna` field instead. The cooker carries the changes in the source joint centres through the same measurement solve. A recipe can change the face while preserving the leg bind. A mismatched source, fitted body or bind rejects the correction.

The per-actor fit uses version 3 with `knees_sha256` and `knees.bin`. The actor’s authored rest must name the same digest. The EOK1 file contains the two six-pose responses, four source transforms per leg and sparse four-influence body rows. The decoder checks the source DNA, complete fitted body, 55 bind pivots, record bounds, order, normalized integer weights and payload digest. Existing measurement fits and version 2 authored fits retain their original 55-joint path. The enclosing ensemble index has a separate schema with a `targets` array.

The live solver reads the pelvis, thighs, calves and feet after retargeting. It writes the eight helper matrices into reserved slots 55 through 62. The registered weights blend back to the original skinning between 15 and 21 cm from the knee. Both live resolutions, their ray vertices and previous-frame velocities use the same source mapping. The static upload keeps a separate set of eight-byte influence rows for these vertices. Baked meshes, shared clips and the ordinary 55-joint stream stay unchanged.

Set `EO_METAHUMAN_STUDIES` to a private directory with `female/` and `male/` outputs and run `cargo test --release -j1 -p eo-agents metahuman_authored_actor`. Check that the actor test ran with its installed data. It checks both palettes while walking, the attached live weights, the measured stature, and the original baked levels. Test both startup and moving shots in the renderer as well.

## Inspect the result

The new directory contains `actor/` and `fit/`. Use both paths together in a [sandbox session](README.md). Read `actor/1/provenance.json` for the calibration, registered parent, resolved measurements and closure errors under `inputs.authored_rest.native_fit` when a recipe is used. The cast manifest binds every emitted part. The fit in turn binds the completed cast.

The cooker matches every imported corner and polygon against the DNA mesh. It preserves the original expression keys and appends 26 independently sampled controls in `expressions.eoa`. Each sorted record carries a vertex index and three signed 2 µm displacements. The EOA2 cook also samples three combined responses. Funnel with pucker and bilateral press use the product of the two weights. Upper roll uses a midpoint residual weighted by `4w(1-w)`. The normal and strain changes subtract the two individual contributions before packing. EOA1 files with only the 26 actions still load. The file header binds the rig, fitted head and corner count. The loader rejects stale or malformed data. It computes the normal response on the final surface before building the movement tiers.

Use a four-argument cook on the original measured reference to add the sampled actions without changing its existing head or measurement identity. A registered rest fit instead names the exported head itself. There the cooker can transfer additional source upper-lip roll and lower-lip advance into the two smile actions and repair the bilateral corrective. It records the parent surface, control amplitudes and checked triangle areas in `inputs.authored_rest.smile_repair`. Cook from the registered source for each experiment. The application never modifies an installed pack.

The raw lip press is limited to 15% for each source control. The same limit applies to its paired sample, including the soft tissue above the incisors. Read `inputs.expression_samples.channels` for each mapping. Without an action file, animation still drives the original sparse jaw, blink and smile rows. An unsupported control has no additional displacement. Check the combined smile and rounded vowels in particular for remaining lip and enamel contact. On the oral chart the dental role also includes gum. Use the enamel channel for tooth-specific checks.

A fresh eye fit recalibrates the existing blink against the registered closure curve. The cook samples the half-precision motion at 101 strengths per eye. Check the moving lash line, wet edge and any pre-existing overlap in rendered views. A passing rest or blink check alone cannot establish visual quality.

## Mount several measured portraits

Build `cargo build --release -j1 -p eo-agents --example assemble_portraits`. Each input must be a separate, already cooked Creator study with the original texture sizes, a measured scalp and sampled expressions. Use two to eight distinct fitted heads. Keep the private recipe alongside the input directories. For example, the following recipe uses two subdirectories with `actor/` and `fit/` in each.

```json
[
  {"root":"audition-a","hair":"lob","outfit":0},
  {"root":"audition-b","hair":"source","outfit":1}
]
```

```sh
target/release/examples/assemble_portraits "$RECIPE" "$FRESH_DIRECTORY"
```

The packer copies independent verified parts into a version 2 cast. It produces a version 3 `fit/fit.json` index and one numbered directory per source with a normal, cast-bound fit. Keep the two output directories together. Use `--metahuman-actor <output>/actor --metahuman-fit <output>/fit --people-portrait` on a native gameplay capture. A global hair selection of `source` preserves the fixed cut in each row. An explicit style overrides it. Outfit 0 or 1 selects one of the two already fitted sets. The two sets may have identical geometry.

The registry resolves the source target before assigning its measured rest, live pose, hairstyle and reduced surface maps. The first assembled model remains the player. Each named portrait uses a separate head layer. Reserve this format for close roles. Use the smaller shared maps for residents.

For a private regression check, set `EO_METAHUMAN_ENSEMBLE` to the new directory and run `cargo test --release -j1 -p eo-agents metahuman_ensemble_keeps`. It checks source order, palette isolation, reduced vertex indices, hair, the authored bind and the speech keys of each model.

### Frame a lead during gameplay

In a `--shots` entry, use the cast order from the packer. The example selects the second lead on a nearby outdoor walk.

```json
{
  "frame": {
    "npc": "portrait",
    "portrait_slot": 1,
    "within_m": 200,
    "distance_m": 1.1,
    "side_deg": 15,
    "height_m": 1.65,
    "follow_eyes": true
  }
}
```

The slot starts at zero and defaults to the first lead. Use `follow_eyes` on a close view to frame the uploaded globe pivots. Omit it and leave out `aim_height_m` to follow the posed head. For a full-body image, back the camera away and aim around half the measured stature above the feet. A missing lead or mismatched final walker upload fails the shot. For an ordinary crowd walker use `"npc": "face"` with the recorded `walker_id` instead. Check the visible pixels as well as the upload and draw counts. An intervening object can still obscure a submitted face.
