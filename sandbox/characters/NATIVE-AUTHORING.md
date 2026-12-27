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
  "complexion": { "crowd": "/private/metahuman-crowd", "resident": 8 }
}
```

| Control | Interpretation |
| --- | --- |
| `study` | Optional `jaw`, `brow` or `cheek` recipe. Each combines several regions from the donor and local landmark edits. |
| `regions` | Optional named donor weights after the study, for example `{"jaw_L":0.3,"jaw_R":0.3}`. |
| `offsets_mm` | Optional landmark displacements such as `{"pt_mouth_corner_l":[1,0,0]}`. Positive X is the actor's left, Y is up and Z is forward. The solve is regularized and the resulting distances need measuring. |
| `physique` | Optional `lean`, `strong` or `full` study preset relative to the registered body. |
| `measurements` | Absolute named pins override the preset. Tape measurements, including `Height`, `Across Shoulder`, `Chest`, `Waist` and `Hip`, use centimetres. `Fat`, `Muscularity` and `Masculine/Feminine` are calibration scores. |
| `Glute Projection` | A measurement pin in centimetres. Fit the mean posterior depth of the gluteus region from the two femoral pivots. Pinning the hips as well can conflict with the outfit. |
| `Body Volume` | A measurement pin in litres for the closed combined neutral surface, including the head. It does not measure weight in kilograms. |
| `complexion` | One-based resident slot 1 through 8 in the original private crowd. Slot 2 is the matched baseline. The low-frequency colour difference transfers onto the registered skin maps. Pores, anatomical marks and normal maps are shared. |

The body transfer follows the original skeleton, keeps the neck seam together and carries the head rigidly with that seam. A 5 cm target change on the combined template moved the rendered crown about 4.4 cm. Use the fitted stature reported by the game for camera and clearance work. The solver and garment checks can reject an incompatible combination. Never silently retry with fewer pins.

## Inspect the result

The new directory contains `actor/` and `fit/`. Use both paths together in a [sandbox session](README.md). Read `actor/1/provenance.json` for the calibration, registered parent, resolved measurements and closure errors under `inputs.authored_rest.native_fit` when a recipe is used. The cast manifest binds every emitted part. The fit in turn binds the completed cast.

The cooker matches every imported corner and polygon against the DNA mesh. It preserves the original expression keys and appends 26 independently sampled controls in `expressions.eoa`. Each sorted record carries a vertex index and three signed 2 µm displacements. The EOA2 cook also samples three combined responses. Funnel with pucker and bilateral press use the product of the two weights. Upper roll uses a midpoint residual weighted by `4w(1-w)`. The normal and strain changes subtract the two individual contributions before packing. EOA1 files with only the 26 actions still load. The file header binds the rig, fitted head and corner count. The loader rejects stale or malformed data. It computes the normal response on the final surface before building the movement tiers.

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
    "height_m": 1.65
  }
}
```

The slot starts at zero and defaults to the first lead. Leave out `aim_height_m` to follow the posed head. For a full-body image, back the camera away and aim around half the measured stature above the feet. A missing lead or mismatched final walker upload fails the shot. For an ordinary crowd walker use `"npc": "face"` with the recorded `walker_id` instead. Check the visible pixels as well as the upload and draw counts. An intervening object can still obscure a submitted face.
