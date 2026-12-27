# Character sandbox

Use the native game renderer and live pose evaluator to inspect a verified MetaHuman actor on a small neutral sweep. The session shares one device and targets across its views. It skips the city and vehicle cook. Use the normal shared engine slot for GPU work. Keep both the recipe and the outputs with your private study files.

Run from `native/` with an installed actor, its measured fit, and the motion sets. Install the latter with `python ../scripts/setup-assets.py --only people-motions,people-styles,hero-motions`. Make the output directory name unique.

```sh
cargo build --release -j 2 -p eo-app --example character_sandbox --features eo-render/disk-shaders
./target/release/examples/character_sandbox /private/session.json /private/view-a
./target/release/examples/character_sandbox /private/session.json /private/pair /private/overlay-a /private/overlay-b
```

Optional agent shader overlays use the same directory convention as the resident renderer lab. With several overlays, one device and stage serve all comparisons. Each subject is loaded once. Rebinding the character pass picks up the next overlay, with output in `pass-00`, `pass-01` and so on. The camera phase and world clock reset for each shot. Keep a revision and file hashes with each overlay and check each receipt for the exact paths the renderer read. Omit both the build feature and the overlay paths for embedded shaders.

The sandbox honors `WGPU_BACKEND`. On Windows the DirectX path can use `WGPU_BACKEND=dx12` and `WGPU_DX12_COMPILER=dxc` with the Windows SDK compiler directory on the process search path. Record the backend for each comparison.

To edit a registered rest or sample the source expression rig, see [native character authoring](NATIVE-AUTHORING.md). A minimal rendering session can use a single subject and several views. Paths in a session are relative to the process working directory. A width divisible by 64 keeps texture readback rows aligned.

```json
{
  "width": 896,
  "height": 896,
  "subjects": [
    {
      "name": "ref-side-part",
      "actor": "../external/metahuman-actor",
      "fit": "../external/metahuman-fit",
      "hair": "side-part"
    }
  ],
  "shots": [
    {
      "name": "front",
      "hour": 12.5,
      "side_deg": 0,
      "distance_m": 1.04,
      "fov_deg": 24
    },
    {
      "name": "night",
      "hour": 23.4,
      "side_deg": 37,
      "distance_m": 1.07,
      "fov_deg": 26
    },
    {
      "name": "body",
      "hour": 12.5,
      "side_deg": 10,
      "distance_m": 3.2,
      "fov_deg": 37,
      "full": true
    }
  ]
}
```

For walking and light comparisons, add these optional fields to the session or shot.

| Field | Meaning |
| --- | --- |
| Session `live_motion` | Enable the game’s live motion layer for the whole session. |
| Session `people_motions` | Load the installed idle and 100STYLE motion sets and select a gait with the player controller. The `motion` receipt records the blend and source clips. The default uses the small built-in motion palette. |
| Session `hero_locomotion` | Use the installed motion matcher with `people_motions` enabled and `live_motion` off. The receipt adds the selected regime and, for locomotion, the clip, frame, mirror state, path, digest and revision. Neither packed motion option can run with `surface_only`. |
| Session `atlas_only` | Disable the HD head layers for this process and use the fitted 256 atlas, as with `--no-people-hd-head`. |
| Session `screen_lighting` | Use the game’s screen-space indirect light, albedo-aware occlusion, soft shadow filter and sky environment colour. The sweep has no city probe grid. |
| Shot `game_camera` | Enable the game’s daylight white balance and camera LUT on this view. Omit it to reproduce the original sandbox display. This also enables the physical weather path on a clear stage. The `lighting` record identifies the active camera. |
| Shot `response_probes` | Sample up to 32 pixel centres such as `[[64,64],[430,308]]`. Pass `--scene-light-capture` after the output directory. Each 16 × 16 block must fit inside the frame. |
| Subject `performance` | Independent per-person timing, e.g. `{"citizen_key":307,"stride_phase":0.21,"start_tick":15}`. The key drives the live controller. The cycle offset is in `[0,1)` and must be zero with `hero_locomotion`. The optional extra warmup spans 0–600 ticks at 60 Hz. Omit this object to compare subjects at key 42 with matching timing. The fitted identity and clip library stay fixed. |
| Shot `partner` | With `live_motion` on, set a stationary conversation target such as `{"eye_m":[0.54,1.63,1.47],"engagement":0.8}`. Specify the partner’s eyes in metres from the final foot mark in actor coordinates. Positive Z is forward and Y is up. Optional listening engagement is in `[0,1]`. The cue shares the controller with speech. Read `motion.performance` for the world position and sampled phases, and `facial_controls.eye_target` for the upload. |
| Shot `speech` | With `live_motion` on, pass a cue such as `{"viseme":"O","jaw":0.36,"energy":0.65,"rounding":0.4}` to the final 13 fixed ticks. |
| Shot `speech_path` | With `live_motion` on, interpolate two or more timed speech inputs in order and replay from tick zero through the requested sample. Use just one of `speech_path`, `speech` and `diagnostic_weights`. |
| Shot `diagnostic_weights` | Isolate final face weights on the same animated body, for example `{"eyeBlinkLeft":1,"eyeBlinkRight":1}`. Use an empty object for neutral. This control excludes both speech inputs. |
| Shot `follow_eyes` | Centre a close camera 21 mm below the current midpoint of the two eye joints. The camera keeps its requested angle and distance. Omit this field for a fixed camera. Each receipt reports the animated eye position and head direction. |
| Shot `heading_deg` | Rotate the subject and camera together relative to the world. The camera offset `side_deg` remains relative to the subject. |
| Shot `speed` and `tick` | Speed from 0 to 3.6 metres per second and a sample at 60 Hz after one second of fixed motion history. |
| Shot `overcast` | Use the cloudy weather preset. |
| Shot `under_awning` | Move the actor and camera to the covered area. Confirm the shadow falls on the face at the chosen hour. |
| Shot `street_lamp_m` | Place a downward street lamp at `[x, height, z]` in metres relative to the actor’s stage location. For example, use `[-1.65, 5.12, 4.2]` at the same hour as `night`. Use heights from 2.5 to 12 metres. Omit the field to clear the light. |

To separate display clipping from a change in incident light, keep the camera, pose, stage and time fixed. Compare `response.patches` inside **one** receipt. It applies the original display, filmic curve, camera reference and half-float camera table to the same scene-linear texels and exposure. Each channel reports the mean and the count reaching 254 out of 255. The values omit lens effects, dithering and night adaptation. The renderer writes the PNG independently. A second shot with `game_camera` changed shows the combined effect in the actual renderer. Verify the motion digest stayed fixed.

Each pass starts with four unsaved shots from the beginning of the list, cycling a short list if needed. They give the lighting history time to settle. Every shot requests a new scene and character reflection capture. The first six submissions populate the local cube. A fresh cut then accumulates eight frames. The receipt gives the capture counters, lighting switches and active facial controls. A stale character probe fails the shot.

Keep the same shot list for each comparison. A session containing an awning includes its geometry in all shots. When comparing shader directories, repeat the first directory after the last one and check the repeated images. Matching input receipts alone cannot establish that a pixel difference was caused by a shader change.

Each actor loads through the game library. The same bind, pose pool, material inputs and renderer produce the image and the accompanying upload receipt. No image editing is applied. This is a controlled lighting and motion check. Use game simulation and camera draw telemetry for population costs and a street view for final visual review.

### Reproduce a transition

Hold the same path across shots. Vary only the shot’s `tick` to inspect one input sequence. This example moves from an open vowel toward a rounded one over eight simulation ticks.

```json
{
  "tick": 4,
  "speech_path": [
    {"tick": 0, "cue": {"viseme": "aa", "jaw": 0.38, "energy": 0.58, "rounding": 0.04}},
    {"tick": 8, "cue": {"viseme": "U", "jaw": 0.22, "energy": 0.68, "rounding": 0.56}}
  ]
}
```

Use increasing ticks starting at zero, with the last no earlier than the sampled tick and no later than 900. The first input runs for 13 ticks including tick zero, as in a single-cue capture. Every subsequent tick uses the live controller with the interpolated viseme weights, energy, jaw, rounding, stress and valence. Compare `motion.speech_sample` to `facial_controls.active_morphs` to distinguish the requested input from the motion actually uploaded.

### Frame a city portrait

In the release game’s `--shots` file, add `"follow_eyes": true` inside the `frame` object for `"npc": "portrait"`. Use a portrait slot to identify the person. The initial camera selects an unobstructed location where available. The second aim uses the accepted walker and the live pose. Check `framed.clear_view` and `framed.aim_error_mm` in the final sidecar. The camera keeps its position. For a full figure, omit this control and set `aim_height_m` around half the fitted stature. The two targets are mutually exclusive.

## Street population checks

Use the release game for population measurements. The isolated portrait renderer has no street simulation. Use `--clip` and the same verified actor, fit, resident packs and seed on every path. Validate the input plan and then the native JSON sidecars from the repository root.

```sh
python -B sandbox/characters/population.py --plan sandbox/characters/population.clips.json
python -B sandbox/characters/population.py /private/run --plan sandbox/characters/population.clips.json
```

The plan requests independent 10, 50, 100 and 500 walker pools. The checker verifies the actual pool and upload counts, per-camera draw evidence, animation work and timed GPU passes. It records memory separately from the 32-frame timing window. Camera visibility, active poses, persistent keys, outfits and distinct source heads measure different things. An invalid report retains its failure reasons.

Use `--require-depth` to require opaque visibility evidence from every population. After the measured submit on frame 47, the renderer reads the retained camera depth and replays each opaque walker draw with its original transform, scatter index and material. Moving reversed depth down one representable step lets the original strict depth test accept its own surface. The query counts whether any sample passed. The report combines keys from ordinary opaque geometry, portrait skin, clothing, opaque eyes, hair cards and opaque strand cores. It identifies camera submissions with no query separately. A missing receipt means the feature was unavailable. A measured zero means no opaque surface passed. Translucent hair, other transparency and final post-processed pixel ownership are outside this count. The checker also requires counts of issued strand colour draws. It rejects stacked scalp rendering in this mode because that route uses different passes.

The replay requires the single-sample forward renderer at native resolution with indirect first-instance support. For a single-person sandbox session, set `"opaque_check": true` and pass `--clip` after the output directory to retain the camera scatter buffer. The sandbox runs the same queries twice after reading the image. The actor must pass against the actual frame and disappear when a separate control depth buffer blocks the entire camera. This diagnostic leaves the captured image alone.

For a memory-limited street run, pass `--reduced-world` to the checker and keep the scene switches identical for all four clips. It lists omitted scenery and launch settings. Disabling lighting or character features, mixing worlds or changing the executable invalidates that comparison. A reduced-world run does not certify the full-world frame budget.

For the separate `--street-only` checker profile, omit building kits, authored models, both landmark layers, water, the far shore and high-resolution scenery maps. It requires all seven launch switches `--no-kit --no-models --no-landmarks --no-landmarks2 --no-water --no-farshore --no-cc0-4k`. The ordinary and reduced-world profiles reject these omissions. This measures characters on the remaining street. It leaves the full city’s frame cost open.

If the world spends most of its load time resolving street heights for mesh decals, use the separate `--street-no-mesh-decals` checker profile. It requires all seven street omissions plus `--no-decals-by-cause` in the game. This omits the surface placement of grates, manholes and doorstep plates. The standard play, reduced-world and street-only profiles reject this additional omission. Keep the same setting at all four populations.

Use `--street-memory props` when street decoration exceeds the available memory. Start from the mesh-decal omissions above and add both `--no-props --no-tree-impostors` to the game. This keeps the road, routes, people and shadow settings but removes the local props pass, including seating, parked cars and prop lights. The separate `--street-memory vegetation` profile keeps that pass. It adds `--no-tree-impostors --no-arbor --no-photoreal-trees --no-ground-plants` instead, with optional `--no-street-props-4k`. Both memory profiles permit `--no-audio` if kept fixed for all four runs. Report the exact omissions with the timings. These runs cannot establish the full city budget.

For the fitted cast, add `--require-portrait`. This verifies live motion, scoped appearance switches, the wardrobe upload, the play pose ceiling and an actual walker colour submission. A pool of 500 still spends its live pose slots on the nearest eligible people. The report records the measured number. A run with no eligible high-detail poses fails this profile.

## CPU surface check

Use the same subject records, set `"surface_only": true` and `"shots": []`, and omit shader directories. This mode loads the native model and writes a JSON report per person without opening a GPU device. It compares the full and reduced live meshes, which are separate from the three distant crowd tiers.

For each indexed face corner, the report finds a triangle in the reduced high-resolution UV chart and keeps that triangle and its interpolation weights through six poses. A shared UV boundary can have several candidates. The closest neutral position breaks that tie. The report counts corners missed by the reduced chart, including missed moving corners for each pose. The motion statistics include points displaced at least 0.15 mm on the full face. Each motion error compares the two expression offsets. The posed error also includes any difference in the neutral surfaces. The rounded vowel uses the speech controller’s lip and jaw weights. Missing movement is an error.

The neutral report separates the gap along the original surface normal from motion in the tangent plane. A large chart error can slide a mark along the surface while changing its depth very little. Each list of large errors gives the full vertex, UVs, position in metres and signed offset. Positive normal values follow the full mesh’s packed normal. These are measurements at corresponding skin samples, not nearest-surface distances.

All error distances are in millimetres before joint skinning. Use the [rig study](RIG-STUDY.md) and the rendered motion checks for the rest of the evaluation.
