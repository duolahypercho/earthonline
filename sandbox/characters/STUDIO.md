# Motion Studio

## Using this handoff

Start with [MOTION.md](MOTION.md) for asset-free verification, the exact host boundary and what remains to validate. The capture, controller and rehearsal instructions here assume a separate integrated character sandbox, registered motions and local fitted actors. This source package makes no change to the live game.

### Compare five walks

1. Open **Group films**, **New scene**, **Line walk**. The group uses five registered people in parallel lanes at 1.30 m/s. Each keeps their own gait phase. The card includes both endpoints of a three-second take.
2. Select **Neutral reference** and **Rehearse**. Inspect the five base walks at 60 Hz. Clear the checkbox to restore the editable draft. Rehearse again. The initial draft uses Firm, Forward, a Natural phone reader, Relaxed and Upright.
3. Pick a person. Change bearing, mix from 0 to 100%, **Spine** or **Neck** from −4° to +8°. Keep the rest fixed to isolate one change. A positive measured torso angle leans forward. Positive head pitch looks down. A zero posture mix leaves the base carriage unchanged. The phone schedule is independent.
4. Enable **Hold phone** on a free route. The right hand holds it throughout the scene. The four ticks mark the start of looking down, full reading, the end of full reading and the return to looking ahead. Leave at least 15, 1 and 15 ticks between them. Every reader has a separate timing window. A gesture or conversation that already owns the same hand or gaze blocks the request.
5. Pause, scrub and use the trails. The outline in the rehearsal comes from the projected phone and the dotted ray is the recorded eye direction. Inspect the upper body and feet through entry, full attention and release. During playback the displayed measurements stay attached to the original actor and tick until a new rehearsal succeeds.
6. **Render scene** repeats the rehearsal, compares the request and pose record, and uses guarded native capture. The line walk records 91 exposures at ticks 0, 2, …, 180. Each reader needs a fully directed exposure. Review actual hand placement, gaze, garment intersections and framing on the film.

For a saved multi-person rehearsal run `python -B studio_reading.py TAKE` from this directory. It checks both eye rays for every reader through the full hold. Use `python -B studio_eye_join.py TAKE` to inspect head and eye speeds across the cue boundaries. Substitute the private rehearsal folder for `TAKE`. The measurements use the saved final pose, with no GPU launch.

## Decisions

- Reuse character_sandbox and its camera, fitted rig and motion pool. A second game window would compete with the shared engine. The offline walk review supports pose comparison. The local picker reads the native motion catalogue.
- Use the opaque reverse-Z buffer after lighting instead of a green material. This avoids green bounce. Check strand edges, exposure and shoe margins visually before acceptance. The ordinary stage stays the default.
- Trace the 55 uploaded skin transforms instead of estimating joints from video. Pitch offsets rotate a subtree about its measured pivot. These are review edits, not game fixes. The packed palette is a subset of NPC behaviors. Check the optional rich and corridor cooks separately.
- Keep all takes under private cards and renders. Use studio-render.ps1 for every GPU request. Never bypass its mutex or preflight.

## Inspect a fitted walk

From `native`, use the character sandbox with the shared fitted subjects. Build once when its sources change and keep builds to a single job. The server binds only to the loopback address it prints. The catalogue and saved-take menu do not need a running world.

```sh
cargo build --release --offline --locked -j 1 -p eo-app --example character_sandbox --features eo-render/disk-shaders
python -B ../sandbox/characters/studio.py --activities
```

1. Pick a fitted person and **NPC · Walk** or **Player · Walk**. Start on Flat. Choose **Fitted marker suit** for a charcoal surface with optical markers on the actual actor, or clear it for the original clothing. Camera and daylight affect the person. Chroma is filled after lighting. The neutral portrait stage stays available through the ordinary portrait card.
2. Set 60 fps and 112 frames from tick 0. Use a 22° vertical field of view, 5.95 m distance and 8° orbit, then repeat at 90°. A different fit or gesture can need more distance. Check all margins. Leave **Fitted gait and follow-through** on. For a contact view repeat with the floor enabled. Floor and chroma are separate takes.
3. In **Whole body**, compare tilt, vertical travel and shoulders against hips. The arm and opposite thigh traces help locate a timing error. Read wrist travel relative to the pelvis. The head plot uses the skull rotation relative to travel when every selected sample has matching native rotation data. An older or incomplete comparison uses an eye-socket estimate on both sides. Pupil movement does not change either measurement. Click a trace to move the transport. Check left and right heel and forefoot height with the shoe controls. On a level route compare movement in world space before, during and after a handoff.
4. Try a wave or another **Upper body** action with the same base. Scrub across both fades. In a before/now comparison the dashed reference curves require aligned time samples with valid native identity. Review speed has no effect on the simulation clock. Space toggles playback. Use arrow keys or the native tick field for exact steps.
5. Open any warning to inspect its frame. Gaps between samples cannot clear a 60 Hz test. A missing tread or incomplete curve supplies no support evidence. **Native PNG** downloads a native frame. Viewer joints, trails and plots stay out of the export. The local sequence, review and private recipe remain in the private area.

**Available actions.** `--activities` includes registered styles, social, work and seated clips along with the controller presets. Search by family or name. The selector preserves native keys across the standard and expanded catalogues. Scene actions still require their seat, object, partner or controller context. A slot by itself does not verify a real interaction.

**Repeatable cycles.** For a supported registered walk or run, request a 60 Hz loop. With whole-frame alignment the take includes one extra endpoint for comparison. Repeat the body of the sequence once per period, excluding that witness. On an aligned chroma cycle the native pre-roll supplies the moving blink, skin and expression as the period closes. Full-pose continuity and visible endpoints have separate checks. A marker-suit PNG check needs Pillow in the existing Python environment.

**Native routes.** The NPC pace and route settings use the same locomotion and live-pose interfaces. Stop, pivot and moving turn windows select continuous ticks within a longer command stream. Earlier poses are evaluated before the requested window. For a multi-person recording, run `studio_group.py --binary BINARY --encounter FILE` with the local input described in [studio_tape.py](studio_tape.py). Keep the experimental response separate from the observed route. Use the CPU rehearsal first, then film that saved rehearsal. Route selection and collision decisions belong to the simulation.

Run `python -B ../sandbox/characters/studio_body_checks.py` for offline heading, clock, span and landmark checks. For the fitted native controls see [the gait and contact requirements](BIOMECHANICS.md). Keep raw and derived takes out of Git.

## Reading the motion

Use **Compare** and choose the matching reference take. On a 60 Hz take, the tick field steps through the underlying poses even when playback skips visual frames. A skipped frame indicator describes viewer timing only. Lower the review rate for close inspection. Packed phase is a coordinate in the motion library. Use native ticks and the measured landings to compare steps.

**Leg spacing** reports signed separation across the knees, ankles and toe bases in the actor's facing direction. Negative values put a left joint on the right of its counterpart. Compare an oblique camera and a direct front view at the same tick before inferring a crossover. Shoe contact requires mesh evidence.

**Head orientation** plots the fitted head about its first valid direction. Zero marks the original orientation. **Left chain timing** and **Right chain timing** show the forward paths of the shoulder, elbow and wrist. Try the straight-on camera at zero orbit to distinguish the actor's step width from the visual overlap that can occur at an oblique angle.

Open **Feet from above** to see the two paths relative to the hips. Check the heel and forefoot independently. The traces show tread height on a flat stage. The distance between joint centres is a guide to step spacing. Check shoe edges on the fitted mesh.

For a saved rehearsal, append a fragment of the form `#studio-0123456789ab` to the local server address. Add `&ref=studio-fedcba987654` for a second saved take. Replace the example IDs with real entries in this studio. Only the local saved catalogue can resolve a pair.

To vary the movement of the cast, `studio_group.py` accepts `--arm-swing CITIZEN=DEGREES` once per Resident in a fresh fitted group rehearsal. Omit the option for the original swing or supply a finite adjustment from −2 to +2 degrees. The adjustment follows the current reach and fades out where a gesture owns an arm. Use different actors' existing keys. Film the resulting rehearsal unchanged.

## Check a continuous take

From `native`, use the same release example for rehearsal and filming. These commands run on the CPU and write a fresh private take each time.

```sh
python -B ../sandbox/characters/studio_endurance.py --person 1 --role NPC --speed 1.30 --seconds 30
python -B ../sandbox/characters/studio_endurance.py --person 4 --role Player --speed 1.35 --seconds 30
python -B ../sandbox/characters/studio_group.py --suite
```

1. Open the reported `report.json`. Check the identity, requested pace, duration, controller evidence, cadence, measured stride length, hip and shoulder ranges, support intervals on each mesh and any flagged joint. The 30-second test evaluates 1,801 consecutive native poses. It records the two endpoints. Its middle sample must match an independent evaluation at the same tick.
2. Each `seams.events` entry records a Resident wrap or a change of source on the Player. Use the joint, peak tick and local reference to find a hitch. `body.jsonl` retains all 55 joint centres and the travel needed to restore world coordinates. The shoe columns contain vertical gaps in metres for each side. Use the contact checks to identify actual contact vertices and inspect the rendered patches at that time.
3. A comparison of repeated library cycles and an uninterrupted controller walk answer different questions. The Player can select a new source partway through a step. Repeating a full continuous take as a loop can join unrelated poses. The `--speed` option requests a single constant speed. Use route or group rehearsals for a change of pace.
4. `--suite` includes a pair of six-second walks across the same space. Four Residents use their own cues, stops, poses and hand masks. The fifth travels at 1.30 m/s from one side of the stage to the other. In `mixed-control` the Resident controller drives that fit. In `mixed` the fitted Player controller drives it. Read `ownership.json` in the second take to verify the four Residents stayed identical, the fifth walker changed controller, and all five followed the same paths. The Player slot is a continuous walk with free arms. Put gestures on Residents in this rehearsal.
5. The poses run at 60 Hz. Each filmed group view samples every second pose, including both endpoints. Review the receipt from the CPU take before using `studio_group.py --film FOLDER` on the shared GPU. Keep the preflight and single-render lock enabled. Meet the full in-world visual and performance checks separately.

Offline diagnostics are available in `studio_stride_checks.py`, `studio_cycle_checks.py`, `studio_body_checks.py`, `studio_facial_checks.py`, `studio_timing.py` and `studio_phase.py`. Run each from the existing Python environment with `python -B`. Keep motion and session files in the private tree.

## Reading the body measurements

**Turn** and **Tilt** follow the hip line, the clavicle roots at the chest, the outer shoulders and the head. A take without both verified clavicle roots has three lines. **Vertical travel** follows movement relative to the stage. The keyed stair view corrects the height origin as the camera follows successive treads. **Leg spacing** measures left minus right across the actor’s heading. A negative value puts the left landmark past the right one in that plane. Check the side view to see depth.

In the continuous walk report, `coordination` uses complete same-foot strides without counting the overlapping opposite-foot intervals a second time. The delay of the upper arm, forearm or wrist uses the once-per-stride component relative to the opposite thigh. A positive delay is later in the stride. Multiply by 1,000 and divide by `hz` for milliseconds. If either component is too small to measure, that stride contributes no delay. Wrist travel in this report is relative to the shoulder. The viewer’s **Wrist travel** graph uses the hips. These are different reference points.

Use `static_channels` to find a flat trace, then inspect the motion and intended constraints. The statistics describe the walk. They do not impose a universal arm lag, cadence, vertical excursion or amount of overlap.

Each group actor’s `displacement_change` locates the largest change of movement per frame for each part of the body. At 60 Hz the knee limit is 30 mm and the ankle and toe limit is 50 mm, including contact gaps. The separate 100 mm bound on one-tick foot travel also applies. Check actual Player source changes in `player.seams`. A repeated or backward database frame is a change even when the clip name stays the same. Check the preceding and following poses around the tick. Rehearsals with a missing joint or excessive change fail. In the paired five-person report, `beats` flags repeated coincident steps for review, including the case where opposite feet land at the same time. Brief coincidences can happen when two people pass. The timing report never shifts an actor’s clock.

### Interrupted walks and terrain

Run the same **Fitted gait and follow-through** option against all five private fits in a pose-only survey. Use a fresh study name for each command. Omit the flag when a comparison needs the earlier terrain behaviour.

```sh
python -B ../sandbox/characters/studio_terrain.py BINARY terrain-pause --varied --biomechanics
python -B ../sandbox/characters/studio_terrain.py BINARY terrain-interrupt --blocked --biomechanics
python -B ../sandbox/characters/studio_terrain.py BINARY terrain-pace --stair-pace --biomechanics
```

Use the pause route for a planned halt, the blocked route for a sudden interruption, and the paced route to assess continuous stairs. The varied survey includes the uneven profile. During an interruption inspect the actual arrival, any gap between supporting patches, the hold and the first moving step. A good support point does not clear a jump by the other leg. Inspect the motion of both ankles and toes in world space for the entire interval.

### Directing a character

Pick one body and set the base action before adding a layer. Make a matched control by keeping the same fit, start tick, frame rate, camera, route and ground. Playback rate changes how you inspect a saved take. It leaves the motion and the exposure unchanged.

| Goal | Starting point | Control and evidence |
| --- | --- | --- |
| Isolate an upper gesture | Choose a walking base, then **Upper body**. Adjust the layer weight and fades. | Check the free hand, chest and gaze as the action releases. Inspect both feet and hips throughout the fade. |
| Test a live response | Use a steady NPC Walk on Flat with fitted gait enabled. Clear other layers and joint edits. Select **Walking reaction**. | Choose **Matched control** with the same begin and end. A time window uses inclusive ticks on the native 60 Hz clock. A reaction can include gaze and torso movement. The walking base owns travel. |
| Test an idle action | Choose NPC Wait on Flat with no other layers or joint edits. Select **Story action · in place**. | Inspect the entry and recovery. A kneel or a fall can take over the legs. These solo rehearsals play the body action without simulating a crowd, a wall or an emergency. |
| Test object handling | Use the unedited flat stage, regular clothes and chroma. Choose the cart on NPC Walk at 1.30 m/s or the phone or coffee on NPC Wait. | Record the same motion without the prop. The coffee case exercises carrying a cup. Check the hand and socket as well as the item transform. A socket check alone cannot verify a convincing grip. |

The flat, continuous Player test can use the same 1.30 m/s pace as the NPC for timing comparison. Match input pace first. The Player chooses registered segments and may complete a different number of steps. Compare equivalent heel strikes when looking at body timing.

From `native`, run all nine live reactions with matched quiet controls on the CPU.

```sh
python -B ../sandbox/characters/studio_group.py --reaction-checks
```

The two rehearsals include walking and interrupted movement. Read the private `reaction-checks.json` files for activation, the first changed lower joint, sole differences and verification at each tested detail level. The comparison checks motion and control isolation. Watch the performance to decide whether a greeting or response reads correctly.

Use **Focus** to keep the stage, transport and saved-take picker together. Under **Whole body**, **Spine lean** shows the thorax relative to the pelvis. **Wrist side reach** shows how far the hands travel out from the body. The side camera separates forward movement. A straight-on camera is more useful for sway, step width and clearance between a hand and the thigh. Use X-ray to inspect obscured joints. Leave it off for judging the silhouette.

## Follow the cast

Use **Group films** to play a saved pair or five-person rehearsal. **Wide** keeps the stage, footing and cast in frame. Choose an actor in the list or select a tag under **All IDs**. **Follow** enlarges the selected actor in the existing recording. It cannot reveal parts hidden by someone passing in front. Joint trails show through other actors, so turn them off when checking the silhouette. The untouched frame stays on disk.

The simulation runs at 60 Hz. Each frame advances three ticks at 20 fps, two at 30 fps and one at 60 fps. The last interval can be shorter at 20 or 30 fps. The full-rate option reads a complete pair recording with 541 images, from tick 0 through tick 540. Check the recorded pace and tick numbers before comparing turns. The recording checks include the intervening poses. Closing the group panel returns to the previous solo frame and comparison.

Choose a preset in **Group films** and use **Render scene** to rehearse the full sequence. The native render starts only after the five individual motion checks pass. Failed rehearsals keep a private CPU receipt. A completed film opens after its frames and cast match that rehearsal. The no-cue control uses the same timing. For a new solo take close the group panel.

To prepare a recording from the command line, run the following commands from the native directory. Substitute the full private paths printed by the preceding commands for `CPU` and `FILM`. The first command rehearses a player crossing with four residents. The second renders only a passing rehearsal. Registration checks both sessions, attaches the joint paths and stores hashes in a new private index. Open **Group films** and select **Refresh**.

```sh
python -B ../sandbox/characters/studio_group.py --take reactions
python -B ../sandbox/characters/studio_group.py --film CPU
python -B ../sandbox/characters/studio_group.py --register CPU FILM
```

Use `reactions-control` for the same timing without the responses. Use `mixed` and `mixed-control` to inspect the player casting change. Keep the camera, simulation rate and observation interval matched between takes. The panel reads verified five-person films. A solo PNG sequence remains available from the main saved-take list.

### Vary the upper body during a walk

Choose an upper action, set its start and end, then open **Vary mix over time**.

1. Move the **Tick** slider or use **Use playhead** on an existing take. Adjust **Gain** and choose **Set key**. The first edit supplies missing endpoints. A key can also be selected from the saved list.
2. Choose **Hesitate** for a five-key example on a span of at least 16 ticks. The gesture rises to full gain, falls to 40%, recovers to 80% and reaches zero at the end. Adjust a key to change the timing or depth of the hesitation.
3. Read the dotted gain and the solid final weight. Each key is at an absolute 60 Hz simulation tick. Within an interval the gain eases continuously between its two endpoints. The studio multiplies this by **Mix** and both fades. A gain of 100% leaves the existing weight intact.
4. Use **Fit to span** after changing the ends of the take, or **Clear keys** to return to the ordinary fades. Changing the gain never rewinds the source or the walk. Use **Compare previous** with the same actor, camera, route and sample times.

An optional `weight_keys` list in the native upper layer carries two to sixteen ordered pairs of tick and gain. The first and last keys must match the layer bounds. Gain is a fraction from zero to one. Omit the list to keep the original timing and fades. A saved sample can be checked against the selected source frame, packed phase, slot, action and final gain. This verifies the clock and request. Verify the actual pose by comparing joint and shoe traces as well.

A free right-arm greeting rides on the underlying fitted walk. Inspect the opposite shoulder and hand, both eyes and the head as the arm returns. When a partner directs the greeting, the actor can look toward them and respond through the torso. A generic upper clip can own the whole upper body.

## Motion layers

Start the local controls from `native/` with the isolated native character sandbox binary. Open the loopback address it prints. All people come from the private tempo27 subject list. The ordinary portrait stage is unchanged.

```sh
python -B ../sandbox/characters/studio.py BINARY --activities
python -B ../sandbox/characters/studio_blend.py BINARY --fps 60 --idle
```

Choose a person and **Base · lower body**. That controller owns travel, heading, the pelvis, both legs and ground contact. **Upper body** selects a registered clip on that same actor. For a first comparison render Walk with Upper off, then keep the camera and sequence settings, choose Wave and render again. Use Compare previous. X-ray, joints and trails are viewer overlays. The fitted marker suit is drawn on the actor and stays in the PNG. Use the saved take menu to reopen earlier frames.

- Mix controls how strongly to borrow the upper clip. Zero is the base take. For a general upper clip the three spine joints ease into the action at 35%, 70% and 100% of Mix. Relative joint rotations carry the action across different fitted proportions.
- Clip rate advances the upper clip at 0.25 to 2 times its own speed. Phase offsets its start by a fraction of a cycle. Fade times are in seconds. The two smooth ramps multiply if they overlap. A positive fade on a single-frame take gives zero at the boundary. The transport speed only changes review playback.
- A take samples one upper clip. With a positive fade-out, the solver can start the return of a far-reaching arm early so it can rejoin a moving base at the last tick. Mix is the requested strength before joint and speed constraints. Hard cuts between separate cards have no automatic transition. For a smooth handoff fade the first gesture out and the next in. A one-shot source holds its final sample. Other sources loop. Prop, seat and choreography constraints take priority.
- The layer uses the controller's existing 60 Hz tick. Queue a fresh `UpperMotion::sample` with `LivePosePool::set_upper_motion` on each evaluation. Omission removes it. No default NPC action selection changes. A portrait session uses the same API for NPC and player poses. Body and gesture decisions in a live city remain separate integration work.
- Apply the registered sample after the base solve. Applying it before the whole-body speed limiter caused that limiter to reconstruct the leg transforms on a fast arm frame. Reapplying a cached whole pose would lose stance and contact state. The final mask writes only joints 1 through 46. The layer has its own upper-body angular limit and the downstream hand clearance still runs.
- Frame receipts include the resolved clip, phase and weight. The registered sprint is a derived cycle. Its receipt follows the native run source, including under the two phone-carry variants. Shoe heights use the actual uploaded mesh. Negative heights indicate penetration. Base telemetry describes the controller before the independent layer and manual edits. The upper rate uses parent-relative rotations from the final palette. Use 60 fps to check every tick. A coarser export averages over the interval. X-ray projects the fitted joints for inspection. Only Fitted marker suit changes the actor surface during export.
- The CPU check compares root placement, worn shoe data, knee correction rows and lower matrices exactly at equal ticks, including fade endpoints and a repeated sample. It checks that weight, phase and rate each matter. A perfect match can preserve an existing fault in the base walk. Check absolute clearance separately.

## Fitted walk replay

From the private tempo27 card use actor-1 unchanged, people_motions and live_motion enabled, studio true, 512 square. Use full-body shots at 12.5 h, 6 m, 22 degrees vertical, 30 degrees side, zero heading, speed 1.30 m/s, empty take object and ticks 0 through 60 by 3. Save a fresh card and output. Repeat a tick to compare pose_rows_sha256, source hashes, model, performance and joint coordinates.

Check joint count, finite positions, bone length changes versus bind, frame border and green uniformity. For each ankle and toe inspect clearance against terrain. For consecutive planted samples compare horizontal world positions after restoring forward travel (1.30 times tick / 60 metres). Report drift and penetration separately from swing clearance. Repeat on slopes and steps before claiming contact correction.

Run from `native/` with the installed packs, shared private sibling directory and Windows preflight scripts. The first command builds only the existing sandbox example and its dependencies. The second uses CPU only. The third needs Pillow, imageio-ffmpeg and one GPU turn, and accepts the directory name printed by the second. A failed gait check exits nonzero after preserving its audit. Use `--existing-view walk-view-xxxxxxxxxxxx` in place of `--visual` to inspect a saved sequence without another render.

```sh
cargo build --release --locked -j 1 -p eo-app --example character_sandbox --features eo-render/disk-shaders --message-format short
python -B ../sandbox/characters/studio_walk.py
python -B ../sandbox/characters/studio_walk.py --resume walk-xxxxxxxxxxxx --visual
```

The pose card includes the 21 requested samples plus intervening ticks for uninterrupted contact measurement and a second evaluation of tick 30. Each shot reconstructs the history from the same private performance key. The last shot before the repeat carries the native audit of ticks 0–60 in a single continuous history after warmup. The visual command checks 21 native stills against their CPU receipts in one sandbox run. It does not start the game.

### Reading the private evidence

- Each `actor-1/tick-NNN.json` stores the actor and source digests, performance inputs, instance position and scale, XYZW quaternion, and padded palette (`skin_rows`, three float4 rows per joint). Hash the complete row array as little-endian float32 values, including helper and padding rows. Use only the first 55 joints for the core skeleton. The measured fit supplies the bind pivots.
- `joints[].xyz` is in stage metres. For straight walking add speed times elapsed seconds to Z for world travel. The normalized image coordinates `uv` have top-left origin. `stretch` is signed length error in metres. Root stretch is null.
- `audit-*.json` distinguishes the engine's biomechanical checks from measurements of the fitted mesh. `tread` follows each unique indexed LOD0 shoe vertex through consecutive samples within 0.01 mm of the ground, using the thresholds from `check_drawn_tread` in eo-agents. It requires less than 1 mm sustained drift, less than 0.1 mm nearest support error, more than 15 continued vertex contacts per foot and more than 10 mm lift on both sides. These are vertex counts, not durations. The one-second replay is shorter than the full engine test.
- `joint_estimates` reports the 21-sample ankle and toe proxies separately. A rolling foot can move those joints and the bind-based height can be negative even when the tread is correctly grounded. Review the indexed tread and actual motion before treating a proxy warning as slip.
- `weight` measures pelvis excursion, lateral offset and knee flexion. These are kinematic observations. They cannot measure loads on the feet.
- `visual` records the keyed PNG measurements, lighting settings, an offline review page with projected joints, trails and pinned pose comparison, and a 20 fps review movie. Open the page beside its original image folder. Exact chroma green is available in the PNGs only. Opaque depth cannot represent every translucent hair strand. Inspect the silhouette and margins at native size.

This exercises the gameplay locomotion sampler and live pose pool on a single fitted actor. No city simulation, behavior selection, props, transitions or game visual gate runs here. Edited joints are a diagnostic preview. The native pre-edit audit predates any pitch offsets and the corrective knee transforms are not resampled by those offsets.


## Earlier level walk comparison

Use `--resume walk-xxxxxxxxxxxx --visual --baseline walk-yyyyyyyyyyyy` to pair a new walk with a saved pose export. Keep both sessions and their cards. With `--existing-view`, pass the same two walk IDs. The reference path restores only the original skeletal palette. Actor, performance, motion samples, camera, mesh, light, exposure, LOD and face controls must agree. Both sides use the same renderer and current materials. When using `--paired-poses`, both tracks restore saved skeletal palettes. The side-by-side movie puts the saved poses on the left. The other track can also be overlaid in orange in the review page. The speed warning uses all 61 ticks and jumps to the nearest rendered sample.

- A leg-only jump in the incoming fitted walk was restarting the whole-body spring during contact. The leg solve replaces those rotations. Exclude them only from automatic jump detection in measured walking. Explicit clip and prop changes still use the full rotation difference for transition timing. This removes velocity carried through the second landing.
- At fitted bake time, distribute vertical stance changes over five neighboring keys of an unoccupied level walking loop. Respect available leg reach and solve back to the measured ankles. Keep foot rotations, lateral movement and phase. Mirroring the first half would erase real differences between the steps.
- Limit only the rise of the inferred skimming-foot clearance for measured shoes. The captured arc and its descent are still available. At handoff, settle the nearer sole within a millimetre and taper that adjustment out by 5.5 mm. A moving foot at anchor release must remain free. Run, shared-bind, procedural and turn steps keep their own contact policies.
- In the 1.30 m/s, 60 Hz sample, the original 48.20 and 89.70 mm pelvis excursions became 49.46 and 50.65 mm. Largest vertical tick change fell from 22.09 to 8.31 mm. Lateral range changed from 66.10 to 66.05 mm. Peak left knee speed fell from 915.66 to 758.50 degrees per second. The right peak rose from 757.64 to 882.39 at tick 49. Retain the 900 limit and inspect that swing on other actors and speeds.

### Earlier contact limitations

`transfer` reports direct changes of supporting foot, contact vertex offsets from the ankle and toe base along stage Z, and bilateral contact ticks. The 1, 2 and 5 mm proximity bands are diagnostics only. A grounded shoe requires an indexed tread vertex within 0.01 mm of the ground. The drawn LOD is reported separately.

At ticks 11 to 12 and 40 to 41, a forefoot is succeeded by the opposite heel. No sampled frame in the release replay has both treads down, even at 2 mm. The fitted bake loses the overlap of the canonical ankle and toe proxies when mapping the actual sole. The live swing estimate can further delay the arriving heel. Do not infer ground reaction force or rule out sub-tick contact from these samples. Compare contact timing against the captured motion and actual shoe geometry before extending the support interval. A population mean is not an animation target.

Two private CPU tests show the tradeoff. Seating the fitted soles at every canonical dual-contact key returned nine double-support samples at ticks 12–16 and 42–45. The release from the trailing toe drove the knee to 1,313 degrees per second. Tapering that adjustment by vertical gap alone left two samples and a 929 degree per second peak. Neither variant is in the runtime. These failures prompted a check of the actual rolling forefoot, the incoming heel, horizontal release and leg reach together. A longer fixed plant would introduce another speed spike.

The paired sandbox comparison retained a 58 px minimum margin. Two reviewers given the tracks without labels preferred the smoother landing. One already knew the interval of interest. Check lead-foot tilt and the quick roll to flat from a side view. A still or the green background alone cannot establish measured contact. The game visual gate remains REJECT.

## Five-person checks

Run from `native/` with the same packs as the single walk. Both commands are CPU-only. The second runs one continuous history for each actor. Recheck existing output by passing `--directory` and its private session directory, retaining `--transitions` for a continuous recording.

```sh
python -B ../sandbox/characters/studio_gait.py
python -B ../sandbox/characters/studio_gait.py --transitions
```

- A five-person level replay uses all the independent performance keys in the shared card. Inspect each actor’s `lods` and `transfer` separately. Keep the original indexed tread report as a cross-check.
- The renderer labels the reduced live portrait draw LOD1. It has its own mesh, separate from the ordinary second distance tier. The CPU check uses the indexed vertices in both live portrait meshes. It compares bind positions, joints, weights and skinned positions independent of mesh-local numbering. A changed outfit can move the base vertex. Match the draw slice on the actual build, with no offset adjustment.
- Each `transitions.json` records 541 frames at 60 Hz following idle warmup. The path starts walking, slows to a stop, turns in place by 90 degrees, restarts and takes a curve. Both instance and vertex positions are already in world metres. Do not add straight-line travel again.
- The continuous audit follows each touching vertex over segment boundaries and recomputes parent-relative angular rates from the final palette. This catches changes made after internal motion telemetry. An in-place turn has active steps. In a quiet stand both shoes must settle after 40 stopped samples.
- To compare two saved palettes under the same renderer, use `studio_walk.py --resume walk-xxxxxxxxxxxx --baseline walk-yyyyyyyyyyyy --paired-poses --visual`. The renderer verifies both skeletal palettes against its active actor and motion request. Authored face controls and materials are reevaluated. Preserve the CPU binary hashes and the distinct renderer hash. Run a new matched comparison only after the five level and continuous checks succeed.

## Rolling contact and transition decisions

The raw motion, the canonical skeleton after its own stance solve, and the dressed actor can differ in timing. Keep the measured asymmetry. The following changes target a fitted, unoccupied walk, with the registered motion as input.

- Restore support at bake time only when both canonical soles have a ground contact. Use the actual ankle and toe skin weights. Let the rolling forefoot follow the shoe as its heel rises. A flat foot just starting to swing still needs to clear the floor. A fixed overlap failed that case.
- Ease the upward part of the torso motion as the new heel takes weight. Keep the vertical reach limits and solve to both ankle targets. A symmetric correction would erase differences between the landings.
- A height-only release threw away the old heading above 24 mm of clearance. On a curve this rotated the ankle by nearly 47 degrees in one tick. Keep the previous orientation and material point through swing and clear the planted flag at release. Ramp up horizontal travel over 65 ms and bound knee flexion by the fitted leg lengths. The 650 degrees per second flexion budget leaves room for rotation about other axes under the existing 900 degree limit.
- Use the turn step while the walking blend fades on approach to a stop. Replant the other foot on the expiration tick when a second step is needed. Ease the shoulder and relaxed hand corrections as walking swing starts. Applying only forearm clearance more gradually still left a visible finger jump at the hand pose switch.
- At 30 Hz while braking, a sole edge still 0.031 mm off the floor was treated as shared support under a 0.05 mm tolerance. That moved the previous point 1.04 mm in one step. The fitted solver now switches to that edge only inside the same 0.01 mm contact band as the measured shoe. The existing 1 mm test is unchanged.
- Compare both indexed shoe draws and use the active draw in the review. Orange in the two-row strip marks simultaneous contact. The first row is left and the second right. The strip has one sample per simulation tick. The images have one sample every third tick. Bone drift above 1 mm and frames without tread support are flagged separately.
- In the continuous recording, `motion.walk_weight` is the controller request, before any slow-speed attenuation in the pose pool. Check the resulting palette as well as the engine audit. The two can differ after garment clearance. The continuous report lists one-tick contact losses, hand pose threshold crossings and the ankle changes at ticks 494 to 495. Keep these observations separate from the existing limits.

### Evidence boundary

The ten CPU replays cover five independent fits on a level surface. The level recordings contain 61 samples including the endpoint and a separate repeat of tick 30. The transition recordings include 541 samples each. A double contact requires a vertex of each indexed outsole within the existing 0.01 mm contact band. No overlap duration is specified. No force or pressure measurements are available. In the level replays both feet touch for 12 or 13 samples per actor. At 60 Hz the first actor has heel to toe transfers at ticks 12–17 and 41–47. Check for further limitations in the private handoff before using these as reference poses.

The level walk and transition replay use the native controller and pose pool with a scripted path. A rendered in-city NPC, varied terrain, a full behavior library and a physical marker garment still need independent verification. The game visual gate remains REJECT.


### Inspect the continuous joint paths

To inspect the previous and current transition histories without another rendering job, run the following from `native/`. Use the two saved private five-person folders and a fresh private HTML filename.

```sh
python -B ../sandbox/characters/studio_transition_review.py BEFORE CURRENT --output REVIEW.html
```

The page plots the final 55 world joints in millimetres. The fitted mesh appears in the separate green-stage PNGs. The controls follow the actor through a turn or hold an angle. Select an arm or the feet, toggle either take, scrub or step frame by frame. The buttons below the two contact strips jump to the next flagged tick, or to the fastest joint if no faults are flagged. Flags cover final joint rates above 900 degrees per second, native bone drift over 1 mm, absent tread contact and nearest support error at or above 0.1 mm. Compare full-precision shoe and speed data in the JSON when inspecting small movements. Display coordinates round to 1 mm.


### Terminal swing and profile comparison

A uniform horizontal speed limit held back the foot as it swung past the body. The toe caught up just before the heel landed. In the first fitted walk the left ankle trailed its original trajectory by 110.5 mm at tick 34. Pitch through the approach remained effectively unchanged. A slower rate on the whole swing would have delayed touchdown. Allow the foot to regain its captured forward speed after the existing release ramp, while maintaining the tighter limit for reverse and lateral movement. The knee guard and planted toe continue to apply.

Run these commands from `native/` with the two previously saved level walks. Substitute the new and previous IDs. Keep the same pinned sandbox renderer. The first command has no GPU work. The second requests one GPU job for both angles.

```sh
python -B ../sandbox/characters/studio_approach.py PRIVATE_WALK_DIRECTORY
python -B ../sandbox/characters/studio_walk.py --resume NEW_WALK_ID --baseline PREVIOUS_WALK_ID --paired-poses --side --visual
```

- The approach report measures world forward toe movement over three ticks and peak velocity and braking over up to ten intervals ending at first tread contact. A landing at tick one has too little history for a braking estimate. Speed elsewhere in the cycle can increase as the ankle returns to its original path. Inspect the complete sequence as well as the end of the swing.
- The comparison records 21 samples per take and angle. The fixed side camera is six metres away at minus 90 degrees. Both takes remain centred at the same mark. Each palette must reproduce the 55 world joints. The second projection is verified against the recorded camera. Only image coordinates may change between angles.
- In the side review a dashed line marks the projected ground at the actor’s centre depth. Dots are the contacting vertices at each shoe’s own depth. Perspective can place either shoe a few pixels above or below the central line. The side comparison movie includes the centre reference. The individual PNGs remain keyed and have no overlay.

### Continuous native walk film

Use the transition directories from the five-person CPU checks above. Run the following from `native/` after a fresh studio build. The first two commands use CPU only. A visual request runs the same preflight, then uses the shared GPU lock.

```sh
python -B ../sandbox/characters/studio_stance.py BEFORE_LEVEL AFTER_LEVEL
python -B ../sandbox/characters/studio_film.py BEFORE_TRANSITIONS AFTER_TRANSITIONS
python -B ../sandbox/characters/studio_film.py BEFORE_TRANSITIONS AFTER_TRANSITIONS --visual
```

The first command checks ten support intervals, the minimum bend and time near that minimum, relative hand and elbow rates, and forward movement of each toe. A plateau is a clue to investigate in motion. It does not establish joint stiffness or loading.

The film uses one uninterrupted nine-second history per take. A single native controller and live pose pool advance at 60 Hz through the start, stop, standing pivot, restart and moving bend. The camera takes every third sample, from 0 through 537. The path supplies speed and heading. The camera moves with the actor’s origin and holds its bearing. A half-metre grid on the existing neutral floor gives a stationary reference and receives the native directional shadows. This mode leaves the chroma matte off. Keep the ordinary green stage for keying. No extra shoe shadow is painted into the images.

- Select a different shared actor with `--actor actor-3`. Use `--existing PRIVATE_FILM_DIRECTORY` to audit a previous session and write a fresh review without running the renderer.
- To draw a live solve, enable `studio` and `studio_transitions` in a full-body native session and leave `studio_poses_only` false. Provide increasing ticks through 540 with speed and heading omitted. Do not supply pose edits, performance overlays or a second actor in the shot.
- For matched comparison the script passes two full recordings through `studio_recordings`. Both use the same native hero payload. Only the recorded skin matrices change. Check the controller inputs, identity, position and orientation before accepting either palette. Cross-build phase arithmetic can differ at the last f64 bit. The f32 clip indices, walk weights, phases and skin hashes must agree with their respective inputs.
- The display checks the 55 world joints, projected coordinates, drawn shoe mesh, upload hash, lighting and camera on both takes. Under the fresh private directory, the two unlabelled videos use randomized track numbers. The comparison shows the earlier take on the left. Every frame has a matching receipt. Contact markers use the drawn shoe vertices. Playback samples are 50 ms apart. Check the 60 Hz recordings for events between frames.

### Braking into a stop

In the flat stop trial the trailing foot reached the destination early, hovered near its apex and dropped. Spreading horizontal travel over more of the swing and shortening that final replant arc eliminated the measured stall across five fits without moving the existing double-support intervals. Compare ticks 174 through 189 and inspect the remaining low clearance. A reduced toe pitch on restart delayed heel contact in another trial, so the original restart is retained.

### Blocked walking experiment

`studio_blocked.rs` is a test fixture. A synthetic grounded trajectory runs at 1.30 m/s, requests 1.211 m/s during 14.3 seconds of small repeated movements inside a 37.2 by 33.5 mm area, then resumes. Summing every movement would count noise as progress. The fixture measures displacement from a retained planar anchor, accepts a chord above the noise diagonal, bounds the estimate after a stop and passes the resulting speed to the native locomotion controller. It also checks genuine slow travel with vertical noise. The unmodified scripted walk remains the reference. This fixture neither changes routing nor limits the speed of a live NPC.

### Heel and forefoot diagnostics

From the native workspace use the private CPU transition recordings for each actor. A hold can appear to touch the ground at the lowest vertex while the whole heel is up. The reports now measure vertices at least 20 mm behind the ankle and those forward of the midpoint between the ankle and ball, using their bind coordinates. Each draw lists minimum clearance and distinct touching positions in each zone. LOD0 and the displayed LOD1 are independent measurements. The live threshold remains 0.01 mm.

```sh
python -B ../sandbox/characters/studio_heel.py TRANSITIONS --require-planted
```

- Use the strict check for the two settled holds at ticks 198–240 and 324–369 in this script. It requires multiple points per zone on each shoe. Old recordings without these counts need a new CPU export. Green status in the film review shows contact. Orange text identifies missing zones during a hold. Overlays are separate from the original PNGs.
- Keep the rolling support intervals of the walk. The native bake fits the idle component only on the registered, unedited neutral standing sources. Flattening the entire standing slot would constrain other actions. Adjusting every output frame would suppress intentional heel roll.
- Inspect the final turn around 304–321 using ankle and ball travel, shoe heading and peak clearance. Ankle and toe displacement also cover the whole sequence in one- and four-tick windows, including airborne samples. The distance between pelvis and supporting ankle is a balance cue. Contact point count does not measure pressure.

### Flat controller replay

`studio_controller.rs` is a standalone CPU probe using the sandbox's Rust dependencies. It takes a cooked subject root with actor and fit directories. Use the same installed motion packs, an existing private controller receipt or goals file and fresh private output directories. It does not start the shared engine.

```sh
CONTROLLER turn GROUP_SUBJECT GROUP.jsonl NEW_TURN CITIZEN_KEY STRIDE_PHASE
CONTROLLER wrap SINGLE_SUBJECT GOALS.json NEW_WRAP CITIZEN_KEY STRIDE_PHASE START_TICK
python -B ../sandbox/characters/studio_powell.py ORIGINAL_TURN NEW_TURN --verify-replay
python -B ../sandbox/characters/studio_powell.py ORIGINAL_TURN NEW_TURN --verify-replay --turn-only
python -B ../sandbox/characters/studio_powell.py ORIGINAL_TURN NEW_TURN --verify-replay --trial block --window 381 385
python -B ../sandbox/characters/studio_wrap.py ORIGINAL_WRAP NEW_WRAP
```

Each route begins from its own live state. Only the recorded route and identity fields are inputs. The pose pool regenerates all skin transforms. The turn uses group slot one and world offsets relative to the recorded horizontal origin. Supply `citizen` and `phase` from the corresponding private reference run, or the original performance's `citizen_key` and `stride_phase`. Use an unsigned integer key and a decimal phase from zero inclusive to one exclusive. The turn checks the key on every row and has no warmup. For the straight walk, set `START_TICK` to the reference `start` in ticks, or subtract 60 from `warmup` for older receipts. The range is 0 through 600. Each of two independent origins uses 60 plus `START_TICK` moving warmup samples, then 1,801 consecutive samples at 60 Hz and 1.30 m/s. Compare runs with the same key, phase and warmup. Check both origins and every wrap. The four-sample right-knee comparison uses a 30 mm second-difference diagnostic. Keep the original joint, tread and pose gates when comparing revisions.

A stationary root can still have a moving shoe. Check uninterrupted vertex motion and full ankle and toe travel across every gap. Treat missing joint data in older recordings as unavailable. For a street or stairs decision repeat the solve with real ground and the active navigation controller. These CPU paths use flat ground only.

To compare two regenerated Goal trials, use the two output directories of `CONTROLLER turn`. The original routing receipt alone lacks the complete joint history.

```sh
python -B ../sandbox/characters/studio_goal_review.py PREVIOUS_TURN NEW_TURN --output GOAL_REVIEW.html
```

The private page opens on blocked tick 104. Pick Free or Block, scrub one tick at a time, change the angle or follow the heading. The contact bands show the full LOD0 tread. The ankle step includes the incoming interval even when one end is airborne. Air travel accumulates from takeoff through touchdown. The viewer calculates parent-relative speeds from each verified skin palette. It is an inspection view of the stored solve. The controller history is never inferred from the image.

Use `python -B ../sandbox/characters/studio_hands.py NEW_TURN --tick 104 --tick 329 --tick 385` for the corresponding arm, wrist and finger audit. It checks the pose hashes and the world and parent-relative steps at steering changes. A wrist can accelerate while staying attached to the forearm. A hand bone measurement cannot verify an object grip.

The standing turn now blends the idle balance towards the foot in support. A small remaining adjustment at a steady heading uses a lower arc. A discontinuity in the commanded walk speed may stop the root immediately. The fitted pose sampler has a short braking interval to land the free foot. The retained braking state clears when leaving the eligible blend. The full-speed reference never enters this interval.

## Forward walking over measured surfaces

The optional `studio_floor` draws a neutral, world-fixed deck instead of the key. It accepts ordinary full-body studio shots sharing one surface. It moves the render instance, gaze target and camera without resampling the pose. The camera follows the mean incline through a flight and the shoe tests use the actual discontinuous treads. The default green key, ordinary portrait stage and separate transition grid keep their original formats.

From `native/`, supply a sandbox binary with the fitted walk changes and a fresh private study name. Each job uses the same five registered fits, original clocks and 55-joint skinning. The first command uses 1.30 m/s for NPC and 1.35 m/s for Player. The second covers the slower two-step cadence.

```sh
python -B ../sandbox/characters/studio_terrain.py BINARY STUDY
python -B ../sandbox/characters/studio_terrain.py BINARY STUDY-pace --stair-pace
python -B ../sandbox/characters/studio_terrain.py BINARY STUDY-source --original
python -B ../sandbox/characters/studio_terrain_audit.py NPC_EXPORT --require-all
```

- Compare flat, ±12% grades and 150 mm rises over 320 mm treads. Rebuild world travel from the centered CPU traces once. Rendered deck receipts already carry world positions. These are straight, steady trials. The prescribed root mark changes elevation at the edge. Check the hips and shoe positions across that boundary.
- Measure the drawn reduced shoe and compare both indexed levels. Retain the 0.01 mm contact band, loaded heel and forefoot counts, full ankle and toe steps across gaps, bone drift and parent-relative rates. A negative minimum can satisfy a one-sided touching test. Check the penetration and support reports together. The short-gap diagnostic only summarizes one subset of the full gap list.
- A plane through the corners of a 322 mm shoe can mistake the 150 mm vertical rise for a ramp. The explicit flight uses the known route origin and dimensions. Keep the actual treads in the height check. Raising the whole body to the highest corner can strand a supporting heel in midair. A general unknown curb or interrupted stair route needs its own entry, pause and exit states.
- Judge at matching scale, lens, light, tick and speed. The 0.64 m/s flight is a separate walking trial. Keep the faster stress case, full-body views and independent arm clock. Floor lighting and shadows are for inspection. Export with the floor off for a uniform chroma key.

### Walk contact decisions

- Queue contact explicitly in `LivePosePool` for one evaluation. The sandbox requests it for ordinary forward motion. The player controller keeps the motion match, stride and locks. Fitted footwear owns the terrain correction on this path. Do not enable it for arbitrary overrides such as swimming, airborne motion or vehicle poses. The gameplay dispatcher has no new requests.
- Reuse the measured standing pitch. Align the toe about its original parent-relative rotation during the rolling stance. High heels during an airborne database change retain clearance. This addresses one-tick toe catches while keeping the skimming and planted-foot checks separate.
- Use the forward route distance and the worn shoe span to locate alternating steps. Keep 18 mm of reference space toward the uphill riser when climbing and 33 mm at the heel on descent. The earlier 33 mm ascent setting moved the heel of two fits beyond the back edge. Replay the actual sole against every tread, then solve two rigid links from the fitted rest axes. Inheriting the flat walk's shin twist caused a knee rate above 900°/s.
- A heel-to-forefoot change of pressure can switch the lowest indexed vertex while both points remain loaded. Accumulate displacement of the same material point through that transfer. Retain the independent ankle, toe and indexed mesh diagnostics. The large world-space change of the representative point is still identifiable in the pressure data.
- At two steps per second the free arm swing uses one full registered Neutral cycle per two treads. A jogging arm trial crossed the thigh in the fast test. Neutral kept the free arms farther outside. An explicitly selected upper take owns that layer, including the blend envelope. Its fades follow the base controller. Turning the layer off restores automatic stair counter-swing. Compare the skin rows for the root, both legs and the two shoe draws after changing the layer.
- Blind side views preferred the single-tread placements on both directions over the original corner fit. On ascent the later arm phase and forward chest transfer were preferred at the same slower cadence. The trailing shoe still leaves the tread too flat. The 1.30 m/s fixed walk covers about four 320 mm steps per second. Keep that stress test separate from the slower stair control. A support patch is geometric evidence only. It cannot by itself establish natural load or cloth clearance.


### Planned stops and changing grades

Under **Camera**, choose **Stairs up · pause**, **Stairs down · pause** or **Uneven path** on NPC Walk or Player Walk. Set **Show floor and shadows** to see contact. A sequence starting at tick zero with 35 frames at 20 fps includes the whole stop and restart. The pauses brake for 18 ticks, hold for 24 and resume for 18. They use 0.64 m/s before and after the stop. The ascending hold spans ticks 38–62, the descending one 27–51. The upper layer still follows its own take clock. For the ordinary free arms only, a private card can set `source_brake` to true to inspect the earlier release.

To reproduce the 60 Hz pose receipts, use a fresh study name from `native/` with a studio binary built from these sources.

```sh
python -B ../sandbox/characters/studio_terrain.py BINARY STUDY --varied
python -B ../sandbox/characters/studio_route_audit.py ACTOR_DIRECTORY mid
```

The varied study records three stair stops and a piecewise linear test route. Use the exported `route_offset` in metres to restore world travel on the centred pose-only receipts. Multiplying the current speed by the tick loses the distance before the pause. The measurements include complete ankle and toe motion across air gaps, the displacement of contacts with the same vertex ID, intervals without common IDs and the ankle drift during a hold.

- The walk-length correction now follows the fitted player pose through a clip change. Averaging ankle velocity alone postponed a false landing. Deferring the advancing ankle lock to the worn sole removed the second plant on the matched grade.
- Allow extra extension and a clearer heel release at walking cadence. Taper them for short steps at high cadence. Applying the same release to fast flights exceeded the existing joint speed limit. The heel still rises mostly after the forefoot unloads.
- A stationary phase can leave a foot suspended. Use the planned stop distance to complete the transfer, and unroll body pitch when solving the two stair contacts. The phase returns to ordinary travel over the next steps. This trial needs advance braking information and a known straight flight. It does not cover a surprise collision or an arbitrary landing between flights.
- Keep a little breathing motion under the arm swing while braking. Releasing the entire layer at the controller switch snapped the wrist. The matched review split on torso motion. The revised release had a lower wrist acceleration, with a more rigid hold.
- The optional `profile_mm` card field takes elevations relative to the first mark at 250 mm intervals. The first value must be zero. Use it with zero step and grade. Even when vertices clear a crest, the triangles between them can cross it. An independent fitted shoe edge audit found up to 0.334 mm penetration on the test profile. Keep this case open.

## Walking on stairs and over changes of grade

Use **NPC Walk** or **Player Walk** under Motion. In Camera, choose **Stairs up · blocked** or **Stairs down · blocked**, enable the floor and use **Set ticks 0–102 at 60 fps** to include every sample through the restart. For a shorter preview render 35 frames at 20 fps starting at tick 0. Both use the same 0.64 m/s stair approach as the planned pauses. On ascent, tick 21 is the first rejected step and tick 63 starts the return to motion. On descent those ticks are 10 and 52. The separate upper action still uses its own sample clock. Changing Start tick restarts its phase and fades. Scrub an existing take to preserve them. The fitted Wave keeps the automatic counter-swing underneath it. Other upper clips replace that swing, so splicing separate takes can change arm position even at a fade boundary.

- A blocked take uses the existing pause triplet with `blocked` enabled. The first number is the last tick with progress. The second is the number of ticks available to settle at a fixed root position. The third is the additional stationary interval. At the first rejected tick the controller sees zero velocity. The leg either returns to the last tread after an early lift or finishes the transfer with its incoming velocity. The release uses the integrated speed curve. This models a stopped root with an available adjacent tread. A physical obstruction in the foot path would also need clearance checks.
- Compare a walk with **Earlier fitted walk** to isolate changes to fitted foot placement. This keeps the registered clips, the measured fits and the current route. **Use original foot contact** bypasses the fitted walk pilot. The earlier-release control does not disable recovery on an interrupted route.
- Deferring liftoff until after the heel rose led to an abrupt catch-up. Instead begin the heel rotation in late stance, extend the toe about the ball and use the weighted material point to correct the pivot. Keep the active support constraint when the stop reduces the pitch. A descending shoe needs room for the edge of its forefoot to clear the nosing. The heel release already tapers on braking. Applying that same factor again to the toe produced a small downward tilt through the edge on restart. Keep the toe extension proportional to the actual roll.
- A fixed target for the trailing player ankle delayed a knee snap. The current correction advances the clip's own heel lift as the stance leg nears extension. Its weight drops through toe-off, before the toe swings back down.
- On a piecewise linear longitudinal profile, the lowest point of an indexed sole triangle may be on an edge crossing a change of grade. Test crossings after skinning. `surface_low_m` records those minima and `low_m` retains the original vertex-only measurement. An edge can support the shoe even when every vertex is clear. Keep the vertex and surface audits separate. On stairs the diagnostic also checks the higher side of each nosing. The triangle hash covers the wound, weighted cloth corners of triangles entirely within 50 mm of the bind floor, on each live portrait mesh.
- From `native/`, use `python -B ../sandbox/characters/studio_terrain.py BINARY STUDY --blocked` with a fresh private study name. This exports both controllers and four impact phases. Evaluate the moving recovery separately from settled ankle drift. Include every frame in the contact and speed checks.

The motion trials run in the native pose pool through the private studio. The previous profile intersection is clear at the sampled ticks on all five fits. The intervening continuous path and arbitrary terrain still need separate validation. No game dispatcher, navigation logic, world collision or production renderer settings were changed.

## Fitted greeting and stair transfer

1. Choose **Player Walk** or **NPC Walk**. Under **Upper body**, select **wave** and press **Greeting preset**. It sets 92% mix, 0.9 clip rate, phase 0.12 and fades of 0.4 and 0.5 seconds. With at least 102 ticks available it extends shorter previews to 35 frames at 20 fps. The gesture keeps its own clock through the stop. The full 103-frame view at 60 fps includes the same first and last poses.
2. For keying leave the floor off. For contact review choose **Stairs up · blocked**, select **Side** and switch on the floor. Compare **Earlier stair balance** with the same route, fit, camera and motion. This isolates the previous stance, toe path and lean while keeping heel release. **Earlier fitted walk** also switches off heel release.
3. For a gesture comparison select **Original clip** under Wave. The original full upper sample can read as a reach. The fitted version preserves the registered shoulder, follows the four beats on its clip clock and aims the right palm forward. It bends the elbow using the actor's own arm lengths. The opposite hand, torso and support stay with the walking base. The two longer fades reduce the wrist velocity peaks seen with 0.2 seconds at both ends.

The native pose pool accepts a fitted greeting through `set_upper_wave` after queuing any walking swing. The sample records the Wave cycle from the registered loop. A zero-weight greeting leaves the swing in place. The studio requests `balance_stair_walk` only on a fitted flight. The root transfers toward the supporting leg and the ascending shoe gains clearance near the riser. Apply the pitch correction after upper blending to keep it out of the next frame's blend history. A near-constant chest angle reduced recoil but looked upright at the handoff. Let the chest advance over the new tread as the hips slow their rise.

The test covers measured templates and a straight free path with a sudden loss of forward progress. The moving pose can still halt with a raised foot, especially on descent. Projecting joint positions into the contact hull does not measure ground forces. A live controller must check free space before completing the step. No NPC routing or game dispatch is enabled here.

## Group rehearsal

Choose `--take pause` for the simultaneous hold or `--take crossing` for the continuous passer and reply. Use the group preset to check how people move past one another on the flat half-metre grid. From the character sandbox directory run `python -B studio_group.py` with the same private root and built native example as the other studio commands. For an isolated build add `--binary PATH`. The command prints a new private rehearsal folder. The summary reports the nearest support, continuous drift, bone-length error and braking recoil. Run `python -B studio_group_check.py REHEARSAL_FOLDER` to recheck it. The film command requires support on both shoe meshes and less than 1 mm continuous drift. Check the printed recoil values too. A stationary head in world space can still move relative to the hips.

Run `python -B studio_group.py --film REHEARSAL_FOLDER` with the same binary. This goes through the shared GPU lock and preflight. Run `python -B studio_group_check.py REHEARSAL_FOLDER FILM_FOLDER` to repeat the draw checks. Group frames are `g0000.png` through `g0360.png` in increments of three. Play them at 20 fps in numeric order. The 60 Hz rehearsal includes the unsaved ticks. Keep all cards, images and measured traces private.

* The example uses the indexed five-person fit with source hair, plus the independent identity keys and phases from the performance card. Use one route per cast slot. Headings are degrees from +Z toward +X. The route places the feet at `start_xz` until `start`, then accelerates over `ramp` ticks. The pair `stop` gives the braking tick and duration. Omit `resume` to stay put. The preset allows 95 ticks of warmup. Increase `preroll` for earlier starts, retaining at least a second of idle.
* Upper actions use the existing registered layer on an independent clock. `listen` names the other slot, starting tick and ending tick. The partner target follows the other person's route. Listener engagement fades over 24 ticks. The gaze target itself switches at the boundaries.
* Read world joint metres from `xyz` and top-left normalized camera coordinates from `uv`. Check `soles.lod0` and `soles.lod1` separately. A rolling heel changes the contact point. Compare the same indexed point only while it stays in contact. Check ankle and toe travel through gaps, hip height and head reversal too. Native telemetry is captured before final fitting.
* The check matches submitted actors by agent index and model, then checks pose hashes, transforms and the mesh base against the measured shoes. Each pictured actor needs a supporting shoe within 0.1 mm and all joint centres in frame. A colour submission can still be hidden behind another walker. Inspect the film for occlusion and silhouette clipping.

### Decisions

Use one pose pool and one indexed cast for the whole shot. Separate portrait draws can reuse the same model and groom indices. A fixed camera preserves passing distance and timing. A following camera would conceal lateral drift. Keep the neutral portrait stage and single-person green screen unchanged. The group paths are prescribed realized motion through the native live NPC pose and upper-body pipeline. They do not exercise the game router, crowd avoidance, collision response or an actual player controller.

The preset staggers arrivals and brakes during suitable gait phases. In the independent off-phase trials the trailing toe could stay anchored until the pelvis dropped sharply, then slide as the leg reached its limit. A trial that finishes the step on the other support reduced that dip. `finish_step` opts into the trial for the group rehearsal. Omit it to replay the earlier behavior. The command requests `LivePosePool::finish_level_step` every sample for an unobstructed, forward walk on a plane. When braking over the opposite planted foot, a raised trailing heel can finish its swing before the ankle moves too far behind the hip. Test reach at the corrected destination, since a closing ankle may cross under the hip. The arc can still end in an extra short adjustment. This study does not clear blocked, turning, uneven or mixed paths. Verify the other foot throughout contact transfer before trying it on live routes. The game does not request this option.

## Measured gait and follow-through

Read [the biomechanics study and gates](BIOMECHANICS.md) before authoring a take. Choose NPC Walk, NPC Run or Player Walk. Under Camera, **Fitted gait and follow-through** requests the native layer. Manual joint edits, earlier gait recipes and source-contact comparisons bypass it. For a matched baseline switch off only the fitted gait layer. Current frame diagnostics show the movement, nominal cadence, full stride and target lean. The hand gesture remains on its own clock.

Run the CPU gate from `native` before filming.

```
python -B ../sandbox/characters/studio_group.py --binary BINARY --suite
python -B ../sandbox/characters/studio_group_check.py REHEARSAL
python -B ../sandbox/characters/studio_gait_regression.py SHORT_CYCLE_REHEARSAL
python -B ../sandbox/characters/studio_group.py --binary BINARY --film REHEARSAL
```

Use a fresh rehearsal from the suite. For an identical crossing with the earlier gait, run `studio_group.py --binary BINARY --take reference`. The 63-tick authored body loop and four-stride breathing loop both require independent next-frame witnesses. The five-person crossing checks motion through stops and gestures. Single-person green-screen warnings use the exported sample spacing. Use the full suite for 60 Hz checks, including motion between film frames. The loop results include measured same-foot stride, cadence and double support on both shoe meshes. Older receipts lack final rotations and cannot qualify a new film.
