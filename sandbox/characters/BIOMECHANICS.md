# Fitted gait authoring

## Before generating keyframes

Identify the movement, support sequence, speed, grade and intended prop or upper action. Read primary measurements of a comparable motion. Log the links, subjects, speed, coordinate conventions, measured ranges and what is a tuning choice. Record the chosen stride, cadence, lean and transition assumptions before generating keys. Reuse the registered clip and fitted skeleton. Compare the unmodified solve and the candidate at identical speeds, phases, headings and camera settings. Keep captures and asset recipes private.

### Evidence used in this study

- In ten adults at 1.25 m/s on a treadmill, level cadence was about 112 steps/min. At the same speed, downhill and uphill values differed. [Franz and Kram, Table 1](https://pmc.ncbi.nlm.nih.gov/articles/PMC3262943/). Another [walking study](https://pmc.ncbi.nlm.nih.gov/articles/PMC7276550/) provides a useful double-support reference near one fifth of a stride. Inspect overlap, heel and forefoot contact without forcing a fixed fraction.
- In simulations based on eight subjects, hip flexors contributed to knee flexion acceleration before swing. [Fox and Delp](https://pubmed.ncbi.nlm.nih.gov/20236644/). Use the registered hip and knee rotations as the recovery drive. Foot placement and reach still depend on actual fitted leg length.
- [Huang and colleagues](https://doi.org/10.1016/j.gaitpost.2010.01.019) found that stride length and speed influence coordination between the pelvis and thorax. [Prins and colleagues](https://research.vu.nl/ws/portalfiles/portal/101204070/Axial_pelvis_range_of_motion_affects_thorax_pelvis_timing_during_gait.pdf) reported considerable variation in phase. Preserve the chest excursion and check the lag. [Hirasaki and colleagues](https://pubmed.ncbi.nlm.nih.gov/10442403/) studied head stabilization across walking speeds. Measure head angular speed in world space and keep intentional looks in live motion.
- [Murray, Sepic and Barnard](https://academic.oup.com/ptj/article-pdf/47/4/272/22753019/ptj0272.pdf) measured arm reversals at 50 ms intervals in 30 men. The elbow often followed the shoulder. The wrist lag used here is an animation choice. It is shorter than a sampling interval in that study.
- [CDC reference ranges](https://archive.cdc.gov/www_cdc_gov/ncbddd/jointrom/index.html) give population summaries for shoulder and elbow flexion. [Wrist mechanics](https://pmc.ncbi.nlm.nih.gov/articles/PMC3016043/) support coupling wrist bend with deviation. Segment axes and end ranges depend on how the motion is measured.
- [Teng and Powers](https://doi.org/10.2519/jospt.2014.5249) measured forward lean in runners at 3.4 m/s using different landmarks from the game spine. [Novak, Table 3-1](https://qspace.library.queensu.ca/bitstreams/19af7043-25b6-469e-87dd-18ac9ee1f5ef/download#page=51) reports stair cadence on 26 cm treads. The studio uses 32 cm treads. Trial values below use that geometry.

## Parameters and conventions

`pose_pool::biomechanics::Gait` records target values per actor per tick. Speed v is horizontal progress in m/s. A stride spans two steps. S is the active full controller stride in metres, including the selected blend. C = 120v/S gives nominal steps per minute. These describe controller targets. Braking, stride warping, matching the hero clip, foot roll and slipping change actual distances and event timing. The loop report measures cadence and travel between successive same-foot contacts and counts double support on both shoe meshes.

| Movement | Stride | Cadence | Forward trunk pitch guide |
|---|---|---|---|
| Idle | 0 | 0 | 0°, preserve posture |
| Slow, steady and curved walk | S | C | 1.8° scaled up through 0.55 m/s |
| Start, brake and restart | S while moving | C | Same guide plus controller instance pitch |
| Uphill and downhill | S | C | Add 0.55 times signed slope angle |
| Uneven path | S | C | Level guide with local tread support |
| Ascend and descend | Two tread depths | 120 at 0.64 m/s | Existing stair balance, about 12.3° up and 4.2° down |
| Run | S | C | 7° |
| Standing pivot | 0 translation | Controller turn travel / S × 120 | Preserve turn bank |

The level 24b reference stride of 1.334206 m gives 116.9 steps/min at 1.30 m/s. The guide nudges the spine toward the target. It does not lock the torso to the number. Controller acceleration, banking and terrain balance already affect the body.

## Layer order and limits

1. Run the registered controller, fitted live pose and measured shoe contact solver. Preserve foot planting IK and the installed knee bend-rate limiter. For unimpeded level walking, let the toe release for 65 ms, then ease into hip-relative thigh and thigh-relative shin FK over the next 65 ms. Blend less near the ground and reach limits. Keep ankle and toe orientation, check signed knee flexion and retain opposite support. Terrain, turning, braking and landing keep their IK solution.
2. Apply the timed upper action and stair balance. Guide thorax yaw using the pelvis angle and its recent change. Damp head rotation through the neck and head. Delay parent-local shoulder, elbow and wrist rotation by nominal 0, 26 and 48 ms at 116 steps/min. The elbow and wrist filters follow cadence with bounded time scaling. These are filter settings. World-space peaks also depend on the source and all ancestors.
3. Apply the shoulder cone and elbow limits around the measured links. Construct wrist axes from the fitted forearm and middle, index and little knuckles. Recheck after hand clearance. The fitted guide excludes occupied hands, seated poses and action choreography. Manual joint edits are a separate diagnostic mode.
4. Rig limits in degrees are shoulder swing 0–165, elbow flexion 4.3–142, knee flexion 3.15–140.37, wrist bend ±60 and deviation 20 radial or 30 ulnar. The squared normalized bend and deviation must sum to at most one. These are animation bounds for this rig. They do not prescribe human mobility. The final independent anatomical test allows 0.05° measurement error.

## Required checks

Run `python -B ../sandbox/characters/studio_group.py --binary BINARY --suite` from `native`. Use the private sandbox executable. This CPU-only command runs each case serially. It writes `motion-checks.json` beside each fresh private rehearsal and exits with an error on a failed check. The film command checks the source again before requesting the GPU.

- Check continuous plant displacement against the first position of each still touching shoe vertex on both mesh levels. Require less than 1 mm drift and 0.1 mm nearest ground error with at least one supported foot every tick. Report tick numbers when a rolling shoe changes support vertices. These intervals lack same-material drift evidence. Check ankle and toe steps across all gaps and reject movement above 100 mm per native tick. Require persistent contacts on both feet and meshes.
- Measure all 55 final parent-relative rotation changes at 60 Hz, including fingers. Enforce 900°/s, 54,000°/s² change of angular velocity and 1 mm bone length error. The angular acceleration budget is one full speed change in one native tick. Test opposite quaternion signs and deliberate reversals.
- Inspect natural phase wraps away from transitions and explicitly splice the last sample to the translated first sample. Compare this with the independent next pose. Require matching support, ≤5 mm joint and ≤3° local rotation error plus the root, phase, knee and contact tests in `studio_cycle_checks.py`. The short 63-tick cycle exports the body layer separately from respiratory lift and spontaneous looks. The 240-tick loop retains breathing. Both include hands. Jaw and eye animation stay on independent clocks. An independently timed greeting or listening cue limits a natural wrap comparison to the lower body. An explicit replay always checks the moving body including both arms. A stop without a complete cycle supplies no loop evidence.
- Review the five-person crossing in motion. Compare against an unlabeled control. Inspect support, elbow timing and restart weight in both the crossing and a closer individual view. Pose checks alone cannot establish visual quality, ground reaction forces, routing or full game performance.

## Whole-body timing on a fitted walk

Use primary observations before building additional gait keys. The solver reads the registered motion, current leg geometry, speed, actual heel and toe targets and the previous support. It must remain possible to replay an exact clock for comparison. No procedural cadence is added to the walk.

- Treat pelvic obliquity, axial turn and upper-body turn as different measurements. In one young-adult cohort the medians of their walking excursions were 7.67°, 11.54° and 13.54° respectively. The final angle is the shoulder girdle relative to the pelvis. Compare trends only. The studio measures reconstructed joint centres and the eye line. [Spinal kinematics, Table 3](https://www.mdpi.com/2077-0383/14/1/209).
- Keep a moving head while dampening excess roll, especially during weight acceptance. Preserve intentional gaze. Forcing the body to travel at a constant height can change walking mechanics and energy demands. [Hirasaki et al.](https://pubmed.ncbi.nlm.nih.gov/10442403/), [Ortega and Farley](https://journals.physiology.org/doi/abs/10.1152/japplphysiol.00103.2005).
- Preserve natural differences between sides. Sixteen participants walking on a treadmill showed a mean side difference in arm excursion of 8.6 cm. The measurement does not define a target for our wrist-to-pelvis channel. [Kuhtz-Buschbeck et al.](https://pubmed.ncbi.nlm.nih.gov/17616462/). The roles of active and passive swing and of elbow angle vary with movement. [Goudriaan et al.](https://pubmed.ncbi.nlm.nih.gov/24865637/), [Yegian et al.](https://pubmed.ncbi.nlm.nih.gov/31289110/).
- Measure the actual fitted shoes. Footwear changes forefoot motion during push-off. The rig models the toes together. An anatomical first metatarsophalangeal angle is a different measurement. [Sichting et al., Table 1](https://pmc.ncbi.nlm.nih.gov/articles/PMC7499201/).

### What the pose solve does

The flat controller requests fitted gait per tick. The fitted player also requires a grounded walk override. A registered Everyday walk needs explicit flat footing. Dedicated actions, held objects, grades, stairs and manual pitch keys have their own paths. The request is transient. A fresh loaded controller sample is required for each tick. The optional `walk_transfer` receipt records the branch applied. An absent value supplies no evidence of that pass.

1. Reconstruct weight transfer from the feet, pelvis and thighs before rigid leg IK. A resident already shifts sideways, so use this signal to tilt the hip line as support changes. For a player or Everyday step allow a little lateral motion. The player's lost height is restored only within the spare reach of both legs. The spine absorbs the part of pelvic rotation that would otherwise twist the entire body.
2. In early swing keep a bent leg moving away from its actual last rolling pose. Temper the rapid knee acceleration near extension. Ease the player's additional clearance as a forward-moving shoe descends for landing. Keep the fitted toe lever and recompute the lowest material after toe flexion. The floor can constrain the free leg without inventing a new support point.
3. Let the shoulder girdle accompany arm swing. Share excess player and Everyday elbow flexion with the shoulder in the existing swing plane, preserving the different amplitudes on each side. Everyday uses earlier parent-relative samples on its own period for elbow and wrist follow-through. This leaves no trailing filter state at the seam. An upper action can still mask the walking arms after this solve.

### Measurement scope

Check both knees across three successive 60 Hz samples. Flag a norm above 30 mm for the change in displacement between consecutive intervals. Check ankle and toe displacement even when a patch disappears between frames. The studio restores the travel removed by chroma framing for contact checks. Motion charts use actor-facing coordinates. They describe anatomy relative to the current pose origin while world-space checks describe contact. An anchored spot on a rolling toe alone does not prove heel loading or a stable leg.

Inspect the same fit, route, timing, lens, heading and illumination from two camera angles. Verify that switching an upper layer leaves hip and leg transforms and shoe vertices identical. Require separate review of the recorded controller path, five-person rehearsals, starts, stops, turns, grade changes and interrupted stairs. A passing individual walk cannot certify a group or an in-game scene.

### Free hands and gaze

On level ground the Player carries the relaxed finger pose of the native controller. Let the four non-thumb fingers open a little as their own arm trails the torso. The finger release leaves the wrist and thumb alone. Measure the moving palms against the actor's lower garment and allow the shoulders to carry them clear. Reverse that shoulder rotation at the wrist, then apply the coupled wrist limits. An upper action owns its masked joints before clearance. Intentional head movement, active gaze requests and stair negotiation bypass the extra pitch adjustment.

Use earlier steps to decide how a long release should begin. A fully loaded toe can rotate under a moving heel. During the first unloaded instant the heel should not fall behind the toe because the incoming motion sample changed. In a fast recovery the ankle may need time to catch up before peak flexion. Measure both the launch and deceleration of the knee over the ground, keeping its segment lengths and the tread lift. The reference studies report that knee flexion speed typically peaks around toe-off, before the knee reaches its largest angle. [Swing initiation](https://pmc.ncbi.nlm.nih.gov/articles/PMC2866832/) and [swing at different walking speeds](https://pmc.ncbi.nlm.nih.gov/articles/PMC2795577/).

For a geometry comparison, `skin_geometry_sha256` identifies the indexed opaque positions, normal inputs to hinge deformation, skin indices and weights, body roles, per-vertex skin attributes, morph indices and fitted knee remap. This identity omits paint, UVs and materials. Match it with the palette, instance transform, fitted actor, body roles and the actual selected mesh. A geometry hash alone gives no contact or visibility result. An old receipt without the field cannot establish this identity.

### Follow a change of support through the whole body

In a study of 30 walking adults, heel rise accounted for much of the measured reduction in vertical centre-of-mass travel relative to a compass-gait model. [Della Croce and colleagues](https://pubmed.ncbi.nlm.nih.gov/11544057/). Look at the leading heel, rear toe and knee flexion together before adjusting a sudden dip. Hip and head joint positions are useful landmarks. They do not identify the whole-body centre of mass or the pressure under the shoe.

When a long step exhausts available reach, preserve the rear length by moving the hip on a small arc. Reserve room on both sides and allow some extra extension only if the other leg can receive the body. Recheck both ankle targets after any adjustment. Keep the knee's plane of flexion moving with the leg during swing. On a fast release, carry part of a sudden pitching movement into the next airborne poses, preserve the toe joint's rotation relative to the foot and reevaluate the fitted sole. Support, curves, starts, brakes and grade changes require their own checks.

Use the upper arm centres to estimate the shoulder line and the clavicle roots to estimate the ribcage. The two can move relative to one another. [Shoulder and trunk kinematics](https://journals.plos.org/plosone/article?id=10.1371/journal.pone.0077168). Keep the thorax and head free to follow the step. In a relaxed Resident pose, the upper spine inclines with the actual reach between the ankles, and the neck and head compensate for part of the pitch. The independent attention, arm and torso commands retain control during a greeting.

Different wrist and forearm positions affect resting finger posture. [Resting hand measurements](https://pubmed.ncbi.nlm.nih.gov/24629871/). For a free hand below the shoulder, use its own forward reach to shape the four fingers. Keep the thumb and wrist independent. Let the relaxation fade on an already curled finger, a raised hand, an active upper action or an interruption to the walk. Check the actual hand surface against the body and the neighbouring fingers.

For each source change, compare the change in displacement at all 55 joint centres with nearby uninterrupted samples on the same joint. At 60 Hz the three centres around a join must stay within 30 mm of that local maximum. Exclude neighbouring joins and their immediate samples from the reference. Record missing samples as incomplete evidence. The additional check complements the strict rotational, tread and explicit loop tests. It cannot certify a jump elsewhere in a long unbroken source.

## Tracing a transfer

Measure changes of speed at the head, chest and pelvis together. If they descend rapidly on the same tick, inspect the loaded leg and the two available reaches before changing the neck. On a trailing Player step, the fitted solver shares a fast descent with the remaining extension at both legs. It keeps flexion available to accept weight and leaves the contact targets unchanged. On an interrupted swing, use the actual previous shoe state, including its velocity and clearance. A planned departure may use an anticipatory weight shift. Recorded routes and unsignalled starts receive no future clock.

A raised hand, a carried object and a deliberate look have separate owners. The extra upper-body movement for a relaxed walk fades through a level stop. Preserve each arm’s ownership throughout the fade. Let a stronger action take over immediately. Inspect the wrist, fingers and elbow as the free and occupied states change.

Phase results describe the once-per-stride part of each signal. A later hand can coexist with a second peak of elbow flexion. Compare the swing with both legs and inspect the crossed step in front and side views. [Pelvic, thoracic and leg timing at multiple speeds](https://pubmed.ncbi.nlm.nih.gov/17669652/) motivates comparing phases over a range of speeds. The rig’s estimates of pelvic and shoulder orientation and its numerical guards are engineering measurements.

### Check the complete motion

Measure from the same native clock. A default fitted level walk uses the cadence of the registered sequence. The Resident control requests 1.30 m/s. The default Player control requests 1.35 m/s. Both can use 1.30 m/s for a matched test. A slower walk can select a different Player sequence, so retain its clip, source time and mirror state. Use measured same-side heel strikes for stride length. Cadence is 120 divided by the median stride duration in seconds. Compare shoulder turn relative to hip turn, lateral excursion of the hip and head, and shoulder, elbow and wrist timing on each side. The angular range of an elbow and the forward range of a wrist describe different parts of a swing.

Preserve an independent head response. A fitted head should move with the supporting leg while the thorax and neck reduce rapid changes of orientation. Follow the native attention cue when there is a target. [Hirasaki and colleagues](https://www.jstage.jst.go.jp/article/biomechanisms/19/0/19_117/_article/-char/en) describe compensation during walking. Free fingers can uncurl slightly through the forward reach. [Hejrati and colleagues](https://mmrobotics.mech.utah.edu/wp-content/uploads/2023/01/Hejrati_HMS16.pdf) observed variation in upper-limb timing. Do not impose one lag on both sides of every character.

Check a walking stop independently of a repeated cycle. During planned gait termination, pressure and velocity change in distinct phases. [Ryckewaert and colleagues](https://pubmed.ncbi.nlm.nih.gov/24930945/) describe the sequence. Inspect braking, the transfer to the leading foot and the trailing foot’s recovery through to a supported stance. Check the actual heel and forefoot patches before and after a pivot. Contact evidence cannot measure pressure or muscle forces.

A swing can move sideways relative to the support leg. [Rankin and colleagues](https://pmc.ncbi.nlm.nih.gov/articles/PMC4064420/) measured that relationship. Project ankle and toe travel onto the course and across it using the preceding heading. Check vertical clearance separately. Keep both the signed velocity and the change of velocity through release and landing. A slip check on shared vertices alone misses an abrupt displacement when no material point is continuously loaded.

Preserve the original source-change test when a controller selects several new samples close together. Distance matching during braking can advance the Player source faster than the surrounding walk. When there is no local uninterrupted reference, record the gap and inspect the absolute displacement and the neighbouring complete steps. Never infer a passing seam from a lack of comparison samples.

## Leaving support

Review the first few steps separately from the steady walk. [Gait initiation kinetics](https://pubmed.ncbi.nlm.nih.gov/31523308/) describes the change across the first three steps. [Turning while walking](https://pubmed.ncbi.nlm.nih.gov/40366265/) reports different patterns around the hip and ankle during turns. Compare straight acceleration, a moving bend, a standing pivot, an interrupted stop and an immediate restart. Retain the unanticipated command time. Do not borrow the timing of a known departure when the command is unavailable.

Inspect both the attitude of the foot and the path of the actual sole. [A treadmill toe-trajectory study](https://ntrs.nasa.gov/citations/20070005108) found speed-dependent changes in swing clearance and the peak before heel strike. Record speed alongside clearance. The direction from ankle to toe joint can differ from the long axis of the shoe. Inspect two contact zones on each grounded shoe and check displacement across any gaps in the material track.

These references inform tests and timing. Screened angular velocities, approach gains and clearance tolerances are engineering choices for the fitted rig. Positions and sole gaps do not measure pressure, forces or muscle activation.

## Head travel and body timing

For an unoccupied level walk, inspect sideways head travel over a full stride and vertical travel over each step. Compare gaze, spine, shoulder, elbow and hand motion on the same time axis. Record stride intervals from both the left and right shoe. They overlap, so report them separately. At a change of pace, measure the actual first and last steps. A standing turn may need a change of gaze before the next footfall.

[Moore et al.](https://pubmed.ncbi.nlm.nih.gov/11710456/) describe the two rates in moderate to fast straight walking. [Hirasaki et al.](https://pubmed.ncbi.nlm.nih.gov/10442403/) report little head pitch at low speeds and compensating pitch with faster walking. [Raphan et al.](https://pubmed.ncbi.nlm.nih.gov/11710455/) distinguish straight travel from gaze into a turn. The free-walk correction responds to measured displacement in the actor's heading frame. The neck shares the adjustment with the head. An assigned gaze, reaction, occupied arm or changing heading has priority. The virtual focus distances and response limits are choices for the fitted rig. They do not estimate where a real person is looking.

A shoulder drives its arm through the clavicle. Compare its upper-arm angle and the forward travel of the elbow and wrist relative to the pelvis. Parent-relative delays can coexist with the wrist moving first in projection. Verify the sign of the delay before claiming follow-through. To check an upper-body layer on a moving base, compare identically timed samples of the two legs, including all continuously loaded material points. A matching low sole height by itself cannot rule out sliding.

### First step and restart

A slow walking pose can belong to the end of a stop. At an accelerating straight departure from rest, the fitted player checks whether the selected passage has both feet planted and a remaining stopping distance. It may replace that match with an accelerating passage from the same recording and mirror choice. The passage must show both feet down, followed by sustained support on one foot. The pose search still chooses the closest eligible sample. Keep the previous selection when no such passage exists. The ordinary gameplay entry point retains its original matching policy.

Inspect both soles during the first single support. Compare the heel and forefoot patches, the location of material contacts, the movement of the pelvis toward the stance foot and the trunk response. A single touching vertex can coincide with an early heel rise. Measure the ankle and toe motion even when a patch disappears. Repeat after a turn and try an interruption before landing. Compare both the lowest pelvis position and the time it occurs.

[Gait initiation from different stance widths](https://www.frontiersin.org/journals/human-neuroscience/articles/10.3389/fnhum.2016.00445/full) relates anticipatory knee motion to lateral transfer. [Trunk activity during gait initiation](https://journals.plos.org/plosone/article?id=10.1371/journal.pone.0008193) includes preparation before the first step. The player root supplies travel, and the bones and skinned shoe supply geometry. These signals cannot directly measure centre of mass, loading or pressure.

## Individual posture and screen attention

The pelvis, legs, cadence, ground solve and clip phase stay with the lower layer. The upper layer starts from the measured pelvis-to-neck direction in the travel frame. Spread pitch across the three spine links using the current fitted lever. Preserve motion within a step. Counteract the resulting shoulder rotation at the upper arms and let the head maintain a separate preference. Firm and relaxed carriage adjust free elbow bend while keeping the recorded swing. Explicit gaze, held props and authored gestures take precedence.

The five options are animation direction. They make no inferences about the person. The offsets below are settings on this skeleton. Fitted proportions, masks and limits affect the realized angles.

| Bearing | Trunk bias | Head pitch bias | Free elbow bias |
|---|---:|---:|---:|
| Natural | 0° | 0° | 0° |
| Upright | −0.35° | −2.65° | 0° |
| Firm | −1.25° | −4.85° | +6.5° |
| Forward | +5.90° | +1.50° | 0° |
| Relaxed | +3.15° | +3.10° | −5° |

A five-person comparison holds speed at 1.30 m/s and uses the same body, source, start time and stride phase in each pair. Compare actual trunk angle, head pitch, shoulder yaw, left and right elbow flexion, ankle displacement, both shoe meshes and the signed wrist limits. A successful upper edit must keep the original hip motion and lower-body support. Verify that the trunk continues to move over a stride. Test zero and intermediate strength before judging the full offset.

### Why check several links

- Measurements during [arm swing at different speeds](https://pubmed.ncbi.nlm.nih.gov/28958710/) and [elbow movement](https://www.sciencedirect.com/science/article/pii/S0966636223001029) motivate checking hip, shoulder, elbow and wrist together.
- [Head flexion during browsing and texting](https://pubmed.ncbi.nlm.nih.gov/31422240/) differed between tasks. [Schabrun and colleagues](https://journals.plos.org/plosone/article?id=10.1371%2Fjournal.pone.0084312) measured changes in head and thorax coordination while using a phone. [Walking speed and viewing behaviour](https://www.mdpi.com/2227-9032/11/23/3027) distinguishes neck angle, head angle, gaze and viewing distance. These measurements inform review. A rig's forward axis and a study's anatomical landmarks are different.
- The registered Text arm and fingers provide the base grip. The solve uses the actual fitted arm length and hand socket. Aim from both eye centres toward the screen after posing the hand. Check the complete hold and transitions. Geometric intersections do not demonstrate what is visible in a finished frame.
