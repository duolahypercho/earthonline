# What transfers from MetaHuman and Humanoid

Earth Online cooks private geometry to its own mesh format and samples a shared 55-joint motion library. Two different comparisons help keep that boundary testable.

## Facial evaluation

The installed Creator version is 5.9. The corresponding [OpenRigLogic branch](https://github.com/EpicGames/OpenRigLogic/tree/d3d329bbd6992ac38adc1c1b24203ceb998f75c0) provides a reference evaluator for offline measurements. The [older calibration toolkit](https://github.com/EpicGames/MetaHuman-DNA-Calibration/blob/8297ff1bd6f1692a6e221aa8395a66486e5a53c9/README.md) documents earlier assets. Neither library ships with the game.

* **Geometry.** A polygon corner has separate position, texture and normal indices. Several corners can share a position. Join the skinning by position while preserving each corner’s shading data. The [geometry interface](https://github.com/EpicGames/MetaHuman-DNA-Calibration/blob/8297ff1bd6f1692a6e221aa8395a66486e5a53c9/dnacalib/DNACalib/include/dna/layers/GeometryReader.h) describes these independent streams. The private FBX transfer also resolves the normal lookup for each polygon corner. Assigning those normals by array position had reversed an entire region of skin shading.
* **Evaluation.** Raw controls feed learned, radial-basis and pose-space responses before Epic evaluates joint changes, shape weights and animated material maps. Each output depends on detail level. See the [evaluation order](https://github.com/EpicGames/OpenRigLogic/blob/d3d329bbd6992ac38adc1c1b24203ceb998f75c0/src/riglogic/riglogic/RigLogicImpl.cpp) and [configuration](https://github.com/EpicGames/OpenRigLogic/blob/d3d329bbd6992ac38adc1c1b24203ceb998f75c0/include/riglogic/riglogic/Configuration.h). The local face has 263 raw controls, 545 pose-space correctives, 82 animated maps and no authored vertex blend channels. The native sparse vertex changes represent sampled motion. They cannot establish that an actor has an individually solved facial rig.
* **Reduction.** Epic’s [lower-detail mesh calibration](https://github.com/EpicGames/MetaHuman-DNA-Calibration/blob/8297ff1bd6f1692a6e221aa8395a66486e5a53c9/dnacalib/DNACalib/src/dnacalib/commands/CalculateMeshLowerLODsCommand.cpp) relates surfaces in texture space. The independent [CPU check](surface.rs) works in the opposite direction. It samples the reduced face at full-resolution corners and measures retained motion through half and full blinks, jaw opening, an open smile, a closed smile and a rounded vowel. It reports uncovered samples. A close match in neutral can still open a gap at a moving eyelid.

### Private reference run

The standalone 5.9 library and the installed 5.9 authoring library read identical private files. Each received the same stream of controls. Both used SSE, full float precision, Euler joint output and one instance per detail level. The check compared every finite joint, shape and animated-map output in order. With default settings the two builds had selected different precision, changing three of the 263 counts of affected joint components at a threshold of 0.00001. Matching the settings removed the discrepancy.

| Input | Test vectors per level | Levels | Output per vector | Comparison |
| --- | ---: | ---: | --- | --- |
| Local face archetype | 289 | 8 | 7,830 joint values and 82 map weights | Byte-identical |
| Feminine Creator body study | 266 | 4 | 3,078 joint values | Byte-identical |
| Masculine Creator body study | 266 | 4 | 3,078 joint values | Byte-identical |

The facial sweep used neutral, every individual raw control, and five combinations at quarter, half, three-quarter, full and released strength. The combinations paired both blinks, both smile corners, both blinks with inner squint, the four funnel controls, and both smile corners with the jaw. The body sweep used 44 unit quaternions. Starting with identity, it rotated one joint at a time through ±0.36 radians around each local axis and finished at rest. Independent scalar pulses are invalid inputs for such rotations.

This establishes agreement between two reference evaluators. It does not prove equivalence of a 55-joint approximation, visual quality, permission to redistribute art, or the existence of independent expression rigs for the two studies. The private inputs, reference outputs and build products stay outside Git.

## Humanoid motion

Here “Humanoid” refers to the [VRM humanoid pose specification](https://github.com/vrm-c/vrm-specification/blob/94e82dd346fa6cf0337c4421728640e5252dd38e/specification/VRMC_vrm_animation-1.0/how_to_transform_human_pose.md), [UniVRM’s pose transfer](https://github.com/vrm-c/UniVRM/blob/0c9d3359e661af860938ec250eec79a0ac92df46/Packages/VRM10/Runtime/ControlRig/Vrm10Retarget.cs) and a second [humanoid retargeter’s foot-plant solver](https://github.com/zeljkovranjes/humanoid-retargeter/blob/96e028eca94b70178cb0b8626fe3eb531b838c5e/Code/HumanoidRetargeter/Core/Cleanup/FootPlant.cs). These references address different parts of motion transfer. None supplies Earth Online character geometry.

* **Rest axes.** A source wrist rotation has meaning relative to its resting palm. Test all three axes after removing the target’s calibrated rest rotation. The [native check](../../native/eo-agents/src/pose_pool/actor_retarget.rs) composes asymmetric shoulder, forearm, wrist, finger, spine, gaze and ankle rotations. It tests the constrained legs by their endpoints and checks every bone length.
* **Travel.** UniVRM scales hip motion between rest heights. In Earth Online the simulation owns travel in metres. The test preserves world displacement and checks the measured ankle offsets and toe levers. Independently scaling the world trajectory in the pose code would separate a walker from its simulation position.
* **Contact.** Ground proximity alone can mistake a low passing foot for a planted one. The game has measured soles and the terrain under each foot. It can use those together with relative motion, retain a stance anchor and release a swinging foot without lengthening the leg. Test on bends, slopes and a stop followed by a restart. Rigidly attached props and seated poses have their own targets.

The bind-only rotation test runs without private art. The optional `installed_authored_body_studies_keep_measured_contact` test reads the two measured pivot sets through `EO_METAHUMAN_REST_STUDIES`. The shoe-surface tests in [fit/tests.rs](../../native/eo-agents/src/library/metahuman/fit/tests.rs) use the actual indexed footwear and the final pose rows.

## Live expression simplification

The native sandbox tested the installed reference, a Creator female study with the lob and a Creator male study with the source hairstyle. Both studies reuse corrected motion and the skin maps of the reference. The figures below compare each head with its own full mesh. They measure errors before joint animation. Each value in millimetres is the mean of the three separate 95th percentiles. Retest different source heads before treating the figures as population estimates.

| Measurement | Previous live mesh | With face boundaries and eyelid travel |
| --- | ---: | ---: |
| Triangles, excluding the separate eye overlay | 38,633–38,634 | 38,633–38,634 |
| Indexed face samples outside the reduced chart, total | 189 | 0 |
| Neutral position | 1.567 | 1.536 |
| Half blink | 0.259 | 0.222 |
| Blink | 0.511 | 0.420 |
| Jaw open | 0.875 | 0.810 |
| Smile with jaw open | 0.974 | 0.898 |
| Smile | 1.147 | 1.042 |
| Rounded vowel | 1.136 | 1.027 |

The reducer keeps open face fans and vertices that travel more than 3.5 mm under a full blink. It uses the head texture chart at twice the atlas weight in the simplification metric. This moves some of the existing triangle budget to the face. It adds no runtime vertex channels. A trial with twelve extra expression attributes also improved several poses, but generally consumed more temporary memory. Protecting every vertex that moved 1 mm sharpened the blink further at a cost to the neutral face and the jaw.

All six motion errors improved on each head. The reference alone had higher neutral error, from 1.549 to 1.566 mm at the 95th percentile. Its maximum went from 10.137 to 11.453 mm. The worst neutral error over the set fell from 12.936 to 11.584 mm. The measurements do not rule out visible local defects. The [sandbox recipe](README.md) describes how to compute them on private assets.
