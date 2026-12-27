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
