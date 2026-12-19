# Unreal Engine technology adoption

Owner decision, 2026-12-19. Earth Online will pursue ports of selected Unreal
Engine 5.9 rendering systems and use MetaHuman technology for its character
pipeline. The owner approved the use of Unreal-licensed technology and
its applicable fees and royalties. Source redistribution remains a goal.

## Licensing and provenance

The [December 10, 2026 EULA update](https://www.unrealengine.com/news/whats-changing-in-the-unreal-engine-eula-with-5-9)
permits public redistribution of engine source, including modified source.
The [Unreal Engine EULA](https://www.unrealengine.com/eula/unrealengine)
defines adaptations into other programming languages as Modified Code.
Use the [public UE 5.9 repository](https://github.com/UnrealEngine/UnrealEngine)
as the upstream source for the ports.

- Independently authored Earth Online code is Apache-2.0. Epic code and
  Rust or WGSL adaptations of it are governed by the Unreal EULA. Record
  the upstream repository, revision, file paths and modifications for
  each imported component. Preserve applicable copyright and other
  notices and identify the licence in the affected source and package
  metadata.
- Include the applicable full Unreal EULA with distributed Unreal-derived
  source. Public source distribution also grants rights in the Modified
  Code to Epic under Section 5. For any distribution that qualifies as
  an Engine Product, follow the fork disclosure and release form
  requirements in Sections 7 and 20.
- A release that includes Unreal-derived runtime code is subject to the
  EULA's product terms. Standard royalties are 5% of eligible product
  revenue after the first USD 1 million in lifetime gross revenue,
  subject to the agreement's exclusions. The personal and indie seat
  exception uses a separate USD 10 million trailing-12-month corporate
  group revenue threshold.
- [OpenRigLogic](https://github.com/EpicGames/OpenRigLogic) is MIT-licensed,
  including its DNA and RigLogic libraries. MetaHuman characters, animation,
  materials, grooms and clothing have applicable content terms of their
  own. Verify those terms for each asset and its intended distribution.
  Record them under the repository's asset provenance rules.
- Update the root code-licence description and
  [third-party notices](../THIRD_PARTY_NOTICES.md) when integrating each
  component. Handle third-party dependencies and attribution according
  to the licence that covers them.

## Current workstreams

These are the owner-approved directions for the active sessions. Checkpoint
existing work and retain its verified assets, code, tests and captures.

| Workstream | Direction | First proof |
| --- | --- | --- |
| Unique human generator (`eo-agents`, `eo-assets`, `eo-render`) | Pause additional hand-built facial anatomy and expression work. Use MetaHuman Creator for character generation and evaluate the MIT OpenRigLogic runtime in our native engine. Retain NPC simulation, existing animation contracts, outfit and character diversity, and crowd scaling. | Import and render a real MetaHuman character against the existing cast. Demonstrate face and body animation, material fidelity, and a viable crowd path. Record export and asset terms. |
| Lighting (`eo-look`, `eo-render`) | Retain the lighting inspector, physical measurements, reference scenes, and direct-light, exposure and material corrections. Redirect new GI and reflection work toward a Lumen port. | Run a working Lumen-derived GI or reflection path in the existing indoor test scene with matched captures, cost and known limitations. |
| Compute and geometry (`eo-render`, `eo-assets`) | Continue relevant cluster depth culling and visibility-buffer work. Map Nanite's hierarchy, encoded pages, residency, GPU selection, rasterization and material resolve onto the existing renderer. | Cook and render representative static geometry with actual adapted source, conservative occlusion, correct materials, matched output and measured cost. |
| Vegetation (`eo-props`, `eo-assets`, `eo-render`) | Continue species-specific models, textures and silhouettes. Evaluate Unreal's Procedural Vegetation Editor and Nanite Foliage assemblies, voxel clusters and wind skinning. Hold broad new distant LOD and impostor authoring until the pilot is measured. | A verified tree authoring and import workflow with close and distant comparisons. Coordinate the renderer portions with the Nanite workstream. |
| Parallax and height maps (`eo-assets`, `eo-render`) | Keep physically calibrated displacement/height inputs and the existing parallax path. Defer bulk GLB re-export until the geometry pilot establishes which surfaces benefit from geometric detail. | Measure representative materials using source or baked heights. |
| San Francisco rail, street CAD, vehicles and clouds | Continue the current deliverables. Coordinate tree placement and source geometry between CAD and vegetation. | Existing feature acceptance and performance checks. |

The baseline runtime is the Rust Cargo workspace and wgpu renderer. The
ports are integration changes. Keep the current scene, simulation and
fallback paths working while each port is evaluated. New rendering
features have kill switches. Use the proof sizes, visual gate and shared
engine workflows in [AGENTS.md](../AGENTS.md), with the 10 ms frame target
and recorded matched play-look comparisons. The first proofs above will
establish implementation status, visual quality and measured frame cost.

## Upstream technical sources

- [Nanite virtualized geometry](https://dev.epicgames.com/documentation/en-us/unreal-engine/nanite-virtualized-geometry-in-unreal-engine)
- [Lumen technical details](https://dev.epicgames.com/documentation/en-us/unreal-engine/lumen-technical-details-in-unreal-engine)
- [MetaHuman licensing](https://www.metahuman.com/license)
- [MetaHuman 5.8 and OpenRigLogic](https://www.metahuman.com/news/metahuman-5-8-is-now-available)
- [Procedural Vegetation Editor](https://dev.epicgames.com/documentation/en-us/unreal-engine/procedural-vegetation-editor-in-unreal-engine)
- [Nanite Foliage](https://dev.epicgames.com/documentation/en-us/unreal-engine/nanite-foliage) (experimental)
