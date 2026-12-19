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

On 2026-12-19 the owner prioritized Nanite, Lumen, MetaHuman NPC generation,
vegetation, planetary world streaming and City Sample PCG architecture as
active implementation workstreams. Shared-engine stability remains an
operational prerequisite.
Other feature development pauses at its current safe checkpoint until
these foundations have working, benchmarked implementations in Earth
Online. Keep the deferred branches and evidence available for resumption.

| Workstream | Direction | First proof |
| --- | --- | --- |
| Engine stability (`eo-app`, `eo-hot`, `eo-render`) | Maintain the single shared engine and coordinate live verification across the technology workstreams. Resume recovery work as needed. | Restore the accepted build and playable scene, confirm its active revision and frame presentation, and complete a shared verification run. |
| Planetary world streaming (`eo-data`, `eo-assets`, `eo-app`, `eo-render`, `eo-net`) | Implement globally addressed geospatial cells, precision-safe coordinates and regional frames, content streaming and bounded caching. Start from the existing city and the [planet-scale architecture plan](PLANET-SCALE-PLAN.md). | Exercise an actual native cell or region streaming transition with correct coordinates, continuity and measured resource cost. Preserve San Francisco's detailed content. |
| City Sample PCG and architecture (`eo-kit`, `eo-data`, `eo-assets`) | Port relevant UE 5.9 PCG geometry and shape-grammar operators into the existing native building planner. Accept real OpenStreetMap building footprints, multipolygons, parts and available metadata worldwide, with local survey and LiDAR overrides. Use locally appropriate architectural kits and deterministic inference for missing attributes. Produce building content and collision suitable for planetary cells and Nanite, preserving OSM attribution and source duties. | Generate and render buildings from varied real San Francisco footprints and at least one geographically different OSM-backed region or fixture via the same native input contract. Verify geometry, height, material, collision, deterministic output and recorded source provenance. |
| MetaHuman crowd generation (`eo-agents`, `eo-assets`, `eo-render`) | Port MetaHuman Collections and Crowds build, assembly, character variation and visualization systems directly to Earth Online, using licensed character inputs and MIT OpenRigLogic. The generation, cooking and runtime workflow must operate without Unreal Editor, Epic Launcher or an Unreal runtime. Retain NPC simulation and animation contracts. | Exercise an actual source-derived native assembly path with a varied crowd, stable appearances, animation, measured frame cost and recorded asset provenance. |
| Lighting (`eo-look`, `eo-render`) | Retain the lighting inspector, physical measurements, reference scenes, and direct-light, exposure and material corrections. Redirect new GI and reflection work toward a Lumen port. | Run a working Lumen-derived GI or reflection path in the existing indoor test scene with matched captures, cost and known limitations. |
| Compute and geometry (`eo-render`, `eo-assets`) | Continue relevant cluster depth culling and visibility-buffer work. Map Nanite's hierarchy, encoded pages, residency, GPU selection, rasterization and material resolve onto the existing renderer. | Cook and render representative static geometry with actual adapted source, conservative occlusion, correct materials, matched output and measured cost. |
| Vegetation (`eo-props`, `eo-assets`, `eo-render`) | Continue species-specific models, textures and silhouettes. Evaluate Unreal's Procedural Vegetation Editor and Nanite Foliage assemblies, voxel clusters and wind skinning. Hold broad new distant LOD and impostor authoring until the pilot is measured. | A verified tree authoring and import workflow with close and distant comparisons. Coordinate the renderer portions with the Nanite workstream. |
| Parallax and height maps (`eo-assets`, `eo-render`) | Paused. Keep the existing parallax path and pilot maps, and defer bulk GLB re-export until the foundational work resumes. | On resumption, measure representative materials using source or baked heights. |
| San Francisco rail, street CAD, vehicles and clouds | Paused. Checkpoint active deliverables, tests and captures for later continuation. | On resumption, continue the existing feature acceptance and performance checks. |

The baseline runtime is the Rust Cargo workspace and wgpu renderer. The
ports are integration changes. Keep the current scene, simulation and
fallback paths working while each port is evaluated. New rendering
features have kill switches. Use the proof sizes, visual gate and shared
engine workflows in [AGENTS.md](../AGENTS.md), with the 10 ms frame target
and recorded matched play-look comparisons. The first proofs above will
establish implementation status, visual quality and measured frame cost.

## Native implementation before optimization

Owner decision, 2026-12-19. The foundational sessions prioritize
correct, working native implementations and their shared integration
before detailed performance tuning.

1. Port the substantive source-derived functionality into Rust, WGSL
   and existing native interfaces. Planetary streaming uses native
   geospatial and content-streaming contracts. All features run directly
   through Earth Online or its standalone asset-cooking tools.
2. Exercise each feature through its normal native entry point and
   establish correctness, interoperability and a working representative
   scene or fixture. Verify the applicable tests and record the frame-cost
   and resource baselines required by the contributor guide.
3. Integrate the foundations together through their shared interfaces and
   measure the combined engine. Optimize the resulting bottlenecks using
   the measured frame, memory and streaming costs.
4. Migrate callers and retire verified redundant code as specified below.

Preserve efficient upstream algorithms and address correctness failures
or blockers that prevent a working implementation as they arise. Defer
repeated micro-optimization, isolated tuning and performance-target
chasing until the native integration is functional. The 10 ms frame
target, required benchmarks and visual gate remain production acceptance
criteria. Report functional milestones and pending performance work
explicitly.

## Integration ownership and coordination

The current implementation sessions have distinct responsibilities.
Use each worktree's existing native fixtures to verify contracts before
combining changes in the shared game. Retain earlier work at its checkpoint
and keep unrelated experiments outside the foundation's integration diff.

| Workstream | Owns the shared contract | Handoff |
| --- | --- | --- |
| Nanite (`codex/nanite-port`) | Geometry cook and cluster hierarchy, geometry pages and GPU residency/selection, visibility and rasterization, stable object/material IDs. | Supply the input vertex/index/material contract, rigid assembly adapters and culling bounds to vegetation; supply the surface/depth/normal contract to Lumen. |
| Lumen (`codex/lighting-inspector`) | Indirect lighting, probes, tracing, surface cache, GI and reflection integration. | Consume the existing and Nanite geometry representations through the shared material and tracing interfaces. Specify normal, depth, material and motion inputs, and check vegetation/character shading in its lighting fixtures. |
| MetaHuman (`codex/open-human-generator`) | Native MetaHuman Collections and Crowds generation, licensed character import/cook, rig and facial animation, identity/outfit variation, crowd feed and skinned character rendering. | Provide the agent pose, skinned mesh, material and bounds contracts to the lighting and geometry workstreams. Retain existing simulation and avatar contracts. |
| Vegetation (`codex/vegetation-high`) | Verified plant source assets, instanced assembly parts, wind skinning, vegetation-specific bounds and Nanite Foliage integration. | Use Nanite's shared geometry page and selection interfaces for the rigid pilot; coordinate foliage voxelization and deformation requirements with its generic renderer owner. Supply vegetation material and normal requirements to Lumen. |
| Planetary streaming (`codex/planetary-world-streaming`) | WGS84/ECEF and local frames, region and cell identity, world-tile selection, CPU/content cache and scene streaming. | Provide anchored cell transforms, stable resource IDs, object lifecycle and local bounds. Hand off resident scene geometry to Nanite and the shared renderer. Reuse the other workstreams' character and vegetation asset interfaces for streamed regions. |
| City Sample PCG architecture (`codex/city-sample-pcg-port`) | Building generation from footprints, surveys and regional shape grammars, native modular geometry, materials, collision and stable building IDs. | Use planetary regional packaging and local transforms, provide Nanite-compatible mesh/object/material ranges and bounds, and preserve Lumen surface and trace registration. Reuse existing `eo-kit` functionality and verified assets. |

Planetary tiles control which geographically anchored objects and terrain
are available to the scene; Nanite controls which detail pages those
objects use on the GPU. Lumen consumes both the current and virtualized
geometry paths through a common surface and tracing contract. This keeps
scene residency, geometry residency and illumination responsibility clear.

The sessions share application composition, launch switches, renderer
registration, material definitions and benchmark entry points. Coordinate
changes to those interfaces, including `eo-render/Cargo.toml` and its
licence notices, so integration preserves every component's switches,
provenance and fallback. Report the relevant diff, upstream revision and
test or capture with each interface handoff. The foundation workstream
that owns a contract reviews changes to that contract before combined
verification. Keep the shared engine supervisor as the single integration
and live-capture path.

## Retiring superseded implementations

Owner decision, 2026-12-19. Each workstream removes its redundant legacy
implementation as soon as its replacement is verified. This migration is
part of the workstream's deliverable and proceeds independently of the
other foundations.

1. Identify the existing behavior, supported callers, data and asset
   formats, platform and quality configurations, and feature switches
   that the replacement covers. Preserve a usable baseline for comparison.
2. Verify the replacement through its normal native entry points using
   the applicable build, focused tests, visual comparisons and frame-cost
   checks from [AGENTS.md](../AGENTS.md). Include compatibility with
   existing saved data or cached assets wherever applicable.
3. Migrate the affected callers and shared interfaces to the verified
   replacement. Reuse shared functionality and preserve the remaining
   behavior, including fallback paths for still-supported cases.
4. Delete the now-unused legacy code, duplicate helpers, configuration
   and obsolete implementation references in the same reviewable
   subsystem change. Repeat the affected checks on the resulting code;
   retain the relevant before/after evidence and source provenance.

Remove only behavior that the replacement actually covers. Where another
workstream still relies on a shared implementation, coordinate its
migration first. Existing test thresholds, quality gates and required
kill-switch contracts follow the contributor guide.

## Deferred visual acceptance goals

The previous current priorities resume after the foundation work reaches
its first verified milestones. Preserve the existing progress and review
requirements for these goals.

- Review the wave 2 stone facade grid (`--landmark-trim`), Mount Sutro
  trees (`--grove-trees`), trolley wire dimensions (`--wire-gauge`,
  `--wire-junctions`), lake-bank ferns and ivy (`--fern-pinnae`,
  `--ivy-albedo`, `--verge-bark`), and Valencia street tree placement
  (`--tree-walk-room`, `--inventory-trees`, `--arbor-fit`).
  [PR #123](https://github.com/duolahypercho/earthonline/pull/123)
- Eliminate repetitive, bright lawns at Alamo Square and Golden Gate Park.
- Retain the volumetric silhouette of shrubs and hedges at Polo Fields
  and Twin Peaks.
- Make roofs and windows readable from Twin Peaks over the city.
- Make young street tree crowns at Alamo Square and Market Street read
  as coherent trees.

## Upstream technical sources

- [Nanite virtualized geometry](https://dev.epicgames.com/documentation/en-us/unreal-engine/nanite-virtualized-geometry-in-unreal-engine)
- [Lumen technical details](https://dev.epicgames.com/documentation/en-us/unreal-engine/lumen-technical-details-in-unreal-engine)
- [MetaHuman licensing](https://www.metahuman.com/license)
- [MetaHuman 5.8 and OpenRigLogic](https://www.metahuman.com/news/metahuman-5-8-is-now-available)
- [Procedural Vegetation Editor](https://dev.epicgames.com/documentation/en-us/unreal-engine/procedural-vegetation-editor-in-unreal-engine)
- [Nanite Foliage](https://dev.epicgames.com/documentation/en-us/unreal-engine/nanite-foliage) (experimental)
- [City Sample PCG](https://dev.epicgames.com/documentation/unreal-engine/city-sample-pcg-for-unreal-engine)
- [PCG Shape Grammar](https://dev.epicgames.com/documentation/en-us/unreal-engine/using-shape-grammar-with-pcg-in-unreal-engine)
