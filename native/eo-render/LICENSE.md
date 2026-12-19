# Licences for eo-render

Independently authored Earth Online renderer code uses the
[Apache License 2.0](../../LICENSES/Apache-2.0.txt) and the
[project notice](../../NOTICE). Other third-party code retains its own terms.

## MetaHuman materials

The [collection shader](src/people_hero_collection.wgsl) and the material
adaptations listed in the [source inventory](../../THIRD_PARTY_NOTICES.md#metahuman-collection-materials)
contain Modified Code from Unreal Engine 5.9.0-release, revision
`3eff67728f3af055923319b71972e86b39cc77bd`. Copyright Epic Games, Inc.
All Rights Reserved. Recipients may use that code only as Licensed Technology
under the [Unreal Engine EULA](../eo-agents/LICENSES/UnrealEngine-5.9.txt)
dated December 10, 2026. Keep the agreement with source distributions.
The optional character files retain their own source terms.

## Rigid vegetation assembly

The [assembly source directory](src/rigid_vegetation/assembly/) contains
Modified Code adapted from Unreal Engine 5.9.0, revision
`3eff67728f3af055923319b71972e86b39cc77bd`. Copyright Epic Games, Inc.
All Rights Reserved. Recipients may use this code only as Licensed Technology
under the [Unreal Engine EULA](src/rigid_vegetation/assembly/LICENSE.md)
dated December 10, 2026. Include that agreement with the source.
The [source inventory](src/rigid_vegetation/assembly/UPSTREAM.json) lists
the transform, skinning, voxel and wind adaptations and pinned input digests.
The Jacobi solver in the voxel sampler includes Imath code under the
[BSD 3-Clause licence](src/rigid_vegetation/assembly/IMATH-NOTICE.txt).
Retain the Imath notice with source and binary distributions.

## Nanite

The [Nanite source directory](src/cluster_geometry/nanite_pages/) contains
Modified Code. Recipients may use this code only as Licensed Technology
under the [Unreal Engine End User License Agreement](src/cluster_geometry/nanite_pages/LICENSE.txt)
dated December 10, 2026. Include the complete agreement and notices with
the source. The product terms apply to binaries containing this code even
when the feature is switched off.

Copyright Epic Games, Inc. All Rights Reserved.

This independently maintained fork uses the [5.9.0-release revision](https://github.com/UnrealEngine/UnrealEngine/tree/3eff67728f3af055923319b71972e86b39cc77bd)
`3eff67728f3af055923319b71972e86b39cc77bd`. The paths below are relative
to the upstream repository.

| Modified files in the Nanite directory | Upstream file and lines | Adaptation |
| --- | --- | --- |
| `mod.rs`, `tests.rs` | `Engine/Source/Developer/NaniteBuilder/Private/Encode/NaniteEncodePageAssignment.cpp` lines 15–72 and 92–231 | Rust port of group permutation and checked page admission for one static batch. Earth uses group box centres, stable ID ties, whole sibling packets, pinned roots, and 16 KiB slots of source offsets and index triples. |
| `lod.wgsl` | `Engine/Shaders/Private/Nanite/NaniteCullingCommon.ush` lines 113–160 and `Engine/Shaders/Private/Nanite/NaniteClusterCulling.usf` lines 243–297 | WGSL port of perspective projected edge scales and the rigid detail threshold. Sphere bounds enclose each cluster box. Source faces have zero minimum error. Earth keeps the shared source geometry and material table. |
| `reduction.rs` | `Engine/Source/Developer/NaniteBuilder/Private/{ClusterDAG.cpp,Cluster.h,Cluster.cpp}` and Core sphere helpers | Rigid group size, retry targets, split acceptance, external edge accounting and error propagation. |
| `positions.rs`, `positions.wgsl` | `Engine/Source/Developer/NaniteBuilder/Private/Encode/NaniteEncode.cpp`, `Engine/Shaders/Private/Nanite/{NaniteTranscode.usf,NaniteDataDecode.ush}` | Uniform position grid with precision specified in metres. |
| `triangles.rs`, `triangles.wgsl` | `Engine/Source/Developer/NaniteBuilder/Private/Encode/{NaniteEncodeConstrain.cpp,NaniteEncodeGeometryData.cpp}`, `Engine/Shaders/Private/Nanite/{NaniteTranscode.usf,NaniteDataDecode.ush}` | FIFO constraint and runtime triangle bitstream with a reversible Earth corner remap. |
| `bvh.rs`, `bvh.wgsl` | `Engine/Source/Developer/NaniteBuilder/Private/Encode/NaniteEncodeHierarchy.cpp`, `Engine/Shaders/Private/Nanite/NaniteDataDecode.ush` | Four-way BVH construction, bounding spheres, half precision error bounds and packed rigid node layout. Math sources are identified in `bvh.rs`. |
| `traverse.wgsl` | `Engine/Shaders/Private/Nanite/{NaniteHierarchyTraversal.ush,NaniteHierarchyTraversalCommon.ush,NaniteClusterCulling.usf}` | Camera traversal over alternating node queues and visible cluster candidates. |
| `streaming.rs`, `streaming.wgsl` | `Engine/Source/Runtime/Engine/Private/Rendering/NaniteStreamingManager.cpp`, `Engine/Shaders/Private/Nanite/NaniteStreaming.ush`, `Engine/Source/Runtime/Renderer/Private/DeferredShadingRenderer.cpp` | Direct range keys, camera priorities, dependency closure and eviction for in-memory packets. |
| `endpoint.rs` | `Engine/Source/Developer/NaniteBuilder/Private/Cluster.cpp` and `Engine/Source/Runtime/Core/Public/Math/UnrealMathUtility.h` | Packet scale and appearance weights. The fixed-endpoint projection uses independently written Earth math. |
| `materials.rs`, `materials.wgsl` | `Engine/Source/Developer/NaniteBuilder/Private/{Cluster.cpp,Encode/NaniteEncodeMaterial.cpp,Encode/NaniteEncode.cpp}`, `Engine/Shaders/Private/Nanite/{NaniteDataDecode.ush,NaniteAttributeDecode.ush}` | Local triangle material ranges and compressed lookup. |
| `brick_raster.rs`, `brick_raster.wgsl` | `Engine/Shaders/Private/Nanite/{Voxel/Voxel.ush,NaniteRasterizer.usf,NaniteDataDecode.ush}` | Ray intersection and cell traversal for a decoded voxel brick. |
| `visibility.rs`, `visibility.wgsl`, `hardware.wgsl`, `resolve.wgsl` | `Engine/Shaders/Private/Nanite/{NaniteDataDecode.ush,NaniteRasterizer.usf,NaniteRasterizationCommon.ush,NaniteWritePixel.ush,NaniteExportGBuffer.usf}` and platform/renderer files listed in the adaptations | Opaque hardware visibility, reversed depth ordering and export to scene and material IDs. |

Shared definitions come from `Engine/Shaders/Shared/NaniteDefinitions.h`
and `Engine/Source/Runtime/Engine/Public/Rendering/NaniteResources.h`.
The reduction, position, triangle, material, brick and visibility adaptations include file digests
alongside their source references. The permutation reference also uses `FMath::MortonCode3` from
`Engine/Source/Runtime/Core/Public/GenericPlatform/GenericPlatformMath.h`
lines 870–878.

| Upstream input | SHA-256 |
| --- | --- |
| `NaniteEncodePageAssignment.cpp` | `5eaf9515ec8da97a94880f6b7eeb16de648ffd8722a1e94cc863d47a382d0b81` |
| `GenericPlatformMath.h` | `d14d2f9d5e89e34bc0db5d7aec925ae699547ef33bd2d4e20f7d3d367ce30bbb` |
| `NaniteCullingCommon.ush` | `5b3cf6921e78cda88edcf258da5e4785f4c7067f425d407e0a1c9416cbcc718b` |
| `NaniteClusterCulling.usf` | `d9474321f8feb80e5d995004dce45ffe4ff75e030f8413dc7bbaf3b0102cc13b` |
| `NaniteEncodeHierarchy.cpp` | `e552a7763dcb5e07a7eb5f85e7f3dbd499a04711684ca417edee9159b43b1100` |
| `NaniteResources.h` | `e3fb99c0eb26cd29de7433ce770010e7ae1bbfbab18183f0256fb5e2e768d8fb` |
| `NaniteDefinitions.h` | `b091c91a2e0012d019e230b52b825ebe0dfca24c1cb07029c27246b53e1811df` |
| `NaniteDataDecode.ush` | `c28e91a0d79ea0e57d72da67f90bcec709787aff16e7233347dda9b5fb27abff` |
| `Sphere.cpp` | `0c59d259082cf30e1d967bfbfc71858ecf5b6fde0a2b3cdc5b3e8bfa34673b0f` |
| `Bounds.h` | `c796717476f9d3f238860ac465348faedee3421f2db4ddf04a111bb30b9685ef` |
| `Float16.h` | `176f2df205d0334cb39f2a348c13f8236c62fa8cd8940f734fd6d0b5b221fb94` |
| `Sphere.h` | `8fcae05f11b9e764a48d04dbdd48fa0a602f4d98bd4abff6be2af49924dda927` |
| `UnrealMathUtility.h` | `78cbc90888fe6d753ffd8ada4ec29d967aceaf020613e6124f31f8e7650a5a73` |
| `NaniteHierarchyTraversal.ush` | `7a4c08b9beb1f3be4bc6fda8d9f98687f0f5e2e8bc83fc5d28da3da127d2a6e5` |
| `NaniteHierarchyTraversalCommon.ush` | `a24bfb735a404b0602fe569719bdd0ab7d6ad5c0f7dbf28c4666e4874cef93b2` |
| `NaniteStreamingManager.cpp` | `61b86fc8e32610a2c1629935ef9a7bdc6f12b238840cb5a573c4b24d08858063` |
| `NaniteStreaming.ush` | `152771c71c4b79f3f3a17a45c100085bd3391e61400048caca38397f4c1d1442` |
| `DeferredShadingRenderer.cpp` | `2090e6a231632274d9b731c00f4b8ccd8af9b3a46fc3314d5b8a9854cb604bd7` |

The bundled agreement is the upstream `LICENSE.txt` at this
revision, SHA-256 `f3335b8899e7f2498fb3a632e83914f4765073acdbe580432befd52575826134`.

## Lumen

The [Lumen directory](src/lumen/) contains Modified Code adapted from Unreal
Engine 5.9.0-release, revision `3eff67728f3af055923319b71972e86b39cc77bd`.
Copyright Epic Games, Inc. All Rights Reserved. Thirteen WGSL and two Rust
modules are governed by the [complete Unreal Engine EULA](src/lumen/LICENSE.txt).
The [upstream and modification map](src/lumen/UPSTREAM.json) identifies the
15 adaptations, 109 pinned upstream inputs, precise source paths, line ranges,
SHA-256 digests and integration contracts. Independently authored Earth Online
code retains the Apache License 2.0.

The equal-area direction mapping in `src/lumen/probe_trace.wgsl` attributes
Clarberg (2008), *Fast Equal-Area Mapping of the (Hemi)Sphere using SIMD*.
