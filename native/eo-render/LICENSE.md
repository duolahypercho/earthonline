# Licences for eo-render

Independently authored Earth Online renderer code uses the
[Apache License 2.0](../../LICENSES/Apache-2.0.txt) and the
[project notice](../../NOTICE). Other third-party code retains its own terms.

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
| `lod.wgsl` | `Engine/Shaders/Private/Nanite/NaniteCullingCommon.ush` lines 113–160 and `Engine/Shaders/Private/Nanite/NaniteClusterCulling.usf` lines 243–297 | WGSL port of perspective projected edge scales and the rigid detail threshold. Sphere bounds enclose each cluster box. Source faces have zero minimum error. Earth retains its page table, rasterizer and material pipeline. |

The permutation reference also uses `FMath::MortonCode3` from
`Engine/Source/Runtime/Core/Public/GenericPlatform/GenericPlatformMath.h`
lines 870–878.

| Upstream input | SHA-256 |
| --- | --- |
| `NaniteEncodePageAssignment.cpp` | `5eaf9515ec8da97a94880f6b7eeb16de648ffd8722a1e94cc863d47a382d0b81` |
| `GenericPlatformMath.h` | `d14d2f9d5e89e34bc0db5d7aec925ae699547ef33bd2d4e20f7d3d367ce30bbb` |
| `NaniteCullingCommon.ush` | `5b3cf6921e78cda88edcf258da5e4785f4c7067f425d407e0a1c9416cbcc718b` |
| `NaniteClusterCulling.usf` | `d9474321f8feb80e5d995004dce45ffe4ff75e030f8413dc7bbaf3b0102cc13b` |

The bundled agreement is the upstream `LICENSE.txt` at this
revision, SHA-256 `f3335b8899e7f2498fb3a632e83914f4765073acdbe580432befd52575826134`.
