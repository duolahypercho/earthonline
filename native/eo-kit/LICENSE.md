# eo-kit licences

Earth Online's independent building rules, renderer inputs and tests use the
[Apache License 2.0](../../LICENSES/Apache-2.0.txt) and [notice](../../NOTICE).
Data and other third-party inputs retain their respective licences.

## PCG shape grammar

Copyright Epic Games, Inc. All Rights Reserved.

[src/grammar/mod.rs](src/grammar/mod.rs) is Modified Code. Recipients may use
it only as Licensed Technology under the [complete Unreal Engine End User
License Agreement](src/grammar/LICENSE.txt) dated December 10, 2026. Include
that agreement and the notices with the source. Product terms apply to
binaries containing this code even with generation disabled.

This independently maintained fork adapts [Unreal Engine 5.9.0](https://github.com/UnrealEngine/UnrealEngine/tree/3eff67728f3af055923319b71972e86b39cc77bd)
at `3eff67728f3af055923319b71972e86b39cc77bd`. All PCG paths below are under
`Engine/Plugins/PCG/Source/PCG/`. The Core path is repository relative.

| Upstream input | SHA-256 |
| --- | --- |
| `Private/Grammar/PCGGrammarParser.cpp` | `cedf6af8a53cffab7ec8b5fd03486c246b3e9c39330fa06d15148873a60e7645` |
| `Public/Grammar/PCGGrammarParser.h` | `d18f484fb30515d1c0f25c777d2898fa5ac1ba3bb1c0996ce6ccdcba84194462` |
| `Public/Grammar/PCGGrammar.h` | `fcae3080a818443eee3ccdf53f13fc92269a16dbf6d38bd252c1ad78c88b8111` |
| `Private/Elements/Grammar/PCGSubdivisionBase.cpp` | `f58724aaf4ed9a0709c42a344df4991af6f1a10f37b79f7f0e73cb01b6e71b4c` |
| `Public/Elements/Grammar/PCGSubdivisionBase.h` | `17a6d11cc103c49d954c001b3dcaf5228678e2cea47ee0fdc702c0d471a4e507` |
| `Private/Elements/Grammar/PCGSubdivideSegment.cpp` | `27fccd38c217f444e4c067e31a368980bd85e95b6954a5cad5a542e4c1686a52` |
| `Engine/Source/Runtime/Core/Public/Math/RandomStream.h` | `1f58ef9e87a5d43e52f1eda62799517457c5b9fc3bf15dd412b31bb52c539a7b` |
| `LICENSE.txt` (repository root) | `f3335b8899e7f2498fb3a632e83914f4765073acdbe580432befd52575826134` |

The Rust parser combines BuildModules and GetTokenizedGrammar into one
recursive pass. It rejects malformed input, missing symbols, zero counts,
invalid weights and excessive expansions. Subdivide uses ordered passes over
two vectors with the original random stream, concrete repetition minima and
proportional extra scale. Segment placement returns metre intervals along
a supplied axis. Earth Online supplies the local basis, modules, building
rules, survey data and materials. No Unreal graph assets, Fab content or
City Sample meshes are included.
