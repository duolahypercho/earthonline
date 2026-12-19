# Now

What is being worked on, at most five items. The owner edits this page. An
item is done when the owner plays the build and says keep; then it leaves the
page. [VISION.md](VISION.md) describes the longer-term goals.

The owner approved foundational implementation priorities on 2026-12-19,
including dedicated planetary streaming and City Sample PCG architecture
workstreams within the world-building priority.
Shared-engine stability is an operational prerequisite. Other feature work
is checkpointed and paused while these systems reach working, benchmarked
implementations. See the
[Unreal technology adoption](Docs/UNREAL-TECHNOLOGY-ADOPTION.md) workstreams
for licensing, first proofs and deferred visual acceptance goals.

| # | Problem you can see | Where to look | Branch or PR | Done when |
| --- | --- | --- | --- | --- |
| 1 | Earth Online's detailed world is limited to one city | [Planet-scale coordinates and streaming](Docs/PLANET-SCALE-PLAN.md) and native City Sample PCG building generation | `codex/planetary-world-streaming`, `codex/city-sample-pcg-port` | Native geospatial streaming crosses cell or region boundaries, preserves the existing city and supports correctly generated architectural geometry |
| 2 | High-detail city geometry is constrained by the existing rendering path | Nanite static-geometry pilot | - | Actual ported geometry works in the native engine with matched output and measured frame cost |
| 3 | Indirect lighting and reflections limit realistic indoor and outdoor scenes | Lumen indoor test scene and lighting inspector | - | Lumen-derived illumination or reflections work in the native engine with matched captures and measured frame cost |
| 4 | People need unique, believable appearance and scalable animation | MetaHuman character and NPC crowd pilot | - | Imported character renders and animates in Earth Online with an exercised crowd path and measured frame cost |
| 5 | Tree crowns and distant vegetation lose geometry and volume | Nanite Foliage and the native vegetation pilot | - | A detailed tree imports and renders at near and far distances with matched captures and measured frame cost |
