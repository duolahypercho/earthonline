# wgpu-hal 30.0.2, modified for Earth Online

This folder is a copy of the `wgpu-hal` crate, version 30.0.2, from the wgpu
project (<https://github.com/gfx-rs/wgpu>), published on crates.io. The
workspace uses it in place of the crates.io release through
`[patch.crates-io]` in `native/Cargo.toml`.

- Source: crates.io `wgpu-hal-30.0.2.crate`, SHA-256
  `a57452fe453658e141aafdb09de1028afa498805fab518238ddf372a518813ff`
  (the checksum `native/Cargo.lock` recorded for the release before the patch).
- Licence: MIT OR Apache-2.0, as upstream. The texts are in
  [LICENSE.MIT](LICENSE.MIT) and [LICENSE.APACHE](LICENSE.APACHE).
- Copyright: the wgpu developers.

## What was changed

The Metal backend changes include shader compile options so that
one shader module can be compiled in Metal's relaxed math mode instead of
Apple's default, fast math (below), pipelines built on worker threads, and
(off unless asked for) unchanged pipelines kept for the resident lab (the next
sections). First, the math mode:

- `src/metal/mod.rs`: `ShaderModule` has a `relaxed_math` field, and the
  constant `RELAXED_MATH_LABEL_MARK` (`"[relaxed-math]"`) is added.
- `src/metal/device.rs`: `create_shader_module` sets `relaxed_math` when the
  module's label contains that mark; `load_shader` then sets
  `MTLMathMode::Relaxed` with `MTLMathFloatingPointFunctions::Fast` for that
  module (macOS 15, iOS 18, tvOS 18, visionOS 2 and later; before them, where
  the math mode does not exist, `setFastMathEnabled(false)`). Every other
  module is compiled exactly as upstream compiles it.

Each changed place carries an "Earth Online change" comment. Not functional:
`src/vulkan/descriptor.rs` was converted from CRLF to LF line endings (the
repository's text files are LF), and the registry's `.cargo-ok` marker file was
not copied.

## Early fragment tests for marked modules

A Metal fragment function that writes a buffer or a texture runs for every
fragment, the ones the depth test will reject included, unless it declares
`[[early_fragment_tests]]`. naga's MSL writer has no way to emit it
(`@early_depth_test` has no effect on Metal).

- `src/metal/mod.rs`: `ShaderModule` has an `early_tests` field, and the
  constant `EARLY_TESTS_LABEL_MARK` (`"[early-tests]"`) is added.
- `src/metal/device.rs`: `create_shader_module` sets `early_tests` when the
  module's label contains that mark. `load_shader` takes `read_only_depth`
  (the pipeline writes no depth or stencil) and, for a marked module's fragment
  stage in such a pipeline, passes naga's MSL through `early_tests::mark`
  before the library is made (so the kept libraries key on the marked text).
- `src/metal/early_tests.rs` (new): puts the attribute before the `fragment`
  function, unless that function writes `frag_depth`, and counts them
  (`early_tests_marked`, for tests).

A pipeline that writes depth or stencil is left alone whatever its module says:
with early tests the write happens before the shader, so a `discard` would not
take it back. A marked pipeline's colour is the unmarked one's: a fragment that
fails the test could never write it. What differs is what the rejected
fragments did besides colour, their buffer and texture writes. Occlusion
queries would also count fragments the shader later discards.

The renderer marks blended glass and the cut-out leaves' shading after their
depth prepass (eo-render `early_tests.rs`). Test: `cargo test --release -p
eo-render --lib early_tests`.

## The layer a triangle is drawn into

Metal draws a triangle into the layer its vertex function names
(`[[render_target_array_index]]`). naga has no such output, only the view index of
multiview, which repeats every triangle in every layer. An M5 Ultra shades the
fragments of one 32 x 32 tile a few groups at a time, so a lot of work on few pixels
is slow while most of the GPU waits. Spread over the same tiles of several layers it
runs two to three times as fast, with every fragment's bits the same (a shifted
viewport is not exact).

- `src/metal/layer_output.rs` (new), `src/metal/mod.rs`: in a module whose label
  contains `LAYER_OUTPUT_LABEL_MARK` (`"[layer-at-15]"`), a vertex output
  `@location(15) @interpolate(flat)` of type `u32` becomes the layer.
- `src/metal/device.rs`: `load_shader` edits the MSL, a pipeline of such a module
  names its input topology (Metal asks for it), and a view knows its layers.
- `src/metal/command.rs`: a pass that attaches several layers without a multiview
  mask tells Metal how many.

wgpu-core allows such a pass with `Features::MULTIVIEW`, up to
`max_multiview_view_count` layers (8 on an M5 Ultra). `--strand-spread` (eo-render
`people_strands/stacks.rs`) is the only user. Test: `cargo test --release -p
eo-render --lib layer_output`.

## Small tiles for marked passes

Metal draws a pass in tiles of 32 x 32 pixels unless it asks for smaller ones, and one
GPU core takes a tile. A pass whose work falls on few tiles therefore leaves most cores
idle. Tiles of 16 x 16 share that work over four times as many. The order of a pixel's
fragments and every result stay the same. A pass that covers the whole screen gains
nothing: it has tiles enough, and each costs a little.

- `src/metal/mod.rs`: `SMALL_TILES_LABEL_MARK` (`"[small-tiles]"`), looked for in a
  render pass's label, and `small_tile_passes`, which counts such passes for tests.
- `src/metal/command.rs`: `begin_render_pass` sets the tile size, on GPUs that draw in
  tiles.

`--small-tiles` (eo-render `small_tiles.rs`) marks its passes. Test: `cargo test --release
-p eo-render --lib small_tiles`.

## Optional frame timing

`src/metal/frame_timing.rs` and the hooks in `src/metal/mod.rs` retain the
current render thread's submitted command buffers during a profiling scope.
The caller reads the GPU start and end times after completion, then releases
the handles. Presentation has its own buffer. The `objc2-core-foundation`
feature on the existing `objc2-metal` dependency exposes those timestamp
accessors. The observer inserts no GPU commands, waits or completion handlers.

With `EO_LAB_CITY_PROBE=vt`, `vt-null`, `vt-split`, `vt-partial` or `vt-abba`, `src/metal/device.rs` logs the declared and
actual resource access for the city G-buffer fragment's virtual texture
binding, plus the presence of a Metal const qualifier, atomics and explicit
early fragment tests. The split trial also counts material lookup, derivative,
lighting, ownership and discard symbols and reports the fragment result type.
The diagnostic observes the emitted MSL without
changing the shader or the compile options.

## Why

With fast math, Apple's shader compiler miscompiles the agents' draw shader
(`eo-render` `agents_draw.wgsl` with `look_light.wgsl`) when the cinematic
look, `--grime`, `--ambient-volume`, lamp or headlight shadows, `--far-shadows`
and `--cascade-blend` are all compiled in: the sun colour the car paint's
clearcoat reads comes out with too little red, and the clearcoat's sharp lobe
turns it into saturated cyan speckles (about 500 pixels a frame on the
kit-street camera). Changes to the source that leave its arithmetic alone move
or remove the speckles, and with IEEE arithmetic no NaN or infinity occurs on
the shader's lighting path, so the fault lies in the compiler's fast-math code
generation rather than in a line of the shader.

Measured on an Apple M-series Mac (macOS 27.2), same camera and switches, the
mode set for that one module only: fast math 570 cyan pixels; relaxed, safe,
fast math off, and fast math with precise functions all 0. Frame time at the
`high` tier against fast math (kit_street, street_walk, drive; two interleaved
rounds on a busy machine): relaxed -0.13 to -0.08 ms, fast math with precise
functions +0.25 to +0.52 ms, safe +0.38 to +0.73 ms, fast math off +0.83 to
+1.52 ms. Relaxed is the fast mode without its assumption that there is no NaN
or infinity, at no measurable cost. Turning fast math off for every shader is
not an option: Apple's compiler then fails on the far city's draw shader
(`hlod-draw`). wgpu has no option for the math mode, hence the patch.

The renderer marks the agents' draw module only when the cinematic look is
compiled in (`eo-render/src/agents.rs`, `draw_module_label`); without it the
module compiles as before. `eo-app --no-agents-relaxed-math` drops the mark.

## Pipelines built on worker threads

Upstream builds a render or compute pipeline on the thread that creates it:
naga writes its MSL, then `newLibraryWithSource` and
`newRenderPipelineStateWithDescriptor` (or the compute one) wait on Apple's
out-of-process shader compiler. The renderer makes about 200 pipelines at
start-up, one after another, so when they miss the system's shader cache (a new
build, or other builds' shaders pushed ours out of it) the start waits for every
compile in turn: 139 s of `startup: gpu: renderer` in a play-look launch on
2026-12-09, with eo-app idle. The compiler takes many requests at once.

- `src/metal/pipeline_threads.rs` (new): inside `defer_pipelines(f)`, with
  `set_pipeline_threads(n)` above zero, a pipeline the calling thread creates
  returns at once and one of `n` worker threads builds it, with the same code
  and a copy of the same descriptor. `defer_pipelines` returns when every
  pipeline created in it is built (the calling thread builds any no worker has
  started), and panics with Metal's message if one failed. Outside the scope,
  or with no threads, nothing changes. `set_pipeline_observer` reports each
  build's time.
  `defer_pipelines_detached(f)` returns without the wait, with the builds still
  running (`PendingPipelines`): the shared engine compiles an A/B job's shaders
  with it while the game goes on.
- `src/metal/mod.rs`: `RenderPipeline` and `ComputePipeline` hold a handle to
  the built pipeline (`BuiltRenderPipeline`, `BuiltComputePipeline`, upstream's
  structs renamed) and deref to it, so the command encoders read them as
  before. `ShaderModule`'s source is shared (`Arc`), and `PipelineLayout` is
  `Clone`, so a worker's copy of a descriptor holds what it names.
- `src/metal/device.rs`: inside the scope, `create_render_pipeline` and
  `create_compute_pipeline` first copy the descriptor and hand a worker a call
  of the same method on the copy. Below that, upstream's body is unchanged but
  for a timer around it (for the observer) and the handle its result is put
  in; a worker and every call outside the scope run it. The shader module's
  source is read through its `Arc`.

The pipeline Metal builds is the one upstream builds from the same descriptor,
so pictures are unchanged. Inside the scope a failed build is not a wgpu error
(an error scope around it sees nothing), so code that wants that error creates
its pipelines outside the scope. eo-render `pipeline_threads.rs` opens the
scope (eo-app around the renderer's construction and the props' and rocks'
builder threads); `eo-app --no-pipeline-threads` builds every pipeline where it
is made, as upstream.

## Metal compiler interruptions

For both direct and deferred render and compute pipelines, `pipeline_threads::timed`
runs a build again if Metal reports an interrupted compiler connection. Apple's
compiler process aborts on some large fragment shaders, and every other build in
flight fails with the same words. `src/metal/pipeline_retry.rs` gives large Metal
texts (1 MiB and more) a shared budget of bytes (27 MiB; `EO_COMPILE_BUDGET_MB`),
builds an interrupted one again with at most two others, and then up to twice with
every other build kept out. Only a shader whose compiler goes away both of those
times is built with `MTLLibraryOptimizationLevel::Size` (fragment and compute stages
alone, so that vertex positions stay equal between passes); a compiler that ran out
of memory never leads there. `EO_COMPILER_CARE=0` goes back to one retry alone and
then for size. The log says which it was, and later builds
of its label start there. The store of kept libraries keys on the level too.
Metal keeps the failure with the function object and repeats it without
compiling, so every attempt after the first compiles its libraries anew
(`fresh`). From the same text a new library gives the same function object, so
such an attempt also adds a comment of its own to the text it hands the compiler;
otherwise each bystander would look refused. A few labels the compiler cannot
encode as written get named functions marked never to be inlined (`NOINLINE`,
`EO_COMPILER_NOINLINE=0`; with that the two small ones among them are built for
size at once, `KNOWN`, `EO_COMPILER_KNOWN=0`). On size builds alone, the
`agent-opaque`, `agent-opaque-car-rt`, `agent-car-receiver`,
`draw-opaque-special` and `draw-opaque-rt-special` fragments keep `look_light` out of line. This also
respects `EO_COMPILER_NOINLINE=0`. The ordered measured strand fragment keeps
`strand_fringe_eval` out of line so that source radiance reaches the blend
operation through the same float boundary as a recorded texel. The check
`nanite_tiled_curve_gameplay_tracks_motion_and_overflow_gpu` compares both
paths at every pixel, including list overflow. The observer sees one
result and the total time across all attempts. The last failure reaches the
caller unchanged. The retry tests run with `cargo test --release -p eo-render
--lib pipeline_threads`.

## Compiled pipelines kept on disk (`--own-shader-archives`, off)

`set_own_archives(folder)` (eo-render `pipeline_threads::keep_archives`) keeps every
render and compute pipeline that is compiled in a Metal binary archive of its own,
`<folder>/<macOS build>-<GPU>/<hash>.binarchive` (`src/metal/own_archive.rs`). The name
hashes the final Metal texts, how they are compiled, the entry points and the whole
descriptor; Metal itself matches the functions and the descriptor, so a wrong or old file
is a miss. A pipeline with a file is made with `FailOnBinaryArchiveMiss`; a file that does
not give it is removed and the pipeline compiled as without this. Files are written
afterwards by one thread of utility priority, under a temporary name. 8 GB at most
(`EO_SHADER_ARCHIVES_GB`), the longest unused leave first. Mesh pipelines and passthrough
modules are not kept. `cargo test --release -p eo-render --lib own_archive` tests the
files; `cargo run -p eo-render --release --example own_archive_probe` compiles (no drawing).

A settled variant that had to be built for size gets one more try as asked, on a thread
of its own, once nothing has been in the compiler for 60 s, and takes the small one's
place if it builds (`settled.rs`, `look_again`); a pipeline without variants stays as it
is until the next start. The Metal text of every build for size is written to
`<native cache>/refused-texts/`.

## Unchanged pipelines kept (the resident lab)

For the resident lab only: when a shader file is edited, the engine builds its
pipelines again, and most of them come out exactly as before.
`set_pipeline_reuse(entries)` (eo-render `pipeline_threads::set_reuse`, on only
while `lab::keep_builders` is) keeps each Metal library and pipeline state it
builds, keyed by what Metal is given, and hands back the kept one for the same
input. With it off (the default, the normal game) nothing is kept or looked up.

- `src/metal/pipeline_reuse.rs` (new): the stores. A library's key is the MSL
  text and the math mode. A pipeline state's key is, per stage, the kept
  library, the function's name and the immutable buffer mask, then every field
  of the descriptor's fixed state (topology, depth and stencil, blend, write
  masks, sample count, vertex layout, multiview, mutability) and its label.
  Passthrough shaders (no MSL text to compare) are never kept. A failed build
  is not kept. Bounded: `entries` libraries and pipeline states each, least
  recently used dropped first, and 256 MiB of key text at most
  (`pipeline_reuse_kept` reports what is held). Two threads building the same
  key at once build it once. Per-build timing of the MSL translation, the
  library and the pipeline state is recorded for the observer.
- `src/metal/device.rs`: `load_shader` times naga's MSL and takes its library
  through the store; `create_render_pipeline` and `create_compute_pipeline`
  take their state through it. The build code inside is upstream's.
- `src/metal/mod.rs`: `AdapterShared` holds the stores (`kept`); exports
  `set_pipeline_reuse`, `pipeline_reuse`, `pipeline_reuse_kept`.
- `src/metal/pipeline_threads.rs`: `PipelineBuilt` reports `reused` and the
  three timings; `PendingPipelines::reused()` counts the kept ones in a
  detached scope; `PendingPipelines` is `Debug`.

A kept object is one Metal built from the same MSL text and the same state, so
pictures are unchanged. naga still translates every pipeline's WGSL to MSL (the
key is the MSL); eo-render keeps the parsed `wgpu::ShaderModule` for unchanged
WGSL text (`pipeline_threads::module`) so the parse is skipped too. Test:
`cargo test --release -p eo-render --features disk-shaders --test integration
-- lab_rebuild::an_unchanged_pipeline_is_reused_and_a_changed_one_is_not`.

## The transform of a ray structure's build

`BlasTriangleGeometry::transform_buffer` holds three rows of four floats by
wgpu's own description, but upstream never tells Metal, which then reads four
columns of three. `src/metal/conv.rs` sets the row-major layout (macOS 15 and
later, the first with that property). `--local-ray-structures` is the only
user. Test: `cargo test --release -p eo-render --lib rt_scene::local`.

## Loop counters left out on request

naga adds a counter with its own exit to every loop of a checked shader module,
so that a loop without an end cannot make Metal's compiler assume it is never
reached. The counter also keeps that compiler from unrolling short loops, and
small arrays indexed in such loops then stay on the stack in memory.
`set_loop_guards(false)` (eo-render `pipeline_threads::set_trusted_loops`,
`eo-app --trusted-loops`, off by default) leaves the counters out of the modules
made from then on. Every other check stays: clamped indices, integer division
and ray query state. The renderer's loops all end by themselves. Set it before
the first shader module.

- `src/metal/mod.rs`: `LOOP_GUARDS`, `set_loop_guards`, `loop_guards_kept`.
- `src/metal/device.rs`: `create_shader_module` passes the module's checks
  through `loop_guards_kept`.

## Traced structures built for tracing speed on request

Upstream ignores `AccelerationStructureFlags::PREFER_FAST_TRACE` on Metal.
`set_fast_trace(true)` (eo-render `pipeline_threads`, `eo-app
--fast-ray-structures`, off by default) maps it to
`MTLAccelerationStructureUsage::PreferFastIntersection` on macOS 26 and later.
Set it before the first structure: the size query and the build must agree.

- `src/metal/mod.rs`: `FAST_TRACE`, `set_fast_trace`, `fast_trace`.
- `src/metal/conv.rs`: the flag's translation.

## A structure refitted in place of its next build

wgpu-core only ever builds an acceleration structure. For a body that moves and
keeps its triangles, `AccelerationStructure::refit_next_build(true)` (reached
through `wgpu::Blas::as_hal`) makes the next build encoded for that structure a
`refitAccelerationStructure` in place, with the same descriptor and scratch
buffer. The structure needs `ALLOW_UPDATE`. The caller answers for the
primitives being the ones of the last build. A mark set while the last one is
unread (`RefitMark`) makes both builds full and returns true. eo-render's `rt_scene/refit.rs`
(`--refit-ray-bodies`, off by default) is the only user. Test: `cargo test
--release -p eo-render --lib rt_scene::refit`.

- `src/metal/mod.rs`: `refit_next`, `refit_next_build`, `acceleration_structure_refits`.
- `src/metal/command.rs`: `build_acceleration_structures`.
- `src/metal/device.rs`: the scratch size covers the refit.

## Ray passes in order with structure builds

A shader binds the top level structure. The ones it points to are only made
resident, so Metal's hazard tracking does not know that a ray pass, or the
build of the top level, reads them. It may start the rays before the build of a
body is done. With refits in place that left a ray pass stuck about once every
thousand frames (a stress program without wgpu, 781,760 triangles in 25 bodies).

`src/metal/structure_order.rs` keeps one 16 byte buffer. Every encoder that
builds structures declares a write to it, every pass a read before its first draw
or dispatch with a shader that traces. Ray passes can still overlap each other,
and a pass that only binds a structure waits for no build. It is on by default;
`order_acceleration_structures(false)` gives the old behaviour for measurements
(`--no-order-ray-structures`, the lab's `rt_order`).

With `trace_in_turn(true)` (`--rays-in-turn`, the lab's `rays_in_turn`, off by
default) ray passes declare a write too, so no two of them run at a time. On an
M5 Ultra two compute passes of rays through a million triangles take 11.8 ms
side by side and 4.8 ms one after the other (8 rays a thread: 32.3 against
10.8). Passes that only calculate or read memory lose nothing side by side.

- `src/metal/structure_order.rs`; one call in `enter_acceleration_structure_builder`,
  `order_structures` before each draw and dispatch (`command.rs`), `traces` in
  `PipelineStageInfo` (`device.rs`), one field of `AdapterShared`.

## Ray structures of bodies built side by side

Metal runs builds and refits of one encoder side by side only when they use
different scratch buffers. wgpu-core gives all builds of a call parts of one
buffer, so they run one after the other. After `build_side_by_side(ways)`
(`--parallel-ray-builds`, the lab's `ray_builds`, off by default) builds that
need at most 16 MB take the next of `ways` buffers instead.

The shared buffer also kept the build of the top level behind the builds of the
structures it points to, which Metal does not track. After such builds the top
level is built in an encoder of its own, which the write from
`structure_order.rs` puts behind them. Without that order nothing changes.

- `src/metal/parallel_builds.rs`; `build_acceleration_structures` and one flag of
  `CommandState` (`command.rs`), one field of `AdapterShared`.

## Pipelines with their settled uniform values built in

`set_settled_uniforms(threads)`, called before buffers and pipelines are made,
lets the backend follow what the CPU writes to each uniform buffer (it reads
wgpu-core's staging copies) and build further pipelines on `threads` threads: the
same module with every read of a word that has kept its value replaced by that
value in naga's IR. `settle_uniforms_after` says for how long whole numbers and
other values have to hold; of the others only words that changed at most 8 times
since the start go in, so nothing that follows the camera does. A draw or dispatch takes such a pipeline only while the
bound buffers hold exactly the words it was built for (of several, the one with the
most built in). `EO_SETTLED_LOG=1` prints a line for each one built and for each
value that changes under one. A buffer that shaders can write, one bound with a
dynamic offset and one that takes turns with others at a binding are never built
in, and neither are the bytes that a copy on the GPU writes in any other. Vertex stages are left alone. Without the call nothing is
followed and no descriptor is kept. The one difference to a pipeline as it was
made: a write between the end of an encoder and its submission reaches the next
encoder, not that one. A command buffer keeps what its pipelines rely on, so this
is seen at the submit: such a word is never built in again, a warning names it, and
`SettledUniforms::late` counts the command buffer. It can happen once a word.

`remember_settled_uniforms(file, uses)` keeps the word list of each such pipeline that
was used `uses` times in a file, by label (four lists a label, the last used first). The
next run has it built as soon as the bound buffers hold those words, before any other
and without the waiting times; the code is that of the last run, so the system's shader
cache has it. A list that never fits delays the usual way and is never used.

What waits for a builder is weighed again each time one is free (`settled/order.rs`):
first by the pixels it covers now times its size, then lists of an earlier run, the labels
of `settle_uniforms_first`, and size. The pixels are those the renderer counted
(`settled_uniforms_pixels`, the city bins' shaders), else an estimate from the draws and
dispatches of the last frame (`settled_uniforms_frame` marks the frames and says the
screen's size). Every eighth turn takes what has waited longest. A list of an earlier run
that does not fit is waited for 30 seconds, 2.5 with much on screen. Only a variant that
was followed by another within a minute counts against the 16 a pipeline gets. A build
that fails waits a minute, then two, and is given up after the third; one that the compiler
refuses every way (`pipeline_retry.rs`) is given up at once.
`settled_uniforms_rows` says of each pipeline on screen
whether it is settled and since when.

eo-render's `settled_uniforms.rs` (`--settled-uniforms`, off by default) is the
only user. Test: `cargo test --release -p eo-render --lib settled_uniforms`.

- `src/metal/settled.rs`, `src/metal/settled/memory.rs`, `settled/order.rs`: all of it.
- `src/metal/mod.rs`: `Buffer::settled` and `staging`, `BindGroup::uniforms`, the
  second field of `RenderPipeline` and `ComputePipeline`, `CommandState::settled`,
  `CommandBuffer::settled`, one call in `Queue::submit`.
- `src/metal/device.rs`: buffers get a block, bind groups a list, pipelines their
  twins; deferred builds run inside `settled::without`.
- `src/metal/command.rs`: copies and clears are reported; `flush_render_sizes` and
  `flush_compute_sizes` set the picked pipeline; passes, scissors, draws and dispatches
  say what they cover.
- `src/metal/pipeline_threads.rs`: an owned descriptor can be built with another
  module for one stage.

## The work a wait is stuck on (diagnostic)

With `EO_STUCK_GPU_SECONDS=<n>`, `src/metal/stuck.rs` keeps the committed command
buffers until they finish, and a wait longer than `n` seconds prints the open
ones in commit order with their labels. wgpu gives each pass its own, so the
first line names the pass that hangs. A buffer that failed is named as well: the
system ends GPU work that blocks the screen for too long, and wgpu does not
notice. Nothing is kept without the variable.

- `src/metal/stuck.rs`; one line in `Queue::submit`, one branch in `Device::wait`.

## What every pass reads and writes (diagnostic)

Metal starts a pass when nothing that it uses is still being written, and nothing
that it writes is still in use. It looks at whole buffers and textures, takes an
atomic that is only loaded for a write, and an attached depth for a write even in a
pass that writes none. So passes can wait for each other without need. With
`EO_HAZARD_LOG=<file>`, `src/metal/hazard_log.rs` follows what each stage of each
encoder uses: Metal's reflection says which slots a shader touches, naga which of them
it writes. When `<file>.now` appears, the next 12 submissions are appended to `<file>`:
one JSON line for each encoder, in the order in which Metal gets them, with the
resources, the bytes or levels and layers seen, and why each is in the list. Pipelines
are then built with their binding information. Nothing is kept without the variable.

- `src/metal/hazard_log.rs`: all of it.
- `src/metal/mod.rs`: `CommandState::hazards`, `CommandBuffer::hazards`, one call in
  `Queue::submit`.
- `src/metal/device.rs`: one call for each stage and each pipeline built.
- `src/metal/command.rs`, `src/metal/structure_order.rs`: one call beside each binding,
  copy, build and draw.

## Indirect arguments checked (diagnostic)
With `EO_CHECK_INDIRECT=1`, `src/metal/indirect_check.rs` copies, after each pass, the
arguments its indirect draws and dispatches read, and compares them on completion with
the bound index, vertex and instance buffers by wgpu-core's validation rules. It prints
each argument that the validation would have emptied, and every 5 s the number looked at
per argument buffer. Run it with `--no-indirect-validation`: with the validation on, the
draws read wgpu-core's rewritten copy, which is counted as already validated. Nothing is
recorded without the variable or the lab toggle `check_indirect`.
- `src/metal/indirect_check.rs`; in `command.rs` one line in `draw_indirect`,
  `draw_indexed_indirect` and `dispatch_workgroups_indirect`, the pass begins and ends
  and `set_render_pipeline`; `vertex_steps` in `BuiltRenderPipeline`, the bound size in
  `IndexState`. Test: `cargo test --release -p eo-render --lib indirect_calls`.

## A library that watches Metal (diagnostic)

With `EO_METAL_OBSERVER=<library>`, `src/metal/observer.rs` loads that library when the
instance is made, before any device object. A frame recorder uses it: it hooks Metal's
classes, writes one whole frame to disk, and another program can then run that frame, or
one of its passes, again without the game. Nothing is loaded without the variable.

- `src/metal/observer.rs`; one line in `Instance::init`.

## Pipelines written to disk (diagnostic)

With `EO_PIPELINE_DUMP=<folder>` (and `EO_PIPELINE_DUMP_LABELS=<a,b>` for the
pipelines whose label has one of these in it alone), `src/metal/pipeline_dump.rs` writes each
pipeline's MSL as Metal gets it, the same stage translated without loop
counters, without ray query state and without any check, and one line of
`index.jsonl` with the fixed state. A tool can then build the same pipelines
outside the game and read what Apple's compiler reports for them. Nothing is
written, and nothing is translated twice, without the variable.
`eo-render/src/uniform_dump.rs` adds the frame's uniform blocks to the folder.

## Command buffers made at their first command, on request
wgpu-core makes a second command buffer for every pass, for the barriers that go
before it. Metal has no barriers here, so that buffer is empty, yet upstream makes
it, labels it and commits it. `set_lazy_command_buffers(true)` (eo-render
`pipeline_threads`, `eo-app --lazy-command-buffers`, off by default) makes each
Metal buffer at the first command that needs one.
- `src/metal/mod.rs`: `LAZY_COMMAND_BUFFERS`, `set_lazy_command_buffers`;
  `CommandEncoder` has `deferred` and `deferred_label`;
  `CommandBuffer::raw` is an `Option`. `submit` commits the buffers that exist in the
  order given, puts the fence's signal on the last of them, and makes its own signal
  buffer when there is none. Frame timing sees only buffers that exist. No buffer is
  enqueued before its commit, so the order Metal sees is the commit order.
- `src/metal/command.rs`: `ensure_command_buffer` before every encoder, debug group
  and `raw_command_buffer` (now `&mut self`); `end_encoding` returns the unmade one
  and takes it out of the outstanding count; `discard_encoding`, `Drop` and the
  residency sets pass over it.
With the queue's strict event sync on, every buffer is made at `begin_encoding` as
before. Test: `cargo test --release -p eo-render --lib lazy_command_buffers`.

## Indirect command buffers for multi-draws (off unless asked for)

Metal has no multi-draw: `draw_indexed_indirect` is a CPU loop of one draw per
slot, empty slots included. With `set_indirect_command_draws(true)` (eo-render
`--icb-draws`), an indexed multi-draw of 64 slots or more is instead encoded by a
compute kernel into an indirect command buffer and run with one
`executeCommandsInBuffer`, the range being the GPU's (the last slot that draws,
plus one). Draws and order are the loop's.

- `src/metal/indirect_commands.rs` (new): the kernel, the pool of command
  buffers, the textures and samplers last set on a render encoder, and `rewrite`,
  which moves an entry function's direct texture and sampler parameters in
  naga's MSL into one argument buffer (Metal refuses
  `supportIndirectCommandBuffers` for a function that takes them directly).
- `src/metal/device.rs`: each render pipeline is built a second time, rewritten
  (`indirect_pipeline`; buffer index 22 of each stage holds the argument buffer,
  and a layout that uses it gets no second build); samplers are made usable in
  argument buffers.
- `src/metal/command.rs`: `draw_indexed_indirect` takes the path;
  `update_bind_group_state` notes textures and samplers; `set_render_pipeline`,
  `end_render_pass`, `discard_encoding` and `end_encoding` keep its state.
- `src/metal/mod.rs`: the kernel runs in a command buffer of its own
  (`CommandBuffer::prelude`), committed just before the pass's. This relies on
  wgpu-core recording each render pass into a fresh command buffer; a second
  pass in one buffer keeps the loop.
- `Cargo.toml`: objc2-metal's `MTLIndirectCommandBuffer` and
  `MTLIndirectCommandEncoder` features.

Safety (a command that reads freed or rewritten memory resets the GPU for every
program): the pass declares the index buffer, the textures, the commands and the
range with `useResource`; the buffers the commands inherit are the ones bound on
the pass; the commands return to the pool only when the pass's command buffer has
completed; the kernel encodes or resets every slot below the range, which the CPU
zeroes first, so a kernel that did not run draws nothing. A pipeline whose stage
traces rays gets no second build (the commands are not made for ray tracing).

Test: `cargo test --release -p eo-render --lib icb_draws`; after a change to the
path run `indirect_command_draws_tiny` alone first, with
`MTL_DEBUG_LAYER=1 MTL_SHADER_VALIDATION=1`.

## The residency set of the ray structures, kept
Upstream makes a `MTLResidencySet` at every submit with rays and adds every structure of the top
level one. `set_keep_residency_set(true)` (`--keep-residency-set`, off) keeps it while the list is
the same (as a set of identities: order and repeats do not count); a changed list gets a new set, a committed one is never
changed. A kept set retains its structures; the submission's first buffer holds it until wgpu-core
lets the buffers go; one not asked for in 8 lookups is dropped, so a destroyed structure leaves.
In use there are two: a steady set of what every list of the last 64 lookups held, made
again only when one of them goes or more than 8 have come to stay, and a set of the rest.
Every member of a list is in one of them.
`src/metal/residency_kept.rs`; `set_acceleration_structure_dependencies` in `command.rs`.
Tests: `cargo test --release -p eo-render --lib kept_residency`.

## Timestamp resolves after their samples
Always on. Newer Apple GPUs can resolve counter samples before they are written (Dawn
crbug.com/372698905). A buffer with a timestamp resolve waits for a shared event of its own,
signalled by the processor when the last buffer committed before it that sampled any of the
resolved queries has completed (`sample_ranges.rs`); at once if there is none. It costs a
round trip through the completion handler only for a resolve of queries still being sampled.
`src/metal/sample_gate.rs`; `gate_timestamp_resolve` in `command.rs`; one call in `submit`.

## Encodings in one command buffer, on request
`set_merge_command_buffers(level)` (`--merge-command-buffers`, off): an encoding goes on in the
Metal command buffer of the one before it in the same recording when nothing can still be put
between them (`src/metal/merge.rs`, `may_join`). 1: copy and build runs; 2: compute passes too,
while the recording has discarded no attachment; 3: render passes too, without indirect
validation and indirect command draws. A timestamp resolve never shares a buffer that may hold
its samples. `ensure_command_buffer`, `end_encoding` in `command.rs`; `submit` in `mod.rs`.

## A submission in another order (off unless asked for)

`src/metal/frame_order.rs` (new): with a table of moves set, each encoding notes its
passes' labels, and `Queue::submit` commits the command buffers in the order the table
gives. A move is made only when every label it would cross is on its list and no copy,
clear or build in between reads or writes anything the moved pass binds (compute bind
groups and indirect arguments, noted while a table is set; `raw_command_buffer` work is
unknown and never crossed). Buffers left unmade (`--lazy-command-buffers`) stay behind the
one they followed; a submission with joined ones (`--merge-command-buffers`) is left as it
is. With no table nothing is noted and the order is the caller's. The table is eo-render's
(`frame_order.rs`, `--frame-order`). Changed: `command.rs` (notes), `mod.rs` (the field,
the order before the fence is placed), `device.rs` (the field).

## Updating wgpu

On a wgpu upgrade, copy the new `wgpu-hal` release here, apply the same changes
(search the old copy for "Earth Online change"; `src/metal/pipeline_threads.rs`
and `src/metal/pipeline_reuse.rs` move as they are), record the new crate's
SHA-256 above, and run `cargo test
--release -p eo-render --test agents_relaxed_math` and `cargo test --release -p
eo-render --lib pipeline_threads`. Drop this folder and the `[patch.crates-io]`
entry if wgpu gains its own option for the Metal math mode and builds Metal
pipelines off the calling thread.
