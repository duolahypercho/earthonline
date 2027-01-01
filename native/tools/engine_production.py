"""Production tasks have their own evidence and never inherit verification verdicts."""
EDITOR = (
    ("E-BOARD", "Separate production from verification",
     "Fresh checkouts and the shared board expose distinct production records and ordered phase dependencies. An accepted experiment never completes a production task."),
    ("E-DOCK", "Native play and editor navigation",
     "Navigate actual live viewport, properties, assets, work and history without interrupting player control. Validate pointer and keyboard input, focus and return to play."),
    ("E-FEED", "Agent work and task history",
     "Display task assignments, current edits, decisions, active work, errors and recency inside the editor using the existing task service. Confirm reconnect and stale handling."),
    ("E-LIVE", "Presented frame and feature status",
     "Display observed frame, FPS, CPU and GPU frame times and effective rendering features with fallback reasons. Mark unavailable or delayed data explicitly."),
    ("E-EDIT", "Scoped property editing",
     "Inspect effective values and source scope. Apply and clear a typed setting through the existing revision system. Undo it without touching another session or another object."),
    ("E-POV", "POV lighting and asset controls",
     "Play while editing camera or FOV, point lights and placed assets through the shared scene. Confirm visible effects and undo in the native viewport."),
    ("E-LOG", "Applied revisions and error history",
     "Show who made each edit, what changed, the resulting revision and the frame that displayed it. Keep failed requests visible without claiming they applied."),
    ("E-HOST", "Engine and project separation",
     "Run the same editor with a neutral project and Earth Online through runtime interfaces. The project supplies content and panel data without a second renderer, clock or settings system."),
)

PHASES = (
    ("PHASE-1", "Gameplay integration and working editor", "1 · Production",
     "Review each native game integration and editor proof independently. Unsupported features, tests alone and broad toggle aliases cannot satisfy this milestone."),
    ("PHASE-2", "Consolidation and duplicate work", "2 · Consolidate",
     "After production paths are integrated, consolidate duplicate functions, compute, passes, copies and cache activity. Verify each removal and keep necessary fallbacks."),
    ("PHASE-3", "Choose technology and settings per tier", "3 · Configure",
     "For each supported quality tier choose technologies, visual targets and settings deliberately, with effective values, capability fallback and asset requirements."),
    ("PHASE-4", "Benchmark and optimize by quality tier", "4 · Measure",
     "Run each tier with matched cameras and content and measure wall, CPU, GPU, memory, stutter and visual quality against its own goals. Tune only after comparing evidence."),
)


# Keep the original checks intact. The production batch separates visible
# correctness from the later matched performance runs.
TIMING = {
    "L09": ("Compare moving and offscreen light visibility and stale tile counts against current hit lighting.",
            "Compare card update cost with hit lighting."),
    "L11": ("Check leakage and detail against the existing light field with matched receivers.",
            "Compare lower-tier gather time with the existing field on matched receivers."),
    "L14": ("Compare warm and cold world lighting reuse against native hit caches. Retain a single writer per representation.",
            "Benchmark warm and cold reuse against native hit caches."),
    "L21": ("Compare converged output with the existing reference tracer before approving another estimator.",
            "Compare convergence time with the reference tracer."),
    "M05": ("Sweep visible lights and stress occlusion. Compare noise, stability and missing lights with and without VSM.",
            "Measure p99 and worst frame with and without VSM across light counts and occlusion."),
    "N03": ("Fly beyond resident geometry with a capped upload budget. Check queue depth, misses, stale page rejection and forward progress.",
            "Measure streaming stalls and queue depth in flight."),
    "N05": ("Compare triangle error and boundary cracks on identical meshes.",
            "Compare build time and partition cost on identical meshes."),
    "N07": ("Match hardware depth, visibility and material winners at subpixel edges across triangle sizes.",
            "Compare GPU cost across triangle sizes."),
    "V05": ("Report allocations, invalidations and misses on fixed routes. Compare matched motion, interiors and day and night.",
            "Measure GPU costs on the same routes, indoors, in motion and at day and night."),
}


def definitions(checks, *, original=False):
    work = []

    def add(key, title, area, goal, needs=()):
        work.append(dict(id=key, title=title, area=area, goal=goal, needs=list(needs), state="open"))

    deferred = []
    for row in checks:
        if row["id"] == "M01":  # Existing native tile selection, outside this migration batch.
            continue
        goal = row["goal"]
        if not original and row["id"] in TIMING:
            goal, measure = TIMING[row["id"]]
            deferred.append("P-" + row["id"] + " " + measure)
        add("P-" + row["id"], row["title"], "1 · " + row["area"],
            "In the native game, establish runtime ownership for " + row["title"].lower()
            + ", use the existing renderer and controls, report actual activation or fallback, "
            + "and verify on a playable scene. " + goal
            + " Record code, an enabled and disabled comparison and limitations. An isolated "
            + row["id"] + " result is insufficient.")
    for key, title, goal in EDITOR:
        add(key, title, "1 · Editor", goal)
    needs = [r["id"] for r in work]
    for key, title, area, goal in PHASES:
        if not original and key == "PHASE-1":
            goal += " Use GPU checks for functional correctness. Defer performance comparisons and tuning to Phase 4."
        if key == "PHASE-4" and deferred:
            goal += " " + " ".join(deferred)
        add(key, title, area, goal, needs)
        needs = [key]
    return work
