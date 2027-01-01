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


def definitions(checks):
    work = []

    def add(key, title, area, goal, needs=()):
        work.append(dict(id=key, title=title, area=area, goal=goal, needs=list(needs), state="open"))

    for row in checks:
        if row["id"] == "M01":  # Existing native tile selection, outside this migration batch.
            continue
        add("P-" + row["id"], row["title"], "1 · " + row["area"],
            "In the native game, establish runtime ownership for " + row["title"].lower()
            + ", use the existing renderer and controls, report actual activation or fallback, "
            + "and verify on a playable scene. " + row["goal"]
            + " Record code, an enabled and disabled comparison and limitations. An isolated "
            + row["id"] + " result is insufficient.")
    for key, title, goal in EDITOR:
        add(key, title, "1 · Editor", goal)
    needs = [r["id"] for r in work]
    for key, title, area, goal in PHASES:
        add(key, title, area, goal, needs)
        needs = [key]
    return work
