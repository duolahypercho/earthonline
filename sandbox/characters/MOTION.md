# Motion Studio source handoff

The studio is isolated under `sandbox/characters`. The game has no new dependency, entry point, character data or default movement. You can check the code from a clean checkout with Python 3.12 and the standard library.

```sh
python -B -S sandbox/characters/studio_verify.py
```

This checks the packaged adapters, compiles the Python sources in memory and exercises the motion analysis, scene recipes, privacy boundaries and comparison tests. No game, browser, download or rendering job is required. A private actor card is unnecessary for the tests. The test identities are synthetic inputs only.

## Where to start

| Goal | Source |
|---|---|
| Direct a single actor or group | [Studio guide](STUDIO.md), [local controls](studio.py), [editor](studio.html) |
| Understand the lower layer and posture | [Biomechanics and sources](BIOMECHANICS.md), [posture and anatomical limits](integration/pose_pool/biomechanics.rs) |
| Check heel and forefoot support, drift and limb discontinuities | [Group checks](studio_group_check.py), [displacement](studio_timing.py), [limits](studio_limit_checks.py) |
| Rehearse a matched walk | [Line and crossing scenes](studio_group.py), [recipe tests](test_motion_line.py) |
| Verify screen reading | [Two-eye checks](studio_reading.py), [attention transitions](studio_eye_join.py), [draw and clock checks](studio_group_trace.py) |
| Connect the native character host later | [Adapter manifest](integration/manifest.json), [portrait changes](integration/portrait.patch), [fitted-walk changes](integration/fitted.patch) |

## Native integration boundary

The source targets character host revision [3f365bd9](https://github.com/duolahypercho/earthonline/commit/3f365bd9a824209e4d96f626c8865579f1070050). Its pose interfaces, `character_sandbox` Cargo example, actor cooker and NPC enums are prerequisites for native playback. They are outside this delivery. The Rust files in this folder have no Cargo target on their own.

If a local Git repository already contains that host commit, verify all 17 source results in memory and compare all action and reaction names and numeric values against the host. This command reads Git objects without switching branches, applying files or modifying the index.

```sh
python -B -S sandbox/characters/studio_verify.py --host-repo .
```

The manifest names twelve existing host files and five new modules. For each existing file it records the required input blob, the corresponding inert diff and the expected result blob. The five module sources are under `integration/pose_pool`. Match each file by the manifest path, including the nested contact module. Check the host against a newer target before porting any changes. The reference diffs are for the pinned revision only. The standalone controller replay in `studio_controller.rs` requires a separate example target if used.

1. Review the fitted-motion interface, support solve, stance, arm and gaze ownership with the gameplay owner. Preserve unmodified paths for other actors. The ordinary portrait stage remains the default.
2. Review the two portrait adapters against the character owner's current code. The reference `studio.rs` and its sibling modules run through the native camera, renderer and pose pool.
3. Supply the existing registered motions, local subject and fit directories and the private five-person card on the capture workstation. The roster uses ordered actor labels and distinct citizen keys. Dialogue requires a reply shot with partner and speech keys. Keep inputs, private paths, recordings and frame evidence out of source control.
4. Run the native build and focused tests in the approved integration session. Use the existing Windows GPU guard and shared-engine preflight with PowerShell 7 for capture. Pillow is used for PNG analysis. The optional walk movie exporter uses `imageio_ffmpeg`. None of those dependencies are required by the source checks.

## Acceptance still needed

The source checks cover 20 action and nine reaction names, plus their empty selections. They validate contracts and rejection paths. They cannot establish that each action has a natural-looking performance or a well-seated prop.

On the integrated host, start with the five-person neutral reference and the line walk at 1.30 m/s. Compare the same actor and tick over 181 samples at 60 Hz. Confirm unchanged lower joints and both worn shoe meshes. Verify actual grip and eye direction in the rendered frames. Repeat with Player and NPC turns, stops, blocked progress, stairs and uneven ground. Inspect the first swing, the recovery after a turn, leading toe clearance, arm entry and the return from a gesture. Keep contact, anatomical, discontinuity and loop checks enabled.

Native gameplay, visual acceptance and performance sign-off remain open. Treat earlier sandbox observations as regression cases. The isolated package does not certify a playable build.
