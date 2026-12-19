# Combined integration checklist

## Planetary streaming and Lumen

These checks apply when combining the planetary pilot at `b761e8078` with
the Lumen implementation. The standalone planet branch resets sky history
only at this call site. Keep the Lumen call pending until both implementations
are present.

- [ ] Confirm that [the renderer](../native/eo-render/src/lib.rs) provides
  `pub(crate) fn invalidate_lumen_region(&self)`. In
  [`Renderer::set_planet`](../native/eo-render/src/planet.rs), keep both
  unchanged-scene returns above these calls and the
  `let Some(scene) = scene else` retirement branch below them.

  ```rust
  self.look.sky.invalidate_region();
  self.invalidate_lumen_region();
  ```

- [ ] Exercise entry, scene replacement, a change of `space` with the same
  scene, and return to SF. Each transition must invalidate history once.
  Repeating the same scene and `space`, or passing `None` twice while in SF,
  must preserve history.
- [ ] Test SF → planet → SF at the same camera pose with no intervening
  draw, including with post-processing off. Verify the first SF frame
  cannot reuse stale GI, probes, reflections, glass, HZB depth or surface
  card lighting. Release old card ownership, retain allocations and
  cumulative work counters, and check that history resumes on stable frames.
- [ ] On macOS, from `native/`, run `cargo build --release`,
  `cargo test --release -p eo-app planet_gpu_orbit_and_surface` and
  `cargo test --release -p eo-render lumen_combined_gpu_divider_through_composite`.
  Confirm both GPU fixtures actually drew on a supported adapter. Verify
  the transition through `set_planet` in addition to the isolated fixtures.

### Supervised proof

- [ ] After admission, use the single shared engine. Compare `--play --planet`
  and `--play --no-planet` at the same SF pose, time, weather, resolution,
  quality and scene revision. In the enabled run, travel to orbit and a
  distant dry cell, land with T, walk across a cell boundary and return
  with O. Check ground contact and the parked SF player's position.
- [ ] Inspect matched SF `--shots` captures with `--play-look` on both
  sides. Run `./target/release/eo-app --bench --check-max` on an idle
  machine and compare the base and combined builds over two rounds with
  [`bench_ab.py`](../native/tools/bench_ab.py). Standard SF paths do not
  exercise distant travel. Record CPU and GPU times separately during
  the live transitions against the 10 ms frame budget at 1920 × 1080.

### Coverage limits

[Planetary flight and walking](../native/README.md) are local outside SF.
With `--planet`, the server sends reliable cell entries and the mounted
package revision, if any, for SF sessions. Authoritative avatar movement
and replication remain in SF.
Distant multiplayer, traffic, driving and swimming are unsupported.

Remote terrain and exteriors use the far-shore pass without G-buffer or
ray-tracing membership. Lumen history invalidation does not light them.
Version 2 [region packages](../native/eo-assets/src/region.rs) can pin a
`kit:<record-key>` exterior with `generated_revision`. Remote exteriors
show material base colours only. Scanned PBR coverage, interiors and
interactive doors are absent. Collision includes decorative groups.
