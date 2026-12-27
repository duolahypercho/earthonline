# Character sandbox

Use the native game renderer and live pose evaluator to inspect a verified MetaHuman actor on a small neutral sweep. The session shares one device and targets across its views. It skips the city and vehicle cook. Use the normal shared engine slot for GPU work. Keep both the recipe and the outputs with your private study files.

Run from `native/` with an installed actor, its measured fit, and the motion sets. Install the latter with `python ../scripts/setup-assets.py --only people-motions,people-styles,hero-motions`. Make the output directory name unique.

```sh
cargo build --release -j 2 -p eo-app --example character_sandbox --features eo-render/disk-shaders
./target/release/examples/character_sandbox /private/session.json /private/view-a
./target/release/examples/character_sandbox /private/session.json /private/pair /private/overlay-a /private/overlay-b
```

Optional agent shader overlays use the same directory convention as the resident renderer lab. With several overlays, one device and stage serve all comparisons. Each subject is loaded once. Rebinding the character pass picks up the next overlay, with output in `pass-00`, `pass-01` and so on. The camera phase and world clock reset for each shot. Keep a revision and file hashes with each overlay and check each receipt for the exact paths the renderer read. Omit both the build feature and the overlay paths for embedded shaders.

The sandbox honors `WGPU_BACKEND`. On Windows the DirectX path can use `WGPU_BACKEND=dx12` and `WGPU_DX12_COMPILER=dxc` with the Windows SDK compiler directory on the process search path. Record the backend for each comparison.

A minimal session can use a single subject and several views. Paths in a session are relative to the process working directory. A width divisible by 64 keeps texture readback rows aligned.

```json
{
  "width": 896,
  "height": 896,
  "subjects": [
    {
      "name": "ref-side-part",
      "actor": "../external/metahuman-actor",
      "fit": "../external/metahuman-fit",
      "hair": "side-part"
    }
  ],
  "shots": [
    {
      "name": "front",
      "hour": 12.5,
      "side_deg": 0,
      "distance_m": 1.04,
      "fov_deg": 24
    },
    {
      "name": "night",
      "hour": 23.4,
      "side_deg": 37,
      "distance_m": 1.07,
      "fov_deg": 26
    },
    {
      "name": "body",
      "hour": 12.5,
      "side_deg": 10,
      "distance_m": 3.2,
      "fov_deg": 37,
      "full": true
    }
  ]
}
```

Each shot can add `overcast`, `speed` in metres per second and `tick` at 60 Hz after one second of motion history. Camera yaw and vertical field of view are in degrees. Each actor loads through the game library. The same bind, pose pool, material inputs and renderer produce the image and the accompanying upload receipt. No image editing is applied. This is a controlled lighting and motion check. Use game simulation and camera draw telemetry for population costs and a street view for final visual review.
