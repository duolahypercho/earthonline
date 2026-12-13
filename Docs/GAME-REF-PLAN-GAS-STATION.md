# Fix Plan — 19th Ave & Lincoln Way Fuel Station & Car Wash (`--gas-station`)

Anchored directly to the pinned real-photo audit in [GAME-REF-AUDIT-GAS-STATION.md](GAME-REF-AUDIT-GAS-STATION.md). All shader/lighting adjustments are strictly scoped to `--gas-station` (`F_WET_SURFACE`, `CC0_L_FABRIC030`, `gas_station_shop_lights`) so default city frames without `--gas-station` remain bit-for-bit untouched.

## Priority Fix Stack

### P0 — Exact-Spot 19th & Lincoln Architecture, LEDs & Material Truth (`scripts/blender-buildings/gas-station/`)
1. **Pylon Vivid Red & Green LED Price Digits (`materials.py:239-240`)**:
   - Replace desaturated blown-out emissive `(1.0, 0.22, 0.08) * 3.4` / `(0.18, 0.96, 0.36) * 3.4` with high-spectral-purity AlInGaP red `(1.0, 0.012, 0.008) * 1.65` and InGaN emerald green `(0.012, 0.96, 0.055) * 1.55` + deep saturated base diodes so AgX/ACES renders unmistakable glowing red & green prices in overcast daylight, bright sun, AND night.
2. **Exact-Spot Canopy, Shop Wall & Forecourt Concrete Palette (`materials.py`)**:
   - Brighten `soffit_white` (`#cac9c2 -> #e6e5e0`), `column_cladding` (`#727980 -> #aeb3b8`), `SHOP_OCHRE` (`#bc8038 -> #d6822a`), `SHOP_MID` (`#aba8a1 -> #c2c0ba`), `SHOP_DADO` (`#564c46 -> #4b3d35`), `deck` (`#9a968f -> #b3b0a8`), `deck_walk` (`#97948d -> #b0ada5`), `cw_frp_damp` (`#bfc4c8 -> #dde2e6`).
   - Deepen wet flooded tunnel concrete (`deck_wash` `#30363c -> #1c2126`, `wet_concrete_dark` `#22272c -> #12161a`) and soaked cobalt microfiber wash cloth (`cloth_blue` `#1a4888 -> #103268`, `cloth_yellow` `#163e78 -> #0d2a58`, `cloth_blue_wet` `#14386c -> #0a2248`, `cloth_yellow_wet` `#123262 -> #081d3e`).
3. **Exact-Spot Lot Pole, UST Vent Risers & Car-Wash Physical Seams (`params.py`, `parts_site.py`)**:
   - Slim `lot-pole-shaft` from `0.16 m` square to `0.11 m` dark bronze/charcoal matching the slender real pole, and raise `VENT_H` from `3.60 m` to `5.20 m` with bright galvanized riser pipes (`steel_light`) & clamps so the iconic 3-pipe UST vent rack reads clearly against the canopy fascia just like `01_Shell_gas_station_in_San_Francisco.jpg`.
   - Add a flush precast curb plinth (`0.14 m` tall × `0.14 m` wide, `precast_weathered`) along the inner foot of `eastwall-south` & `eastwall-north` so the right precast retaining wall seats into the car-wash approach asphalt with a realistic architectural curb & shadow seam.
   - Extend a thin beveled wet concrete threshold transition lip (`cw_x0 - 0.85 .. cw_x0 - 0.25`) gently meeting the approach wet runoff decal so the dry asphalt-to-bay transition reads naturally.

### P1 — Flooded Wet Car-Wash Tunnel Reflections & Soaked Cobalt Brushes (`native/eo-render/src/`)
1. **Flooded Wet Concrete Water Film (`cc0.wgsl:1312-1326`)**:
   - Raise standing water-sheet coverage across the active wash bay (`puddle` floor widened so ~72% of the wet bay holds mirror-smooth `0.012` standing water sheets separated by damp `0.24` textured concrete islands, with Jensen water-film diffuse darkening `0.42x` in flooded sheets so specular reflections pop cleanly instead of washing out to flat grey!).
2. **Wet Tunnel SSR & Overhead LED Specular Runway (`look_light.wgsl:1529-1576`)**:
   - Strengthen real-time `ssr` weighting & grazing water-film Fresnel reflection on `gs_wet_tun` (`ng.y > 0.65`) so the soaked cobalt brushes, yellow conveyor guide rails, stainless arches, overhead 5600K LED strips, and bright sunlit exit portal mirror vividly across the flooded floor both day and night — strictly scoped to `F_WET_SURFACE` inside `--gas-station` (`SF_SUPERMARKET`).
3. **Soaked Dripping Wash-Cloth Specular Sheen (`cc0.wgsl:1334-1346`)**:
   - Deepen lower gravity-soak darkening (`0.52x`) and damp wet bristle tip sheen (`rough 0.18..0.46`) on `CC0_L_FABRIC030` so brushes read as heavy water-logged cobalt cloth rather than dry matte foam.

### P2 — Night Car-Wash Tunnel & Approach Practical Illumination (`native/eo-app/src/models.rs`)
1. **Tunnel Vapor-Tight LEDs (`gas_station_shop_lights`)**:
   - Lift `carwash_light` candela scale `620 -> 1650 cd` (cap `2400 cd`) and range `8.6 -> 12.5 m` with crisp `5400K` balance so all 5 overhead bay fixtures brightly illuminate the brushes, wet ceramic tile dado, bright FRP upper walls, and flooded concrete floor end-to-end at night.
2. **Dusk-to-Dawn Approach, Gantry, Kiosk & Retaining-Wall Practical Spill (`apron_lights`)**:
   - Raise photocell-gated (`security: 0.0`, strictly zero in full sun!) exterior practicals over the menu board, pay kiosk canopy, south wash approach gantry, and retaining wall (`220–240 cd -> 850–1250 cd`, warm-neutral `4400K–4800K`, range `12–15 m`) so night frame `p50` rises from dim `17` toward realistic active wash-bay illumination (`35–55`) with grounded bollard shadows and neutral-warm pavement balance.

## Verification Gates
- 2× bit-exact deterministic GLB rebuild (`sha256` identical) + `tmp/gas-station/audit_overlaps.py` confirming **0 cross-part overlaps**.
- `cargo build --release`, `cargo test --release -p eo-render --lib -- aged_signs_switch_and_shaders_validate cc0 market_shader_tests`, `cargo test --release -p eo-app -- gas_station`, `npm run verify:asset-lock`, `git diff --check`.
- Matched Round 1 & Round 2 captures across all 4 cards (`--gas-station --quality high --cine-camera`), quantitative `ref_audit.py compare` profiling, updated Real-Photo vs. After blueprint plates, and interactive 4-way HTML comparison report outside the repository.
