# Real-World Reference Audit — 19th Ave & Lincoln Way Fuel Station & Drive-Through Car Wash (`--gas-station`)

> **Visual Quality Gate Notice (`Docs/VISUAL_QUALITY_GATE.md`)**: The repository's recorded visual quality gate verdict remains **REJECT** for the AAA-level claim. Automated image statistics below are regression signals only and never approve a quality bar. Only a new blind review round following [VISUAL_QUALITY_GATE.md](VISUAL_QUALITY_GATE.md) can change that verdict.

## Scope & Real-World Reference Provenance

All primary references are openly licensed real-world photographs kept strictly outside the repository (`$BRAIN/ref-audit/real-life/`). Zero Google Maps, Google Earth, Street View, or AI-generated images were used as reference ground truth.

| Card | Game View & Regime | Real-World Reference Photo | Match Class | Source & Licence |
|---|---|---|---|---|
| **Card 1 (`card1a-lincoln-exact`)** | Overcast SF day (`13.5 h`), Lincoln Way looking SSW (`lat 37.76555, lon -122.47688, hdg 216°, pitch 2°, fov 52°`) | `spot-sf/01_Shell_gas_station_in_San_Francisco.jpg` (`4032×3024`) | **EXACT LOCATION MATCH** (`9.6 m` GPS match to this corner) | Wikimedia Commons (`File:Shell gas station in San Francisco.jpg`, Thomasfan1916, CC BY-SA 4.0) |
| **Card 2 (`card2-carwash-approach-day`)** | Clear afternoon (`15.5 h`), south drive-through car-wash approach | `carwash-entry/04_EntrancetoTommysExpressCarWashtunnelOrlandParkIL.jpg` (`4032×3024`) | Analog-only *(rear alley off street view; KartaView legacy `storage*.openstreetcam.org` image CDN timed out during fetch)* | Wikimedia Commons (CC BY-SA 4.0) |
| **Card 3 (`card3-carwash-tunnel-day`)** | Clear afternoon (`15.5 h`), inside flooded car-wash tunnel | `carwash-tunnel/01_Auto_wash_interior.jpg` (`2048×1536`) | Analog-only *(private tunnel interior)* | Wikimedia Commons (CC BY-SA 3.0) |
| **Card 4 (`card4-carwash-night`)** | Clear night (`21.5 h`), south car-wash approach & tunnel practicals | `carwash-night/05_Jet_Bockenheim_2.jpg` (`4032×3024`) | Analog-only *(night active wash bay)* | Wikimedia Commons (CC BY-SA 4.0) |

## Existing Opt-In Check (`--ref-lookdev` vs Baseline `--gas-station --quality high --cine-camera`)

Before changing any code, the existing `--ref-lookdev` opt-in was tested head-to-head against the baseline `--gas-station --quality high --cine-camera` across all 4 cards (`ref_audit.py compare`):

| Card | Baseline `p01/p05/p50/p95` (CR) | `--ref-lookdev` `p01/p05/p50/p95` (CR) | Real Photo `p01/p05/p50/p95` (CR) | Verdict |
|---|---|---|---|---|
| `card1a-lincoln-exact` *(exact spot)* | `4 / 21 / 128 / 187` (`8.90x`), Sat `32.1` | `10 / 43 / 165 / 213` (`4.95x`) | `3 / 33 / 157 / 216` (`6.55x`), Sat `23.3` | `--ref-lookdev` lifts black floor (`p01 4->10`) & halves CR (`8.90->4.95`) |
| `card2-carwash-approach-day` *(analog)* | `7 / 32 / 96 / 197` (`6.16x`) | `16 / 52 / 131 / 220` (`4.23x`) **WARN: `elevated_black_floor(p01=16)`** | `4 / 25 / 160 / 231` (`9.24x`) | **Reject `--ref-lookdev` bundling** (washes shadows) |
| `card3-carwash-tunnel-day` *(analog)* | `5 / 15 / 79 / 193` (`12.87x`) | `13 / 27 / 106 / 216` (`8.00x`) **WARN: `elevated_black_floor(p01=13)`** | `6 / 10 / 68 / 236` (`23.60x`) | **Reject `--ref-lookdev` bundling** (destroys tunnel chiaroscuro) |
| `card4-carwash-night` *(analog)* | `4 / 6 / 17 / 100` (`16.67x`), `<25%` `86.2%` | `4 / 6 / 17 / 100` (`16.67x`) | `2 / 5 / 61 / 183` (`36.60x`), `<25%` `51.4%` | Both ~3.5x too dim at night; fix station practicals directly |

## 5-Axis Forensic Findings (Pinned Blueprint Audit)

Pinned 1:1 blueprint plates live outside the repo under `$BRAIN/ref-audit-v3/puzzle_audit/card{1..4}_*_blueprint_sbs.jpg`.

### Card 1 — Exact-Spot 19th Ave & Lincoln Way (`card1a-lincoln-exact`, Overcast Day)

| Pin | Axis | Real-World Photo Truth | Current Render Gap | Exact `file:line` Root Cause | Tier |
|---|---|---|---|---|---|
| **①** | Emissive / Color | Vivid crimson-red (`4.45–5.05`) & emerald-green (`5.19/5.39`) 7-segment LED digits unmistakably saturated even under overcast sky | Digits clip to pure `(255,255,255)` white on black boxes | `scripts/blender-buildings/gas-station/materials.py:239-240` (`led_price` `(1.0,0.22,0.08)*3.4`, `led_price_green` `(0.18,0.96,0.36)*3.4` overflow AgX/ACES secondary channels to white under overcast exposure) | **T2** |
| **②** | Albedo / Material | Crisp clean off-white canopy soffit (`Y ~ 150`) & pale light-grey rectangular steel columns (`#b4b8bc`) | Dim muddy grey soffit (`Y ~ 95`) & dark slate columns (`#727980`) | `scripts/blender-buildings/gas-station/materials.py:147,151` (`soffit_white` `#cac9c2`, `column_cladding` `#727980`) | **T2** |
| **③** | Geometry / Silhouette | Slender dark-bronze lot light pole + 3 tall weathered galvanized UST vent risers clearly visible right above canopy fascia | Thick oversized jet-black lot pole (`0.16 m`) dominates foreground; 3 UST vent risers too short (`3.60 m`) & hidden behind foliage | `scripts/blender-buildings/gas-station/parts_site.py:439-442`, `params.py:362` (`VENT_H = 3.60`) | **T2** |
| **④** | Albedo / Asset | Bright warm tangerine-ochre shop frieze, clean pale-grey mid stucco, deep chocolate-brown dado, yellow ADA ramp + white diagonal crosshatch | Darker muddy ochre (`#bc8038`), olive-grey mid stucco (`#aba8a1`), dull grey-brown dado (`#564c46`) | `scripts/blender-buildings/gas-station/materials.py:36-38` (`SHOP_OCHRE`, `SHOP_DADO`, `SHOP_MID`), `parts_site.py:389-397` | **T2** |
| **⑤** | Material / Surface | Bright sun-bleached poured Portland-cement concrete across entire forecourt seamlessly meeting sidewalk | Forecourt slabs noticeably darker/cooler than real weathered SF concrete | `scripts/blender-buildings/gas-station/materials.py:173-175` (`deck` `#9a968f`, `deck_walk` `#97948d`) | **T2** |
| **⑥** | Streetscape / Props | Lincoln Way concrete Muni bus pad, red bus-zone curb, red-roofed Muni shelter & dark green SF litter bin | City streetscape layer renders plain grey asphalt/curb and places a sidewalk transformer box in front of planter | City-wide `eo-street` / `eo-props` scope (documented honestly as out-of-scope for `--gas-station` asset pass; do not hack global street props) | **T2 (deferred)** |
| **⑦** | Lighting / Atmosphere | Smooth luminous silver-white SF marine-layer overcast sky (`p50 157`, `Sat 23.3`) | Stormier mottled dark blue-grey overcast cloud deck (`p50 128`, `Sat 32.1`, `-0.3 EV`) | Global overcast sky/exposure (`eo-look` / `sky.rs` — out-of-scope to mutate global city overcast without a full city audit) | **T1 (deferred)** |

### Card 2 & Card 3 — Car-Wash Approach & Flooded Wet Tunnel Interior (Clear Afternoon)

| Pin | Axis | Real-World Photo Truth | Current Render Gap | Exact `file:line` Root Cause | Tier |
|---|---|---|---|---|---|
| **C3-① / C2-①** | Wet Reflection / Albedo | Deep dark flooded concrete floor (`Jensen` water-film darkening) acting as a glossy mirror reflecting dark cobalt brushes, yellow rails, overhead lamps & exit portal (`CR 23.60x`) | Floor reads flat smooth medium matte grey (`med Y = 80.6`, `CR 12.87x`) with weak reflections | `scripts/blender-buildings/gas-station/materials.py:181-182` (`deck_wash` `#30363c` too bright/diffuse) + `native/eo-render/src/cc0.wgsl:1318-1326` (puddle coverage too fragmented & rough `0.18..0.38`) + `native/eo-render/src/look_light.wgsl:1542-1575` (dielectric Fresnel `F0=0.04` at `NdotV ~ 0.35` leaves SSR only ~14% strength over diffuse floor) | **T1+T2** |
| **C3-②** | Material / Value | Deep soaked dark navy-cobalt wash brushes (`Y ~ 15–35`) with subtle wet specular sheen on outer bristle tips | Dry matte medium periwinkle brushes (`#1a4888`, `rough 0.52`) | `scripts/blender-buildings/gas-station/materials.py:201-204` + `native/eo-render/src/cc0.wgsl:1334-1346` (`CC0_L_FABRIC030` soak darkening & wet sheen too mild) | **T1+T2** |
| **C3-③** | Albedo / Bounce | Bright luminous damp white FRP ceiling & upper tunnel walls bouncing overhead wash lights | Dim muddy grey-brown ceiling (`cw_frp_damp` `#bfc4c8`) | `scripts/blender-buildings/gas-station/materials.py:155` | **T2** |
| **C2-② / C3-⑥** | Physical Seam | Glistening dark wet concrete runoff apron & tire trails feathering out of tunnel portal onto approach | Sharp straight cut from coarse dry asphalt directly into flat grey tunnel concrete | `scripts/blender-buildings/gas-station/parts_site.py:475` (`carwash-floor-track` stops at `cw_x0 - 0.25`) | **T2** |
| **C2-③** | Physical Seam | Continuous grounded precast curb plinth / damp splash toe where retaining wall meets asphalt | Right precast retaining wall slices straight into dark asphalt with zero curb/fillet base | `scripts/blender-buildings/gas-station/parts_site.py:456-465` (`eastwall-south` / `eastwall-north`) | **T2** |
| **C2-⑥** | Anti-Over-Smoothing Gate | Coarse weathered stone-aggregate asphalt & crisp painted arrows | Baseline already preserves crisp 4K `worn_asphalt` grain (`p01 = 7`); MUST preserve without over-smoothing | Guardrail on `cc0.wgsl:1347-1369` | **Gate** |

### Card 4 — Car-Wash Approach & Tunnel at Night (`card4-carwash-night`, Clear Night)

| Pin | Axis | Real-World Photo Truth | Current Render Gap | Exact `file:line` Root Cause | Tier |
|---|---|---|---|---|---|
| **C4-①** | Night Lighting | Active night wash bays blaze brightly end-to-end from overhead 5600K vapor-tight LEDs (`p50 61, p95 183`) | Rear half of tunnel drops near-black (`p50 17, p95 100`, `86.2%` pixels `<25%`) | `native/eo-app/src/models.rs:174,185` (`carwash_light` capped at `960 cd`, `8.6 m` range — ~3x under-powered for a commercial wash tunnel) | **T1** |
| **C4-② / C4-⑤** | Night Practical Spill | Broad warm-neutral practical spill from overhead bay/gantry/kiosk fixtures lighting the approach lane, bollards, kiosk pad & retaining wall (`p50 61`) | Approach pavement & right retaining wall barely receive any light (`Y ~ 15`) | `native/eo-app/src/models.rs:198-205` (`apron_lights` set to tiny `220–240 cd` from `4.3 m` height -> only ~12 lux on dark asphalt!) | **T1** |
| **C4-③** | Night Wet Specular | Crisp elongated reflections of overhead luminaires & wash-arch accent LEDs running down the flooded wet lane | Weak muted reflections down the dark bay center | `native/eo-render/src/look_light.wgsl:1556-1575` (`runway_led` + `wet_ssr_boost` under-scaled in dark flooded tunnel) | **T1** |
| **C4-⑥** | Night Color Balance | Neutral-warm practical wash on pavement against deep pitch-black night sky (`Dark RGB [1.03,0.95,1.02]`) | Cool blue shadow cast on unlit approach (`Dark RGB [0.89,0.97,1.14]`) because practicals are too weak to warm the approach lane | Fixed organically by warmer `4200K–4500K` high-output dusk-to-dawn exterior wash approach practicals (`models.rs:198-205`) | **T1** |
