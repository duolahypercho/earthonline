# Playable vehicle physics

Local play and the network client select the sedan by default. Set `--vehicle hatchback`, `--vehicle sedan` or `--vehicle van` at launch. Add `--occupants-kg` and `--cargo-kg` to specify the total occupant and cargo mass in kilograms. For example, `--vehicle van --occupants-kg 80 --cargo-kg 600` places 80 kg at the seats and 600 kg in the cargo area. Older saves with vehicle code 0 use the sedan’s current handling.

On the keyboard, W drives forward, S reverses, and A and D steer. Holding the key for the opposite direction applies the service brake until the car nearly stops, then selects the requested range and applies power. Holding W and S together applies the service brake. The window title shows the selected range.

The gamepad input map uses RT as the accelerator, LT as the service brake, and X to select Drive or Reverse. Holding LT at rest selects Reverse and swaps the triggers. Hold RT at rest to return to Drive. Manual range selection requires a speed of 0.25 m/s or less. Each tyre supplies braking force within its available grip, including while stopped on a hill. [Transmission controls, 2019 owner's manual](https://www.fordservicecontent.com/Ford_Content/Catalog/owner_information/2019-Ford-Fusion-Owners_Manual-version-2_OM_EN-US_03_2019.pdf#page=170)

Reverse wheel force builds as the clutch engages and is limited for parking. The level-road force cap corresponds to 2.3 m/s² before resistance, with extra force available to back uphill. Drive torque tapers from 2 to 6 m/s of backward travel. Gravity and impacts can carry the car beyond that speed. These are game tuning values. [Reverse accelerator mapping](https://patents.google.com/patent/US11926331B2/en)

## What determines how the car moves

Rapier integrates the chassis, its angular momentum and gravity at 60 Hz. Gravity is 9.80665 m/s². Each tire has a contact ray at its model's wheel centre. Compression, damping and suspension travel determine the load at each contact. The tire can transmit only the longitudinal and lateral impulse available from that load and the road grip. Applying the impulse at the wheel's contact point produces pitch, roll and yaw about the loaded centre of mass. A wheel in the air supplies no tire force.

At a rounded crest the required downward acceleration is approximately speed squared divided by the radius of curvature. When gravity supplies enough acceleration, the tyres can stay in contact. When the road drops away faster, the car carries its takeoff velocity forward and falls under gravity and air resistance. Chassis contacts on landing can act before the tyres reach the ground. Shared triangle edges in roads and decks use their adjacent surface normals when the chassis meets the paving in a dip.

The front wheels steer through different angles around a common turning centre. The gamepad stick scales with speed. Full deflection allows 20% more lateral acceleration than the keyboard, up to full lock. Route followers request a rack angle directly. On the reference sedan, keyboard input ramps up in about 0.10 s and releases in about 0.09 s. It allows full lock at parking speeds. A full key press requests a rack angle corresponding to at most 7.0 m/s² of lateral acceleration through 50 km/h. The acceleration limit blends with squared horizontal speed to 8.0 m/s² at 100 km/h and above, while the rack angle for that limit decreases with speed. Actual acceleration depends on tire grip and road conditions. [Speed-dependent steering angle, Section III-C](https://arxiv.org/pdf/1804.08290#page=4)

Engine torque reaches the driven wheels through the selected gear and final drive. The sedan and hatchback use front-wheel drive and the van uses rear-wheel drive. Service brakes act on all four wheels. The parking brake acts on the rear axle. The model uses wind-relative aerodynamic drag, rolling resistance, wet grip and local standing-water depth.

Occupants and cargo change the chassis mass, centre of mass, principal inertias and static axle loads. The springs retain their curb-mass stiffness as the load changes. A natural consequence is a lower ride height at the more heavily loaded axle. Under gravity two airborne cars of different masses have essentially the same vertical acceleration.

## Settings and live edits

Every number a car drives by is in [`vehicles.json`](../native/eo-player/data/vehicles.json), one record a car, each value with its bounds, unit and source. The estimates say so. A car that shares another's mechanical setup names it with `uses` and lists only what differs. `eo_player::vehicle::settings` reads the table; an edit there, from the live editor's `vehicle.<name>` field or from code, is checked against the bounds and reaches every such car at the next fixed step. The body's size, clearance and wheel positions are the drawn mesh's and are not settings. Values prefixed with `own_` override inherited handling for the car that declares them. An explicit live edit of the matching field takes precedence. [Settings tests](../native/eo-player/tests/vehicle_settings.rs) · [Editor fields](../native/tools/earth_perf/README.md)

`--car-tyre-slip` (on in normal local play) lets a tyre go past its grip. Peak friction falls with load above the wheel's load at rest, and the side force falls past the peak slip angle. A wheel asked for more than its grip locks under braking or spins under power unless the car has antilock brakes or traction control; its spin is integrated from the axle's inertia and geared engine inertia, its friction points against its sliding velocity, so a locked front wheel does not steer, and the engine follows the spinning wheels. In the regression a minivan stops from 25 m/s in 33.2 m with the tyre held at its peak, 33.7 m sliding tyres with antilock brakes and 42.2 m with the wheels locked. Compare that with the measured gain of antilock brakes on dry pavement before relying on it. [Slip model](../native/eo-player/src/vehicle/slip.rs)

A wheel on bare ground, with no street, kerb or deck under it, takes `bare_ground` of `vehicle.all`: its grip and rolling resistance over those on the road. The table ships 1 and 1, which changes nothing, because the ground collider does not say what is drawn on it and a paved lot off the street network would turn to grass.

`--crash-drive` (on in normal local play, with `--car-damage`) makes a crash change the driving. The crash record holds each dent's place, direction and depth, and the depth comes from the class's own barrier tests. The deepest dent into the engine's end sets the power left: all of it up to half of the crush where the class's NHTSA 56 km/h tests begin, none from there on. The first of those is an estimate. The second is measured, and a car after that test does not drive away. The front wheels turn by atan(d / track), where d is how much further back the dents have pushed one front tyre than the other, so the car runs toward the side that was hit. No published curve joins crush to power or to alignment, so check both against footage before relying on the amounts. [Crash model](../native/eo-player/src/vehicle/wreck.rs)

`--crash-crumple` (on in the play look and online, with `--car-damage`) folds a car up against what it hits. Without it a car is a rigid box: a hit ends in one 60 Hz step and gives back 0.05 of its speed, and the dent shows a second later. With it the contact lets the body in as far as its metal folds and takes the energy of the folding from its speed, by the same barrier-test line the dents come from. A sedan stops over three steps from 56 km/h. The dent shows as it forms. The car then springs back by `crash_bounce` of `vehicle.all`, a line over the closing speed drawn through the published figures below. The push is level and at the bumper height of 49 CFR 581, so one car does not climb another. A folded front gives way again only past its dent. Both values are live.

A dent is where the car was hit and as wide as what hit it, and no two are alike. `crash_uneven` of `vehicle.all` sets how unlike: how much deeper a front folds on one side, how much more or less in its middle, and how far each measured point is off that. The three are the spread of the six-point profiles of the 96 sedan barrier tests, whose mean profile is the smooth dish that every dent was before. `fit_crush.py --uneven` prints them. It is the spread between car models, so two crashes of one model differ more here than they would in life, and a narrow hit or a side takes the same spread as an estimate. One hit always folds the same way. Up and down a dent reaches 1.5 m however narrow it is, because a pole, a wall and another car are all taller than a bumper. That too is an estimate: the record keeps no height, so a low bollard dents the bonnet edge as a pole does.

Known limits: a dent is drawn at most 0.26 m deep on a sedan while the front folds up to 0.74 m, so for a few frames of a hard crash the drawn nose is inside the wall. Past the deepest crush the class's tests show, about 100 km/h into a wall, nothing more folds. Online play does not have it. [Crumple model](../native/eo-player/src/crumple.rs) · [Tests](../native/eo-player/src/crumple/tests.rs)

To look at a crash without the game, `cargo run --release -p eo-player --example crash_sandbox -- SCENES.json OUT.js --watch` runs cars into walls, poles, kerbs, people and each other on flat ground, through the game's own step. It needs no graphics card, and it runs again each time SCENES.json is saved, with the car settings that file gives. `crash_sandbox.html` beside it plays the result. [Sandbox](../native/eo-player/examples/crash_sandbox.rs)

`--car-own-drive` (on in normal local play) gives every car its own engine, gears, final drive, drag area and speed limiter from its record, and a body the player takes keeps its own wheels. Without it, a car with `uses` has the engine of the car it names, as before. `governed_mph` is the road speed past which the engine gives nothing. 0 means no limiter, and then power, gearing and drag set the top speed. One car's figures can be edited in the running game either way. Where a maker publishes no drag figure, the drag area comes from the road load that EPA used to set its test rolls, at 80 mph, less the game's own rolling resistance. The hybrid has one ratio in place of its power split, with a pull fitted to the timed run of the police version. The table's sources are in `vehicles.json`, value by value. [EPA test car lists](https://www.epa.gov/compliance-and-fuel-economy-data/data-cars-used-testing-fuel-economy) · [Police vehicle evaluation](https://www.ojp.gov/pdffiles1/nij/nlectc/252819.pdf) · [Test: each car against its published figures](../native/eo-player/tests/vehicle_settings.rs)

`--breakaway-props` (off by default, local play) lets street furniture give way. When a car, or any body Rapier moves by its mass, is about to hit a standing prop hard enough, the prop comes loose as its own body before the step, so the two share momentum the way the solver shares it between any two bodies. [`breakaway.json`](../native/eo-player/data/breakaway.json) holds each kind by the name its source gives it: mass, the force that breaks it, the travel that takes, and the source of each number or the word estimate. A name that is not there holds. A room, a station or another city names its objects the same way (`TileSolids::add_object`). `breakaway.<name>` edits the table in the running game. Pushing on a prop from rest breaks nothing, trains break nothing, a hydrant does not spray, and a fallen prop leaves the traced reflections. [Breakaway model](../native/eo-player/src/breakaway.rs) · [Tests](../native/eo-player/tests/breakaway.rs)

`--solid-traffic` (off by default, local play) gives trains, parked trains, cyclists and yard fences a body a car can hit. A train follows its path and pushes. A cyclist is upright and does not fall. People on foot still pass through both, and scripted traffic does not react to either.

`--crash-sound` (off by default) turns the solver's contacts into sound: a blow by its impulse and closing speed, a scrape by its press and slide speed, for the player's cars and every traffic car near them. The mix does not yet know a room or a tunnel. [Contacts](../native/eo-player/src/impacts.rs) · [Voices](../native/eo-audio/src/crash.rs)

### Each car's own engine, in the game and as published

From a standstill on the flat with 75 kg in the cabin and `--car-own-drive`. A star marks a top speed that is an estimate or belongs to a near version of the car; its source in `vehicles.json` says which.

| Car | Power | 0 to 60 mph, game | Published | Top speed, game | Published |
| --- | ---: | ---: | ---: | ---: | ---: |
| Sedan | 175 hp | 8.1 s | 8.9 s | 121 mph | 122 mph* |
| Sedan, luxury trim | 245 hp | 6.7 s | 6.8 s | 124 mph | 124 mph* |
| Hatchback | 120 hp | 10.2 s | 10.1 s | 122 mph | none found |
| Hatchback, sport trim | 197 hp | 7.5 s | 6.8 s | 142 mph | 143 mph |
| Van | 275 hp | 7.2 s | none found | 96 mph | 97 mph* |
| Wagon | 316 hp | 5.0 s | 5.3 s | 130 mph | 130 mph |
| Coupe | 228 hp | 5.9 s | 5.4 s | 139 mph | 140 mph* |
| Mid-engine coupe | 414 hp | 4.7 s | 3.7 s | 190 mph | 188 mph |
| Compact SUV | 168 hp | 8.3 s | none found | 113 mph | 114 mph* |
| Full-size SUV | 375 hp | 6.0 s | none found | 114 mph | 115 mph |
| Minivan | 157 hp | 9.4 s | 9 s | 123 mph | none found |
| Pickup | 290 hp | 6.5 s | 7.6 s | 103 mph | 103 mph* |
| Taxi (hybrid) | 188 hp | 8.6 s | 9.1 s | 105 mph | 105 mph* |
| Patrol sedan | 365 hp | 5.0 s | 5.7 s | 148 mph | 149 mph |
| Patrol SUV | 304 hp | 6.1 s | 7.8 s | 132 mph | 133 mph |
| Box truck | 305 hp | 12.4 s | none found | 74 mph | 75 mph* |
| City bus | 280 hp | 38.2 s | none found | 64 mph | 65 mph |

The sporty cars start more slowly than the real ones. No published grip was found for their tyres, so they keep the sedan's or the hatchback's. The patrol cars and the pickup start faster, and why has not been measured. The bus runs empty here, while its published 27 s to 40 mph was with 2.5 t of riders.

## What a crash should do

Published figures that the collision tests are checked against. Speeds are the car's at the hit. A person is an adult, struck by the front of a braking sedan.

| Speed | Thrown | Middle of the body rises to |
| --- | --- | --- |
| 20 km/h | 3.5 m (1.9 to 5.4) | 1.0 to 1.1 m |
| 30 km/h | 7.1 m (4.8 to 9.6) | 1.05 to 1.5 m |
| 40 km/h | 11.7 m (8.9 to 14.9) | 1.2 to 1.9 m |
| 50 km/h | 17.3 m (14.0 to 21.0) | 1.5 to 2.2 m |

The throw is Toor and Araszewski's fit for wrap throws with its 15th to 85th percentile band of 5.8 km/h. The heights are the spread between simulations. Eight apogees measured with dummies at 35 to 60 km/h average 1.20 m. The person leaves a sedan at 0.6 to 0.8 of its speed, and a flat front at 0.8 to 0.95. Clothing slides on dry asphalt at a friction of about 0.6 to 0.7. A 1,500 kg car loses at most 5% of its speed to a 75 kg person. [Throw fits](https://www.nathanarose.com/blog/analyzing-sideswipe-and-narrow-overlap-pedestrian-collisions-a-critique-of-sae-2021-01-0881) · [Simulated heights and speeds](https://www.ircobi.org/wordpress/downloads/irc12/pdf_files/78.pdf) · [Vehicle shape and speed](https://www.ircobi.org/wordpress/downloads/irc0111/2002/Session4/4.1.pdf) · [Friction](https://www.brachengineering.com/content/publications/SAE-2001-01-0898-Brach-Engineering.pdf)

Without `--struck-joints` a struck person is one stiff capsule. `a_struck_person_is_thrown_as_far_as_published_and_stays_low` (people_contact.rs) holds the throws of a braking sedan at 20 to 50 km/h inside the bands above, with and without `--car-body-shape`. With it the bonnet slopes to its front edge, so the person goes onto it and their middle rises to 0.96 to 2.0 m, within 5 cm of the heights above (15 m and 1.6 m at 50 km/h, struck in the middle). Without it the car's front is a box as high as the person's middle, and they rise less than the table says. The capsule does not bend, so it tumbles where a person would wrap over the bonnet.

With `--struck-joints` (on in the play look) the capsule becomes thirteen parts at the blow (eo-player `people_joints.rs`): pelvis, trunk, head, upper arms, forearms with hands, thighs, shins and feet.

| | Used | From |
| --- | --- | --- |
| Segment masses | trunk 35.5% and pelvis 14.2% of the body, head 8.1%, thigh 10%, shin 4.65%, upper arm 2.8%, forearm with hand 2.2%, foot 1.45% | Winter, Biomechanics and Motor Control of Human Movement, table 4.1, after Dempster (1955) |
| Segment lengths | the figure's own rig; in the tests shares of the stature | Drillis and Contini (1966) |
| Ranges of motion | waist 80 degrees forward, 25 back; neck 45 and 60; elbow 150; hip 120; knee 135; ankle 20 up, 50 down; the shoulder a cone of 111 | AAOS, Joint Motion (1965) |
| Thickness of the parts, resistance of the joints (0.3 of what holds the limb level), times for getting up | | estimates |

They change to joints standing, in the step nearest the car's touch, and each part that the car then runs into takes its own blow. If a slow or brushing car strikes the capsule first, its blow goes back to the car. A braking sedan throws them 2.0 to 2.5 m at 20 km/h, 5.0 to 5.4 at 30, 9.4 to 9.6 at 40, 14.5 to 14.8 at 50 and 20.8 to 22.0 at 60 (`struck_joints_throw_as_far_as_published`): inside the bands above, on their short side, and under the most that Searle's formula (1983) allows a body that leaves at the car's speed. How a tumble ends depends on small things: the same strike with another count of solver rounds ends up to 2 m elsewhere at 50 and 60 km/h, a few tenths of a metre outside a band now and then. In 72 strikes from all sides at 20 to 60 km/h the worst joint goes 5 degrees past its range in half of them, 13 in nine of ten and 28 at most, and by more than 8 for no longer than 0.05 s; a part is 3 cm inside the car for a step in half of them, 4 in nine of ten and 7 at most (`struck_joints_keep_their_range_from_all_sides`). Someone on joints counts as lying by the rules below, then gets up over sitting (from their back) or hands and knees in 2.4 s. At most six are on joints at a time; the one who has lain longest gets up early for a seventh, or the seventh falls in one piece.

How they go over the bonnet is held against four tests with bodies of 1.54 to 1.79 m, struck from the side at 40 km/h by a hatchback that brakes from 10 ms after the touch (`struck_joints_go_over_the_bonnet_as_measured`): Paas, Östh and Davidsson, IRCOBI 2015, IRC-15-64. The first front has the shape that their figure 5 shows (an estimate: edge 0.62 m high, 1.15 m of bonnet, glass at 30 degrees); each number is the mean of four strikes a quarter of a step apart.

| | Tests | On a front like theirs | On the sedan (edge 0.72 m, 1.48 m of bonnet) |
| --- | --- | --- | --- |
| Head lands after | 100 to 120 ms | 128 to 153 ms | 138 to 153 ms (at 1.54 m tall 218) |
| Its wrap-around distance over the height | 1.10 to 1.16 | 1.00 to 1.10 | 0.99 to 1.01 (0.86) |
| Its speed against the car | 8.7 to 14.5 m/s | 5.6 to 9.4 m/s | 7.0 to 8.8 m/s (2.3) |
| Pelvis along the car as it lands | 0.35 to 0.71 m | 0.48 to 0.71 m | 0.32 to 0.57 m |
| Head from its measured way, on the mean | | 6 to 9 cm | 5 to 10 cm |

At 50 ms the pelvis leans 36 to 47 degrees, the chest 17 to 39 and the head 4 to 10 on the first front; on the sedan the chest leans as far as the pelvis, for its higher edge takes them higher on the thigh. For someone of 1.72 m an edge at 0.62, 0.72 and 0.82 m leaves the waist bent 19, 2 and -8 degrees at 50 ms, and a bonnet of 1.0, 1.48 and 1.7 m has the head land after 131, 149 and 151 ms (`struck_joints_over_other_bonnets`). They still land late and short because the pelvis is pushed along too early: the car's hull is flat down to the sill, where a real bumper takes the shin first, and the knees turn about one axis, where a struck knee gives sideways.

If the driver keeps the throttle down, a box pushes the person along for as long as the car drives. With the bonnet it depends on the speed (72 strikes in the crash sandbox, 10 s each, struck 0 to 0.6 m off the middle). Full throttle: at 25 and most of 30 km/h they go over the car within 25 to 65 m; at 15 and 20 km/h they lie on the bonnet, head to the windscreen, until the end in 16 of 18 strikes. At 0.4 throttle and 20 to 30 km/h most ride on the bonnet or are pushed along lying before the bumper. No published figure was found for a car that does not brake. Two things are missing: no wind pushes someone off the bonnet, and a car cannot drive over a stiff person who lies before it. With `--struck-joints` a slow car does: at 10 km/h with 0.4 throttle, or 20 km/h with 0.1, it ends up past them and rises 4 cm at most; faster, they lie on the bonnet or are pushed along (`struck_joints_under_a_car_that_drives_on`).

Nobody finds their balance while a car pushes them, or they slide, faster than they can go on foot (2.2 m/s, or 0.6 m/s over their own walking speed). Before, they stood up before the bumper 1.5 s after the hit and slid along upright at up to 60 km/h (`nobody_stands_before_a_car_that_pushes_them`).

Cars hitting a standing car with their bumpers in line give back 0.31 ± 0.07 of the closing speed at 9 to 21 km/h, and about 0.15 against a rigid barrier at 48 to 56 km/h. The game's chassis gives back 0.05 at every speed, or this with `--crash-crumple`. A mid-size sedan crushes 0.27 m on average into a flat barrier at 40 km/h, 0.37 m at 48 and 0.47 m at 56 (149 tests in NHTSA's database). [Bumper restitution](https://www.ircobi.org/wordpress/downloads/irc23/pdf-files/2340.pdf) · [Barrier restitution](https://www.jhscientific.com/downloads/CrushAndRestitution.pdf)

## Mechanical references and estimates

| Playable body | Reference configuration | Curb mass | Rated engine output | Peak torque |
| --- | --- | ---: | ---: | ---: |
| Hatchback | Fiesta 1.6 L, five forward gears | 2,536 lb | 120 hp at 6,350 rpm | 112 lb-ft at 5,000 rpm |
| Sedan | Fusion 2.5 L, six forward gears | 3,472 lb | 175 hp at 6,000 rpm | 175 lb-ft at 4,500 rpm |
| Delivery van | Transit cargo, regular wheelbase, medium roof, 3.5 L port/direct-injection engine, rear drive | 5,115 lb | 275 hp at 6,500 rpm | 262 lb-ft at 3,750 rpm |

The passenger-car curb masses, power, torque and driven axles come from the manufacturer's 2018–19 US product guide. The van values and ten forward gear ratios come from the 2021 US technical specifications. [Passenger car product guide](https://xr793.com/wp-content/uploads/2025/01/2019-Ford-Vehicle-Guide.pdf) · [Van technical specifications](https://media.ford.com/content/dam/fordmedia/North%20America/US/product/2021/transit/21Transit_TechSpecs.pdf).

The hatchback's five ratios and 4.07 final drive agree with the 2018 owner's manual to the precision used in the game. The sedan uses the published six-speed ratios for an earlier 2.5 L model. The van's 3.73 final drive is listed for the regular-wheelbase, medium-roof, rear-drive cargo configuration in the 2021 towing guide. [Five-speed manual](https://www.fordservicecontent.com/Ford_Content/vdirsnet/OwnerManual/Home/Content?ProcUid=G1606816&Uid=G1606814&buildtype=web&countryCode=USA&div=f&languageCode=en&moidRef=G1606812&userMarket=CAN&vFilteringEnabled=False&variantid=6041) · [Six-speed specifications](https://media.ford.com/content/dam/fordmedia/North%20America/US/product/2016/2016-Ford-Fusion-Tech-Specs-FINAL.pdf) · [2021 cargo van axle ratios](https://www.ford.com/cmslibs/content/dam/brand_ford/en_us/brand/resources/general/pdf/guides/2021_Ford_RVandTrailerTowingGuide_r6_Oct20.pdf).

Wheel radii, mounting positions and wheel tracks follow the authored game bodies. The rack limits use curb-to-curb reference diameters of 34.4 ft for the 2016 hatchback, 37.6 ft for the 2020 sedan and 42.9 ft for the 2021 regular-wheelbase van. The calculation uses the game's wheelbase and track and approximates the outside tire shoulder using nominal front tire widths of 185, 215 and 235 mm. [Hatchback specifications, p. 2](https://media.ford.com/content/dam/fordmedia/North%20America/US/product/2016/2016-Ford-Fiesta-Tech-Specs.pdf#page=2) · [Sedan specifications, p. 2, mirrored](https://www.scribd.com/document/613370064/2020-Fusion-Tech-Specs) · [Van specifications, p. 2](https://media.ford.com/content/dam/fordmedia/North%20America/US/product/2021/transit/21Transit_TechSpecs.pdf#page=2)

Front axle weight shares, centres of mass, load locations, diagonal inertias, suspension rates, tire coefficients, aerodynamic area, drivetrain efficiency and torque between the published points are estimates. Payload limits of 400 kg for the hatchback, 450 kg for the sedan and 1,500 kg for the van are simulation limits. The automatic transmissions upshift sooner at light accelerator demand and can downshift for full demand. Separate thresholds keep the gears from alternating near the shift point. The selected gear finishes engaging before the next shift. Torque ramps in over the automatic shifts and when engaging Reverse or first gear. The hatchback retains a clutch interruption for shifts into second gear and above. Estimated shift durations are 40 ticks for the five-speed manual and 12 ticks for the automatic transmissions. A saved player checkpoint includes the selected direction, forward gear and remaining shift time. [EPA shift-scheduling study](https://19january2021snapshot.epa.gov/sites/static/files/2016-10/documents/2015-01-1142.pdf)

The straight-line hatchback test starts on level, dry pavement with 75 kg in the cabin. It records elapsed time from rest and from the first foot of travel, then brakes from 70 mph. The comparison car was a US-market 120 hp five-speed hatchback weighing 2,566 lb at the curb. It reached 60 mph in 10.1 seconds, stopped from 70 mph in 181 ft (55.17 m), and achieved 0.81 g on a 300 ft diameter skidpad. The integration test allows a 10% cross-model-year difference in acceleration time and stopping distance. The publication describes a change to its rollout procedure in 2019. The hatchback uses a calibrated dry grip coefficient of 0.885. The circular test drives the hatchback around a 45.72 m radius for 20 seconds at each requested speed, in both directions. In the last 16 seconds of each run it measures lateral acceleration perpendicular to the actual velocity, wheel contact and distance from the circle. The highest sustained dry acceleration within 2.5 m of the line was 0.798 g. At higher demand the car ran wide and reached 0.825 g. With a saturated road film, measured acceleration peaked at 0.717 g. The wet result describes the simulation. [Instrumented US hatchback test](https://www.caranddriver.com/reviews/comparison-test/a15129169/2011-ford-fiesta-vs-2010-honda-fit-2011-mazda-2-comparison-test/) · [Road-test procedure](https://www.caranddriver.com/features/a32018270/how-we-test-cars/).

The sedan follows the same dry-pavement procedure as the hatchback. The comparison for acceleration is the 8.9 seconds measured for an earlier 175 hp, 2.5 L four-cylinder sedan. In the game the sedan reached 60 mph in 8.08 seconds from rest and stopped from 70 mph in 51.67 m. The braking reference is 180 ft (54.86 m) from 70 mph, measured on a lighter 3,340 lb manual version. The same manual sedan reached 0.82 g on a 300 ft diameter skidpad. The simulated sedan sustained 0.825 g clockwise and counterclockwise within 2.5 m of that circle. These comparisons use a 10% cross-model-year envelope. A test of the exact sedan configuration and an instrumented test of the naturally aspirated van are still needed. [Four-cylinder acceleration test](https://www.edmunds.com/ford/fusion/2012/review/) · [Sedan braking and skidpad test](https://www.caranddriver.com/reviews/comparison-test/a15147842/2010-ford-fusion-vs-mazda-6-honda-accord-comparison-test/).

The circle fixtures use curb mass plus the stated cargo. The delivery van exercises a moderate 0.40 g bend in both directions on the same circle. Empty and with 600 kg of cargo, the simulated van achieved 0.405–0.407 g and stayed within 0.20 m of the line on dry pavement and with a saturated road film. This measures tracking below the grip limit. An instrumented test of the reference van is still needed to validate its maximum cornering acceleration.

## Floors, people and other vehicles

The player's swept footprint makes late collision tiles resident before a fixed step enters them. A parked car waits at its saved pose while its support is outside the streaming radius. Surface queries use the actor's approach height on stacked roads and floors. Vertical ground probes subtract each candidate collider’s position before converting to single precision. This preserves centimetre-scale height differences where thin triangles meet at steep angles far from the map origin. The house at 21 Beaver Street derives walking contacts from the finished top faces of the three storeys of floorboards as well as the underlying structural slabs. The stairwell openings follow the authored geometry. A rider on a moving moored hull inherits the velocity at the point of contact, including when jumping off. Local pedestrians yield to opposing walkers and an on-foot player acts as an obstacle at street level.

At US 101 and Mission Street, two sidewalk corners and the connecting street’s kerb extended into the mapped exit ramp. A front corner of the sedan could strike the kerb almost on the ramp centreline. At Market Street, a corner extended across a lane of Octavia Boulevard just beyond the ramp. At these two interchanges the street builder uses the source way IDs to cut the overlapping sidewalk back to the surveyed carriageway edge. This distinction matters because a mapped centreline can also legitimately cross a pedestrian ramp. Both the junction corners and the sidewalk along the connecting street stop at the mapped through lane. The visible sidewalk, the pedestrian floor and the vehicle barrier use the same triangles. The regression drives both sedans, the hatchback and the van through both locations. Each run keeps wheel contact through the junction, including the van carrying 600 kg. It also checks that the remaining Mission Street sidewalk supports a pedestrian.

Loading collision tiles makes fresh surfaces available for queries between simulation ticks. Each fixed tick advances moving bodies once, including when the player is riding a lift. A resident car with its parking brake on receives the same wind and road wetness as the car being driven.

At the Ocean Beach Esplanade and Sunset Dunes, the concrete panels, landings and stair treads supply their drawn triangles to the collision world. Parapets and risers block movement. Pedestrians use the panel tops with either crowd setting. The character can stand on the lip of a tread while stepping up to the next one. The same geometry is present in dedicated servers and prediction worlds. Some lower Sunset Dunes treads intersect the mapped terrain, so the ground surface covers them in play.

Local traffic near a possible impact uses dynamic chassis. Tires and brakes follow the traffic route after a collision. Distant traffic follows its simulated route. Moving, corridor and parked traffic select their mechanical reference from the body drawn. Kerbside cars use the same measured wheel positions and chassis bounds as moving cars when their meshes are available. A parking brake resists a shove, and a displaced parked car resumes its physical pose when the player returns to its block. A partially installed fleet uses the mass of its visible fallback. In multiplayer the server resolves normal and friction impulses between players' cars and sends the resulting states to the predicting clients. These contacts use the existing simulation clock.

A car's chassis is one rounded box from its clearance to its roof. With `--car-body-shape` (off by default, local play) it is the same box up to the foot of the side glass and, on it, a cabin that narrows to the roof, each measured on the drawn body. Before the windscreen the lower body falls to the bonnet's front edge, found on the drawn body as UN R127 finds it: where a straight edge leaning back by 50° touches the front. A van or a truck with a flat front keeps the box. Nothing then stands in the air over a bonnet, a boot or a pickup's bed. [Body parts](../native/eo-player/src/vehicle/body.rs) · [Checks](../native/eo-player/tests/car_shape.rs)

When nearby traffic becomes dynamic, road probes under its front and rear axles set the chassis height and attitude on the loaded road level. A route pitch that disagrees with the collision mesh can otherwise position the tilted traffic body as a ramp in front of the player's car. Both local play and the authoritative server initialize the dynamic chassis from the same probes. If either axle lacks nearby support, the chassis starts at its route pose. The regression checks rear impacts at 30–35 m/s against three mismatched route poses and requires the impact to transfer momentum while at least one player wheel remains in contact. [High-speed impact regression](../native/eo-player/tests/high_speed_impacts.rs)

The model-footprint preview gives the authoritative traffic contact body the
same cooked chassis bounds and wheel positions as the local game. It samples
the road at the loaded model's wheelbase and selects the mechanical reference
using the model drawn for that vehicle ID. See the scale report and preview
controls in [Traffic Lab](TRAFFIC-LAB.md).

### Driveways on hills

Where a service drive meets a street between junctions, each wheel can reach the sidewalk at a different height. The street mesh fits the driveway across its width and grades the approach into the receiving pavement. Up to that seam the driveway supplies the floor. The sidewalk slab and its retaining wall end at the sides of the entrance. The depressed kerb keeps the local 25 mm lip and the apron rises to the existing sidewalk. The drawn triangles supply collision for pedestrians and vehicles. [San Francisco driveway detail](https://sfpublicworks.org/sites/default/files/DPW%20updated%20standard%20driveway%20plan.pdf)

Saint Charles Avenue and the asphalt service drive approaching it use classified pavement returns. At the south end of the avenue the street meets the bridge deck above the terrain grid. The regression drives a sedan with an 80 kg occupant and a van with the same occupant and 600 kg of cargo out of the service drive, over the sidewalk and into the avenue. It checks contact at all four wheels and the change in speed on every simulation step. A second regression walks three lines along the drive and three across the sidewalk, each in both directions. [Survey inputs and elevations](../native/eo-data/data/bridge-roads.NOTICE.txt)

### Divided streets and junctions

A street can arrive as several map records even on an uninterrupted bend. Where exactly two compatible ends meet on the same mapped way, their paved cross-sections share the bend normal. Intermediate rows follow the two edges up to the first unaffected row. Each record retains its traffic identity. At the join the paved faces extend by one coordinate precision unit so later triangle clipping cannot reopen the edge. The full-map regression samples the outside wheel track on bends, including the Mariposa entrance, Masonic Avenue, Indiana Street and Terry A. Francois Boulevard. [Bend construction](../native/eo-street/src/continuous.rs) · [Street and collision checks](../native/eo-player/tests/collision/continuous_streets.rs)

At Market Street and Castro Street, a ramp boundary sits 9 mm from a surveyed bend. Each additional cross-section follows the two existing pavement edges through the bend. This keeps the inner wheel track from folding back over itself. Where two mapped directions of a boulevard overlap within one kerb height, the upper asphalt carries the wheel and the priority road owns the meeting line.

Farther along Market Street, two carriageways meet where their relative height changes. Rounding their edges separately once left a 0.09 mm gap in the drawn asphalt. The cut now accounts for both grades and the precision of the mesh coordinates. The street regression probes the seam and its neighbouring positions at mesh precision. The player regression casts onto each asphalt layer there and compares the hit with the exact footprint of the drawn triangle. [Street surface test](../native/eo-street/tests/surface.rs)

At San Jose Avenue and Broad Street, the opposite corner's sidewalk extended into the through lane. The street builder now trims the sidewalk, its vertical faces and the earth shoulder to the mapped carriageway. Inside the junction, only the part of the lane covered by the drawn junction asphalt can open the corner. The regression drives a sedan and a loaded delivery van over both the junction and the adjoining lane. [Vehicle contact tests](../native/eo-player/tests/collision.rs)

The cut follows the elevation of the road so the lower pavement and retaining face beneath Hyde Street survive. At Lake Merced Boulevard and Middlefield Drive, the warning panels follow the surviving curb ramps. The placement check samples the centre and corners of each panel and considers every floor at those coordinates, including sidewalks beneath a deck. [Street and bridge regressions](../native/eo-structures/tests/joins.rs) · [Warning-panel regression](../native/eo-props/src/pads.rs)

Mariposa Street crosses the Caltrain tracks east of Pennsylvania Avenue and meets the southbound entrance beneath I-280. At the fork, the measured street and entrance share a pavement elevation of 12.97 m NAVD88. The lower deck behind the southwest curb also carries pedestrians. Its mesh uses complete survey cells and meets the existing sidewalk at its edge. Covered parts of the road profiles interpolate between exposed returns. The rail bed and freeway retain their own elevations. [Caltrain crossing inventory](https://www.caltrain.com/media/36811) · [Survey stations, method and source hashes](../native/eo-data/data/bridge-roads.NOTICE.txt)

The on-foot regression starts on the lower sidewalk near game X 2872.75, Z 1938.25 at the default map scale. It crosses the curb return and the apron in both directions. The vehicle regression drives the full rail crossing and the ascending entrance with a sedan and a delivery van carrying 600 kg of cargo. Beneath the freeway, the deck mesh keeps the solved crossing open where the terrain rises beside the ramp. The tests check all four wheel contacts, speed loss, the two stacked road surfaces, headroom above the van’s lane and the space between the apron and rail bed. [Mariposa controller regressions](../native/eo-player/tests/collision/mariposa.rs)

### Traffic curb weights

These are reference configurations for the fictional fleet. The suspension and rigid body use the same curb weight and axle balance. The longitudinal centre is located between the actual wheel positions. An axle carrying 32% of the weight at rest needs to carry that fraction even when the wheelbase or its midpoint differs from the reference car.

| Drawn body | Reference configuration | Curb mass used |
| --- | --- | ---: |
| Compact hatch, hatch sport and cross trims | Playable hatch | 2,536 lb |
| Sedan, sport and luxury trims | Playable sedan | 3,472 lb |
| Delivery van | Playable van | 5,115 lb |
| Wagon | Lower end of the published 2019 V60 range | 3,770 lb |
| Coupe | 2022 BRZ Premium manual, 53% on the front axle | 2,815 lb |
| Mid-engine coupe | 2020 718 Cayman GT4 manual | 3,199 lb |
| Compact SUV | Escape 2.5 L, front-wheel drive | 3,542 lb |
| Full-size SUV | Expedition MAX, rear-wheel drive | 5,534 lb |
| Compact minivan | 2015 Mazda5 automatic | 3,457 lb |
| Pickup | 2021 F-150 crew cab, 3.3 L, 4×2. Front 2,588 lb and rear 1,877 lb | 4,465 lb |
| Taxi and livery variants | Fusion Hybrid | 3,668 lb |
| Patrol sedan and SUV | 2018 Interceptor sedan EcoBoost AWD and 3.7 L utility AWD | 4,371 and 4,672 lb |
| Box truck | Empty 20 ft moving truck with box installed | 8,800 lb |
| City bus | 40 ft XD40 check-in scale measurement. Front 8,750 lb and rear 18,980 lb | 27,730 lb |

The passenger-car and utility tables specify base curb weight. The manufacturer's pickup body-builder table gives the base weight on each axle. The passenger-car references describe the same body class and general size as the game vehicles. [Ford passenger and utility tables](https://media.ford.com/content/dam/fordmedia/North%20America/US/product/2019/2019-product-guide-LR.pdf) · [Ford pickup layout book, crew cab table](https://madocumentupload.marketingassociates.com/api/Document/GetFile?v1=5601895&v2=102620091105&v3=60&v4=0bac34db9c6872211ac289bdc36c935eee0738c1766b95df28b2e64a&v5=False) · [Michigan State Police 2018 evaluation, model specifications](https://www.michigan.gov/-/media/Project/Websites/msp/training/2018MYPoliceVehicleEvaluationTestBookFINAL.pdf?rev=12c87daccf624fdd82d97b9e8bd52622).

The coupe's weight and axle balance are published together. The wagon uses the low end of the manufacturer's curb range. The mid-engine coupe's 44% front share is an estimate. [Subaru BRZ brochure](https://www.subaru.com/content/dam/subaru/downloads/pdf/brochures/2022/brz/2022_BRZ_Brochure_Final_02.pdf) · [Porsche technical specifications](https://newsroom.porsche.com/dam/jcr%3Aa6e80e45-d9d7-4cb8-a43d-16a6da449e0b/2020_718_Cayman_GT4_and_718_Spyder_tech_specs.pdf) · [Volvo V60 weights](https://www.volvocars.com/en-ca/support/car/v60/2019/article/b0804d54c7fc096bc0a81f6f065ad63e/0362eef4c7fc436fc0a81f6f7c27a289/cb9a38ec3e00fbacc0a8015143718779/) · [Mazda5 specifications](https://news.mazdausa.com/download/2015-Mazda5-Specifications.pdf).

The box truck uses the operator's published empty weight of a complete vehicle. The bus uses the laboratory's two axle readings at curb weight, before passengers boarded. [Moving-truck dimensions and weights](https://www.uhaul.com/Truck-Rentals/20ft-Moving-Truck/) · [Bus testing centre report, check-in p. 5](https://www.pa.gov/content/dam/copapwp-pagov/en/penndot/documents/programs-and-doing-business/transit/procurement/documents/new-flyer-of-america-model-xd40.pdf).

Traffic engines and gearboxes still use representative torque curves and ratios. All-wheel-drive traffic splits torque equally between axles. That split, unmeasured axle shares, centres of gravity and the rectangular-body inertia estimates remain approximations. Cosmetic trims retain the same mechanical configuration.

Where the local ground provides a mapped water column, four immersion samples apply buoyancy and drag and a submerged intake interrupts engine torque. The flooding approximation loses air over 3,600 immersed ticks. Effective fully submerged displacement decreases from 1.85 to 0.42 times curb mass in water-mass equivalents. These values are estimates. The dedicated server shares the Municipal Pier and floating-dock floors. Its ground provider lacks the local marine sampler.

### Bridge roadways

The Golden Gate Bridge and both levels of the Bay Bridge west span use the asphalt panel corners and panel diagonal from the drawn bridge for tire and foot contact. The Golden Gate median and traffic rail and the upper Bay Bridge traffic rails also have physical faces. The edge of the lower Bay roadway ends where its asphalt ends. Default play loads these surfaces with the landmarks. With `--structures`, the tile containing each panel streams it, and the approach pavement fills the angled joint between the surveyed carriageway and the bridge. Local play, prediction and the dedicated server use the same geometry.

At the Golden Gate abutments the median follows the curve and grade at both ends of each panel. The short south approach blends the street cross-section into the deck over its available length. Its concrete underside and end wall follow the low point of the pavement so the chassis can clear the joint. The street mesh trims curb and sidewalk pieces where they project into the connecting lane at road height. When a tilted suspension ray grazes a vertical face of a kerb, end wall or median, it continues to the supporting surface. The chassis still meets the wall, and the raised top still carries the wheel.

The bridge checks probe near the corners and at the centre of every drawn road triangle. The driving checks follow both Golden Gate carriageways and both Bay levels with a sedan or loaded van. They record the number of tires touching the pavement, the largest change in forward speed over one step and the distance from the vehicle datum to the drawn road. Additional drives enter the span from the surveyed north and south approaches and steer the sedan into the median at 3 m/s.

### Shared driving weather

In online play the server sends the road weather mode, schedule seed and the mapping from input sequence to simulation time at join, resume and correction. The same controller consumes rain rate, wetness, standing water, wind and gusts in local play, on the server and during prediction. Scheduled weather uses the whole world second, including during a rewind. The server changes the weather together with an authoritative player state, so a client can replay its outstanding inputs in the new conditions. A two-client storm test drives a van carrying 600 kg into a stationary hatchback and checks that both clients retain their load and weather through contact correction and input replay. A client that pauses long enough to drift from the weather schedule receives a fresh time reference.

Use `--weather storm` for a steady storm or `--weather schedule --weather-seed 123 --world-time 21000` for a repeatable scheduled front. The host's `--no-weather-fx` disables weather forces for all participants. A remote client's own presentation switches leave the host's road conditions authoritative.

Protocol version 12 carries held W and S driving inputs so client prediction and server simulation apply the same direction changes. It includes the shared weather, fixed-step loading, floor selection during vehicle transfers, ceiling contact during jumps and movement inherited from a supporting vehicle. The server and clients must use builds with matching protocol versions.

### Parking and walking between floors

A person standing on a moving roof or deck follows the point under their feet as the body turns, rises and travels. Walking speed is measured relative to that point. A jump or step over the edge carries the contact velocity into the air, where gravity takes over. After the rigid bodies take their shared physics step, the standing capsule follows the actual roof displacement and sweeps against nearby walls. This includes motion caused by tire forces and suspension travel. Before a roof carries a rider across a streaming boundary, the engine loads collision for the path of their feet. A departing rider also loads the path covered by their inherited velocity. The moving-roof tests cover a simulated vehicle, both forms of scripted motion, departure over an edge, an obstruction at head height and four-second powered turns with the playable sedan and loaded delivery van. The standing rider is a kinematic character. Loading the suspension with an external rider’s weight and modelling shoe slip under abrupt braking remain open. [Moving support regressions](../native/eo-player/tests/stacked_floors.rs)

When the player parks a car nearby, the engine samples the intervening grade from their feet to the parking spot. The driver can enter when there is shoulder clearance between the walker and the cabin. For an exit, the controller searches within stepping distance of the tilted door sill and checks the standing capsule on the surface it finds. If a wall, person or drop blocks the driver's door, the instant exit tries the opposite side and then behind the car. During a jump, contact with the underside of a floor removes the velocity into it. Gravity acts again on the next tick.

Map arrivals use the surveyed carriageway when a graded approach stands above the terrain search range. At Presidio Parkway this puts the car on the pavement 5.14 m above the underlying ground. Open tunnel approaches retain a ground collider shaped by the same elevation-grid cuts as the renderer. At the portal itself, ground collision ends at the canopy boundary. The tunnel-ground audit compares drawn terrain triangle centres with collision in the Presidio approaches. Set `EO_AUDIT_ALL_TUNNEL_GROUND=1` to check every open approach in the loaded city.

The controlled parking fixture includes two floors 2.6 m apart, an inclined deck over a 36% hill, a raised paving surface and a low ceiling. The dedicated-server test walks into a covered parking space, enters, exits and jumps beneath its roof with identical input on both peers. The local furnished-house check drops a standing body through the upper stairwell and onto the adjacent floor at 21 Beaver Street.

At 21 Beaver Street, the staircase uses the installed oak treads, their rounded noses and the fitted runner for collision. Saved locations preserve the dining-room and front-stoop layouts that supported the player. The observation-room test follows the drawn floor from lift stops and viewing positions to the glazing at Coit Tower, Salesforce Tower and the Transamerica Pyramid.

### Contact with a pedestrian

With `--crowd`, regional pedestrians yield to people and traffic whose bodies overlap their height range. Vehicle clearance follows the chassis dimensions, position, pitch and roll, including when local physics moves a car away from its lane. Each sideways correction samples the path for support. At the edge of a raised walkway, the walker with room can take the remaining step. A walker inside a vehicle footprint tries the nearest reachable side. The same rules apply with `--people-space` enabled.

The Broadway Tunnel regression places a pedestrian on the street directly over a traffic lane 22.31 m below. It also moves the car onto the surface to check that the pedestrian yields there. A separate 4 m platform fixture exercises two pedestrians on different floors, two on the same floor at the edge and a car on its wheels, on its side and airborne. Additional fixtures compare an 18 cm step, a sudden 42 cm drop and a continuous incline.

The bridge and neighbourhood crowds share vehicle and pedestrian contacts. A vehicle displaced by physics occupies its current floor. When two people leave the same side of a chassis, each selects a supported spot with room for their body. A second car can block an exit on that level. At the Golden Gate Bridge, both walking routes turn on the tower plates. The feet follow the east sidewalk’s floor triangles through the detour and over the span. A person beneath the bridge keeps the lower floor.

The east sidewalk regression checks both walking lines and their intervening segments at 8,530 points, with both versions of the bridge railing. It also advances 900 fixed steps at noon with each crowd setting. In the reference run each setting produced 276,133 pedestrian positions, all within 0.01 mm vertically of the sidewalk. The measurement uses the character’s foot position. The gait review checks each shoe during animation.

Local play with `--pedestrian-physics` gives a supported pedestrian near a car a dynamic capsule, and with `--struck-joints` a body on joints from a car's blow until they stand again. Its nominal mass is 75 kg, scaled with body volume. The chassis and capsule exchange impulses. After a strong impact the person can tumble, regain balance on a supporting surface and walk toward the route again. The renderer takes the pose and gait from the physical person. A regional or corridor identity follows the person when the crowd changes display order. A stacked floor is checked at the person's elevation before handoff. The default retains the previous walker presentation while the candidate awaits review.

The original Golden Gate railing and the access railing both stand beside the east sidewalk. Local players, the server and predicting clients use the bridge plates with either railing. The base multiplayer city also keeps its piers and docks when tower access is off. At the Municipal Pier regression point, the deck is at 2.897 m and the ground beneath it is at about 1.31 m.

A physical walker aims for the supported stance chosen by the crowd. The motor preserves travel along a car and removes travel into its side. If a car stands between a displaced walker and the route after an impact, the walker steers around its footprint. The motor checks the surface under the leading foot and at braking distance using the contact slope. Actual loss of support and vehicle impacts still use gravity and rigid-body contacts.

The deck-gap fixture has two platforms four metres above the ground and two metres apart. The walker stops 23 cm before the edge and can walk back. Connected surfaces in the same fixture include a 16% grade and a 12 cm step, each traversed in both directions. The stopped-sedan fixture holds the walker beside the vehicle for four seconds, then walks them alongside it and measures the return to the open route.

## Reproduce a contact issue

In local play, press **F8** at the problem spot. The play window shows the nearest named street in its title. The terminal also prints the world coordinates and file path. The JSON in `native/bench-out/` (or the selected `--out` directory) contains the player checkpoint, wheel contacts, current load and collision tile. Reopening a new checkpoint restores the saved street geometry, including the pavement repair switch, and the bridge, tunnel, harbor, marine and main house settings before building the collision world. New F8 checkpoints also restore the live weather mode, seed, world time and weather effects setting, so subsequent steps continue the same road conditions. Older checkpoints use the launch settings for fields they lack. The checkpoint restores the player and their cars. Traffic, boats and doors have their normal scene-start state.

From `native/`, use the following commands for a live checkpoint or a step-for-step scripted route. Route traces compare the quantized body and contact state after every fixed step. A mismatch reports its frame and both contact samples. New recordings also check the pavement repair switch before the first replay step. Older recordings use the street settings they contain.

```sh
./target/release/eo-app --play --physics-location bench-out/physics-location-TIMESTAMP.json
./target/release/eo-app --play --bench --no-render --segments drive_player --vehicle van --cargo-kg 600 --record-physics --out bench-out/van
./target/release/eo-app --play --bench --no-render --replay-physics bench-out/van/drive_player.trace.json --out bench-out/van-replay
cargo test --release -p eo-player --test fleet_dynamics --test collision --test harbour
cargo test --release -p eo-player --test stacked_floors --test tunnel_ground -- --nocapture
cargo test --release -p eo-player --test crest -- --nocapture
cargo test --release -p eo-app --bin eo-app bridge_road_tests -- --nocapture
cargo test --release -p eo-structures --test joins full_city_highways_and_bridge_wheel_tracks_are_continuous -- --exact --nocapture
cargo test --release -p eo-server --test determinism bridge_traffic_lanes_carry_the_same_loaded_van_on_server_and_client -- --exact --nocapture
cargo test --release -p eo-player --test collision sidewalk_corners_leave_the_us_101_exit_and_octavia_carriageways_drivable -- --exact --nocapture
cargo test --release -p eo-player --test collision saint_charles_driveway -- --nocapture
cargo test --release -p eo-player --test collision mariposa -- --nocapture
EO_AUDIT_ALL_STREET_TILES=dense cargo test --release -p eo-player --test collision continuous_streets -- --nocapture
cargo test --release -p eo-street --lib fitted_driveway_mouths -- --nocapture
EO_AUDIT_ALL_STREET_TILES=1 cargo test --release -p eo-player --test collision rendered_walkable_street_layers_have_physics_support -- --nocapture
EO_AUDIT_ALL_STREET_TILES=dense cargo test --release -p eo-player --test collision rendered_walkable_street_layers_have_physics_support -- --nocapture
cargo test --release -p eo-player --lib traffic_contact::tests -- --nocapture
cargo test --release -p eo-app --bin eo-app the_drawn_vehicle_selects_its_mass -- --nocapture
cargo test --release -p eo-app --bin eo-app rendered_floorboards_have_support -- --nocapture
cargo test --release -p eo-app --bin eo-app interior_floor_tests -- --nocapture
EO_AUDIT_ALL_TUNNEL_GROUND=1 cargo test --release -p eo-app --bin eo-app the_drawn_presidio_tunnel_approach_ground_supports_a_body -- --nocapture
cargo test --release -p eo-app --bin eo-app coastal_promenades_support_walkers_stair_traversal_and_vehicle_wheels -- --nocapture
cargo test --release -p eo-server --test determinism --test network
cargo test --release -p eo-net weather::tests -- --nocapture
cargo test --release -p eo-agents --test bores --test crowd_floors --test crowd_bodies -- --nocapture
cargo test --release -p eo-app --bin eo-app corridor_crowds_keep -- --nocapture
cargo test --release -p eo-app --bin eo-app the_drawn_golden_gate_east_sidewalk_catches -- --nocapture
cargo test --release -p eo-server --test determinism base_bridge_and_pier_floors -- --nocapture
cargo test --release -p eo-server --test network drive_range_and_hill_hold_on_filbert_street -- --nocapture
./target/release/eo-app --play --bench --segments pedestrian_crossing --frames 170 --vehicle sedan --pedestrian-physics --time-of-day 12 --weather clear --capture --out bench-out/crossing
```

The standard full-map audit samples the centre of one eligible drawn triangle per walkable layer per tile. The dense run checks every walkable triangle with at least 0.0025 m² of horizontal projected area, including faces extending beyond their owning tile. The furnished-house audit casts from the centre and near the three corners of every top-facing floorboard triangle. It casts a short ray through the drawn height using only physical street colliders. It reports the total misses and the coordinates and layer for the first twelve. The scripted driver exercises a particular city route. Inspect the frame budget separately from the physical assertions. The test fixtures exercise axle loads, braking, lateral grip, a legal kerb, free fall, parked cars outside the collision stream, and the first step onto a cold upper floor. The full city includes other routes and levels with different geometry.

## Physics acceptance plan

Use the same fixed 60 Hz inputs for a repeatable drive, a busy street and a multiplayer replay. Start with the three vehicle loads, smooth crest and dip, kerb, stacked floors and cold tile boundary. A seam must preserve forward momentum, a dropped body must land on the visible surface below it, and an airborne vehicle must follow its takeoff velocity under gravity and drag. Repeat the named city routes after those controlled cases pass. Press F8 to turn a newly reported location into a repeatable starting point.

1. Validate the sedan against the same model year and transmission, and the van against the naturally aspirated ten-speed configuration. Compare acceleration, emergency braking and steady-state cornering. Validate traffic axle loads and driven-wheel torque against instrumented runs, including loading and unloading a city bus. Repeat with documented loads and tire conditions. Use measured wet skidpad runs to check the wet-road estimates and validate the van at its cornering limit and repeat the sedan comparison with the exact reference configuration.
2. Apply the floorboard comparison used at 21 Beaver Street to additional authored interiors, restorable doors and moving supports. For each stacked floor, check walking across a seam, landing from above, walking underneath and stepping beyond the actual edge. The moving-roof regressions cover a standing rider, departure velocity and crossing an unloaded boundary while riding or airborne. Extend these cases to transfers between two independently moving supports. Keep coordinates and the first divergent step for each failure.
3. Exercise multiplayer traffic, moving supports and weather with simultaneous players. Compare predicted and authoritative contact states during impacts, reconnection and changes in weather. Confirm the dedicated shoreline and water column against local play before accepting marine parity.
4. Exercise pedestrian encounters on measured sidewalks, at corners and at crossings. Record pairs approaching head-on, overtaking, joining a queue, passing an on-foot player and standing on different elevations at the same map position. Measure foot clearance, horizontal capsule overlap and time to clear the encounter. Repeat in crowds and as characters move into and out of the nearby interaction area. Use the covered bridge and neighbourhood encounters to check approach speed, deceleration and time to clear a vehicle in a moving queue. Use the recordings to check foot sliding, joint motion during a fall and visible recovery. The current impact body is a single capsule, or thirteen parts with `--struck-joints`.
5. Repeat the route recordings and the full 1080p benchmark on an idle target machine. The player step budgets are 0.5 ms median and 2 ms worst. The complete frame must meet the repository's 10 ms median, p95 and worst-frame targets on every path. The two independent review rounds in the [visual quality gate](VISUAL_QUALITY_GATE.md) are the release criterion for the AAA claim.
