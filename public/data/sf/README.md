# San Francisco data

The files in this directory are tracked in Git and read by the game at runtime.
They were produced by the project's earlier data pipeline; those generator
scripts are not part of this repository, but each file records its generator,
inputs and digests in its own metadata or in the NOTICE file beside it. Keep the
NOTICE files with the data when you redistribute it.

| File | What it is | Licence | Notice |
| --- | --- | --- | --- |
| `sf-city.json.gz` | Roads, OSM building footprints, signals, sidewalks, crossings, street points, rail ways and the land boundary, in world metres | ODbL 1.0 (© OpenStreetMap contributors); shoreline and civic street attributes from DataSF under PDDL 1.0; USGS 3DEP (public domain) for bridge ends | `sf-city.NOTICE.txt`; sources in `meta.sources` |
| `sf-footprint-supplement.json` | 276 extra building footprints with address, height and assessor attributes | PDDL 1.0 (DataSF Building Footprints and Assessor roll) | `sf-footprint-supplement.NOTICE.txt` |
| `sf-footprints.json.gz` | Citywide building footprints and heights the OSM extract leaves out | PDDL 1.0 (DataSF Building Footprints) | `sf-footprints.NOTICE.txt` |
| `sf-building-record.json.gz` | One record per building footprint: lidar height and roof statistics, assessor roll, ground-floor use and frontage, each with its confidence (BU2) | ODbL 1.0 (OSM-derived keys and tags) with PDDL 1.0 (DataSF Building Footprints, Assessor roll) | `sf-building-record.NOTICE.txt` |
| `sf-elevation.bin.gz` | Ground and seabed elevation, 8 m grid, NAVD88 | Public domain (USGS 3DEP, NOAA NCEI CUDEM) | `sf-elevation.NOTICE.txt` |
| `golden-gate-park-relief.bin.gz` | Blue Heron Lake bare-earth elevation, 1 m grid, NAVD88 | Public domain (USGS 3DEP) | `golden-gate-park-relief.NOTICE.txt` |
| `sf-land-cover.bin.gz` | Land-cover classes for unmapped open ground | CC BY 4.0 (ESA WorldCover), attribution required | `sf-land-cover.NOTICE.txt` |
| `sf-lots-parks.json.gz` | Surface car parks, green areas and inland water | ODbL 1.0 (© OpenStreetMap contributors) | `sf-lots-parks.NOTICE.txt` |
| `sf-park-trees.bin.gz` | The trees of every mapped green outside Golden Gate Park, measured from the 2 m height map (top, height, crown radius; the USGS 1 m bare-earth DEM, public domain, takes rock edges out), with each park's species mix; read with `--measured-canopy` (built by `native/tools/build-park-trees.py`) | ODbL 1.0 (OpenStreetMap greens and footprints), with the CC BY 4.0 height map | `sf-park-trees.NOTICE.txt` |
| `sf-map-citywide.json.gz` | Citywide map cartography (pause map, corner map, GPS) | ODbL 1.0, with PDDL 1.0 and public-domain inputs | `sf-map-citywide.NOTICE.txt` |
| `sf-storm-drains.json.gz` | Street storm drains | PDDL 1.0 (DataSF / SFPUC) | `sf-storm-drains.NOTICE.txt` |
| `sf-tree-sizes.json.gz` | Street trees: position, species, trunk diameter (DBH), plot, site, planting date; built by `scripts/world-data/build-sf-tree-sizes.py` | PDDL 1.0 (DataSF / SF Public Works) | `sf-tree-sizes.NOTICE.txt` |
| `sf-tree-allometry.json` | Urban Tree Database equations (crown diameter and height from DBH) for the list's species, and each species' match; built by the same script | U.S. Government work (USDA Forest Service RDS-2016-0005), citation requested | `sf-tree-allometry.NOTICE.txt` |
| `sf-street-survey.json.gz` | Kerbside parking regulation stretches (allowed or banned) and on-street meters, and the mid-block signals, beacons and flashers, in world metres (built by `scripts/world-data/build-sf-street-survey.py`) | PDDL 1.0 (DataSF / SFMTA) | `sf-street-survey.NOTICE.txt` |
| `sf-parking.json.gz` | Parking supply: publicly available on-street spaces per street segment (2008-2014 census), the city's garages and lots with capacity, every meter with its use (cap colour) and whether it is in a lot, each regulated kerb stretch with its rule, hours, time limit and permit areas, and the blue zone signs, in world metres (built by `scripts/world-data/build-sf-parking.py`) | PDDL 1.0 (DataSF / SFMTA) | `sf-parking.NOTICE.txt` |
| `sf-parking-osm.json.gz` | OSM street parking on each side of a street (parallel, diagonal or perpendicular; in the lane, on the kerb or in a bay; restriction), individually mapped stalls, garage entrances and car parks mapped as a point, in world metres (built by `scripts/world-data/build-sf-parking-osm.py`) | ODbL 1.0 (© OpenStreetMap contributors) | `sf-parking-osm.NOTICE.txt` |
| `sf-lot-survey.json.gz` | How the city's open-air car parks are laid out, measured from the stalls OSM maps one by one: per stall angle the drive aisle, stall depth and spacing (quartiles), and per lot holding mapped stalls its row direction and angle (built by `scripts/world-data/build-sf-lot-survey.py`; read by `--lot-surface`) | ODbL 1.0 (© OpenStreetMap contributors) | `sf-lot-survey.NOTICE.txt` |
| `sf-garages.json.gz` | The city's parking garages among the game's buildings: kind (multi-storey, underground, rooftop), the OSM entrances at their walls, the SFMTA capacity where the city runs them, and the floor-to-floor surveyed from the garages that record height and levels (built by `scripts/world-data/build-sf-garages.py`; read by `--garage-structures`) | ODbL 1.0 (© OpenStreetMap contributors), with DataSF PDDL 1.0 inputs | `sf-garages.NOTICE.txt` |
| `sf-bikeways.json.gz` | Each street segment's bike facilities (class, direction, contraflow, buffer, raised, barrier, green paint) with their lines, in world metres (built by `scripts/world-data/build-sf-bikeways.py`) | PDDL 1.0 (DataSF / SFMTA) | `sf-bikeways.NOTICE.txt` |
| `sf-pavement.json.gz` | Each street segment's Pavement Condition Index and latest resurfacing date, with its line, in world metres (built by `scripts/world-data/build-sf-pavement.py`) | PDDL 1.0 (DataSF / SF Public Works) | `sf-pavement.NOTICE.txt` |
| `house-plans.json` | Floor-plan templates for walk-in houses: thirteen typical layouts by archetype, rooms, doorways, windows and stairs per storey, 1:1 (built by `scripts/house-plans/build-house-plans.py`) | Apache-2.0 (the project's own; drafted, not surveyed) | `house-plans.NOTICE.txt` |
| `building-metadata/v1/` | Per-building use and ground-floor unit categories for the extract's buildings (SoMa pilot areas and citywide) | DataSF PDDL 1.0, OSM ODbL 1.0, SF Planning CC0 1.0 | sources in its `index.json` |
| `building-metadata/v1-pack/` | The same categories citywide, including the DataSF footprint-pack lots | DataSF PDDL 1.0, OSM ODbL 1.0, SF Planning CC0 1.0 | sources in its `index.json` |

The building-metadata packs store categories only: no business names, brands
or operators. Inputs, their sha256 digests and licences are listed in each
pack's `index.json`.

The [park relief generator](../../../native/tools/build-park-relief.py) uses
the exact 3DEP source tile pinned in the notice. Park and lake boundaries and
path alignments use the existing OpenStreetMap extract. The authored bridge
and windmill exteriors use the [Golden Gate Park National Register nomination](https://npgallery.nps.gov/GetAsset/c1fdf718-784e-42c5-92fd-055bc965e42b).
The greenhouse form and height follow the [Conservatory of Flowers designation](https://npgallery.nps.gov/GetAsset/fde34672-6158-4eee-baa7-b3a579511d47)
and [SF Planning case 2014.0690A](https://commissions.sfplanning.org/hpcpackets/2014.0690A.pdf).

Files derived from OpenStreetMap are Derivative Databases under the Open
Database License 1.0 (https://opendatacommons.org/licenses/odbl/1-0/). Any
public use must keep the "© OpenStreetMap contributors" attribution and share
derivative databases under the ODbL.


The opt-in Golden Gate Park canopy combines SF Planning’s mapped tree cover with a 2 m USGS-derived height-above-ground raster. Each record stores a crown peak, height, two horizontal radii and orientation. A segmented crown can cover several trees. Mapped palms use recorded stem sites when a crown matches. Other species and trunk positions are inferred. [Deterministic builder](../../../native/tools/build-park-canopy.py) · [Source snapshots, licences and hashes](golden-gate-park-canopy.NOTICE.txt)


The Conservatory flowerbed outlines retain their OSM way identifiers. The garden also includes an 18-step flight and two landings derived from OSM centerlines and USDA NAIP pavement-width estimates. The park composes the seasonal planting at runtime. [Bed builder](../../../native/tools/build-conservatory-beds.py) · [Data notice](conservatory-garden.NOTICE.txt)

The park trail mesh joins tagged pedestrian ways by finish and clips the result against the street plan, structures and lakes. The planting mask and walkable triangles share that footprint. [Trail builder](../../../native/tools/build-park-trails.py) · [Inputs, licences and checksums](golden-gate-park-trails.NOTICE.txt)

The optional park ground-cover field records overhead tree cover and relative open-ground greenness at 4 m spacing. Greenness comes from red and near-infrared USDA NAIP samples collected in May 2022. Dense canopy, dark pixels and insufficient open-ground samples carry an explicit missing value. Turf and litter colours are inferred. The two channels, inputs and hashes are documented in [the ground field notice](golden-gate-park-ground.NOTICE.txt). Rebuild with `native/tools/build-park-ground.py SOURCE_DIRECTORY`.

The aerial ground material field uses the same surveys on a one-metre grid. It stores vegetation response, local reflectance variation, warm soil colour and an observation weight. Lower resolutions average all four channels over the same geographic extent. Closed canopy and shadowed ground use the mapped land cover at runtime. Rebuild with `native/tools/build-park-ground.py SOURCE_DIRECTORY --material`. [Material field provenance](golden-gate-park-surface.NOTICE.txt)

The optional habitat pack fits overlapping tree crowns against the 2 m height and canopy surveys. It places inferred woodland and littoral growth forms using mapped land use and the May 2022 vegetation signal. [Habitat builder](../../../native/tools/build-park-habitat.py) · [Inputs and format](golden-gate-park-habitat.NOTICE.txt)

The park pavement survey records midblock motor-road widths and signed path-edge offsets. SFMTA curb lines supply curb pairs. Tagged OSM widths and visible verges in 60 cm USDA imagery supplement the path measurements. The surveyed trail pack uses those offsets in the same coordinate system as the street plan. [Survey builder](../../../native/tools/build-park-widths.py) · [Width sources and hashes](golden-gate-park-widths.NOTICE.txt) · [Surveyed trail provenance](golden-gate-park-surveyed-trails.NOTICE.txt)

From the repository root, rebuild the two surveyed outputs with the source directory holding the pinned NAIP tiles and the original city PBF. The optional fetch downloads the two curb snapshots and verifies their digests.

```sh
python3 native/tools/build-park-widths.py "$PARK_SOURCE_DIR" "$SF_OSM_PBF" --fetch-curbs
python3 native/tools/build-park-trails.py --survey-widths
```

The lake mesh stores horizontal distance to the nearest bank, including islands. The water shader infers a shallow fringe from that distance. [Lake builder](../../../native/tools/build-park-lakes.py) · [Source notice](golden-gate-park-lakes.NOTICE.txt)

The Polo Fields upper running and riding track uses two mapped boundaries and a one-metre coverage and soil-brightness field. Rebuild with `python native/tools/build-polo-upper-track.py /path/to/off-repository/surveys` from the repository root. The directory contains `osm-polo-track-r7002077.xml` from the OpenStreetMap relation’s full API endpoint and the pinned USDA tile. [Builder](../../../native/tools/build-polo-upper-track.py) · [Inputs, hashes and licence](golden-gate-park-upper-track.NOTICE.txt)

Add `--worn-edges` to the Polo Fields builder to generate the separate mineral-to-turf material field. It also requires the pinned above-ground height raster in the survey directory. [Wear measurements and attribution](golden-gate-park-upper-wear.NOTICE.txt)

The Polo Fields hedge stores oriented portions of low canopy, surface samples and a connected branch graph in ground-relative centimetres. Regenerate it with `uv run --no-project --with 'laspy[lazrs]' --with pyproj --with scipy --with rasterio --with shapely --with scikit-image python native/tools/build-polo-hedge.py /path/to/off-repository-surveys --fetch` from the repository root. Supply the same pinned OSM XML and USDA tile as the upper-track builder. The fetch switch restores the 360 selected lidar objects into the survey directory. A fifth flightline is held out of the reconstruction for comparison. [Source hashes](../../../native/assets/polo-perimeter-lidar.json) · [Attribution and output digest](golden-gate-park-polo-hedge.NOTICE.txt)

The Polo Fields cycling oval retains the full nodes from both directed asphalt ways. Run `uv run --python 3.13 python native/tools/build-polo-cycle-alignment.py /path/to/off-repository/surveys` with the two full OSM way XML files named `osm-polo-cycling-476283407.xml` and `osm-polo-cycling-476283408.xml`. [Mapping and licence](golden-gate-park-cycle-alignment.NOTICE.txt)

The cycling oval’s ground profile uses the locked USGS San Francisco B23 bare-earth tile and the full mapped oval. Run `uv run --python 3.12 --with rasterio==1.4.3 --with numpy==2.2.6 python native/tools/build-polo-cycle-grade.py /path/to/USGS_1M_10_x54y419_CA_SanFrancisco_B23.tif`. [Ground data and attribution](golden-gate-park-cycle-grade.NOTICE.txt)
