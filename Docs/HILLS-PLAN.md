# San Francisco terrain and planting references

The identifiers below occur in source comments. They describe features
and data sources. See the [native guide](../native/README.md) for cache
files, switches and build commands.

| ID | What the code refers to |
| --- | --- |
| H0 | Reference views of nine hills and the Moscone roof from ground level and the air |
| H1 | Meadow cover blended into the ground |
| H2 | Broad changes in ground colour derived from NAIP aerial imagery |
| H3 | Local relief from the USGS 3DEP 1 m elevation survey sampled on 2 m patches |
| H4 | Roof decks mistaken for terrain in the survey, including Moscone Center South. The correction belongs to the ground shared by streets, collision and planting. |
| H6a | NAIP vegetation classes for open land and parks |
| H6b | Annual grassland, including the standing canopy and seasonal litter |
| H6c | Canopy coverage, measured tree crowns and inferred species |
| H7 | Bedrock classes from USGS maps MF-2337, OF 98-354 and MF-2342 |
| H7b | Scanned rock outcrops placed by bedrock class |

## H6c survey notes

The original USGS 3DEP lidar extraction recorded 16,187 crowns at McLaren,
Bernal Heights, Twin Peaks, Mount Davidson, Glen Canyon, Corona Heights,
Bayview Hill, Lands End and Golden Gate Park west of 122.49° W. The
measurements describe position, height and crown radius. Species are
inferred. The current extraction statistics live in the tree cache header.

The park mix draws on SF Recreation and Park’s *Significant Natural
Resource Areas Management Plan* (2006), forest acres by type, and park
accounts. The original figures used for planting were as follows.

- Mount Davidson had 29.96 of 30.06 forest acres in blue gum. Bayview Hill
  had 17.11 of 17.16.
- Glen Canyon had 15.36 of 17.22 forest acres in blue gum and 10.03 acres
  of willow scrub along Islais Creek.
- McLaren had 29.42 acres of mixed exotic forest and 25.67 of blue gum.
- The west end of Golden Gate Park included cypress (24%), pine (17%)
  and eucalyptus (20%). Lands End has wind-exposed cypress and pine.
  Corona Heights has pine-heavy mixed forest.
