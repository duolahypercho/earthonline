//! Mission Dolores Park surveyed hardscape and landscape architecture.
//!
//! Builds terrain-conforming 3D park geometry for San Francisco's Mission
//! Dolores Park (bounded by 18th St, 20th St, Church St, and Dolores St)
//! from OpenStreetMap (ODbL, `external/osm/SanFrancisco.osm.gz`, park way
//! 23871270) and USGS 3DEP 1 m DEM elevation measurements (public domain,
//! `USGS_1M_10_x55y418_CA_SanFrancisco_B23.tif`).
//!
//! Every horizontal coordinate below is stored in the city's 1:1 surveyed
//! projection (`x` east, `z` south, metres from 37.778 N, 122.4194 W) and
//! transformed onto the runtime ground plan via `eo_data::groundscale::plan`.
//! Vertical dimensions (railings, kerbs, bench seats, lamp standards, fence
//! heights, bridge truss depth) remain true 1:1 architectural metres.
//!
//! Kill switch: `--no-dolores-park` disables all geometry, lights, and
//! restroom building claims, cleanly restoring previous output.

use crate::data::Material;
use crate::geometry::{ALL, MeshArrays, NO_BOTTOM, Rgb, V3, srgb_hex};
use crate::set::{Draw, Landmark, Role, Structure, plain_material};
use crate::LandmarkLight;
use std::f64::consts::TAU;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU8, Ordering};

/// Command-line kill switch (`eo-app --no-dolores-park`) restoring previous output.
pub const SWITCH: &str = "--no-dolores-park";

/// Interior park pavilion building footprints claimed by this module (the two
/// `h=0` SF Rec & Park restroom/clubhouse pavilions in `sf-city.json.gz`:
/// OSM ways 408445907 and 1061951136).
pub const CLAIMED_BUILDINGS: &[&str] = &["408445907", "1061951136"];

// 0 = read CLI args, 1 = forced off, 2 = forced on (for deterministic unit tests).
static OVERRIDE: AtomicU8 = AtomicU8::new(0);

pub fn set_enabled(on: bool) {
    OVERRIDE.store(if on { 2 } else { 1 }, Ordering::Relaxed);
}

pub fn clear_override() {
    OVERRIDE.store(0, Ordering::Relaxed);
}

/// Whether Mission Dolores Park hardscape is enabled (`--no-dolores-park` turns it off).
pub fn enabled() -> bool {
    match OVERRIDE.load(Ordering::Relaxed) {
        1 => false,
        2 => true,
        _ => {
            static CLI_ON: OnceLock<bool> = OnceLock::new();
            *CLI_ON.get_or_init(|| !std::env::args().any(|a| a == SWITCH))
        }
    }
}

/// Result of building Mission Dolores Park's hardscape.
#[derive(Clone, Debug, Default)]
pub struct DoloresPark {
    pub structures: Vec<Structure>,
    pub wire_landmark: Option<Landmark>,
    pub lights: Vec<LandmarkLight>,
    pub walk_faces: Vec<[[f32; 3]; 3]>,
    pub barrier_faces: Vec<[[f32; 3]; 3]>,
    pub triangles: usize,
}

// ---------------------------------------------------------------------------
// Surveyed coordinates (1:1 metres, OpenStreetMap `SanFrancisco.osm.gz`)
// ---------------------------------------------------------------------------

/// Park outer boundary (OSM way/23871270).
const PARK_RING: &[[f64; 2]] = &[
    [-771.42, 1851.23],
    [-786.51, 1859.93],
    [-761.37, 2190.31],
    [-760.23, 2193.63],
    [-756.97, 2194.99],
    [-574.17, 2182.59],
    [-600.34, 1838.41],
];

/// Helen Diller Playground sunken bowl perimeter (OSM way/276125152, 72 pts).
const PLAYGROUND_RING: &[[f64; 2]] = &[
    [-636.30, 2113.15], [-634.23, 2115.83], [-632.27, 2118.79], [-630.67, 2121.67],
    [-629.19, 2124.82], [-628.07, 2128.23], [-627.34, 2131.14], [-626.77, 2134.34],
    [-626.52, 2137.76], [-626.78, 2140.44], [-627.47, 2143.39], [-628.35, 2145.81],
    [-629.59, 2148.31], [-632.82, 2151.17], [-634.07, 2152.61], [-636.47, 2154.52],
    [-638.85, 2156.22], [-641.56, 2157.55], [-644.33, 2158.43], [-646.97, 2159.02],
    [-650.02, 2159.30], [-652.89, 2159.16], [-655.81, 2158.87], [-658.24, 2158.85],
    [-660.51, 2159.33], [-662.79, 2160.27], [-664.99, 2160.97], [-667.29, 2161.01],
    [-669.48, 2160.51], [-671.25, 2159.45], [-672.78, 2158.16], [-673.95, 2156.57],
    [-674.73, 2154.47], [-674.94, 2152.37], [-674.67, 2150.42], [-673.81, 2148.10],
    [-672.55, 2145.99], [-672.31, 2144.94], [-672.47, 2143.80], [-673.00, 2142.66],
    [-673.73, 2141.77], [-675.20, 2140.50], [-677.33, 2138.62], [-679.77, 2136.13],
    [-681.77, 2133.66], [-683.74, 2130.78], [-685.41, 2128.03], [-686.75, 2125.28],
    [-687.80, 2122.66], [-688.42, 2120.17], [-688.78, 2117.44], [-688.77, 2115.05],
    [-688.45, 2112.85], [-687.62, 2110.47], [-686.39, 2108.27], [-685.11, 2106.40],
    [-683.58, 2104.81], [-681.65, 2103.38], [-679.58, 2102.23], [-676.88, 2101.27],
    [-673.78, 2100.61], [-670.46, 2100.21], [-667.01, 2100.11], [-663.68, 2100.30],
    [-660.47, 2100.67], [-657.05, 2101.23], [-653.84, 2102.02], [-650.50, 2103.25],
    [-647.52, 2104.60], [-644.28, 2106.32], [-641.31, 2108.26], [-638.61, 2110.59],
];

/// Crescent sandpit inside Helen Diller Playground (OSM way/1061951138).
const SANDPIT_RING: &[[f64; 2]] = &[
    [-667.69, 2107.58], [-667.31, 2105.69], [-667.94, 2103.87], [-669.40, 2102.61],
    [-671.30, 2102.23], [-673.13, 2102.86], [-674.41, 2104.31], [-674.78, 2106.20],
    [-674.15, 2108.02], [-672.69, 2109.29], [-670.79, 2109.65], [-671.19, 2107.42],
    [-670.56, 2106.22], [-669.39, 2106.25],
];

/// Concrete walkways `(width_m, points)` from OpenStreetMap `highway=footway`.
struct WalkSpec {
    width_m: f64,
    pts: &'static [[f64; 2]],
}

const PLAYGROUND_WEST_RIM_WALK: &[[f64; 2]] = &[
    // OSM way/275354768: sweeps around west & north rim of Helen Diller Playground
    [-668.77, 2147.14], [-671.48, 2145.42], [-674.02, 2143.60], [-676.28, 2141.75],
    [-678.47, 2139.82], [-681.01, 2137.23], [-683.11, 2134.64], [-685.14, 2131.68],
    [-686.87, 2128.81], [-688.27, 2125.94], [-689.38, 2123.16], [-690.06, 2120.48],
    [-690.45, 2117.55], [-690.44, 2114.93], [-690.07, 2112.45], [-689.15, 2109.80],
    [-687.81, 2107.40], [-686.41, 2105.36], [-684.69, 2103.57], [-682.55, 2101.99],
    [-680.27, 2100.73], [-677.34, 2099.68], [-674.06, 2098.98], [-670.58, 2098.56],
    [-666.99, 2098.46], [-663.54, 2098.65], [-660.24, 2099.04], [-656.71, 2099.61],
    [-653.35, 2100.44], [-649.87, 2101.72], [-646.78, 2103.12], [-643.43, 2104.91],
    [-640.32, 2106.92], [-637.25, 2109.43], [-634.44, 2112.27],
];

const PLAYGROUND_SE_CURVE_WALK: &[[f64; 2]] = &[
    // OSM way/275354771: east/SE curved terrace walk from Dolores St to playground
    [-584.31, 2094.12], [-587.61, 2094.34], [-587.35, 2098.47], [-587.17, 2102.18],
    [-587.07, 2106.19], [-587.15, 2109.81], [-587.49, 2113.81], [-588.04, 2117.62],
    [-588.86, 2121.05], [-589.99, 2124.23], [-591.63, 2126.96], [-593.51, 2129.36],
    [-595.86, 2131.44], [-598.37, 2132.92], [-601.37, 2133.79], [-604.31, 2134.12],
    [-607.18, 2133.88], [-610.15, 2133.24], [-612.83, 2132.07], [-615.65, 2130.58],
    [-618.55, 2128.55], [-621.29, 2126.32], [-623.70, 2124.18], [-626.12, 2121.85],
    [-628.37, 2119.55], [-630.43, 2117.16], [-632.40, 2114.81], [-634.44, 2112.27],
    [-636.28, 2109.56], [-637.54, 2107.44], [-639.11, 2104.34], [-640.42, 2101.30],
    [-641.49, 2098.33], [-642.42, 2095.50], [-643.38, 2092.21], [-644.23, 2088.75],
];

const WALKWAYS: &[WalkSpec] = &[
    // Playground sweeping west & north rim (hero foreground curve)
    WalkSpec { width_m: 3.1, pts: PLAYGROUND_WEST_RIM_WALK },
    // Playground north connector spur (OSM way/275354767)
    WalkSpec {
        width_m: 2.7,
        pts: &[
            [-653.35, 2100.44], [-651.76, 2100.42], [-650.17, 2100.23], [-648.71, 2099.76],
            [-647.46, 2098.90], [-646.29, 2097.79], [-645.41, 2096.30], [-644.80, 2094.69],
            [-644.43, 2092.80], [-644.25, 2090.82], [-644.23, 2088.75],
        ],
    },
    // East / SE curved terrace walkway (OSM way/275354771)
    WalkSpec { width_m: 2.8, pts: PLAYGROUND_SE_CURVE_WALK },
    // SE restroom connector loop (OSM way/1061937256): evenly spaced generous-radius
    // arc sweeping smoothly past the restroom forecourt into `PLAYGROUND_SE_CURVE_WALK`
    // with zero sharp polygonal bend kink or ribbon overhang.
    WalkSpec {
        width_m: 2.4,
        pts: &[
            [-630.43, 2117.16], [-629.00, 2121.10], [-627.30, 2125.40], [-625.55, 2129.70],
            [-623.80, 2134.00], [-622.20, 2137.70], [-620.30, 2139.85], [-617.75, 2140.25],
            [-615.10, 2139.00], [-612.85, 2136.70], [-610.85, 2134.00],
        ],
    },
    // Mid-hill N-S sweeping walkway from 19th St promenade to playground (OSM way/393302710)
    WalkSpec {
        width_m: 3.0,
        pts: &[
            [-644.23, 2088.75], [-646.84, 2079.49], [-648.58, 2069.51], [-649.80, 2057.10],
            [-650.10, 2049.95], [-649.87, 2046.04], [-649.63, 2041.51], [-649.34, 2037.30],
            [-649.28, 2034.22], [-649.53, 2030.02], [-650.15, 2023.52], [-650.54, 2020.10],
            [-651.22, 2007.64],
        ],
    },
    // Lower-lawn sweeping S-curve walkway to 18th St / clubhouse (OSM way/408445905)
    WalkSpec {
        width_m: 3.0,
        pts: &[
            [-651.22, 2007.64], [-651.06, 2004.19], [-651.42, 2001.53], [-652.38, 1998.87],
            [-653.84, 1995.56], [-655.08, 1993.35], [-656.58, 1991.38], [-659.02, 1988.56],
            [-660.99, 1986.65], [-663.34, 1984.68], [-665.48, 1983.33], [-667.87, 1982.17],
            [-670.17, 1981.36], [-672.68, 1980.71], [-675.11, 1980.40], [-691.67, 1979.35],
            [-699.46, 1978.41], [-703.07, 1977.51], [-706.76, 1976.21], [-710.36, 1974.53],
            [-713.72, 1972.51], [-717.37, 1969.60], [-720.72, 1966.49], [-724.38, 1961.70],
            [-727.20, 1957.00], [-733.52, 1938.21], [-734.48, 1933.57], [-734.98, 1928.41],
            [-735.98, 1918.07], [-738.81, 1914.75], [-742.34, 1911.77], [-745.99, 1909.87],
            [-749.64, 1908.47],
        ],
    },
    // West hillside north promenade along J-Church tracks (OSM way/28256362)
    WalkSpec {
        width_m: 3.1,
        pts: &[
            [-768.85, 1853.16], [-764.92, 1863.56], [-761.97, 1870.50], [-757.97, 1880.92],
            [-754.28, 1891.15], [-751.78, 1900.19], [-749.64, 1908.47], [-747.35, 1937.91],
            [-742.27, 1988.36], [-741.64, 1998.69], [-740.80, 2014.03],
        ],
    },
    // West hillside south promenade to 20th St (OSM way/110475647)
    WalkSpec {
        width_m: 3.1,
        pts: &[
            [-740.05, 2027.79], [-738.74, 2046.50], [-737.58, 2053.82], [-737.21, 2061.17],
            [-736.79, 2071.07], [-736.55, 2082.46], [-737.18, 2093.52], [-739.59, 2117.82],
            [-740.47, 2130.43], [-739.89, 2142.97], [-740.42, 2159.78], [-740.59, 2172.36],
            [-740.57, 2174.21], [-739.92, 2187.61], [-739.74, 2190.47],
        ],
    },
    // West promenade bridge landing connector (OSM way/110475651 + way/36328157)
    WalkSpec { width_m: 3.0, pts: &[[-740.64, 2016.96], [-740.40, 2021.23], [-740.18, 2025.33]] },
    WalkSpec { width_m: 3.0, pts: &[[-747.04, 2021.71], [-740.40, 2021.23], [-736.37, 2020.94]] },
    // SW Viewpoint overlook curve (OSM way/396098238)
    WalkSpec {
        width_m: 3.0,
        pts: &[
            [-740.57, 2174.21], [-738.91, 2174.31], [-737.49, 2174.59], [-735.70, 2175.19],
            [-733.18, 2176.47], [-730.85, 2178.41], [-729.33, 2180.61], [-728.19, 2183.49],
            [-727.38, 2186.62],
        ],
    },
    // Central 19th St E-W twin promenades (OSM ways 1106034646, 1106034647, 1061959310, 1061959311)
    WalkSpec { width_m: 2.8, pts: &[[-725.37, 2013.54], [-688.84, 2010.83]] },
    WalkSpec { width_m: 2.8, pts: &[[-725.14, 2025.26], [-687.97, 2022.35]] },
    WalkSpec { width_m: 2.8, pts: &[[-669.95, 2009.16], [-651.22, 2007.64], [-611.14, 2004.81], [-608.75, 2002.31]] },
    WalkSpec { width_m: 2.8, pts: &[[-668.99, 2021.05], [-650.54, 2020.10], [-609.85, 2016.88], [-607.83, 2015.17]] },
    // Central 19th St circular plaza ring (OSM way/1061959307)
    WalkSpec {
        width_m: 2.8,
        pts: &[
            [-689.91, 2013.83], [-690.07, 2016.75], [-689.45, 2019.59], [-687.97, 2022.35],
            [-685.45, 2024.90], [-682.02, 2026.56], [-678.23, 2026.98], [-674.52, 2026.10],
            [-671.32, 2024.06], [-668.99, 2021.05], [-667.92, 2018.10], [-667.74, 2014.97],
            [-668.43, 2011.90], [-669.95, 2009.16], [-672.73, 2006.58], [-676.22, 2005.06],
            [-680.02, 2004.80], [-683.69, 2005.80], [-686.80, 2007.98], [-688.84, 2010.83],
            [-689.91, 2013.83],
        ],
    },
    // West Hidalgo statue plaza loops (OSM ways 1061937236, 1061937237, 276118905, 1061937226, 1061937235, 1061937242)
    WalkSpec {
        width_m: 2.6,
        pts: &[
            [-742.27, 1988.36], [-738.73, 1994.75], [-736.14, 2000.44], [-731.71, 2005.75],
            [-727.67, 2009.96], [-726.92, 2011.13], [-725.37, 2013.54], [-724.64, 2016.11],
            [-724.25, 2018.88], [-724.51, 2022.08], [-725.14, 2025.26], [-725.98, 2027.95],
        ],
    },
    WalkSpec {
        width_m: 2.6,
        pts: &[
            [-737.58, 2053.82], [-735.78, 2050.67], [-733.72, 2043.96], [-731.39, 2038.45],
            [-728.29, 2032.47], [-726.41, 2029.18], [-725.98, 2027.95],
        ],
    },
    WalkSpec {
        width_m: 2.4,
        pts: &[
            [-735.76, 2017.05], [-736.20, 2018.36], [-736.38, 2019.65], [-736.37, 2020.94],
            [-736.23, 2022.07], [-735.95, 2023.08], [-735.47, 2024.25],
        ],
    },
    WalkSpec { width_m: 2.4, pts: &[[-725.98, 2027.95], [-727.98, 2027.97], [-728.98, 2027.97]] },
    WalkSpec { width_m: 2.4, pts: &[[-726.92, 2011.13], [-728.92, 2011.69], [-729.85, 2011.96]] },
    WalkSpec { width_m: 2.4, pts: &[[-732.82, 2013.35], [-733.47, 2013.86], [-734.35, 2014.76]] },
    // East 19th/Dolores Liberty Bell terrace plaza (OSM ways 110475656, 1061937244, 1061937245, 1061937247, 1061937248, 1061937250, 1061951144)
    WalkSpec { width_m: 2.8, pts: &[[-608.75, 2002.31], [-600.62, 2001.71], [-600.38, 2004.88], [-599.91, 2011.23], [-597.96, 2011.09]] },
    WalkSpec { width_m: 2.8, pts: &[[-599.91, 2011.23], [-599.66, 2014.56], [-599.39, 2018.24], [-607.56, 2018.84], [-609.85, 2016.88]] },
    WalkSpec { width_m: 2.6, pts: &[[-599.39, 2018.24], [-590.15, 2017.56]] },
    WalkSpec { width_m: 2.6, pts: &[[-600.62, 2001.71], [-591.41, 2001.02]] },
    WalkSpec { width_m: 2.4, pts: &[[-599.66, 2014.56], [-604.84, 2014.95]] },
    WalkSpec { width_m: 2.4, pts: &[[-600.38, 2004.88], [-605.57, 2005.27]] },
    WalkSpec { width_m: 2.4, pts: &[[-611.14, 2004.81], [-608.52, 2005.48]] },
    WalkSpec { width_m: 2.8, pts: &[[-593.93, 2010.79], [-590.68, 2010.54], [-581.72, 2009.89]] },
    WalkSpec { width_m: 2.6, pts: &[[-769.18, 2023.33], [-763.69, 2022.92]] },
    // Lower north sports-court walkways (OSM ways 355812946, 355812945, 355812939, 1061937228)
    WalkSpec {
        width_m: 3.0,
        pts: &[
            [-591.00, 1888.69], [-596.86, 1889.05], [-598.38, 1889.15], [-599.92, 1889.23],
            [-658.14, 1894.38], [-709.14, 1897.97], [-713.57, 1899.73], [-720.36, 1904.22],
            [-726.98, 1909.49], [-731.53, 1913.56], [-735.98, 1918.07],
        ],
    },
    WalkSpec { width_m: 2.8, pts: &[[-662.43, 1845.09], [-658.14, 1894.38]] },
    WalkSpec { width_m: 2.6, pts: &[[-711.98, 1849.17], [-711.24, 1862.39]] },
    WalkSpec { width_m: 2.6, pts: &[[-711.04, 1865.38], [-709.14, 1897.97]] },
    WalkSpec { width_m: 2.4, pts: &[[-769.35, 1865.49], [-774.44, 1853.61]] },
    WalkSpec { width_m: 2.4, pts: &[[-774.49, 1858.28], [-771.00, 1866.21], [-769.35, 1865.49], [-768.29, 1865.03], [-764.92, 1863.56]] },
];

/// Concrete staircases `(width_m, step_count, pts)` from OSM `highway=steps`.
struct StairSpec {
    width_m: f64,
    steps: usize,
    pts: &'static [[f64; 2]],
}

const STAIRS: &[StairSpec] = &[
    // 19th St overpass south & north stairs (OSM 110475650, 110475655, 110475654)
    StairSpec { width_m: 2.6, steps: 10, pts: &[[-740.18, 2025.33], [-740.05, 2027.79]] },
    StairSpec { width_m: 2.6, steps: 16, pts: &[[-740.80, 2014.03], [-740.64, 2016.96]] },
    StairSpec { width_m: 2.6, steps: 13, pts: &[[-769.18, 2023.33], [-774.36, 2023.70]] },
    // Hidalgo plaza semicircular stairs (OSM 276118906, 276118910, 1061937241)
    StairSpec { width_m: 2.4, steps: 10, pts: &[[-734.35, 2014.76], [-735.15, 2015.85], [-735.76, 2017.05]] },
    StairSpec { width_m: 2.4, steps: 12, pts: &[[-735.47, 2024.25], [-734.76, 2025.41], [-733.25, 2026.64], [-730.86, 2027.64], [-728.98, 2027.97]] },
    StairSpec { width_m: 2.4, steps: 9, pts: &[[-729.85, 2011.96], [-731.16, 2012.39], [-732.82, 2013.35]] },
    // Cumberland & 18th/Church west hill stairs (OSM 174146765, 677773395, 554619822)
    StairSpec { width_m: 2.4, steps: 18, pts: &[[-760.03, 2111.16], [-767.13, 2111.62], [-771.93, 2111.85]] },
    StairSpec { width_m: 2.4, steps: 18, pts: &[[-773.51, 1932.82], [-785.20, 1936.05]] },
    StairSpec { width_m: 2.2, steps: 5, pts: &[[-767.13, 1867.59], [-767.83, 1866.04]] },
    // North tennis alley stairs (OSM 1061937227)
    StairSpec { width_m: 2.6, steps: 10, pts: &[[-711.24, 1862.39], [-711.04, 1865.38]] },
    // East 19th/Dolores Liberty Bell stairs (OSM 1061937246, 1061937249, 1061951143)
    StairSpec { width_m: 2.5, steps: 6, pts: &[[-604.84, 2014.95], [-607.83, 2015.17]] },
    StairSpec { width_m: 2.5, steps: 6, pts: &[[-605.57, 2005.27], [-608.52, 2005.48]] },
    StairSpec { width_m: 3.2, steps: 4, pts: &[[-597.96, 2011.09], [-593.93, 2010.79]] },
    // Helen Diller Playground curved south concrete stairs (OSM 408445909)
    StairSpec { width_m: 2.6, steps: 16, pts: &[[-668.77, 2147.14], [-663.87, 2145.24], [-661.39, 2142.18], [-661.34, 2138.90], [-660.39, 2137.26]] },
];

/// Two fenced 3-court tennis complexes (OSM ways 1107106606 and 1107106610).
const TENNIS_ENCLOSURES: &[&[[f64; 2]]] = &[
    &[[-709.86, 1859.22], [-663.87, 1855.65], [-661.04, 1891.66], [-706.69, 1894.97]],
    &[[-659.22, 1855.46], [-613.22, 1851.89], [-610.40, 1887.89], [-656.04, 1891.20]],
];

/// Six regulation tennis court quads (NE, SE, SW, NW order from OSM ways
/// 355812944, 1107106607, 1107106608, 1107106611, 1107106612, 1107106613).
const TENNIS_COURTS: &[[[f64; 2]; 4]] = &[
    [[-695.02, 1864.34], [-693.25, 1887.87], [-704.14, 1888.68], [-705.90, 1865.15]],
    [[-680.93, 1863.21], [-679.15, 1886.74], [-690.04, 1887.54], [-691.80, 1864.01]],
    [[-666.72, 1862.21], [-664.96, 1885.74], [-675.84, 1886.55], [-677.61, 1863.02]],
    [[-644.38, 1860.58], [-642.61, 1884.11], [-653.49, 1884.92], [-655.26, 1861.39]],
    [[-630.28, 1859.43], [-628.50, 1882.96], [-639.40, 1883.77], [-641.16, 1860.24]],
    [[-616.08, 1858.45], [-614.31, 1881.98], [-625.20, 1882.79], [-626.96, 1859.26]],
];

/// Basketball court enclosure (OSM way/1107106609) & playing quad (OSM way/393302711).
const BASKETBALL_ENCLOSURE: &[[f64; 2]] = &[
    [-745.52, 1861.69], [-714.56, 1859.63], [-713.36, 1877.54], [-744.31, 1879.59],
];
const BASKETBALL_COURT: [[f64; 2]; 4] = [
    [-717.08, 1861.03], [-715.95, 1875.73], [-741.38, 1877.65], [-742.51, 1862.94],
];

/// Multi-use / bike polo court (OSM way/408445904).
const BIKE_POLO_RING: &[[f64; 2]] = &[
    [-713.36, 1877.54], [-712.14, 1895.28], [-716.31, 1895.57], [-723.77, 1896.09],
    [-729.20, 1896.47], [-743.19, 1897.45], [-743.08, 1898.17], [-747.63, 1898.42],
    [-749.06, 1879.97], [-744.31, 1879.59],
];

/// North Clubhouse / Public Restroom pavilion footprint (OSM way/408445907).
const CLUBHOUSE_RING: &[[f64; 2]] = &[
    [-743.19, 1897.45], [-743.08, 1898.17], [-742.62, 1904.14],
    [-738.76, 1909.45], [-726.41, 1905.01], [-729.20, 1896.47],
];

/// SE Playground Restroom pavilion footprint (OSM way/1061951136).
const SE_RESTROOM_RING: &[[f64; 2]] = &[
    [-624.90, 2144.67], [-624.60, 2147.36], [-612.30, 2146.00], [-612.60, 2143.31],
];

/// Four cast-concrete planters flanking the east 19th/Dolores Liberty Bell entrance
/// (OSM ways 1061951141, 1061951142, 1061951145, 1061951146).
const EAST_PLANTERS: &[&[[f64; 2]]] = &[
    &[[-598.17, 2000.24], [-598.69, 2000.27], [-598.94, 1996.20], [-594.14, 1995.93], [-593.90, 2000.00]],
    &[[-597.11, 2019.42], [-592.27, 2018.97], [-591.90, 2022.81], [-592.62, 2022.88], [-596.74, 2023.26]],
    &[[-597.51, 2012.72], [-592.73, 2012.41], [-592.46, 2016.54], [-597.23, 2016.84]],
    &[[-598.55, 2002.96], [-593.45, 2002.48], [-593.10, 2006.22], [-598.20, 2006.70]],
];

/// Monolithic cast-concrete benches (OSM ways 1061951139, 1061951140, 1061951147, 1061951148).
const CONCRETE_BENCHES: &[([f64; 2], [f64; 2])] = &[
    ([-629.52, 2115.48], [-625.36, 2120.31]),
    ([-641.09, 2094.08], [-637.72, 2102.91]),
    ([-592.27, 2018.97], [-591.90, 2022.81]),
    ([-594.14, 1995.93], [-593.90, 2000.00]),
];

/// Surveyed wooden park benches `(x, z, backrest)` from OpenStreetMap `amenity=bench`.
const WOOD_BENCHES: &[(f64, f64, bool)] = &[
    (-730.79, 2177.07, false), (-727.26, 2182.34, false), (-733.18, 2181.79, true),
    (-735.81, 2179.03, true),  (-736.22, 2173.69, false), (-664.93, 1985.43, true),
    (-662.27, 1987.66, true),  (-659.68, 1990.39, true),  (-652.62, 2013.36, true),
    (-735.62, 2087.45, true),  (-735.48, 2084.31, true),  (-667.20, 2183.24, true),
    (-664.13, 2183.13, true),  (-652.86, 2181.84, true),  (-649.44, 2181.66, true),
    (-624.13, 2179.60, true),  (-638.94, 2180.72, true),  (-635.28, 2180.61, true),
    (-736.55, 2108.65, true),  (-736.40, 2105.24, true),  (-734.93, 2071.87, true),
    (-734.76, 2068.24, true),  (-734.29, 2057.43, true),  (-734.16, 2054.51, true),
    (-651.98, 2039.77, false), (-652.15, 2043.46, false), (-650.91, 2071.34, false),
    (-650.15, 2075.26, false), (-725.19, 2039.63, true),  (-658.82, 2103.75, true),
    (-655.10, 2104.01, true),  (-598.11, 2014.98, true),  (-598.79, 2004.22, true),
    (-652.39, 2024.73, true),  (-710.46, 2186.68, true),  (-707.44, 2186.55, true),
    (-698.21, 2184.74, true),  (-695.66, 2185.33, true),  (-657.26, 1875.94, false),
    (-657.13, 1879.08, false), (-663.15, 1876.27, false), (-662.69, 1879.57, false),
];

/// Surveyed wooden picnic tables from OpenStreetMap `leisure=picnic_table`.
const PICNIC_TABLES: &[[f64; 2]] = &[
    [-697.13, 2031.63], [-696.68, 2035.81],
    [-593.70, 2115.39], [-592.82, 2107.47], [-593.12, 2111.08],
    [-635.45, 2100.88], [-637.11, 2097.25], [-638.23, 2093.91],
    [-623.86, 2117.61], [-626.55, 2114.89],
];

/// Surveyed park walkway straight-mast lamp standards (OSM `highway=street_lamp`, 27 poles).
const PARK_LAMPS: &[[f64; 2]] = &[
    [-733.93, 2051.67], [-739.36, 2167.15], [-739.06, 2147.28], [-737.88, 2126.40],
    [-747.14, 1917.05], [-745.38, 1936.46], [-743.66, 1955.62], [-741.95, 1975.14],
    [-737.11, 1994.01], [-692.50, 2006.67], [-725.67, 2009.09], [-738.62, 2015.27],
    [-737.91, 2025.53], [-723.36, 2029.60], [-707.37, 2028.31], [-690.86, 2027.14],
    [-665.31, 2025.26], [-633.39, 2002.23], [-617.52, 2001.06], [-602.48, 2000.12],
    [-600.82, 2020.45], [-631.50, 2022.86], [-616.04, 2021.57], [-647.73, 2023.79],
    [-594.98, 2126.67], [-617.05, 2127.02], [-587.77, 2022.84],
];

/// Surveyed tennis & basketball court floodlight masts (OSM `man_made=mast, tower:type=lighting`, 21 poles).
const COURT_MASTS: &[[f64; 2]] = &[
    [-693.60, 1858.25], [-679.66, 1857.07], [-662.83, 1873.26], [-661.88, 1891.06],
    [-677.03, 1892.22], [-690.97, 1893.33], [-706.22, 1894.36], [-707.75, 1876.79],
    [-692.35, 1875.79], [-678.35, 1874.74], [-728.62, 1878.15], [-629.01, 1853.30],
    [-627.70, 1870.97], [-612.18, 1869.49], [-641.71, 1872.02], [-657.11, 1873.02],
    [-642.95, 1854.48], [-611.23, 1887.29], [-626.38, 1888.45], [-640.33, 1889.57],
    [-655.58, 1890.61],
];

// ---------------------------------------------------------------------------
// Geometry & plan helpers
// ---------------------------------------------------------------------------

#[inline]
fn plan(p: [f64; 2]) -> [f64; 2] {
    eo_data::groundscale::plan(p)
}

#[inline]
fn dist2(a: [f64; 2], b: [f64; 2]) -> f64 {
    (b[0] - a[0]).hypot(b[1] - a[1])
}

#[inline]
fn lerp2(a: [f64; 2], b: [f64; 2], t: f64) -> [f64; 2] {
    [a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t]
}

#[inline]
fn lerp3(a: V3, b: V3, t: f64) -> V3 {
    [a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t, a[2] + (b[2] - a[2]) * t]
}

fn cross3(a: V3, b: V3) -> V3 {
    [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
}

fn sub3(a: V3, b: V3) -> V3 {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

fn dot3(a: V3, b: V3) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

/// Emit a quad oriented so its normal points in `want` (prevents upside-down/culled faces).
fn facing_quad(m: &mut MeshArrays, a: V3, b: V3, c: V3, d: V3, want: V3, col: Rgb) {
    let n = cross3(sub3(b, a), sub3(d, a));
    if dot3(n, want) >= 0.0 {
        m.quad(a, b, c, d, col);
    } else {
        m.quad(d, c, b, a, col);
    }
}

/// Emit an upward-facing quad (`+y`).
fn up_quad(m: &mut MeshArrays, a: V3, b: V3, c: V3, d: V3, col: Rgb) {
    facing_quad(m, a, b, c, d, [0.0, 1.0, 0.0], col);
}

/// Emit an upward-facing triangle (`+y`).
fn up_tri(m: &mut MeshArrays, a: V3, b: V3, c: V3, col: Rgb) {
    let n = cross3(sub3(b, a), sub3(c, a));
    if n[1] >= 0.0 {
        m.tri(a, b, c, col);
    } else {
        m.tri(a, c, b, col);
    }
}

/// Record a walkable quad into `walk_faces` (always wound upward).
fn push_walk_quad(out: &mut Vec<[[f32; 3]; 3]>, a: V3, b: V3, c: V3, d: V3) {
    let p = |v: V3| [v[0] as f32, v[1] as f32, v[2] as f32];
    let n = cross3(sub3(b, a), sub3(d, a));
    if n[1] >= 0.0 {
        out.push([p(a), p(b), p(c)]);
        out.push([p(a), p(c), p(d)]);
    } else {
        out.push([p(a), p(c), p(b)]);
        out.push([p(a), p(d), p(c)]);
    }
}

fn seg_dist(p: [f64; 2], a: [f64; 2], b: [f64; 2]) -> f64 {
    let (dx, dz) = (b[0] - a[0], b[1] - a[1]);
    let l2 = dx * dx + dz * dz;
    let t = if l2 > 1e-12 { (((p[0] - a[0]) * dx + (p[1] - a[1]) * dz) / l2).clamp(0.0, 1.0) } else { 0.0 };
    (p[0] - (a[0] + dx * t)).hypot(p[1] - (a[1] + dz * t))
}

fn point_in_ring(ring: &[[f64; 2]], x: f64, z: f64) -> bool {
    crate::waterfront::point_in_ring(ring, x, z)
}

/// The park's centre on the scaled plan: the area centroid of its surveyed
/// boundary (OSM way/23871270), where eo-app's pause map pins the park.
pub fn centre() -> [f64; 2] {
    let s = eo_data::groundscale::scale();
    let (mut a, mut cx, mut cz) = (0.0, 0.0, 0.0);
    for (i, p) in PARK_RING.iter().enumerate() {
        let q = PARK_RING[(i + 1) % PARK_RING.len()];
        let cross = p[0] * q[1] - q[0] * p[1];
        a += cross;
        cx += (p[0] + q[0]) * cross;
        cz += (p[1] + q[1]) * cross;
    }
    [cx / (3.0 * a) * s, cz / (3.0 * a) * s]
}

/// Whether a scaled world point `(x, z)` lies inside Mission Dolores Park.
pub fn is_dolores_park(x: f64, z: f64) -> bool {
    let s = eo_data::groundscale::scale();
    point_in_ring(PARK_RING, x / s, z / s)
}

/// Whether a 1:1 surveyed point `(sx, sz)` lies inside the active paved/rubber
/// Helen Diller Playground bowl (excluding the south/SE landscaped embankment
/// right of the red bridge so grass, mulch, oaks, flax and shrubs wrap up to
/// the bridge flank as in real Mission Dolores Park).
fn in_active_playground_raw(sx: f64, sz: f64) -> bool {
    if !point_in_ring(PLAYGROUND_RING, sx, sz) {
        return false;
    }
    if sz > 2140.0 {
        return false;
    }
    // Keep the SE landscaped mound right of the red bridge (x=-660..-641, z>2134)
    // and south slope clear for spreading oaks, flax, and lush hedges (`01-view-ne-2026.jpg`).
    if sx > -660.0 && sx < -641.0 && sz > 2134.0 {
        return false;
    }
    if sx >= -641.0 && sz > 2138.0 {
        return false;
    }
    true
}

/// Whether a scaled world point `(x, z)` lies on Mission Dolores Park hardscape
/// (walkways, active playground pads, red bridge, sports courts, or pavilions).
pub fn is_hardscape(x: f64, z: f64) -> bool {
    let s = eo_data::groundscale::scale();
    let (sx, sz) = (x / s, z / s);
    if !(-795.0..=-568.0).contains(&sx) || !(1835.0..=2200.0).contains(&sz) {
        return false;
    }
    // Red footbridge corridor & SW landing plaza
    if seg_dist([sx, sz], [-667.8, 2146.8], [-658.0, 2124.8]) <= 2.6 {
        return true;
    }
    if in_active_playground_raw(sx, sz)
        || point_in_ring(BASKETBALL_ENCLOSURE, sx, sz)
        || point_in_ring(BIKE_POLO_RING, sx, sz)
        || point_in_ring(CLUBHOUSE_RING, sx, sz)
        || point_in_ring(SE_RESTROOM_RING, sx, sz)
        || TENNIS_ENCLOSURES.iter().any(|r| point_in_ring(r, sx, sz))
    {
        return true;
    }
    for w in WALKWAYS {
        let hw = w.width_m * 0.5 + 0.30;
        if w.pts.windows(2).any(|seg| seg_dist([sx, sz], seg[0], seg[1]) <= hw) {
            return true;
        }
    }
    false
}

/// Chaikin corner-smoothing (pinning endpoints) so OSM polyline elbows become
/// graceful landscape curves.
fn smooth_polyline(pts: &[[f64; 2]], passes: usize) -> Vec<[f64; 2]> {
    let mut cur = pts.to_vec();
    if cur.len() < 4 {
        return cur;
    }
    let closed = dist2(cur[0], cur[cur.len() - 1]) < 0.25;
    for _ in 0..passes {
        let n = cur.len();
        let mut next = Vec::with_capacity(n * 2);
        if closed {
            let m = n - 1;
            for i in 0..m {
                let a = cur[i];
                let b = cur[(i + 1) % m];
                next.push(lerp2(a, b, 0.25));
                next.push(lerp2(a, b, 0.75));
            }
            if let Some(&first) = next.first() {
                next.push(first);
            }
        } else {
            next.push(cur[0]);
            for i in 0..n - 1 {
                let a = cur[i];
                let b = cur[i + 1];
                if i > 0 {
                    next.push(lerp2(a, b, 0.25));
                }
                if i + 2 < n {
                    next.push(lerp2(a, b, 0.75));
                }
            }
            next.push(cur[n - 1]);
        }
        cur = next;
    }
    cur
}

/// Subdivide a polyline (already on the scaled plan) so no segment exceeds `max_step_m`.
fn subdivide_polyline(pts: &[[f64; 2]], max_step_m: f64) -> Vec<[f64; 2]> {
    if pts.len() < 2 {
        return pts.to_vec();
    }
    let mut out = Vec::with_capacity(pts.len() * 2);
    out.push(pts[0]);
    for seg in pts.windows(2) {
        let len = dist2(seg[0], seg[1]);
        if len < 1e-4 {
            continue;
        }
        let n = (len / max_step_m).ceil().max(1.0) as usize;
        for k in 1..=n {
            out.push(lerp2(seg[0], seg[1], k as f64 / n as f64));
        }
    }
    out
}

/// Smooth left-hand perpendicular normal at vertex `i` of a polyline.
fn poly_normal(pts: &[[f64; 2]], i: usize) -> [f64; 2] {
    let dir = |a: [f64; 2], b: [f64; 2]| -> [f64; 2] {
        let (dx, dz) = (b[0] - a[0], b[1] - a[1]);
        let l = dx.hypot(dz);
        if l > 1e-6 { [dx / l, dz / l] } else { [1.0, 0.0] }
    };
    let t = if i == 0 {
        dir(pts[0], pts[1])
    } else if i + 1 == pts.len() {
        dir(pts[i - 1], pts[i])
    } else {
        let d0 = dir(pts[i - 1], pts[i]);
        let d1 = dir(pts[i], pts[i + 1]);
        let (tx, tz) = (d0[0] + d1[0], d0[1] + d1[1]);
        let l = tx.hypot(tz);
        if l > 1e-6 { [tx / l, tz / l] } else { d0 }
    };
    [-t[1], t[0]]
}

fn tone_hash(a: usize, b: usize) -> f64 {
    let x = ((a as f64 * 127.1 + b as f64 * 311.7).sin() * 43758.5453).fract().abs();
    x
}

fn shade(c: Rgb, k: f64) -> Rgb {
    [c[0] * k, c[1] * k, c[2] * k]
}

/// Add a 3D wall/curb prism along a segment from `p0` to `p1` with width `w`,
/// bottom height `y0b..y1b`, top height `y0t..y1t`.
#[allow(clippy::too_many_arguments)]
fn wall_seg(
    m: &mut MeshArrays,
    p0: [f64; 2],
    p1: [f64; 2],
    w: f64,
    y0b: f64,
    y0t: f64,
    y1b: f64,
    y1t: f64,
    col: Rgb,
) {
    let len = dist2(p0, p1);
    if len < 1e-4 {
        return;
    }
    let nx = -(p1[1] - p0[1]) / len * (w * 0.5);
    let nz = (p1[0] - p0[0]) / len * (w * 0.5);
    let a0 = [p0[0] - nx, p0[1] - nz];
    let b0 = [p0[0] + nx, p0[1] + nz];
    let a1 = [p1[0] - nx, p1[1] - nz];
    let b1 = [p1[0] + nx, p1[1] + nz];
    let bot = [[a0[0], y0b, a0[1]], [a1[0], y1b, a1[1]], [b1[0], y1b, b1[1]], [b0[0], y0b, b0[1]]];
    let top = [[a0[0], y0t, a0[1]], [a1[0], y1t, a1[1]], [b1[0], y1t, b1[1]], [b0[0], y0t, b0[1]]];
    up_quad(m, top[0], top[1], top[2], top[3], col);
    facing_quad(m, bot[0], bot[1], top[1], top[0], [-nx, 0.0, -nz], shade(col, 0.94));
    facing_quad(m, bot[2], bot[3], top[3], top[2], [nx, 0.0, nz], shade(col, 0.94));
    let dx = (p1[0] - p0[0]) / len;
    let dz = (p1[1] - p0[1]) / len;
    facing_quad(m, bot[3], bot[0], top[0], top[3], [-dx, 0.0, -dz], shade(col, 0.90));
    facing_quad(m, bot[1], bot[2], top[2], top[1], [dx, 0.0, dz], shade(col, 0.90));
}

// ---------------------------------------------------------------------------
// Part A: Sweeping light-concrete walkways + grounded curbs
// ---------------------------------------------------------------------------

fn build_walkways(
    walk_mesh: &mut MeshArrays,
    curb_mesh: &mut MeshArrays,
    soil_mesh: &mut MeshArrays,
    walk_faces: &mut Vec<[[f32; 3]; 3]>,
    ground: &dyn Fn(f64, f64) -> f64,
) {
    // Realistic sunlit weathered California warm-grey brushed concrete (`footway: false`,
    // routed by `@optics` to seamless `concrete_floor_worn_001` — zero puddle blobs,
    // zero wall-panel grid, zero cobblestone risk, and full 3D grass masking).
    let walk_col = srgb_hex(0xbab7af);
    let joint_col = srgb_hex(0x88857d);
    let gutter_col = srgb_hex(0x74726b);
    let curb_col = srgb_hex(0x95928b);
    let edge_soil = srgb_hex(0x2e2920);
    let s = eo_data::groundscale::scale();
    // Walkway width scales moderately with ground plan so paths feel natural.
    let w_scale = 1.0 + (s - 1.0) * 0.50;

    // Precompute smoothed centerlines & half-widths so T-junctions automatically
    // open intersecting curbs and tuck narrower spurs seamlessly under main paths.
    let pre: Vec<(Vec<[f64; 2]>, f64)> = WALKWAYS
        .iter()
        .map(|spec| {
            let scaled: Vec<[f64; 2]> = spec.pts.iter().map(|&p| plan(p)).collect();
            let smoothed = smooth_polyline(&scaled, 2);
            let pts = subdivide_polyline(&smoothed, 1.20);
            let hw = spec.width_m * 0.5 * w_scale;
            (pts, hw)
        })
        .collect();

    let inside_other_walk = |wi: usize, p: [f64; 2], pad: f64| -> Option<f64> {
        let mut best_hw: Option<f64> = None;
        for (oj, (opts, ohw)) in pre.iter().enumerate() {
            if oj == wi || opts.len() < 2 {
                continue;
            }
            for seg in opts.windows(2) {
                if seg_dist(p, seg[0], seg[1]) < *ohw + pad {
                    best_hw = Some(best_hw.map_or(*ohw, |b| b.max(*ohw)));
                    break;
                }
            }
        }
        best_hw
    };

    for (wi, (pts, hw)) in pre.iter().enumerate() {
        if pts.len() < 2 {
            continue;
        }
        let hw = *hw;
        let gutter_w = 0.055;
        let curb_w = 0.11;
        // Order junction tie-breaker by path width so primary sweeping promenades
        // sit cleanly above secondary connector spurs with zero crossing stripes.
        let tie = (hw * 0.004) + (wi % 4) as f64 * 0.0005;

        // Precompute terrain-conforming left/right deck heights at each station.
        struct Station {
            c: [f64; 2],
            l: [f64; 2],
            r: [f64; 2],
            lg: [f64; 2],
            rg: [f64; 2],
            lo: [f64; 2],
            ro: [f64; 2],
            yl: f64,
            yr: f64,
            gl: f64,
            gr: f64,
        }
        // Conservative terrain-grid height at `(px, pz)`: accounts for both the exact
        // `ground()` surface and 2.0–2.5 m triangulated terrain cell edges/diagonals
        // bridging across curved playground-bowl rims.
        let grid_ground = |px: f64, pz: f64| -> f64 {
            let g0 = ground(px, pz);
            let d = 1.0 * s;
            let gx = 0.5 * (ground(px - d, pz) + ground(px + d, pz));
            let gz = 0.5 * (ground(px, pz - d) + ground(px, pz + d));
            let gd = 0.5 * (ground(px - d, pz + d) + ground(px + d, pz - d));
            g0.max(gx).max(gz).max(gd)
        };

        let min_clear = 0.115;
        let gutter_clear = 0.090;
        let curb_clear = 0.055;
        let mut sts = Vec::with_capacity(pts.len());
        for i in 0..pts.len() {
            let p = pts[i];
            let n = poly_normal(pts, i);
            let l = [p[0] + n[0] * hw, p[1] + n[1] * hw];
            let r = [p[0] - n[0] * hw, p[1] - n[1] * hw];
            let lq = lerp2(l, p, 0.5);
            let rq = lerp2(r, p, 0.5);
            let lg = [p[0] + n[0] * (hw + gutter_w), p[1] + n[1] * (hw + gutter_w)];
            let rg = [p[0] - n[0] * (hw + gutter_w), p[1] - n[1] * (hw + gutter_w)];
            let lo = [p[0] + n[0] * (hw + gutter_w + curb_w), p[1] + n[1] * (hw + gutter_w + curb_w)];
            let ro = [p[0] - n[0] * (hw + gutter_w + curb_w), p[1] - n[1] * (hw + gutter_w + curb_w)];
            let gl = grid_ground(l[0], l[1]);
            let glq = grid_ground(lq[0], lq[1]);
            let gc = grid_ground(p[0], p[1]);
            let grq = grid_ground(rq[0], rq[1]);
            let gr = grid_ground(r[0], r[1]);
            let glg = grid_ground(lg[0], lg[1]);
            let grg = grid_ground(rg[0], rg[1]);
            let glo = grid_ground(lo[0], lo[1]);
            let gro = grid_ground(ro[0], ro[1]);
            // Follow natural hillside cross-slope up to 22% while sampling all
            // cross-section points (deck + gutters + curb outer lip) so convex ridges
            // and terrain-grid diagonals never poke through the concrete.
            let max_cross = hw * 2.0 * 0.22;
            let raw_diff = (gl - gr).clamp(-max_cross, max_cross);
            let mut yl = gc + raw_diff * 0.5;
            let mut yr = gc - raw_diff * 0.5;
            let y_lq = 0.75 * yl + 0.25 * yr;
            let y_c = 0.5 * (yl + yr);
            let y_rq = 0.25 * yl + 0.75 * yr;
            let lift = (gl + min_clear - yl)
                .max(glq + min_clear - y_lq)
                .max(gc + min_clear - y_c)
                .max(grq + min_clear - y_rq)
                .max(gr + min_clear - yr)
                .max(glg + gutter_clear - (yl - 0.008))
                .max(grg + gutter_clear - (yr - 0.008))
                .max(glo + curb_clear - (yl - 0.004))
                .max(gro + curb_clear - (yr - 0.004))
                .max(min_clear);
            // When a narrower spur meets a wider main walkway, feather its end down
            // slightly so the main concrete deck flows cleanly without a crossing rib.
            let junc_tuck = if (i <= 1 || i + 2 >= pts.len())
                && inside_other_walk(wi, p, 0.20).is_some_and(|ohw| ohw > hw + 0.05)
            {
                -0.010
            } else {
                0.0
            };
            yl += lift + tie + junc_tuck;
            yr += lift + tie + junc_tuck;
            sts.push(Station { c: p, l, r, lg, rg, lo, ro, yl, yr, gl, gr });
        }

        // Multi-pass exact triangle-plane & terrain-grid diagonal clearance over every quad:
        // tests a dense 5x7 interior grid against both emitted walkway triangles (including
        // bilinear diagonal sag and recessed expansion joints/gutters) so ZERO green terrain
        // triangles clip through curved concrete walkways.
        let deck_clear = 0.110;
        let max_cross = hw * 2.0 * 0.24;
        for _pass in 0..3 {
            let mut any_lifted = false;
            for i in 0..sts.len() - 1 {
                let mut need_l = 0.0_f64;
                let mut need_r = 0.0_f64;
                for ti in 0..=4 {
                    let t = ti as f64 * 0.25;
                    let pl = lerp2(sts[i].l, sts[i + 1].l, t);
                    let pr = lerp2(sts[i].r, sts[i + 1].r, t);
                    let plg = lerp2(sts[i].lg, sts[i + 1].lg, t);
                    let prg = lerp2(sts[i].rg, sts[i + 1].rg, t);
                    let yl_t = sts[i].yl + (sts[i + 1].yl - sts[i].yl) * t;
                    let yr_t = sts[i].yr + (sts[i + 1].yr - sts[i].yr) * t;

                    // Gutter edges (`yl - 0.008`, `yr - 0.008`)
                    need_l = need_l.max(grid_ground(plg[0], plg[1]) + gutter_clear - (yl_t - 0.008));
                    need_r = need_r.max(grid_ground(prg[0], prg[1]) + gutter_clear - (yr_t - 0.008));

                    // Dense interior deck samples tested against the lower of the two
                    // quad diagonal triangulations `(a_l, a_r, b_r)/(a_l, b_r, b_l)` and
                    // `(a_l, a_r, b_l)/(a_r, b_r, b_l)` minus 3 mm expansion-joint recess.
                    for si in 0..=6 {
                        let u = si as f64 / 6.0;
                        let p = lerp2(pl, pr, u);
                        let y_d1 = if u >= t {
                            sts[i].yl * (1.0 - u) + sts[i].yr * (u - t) + sts[i + 1].yr * t
                        } else {
                            sts[i].yl * (1.0 - t) + sts[i + 1].yl * (t - u) + sts[i + 1].yr * u
                        };
                        let y_d2 = if u + t <= 1.0 {
                            sts[i].yl * (1.0 - u - t) + sts[i].yr * u + sts[i + 1].yl * t
                        } else {
                            sts[i + 1].yr * (u + t - 1.0) + sts[i].yr * (1.0 - t) + sts[i + 1].yl * (1.0 - u)
                        };
                        let y_deck = y_d1.min(y_d2) - 0.003;
                        let need = grid_ground(p[0], p[1]) + deck_clear - y_deck;
                        if need > 0.0 {
                            if u <= 0.55 {
                                need_l = need_l.max(need);
                            }
                            if u >= 0.45 {
                                need_r = need_r.max(need);
                            }
                        }
                    }
                }
                if need_l > 1e-4 || need_r > 1e-4 {
                    sts[i].yl += need_l;
                    sts[i + 1].yl += need_l;
                    sts[i].yr += need_r;
                    sts[i + 1].yr += need_r;
                    // Keep deck cross-slope bounded by raising the lower edge if needed (never lower).
                    for k in [i, i + 1] {
                        if sts[k].yl - sts[k].yr > max_cross {
                            sts[k].yr = sts[k].yl - max_cross;
                        } else if sts[k].yr - sts[k].yl > max_cross {
                            sts[k].yl = sts[k].yr - max_cross;
                        }
                    }
                    any_lifted = true;
                }
            }
            if !any_lifted {
                break;
            }
        }

        let mut bay_arc = 0.0_f64;
        let mut bay_idx = 0usize;
        for i in 0..sts.len() - 1 {
            let (a, b) = (&sts[i], &sts[i + 1]);
            let seg_len = dist2(a.c, b.c).max(0.1);
            bay_arc += seg_len;
            let emit_joint = bay_arc >= 2.55;
            // Subtle slab-to-slab weathered concrete variation (~2.6 m bay),
            // staying cleanly above cobblestone luma threshold (`min luma ~0.587 > 0.578`).
            let jitter = 0.970 + 0.055 * tone_hash(wi * 13 + 5, bay_idx);
            if emit_joint {
                bay_arc = 0.0;
                bay_idx += 1;
            }
            let c = shade(walk_col, jitter);
            let a_l = [a.l[0], a.yl, a.l[1]];
            let a_r = [a.r[0], a.yr, a.r[1]];
            let b_r = [b.r[0], b.yr, b.r[1]];
            let b_l = [b.l[0], b.yl, b.l[1]];

            // Emit crisp subtle transverse expansion-joint band onto `curb_mesh` every ~2.6 m
            // so dark control joints never trigger footway cobblestone.
            if emit_joint {
                let jf = (0.018 / seg_len).clamp(0.005, 0.035);
                let m_l = lerp3(a_l, b_l, 1.0 - jf);
                let m_r = lerp3(a_r, b_r, 1.0 - jf);
                up_quad(walk_mesh, a_l, a_r, m_r, m_l, c);
                let jm_l = [m_l[0], m_l[1] - 0.003, m_l[2]];
                let jm_r = [m_r[0], m_r[1] - 0.003, m_r[2]];
                let jb_r = [b_r[0], b_r[1] - 0.003, b_r[2]];
                let jb_l = [b_l[0], b_l[1] - 0.003, b_l[2]];
                up_quad(curb_mesh, jm_l, jm_r, jb_r, jb_l, shade(joint_col, jitter));
            } else {
                up_quad(walk_mesh, a_l, a_r, b_r, b_l, c);
            }
            push_walk_quad(walk_faces, a_l, a_r, b_r, b_l);

            // Darker recessed gutter shadow seam + chamfered weathered concrete curb
            // + narrow dark concrete-to-soil contact shadow collar embedding the curb
            // into the grass slope. Automatically suppressed at intersecting walkways!
            let cc = shade(curb_col, 0.95 + 0.07 * tone_hash(wi + 17, i));
            let gc_col = shade(gutter_col, 0.95 + 0.06 * tone_hash(wi + 29, i));
            let curb_top = 0.018;
            let bev_drop = 0.022;
            let skirt = 0.48;
            // Left gutter, chamfered curb & dark earth contact collar
            let l_mid = lerp2(a.lo, b.lo, 0.5);
            if inside_other_walk(wi, l_mid, 0.24).is_none() {
                let al_g0 = [a.l[0], a.yl - 0.008, a.l[1]];
                let bl_g0 = [b.l[0], b.yl - 0.008, b.l[1]];
                let al_g1 = [a.lg[0], a.yl - 0.008, a.lg[1]];
                let bl_g1 = [b.lg[0], b.yl - 0.008, b.lg[1]];
                up_quad(curb_mesh, al_g1, al_g0, bl_g0, bl_g1, gc_col);
                let al_in = [a.lg[0], a.yl + curb_top, a.lg[1]];
                let bl_in = [b.lg[0], b.yl + curb_top, b.lg[1]];
                let al_top = [lerp2(a.lg, a.lo, 0.78)[0], a.yl + curb_top, lerp2(a.lg, a.lo, 0.78)[1]];
                let bl_top = [lerp2(b.lg, b.lo, 0.78)[0], b.yl + curb_top, lerp2(b.lg, b.lo, 0.78)[1]];
                let al_out = [a.lo[0], a.yl + curb_top - bev_drop, a.lo[1]];
                let bl_out = [b.lo[0], b.yl + curb_top - bev_drop, b.lo[1]];
                let al_bot = [a.lo[0], a.gl.min(a.yl) - skirt, a.lo[1]];
                let bl_bot = [b.lo[0], b.gl.min(b.yl) - skirt, b.lo[1]];
                up_quad(curb_mesh, al_top, al_in, bl_in, bl_top, cc);
                up_quad(curb_mesh, al_out, al_top, bl_top, bl_out, shade(cc, 0.90));
                let nl = [a.lo[0] - a.l[0], 0.0, a.lo[1] - a.l[1]];
                facing_quad(curb_mesh, al_bot, bl_bot, bl_out, al_out, nl, shade(cc, 0.78));
                facing_quad(curb_mesh, al_g1, bl_g1, bl_in, al_in, [-nl[0], 0.0, -nl[2]], shade(cc, 0.74));
                // Tight 4.5 cm dark soil/thatch trim crease hugging the curb foot (keeps
                // 3D grass blades right against the concrete lip instead of a 16 cm bald strip).
                let l_len = (a.lo[0] - a.l[0]).hypot(a.lo[1] - a.l[1]).max(1e-4);
                let l_dir = [(a.lo[0] - a.l[0]) / l_len, (a.lo[1] - a.l[1]) / l_len];
                let al_s = [a.lo[0] + l_dir[0] * 0.045, a.lo[1] + l_dir[1] * 0.045];
                let bl_s = [b.lo[0] + l_dir[0] * 0.045, b.lo[1] + l_dir[1] * 0.045];
                let ya_g = ground(a.lo[0], a.lo[1]);
                let yb_g = ground(b.lo[0], b.lo[1]);
                let ya_s = ground(al_s[0], al_s[1]);
                let yb_s = ground(bl_s[0], bl_s[1]);
                up_quad(
                    soil_mesh,
                    [al_s[0], (ya_s + 0.008).min(a.yl - 0.018), al_s[1]],
                    [a.lo[0], (ya_g + 0.014).min(a.yl - 0.016), a.lo[1]],
                    [b.lo[0], (yb_g + 0.014).min(b.yl - 0.016), b.lo[1]],
                    [bl_s[0], (yb_s + 0.008).min(b.yl - 0.018), bl_s[1]],
                    edge_soil,
                );
            }
            // Right gutter, chamfered curb & dark earth contact collar
            let r_mid = lerp2(a.ro, b.ro, 0.5);
            if inside_other_walk(wi, r_mid, 0.24).is_none() {
                let ar_g0 = [a.r[0], a.yr - 0.008, a.r[1]];
                let br_g0 = [b.r[0], b.yr - 0.008, b.r[1]];
                let ar_g1 = [a.rg[0], a.yr - 0.008, a.rg[1]];
                let br_g1 = [b.rg[0], b.yr - 0.008, b.rg[1]];
                up_quad(curb_mesh, ar_g0, ar_g1, br_g1, br_g0, gc_col);
                let ar_in = [a.rg[0], a.yr + curb_top, a.rg[1]];
                let br_in = [b.rg[0], b.yr + curb_top, b.rg[1]];
                let ar_top = [lerp2(a.rg, a.ro, 0.78)[0], a.yr + curb_top, lerp2(a.rg, a.ro, 0.78)[1]];
                let br_top = [lerp2(b.rg, b.ro, 0.78)[0], b.yr + curb_top, lerp2(b.rg, b.ro, 0.78)[1]];
                let ar_out = [a.ro[0], a.yr + curb_top - bev_drop, a.ro[1]];
                let br_out = [b.ro[0], b.yr + curb_top - bev_drop, b.ro[1]];
                let ar_bot = [a.ro[0], a.gr.min(a.yr) - skirt, a.ro[1]];
                let br_bot = [b.ro[0], b.gr.min(b.yr) - skirt, b.ro[1]];
                up_quad(curb_mesh, ar_in, ar_top, br_top, br_in, cc);
                up_quad(curb_mesh, ar_top, ar_out, br_out, br_top, shade(cc, 0.90));
                let nr = [a.ro[0] - a.r[0], 0.0, a.ro[1] - a.r[1]];
                facing_quad(curb_mesh, ar_bot, br_bot, br_out, ar_out, nr, shade(cc, 0.78));
                facing_quad(curb_mesh, ar_g1, br_g1, br_in, ar_in, [-nr[0], 0.0, -nr[2]], shade(cc, 0.74));
                let r_len = (a.ro[0] - a.r[0]).hypot(a.ro[1] - a.r[1]).max(1e-4);
                let r_dir = [(a.ro[0] - a.r[0]) / r_len, (a.ro[1] - a.r[1]) / r_len];
                let ar_s = [a.ro[0] + r_dir[0] * 0.045, a.ro[1] + r_dir[1] * 0.045];
                let br_s = [b.ro[0] + r_dir[0] * 0.045, b.ro[1] + r_dir[1] * 0.045];
                let ya_g = ground(a.ro[0], a.ro[1]);
                let yb_g = ground(b.ro[0], b.ro[1]);
                let ya_s = ground(ar_s[0], ar_s[1]);
                let yb_s = ground(br_s[0], br_s[1]);
                up_quad(
                    soil_mesh,
                    [a.ro[0], (ya_g + 0.014).min(a.yr - 0.016), a.ro[1]],
                    [ar_s[0], (ya_s + 0.008).min(a.yr - 0.018), ar_s[1]],
                    [br_s[0], (yb_s + 0.008).min(b.yr - 0.018), br_s[1]],
                    [b.ro[0], (yb_g + 0.014).min(b.yr - 0.016), b.ro[1]],
                    edge_soil,
                );
            }
        }
    }

    // SW Viewpoint Overlook paved semicircle pad at (-731.7, 2177.9)
    let vp = plan([-732.0, 2178.5]);
    let vp_r = 5.2 * eo_data::groundscale::scale();
    let vp_y = ground(vp[0], vp[1]) + 0.105;
    let segs = 16;
    for k in 0..segs {
        let a0 = TAU * k as f64 / segs as f64;
        let a1 = TAU * (k + 1) as f64 / segs as f64;
        let p0 = [vp[0] + a0.cos() * vp_r, vp[1] + a0.sin() * vp_r];
        let p1 = [vp[0] + a1.cos() * vp_r, vp[1] + a1.sin() * vp_r];
        let y0 = ground(p0[0], p0[1]) + 0.105;
        let y1 = ground(p1[0], p1[1]) + 0.105;
        let c = shade(walk_col, 0.975 + 0.045 * tone_hash(91, k));
        up_tri(walk_mesh, [vp[0], vp_y, vp[1]], [p0[0], y0, p0[1]], [p1[0], y1, p1[1]], c);
        wall_seg(curb_mesh, p0, p1, 0.16, y0 - 0.55, y0 + 0.015, y1 - 0.55, y1 + 0.015, curb_col);
    }
}

// ---------------------------------------------------------------------------
// Part B: Iconic Red Steel Truss Pedestrian Footbridge, Flared Concrete Wing
// Walls, Stone Slide Pyramid, Super-Slide, and 19th St Overpass Bridge
// ---------------------------------------------------------------------------

#[allow(clippy::too_many_arguments)]
fn build_red_footbridge(
    walk_mesh: &mut MeshArrays,
    concrete_mesh: &mut MeshArrays,
    red_steel: &mut MeshArrays,
    dark_metal: &mut MeshArrays,
    chrome_metal: &mut MeshArrays,
    wood_mesh: &mut MeshArrays,
    wires: &mut MeshArrays,
    walk_faces: &mut Vec<[[f32; 3]; 3]>,
    ground: &dyn Fn(f64, f64) -> f64,
) {
    // Surveyed from USGS 3DEP 1m DEM + OSM way/275354768 & way/276125152:
    // SW bridge entry plaza sits at (-667.8, 2146.8) (~31.9 m MSL);
    // NE landing sits on the stone slide pyramid at (-658.0, 2124.8) (~31.8 m MSL).
    let sw_plaza = plan([-667.8, 2146.8]);
    let ne_mound = plan([-658.0, 2124.8]);
    let dx = ne_mound[0] - sw_plaza[0];
    let dz = ne_mound[1] - sw_plaza[1];
    let total_len = dx.hypot(dz);
    let fwd = [dx / total_len, dz / total_len]; // along bridge (N ~24 deg E)
    let right = [-fwd[1], fwd[0]]; // SE side

    let pt = |u: f64, v: f64| -> [f64; 2] {
        [sw_plaza[0] + fwd[0] * u + right[0] * v, sw_plaza[1] + fwd[1] * u + right[1] * v]
    };

    // 1. SW Concrete Entry Plaza & Weathered Board-Formed Flared Wing Walls
    // Matches `01-view-ne-2026.jpg` and `02-may-2025.jpg`: compact mid-grey
    // concrete landing terrace with stepped/flared architectural wing walls.
    let plaza_u0 = -2.2;
    let plaza_u1 = 2.0;
    let plaza_hw = 3.2;
    let p00 = pt(plaza_u0, -plaza_hw);
    let p01 = pt(plaza_u0, plaza_hw);
    let p11 = pt(plaza_u1, plaza_hw);
    let p10 = pt(plaza_u1, -plaza_hw);

    let y_sw_g = ground(sw_plaza[0], sw_plaza[1]);
    let y_mid_g = ground(0.5 * (sw_plaza[0] + ne_mound[0]), 0.5 * (sw_plaza[1] + ne_mound[1]));
    let y_ne_g = ground(ne_mound[0], ne_mound[1]);
    let y_plaza_g = [sw_plaza, p00, p01, p11, p10]
        .iter()
        .map(|p| ground(p[0], p[1]))
        .fold(f64::NEG_INFINITY, f64::max);
    // Deck sits cleanly above every corner of the SW concrete entry terrace (+0.10 m)
    // so the uphill lawn never pokes into the concrete landing, and stays well clear
    // above the sunken playground gully at mid-span.
    let y_deck0 = (y_plaza_g + 0.10).max(y_mid_g + 2.15);
    let y_deck1 = (y_deck0 - 0.35).max(y_ne_g + 1.75);

    let deck_col = srgb_hex(0xbab7af); // weathered warm-grey California brushed concrete matching walkways
    let plank_col = srgb_hex(0x7e7971); // darker weathered warm-grey/wood-plank bridge deck
    let wall_col = srgb_hex(0x8e8c85);
    let cap_col = srgb_hex(0x9e9c95);
    let red_main = srgb_hex(0x76231c); // deep signature weathered oxide-red painted steel
    let red_cap = srgb_hex(0x8c2e25); // sunlit top handrail cap highlight
    let red_dark = srgb_hex(0x4f1611);
    let dark_steel = srgb_hex(0x24292c);
    let stone_mound = srgb_hex(0x5b5d58);
    let slide_steel = srgb_hex(0xb8bec4);

    let deck_y = |u: f64| -> f64 {
        let t = (u / total_len).clamp(0.0, 1.0);
        y_deck0 + (y_deck1 - y_deck0) * t
    };

    let plaza_bot = y_sw_g.min(y_mid_g) - 1.6;
    up_quad(
        walk_mesh,
        [p00[0], y_deck0, p00[1]],
        [p01[0], y_deck0, p01[1]],
        [p11[0], y_deck0, p11[1]],
        [p10[0], y_deck0, p10[1]],
        deck_col,
    );
    push_walk_quad(
        walk_faces,
        [p00[0], y_deck0, p00[1]],
        [p01[0], y_deck0, p01[1]],
        [p11[0], y_deck0, p11[1]],
        [p10[0], y_deck0, p10[1]],
    );
    // Solid architectural concrete abutment foundation under plaza
    let plaza_ring = [p00, p01, p11, p10];
    concrete_mesh.prism(&plaza_ring, plaza_bot, y_deck0 - 0.01, wall_col, false, false);

    // Flared left (NW) & right (SE) concrete wing walls flanking the bridge entry
    // with stepped coping bevels and architectural board-form tie-rod recess dimples.
    let bridge_hw = 1.72; // broader ~3.44 m bridge deck between ~1.1 m truss rails
    let rail_wood = srgb_hex(0x7c644f);
    let bridge_yaw = fwd[1].atan2(fwd[0]);
    for side in [-1.0_f64, 1.0] {
        // Inner abutment cheek wall running alongside bridge start
        let w_a = pt(0.2, side * (bridge_hw + 0.22));
        let w_b = pt(2.4, side * (bridge_hw + 0.22));
        wall_seg(concrete_mesh, w_a, w_b, 0.38, plaza_bot, y_deck0 + 0.96, plaza_bot, y_deck0 + 0.96, wall_col);
        wall_seg(concrete_mesh, w_a, w_b, 0.45, y_deck0 + 0.94, y_deck0 + 1.01, y_deck0 + 0.94, y_deck0 + 1.01, cap_col);
        wall_seg(concrete_mesh, w_a, w_b, 0.36, y_deck0 + 1.00, y_deck0 + 1.05, y_deck0 + 1.00, y_deck0 + 1.05, shade(cap_col, 1.04));
        // Low weathered outer wing wall tapering cleanly into the flanking lawn/walkway
        let w_c = pt(-1.2, side * (bridge_hw + 2.15));
        wall_seg(concrete_mesh, w_a, w_c, 0.34, plaza_bot, y_deck0 + 0.92, plaza_bot, y_deck0 + 0.54, wall_col);
        wall_seg(concrete_mesh, w_a, w_c, 0.41, y_deck0 + 0.90, y_deck0 + 0.97, y_deck0 + 0.52, y_deck0 + 0.59, cap_col);
        wall_seg(concrete_mesh, w_a, w_c, 0.32, y_deck0 + 0.96, y_deck0 + 1.00, y_deck0 + 0.58, y_deck0 + 0.62, shade(cap_col, 1.04));
        // Subtle architectural concrete form-tie dimples on outer wing face (soft concrete shadow)
        let wing_yaw = (w_c[1] - w_a[1]).atan2(w_c[0] - w_a[0]);
        let tie_cone = shade(wall_col, 0.72);
        for &tf in &[0.24_f64, 0.52, 0.78] {
            let wp = lerp2(w_a, w_c, tf);
            let y_top_w = (y_deck0 + 0.92) + (0.54 - 0.92) * tf;
            for &dy in &[-0.24_f64, -0.56] {
                concrete_mesh.box_(wp[0], wp[1], y_top_w + dy - 0.012, y_top_w + dy + 0.012, 0.013, 0.175, wing_yaw, tie_cone, ALL);
            }
        }
    }

    // 2. Red Steel Truss Pedestrian Span
    let span_u0 = 1.8;
    let span_u1 = total_len - 2.3;
    let span_len = (span_u1 - span_u0).max(6.0);
    let bays = (span_len / 1.85).round().clamp(8.0, 16.0) as usize;
    let bay_len = span_len / bays as f64;
    let truss_h = 1.10;

    // Bridge walkway deck slab: weathered multi-tone wood/composite deck planks
    // (`0.58 m` pitch) with 3 longitudinal wear zones (shaded edges -> worn
    // sun-bleached center footpath patina) and crisp 4.5 cm recessed dark gaps.
    let d00 = pt(span_u0 - 0.1, -(bridge_hw - 0.08));
    let d01 = pt(span_u0 - 0.1, bridge_hw - 0.08);
    let d11 = pt(span_u1 + 0.1, bridge_hw - 0.08);
    let d10 = pt(span_u1 + 0.1, -(bridge_hw - 0.08));
    let yd0 = deck_y(span_u0);
    let yd1 = deck_y(span_u1);
    let n_planks = ((span_len + 0.2) / 0.68).round().clamp(20.0, 48.0) as usize;
    let du_plank = (span_u1 - span_u0 + 0.2) / n_planks as f64;
    let deck_hw = bridge_hw - 0.08;
    let zones: &[(f64, f64, f64)] = &[
        (-deck_hw, -deck_hw * 0.48, 0.89),
        (-deck_hw * 0.48, deck_hw * 0.48, 1.09),
        (deck_hw * 0.48, deck_hw, 0.89),
    ];
    for pi in 0..n_planks {
        let ua = (span_u0 - 0.1) + pi as f64 * du_plank;
        let ub = ua + du_plank;
        let ub_main = ub - 0.045;
        let ya = deck_y(ua);
        let yb_main = deck_y(ub_main);
        let yb = deck_y(ub);
        let tone = 0.88 + 0.20 * tone_hash(73, pi);
        let jcol = shade(plank_col, 0.48);
        for &(v0, v1, wear_k) in zones {
            let pcol = shade(plank_col, tone * wear_k);
            let a_l = pt(ua, v0);
            let a_r = pt(ua, v1);
            let m_l = pt(ub_main, v0);
            let m_r = pt(ub_main, v1);
            // Routed onto `wood_mesh` (`dolores-park:promenade-wood` -> CC0 `Planks010`,
            // authentic weathered timber grain with zero concrete diagonal grid lines).
            up_quad(
                wood_mesh,
                [a_l[0], ya, a_l[1]],
                [a_r[0], ya, a_r[1]],
                [m_r[0], yb_main, m_r[1]],
                [m_l[0], yb_main, m_l[1]],
                pcol,
            );
        }
        let m_l = pt(ub_main, -deck_hw);
        let m_r = pt(ub_main, deck_hw);
        let b_l = pt(ub, -deck_hw);
        let b_r = pt(ub, deck_hw);
        up_quad(
            wood_mesh,
            [m_l[0], yb_main - 0.015, m_l[1]],
            [m_r[0], yb_main - 0.015, m_r[1]],
            [b_r[0], yb - 0.015, b_r[1]],
            [b_l[0], yb - 0.015, b_l[1]],
            jcol,
        );
    }
    push_walk_quad(
        walk_faces,
        [d00[0], yd0, d00[1]],
        [d01[0], yd0, d01[1]],
        [d11[0], yd1, d11[1]],
        [d10[0], yd1, d10[1]],
    );
    // Twin dark-steel deck curb angles running along left & right edges of the planks
    for side in [-1.0_f64, 1.0] {
        let e0 = pt(span_u0, side * (deck_hw - 0.02));
        let e1 = pt(span_u1, side * (deck_hw - 0.02));
        dark_metal.beam([e0[0], yd0 + 0.03, e0[1]], [e1[0], yd1 + 0.03, e1[1]], 0.07, 0.06, dark_steel);
    }
    // Concrete deck underside & fascia thickness
    let thick = 0.24;
    facing_quad(
        concrete_mesh,
        [d00[0], yd0 - thick, d00[1]],
        [d10[0], yd1 - thick, d10[1]],
        [d11[0], yd1 - thick, d11[1]],
        [d01[0], yd0 - thick, d01[1]],
        [0.0, -1.0, 0.0],
        shade(wall_col, 0.72),
    );

    // Twin oxide-red structural steel I-beam side trusses with flange/web depth,
    // bolted gusset plates at every panel node, weathered wood/steel top handrail cap,
    // solid lower side plate fascia, proud exterior stanchions & dense dark-red pickets.
    for side in [-1.0_f64, 1.0] {
        let v = side * bridge_hw;
        let p_bot0 = {
            let p = pt(span_u0, v);
            [p[0], yd0 - 0.14, p[1]]
        };
        let p_bot1 = {
            let p = pt(span_u1, v);
            [p[0], yd1 - 0.14, p[1]]
        };
        let p_top0 = {
            let p = pt(span_u0, v);
            [p[0], yd0 + truss_h, p[1]]
        };
        let p_top1 = {
            let p = pt(span_u1, v);
            [p[0], yd1 + truss_h, p[1]]
        };
        // True I-beam bottom chord: wider top & bottom flanges + recessed darker web plate
        red_steel.beam([p_bot0[0], yd0 - 0.29, p_bot0[2]], [p_bot1[0], yd1 - 0.29, p_bot1[2]], 0.24, 0.055, red_dark);
        red_steel.beam([p_bot0[0], yd0 - 0.14, p_bot0[2]], [p_bot1[0], yd1 - 0.14, p_bot1[2]], 0.12, 0.26, shade(red_dark, 0.85));
        red_steel.beam([p_bot0[0], yd0 + 0.01, p_bot0[2]], [p_bot1[0], yd1 + 0.01, p_bot1[2]], 0.24, 0.055, red_main);
        // Lower oxide-red side kick-plate & mid horizontal steel rail chord
        red_steel.beam([p_bot0[0], yd0 + 0.18, p_bot0[2]], [p_bot1[0], yd1 + 0.18, p_bot1[2]], 0.11, 0.26, red_main);
        red_steel.beam([p_bot0[0], yd0 + truss_h * 0.54, p_bot0[2]], [p_bot1[0], yd1 + truss_h * 0.54, p_bot1[2]], 0.11, 0.065, red_dark);
        // Top I-beam chord + oxide-red steel cap channel + warm weathered wood handrail inlay
        red_steel.beam(p_top0, p_top1, 0.16, 0.10, red_main);
        red_steel.beam([p_top0[0], yd0 + truss_h + 0.055, p_top0[2]], [p_top1[0], yd1 + truss_h + 0.055, p_top1[2]], 0.23, 0.045, red_cap);
        wood_mesh.beam([p_top0[0], yd0 + truss_h + 0.082, p_top0[2]], [p_top1[0], yd1 + truss_h + 0.082, p_top1[2]], 0.16, 0.032, rail_wood);

        for i in 0..=bays {
            let u = span_u0 + i as f64 * bay_len;
            let p = pt(u, v);
            let p_out = pt(u, v + side * 0.06);
            let y = deck_y(u);
            // Vertical I-stanchion post + proud exterior vertical steel stiffener flange
            red_steel.beam([p[0], y - 0.26, p[1]], [p[0], y + truss_h + 0.04, p[1]], 0.11, 0.11, red_main);
            red_steel.beam([p_out[0], y - 0.22, p_out[1]], [p_out[0], y + truss_h, p_out[1]], 0.065, 0.055, red_dark);
            // Bolted structural steel gusset plates at top & bottom truss panel nodes
            red_steel.box_(p[0], p[1], y + 0.02, y + 0.24, 0.18, 0.075, bridge_yaw, red_dark, ALL);
            red_steel.box_(p[0], p[1], y + truss_h - 0.22, y + truss_h - 0.02, 0.18, 0.075, bridge_yaw, red_dark, ALL);
            if i < bays {
                let u_next = u + bay_len;
                let pn = pt(u_next, v);
                let yn = deck_y(u_next);
                // Alternating Warren/Pratt diagonal steel truss web strut
                let (da, db) = if i % 2 == 0 {
                    ([p[0], y + 0.14, p[1]], [pn[0], yn + truss_h - 0.04, pn[1]])
                } else {
                    ([p[0], y + truss_h - 0.04, p[1]], [pn[0], yn + 0.14, pn[1]])
                };
                red_steel.beam(da, db, 0.08, 0.08, red_main);
                // Closely spaced vertical safety pickets inside each truss bay (wire pass)
                for k in 1..=5 {
                    let fk = k as f64 / 6.0;
                    let q = lerp2(p, pn, fk);
                    let yq = y + (yn - y) * fk;
                    wires.wire_segment([q[0], yq + 0.12, q[1]], [q[0], yq + truss_h - 0.04, q[1]], 0.024, red_dark);
                }
            }
        }
    }

    // Transverse steel floor cross-beams + under-deck diagonal X-bracing
    for i in 0..=bays {
        let u = span_u0 + i as f64 * bay_len;
        let y = deck_y(u) - 0.24;
        let pl = pt(u, -bridge_hw);
        let pr = pt(u, bridge_hw);
        red_steel.beam([pl[0], y, pl[1]], [pr[0], y, pr[1]], 0.14, 0.22, red_dark);
        if i < bays {
            let un = u + bay_len;
            let yn = deck_y(un) - 0.24;
            let pnl = pt(un, -bridge_hw);
            let pnr = pt(un, bridge_hw);
            dark_metal.beam([pl[0], y - 0.04, pl[1]], [pnr[0], yn - 0.04, pnr[1]], 0.055, 0.055, dark_steel);
            dark_metal.beam([pr[0], y - 0.04, pr[1]], [pnl[0], yn - 0.04, pnl[1]], 0.055, 0.055, dark_steel);
        }
    }

    // 3. NE Stone / Terraced Concrete Slide Mound & Super-Slide Landing
    // Surveyed peak at (-658.0, 2124.8), visible in `01-view-ne-2026.jpg` and `08-fastily-1.jpg`.
    let mound_bot = y_ne_g.min(y_mid_g) - 0.8;
    let mound_top = y_deck1;
    // Build 3 stepped stone/concrete terrace tiers instead of one stark smooth grey ramp
    let ring_at = |hw: f64, hl: f64| -> [[f64; 2]; 4] {
        [
            pt(total_len - hl, -hw),
            pt(total_len + hl, -hw),
            pt(total_len + hl, hw),
            pt(total_len - hl, hw),
        ]
    };
    let tiers: &[(f64, f64, f64, Rgb)] = &[
        (5.1, 4.9, 0.0, shade(stone_mound, 0.92)),
        (4.1, 3.9, 0.34, shade(stone_mound, 1.00)),
        (3.1, 2.9, 0.67, shade(stone_mound, 1.08)),
    ];
    let t_ring = ring_at(2.35, 2.25);
    for (ti, &(hw0, hl0, f0, col)) in tiers.iter().enumerate() {
        let (hw1, hl1, f1) = if ti + 1 < tiers.len() {
            (tiers[ti + 1].0 + 0.15, tiers[ti + 1].1 + 0.15, tiers[ti + 1].2)
        } else {
            (2.35, 2.25, 1.0)
        };
        let y0 = mound_bot + (mound_top - mound_bot) * f0;
        let y1 = mound_bot + (mound_top - mound_bot) * f1 - if ti + 1 == tiers.len() { 0.02 } else { 0.0 };
        concrete_mesh.loft(&ring_at(hw0, hl0), y0, &ring_at(hw1, hl1), y1, col, ti + 1 < tiers.len());
    }
    // Concrete landing slab on top of the slide pyramid
    up_quad(
        walk_mesh,
        [t_ring[0][0], mound_top, t_ring[0][1]],
        [t_ring[1][0], mound_top, t_ring[1][1]],
        [t_ring[2][0], mound_top, t_ring[2][1]],
        [t_ring[3][0], mound_top, t_ring[3][1]],
        deck_col,
    );
    push_walk_quad(
        walk_faces,
        [t_ring[0][0], mound_top, t_ring[0][1]],
        [t_ring[1][0], mound_top, t_ring[1][1]],
        [t_ring[2][0], mound_top, t_ring[2][1]],
        [t_ring[3][0], mound_top, t_ring[3][1]],
    );
    // Dark steel safety guardrail around the 3 non-bridge edges of the slide pyramid top
    for edge in [(t_ring[1], t_ring[2]), (t_ring[2], t_ring[3]), (t_ring[0], t_ring[1])] {
        let (a, b) = edge;
        dark_metal.beam([a[0], mound_top + 1.05, a[1]], [b[0], mound_top + 1.05, b[1]], 0.055, 0.055, dark_steel);
        let n_posts = 4;
        for k in 0..=n_posts {
            let q = lerp2(a, b, k as f64 / n_posts as f64);
            dark_metal.beam([q[0], mound_top, q[1]], [q[0], mound_top + 1.05, q[1]], 0.045, 0.045, dark_steel);
        }
    }

    // Wide brushed stainless-steel Super-Slide descending straight NNE along the
    // bridge axis from the slide mound onto the terracotta/bay-blue play zone
    // (verified directly from `09-playground-aerial.jpg`).
    let slide_dir = fwd;
    let slide_side = right;
    let slide_start = [ne_mound[0] + slide_dir[0] * 2.2, ne_mound[1] + slide_dir[1] * 2.2];
    let slide_len = 9.0;
    let slide_hw = 0.92;
    let slide_end = [slide_start[0] + slide_dir[0] * slide_len, slide_start[1] + slide_dir[1] * slide_len];
    let y_s0 = mound_top - 0.15;
    let y_s1 = ground(slide_end[0], slide_end[1]) + 0.35;
    let segs = 8;
    for i in 0..segs {
        let t0 = i as f64 / segs as f64;
        let t1 = (i + 1) as f64 / segs as f64;
        // S-curve vertical slide profile (steep middle, gentle runout)
        let profile = |t: f64| -> f64 {
            let s = 3.0 * t * t - 2.0 * t * t * t;
            y_s0 + (y_s1 - y_s0) * s
        };
        let p0 = lerp2(slide_start, slide_end, t0);
        let p1 = lerp2(slide_start, slide_end, t1);
        let (ya, yb) = (profile(t0), profile(t1));
        let l0 = [p0[0] + slide_side[0] * slide_hw, ya, p0[1] + slide_side[1] * slide_hw];
        let r0 = [p0[0] - slide_side[0] * slide_hw, ya, p0[1] - slide_side[1] * slide_hw];
        let l1 = [p1[0] + slide_side[0] * slide_hw, yb, p1[1] + slide_side[1] * slide_hw];
        let r1 = [p1[0] - slide_side[0] * slide_hw, yb, p1[1] - slide_side[1] * slide_hw];
        up_quad(chrome_metal, l0, r0, r1, l1, slide_steel);
        // Raised stainless side chutes
        chrome_metal.beam([l0[0], ya + 0.18, l0[2]], [l1[0], yb + 0.18, l1[2]], 0.08, 0.36, shade(slide_steel, 0.90));
        chrome_metal.beam([r0[0], ya + 0.18, r0[2]], [r1[0], yb + 0.18, r1[2]], 0.08, 0.36, shade(slide_steel, 0.90));
        // Concrete backing berm under slide chute
        let ga = ground(p0[0], p0[1]) - 0.5;
        let gb = ground(p1[0], p1[1]) - 0.5;
        wall_seg(concrete_mesh, p0, p1, slide_hw * 2.2, ga, ya - 0.04, gb, yb - 0.04, stone_mound);
    }

    // 4. Crisp Stepped Concrete Amphitheater Risers & Treads immediately NW/left
    // of the red bridge wing wall (matching `01-view-ne-2026.jpg`: weathered
    // mid-grey concrete treads with darker recessed tread-nosing shadow bands &
    // shaded risers stepping down cleanly into the sunken playground bowl).
    let tread_col = srgb_hex(0x9b9991);
    let riser_col = srgb_hex(0x64635d);
    let nosing_shadow = srgb_hex(0x474641);
    for tier in 0..6 {
        let ft = tier as f64;
        let u0 = 2.0 + ft * 0.55;
        let u1 = 10.6 - ft * 0.45;
        let v_in = -(bridge_hw + 0.42 + ft * 0.72);
        let v_out = v_in - 0.74;
        let a_in = pt(u0, v_in);
        let b_in = pt(u1, v_in - 0.45);
        let a_out = pt(u0, v_out);
        let b_out = pt(u1, v_out - 0.45);
        let ga = ground(a_out[0], a_out[1]);
        let gb = ground(b_out[0], b_out[1]);
        let y_step = (y_deck0 - 0.36 - ft * 0.44).max(ga.max(gb) + 0.10);
        let y_nose = y_step - 0.055;
        let y_bot = ga.min(gb) - 0.85;
        // Weathered mid-grey horizontal concrete tread
        up_quad(
            concrete_mesh,
            [a_in[0], y_step, a_in[1]],
            [b_in[0], y_step, b_in[1]],
            [b_out[0], y_step, b_out[1]],
            [a_out[0], y_step, a_out[1]],
            shade(tread_col, 0.96 + 0.06 * tone_hash(53, tier)),
        );
        let nr = [-right[0], 0.0, -right[1]];
        // Dark tread-nosing undercut shadow band directly beneath each step lip
        facing_quad(
            concrete_mesh,
            [a_out[0], y_nose, a_out[1]],
            [b_out[0], y_nose, b_out[1]],
            [b_out[0], y_step, b_out[1]],
            [a_out[0], y_step, a_out[1]],
            nr,
            nosing_shadow,
        );
        // Shaded vertical concrete riser face dropping cleanly down to next step / grade
        facing_quad(
            concrete_mesh,
            [a_out[0], y_bot, a_out[1]],
            [b_out[0], y_bot, b_out[1]],
            [b_out[0], y_nose, b_out[1]],
            [a_out[0], y_nose, a_out[1]],
            nr,
            shade(riser_col, 0.96 - ft * 0.02),
        );
        // South & north step cheek returns
        facing_quad(
            concrete_mesh,
            [a_in[0], y_bot, a_in[1]],
            [a_out[0], y_bot, a_out[1]],
            [a_out[0], y_step, a_out[1]],
            [a_in[0], y_step, a_in[1]],
            [-fwd[0], 0.0, -fwd[1]],
            shade(riser_col, 0.90),
        );
        facing_quad(
            concrete_mesh,
            [b_out[0], y_bot, b_out[1]],
            [b_in[0], y_bot, b_in[1]],
            [b_in[0], y_step, b_in[1]],
            [b_out[0], y_step, b_out[1]],
            [fwd[0], 0.0, fwd[1]],
            shade(riser_col, 0.90),
        );
    }

    // 5. 19th Street Pedestrian Overpass Bridge over J-Church Muni tracks (OSM way/36328159)
    let j0 = plan([-763.69, 2022.92]);
    let j1 = plan([-747.04, 2021.71]);
    let jlen = dist2(j0, j1);
    let jdx = (j1[0] - j0[0]) / jlen;
    let jdz = (j1[1] - j0[1]) / jlen;
    let jnx = -jdz;
    let jnz = jdx;
    let j_mid = lerp2(j0, j1, 0.5);
    let jy0 = ground(j0[0], j0[1]) + 0.25;
    let jy1 = ground(j1[0], j1[1]) + 0.25;
    let j_clear = ground(j_mid[0], j_mid[1]) + 4.4;
    let jy_deck = jy0.max(jy1).max(j_clear);
    let jhw = 1.6;
    let jl0 = [j0[0] + jnx * jhw, jy_deck, j0[1] + jnz * jhw];
    let jr0 = [j0[0] - jnx * jhw, jy_deck, j0[1] - jnz * jhw];
    let jr1 = [j1[0] - jnx * jhw, jy_deck, j1[1] - jnz * jhw];
    let jl1 = [j1[0] + jnx * jhw, jy_deck, j1[1] + jnz * jhw];
    up_quad(walk_mesh, jl0, jr0, jr1, jl1, deck_col);
    push_walk_quad(walk_faces, jl0, jr0, jr1, jl1);
    // Concrete girder fascia & steel railings on both sides
    for side in [-1.0_f64, 1.0] {
        let a = [j0[0] + jnx * jhw * side, j0[1] + jnz * jhw * side];
        let b = [j1[0] + jnx * jhw * side, j1[1] + jnz * jhw * side];
        wall_seg(concrete_mesh, a, b, 0.24, jy_deck - 0.55, jy_deck + 0.22, jy_deck - 0.55, jy_deck + 0.22, wall_col);
        dark_metal.beam([a[0], jy_deck + 1.12, a[1]], [b[0], jy_deck + 1.12, b[1]], 0.06, 0.06, dark_steel);
        for k in 0..=8 {
            let q = lerp2(a, b, k as f64 / 8.0);
            dark_metal.beam([q[0], jy_deck + 0.18, q[1]], [q[0], jy_deck + 1.12, q[1]], 0.05, 0.05, dark_steel);
        }
    }
    // End concrete abutments down to grade
    for end in [j0, j1] {
        let a = [end[0] + jnx * jhw, end[1] + jnz * jhw];
        let b = [end[0] - jnx * jhw, end[1] - jnz * jhw];
        let g = ground(end[0], end[1]) - 0.8;
        wall_seg(concrete_mesh, a, b, 0.85, g, jy_deck - 0.05, g, jy_deck - 0.05, wall_col);
    }
}

// ---------------------------------------------------------------------------
// Part C: Sunken Helen Diller Playground (Retaining Walls, Play Pads,
// Sandpit, Red Arch Swings, Climbing Structures, Post-and-Chain Fencing)
// ---------------------------------------------------------------------------

#[allow(clippy::too_many_arguments)]
fn build_playground(
    walk_mesh: &mut MeshArrays,
    concrete_mesh: &mut MeshArrays,
    play_pads: &mut MeshArrays,
    sand_mesh: &mut MeshArrays,
    soil_mesh: &mut MeshArrays,
    boulder_mesh: &mut MeshArrays,
    red_steel: &mut MeshArrays,
    dark_metal: &mut MeshArrays,
    chrome_metal: &mut MeshArrays,
    wood_mesh: &mut MeshArrays,
    wires: &mut MeshArrays,
    ground: &dyn Fn(f64, f64) -> f64,
) {
    let s = eo_data::groundscale::scale();
    let pg_scaled: Vec<[f64; 2]> = PLAYGROUND_RING.iter().map(|&p| plan(p)).collect();
    let wall_col = srgb_hex(0x87857e); // weathered stone-grey retaining curb
    let cap_col = srgb_hex(0x97958d);
    let pg_conc = srgb_hex(0xb8b4ac); // weathered warm-grey-tan playground brushed concrete
    let rubber_moss = srgb_hex(0x4f634c); // weathered Helen Diller sage-moss EPDM (`09-playground-aerial.jpg`)
    let rubber_olive = srgb_hex(0x5b6c56); // muted coastal sage poured rubber
    let rubber_slate = srgb_hex(0x4b657c); // signature SF Bay muted slate-blue rubber zone
    let rubber_earth = srgb_hex(0x834e3f); // signature weathered terracotta rust-red slide landing pad
    let sand_col = srgb_hex(0xbfa982);
    let mulch_col = srgb_hex(0x3d3327);
    let border_moss = srgb_hex(0x30422b);
    let boulder_cols = [srgb_hex(0x8b8579), srgb_hex(0x7c7870), srgb_hex(0x988e7e)];
    let red_swing = srgb_hex(0x7b241d);
    let dark_steel = srgb_hex(0x232729);
    let slide_steel = srgb_hex(0xb5bbc1);
    let drift_cedar = srgb_hex(0x7b6956); // weathered silvered-cedar driftwood timber (not bright orange)
    let drift_dark = srgb_hex(0x655748);

    // Helper: emit a natural 3-tier craggy granite/sandstone boulder with dark
    // ground-contact shadow skirt on `boulder_mesh` (`shore-rocks:boulders` -> CC0 `seaside_rock`).
    let add_boulder = |bm: &mut MeshArrays, sm: &mut MeshArrays, center: [f64; 2], rx: f64, rz: f64, h: f64, rot: f64, col: Rgb, seed: usize| {
        let y_g = ground(center[0], center[1]);
        let sides = 7;
        let ring_at = |scale: f64, jitter_s: f64, ox: f64, oz: f64| -> Vec<[f64; 2]> {
            (0..sides)
                .map(|k| {
                    let a = rot + TAU * k as f64 / sides as f64;
                    let rj = 1.0 + (tone_hash(seed * 17 + 3, k) - 0.5) * jitter_s;
                    let lx = a.cos() * rx * scale * rj + ox;
                    let lz = a.sin() * rz * scale * rj + oz;
                    [center[0] + lx, center[1] + lz]
                })
                .collect()
        };
        let off_x = (tone_hash(seed, 1) - 0.5) * rx * 0.22;
        let off_z = (tone_hash(seed, 2) - 0.5) * rz * 0.22;
        let r0 = ring_at(1.04, 0.26, 0.0, 0.0);
        let r1 = ring_at(1.10, 0.24, off_x * 0.3, off_z * 0.3);
        let r2 = ring_at(0.84, 0.22, off_x * 0.7, off_z * 0.7);
        let r3 = ring_at(0.42, 0.18, off_x, off_z);
        bm.loft(&r0, y_g - 0.28, &r1, y_g + h * 0.32, shade(col, 0.78), false);
        bm.loft(&r1, y_g + h * 0.32, &r2, y_g + h * 0.76, shade(col, 0.94), false);
        bm.loft(&r2, y_g + h * 0.76, &r3, y_g + h, col, true);
        // Dark ground-contact earth/shadow ring seating the boulder into soil/sand
        let rs = ring_at(1.24, 0.22, 0.0, 0.0);
        for k in 0..sides {
            let a = r0[k];
            let b = r0[(k + 1) % sides];
            let sa = rs[k];
            let sb = rs[(k + 1) % sides];
            up_quad(
                sm,
                [a[0], ground(a[0], a[1]) + 0.025, a[1]],
                [sa[0], ground(sa[0], sa[1]) + 0.015, sa[1]],
                [sb[0], ground(sb[0], sb[1]) + 0.015, sb[1]],
                [b[0], ground(b[0], b[1]) + 0.025, b[1]],
                srgb_hex(0x2c251d),
            );
        }
    };

    // 1. Low Weathered Stone Retaining Curb + Organic Dark-Mulch & Moss Perimeter Border
    // around the active west/north/east Helen Diller Playground bowl.
    // The south/SE embankment (`z > 2140`) stays open natural lawn/landscaped planting.
    let pg_center = crate::geometry::ring_centroid(&pg_scaled);
    for i in 0..pg_scaled.len() {
        let a = pg_scaled[i];
        let b = pg_scaled[(i + 1) % pg_scaled.len()];
        let mid_raw = [
            0.5 * (PLAYGROUND_RING[i][0] + PLAYGROUND_RING[(i + 1) % PLAYGROUND_RING.len()][0]),
            0.5 * (PLAYGROUND_RING[i][1] + PLAYGROUND_RING[(i + 1) % PLAYGROUND_RING.len()][1]),
        ];
        // Leave the south landscaped hillside & bridge entry open (no castle wall!).
        if mid_raw[1] > 2140.0 || dist2(mid_raw, [-667.8, 2146.8]) < 4.5 {
            continue;
        }
        let ga = ground(a[0], a[1]);
        let gb = ground(b[0], b[1]);
        let seg_c = shade(wall_col, 0.94 + 0.10 * tone_hash(41, i));
        // Top sits flush (+0.10 m) with uphill grass; stone curb drops cleanly into bowl.
        wall_seg(concrete_mesh, a, b, 0.28, ga - 0.95, ga + 0.10, gb - 0.95, gb + 0.10, seg_c);
        wall_seg(concrete_mesh, a, b, 0.32, ga + 0.08, ga + 0.13, gb + 0.08, gb + 0.13, shade(cap_col, 0.96 + 0.06 * tone_hash(43, i)));
        // Narrow dark bark-mulch & low dark-moss planted border hugging the interior foot of the curb
        let in_a = lerp2(a, pg_center, 0.075);
        let in_b = lerp2(b, pg_center, 0.075);
        let g_ia = ground(in_a[0], in_a[1]);
        let g_ib = ground(in_b[0], in_b[1]);
        let bed_col = if i % 3 == 0 { border_moss } else { mulch_col };
        let bed_mesh = if i % 3 == 0 { &mut *play_pads } else { &mut *soil_mesh };
        up_quad(
            bed_mesh,
            [a[0], ga + 0.04, a[1]],
            [b[0], gb + 0.04, b[1]],
            [in_b[0], g_ib + 0.10, in_b[1]],
            [in_a[0], g_ia + 0.10, in_a[1]],
            shade(bed_col, 0.92 + 0.14 * tone_hash(47, i)),
        );
    }

    // 2. Terrain-Conforming Weathered Concrete Playground Floor (strictly clipped to
    // the active sunken bowl `in_active_playground_raw`, with subtle slab variation).
    let (mut min_x, mut max_x, mut min_z, mut max_z) = (f64::MAX, f64::MIN, f64::MAX, f64::MIN);
    for p in &pg_scaled {
        min_x = min_x.min(p[0]);
        max_x = max_x.max(p[0]);
        min_z = min_z.min(p[1]);
        max_z = max_z.max(p[1]);
    }
    let step = 2.8;
    let nx = ((max_x - min_x) / step).ceil() as usize;
    let nz = ((max_z - min_z) / step).ceil() as usize;
    for iz in 0..nz {
        for ix in 0..nx {
            let x0 = min_x + ix as f64 * step;
            let z0 = min_z + iz as f64 * step;
            let x1 = (x0 + step).min(max_x);
            let z1 = (z0 + step).min(max_z);
            let cx = 0.5 * (x0 + x1);
            let cz = 0.5 * (z0 + z1);
            if !in_active_playground_raw(cx / s, cz / s) {
                continue;
            }
            let corners = [[x0, z0], [x1, z0], [x1, z1], [x0, z1]];
            let inside_cnt = corners.iter().filter(|p| in_active_playground_raw(p[0] / s, p[1] / s)).count();
            if inside_cnt < 3 {
                continue;
            }
            let lift = 0.095;
            let p00 = [x0, ground(x0, z0) + lift, z0];
            let p10 = [x1, ground(x1, z0) + lift, z0];
            let p11 = [x1, ground(x1, z1) + lift, z1];
            let p01 = [x0, ground(x0, z1) + lift, z1];
            let tile_col = shade(pg_conc, 0.98 + 0.045 * tone_hash(ix * 19 + 3, iz * 23 + 7));
            up_quad(walk_mesh, p00, p01, p11, p10, tile_col);
        }
    }

    // 3. Multi-Tone Organic Poured-Rubber Safety Play Zones matching `09-playground-aerial.jpg`
    // & `14-dolores-palms-slope-2017.jpg`: weathered sage, SF Bay slate-blue, terracotta
    // rust-red slide apron, and warm sandy tan in 4 wavy concentric rings × 28 sectors
    // textured via seamless granular CC0 `park_dirt` `MODE_DETAIL`.
    let rubber_ochre = srgb_hex(0x917c62);
    let rubber_pads: &[([f64; 2], f64, f64, f64, Rgb, Rgb, Rgb)] = &[
        // West climbing & nautical ship pad (weathered sage inner/mid, Bay slate-blue cove)
        ([-676.0, 2121.0], 11.5, 10.0, 0.30, rubber_moss, rubber_olive, rubber_slate),
        // Central-north super-slide landing pad (terracotta rust-red -> Bay slate-blue -> warm sand tan)
        ([-658.5, 2112.0], 11.5, 8.6, -0.18, rubber_earth, rubber_slate, rubber_ochre),
        // Mid-east play pad flanking bridge & swings (Bay slate-blue -> weathered sage -> warm tan)
        ([-647.5, 2124.5], 10.5, 9.2, 0.12, rubber_slate, rubber_moss, rubber_olive),
        // East swing-set rubber zone (weathered coastal sage under red arch swings)
        ([-636.0, 2132.0], 9.2, 7.6, 0.15, rubber_olive, rubber_moss, rubber_ochre),
        // North-east play court pad (warm sandy tan + Bay slate-blue patchwork)
        ([-644.0, 2113.0], 8.5, 6.2, -0.35, rubber_ochre, rubber_slate, rubber_olive),
    ];
    for (pi, &(center_raw, rx_raw, rz_raw, rot, col_in, col_mid, col_out)) in rubber_pads.iter().enumerate() {
        let c = plan(center_raw);
        let (rx, rz) = (rx_raw * s, rz_raw * s);
        let (cr, sr) = (rot.cos(), rot.sin());
        let segs = 24;
        let ring_radii = [0.32_f64, 0.60, 0.84, 1.0];
        let local_r = |a: f64, rf: f64| -> [f64; 2] {
            // Smooth organic sinusoidal perimeter wave (±5.5%) breaks geometric CAD ellipses
            let wave = 1.0 + 0.042 * (a * 3.0 + pi as f64 * 1.4).sin() + 0.024 * (a * 5.0 - pi as f64 * 0.9).cos();
            let lx = a.cos() * rx * rf * wave;
            let lz = a.sin() * rz * rf * wave;
            [c[0] + lx * cr - lz * sr, c[1] + lx * sr + lz * cr]
        };
        let cy = ground(c[0], c[1]) + 0.138;
        for k in 0..segs {
            let a0 = TAU * k as f64 / segs as f64;
            let a1 = TAU * (k + 1) as f64 / segs as f64;
            let q_out0 = local_r(a0, 1.0);
            let q_out1 = local_r(a1, 1.0);
            if !in_active_playground_raw(q_out0[0] / s, q_out0[1] / s)
                || !in_active_playground_raw(q_out1[0] / s, q_out1[1] / s)
            {
                continue;
            }
            let p10 = local_r(a0, ring_radii[0]);
            let p11 = local_r(a1, ring_radii[0]);
            let y10 = ground(p10[0], p10[1]) + 0.136;
            let y11 = ground(p11[0], p11[1]) + 0.136;
            let c0 = shade(col_in, 0.90 + 0.18 * tone_hash(pi * 37 + 1, k));
            up_tri(play_pads, [c[0], cy, c[1]], [p10[0], y10, p10[1]], [p11[0], y11, p11[1]], c0);

            let p20 = local_r(a0, ring_radii[1]);
            let p21 = local_r(a1, ring_radii[1]);
            let y20 = ground(p20[0], p20[1]) + 0.134;
            let y21 = ground(p21[0], p21[1]) + 0.134;
            let mid1_base = if (k + pi) % 3 == 0 { col_mid } else { col_in };
            let c1 = shade(mid1_base, 0.90 + 0.18 * tone_hash(pi * 37 + 7, k));
            up_quad(play_pads, [p10[0], y10, p10[1]], [p20[0], y20, p20[1]], [p21[0], y21, p21[1]], [p11[0], y11, p11[1]], c1);

            let p30 = local_r(a0, ring_radii[2]);
            let p31 = local_r(a1, ring_radii[2]);
            let y30 = ground(p30[0], p30[1]) + 0.131;
            let y31 = ground(p31[0], p31[1]) + 0.131;
            let mid2_base = if (k + pi * 2) % 4 == 0 { col_out } else { col_mid };
            let c2 = shade(mid2_base, 0.90 + 0.18 * tone_hash(pi * 37 + 15, k));
            up_quad(play_pads, [p20[0], y20, p20[1]], [p30[0], y30, p30[1]], [p31[0], y31, p31[1]], [p21[0], y21, p21[1]], c2);

            let y40 = ground(q_out0[0], q_out0[1]) + 0.128;
            let y41 = ground(q_out1[0], q_out1[1]) + 0.128;
            let c3 = shade(col_out, 0.90 + 0.16 * tone_hash(pi * 37 + 23, k));
            up_quad(play_pads, [p30[0], y30, p30[1]], [q_out0[0], y40, q_out0[1]], [q_out1[0], y41, q_out1[1]], [p31[0], y31, p31[1]], c3);
            wall_seg(play_pads, q_out0, q_out1, 0.12, y40 - 0.08, y40 + 0.008, y41 - 0.08, y41 + 0.008, shade(col_out, 0.70));
        }
    }

    // Landscaped SE oak bark-mulch bed (`#544434`) + lighter multi-tone warm cedar
    // engineered wood-chip safety beds (`#8b7254`/`#7d6549`) with subtle weathered
    // concrete curbing under the climbing tower & play ship (eliminating flat dark ovals).
    let garden_bark = srgb_hex(0x544434);
    let cedar_chips_a = srgb_hex(0x8e7456);
    let cedar_chips_b = srgb_hex(0x7c6449);
    let mulch_beds: &[([f64; 2], f64, f64, f64, bool)] = &[
        ([-652.0, 2141.5], 8.8, 5.4, 0.06, false),
        ([-673.2, 2121.4], 4.8, 4.2, 0.15, true),
        ([-668.0, 2116.0], 4.5, 3.2, 0.14, true),
    ];
    for (mi, &(mc_raw, mrx_r, mrz_r, lift_m, is_ewf_chips)) in mulch_beds.iter().enumerate() {
        let mc = plan(mc_raw);
        let (mrx, mrz) = (mrx_r * s, mrz_r * s);
        let mcy = ground(mc[0], mc[1]) + lift_m + 0.03;
        for k in 0..18 {
            let a0 = TAU * k as f64 / 18.0;
            let a1 = TAU * (k + 1) as f64 / 18.0;
            let w0 = 1.0 + 0.08 * (a0 * 3.0 + mi as f64).sin();
            let w1 = 1.0 + 0.08 * (a1 * 3.0 + mi as f64).sin();
            let q0 = [mc[0] + a0.cos() * mrx * w0, mc[1] + a0.sin() * mrz * w0];
            let q1 = [mc[0] + a1.cos() * mrx * w1, mc[1] + a1.sin() * mrz * w1];
            let m0 = lerp2(mc, q0, 0.56);
            let m1 = lerp2(mc, q1, 0.56);
            let ym0 = ground(m0[0], m0[1]) + lift_m + 0.022;
            let ym1 = ground(m1[0], m1[1]) + lift_m + 0.022;
            let y0 = ground(q0[0], q0[1]) + lift_m;
            let y1 = ground(q1[0], q1[1]) + lift_m;
            let base_in = if is_ewf_chips { cedar_chips_a } else { garden_bark };
            let base_out = if is_ewf_chips { cedar_chips_b } else { shade(garden_bark, 0.90) };
            let c_in = shade(base_in, 0.90 + 0.20 * tone_hash(61 + mi * 7, k));
            let c_out = shade(base_out, 0.88 + 0.22 * tone_hash(67 + mi * 7, k));
            up_tri(soil_mesh, [mc[0], mcy, mc[1]], [m0[0], ym0, m0[1]], [m1[0], ym1, m1[1]], c_in);
            up_quad(soil_mesh, [m0[0], ym0, m0[1]], [q0[0], y0, q0[1]], [q1[0], y1, q1[1]], [m1[0], ym1, m1[1]], c_out);
            if is_ewf_chips {
                wall_seg(concrete_mesh, q0, q1, 0.13, y0 - 0.14, y0 + 0.025, y1 - 0.14, y1 + 0.025, wall_col);
            }
        }
    }

    // 4. Crescent Sandpit (OSM way/1061951138) on CC0 `coast_sand_04` with rippled
    // surface + natural sculpted California stone boulder clusters (`shore-rocks:boulders`).
    let sand_scaled: Vec<[f64; 2]> = SANDPIT_RING.iter().map(|&p| plan(p)).collect();
    let sc = crate::geometry::ring_centroid(&sand_scaled);
    let sy_c = ground(sc[0], sc[1]) + 0.18;
    for i in 0..sand_scaled.len() {
        let a = sand_scaled[i];
        let b = sand_scaled[(i + 1) % sand_scaled.len()];
        let ma = lerp2(sc, a, 0.55);
        let mb = lerp2(sc, b, 0.55);
        let yma = ground(ma[0], ma[1]) + 0.16 + 0.04 * (i as f64 * 1.3).sin();
        let ymb = ground(mb[0], mb[1]) + 0.16 + 0.04 * ((i + 1) as f64 * 1.3).sin();
        let ya = ground(a[0], a[1]) + 0.11;
        let yb = ground(b[0], b[1]) + 0.11;
        let s_col0 = shade(sand_col, 0.96 + 0.08 * tone_hash(71, i));
        let s_col1 = shade(sand_col, 0.92 + 0.08 * tone_hash(73, i));
        up_tri(sand_mesh, [sc[0], sy_c, sc[1]], [ma[0], yma, ma[1]], [mb[0], ymb, mb[1]], s_col0);
        up_quad(sand_mesh, [ma[0], yma, ma[1]], [a[0], ya, a[1]], [b[0], yb, b[1]], [mb[0], ymb, mb[1]], s_col1);
        // Low weathered stone edging beneath natural perimeter boulders
        wall_seg(concrete_mesh, a, b, 0.22, ya - 0.25, ya + 0.15, yb - 0.25, yb + 0.15, wall_col);
        let bpos = lerp2(a, b, 0.5);
        let b_rad = 0.50 + 0.26 * tone_hash(79, i);
        let b_h = 0.36 + 0.28 * tone_hash(83, i);
        add_boulder(boulder_mesh, soil_mesh, bpos, b_rad, b_rad * 0.78, b_h, i as f64 * 0.7, boulder_cols[i % boulder_cols.len()], i + 10);
        // Pair every 3rd hero sandpit stone with a smaller nested companion boulder
        if i % 3 == 0 {
            let cpos = lerp2(bpos, a, 0.68);
            add_boulder(
                boulder_mesh,
                soil_mesh,
                cpos,
                b_rad * 0.55,
                b_rad * 0.45,
                b_h * 0.58,
                i as f64 * 1.3 + 0.5,
                boulder_cols[(i + 1) % boulder_cols.len()],
                i + 90,
            );
        }
    }
    // Natural California granite/sandstone boulder clusters along slide hill & bowl rim
    let mound_boulders: &[([f64; 2], f64, f64, f64)] = &[
        ([-663.2, 2124.5], 0.95, 0.72, 0.64),
        ([-662.3, 2125.4], 0.54, 0.44, 0.38),
        ([-661.8, 2121.0], 0.78, 0.62, 0.50),
        ([-653.4, 2123.8], 0.98, 0.74, 0.68),
        ([-652.5, 2124.7], 0.58, 0.46, 0.40),
        ([-654.6, 2127.6], 0.82, 0.64, 0.54),
        ([-664.4, 2131.0], 0.84, 0.64, 0.56),
        ([-679.5, 2127.0], 0.86, 0.66, 0.52),
        ([-680.3, 2126.2], 0.50, 0.42, 0.34),
        ([-641.2, 2118.5], 0.82, 0.62, 0.48),
    ];
    for (bi, &(p_raw, rx, rz, h)) in mound_boulders.iter().enumerate() {
        add_boulder(boulder_mesh, soil_mesh, plan(p_raw), rx, rz, h, bi as f64 * 1.1, boulder_cols[bi % boulder_cols.len()], bi + 50);
    }

    // 5. Red Tubular-Steel Arched Swing Set (OSM way/1061951137: (-642.2, 2133.8) to (-629.8, 2134.5))
    // Visible in both `01-view-ne-2026.jpg` (far right) and `08-fastily-1.jpg` (midground).
    let sw_a = plan([-642.25, 2133.80]);
    let sw_b = plan([-629.85, 2134.47]);
    let sw_len = dist2(sw_a, sw_b);
    let sw_dir = [(sw_b[0] - sw_a[0]) / sw_len, (sw_b[1] - sw_a[1]) / sw_len];
    let sw_perp = [-sw_dir[1], sw_dir[0]];
    let sw_y0 = ground(sw_a[0], sw_a[1]) + 0.15;
    let sw_y1 = ground(sw_b[0], sw_b[1]) + 0.15;
    let sw_h = 3.35;
    // Top crossbar beam
    red_steel.beam([sw_a[0], sw_y0 + sw_h, sw_a[1]], [sw_b[0], sw_y1 + sw_h, sw_b[1]], 0.13, 0.13, red_swing);
    // 4 parabolic red tubular A-frame arches
    for k in 0..4 {
        let t = k as f64 / 3.0;
        let base = lerp2(sw_a, sw_b, t);
        let y = sw_y0 + (sw_y1 - sw_y0) * t;
        let spread = 1.65;
        let arch_pts: Vec<V3> = (0..=8)
            .map(|i| {
                let u = i as f64 / 8.0 * 2.0 - 1.0; // -1..1
                let off = u * spread;
                let h = sw_h * (1.0 - u * u);
                [base[0] + sw_perp[0] * off, y + h, base[1] + sw_perp[1] * off]
            })
            .collect();
        for seg in arch_pts.windows(2) {
            red_steel.beam(seg[0], seg[1], 0.11, 0.11, red_swing);
        }
        // Hanging swing chains + seats (2 swings per bay)
        if k < 3 {
            for seat in [0.33, 0.67] {
                let ts = (k as f64 + seat) / 3.0;
                let ps = lerp2(sw_a, sw_b, ts);
                let ys = sw_y0 + (sw_y1 - sw_y0) * ts;
                for cs in [-0.24_f64, 0.24] {
                    let q = [ps[0] + sw_dir[0] * cs, ps[1] + sw_dir[1] * cs];
                    wires.wire_segment([q[0], ys + sw_h - 0.05, q[1]], [q[0], ys + 0.65, q[1]], 0.018, dark_steel);
                }
                dark_metal.box_(ps[0], ps[1], ys + 0.60, ys + 0.67, 0.26, 0.12, sw_dir[1].atan2(sw_dir[0]), dark_steel, ALL);
            }
        }
    }

    // Secondary toddler swing frame at OSM node/9756274601 (-679.03, 2105.77)
    let ts_c = plan([-679.03, 2105.77]);
    let ts_y = ground(ts_c[0], ts_c[1]) + 0.14;
    let ts_a = [ts_c[0] - 2.0, ts_c[1]];
    let ts_b = [ts_c[0] + 2.0, ts_c[1]];
    red_steel.beam([ts_a[0], ts_y + 2.5, ts_a[1]], [ts_b[0], ts_y + 2.5, ts_b[1]], 0.10, 0.10, red_swing);
    for end in [ts_a, ts_b] {
        red_steel.beam([end[0], ts_y - 0.1, end[1] - 1.2], [end[0], ts_y + 2.5, end[1]], 0.09, 0.09, red_swing);
        red_steel.beam([end[0], ts_y - 0.1, end[1] + 1.2], [end[0], ts_y + 2.5, end[1]], 0.09, 0.09, red_swing);
    }

    // 6. Articulated Helen Diller Silvered-Cedar & Dark-Steel Climbing Towers & Open-Frame
    // Nautical Play Ship (slender tapered round timber poles, slatted wood decks, cargo nets,
    // dark-steel safety rails & stainless slide — zero chunky solid brown blocks!).
    let climbing_posts: &[([f64; 2], f64, f64)] = &[
        ([-673.2, 2121.0], 3.7, 0.11),
        ([-671.8, 2120.2], 4.2, 0.12),
        ([-674.6, 2120.0], 3.0, 0.10),
        ([-671.3, 2122.2], 2.8, 0.10),
        ([-673.8, 2122.9], 3.4, 0.11),
        ([-675.6, 2121.6], 2.4, 0.095),
        ([-672.5, 2121.5], 2.1, 0.095),
    ];
    for (ci, &(p_raw, h, r)) in climbing_posts.iter().enumerate() {
        let p = plan(p_raw);
        let y = ground(p[0], p[1]) + 0.12;
        let col = shade(drift_cedar, 0.88 + 0.22 * tone_hash(89, ci));
        // Slender tapered octagonal silvered-cedar pole with dark steel base collar
        dark_metal.lathe(p[0], p[1], &[[r * 1.18, y - 0.12], [r * 1.15, y + 0.18]], 8, dark_steel, None, None);
        wood_mesh.lathe(
            p[0],
            p[1],
            &[[r * 1.05, y + 0.16], [r * 0.94, y + h * 0.55], [r * 0.82, y + h - 0.06], [0.0, y + h]],
            8,
            col,
            None,
            None,
        );
    }
    // Slatted timber climbing platform + dark-steel safety rails + rope climbing nets
    let c0 = plan([-673.2, 2121.0]);
    let c1 = plan([-671.8, 2120.2]);
    let c2 = plan([-674.6, 2120.0]);
    let c3 = plan([-673.8, 2122.9]);
    let cy0 = ground(c0[0], c0[1]) + 0.14;
    let deck_c = lerp2(lerp2(c0, c1, 0.5), lerp2(c2, c3, 0.5), 0.5);
    let deck_yaw = (c1[1] - c0[1]).atan2(c1[0] - c0[0]);
    let (dc, ds) = (deck_yaw.cos(), deck_yaw.sin());
    for pi in 0..6 {
        let off = -0.82 + pi as f64 * 0.32;
        let px = deck_c[0] - off * ds;
        let pz = deck_c[1] + off * dc;
        let pcol = shade(drift_cedar, 0.90 + 0.18 * tone_hash(97, pi));
        wood_mesh.box_(px, pz, cy0 + 1.55, cy0 + 1.63, 1.15, 0.11, deck_yaw, pcol, ALL);
    }
    // Dark steel frame beams & safety rails tying the climbing tower together
    dark_metal.beam([c0[0], cy0 + 2.45, c0[1]], [c1[0], cy0 + 2.65, c1[1]], 0.055, 0.055, dark_steel);
    dark_metal.beam([c0[0], cy0 + 1.95, c0[1]], [c2[0], cy0 + 2.15, c2[1]], 0.055, 0.055, dark_steel);
    dark_metal.beam([c2[0], cy0 + 1.45, c2[1]], [c3[0], cy0 + 1.65, c3[1]], 0.055, 0.055, dark_steel);
    // Slender brushed stainless mini-slide descending from the timber platform
    let ms_start = [deck_c[0] + dc * 1.15, deck_c[1] + ds * 1.15];
    let ms_end = [ms_start[0] + dc * 2.8, ms_start[1] + ds * 2.8];
    let ms_y0 = cy0 + 1.56;
    let ms_y1 = ground(ms_end[0], ms_end[1]) + 0.30;
    let ms_side = [-ds, dc];
    for si in 0..4 {
        let t0 = si as f64 / 4.0;
        let t1 = (si + 1) as f64 / 4.0;
        let q0 = lerp2(ms_start, ms_end, t0);
        let q1 = lerp2(ms_start, ms_end, t1);
        let ya = ms_y0 + (ms_y1 - ms_y0) * (3.0 * t0 * t0 - 2.0 * t0 * t0 * t0);
        let yb = ms_y0 + (ms_y1 - ms_y0) * (3.0 * t1 * t1 - 2.0 * t1 * t1 * t1);
        let hw_s = 0.32;
        up_quad(
            chrome_metal,
            [q0[0] + ms_side[0] * hw_s, ya, q0[1] + ms_side[1] * hw_s],
            [q0[0] - ms_side[0] * hw_s, ya, q0[1] - ms_side[1] * hw_s],
            [q1[0] - ms_side[0] * hw_s, yb, q1[1] - ms_side[1] * hw_s],
            [q1[0] + ms_side[0] * hw_s, yb, q1[1] + ms_side[1] * hw_s],
            slide_steel,
        );
        chrome_metal.beam(
            [q0[0] + ms_side[0] * hw_s, ya + 0.12, q0[1] + ms_side[1] * hw_s],
            [q1[0] + ms_side[0] * hw_s, yb + 0.12, q1[1] + ms_side[1] * hw_s],
            0.04,
            0.22,
            shade(slide_steel, 0.88),
        );
        chrome_metal.beam(
            [q0[0] - ms_side[0] * hw_s, ya + 0.12, q0[1] - ms_side[1] * hw_s],
            [q1[0] - ms_side[0] * hw_s, yb + 0.12, q1[1] - ms_side[1] * hw_s],
            0.04,
            0.22,
            shade(slide_steel, 0.88),
        );
    }
    for k in 0..5 {
        let h = 0.55 + k as f64 * 0.42;
        wires.wire_segment([c0[0], cy0 + h, c0[1]], [c3[0], cy0 + h, c3[1]], 0.022, srgb_hex(0x8e806b));
        wires.wire_segment([c1[0], cy0 + h, c1[1]], [c2[0], cy0 + h, c2[1]], 0.022, srgb_hex(0x8e806b));
    }

    // Airy open-frame weathered driftwood nautical play ship at (-668.0, 2116.0)
    // (slender curved multi-strake plank rails, open slatted decks, dark-steel ribs
    // & tapered mast with rope shrouds — replaces solid blocky brown box).
    let boat = plan([-668.0, 2116.0]);
    let by = ground(boat[0], boat[1]) + 0.14;
    let b_yaw = -0.35_f64;
    let (bc, bs) = (b_yaw.cos(), b_yaw.sin());
    let bpt = |lx: f64, lz: f64| -> [f64; 2] { [boat[0] + lx * bc - lz * bs, boat[1] + lx * bs + lz * bc] };
    // Curved hull planform stations: tapered bow (+2.75 m) to rounded stern (-2.55 m)
    let hull_x = [-2.55, -1.75, -0.60, 0.65, 1.80, 2.75];
    let hull_w = [0.68, 1.05, 1.12, 1.04, 0.72, 0.08];
    // Open slatted weathered wood deck planks inside the hull
    for pi in 0..10 {
        let lx = -2.1 + pi as f64 * 0.44;
        let t = ((lx + 2.55) / 5.30).clamp(0.0, 1.0);
        let w = (1.0 - (2.0 * t - 1.0).powi(2)).max(0.15).sqrt() * 0.92;
        let p = bpt(lx, 0.0);
        let pcol = shade(drift_cedar, 0.88 + 0.18 * tone_hash(103, pi));
        wood_mesh.box_(p[0], p[1], by + 0.34, by + 0.41, 0.15, w, b_yaw, pcol, ALL);
    }
    // Slender curved open multi-strake driftwood gunwale rails + vertical dark-steel ribs
    for side in [-1.0_f64, 1.0] {
        for i in 0..hull_x.len() {
            let p = bpt(hull_x[i], side * hull_w[i]);
            dark_metal.beam([p[0], by - 0.05, p[1]], [p[0], by + 0.96, p[1]], 0.055, 0.055, dark_steel);
            if i + 1 < hull_x.len() {
                let p2 = bpt(hull_x[i + 1], side * hull_w[i + 1]);
                for (si, &sh) in [0.22_f64, 0.56, 0.90].iter().enumerate() {
                    let scol = shade(if si == 1 { drift_dark } else { drift_cedar }, 0.92 + 0.12 * tone_hash(109 + si, i));
                    wood_mesh.beam([p[0], by + sh, p[1]], [p2[0], by + sh, p2[1]], 0.08, 0.14, scol);
                }
            }
        }
    }
    // Tapered dark-steel mast + yardarm + crow's-nest ring + rope shrouds
    dark_metal.lathe(
        boat[0],
        boat[1],
        &[[0.075, by + 0.30], [0.055, by + 2.2], [0.038, by + 3.95]],
        8,
        dark_steel,
        None,
        None,
    );
    let y_l = bpt(0.0, -1.05);
    let y_r = bpt(0.0, 1.05);
    dark_metal.beam([y_l[0], by + 3.10, y_l[1]], [y_r[0], by + 3.10, y_r[1]], 0.045, 0.045, dark_steel);
    let bow_tip = bpt(2.70, 0.0);
    let stern_l = bpt(-2.45, -0.65);
    let stern_r = bpt(-2.45, 0.65);
    let mast_top = [boat[0], by + 3.85, boat[1]];
    wires.wire_segment(mast_top, [bow_tip[0], by + 0.92, bow_tip[1]], 0.018, srgb_hex(0x7c7467));
    wires.wire_segment(mast_top, [stern_l[0], by + 0.92, stern_l[1]], 0.018, srgb_hex(0x7c7467));
    wires.wire_segment(mast_top, [stern_r[0], by + 0.92, stern_r[1]], 0.018, srgb_hex(0x7c7467));

    // Windmill kinetic play sculpture (OSM node/8809883363 at (-645.99, 2109.0))
    let wm = plan([-645.99, 2109.0]);
    let wmy = ground(wm[0], wm[1]) + 0.14;
    dark_metal.beam([wm[0], wmy - 0.1, wm[1]], [wm[0], wmy + 3.6, wm[1]], 0.10, 0.10, dark_steel);
    for blade in 0..4 {
        let a = blade as f64 * TAU / 4.0 + 0.4;
        red_steel.beam(
            [wm[0], wmy + 3.5, wm[1]],
            [wm[0] + a.cos() * 0.95, wmy + 3.5 + a.sin() * 0.95, wm[1]],
            0.12,
            0.03,
            red_swing,
        );
    }

    // 7. Low Black Steel Post-and-Chain Perimeter Fencing strictly tracking the
    // playground-facing outer curb of the west/north rim walkway (`way/275354768`,
    // matching `01-view-ne-2026.jpg` & `02-may-2025.jpg`). Uses one consistent
    // offset side for the whole smoothed curve so posts never cross the pavement!
    {
        let scaled: Vec<[f64; 2]> = PLAYGROUND_WEST_RIM_WALK.iter().map(|&p| plan(p)).collect();
        let smoothed = smooth_polyline(&scaled, 2);
        let sampled = subdivide_polyline(&smoothed, 2.7);
        let w_scale = 1.0 + (s - 1.0) * 0.50;
        let offset = 3.1 * 0.5 * w_scale + 0.28; // cleanly outside the concrete curb
        let pg_c = plan([-658.0, 2124.0]);
        // Pick one consistent side sign at the midpoint of the curve
        let mid_i = sampled.len() / 2;
        let mp = sampled[mid_i];
        let mn = poly_normal(&sampled, mid_i);
        let side_sign = if dist2([mp[0] + mn[0] * offset, mp[1] + mn[1] * offset], pg_c)
            < dist2([mp[0] - mn[0] * offset, mp[1] - mn[1] * offset], pg_c)
        {
            1.0
        } else {
            -1.0
        };
        let post_at = |idx: usize| -> [f64; 2] {
            let p = sampled[idx];
            let n = poly_normal(&sampled, idx);
            [p[0] + n[0] * offset * side_sign, p[1] + n[1] * offset * side_sign]
        };
        for i in 0..sampled.len() {
            let post = post_at(i);
            // Skip right across the SW bridge entry opening
            if dist2(post, plan([-667.8, 2146.8])) < 5.0 * s {
                continue;
            }
            let y = ground(post[0], post[1]) + 0.05;
            // Bolted square steel base collar + round stanchion post + domed cap finial
            dark_metal.box_(post[0], post[1], y - 0.18, y + 0.05, 0.068, 0.068, 0.0, dark_steel, NO_BOTTOM);
            dark_metal.lathe(
                post[0],
                post[1],
                &[[0.036, y + 0.02], [0.034, y + 0.78], [0.044, y + 0.80], [0.028, y + 0.84], [0.0, y + 0.85]],
                6,
                dark_steel,
                None,
                None,
            );
            if i + 1 < sampled.len() {
                let post2 = post_at(i + 1);
                if dist2(post2, plan([-667.8, 2146.8])) < 5.0 * s || dist2(post, post2) > 4.2 {
                    continue;
                }
                let y2 = ground(post2[0], post2[1]) + 0.05;
                // Smooth 4-segment parabolic sagging dark-steel catenary chain between stanchions
                let c_segs = 4usize;
                for cs in 0..c_segs {
                    let t0 = cs as f64 / c_segs as f64;
                    let t1 = (cs + 1) as f64 / c_segs as f64;
                    let sag0 = 4.0 * t0 * (1.0 - t0) * 0.24;
                    let sag1 = 4.0 * t1 * (1.0 - t1) * 0.24;
                    let q0 = lerp2(post, post2, t0);
                    let q1 = lerp2(post, post2, t1);
                    let cy0 = (y + 0.72) * (1.0 - t0) + (y2 + 0.72) * t0 - sag0;
                    let cy1 = (y + 0.72) * (1.0 - t1) + (y2 + 0.72) * t1 - sag1;
                    wires.wire_segment([q0[0], cy0, q0[1]], [q1[0], cy1, q1[1]], 0.022, dark_steel);
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Part D: Lower-Park Sports Courts (6 Tennis Courts, Basketball, Bike Polo,
// Chain-Link Fencing & 21 Floodlight Masts)
// ---------------------------------------------------------------------------

#[allow(clippy::too_many_arguments)]
fn build_sports_courts(
    court_mesh: &mut MeshArrays,
    line_mesh: &mut MeshArrays,
    concrete_mesh: &mut MeshArrays,
    dark_metal: &mut MeshArrays,
    red_steel: &mut MeshArrays,
    wires: &mut MeshArrays,
    lights: &mut Vec<LandmarkLight>,
    ground: &dyn Fn(f64, f64) -> f64,
) {
    let green_apron = srgb_hex(0x2f5a42);
    let blue_court = srgb_hex(0x2b5e7e);
    let bball_court = srgb_hex(0x4a5b56);
    let polo_asphalt = srgb_hex(0x4d4f50);
    let white_line = srgb_hex(0xe8ecee);
    let curb_col = srgb_hex(0xc4c3bc);
    let fence_post = srgb_hex(0x23282a);
    let fence_wire = srgb_hex(0x363d3f);
    let rim_orange = srgb_hex(0xc94a1c);

    // Helper: emit a thin painted court line quad between two 2D points at elevation y
    let line_quad = |m: &mut MeshArrays, a: [f64; 2], b: [f64; 2], y: f64, w: f64, col: Rgb| {
        let len = dist2(a, b);
        if len < 1e-4 {
            return;
        }
        let nx = -(b[1] - a[1]) / len * (w * 0.5);
        let nz = (b[0] - a[0]) / len * (w * 0.5);
        up_quad(
            m,
            [a[0] + nx, y, a[1] + nz],
            [a[0] - nx, y, a[1] - nz],
            [b[0] - nx, y, b[1] - nz],
            [b[0] + nx, y, b[1] + nz],
            col,
        );
    };

    // Helper: delicate chain-link perimeter fence along a closed ring at elevation y
    // (slender tubular top rail + wire-pass mid/bottom rails & mesh so courts stay
    // airy and never visually block Mission High School in `dolores-mission-high`).
    let add_fence = |ring: &[[f64; 2]], y: f64, h: f64, dark: &mut MeshArrays, w_mesh: &mut MeshArrays| {
        for i in 0..ring.len() {
            let a = ring[i];
            let b = ring[(i + 1) % ring.len()];
            let len = dist2(a, b);
            let n_posts = (len / 4.2).ceil().max(1.0) as usize;
            // Slender top rail (solid) + airy wire mid/bottom rails
            dark.beam([a[0], y + h, a[1]], [b[0], y + h, b[1]], 0.028, 0.028, fence_post);
            w_mesh.wire_segment([a[0], y + h * 0.5, a[1]], [b[0], y + h * 0.5, b[1]], 0.022, fence_post);
            w_mesh.wire_segment([a[0], y + 0.08, a[1]], [b[0], y + 0.08, b[1]], 0.022, fence_post);
            for k in 0..=n_posts {
                let p = lerp2(a, b, k as f64 / n_posts as f64);
                let r = if k == 0 || k == n_posts { 0.030 } else { 0.022 };
                dark.box_(p[0], p[1], y - 0.15, y + h, r, r, 0.0, fence_post, NO_BOTTOM);
            }
            // Translucent wire chain-link strands (vertical every 1.1 m + horizontal every 0.85 m)
            let nv = (len / 1.10).floor() as usize;
            for k in 1..nv {
                let p = lerp2(a, b, k as f64 / nv as f64);
                w_mesh.wire_segment([p[0], y + 0.08, p[1]], [p[0], y + h, p[1]], 0.010, fence_wire);
            }
            let nh = (h / 0.85).floor() as usize;
            for k in 1..nh {
                let yy = y + k as f64 * (h / nh as f64);
                w_mesh.wire_segment([a[0], yy, a[1]], [b[0], yy, b[1]], 0.010, fence_wire);
            }
        }
    };

    // 1. Two 3-Court Tennis Enclosures (level terraced concrete plinth + green apron + 3.5 m chain-link fence)
    let mut enclosure_y = [0.0_f64; 2];
    for (ei, enc) in TENNIS_ENCLOSURES.iter().enumerate() {
        let ring: Vec<[f64; 2]> = enc.iter().map(|&p| plan(p)).collect();
        // Level court terrace at the highest corner/edge ground + 0.14 m so terrain never pokes through.
        let mut y_max = f64::NEG_INFINITY;
        let mut y_min = f64::INFINITY;
        for p in &ring {
            let g = ground(p[0], p[1]);
            y_max = y_max.max(g);
            y_min = y_min.min(g);
        }
        let c = crate::geometry::ring_centroid(&ring);
        y_max = y_max.max(ground(c[0], c[1]));
        let y_apron = y_max + 0.14;
        enclosure_y[ei] = y_apron;

        up_quad(
            court_mesh,
            [ring[0][0], y_apron, ring[0][1]],
            [ring[1][0], y_apron, ring[1][1]],
            [ring[2][0], y_apron, ring[2][1]],
            [ring[3][0], y_apron, ring[3][1]],
            green_apron,
        );
        // Grounded concrete retaining plinth around the terraced tennis court pad
        let y_bot = y_min - 1.1;
        for i in 0..ring.len() {
            wall_seg(concrete_mesh, ring[i], ring[(i + 1) % ring.len()], 0.28, y_bot, y_apron + 0.05, y_bot, y_apron + 0.05, curb_col);
        }
        add_fence(&ring, y_apron, 3.05, dark_metal, wires);
    }

    // 2. Six Blue-Teal Regulation Tennis Courts + Crisp White Lines + Nets
    for (ci, quad_raw) in TENNIS_COURTS.iter().enumerate() {
        let q: [[f64; 2]; 4] = quad_raw.map(plan);
        let y_court = enclosure_y[ci / 3] + 0.012;
        let y_line = y_court + 0.010;
        // Blue inner playing court
        up_quad(
            court_mesh,
            [q[0][0], y_court, q[0][1]],
            [q[1][0], y_court, q[1][1]],
            [q[2][0], y_court, q[2][1]],
            [q[3][0], y_court, q[3][1]],
            blue_court,
        );
        // q[0]=NE, q[1]=SE, q[2]=SW, q[3]=NW -> long axis is (q[0]->q[1]) & (q[3]->q[2])
        let uv = |u: f64, v: f64| -> [f64; 2] {
            let east = lerp2(q[0], q[1], v);
            let west = lerp2(q[3], q[2], v);
            lerp2(west, east, u)
        };
        let lw = 0.075;
        // Outer doubles boundary
        line_quad(line_mesh, uv(0.0, 0.0), uv(1.0, 0.0), y_line, lw, white_line);
        line_quad(line_mesh, uv(0.0, 1.0), uv(1.0, 1.0), y_line, lw, white_line);
        line_quad(line_mesh, uv(0.0, 0.0), uv(0.0, 1.0), y_line, lw, white_line);
        line_quad(line_mesh, uv(1.0, 0.0), uv(1.0, 1.0), y_line, lw, white_line);
        // Singles sidelines (inset 1.37 / 10.97 = 0.125)
        let sinset = 0.125;
        line_quad(line_mesh, uv(sinset, 0.0), uv(sinset, 1.0), y_line, lw, white_line);
        line_quad(line_mesh, uv(1.0 - sinset, 0.0), uv(1.0 - sinset, 1.0), y_line, lw, white_line);
        // Service lines (6.40 / 23.77 = 0.269 from net at v=0.5)
        let s_off = 0.269;
        line_quad(line_mesh, uv(sinset, 0.5 - s_off), uv(1.0 - sinset, 0.5 - s_off), y_line, lw, white_line);
        line_quad(line_mesh, uv(sinset, 0.5 + s_off), uv(1.0 - sinset, 0.5 + s_off), y_line, lw, white_line);
        // Center service line
        line_quad(line_mesh, uv(0.5, 0.5 - s_off), uv(0.5, 0.5 + s_off), y_line, lw, white_line);

        // Tennis net across v = 0.5 (extending 0.9 m past doubles sidelines)
        let net_w = uv(-0.08, 0.5);
        let net_e = uv(1.08, 0.5);
        let net_h = 1.04;
        dark_metal.box_(net_w[0], net_w[1], y_court, y_court + net_h, 0.045, 0.045, 0.0, fence_post, NO_BOTTOM);
        dark_metal.box_(net_e[0], net_e[1], y_court, y_court + net_h, 0.045, 0.045, 0.0, fence_post, NO_BOTTOM);
        // Crisp white net headband tape
        line_mesh.beam([net_w[0], y_court + net_h - 0.03, net_w[1]], [net_e[0], y_court + net_h - 0.03, net_e[1]], 0.04, 0.07, white_line);
        // Wire net mesh
        for k in 1..4 {
            let yy = y_court + k as f64 * (net_h / 4.0);
            wires.wire_segment([net_w[0], yy, net_w[1]], [net_e[0], yy, net_e[1]], 0.012, fence_post);
        }
        for k in 1..14 {
            let p = lerp2(net_w, net_e, k as f64 / 14.0);
            wires.wire_segment([p[0], y_court + 0.05, p[1]], [p[0], y_court + net_h - 0.05, p[1]], 0.012, fence_post);
        }
    }

    // 3. Basketball Court (OSM way/393302711 inside way/1107106609) + 2 Hoops
    let bb_enc: Vec<[f64; 2]> = BASKETBALL_ENCLOSURE.iter().map(|&p| plan(p)).collect();
    let y_bb = bb_enc.iter().map(|p| ground(p[0], p[1])).fold(f64::NEG_INFINITY, f64::max) + 0.14;
    let y_bb_min = bb_enc.iter().map(|p| ground(p[0], p[1])).fold(f64::INFINITY, f64::min) - 1.0;
    up_quad(
        court_mesh,
        [bb_enc[0][0], y_bb, bb_enc[0][1]],
        [bb_enc[1][0], y_bb, bb_enc[1][1]],
        [bb_enc[2][0], y_bb, bb_enc[2][1]],
        [bb_enc[3][0], y_bb, bb_enc[3][1]],
        bball_court,
    );
    for i in 0..bb_enc.len() {
        wall_seg(concrete_mesh, bb_enc[i], bb_enc[(i + 1) % bb_enc.len()], 0.25, y_bb_min, y_bb + 0.04, y_bb_min, y_bb + 0.04, curb_col);
    }
    add_fence(&bb_enc, y_bb, 3.05, dark_metal, wires);

    // Basketball markings & two regulation hoops
    let bq: [[f64; 2]; 4] = BASKETBALL_COURT.map(plan);
    let buv = |u: f64, v: f64| -> [f64; 2] {
        // bq[0]=NE, bq[1]=SE, bq[2]=SW, bq[3]=NW -> u runs W->E (long axis ~25.5 m), v runs N->S (~14.8 m)
        let north = lerp2(bq[3], bq[0], u);
        let south = lerp2(bq[2], bq[1], u);
        lerp2(north, south, v)
    };
    let y_bl = y_bb + 0.016;
    line_quad(line_mesh, buv(0.0, 0.0), buv(1.0, 0.0), y_bl, 0.08, white_line);
    line_quad(line_mesh, buv(0.0, 1.0), buv(1.0, 1.0), y_bl, 0.08, white_line);
    line_quad(line_mesh, buv(0.0, 0.0), buv(0.0, 1.0), y_bl, 0.08, white_line);
    line_quad(line_mesh, buv(1.0, 0.0), buv(1.0, 1.0), y_bl, 0.08, white_line);
    line_quad(line_mesh, buv(0.5, 0.0), buv(0.5, 1.0), y_bl, 0.08, white_line);
    // Keys at east & west ends + hoops
    for end in [0.0_f64, 1.0] {
        let inward = if end == 0.0 { 1.0 } else { -1.0 };
        let k_end = end + inward * 0.21;
        line_quad(line_mesh, buv(end, 0.34), buv(k_end, 0.34), y_bl, 0.07, white_line);
        line_quad(line_mesh, buv(end, 0.66), buv(k_end, 0.66), y_bl, 0.07, white_line);
        line_quad(line_mesh, buv(k_end, 0.34), buv(k_end, 0.66), y_bl, 0.07, white_line);

        let pole = buv(end - inward * 0.03, 0.5);
        let board = buv(end + inward * 0.04, 0.5);
        let rim = buv(end + inward * 0.065, 0.5);
        let dir = [board[0] - pole[0], board[1] - pole[1]];
        let yaw = dir[1].atan2(dir[0]);
        dark_metal.box_(pole[0], pole[1], y_bb, y_bb + 3.55, 0.08, 0.08, yaw, fence_post, NO_BOTTOM);
        dark_metal.beam([pole[0], y_bb + 3.45, pole[1]], [board[0], y_bb + 3.45, board[1]], 0.10, 0.10, fence_post);
        // Backboard
        line_mesh.box_(board[0], board[1], y_bb + 2.95, y_bb + 4.02, 0.04, 0.92, yaw, white_line, ALL);
        // Orange hoop rim
        red_steel.box_(rim[0], rim[1], y_bb + 3.03, y_bb + 3.08, 0.24, 0.24, yaw, rim_orange, ALL);
    }

    // 4. Multi-Use / Bike Polo Court (OSM way/408445904)
    let polo: Vec<[f64; 2]> = BIKE_POLO_RING.iter().map(|&p| plan(p)).collect();
    let y_polo = polo.iter().map(|p| ground(p[0], p[1])).fold(f64::NEG_INFINITY, f64::max) + 0.12;
    let y_polo_min = polo.iter().map(|p| ground(p[0], p[1])).fold(f64::INFINITY, f64::min) - 0.9;
    let pc = crate::geometry::ring_centroid(&polo);
    for i in 0..polo.len() {
        let a = polo[i];
        let b = polo[(i + 1) % polo.len()];
        up_tri(court_mesh, [pc[0], y_polo, pc[1]], [a[0], y_polo, a[1]], [b[0], y_polo, b[1]], polo_asphalt);
        wall_seg(concrete_mesh, a, b, 0.22, y_polo_min, y_polo + 0.06, y_polo_min, y_polo + 0.06, curb_col);
    }
    add_fence(&polo, y_polo, 1.45, dark_metal, wires);

    // 5. 21 Slender Tennis & Basketball Court Light Poles (OSM `man_made=mast`,
    // refined to match `05-mission-high.jpg`: slim ~6.3 m tapered tubular poles
    // with low-profile LED heads so they stay cleanly down at ground-floor level).
    for &m_raw in COURT_MASTS {
        let p = plan(m_raw);
        let y = ground(p[0], p[1]);
        let h = 6.3;
        dark_metal.lathe(
            p[0],
            p[1],
            &[
                [0.08, y - 0.35],
                [0.06, y + 0.35],
                [0.045, y + h * 0.5],
                [0.036, y + h],
            ],
            6,
            fence_post,
            None,
            None,
        );
        dark_metal.box_(p[0], p[1], y + h - 0.04, y + h + 0.04, 0.34, 0.08, 0.0, fence_post, ALL);
        line_mesh.box_(p[0], p[1], y + h - 0.06, y + h - 0.03, 0.30, 0.07, 0.0, white_line, ALL);
        lights.push(LandmarkLight {
            meshed_lens: false,
            covered_road: false,
            pos: [p[0], y + h - 0.12, p[1]],
            base: [p[0], y, p[1]],
            colour_linear: [1.0, 0.92, 0.78],
            intensity: 2800.0,
            range_m: 32.0,
            decay: 2.0,
            angle: 1.05,
            penumbra: 0.45,
            source_lift_m: 0.0,
        });
    }
}

// ---------------------------------------------------------------------------
// Part E: Concrete Staircases, Planters, and SF Rec & Park Restroom Pavilions
// ---------------------------------------------------------------------------

#[allow(clippy::too_many_arguments)]
fn build_stairs_and_pavilions(
    concrete_mesh: &mut MeshArrays,
    dark_metal: &mut MeshArrays,
    wood_mesh: &mut MeshArrays,
    soil_mesh: &mut MeshArrays,
    glass_mesh: &mut MeshArrays,
    ground: &dyn Fn(f64, f64) -> f64,
) {
    let conc = srgb_hex(0xcac9c2);
    let dark_steel = srgb_hex(0x252a2c);
    let roof_metal = srgb_hex(0x3a3f42);
    let recess_dark = srgb_hex(0x1f2224);
    let soil_col = srgb_hex(0x524231);

    // 1. All 14 Surveyed Concrete Staircases with Handrails
    for st in STAIRS {
        let pts: Vec<[f64; 2]> = st.pts.iter().map(|&p| plan(p)).collect();
        let total_len: f64 = pts.windows(2).map(|w| dist2(w[0], w[1])).sum();
        if total_len < 0.3 {
            continue;
        }
        let n_steps = st.steps.clamp(3, 24);
        let hw = st.width_m * 0.5;
        let sample_along = |s_dist: f64| -> ([f64; 2], [f64; 2]) {
            let mut acc = 0.0;
            for seg in pts.windows(2) {
                let l = dist2(seg[0], seg[1]);
                if acc + l >= s_dist || l < 1e-6 {
                    let t = if l > 1e-6 { ((s_dist - acc) / l).clamp(0.0, 1.0) } else { 0.0 };
                    let n = [-(seg[1][1] - seg[0][1]) / l.max(1e-6), (seg[1][0] - seg[0][0]) / l.max(1e-6)];
                    return (lerp2(seg[0], seg[1], t), n);
                }
                acc += l;
            }
            let last = pts[pts.len() - 1];
            let prev = pts[pts.len() - 2];
            let l = dist2(prev, last).max(1e-6);
            (last, [-(last[1] - prev[1]) / l, (last[0] - prev[0]) / l])
        };

        let y0 = ground(pts[0][0], pts[0][1]) + 0.14;
        let y1 = ground(pts[pts.len() - 1][0], pts[pts.len() - 1][1]) + 0.14;
        for k in 0..n_steps {
            let t0 = k as f64 / n_steps as f64;
            let t1 = (k + 1) as f64 / n_steps as f64;
            let (p0, n0) = sample_along(t0 * total_len);
            let (p1, n1) = sample_along(t1 * total_len);
            let yt = y0 + (y1 - y0) * ((k as f64 + 0.5) / n_steps as f64);
            let g_step = ground(0.5 * (p0[0] + p1[0]), 0.5 * (p0[1] + p1[1]));
            let tread_y = yt.max(g_step + 0.12);
            let bot_y = g_step.min(tread_y) - 0.55;
            let a = [p0[0] + n0[0] * hw, p0[1] + n0[1] * hw];
            let b = [p0[0] - n0[0] * hw, p0[1] - n0[1] * hw];
            let c = [p1[0] - n1[0] * hw, p1[1] - n1[1] * hw];
            let d = [p1[0] + n1[0] * hw, p1[1] + n1[1] * hw];
            up_quad(
                concrete_mesh,
                [a[0], tread_y, a[1]],
                [b[0], tread_y, b[1]],
                [c[0], tread_y, c[1]],
                [d[0], tread_y, d[1]],
                conc,
            );
            // Step riser faces & cheek stringer walls
            let riser_c = shade(conc, 0.87);
            wall_seg(concrete_mesh, a, b, 0.08, bot_y, tread_y, bot_y, tread_y, riser_c);
            wall_seg(concrete_mesh, a, d, 0.16, bot_y, tread_y + 0.08, bot_y, tread_y + 0.08, shade(conc, 0.94));
            wall_seg(concrete_mesh, b, c, 0.16, bot_y, tread_y + 0.08, bot_y, tread_y + 0.08, shade(conc, 0.94));
        }

        // Tubular steel handrails on both sides of the stair flight
        for side in [-1.0_f64, 1.0] {
            let (p_start, n_start) = sample_along(0.0);
            let (p_end, n_end) = sample_along(total_len);
            let r0 = [p_start[0] + n_start[0] * hw * side, y0 + 0.95, p_start[1] + n_start[1] * hw * side];
            let r1 = [p_end[0] + n_end[0] * hw * side, y1 + 0.95, p_end[1] + n_end[1] * hw * side];
            dark_metal.beam(r0, r1, 0.045, 0.045, dark_steel);
            for k in 0..=2 {
                let p = lerp3(r0, r1, k as f64 / 2.0);
                dark_metal.beam([p[0], p[1] - 0.98, p[2]], p, 0.04, 0.04, dark_steel);
            }
        }
    }

    // 2. East 19th/Dolores Architectural Concrete Planters (4 surveyed rectangles)
    for ring_raw in EAST_PLANTERS {
        let ring: Vec<[f64; 2]> = ring_raw.iter().map(|&p| plan(p)).collect();
        let y_base = ring.iter().map(|p| ground(p[0], p[1])).fold(f64::INFINITY, f64::min) - 0.5;
        let y_top = ring.iter().map(|p| ground(p[0], p[1])).fold(f64::NEG_INFINITY, f64::max) + 0.65;
        for i in 0..ring.len() {
            wall_seg(concrete_mesh, ring[i], ring[(i + 1) % ring.len()], 0.26, y_base, y_top, y_base, y_top, conc);
        }
        let c = crate::geometry::ring_centroid(&ring);
        for i in 0..ring.len() {
            let a = ring[i];
            let b = ring[(i + 1) % ring.len()];
            up_tri(soil_mesh, [c[0], y_top - 0.08, c[1]], [a[0], y_top - 0.08, a[1]], [b[0], y_top - 0.08, b[1]], soil_col);
        }
    }

    // 3. Two Low-Slung Earth-Sheltered SF Rec & Park Restroom / Clubhouse Pavilions
    // Seated on the downhill terrace level (`y_min`) with deep grounded weathered
    // board-formed concrete retaining plinths, tight uniform coping sills, flush
    // concrete corner pilasters, vertical cedar slat relief over a recessed dark
    // shadow backing, and a mullioned clerestory transom window band.
    let build_pavilion = |ring_raw: &[[f64; 2]], h_wall: f64, floor_blend: f64, conc_m: &mut MeshArrays, wood_m: &mut MeshArrays, metal_m: &mut MeshArrays, glass_m: &mut MeshArrays, soil_m: &mut MeshArrays| {
        let ring: Vec<[f64; 2]> = ring_raw.iter().map(|&p| plan(p)).collect();
        let c = crate::geometry::ring_centroid(&ring);
        let y_min = ring.iter().map(|p| ground(p[0], p[1])).fold(f64::INFINITY, f64::min);
        let y_max = ring.iter().map(|p| ground(p[0], p[1])).fold(f64::NEG_INFINITY, f64::max);
        let y0 = y_min - 2.4;
        let y_floor = y_min + (y_max - y_min) * floor_blend + 0.05;
        let y_top = y_floor + h_wall;
        let y_plinth = y_floor + 0.68;
        let y_clere_bot = y_top - 0.36;
        let wall_conc = srgb_hex(0x7e7c75);
        let pier_conc = srgb_hex(0x8d8b83);
        let sill_conc = srgb_hex(0x9d9b93);
        let reveal_dark = srgb_hex(0x4e4d48);
        let wood_slat = srgb_hex(0x986f46); // warmer sunlit cedar louver relief
        let backing_dark = srgb_hex(0x251f1a); // warm dark-bronze recessed backing
        let clere_glass = srgb_hex(0x607686); // sky-reflecting clerestory transom glass
        let apron_mulch = srgb_hex(0x3b3226);

        // Deep grounded weathered board-formed concrete base retaining plinth (no overhang!)
        conc_m.prism(&ring, y0, y_plinth, wall_conc, true, false);
        // Dark recessed shadow backing wall behind vertical cedar slat screen
        let back_ring: Vec<[f64; 2]> = crate::geometry::scale_ring(&ring, c[0], c[1], 0.985);
        metal_m.prism(&back_ring, y_plinth + 0.03, y_clere_bot + 0.02, backing_dark, false, false);

        // Sleek flush-revealed concrete corner pilasters seated deeply into the slope
        let n_corners = ring.len();
        for i in 0..n_corners {
            let p = ring[i];
            let next = ring[(i + 1) % n_corners];
            let yaw = (next[1] - p[1]).atan2(next[0] - p[0]);
            conc_m.box_(p[0], p[1], y0, y_clere_bot + 0.02, 0.14, 0.14, yaw, pier_conc, NO_BOTTOM);
        }

        // Uniform 3.5 cm coping sill, horizontal board-form reveal grooves, grounded
        // bark-mulch slope collar, deeper vertical cedar louvers & mullioned clerestory
        for i in 0..n_corners {
            let a = ring[i];
            let b = ring[(i + 1) % n_corners];
            let len = dist2(a, b);
            if len < 0.8 {
                continue;
            }
            let dir = [(b[0] - a[0]) / len, (b[1] - a[1]) / len];
            let mut out_n = [dir[1], -dir[0]];
            let mid = lerp2(a, b, 0.5);
            if (mid[0] - c[0]) * out_n[0] + (mid[1] - c[1]) * out_n[1] < 0.0 {
                out_n = [-out_n[0], -out_n[1]];
            }
            let yaw = dir[1].atan2(dir[0]);

            // Tight uniform architectural coping sill (3.5 cm proud — zero heavy shadow shelf)
            let sa = [a[0] + out_n[0] * 0.035, a[1] + out_n[1] * 0.035];
            let sb = [b[0] + out_n[0] * 0.035, b[1] + out_n[1] * 0.035];
            wall_seg(conc_m, sa, sb, 0.08, y_plinth - 0.02, y_plinth + 0.06, y_plinth - 0.02, y_plinth + 0.06, sill_conc);
            // Crisp horizontal board-form architectural reveal grooves along the concrete plinth
            for &dy_rev in &[-0.34_f64, -0.78] {
                let ra = [a[0] + out_n[0] * 0.015, a[1] + out_n[1] * 0.015];
                let rb = [b[0] + out_n[0] * 0.015, b[1] + out_n[1] * 0.015];
                wall_seg(conc_m, ra, rb, 0.035, y_plinth + dy_rev - 0.015, y_plinth + dy_rev + 0.015, y_plinth + dy_rev - 0.015, y_plinth + dy_rev + 0.015, reveal_dark);
            }

            // Narrow grounded dark bark-mulch earth collar softening concrete-to-grass contact
            let ea = [a[0] + out_n[0] * 0.55, a[1] + out_n[1] * 0.55];
            let eb = [b[0] + out_n[0] * 0.55, b[1] + out_n[1] * 0.55];
            let ga0 = ground(a[0], a[1]) + 0.04;
            let gb0 = ground(b[0], b[1]) + 0.04;
            let ga1 = ground(ea[0], ea[1]) + 0.02;
            let gb1 = ground(eb[0], eb[1]) + 0.02;
            up_quad(
                soil_m,
                [a[0], ga0, a[1]],
                [b[0], gb0, b[1]],
                [eb[0], gb1, eb[1]],
                [ea[0], ga1, ea[1]],
                apron_mulch,
            );

            // Slim dark-bronze ledger rails framing the cedar screen top & bottom
            let inset = 0.18;
            let pa = [a[0] + dir[0] * inset + out_n[0] * 0.04, a[1] + dir[1] * inset + out_n[1] * 0.04];
            let pb = [b[0] - dir[0] * inset + out_n[0] * 0.04, b[1] - dir[1] * inset + out_n[1] * 0.04];
            wall_seg(metal_m, pa, pb, 0.065, y_plinth + 0.06, y_plinth + 0.11, y_plinth + 0.06, y_plinth + 0.11, dark_steel);
            wall_seg(metal_m, pa, pb, 0.065, y_clere_bot - 0.05, y_clere_bot + 0.01, y_clere_bot - 0.05, y_clere_bot + 0.01, dark_steel);

            // Deeper sculpted vertical cedar louvers (`0.11 m` wide × `0.12 m` deep every `0.21 m`)
            let span = (len - 2.0 * inset - 0.14).max(0.0);
            let n_slats = (span / 0.21).floor() as usize;
            for k in 0..=n_slats {
                let d = inset + 0.07 + if n_slats > 0 { span * (k as f64 / n_slats as f64) } else { 0.0 };
                let sp = [a[0] + dir[0] * d + out_n[0] * 0.055, a[1] + dir[1] * d + out_n[1] * 0.055];
                let tone = 0.88 + 0.22 * tone_hash(i * 31 + 7, k);
                wood_m.box_(
                    sp[0],
                    sp[1],
                    y_plinth + 0.10,
                    y_clere_bot - 0.04,
                    0.055,
                    0.062,
                    yaw,
                    shade(wood_slat, tone),
                    ALL,
                );
            }

            // Crisp dark vertical mullions + thin horizontal bronze transom bar on clerestory
            let n_mull = (len / 0.90).round().max(2.0) as usize;
            for k in 0..=n_mull {
                let q = lerp2(a, b, k as f64 / n_mull as f64);
                let mp = [q[0] - out_n[0] * 0.02, q[1] - out_n[1] * 0.02];
                metal_m.box_(mp[0], mp[1], y_clere_bot, y_top - 0.03, 0.028, 0.045, yaw, dark_steel, ALL);
            }
            let ta = [a[0] - out_n[0] * 0.02, a[1] - out_n[1] * 0.02];
            let tb = [b[0] - out_n[0] * 0.02, b[1] - out_n[1] * 0.02];
            let y_tmid = 0.5 * (y_clere_bot + y_top - 0.03);
            wall_seg(metal_m, ta, tb, 0.04, y_tmid - 0.015, y_tmid + 0.015, y_tmid - 0.015, y_tmid + 0.015, dark_steel);
        }

        // Recessed reflective clerestory transom glazing band under overhanging roof
        let clere_ring: Vec<[f64; 2]> = crate::geometry::scale_ring(&ring, c[0], c[1], 0.96);
        glass_m.prism(&clere_ring, y_clere_bot, y_top - 0.02, clere_glass, false, false);
        // Dark interior clerestory backing behind glass + slim overhanging bronze roof fascia
        let inner: Vec<[f64; 2]> = crate::geometry::scale_ring(&ring, c[0], c[1], 0.92);
        metal_m.prism(&inner, y_clere_bot, y_top, recess_dark, false, false);
        let roof: Vec<[f64; 2]> = crate::geometry::scale_ring(&ring, c[0], c[1], 1.07);
        metal_m.prism(&roof, y_top - 0.04, y_top + 0.13, roof_metal, true, true);
    };

    build_pavilion(CLUBHOUSE_RING, 3.25, 0.25, concrete_mesh, wood_mesh, dark_metal, glass_mesh, soil_mesh);
    // SE Playground restroom (`1061951136`) is earth-sheltered into the steep SE
    // bank (`floor_blend = 0.0`, `h_wall = 2.40 m`) so its low roofline stays
    // tucked below the upper hillside terrace and eye line in `dolores-overview-sw`.
    build_pavilion(SE_RESTROOM_RING, 2.40, 0.0, concrete_mesh, wood_mesh, dark_metal, glass_mesh, soil_mesh);
}

// ---------------------------------------------------------------------------
// Part F: Benches, Picnic Tables, Walkway Lamp Posts & Monuments
// ---------------------------------------------------------------------------

/// Find approximate walkway tangent angle at a surveyed point so benches face the path.
fn nearest_walk_yaw(raw_p: [f64; 2]) -> f64 {
    let mut best_d = f64::INFINITY;
    let mut best_yaw = 0.0;
    for w in WALKWAYS {
        for seg in w.pts.windows(2) {
            let d = seg_dist(raw_p, seg[0], seg[1]);
            if d < best_d {
                best_d = d;
                best_yaw = (seg[1][1] - seg[0][1]).atan2(seg[1][0] - seg[0][0]);
            }
        }
    }
    best_yaw
}

#[allow(clippy::too_many_arguments)]
fn build_furniture_and_lamps(
    concrete_mesh: &mut MeshArrays,
    wood_mesh: &mut MeshArrays,
    dark_metal: &mut MeshArrays,
    chrome_metal: &mut MeshArrays,
    globe_mesh: &mut MeshArrays,
    lights: &mut Vec<LandmarkLight>,
    ground: &dyn Fn(f64, f64) -> f64,
) {
    let bench_wood = srgb_hex(0x7c573a);
    let table_wood = srgb_hex(0x825e40);
    let iron = srgb_hex(0x212527);
    let conc_bench = srgb_hex(0xbfbdbc);
    let lamp_green = srgb_hex(0x24332a); // classic SF park dark forest-green cast iron
    let recycle_blue = srgb_hex(0x21486a); // SF Recology park recycling bin blue
    let fountain_steel = srgb_hex(0xb8c0c6);
    let globe_white = srgb_hex(0xebe6d6);
    let bronze = srgb_hex(0x463d31);

    // 1. 42 Surveyed Slatted Redwood Park Benches with Cast-Iron Armrests & Bolted Feet
    for (bi, &(rx, rz, backrest)) in WOOD_BENCHES.iter().enumerate() {
        let p = plan([rx, rz]);
        let y = ground(p[0], p[1]) + 0.08;
        let yaw = nearest_walk_yaw([rx, rz]);
        let (c, s) = (yaw.cos(), yaw.sin());
        let local = |lx: f64, lz: f64| -> [f64; 2] { [p[0] + lx * c - lz * s, p[1] + lx * s + lz * c] };
        let b_tone = 0.92 + 0.14 * tone_hash(127, bi);

        // Cast-iron legs, bolted base plates & curved armrests
        for lx in [-0.74_f64, 0.74] {
            let leg = local(lx, 0.0);
            dark_metal.box_(leg[0], leg[1], y - 0.12, y + 0.44, 0.036, 0.24, yaw, iron, NO_BOTTOM);
            dark_metal.box_(leg[0], leg[1], y - 0.04, y + 0.02, 0.065, 0.28, yaw, iron, NO_BOTTOM);
            // Cast-iron side armrest looping cleanly above seat
            dark_metal.box_(leg[0], leg[1], y + 0.60, y + 0.64, 0.028, 0.23, yaw, iron, ALL);
            let arm_f = local(lx, 0.19);
            dark_metal.box_(arm_f[0], arm_f[1], y + 0.44, y + 0.62, 0.025, 0.025, yaw, iron, ALL);
        }
        // 3 contoured individual redwood seat slats with crisp gaps
        for (si, &lz) in [-0.15_f64, 0.0, 0.15].iter().enumerate() {
            let sp = local(0.0, lz);
            wood_mesh.box_(
                sp[0],
                sp[1],
                y + 0.425,
                y + 0.465,
                0.94,
                0.058,
                yaw,
                shade(bench_wood, b_tone * (0.96 + 0.06 * si as f64)),
                ALL,
            );
        }
        if backrest {
            // 2 contoured redwood backrest slats + rear cast-iron uprights
            for &(by_lo, by_hi, lz, shade_k) in &[(0.57_f64, 0.69, -0.22, 0.94), (0.73, 0.85, -0.24, 1.00)] {
                let back = local(0.0, lz);
                wood_mesh.box_(back[0], back[1], y + by_lo, y + by_hi, 0.94, 0.024, yaw, shade(bench_wood, b_tone * shade_k), ALL);
            }
            for lx in [-0.74_f64, 0.74] {
                let post = local(lx, -0.25);
                dark_metal.box_(post[0], post[1], y + 0.42, y + 0.87, 0.028, 0.028, yaw, iron, ALL);
            }
        }
    }

    // 2. Monolithic Cast-Concrete Seat Benches
    for &(a_raw, b_raw) in CONCRETE_BENCHES {
        let (a, b) = (plan(a_raw), plan(b_raw));
        let ya = ground(a[0], a[1]);
        let yb = ground(b[0], b[1]);
        wall_seg(concrete_mesh, a, b, 0.52, ya - 0.35, ya + 0.48, yb - 0.35, yb + 0.48, conc_bench);
        wall_seg(concrete_mesh, a, b, 0.56, ya + 0.46, ya + 0.52, yb + 0.46, yb + 0.52, shade(conc_bench, 1.05));
    }

    // 3. 10 Surveyed Slatted Wooden Picnic Tables
    for (ti, &p_raw) in PICNIC_TABLES.iter().enumerate() {
        let p = plan(p_raw);
        let y = ground(p[0], p[1]) + 0.08;
        let yaw = nearest_walk_yaw(p_raw);
        let (c, s) = (yaw.cos(), yaw.sin());
        let local = |lx: f64, lz: f64| -> [f64; 2] { [p[0] + lx * c - lz * s, p[1] + lx * s + lz * c] };
        let tt = 0.93 + 0.14 * tone_hash(131, ti);
        // 4-plank slatted redwood tabletop
        for &lz in &[-0.27_f64, -0.09, 0.09, 0.27] {
            let tp = local(0.0, lz);
            wood_mesh.box_(tp[0], tp[1], y + 0.73, y + 0.78, 1.06, 0.072, yaw, shade(table_wood, tt), ALL);
        }
        // Twin 2-plank benches
        for &side in &[-0.68_f64, 0.68] {
            for &dz in &[-0.08_f64, 0.08] {
                let b = local(0.0, side + dz);
                wood_mesh.box_(b[0], b[1], y + 0.43, y + 0.48, 1.06, 0.065, yaw, shade(table_wood, tt * 0.94), ALL);
            }
        }
        // Angled dark steel A-frame supports
        for lx in [-0.66_f64, 0.66] {
            let f_top_l = local(lx, -0.34);
            let f_top_r = local(lx, 0.34);
            let f_bot_l = local(lx, -0.72);
            let f_bot_r = local(lx, 0.72);
            dark_metal.beam([f_bot_l[0], y - 0.10, f_bot_l[1]], [f_top_l[0], y + 0.73, f_top_l[1]], 0.05, 0.05, iron);
            dark_metal.beam([f_bot_r[0], y - 0.10, f_bot_r[1]], [f_top_r[0], y + 0.73, f_top_r[1]], 0.05, 0.05, iron);
            dark_metal.beam([f_bot_l[0], y + 0.43, f_bot_l[1]], [f_bot_r[0], y + 0.43, f_bot_r[1]], 0.05, 0.05, iron);
        }
    }

    // 3b. 14 Classic SF Rec & Park Paired Trash & Recycling Bins along walkways & entries
    let bin_stations: &[[f64; 2]] = &[
        [-673.2, 2145.6], [-689.5, 2124.0], [-664.0, 2097.2], [-618.5, 2142.0],
        [-596.0, 2129.0], [-679.0, 2028.0], [-667.0, 2008.0], [-725.0, 2012.0],
        [-599.5, 2012.5], [-661.0, 1893.5], [-708.0, 1896.5], [-733.5, 1909.5],
        [-736.0, 2180.0], [-648.0, 2056.0],
    ];
    for &b_raw in bin_stations {
        let p = plan(b_raw);
        let y = ground(p[0], p[1]);
        let yaw = nearest_walk_yaw(b_raw);
        let (c, s) = (yaw.cos(), yaw.sin());
        // Deep grounded concrete pad under the paired receptacles (handles steep hillside slopes)
        concrete_mesh.box_(p[0], p[1], y - 0.55, y + 0.06, 0.85, 0.48, yaw, conc_bench, NO_BOTTOM);
        for &(lx, col) in &[(-0.42_f64, lamp_green), (0.42_f64, recycle_blue)] {
            let bx = p[0] + lx * c;
            let bz = p[1] + lx * s;
            let by = y + 0.07;
            // Tapered slatted SF park receptacle body + recessed mouth + domed rain lid
            dark_metal.lathe(
                bx,
                bz,
                &[
                    [0.26, by],
                    [0.29, by + 0.72],
                    [0.24, by + 0.75],
                    [0.24, by + 0.88],
                    [0.31, by + 0.90],
                    [0.28, by + 1.02],
                    [0.14, by + 1.08],
                    [0.0, by + 1.10],
                ],
                8,
                col,
                None,
                None,
            );
            // Dark recessed side throw-in opening band
            dark_metal.lathe(bx, bz, &[[0.255, by + 0.75], [0.255, by + 0.88]], 8, iron, None, None);
        }
    }

    // 3c. 4 Classic SF Park Cast-Iron Pedestal Drinking Fountains
    let fountains: &[[f64; 2]] = &[
        [-653.5, 2102.2], [-621.8, 2142.2], [-730.5, 1907.8], [-659.5, 1892.5],
    ];
    for &f_raw in fountains {
        let p = plan(f_raw);
        let y = ground(p[0], p[1]);
        // Small circular stone splash pad
        concrete_mesh.lathe(p[0], p[1], &[[0.55, y - 0.18], [0.55, y + 0.06], [0.0, y + 0.065]], 8, conc_bench, None, None);
        // Fluted dark-green cast-iron pedestal + low pet-bowl spout
        dark_metal.round_lathe(
            p[0],
            p[1],
            &[[0.18, y + 0.05], [0.16, y + 0.14], [0.10, y + 0.22], [0.09, y + 0.88], [0.18, y + 0.94]],
            8,
            lamp_green,
        );
        // Brushed stainless basin rim & bubbler nozzle
        chrome_metal.round_lathe(
            p[0],
            p[1],
            &[[0.18, y + 0.94], [0.20, y + 1.00], [0.16, y + 1.00], [0.04, y + 0.97], [0.0, y + 1.03]],
            8,
            fountain_steel,
        );
    }

    // 4. 27 Surveyed Park Walkway Lamp Posts + Night `LandmarkLight` Emitters
    for &p_raw in PARK_LAMPS {
        let p = plan(p_raw);
        let y = ground(p[0], p[1]);
        let h = 4.65;
        // Fluted dark-green SF park pole with stepped cast-iron plinth, collar rings & finial
        dark_metal.round_lathe(
            p[0],
            p[1],
            &[
                [0.21, y - 0.35],
                [0.21, y + 0.12],
                [0.17, y + 0.26],
                [0.13, y + 0.72],
                [0.095, y + 0.80],
                [0.072, y + 0.96],
                [0.055, y + h - 0.42],
                [0.090, y + h - 0.36],
                [0.068, y + h - 0.32],
                [0.125, y + h - 0.26],
            ],
            8,
            lamp_green,
        );
        // Warm frosted acorn/globe luminaire
        globe_mesh.round_lathe(
            p[0],
            p[1],
            &[
                [0.11, y + h - 0.26],
                [0.19, y + h - 0.11],
                [0.185, y + h + 0.14],
                [0.10, y + h + 0.28],
                [0.0, y + h + 0.34],
            ],
            8,
            globe_white,
        );
        // Cast-iron acorn cap & spire finial
        dark_metal.round_lathe(
            p[0],
            p[1],
            &[[0.07, y + h + 0.31], [0.03, y + h + 0.36], [0.0, y + h + 0.48]],
            6,
            lamp_green,
        );
        lights.push(acorn_lamp_light(p, y));
    }

    // 5. Miguel Hidalgo Memorial Statue (OSM node/5566754390 at (-727.5, 2019.44))
    let hid = plan([-727.5, 2019.44]);
    let hy = ground(hid[0], hid[1]);
    concrete_mesh.box_(hid[0], hid[1], hy - 0.4, hy + 0.45, 1.35, 1.35, 0.0, conc_bench, NO_BOTTOM);
    concrete_mesh.box_(hid[0], hid[1], hy + 0.45, hy + 2.35, 0.62, 0.62, 0.0, shade(conc_bench, 0.95), ALL);
    dark_metal.lathe(
        hid[0],
        hid[1],
        &[
            [0.34, hy + 2.35],
            [0.28, hy + 3.20],
            [0.32, hy + 3.85],
            [0.16, hy + 4.05],
            [0.18, hy + 4.35],
            [0.0, hy + 4.48],
        ],
        8,
        bronze,
        None,
        None,
    );

    // 6. Mexico's Liberty Bell Monument (OSM node/9756158393 at (-604.62, 2010.31))
    let bell = plan([-604.62, 2010.31]);
    let by = ground(bell[0], bell[1]);
    concrete_mesh.box_(bell[0], bell[1], by - 0.4, by + 1.05, 0.95, 0.95, 0.0, conc_bench, NO_BOTTOM);
    dark_metal.box_(bell[0], bell[1] - 0.55, by + 1.05, by + 2.75, 0.10, 0.10, 0.0, iron, ALL);
    dark_metal.box_(bell[0], bell[1] + 0.55, by + 1.05, by + 2.75, 0.10, 0.10, 0.0, iron, ALL);
    dark_metal.box_(bell[0], bell[1], by + 2.65, by + 2.82, 0.12, 0.68, 0.0, iron, ALL);
    dark_metal.lathe(
        bell[0],
        bell[1],
        &[
            [0.44, by + 1.55],
            [0.36, by + 1.78],
            [0.28, by + 2.25],
            [0.20, by + 2.50],
            [0.0, by + 2.62],
        ],
        10,
        bronze,
        None,
        None,
    );
}

// ---------------------------------------------------------------------------
// Public entry point
// ---------------------------------------------------------------------------

/// Build all Mission Dolores Park hardscape meshes, wire fencing/chains,
/// walkable collision faces, and night walkway/court lights on `ground`.
///
/// Returns an empty `DoloresPark` when `--no-dolores-park` is set.
pub fn build(ground: &dyn Fn(f64, f64) -> f64) -> DoloresPark {
    if !enabled() {
        crate::lights::clear_dolores_lighting();
        return DoloresPark::default();
    }

    let mut walk_mesh = MeshArrays::new("dolores-park:walkways");
    let mut concrete_mesh = MeshArrays::new("dolores-park:promenade-concrete");
    let mut red_steel = MeshArrays::new("dolores-park:red-steel");
    let mut dark_metal = MeshArrays::new("dolores-park:dark-metal");
    let mut chrome_metal = MeshArrays::new("dolores-park:chrome");
    let mut play_pads = MeshArrays::new("dolores-park:play-pads");
    let mut sand_mesh = MeshArrays::new("dolores-park:sand");
    let mut soil_mesh = MeshArrays::new("dolores-park:planting");
    let mut boulder_mesh = MeshArrays::new("shore-rocks:boulders");
    let mut court_mesh = MeshArrays::new("dolores-park:courts");
    let mut line_mesh = MeshArrays::new("dolores-park:court-lines");
    let mut wood_mesh = MeshArrays::new("dolores-park:promenade-wood");
    let mut glass_mesh = MeshArrays::new("dolores-park:glass");
    let mut globe_mesh = MeshArrays::new("dolores-park:lamp-globes");
    let mut wires = MeshArrays::wire("dolores-park:wires", 0.024);

    let mut walk_faces = Vec::new();
    let mut lights = Vec::new();

    build_walkways(&mut walk_mesh, &mut concrete_mesh, &mut soil_mesh, &mut walk_faces, ground);
    build_red_footbridge(
        &mut walk_mesh,
        &mut concrete_mesh,
        &mut red_steel,
        &mut dark_metal,
        &mut chrome_metal,
        &mut wood_mesh,
        &mut wires,
        &mut walk_faces,
        ground,
    );
    build_playground(
        &mut walk_mesh,
        &mut concrete_mesh,
        &mut play_pads,
        &mut sand_mesh,
        &mut soil_mesh,
        &mut boulder_mesh,
        &mut red_steel,
        &mut dark_metal,
        &mut chrome_metal,
        &mut wood_mesh,
        &mut wires,
        ground,
    );
    build_sports_courts(
        &mut court_mesh,
        &mut line_mesh,
        &mut concrete_mesh,
        &mut dark_metal,
        &mut red_steel,
        &mut wires,
        &mut lights,
        ground,
    );
    build_stairs_and_pavilions(&mut concrete_mesh, &mut dark_metal, &mut wood_mesh, &mut soil_mesh, &mut glass_mesh, ground);
    build_furniture_and_lamps(
        &mut concrete_mesh,
        &mut wood_mesh,
        &mut dark_metal,
        &mut chrome_metal,
        &mut globe_mesh,
        &mut lights,
        ground,
    );

    let mut structures = Vec::new();
    let mut push = |name: &str, cast: bool, footway: bool, mat: Material, m: MeshArrays| {
        let f = m.freeze();
        if !f.is_empty() {
            structures.push(Structure { cast, footway, kit: None, name: name.into(), material: mat, mesh: f });
        }
    };

    // Walkways & plaza decks drawn via `@optics` seamless brushed California concrete
    // (`dolores-park:walkways` -> `concrete_floor_worn_001` in `MODE_DETAIL`, `footway: false`:
    // zero puddle blobs, zero wall-panel grid, zero cobblestone risk, full 3D grass masking).
    push("dolores-park:walkways", false, false, plain_material(0.90, 0.0, "sidewalk"), walk_mesh);
    // Cast architectural concrete (`dolores-park:promenade-concrete` -> `concrete_floor_worn_001`
    // architectural relief for wing walls, curbs, bridge plank deck, steps, pavilions).
    push(
        "dolores-park:promenade-concrete",
        true,
        false,
        Material { surface: Some("concrete".into()), ..plain_material(0.88, 0.0, "facade-masonry") },
        concrete_mesh,
    );
    // Iconic oxide-red painted structural steel (footbridge I-beam trusses, arched swings, rims).
    push(
        "dolores-park:red-steel",
        true,
        false,
        Material { surface: Some("painted-steel".into()), ..plain_material(0.42, 0.16, "painted-metal") },
        red_steel,
    );
    // Powder-coated dark charcoal / park-green ironwork (fences, bins, fountains, lamp poles).
    push("dolores-park:dark-metal", true, false, plain_material(0.44, 0.24, "painted-metal"), dark_metal);
    // Brushed stainless-steel super-slide, mini-slide & drinking-fountain bowls.
    push("dolores-park:chrome", true, false, plain_material(0.22, 0.88, "facade-metal"), chrome_metal);
    // Multi-tone poured-rubber playground safety pads (`dolores-park:play-pads` -> fine
    // low-contrast EPDM `gravel_floor_03` grain in `MODE_DETAIL`).
    push("dolores-park:play-pads", false, false, plain_material(0.92, 0.0, "sidewalk"), play_pads);
    // Sandpit (`:sand` suffix maps to CC0 `coast_sand_04` in `eo-render/src/cc0.rs`).
    push("dolores-park:sand", false, false, plain_material(0.96, 0.0, "sidewalk"), sand_mesh);
    // Mulched planter beds, curb soil collars & boulder shadows (`:planting` -> CC0 `park_dirt`).
    push("dolores-park:planting", false, false, plain_material(0.96, 0.0, "sidewalk"), soil_mesh);
    // Natural California granite/sandstone playground boulders (`shore-rocks:boulders` -> CC0 `seaside_rock`).
    push("shore-rocks:boulders", true, false, plain_material(0.90, 0.0, "facade-masonry"), boulder_mesh);
    // Acrylic tennis, basketball & asphalt bike-polo courts (`clean_asphalt` court tooth).
    push("dolores-park:courts", false, false, plain_material(0.84, 0.0, "asphalt"), court_mesh);
    // Crisp white painted court markings, backboards & net headbands.
    push("dolores-park:court-lines", false, false, plain_material(0.78, 0.0, "sidewalk"), line_mesh);
    // Weathered silvered-cedar timber structures, play ship, benches, bridge rail & pavilion louvers
    // (`dolores-park:promenade-wood` -> CC0 `Planks010` real weathered wood grain!).
    push("dolores-park:promenade-wood", true, false, plain_material(0.84, 0.0, "facade-masonry"), wood_mesh);
    // Reflective dielectric architectural clerestory transom glass on Pisces/clubhouse pavilions
    // (`dolores-park:glass` -> Fresnel sky/cloud reflection + clearcoat).
    push("dolores-park:glass", false, false, plain_material(0.06, 0.0, "facade-glass"), glass_mesh);
    // Frosted milk-glass warm-white lamp globes.
    push("dolores-park:lamp-globes", false, false, plain_material(0.24, 0.0, "facade-glass"), globe_mesh);

    // Wire landmark for coverage-faded chains, bridge safety pickets, tennis nets & chain-link mesh.
    let wire_frozen = wires.freeze();
    let wire_tris = wire_frozen.triangles();
    let wire_landmark = (!wire_frozen.is_empty()).then(|| {
        let (mut mn, mut mx) = ([f32::MAX; 3], [f32::MIN; 3]);
        for p in wire_frozen.positions.chunks_exact(3) {
            for k in 0..3 {
                mn[k] = mn[k].min(p[k]);
                mx[k] = mx[k].max(p[k]);
            }
        }
        let anchor = [((mn[0] + mx[0]) * 0.5) as f64, ((mn[2] + mx[2]) * 0.5) as f64];
        let wire_mat = Material { wire: true, ..plain_material(0.50, 0.15, "painted-metal") };
        Landmark {
            id: "dolores-park-wires".into(),
            name: "Mission Dolores Park railings, chains and court fencing".into(),
            version: "eo-native-dolores-park-v1".into(),
            anchor,
            box_min: mn,
            box_max: mx,
            draws: vec![Draw { key: "wires".into(), role: Role::Near, material: wire_mat, mesh: wire_frozen }],
            colliders: Vec::new(),
            stats: serde_json::json!({ "wireTriangles": wire_tris }),
            build_ms: 0.0,
        }
    });

    let triangles = structures.iter().map(|s| s.mesh.triangles()).sum::<usize>() + wire_tris;
    crate::lights::record_dolores_lighting(
        pavilion_interior_volumes(ground),
        pavilion_interior_probes(ground),
        pavilion_eave_lights(ground),
    );

    DoloresPark {
        structures,
        wire_landmark,
        lights,
        walk_faces,
        barrier_faces: Vec::new(),
        triangles,
    }
}

/// Warm frosted acorn globe streetlamp photometric parameters (~2,800 K,
/// calibrated via `crate::lights::light` for crisp night clustered walkway pools).
const ACORN_LAMP_HEIGHT_M: f64 = 4.65;
const ACORN_LAMP_WARM_SRGB: u32 = 0xffcf86;
const ACORN_LAMP_CD: f64 = 850.0;
const ACORN_LAMP_RANGE_M: f64 = 24.0;
const EAVE_LIGHT_WARM_SRGB: u32 = 0xffd18c;
const EAVE_LIGHT_CD: f64 = 280.0;
const EAVE_LIGHT_RANGE_M: f64 = 9.5;

fn acorn_lamp_light(p: [f64; 2], ground_y: f64) -> LandmarkLight {
    crate::lights::light(
        [p[0], ground_y + ACORN_LAMP_HEIGHT_M + 0.05, p[1]],
        [p[0], ground_y, p[1]],
        crate::lights::unit_luminance(ACORN_LAMP_WARM_SRGB),
        ACORN_LAMP_CD,
        ACORN_LAMP_RANGE_M,
        std::f64::consts::PI,
        0.40,
    )
}

/// Night clustered `LandmarkLight` pools for all 27 surveyed frosted acorn
/// walkway streetlamps (`dp_tag == -9`) across Mission Dolores Park.
pub fn acorn_lamp_lights(ground: &dyn Fn(f64, f64) -> f64) -> Vec<LandmarkLight> {
    PARK_LAMPS
        .iter()
        .map(|&p_raw| {
            let p = plan(p_raw);
            acorn_lamp_light(p, ground(p[0], p[1]))
        })
        .collect()
}

struct PavilionBox {
    id: &'static str,
    origin: [f64; 2],
    axis_u: [f64; 2],
    axis_v: [f64; 2],
    width: f64,
    depth: f64,
    floor_y: f64,
    ceil_y: f64,
    eave_positions: Vec<([f64; 2], f64)>,
}

fn pavilion_overhang_box(
    id: &'static str,
    ring_raw: &[[f64; 2]],
    h_wall: f64,
    floor_blend: f64,
    ground: &dyn Fn(f64, f64) -> f64,
) -> PavilionBox {
    let ring: Vec<[f64; 2]> = ring_raw.iter().map(|&p| plan(p)).collect();
    let c = crate::geometry::ring_centroid(&ring);
    let y_min = ring.iter().map(|p| ground(p[0], p[1])).fold(f64::INFINITY, f64::min);
    let y_max = ring.iter().map(|p| ground(p[0], p[1])).fold(f64::NEG_INFINITY, f64::max);
    let y_floor = y_min + (y_max - y_min) * floor_blend + 0.05;
    let y_top = y_floor + h_wall;
    // Align local frame with the longest edge of the pavilion footprint.
    let mut best_len = 0.0;
    let mut axis_u = [1.0, 0.0];
    for i in 0..ring.len() {
        let a = ring[i];
        let b = ring[(i + 1) % ring.len()];
        let len = dist2(a, b);
        if len > best_len {
            best_len = len;
            axis_u = [(b[0] - a[0]) / len, (b[1] - a[1]) / len];
        }
    }
    let axis_v = [-axis_u[1], axis_u[0]];
    // Expand by roof overhang (1.07x + 0.45 m sheltered drip apron) to capture the covered eaves.
    let roof = crate::geometry::scale_ring(&ring, c[0], c[1], 1.12);
    let (mut u_min, mut u_max) = (f64::INFINITY, f64::NEG_INFINITY);
    let (mut v_min, mut v_max) = (f64::INFINITY, f64::NEG_INFINITY);
    for p in &roof {
        let lu = (p[0] - c[0]) * axis_u[0] + (p[1] - c[1]) * axis_u[1];
        let lv = (p[0] - c[0]) * axis_v[0] + (p[1] - c[1]) * axis_v[1];
        u_min = u_min.min(lu);
        u_max = u_max.max(lu);
        v_min = v_min.min(lv);
        v_max = v_max.max(lv);
    }
    let origin = [
        c[0] + axis_u[0] * u_min + axis_v[0] * v_min,
        c[1] + axis_u[1] * u_min + axis_v[1] * v_min,
    ];
    let mut eave_positions = Vec::new();
    for i in 0..ring.len() {
        let a = ring[i];
        let b = ring[(i + 1) % ring.len()];
        let len = dist2(a, b);
        if len < 4.0 {
            continue;
        }
        let dir = [(b[0] - a[0]) / len, (b[1] - a[1]) / len];
        let mut out_n = [dir[1], -dir[0]];
        let mid = lerp2(a, b, 0.5);
        if (mid[0] - c[0]) * out_n[0] + (mid[1] - c[1]) * out_n[1] < 0.0 {
            out_n = [-out_n[0], -out_n[1]];
        }
        let count = if len > 10.0 { 2usize } else { 1usize };
        for k in 0..count {
            let t = (k as f64 + 0.5) / count as f64;
            let p = lerp2(a, b, t);
            let under_eave = [p[0] + out_n[0] * 0.28, p[1] + out_n[1] * 0.28];
            eave_positions.push((under_eave, ground(under_eave[0], under_eave[1])));
        }
    }
    PavilionBox {
        id,
        origin,
        axis_u,
        axis_v,
        width: (u_max - u_min).max(1.0),
        depth: (v_max - v_min).max(1.0),
        floor_y: y_min - 0.10,
        ceil_y: y_top - 0.04,
        eave_positions,
    }
}

/// Pure-data `InteriorVolumeSpec` descriptors for the two SF Rec & Park
/// earth-sheltered restroom/clubhouse pavilion overhangs in Mission Dolores Park.
pub fn pavilion_interior_volumes(ground: &dyn Fn(f64, f64) -> f64) -> Vec<crate::lights::InteriorVolumeSpec> {
    [
        pavilion_overhang_box("dolores_clubhouse_overhang", CLUBHOUSE_RING, 3.25, 0.25, ground),
        pavilion_overhang_box("dolores_se_restroom_overhang", SE_RESTROOM_RING, 2.40, 0.0, ground),
    ]
    .into_iter()
    .map(|pb| {
        let (probe_box_min, probe_box_max) = crate::lights::oriented_aabb(
            pb.origin,
            pb.axis_u,
            pb.axis_v,
            pb.width,
            pb.depth,
            pb.floor_y,
            pb.ceil_y,
        );
        let cx = pb.origin[0] + pb.axis_u[0] * (pb.width * 0.5) + pb.axis_v[0] * (pb.depth * 0.5);
        let cz = pb.origin[1] + pb.axis_u[1] * (pb.width * 0.5) + pb.axis_v[1] * (pb.depth * 0.5);
        let py = (pb.floor_y + 1.8).clamp(pb.floor_y + 0.4, pb.ceil_y - 0.3);
        crate::lights::InteriorVolumeSpec {
            id: pb.id.into(),
            origin: pb.origin,
            axis_u: pb.axis_u,
            axis_v: pb.axis_v,
            width: pb.width,
            depth: pb.depth,
            floor_y: pb.floor_y,
            ceil_y: pb.ceil_y,
            portal_fade_m: 0.85,
            seal_sun: 0.90,
            seal_sky: 0.72,
            ambient_bounce_rgb: [0.34, 0.28, 0.22],
            ambient_irrad: 0.14,
            depth_haze_rgb: [0.55, 0.55, 0.55],
            depth_haze_density: 0.0,
            micro_ao: true,
            probe_box_min,
            probe_box_max,
            probe_pos: [cx, py, cz],
            exposure_target: 0.0,
        }
    })
    .collect()
}

/// Static local reflection cubemap probe anchors for the Mission Dolores Park
/// clubhouse and SE restroom pavilion overhangs.
pub fn pavilion_interior_probes(ground: &dyn Fn(f64, f64) -> f64) -> Vec<crate::lights::InteriorProbeSpec> {
    pavilion_interior_volumes(ground)
        .into_iter()
        .map(|v| crate::lights::InteriorProbeSpec {
            id: v.id.clone(),
            pos: v.probe_pos,
            box_min: v.probe_box_min,
            box_max: v.probe_box_max,
            radius_m: 18.0,
            volume_id: Some(v.id),
        })
        .collect()
}

/// Warm under-eave soffit practical downlights mounted beneath the overhanging
/// bronze roofs of the Dolores Park Clubhouse and SE Playground Restroom pavilions.
pub fn pavilion_eave_lights(ground: &dyn Fn(f64, f64) -> f64) -> Vec<LandmarkLight> {
    let colour = crate::lights::unit_luminance(EAVE_LIGHT_WARM_SRGB);
    let angle = 65.0_f64.to_radians();
    let mut out = Vec::new();
    for pb in [
        pavilion_overhang_box("dolores_clubhouse_overhang", CLUBHOUSE_RING, 3.25, 0.25, ground),
        pavilion_overhang_box("dolores_se_restroom_overhang", SE_RESTROOM_RING, 2.40, 0.0, ground),
    ] {
        for (pos_xz, gy) in pb.eave_positions {
            out.push(crate::lights::light(
                [pos_xz[0], pb.ceil_y - 0.05, pos_xz[1]],
                [pos_xz[0], gy, pos_xz[1]],
                colour,
                EAVE_LIGHT_CD,
                EAVE_LIGHT_RANGE_M,
                angle,
                0.40,
            ));
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Mutex;

    static TEST_LOCK: Mutex<()> = Mutex::new(());

    fn flat_slope_ground(x: f64, z: f64) -> f64 {
        let s = eo_data::groundscale::scale();
        let (sx, sz) = (x / s, z / s);
        // Smooth approximation of real Dolores Park slope (~16 m at 18th St up to ~44 m at 20th St)
        // with a smooth sunken bowl at Helen Diller Playground (~29 m inside).
        let base = 16.0 + ((sz - 1845.0) / 345.0).clamp(0.0, 1.0) * 24.0 + ((-590.0 - sx) / 190.0).clamp(0.0, 1.0) * 4.5;
        let dx = (sx - (-658.0)) / 30.0;
        let dz = (sz - 2124.0) / 26.0;
        let r = dx.hypot(dz);
        let bowl = ((1.0 - r) * 2.5).clamp(0.0, 1.0);
        let smooth_bowl = bowl * bowl * (3.0 - 2.0 * bowl);
        base * (1.0 - smooth_bowl) + 28.8 * smooth_bowl
    }

    #[test]
    fn the_centre_is_inside_the_park_near_its_middle() {
        let [x, z] = centre();
        assert!(is_dolores_park(x, z), "{x:.1}, {z:.1}");
        // the boundary's bounding box (OSM way/23871270): the centroid sits well inside it.
        let s = eo_data::groundscale::scale();
        let (lo, hi) = PARK_RING.iter().fold(([f64::MAX; 2], [f64::MIN; 2]), |(lo, hi), p| ([lo[0].min(p[0]), lo[1].min(p[1])], [hi[0].max(p[0]), hi[1].max(p[1])]));
        for k in 0..2 {
            let t = ([x, z][k] / s - lo[k]) / (hi[k] - lo[k]);
            assert!((0.3..=0.7).contains(&t), "axis {k}: {t:.2} of the way across");
        }
    }

    #[test]
    fn builds_valid_hardscape_and_respects_kill_switch() {
        let _guard = TEST_LOCK.lock().unwrap();
        set_enabled(true);
        let dp = build(&flat_slope_ground);
        assert!(dp.structures.len() >= 10, "expected >= 10 material groups, got {}", dp.structures.len());
        assert!(dp.wire_landmark.is_some(), "expected wire landmark for chains & fencing");
        assert_eq!(dp.lights.len(), PARK_LAMPS.len() + COURT_MASTS.len());
        assert!(dp.triangles > 2_000 && dp.triangles < 120_000, "unexpected triangle budget: {}", dp.triangles);
        assert!(!dp.walk_faces.is_empty());

        for st in &dp.structures {
            assert!(st.mesh.positions.iter().all(|v| v.is_finite()), "non-finite pos in {}", st.name);
            assert!(st.mesh.normals.iter().all(|v| v.is_finite()), "non-finite normal in {}", st.name);
            assert!(st.mesh.colors.iter().all(|v| v.is_finite()), "non-finite color in {}", st.name);
        }

        // Kill switch restores empty output cleanly
        set_enabled(false);
        let off = build(&flat_slope_ground);
        assert!(off.structures.is_empty());
        assert!(off.wire_landmark.is_none());
        assert!(off.lights.is_empty());
        assert_eq!(off.triangles, 0);
        clear_override();
    }

    #[test]
    fn walkways_and_bridge_deck_face_upward_and_clear_ground() {
        let _guard = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        set_enabled(true);
        let dp = build(&flat_slope_ground);
        let walks = dp
            .structures
            .iter()
            .find(|s| s.name == "dolores-park:walkways")
            .expect("walkways");
        assert!(!walks.footway, "walkways route via dolores-park:walkways seamless concrete_floor_worn_001");
        for n in walks.mesh.normals.chunks_exact(3) {
            assert!(n[1] > 0.5, "walkway normal should face upward, got {:?}", n);
        }
        // Every walkway vertex stays in realistic sunlit weathered warm-grey concrete
        // reflectance bounds (neither chalky white nor dark asphalt).
        for col in walks.mesh.colors.chunks_exact(3) {
            let luma = 0.2126 * col[0] + 0.7152 * col[1] + 0.0722 * col[2];
            assert!(luma > 0.35 && luma < 0.60, "walkway linear luma {:.3} out of weathered concrete band", luma);
        }
        // Every walkable face midpoint must stay clear above synthetic terrain.
        for tri in &dp.walk_faces {
            let cx = (tri[0][0] + tri[1][0] + tri[2][0]) as f64 / 3.0;
            let cy = (tri[0][1] + tri[1][1] + tri[2][1]) as f64 / 3.0;
            let cz = (tri[0][2] + tri[1][2] + tri[2][2]) as f64 / 3.0;
            let g = flat_slope_ground(cx, cz);
            assert!(cy >= g + 0.05, "walk face at ({cx:.1},{cz:.1}) too close to ground: {cy:.3} vs {g:.3}");
        }
        let red = dp.structures.iter().find(|s| s.name == "dolores-park:red-steel").expect("red-steel");
        assert!(red.cast);
        assert!(red.mesh.triangles() > 100);
        let boulders = dp.structures.iter().find(|s| s.name == "shore-rocks:boulders").expect("boulders");
        assert!(boulders.mesh.triangles() > 50);
        clear_override();
    }

    #[test]
    fn hardscape_classification_matches_park_features() {
        let s = eo_data::groundscale::scale();
        // Inside active Helen Diller Playground bowl & red footbridge corridor
        assert!(is_dolores_park(-660.0 * s, 2125.0 * s));
        assert!(is_hardscape(-660.0 * s, 2125.0 * s));
        assert!(is_hardscape(-663.0 * s, 2136.0 * s));
        // Cleared SE landscaped embankment right of the red bridge stays green/planted
        assert!(is_dolores_park(-650.0 * s, 2145.0 * s));
        assert!(!is_hardscape(-650.0 * s, 2145.0 * s));
        // Inside Tennis Court #2
        assert!(is_hardscape(-685.0 * s, 1875.0 * s));
        // Middle of open grass lawn (should NOT be hardscape)
        assert!(is_dolores_park(-685.0 * s, 1950.0 * s));
        assert!(!is_hardscape(-685.0 * s, 1950.0 * s));
    }

    #[test]
    fn pavilion_volumes_eave_practicals_and_acorn_lamps_are_valid() {
        let _guard = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        set_enabled(true);
        let _dp = build(&flat_slope_ground);
        let vols = pavilion_interior_volumes(&flat_slope_ground);
        assert_eq!(vols.len(), 2);
        for v in &vols {
            assert!(v.is_valid(), "invalid dolores pavilion volume: {v:?}");
            assert!(v.contains_world(v.probe_pos));
        }
        let probes = pavilion_interior_probes(&flat_slope_ground);
        assert_eq!(probes.len(), 2);
        for p in &probes {
            assert!(p.is_valid(), "invalid dolores pavilion probe: {p:?}");
        }
        let eave = pavilion_eave_lights(&flat_slope_ground);
        assert!(eave.len() >= 4, "expected under-eave practicals on both pavilions, got {}", eave.len());
        for l in &eave {
            assert!(l.intensity > 0.0 && l.pos[1] > l.base[1]);
        }
        let acorns = acorn_lamp_lights(&flat_slope_ground);
        assert_eq!(acorns.len(), PARK_LAMPS.len());
        for l in &acorns {
            assert!(l.intensity > 0.0 && l.range_m > 15.0 && (l.angle - std::f32::consts::PI).abs() < 1e-4);
        }
        clear_override();
    }

    #[test]
    fn walkways_clear_2m_triangulated_terrain_grid_over_bowl_rim() {
        let _guard = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        set_enabled(true);
        // Simulate a 2.0 m (1,0)-(0,1) triangulated terrain relief patch with sharp convex/concave
        // rim ridges matching `detail_ground::relief_height` around `PLAYGROUND_WEST_RIM_WALK`.
        let grid_tri_ground = |x: f64, z: f64| -> f64 {
            let step = 2.0 * eo_data::groundscale::scale();
            let gx = (x / step).floor();
            let gz = (z / step).floor();
            let u = (x / step - gx).clamp(0.0, 1.0);
            let v = (z / step - gz).clamp(0.0, 1.0);
            let h = |ix: f64, iz: f64| {
                let wx = ix * step;
                let wz = iz * step;
                // Add realistic 0.14 m terrain relief ripples on top of the playground rim slope
                flat_slope_ground(wx, wz) + 0.14 * (wx * 0.35).sin() * (wz * 0.31).cos()
            };
            let (h00, h10, h01, h11) = (h(gx, gz), h(gx + 1.0, gz), h(gx, gz + 1.0), h(gx + 1.0, gz + 1.0));
            if u + v <= 1.0 {
                h00 + u * (h10 - h00) + v * (h01 - h00)
            } else {
                h11 + (1.0 - u) * (h01 - h11) + (1.0 - v) * (h10 - h11)
            }
        };
        let dp = build(&grid_tri_ground);
        for tri in &dp.walk_faces {
            // Check every triangle at vertices, edge midpoints, and centroid.
            for &(w0, w1, w2) in &[
                (1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0),
                (0.5, 0.5, 0.0),
                (0.5, 0.0, 0.5),
                (0.0, 0.5, 0.5),
            ] {
                let x = tri[0][0] as f64 * w0 + tri[1][0] as f64 * w1 + tri[2][0] as f64 * w2;
                let y = tri[0][1] as f64 * w0 + tri[1][1] as f64 * w1 + tri[2][1] as f64 * w2;
                let z = tri[0][2] as f64 * w0 + tri[1][2] as f64 * w1 + tri[2][2] as f64 * w2;
                let g = grid_tri_ground(x, z);
                assert!(
                    y >= g + 0.03,
                    "walkway triangle point ({x:.2}, {z:.2}) clipped terrain: y={y:.3} vs ground={g:.3}"
                );
            }
        }
        clear_override();
    }
}
