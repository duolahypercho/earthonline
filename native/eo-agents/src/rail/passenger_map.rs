//! Original onboard diagram. The in-car display and https://www.bart.gov/system-map
//! inform the branches and interchange order. The shoreline is schematic.
//! https://www.bart.gov/sites/default/files/images/basic_page/PassengerInformationScreens.jpg
//! Cook the static part once alongside the rail meshes. Only the current
//! position and the passenger information beside the map change in motion.
use crate::{AgentMaterial, rail_geometry::legend};

const W: usize = 720;
const H: usize = 648;
const WATER: u8 = 1;
const BLUE: u8 = 2;
const GREEN: u8 = 3;
const RED: u8 = 4;
const YELLOW: u8 = 5;
const ORANGE: u8 = 6;
const TYPE: u8 = 7;
const WHITE: u8 = 8;
const DARK: u8 = 9;
const GRID: u8 = 10;

const CITY: [(&str, &str); 8] = [
    ("Embarcadero", "EMBARCADERO"),
    ("Montgomery Street", "MONTGOMERY"),
    ("Powell Street", "POWELL ST"),
    ("Civic Center", "CIVIC CENTER"),
    ("16th Street Mission", "16TH ST MISSION"),
    ("24th Street Mission", "24TH ST MISSION"),
    ("Glen Park", "GLEN PARK"),
    ("Balboa Park", "BALBOA PARK"),
];

pub fn station_pixel(name: &str) -> Option<[i32; 2]> {
    let i = CITY.iter().position(|(stop, _)| name == *stop)? as i32;
    Some([246 - 21 * i, 288 + 21 * i])
}

struct Diagram(Vec<u8>);

impl Diagram {
    fn ink(&mut self, x: i32, y: i32, color: u8) {
        if (0..W as i32).contains(&x) && (0..H as i32).contains(&y) {
            self.0[y as usize * W + x as usize] = color;
        }
    }

    fn dot(&mut self, x: i32, y: i32, r: i32, color: u8) {
        for i in -r..=r {
            for j in -r..=r {
                if i * i + j * j <= r * r {
                    self.ink(x + i, y + j, color);
                }
            }
        }
    }

    fn path(&mut self, color: u8, r: i32, points: &[(i32, i32)]) {
        for p in points.windows(2) {
            let ((x, y), (u, v)) = (p[0], p[1]);
            let d = (u - x).abs().max((v - y).abs()).max(1);
            for i in 0..=d {
                self.dot(x + (u - x) * i / d, y + (v - y) * i / d, r, color);
            }
        }
    }

    fn shore(&mut self, points: &[(i32, i32, i32)]) {
        for pair in points.windows(2) {
            let ((y, a, b), (z, c, d)) = (pair[0], pair[1]);
            for j in y..z {
                let x = a + (c - a) * (j - y) / (z - y);
                let end = b + (d - b) * (j - y) / (z - y);
                for k in x..end {
                    self.ink(k, j, WATER);
                }
            }
        }
    }

    fn label(&mut self, x: i32, y: i32, color: u8, text: &str) {
        for (i, word) in legend(text).iter().enumerate() {
            for row in 0..7 {
                let bits = if row < 4 {
                    word.base[row]
                } else {
                    word.emissive[row - 4]
                } as u32;
                for ch in 0..4 {
                    for col in 0..5 {
                        if bits & (1 << (5 * ch + 4 - col)) != 0 {
                            let px = x + 2 * ((4 * i + ch) * 6 + col) as i32;
                            let py = y + 2 * row as i32;
                            for dx in 0..2 {
                                for dy in 0..2 {
                                    self.ink(px + dx, py + dy, color);
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    fn station(&mut self, x: i32, y: i32, r: i32) {
        self.dot(x, y, r + 2, DARK);
        self.dot(x, y, r, WHITE);
    }

    fn draw(&mut self) {
        self.shore(&[
            (0, 136, 242),
            (48, 182, 271),
            (99, 160, 261),
            (154, 176, 277),
            (193, 86, 300),
            (222, 125, 330),
            (249, 49, 319),
            (268, 181, 335),
            (285, 242, 313),
            (312, 259, 351),
            (348, 212, 330),
            (385, 205, 374),
            (414, 181, 371),
            (456, 217, 445),
            (494, 253, 461),
            (550, 321, 482),
            (597, 387, 486),
            (648, 487, 487),
        ]);
        self.shore(&[
            (258, 0, 94),
            (327, 0, 50),
            (381, 0, 51),
            (428, 0, 24),
            (503, 0, 34),
            (648, 0, 122),
        ]);
        for x in (0..W as i32).step_by(72) {
            for y in (0..H as i32).step_by(72) {
                self.dot(x, y, 1, GRID);
            }
        }
        // Four services across the Bay. Blue remains the bright line in
        // both directions even when the scheduled train is on the return.
        self.path(
            RED,
            1,
            &[
                (282, 42),
                (361, 121),
                (361, 255),
                (348, 268),
                (241, 268),
                (66, 443),
                (66, 488),
                (185, 607),
            ],
        );
        self.path(
            YELLOW,
            1,
            &[
                (661, 49),
                (532, 49),
                (417, 164),
                (380, 164),
                (366, 178),
                (366, 257),
                (350, 273),
                (243, 273),
                (71, 445),
                (71, 486),
                (167, 582),
                (208, 541),
            ],
        );
        self.path(
            ORANGE,
            1,
            &[
                (287, 37),
                (371, 121),
                (371, 270),
                (491, 390),
                (491, 499),
                (605, 613),
            ],
        );
        self.path(
            GREEN,
            1,
            &[
                (95, 451),
                (250, 296),
                (376, 296),
                (486, 406),
                (486, 501),
                (601, 616),
            ],
        );
        self.path(
            BLUE,
            2,
            &[(76, 458), (246, 288), (377, 288), (489, 400), (674, 400)],
        );
        self.path(TYPE, 1, &[(447, 358), (408, 397), (408, 424)]);
        for (name, short) in CITY {
            let [x, y] = station_pixel(name).unwrap();
            let left = x - 25 - short.len() as i32 * 12;
            self.label(if left >= 8 { left } else { x + 21 }, y - 9, WHITE, short);
            self.station(x, y, 4);
        }
        for (x, y, r, dx, dy, label) in [
            (76, 458, 6, 17, 5, "DALY CITY"),
            (107, 522, 3, -77, -6, "COLMA"),
            (134, 549, 3, -124, -6, "SAN BRUNO"),
            (208, 541, 5, 14, -6, "SFO"),
            (185, 607, 5, 13, -7, "MILLBRAE"),
            (283, 39, 5, -113, -6, "RICHMOND"),
            (312, 69, 3, -118, -6, "EL CERRITO"),
            (366, 128, 4, -143, -6, "BERKELEY"),
            (366, 177, 5, -142, -7, "MACARTHUR"),
            (366, 210, 4, 17, -7, "19TH ST OAKLAND"),
            (366, 240, 4, 17, -7, "12TH ST OAKLAND"),
            (321, 288, 5, -63, 22, "W OAKLAND"),
            (390, 301, 4, 22, -21, "LAKE MERRITT"),
            (420, 331, 3, 16, -7, "FRUITVALE"),
            (447, 358, 5, 17, -7, "COLISEUM"),
            (408, 424, 3, -16, 12, "OAK"),
            (489, 400, 5, 15, -24, "BAY FAIR"),
            (489, 446, 3, 17, -6, "HAYWARD"),
            (489, 489, 3, 17, -6, "UNION CITY"),
            (524, 532, 3, 16, -5, "FREMONT"),
            (564, 572, 3, 17, -7, "MILPITAS"),
            (603, 615, 5, -149, 8, "BERRYESSA"),
            (674, 400, 5, -164, 15, "DUBLIN-PLEASANTON"),
            (661, 49, 5, -97, 15, "ANTIOCH"),
            (463, 118, 3, 15, -3, "WALNUT CREEK"),
            (528, 53, 3, -97, -18, "CONCORD"),
            (382, 164, 3, 14, 4, "ROCKRIDGE"),
        ] {
            self.station(x, y, r);
            self.label(x + dx, y + dy, if r >= 5 { WHITE } else { TYPE }, label);
        }
    }
}

/// Six four-bit palette indices per exact f32, twelve words per record.
pub(super) fn bake(out: &mut Vec<AgentMaterial>) {
    let mut diagram = Diagram(vec![0; W * H]);
    diagram.draw();
    for texels in diagram.0.chunks_exact(72) {
        let row = |start: usize| {
            std::array::from_fn(|i| {
                let at = start + 6 * i;
                texels[at..at + 6]
                    .iter()
                    .rev()
                    .fold(0u32, |v, p| (v << 4) | u32::from(*p)) as f32
            })
        };
        out.push(AgentMaterial {
            base: row(0),
            emissive: row(24),
            params: row(48),
            layer: -1,
            ..Default::default()
        });
    }
}

#[test]
fn rail_map_texels_round_trip_and_the_locator_hits_each_station() {
    let mut reference = Diagram(vec![0; W * H]);
    reference.draw();
    let mut out = vec![];
    bake(&mut out);
    assert_eq!(out.len() * 72, W * H);
    for (i, expected) in reference.0.iter().enumerate() {
        let r = &out[i / 72];
        let packed = [r.base, r.emissive, r.params][i % 72 / 24][i / 6 % 4] as u32;
        assert_eq!((packed >> (i % 6 * 4)) & 15, u32::from(*expected));
    }
    for (name, _) in CITY {
        let [x, y] = station_pixel(name).unwrap();
        assert_eq!(reference.0[y as usize * W + x as usize], WHITE);
    }
}
