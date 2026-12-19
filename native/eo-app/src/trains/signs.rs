//! Put the optional sign font next to the original compact fallback legend.
//! No extra draw or bind group per station. See ag_rail_print in agents_draw.
use eo_agents::{AgentMaterial, rail_geometry};
use eo_props::sign_atlas::rail::{Alphabet, SIDE};
use std::{collections::HashMap, path::Path};

/// The modelled BART trunk uses the blue line's pair of destinations. The
/// route extract ends inside the city even when the real headsign doesn't.
/// Muni directions follow each extracted route's stop order (the two T
/// relations run in reverse SFMTA schedule-ID order).
/// https://www.bart.gov/schedules/byline
/// https://www.sfmta.com/routes/t-third-street
/// https://www.sfmta.com/routes/n-judah
/// https://www.caltrain.com/stations
pub(super) fn headsign(line: &str, direction: u8, enabled: bool) -> &'static str {
    if !enabled {
        return match line {
            "BART" => "BART",
            "Caltrain" => "CALTRAIN",
            _ => "METRO",
        };
    }
    let pair = match line {
        "BART" => ["DALY CITY", "DUBLIN"],
        "Caltrain" => ["SAN JOSE", "SAN FRANCISCO"],
        "J" => ["J BALBOA PK", "J DOWNTOWN"],
        "K" => ["K BALBOA PK", "K DOWNTOWN"],
        "L" => ["L SF ZOO", "L DOWNTOWN"],
        "M" => ["M BALBOA PK", "M DOWNTOWN"],
        "N" => ["N OCEAN BEACH", "N CALTRAIN"],
        "T" => ["T SUNNYDALE", "T CHINATOWN"],
        _ => return "METRO",
    };
    pair[usize::from(direction != 0)]
}

#[test]
fn train_destination_follows_the_direction_of_each_extracted_route() {
    for r in eo_landmarks::trains::routes().unwrap() {
        let text = headsign(&r.line, r.direction, true);
        let other = headsign(&r.line, 1 - r.direction, true);
        assert_ne!(text, other);
        assert_ne!(text, headsign(&r.line, r.direction, false));
        assert!(text.len() <= 13 && text.bytes().all(|c| c.is_ascii_uppercase() || c == b' '));
        if r.line.len() == 1 {
            assert!(text.starts_with(&r.line));
        }
        if r.line == "T" || r.line == "N" {
            match r.stops.last().unwrap().name.as_str() {
                "Sunnydale" => assert_eq!(text, "T SUNNYDALE"),
                "Chinatown-Rose Pak" => assert_eq!(text, "T CHINATOWN"),
                "Judah Street & La Playa Street" => assert_eq!(text, "N OCEAN BEACH"),
                "King Street & 4th Street" => assert_eq!(text, "N CALTRAIN"),
                name => panic!("unexpected terminus {name}"),
            }
        }
    }
}

/// The operator may list intermediate transfer points on the same line.
/// Show the final destination and keep the LED matrix legible at a glance.
fn short_name(line: &str, headsign: &str) -> String {
    let end = headsign.rsplit(" / ").next().unwrap_or_default().trim();
    if end.is_empty() {
        return String::new();
    }
    let name = match end {
        "Dublin/Pleasanton" => "DUBLIN",
        "Pittsburg/Bay Point" => "PITTSBURG",
        "San Francisco International Airport" => "SFO AIRPORT",
        "24th Street/Mission" => "24TH MISSION",
        "Millbrae (Caltrain Transfer Platform)" => "MILLBRAE",
        "San Jose Diridon" => "SAN JOSE",
        "Embarcadero Station" => "EMBARCADERO",
        "West Portal Station" | "WESTPORTAL" => "WEST PORTAL",
        "Balboa Park via S.F. State" => "BALBOA PARK",
        "Caltrain/Ballpark" => "CALTRAIN",
        "S.F. Zoo" => "SF ZOO",
        "Church + Duboce" => "CHURCH DUBOCE",
        "Third St & 23rd St" | "23rd St & Third" => "23RD THIRD",
        "Marin St + Third" => "MARIN THIRD",
        _ => end,
    };
    let prefix = if line.len() == 1 { line } else { "" };
    let name = format!("{prefix} {name}").to_ascii_uppercase();
    name.trim()
        .chars()
        .filter(|c| c.is_ascii_alphanumeric() || *c == ' ')
        .take(20)
        .collect()
}

#[derive(Default)]
pub(super) struct Readouts {
    // Indexed by immutable trip number. Reuse a single material for all
    // departures showing the same destination, including on a camera seek.
    destinations: Vec<u32>,
    minutes: Vec<u32>,
    no_service: [u32; 2],
}

impl Readouts {
    pub(super) fn destination(&self, trip: i64, fallback: u32) -> u32 {
        self.destinations
            .get(trip as usize)
            .copied()
            .unwrap_or(fallback)
    }

    pub(super) fn update_board(
        &self,
        board: &mut eo_agents::GpuAgent,
        service: &eo_sim::rail::Service,
        time: f64,
    ) {
        let stop = board.speed as usize;
        if self.minutes.is_empty() {
            board.speed = service.arrival_minutes(time, stop) as f32;
            return;
        }
        // Fixed signs need neither steering nor miter slopes. A negative
        // steer distinguishes the two material addresses from the original
        // repeating timetable's minute count. Zero still means boarding.
        let [dest, eta] = if let Some((id, minutes)) = service.next_arrival(time, stop) {
            [
                self.destinations[id as usize] & 0xffffff,
                self.minutes[(minutes as usize).min(self.minutes.len() - 1)],
            ]
        } else {
            self.no_service
        };
        board.steer = -(dest as f32 + 1.);
        board.speed = eta as f32;
    }
}

/// Cook the digital signs once. Reuse the route's existing diagram,
/// door notices and map. A scheduled BART train can serve any line.
pub(super) fn scheduled_labels(
    lines: &mut [super::Line],
    out: &mut Vec<AgentMaterial>,
    print: &mut Print,
    destinations: bool,
) -> anyhow::Result<()> {
    let mut minutes = Vec::new();
    let mut no_service = [0; 2];
    for line in lines.iter_mut().filter(|l| l.service.scheduled()) {
        let original = (line.destination & 0xffffff) as usize;
        let header = out[original].params[3] as usize;
        if line.mission_service.is_some() {
            if minutes.is_empty() {
                let mut matrix = |label: &str| {
                    let address = out.len() as u32;
                    out.extend(rail_geometry::legend(label));
                    address
                };
                minutes.push(0);
                // Include the overnight break between the last and first
                // departures. Show a lower bound for a much longer shutdown.
                minutes.extend((1..600).map(|n| matrix(&format!("{n} MIN"))));
                minutes.push(matrix("10H PLUS"));
                no_service = [matrix("NO MORE"), matrix("TRAINS")];
            }
            line.readouts.minutes = minutes.clone();
            line.readouts.no_service = no_service;
        }
        if header != 0 && line.r.line == "BART" {
            out[header].base[2] = out.len() as f32;
            print.append(out, "BART TO");
        }
        let mut compiled = HashMap::new();
        for trip in 0..line.service.scheduled_count() as i64 {
            let name = line.service.trip_name(trip).unwrap_or_default();
            let color = *compiled.entry(name).or_insert_with(|| {
                let name = short_name(&line.r.line, name);
                if name.is_empty() || !destinations {
                    return line.destination;
                }
                let start = out.len();
                print.append(out, &name);
                out[start].params[3] = header as f32;
                0xff00_0000 | (start as u32)
            });
            line.readouts.destinations.push(color);
        }
    }
    anyhow::ensure!(
        out.len() <= 65536,
        "scheduled rail labels exceed material index range"
    );
    Ok(())
}

#[test]
fn train_scheduled_headsign_uses_the_served_terminus() {
    assert_eq!(
        short_name("BART", "SF / OAK Airport / Berryessa"),
        "BERRYESSA"
    );
    assert_eq!(short_name("BART", "24th Street/Mission"), "24TH MISSION");
    assert_eq!(short_name("Caltrain", "San Jose Diridon"), "SAN JOSE");
    assert_eq!(short_name("K", "Embarcadero Station"), "K EMBARCADERO");
}

pub struct Print {
    face: Option<Alphabet>,
    glyphs: HashMap<char, u32>,
}

/// Material indices only. The actual glyphs are shared with the station
/// name boards and each language-independent pictogram is drawn in the car.
pub struct PassengerLabels {
    lcd: [f32; 4],
    door: [f32; 4],
    cabin: usize,
    platform: usize,
}

pub(super) fn attach_display(
    out: &mut Vec<AgentMaterial>,
    common: &PassengerLabels,
    destination: u32,
    map: u32,
    route: &eo_landmarks::trains::Route,
    names: &[u32],
) -> anyhow::Result<()> {
    let dest = (destination & 0xffffff) as usize;
    let header = out.len();
    // params.w is unused by the headsign, which always draws the
    // matrix. Zero leaves the information equipment switched off.
    out[dest].params[3] = header as f32;
    out.push(AgentMaterial {
        base: common.lcd,
        emissive: common.door,
        params: [map as f32, route.stops.len() as f32, common.cabin as f32, 0.],
        ..Default::default()
    });
    if route.line == "BART" {
        anyhow::ensure!(
            names.len() == route.stops.len() && names.len() <= 8,
            "rail LCD stop list is out of range"
        );
        for (name, stop) in names.iter().zip(&route.stops) {
            if eo_agents::rail::mission_index(&stop.name).is_some() {
                out[(name & 0xffffff) as usize].params[3] = common.platform as f32;
                out[common.platform].base[route.direction as usize] = dest as f32;
                // The printed island map shares the LCD's packed diagram.
                out[common.platform].params[3] = map as f32;
            }
            let [x, y] = eo_agents::rail::station_pixel(&stop.name)
                .ok_or_else(|| anyhow::anyhow!("missing BART diagram marker for {}", stop.name))?;
            out.push(AgentMaterial {
                base: [(name & 0xffffff) as f32, x as f32, y as f32, 0.],
                ..Default::default()
            });
        }
    }
    Ok(())
}

impl Print {
    pub fn passenger_labels(&mut self, out: &mut Vec<AgentMaterial>) -> PassengerLabels {
        let mut label = |text: &str| {
            let start = out.len();
            self.append(out, text);
            start as f32
        };
        let lcd = ["BOARDING", "NEXT STOP", "BLUE LINE TO", "Welcome"].map(&mut label);
        let door = [
            "CAUTION",
            "Do not lean on doors",
            "Keep clear",
            "Doors closing",
        ]
        .map(&mut label);
        let plate = AgentMaterial {
            base: [0., 0., label("1"), label("2")],
            emissive: ["BOARDING", "1 MIN", "2 MIN", "3 MIN"].map(&mut label),
            params: [
                label("Daly City, Millbrae"),
                label("East Bay"),
                label("San Francisco"),
                0.,
            ],
            ..Default::default()
        };
        // Reuse the station typeface, including its subpixel coverage.
        // Store one compact label table for every coach and service.
        let cabin_plate = AgentMaterial {
            base: ["Priority Seating", "Please offer these", "seats to riders", "who need them"].map(&mut label),
            emissive: ["No smoking", "No eating", "Please hold on", "Safety"].map(&mut label),
            params: ["San Francisco", "THE BAY", "Discover", "Ride the train"].map(&mut label),
            ..Default::default()
        };
        let cabin = out.len();
        out.push(cabin_plate);
        let platform = out.len();
        out.push(plate);
        PassengerLabels {
            lcd,
            door,
            cabin,
            platform,
        }
    }
    pub fn new(cache: Option<&Path>, rebuild: bool) -> Self {
        Self {
            face: Alphabet::load(cache, rebuild),
            glyphs: HashMap::new(),
        }
    }

    pub fn append(&mut self, out: &mut Vec<AgentMaterial>, name: &str) {
        let start = out.len();
        out.extend(rail_geometry::legend(name));
        let Some(face) = &self.face else { return };
        let name = name.trim().replace(['–', '—'], "-").replace('’', "'");
        if name.is_empty() || !name.is_ascii() || name.len() > 64 {
            return;
        }
        let text = out.len();
        // These share the model library's 16-bit material address space.
        if text + name.len() + 16 * name.len() > 65536 {
            return;
        }
        out.resize(text + name.len(), AgentMaterial::default());
        let mut x = 0.;
        for (i, ch) in name.chars().enumerate() {
            let Some((width, mask)) = face.glyph(ch) else {
                return;
            };
            let letter = *self.glyphs.entry(ch).or_insert_with(|| {
                let index = out.len() as u32;
                for rows in mask.chunks_exact(SIDE * 3) {
                    out.push(AgentMaterial {
                        base: pack(&rows[..SIDE]),
                        emissive: pack(&rows[SIDE..2 * SIDE]),
                        params: pack(&rows[2 * SIDE..]),
                        ..Default::default()
                    });
                }
                index
            });
            out[text + i].base = [x, x + width as f32, letter as f32, 0.];
            x += width as f32;
        }
        out[start].params = [text as f32, name.len() as f32, x, 0.];
    }
}

// Twelve two-bit coverages in each exact 24-bit integer.
fn pack(row: &[u8]) -> [f32; 4] {
    std::array::from_fn(|k| {
        let pixels = &row[k * 12..k * 12 + 12];
        pixels
            .iter()
            .rev()
            .fold(0u32, |word, &a| (word << 2) | ((a as u32 + 42) / 85)) as f32
    })
}

#[test]
fn train_sign_coverage_round_trips_in_shader_order() {
    let row: [u8; SIDE] = std::array::from_fn(|i| (((i ^ (i / 12)) % 4) * 85) as u8);
    let packed = pack(&row);
    for (i, value) in row.into_iter().enumerate() {
        assert_eq!(
            ((packed[i / 12] as u32 >> (2 * (i % 12))) & 3) * 85,
            value as u32
        );
    }
}
