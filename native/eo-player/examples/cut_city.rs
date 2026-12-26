//! Cuts a ramp's foot, a bridge's two decks and a tunnel's mouth out of the built city for
//! `tests/city_pieces.rs`. It builds the city, so it takes minutes; run it when the streets or
//! the structures change what a car drives on.
//!
//!     cargo run --release -p eo-player --example cut_city -- eo-player/tests/data
//!     gzip -n9 eo-player/tests/data/*.json

#[path = "../tests/city_pieces.rs"]
#[allow(dead_code)] // the ground it is read back as
mod city_pieces;

use city_pieces::{Cut, Piece};
use eo_player::routes;
use eo_player::street_ground::StreetGround;
use eo_player::world::{GroundProvider, TILE_SIZE_M, TileKey, heightfield_spacing_m};
use eo_structures::{ChainKind, LandmarkDeck, StructureOptions};
use std::sync::Arc;

/// Street and decks this near a way are kept, and the ground's heights this far round it.
const NEAR_M: f64 = 25.0;
const GROUND_M: f64 = 64.0;

/// The point `s` metres along `plan`.
fn along(plan: &[[f64; 2]], mut s: f64) -> [f64; 2] {
    for w in plan.windows(2) {
        let d = [w[1][0] - w[0][0], w[1][1] - w[0][1]];
        let length = d[0].hypot(d[1]);
        if s <= length {
            return [0, 1].map(|i| w[0][i] + d[i] * (s / length.max(1e-9)));
        }
        s -= length;
    }
    *plan.last().expect("a way")
}

/// `plan` between two stations, a point each metre with the height the plan gives there: a deck's,
/// or the paving's. Where a road meets a portal neither reaches; there, between its neighbours.
fn way(ground: &StreetGround, chains: &[u32], plan: &[[f64; 2]], from: f64, to: f64) -> Vec<[f64; 3]> {
    let sw = ground.decks().expect("structures");
    let mut last: Option<f64> = None;
    let points: Vec<([f64; 2], Option<f64>)> = (from.round() as i64..=to.round() as i64).map(|s| {
        let [x, z] = along(plan, s as f64);
        let decks = chains.iter().filter_map(|&id| sw.deck_top(id, x, z));
        let y = match last {
            Some(l) => decks.min_by(|a, b| (a - l).abs().total_cmp(&(b - l).abs())),
            None => decks.max_by(f64::total_cmp),
        };
        let y = y.or_else(|| ground.world.paved_at(x, z));
        last = y.or(last);
        ([x, z], y)
    }).collect();
    let near = |mut k: std::ops::Range<usize>, back: bool| if back { k.rfind(|&k| points[k].1.is_some()) } else { k.find(|&k| points[k].1.is_some()) };
    points.iter().enumerate().map(|(k, &([x, z], y))| {
        let y = y.unwrap_or_else(|| {
            let (a, b) = (near(0..k, true), near(k..points.len(), false));
            let (a, b) = (a.or(b).expect("a way on the plan"), b.or(a).expect("a way on the plan"));
            let share = if a == b { 0.0 } else { (k - a) as f64 / (b - a) as f64 };
            points[a].1.unwrap_or(0.0) * (1.0 - share) + points[b].1.unwrap_or(0.0) * share
        });
        [x, y, z]
    }).collect()
}

fn cut(ground: &StreetGround, ways: Vec<(String, Vec<[f64; 3]>)>) -> Piece {
    let all = || ways.iter().flat_map(|w| &w.1);
    let end = |axis: usize, start: f64, pick: fn(f64, f64) -> f64| all().map(|p| p[axis]).fold(start, pick);
    let low = [0, 2].map(|a| end(a, f64::INFINITY, f64::min));
    let high = [0, 2].map(|a| end(a, f64::NEG_INFINITY, f64::max));
    let apart = heightfield_spacing_m();
    let origin = low.map(|v| ((v - GROUND_M) / apart).floor() * apart);
    let count = [0, 1].map(|i| ((high[i] + GROUND_M - origin[i]) / apart).ceil() as usize + 1);
    let heights = (0..count[0] * count[1]).map(|k| ground.ground_y(origin[0] + (k % count[0]) as f64 * apart, origin[1] + (k / count[0]) as f64 * apart) as f32).collect();
    // A triangle is near when its box is: a deck's panel can be longer than NEAR_M.
    let near = |t: &[[f64; 3]; 3]| {
        let [x, z] = [0, 2].map(|i| t.iter().map(|p| p[i]).fold((f64::INFINITY, f64::NEG_INFINITY), |a, v| (a.0.min(v), a.1.max(v))));
        all().any(|p| (p[0] - p[0].clamp(x.0, x.1)).hypot(p[2] - p[2].clamp(z.0, z.1)) < NEAR_M)
    };
    // A tenth of a millimetre; a shared corner stays shared.
    let short = |t: &[[f64; 3]; 3]| t.map(|p| p.map(|v| (v * 1e4).round() / 1e4));
    let tile = |v: f64| (v / TILE_SIZE_M).floor() as i32;
    let mut tiles = vec![];
    for z in tile(low[1] - NEAR_M)..=tile(high[1] + NEAR_M) {
        for x in tile(low[0] - NEAR_M)..=tile(high[0] + NEAR_M) {
            let Some(mesh) = ground.surface_tile(TileKey { x, z }) else { continue };
            let [street, barrier] = [&mesh.street, &mesh.barrier].map(|m| m.iter().filter(|t| near(t)).map(short).collect::<Vec<_>>());
            tiles.push(([x, z], street, barrier));
        }
    }
    let cuts = ground.terrain_cuts_in(low.map(|v| v - GROUND_M), high.map(|v| v + GROUND_M));
    let cuts = cuts.into_iter().map(|c| Cut { ring: c.ring.clone(), floor: c.floor, canopy: c.canopy, buried_roof: c.buried_roof }).collect();
    Piece { source: "Cut from Earth Online's San Francisco by examples/cut_city.rs. Roads: OpenStreetMap contributors, ODbL 1.0. Ground: USGS 3DEP, public domain.".into(), origin, count, apart, heights, cuts, tiles, ways }
}

fn main() -> anyhow::Result<()> {
    let out = std::path::PathBuf::from(std::env::args().nth(1).expect("the folder to write to"));
    let t = std::time::Instant::now();
    let paths = eo_data::DataPaths::discover()?;
    let city = eo_data::City::load(&paths)?;
    let elevation = Arc::new(eo_data::ElevationGrid::load(&paths)?);
    let ground = StreetGround::build_joined(&city, elevation, Some(StructureOptions { tunnels: true }))?;
    let sw = ground.decks().expect("structures");
    println!("the city in {:.0} s", t.elapsed().as_secs_f64());

    let route = routes::freeway_route(&city, &ground.world, sw).expect("a freeway drive");
    let chains: Vec<u32> = route.chains.iter().map(|c| c.0).collect();
    let ramp = vec![("up the ramp".into(), way(&ground, &chains, &route.path, route.deck_from - 40.0, route.deck_from + 120.0))];

    let decks = [("the lower deck", LandmarkDeck::BayBridgeLower), ("the upper deck", LandmarkDeck::BayBridgeUpper)].map(|(name, deck)| {
        let c = sw.chains().iter().find(|c| c.landmark == Some(deck) && c.is_built()).expect("the Bay Bridge");
        let s = c.length() * 0.4;
        let plan: Vec<[f64; 2]> = (0..=160).map(|k| c.frame(s + f64::from(k))).map(|f| [f.x, f.z]).collect();
        (name.to_string(), way(&ground, &[c.id], &plan, 0.0, routes::polyline_length(&plan)))
    });

    let c = sw.chains().iter().find(|c| c.kind == ChainKind::Tunnel && c.is_built() && c.name().contains("MacArthur")).expect("the MacArthur tunnel");
    let f = c.frame(0.0);
    let plan: Vec<[f64; 2]> = (-40..=90).map(|k| if k < 0 { [f.x + f.tx * f64::from(k), f.z + f.tz * f64::from(k)] } else { let f = c.frame(f64::from(k)); [f.x, f.z] }).collect();
    let mouth = vec![("into the tunnel".into(), way(&ground, &[c.id], &plan, 0.0, routes::polyline_length(&plan)))];

    std::fs::create_dir_all(&out)?;
    for (name, ways) in [("ramp-foot", ramp), ("bridge-decks", decks.into()), ("tunnel-mouth", mouth)] {
        let piece = cut(&ground, ways);
        println!("{name}: {} triangles in {} tiles, {} heights, {} cuts", piece.tiles.iter().map(|t| t.1.len() + t.2.len()).sum::<usize>(), piece.tiles.len(), piece.heights.len(), piece.cuts.len());
        std::fs::write(out.join(format!("{name}.json")), serde_json::to_vec(&piece)?)?;
    }
    Ok(())
}
