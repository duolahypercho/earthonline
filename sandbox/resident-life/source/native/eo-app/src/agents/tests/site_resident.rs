//! Recreate the source population used by Life47 before its frontage
//! projection. The pilot owns the clock, dispatch and all subsequent steps.
use anyhow::{Context, Result, ensure};
use eo_data::places::{PlaceIndex, PlaceKind};
use eo_sim::{
    LifeSim, Network,
    life::{AgeGroup, CitizenLeg, Occupation, WealthTier},
    output::ID_NONE,
    property::{Actor, Scope},
};
use serde_json::json;
use std::{fs::File, io::Write, path::Path, sync::Arc};

pub(super) const FOCUS: [f64; 2] = [885.6, -1937.1];
// The native daytime spawn lottery starts at 06:30. For this seed the
// resident would already be commuting if initialized at shop opening.
pub(super) const START_HOUR: f64 = 23_399. / 3600.;
const SEED: u32 = 4524;
const COUNT: usize = 620;
const HOME: u32 = 45738;
const WORK: u32 = 14460;
const MARKET: u32 = 16625;
const RESTAURANT: u32 = 14020;

fn check_catalog(places: &PlaceIndex) -> Result<()> {
    // Recorded source doors, before the temporary district changed them.
    // Allow sub-micrometre rounding on projection, never a different entrance.
    for (id, building, kind, door) in [
        (HOME, "ds107164", PlaceKind::Home, [902.8500061035156, -2013.9500122070312]),
        (WORK, "260967544", PlaceKind::Workplace, [839.5299324280406, -2177.772594491898]),
        (MARKET, "261452707", PlaceKind::Supermarket, [997.7018878872581, -2081.6423782157785]),
        (RESTAURANT, "260921973", PlaceKind::Restaurant, [1211.8172657320492, -1931.6756357483225]),
    ] {
        let place = places.get(id).context("missing original resident address")?;
        ensure!(
            place.id == id && place.kind == kind && place.building_id == building
                && place.door.pos.into_iter().zip(door).all(|(a,b)| (a-b).abs() <= 1e-7),
            "different source address for place {id}"
        );
    }
    Ok(())
}

pub(super) fn load(net: &Network, places: Arc<PlaceIndex>, dir: &Path) -> Result<LifeSim> {
    ensure!(eo_data::groundscale::scale() == 1., "resident survey requires 1:1 city coordinates");
    check_catalog(&places)?;
    let mut life = LifeSim::standalone_for_network(SEED, net, true, false, true, false);
    life.places = places;
    life.populate_near(net, FOCUS, 200., COUNT, START_HOUR);
    ensure!(life.citizens.len() == COUNT, "different initial population");
    life.check_daily_roster(&[8])?;
    let c = life.citizens.get(8).context("missing resident 8")?;
    let p = c.profile;
    ensure!(
        c.id == 8 && c.walker_id == 1073741832 && p.household_id == 7
            && p.occupation == Occupation::OfficeWorker && p.wealth == WealthTier::Affluent
            && p.age_group == AgeGroup::Adult && !p.is_unhoused && !p.has_dog
            && p.parent_id.is_none() && p.child_id.is_none()
            && c.home_place == HOME && c.work_place == WORK
            && p.school_place == Some(2173) && p.favorite_park == Some(186288)
            && c.favorite_supermarket == MARKET && c.favorite_cafe == 7041
            && c.cruise_speed == 1.4288376231632476
            && c.personality.sociability == 0.6913566589355469
            && c.personality.punctuality == 0.7304633259773254
            && c.personality.patience == 0.23439297080039978
            && c.personality.volatility == 0.8843695521354675,
        "resident 8 differs from the original 4524 survey"
    );
    let expected = [
        (0., PlaceKind::Home, HOME),
        (7.059967175126076, PlaceKind::Workplace, WORK),
        (12.639563041948714, PlaceKind::Restaurant, RESTAURANT),
        (13.826375361299142, PlaceKind::Workplace, WORK),
        (17.514666208811104, PlaceKind::Supermarket, MARKET),
        (19.25, PlaceKind::Restaurant, RESTAURANT),
        (21.25, PlaceKind::Home, HOME),
    ];
    ensure!(
        c.schedule.len() == expected.len()
            && c.schedule.iter().zip(expected).all(|(b, (hour, kind, id))| {
                b.start_hour == hour && b.place_kind == kind && b.place_id == id
                    && !b.is_cashier_shift && !b.is_dog_walk
            }),
        "resident 8 has a different schedule"
    );
    let home = life.places.get(HOME).context("missing home")?;
    ensure!(
        c.active_block == 0 && !c.materialized && c.speed == 0. && c.pos == home.door.pos
            && matches!(c.leg, CitizenLeg::InsidePortal {
                place_id: HOME, place_kind: PlaceKind::Home, macro_dest: None, ..
            }),
        "resident 8 did not initialize at the original home portal"
    );
    let schedule = c.schedule.iter().map(|b| json!({
        "hour": b.start_hour, "kind": format!("{:?}", b.place_kind), "place": b.place_id,
        "cashier": b.is_cashier_shift, "dog": b.is_dog_walk,
    })).collect::<Vec<_>>();
    let resident = json!({
        "seed": life.seed, "focus": FOCUS, "radius_m": 200., "population": life.citizens.len(),
        "id": c.id, "walker": c.walker_id, "household": p.household_id,
        "occupation": format!("{:?}", p.occupation), "wealth": format!("{:?}", p.wealth),
        "age_group": format!("{:?}", p.age_group), "parent_id": p.parent_id, "child_id": p.child_id,
        "has_dog": p.has_dog, "is_unhoused": p.is_unhoused,
        "home": c.home_place, "work": c.work_place, "school_place": p.school_place,
        "favorite_market": c.favorite_supermarket, "favorite_cafe": c.favorite_cafe,
        "favorite_park": p.favorite_park, "cruise_speed": c.cruise_speed, "gait":c.gait, "yaw":c.yaw,
        "social": c.personality.sociability, "punctual": c.personality.punctuality,
        "patience": c.personality.patience, "volatility": c.personality.volatility,
        "home_building": home.building_id, "home_door": home.door.pos, "home_normal": home.door.normal,
        "work_building": life.places.get(WORK).unwrap().building_id,
        "schedule": schedule, "active_block": c.active_block, "hour": START_HOUR,
        "time_s": 0., "second_of_day": 23399, "pos": c.pos,
        "y": c.y.is_finite().then_some(c.y), "materialized": c.materialized, "leg": "InsidePortal",
    });
    let actors = life.citizens.iter().filter(|c| c.profile.household_id != ID_NONE)
        .map(|c| Actor { resident: c.id, household: c.profile.household_id })
        .collect::<Vec<_>>();
    let scope = Scope { map: "sf".into(), world: 0, seed: life.seed };
    let roster = json!({"scope": scope, "actors": actors});
    for (name, value) in [("resident.json", resident), ("roster.json", roster)] {
        let mut file = File::create_new(dir.join(name))?;
        serde_json::to_writer_pretty(&mut file, &value)?;
        file.write_all(b"\n")?;
    }
    // Routed native departures require the life feature, including shops
    // with no staffed interior. Do not start a trip or change any pose here.
    life.enable_cafe_life = true;
    Ok(life)
}
