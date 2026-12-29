//! A car from its profile alone (eo-data vehicle_profile.rs): the profile's numbers over those of
//! the record it stands on, on the size and wheels it gives. A new car needs no code: no entry in
//! `Car` and no record in vehicles.json.

use super::fleet::Body;
use super::settings::{self, CARS};
use super::{VehicleConfig, VehicleModel, VehicleSpec};
use anyhow::{Context, Result};
use eo_data::vehicle_profile::{self, Profile};
use std::collections::BTreeSet;
use std::sync::Mutex;

/// `name` for as long as the game runs, once each.
fn kept(name: &str) -> &'static str {
    static NAMES: Mutex<BTreeSet<&'static str>> = Mutex::new(BTreeSet::new());
    let mut names = NAMES.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(n) = names.get(name) {
        return n;
    }
    let n: &'static str = String::leak(name.to_owned());
    names.insert(n);
    n
}

/// The car `profile` describes, carrying `config`'s load. What it leaves out (size, wheels,
/// clearance, any number) is the record's car's.
pub fn spec_of(profile: &Profile, config: VehicleConfig) -> Result<VehicleSpec> {
    let d = &profile.driving;
    let &(base, _) = CARS.iter().find(|(_, record)| *record == d.record).with_context(|| format!("{}: no record {}", profile.body, d.record))?;
    let set = settings::over(base, kept(&profile.body), &d.params)?;
    let fallback = base.body();
    let body = Body {
        size_m: d.size_m.unwrap_or(fallback.size_m),
        wheels_m: d.wheels_m.unwrap_or(fallback.wheels_m),
        clearance_m: d.clearance_m.unwrap_or(fallback.clearance_m),
    };
    Ok(VehicleSpec::from_settings(set, &body, config))
}

/// The car the player drives as `body`: the closed player models as they were, any other body
/// by its profile. An error says why it cannot be the player's.
pub fn player_spec(body: &str) -> Result<VehicleSpec> {
    use VehicleModel::{DeliveryVan, EmeraldLuxe, Hatchback, MetroSport, Sedan};
    if let Some(model) = [Sedan, EmeraldLuxe, DeliveryVan, Hatchback, MetroSport].into_iter().find(|m| m.body() == body) {
        return Ok(VehicleConfig { model, ..Default::default() }.spec());
    }
    let profile = vehicle_profile::get(body).with_context(|| format!("{body} has no profile"))?;
    anyhow::ensure!(profile.abilities.enter, "{body} is not a car to be entered");
    // the class of its cabin and load, for what still asks the closed list
    let model = match profile.kind {
        vehicle_profile::Kind::Van | vehicle_profile::Kind::Pickup | vehicle_profile::Kind::Bus => DeliveryVan,
        _ => Sedan,
    };
    spec_of(&profile, VehicleConfig { model, ..Default::default() })
}

/// [`spec_of`] for the car `body`'s own file.
pub fn spec(body: &str, config: VehicleConfig) -> Result<VehicleSpec> {
    let profile = vehicle_profile::get(body).with_context(|| format!("{body} has no profile"))?;
    spec_of(&profile, config)
}
