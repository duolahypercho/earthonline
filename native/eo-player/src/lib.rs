//! Earth Online player, ported from the JS game: on-foot character
//! controller, walk and drive cameras, the player's car, input mapping, and
//! the collision world streamed per tile. No GPU dependency.
//!
//! Engine: Rapier (`rapier3d`), as the JS game uses Rapier for the same jobs.
//! See `world.rs` for the tile stream, `character.rs` for the walk,
//! `vehicle.rs` for the car, `camera.rs` for the rigs, `routes.rs` for the
//! scripted walk and drive the bench and tests run.

pub mod bicycle;
pub mod breakaway; // street furniture a car knocks loose (`--breakaway-props`)
pub mod camera;
pub mod car_lights; // (`--car-lights`) the driver's headlamp switch, indicators and hazards
pub mod car_fx; // what the eye sees round a driven car: smoke, dust, marks, sparks, glass
pub mod character;
pub mod crash_marks; // CM11: dent depth from a hit's energy, one dent per hit, the cage's inward move
pub mod crumple;
pub mod damage; // CM11: the per-car damage record the contact step writes (`--car-damage`)
pub mod dog_contact;
pub mod water;
pub mod harbour; // moored boats floating on the drawn sea
pub mod impacts; // what the cars struck this frame, for a sound (`--crash-sound`)
pub mod input;
pub mod lift;
pub mod loose_boxes; // parts off a car, lying solid
pub mod momentum;
pub mod moving_solids; // trains and cyclists a car can hit (`--solid-traffic`)
pub mod player;
pub mod routes;
pub mod steam; // a damaged engine's steam and lamp (`--crash-drive`)
pub mod solids; // the drawn solids besides the ground, street and prisms: landmarks, kit parts, props
pub mod street_ground;
pub mod swim; // the swimmer: floating on the drawn sea, the tidal current, the surf (`--swim-*`)
pub mod traffic;
pub mod traffic_contact;
pub mod tyre_marks; // (`--tyre-marks`) rubber, smoke and dust from sliding tyres
pub mod train_cab; // (`--train-boarding`) a train walked into and ridden
pub mod people_contact;
pub mod people_joints; // a person whom a car knocks down, as parts on joints (`--struck-joints`)
pub mod tuning;
pub mod vehicle;
pub mod walk_in; // the player walks into vehicles that carry walk shapes (`--walk-in-vehicles`)
pub mod weather;
pub mod world;
pub mod world_ground;
pub mod planet;

pub use player::{BoardingTarget, CameraView, JumpCounts, Mode, Player, PlayerState, StepInput}; // + PlayerState
pub use weather::WeatherPhysics;
pub use world::{BuildingSet, CollisionWorld, DeckOpening, DeckPart, Decks, ElevationGround, GroundProvider, LiftDef, PrismCut, SurfaceMesh, TileFeed, TileKey, UndergroundRegion}; // + TileFeed, decks, deck openings
pub use world_ground::{FarshoreDem, RegionalDem, WorldGround};
