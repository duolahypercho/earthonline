//! One interpretation of the startup line for local simulation, hosted
//! sessions and the dedicated server. Only the host configures traffic.
use std::ffi::OsStr;
use std::sync::OnceLock;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TrafficOptions {
    pub street_plan: Option<bool>,
    pub passing: bool,
    pub lane_openings: bool,
    pub recycle_spread: bool,
    pub model_footprints: bool,
    pub bend_braking: bool,
    pub contact: bool,
}

impl TrafficOptions {
    pub fn process() -> Self {
        static OPTIONS: OnceLock<TrafficOptions> = OnceLock::new();
        *OPTIONS.get_or_init(|| Self::from_args(std::env::args_os()))
    }

    pub fn from_args(args: impl IntoIterator<Item = impl AsRef<OsStr>>) -> Self {
        let mut result = Self {
            street_plan: None,
            passing: true,
            lane_openings: true,
            recycle_spread: true,
            model_footprints: true,
            bend_braking: false,
            contact: false,
        };
        for arg in args {
            match arg.as_ref().to_str() {
                Some("--traffic-street-plan") => result.street_plan = Some(true),
                Some("--no-traffic-street-plan") => result.street_plan = Some(false),
                Some("--traffic-bend-braking") => result.bend_braking = true,
                Some("--no-traffic-bend-braking") => result.bend_braking = false,
                Some("--traffic-contact") => result.contact = true,
                Some("--no-traffic-contact") => result.contact = false,
                Some("--no-traffic-passing") => result.passing = false,
                Some("--no-traffic-lane-openings") => result.lane_openings = false,
                Some("--no-traffic-recycle-spread") => result.recycle_spread = false,
                Some("--no-traffic-model-footprints") => result.model_footprints = false,
                _ => {}
            }
        }
        result
    }
}

#[test]
fn traffic_launch_preserves_implicit_plans_and_each_explicit_override() {
    let initial = TrafficOptions::from_args(["--play"]);
    assert_eq!(initial.street_plan, None);
    assert!(initial.passing && initial.lane_openings && initial.recycle_spread && initial.model_footprints);
    assert!(!initial.bend_braking && !initial.contact);
    let line = ["--traffic-street-plan", "--no-traffic-street-plan",
        "--traffic-bend-braking", "--no-traffic-bend-braking", "--traffic-contact",
        "--no-traffic-contact", "--no-traffic-model-footprints", "--no-traffic-passing",
        "--no-traffic-lane-openings", "--no-traffic-recycle-spread"];
    let off = TrafficOptions::from_args(line);
    assert_eq!(off.street_plan, Some(false));
    assert!(!off.contact && !off.bend_braking && !off.lane_openings && !off.passing);
    assert!(!off.model_footprints && !off.recycle_spread);
    let reversed = TrafficOptions::from_args(line.into_iter().rev());
    assert_eq!(reversed, TrafficOptions { contact: true, bend_braking: true, street_plan: Some(true), ..off });
}
