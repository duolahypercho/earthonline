//! Resolve a local platform start once. Route order matches Network::from_routes.
use anyhow::{Context, Result, ensure};
use eo_landmarks::trains::routes;

fn key(name: &str) -> String {
    name.to_lowercase()
        .split_whitespace()
        .map(|word| match word.trim_end_matches('.') {
            "st" => "street",
            other => other,
        })
        .collect::<Vec<_>>()
        .join(" ")
}

pub(super) fn platform(spec: &str) -> Result<(usize, usize)> {
    let mut fields = spec.splitn(3, ':').map(str::trim);
    let line = fields.next().unwrap_or_default();
    let usage = "expected --rail-platform 'LINE:DIRECTION:STOP', e.g. 'BART:0:16th St Mission'";
    let direction = fields.next().context(usage)?.parse::<u8>().context(usage)?;
    let name = fields.next().context(usage)?;
    let (index, route) = routes()?
        .iter()
        .enumerate()
        .find(|(_, route)| line.eq_ignore_ascii_case(&route.line) && route.direction == direction)
        .context(usage)?;
    let id = if let Some(number) = name.strip_prefix('#') {
        let id = number.parse::<usize>().context(usage)?;
        ensure!(
            (1..=route.stops.len()).contains(&id),
            "stop number must be in 1..={}",
            route.stops.len()
        );
        id - 1
    } else {
        let wanted = key(name);
        let mut matches = route
            .stops
            .iter()
            .enumerate()
            .filter(|(_, stop)| key(&stop.name) == wanted);
        let (id, _) = matches.next().with_context(|| {
            let names: Vec<_> = route.stops.iter().map(|s| s.name.as_str()).collect();
            format!(
                "no {name:?} stop on {line} direction {direction}. Choose from {}",
                names.join(", ")
            )
        })?;
        ensure!(
            matches.next().is_none(),
            "ambiguous stop name {name:?}. Use a one-based stop number such as #1"
        );
        id
    };
    Ok((index, id))
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn train_platform_starts_preserve_direction_and_stop() {
        let records = routes().unwrap();
        for (i, r) in records.iter().enumerate() {
            for j in 0..r.stops.len() {
                let spec = format!("{}:{}:#{}", r.line, r.direction, j + 1);
                assert_eq!(platform(&spec).unwrap(), (i, j));
            }
        }
        for dir in [0, 1] {
            let (i, j) = platform(&format!("bart:{dir}:16th St Mission")).unwrap();
            assert_eq!(records[i].direction, dir);
            assert_eq!(records[i].stops[j].name, "16th Street Mission");
        }
        for bad in [
            "",
            "N:1:",
            "BART:2:Powell Street",
            "T:0:#0",
            "J:1:#999",
            "Q:1:Embarcadero",
        ] {
            assert!(platform(bad).is_err(), "{bad}");
        }
    }

    #[test]
    fn train_cinema_has_independent_framing_and_optics_overrides() {
        let parse = |flags: &[&str]| {
            let mut args = vec!["--play", "--board-train", "BART"];
            args.extend(flags);
            let args = args.into_iter().map(String::from).collect::<Vec<_>>();
            let (a, _, _) = super::super::parse_full(&args).unwrap();
            (a.look, args)
        };
        let (before, _) = parse(&[]);
        assert!(!before.rail_cinema);
        let (film, args) = parse(&["--rail-cinema", "--no-rail-grip"]);
        assert!(film.rail_cinema && film.rail_finish && film.rail_lighting);
        assert!(film.anamorphic && film.cinematic_reflections && film.sky.screen_reflect);
        assert!(film.brushed_metal && film.rail_rt);
        assert!(
            parse(&["--rail-cinema", "--no-rail-rt", "--rail-rt"])
                .0
                .rail_rt
        );
        assert!(
            !parse(&["--rail-cinema", "--rail-rt", "--no-rail-rt"])
                .0
                .rail_rt
        );
        for off in [
            "--no-rail-finish",
            "--no-rail-lighting",
            "--no-rail-cabin",
            "--no-rail-glazing",
            "--no-rail-rt",
        ] {
            assert!(!parse(&[off, "--rail-cinema"]).0.rail_rt, "ignored {off}");
        }
        let (off, _) = parse(&[
            "--rail-cinema",
            "--no-interior-volumes",
            "--no-anamorphic-lens",
        ]);
        assert!(!off.interior_volumes);
        assert_eq!(
            off.sky.cam_bits & eo_render::cine_post::CAM_BIT_ANAMORPHIC,
            0
        );
        assert!(crate::trains::interior_option_in(&args, "rail-shoulder"));
        assert!(!crate::trains::interior_option_in(&args, "rail-grip"));
        let (off, _) = parse(&[
            "--no-anamorphic",
            "--rail-cinema",
            "--no-rail-lighting",
            "--no-screen-reflect",
        ]);
        assert!(!off.anamorphic && !off.rail_lighting && !off.sky.screen_reflect);
        let (off, args) = parse(&["--rail-cinema", "--no-rail-cinema"]);
        assert!(!off.rail_cinema);
        assert!(!crate::trains::interior_option_in(&args, "rail-commuters"));
    }

    #[test]
    fn train_launch_controls_are_discoverable_as_pairs() {
        let pairs = crate::switch_census::play_switch_pairs();
        for setting in [
            "cinema",
            "rt",
            "jacket",
            "cabin",
            "glazing",
            "riders",
            "shoulder",
            "grip",
            "commuters",
        ] {
            let name = format!("rail-{setting}");
            assert!(
                pairs.contains(&(format!("--{name}"), format!("--no-{name}"))),
                "{name}"
            );
        }
    }

    #[test]
    fn train_play_and_capture_parse_the_same_lights_and_contacts() {
        let line = [
            "--rail-cinema",
            "--rail-jacket",
            "--rail-cabin",
            "--rail-glazing",
            "--rail-riders",
            "--source-lighting",
            "--light-shadow-moving",
            "--people-capsules",
            "--people-depth-contact",
            "--cc0-res",
            "4096",
        ];
        for enabled in [true, false] {
            let mut raw: Vec<String> = ["--play", "--board-train", "BART"]
                .into_iter()
                .chain(line)
                .map(String::from)
                .collect();
            if !enabled {
                raw.extend(
                    [
                        "--no-source-lighting",
                        "--no-people-depth-contact",
                        "--no-light-shadow-moving",
                    ]
                    .map(String::from),
                );
            }
            let (mut a, _, globals) = super::super::parse_full(&raw).unwrap();
            assert_eq!(globals.people_capsules, Some(true));
            assert_eq!(crate::people_depth_contact_from_args(&raw), enabled);
            // The selected profile is applied again after argument parsing.
            // An explicit override must survive either direction of change.
            let mut tier = crate::quality::Switches::default();
            tier.take("--quality", Some(if enabled { "high" } else { "hyper" }))
                .unwrap();
            crate::ui::apply_play_tier(&tier, &mut a, &raw);
            assert_eq!(
                a.light
                    .effective()
                    .has(eo_ui::light_switches::SOURCE_LIGHTING),
                enabled
            );
            assert_eq!(a.look.lighting.light_shadow_moving, enabled);
            assert!(a.look.rail_cinema && a.look.rail_rt && a.look.rail_lighting);
        }
    }

    #[test]
    fn train_walk_start_requires_one_local_on_foot_character() {
        let args = |extra: &[&str]| {
            let mut args = vec!["--play", "--rail-platform", "BART:0:16th St Mission"];
            args.extend(extra);
            super::super::parse_full(&args.into_iter().map(String::from).collect::<Vec<_>>())
        };
        let (a, opts, _) = args(&[]).unwrap();
        assert!(a.look.rail_lighting && opts.rail_walk && opts.rail_platform.is_some());
        for other in [
            &["--board-train", "BART"][..],
            &["--ride-train", "T"],
            &["--no-rail-walk"],
            &["--no-subway"],
            &["--no-trains"],
            &["--no-agents"],
            &["--embarcadero"],
            &["--ride-bicycle"],
            &["--beaver-house"],
        ] {
            assert!(args(other).is_err(), "{other:?}");
        }
    }
}
