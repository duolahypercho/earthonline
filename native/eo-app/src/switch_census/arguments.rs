//! Examples are inputs to the parser probe. They cannot establish a runtime reader.
use super::{Value, activation, json};

/// Keep a missing argument distinguishable from a valid invocation.
/// Probe the actual parsers without opening a world or reading a user file.
pub(super) fn argument_example(flag: &str) -> Option<Value> {
    let (label, sample) = match flag.strip_prefix("--")? {
        "quality" => ("tier", "high"),
        "flags" => ("action", "toggle"),
        "look" => ("profile", "cinematic"),
        "weather" => ("preset", "marine"),
        "time" | "time-of-day" => ("hour", "16.5"),
        "weather-seed" | "resident-seed" => ("seed", "17"),
        "agent-density" => ("density", "1"),
        "perf-hitch-ms" | "slow-spots-ms" => ("milliseconds", "12.5"),
        "perf-interval-ms" => ("milliseconds", "1000"),
        "perf-tags" => ("tags", "hitch,gpu"),
        "devlogs-filter" => ("channels", "gpu,sim,ui"),
        "vehicle" => ("model", "sedan"),
        "vehicle-paint" => ("finish", "metallic-cobalt"),
        "vehicle-instance" => ("part=finish", "VehicleSeatInsert=seat-sand"),
        "cargo-kg" | "occupants-kg" => ("kilograms", "80"),
        "bicycle-color" => ("color", "red"),
        "ride-train" => ("line", "BART"),
        "bus-livery" => ("scheme", "mixed"),
        "bus-sign-route" => ("route", "14"),
        "spawn" => ("x,z", "10,20"),
        "dive-site" => ("site", "bay"),
        "physics-location" => ("saved location file", "start.json"),
        "planet-at" => ("latitude,longitude,height", "0,179.99,100"),
        "planet-package" => ("file", "survey.region"),
        "cache" => ("directory", "cache"),
        "bots" => ("count", "4"),
        "budget-ms" => ("milliseconds", "10"),
        "capture-every" => ("frames", "3"),
        "capture-ui" => ("screen", "pause"),
        "card8-fps" => ("frames per second", "30"),
        "card8-seconds" => ("seconds", "4"),
        "card8-speed" => ("meters per second", "5"),
        "cc0-res" => ("pixels", "4096"),
        "clip" => ("clip file", "tools/critic/cards/sf-rail.clips.json"),
        "collision-threads" | "hlod-threads" | "kit-threads" | "stream-threads" => ("threads", "2"),
        "connect" => ("host", "local"),
        "day-rate" => ("rate", "1"),
        "drive-frames" | "frames" => ("frames", "240"),
        "drs-min" => ("scale", "0.75"),
        "far" => ("meters", "8000"),
        "flags-prefix" => ("prefix", "cloud"),
        "ground-scale" | "height-scale" | "multiply" | "people-scale" | "vehicle-scale" => ("factor", "1"),
        "height" => ("pixels", "1080"),
        "hlod-max-pages" => ("pages", "256"),
        "hlod-pages" => ("pages", "512"),
        "hlod-radius" => ("meters", "3000"),
        "hlod-texel" => ("meters", "0.5"),
        "hlod-upload-mb" => ("MiB", "4"),
        "hud-backdrop" => ("image", "frame.png"),
        "hud-drive" => ("kph,rpm,gear,first person,lamps,health,armour", "50,2200,3,0,1,100,100"),
        "hud-geo" => ("latitude,longitude,heading,hour", "37.77,-122.42,90,15"),
        "hud-route" | "scale-card-at" => ("latitude,longitude", "37.77,-122.42"),
        "kit-arena-indices" => ("indices", "26000000"),
        "kit-arena-objects" => ("objects", "32768"),
        "kit-arena-vertices" => ("vertices", "16000000"),
        "kit-mid-load" => ("meters", "800"),
        "kit-near-load" => ("meters", "250"),
        "label" => ("name", "trial"),
        "leaf-diag" => ("mode", "1"),
        "light-calendar" => ("mode", "auto"),
        "moon-day" => ("lunar day", "12"),
        "msaa" => ("samples", "4"),
        "name" => ("player name", "Driver"),
        "net-shots" => ("shot file", "network.shots.json"),
        "net-sim" => ("RTT ms,jitter ms,loss percent", "50,5,0"),
        "one-cascade" => ("cascade", "1"),
        "out" => ("directory", "bench-out/trial"),
        "pace" => ("mode", "realtime"),
        "pair-before" => ("directory", "bench-out/before"),
        "record-physics" => ("route recording", ""),
        "render-scale" => ("scale", "1"),
        "replay-physics" => ("trace file", "physics.json"),
        "scale-card-match" => ("card file", "scale-card.json"),
        "scale-card-pin" => ("building records", "a=1,b=2,c=3"),
        "scale-card-tolerance" => ("fraction", "0.05"),
        "seconds" => ("seconds", "40"),
        "segments" => ("names", "drive"),
        "settings-layer" => ("settings file", "tools/registry/empty.settings.json"),
        "settle-timeout" => ("seconds", "60"),
        "shadow-map" => ("pixels", "2048"),
        "shots" => ("shot file", "tools/critic/cards/veg-cards.shots.json"),
        "shots-only" => ("name filter", "park"),
        "sky-quality" => ("quality", "high"),
        "stream-radius" => ("meters", "1200"),
        "sun-year" => ("year", "2026"),
        "tap-script" => ("taps", "1"),
        "texture-pool-mb" => ("MiB", "512"),
        "upload-budget-mb" => ("MiB", "16"),
        "view-hold-s" => ("seconds", "1"),
        "view-margin-deg" => ("degrees", "5"),
        "view-predict-s" => ("seconds", "0.25"),
        "warmup" => ("frames", "60"),
        "width" => ("pixels", "1920"),
        "world-time" => ("seconds", "3600"),
        "worst-frames" => ("count", "10"),
        _ => return None,
    };
    let mut example = vec![flag];
    if !sample.is_empty() {
        example.push(sample);
    }
    match flag {
        "--record-physics" => example.extend(["--bench", "--segments", "walk_player"]),
        "--replay-physics" | "--one-cascade" => example.push("--bench"),
        "--capture-every" => example.extend(["--bench", "--capture"]),
        "--hud-geo" | "--hud-route" | "--hud-drive" => example.extend(["--capture-ui", "hud"]),
        "--hud-backdrop" => example.extend(["--capture-ui", "hud", "--hud-geo", "37.77,-122.42,90,15"]),
        "--card8-fps" | "--card8-seconds" | "--card8-speed" => example.push("--scene-cards"),
        "--scale-card-at" | "--scale-card-pin" | "--scale-card-match" | "--scale-card-tolerance" => example.push("--scale-card"),
        _ => {}
    }
    let modes: Vec<_> = [
        ("main", ""), ("main_play_look", "--play-look"), ("play", "--play"),
        ("net", "--connect local"), ("ui", "--ui"),
    ].into_iter().filter_map(|(mode, prefix)| {
        // The command itself selects the network parser. A double --connect
        // would exercise replacement of a host instead of a normal start.
        let prefix = if flag == "--connect" {
            if mode != "net" {
                return None;
            }
            ""
        } else {
            prefix
        };
        let mut line: Vec<_> = prefix.split_whitespace().chain(example.iter().copied()).map(String::from).collect();
        if flag == "--settings-layer" {
            // The parser opens this file. Always use the project's empty fixture.
            *line.last_mut()? = eo_data::native_dir().join(sample).to_str()?.to_owned();
        }
        activation::profile(&line).ok().map(|_| mode)
    }).collect();
    Some(json!({"label":label, "example":example, "modes":modes}))
}
