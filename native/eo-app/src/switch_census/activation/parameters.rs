//! Report explicit numeric choices from the values consumed at launch. Never
//! copy arbitrary operands such as account names, addresses or local paths.
use super::{Args, Values};
use serde_json::{Value, json};
use std::collections::BTreeMap;

pub(crate) type Parameters = BTreeMap<String, Value>;

pub(crate) struct Choices {
    pub switches: Values,
    pub parameters: Parameters,
}

impl Choices {
    pub(crate) fn new(args: &Args, raw: &[String], switches: Values, local: &[(&str, Value)]) -> Self {
        let mut parameters = Parameters::new();
        let sky = &args.look.sky;
        let view = &args.perf.view_detail;
        let hlod = std::cell::OnceCell::new();
        for key in raw.iter().filter_map(|s| s.strip_prefix("--")) {
            let value = if let Some((_, v)) = local.iter().find(|(name, _)| *name == key) {
                v.clone()
            } else {
                match key {
                    "width" => json!(args.width),
                    "height" => json!(args.height),
                    "msaa" => json!(args.msaa),
                    "frames" => json!(args.frames),
                    "drive-frames" => json!(args.drive_frames),
                    "warmup" => json!(args.warmup),
                    "far" => json!(args.far),
                    "budget-ms" => json!(args.budget_ms),
                    "multiply" => json!(args.multiply),
                    "leaf-diag" => json!(args.props2.veg.leaf_diag),
                    "one-cascade" => json!(args.perf.one_cascade),
                    "worst-frames" => json!(args.perf.worst_frames),
                    "view-hold-s" => json!(view.hold_s),
                    "view-predict-s" => json!(view.predict_s),
                    "view-margin-deg" => json!(view.margin_deg),
                    "shadow-map" => json!(args.look.shadow_map),
                    "time" | "time-of-day" => json!(args.time_of_day),
                    "world-time" => json!(sky.world_time_s),
                    "moon-day" => json!(sky.moon_day),
                    "sun-year" => json!(eo_look::light_truth::LightTruth::from_args(raw).sun_year),
                    "render-scale" => json!(sky.render_scale),
                    "drs-min" => json!(sky.drs_min_scale),
                    "texture-pool-mb" => json!(eo_render::pbr_pipeline::pool_mb_from_args(raw)),
                    "cc0-res" => json!(crate::cc0_resolution(raw).ok().flatten()),
                    "stream-radius" => json!(args.stream_radius),
                    "stream-threads" => json!(args.stream_threads),
                    "upload-budget-mb" => json!(args.upload_budget as f64 / 1_048_576.0),
                    "kit-threads" => json!(args.kit_threads),
                    "kit-arena-objects" => json!(args.kit_objects),
                    "kit-arena-indices" => json!(args.kit_indices),
                    "kit-arena-vertices" => json!(args.kit_vertices),
                    "kit-mid-load" => json!(args.kit_radii.mid_load),
                    "kit-near-load" => json!(args.kit_radii.near_load),
                    name if name.starts_with("hlod-") => {
                        let options = hlod.get_or_init(|| eo_render::hlod::HlodOptions::from_args(raw));
                        match name {
                            "hlod-pages" => json!(options.pages),
                            "hlod-threads" => json!(options.threads),
                            "hlod-texel" => json!(options.bake.texel_m),
                            "hlod-max-pages" => json!(options.bake.max_pages),
                            "hlod-radius" => json!(options.load_m),
                            "hlod-upload-mb" => json!(options.upload_bytes as f64 / 1_048_576.0),
                            _ => continue,
                        }
                    }
                    _ => continue,
                }
            };
            if value.is_number() || value.as_array().is_some_and(|items| items.iter().all(Value::is_number)) {
                parameters.insert(key.to_owned(), value);
            }
        }
        Self { switches, parameters }
    }
}
