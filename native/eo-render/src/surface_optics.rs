//! Individual surface edits. Compute the lookup table only when an edit or a
//! visible car changes. The same Look uniform reaches both sides of a sheet,
//! all the shared lighting shaders and the reflection passes.
use eo_data::material_live::{scoped_revision, store};
use eo_data::material_record::Value;
use eo_data::optics::{self, LIMIT, Target};
use eo_data::scoped::Layer;
use std::sync::{Mutex, OnceLock};

pub const SWITCHES: [&str; 2] = ["--surface-optics", "--no-surface-optics"];
pub fn enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        std::env::args()
            .rev()
            .find(|a| SWITCHES.contains(&a.as_str()))
            .is_some_and(|a| a == SWITCHES[0])
    })
}

type Row = [f32; 4];
pub(crate) const ROWS: usize = 1 + LIMIT * 4;
type Cars = Vec<(String, usize)>;
#[derive(Default)]
struct Cache {
    revision: Option<u64>,
    cars: Cars,
    rows: Vec<Row>,
}

fn cache() -> &'static Mutex<Cache> {
    static CACHE: OnceLock<Mutex<Cache>> = OnceLock::new();
    CACHE.get_or_init(Default::default)
}

/// The indices are transient. Drop a car as soon as it streams out.
pub fn visible_cars(cars: Cars) {
    let mut c = cache().lock().unwrap();
    if c.cars != cars {
        c.cars = cars;
        c.revision = None;
    }
}

pub(crate) fn pack(layer: &Layer, cars: &[(String, usize)]) -> Vec<Row> {
    let mut items = Vec::new();
    for (scope, edits) in &layer.at {
        let Some(id) = scope.strip_prefix("object/") else {
            continue;
        };
        let e = &edits.values;
        if !e.keys().any(|k| optics::relevant(k)) {
            continue;
        }
        let glass = !e.keys().any(|k| k.starts_with("surface/optics."));
        let get = |field: &str| {
            [optics::RECORD, optics::WINDOW]
                .into_iter()
                .find_map(|prefix| e.get(&format!("{prefix}.{field}")))
        };
        let number = |field: &str| match get(field) {
            Some(Value::Number(v)) => *v as f32,
            _ => -1.0,
        };
        let mut tint = [-1.; 4];
        if let Some(Value::Vector(v)) = get("tint") {
            for i in 0..3 {
                tint[i] = v[i] as f32;
            }
        }
        tint[3] = number("dirt");
        let params = [
            number("roughness"),
            number("metalness"),
            number("reflect"),
            number("tv"),
        ];
        let (priority, mut a, b) = match optics::target(id).expect("validated optical scope") {
            Target::Surface {
                center: [x, y, z],
                half: [w, h, d],
            } => (w as f64 * h as f64 * d as f64, [x, y, z, 1.], [w, h, d, 0.]),
            // Two exactly representable halves, including keys whose bitcast would be NaN.
            Target::Window(key) => (
                -1.,
                [(key >> 16) as f32, (key & 65535) as f32, 0., 2.],
                [0.; 4],
            ),
            Target::Car { id, part } => {
                let Some((_, index)) = cars.iter().find(|(name, _)| name == id) else {
                    continue;
                };
                (
                    if id == "player" { -2. } else { -1. },
                    [(*index + 1) as f32, part as f32, 0., 3.],
                    [0.; 4],
                )
            }
        };
        if glass {
            a[3] += 4.;
        }
        items.push((priority, [a, b, params, tint]));
    }
    items.sort_by(|a, b| a.0.total_cmp(&b.0));
    let mut out = vec![[items.len() as f32, 1., 0., 0.]];
    for (_, rows) in items {
        out.extend(rows);
    }
    out
}

pub(crate) fn write(dst: &mut [Row]) {
    if !enabled() {
        return;
    }
    let mut c = cache().lock().unwrap();
    if c.revision != Some(scoped_revision()) {
        let mut s = store();
        s.add_settings().expect("native settings");
        s.set_drawn(optics::RECORD);
        c.rows = pack(s.layer(), &c.cars);
        c.revision = Some(s.scoped_revision());
    }
    dst[..c.rows.len()].copy_from_slice(&c.rows);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn surface_optics_follow_visible_cars_and_preserve_keys() {
        let mut s = eo_data::material_live::LiveRecords::default();
        s.add_settings().unwrap();
        s.set_layer(Layer {
            at: serde_json::from_str(
                r#"{
                "object/car/player/cabin":{"surface/optics.roughness":0.02},
                "object/window/4294967295":{"window/glass.tv":0.25},
                "object/surface/0,0,0/3,3,3":{"surface/optics.reflect":0.5},
                "object/surface/1,1,1/1,1,1":{"surface/optics.tint":[0,0.5,1]}
            }"#,
            )
            .unwrap(),
            ..Default::default()
        })
        .unwrap();
        let rows = pack(s.layer(), &[]);
        assert_eq!(rows[0][0], 3.);
        assert_eq!(rows[1], [65535., 65535., 0., 6.]);
        assert_eq!(rows[3], [-1., -1., -1., 0.25]);
        assert_eq!(rows[8], [0., 0.5, 1., -1.]);
        assert_eq!(rows[11][2], 0.5);
        let cars = pack(s.layer(), &[("player".into(), 9)]);
        assert_eq!(cars[1], [10., 3., 0., 3.]);
        assert_eq!(&cars[5..], &rows[1..]);
        assert_eq!(crate::look::LX_OPTICS, 83);
    }
}
