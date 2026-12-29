//! Independent replay audit. Measure submitted poses against the current
//! physical site, never against the route graph or the planner's witnesses.
use anyhow::{Context, Result, ensure};
use eo_kit::city::KitCity;
use eo_player::solids::SolidBox;
use eo_render::enterable::KitEntry;
use eo_sim::{
    geom::{dist_to_polyline, segments_cross},
    spatial::{perception::Occluder, solid::Solids},
    venues::VenueLayout,
};
use eo_street::{Layer, StreetWorld, point_in_ring};
use serde::Deserialize;
use serde_json::{Value, json};
use std::{
    collections::BTreeMap,
    fs::{self, File},
    io::Read,
    path::{Path, PathBuf},
};

type P = [f64; 3];
type Xz = [f64; 2];
const RANGE: f64 = 50.;
const MAX_STEP: f64 = 0.08;
const HEIGHT_TOLERANCE: f64 = 0.02;
const SUPPORT_STEP: f64 = 0.015;
const ANGLE_STEP: f64 = 0.01;

#[derive(Deserialize)]
struct Trace {
    radius: f64,
    standing: f64,
    frames: Vec<Frame>,
    #[serde(default)]
    building: Option<String>,
    #[serde(flatten)]
    metadata: BTreeMap<String, Value>,
}

#[derive(Clone, Copy, Deserialize)]
struct Frame {
    pos: P,
    door_radians: f64,
}

fn xz([x, _, z]: P) -> Xz {
    [x, z]
}
fn dist(a: Xz, b: Xz) -> f64 {
    (a[0] - b[0]).hypot(a[1] - b[1])
}
fn lerp(a: P, b: P, t: f64) -> P {
    std::array::from_fn(|i| a[i] + (b[i] - a[i]) * t)
}
fn footprint(b: &SolidBox) -> Vec<Xz> {
    let (s, c) = b.yaw.sin_cos();
    let [x, _, z] = b.center;
    let [w, _, d] = b.half;
    [[-w, -d], [w, -d], [w, d], [-w, d]]
        .map(|[u, v]| [x + c * u + s * v, z - s * u + c * v])
        .to_vec()
}

pub(super) fn box_shape(id: u64, b: &SolidBox) -> Occluder {
    let y = b.center[1];
    Occluder {
        id,
        ring: footprint(b),
        y: [y - b.half[1], y + b.half[1]],
    }
}

fn read_source<T: serde::de::DeserializeOwned>(path: &Path) -> Result<(T, Value)> {
    const MAX_BYTES: u64 = 128 * 1024 * 1024;
    let meta = fs::symlink_metadata(path)?;
    ensure!(meta.is_file() && meta.len() <= MAX_BYTES, "invalid or oversized spatial input");
    let mut bytes = Vec::new();
    File::open(path)?.take(MAX_BYTES+1).read_to_end(&mut bytes)?;
    ensure!(bytes.len() as u64 == meta.len(), "changed spatial input size");
    let value = serde_json::from_slice(&bytes).with_context(|| format!("reading {}",path.display()))?;
    Ok((value,json!({"file":path.file_name(),"bytes":bytes.len(),
        "sha256":eo_assets::glb::sha256_hex(&bytes)})))
}

/// Treat the bodies as upright cylinders, against the original walls and
/// boxes. A sloped wall triangle's vertical prism is conservative. Stock
/// exterior profiles are the same-scan export, not live traffic geometry.
struct Static {
    solids: Solids,
    labels: Vec<String>,
    count: BTreeMap<&'static str, usize>,
    skipped_props: Value,
    source: Value,
}

impl Static {
    fn load(
        dir: &Path,
        entry: &KitEntry,
        kit: &KitCity,
        street: &StreetWorld,
        items: &crate::house_items::HouseItems,
    ) -> Result<Self> {
        let (source, provenance): (Value, _) = read_source(&dir.join("obstacles.json"))?;
        ensure!(
            source["schema"] == 1
                && source["building"] == entry.id
                && source["building_index"] == entry.building
                && source["radius_m"] == 60.,
            "different stock collision export"
        );
        let index = entry.building as usize;
        ensure!(
            kit.records
                .get(index)
                .is_some_and(|record| record.id == entry.id)
                && kit.records.len() == street.buildings.rings.len(),
            "unmatched building index"
        );
        let mut labels = Vec::new();
        let mut shapes = Vec::new();
        let mut count = BTreeMap::new();
        let mut add = |name: String, kind: &'static str, mut shape: Occluder| {
            shape.id = labels.len() as u64;
            labels.push(name);
            shapes.push(shape);
            *count.entry(kind).or_insert(0) += 1;
        };
        for (i, tri) in entry.barrier.iter().enumerate() {
            let mut heights = tri.map(|p| p[1]);
            heights.sort_by(f64::total_cmp);
            add(
                format!("barrier:{i}"),
                "kit_barriers",
                Occluder {
                    id: 0,
                    ring: tri.map(xz).to_vec(),
                    y: [heights[0], heights[2]],
                },
            );
        }
        let plan = entry
            .interior
            .template
            .and_then(|id| items.plan(id))
            .context("missing shop plan")?;
        let pose = entry
            .interior
            .plan_pose
            .as_ref()
            .context("missing shop placement")?;
        let boxes = items.colliders(plan, &entry.id, pose);
        ensure!(!boxes.is_empty(), "missing furniture collision");
        for (i, b) in boxes.iter().enumerate() {
            add(format!("item:{i}"), "furniture_and_yard", box_shape(0, b));
        }
        let rows = source["obstacles"]
            .as_array()
            .context("missing same-scan prop profiles")?;
        for row in rows
            .iter()
            .filter(|row| row["source"] == "street.prop_solids")
        {
            let name = row["id"].as_str().context("anonymous prop")?;
            let b = SolidBox {
                center: serde_json::from_value(row["center"].clone())?,
                half: serde_json::from_value(row["half"].clone())?,
                yaw: row["yaw"].as_f64().context("missing prop orientation")?,
                support: row["support"].as_bool().context("missing support flag")?,
            };
            ensure!(b.half.iter().all(|v| *v >= 0.), "invalid prop half extent");
            add(name.to_owned(), "stock_props", box_shape(0, &b));
        }
        // Keep complete neighboring footprints, including long edges with
        // no vertex inside the local box. The target uses its real cut walls.
        let center = entry.leaf_mid;
        for (i, ring) in street.buildings.rings.iter().enumerate() {
            if i == index || ring.len() < 3 {
                continue;
            }
            if (0..2).any(|j| {
                ring.iter().all(|p| p[j] < center[j] - RANGE - 2.)
                    || ring.iter().all(|p| p[j] > center[j] + RANGE + 2.)
            }) {
                continue;
            }
            add(
                format!("neighbor:{}", kit.records[i].id),
                "neighbor_footprints",
                Occluder {
                    id: 0,
                    ring: ring.clone(),
                    y: [-1e6, 1e6],
                },
            );
        }
        Ok(Self {
            solids: Solids::new(shapes)?,
            labels,
            count,
            skipped_props: source["coverage"]["street_props"]["skipped_nearby"].clone(),
            source: provenance,
        })
    }

    // Tighten a running upper bound on the closest lateral approach using
    // the same continuous height-clipped sweep as the game. Cap at 1 m.
    fn clearance(&self, a: P, b: P, radius: f64, standing: f64, best: &mut f64) {
        let mut high = radius + *best;
        if self.solids.clear(a, b, high, standing) {
            return;
        }
        let mut low = 0.;
        for _ in 0..14 {
            let mid = (low + high) * 0.5;
            if self.solids.clear(a, b, mid, standing) {
                low = mid;
            } else {
                high = mid;
            }
        }
        *best = low - radius;
    }
}

fn height(tri: [P; 3], p: Xz) -> Option<f64> {
    let [a, b, c] = tri;
    let side = |u: P, v: P| (v[0] - u[0]) * (p[1] - u[2]) - (v[2] - u[2]) * (p[0] - u[0]);
    let weights = [side(b, c), side(c, a), side(a, b)];
    let total = weights.iter().sum::<f64>();
    if total.abs() <= 1e-10 {
        return None;
    }
    let w = weights.map(|s| s / total);
    if w.iter().any(|n| *n < -1e-8) {
        return None;
    }
    Some(w[0] * a[1] + w[1] * b[1] + w[2] * c[1])
}

fn local(entry: &KitEntry, p: P) -> Xz {
    let [dx, dz] = [p[0] - entry.leaf_mid[0], p[2] - entry.leaf_mid[1]];
    let [nx, nz] = entry.normal;
    [dx * nz - dz * nx, dx * nx + dz * nz]
}

/// The leaf is rotated about the installed hinge. The frame value is in
/// radians already, so the animation's eased fraction is never applied twice.
fn leaf(entry: &KitEntry, radians: f64) -> SolidBox {
    let turn = radians * entry.swing;
    let (s, c) = turn.sin_cos();
    let [hx, _, hz] = entry.hinge;
    let [x, y, z] = entry.leaf_centre;
    let (u, v) = (x - hx, z - hz);
    SolidBox {
        center: [hx + c * u + s * v, y, hz - s * u + c * v],
        half: entry.leaf_half,
        yaw: entry.leaf_yaw + turn,
        support: false,
    }
}

fn shape_gap(a: Xz, b: Xz, ring: &[Xz]) -> f64 {
    if point_in_ring(a[0], a[1], ring) || point_in_ring(b[0], b[1], ring) {
        return 0.;
    }
    let mut minimum = f64::INFINITY;
    for (&u, &v) in ring.iter().zip(ring.iter().cycle().skip(1)) {
        if segments_cross(a, b, u, v) {
            return 0.;
        }
        minimum = minimum
            .min(dist_to_polyline(&[u, v], a[0], a[1]))
            .min(dist_to_polyline(&[u, v], b[0], b[1]))
            .min(dist_to_polyline(&[a, b], u[0], u[1]));
    }
    minimum
}

#[derive(Default)]
struct Findings {
    first: Option<Value>,
    worst: BTreeMap<&'static str, (f64, Value)>,
    counts: BTreeMap<&'static str, usize>,
}

impl Findings {
    fn fail(&mut self, kind: &'static str, frame: usize, pos: P, amount: f64, detail: Value) {
        *self.counts.entry(kind).or_default() += 1;
        let violation =
            json!({"kind":kind,"frame":frame,"pos":pos,"excess_m":amount,"detail":detail});
        if self.first.is_none() {
            self.first = Some(violation.clone());
        }
        if self
            .worst
            .get(kind)
            .is_none_or(|(prior, _)| amount > *prior)
        {
            self.worst.insert(kind, (amount, violation));
        }
    }
}

struct Audit<'a> {
    entry: &'a KitEntry,
    street: &'a StreetWorld,
    obstacles: Static,
    radius: f64,
    standing: f64,
    findings: Findings,
    samples: usize,
    paving: usize,
    floor: usize,
    max_error: f64,
    max_stride: f64,
    distance: f64,
    static_gap: f64,
    leaf_gap: f64,
    jamb_gap: f64,
    crossings: Vec<Value>,
}

impl Audit<'_> {
    fn support(&mut self, frame: usize, pos: P) {
        let [x, y, z] = pos;
        self.samples += 1;
        let deck = self
            .entry
            .walk
            .iter()
            .filter_map(|&tri| height(tri, [x, z]))
            .min_by(|a, b| (a - y).abs().total_cmp(&(b - y).abs()));
        let layer = self.street.paved_layer_at(x, z);
        let hard = self.street.paved_hard_at(x, z).filter(|v| v.is_finite());
        let surface = self.street.walker_surface_at(x, z);
        let outside = !self.street.buildings.contains(x, z);
        let paved = outside
            && matches!(layer, Some(Layer::Sidewalk | Layer::Ramp))
            && hard.is_some_and(|h| (h - surface).abs() <= 0.015);
        let floor = deck.filter(|h| (h - y).abs() <= HEIGHT_TOLERANCE);
        let expected = if floor.is_some() {
            self.floor += 1;
            floor
        } else if paved {
            self.paving += 1;
            hard
        } else {
            deck
        };
        if let Some(h) = expected {
            let error = (y - h).abs();
            self.max_error = self.max_error.max(error);
            if error > HEIGHT_TOLERANCE {
                self.findings.fail(
                    "height",
                    frame,
                    pos,
                    error - HEIGHT_TOLERANCE,
                    json!({"support_y":h,"error_m":error}),
                );
            }
        } else {
            self.findings.fail(
                "unsupported",
                frame,
                pos,
                0.,
                json!({"layer":format!("{layer:?}"),
                "hard_y":hard,"walker_y":surface,"building":!outside}),
            );
        }
    }

    fn edge(&mut self, frame: usize, a: Frame, b: Frame) {
        let stride = dist(xz(a.pos), xz(b.pos)).hypot(a.pos[1] - b.pos[1]);
        self.distance += stride;
        self.max_stride = self.max_stride.max(stride);
        if stride > MAX_STEP {
            self.findings.fail(
                "step",
                frame,
                b.pos,
                stride - MAX_STEP,
                json!({"from":a.pos,"stride_m":stride}),
            );
            return;
        }
        let mut gap = 1.;
        self.obstacles
            .clearance(a.pos, b.pos, self.radius, self.standing, &mut gap);
        self.static_gap = self.static_gap.min(gap);
        if let Some(id) = self
            .obstacles
            .solids
            .hit(a.pos, b.pos, self.radius, self.standing)
        {
            let name = self
                .obstacles
                .labels
                .get(id as usize)
                .map(String::as_str)
                .unwrap_or("invalid");
            self.findings.fail(
                "static",
                frame,
                b.pos,
                -gap,
                json!({"from":a.pos,"obstacle":name,"margin_m":gap}),
            );
        }
        let [u, da] = local(self.entry, a.pos);
        let [v, db] = local(self.entry, b.pos);
        // The infinite plane also cuts the sidewalk well away from the
        // frontage. Count only motion that can touch the actual opening.
        if (da >= 0.) != (db >= 0.)
            && (u + (v - u) * (da / (da - db))).abs() <= self.entry.leaf_half[0] + self.radius
        {
            let t = da / (da - db);
            let pos = lerp(a.pos, b.pos, t);
            let lateral = u + (v - u) * t;
            let side = self.entry.leaf_half[0] - lateral.abs() - self.radius;
            self.jamb_gap = self.jamb_gap.min(side);
            let crossing = json!({"frame":frame,"pos":pos,"direction":if db < 0. {"in"} else {"out"},
                "lateral_m":lateral,"jamb_margin_m":side,
                "radians":a.door_radians + (b.door_radians-a.door_radians)*t});
            if side < 0. || (pos[1] - self.entry.sill).abs() > HEIGHT_TOLERANCE + 1e-8 {
                self.findings.fail(
                    "threshold",
                    frame,
                    pos,
                    (-side).max((pos[1] - self.entry.sill).abs() - HEIGHT_TOLERANCE),
                    crossing.clone(),
                );
            }
            self.crossings.push(crossing);
        }
        let angle = b.door_radians - a.door_radians;
        let n = (stride / SUPPORT_STEP)
            .max(angle.abs() / ANGLE_STEP)
            .ceil()
            .max(1.) as usize;
        let arm = dist(self.entry.leaf_mid, xz(self.entry.hinge))
            + self.entry.leaf_half[0].hypot(self.entry.leaf_half[2]);
        let mut last = a.pos;
        for i in 1..=n {
            let pos = lerp(a.pos, b.pos, i as f64 / n as f64);
            if frame != 0 {
                self.support(frame, pos);
            }
            let radians = a.door_radians + angle * (i as f64 - 0.5) / n as f64;
            let leaf = leaf(self.entry, radians);
            let y = leaf.center[1];
            if pos[1].min(last[1]) <= y + leaf.half[1]
                && pos[1].max(last[1]) + self.standing >= y - leaf.half[1]
            {
                let margin = shape_gap(xz(last), xz(pos), &footprint(&leaf)) - self.radius;
                // Bound the rotation of any point on the leaf over this
                // interval, including the free tip, about the midpoint.
                let lower = margin - arm * angle.abs() / (2. * n as f64);
                self.leaf_gap = self.leaf_gap.min(lower);
                if lower <= 0. {
                    self.findings.fail(
                        if margin <= 0. {
                            "leaf"
                        } else {
                            "leaf_uncertain"
                        },
                        frame,
                        pos,
                        -lower,
                        json!({"radians":radians,"margin_m":margin,"from":last}),
                    );
                }
            }
            last = pos;
        }
    }
}

pub(super) fn recheck(
    dir: &Path,
    entry: &KitEntry,
    kit: &KitCity,
    street: &StreetWorld,
    items: &crate::house_items::HouseItems,
    layout: &VenueLayout,
) -> Result<()> {
    let Some(path) = std::env::var_os("EO_SPATIAL_RECHECK") else {
        return Ok(());
    };
    let path = PathBuf::from(path);
    ensure!(
        path.is_absolute(),
        "EO_SPATIAL_RECHECK must identify a local absolute trace"
    );
    let (trace, source): (Trace, _) = read_source(&path)?;
    ensure!(
        (2..=100_000).contains(&trace.frames.len())
            && (0.15..=0.65).contains(&trace.radius)
            && (1.0..=2.5).contains(&trace.standing)
            && trace.building.as_ref().is_none_or(|name| name == &entry.id)
            && layout.building_id == entry.id
            && layout.floor_y == entry.floor
            && entry.normal.iter().all(|q| q.is_finite())
            && (entry.normal[0].hypot(entry.normal[1]) - 1.).abs() < 1e-5,
        "mismatched site or invalid trajectory dimensions"
    );
    ensure!(
        trace
            .frames
            .iter()
            .all(|f| f.pos.iter().all(|v| v.is_finite())
                && dist(xz(f.pos), entry.leaf_mid) <= RANGE
                && (0. ..=std::f64::consts::FRAC_PI_2).contains(&f.door_radians)),
        "missing or out-of-range frame geometry"
    );
    let mut audit = Audit {
        entry,
        street,
        obstacles: Static::load(dir, entry, kit, street, items)?,
        radius: trace.radius,
        standing: trace.standing,
        findings: Findings::default(),
        samples: 0,
        paving: 0,
        floor: 0,
        max_error: 0.,
        max_stride: 0.,
        distance: 0.,
        static_gap: 1.,
        leaf_gap: f64::INFINITY,
        jamb_gap: f64::INFINITY,
        crossings: Vec::new(),
    };
    let first = trace.frames[0];
    audit.support(0, first.pos);
    audit.edge(0, first, first);
    for (i, w) in trace.frames.windows(2).enumerate() {
        audit.edge(i + 1, w[0], w[1]);
    }
    if audit.crossings.is_empty() {
        audit.findings.fail(
            "no_threshold_crossing",
            trace.frames.len() - 1,
            trace.frames.last().unwrap().pos,
            0.,
            Value::Null,
        );
    }
    let worst: BTreeMap<_, _> = audit
        .findings
        .worst
        .into_iter()
        .map(|(k, (_, v))| (k, v))
        .collect();
    let report = json!({"schema":1,"building":entry.id,"building_index":entry.building,
        "input":source,"obstacles_input":audit.obstacles.source,
        "resident":{"id":trace.metadata.get("id"),"household":trace.metadata.get("household"),
            "walker":trace.metadata.get("walker"),"seed":trace.metadata.get("seed")},
        "scope":trace.metadata.get("scope"),"place":trace.metadata.get("place"),
        "station":trace.metadata.get("station"),
        "endpoints":{"first":first.pos,"last":trace.frames.last().unwrap().pos,
            "declared_start":trace.metadata.get("start"),"declared_landing":trace.metadata.get("landing")},
        "thresholds":{"max_step_m":MAX_STEP,"support_step_m":SUPPORT_STEP,
            "height_tolerance_m":HEIGHT_TOLERANCE,"angle_step_rad":ANGLE_STEP,"range_m":RANGE},
        "radius":trace.radius,"standing":trace.standing,"frames":trace.frames.len(),
        "status":if audit.findings.first.is_none() {"clear_in_sampled_scope"} else {"rejected"},
        "first_violation":audit.findings.first,"worst_by_kind":worst,"counts":audit.findings.counts,
        "distance_m":audit.distance,"max_step_m":audit.max_stride,"max_height_error_m":audit.max_error,
        "support":{"samples":audit.samples,"pavement":audit.paving,"kit_walk":audit.floor,
            "spacing_m":SUPPORT_STEP,"height_tolerance_m":HEIGHT_TOLERANCE},
        "crossings":audit.crossings,"minimum_static_margin_m_capped_at_1":audit.static_gap,
        "minimum_leaf_margin_lower_bound_m":audit.leaf_gap,"minimum_jamb_margin_m":audit.jamb_gap,
        "collision_sources":audit.obstacles.count,"skipped_stock_props":audit.obstacles.skipped_props,
        "limits":["Feet centre support sampled on measured hard sidewalk/ramp or kit walk triangles. No continuous foot contact or animation proof.",
            "Continuous upright cylinder sweeps with 20 mm floor tolerance. Wall triangles use conservative vertical prisms. Neighboring buildings use full-height footprints.",
            "Door uses submitted unsigned angles, actual hinge and swing, with linear interpolation between frames. This does not prove an authorized door opening.",
            "Furniture and chairs use the installed starting poses. Stock street collision excludes live actors, traffic, missing assets and runtime overlays."]});
    serde_json::to_writer_pretty(File::create_new(dir.join("recheck.json"))?, &report)?;
    Ok(())
}

#[test]
fn sampled_floor_interpolates_height_and_rejects_wall_projections() {
    let tri = [[0., 1., 0.], [1., 1.5, 0.], [0., 1., 1.]];
    assert_eq!(height(tri, [0.5, 0.25]), Some(1.25));
    assert_eq!(height([tri[2], tri[1], tri[0]], [0.5, 0.25]), Some(1.25));
    assert_eq!(height(tri, [0.6, 0.6]), None);
    assert_eq!(
        height([[0.; 3], [0., 1., 0.], [1., 1., 0.]], [0.5, 0.]),
        None
    );
}

#[test]
fn a_swept_body_cannot_cross_a_leaf_between_clear_endpoint_samples() {
    let door = SolidBox {
        center: [0., 1., 0.],
        half: [0.5, 1., 0.025],
        yaw: std::f64::consts::FRAC_PI_2,
        support: false,
    };
    let ring = footprint(&door);
    assert_eq!(shape_gap([-1., 0.], [1., 0.], &ring), 0.);
    assert!((shape_gap([0.325, -1.], [0.325, 1.], &ring) - 0.3).abs() < 1e-9);
    assert_eq!(shape_gap([0., 0.], [0., 0.], &ring), 0.);
}
