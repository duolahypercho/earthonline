//! The 7th & Harrison underpass dressing (`--underpass-dressing`, off by
//! default; `--no-underpass-dressing`): the space under the I-80 viaduct at
//! 7th Street and Harrison Street, SoMa, dressed from data, one hero site to
//! the bar before any rule goes citywide.
//!
//! First slice: the chain-link fences around the parking lots under the deck.
//! - Where: `data/underpass-7th-harrison.json` (scripts/world-data/
//!   build-underpass-site.py from the OSM snapshot; ODbL, see its NOTICE): the
//!   fence ways along the lots under the viaduct and the gates on them. A fence
//!   without OSM's `fence_type` is INFERRED chain link (its `evidence`).
//! - Sizes: the street-standards table, `chain-link-fence-cl6` (Caltrans 2026
//!   Standard Plan A85, Type CL-6: 6 ft fabric, line posts at 10 ft Max, 2.38 in
//!   line posts, 3.50 in gate posts, fabric 2 in Max over the ground, gates
//!   12 ft Max) and `chain-link-fabric` (2 in mesh, 9 gauge, 7 gauge tension
//!   wires; secondary).
//! - Gates: each OSM gate node opens the fence one A85 gate width (INFERRED:
//!   OSM has no width; the lots are open by day, so the leaves stand open and
//!   are not drawn yet) between two gate posts.
//! - Windscreen: black knitted screen tied on the chain link where the site
//!   file marks a segment (the southwest side of 7th Street, from 2025 street
//!   imagery), on the street's face, `WINDSCREEN_MARGIN_M` inside the fabric's
//!   top and bottom (INFERRED product sizes).
//! - Posts stand at the fence's ends, at its corners (a turn over
//!   `CORNER_TURN_DEG`) and at the gate posts; line posts split each run evenly
//!   at no more than the standard's spacing. The fabric is a chord between
//!   neighbouring posts, so a curve follows its posts.
//!
//! eo-app (`underpass.rs`) projects the fences onto the drawn plan, stands the
//! posts on the drawn ground and draws them in the off-street props block
//! (with the yard fences); eo-render (`props_lib2::chain_link_models`) builds
//! the posts and the fabric, whose mesh is the props shader's.

use anyhow::{Context, Result};
use eo_data::standards::CaStandards;
use serde::Deserialize;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, Ordering};

static ENABLED: AtomicBool = AtomicBool::new(false);

pub fn set_enabled(on: bool) {
    ENABLED.store(on, Ordering::Relaxed);
}

/// Whether the underpass is dressed (`--underpass-dressing`).
pub fn enabled() -> bool {
    ENABLED.load(Ordering::Relaxed)
}

/// The site file (scripts/world-data/build-underpass-site.py).
const SITE_JSON: &str = include_str!("../data/underpass-7th-harrison.json");

/// A post stands where the fence turns by more than this (degrees): a corner
/// post. Gentler bends (an OSM curve's nodes) are followed by line posts.
pub const CORNER_TURN_DEG: f64 = 20.0;

/// A fence's side, looking along its way: the fabric's face, a windscreen's street.
#[derive(Clone, Copy, Debug, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "lowercase")]
pub enum Side {
    Left,
    Right,
}

impl Side {
    /// +1 for the way's left (its +90 degrees on the plan), -1 for its right.
    pub fn sign(self) -> f64 {
        if self == Side::Left { 1.0 } else { -1.0 }
    }
}

/// A segment (points `segment`..`segment + 1`) hung with windscreen, and the side its street is on.
#[derive(Clone, Copy, Debug, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct Windscreen {
    pub segment: usize,
    pub street_side: Side,
}

/// One fence way of the site, (lat, lon) points in order.
#[derive(Clone, Debug, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct SiteFence {
    pub osm_way: u64,
    pub points: Vec<[f64; 2]>,
    pub evidence: String,
    /// The fabric's face: away from the lot the fence runs along (OSM geometry).
    pub outward: Side,
    /// The segments hung with black windscreen (`windscreen_evidence`).
    #[serde(default)]
    pub windscreen: Vec<Windscreen>,
    #[serde(default)]
    pub windscreen_evidence: Option<String>,
}

impl SiteFence {
    /// The windscreen on segment `seg`, if it has one.
    pub fn windscreen_on(&self, seg: usize) -> Option<Windscreen> {
        self.windscreen.iter().copied().find(|w| w.segment == seg)
    }
}

/// The windscreen's fabric stops this far inside the chain link's top and bottom
/// (m; INFERRED: the usual 5 ft 8 in screen on a 6 ft fence, 2 in each edge).
pub const WINDSCREEN_MARGIN_M: f64 = 0.0508;
/// The windscreen hangs this far off the chain link's face (m; INFERRED: tied on
/// with cable ties through its grommets, a loose finger's width).
pub const WINDSCREEN_GAP_M: f64 = 0.012;

/// One gate: an OSM gate node, vertex `vertex` of fence `fence_way`.
#[derive(Clone, Debug, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct SiteGate {
    pub osm_node: u64,
    pub fence_way: u64,
    pub vertex: usize,
}

#[derive(Clone, Debug, Deserialize)]
pub struct Site {
    pub fences: Vec<SiteFence>,
    pub gates: Vec<SiteGate>,
}

/// The site, parsed once.
pub fn site() -> Result<&'static Site> {
    static S: OnceLock<std::result::Result<Site, String>> = OnceLock::new();
    S.get_or_init(|| serde_json::from_str(SITE_JSON).map_err(|e| e.to_string())).as_ref().map_err(|e| anyhow::anyhow!("underpass-7th-harrison.json: {e}"))
}

/// A Type CL-6 chain-link fence, metres (the standards table).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ChainLink {
    /// Fabric height.
    pub fabric_height: f64,
    /// The most a line post may stand from the next.
    pub post_spacing_max: f64,
    /// Line (and end and corner) post outside diameter.
    pub line_post_od: f64,
    /// Gate post outside diameter.
    pub gate_post_od: f64,
    /// The fabric's bottom over the ground (the standard's maximum).
    pub clearance: f64,
    /// A gate's opening.
    pub gate_width: f64,
    /// Fabric mesh (between parallel wires).
    pub mesh: f64,
    /// Fabric wire diameter.
    pub wire: f64,
    /// The top and bottom tension wires' diameter.
    pub tension_wire: f64,
}

impl ChainLink {
    pub fn from_table(ca: &CaStandards) -> Result<Self> {
        let f = |k: &str| ca.metric_key("chain-link-fence-cl6", k);
        let m = |k: &str| ca.metric_key("chain-link-fabric", k);
        Ok(ChainLink {
            fabric_height: f("fabricHeight")?,
            post_spacing_max: f("postSpacingMax")?,
            line_post_od: f("linePostOd")?,
            gate_post_od: f("gatePostOd")?,
            clearance: f("fabricClearanceMax")?,
            gate_width: f("gateWidthMax")?,
            mesh: m("mesh")?,
            wire: m("wireDiameter")?,
            tension_wire: m("tensionWire")?,
        })
    }

    /// From the table built into the binary.
    pub fn bundled() -> Result<Self> {
        Self::from_table(&CaStandards::bundled().context("the street-standards table")?)
    }

    /// The fabric's top over the ground (where the top tension wire runs and the posts end).
    pub fn top(&self) -> f64 {
        self.clearance + self.fabric_height
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PostKind {
    /// A line, end or corner post (A85 sizes them alike).
    Line,
    /// A gate post.
    Gate,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Post {
    pub xz: [f64; 2],
    pub kind: PostKind,
}

/// The fabric between two neighbouring posts (their centres, drawn plan), on
/// segment `seg` of the fence (the one under its middle).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Panel {
    pub a: [f64; 2],
    pub b: [f64; 2],
    pub seg: usize,
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct Layout {
    pub posts: Vec<Post>,
    pub panels: Vec<Panel>,
}

/// Lay out one fence on the drawn plan: `pts` its points (x, z), `gates` the
/// vertices that carry a gate. Pure; eo-app stands it on the ground.
pub fn layout(pts: &[[f64; 2]], gates: &[usize], spec: &ChainLink) -> Layout {
    let mut out = Layout::default();
    if pts.len() < 2 {
        return out;
    }
    // arc length at each vertex
    let mut s = vec![0.0];
    for w in pts.windows(2) {
        s.push(s.last().unwrap() + (w[1][0] - w[0][0]).hypot(w[1][1] - w[0][1]));
    }
    let total = *s.last().unwrap();
    if total < 1e-6 {
        return out;
    }
    let at = |d: f64| -> [f64; 2] {
        let d = d.clamp(0.0, total);
        let k = s.partition_point(|&v| v <= d).clamp(1, pts.len() - 1);
        let (s0, s1) = (s[k - 1], s[k]);
        let t = if s1 > s0 { (d - s0) / (s1 - s0) } else { 0.0 };
        [pts[k - 1][0] + (pts[k][0] - pts[k - 1][0]) * t, pts[k - 1][1] + (pts[k][1] - pts[k - 1][1]) * t]
    };
    // the gates' openings along the fence
    let mut openings: Vec<(f64, f64)> = gates.iter().filter(|&&v| v < pts.len()).map(|&v| ((s[v] - spec.gate_width / 2.0).max(0.0), (s[v] + spec.gate_width / 2.0).min(total))).collect();
    openings.sort_by(|a, b| a.0.total_cmp(&b.0));
    let in_opening = |d: f64| openings.iter().any(|&(a, b)| d > a + 1e-6 && d < b - 1e-6);
    // the breaks: the ends, the corners and the openings' ends
    let mut breaks: Vec<(f64, PostKind)> = vec![(0.0, PostKind::Line), (total, PostKind::Line)];
    for v in 1..pts.len() - 1 {
        let (a, b, c) = (pts[v - 1], pts[v], pts[v + 1]);
        let (h0, h1) = ((b[1] - a[1]).atan2(b[0] - a[0]), (c[1] - b[1]).atan2(c[0] - b[0]));
        let mut turn = (h1 - h0).to_degrees().abs() % 360.0;
        if turn > 180.0 {
            turn = 360.0 - turn;
        }
        if turn > CORNER_TURN_DEG {
            breaks.push((s[v], PostKind::Line));
        }
    }
    for &(a, b) in &openings {
        breaks.push((a, PostKind::Gate));
        breaks.push((b, PostKind::Gate));
    }
    breaks.retain(|&(d, _)| !in_opening(d));
    breaks.sort_by(|a, b| a.0.total_cmp(&b.0).then((a.1 == PostKind::Line).cmp(&(b.1 == PostKind::Line))));
    breaks.dedup_by(|b, a| (b.0 - a.0).abs() < 0.05); // keeps the first (a gate post over a line post)
    // each run between breaks: evenly split, at most the standard's spacing
    for (k, &(d, kind)) in breaks.iter().enumerate() {
        out.posts.push(Post { xz: at(d), kind });
        let Some(&(next, _)) = breaks.get(k + 1) else { break };
        if in_opening((d + next) / 2.0) {
            continue; // a gate's opening: no fabric, no posts
        }
        // the run's chord length bounds each panel; split along the arc
        let n = ((next - d) / spec.post_spacing_max).ceil().max(1.0) as usize;
        let step = (next - d) / n as f64;
        let mut prev = at(d);
        for i in 1..=n {
            let p = at(d + step * i as f64);
            let seg = s.partition_point(|&v| v <= d + step * (i as f64 - 0.5)).clamp(1, pts.len() - 1) - 1;
            out.panels.push(Panel { a: prev, b: p, seg });
            if i < n {
                out.posts.push(Post { xz: p, kind: PostKind::Line });
            }
            prev = p;
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn spec() -> ChainLink {
        ChainLink::bundled().unwrap()
    }

    #[test]
    fn the_table_gives_a_type_cl6_fence() {
        let c = spec();
        assert!((c.fabric_height - 1.829).abs() < 1e-9 && (c.post_spacing_max - 3.048).abs() < 1e-9);
        assert!((c.line_post_od - 0.0605).abs() < 1e-9 && (c.gate_post_od - 0.0889).abs() < 1e-9);
        assert!((c.clearance - 0.051).abs() < 1e-9 && (c.gate_width - 3.658).abs() < 1e-9);
        assert!((c.mesh - 0.0508).abs() < 1e-9 && (c.wire - 0.00376).abs() < 1e-9 && (c.tension_wire - 0.0045).abs() < 1e-9);
        assert!((c.top() - 1.88).abs() < 1e-9);
    }

    #[test]
    fn the_site_has_fences_and_gates_on_them() {
        let s = site().unwrap();
        assert!(!s.fences.is_empty() && !s.gates.is_empty());
        for g in &s.gates {
            let f = s.fences.iter().find(|f| f.osm_way == g.fence_way).expect("a gate's fence is in the site");
            assert!(g.vertex < f.points.len());
        }
        // the 7th Street windscreen is on the site, with its evidence and on real segments
        assert!(s.fences.iter().any(|f| !f.windscreen.is_empty()));
        for f in &s.fences {
            assert!(f.windscreen.is_empty() || f.windscreen_evidence.is_some());
            assert!(f.windscreen.iter().all(|w| w.segment + 1 < f.points.len()));
            assert!(f.points.len() >= 2 && !f.evidence.is_empty());
            // every point is near the site (lat, lon)
            assert!(f.points.iter().all(|p| (p[0] - 37.7753).abs() < 0.003 && (p[1] + 122.4056).abs() < 0.004));
        }
    }

    #[test]
    fn posts_split_each_run_within_the_spacing() {
        let c = spec();
        let l = layout(&[[0.0, 0.0], [20.0, 0.0]], &[], &c);
        // 20 m at 3.048 m Max: 7 panels, 8 posts
        assert_eq!(l.panels.len(), 7);
        assert_eq!(l.posts.len(), 8);
        for p in &l.panels {
            let len = (p.b[0] - p.a[0]).hypot(p.b[1] - p.a[1]);
            assert!(len <= c.post_spacing_max + 1e-9 && len > 2.5);
        }
        assert!(l.posts.iter().all(|p| p.kind == PostKind::Line));
    }

    #[test]
    fn a_corner_gets_a_post_and_a_bend_does_not() {
        let c = spec();
        let corner = layout(&[[0.0, 0.0], [10.0, 0.0], [10.0, 10.0]], &[], &c);
        assert!(corner.posts.iter().any(|p| (p.xz[0] - 10.0).abs() < 1e-9 && p.xz[1].abs() < 1e-9));
        // each panel knows its segment: x < 10 the first, z > 0 the second
        for p in &corner.panels {
            let mid = [(p.a[0] + p.b[0]) / 2.0, (p.a[1] + p.b[1]) / 2.0];
            assert_eq!(p.seg, if mid[1] > 1e-9 { 1 } else { 0 }, "{mid:?}");
        }
        // a 10 degree bend in the middle of a 20 m run: no post forced there
        let a = 10f64.to_radians();
        let bend = layout(&[[0.0, 0.0], [10.0, 0.0], [10.0 + 10.0 * a.cos(), 10.0 * a.sin()]], &[], &c);
        assert_eq!(bend.posts.len(), 8);
    }

    #[test]
    fn a_gate_opens_the_fence_between_gate_posts() {
        let c = spec();
        let l = layout(&[[0.0, 0.0], [10.0, 0.0], [20.0, 0.0]], &[1], &c);
        let gates: Vec<_> = l.posts.iter().filter(|p| p.kind == PostKind::Gate).collect();
        assert_eq!(gates.len(), 2);
        let w = (gates[1].xz[0] - gates[0].xz[0]).abs();
        assert!((w - c.gate_width).abs() < 1e-9, "{w}");
        // no fabric crosses the opening, none stands in it
        for p in &l.panels {
            let mid = (p.a[0] + p.b[0]) / 2.0;
            assert!(!(10.0 - w / 2.0 + 1e-6..10.0 + w / 2.0 - 1e-6).contains(&mid));
        }
        assert!(l.posts.iter().all(|p| !(10.0 - w / 2.0 + 1e-6..10.0 + w / 2.0 - 1e-6).contains(&p.xz[0])));
        // fabric right up to each gate post
        let total: f64 = l.panels.iter().map(|p| (p.b[0] - p.a[0]).abs()).sum();
        assert!((total - (20.0 - w)).abs() < 1e-9);
    }
}
