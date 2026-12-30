//! A single measured pickup candidate. The sweep certifies the package,
//! not a hand pose, purchase, or change of ownership.
use super::{CookedModel, ID, LoadedModularPart, PartTransform, Supermarket, VenueLayout};
use anyhow::{Context, Result, ensure};
use eo_sim::venues::market::MarketFloor;
use glam::{DVec2, DVec3, Vec3};

const PRODUCT: &str = "oat-carton-original";
const ITEM: usize = 227;
const SLOT: u16 = 16;
const APPROACH: f64 = 0.26;
const LIFT: f64 = 0.020;
const PULL: f64 = 0.26;
const EPS: f64 = 0.0001;
const MARGIN: f64 = 0.003;
const REACH: f64 = 0.75;

#[derive(Clone, Debug)]
pub(super) struct Pickup {
    pub(super) slot: u16,
    pub(super) part: usize,
    pub(super) placement: usize,
    pub(super) object_id: u64,
    pub(super) mesh_vertices: usize,
    pub(super) mesh_indices: usize,
    /// Fingerprint of cooked positions and indices, not the original GLB hash.
    pub(super) geometry_sha256: String,
    pub(super) base: [f64; 3],
    /// Unit vectors along the placed mesh's X, Y and Z axes. The surveyed
    /// site is slightly skewed, so these are not an orthogonal rotation.
    pub(super) axes: [[f64; 3]; 3],
    pub(super) size_m: [f64; 3],
    pub(super) stand: [f64; 3],
    pub(super) shoulder: [f64; 3],
    pub(super) heading: f64,
    /// Reference at the middle of the folded ridge, not a grip certificate.
    pub(super) top: [f64; 3],
    pub(super) raised: [f64; 3],
    pub(super) withdrawn: [f64; 3],
    /// Conservative bounds in the market frame, lower then higher local Z.
    pub(super) side_gap_m: [f64; 2],
    pub(super) headroom_m: f64,
    pub(super) lip_m: f64,
    /// Sign of the authored top triangles. The physical deck is a
    /// two-sided solid even though its top is wound downward.
    pub(super) deck_winding_y: f64,
    pub(super) deck_thickness_m: f64,
}

pub(super) fn oat_pickup(shop: &Supermarket) -> Result<Pickup> {
    let site = &shop.layout;
    ensure!(
        site.building_id == ID
            && site.origin == shop.origin
            && site.across == shop.across
            && site.back == shop.back
            && site.floor_y == shop.floor
            && site.ceiling_y == shop.floor + shop.ceiling_h,
        "pickup frame differs from the loaded market"
    );
    measure(site, &shop.modular_parts)
}

#[derive(Clone, Copy)]
struct Bounds {
    lo: DVec3,
    hi: DVec3,
}

impl Bounds {
    fn of(points: impl Iterator<Item = DVec3>) -> Result<Self> {
        let mut lo = DVec3::splat(f64::INFINITY);
        let mut hi = DVec3::splat(f64::NEG_INFINITY);
        for p in points {
            ensure!(p.is_finite(), "nonfinite stock geometry");
            lo = lo.min(p);
            hi = hi.max(p);
        }
        ensure!(lo.is_finite(), "empty stock geometry");
        Ok(Self { lo, hi })
    }

    fn placed(self, transform: PartTransform) -> Result<Self> {
        Self::of(
            super::corners(self.lo.to_array(), self.hi.to_array())
                .into_iter()
                .map(|p| transform.local_point(p.map(|v| v as f32))),
        )
    }

    fn intersects(self, other: Self) -> bool {
        self.lo.cmple(other.hi).all() && other.lo.cmple(self.hi).all()
    }

    fn padded(self, margin: f64) -> Self {
        Self {
            lo: self.lo - DVec3::splat(margin),
            hi: self.hi + DVec3::splat(margin),
        }
    }
}

fn unique<'a>(
    parts: &'a [LoadedModularPart],
    name: &str,
) -> Result<(usize, &'a LoadedModularPart)> {
    let mut matches = parts.iter().enumerate().filter(|(_, p)| p.name == name);
    let part = matches.next().with_context(|| format!("missing {name}"))?;
    ensure!(matches.next().is_none(), "duplicate {name}");
    Ok(part)
}

fn mesh_bounds(model: &CookedModel) -> Result<Bounds> {
    ensure!(
        !model.indices.is_empty()
            && model.indices.len() % 3 == 0
            && model
                .indices
                .iter()
                .all(|&i| (i as usize) < model.positions.len()),
        "invalid modular mesh indices"
    );
    Bounds::of(
        model
            .indices
            .iter()
            .map(|&i| Vec3::from_array(model.positions[i as usize]).as_dvec3()),
    )
}

fn geometry_digest(model: &CookedModel) -> String {
    let mut bytes = Vec::with_capacity(16 + model.positions.len() * 12 + model.indices.len() * 4);
    bytes.extend_from_slice(&(model.positions.len() as u64).to_le_bytes());
    bytes.extend_from_slice(&(model.indices.len() as u64).to_le_bytes());
    for position in &model.positions {
        for axis in position {
            bytes.extend_from_slice(&axis.to_le_bytes());
        }
    }
    for index in &model.indices {
        bytes.extend_from_slice(&index.to_le_bytes());
    }
    eo_assets::glb::sha256_hex(&bytes)
}

/// A support triangle on the upper face of the actual shelf deck.
fn supports(tri: [DVec3; 3], point: DVec3) -> bool {
    let [a, b, c] = tri;
    let area = (b - a).cross(c - a).y;
    if tri.iter().any(|p| (p.y - point.y).abs() > EPS) || area.abs() <= EPS {
        return false;
    }
    [(a, b), (b, c), (c, a)]
        .iter()
        .all(|&(u, v)| area.signum() * (v - u).cross(point - u).y >= -EPS)
}

/// Sweep the full package envelope without sampling time. Its orientation
/// is fixed and each leg is axis aligned in the store frame. The exact
/// contact at the supporting deck is allowed only at the starting height.
fn shelf_clearance(
    shelf: &CookedModel,
    transform: PartTransform,
    stock: Bounds,
    pull: Bounds,
) -> Result<(f64, f64, f64, f64)> {
    let mut lip = 0.0_f64;
    let mut overhead = f64::INFINITY;
    let mut supported = [false; 4];
    let mut backed = [false; 4];
    let corners = [
        stock.lo,
        DVec3::new(stock.lo.x, stock.lo.y, stock.hi.z),
        DVec3::new(stock.hi.x, stock.lo.y, stock.lo.z),
        DVec3::new(stock.hi.x, stock.lo.y, stock.hi.z),
    ];
    let mut deck = None;
    let mut underside = None;
    for run in &shelf.parts {
        let material = shelf
            .materials
            .get(run.material as usize)
            .context("missing fixture material")?;
        let start = run.first_index as usize;
        let end = start
            .checked_add(run.index_count as usize)
            .context("invalid fixture run")?;
        let indices = shelf
            .indices
            .get(start..end)
            .context("bad fixture indices")?;
        ensure!(indices.len() % 3 == 0, "incomplete fixture triangle");
        for tri in indices.chunks_exact(3) {
            let points = [tri[0], tri[1], tri[2]]
                .map(|i| transform.local_point(shelf.positions[i as usize]));
            let b = Bounds::of(points.into_iter())?;
            if material.name == "bay-gondola-ivory-linen" {
                for (i, corner) in corners.iter().enumerate() {
                    supported[i] |= supports(points, *corner);
                }
                let center = (corners[0] + corners[3]) * 0.5;
                let winding = (points[1] - points[0])
                    .cross(points[2] - points[0])
                    .y
                    .signum();
                if supports(points, center) {
                    ensure!(
                        deck.is_none_or(|old| old == winding),
                        "inconsistent deck winding"
                    );
                    deck = Some(winding);
                }
                let thickness = stock.lo.y - points[0].y;
                if (0.005..=0.05).contains(&thickness)
                    && corners
                        .iter()
                        .any(|p| supports(points, p.with_y(points[0].y)))
                {
                    ensure!(
                        underside.is_none_or(|old: (f64, f64)| {
                            (old.0 - thickness).abs() < EPS && old.1 == winding
                        }),
                        "ambiguous deck underside"
                    );
                    underside = Some((thickness, winding));
                    for (i, corner) in corners.iter().enumerate() {
                        backed[i] |= supports(points, corner.with_y(points[0].y));
                    }
                }
            }
            if b.hi.z < pull.lo.z || b.lo.z > pull.hi.z || b.hi.x < pull.lo.x || b.lo.x > pull.hi.x
            {
                continue;
            }
            if b.lo.y > stock.hi.y {
                overhead = overhead.min(b.lo.y - stock.hi.y);
            } else if b.hi.y > stock.lo.y + EPS {
                ensure!(
                    b.hi.x + MARGIN < stock.lo.x,
                    "carton intersects shelf on lift"
                );
                lip = lip.max(b.hi.y - stock.lo.y);
            }
        }
    }
    let winding = deck.context("missing deck under carton center")?;
    let (thickness, lower_winding) = underside.context("missing deck underside")?;
    ensure!(
        winding == -lower_winding && supported.into_iter().chain(backed).all(|v| v),
        "carton base lacks deck support"
    );
    ensure!(lip > EPS && lip + MARGIN < LIFT, "lip obstructs withdrawal");
    ensure!(
        overhead.is_finite() && overhead > LIFT + MARGIN,
        "insufficient upper shelf clearance"
    );
    Ok((lip, overhead, winding, thickness))
}

fn measure(site: &VenueLayout, parts: &[LoadedModularPart]) -> Result<Pickup> {
    let (part, product) = unique(parts, PRODUCT)?;
    let (shelf_id, shelf) = unique(parts, "gondola-aisle")?;
    let placement = product.placements.get(ITEM).context("missing carton 227")?;
    ensure!(
        product.model.materials.len() == 1
            && product.model.materials[0].name == "carton-uv"
            && placement.scale == [1.; 3]
            && placement.yaw_deg.is_finite()
            && placement.pos.iter().all(|v| v.is_finite()),
        "unexpected oat carton or transform"
    );
    let placed = PartTransform::from_placement(placement);
    let local = mesh_bounds(&product.model)?;
    let stock = local.placed(placed)?;
    let size = local.hi - local.lo;
    ensure!(
        local.lo.y.abs() < EPS
            && (0.06..=0.09).contains(&size.x)
            && (0.20..=0.26).contains(&size.y)
            && (0.06..=0.09).contains(&size.z),
        "unexpected carton extent"
    );
    let ridge = Bounds::of(
        product
            .model
            .indices
            .iter()
            .map(|&i| Vec3::from_array(product.model.positions[i as usize]).as_dvec3())
            .filter(|p| (p.y - local.hi.y).abs() < EPS),
    )?;
    ensure!(
        ridge.hi.x - ridge.lo.x > 0.9 * size.x
            && (0.002..=0.008).contains(&(ridge.hi.z - ridge.lo.z)),
        "missing folded ridge"
    );
    let top_local = placed.local_point(((ridge.lo + ridge.hi) * 0.5).as_vec3().to_array());
    let retreat = -DVec3::X * PULL;
    let raised_local = top_local + DVec3::Y * LIFT;
    let pull = Bounds {
        lo: stock.lo + DVec3::Y * LIFT + retreat,
        hi: stock.hi + DVec3::Y * LIFT,
    };
    let sweep = Bounds {
        lo: pull.lo.with_y(stock.lo.y),
        hi: pull.hi,
    }
    .padded(MARGIN);

    // The fixture is a solid for pedestrians. For the package, inspect
    // its actual deck, rail and upper shelf rather than the enclosing box.
    let mut fixture = None;
    let mut side_gap = [f64::INFINITY; 2];
    for (id, other) in parts.iter().enumerate() {
        let bounds = mesh_bounds(&other.model)?;
        for (index, pose) in other.placements.iter().enumerate() {
            if id == part && index == ITEM {
                continue;
            }
            let transform = PartTransform::from_placement(pose);
            let b = bounds.placed(transform)?;
            if id == shelf_id && b.intersects(stock) {
                ensure!(
                    fixture.replace(transform).is_none(),
                    "ambiguous supporting shelf"
                );
                continue;
            }
            ensure!(
                !b.intersects(sweep),
                "blocked carton sweep by {} placement {index}",
                other.name
            );
            if id == part
                && b.lo.x < stock.hi.x
                && b.hi.x > stock.lo.x
                && (b.lo.y - stock.lo.y).abs() < EPS
            {
                if b.hi.z < stock.lo.z {
                    side_gap[0] = side_gap[0].min(stock.lo.z - b.hi.z);
                } else if b.lo.z > stock.hi.z {
                    side_gap[1] = side_gap[1].min(b.lo.z - stock.hi.z);
                }
            }
        }
    }
    ensure!(
        side_gap.iter().all(|&gap| (MARGIN..0.025).contains(&gap)),
        "missing or blocked adjacent cartons"
    );
    let (lip, headroom, deck_winding_y, deck_thickness_m) = shelf_clearance(
        &shelf.model,
        fixture.context("missing shelf")?,
        stock,
        pull.padded(MARGIN),
    )?;
    let mut containing = site.local_obstacles.iter().filter(|[lo, hi]| {
        Bounds {
            lo: DVec3::from_array(*lo),
            hi: DVec3::from_array(*hi),
        }
        .intersects(sweep)
    });
    let [lo, hi] = containing
        .next()
        .context("missing surveyed shelf footprint")?;
    ensure!(
        containing.next().is_none()
            && DVec3::from_array(*lo).cmple(stock.lo).all()
            && stock.hi.cmple(DVec3::from_array(*hi)).all()
            && stock.hi.x - PULL + MARGIN < lo[0],
        "withdrawal does not clear the cabinet"
    );
    let mark = site
        .shelf_slots
        .get(usize::from(SLOT) - 2)
        .context("missing aisle mark")?;
    ensure!(
        site.building_id == ID
            && site.shelf_slots.len() == 22
            && mark.id == "aisle4_a"
            && mark.facing.distance(site.across.normalize()) < EPS
            && (mark.pos.y - site.floor_y).abs() < EPS,
        "wrong aisle or facing"
    );
    let floor = MarketFloor::new(
        site.origin.to_array(),
        site.across.to_array(),
        site.back.to_array(),
        &site.local_obstacles,
        0.34,
    )
    .context("invalid market floor")?;
    let world = |p: DVec3| site.local_to_world(p.x, p.y, p.z);
    let (s, c) = (mark.facing.x, mark.facing.y);
    let heading = s.atan2(c);
    let stand = mark.pos + DVec3::new(s, 0., c) * APPROACH;
    ensure!(
        floor.clear([mark.pos.x, mark.pos.z], [stand.x, stand.z]),
        "blocked approach"
    );
    let shoulder = stand + DVec3::new(-0.18 * c, 1.37, 0.18 * s);
    let top = world(top_local);
    let raised = world(raised_local);
    let withdrawn = world(raised_local + retreat);
    let wrist = DVec3::new(0.061 * c - 0.065 * s, 0.032, -0.061 * s - 0.065 * c);
    for p in [top, raised, withdrawn] {
        ensure!(
            p.distance(shoulder) <= REACH && (p + wrist).distance(shoulder) <= REACH,
            "unreachable carton path"
        );
    }
    let base = world(placed.pos);
    let basis = [DVec3::X, DVec3::Y, DVec3::Z]
        .map(|axis| world(placed.local_point(axis.as_vec3().to_array())) - base);
    let axes = basis.map(|axis| axis.normalize().to_array());
    let size_m = [
        size.x * basis[0].length(),
        size.y * basis[1].length(),
        size.z * basis[2].length(),
    ];
    // The cap projects on the mesh's negative Z side. Keep the genuine
    // placement: this outward face must point back toward the shopper.
    ensure!(
        local.lo.z < -local.hi.z
            && DVec2::new(axes[2][0], axes[2][2]).dot(mark.facing) > 0.99
            && raised.y < site.ceiling_y,
        "carton front does not face the aisle"
    );
    Ok(Pickup {
        slot: SLOT,
        part,
        placement: ITEM,
        object_id: 0x6e00_0000_0000_0000 | (ID.parse::<u64>()? << 16) | ITEM as u64,
        mesh_vertices: product.model.positions.len(),
        mesh_indices: product.model.indices.len(),
        geometry_sha256: geometry_digest(&product.model),
        base: base.to_array(),
        axes,
        size_m,
        stand: stand.to_array(),
        shoulder: shoulder.to_array(),
        heading,
        top: top.to_array(),
        raised: raised.to_array(),
        withdrawn: withdrawn.to_array(),
        side_gap_m: side_gap,
        headroom_m: headroom,
        lip_m: lip,
        deck_winding_y,
        deck_thickness_m,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::Path;

    // Use the surveyed ring and an arbitrary known datum. Load the real
    // verified shop and all its stock without a city, renderer or game.
    fn loaded() -> Result<Supermarket> {
        let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
        let ring = vec![
            [1823.7, -988.],
            [1840.7, -971.],
            [1823.6, -954.2],
            [1806.6, -971.2],
        ];
        let building = eo_data::Building {
            id: format!("sf-building-{ID}"),
            source: eo_data::BuildingSource::Extract,
            height: 23.,
            points: ring.iter().flatten().map(|&p| f64::from(p)).collect(),
            ring,
            closed: false,
            tags: eo_data::BuildingTags {
                building: "yes".into(),
                amenity: "cafe".into(),
                name: String::new(),
                levels: None,
                height: Some(23.),
                area: Some(577.),
                trade_source: None,
                addr: "182 2nd Street".into(),
            },
        };
        Supermarket::load(
            &building,
            &|_, _| 10.,
            &root,
            &eo_assets::KitLibrary::load()?,
            &mut eo_render::authored::MaterialTable::new(),
        )
    }

    #[test]
    fn verified_oat_carton_227_fits_its_shelf_and_straight_withdrawal() -> Result<()> {
        let shop = loaded()?;
        let pickup = oat_pickup(&shop)?;
        assert_eq!(pickup.slot, 16);
        assert_eq!(pickup.placement, 227);
        assert_eq!(pickup.object_id, 0x6e00_04bb_3346_00e3);
        assert_eq!(shop.modular_parts[pickup.part].name, PRODUCT);
        assert_eq!((pickup.mesh_vertices, pickup.mesh_indices), (224, 798));
        assert_eq!(
            pickup.geometry_sha256,
            "f5acffdcea63599b44304ae0b3364f67bf9d05844591c1171d0fe7e79ad5bb11"
        );
        let local = |p: [f64; 3]| shop.layout.world_to_local(DVec3::from_array(p));
        assert!(local(pickup.base).distance(DVec3::new(13.3677, 1.27, 13.672)) < EPS);
        assert!(local(pickup.top).distance(DVec3::new(13.3677, 1.505, 13.672)) < EPS);
        assert!(local(pickup.raised).distance(local(pickup.top) + DVec3::Y * LIFT) < EPS);
        assert!(local(pickup.withdrawn).distance(local(pickup.raised) - DVec3::X * PULL) < EPS);
        assert!(local(pickup.stand).distance(DVec3::new(12.7603, 0., 13.5)) < EPS);
        assert!(
            (DVec3::from_array(pickup.shoulder).distance(DVec3::from_array(pickup.top)) - 0.62305)
                .abs()
                < 0.001
        );
        assert!((pickup.lip_m - 0.004).abs() < EPS);
        assert!((pickup.headroom_m - 0.071).abs() < EPS);
        assert_eq!(pickup.deck_winding_y, -1.);
        assert!((pickup.deck_thickness_m - 0.020).abs() < EPS);
        assert!((pickup.side_gap_m[0] - 0.009040).abs() < EPS);
        assert!((pickup.side_gap_m[1] - 0.010013).abs() < EPS);
        assert!(
            DVec3::from_array(pickup.size_m).distance(DVec3::new(0.072121, 0.235, 0.072396)) < EPS
        );
        assert_eq!(pickup.axes[1], DVec3::Y.to_array());
        assert!(
            DVec3::from_array(pickup.axes[0])
                .dot(DVec3::from_array(pickup.axes[2]))
                .abs()
                > 0.001
        );
        assert!((pickup.heading - shop.across.x.atan2(shop.across.y)).abs() < EPS);
        Ok(())
    }

    #[test]
    fn oat_pickup_rejects_wrong_item_blocked_corridor_and_missing_support() -> Result<()> {
        let mut shop = loaded()?;
        let (product, _) = unique(&shop.modular_parts, PRODUCT)?;
        let (shelf, _) = unique(&shop.modular_parts, "gondola-aisle")?;
        let original = shop.modular_parts[product].placements[ITEM].clone();
        shop.modular_parts[product].placements[ITEM].yaw_deg += 180.;
        assert!(oat_pickup(&shop).is_err());
        shop.modular_parts[product].placements[ITEM] = original.clone();
        shop.modular_parts[product].placements[ITEM].pos[1] += 0.01;
        assert!(oat_pickup(&shop).is_err());
        shop.modular_parts[product].placements[ITEM] = original.clone();
        let mut obstruction = original;
        obstruction.pos[0] -= 0.14;
        shop.modular_parts[product].placements.push(obstruction);
        assert!(oat_pickup(&shop).is_err());
        shop.modular_parts[product].placements.pop();
        let fixture = shop.modular_parts[shelf].placements.remove(9);
        assert!(oat_pickup(&shop).is_err());
        shop.modular_parts[shelf].placements.insert(9, fixture);
        shop.layout.shelf_slots[14].facing *= -1.;
        assert!(oat_pickup(&shop).is_err());
        shop.layout.shelf_slots[14].facing *= -1.;
        shop.layout
            .local_obstacles
            .push([[12.9, 0., 13.4], [13., 1.6, 13.6]]);
        assert!(oat_pickup(&shop).is_err());
        Ok(())
    }
}
