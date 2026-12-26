//! Original clothed figures in metres. The same rings, bone weights and paint
//! slots feed the real-time models and the editable character export.
mod animate;
pub(crate) use animate::step_path;
pub(crate) mod atlas;
mod body;
mod build;
pub use build::Build;
mod hands;
mod head;
mod lower;
mod refine;
pub(crate) mod refit;
pub(crate) mod skin;
mod strands;
mod tops;

use crate::{
    AgentVertex,
    people::{Atlas, CookedTier},
};
use body::Body;
use glam::{Quat, Vec3};
use std::f32::consts::{PI, TAU};

#[derive(Clone, Copy, Debug)]
enum Paint {
    Solid(Vec3),
    Skin(f32),
    Hair(f32),
    Lock([u16; 2]),
    Top(f32),
    Bottom(f32),
    Shoes(f32),
}
impl Paint {
    fn slot(self) -> (&'static str, f32) {
        match self {
            Self::Solid(_) => ("Solid", 1.0),
            Self::Skin(v) => ("Skin", v),
            Self::Hair(v) => ("Hair", v),
            Self::Lock(_) => ("Hair", 1.),
            Self::Top(v) => ("Top", v),
            Self::Bottom(v) => ("Bottom", v),
            Self::Shoes(v) => ("Shoes", v),
        }
    }
    fn rgb(self, s: &Shape) -> Vec3 {
        let c = match self {
            Self::Solid(c) => c,
            Self::Skin(_) => s.skin,
            Self::Hair(_) | Self::Lock(_) => s.hair,
            _ => Vec3::splat(0.445),
        };
        (c * self.slot().1).clamp(Vec3::ZERO, Vec3::ONE)
    }
}
/// Clothing and proportions for the original generator, separate from character identity.
#[derive(Clone, Copy, Default, Debug, Eq, PartialEq)]
pub enum BodyStyle {
    #[default]
    Original,
    Fitted,
    Training,
    Sculpted,
    SculptedTraining,
    Closeup,
    CloseupTraining,
}

impl BodyStyle {
    pub fn with_sculpt(self, enabled: bool) -> Self {
        match (self, enabled) {
            (Self::Fitted, true) => Self::Sculpted,
            (Self::Training, true) => Self::SculptedTraining,
            (Self::Sculpted | Self::Closeup, false) => Self::Fitted,
            (Self::SculptedTraining | Self::CloseupTraining, false) => Self::Training,
            _ => self,
        }
    }

    pub fn with_closeup(self, enabled: bool) -> Self {
        match (self, enabled) {
            (Self::Sculpted, true) => Self::Closeup,
            (Self::SculptedTraining, true) => Self::CloseupTraining,
            (Self::Closeup, false) => Self::Sculpted,
            (Self::CloseupTraining, false) => Self::SculptedTraining,
            _ => self,
        }
    }

    pub(crate) fn closeup(self) -> bool {
        matches!(self, Self::Closeup | Self::CloseupTraining)
    }

    pub(crate) fn training(self) -> bool {
        matches!(
            self,
            Self::Training | Self::SculptedTraining | Self::CloseupTraining
        )
    }

    pub(crate) fn sculpt(self) -> bool {
        self.closeup() || matches!(self, Self::Sculpted | Self::SculptedTraining)
    }

    fn shape(self, index: usize, detail: usize) -> Shape {
        CharacterRecipe::same(index, crate::PortraitHair::Source).shape(self, detail)
    }
}

/// A selection from the original cast. The face supplies skin and hair pigment,
/// the body supplies proportions, and the outfit supplies the top, trousers
/// and shoes. Training styles override the outfit with the training uniform.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct CharacterRecipe {
    face: usize,
    body: usize,
    outfit: usize,
    hair: crate::PortraitHair,
}

impl CharacterRecipe {
    /// Cast indices are zero-based. Face and body must use the same bind group.
    pub fn new(
        face: usize,
        body: usize,
        outfit: usize,
        hair: crate::PortraitHair,
    ) -> anyhow::Result<Self> {
        anyhow::ensure!(
            face < CAST_SIZE && body < CAST_SIZE && outfit < CAST_SIZE,
            "character indices must be in 0..{CAST_SIZE}"
        );
        anyhow::ensure!(
            face % 2 == body % 2,
            "face and body use different bind groups"
        );
        Ok(Self {
            face,
            body,
            outfit,
            hair,
        })
    }

    pub(crate) fn same(index: usize, hair: crate::PortraitHair) -> Self {
        Self {
            face: index,
            body: index,
            outfit: index,
            hair,
        }
    }

    /// Recombine the fixed cast once per world seed. Keep the authored player
    /// slot and all bind groups. Each body and garment is used exactly once.
    pub fn cast(seed: u64, hair: crate::PortraitHair) -> [Self; CAST_SIZE] {
        let mut recipes = std::array::from_fn(|i| Self::same(i, hair));
        let mut state = seed;
        // Cycle each bind group and the garment rack independently. Picking
        // a strictly earlier slot keeps a resident out of its old pairing.
        for i in (2..CAST_SIZE).rev() {
            state = crate::human_dna::splitmix64(state);
            let j = 1 + (state % (i - 1) as u64) as usize;
            let tmp = recipes[i].outfit;
            recipes[i].outfit = recipes[j].outfit;
            recipes[j].outfit = tmp;
        }
        for i in (3..CAST_SIZE).rev() {
            state = crate::human_dna::splitmix64(state);
            let j = i - 2 * (1 + (state % ((i - 1) / 2) as u64) as usize);
            let tmp = recipes[i].body;
            recipes[i].body = recipes[j].body;
            recipes[j].body = tmp;
        }
        recipes
    }

    /// Authored charts store precise positions and triangle numbers for
    /// the original cut of the clothes and the original body.
    pub(crate) fn has_source_topology(self) -> bool {
        self.face == self.body && self.face == self.outfit
    }

    pub fn outfit(self) -> usize {
        self.outfit
    }

    pub fn hair(self) -> crate::PortraitHair {
        self.hair.resolve(self.face)
    }

    pub fn face(self) -> usize {
        self.face
    }

    pub fn body(self) -> usize {
        self.body
    }

    fn shape(self, style: BodyStyle, detail: usize) -> Shape {
        self.profile_shape(style, detail, None)
    }

    fn profile_shape(self, style: BodyStyle, detail: usize, build: Option<Build>) -> Shape {
        let mut shape = Shape::from_recipe(self, detail);
        shape.build = build;
        if style == BodyStyle::Original && build.is_none() {
            return shape;
        }
        let mut shape = shape.fitted();
        shape.training = style.training();
        shape.sculpt = style.sculpt();
        shape.closeup = style.closeup();
        shape
    }

    /// Cook the shared swatch atlas and the four tiers, nearest first.
    pub fn build(self, style: BodyStyle) -> (Atlas, [CookedTier; 4]) {
        self.cook(style, None)
    }

    /// Cook all levels at the rig's bind scale. Apply height once to the
    /// skinned instance using its measured sole-to-crown span.
    pub fn build_profile(self, style: BodyStyle, build: Build) -> anyhow::Result<(Atlas, [CookedTier; 4])> {
        Ok(self.cook(style, Some(build.checked()?)))
    }

    pub(crate) fn cook(self, style: BodyStyle, build: Option<Build>) -> (Atlas, [CookedTier; 4]) {
        let mut atlas = Atlas {
            res: 256,
            maps: std::array::from_fn(|_| vec![0; 256 * 256 * 4]),
            ..Atlas::default()
        };
        let portrait = self.profile_shape(style, 0, build);
        if style.closeup() {
            head::iris_tiles(&mut atlas, &portrait);
        }
        if self.hair.resolve(self.face) != crate::PortraitHair::Source {
            head::hair_tiles(&mut atlas, &portrait);
        }
        let mut palette = Swatches::new();
        let tiers = std::array::from_fn(|detail| {
            tier(&self.profile_shape(style, detail, build), &mut atlas, &mut palette)
        });
        (atlas, tiers)
    }

    /// Write the detailed authoring mesh and, for closeups, its appearance.
    pub fn export(self, path: &std::path::Path, style: BodyStyle) -> anyhow::Result<()> {
        self.export_source(path, style, None)
    }

    /// Write a checked profile in bind units. Its appearance sidecar carries
    /// the scale to apply once to the armature and its children.
    pub fn export_profile(
        self,
        path: &std::path::Path,
        style: BodyStyle,
        build: Build,
    ) -> anyhow::Result<()> {
        self.export_source(path, style, Some(build.checked()?))
    }

    fn export_source(
        self,
        path: &std::path::Path,
        style: BodyStyle,
        build: Option<Build>,
    ) -> anyhow::Result<()> {
        let mut shape = self.profile_shape(style, 0, build);
        shape.film = style.closeup();
        export_mesh(&shape, path)
    }
}

struct Shape {
    portrait_hair: crate::PortraitHair,
    closeup: bool,
    // The clear tear line needs a blended material. Only the authoring
    // export carries it. The opaque game tiers leave it out.
    film: bool,
    sculpt: bool,
    training: bool,
    body: Option<Body>,
    build: Option<Build>,
    body_index: usize,
    outfit: usize,
    index: usize,
    female: bool,
    detail: usize,
    chin: Vec3,
    head: usize,
    hip: Vec3,
    shoulder: Vec3,
    arms: [[Vec3; 3]; 2],
    arm_joints: [[usize; 3]; 2],
    spine: [usize; 3],
    skin: Vec3,
    hair: Vec3,
    waist: f32,
    chest: f32,
}
impl Shape {
    fn stubble(&self) -> bool {
        !self.female && self.index % 3 != 2
    }

    fn new(index: usize, detail: usize) -> Self {
        Self::from_recipe(
            CharacterRecipe::same(index, crate::PortraitHair::Source),
            detail,
        )
    }

    fn from_recipe(recipe: CharacterRecipe, detail: usize) -> Self {
        let index = recipe.face;
        let female = recipe.body % 2 == 1;
        let skin = [
            [0.757, 0.537, 0.424],
            [0.495, 0.285, 0.195],
            [0.91, 0.680, 0.505],
            [0.668, 0.377, 0.257],
            [0.345, 0.191, 0.138],
            [0.948, 0.762, 0.620],
            [0.76, 0.56, 0.43],
        ];
        let hair = [
            [0.151, 0.102, 0.105],
            [0.217, 0.139, 0.111],
            [0.445, 0.209, 0.119],
            [0.092, 0.075, 0.09],
            [0.66, 0.454, 0.265],
            [0.356, 0.227, 0.174],
            [0.479, 0.456, 0.438],
        ];
        let size = [0.0, -0.012, 0.026, -0.018, 0.011][recipe.body % 5];
        Self {
            portrait_hair: recipe.hair,
            training: false,
            closeup: false,
            film: false,
            sculpt: false,
            body: None,
            build: None,
            body_index: recipe.body,
            outfit: recipe.outfit,
            index,
            female,
            detail,
            chin: Vec3::new(0., 1.535, 0.020),
            head: 5,
            hip: Vec3::Y * 0.93,
            shoulder: Vec3::Y * 1.435,
            arms: [1., -1.].map(|k| {
                [
                    Vec3::new(k * 0.185, 1.435, 0.),
                    Vec3::new(k * 0.412, 1.25, -0.014),
                    Vec3::new(k * 0.603, 1.061, 0.028),
                ]
            }),
            arm_joints: [[10, 11, 12], [29, 30, 31]],
            spine: [0, 2, 3],
            skin: Vec3::from(skin[(index * 5 + index / 7) % 7]),
            hair: Vec3::from(hair[(index * 3 + index / 3) % 7]),
            waist: if female { 0.144 } else { 0.155 } + size,
            chest: if female { 0.168 } else { 0.183 } + size * 0.57,
        }
    }
}
type Weight = (usize, usize, f32);
struct Point {
    p: Vec3,
    w: Weight,
    paint: Paint,
    part: String,
}
#[derive(Default)]
struct Mesh {
    wrist_rings: [Vec<u32>; 2],
    points: Vec<Point>,
    indices: Vec<u32>,
    weight: Weight,
    part: String,
    detail: usize,
}
impl Mesh {
    fn part(&mut self, name: &str) {
        self.part = name.into();
    }
    fn joint(&mut self, j: usize) {
        self.weight = (j, j, 0.0);
    }
    fn point(&mut self, p: Vec3, paint: Paint) {
        self.points.push(Point {
            p,
            w: self.weight,
            paint,
            part: self.part.clone(),
        });
    }
    fn panel(&mut self, pts: [Vec3; 4], paint: Paint) {
        let i = self.points.len() as u32;
        for p in pts {
            self.point(p, paint);
        }
        self.indices.extend([i, i + 1, i + 2, i, i + 2, i + 3]);
    }
    fn profile(&mut self, origin: Vec3, rows: &[[f32; 5]], paint: Paint) {
        self.loft(origin, rows, &[], paint);
    }
    fn loft(&mut self, origin: Vec3, rows: &[[f32; 5]], weights: &[Weight], paint: Paint) {
        self.rings(
            origin,
            Quat::IDENTITY,
            rows,
            weights,
            paint,
            [24, 14, 9, 6][self.detail],
        );
    }
    fn rings(
        &mut self,
        origin: Vec3,
        rotation: Quat,
        rows: &[[f32; 5]],
        weights: &[Weight],
        paint: Paint,
        n: u32,
    ) {
        let saved = self.weight;
        let base = self.points.len() as u32;
        for (i, &[x, y, z, rx, rz]) in rows.iter().enumerate() {
            if let Some(&w) = weights.get(i) {
                self.weight = w;
            }
            for j in 0..n {
                let (sn, cs) = (TAU * j as f32 / n as f32).sin_cos();
                self.point(
                    origin + rotation * Vec3::new(x + rx * sn, y, z + rz * cs),
                    paint,
                );
                if i > 0 {
                    let a = base + (i as u32 - 1) * n + j;
                    let b = base + (i as u32 - 1) * n + (j + 1) % n;
                    self.indices.extend([a, b, a + n, b, b + n, a + n]);
                }
            }
        }
        // Trim bands sit on a continuous sleeve. Closing them with a disc
        // would pull the side normals across the whole band.
        if self.part == "coat" && rows.len() == 2 {
            self.weight = saved;
            return;
        }
        let top = base + (rows.len() as u32 - 1) * n;
        for j in 1..n - 1 {
            self.indices
                .extend([base, base + j + 1, base + j, top, top + j, top + j + 1]);
        }
        self.weight = saved;
    }
    fn oval(&mut self, p: Vec3, r: Vec3, paint: Paint) {
        self.ellipsoid(p, r, Quat::IDENTITY, paint);
    }
    fn ellipsoid(&mut self, p: Vec3, r: Vec3, rotation: Quat, paint: Paint) {
        let n = [14, 10, 7, 5][self.detail];
        let lat = n / 2 + 1;
        let rows: Vec<_> = (0..lat)
            .map(|i| {
                let (sn, cs) = (PI * ((i as f32 + 0.24) / (lat as f32 - 0.52) - 0.5)).sin_cos();
                [0., sn * r.y, 0., cs * r.x, cs * r.z]
            })
            .collect();
        self.rings(p, rotation, &rows, &[], paint, n);
    }
    fn tube(&mut self, a: Vec3, b: Vec3, r: f32, s: f32, paint: Paint) {
        if a.distance_squared(b) < 1e-12 {
            return;
        }
        self.rings(
            a,
            Quat::from_rotation_arc(Vec3::Y, (b - a).normalize()),
            &[[0., 0., 0., r, r], [0., a.distance(b), 0., s, s]],
            &[],
            paint,
            [12, 8, 6, 4][self.detail],
        );
    }
    fn sleeve(&mut self, a: Vec3, b: Vec3, rows: &[[f32; 2]], joints: [usize; 2], paint: Paint) {
        let rings: Vec<_> = rows
            .iter()
            .map(|&[t, r]| [0., a.distance(b) * t, 0., r, r])
            .collect();
        let weights: Vec<_> = rows
            .iter()
            .map(|&[t, _]| (joints[0], joints[1], ((t - 0.75) * 2.).clamp(0., 1.)))
            .collect();
        self.rings(
            a,
            Quat::from_rotation_arc(Vec3::Y, (b - a).normalize()),
            &rings,
            &weights,
            paint,
            [16, 10, 7, 5][self.detail],
        );
    }
    fn build(s: &Shape) -> Self {
        let mut m = Self {
            detail: s.detail,
            ..Default::default()
        };
        m.part("neck");
        if s.body.is_none() {
            m.loft(
                Vec3::ZERO,
                &[
                    [0., 1.38, 0., 0.087, 0.076],
                    [0., 1.464, 0., 0.062, 0.062],
                    [0., 1.54, 0.008, 0.054, 0.057],
                    [0., 1.605, 0.02, 0.059, 0.066],
                ],
                &[(3, 3, 0.), (3, 4, 0.55), (4, 5, 0.45), (5, 5, 0.)],
                Paint::Skin(0.95),
            );
        }
        m.part("coat");
        tops::build(&mut m, s);
        m.part("head");
        m.joint(s.head);
        head::build(&mut m, s);
        if s.closeup && s.detail == 0 {
            refine::features(&mut m);
            strands::seat_brows(&mut m);
            head::nasal_vaults(s, &mut m);
            strands::feather(&mut m, s);
        }
        m.legs(s);
        m.hands(s);
        for v in &mut m.points {
            let (x, y, z) = (v.p.x, v.p.y, v.p.z);
            match v.part.as_str() {
                "shoes" => {
                    let ankle = if x > 0. { 49 } else { 53 };
                    v.w = (ankle, ankle + 1, ((z - 0.163) / 0.04).clamp(0., 1.));
                }
                "coat" if y > 1.36 && x.abs() > 0.09 && v.w.0 <= 3 => {
                    let clavicle = if x > 0. { 9 } else { 28 };
                    v.w = (
                        3,
                        clavicle,
                        ((y - 1.36) / 0.09).min(1.) * ((x.abs() - 0.09) / 0.10).min(1.),
                    );
                }
                "coat" if v.w.0 == 0 && v.w.1 == 2 => {
                    let t = v.w.2 * 2.;
                    v.w = if t < 1. { (0, 1, t) } else { (1, 2, t - 1.) };
                }
                "iris.L" | "iris.limbus.L" => v.w = (7, 7, 0.),
                "iris.R" | "iris.limbus.R" => v.w = (8, 8, 0.),
                "lip.B" if s.closeup && s.detail == 0 => {
                    // A moving inner seal, a slower outer roll and fixed
                    // corners. This meets the jaw influence on the chin.
                    let u = x.abs() / head::mouth_radius(s);
                    let side = ((0.97 - u) / 0.55).clamp(0., 1.);
                    let roll = ((1.584 - y) / 0.010).clamp(0., 1.);
                    let smooth = |t: f32| t * t * (3. - 2. * t);
                    v.w = (5, 6, 0.9 * smooth(side) * (1. - 0.5 * smooth(roll)));
                }
                "lip.B" => v.w = (5, 6, 0.90),
                "head" if y < 1.592 && z > 0.045 => {
                    let angle = if s.body.is_some() {
                        ((z - 0.045) / 0.042).min(1.)
                    } else {
                        1.
                    };
                    let mut jaw = angle * ((1.592 - y) / 0.05).min(0.91);
                    if s.closeup && s.detail == 0 {
                        let lateral =
                            ((head::mouth_radius(s) + 0.0108 - x.abs()) / 0.0108).clamp(0., 1.);
                        let upper = ((y - 1.578) / 0.008).clamp(0., 1.);
                        let smooth = |t: f32| t * t * (3. - 2. * t);
                        jaw *= 1. - smooth(lateral) * smooth(upper);
                    }
                    v.w = (5, 6, jaw);
                }
                _ => {}
            }
        }
        m
    }
}

impl Mesh {
    // One joined trouser shell. Below the inseam each row wraps one thigh.
    // Above it the row opens into half the waistband and shares the centre
    // front and back vertices with the other leg.
    fn trousers(&mut self, s: &Shape, hip: f32, waist: f32, cuff: f32) {
        let n = [40, 24, 14, 8][s.detail];
        let fit = s.waist - 0.155;
        let width = if s.outfit % 4 == 1 { 0.058 } else { 0.062 } + fit * 0.20;
        let thigh = (hip * 0.48).min(0.096);
        let mut rows = vec![
            (cuff, 0.116, width.max(0.061), 0.071, 0.001),
            (cuff + 0.012, 0.116, width.max(0.061), 0.071, 0.001),
            (cuff + 0.033, 0.116, width.max(0.059), 0.068, 0.001),
            (0.23, 0.116, width - 0.003, 0.064, -0.002),
            (0.32, 0.115, width + 0.002, 0.074, -0.004),
            (0.38, 0.113, width + 0.004, 0.076, 0.001),
            (0.455, 0.110, width - 0.001, 0.068, 0.014),
            (0.509, 0.109, width + 0.001, 0.069, 0.021),
            (0.57, 0.106, width + 0.004, 0.075, 0.017),
            (0.66, 0.103, thigh * 0.89, 0.091, 0.010),
            (0.732, 0.100, thigh, 0.101, 0.005),
            (0.776, 0.098, 0.092 + fit * 0.17, 0.104, 0.001),
            (0.81, 0.094, 0.094, 0.106, -0.002),
            (0.838, 0.094, 0.094, 0.110, -0.006),
            (0.875, 0.095, 0.095, 0.118, -0.009),
            (0.927, hip * 0.5, hip * 0.5, 0.123, -0.009),
            (0.983, waist * 0.53, waist * 0.53, 0.114, -0.004),
            (1.035, waist * 0.5, waist * 0.5, 0.106, 0.),
            (1.066, waist * 0.48, waist * 0.48, 0.101, 0.),
        ];
        if s.detail < 2 {
            let mut fine = vec![];
            for span in rows.windows(2) {
                let [(y, x, r, d, z), (y1, x1, r1, d1, z1)] = [span[0], span[1]];
                let steps = ((y1 - y) / if s.detail == 0 { 0.009 } else { 0.033 }).ceil() as usize;
                for i in 0..steps {
                    let t = i as f32 / steps as f32;
                    fine.push((
                        y + (y1 - y) * t,
                        x + (x1 - x) * t,
                        r + (r1 - r) * t,
                        d + (d1 - d) * t,
                        z + (z1 - z) * t,
                    ));
                }
            }
            fine.push(*rows.last().unwrap());
            rows = fine;
        }
        let mut seam = vec![[0; 2]; rows.len()];
        for (sign, j) in [(1., 47), (-1., 51)] {
            let mut prev = vec![0; n + 1];
            let mut outseam = Vec::new();
            for (row, &(y, x, r, d, z)) in rows.iter().enumerate() {
                let mut current = vec![0; n + 1];
                let joined = y >= 0.81;
                for i in 0..=n {
                    if i == n && y <= 0.81 {
                        current[i] = current[0];
                        continue;
                    }
                    if joined && sign < 0. && (i == 0 || i == n) {
                        current[i] = seam[row][usize::from(i == n)];
                        continue;
                    }
                    let u = i as f32 / n as f32;
                    let (sn, cs) = (u * TAU - PI * 0.5).sin_cos();
                    let open = ((y - 0.81) / 0.117).clamp(0., 1.).sqrt();
                    let (sn1, cs1) = (u * PI).sin_cos();
                    let mut dx = (x + r * sn) * (1. - open) + 2. * r * sn1 * open;
                    let mut dz = d * (cs * (1. - open) + cs1 * open);
                    if s.detail <= 1 {
                        // Compression lies behind the knee. A separate break
                        // rests on the vamp and a small fan pulls at the fly.
                        let crease =
                            |u: f32| 0.63 * (-((u - 1.5) * 0.76).powi(2)).exp() - (-u * u).exp();
                        let front = (cs * 0.65 + 0.55).clamp(0., 1.);
                        let knee = y - 0.493 + 0.008 * sign;
                        let ankle = y - cuff - 0.061 + 0.006 * sign;
                        let bunch = (1.0 - front)
                            * (0.0048 * crease((knee + 0.036 * sn) / 0.013)
                                + 0.003 * crease((knee + 0.052 - 0.023 * sn) / 0.014));
                        let break_fold = front
                            * (0.0053 * crease((ankle + 0.024 * sn * sign) / 0.012)
                                + 0.0025 * crease((ankle - 0.056 - 0.029 * sn) / 0.016));
                        let lap = front
                            * (1. - sn.abs().powi(3))
                            * (0.0038 * crease((y - 0.797 - 0.043 * sn) / 0.012)
                                + 0.0028 * crease((y - 0.839 - 0.018 * sn) / 0.018));
                        let fold =
                            (bunch + break_fold + lap) * (1. - open) * (dx * 25.).clamp(0., 1.);
                        dx += sn * fold;
                        dz += cs * fold;
                    }
                    self.weight = if y > 0.74 {
                        (
                            j,
                            0,
                            1. - ((0.939 - y) * 6.1).clamp(0., 1.) * (dx * 19.).clamp(0., 1.),
                        )
                    } else {
                        (j + 1, j, ((y - 0.45) * 8.2).clamp(0., 1.))
                    };
                    let id = self.points.len() as u32;
                    if joined && (i == 0 || i == n) {
                        seam[row][usize::from(i == n)] = id;
                    }
                    current[i] = id;
                    self.point(Vec3::new(sign * dx, y, z + dz), Paint::Bottom(1.0));
                }
                if row != 0 {
                    for i in 0..n {
                        let (a, b, c, d) = (prev[i], prev[i + 1], current[i], current[i + 1]);
                        if sign > 0. {
                            self.indices.extend([a, b, c, b, d, c]);
                        } else {
                            self.indices.extend([a, c, b, b, c, d]);
                        }
                    }
                }
                if s.detail == 0 {
                    outseam.push(current[n / 2]);
                }
                prev = current;
            }
            // A folded outer seam. Copy the shell weights and the actual
            // deformed positions so the narrow piping bends with each leg.
            let start = self.points.len() as u32;
            for (row, id) in outseam.into_iter().enumerate() {
                let sample = &self.points[id as usize];
                let center = sample.p;
                self.weight = sample.w;
                for (raise, offset) in [(0.0004, 0.003), (0.0018, 0.), (0.0004, -0.003)] {
                    self.point(
                        center + Vec3::new(raise * sign, 0., offset * sign),
                        Paint::Bottom(0.83),
                    );
                }
                if row > 0 {
                    for i in 0..2 {
                        let a = start + (row as u32 - 1) * 3 + i;
                        self.indices.extend([a, a + 1, a + 3, a + 1, a + 4, a + 3]);
                    }
                }
            }
            if s.detail == 0 && sign > 0. {
                let mut prev = None;
                for (row, &(y, ..)) in rows.iter().enumerate() {
                    if !(0.875..=1.035).contains(&y) {
                        continue;
                    }
                    let id = seam[row][0] as usize;
                    let origin = self.points[id].p;
                    let offset = 0.018 * ((y - 0.875) / 0.032).clamp(0.0, 1.0).sqrt();
                    self.weight = self.points[id].w;
                    let a = self.points.len() as u32;
                    for x in [-0.0008, 0.0008] {
                        self.point(
                            origin + Vec3::new(offset + x, 0., 0.0007),
                            Paint::Bottom(0.72),
                        );
                    }
                    if let Some(b) = prev {
                        self.indices.extend([b, b + 1, a, b + 1, a + 1, a]);
                    }
                    prev = Some(a);
                }
            }
        }
    }
    fn legs(&mut self, s: &Shape) {
        let shoe = Paint::Shoes;
        let belt = Paint::Solid(Vec3::new(0.145, 0.098, 0.084));
        let w = s.waist + 0.006;
        let hip = s.hip_width();
        self.part("trousers");
        self.joint(0);
        let boot = s.outfit % 3 == 2;
        let cuff = if s.training {
            0.095
        } else if boot {
            0.158
        } else {
            0.125
        };
        if s.body.is_some() {
            lower::trousers(self, s, hip, w, cuff);
        } else {
            self.trousers(s, hip, w, cuff);
        }
        self.joint(0);
        if !s.training && s.detail < 2 {
            let depth = s.build.map_or(0.107, |_| s.waist_depth() + 0.002);
            self.profile(
                Vec3::ZERO,
                &[
                    [0., 1.007, 0., w + 0.003, depth],
                    [0., 1.041, 0., w + 0.003, depth],
                ],
                belt,
            );
            self.oval(
                Vec3::new(0., 1.024, depth),
                Vec3::new(0.025, 0.016, 0.005),
                Paint::Solid(Vec3::splat(0.62)),
            );
        }
        for (sign, j) in [(1., 47), (-1., 51)] {
            if let Some(body) = s.body {
                self.part("shoes");
                self.joint(j + 2);
                body.shoe(self, s, sign, boot, cuff);
                continue;
            }
            let origin = Vec3::new(sign * 0.11, 0., 0.);
            self.part("shoes");
            self.joint(j + 2);
            let sole = Paint::Solid(if boot {
                Vec3::splat(0.10)
            } else {
                Vec3::new(0.88, 0.853, 0.765)
            });
            let at = origin + Vec3::X * sign * 0.006;
            self.profile(
                at,
                &[
                    [0., 0.002, 0.069, 0.058, 0.139],
                    [0., 0.010, 0.07, 0.063, 0.146],
                    [0., 0.034, 0.07, 0.064, 0.146],
                    [0., 0.038, 0.07, 0.062, 0.144],
                ],
                sole,
            );
            self.profile(
                at,
                &[
                    [0., 0.035, 0.07, 0.062, 0.144],
                    [0., 0.062, 0.067, 0.062, 0.138],
                    [0., 0.077, 0.055, 0.059, 0.123],
                    [0., 0.093, 0.03, 0.057, 0.099],
                    [0., 0.128, 0., 0.056, 0.065],
                    [0., cuff + 0.04, 0., 0.052, 0.058],
                ],
                shoe(1.0),
            );
            if s.detail < 2 {
                for i in 0..4 {
                    let f = i as f32;
                    let p = at + Vec3::new(0., 0.083 + f * 0.009, 0.155 - f * 0.017);
                    self.tube(
                        p - Vec3::X * 0.029,
                        p + Vec3::X * 0.029,
                        0.0034,
                        0.0034,
                        sole,
                    );
                }
                self.tube(
                    at + Vec3::new(sign * 0.061, 0.048, 0.109),
                    at + Vec3::new(sign * 0.055, 0.083, 0.035),
                    0.008,
                    0.011,
                    sole,
                );
            }
            self.part("trousers");
        }
    }
}
impl Mesh {
    fn hands(&mut self, s: &Shape) {
        if s.body.is_some() && s.detail < 2 {
            return hands::build(self, s);
        }
        for i in 0..2 {
            let k = [1., -1.][i];
            let hand = s.arm_joints[i][2];
            self.part("hands");
            self.joint(hand);
            let wrist = s.arms[i][2];
            let d = Vec3::new(0.68 * k, -0.733212, 0.);
            let n = Vec3::new(-0.733212 * k, -0.68, 0.);
            let p = |l: f32, v: f32, z: f32| wrist + (d * l + n * v + Vec3::Z * z) * 0.001;
            let skin = Paint::Skin(1.);
            let rot = Quat::from_rotation_arc(Vec3::Y, d.normalize());
            if s.detail >= 2 {
                self.ellipsoid(p(45., 0., 0.), Vec3::new(0.021, 0.064, 0.042), rot, skin);
                self.ellipsoid(p(119., 5., 1.), Vec3::new(0.016, 0.059, 0.041), rot, skin);
                continue;
            }
            // The palm broadens across the metacarpals and flattens at
            // the finger roots. The thenar pad is on the thumb side.
            let palm = [
                [0., -17., 0., 19., 29.],
                [0., 0., 0., 18., 28.],
                [1., 16., 2., 17.5, 29.],
                [2., 34., 4., 18.5, 34.],
                [1., 53., 3., 17., 39.],
                [0., 68., 1., 15., 42.],
                [0., 81., 2., 13., 41.],
                [0., 90., 6., 11., 36.],
                [0., 96., 13., 8., 23.],
                [0., 99., 13., 5., 15.],
            ]
            .map(|[v, y, z, w, r]| [k * v * 0.001, y * 0.001, z * 0.001, w * 0.001, r * 0.001]);
            self.rings(
                wrist,
                rot,
                &palm,
                &[],
                skin,
                if s.detail == 0 { 24 } else { 12 },
            );
            self.ellipsoid(p(38., 7., 17.), Vec3::new(0.013, 0.031, 0.019), rot, skin);
            for f in 0..5 {
                let mut a = [Vec3::ZERO; 4];
                if f == 0 {
                    a = [
                        p(24., 5., 21.),
                        p(43., 11., 43.),
                        p(63., 18., 57.),
                        p(82., 24., 62.),
                    ];
                } else {
                    let mut l = [91., 96., 92., 82.][f - 1];
                    for j in 0..4 {
                        a[j] = p(
                            l,
                            [0., 3., 10., 19.][j],
                            [31., 10., -11., -30.][f - 1] + j as f32 * (2. - f as f32),
                        );
                        if j != 3 {
                            l += [
                                [38., 23., 18.],
                                [43., 25., 19.],
                                [40., 24., 18.],
                                [30., 19., 16.],
                            ][f - 1][j];
                        }
                    }
                }
                let radius = [0.0113, 0.0091, 0.0095, 0.0089, 0.0078][f];
                let joint = hand + 1 + 3 * f;
                // One continuous loft per digit. The three hinge bands
                // share adjacent bone weights instead of rigid end caps.
                let rows = [
                    (-0.42, 1.08),
                    (-0.15, 1.10),
                    (0., 1.07),
                    (0.16, 1.0),
                    (0.55, 0.91),
                    (0.81, 0.89),
                    (0.98, 0.94),
                    (1.13, 0.91),
                    (1.38, 0.85),
                    (1.74, 0.80),
                    (1.96, 0.84),
                    (2.13, 0.81),
                    (2.30, 0.78),
                    (2.55, 0.77),
                    (2.72, 0.72),
                    (2.88, 0.58),
                    (2.97, 0.32),
                    (3., 0.12),
                ];
                let frame = |t: f32| {
                    let j = (t.max(0.) as usize).min(2);
                    let along = t - j as f32;
                    let base = a[j].lerp(a[j + 1], along);
                    let tangent = |i: usize| (a[i + 1] - a[i]).normalize();
                    let mut axis = tangent(j);
                    if j > 0 && along < 0.25 {
                        axis = axis.lerp(tangent(j - 1), 0.5 - along * 2.);
                    } else if j < 2 && along > 0.75 {
                        axis = axis.lerp(tangent(j + 1), along * 2. - 1.5);
                    }
                    let dir = axis.normalize();
                    let side = (n - dir * dir.dot(n)).normalize();
                    (base, side, side.cross(dir) * k)
                };
                let segments = if s.detail == 0 { 12 } else { 7 };
                let base = self.points.len() as u32;
                for (row, (t, r)) in rows.into_iter().enumerate() {
                    let (center, pad, lateral) = frame(t);
                    let blend = (t + 0.5).clamp(0., 2.) as usize;
                    let weight = ((t - blend as f32) / 0.36 + 0.5).clamp(0., 1.);
                    // A knuckle blends with the palm. The preceding index
                    // belongs to the tip of a different digit for fingers 2–5.
                    let parent = if blend == 0 { hand } else { joint + blend - 1 };
                    self.weight = (parent, joint + blend, weight);
                    for j in 0..segments {
                        let (sn, cs) = (TAU * j as f32 / segments as f32).sin_cos();
                        let bulb = if t > 2. && sn * k > 0. { 1.13 } else { 1.0 };
                        self.point(
                            center + radius * r * (pad * (k * sn * bulb) + lateral * cs),
                            skin,
                        );
                        if row > 0 {
                            let first = base + (row as u32 - 1) * segments;
                            let u = first + j;
                            let v = first + (j + 1) % segments;
                            self.indices.extend([
                                u,
                                v,
                                u + segments,
                                v,
                                v + segments,
                                u + segments,
                            ]);
                        }
                    }
                }
                let tip = base + (rows.len() as u32 - 1) * segments;
                for j in 1..segments - 1 {
                    self.indices.extend([tip, tip + j, tip + j + 1]);
                }
                if s.detail == 0 {
                    // Convex nail plate along the dorsal face of the tip.
                    self.joint(joint + 2);
                    let start = self.points.len() as u32;
                    for (j, (t, r, span)) in [
                        (2.28, 0.81, 0.35),
                        (2.36, 0.81, 0.57),
                        (2.6, 0.80, 0.61),
                        (2.76, 0.72, 0.59),
                        (2.84, 0.67, 0.48),
                    ]
                    .into_iter()
                    .enumerate()
                    {
                        let (center, pad, lateral) = frame(t);
                        for step in 0..=6 {
                            let (sin, cos) = ((step as f32 / 3. - 1.) * span).sin_cos();
                            self.point(
                                center + (lateral * sin * k - pad * cos) * radius * r,
                                Paint::Skin(1.08),
                            );
                            if j > 0 && step < 6 {
                                let a = start + ((j as u32 - 1) * 7) + step;
                                self.indices.extend([a, a + 1, a + 7, a + 1, a + 8, a + 7]);
                            }
                        }
                    }
                }
            }
        }
    }
}

/// Geometry and skinning groups, before the game's vertex packing. This export
/// is the sole geometric input to the Blender authoring script.
pub fn export(index: usize, path: &std::path::Path, style: BodyStyle) -> anyhow::Result<()> {
    CharacterRecipe::same(index, crate::PortraitHair::Source).export(path, style)
}

fn export_mesh(s: &Shape, path: &std::path::Path) -> anyhow::Result<()> {
    let m = Mesh::build(s);
    // The clear tear line exists only in this export. Keep its triangles
    // last. Every other triangle then has the same number as in the game
    // mesh, so an authored skin map still binds.
    let film = |t: &&[u32]| m.points[t[0] as usize].part.contains(".wet.tear.");
    let triangles = || m.indices.chunks_exact(3);
    let indices: Vec<u32> = triangles()
        .filter(|t| !film(t))
        .chain(triangles().filter(film))
        .flatten()
        .copied()
        .collect();
    let vertices: Vec<_> = m
        .points
        .iter()
        .map(|v| {
            let (slot, gain) = v.paint.slot();
            (
                v.p.to_array(),
                v.w,
                &v.part,
                slot,
                gain,
                v.paint.rgb(s).to_array(),
            )
        })
        .collect();
    use std::io::Write;
    let mut file = std::io::BufWriter::new(std::fs::File::create(path)?);
    serde_json::to_writer(&mut file, &(vertices, &indices))?;
    file.flush()?;
    // A plain re-export over a profiled character must retire the previous
    // dimensions. Keep the sidecar optional on a new plain export.
    let palette = path.with_extension("appearance.json");
    if s.closeup || s.build.is_some() || palette.is_file() {
        // Keep the two-array mesh format consumable by older tools. The
        // optional palette must belong to these exact positions and weights.
        use sha2::{Digest, Sha256};
        let mut appearance = serde_json::json!({
            "source_sha256": Sha256::digest(std::fs::read(path)?).iter().map(|b| format!("{b:02x}")).collect::<String>(),
            "index": s.index,
            "skin": s.skin.to_array(),
            "hair": s.hair.to_array(),
            "iris": head::iris_color(s).to_array(),
            "stubble": s.stubble(),
        });
        if let Some(build) = s.build {
            // Hair changes the silhouette, never the person's stature.
            let mut crown = f32::NEG_INFINITY;
            let mut sole = f32::INFINITY;
            for v in &m.points {
                if v.part == "head" && matches!(v.paint, Paint::Skin(_)) {
                    crown = crown.max(v.p.y);
                }
                if v.part == "shoes" {
                    sole = sole.min(v.p.y);
                }
            }
            let bind_height_m = crown - sole;
            anyhow::ensure!(
                bind_height_m.is_finite() && bind_height_m > 0.,
                "missing skin crown or shoe sole"
            );
            appearance["build"] = serde_json::json!(build);
            appearance["bind_height_m"] = serde_json::json!(bind_height_m);
            appearance["object_scale"] = serde_json::json!(build.height_m / bind_height_m);
        }
        let style = s.portrait_hair.resolve(s.index);
        if style != crate::PortraitHair::Source {
            // The actor sheets can split a tail at the bend or sample only
            // part of a bun roll. Export each full root-to-tip grid once.
            let cut = crate::portrait_hair::build(style, s.index, s.detail, false);
            let mut sheets = Vec::new();
            let mut base = 0;
            while base < cut.vertices.len() {
                let vertices = &cut.vertices[base..];
                let across = vertices
                    .iter()
                    .position(|v| v.uv.x == 1.)
                    .ok_or_else(|| anyhow::anyhow!("Missing portrait hair edge"))?;
                let along = vertices
                    .iter()
                    .step_by(across + 1)
                    .position(|v| v.uv.y == 1.)
                    .ok_or_else(|| anyhow::anyhow!("Missing portrait hair tip"))?;
                sheets.push([base, across, along]);
                base += (across + 1) * (along + 1);
            }
            appearance["hair_sheets"] = serde_json::json!(sheets);
        }
        std::fs::write(palette, serde_json::to_vec(&appearance)?)?;
    }
    Ok(())
}

pub const CAST_SIZE: usize = 24;

/// The generated atlas replaces base colour, alpha, metal and roughness.
/// Reuse those material channels for the fitted orbital and oral dimensions
/// in metres, lid height scale, nasal width scale and clean-shaven mask.
pub(crate) fn portrait_material(
    recipe: CharacterRecipe,
    style: BodyStyle,
    build: Option<Build>,
    layer: i32,
    complexion: f32,
    offset: f32,
) -> crate::AgentMaterial {
    let index = recipe.face();
    let mut material = crate::AgentMaterial {
        base: [1.; 4],
        params: [1., 0., 0., if index == 0 { complexion } else { 0. }],
        layer,
        flags: crate::M_ATLAS,
        ..Default::default()
    };
    if style.closeup() {
        let shape = recipe.profile_shape(style, 0, build);
        let [center, span, _] = head::eye_metrics(&shape);
        material.base = [
            center,
            span,
            head::mouth_radius(&shape),
            head::lid_height(&shape),
        ];
        material.params = [
            head::nasal_width(&shape),
            if shape.stubble() { 0. } else { 1. },
            offset,
            complexion,
        ];
    }
    material
}

type Swatches = std::collections::HashMap<(usize, usize, [u8; 3], u8), [u16; 2]>;
fn tier(s: &Shape, atlas: &mut Atlas, palette: &mut Swatches) -> CookedTier {
    let mut m = Mesh::build(s);
    let mut normals = vec![Vec3::ZERO; m.points.len()];
    // The atlas stores point samples. Triangles must never interpolate between
    // swatches. Average the vertex shading of each connected patch at cook time.
    let mut groups: Vec<_> = (0..m.points.len()).collect();
    fn root(groups: &mut [usize], mut i: usize) -> usize {
        while groups[i] != i {
            groups[i] = groups[groups[i]];
            i = groups[i];
        }
        i
    }
    for t in m.indices.chunks_exact(3) {
        let [a, b, c] = [t[0], t[1], t[2]].map(|i| i as usize);
        let parent = root(&mut groups, a);
        for i in [b, c] {
            // Welded vermilion edges carry distinct pigment and roughness
            // from the cheek. Keep their swatch averages independent.
            if s.closeup && s.detail == 0 {
                let (part, other) = (&m.points[a].part, &m.points[i].part);
                if part != other && (part.starts_with("lip.") || other.starts_with("lip.")) {
                    continue;
                }
            }
            let child = root(&mut groups, i);
            groups[child] = parent;
        }
        let cross = (m.points[b].p - m.points[a].p).cross(m.points[c].p - m.points[a].p);
        for i in [a, b, c] {
            normals[i] += cross.normalize_or_zero();
        }
    }
    // Average the illumination normals across neighbouring skin samples.
    // Follow the continuous skin across the sculpted jaw and throat.
    // Filtering only the upper half of that join leaves a lighting seam.
    if s.detail < 2 {
        let skin: Vec<_> = m
            .points
            .iter()
            .map(|v| matches!(v.part.as_str(), "head" | "nose") || (s.sculpt && v.part == "neck"))
            .collect();
        let mut blur = normals.clone();
        for n in &mut blur {
            *n = n.normalize_or_zero();
        }
        for _ in 0..if s.detail == 0 { 6 } else { 2 } {
            let prev = blur.clone();
            for t in m.indices.chunks_exact(3) {
                let [a, b, c] = [t[0], t[1], t[2]].map(|i| i as usize);
                if !skin[a] {
                    continue;
                }
                let sum = prev[a] + prev[b] + prev[c];
                for id in [a, b, c] {
                    blur[id] += sum;
                }
            }
            for (n, active) in blur.iter_mut().zip(&skin) {
                if *active {
                    *n = n.normalize_or_zero();
                }
            }
        }
        for (i, n) in normals.iter_mut().enumerate() {
            if skin[i] {
                *n = n.normalize_or_zero().lerp(blur[i], 0.76);
            }
        }
    }
    head::comb_normals(s, &m, &mut normals);
    head::lip_normals(s, &m, &mut normals);
    head::ocular_normals(s, &m, &mut normals);
    let mut shades = vec![(Vec3::ZERO, 0f32); groups.len()];
    let mut iris_centers = std::collections::HashMap::<usize, Vec3>::new();
    for (i, p) in m.points.iter().enumerate() {
        let group = root(&mut groups, i);
        // Path halving in root() can leave an intermediate parent when
        // many panel strips are joined. Resolve the final swatch explicitly.
        groups[i] = group;
        if s.closeup && s.detail == 0 && p.part.starts_with("iris.") {
            *iris_centers.entry(group).or_default() += p.p;
        }
        let sum = &mut shades[group];
        sum.0 += p.paint.rgb(s);
        sum.1 += 1.;
    }
    // All three vertices must select the same sample. Only the nearest
    // tier has separate angular sectors. Full rings use their average tint.
    let iris_samples: std::collections::HashMap<_, _> = iris_centers
        .into_iter()
        .map(|(id, sum)| (id, head::iris_uv(s, sum / shades[id].1)))
        .collect();
    let mut min = Vec3::splat(f32::MAX);
    let mut max = Vec3::splat(f32::MIN);

    let mut vertices: Vec<AgentVertex> = m
        .points
        .iter()
        .zip(normals)
        .enumerate()
        .map(|(i, (v, n))| {
            min = min.min(v.p);
            max = max.max(v.p);
            let (j0, j1, t) = v.w;
            let w = (t * 255.).round() as u8;
            let (x, y, role, rough) = match v.paint {
                Paint::Top(_) => (128, 0, crate::M_ROLE_CLOTH, 196),
                Paint::Bottom(_) => (192, 0, crate::M_ROLE_CLOTH, 196),
                Paint::Shoes(_) => (128, 64, crate::M_ROLE_CLOTH, 161),
                Paint::Hair(_)
                    if s.closeup
                        && s.detail == 0
                        && (v.part.starts_with("brow.") || v.part.starts_with("eyelid.")) =>
                {
                    // One stable sample per connected shaft, independent of
                    // outfit vertex counts and of the five pigment shades.
                    let seed = m.points[groups[i]].p.x.to_bits().wrapping_mul(0x9e37_79b9);
                    let rough = [158, 166, 177][((seed >> 16) % 3) as usize];
                    // The scalp tile overrides ORM roughness. Close-up lips
                    // vacate this tile, where the shader uses ORM directly.
                    (64, 128, crate::M_ROLE_HAIR, rough)
                }
                Paint::Hair(_) | Paint::Lock(_) => (64, 0, crate::M_ROLE_HAIR, 172),
                _ if s.closeup
                    && (v.part.starts_with("iris.")
                        || v.part.starts_with("eyelid.B.wet.")
                        || v.part.starts_with("eyelid.T.wet.")) =>
                {
                    // Preserve a thin highlight across the narrow wet margin.
                    let rough = if v.part.starts_with("iris.") { 42 } else { 34 };
                    (64, 64, crate::M_ROLE_GEAR, rough)
                }
                Paint::Skin(_)
                    if (s.closeup || s.index == 0)
                        && (matches!(v.part.as_str(), "head" | "nose")
                            || (v.part == "neck" && s.body.is_some())
                            || (s.closeup
                                && (v.part.starts_with("eyelid.")
                                    || v.part.starts_with("brow.")))) =>
                {
                    // The tile below the iris identifies the continuous
                    // close-up face and neck patch. A single swatch keeps
                    // the triangles at the jaw from sampling other tiles.
                    (
                        if s.closeup { 128 } else { 0 },
                        if s.body.is_some() { 192 } else { 128 },
                        crate::M_ROLE_FACE_SKIN,
                        167,
                    )
                }
                // A smoother keratin plate over the distal pad. Every
                // vertex on the separate nail shares the same swatch.
                Paint::Skin(gain) if s.closeup && v.part == "hands" && gain > 1.05 => {
                    (0, 64, crate::M_ROLE_FACE_SKIN, 91)
                }
                Paint::Skin(_) => (0, 64, crate::M_ROLE_FACE_SKIN, 163),
                _ if v.part.starts_with("eye.caruncle.") || v.part.starts_with("eye.plica.") => {
                    // Moist soft tissue, between the wet margin and the sclera.
                    (64, 64, crate::M_ROLE_GEAR, 62)
                }
                _ if v.part.starts_with("iris.") || v.part.starts_with("eye.") => {
                    // A broader sclera lobe than the legacy glossy swatch.
                    (64, 64, crate::M_ROLE_GEAR, if s.closeup { 104 } else { 88 })
                }
                // Keep the vermilion on the skin lighting model. The wet
                // lower roll has a tighter specular lobe than the upper lip.
                // Reserve the last row of the second column for the
                // close-up lip response in the generated material.
                _ if s.closeup && v.part.starts_with("lip.") => (
                    64,
                    192,
                    crate::M_ROLE_FACE_SKIN,
                    // Keep both rolls within the skin band (0.47..0.58)
                    // even after the six-bit roughness quantisation.
                    if v.part == "lip.B" { 128 } else { 140 },
                ),
                _ if v.part.starts_with("lip.") => (64, 128, crate::M_ROLE_GEAR, 145),
                _ => (0, 0, crate::M_ROLE_GEAR, 172),
            };
            let (sum, count) = shades[groups[i]];
            let mut color = sum / count;
            // Brows and lashes retain deeper root pigment, including
            // when the scalp hair is light or has gone grey.
            if s.closeup
                && role == crate::M_ROLE_HAIR
                && (v.part.starts_with("eyelid.") || v.part.starts_with("brow."))
            {
                let cap = if v.part.starts_with("brow.") {
                    0.22
                } else {
                    0.15
                };
                color *= (cap / s.hair.max_element()).min(1.);
            }
            if role == crate::M_ROLE_FACE_SKIN {
                // A less saturated diffuse base for the renderer's warm skin lobes.
                color = color.lerp(
                    Vec3::splat(color.dot(Vec3::new(0.299, 0.587, 0.114))),
                    if s.closeup { 0.24 } else { 0.19 },
                );
            }
            let rgb = color.to_array().map(|x| (x * 255.).round() as u8);
            let slot = palette.len();
            let uv = if let Paint::Lock(uv) = v.paint {
                uv
            } else if let Some(&uv) = iris_samples.get(&groups[i]) {
                uv
            } else {
                *palette.entry((x, y, rgb, rough)).or_insert_with(|| {
                    assert!(slot < 256, "too many swatches");
                    let (u, v) = (x + slot % 16 * 4, y + slot / 16 * 4);
                    for py in v..v + 4 {
                        for px in u..u + 4 {
                            let at = (py * 256 + px) * 4;
                            for (map, rgba) in atlas.maps.iter_mut().zip([
                                [rgb[0], rgb[1], rgb[2], 255],
                                [128, 128, 255, 255],
                                [255, rough, 0, 255],
                            ]) {
                                map[at..at + 4].copy_from_slice(&rgba);
                            }
                        }
                    }
                    [((u + 2) * 256) as u16, ((v + 2) * 256) as u16]
                })
            };
            let part = if v.part.starts_with("eyelid.") {
                2
            } else if v.part.starts_with("iris.") {
                3
            } else if v.part.starts_with("eye.") {
                1
            } else if v.part == "lip.B" {
                // Separate expression tag for the welded near mouth.
                if s.closeup && s.detail == 0 { 6 } else { 4 }
            } else if v.part.starts_with("brow.") {
                5
            } else {
                0
            };
            // The exposed scleral patch stays with the canthi. Only
            // the corneal cap rotates. Preserve the separate lid rolls.
            let part = if s.closeup && s.detail == 0 {
                match part {
                    1 => 0,
                    2 if v.part.starts_with("eyelid.T.") => 7,
                    2 => 8,
                    3 => 15,
                    _ => part,
                }
            } else {
                part
            };
            AgentVertex {
                pos: v.p.to_array(),
                normal: crate::vehicles::pack_normal(n.try_normalize().unwrap_or(Vec3::Y)),
                uv,
                tag: crate::tag_with_role(0, part, role),
                joints: [j0 as u8, j1 as u8, 0, 0],
                weights: [255 - w, w, 0, 0],
            }
        })
        .collect();
    // The export and normal pass use shared indices. Split only the
    // atlas corners of the welded lip boundary for the GPU. Each copy
    // keeps its source normal, bone weights and facial animation tag.
    if s.closeup && s.detail == 0 {
        let mut corners = std::collections::HashMap::new();
        for tri in m.indices.chunks_exact_mut(3) {
            let uv = vertices[tri[0] as usize].uv;
            for index in &mut tri[1..] {
                let v = vertices[*index as usize];
                if v.uv != uv && m.points[*index as usize].part.starts_with("lip.") {
                    *index = *corners.entry((*index, uv)).or_insert_with(|| {
                        let id = vertices.len() as u32;
                        vertices.push(AgentVertex { uv, ..v });
                        id
                    });
                }
            }
        }
    }
    CookedTier {
        vertices,
        indices: std::mem::take(&mut m.indices),
        min: min.to_array(),
        max: max.to_array(),
    }
}

pub(crate) fn build(index: usize, style: BodyStyle) -> (Atlas, [CookedTier; 4]) {
    build_with_hair(index, style, crate::PortraitHair::Source)
}

pub(crate) fn build_with_hair(
    index: usize,
    style: BodyStyle,
    hair: crate::PortraitHair,
) -> (Atlas, [CookedTier; 4]) {
    CharacterRecipe::same(index, hair).build(style)
}
pub(crate) use animate::bake;
pub use animate::export_motion;

#[cfg(test)]
mod tests {
    use super::*;

    fn assert_throat_ring(mesh: &Mesh, sides: usize) {
        let mut edges = std::collections::HashMap::new();
        for tri in mesh.indices.chunks_exact(3) {
            for i in 0..3 {
                let a = tri[i] as usize;
                let b = tri[(i + 1) % 3] as usize;
                let (u, v) = (&mesh.points[a], &mesh.points[b]);
                if (u.part == "neck" && v.part == "head") || (u.part == "head" && v.part == "neck")
                {
                    assert!(u.p.distance(v.p) < 0.1);
                    *edges.entry((a.min(b), a.max(b))).or_insert(0) += 1;
                }
            }
        }
        assert_eq!(edges.len(), 2 * sides);
        assert!(edges.values().all(|&uses| uses == 2));
    }

    #[test]
    fn profile_reexport_retains_only_the_current_dimensions() {
        use sha2::{Digest, Sha256};
        let dir = std::env::temp_dir().join(format!("eo-profile-export-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let source = dir.join("source.json");
        let palette = source.with_extension("appearance.json");
        let recipe = CharacterRecipe::same(1, crate::PortraitHair::Source);
        let build = Build { height_m: 1.59, ..Build::starting(true) };
        recipe.export_profile(&source, BodyStyle::Fitted, build).unwrap();
        let read = || -> serde_json::Value {
            let values: serde_json::Value =
                serde_json::from_slice(&std::fs::read(&palette).unwrap()).unwrap();
            let digest = Sha256::digest(std::fs::read(&source).unwrap())
                .iter()
                .map(|b| format!("{b:02x}"))
                .collect::<String>();
            assert_eq!(values["source_sha256"], digest);
            values
        };
        assert_eq!(serde_json::from_value::<Build>(read()["build"].clone()).unwrap(), build);
        recipe.export(&source, BodyStyle::Fitted).unwrap();
        let plain = read();
        assert!(plain.get("build").is_none() && plain.get("object_scale").is_none());
        std::fs::remove_file(palette).unwrap();
        std::fs::remove_file(source).unwrap();
        std::fs::remove_dir(dir).unwrap();
    }

    #[test]
    fn recipe_cast_keeps_all_bodies_and_garments_and_the_same_player() {
        use crate::PortraitHair::{Source, Varied};
        let make = |seed| CharacterRecipe::cast(seed, Varied);
        for seed in [0, 1, 42, u64::MAX] {
            let cast = make(seed);
            assert_eq!(cast, make(seed));
            assert_ne!(cast, make(seed.wrapping_add(1)));
            let mut bodies = cast.map(CharacterRecipe::body);
            let mut outfits = cast.map(CharacterRecipe::outfit);
            bodies.sort_unstable();
            outfits.sort_unstable();
            assert_eq!(bodies, std::array::from_fn(|i| i));
            assert_eq!(outfits, bodies);
            assert_eq!(cast[0].hair(), Source);
            for (i, person) in cast.into_iter().enumerate() {
                assert_eq!(person.face(), i);
                assert_eq!(person.body() % 2, i % 2);
                assert_eq!(person.body() == i, i == 0);
                assert_eq!(person.outfit() == i, i == 0);
                assert_eq!(person.has_source_topology(), i == 0);
                assert_eq!(person.hair(), Varied.resolve(i));
            }
        }
    }

    #[test]
    fn recipe_rejects_invalid_cast_indices_and_incompatible_binds() {
        for (face, body, outfit) in [(24, 0, 0), (0, 24, 0), (0, 0, 24), (0, 1, 0)] {
            assert!(CharacterRecipe::new(face, body, outfit, crate::PortraitHair::Source).is_err());
        }
    }

    #[test]
    fn five_recipes_keep_their_parts_across_all_four_tiers() {
        use crate::PortraitHair::{Bun, SidePart, Source};

        let style = BodyStyle::Closeup;
        let looks = [
            (0, 6, 7, SidePart), // quilt
            (1, 5, 2, Bun),      // field
            (4, 10, 3, Source),  // polo
            (7, 15, 6, Source),  // hood
            (10, 2, 0, Source),  // flight
        ];
        let mut silhouettes = Vec::new();
        for (face, body, outfit, hair) in looks {
            let recipe = CharacterRecipe::new(face, body, outfit, hair).unwrap();
            let (atlas, tiers) = recipe.build(style);
            let (again, repeated) = recipe.build(style);
            assert_eq!(atlas.maps, again.maps);
            assert!(tiers[0].indices.len() > tiers[3].indices.len());
            for (detail, sides) in [156, 68, 28, 12].into_iter().enumerate() {
                let shape = recipe.shape(style, detail);
                let portrait = style.shape(face, detail);
                assert_eq!(shape.skin, portrait.skin);
                assert_eq!(shape.hair, portrait.hair);
                assert_eq!(head::eye_metrics(&shape), head::eye_metrics(&portrait));
                let mesh = Mesh::build(&shape);
                assert_throat_ring(&mesh, sides);

                // A new face and haircut leave the fitted clothes untouched.
                let mut dressed = style.shape(body, detail);
                dressed.outfit = outfit;
                let reference = Mesh::build(&dressed);
                let clothing = |m: &Mesh| {
                    m.points
                        .iter()
                        .filter(|p| matches!(p.part.as_str(), "coat" | "trousers" | "shoes"))
                        .map(|p| (p.p, p.w))
                        .collect::<Vec<_>>()
                };
                let garments = clothing(&mesh);
                assert!(!garments.is_empty());
                assert_eq!(garments, clothing(&reference));
                if detail == 0 {
                    assert!(!silhouettes.contains(&garments));
                    silhouettes.push(garments);
                }

                let tier = &tiers[detail];
                assert_eq!(tier.indices, repeated[detail].indices);
                assert_eq!(tier.vertices, repeated[detail].vertices);
                for v in &tier.vertices {
                    assert!(v.pos.iter().all(|x| x.is_finite()));
                    assert!(v.joints.iter().all(|&j| j < 55));
                    assert_eq!(v.weights.map(u16::from).iter().sum::<u16>(), 255);
                    let [u, v] = v.uv.map(|x| usize::from(x >> 8));
                    assert_eq!(atlas.maps[0][(v * 256 + u) * 4 + 3], 255);
                }
                let locks = mesh
                    .points
                    .iter()
                    .any(|p| matches!(p.paint, Paint::Lock(_)));
                assert_eq!(locks, hair != Source);
            }
        }
    }

    #[test]
    fn portrait_hair_atlas_keeps_a_finite_uv_basis_and_pigment_on_each_tier() {
        for style in [crate::PortraitHair::Bun, crate::PortraitHair::SidePart, crate::PortraitHair::Crop, crate::PortraitHair::Ponytail, crate::PortraitHair::Waves, crate::PortraitHair::Lob] {
            let (atlas, tiers) = build_with_hair(3, BodyStyle::Closeup, style);
            for mesh in tiers {
                let mut samples = 0;
                for tri in mesh.indices.chunks_exact(3) {
                    let vertex = |i: usize| mesh.vertices[tri[i] as usize];
                    let lock = |v: AgentVertex| crate::vertex_role(v.tag) == crate::M_ROLE_HAIR
                        && v.uv[0] >> 8 >= 192 && (64..128).contains(&(v.uv[1] >> 8));
                    let t = [0, 1, 2].map(vertex);
                    if !lock(t[0]) {
                        continue;
                    }
                    let [a, b, c] = t.map(|v| {
                        assert!(lock(v));
                        let [x, y] = v.uv.map(|x| (x >> 8) as usize);
                        let at = ((y * 256) + x) * 4;
                        assert!(atlas.maps[0][at..at + 3].iter().any(|c| *c > 0));
                        assert_eq!(atlas.maps[0][at + 3], 255);
                        glam::Vec2::from(v.uv.map(f32::from))
                    });
                    assert!((b - a).perp_dot(c - a).abs() > 1.);
                    samples += 1;
                }
                assert!(samples > 0);
            }
        }
    }

    #[test]
    fn generated_meshes_are_skinned_and_each_triangle_has_one_valid_swatch() {
        for i in 0..24 {
            for style in [
                BodyStyle::Original,
                BodyStyle::Fitted,
                BodyStyle::Training,
                BodyStyle::Sculpted,
                BodyStyle::SculptedTraining,
                BodyStyle::Closeup,
                BodyStyle::CloseupTraining,
            ] {
                let (atlas, tiers) = build(i, style);
                assert!(tiers[0].indices.len() > tiers[3].indices.len());
                for mesh in tiers {
                    for v in &mesh.vertices {
                        assert!(v.pos.iter().all(|f| f.is_finite()));
                        assert_eq!(v.weights.iter().copied().map(u16::from).sum::<u16>(), 255);
                        assert!(v.joints.iter().all(|&j| j < 55));
                        let [u, v] = v.uv.map(|c| usize::from(c >> 8));
                        assert_eq!(atlas.maps[0][(v * 256 + u) * 4 + 3], 255);
                    }
                    for tri in mesh.indices.chunks_exact(3) {
                        let uv = |j: usize| mesh.vertices[tri[j] as usize].uv;
                        assert_eq!(uv(0), uv(1));
                        assert_eq!(uv(0), uv(2));
                    }
                }
            }
        }
    }
    #[test]
    fn the_fitted_throat_and_jaw_share_an_unbroken_ring() {
        for style in [BodyStyle::Training, BodyStyle::SculptedTraining] {
            for (detail, sides) in [156, 68, 28, 12].into_iter().enumerate() {
                for index in [0, 1, 4, 17] {
                    let s = style.shape(index, detail);
                    let mesh = Mesh::build(&s);
                    assert_throat_ring(&mesh, sides);
                }
            }
        }
    }

    #[test]
    fn the_sculpted_jaw_and_throat_share_a_smooth_normal_field() {
        let style = BodyStyle::SculptedTraining;
        let mesh = Mesh::build(&style.shape(0, 0));
        let (_, tiers) = build(0, style);
        let normal = |i: usize| {
            let [x, y, z, _] = tiers[0].vertices[i].normal;
            Vec3::new(x as f32, y as f32, z as f32).normalize()
        };
        // Check the normals actually sent to the game, including quantization.
        let mut edges = 0;
        for tri in tiers[0].indices.chunks_exact(3) {
            for i in 0..3 {
                let a = tri[i] as usize;
                let b = tri[(i + 1) % 3] as usize;
                if mesh.points[a].part == "head" && mesh.points[b].part == "neck" {
                    edges += 1;
                    assert!(normal(a).dot(normal(b)) > 12_f32.to_radians().cos());
                }
            }
        }
        assert_eq!(edges, 2 * 156);
    }

    #[test]
    fn sculpt_keeps_the_bind_and_rounds_the_crown_above_the_eyes() {
        for index in 0..24 {
            let previous = BodyStyle::Training.shape(index, 0);
            let revised = BodyStyle::SculptedTraining.shape(index, 0);
            assert_eq!(previous.chin, revised.chin);
            assert_eq!(previous.hip, revised.hip);
            assert_eq!(previous.arms, revised.arms);
            assert_eq!(previous.shoulder, revised.shoulder);
            assert_eq!(previous.arm_joints, revised.arm_joints);
            let mut mesh = Mesh::default();
            head::build(&mut mesh, &revised);
            let skull = mesh.points.iter().filter(|p| p.part == "head").map(|p| p.p);
            let crown = skull.clone().max_by(|a, b| a.y.total_cmp(&b.y)).unwrap();
            let chin = skull
                .clone()
                .filter(|p| p.z > 0.095)
                .min_by(|a, b| a.y.total_cmp(&b.y))
                .unwrap();
            assert!((crown.y - 1.775).abs() < 0.0001);
            assert!((0.225..0.244).contains(&(crown.y - chin.y)));
            // A single pointed fan leaves no supporting ring below the apex.
            let near = skull
                .filter(|p| p.y > crown.y - 0.001 && p.y < crown.y)
                .count();
            assert!(near >= 2 * 156, "insufficient crown support for {index}");
        }
    }

    #[test]
    fn each_finger_blends_with_its_own_chain_or_the_palm() {
        for detail in [0, 1] {
            let shape = Shape::new(0, detail);
            let m = Mesh::build(&shape);
            for v in m.points.iter().filter(|v| v.part == "hands") {
                let hand = shape.arm_joints[usize::from(v.p.x < 0.)][2];
                let (a, b, _) = v.w;
                assert!((hand..=hand + 15).contains(&a) && (hand..=hand + 15).contains(&b));
                if a != hand {
                    assert_eq!((a - hand - 1) / 3, (b - hand - 1) / 3);
                }
            }
        }
    }

    #[test]
    fn every_portrait_keeps_its_own_measurements_and_skin_layer() {
        use BodyStyle::{CloseupTraining, SculptedTraining};
        let mut profiles = std::collections::HashSet::new();
        for i in 0..CAST_SIZE {
            let off = portrait_material(CharacterRecipe::same(i, crate::PortraitHair::Source), SculptedTraining, None, i as i32, 40., 0.);
            assert_eq!(off.base, [1.; 4]);
            assert_eq!(off.params[3], if i == 0 { 40. } else { 0. });
            let offset = 64. * i as f32;
            let on = portrait_material(CharacterRecipe::same(i, crate::PortraitHair::Source), CloseupTraining, None, i as i32, 40., offset);
            let s = CloseupTraining.shape(i, 0);
            let [cx, span, radius, height] = on.base;
            assert!((0.029..0.039).contains(&cx) && (0.013..0.017).contains(&span));
            assert!((0.022..0.032).contains(&radius) && (1.0..1.1).contains(&height));
            assert_eq!(on.layer, i as i32);
            assert_eq!(on.params[1] == 0., s.stubble());
            assert_eq!(&on.params[2..], &[offset, 40.]);
            profiles.insert(on.base.map(f32::to_bits));
        }
        assert!(profiles.len() >= 12);
    }

    #[test]
    fn closeup_skin_tiles_exclude_the_eyes_hair_and_ordinary_faces() {
        for style in [BodyStyle::SculptedTraining, BodyStyle::CloseupTraining] {
            for index in [0, 1, 2, 5, 6] {
                let (_, tiers) = build(index, style);
                for (detail, tier) in tiers.iter().enumerate().take(2) {
                    let mesh = Mesh::build(&style.shape(index, detail));
                    let mut found = [false; 2];
                    for (point, v) in mesh.points.iter().zip(&tier.vertices) {
                        let tile = v.uv.map(|c| c >> 14);
                        let part = point.part.as_str();
                        let face = matches!(point.paint, Paint::Skin(_))
                            && (matches!(part, "head" | "nose" | "neck")
                                || part.starts_with("eyelid.")
                                    && !part.starts_with("eyelid.B.wet.")
                                || part.starts_with("brow."));
                        assert_eq!(tile == [2, 3], style.closeup() && face, "{part}");
                        assert_eq!(
                            tile == [1, 3],
                            style.closeup() && part.starts_with("lip."),
                            "{part}"
                        );
                        found[0] |= tile == [2, 3];
                        found[1] |= tile == [1, 3];
                    }
                    assert_eq!(found, [style.closeup(); 2]);
                }
            }
        }
    }

    #[test]
    fn the_lip_rolls_keep_their_skin_response_and_jaw_weights() {
        for style in [BodyStyle::SculptedTraining, BodyStyle::CloseupTraining] {
            let (atlas, tiers) = build(0, style);
            for (detail, tier) in tiers.iter().enumerate().take(2) {
                let mesh = Mesh::build(&style.shape(0, detail));
                let mut roughness = [0; 2];
                for (point, cooked) in mesh.points.iter().zip(&tier.vertices) {
                    let side = match point.part.as_str() {
                        "lip.T" => 0,
                        "lip.B" => 1,
                        _ => continue,
                    };
                    let role = if style.closeup() {
                        crate::M_ROLE_FACE_SKIN
                    } else {
                        crate::M_ROLE_GEAR
                    };
                    assert_eq!(crate::vertex_role(cooked.tag), role);
                    assert_eq!(cooked.joints[0], 5);
                    assert_eq!(cooked.joints[1], 5 + side as u8);
                    let [x, y] = cooked.uv.map(|c| usize::from(c >> 8));
                    let value = atlas.maps[2][4 * (256 * y + x) + 1];
                    assert!(roughness[side] == 0 || roughness[side] == value);
                    roughness[side] = value;
                }
                assert!(roughness.iter().all(|&r| r > 0));
                if style.closeup() {
                    assert!(roughness[1] < roughness[0]);
                    for value in roughness {
                        let encoded = (value as f32 * 63. / 255.).round() / 63.;
                        assert!((0.47..0.58).contains(&encoded));
                    }
                } else {
                    assert_eq!(roughness, [145; 2]);
                }
            }
        }
    }

    #[test]
    fn closeup_lashes_follow_the_lid_and_keep_one_finish_per_shaft() {
        for (index, style) in [(0, BodyStyle::Closeup), (5, BodyStyle::CloseupTraining)] {
            let (atlas, tiers) = build(index, style);
            for (lid, count) in [(7, 103), (8, 54)] {
                for left in [true, false] {
                    let hairs: Vec<_> = tiers[0]
                        .vertices
                        .iter()
                        .filter(|v| {
                            (v.tag >> 16) & 255 == lid
                                && crate::vertex_role(v.tag) == crate::M_ROLE_HAIR
                                && (v.pos[0] > 0.) == left
                        })
                        .collect();
                    assert_eq!(hairs.len(), count * 12);
                    let mut finishes = std::collections::HashSet::new();
                    for shaft in hairs.chunks_exact(12) {
                        let uv = shaft[0].uv;
                        assert!(shaft.iter().all(|v| v.uv == uv));
                        assert_eq!(uv.map(|u| u >> 14), [1, 2]);
                        let [x, y] = uv.map(|u| usize::from(u >> 8));
                        finishes.insert(atlas.maps[2][4 * (256 * y + x) + 1]);
                    }
                    assert!(finishes.len() >= 3);
                }
            }
        }
    }

    #[test]
    fn closeup_brow_shafts_keep_their_roughness_and_hair_role() {
        use std::collections::HashSet;

        for (index, style) in [(0, BodyStyle::Closeup), (5, BodyStyle::CloseupTraining)] {
            let (atlas, tiers) = build(index, style);
            let mut dyes = HashSet::new();
            let mut samples = [HashSet::new(), HashSet::new()];
            for v in &tiers[0].vertices {
                if (v.tag >> 16) & 255 != 5 {
                    continue;
                }
                assert_eq!(crate::vertex_role(v.tag), crate::M_ROLE_HAIR);
                assert_eq!(v.uv.map(|u| u >> 14), [1, 2]);
                let [x, y] = v.uv.map(|u| usize::from(u >> 8));
                let at = 4 * (256 * y + x);
                let rough = atlas.maps[2][at + 1];
                // Retain the existing broad highlight outside the skin,
                // cloth and vertical-strand shading bands.
                let encoded = (rough as f32 * 63. / 255.).round() / 63.;
                assert!((0.61..0.74).contains(&encoded));
                dyes.insert(&atlas.maps[0][at..at + 3]);
                let side = usize::from(v.pos[0] > 0.);
                if samples[side].insert(rough) {
                    // The two smaller mips of a 4x4 swatch stay unmixed.
                    assert_eq!((x % 4, y % 4), (2, 2));
                    for row in y - 2..y + 2 {
                        for col in x - 2..x + 2 {
                            assert_eq!(atlas.maps[2][4 * (256 * row + col) + 1], rough);
                        }
                    }
                }
            }
            assert!((1..=5).contains(&dyes.len()));
            assert!(samples.iter().all(|values| values.len() >= 3));
        }
    }

    #[test]
    fn closeup_pupils_have_distinct_fibres_and_dark_outer_rings() {
        let (atlas, _) = build(0, BodyStyle::CloseupTraining);
        let red = |x: usize, y: usize| atlas.maps[0][(y * 256 + x) * 4];
        for center in [160, 224] {
            let band: Vec<_> = (12..=19).map(|d| red(center + d, 160)).collect();
            let low = *band.iter().min().unwrap();
            assert!(red(center, 160) < low && red(center + 24, 160) < low);
            assert!(*band.iter().max().unwrap() > low);
        }
        assert!((12..=19).any(|d| red(160 + d, 160) != red(224 + d, 160)));
    }

    #[test]
    fn closeup_iris_and_outer_ring_follow_the_same_eye_joint() {
        let style = BodyStyle::CloseupTraining;
        let (atlas, tiers) = build(0, style);
        let mesh = Mesh::build(&style.shape(0, 0));
        for (side, joint) in [("L", 7), ("R", 8)] {
            for part in [format!("iris.{side}"), format!("iris.limbus.{side}")] {
                let mut count = 0;
                for (v, cooked) in mesh.points.iter().zip(&tiers[0].vertices) {
                    if v.part == part {
                        count += 1;
                        assert_eq!(cooked.joints[..2], [joint, joint]);
                        let [x, y] = cooked.uv.map(|c| usize::from(c >> 8));
                        assert_eq!(atlas.maps[2][4 * (256 * y + x) + 1], 42);
                    }
                }
                assert!(count > 0);
            }
        }
    }

    #[test]
    fn original_has_articulated_hands_and_separate_facial_features() {
        let m = Mesh::build(&Shape::new(0, 0));
        for p in [
            "eye.L", "eye.R", "iris.L", "iris.R", "brow.L", "brow.R", "nose", "lip.T", "lip.B",
            "hair",
        ] {
            assert!(m.points.iter().any(|v| v.part == p), "{p}");
        }
        for j in 0..55 {
            assert!(
                m.points
                    .iter()
                    .any(|v| (v.w.0 == j && v.w.2 < 1.) || (v.w.1 == j && v.w.2 > 0.)),
                "unused joint {j}"
            );
        }
    }
}
