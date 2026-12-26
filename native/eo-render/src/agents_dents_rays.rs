//! `--dented-car-rays` (opt-in, with `--car-damage` and a traced scene): a dented car's traced
//! copy is dented as the drawn one is.
//!
//! The drawn body folds inwards (agents_dents.wgsl); its traced copy (LOD 1, one mesh a model)
//! stayed whole, so the dented front lay inside it: everything traced from there met the car's
//! own shell, and mirrors and traced shadows showed an undented car. With the switch the nearest
//! `MAX_CARS` dented cars have a traced copy of their own, its vertices moved
//! here on the processor by the same cage words and the same block as the vertex stage reads,
//! once for each change of the car's damage. rt_scene/dented.rs holds the copies.
//!
//! In the shared engine, launched with the switch, a job's side can set `dented_car_rays` (0:
//! the whole copies). Without a dented car nothing is made, written or listed.
//!
//! Not covered: a body without a crash cage (its scuffs alone are drawn), and the dented cars
//! past the nearest ones.

use crate::agents_dents::DentDraw;
use crate::rt_scene::RtAgentInstance;
use crate::scene::Vertex;
use eo_agents::automotive::dent_stream::{BLOCK_HEADER_ROWS, DENT_WEIGHTS, DentStream, NO_STREAM, POINT_ROWS};
use glam::{Vec3, Vec4};
use std::collections::HashMap;
use std::sync::Mutex;

/// The dented cars with a traced copy of their own, the nearest ones.
pub const MAX_CARS: usize = 4;
/// Copies' ids start here, past every model's.
pub const FIRST_ID: u32 = 1 << 30;

pub const SWITCHES: [&str; 2] = ["--dented-car-rays", "--no-dented-car-rays"];

/// Whether the switch is on.
pub fn enabled() -> bool {
    static ON: std::sync::LazyLock<bool> = std::sync::LazyLock::new(|| crate::facade::last_switch(crate::rt_gi::process_args(), SWITCHES[0], SWITCHES[1]));
    *ON
}

/// A dented car that wants a copy: the copy's id (another for each change of its damage), the
/// car's key, and its model.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Listed {
    pub id: u32,
    pub key: u64,
    pub model: u32,
}

type Words = [u32; DENT_WEIGHTS];

/// Where a traced model's vertices came from: the model, the library's mesh, and each vertex's
/// place in the library's vertices.
pub struct Source {
    pub model: u32,
    pub mesh: u32,
    pub from: Vec<u32>,
}

/// A dented car as last listed: its copy's id, and the block it is dented by.
struct Held {
    car: Listed,
    rev: u64,
    block: Vec<[u32; 4]>,
}

#[derive(Default)]
struct State {
    /// The uploaded agent each of this frame's traced vehicles is, in the order they were listed.
    agents: Vec<u32>,
    cars: Vec<Held>,
    /// This frame's (place among the traced vehicles, copy's id).
    placed: Vec<(u32, u32)>,
    made: u32,
}

pub struct DentedRays {
    /// Each caged model's cage words, one set a vertex of its traced copy.
    words: HashMap<u32, Vec<Words>>,
    state: Mutex<State>,
}

impl DentedRays {
    /// None when no traced model has cage words (`base_vertex` of a library's mesh).
    pub fn new(dents: &DentStream, sources: &[Source], base_vertex: impl Fn(u32) -> i32) -> Option<Self> {
        let words: HashMap<u32, Vec<Words>> = sources
            .iter()
            .filter_map(|s| {
                let first = *dents.meshes.get(s.mesh as usize).filter(|&&r| r != NO_STREAM)?;
                let at = |v: u32| usize::try_from(i64::from(first) + i64::from(v) - i64::from(base_vertex(s.mesh))).ok();
                let words: Option<Vec<Words>> = s.from.iter().map(|&v| dents.weights.get(at(v)?).copied()).collect();
                Some((s.model, words?))
            })
            .filter(|(_, w)| w.iter().any(|w| w.iter().any(|&x| x >> 16 != 0)))
            .collect();
        (!words.is_empty()).then(|| Self { words, state: Mutex::default() })
    }

    /// The vertices of the largest traced copy that can be dented.
    pub fn largest(&self) -> usize {
        self.words.values().map(Vec::len).max().unwrap_or(0)
    }

    /// A new agent list: which agent each traced vehicle is. No car is dented until `set`.
    pub fn list(&self, agents: Vec<u32>) {
        let mut st = self.state.lock().unwrap();
        st.placed.clear();
        st.agents = agents;
    }

    /// This frame's dented cars (nearest first, as `DentGpu::set` takes them), `vehicles` the
    /// frame's traced ones. A car keeps its copy's id until its damage or its body changes.
    pub fn set(&self, cars: &[DentDraw<'_>], vehicles: &[RtAgentInstance]) {
        let on = crate::lab::toggle_bool("dented_car_rays", true);
        self.set_with(on, cars, vehicles);
    }

    fn set_with(&self, on: bool, cars: &[DentDraw<'_>], vehicles: &[RtAgentInstance]) {
        let st = &mut *self.state.lock().unwrap();
        st.placed.clear();
        if !on || cars.is_empty() {
            st.cars.clear();
            return;
        }
        let mut near: Vec<(f32, &DentDraw<'_>, u32, u32)> = cars
            .iter()
            .filter(|c| c.block.first().is_some_and(|head| head[0] > 0))
            .filter_map(|c| {
                let at = st.agents.binary_search(&c.agent).ok()?;
                let model = vehicles.get(at)?.model;
                self.words.contains_key(&model).then_some((c, at as u32, model))
            })
            .enumerate()
            // (a car that has a copy keeps it against one just nearer: two cars at one distance
            // do not take it from each other every frame)
            .map(|(rank, (c, at, model))| (rank as f32 - if st.cars.iter().any(|h| h.car.key == c.key) { 1.5 } else { 0.0 }, c, at, model))
            .collect();
        near.sort_by(|a, b| a.0.total_cmp(&b.0));
        near.truncate(MAX_CARS);
        let mut old = std::mem::take(&mut st.cars);
        for (_, c, at, model) in near {
            let same = old.iter().position(|h| h.car.key == c.key && h.car.model == model && h.rev == c.rev);
            let held = match same {
                Some(i) => old.swap_remove(i),
                None => {
                    let id = FIRST_ID + st.made % FIRST_ID;
                    st.made = st.made.wrapping_add(1);
                    Held { car: Listed { id, key: c.key, model }, rev: c.rev, block: c.block.to_vec() }
                }
            };
            st.placed.push((at, held.car.id));
            st.cars.push(held);
        }
    }

    /// The dented cars that want a copy, nearest first.
    pub fn cars(&self) -> Vec<Listed> {
        self.state.lock().unwrap().cars.iter().map(|h| h.car).collect()
    }

    /// This frame's dented cars as (place among the traced vehicles, copy's id).
    pub fn placed(&self) -> Vec<(u32, u32)> {
        self.state.lock().unwrap().placed.clone()
    }

    /// The copy `id`'s vertices: `whole` (its model's traced vertices) as the car's block bends them.
    pub fn bent(&self, id: u32, whole: &[Vertex]) -> Option<Vec<Vertex>> {
        let st = self.state.lock().unwrap();
        let held = st.cars.iter().find(|h| h.car.id == id)?;
        let words = self.words.get(&held.car.model).filter(|w| w.len() == whole.len())?;
        Some(whole.iter().zip(words).map(|(v, w)| bend_vertex(v, w, &held.block)).collect())
    }
}

fn row(block: &[[u32; 4]], at: usize) -> Vec4 {
    block.get(at).map_or(Vec4::ZERO, |r| Vec4::from_array(r.map(f32::from_bits)))
}

/// agents_dents.wgsl `ag_dent_in_tyre`.
fn in_tyre(q: Vec3, c: Vec4, half: f32) -> f32 {
    let r = q - c.truncate();
    (c.w - r.y.hypot(r.z)).min(half - r.x.abs())
}

/// agents_dents.wgsl `ag_dent_tyres`.
fn off_tyres(block: &[[u32; 4]], p: Vec3, d: Vec3) -> Vec3 {
    let half = row(block, 5).to_array();
    let mut o = d;
    for _ in 0..2 {
        for (i, &half) in half.iter().enumerate() {
            let c = row(block, 1 + i);
            if c.w <= 0.0 {
                continue;
            }
            let q = p + o;
            let rest = in_tyre(p, c, half).max(0.0);
            if in_tyre(q, c, half) <= rest {
                continue;
            }
            let r = q - c.truncate();
            let ryz = r.y.hypot(r.z);
            let radial = c.w - ryz;
            let side = half - r.x.abs();
            let excess = radial.min(side) - rest;
            if excess <= 0.0 {
                continue;
            }
            if radial <= side && ryz > 1e-5 {
                o += Vec3::new(0.0, r.y, r.z) * (excess / ryz);
            } else {
                let push = (side - rest).max(0.0);
                o.x += if r.x < 0.0 { -push } else { push };
            }
        }
    }
    o
}

/// agents_dents.wgsl `ag_dent`: a vertex's place and normal by its cage words and its car's
/// block; None where the dents leave it.
pub fn bend(words: &Words, block: &[[u32; 4]], p: Vec3, n: Vec3) -> Option<(Vec3, Vec3)> {
    let (mut d, mut j) = (Vec3::ZERO, [Vec3::ZERO; 3]);
    for &w in words {
        let wt = (w >> 16) as f32 * (1.0 / 65535.0);
        if wt > 0.0 {
            let at = BLOCK_HEADER_ROWS + POINT_ROWS * (w & 0xffff) as usize;
            let (a, b, c) = (row(block, at), row(block, at + 1), row(block, at + 2));
            d += wt * a.truncate();
            j[0] += wt * Vec3::new(a.w, b.x, b.y);
            j[1] += wt * Vec3::new(b.z, b.w, c.x);
            j[2] += wt * Vec3::new(c.y, c.z, c.w);
        }
    }
    if d == Vec3::ZERO && j == [Vec3::ZERO; 3] {
        return None;
    }
    if d != Vec3::ZERO {
        d = off_tyres(block, p, d);
    }
    let f0 = Vec3::new(1.0 + j[0].x, j[1].x, j[2].x);
    let f1 = Vec3::new(j[0].y, 1.0 + j[1].y, j[2].y);
    let f2 = Vec3::new(j[0].z, j[1].z, 1.0 + j[2].z);
    let turned = f1.cross(f2) * n.x + f2.cross(f0) * n.y + f0.cross(f1) * n.z;
    let l = turned.length();
    Some((p + d, if l > 1e-6 { turned * (n.length() / l) } else { n }))
}

fn bend_vertex(v: &Vertex, words: &Words, block: &[[u32; 4]]) -> Vertex {
    let n = v.normal.to_le_bytes().map(|b| b as i8);
    let normal = Vec3::new(n[0] as f32, n[1] as f32, n[2] as f32) / 127.0;
    let Some((p, turned)) = bend(words, block, Vec3::from(v.pos), normal) else { return *v };
    let q = (turned * 127.0).round().clamp(Vec3::splat(-127.0), Vec3::splat(127.0));
    Vertex { pos: p.to_array(), normal: u32::from_le_bytes([q.x as i8 as u8, q.y as i8 as u8, q.z as i8 as u8, n[3] as u8]), color: v.color }
}

#[cfg(test)]
#[path = "agents_dents_rays_tests.rs"]
mod tests;
