// SPDX-License-Identifier: Apache-2.0
//! Earth Online's native evaluator for indexed MetaHuman DNA. The reader
//! imports authored behavior. It never manufactures missing body shapes,
//! skin material or animation. See THIRD_PARTY_NOTICES.md for OpenRigLogic.
//!
//! Load one shared [Rig] per authored source, then allocate an [Instance]
//! per independent evaluation stream. The evaluator reuses buffers at every
//! level. Joint attributes remain relative to the authored rest transform.
pub mod body;
mod controls;
pub mod identity;
mod joints;
pub mod knee;
mod rbf;
mod reader;
mod surface;
pub use surface::{Corner, Mesh, Model, Skin, Surface};

use anyhow::{Context, Result, ensure};
use controls::{Channels, Corrective, Curves};
use joints::Joints;
use reader::{Layers, Mapping, check};

/// Source names and rest frames, independent of the runtime skeleton.
pub struct Definition {
    pub version: u16,
    pub name: String,
    pub database: String,
    pub degrees: bool,
    pub axes: [u16; 3],
    pub levels: usize,
    pub gui: Vec<String>,
    pub raw: Vec<String>,
    pub joints: Vec<String>,
    pub shapes: Vec<String>,
    pub maps: Vec<String>,
    pub meshes: Vec<String>,
    pub parents: Vec<u16>,
    pub translations: Vec<[f32; 3]>,
    pub rotations: Vec<[f32; 3]>,
    joint_lods: Mapping,
    mesh_lods: Mapping,
    drivers: Vec<(usize, usize)>,
}

type Metadata<'a> = Vec<(&'a str, &'a str)>;

impl Definition {
    fn read(layers: &Layers<'_>) -> Result<Self> {
        Self::read_fields(layers, 1 << 20, &mut Vec::new())
    }

    // Body calibration stores large dictionaries in its descriptor. The
    // performance reader retains its tighter limit. No dictionary is copied.
    fn read_body<'a>(layers: &Layers<'a>) -> Result<(Self, Metadata<'a>)> {
        let mut values = Vec::new();
        let definition = Self::read_fields(layers, 48 << 20, &mut values)?;
        Ok((definition, values))
    }

    fn read_fields<'a>(layers: &Layers<'a>, cap: usize, values: &mut Metadata<'a>) -> Result<Self> {
        let mut d = layers.get(b"desc")?;
        let name = d.text()?.to_owned();
        let _demographics = d.take(6)?;
        for _ in 0..d.count(u16::MAX.into())? {
            values.push((d.text()?, d.text_limited(cap)?));
        }
        let unit = d.u16()?;
        let rotation = d.u16()?;
        ensure!(
            unit == 0 && rotation <= 1,
            "unsupported DNA measurement units"
        );
        let axes = [d.u16()?, d.u16()?, d.u16()?];
        let levels = d.u16()? as usize;
        let _first_level = d.u16()?;
        ensure!((1..=64).contains(&levels), "invalid level count");
        let _complexity = d.text()?;
        let database = d.text()?.to_owned();
        d.end()?;
        if let Some(mut e) = layers.optional(b"dsce")? {
            ensure!(
                e.u32()? == 0 && [e.u32()?, e.u32()?, e.u32()?] == [1, 1, 1],
                "unsupported joint angle convention"
            );
            e.take(1)?;
            e.end()?;
        }
        let mut def = layers.get(b"defn")?;
        let joint_lods = def.mapping()?;
        let shape_lods = def.mapping()?;
        let map_lods = def.mapping()?;
        let mesh_lods = def.mapping()?;
        let gui = def.names()?;
        let raw = def.names()?;
        let joints = def.names()?;
        let shapes = def.names()?;
        let maps = def.names()?;
        let meshes = def.names()?;
        let nj = joints.len();
        ensure!(
            !raw.is_empty() && nj > 0 && nj * 9 <= u16::MAX as usize,
            "invalid driving rig"
        );
        joint_lods.validate(levels, nj)?;
        shape_lods.validate(levels, shapes.len())?;
        map_lods.validate(levels, maps.len())?;
        mesh_lods.validate(levels, meshes.len())?;
        let source = def.ids()?;
        let targets = def.ids()?;
        ensure!(
            source.len() == targets.len(),
            "mesh and shape channel mapping mismatch"
        );
        check(&source, meshes.len())?;
        check(&targets, shapes.len())?;
        let parents = def.ids()?;
        ensure!(
            parents.len() == nj && parents.iter().enumerate().all(|(i, &p)| (p as usize) <= i),
            "invalid joint parent order"
        );
        let translations = def.vectors(nj)?;
        let rotations = def.vectors(nj)?;
        def.end()?;
        let mut drivers = Vec::new();
        for (i, n) in raw.iter().enumerate() {
            if let Some(name) = n.strip_suffix(".qx") {
                let joint = joints
                    .iter()
                    .position(|x| x == name)
                    .context("unknown driver joint")?;
                for (j, c) in ["qx", "qy", "qz", "qw"].iter().enumerate() {
                    ensure!(
                        raw.get(i + j) == Some(&format!("{name}.{c}")),
                        "incomplete rotation input"
                    );
                }
                ensure!(
                    !drivers.iter().any(|&(j, _)| j == joint),
                    "duplicate quaternion input"
                );
                drivers.push((joint, i));
            } else if [".qy", ".qz", ".qw"]
                .iter()
                .any(|suffix| n.ends_with(suffix))
            {
                ensure!(
                    drivers.last().is_some_and(|&(_, k)| i - k < 4),
                    "orphan quaternion channel"
                );
            }
        }
        Ok(Self {
            version: layers.version,
            name,
            database,
            degrees: rotation == 0,
            axes,
            levels,
            gui,
            raw,
            joints,
            shapes,
            maps,
            meshes,
            parents,
            translations,
            rotations,
            joint_lods,
            mesh_lods,
            drivers,
        })
    }

    fn rest_rotations(&self, controls: &mut [f32]) {
        for &(_, start) in &self.drivers {
            controls[start + 3] = 1.;
        }
    }

    pub fn active_joints(&self, lod: usize) -> &[u16] {
        self.joint_lods.at(lod)
    }
    pub fn active_meshes(&self, lod: usize) -> &[u16] {
        self.mesh_lods.at(lod)
    }
}

pub struct Rig {
    def: Definition,
    curves: Curves,
    correctives: Vec<Corrective>,
    network: rbf::Network,
    joints: Joints,
    channels: Channels,
    count: usize,
}

impl Rig {
    /// Parse the control graph without loading surface or texture data.
    /// Unsupported learned operators fail explicitly.
    pub fn read(bytes: &[u8]) -> Result<Self> {
        let layers = Layers::open(bytes)?;
        for tag in [b"mlbh", b"mlbe"] {
            if let Some(r) = layers.optional(tag)? {
                r.empty_extension()?;
            }
        }
        let def = Definition::read(&layers)?;
        let mut data = layers.get(b"bhvr")?;
        let psds = usize::from(data.u16()?);
        let raw = def.raw.len();
        let curves = Curves::read(&mut data, def.gui.len(), raw)?;
        ensure!(
            def.drivers
                .iter()
                .all(|&(_, start)| !curves.targets(start..start + 4)),
            "GUI curve writes quaternion channels"
        );
        let network = rbf::Network::read(&layers, raw, psds, def.levels, def.degrees)?;
        let count = raw + psds + network.extra;
        ensure!(count <= u16::MAX.into(), "oversized control graph");
        let correctives = Corrective::read(&mut data, raw, psds, count)?;
        let joints = Joints::read(
            &mut data,
            &layers,
            raw,
            count,
            def.joints.len(),
            def.levels,
            def.degrees,
        )?;
        let channels = Channels::read(
            &mut data,
            def.levels,
            count,
            def.shapes.len(),
            def.maps.len(),
        )?;
        data.end()?;
        Ok(Self {
            def,
            curves,
            correctives,
            network,
            joints,
            channels,
            count,
        })
    }

    pub fn definition(&self) -> &Definition {
        &self.def
    }
    pub fn corrective_count(&self) -> usize {
        self.correctives.len()
    }
    pub fn pose_control_count(&self) -> usize {
        self.network.extra
    }

    /// Rest quaternion channels have w=1. Ordinary expression controls rest at zero.
    pub fn neutral(&self) -> Vec<f32> {
        let mut controls = vec![0.; self.def.raw.len()];
        self.def.rest_rotations(&mut controls);
        controls
    }

    pub fn instance(&self) -> Instance<'_> {
        Instance {
            rig: self,
            controls: vec![0.; self.count],
            joints: vec![0.; self.def.joints.len() * 9],
            shapes: vec![0.; self.def.shapes.len()],
            maps: vec![0.; self.def.maps.len()],
            scratch: vec![0.; self.network.scratch],
        }
    }
}

pub struct Instance<'a> {
    rig: &'a Rig,
    controls: Vec<f32>,
    joints: Vec<f32>,
    shapes: Vec<f32>,
    maps: Vec<f32>,
    scratch: Vec<f32>,
}

/// Joint deltas are packed in translation XYZ (cm), rotation XYZ (source
/// units), scale XYZ order. They are valid until the next evaluation.
pub struct Output<'a> {
    pub joints: &'a [f32],
    pub shapes: &'a [f32],
    pub maps: &'a [f32],
}

impl Instance<'_> {
    pub fn from_gui(&mut self, lod: usize, gui: &[f32]) -> Result<Output<'_>> {
        let def = &self.rig.def;
        ensure!(
            gui.len() == def.gui.len() && gui.iter().all(|v| v.is_finite()),
            "invalid GUI input"
        );
        self.rig
            .curves
            .apply(gui, &mut self.controls[..def.raw.len()], usize::MAX);
        def.rest_rotations(&mut self.controls);
        self.compute(lod)
    }

    pub fn evaluate(&mut self, lod: usize, raw: &[f32]) -> Result<Output<'_>> {
        ensure!(
            raw.len() == self.rig.def.raw.len() && raw.iter().all(|v| v.is_finite()),
            "invalid raw controls"
        );
        for &(_, start) in &self.rig.def.drivers {
            let q = glam::Quat::from_slice(&raw[start..start + 4]);
            ensure!(
                (q.length_squared() - 1.).abs() < 1e-4,
                "driver rotation must be unit length"
            );
        }
        self.controls[..raw.len()].copy_from_slice(raw);
        self.compute(lod)
    }

    fn compute(&mut self, lod: usize) -> Result<Output<'_>> {
        let rig = self.rig;
        ensure!(lod < rig.def.levels, "out-of-range detail level");
        let start = rig.def.raw.len();
        self.controls[start..].fill(0.);
        rig.network
            .apply(lod, &mut self.controls, &mut self.scratch);
        for (i, expr) in rig.correctives.iter().enumerate() {
            self.controls[start + i] = expr.value(&self.controls);
        }
        rig.joints.apply(lod, &self.controls, &mut self.joints);
        rig.channels
            .apply(lod, &self.controls, &mut self.shapes, &mut self.maps);
        ensure!(
            self.joints
                .iter()
                .chain(&self.shapes)
                .chain(&self.maps)
                .all(|x| x.is_finite()),
            "non-finite rig output"
        );
        Ok(Output {
            joints: &self.joints,
            shapes: &self.shapes,
            maps: &self.maps,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn rejects_partial_headers_and_layer_aliases() {
        let mut header = b"DNA\x00\x02\x00\x05\x00\x00\x00\x02".to_vec();
        header.extend_from_slice(b"desc\x00\x01\x00\x01\x00\x00\x00\x2b\x00\x00\x00\x02");
        header.extend_from_slice(b"defn\x00\x01\x00\x01\x00\x00\x00\x2c\x00\x00\x00\x02");
        header.extend_from_slice(&[0; 4]);
        for i in 0..=header.len() {
            assert!(Layers::open(&header[..i]).is_err());
        }
        header[38] = 45;
        assert!(Layers::open(&header).is_ok());
    }
}
