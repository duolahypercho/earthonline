//! Optional CPU startup timings and draw-data equality checks for the sandbox.
use super::{ReadyLibrary, Signs};
use bytemuck::cast_slice;
use sha2::{Digest, Sha256};
use std::time::Instant;

pub struct Timer(Option<Instant>);

impl Timer {
    pub fn start() -> Self {
        Self(std::env::var_os("EO_STREET_PROFILE").map(|_| Instant::now()))
    }

    pub fn mark(&mut self, label: &str) {
        if let Some(start) = self.0 {
            let now = Instant::now();
            println!(
                "furniture {label}: {:.2} ms",
                (now - start).as_secs_f64() * 1000.
            );
            self.0 = Some(now);
        }
    }
}

fn print_hash(label: &str, digest: Sha256) {
    let hex: String = digest
        .finalize()
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect();
    println!("furniture sha256 {label}: {hex}");
}

pub fn library(library: &ReadyLibrary) {
    if std::env::var_os("EO_STREET_PROFILE").is_none() {
        return;
    }
    let lib = &library.lib;
    let mut meshes = Sha256::new();
    meshes.update(cast_slice(&lib.vertices));
    meshes.update(cast_slice(&lib.indices));
    meshes.update(cast_slice(&lib.meshes));
    meshes.update(cast_slice(&lib.models));
    meshes.update(cast_slice(&lib.materials));
    meshes.update(cast_slice(&lib.tree_dims));
    meshes.update(cast_slice(&lib.lens));
    meshes.update(cast_slice(&lib.dome));
    meshes.update(lib.alpha_test.to_le_bytes());
    print_hash("meshes", meshes);
    let mut maps = Sha256::new();
    for layer in lib.layers.iter().flatten() {
        maps.update(layer);
    }
    for layer in &lib.big_layers {
        maps.update(layer);
    }
    print_hash("maps", maps);
    let mut faces = Sha256::new();
    faces.update(lib.face_count.to_le_bytes());
    faces.update(cast_slice(&lib.faces));
    faces.update(&lib.big_layers[1]);
    print_hash("atlas", faces);
}

pub fn instances(signs: &Signs, library: &ReadyLibrary, frames: usize) -> anyhow::Result<()> {
    if std::env::var_os("EO_STREET_PROFILE").is_none() {
        return Ok(());
    }
    let mut digest = Sha256::new();
    digest.update(cast_slice(&signs.instances));
    if let Some(optics) = &library.optics {
        for frame in 0..frames {
            let (words, displays) = signs.display_frame(optics, frame)?;
            digest.update(cast_slice(&words));
            digest.update(cast_slice(&displays));
        }
    }
    print_hash("instances and animation", digest);
    Ok(())
}
