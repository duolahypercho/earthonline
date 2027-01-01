//! Optional close-up plant material. Only a verified, complete mip chain reaches wgpu.
use anyhow::{Result, ensure};
use eo_data::tables::sha256_hex;
use std::{io::Read, path::Path};

pub const SET: eo_data::external::Set = eo_data::external::Set {
    env: "EO_LAWN_DETAIL_ROOT",
    dir: "lawn-detail",
};
pub const TURF_FILE: &str = "lawn-turf-8192.bc7";
pub const LEAF_FILE: &str = "lawn-leaves-1024.bc7";
pub const LEAF_SIDE: u32 = 1024;
pub const LEAF_LEVELS: u32 = 9;
pub const FILE: &str = "detail-2048.bc7";
pub const SOIL_FILE: &str = "park-dirt-8192.bc7";
pub const SOIL_SIDE: u32 = 8192;
pub const SOIL_LEVELS: u32 = 12;
pub const SIDE: u32 = 2048;
pub const LEVELS: u32 = 10;
pub const PLATES: [(&str, &str); 4] = [
    ("rye", "Lolium perenne"),
    ("clover", "Trifolium repens"),
    ("plantain", "Plantago major"),
    ("daisy", "Bellis perennis"),
];

fn verify(bytes: &[u8], digest: &str) -> Result<()> {
    ensure!(sha256_hex(bytes) == digest, "unexpected lawn atlas SHA-256");
    Ok(())
}

pub fn load(root: &Path) -> Result<Vec<u8>> {
    read_chain(
        root,
        FILE,
        SIDE,
        LEVELS,
        include_str!("../../assets/lawn-detail.provenance.json"),
    )
}

pub fn load_soil(root: &Path) -> Result<Vec<u8>> {
    read_chain(
        root,
        SOIL_FILE,
        SOIL_SIDE,
        SOIL_LEVELS,
        include_str!("../../assets/lawn-soil.provenance.json"),
    )
}

pub fn load_turf(root: &Path) -> Result<Vec<u8>> {
    read_chain(
        root,
        TURF_FILE,
        SOIL_SIDE,
        SOIL_LEVELS,
        include_str!("../../assets/lawn-turf-8192.provenance.json"),
    )
}

pub fn load_leaves(root: &Path) -> Result<Vec<u8>> {
    read_chain(
        root,
        LEAF_FILE,
        LEAF_SIDE,
        LEAF_LEVELS,
        include_str!("../../assets/lawn-leaves-1024.provenance.json"),
    )
}

fn read_chain(root: &Path, file: &str, side: u32, levels: u32, manifest: &str) -> Result<Vec<u8>> {
    let record: serde_json::Value = serde_json::from_str(manifest)?;
    // One 16-byte block per 4x4 texels, ending at one complete block.
    let size = (0..levels)
        .map(|i| (side >> i).pow(2) as usize)
        .sum::<usize>();
    ensure!(
        record["file"] == file && record["bytes"] == size,
        "unexpected lawn atlas layout"
    );
    let mut bytes = Vec::with_capacity(size);
    std::fs::File::open(root.join(file))?
        .take((size + 1) as u64)
        .read_to_end(&mut bytes)?;
    ensure!(bytes.len() == size, "incomplete or oversized lawn atlas");
    verify(&bytes, record["sha256"].as_str().unwrap_or_default())?;
    Ok(bytes)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lawn_atlas_checks_local_scans_and_missing_content() {
        for (file, load, size) in [
            (
                TURF_FILE,
                load_turf as fn(&Path) -> Result<Vec<u8>>,
                89_478_480,
            ),
            (LEAF_FILE, load_leaves, 1_398_096),
        ] {
            assert!(load(Path::new("tests/no-lawn-here")).is_err());
            if let Some(root) = SET.root().filter(|dir| dir.join(file).exists()) {
                assert_eq!(load(&root).unwrap().len(), size);
            }
        }
    }

    #[test]
    fn lawn_atlas_soil_verifies_complete_mips_or_falls_back() {
        assert!(load_soil(Path::new("tests/no-lawn-here")).is_err());
        assert_eq!(SOIL_SIDE >> (SOIL_LEVELS - 1), 4);
        if let Some(root) = SET.root().filter(|dir| dir.join(SOIL_FILE).exists()) {
            assert_eq!(load_soil(&root).unwrap().len(), 89_478_480);
        }
    }

    #[test]
    fn lawn_atlas_rejects_changes_and_missing_files() {
        let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/no-lawn-here");
        assert!(load(&root).is_err());
        let hash = sha256_hex(&[1, 2, 3]);
        assert!(verify(&[1, 2, 3], &hash).is_ok());
        assert!(verify(&[1, 2, 4], &hash).is_err());
    }

    #[test]
    fn lawn_atlas_optional_pack_matches_its_manifest() {
        let Some(root) = SET.root().filter(|dir| dir.join(FILE).exists()) else {
            eprintln!("Skipping optional lawn atlas, missing {FILE}");
            return;
        };
        assert_eq!(load(&root).unwrap().len(), 5_592_400);
    }
}
