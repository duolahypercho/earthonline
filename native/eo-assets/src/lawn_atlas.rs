//! Optional close-up plant material. Only a verified, complete mip chain reaches wgpu.
use anyhow::{Result, ensure};
use eo_data::tables::sha256_hex;
use std::{io::Read, path::Path};

pub const SET: eo_data::external::Set = eo_data::external::Set {
    env: "EO_LAWN_DETAIL_ROOT",
    dir: "lawn-detail",
};
pub const FILE: &str = "detail-2048.bc7";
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
    let record: serde_json::Value =
        serde_json::from_str(include_str!("../../assets/lawn-detail.provenance.json"))?;
    // One 16-byte block per 4x4 texels, ending at one complete block.
    let size = (0..LEVELS)
        .map(|i| (SIDE >> i).pow(2) as usize)
        .sum::<usize>();
    ensure!(
        record["file"] == FILE && record["bytes"] == size,
        "unexpected lawn atlas layout"
    );
    let mut bytes = Vec::with_capacity(size);
    std::fs::File::open(root.join(FILE))?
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
