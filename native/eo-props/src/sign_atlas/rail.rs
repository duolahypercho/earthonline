//! A fixed alphabet for the station name boards. Use only the verified
//! Overpass face. No system font substitution or per-city image atlas.
use super::{art, sha256_hex, write_atomic};
use ab_glyph::{Font, FontVec, ScaleFont, point};
use std::path::Path;

pub const SIDE: usize = 48;
const CHAR_BYTES: usize = 1 + SIDE * SIDE;
const COUNT: usize = 95;

pub struct Alphabet(Vec<u8>);

impl Alphabet {
    pub fn load(cache: Option<&Path>, rebuild: bool) -> Option<Self> {
        let manifest = art::Manifest::get();
        let face = manifest.file(manifest.raw["fonts"]["semibold"].as_str()?)?;
        let bytes = std::fs::read(art::root()?.join(&face.path)).ok()?;
        if sha256_hex(&bytes) != face.sha256 {
            return None;
        }
        let key =
            sha256_hex(&[include_bytes!("rail.rs").as_slice(), face.sha256.as_bytes()].concat());
        let dest = cache.map(|dir| dir.join("trains").join(format!("type-{key}.bin")));
        if !rebuild
            && let Some(file) = &dest
            && let Ok(data) = std::fs::read(file)
            && data.len() == COUNT * CHAR_BYTES
            && data
                .chunks_exact(CHAR_BYTES)
                .all(|c| (1..=48).contains(&c[0]))
        {
            return Some(Self(data));
        }
        let face = FontVec::try_from_vec(bytes).ok()?;
        let em = 29. / art::cap_height_em(&face) as f32;
        let font = face.as_scaled(em * face.height_unscaled() / face.units_per_em()?);
        let mut bytes = vec![0; COUNT * CHAR_BYTES];
        for (index, cell) in bytes.chunks_exact_mut(CHAR_BYTES).enumerate() {
            let mut g = font.scaled_glyph((index as u8 + 32) as char);
            cell[0] = (font.h_advance(g.id) + 1.).round().clamp(1., SIDE as f32) as u8;
            g.position = point(0.5, 35.);
            if let Some(outline) = font.outline_glyph(g) {
                let origin = outline.px_bounds().min;
                outline.draw(|x, y, alpha| {
                    let x = x as i32 + origin.x as i32;
                    let y = y as i32 + origin.y as i32;
                    if (0..cell[0] as i32).contains(&x) && (0..SIDE as i32).contains(&y) {
                        cell[1 + y as usize * SIDE + x as usize] = (255. * alpha).round() as u8;
                    }
                });
            }
        }
        if let Some(file) = dest {
            let _ = write_atomic(&file, &bytes);
        }
        Some(Self(bytes))
    }

    /// Advance in pixels, then coverage from top to bottom.
    pub fn glyph(&self, ch: char) -> Option<(u8, &[u8])> {
        if !(' '..='~').contains(&ch) {
            return None;
        }
        let start = (ch as usize - 32) * CHAR_BYTES;
        Some((self.0[start], &self.0[start + 1..start + CHAR_BYTES]))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rail_letter_spacing_and_coverage() {
        if !art::root().is_some_and(|p| p.is_dir()) {
            eprintln!("skipped, optional sign-art absent");
            return;
        }
        let font = Alphabet::load(None, true).expect("verified Overpass");
        assert!(font.glyph('W').unwrap().0 > font.glyph('i').unwrap().0);
        assert!(font.glyph(' ').unwrap().1.iter().all(|&v| v == 0));
        assert!(
            font.glyph('g').unwrap().1[35 * SIDE..]
                .iter()
                .any(|&v| v > 160)
        );
        assert!(font.glyph('M').unwrap().1.contains(&255));
    }
}
