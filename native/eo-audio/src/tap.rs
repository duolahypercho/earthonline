//! (`EO_AUDIO_TAP=<folder>`) The running game's own mix written to WAV files, for measuring it.
//! Only what this mixer makes: no microphone, no other program. The output is the null one, so
//! nothing is played. While `<folder>/on` exists its first line names the file being written
//! (`<name>.wav`, 48 kHz stereo); removing it, or naming another, closes the file.

use std::path::PathBuf;
use std::sync::OnceLock;

/// The folder, when the variable is set.
pub fn folder() -> Option<&'static PathBuf> {
    static DIR: OnceLock<Option<PathBuf>> = OnceLock::new();
    DIR.get_or_init(|| std::env::var_os("EO_AUDIO_TAP").map(PathBuf::from)).as_ref()
}

type Writer = hound::WavWriter<std::io::BufWriter<std::fs::File>>;

pub(crate) struct Tap {
    dir: PathBuf,
    open: Option<(String, Writer)>,
    /// Blocks until `on` is read again.
    wait: u32,
}

impl Tap {
    pub(crate) fn new(dir: &PathBuf) -> Tap {
        Tap { dir: dir.clone(), open: None, wait: 0 }
    }

    /// One block of the mix (10 ms, stereo).
    pub(crate) fn block(&mut self, samples: &[f32]) {
        if self.wait == 0 {
            self.wait = 10;
            let want = std::fs::read_to_string(self.dir.join("on")).ok().and_then(|t| name_of(&t));
            if want.as_ref() != self.open.as_ref().map(|(n, _)| n) {
                if let Some((_, w)) = self.open.take() {
                    if let Err(e) = w.finalize() {
                        eprintln!("audio tap: {e}");
                    }
                }
                self.open = want.and_then(|name| {
                    let spec = hound::WavSpec { channels: 2, sample_rate: crate::NULL_RATE, bits_per_sample: 16, sample_format: hound::SampleFormat::Int };
                    match hound::WavWriter::create(self.dir.join(format!("{name}.wav")), spec) {
                        Ok(w) => Some((name, w)),
                        Err(e) => {
                            eprintln!("audio tap: {e}");
                            None
                        }
                    }
                });
            }
        }
        self.wait -= 1;
        if let Some((_, w)) = &mut self.open {
            for &x in samples {
                let _ = w.write_sample((x.clamp(-1.0, 1.0) * 32767.0) as i16);
            }
        }
    }
}

/// A file name of letters, digits, `-` and `_` only: the tap writes nowhere else.
fn name_of(text: &str) -> Option<String> {
    let name = text.lines().next()?.trim();
    (!name.is_empty() && name.len() <= 60 && name.chars().all(|c| c.is_ascii_alphanumeric() || c == '-' || c == '_')).then(|| name.to_owned())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_tap_writes_what_it_is_named_and_nothing_else() {
        assert_eq!(name_of("idle-in\n"), Some("idle-in".into()));
        assert_eq!(name_of("../x"), None);
        let dir = std::env::temp_dir().join(format!("eo-tap-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("on"), "take").unwrap();
        let mut tap = Tap::new(&dir);
        for _ in 0..20 {
            tap.block(&[0.25; 960]);
        }
        std::fs::remove_file(dir.join("on")).unwrap();
        for _ in 0..20 {
            tap.block(&[0.25; 960]);
        }
        let r = hound::WavReader::open(dir.join("take.wav")).unwrap();
        assert_eq!(r.duration(), 20 * 480);
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
