//! Only local interactive play opens this file. The save contains explicit
//! choices, never a preview, a traffic color, or a command-line default.
use super::paint::Tuning;
use eo_agents::automotive::{FINISHES, PaintChoice};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::io::{self, Write};
use std::path::{Path, PathBuf};

#[derive(Serialize, Deserialize, Clone)]
struct Finish {
    color: String,
    finish: String,
    #[serde(default)]
    tuning: Tuning,
}
impl Finish {
    fn decode(&self) -> Option<PaintChoice> {
        let mut p = PaintChoice::parse(&self.color).ok()?;
        p.finish = 1 + FINISHES
            .iter()
            .position(|f| f.eq_ignore_ascii_case(&self.finish))? as u8;
        Some(p)
    }
}
type Records = BTreeMap<String, Finish>;

pub(super) struct Garage {
    path: PathBuf,
    records: Records,
    pub keys: Vec<Option<String>>,
}
impl Garage {
    fn read(path: &Path) -> io::Result<Records> {
        match std::fs::read(path) {
            Ok(bytes) => Ok(serde_json::from_slice(&bytes)?),
            Err(e) if e.kind() == io::ErrorKind::NotFound => Ok(Records::new()),
            Err(e) => Err(e),
        }
    }
    pub fn open(path: PathBuf) -> Self {
        let records = Self::read(&path).unwrap_or_else(|e| {
            eprintln!("Cannot load {}: {e}", path.display());
            Records::new()
        });
        Self {
            path,
            records,
            keys: Vec::new(),
        }
    }
    pub fn bind(&mut self, slot: usize, id: String) -> Option<(PaintChoice, Tuning)> {
        let choice = self
            .records
            .get(&id)
            .and_then(|f| Some((f.decode()?, f.tuning.clone())));
        if self.keys.len() <= slot {
            self.keys.resize(slot + 1, None);
        }
        self.keys[slot] = Some(id);
        choice
    }
    pub fn save(
        &mut self,
        slot: usize,
        choice: Option<PaintChoice>,
        tuning: &Tuning,
    ) -> io::Result<()> {
        let id = self
            .keys
            .get(slot)
            .and_then(Option::as_ref)
            .ok_or_else(|| io::Error::other("unbound car"))?;
        let mut records = Self::read(&self.path)?;
        if let Some(p) = choice {
            let finish = FINISHES
                .get(p.finish.wrapping_sub(1) as usize)
                .ok_or_else(|| io::Error::other("invalid finish"))?;
            records.insert(
                id.clone(),
                Finish {
                    color: format!("#{}", p.hex()),
                    finish: finish.to_ascii_lowercase(),
                    tuning: tuning.clone(),
                },
            );
        } else {
            records.remove(id);
        }
        if let Some(dir) = self.path.parent() {
            std::fs::create_dir_all(dir)?;
        }
        let tmp = self
            .path
            .with_extension(format!("{}.tmp", std::process::id()));
        let mut file = std::fs::File::create_new(&tmp)?;
        let write = (|| -> io::Result<()> {
            serde_json::to_writer_pretty(&mut file, &records)?;
            file.write_all(b"\n")?;
            file.sync_all()?;
            drop(file);
            std::fs::rename(&tmp, &self.path)
        })();
        if let Err(e) = write {
            let _ = std::fs::remove_file(&tmp);
            return Err(e);
        }
        self.records = records;
        Ok(())
    }
}
