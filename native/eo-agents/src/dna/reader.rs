// SPDX-License-Identifier: Apache-2.0
//! Bounded big-endian reader for the indexed DNA container. Sections have
//! independent limits. A malformed array cannot spill into the next section.
use anyhow::{Context, Result, ensure};

#[derive(Clone, Copy)]
pub(super) struct Reader<'a> {
    bytes: &'a [u8],
}

pub(super) struct Layers<'a> {
    pub version: u16,
    entries: Vec<([u8; 4], u32, &'a [u8])>,
}

impl<'a> Layers<'a> {
    pub fn open(bytes: &'a [u8]) -> Result<Self> {
        let mut r = Reader { bytes };
        ensure!(
            r.take(3)? == b"DNA" && r.u16()? == 2,
            "expected indexed DNA 2"
        );
        let version = r.u16()?;
        ensure!((4..=9).contains(&version), "unsupported DNA 2.{version}");
        let n = r.count(64)?;
        let mut entries = Vec::with_capacity(n);
        let mut spans = Vec::with_capacity(n);
        for _ in 0..n {
            let name = r.fixed::<4>()?;
            let rev = r.u32()?;
            let start = r.u32()? as usize;
            let end = start
                .checked_add(r.u32()? as usize)
                .context("layer overflow")?;
            ensure!(
                start >= 11 + 16 * n && end <= bytes.len(),
                "invalid section extent"
            );
            ensure!(
                !entries.iter().any(|&(tag, _, _)| tag == name),
                "duplicate DNA section"
            );
            spans.push((start, end));
            entries.push((name, rev, &bytes[start..end]));
        }
        spans.sort_unstable();
        ensure!(
            spans.windows(2).all(|p| p[0].1 <= p[1].0),
            "overlapping DNA sections"
        );
        Ok(Self { version, entries })
    }

    pub fn optional(&self, name: &[u8; 4]) -> Result<Option<Reader<'a>>> {
        let Some(&(_, rev, bytes)) = self.entries.iter().find(|e| e.0 == *name) else {
            return Ok(None);
        };
        let v = if matches!(name, b"desc" | b"defn" | b"bhvr" | b"geom") {
            0x10001
        } else {
            0x10000
        };
        ensure!(rev == v, "unsupported section revision for {name:?}");
        Ok(Some(Reader { bytes }))
    }

    pub fn get(&self, name: &[u8; 4]) -> Result<Reader<'a>> {
        self.optional(name)?
            .with_context(|| format!("missing section {}", String::from_utf8_lossy(name)))
    }
}

impl<'a> Reader<'a> {
    pub fn end(&self) -> Result<()> {
        ensure!(self.bytes.is_empty(), "unconsumed DNA section data");
        Ok(())
    }

    pub fn take(&mut self, n: usize) -> Result<&'a [u8]> {
        let (data, rest) = self
            .bytes
            .split_at_checked(n)
            .context("truncated DNA section")?;
        self.bytes = rest;
        Ok(data)
    }

    pub fn fixed<const N: usize>(&mut self) -> Result<[u8; N]> {
        Ok(self.take(N)?.try_into()?)
    }

    pub fn u16(&mut self) -> Result<u16> {
        Ok(u16::from_be_bytes(self.fixed()?))
    }

    pub fn u32(&mut self) -> Result<u32> {
        Ok(u32::from_be_bytes(self.fixed()?))
    }

    pub fn scalar(&mut self) -> Result<f32> {
        let x = f32::from_be_bytes(self.fixed()?);
        ensure!(x.is_finite(), "non-finite DNA scalar");
        Ok(x)
    }

    pub fn count(&mut self, max: usize) -> Result<usize> {
        let n = self.u32()? as usize;
        ensure!(n <= max && n <= self.bytes.len(), "invalid DNA count {n}");
        Ok(n)
    }

    pub fn section(&mut self) -> Result<Self> {
        let n = self.count(self.bytes.len())?;
        Ok(Self {
            bytes: self.take(n)?,
        })
    }

    pub fn text(&mut self) -> Result<&'a str> {
        self.text_limited(1 << 20)
    }

    pub fn text_limited(&mut self, cap: usize) -> Result<&'a str> {
        let n = self.count(cap)?;
        Ok(std::str::from_utf8(self.take(n)?)?)
    }

    pub fn names(&mut self) -> Result<Vec<String>> {
        (0..self.count(u16::MAX.into())?)
            .map(|_| Ok(self.text()?.to_owned()))
            .collect()
    }

    pub fn ids(&mut self) -> Result<Vec<u16>> {
        let n = self.count(1 << 20)?;
        self.take(n * 2)?
            .chunks_exact(2)
            .map(|v| Ok(u16::from_be_bytes(v.try_into()?)))
            .collect()
    }

    pub fn indices(&mut self, limit: usize) -> Result<Vec<u32>> {
        let n = self.count(1 << 20)?;
        let mut ids = Vec::with_capacity(n);
        for _ in 0..n {
            let id = self.u32()?;
            ensure!((id as usize) < limit, "invalid surface index");
            ids.push(id);
        }
        Ok(ids)
    }

    pub fn points(&mut self) -> Result<Vec<[f32; 3]>> {
        let x = self.numbers()?;
        let y = self.numbers()?;
        let z = self.numbers()?;
        ensure!(
            x.len() == y.len() && y.len() == z.len() && x.len() <= (1 << 20),
            "inconsistent point set"
        );
        Ok((0..x.len()).map(|i| [x[i], y[i], z[i]]).collect())
    }

    pub fn numbers(&mut self) -> Result<Vec<f32>> {
        let n = self.count(16 << 20)?;
        let values: Vec<_> = self
            .take(n * 4)?
            .chunks_exact(4)
            .map(|p| f32::from_be_bytes([p[0], p[1], p[2], p[3]]))
            .collect();
        ensure!(values.iter().all(|f| f.is_finite()), "non-finite DNA array");
        Ok(values)
    }

    pub fn vectors(&mut self, n: usize) -> Result<Vec<[f32; 3]>> {
        let vectors = self.points()?;
        ensure!(vectors.len() == n, "mismatched vector coordinates");
        Ok(vectors)
    }

    pub fn mapping(&mut self) -> Result<Mapping> {
        let levels = self.ids()?;
        let groups = (0..self.count(256)?)
            .map(|_| self.ids())
            .collect::<Result<Vec<_>>>()?;
        ensure!(levels.len() <= 64, "too many levels");
        check(&levels, groups.len())?;
        Ok(Mapping { levels, groups })
    }

    pub fn empty_extension(&self) -> Result<()> {
        ensure!(
            self.bytes.iter().all(|b| *b == 0),
            "learned DNA operators need a different evaluator"
        );
        Ok(())
    }
}

#[derive(Default)]
pub(super) struct Mapping {
    levels: Vec<u16>,
    groups: Vec<Vec<u16>>,
}

impl Mapping {
    pub fn validate(&self, levels: usize, limit: usize) -> Result<()> {
        ensure!(
            self.levels.len() == levels || self.levels.is_empty(),
            "inconsistent LOD count"
        );
        for group in &self.groups {
            check(group, limit)?;
        }
        Ok(())
    }

    pub fn at(&self, lod: usize) -> &[u16] {
        self.levels
            .get(lod)
            .map_or(&[], |&i| &self.groups[i as usize])
    }
}

pub(super) fn check(indices: &[u16], limit: usize) -> Result<()> {
    ensure!(
        indices.iter().all(|&v| usize::from(v) < limit),
        "DNA index out of range for {limit} entries"
    );
    Ok(())
}

pub(super) fn cutoffs(counts: &[u16], lods: usize, max: usize) -> Result<()> {
    ensure!(
        counts.len() == lods || (counts.is_empty() && max == 0),
        "LOD length"
    );
    ensure!(
        counts.first().is_none_or(|&x| usize::from(x) <= max)
            && counts.windows(2).all(|w| w[0] >= w[1]),
        "invalid LOD range"
    );
    Ok(())
}
