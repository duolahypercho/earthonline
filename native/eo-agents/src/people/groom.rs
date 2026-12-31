//! The native .eohair format used by verified MetaHuman scalp attachments.
use crate::{srgb_to_linear, EOHAIR_KIND_BEARD, EoHairStrand, HeroStrandGroom};
use anyhow::{Result, bail};

pub const EOHAIR_MAGIC: &[u8; 4] = b"EOHR";
pub const EOHAIR_VERSION: u32 = 1;
const EOHAIR_HEADER_BYTES: usize = 64;
const EOHAIR_MAX_STRANDS: usize = 250_000;
const EOHAIR_MAX_VERTS_PER_STRAND: usize = 32;

#[inline]
fn rd_u32(b: &[u8], off: usize) -> u32 {
    u32::from_le_bytes(b[off..off + 4].try_into().unwrap())
}

#[inline]
fn rd_f32(b: &[u8], off: usize) -> f32 {
    f32::from_le_bytes(b[off..off + 4].try_into().unwrap())
}

/// Parse a binary `.eohair` strand groom blob (`#207` locked little-endian 16-byte-aligned spec).
pub fn parse_eohair(bytes: &[u8], id: String) -> Result<HeroStrandGroom> {
    if bytes.len() < EOHAIR_HEADER_BYTES {
        bail!("eohair {id}: truncated header ({} bytes)", bytes.len());
    }
    if &bytes[0..4] != EOHAIR_MAGIC {
        bail!("eohair {id}: bad magic {:?}", &bytes[0..4]);
    }
    let version = rd_u32(bytes, 4);
    if version != EOHAIR_VERSION {
        bail!("eohair {id}: unsupported version {version}");
    }
    let kind = rd_u32(bytes, 8);
    if kind > EOHAIR_KIND_BEARD {
        bail!("eohair {id}: invalid kind {kind}");
    }
    let flags = rd_u32(bytes, 12);
    let strand_count = rd_u32(bytes, 16) as usize;
    let verts_per_strand = rd_u32(bytes, 20) as usize;
    let attach_prim_idx = rd_u32(bytes, 24);
    let attach_tri_count = rd_u32(bytes, 28);
    let aabb_min = [rd_f32(bytes, 32), rd_f32(bytes, 36), rd_f32(bytes, 40)];
    let aabb_max = [rd_f32(bytes, 44), rd_f32(bytes, 48), rd_f32(bytes, 52)];
    let default_color_lin = [rd_f32(bytes, 56), rd_f32(bytes, 60), 0.0];
    // Note: header layout from #207:
    //   0..4 magic, 4..8 version, 8..12 kind, 12..16 flags,
    //   16..20 strand_count, 20..24 verts_per_strand, 24..28 attach_prim_idx, 28..32 attach_tri_count,
    //   32..44 aabb_min[3], 44..56 aabb_max[3], 56..68? Wait: 56 + 12 + 4 = 72 if default_color_lin[3] + pad!
    // Check header byte size carefully:
    //   8 x u32 = 32 B
    //   aabb_min [f32; 3] = 12 B (off 32..44)
    //   aabb_max [f32; 3] = 12 B (off 44..56)
    //   remaining in 64 B header = 8 B (or 72 B if full 3 floats + pad): detect exact stride cleanly!
    if strand_count == 0 || strand_count > EOHAIR_MAX_STRANDS {
        bail!("eohair {id}: invalid strand_count {strand_count}");
    }
    if !(2..=EOHAIR_MAX_VERTS_PER_STRAND).contains(&verts_per_strand) {
        bail!("eohair {id}: invalid verts_per_strand {verts_per_strand}");
    }
    let strand_bytes = strand_count * 32;
    let vert_bytes = strand_count * verts_per_strand * 16;
    let body_bytes = strand_bytes + vert_bytes;

    // Accept exact 64-byte, 72-byte (3x f32 default_color_lin + pad), or 80-byte (16-byte aligned)
    // header cleanly by exact payload size!
    let (header_len, color_lin) = if bytes.len() == 64 + body_bytes {
        let r = rd_f32(bytes, 56);
        let g = rd_f32(bytes, 60);
        let c = if r.is_finite()
            && g.is_finite()
            && (0.0..=2.0).contains(&r)
            && (0.0..=2.0).contains(&g)
        {
            [r, g, (g * 0.72).clamp(0.0, 1.0)]
        } else {
            let p = rd_u32(bytes, 56);
            [
                srgb_to_linear((p & 0xff) as f32 / 255.0),
                srgb_to_linear(((p >> 8) & 0xff) as f32 / 255.0),
                srgb_to_linear(((p >> 16) & 0xff) as f32 / 255.0),
            ]
        };
        (64usize, c)
    } else if bytes.len() == 72 + body_bytes || bytes.len() == 80 + body_bytes {
        let hlen = bytes.len() - body_bytes;
        let c = [rd_f32(bytes, 56), rd_f32(bytes, 60), rd_f32(bytes, 64)];
        let c = if c.iter().all(|v| v.is_finite() && *v >= 0.0 && *v <= 4.0) {
            c
        } else {
            default_color_lin
        };
        (hlen, c)
    } else {
        bail!(
            "eohair {id}: payload truncated (got {} bytes, need {} for {} strands x {} verts)",
            bytes.len(),
            64 + body_bytes,
            strand_count,
            verts_per_strand
        );
    };

    let strand_slice = &bytes[header_len..header_len + strand_bytes];
    let mut strands: Vec<EoHairStrand> = bytemuck::pod_collect_to_vec(strand_slice);
    let vert_slice = &bytes[header_len + strand_bytes..header_len + body_bytes];
    let mut control_verts: Vec<[f32; 4]> = bytemuck::pod_collect_to_vec(vert_slice);

    for (si, s) in strands.iter_mut().enumerate() {
        if attach_tri_count > 0 && s.tri_idx >= attach_tri_count {
            bail!(
                "eohair {id}: strand {si} tri_idx {} >= attach_tri_count {attach_tri_count}",
                s.tri_idx
            );
        }
        if !s.bary_u.is_finite()
            || !s.bary_v.is_finite()
            || !s.root_radius.is_finite()
            || !s.tip_radius.is_finite()
        {
            bail!("eohair {id}: strand {si} has non-finite attribute");
        }
        s.bary_u = s.bary_u.clamp(0.0, 1.0);
        s.bary_v = s.bary_v.clamp(0.0, 1.0 - s.bary_u);
        s.root_radius = s.root_radius.clamp(5e-6, 0.01);
        s.tip_radius = s.tip_radius.clamp(2e-6, s.root_radius);
        s.stiffness = s.stiffness.clamp(0.0, 1.0);
        if !s.lod_priority.is_finite() {
            s.lod_priority = si as f32 / strand_count.max(1) as f32;
        }
    }
    for (vi, v) in control_verts.iter().enumerate() {
        if !v.iter().all(|c| c.is_finite()) {
            bail!("eohair {id}: control vertex {vi} non-finite");
        }
    }

    // Ensure strands are sorted ascending by `lod_priority` so GPU LOD thinning is a prefix slice.
    let is_sorted = strands
        .windows(2)
        .all(|w| w[0].lod_priority <= w[1].lod_priority);
    if !is_sorted {
        let mut order: Vec<usize> = (0..strand_count).collect();
        order.sort_by(|&a, &b| strands[a].lod_priority.total_cmp(&strands[b].lod_priority));
        let mut sorted_strands = Vec::with_capacity(strand_count);
        let mut sorted_verts = Vec::with_capacity(control_verts.len());
        for idx in order {
            sorted_strands.push(strands[idx]);
            let base = idx * verts_per_strand;
            sorted_verts.extend_from_slice(&control_verts[base..base + verts_per_strand]);
        }
        strands = sorted_strands;
        control_verts = sorted_verts;
    }

    Ok(HeroStrandGroom {
        id,
        kind,
        flags: flags | 1,
        strand_count: strand_count as u32,
        verts_per_strand: verts_per_strand as u32,
        attach_prim_idx,
        attach_tri_count,
        aabb_min,
        aabb_max,
        default_color_lin: color_lin,
        strands,
        control_verts,
    })
}

/// Serialize a `HeroStrandGroom` into `.eohair` binary format (72-byte full-RGB header + 32 B strands + 16 B verts).
pub fn write_eohair(g: &HeroStrandGroom) -> Vec<u8> {
    let mut out = Vec::with_capacity(72 + g.strands.len() * 32 + g.control_verts.len() * 16);
    out.extend_from_slice(EOHAIR_MAGIC);
    out.extend_from_slice(&EOHAIR_VERSION.to_le_bytes());
    out.extend_from_slice(&g.kind.to_le_bytes());
    out.extend_from_slice(&(g.flags | 1).to_le_bytes());
    out.extend_from_slice(&g.strand_count.to_le_bytes());
    out.extend_from_slice(&g.verts_per_strand.to_le_bytes());
    out.extend_from_slice(&g.attach_prim_idx.to_le_bytes());
    out.extend_from_slice(&g.attach_tri_count.to_le_bytes());
    for v in g.aabb_min {
        out.extend_from_slice(&v.to_le_bytes());
    }
    for v in g.aabb_max {
        out.extend_from_slice(&v.to_le_bytes());
    }
    for v in g.default_color_lin {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out.extend_from_slice(&0u32.to_le_bytes());
    out.extend_from_slice(bytemuck::cast_slice(&g.strands));
    out.extend_from_slice(bytemuck::cast_slice(&g.control_verts));
    out
}
