//! Swept skin bounds on contiguous source triangles. No bind-pose
//! simplification or new vertex buffer. The skin, clothing, velocity and
//! ray shaders use the same signed indices and four joint weights.
use super::super::CLUSTER_TRIANGLES;
use eo_agents::GpuMesh;
use glam::Vec3;

#[derive(Clone, Copy)]
struct Bounds {
    lo: Vec3,
    hi: Vec3,
}

impl Bounds {
    const EMPTY: Self = Self {
        lo: Vec3::INFINITY,
        hi: Vec3::NEG_INFINITY,
    };
    fn include(&mut self, lo: Vec3, hi: Vec3) {
        self.lo = self.lo.min(lo);
        self.hi = self.hi.max(hi);
    }
}

pub(crate) struct Sweep {
    // Each mesh has at most 256 joints. Only a mask is needed per span.
    spans: Vec<[u64; 4]>,
    stride: usize,
    joints: Vec<Bounds>,
}

impl Sweep {
    pub fn new(mesh: &GpuMesh) -> Option<Self> {
        let n = mesh.index_count as usize;
        let leaf = CLUSTER_TRIANGLES * 3;
        if n <= leaf || !n.is_multiple_of(3) || !(1..=256).contains(&mesh.pad[1]) {
            return None;
        }
        // Bound a thread's search even on a full-resolution clothing mesh.
        // Coalesce complete leaves without moving or rewriting any indices.
        let stride = n.div_ceil(leaf * CLUSTER_TRIANGLES) * leaf;
        Some(Self {
            spans: vec![[0; 4]; n.div_ceil(stride)],
            stride,
            joints: vec![Bounds::EMPTY; mesh.pad[1] as usize],
        })
    }

    pub fn observe(&mut self, index: usize, joint: u8) {
        let j = usize::from(joint);
        self.spans[index / self.stride][j / 64] |= 1 << (j % 64);
    }

    // One box per joint across the entire shared animation bank. All
    // interpolated matrices and normalized influences form convex blends.
    pub fn frame(&mut self, joint: usize, center: [f32; 3], extent: [f32; 3]) {
        let c = Vec3::from(center);
        let e = Vec3::from(extent);
        self.joints[joint].include(c - e, c + e);
    }

    pub fn append(self, mesh: &GpuMesh, table: &mut Vec<[u32; 2]>, header: usize, limit: usize) {
        let first = table.len();
        if first + 2 * self.spans.len() > limit {
            return;
        }
        for mask in &self.spans {
            let mut b = Bounds::EMPTY;
            for (word, &bits) in mask.iter().enumerate() {
                let mut remaining = bits;
                while remaining != 0 {
                    let joint = self.joints[word * 64 + remaining.trailing_zeros() as usize];
                    b.include(joint.lo, joint.hi);
                    remaining &= remaining - 1;
                }
            }
            let center = (b.lo + b.hi) * 0.5;
            let radius = (b.hi - b.lo).length() * 0.5;
            if !center.is_finite() || !radius.is_finite() {
                table.truncate(first);
                return;
            }
            table.push([center.x.to_bits(), center.y.to_bits()]);
            table.push([center.z.to_bits(), radius.to_bits()]);
        }
        table[header] = [mesh.first_index, mesh.index_count];
        table[header + 1] = [mesh.base_vertex as u32, first as u32];
        table[header + 2] = [self.spans.len() as u32, self.stride as u32];
    }
}
