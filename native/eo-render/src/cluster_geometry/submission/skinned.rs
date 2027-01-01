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

    pub fn reset_pose(&mut self) {
        self.joints.fill(Bounds::EMPTY);
    }

    // One box per joint across the entire shared animation bank. All
    // interpolated matrices and normalized influences form convex blends.
    pub fn frame(&mut self, joint: usize, center: [f32; 3], extent: [f32; 3]) {
        let c = Vec3::from(center);
        let e = Vec3::from(extent);
        self.joints[joint].include(c - e, c + e);
    }

    pub fn records(&self) -> usize {
        2 * self.spans.len()
    }

    pub fn header(&self, mesh: &GpuMesh, first: usize) -> [[u32; 2]; 3] {
        [
            [mesh.first_index, mesh.index_count],
            [mesh.base_vertex as u32, first as u32],
            [self.spans.len() as u32, self.stride as u32],
        ]
    }

    pub fn append(self, mesh: &GpuMesh, table: &mut Vec<[u32; 2]>, header: usize, limit: usize) {
        let first = table.len();
        if first + self.records() > limit {
            return;
        }
        table.resize(first + self.records(), [0; 2]);
        if self.write(&mut table[first..]).is_none() {
            table.truncate(first);
            return;
        }
        table[header..header + 3].copy_from_slice(&self.header(mesh, first));
    }

    pub fn write(&self, out: &mut [[u32; 2]]) -> Option<()> {
        if out.len() != self.records() {
            return None;
        }
        for (mask, pair) in self.spans.iter().zip(out.chunks_exact_mut(2)) {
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
                return None;
            }
            pair[0] = [center.x.to_bits(), center.y.to_bits()];
            pair[1] = [center.z.to_bits(), radius.to_bits()];
        }
        Some(())
    }
}
