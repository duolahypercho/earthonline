//! Additional proof for the still-only coverage probe. The renderer appends
//! variable-sized ranges in bank order. A preceding bank can move a paged
//! owner's first slot without changing that owner's cluster or its cut.
//! Keep absolute addresses for static winners, normalize exact replays as
//! in v2, and remove only the slot address for proven paged commands.
use super::{MAX_OWNER_BYTES, PIXEL_BYTES, VisibilityView};
use crate::cluster_draw::{ClusterDraw, kit::CapturedBank};
use crate::cluster_geometry::{Cluster, MISSING};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::collections::BTreeMap;

type Sources = BTreeMap<u32, (u32, u32, [u8; 32])>;
const STRIDE: usize = 20;
pub(super) struct Plan {
    first: usize,
    sources: Sources,
    offset: u64,
    start: usize,
    pub bytes: u64,
}

impl Plan {
    pub(super) fn new(
        draw: &ClusterDraw, banks: &[CapturedBank], view: &VisibilityView, owner_bytes: u64,
    ) -> Option<Self> {
        if !view.commands.usage().contains(wgpu::BufferUsages::COPY_SRC) { return None; }
        let (first, sources) = draw.slot_proof_sources(banks, &view.slots)?;
        let bytes = u64::try_from(view.slots.len().checked_sub(first)?.checked_mul(STRIDE)?).ok()?;
        let offset = view.command_offset.checked_add((first as u64).checked_mul(STRIDE as u64)?)?;
        if bytes == 0 || owner_bytes.checked_add(bytes)? > MAX_OWNER_BYTES
            || offset % 4 != 0 || offset.checked_add(bytes)? > view.commands.size()
        {
            return None;
        }
        Some(Self { first, sources, offset, start: (PIXEL_BYTES + owner_bytes) as usize, bytes })
    }

    pub(super) fn copy(&self, enc: &mut wgpu::CommandEncoder, view: &VisibilityView, buf: &wgpu::Buffer) {
        enc.copy_buffer_to_buffer(&view.commands, self.offset, buf, self.start as u64, self.bytes);
    }

    pub(super) fn describe(
        &self, report: &Value, keys: &[u8], slots: &[[u32; 4]], banks: &[CapturedBank], raw: &[u8],
    ) -> Option<Value> {
        let data = raw.get(self.start..)?.get(..self.bytes as usize)?;
        proof(report, keys, slots, banks, self.first, &self.sources, data)
    }
}

#[derive(Clone, Copy, Default)]
struct Face {
    count: u32,
    local: u32,
    range: u32,
}

fn command(data: &[u8], pos: usize) -> Option<[u32; 5]> {
    let bytes = data.get(pos.checked_mul(STRIDE)?..)?.get(..STRIDE)?;
    Some(bytemuck::pod_read_unaligned(bytes))
}

// A full first 128-triangle slot can be common to two cuts. Only the
// entire contiguous block run decides. Never infer refinement from age.
fn cut(c: &Cluster, bank: &CapturedBank, total: u32) -> Option<u32> {
    let coarse = total == c.coarse_count;
    if c.page == MISSING || c.children != 0 {
        return coarse.then_some(1);
    }
    let fine = total == c.fine_count && *bank.slots.get(c.page as usize)? != MISSING;
    match (coarse, fine) {
        (true, false) => Some(1),
        (false, true) if c.error_m > 0. => Some(2),
        _ => None,
    }
}

fn hex(hash: Sha256) -> String {
    hash.finalize().iter().map(|b| format!("{b:02x}")).collect()
}

fn proof(
    report: &Value, keys: &[u8], slots: &[[u32; 4]], banks: &[CapturedBank],
    first: usize, sources: &Sources, data: &[u8],
) -> Option<Value> {
    let v2 = &report["replay_identity"];
    let rows = report["by_object"].as_array()?;
    if v2["scope"] != "early_virtualized_material_keys_v2" || keys.len()%4 != 0
        || slots.len().checked_sub(first)?.checked_mul(STRIDE)? != data.len()
    {
        return None;
    }
    let mut source = Sha256::new();
    source.update(b"slot-sources-v3");
    source.update(v2["sources_sha256"].as_str()?.as_bytes());
    let mut commands = Sha256::new();
    commands.update(b"slot-assembly-v3");
    let mut faces = vec![Face::default(); data.len()/STRIDE];
    let mut owners = BTreeMap::new();
    for row in rows {
        if row["final_shaded_pixels"].as_u64()? == 0 { continue; }
        let id = u32::try_from(row["object_id"].as_u64()?).ok()?;
        if row["cluster_source"]["path"] == "static" { continue; }
        if row["cluster_source"]["path"] != "camera_bank" || owners.insert(id,row).is_some() {
            return None;
        }
    }
    let mut serial = None;
    for (&id, row) in &owners {
        let bank = banks.iter().find(|b| b.object == id)?;
        let &(base, limit, words) = sources.get(&id)?;
        if row["cluster_source"]["capture_serial"] != bank.serial || bank.serial == 0
            || *serial.get_or_insert(bank.serial) != bank.serial
        {
            return None;
        }
        let vertex = i32::try_from(row["source_base_vertex"].as_i64()?).ok()? as u32;
        commands.update((bank.clusters.len() as u32).to_le_bytes());
        let mut i = slots[first..].iter().position(|s| s[0] == id)?;
        let mut intervals = Vec::new();
        source.update(id.to_le_bytes());
        source.update(words);
        commands.update(id.to_le_bytes());
        for (local, c) in bank.clusters.iter().enumerate() {
            let cluster = bank.cluster_base.checked_add(local as u32)?;
            let fine = if c.children == 0 { c.fine_count } else { 0 };
            let n = c.coarse_count.max(fine).div_ceil(384) as usize;
            let mut total = 0u32;
            let mut dest = None;
            let mut ended = false;
            for k in 0..n {
                let at = i+k;
                let slot = first+at;
                let [owner, _, cid, skip] = *slots.get(slot)?;
                if (owner, cid, skip) != (id, cluster, k as u32 * 128) { return None; }
                let args = command(data, at)?;
                if args == [0;5] { ended = true; continue; }
                let [count, instances, begin, v, instance] = args;
                if ended || count == 0 || count > 384 || count % 3 != 0 || instances != 1
                    || v != vertex || instance as usize != slot || begin < base
                    || begin.checked_add(count)? > limit
                    || dest.get_or_insert(begin).checked_add(total)? != begin
                {
                    return None;
                }
                total = total.checked_add(count)?;
                ended = count < 384;
                faces.get_mut(at)?.count = count/3;
            }
            if dest.is_none() { commands.update([0u8]); }
            if let Some(begin) = dest {
                commands.update([1u8]);
                let tag = cut(c,bank,total)?;
                intervals.push((begin,begin.checked_add(total)?));
                for f in faces.get_mut(i..i+n)? {
                    f.local = local as u32;
                    f.range = tag;
                }
                // Separate order fingerprint. Reordering the append stream
                // must remain visible even if every per-pixel address agrees.
                for word in [local as u32, tag, total, begin-base, vertex] {
                    commands.update(word.to_le_bytes());
                }
            }
            i += n;
        }
        intervals.sort_unstable();
        let mut cursor = base;
        for (begin,end) in intervals {
            if begin != cursor { return None; }
            cursor = end;
        }
        if cursor == base || u64::from(cursor - base) > row["source_index_count"].as_u64()? { return None; }
    }
    let mut digest = Sha256::new();
    digest.update(b"early-slot-addresses-v3");
    digest.update((keys.len() as u64).to_le_bytes());
    let mut local_pixels = Sha256::new();
    local_pixels.update(b"camera-bank-relative-pixels-1");
    local_pixels.update((keys.len() as u64).to_le_bytes());
    let mut paged = 0u64;
    let mut exact = 0u64;
    let mut pixels = 0u64;
    for (index, bytes) in keys.chunks_exact(4).enumerate() {
        let key = u32::from_le_bytes(bytes.try_into().ok()?);
        if key == 0 { continue; }
        let at = ((key>>8) as usize).checked_sub(1)?;
        let [id, material, cluster, skip] = *slots.get(at)?;
        let face = key & 255;
        let (address, ordinal, range) = if at < first {
            if owners.contains_key(&id) { return None; }
            ((at+1) as u32,cluster,0)
        } else {
            let f = *faces.get(at-first)?;
            if face >= f.count || f.range == 0 { return None; }
            let r = &owners.get(&id)?["cluster_source"]["selection"];
            if r["exact_replay_pixels"].as_u64()? > 0 {
                exact += 1;
                (0,f.local,f.range)
            } else {
                paged += 1;
                (0,cluster,f.range)
            }
        };
        let sample = [index as u32,id,material,address,ordinal,range,skip,face];
        digest.update(bytemuck::cast_slice::<_,u8>(&sample.map(u32::to_le)));
        let mut relative = sample;
        if at >= first { relative[4] = faces[at-first].local; }
        local_pixels.update(bytemuck::cast_slice::<_,u8>(&relative.map(u32::to_le)));
        pixels += 1;
    }
    if paged == 0 || v2["pixels"] != pixels || v2["normalized_exact_replay_pixels"] != exact { return None; }
    // Supplemental explanation only. Retain every absolute v3 field, including
    // its source hash (physical cluster base and physical residency table).
    // Hash the same winners relative to their individually verified banks.
    let relative = (|| -> Option<Value> {
        let mut basis = Sha256::new();
        basis.update(b"bank-relative-sources-1");
        let mut placement = Sha256::new();
        placement.update(b"camera-placement-1");
        for row in rows {
            if row["final_shaded_pixels"].as_u64()? == 0 { continue; }
            let id = u32::try_from(row["object_id"].as_u64()?).ok()?;
            let key = row["object_sha256"].as_str()?;
            if key.len() != 64 || !key.bytes().all(|b| b.is_ascii_hexdigit()) { return None; }
            basis.update(id.to_le_bytes());
            basis.update(key.as_bytes());
            basis.update(row["word"].as_u64()?.to_le_bytes());
            let src = &row["cluster_source"];
            let camera = src["path"] == "camera_bank";
            basis.update([u8::from(camera)]);
            if !camera { continue; }
            let bank = banks.iter().find(|b| b.object == id)?;
            let &(base, _, words) = sources.get(&id)?;
            if bank.exact_replay && src["cache"].is_null() {
                // Uncached exact streams have their full ordered words sealed by v2 and v3.
                basis.update([0u8;64]);
            } else {
                let cache = src["cache"].as_str()?;
                if cache.len() != 64 || !cache.bytes().all(|b| b.is_ascii_hexdigit()) { return None; }
                basis.update(cache.as_bytes());
            }
            basis.update(src["roster_owner"].as_u64()?.to_le_bytes());
            basis.update([u8::from(bank.exact_replay)]);
            basis.update((bank.clusters.len() as u64).to_le_bytes());
            basis.update(bytemuck::cast_slice::<_, u8>(bank.clusters.as_ref()));
            basis.update((bank.slots.len() as u64).to_le_bytes());
            basis.update(bytemuck::cast_slice::<_, u8>(bank.slots.as_ref()));
            basis.update(words);
            placement.update(id.to_le_bytes());
            placement.update(src["bank"].as_u64()?.to_le_bytes());
            placement.update(bank.cluster_base.to_le_bytes());
            placement.update(base.to_le_bytes());
        }
        // Preserve inter-owner ordering as well as the v3 append order.
        // Only the shaded owners have v3 command validation. Withhold the
        // combined diagnostic whenever the indirect list has any others.
        let mut unverified = 0usize;
        for (i, f) in faces.iter().enumerate() {
            let args = command(data,i)?;
            if args == [0;5] { continue; }
            if f.count == 0 || f.range == 0 {
                unverified += 1;
                continue;
            }
            let [owner, material, _, skip] = slots[first+i];
            for w in [owner, material, f.local, f.range, skip, f.count] {
                basis.update(w.to_le_bytes());
            }
            placement.update(((first+i) as u64).to_le_bytes());
        }
        let mut combined = basis.clone();
        combined.update(commands.clone().finalize());
        combined.update(local_pixels.clone().finalize());
        Some(json!({
            "scope":"camera_bank_relative_diagnostic_v1",
            "source_and_command_order_sha256":hex(basis),
            "pixels_sha256":hex(local_pixels),
            "placement_sha256":hex(placement),
            "unverified_commands":unverified,
            "source_cut_order_pixels_sha256":(unverified == 0).then(|| hex(combined)),
            "gpu_indices_measured":false, "equivalence_verdict":false,
        }))
    })();
    Some(json!({
        "scope":"early_virtualized_slot_address_v3","pixels":pixels,"normalized_camera_non_replay_pixels":paged,
        "normalized_exact_replay_pixels":exact,"static_raw_pixels":pixels-paged-exact,
        "sources_sha256":hex(source),"pixels_sha256":hex(digest),"assembly_order_sha256":hex(commands),
        "visibility_command_bytes":data.len(),"index_source":"cpu_shared_cooked_words",
        "bank_relative":relative,
        "gpu_index_bytes_read":false,"source_triangle_or_final_colour_proven":false,
    }))
}

#[cfg(test)]
mod tests {
    use super::*;
    use bytemuck::Zeroable;

    fn example(prefix: usize, reverse: bool, bad: &str) -> Option<Value> {
        let mut cluster = Cluster {
            coarse_count: 3, fine_count: 6, error_m: 1., page: 0, ..Cluster::zeroed()
        };
        if bad == "ambiguous" { cluster.coarse_count = 6; }
        let bank = CapturedBank {
            object: 7, cluster_base: 2449, first_serial: 12, serial: 30,
            exact_replay: false, exact_order: None,
            clusters: Box::new([cluster,Cluster { coarse_first: 3, fine_first: 2, ..cluster }]),
            slots: Box::new([if bad == "evicted" { MISSING } else { 17 }]),
        };
        let mut slots = (0..prefix).map(|i| [8,3,i as u32,0]).collect::<Vec<_>>();
        slots.extend([[7,4,2449,0],[7,5,2450,0]]);
        let report = json!({
            "replay_identity":{"scope":"early_virtualized_material_keys_v2",
                "sources_sha256":"d".repeat(64),"pixels":2,"normalized_exact_replay_pixels":0},
            "by_object":[{"object_id":7,"source_base_vertex":-12,"source_index_count":12,
                "final_shaded_pixels":2,
                "cluster_source":{"path":"camera_bank","capture_serial":30,
                "selection":{"exact_replay_pixels":0}}}]
        });
        let sources = BTreeMap::from([(7,(600,612,[if bad=="words" { 1 } else { 2 };32]))]);
        let mut cmd = vec![[0u32;5];slots.len()];
        for i in 0..2 {
            let first = if (i == 0) ^ reverse { 600 } else { 606 };
            cmd[prefix+i] = [6,1,first,(-12i32) as u32,(prefix+i) as u32];
        }
        let a = (prefix as u32+1)<<8;
        let mut keys = [a,a+257];
        match bad {
            "overlap" => cmd[prefix+1][2] = 600,
            "stale" => cmd[prefix][4] = 0,
            "range" => cmd[prefix][0] = 9,
            "absent" => cmd[prefix] = [0;5],
            "vertex" => cmd[prefix][3] = 12,
            "owner" => slots[prefix][0] = 9,
            "material" => slots[prefix][1] = 19,
            "outside" => keys[0] += 2,
            "other_face" => keys[0] += 1,
            _ => {}
        }
        let data = bytemuck::cast_slice(&cmd);
        let k = keys.map(u32::to_le);
        proof(&report,bytemuck::cast_slice(&k),&slots,&[bank],0,&sources,data)
    }

    #[test]
    fn address_only_shift_preserves_paged_cut_and_reports_order() {
        let a = example(0,false,"").unwrap();
        let b = example(14,false,"").unwrap();
        for field in ["sources_sha256","pixels_sha256","assembly_order_sha256"] {
            assert_eq!(a[field],b[field]);
        }
        let order = example(14,true,"").unwrap();
        assert_eq!(order["pixels_sha256"],b["pixels_sha256"]);
        assert_ne!(order["assembly_order_sha256"],b["assembly_order_sha256"]);
        for change in ["material","other_face"] {
            assert_ne!(b["pixels_sha256"],example(14,false,change).unwrap()["pixels_sha256"]);
        }
        assert_ne!(b["sources_sha256"],example(14,false,"words").unwrap()["sources_sha256"]);
    }

    #[test]
    fn slot_identity_rejects_incoherent_or_ambiguous_commands() {
        for why in ["overlap","stale","range","absent","vertex","owner","outside","evicted","ambiguous"] {
            assert!(example(14,false,why).is_none(),"{why}");
        }
    }

    #[test]
    fn district_bank_shift_preserves_only_proven_relative_addresses() {
        // One owner in bank 4 then bank 0, a 704-cluster and nine-slot shift.
        // Include an inactive multi-slot prefix and keep count, owner, face,
        // material and vertex identical in the two accepted witnesses.
        let run = |relocate: bool, bad: &str| {
            let (number, base, index, prefix) = if relocate {
                (0u32, 513u32, 1000u32, 0usize)
            } else {
                (4u32, 1217u32, 5000u32, 9usize)
            };
            let cluster = Cluster {
                coarse_count: 3, fine_count: 6, error_m: 1., page: 0, ..Cluster::zeroed()
            };
            let bank = CapturedBank {
                object: 7, cluster_base: base, first_serial: 12, serial: 30,
                exact_replay: false, exact_order: None,
                clusters: Box::new([cluster, Cluster { coarse_first: 3, fine_first: 2, ..cluster }]),
                slots: Box::new([if bad=="page" { 18 } else { 17 }]),
            };
            let mut slots = (0..prefix).map(|i| [8,3,i as u32,0]).collect::<Vec<_>>();
            slots.extend([[7,4,base,0],[7,5,base+1,0]]);
            let row = json!({"object_id":7,"source_base_vertex":-12,"source_index_count":12,
                "object_sha256":"a".repeat(64),"word":0,"final_shaded_pixels":2,
                "cluster_source":{"path":"camera_bank","bank":number,"capture_serial":30,
                "cache":"b".repeat(64),"roster_owner":3368,"selection":{"exact_replay_pixels":0}}});
            let report = json!({
                "replay_identity":{"scope":"early_virtualized_material_keys_v2",
                    "sources_sha256":number.to_string().repeat(64),"pixels":2,"normalized_exact_replay_pixels":0},
                "by_object":[row]
            });
            let sources = BTreeMap::from([(7,(index,index+12,[if bad=="words" { 1 } else { 2 };32]))]);
            let mut cmd = vec![[0u32;5];slots.len()];
            for j in 0..2 {
                let low = (j==0) ^ (bad=="order");
                cmd[prefix+j] = [6,1,index+if low { 0 } else { 6 },(-12i32) as u32,(prefix+j) as u32];
            }
            if bad=="foreign" { cmd[0]=[3,1,123,0,0]; }
            let a = (prefix as u32+1)<<8;
            let keys = [a + u32::from(bad=="face"),a+257].map(u32::to_le);
            proof(&report,bytemuck::cast_slice(&keys),&slots,&[bank],0,&sources,bytemuck::cast_slice(&cmd)).unwrap()
        };
        let a = run(false,"");
        let b = run(true,"");
        let combined = "source_cut_order_pixels_sha256";
        assert!(a["bank_relative"][combined].is_string());
        assert_eq!(a["bank_relative"][combined],b["bank_relative"][combined]);
        assert_ne!(a["bank_relative"]["placement_sha256"],b["bank_relative"]["placement_sha256"]);
        for field in ["pixels_sha256","sources_sha256"] { assert_ne!(a[field],b[field]); }
        for bad in ["words","page","face","order"] {
            let c = run(true,bad);
            assert!(c["bank_relative"][combined].is_string());
            assert_ne!(a["bank_relative"][combined],c["bank_relative"][combined]);
        }
        let foreign = run(false,"foreign");
        assert_eq!(foreign["bank_relative"]["unverified_commands"],1);
        assert!(foreign["bank_relative"][combined].is_null());
    }
}
