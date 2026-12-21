// A trilinear pair visits adjacent mips. Keep independent even and odd
// runs so another tap at the same footprint need not evict either one.
// The page ID includes the source and mip. The table is immutable until
// the entire render pass ends, including an ancestor search on a miss.
struct VtVote {
    id: u32,
    entry: u32,
    weight: u32,
}
struct VtVoteRuns {
    even: VtVote,
    odd: VtVote,
}
var<private> vt_runs: VtVoteRuns;

fn vt_submit_run(vote: VtVote) {
    if (vote.weight != 0u) {
        atomicAdd(&vt_materials.counts[vote.id], vote.weight);
        if (vote.entry == 0u) { atomicAdd(&vt_materials.counts[VT_COUNT], vote.weight); }
    }
}

fn vt_extend_run(prior: VtVote, id: u32, entry: u32) -> VtVote {
    if (prior.id == id) {
        return VtVote(id, entry, prior.weight + 1u);
    }
    vt_submit_run(prior);
    return VtVote(id, entry, 1u);
}

fn vt_add_vote(id: u32, entry: u32, level: u32) {
    if (id >= VT_COUNT) {
        vt_submit_run(VtVote(id, entry, 1u));
    } else if ((level & 1u) == 0u) {
        vt_runs.even = vt_extend_run(vt_runs.even, id, entry);
    } else {
        vt_runs.odd = vt_extend_run(vt_runs.odd, id, entry);
    }
}

fn vt_flush_runs() {
    vt_submit_run(vt_runs.even);
    vt_submit_run(vt_runs.odd);
    vt_runs = VtVoteRuns();
}
