// Fetch (or verify from a local copy) the curated AAA hero locomotion dataset:
//   1. Primary locomotion (walk, fast walk, jog, run, sprint, sharp pivots,
//      smooth curves, speed transitions, starts/stops, turns-in-place,
//      strafe, backward): HOLD (Humanoid Omniskill Loco-manipulation Dataset)
//      by RAI Institute & Boston Dynamics (CC-BY-4.0, 120 Hz Vicon optical
//      mocap with calibrated SoleHeel / SoleToe contact bones).
//   2. Airborne jump/landing supplement: 2 forward jump clips from CodePawl's
//      `cmu-mocap-glb` (`skeleton/` tier, 60 fps, LicenseRef-CMU-Mocap).
//
// Writes `native/assets/hero-motions-manifest.json` with exact byte lengths
// and SHA-256 digests.
//
//   node native/tools/write-hero-motions-manifest.mjs [target-dir]
//
// Default target-dir is `<repo>/external/hero-motions`. Files already present
// are reused and hashed locally; missing files are fetched from the pinned
// upstream revisions. Nothing downloaded is executed.
import fs from 'node:fs';
import path from 'node:path';
import crypto from 'node:crypto';
import { fileURLToPath } from 'node:url';

const HOLD_REPO = 'rai-opensource/hold';
const HOLD_REVISION = 'f80b04d384d4ec8922c88deada878c88597a3cf9';
const HOLD_RAW_URL = `https://raw.githubusercontent.com/${HOLD_REPO}/${HOLD_REVISION}`;
const HOLD_MEDIA_URL = `https://media.githubusercontent.com/media/${HOLD_REPO}/${HOLD_REVISION}`;
const HOLD_LICENCE = 'CC-BY-4.0';
const HOLD_CREDIT =
  'HOLD: Humanoid Omniskill Loco-manipulation Dataset, RAI Institute & Boston Dynamics ' +
  '(https://github.com/rai-opensource/hold), licensed under CC-BY-4.0.';

const CMU_DATASET = 'codepawl/cmu-mocap-glb';
const CMU_REVISION = 'acfbd6e18d3f928a83767fa677de1b390f52291d';
const CMU_BASE_URL = `https://huggingface.co/datasets/${CMU_DATASET}/resolve/${CMU_REVISION}`;
const CMU_LICENCE = 'LicenseRef-CMU-Mocap';
const CMU_CREDIT =
  'CMU Graphics Lab Motion Capture Database (https://mocap.cs.cmu.edu/). ' +
  'The database was created with funding from NSF EIA-0196217.';

// Curated 120 Hz Vicon locomotion clips from HOLD (`data/bvh/100_percent_scale/`):
// coherent athletic performer spanning 0.0 -> 6.3+ m/s with calibrated heel/toe
// sole-contact bones, smooth speed transitions, sharp 90°/180° pivots, full-room
// sprints, turns-in-place, sidesteps, and backward walks.
const HOLD_CLIPS = [
  // Continuous walks (slow stroll, natural city walk, brisk stride)
  { file: 'u4_slow_walk.bvh', role: 'walk_slow' },
  { file: 'u4_normal_walk.bvh', role: 'walk' },
  { file: 'u4_fast_walk.bvh', role: 'walk_fast' },
  // Continuous jogs & athletic runs
  { file: 'u4_jog_001.bvh', role: 'jog' },
  { file: 'u4_jog_002.bvh', role: 'jog' },
  { file: 'u4_sprint.bvh', role: 'run' },
  { file: 'u4_sprint001.bvh', role: 'run' },
  { file: 'u4_sprint_000.bvh', role: 'run' },
  { file: 'u4_sprint_001.bvh', role: 'run' },
  { file: 's0_sprint_000.bvh', role: 'run' },
  { file: 's0_sprint_001.bvh', role: 'run' },
  { file: 's1_sprint_000.bvh', role: 'run' },
  { file: 's1_sprint_001.bvh', role: 'run' },
  // Continuous mixed transitions: smooth arcs, sharp cuts/pivots, speed ramps, starts & stops
  { file: 'u4_mixed_smooth_000.bvh', role: 'mixed_smooth' },
  { file: 'u4_mixed_sharp_000.bvh', role: 'mixed_sharp' },
  { file: 'u4_mixed_sharp_001.bvh', role: 'mixed_sharp' },
  { file: 'Walk_Jog_Random_Take_001.bvh', role: 'mixed_smooth' },
  { file: 'Walk_Random_Speed_Transitions_Take_001.bvh', role: 'mixed_smooth' },
  // Full-room high-velocity sprints (5.5 - 6.4 m/s exact match for Earth Online RUN/SPRINT)
  { file: 'sprint_full_room_000.bvh', role: 'sprint' },
  { file: 'sprint_full_room_001.bvh', role: 'sprint' },
  { file: 'sprint_full_room_002.bvh', role: 'sprint' },
  { file: 'sprint_full_room_003.bvh', role: 'sprint' },
  { file: 'sprint_full_room_004.bvh', role: 'sprint' },
  { file: 'sprint_full_room_005.bvh', role: 'sprint' },
  { file: 'sprint_full_room_006.bvh', role: 'sprint' },
  // Turn-in-place, sidesteps, and backward locomotion
  { file: 'shuffle_turn_in_place.bvh', role: 'turn_in_place' },
  { file: 'normal_sidestep.bvh', role: 'walk_strafe' },
  { file: 'fast_sidestep.bvh', role: 'walk_strafe' },
  { file: 'sprint_sidestep.bvh', role: 'walk_strafe' },
  { file: 'Backward_Walk_Align_Take_001.bvh', role: 'walk_back' },
  { file: 'Backward_Walk_Strafe_Take_001.bvh', role: 'walk_back' },
  // Multi-subject NPC gait archetypes (distinct real performers for street walk & run variety;
  // kept out of the single-performer player hero DB via the `npc_` role prefix).
  { file: 'S5_normal_walk_0.bvh', role: 'npc_walk' },
  { file: 'S3_normal_walk_0.bvh', role: 'npc_walk' },
  { file: 'S8_fast_walk.bvh', role: 'npc_walk' },
  { file: 's0_jog_001.bvh', role: 'npc_jog' },
  { file: 's1_jog_001.bvh', role: 'npc_jog' },
];

// Airborne jump clips from CMU (60 fps glTF skeleton/).
const CMU_CLIPS = [
  { id: '16_05-forward-jump', role: 'jump' },
  { id: '16_06-forward-jump', role: 'jump' },
];

const here = path.dirname(fileURLToPath(import.meta.url));
const repoRoot = path.resolve(here, '..', '..');
const targetDir = path.resolve(process.argv[2] || path.join(repoRoot, 'external', 'hero-motions'));
const outPath = path.join(repoRoot, 'native', 'assets', 'hero-motions-manifest.json');

function sha256Of(buf) {
  return crypto.createHash('sha256').update(buf).digest('hex');
}

async function ensureUrlFile(rel, url) {
  const full = path.join(targetDir, ...rel.split('/'));
  if (!fs.existsSync(full)) {
    fs.mkdirSync(path.dirname(full), { recursive: true });
    process.stdout.write(`fetching ${rel} ... `);
    const res = await fetch(url, { headers: { 'User-Agent': 'asset-fetch/1.0' } });
    if (!res.ok) {
      throw new Error(`HTTP ${res.status} fetching ${url}`);
    }
    const buf = Buffer.from(await res.arrayBuffer());
    const tmp = `${full}.part`;
    fs.writeFileSync(tmp, buf);
    fs.renameSync(tmp, full);
    console.log(`${(buf.length / 1048576).toFixed(2)} MiB`);
  }
  const data = fs.readFileSync(full);
  return { path: rel, url, bytes: data.length, sha256: sha256Of(data), data };
}

function parseBvhStats(buf) {
  const head = buf.subarray(0, Math.min(buf.length, 32768)).toString('utf8');
  const fm = head.match(/^Frames:\s*(\d+)/m);
  const tm = head.match(/^Frame Time:\s*([0-9.eE+-]+)/m);
  const frames = fm ? Number(fm[1]) : 0;
  const dt = tm ? Number(tm[1]) : 1 / 120;
  const fps = dt > 0 ? Math.round(1 / dt) : 120;
  const seconds = Number((frames * dt).toFixed(3));
  return { frames, fps, seconds };
}

async function main() {
  fs.mkdirSync(targetDir, { recursive: true });
  const files = [];

  // 1. HOLD dataset metadata & licence
  for (const doc of ['LICENSE', 'README.md']) {
    const info = await ensureUrlFile(`hold/${doc}`, `${HOLD_RAW_URL}/${doc}`);
    files.push({
      path: info.path,
      url: info.url,
      revision: HOLD_REVISION,
      bytes: info.bytes,
      sha256: info.sha256,
      licence: HOLD_LICENCE,
      credit: HOLD_CREDIT,
      what: 'dataset',
    });
  }

  // 2. HOLD 120 Hz locomotion BVHs
  let holdBytes = 0;
  let holdSec = 0;
  for (const { file, role } of HOLD_CLIPS) {
    const rel = `hold/${file}`;
    const url = `${HOLD_MEDIA_URL}/data/bvh/100_percent_scale/${file}`;
    const info = await ensureUrlFile(rel, url);
    if (info.bytes < 1024 || info.data.subarray(0, 24).toString('utf8').includes('git-lfs')) {
      throw new Error(`${rel}: got Git LFS pointer instead of BVH data (${info.bytes} bytes)`);
    }
    const stats = parseBvhStats(info.data);
    holdBytes += info.bytes;
    holdSec += stats.seconds;
    files.push({
      path: info.path,
      url: info.url,
      revision: HOLD_REVISION,
      bytes: info.bytes,
      sha256: info.sha256,
      licence: HOLD_LICENCE,
      credit: HOLD_CREDIT,
      format: 'hold-bvh',
      clip: file.replace(/\.bvh$/i, ''),
      role,
      seconds: stats.seconds,
      frames: stats.frames,
      fps: stats.fps,
    });
  }

  // 3. CMU jump supplement metadata & 2 jump clips
  for (const doc of ['LICENSES.md', 'README.md', 'metadata.jsonl']) {
    const info = await ensureUrlFile(doc, `${CMU_BASE_URL}/${doc}`);
    files.push({
      path: info.path,
      url: info.url,
      revision: CMU_REVISION,
      bytes: info.bytes,
      sha256: info.sha256,
      licence: CMU_LICENCE,
      credit: CMU_CREDIT,
      what: 'dataset',
    });
  }

  const metaLines = fs
    .readFileSync(path.join(targetDir, 'metadata.jsonl'), 'utf8')
    .split(/\r?\n/)
    .filter((l) => l.trim().length > 0);
  const byId = new Map();
  for (const line of metaLines) {
    const row = JSON.parse(line);
    byId.set(row.id, row);
  }

  let cmuBytes = 0;
  let cmuSec = 0;
  for (const { id, role } of CMU_CLIPS) {
    const row = byId.get(id);
    if (!row || !row.retarget_ok) {
      throw new Error(`CMU clip ${id} missing or retarget_ok!=true`);
    }
    const rel = row.files?.skeleton;
    if (!rel || !rel.startsWith('skeleton/') || !rel.endsWith('.glb')) {
      throw new Error(`CMU clip ${id} has unexpected skeleton path: ${rel}`);
    }
    const info = await ensureUrlFile(rel, `${CMU_BASE_URL}/${rel}`);
    cmuBytes += info.bytes;
    cmuSec += Number(row.seconds || 0);
    files.push({
      path: info.path,
      url: info.url,
      revision: CMU_REVISION,
      bytes: info.bytes,
      sha256: info.sha256,
      licence: CMU_LICENCE,
      credit: CMU_CREDIT,
      format: 'cmu-glb',
      clip: id,
      role,
      subject: String(row.subject ?? ''),
      description: String(row.description ?? ''),
      seconds: Number(row.seconds ?? 0),
      frames: Number(row.frames ?? 0),
      fps: Number(row.fps ?? 60),
    });
  }

  const manifest = {
    schema: 'earthonline-motion-manifest-v2',
    license: 'Creative Commons Attribution 4.0 International (CC BY 4.0); jump supplement LicenseRef-CMU-Mocap',
    source: {
      dataset: `https://github.com/${HOLD_REPO}`,
      revision: HOLD_REVISION,
      licence: HOLD_LICENCE,
      licence_text:
        'hold/LICENSE (travels with every copy): Creative Commons Attribution 4.0 International (CC-BY-4.0).',
      supplement: {
        dataset: `https://huggingface.co/datasets/${CMU_DATASET}`,
        revision: CMU_REVISION,
        tier: 'skeleton',
        licence: CMU_LICENCE,
        upstream: 'https://mocap.cs.cmu.edu/',
      },
    },
    credit: `${HOLD_CREDIT} Jump clips: ${CMU_CREDIT}`,
    changes_made:
      'HOLD BVH clips (100_percent_scale, 120 Hz Vicon optical mocap with calibrated SoleHeel/SoleToe ground bones) and 2 CMU jump skeleton GLBs pinned unmodified by SHA-256.',
    local_changes:
      'Loaded at runtime by native/eo-agents/src/cmu_retarget.rs: HOLD Z-up 120 Hz BVH clips are downsampled cleanly to 60 Hz, transformed into Y-up cooked space, retargeted onto the 55-joint Bip01 skeleton with ground-truth heel/toe contact extraction, mirrored left/right, annotated with virtual-root trajectories, stopping distances, and pivot/turn metadata, and cached on disk. Downloaded files are never modified.',
    files,
  };

  fs.writeFileSync(outPath, `${JSON.stringify(manifest, null, 1)}\n`, 'utf8');
  console.log(
    `wrote ${outPath}: ${HOLD_CLIPS.length} HOLD clips (${holdSec.toFixed(1)} s, ${(holdBytes / 1048576).toFixed(2)} MiB) + ${CMU_CLIPS.length} CMU jump clips (${cmuSec.toFixed(1)} s, ${(cmuBytes / 1048576).toFixed(2)} MiB)`
  );
}

main().catch((err) => {
  console.error(err);
  process.exit(1);
});
