#!/usr/bin/env node
/**
 * Fetch 10 curated TRUE 4K (4096x4096) CC0 1.0 photogrammetry PBR texture sets
 * from Poly Haven (Diffuse + OpenGL Normal + ARM + Displacement) into
 * `<repo>/external/park-textures-4k/` (git-ignored) and write the tracked
 * provenance manifest `native/assets/park-textures-4k-manifest.json`.
 *
 * Rules (matching native/tools/fetch-cc0.mjs):
 *   - Only Poly Haven (api.polyhaven.com / dl.polyhaven.org); CC0 1.0 only.
 *   - Generic User-Agent; one request at a time with a polite pause.
 *   - Target folder checked via target-folder.mjs (refuses tracked paths).
 *   - Exact byte size, MD5, SHA-256, and baseline SOF0 4096x4096 JPEG header
 *     verified for every downloaded map.
 *
 * Usage:
 *   node native/tools/fetch-park-textures-4k.mjs
 *   node native/tools/fetch-park-textures-4k.mjs --root /path/to/external/park-textures-4k
 */

import { createHash } from 'node:crypto';
import { existsSync, mkdirSync, readFileSync, writeFileSync } from 'node:fs';
import { dirname, join, resolve } from 'node:path';
import { checkTarget, externalFolder, REPO } from './target-folder.mjs';

const UA = 'cc0-asset-fetch/1.0';
const PAUSE_MS = 200;
const ALLOWED_HOSTS = new Set(['api.polyhaven.com', 'dl.polyhaven.org']);
const MANIFEST_PATH = join(REPO, 'native', 'assets', 'park-textures-4k-manifest.json');

/**
 * 10-layer true 4K Golden Gate Park photogrammetry PBR lineup (layers 0..9).
 * Order matches `eo_assets::park_textures_4k::SETS` 1:1.
 */
const CATALOG = [
  {
    layer: 0,
    slot: 'bridge_rustic_stone',
    id: 'rock_wall_15',
    use: '1893 Rustic Stone Bridge rugged unhewn embedded fieldstone masonry, arch voussoirs, and wing walls',
  },
  {
    layer: 1,
    slot: 'bridge_roman_ashlar',
    id: 'old_stone_wall_02',
    use: 'Roman Bridge aged rough-cut coursed ashlar stone blocks and park retaining walls',
  },
  {
    layer: 2,
    slot: 'bridge_cobble_deck',
    id: 'mossy_cobblestone',
    use: 'Bridge mossy cobblestone walkway decks and lakefront stone approach aprons',
  },
  {
    layer: 3,
    slot: 'bridge_brick_arch',
    id: 'medieval_red_brick',
    use: 'Rustic Stone Bridge vaulted underside red-brick arch soffit and Windmill aged masonry',
  },
  {
    layer: 4,
    slot: 'park_mossy_rock',
    id: 'mossy_rock',
    use: 'Shoreline mossy boulders, Strawberry Hill outcrops, and Conservatory West Wing rockery',
  },
  {
    layer: 5,
    slot: 'park_weathered_timber',
    id: 'rough_wood',
    use: 'Seamless rough-sawn weathered oak/timber grain for Windmill posts, beams, and park timber stairs',
  },
  {
    layer: 6,
    slot: 'park_aged_concrete',
    id: 'concrete_wall_008',
    use: 'Weathered historic concrete for Conservatory Valley stairs, copings, and curbs',
  },
  {
    layer: 7,
    slot: 'park_herringbone_4k',
    id: 'herringbone_pavement',
    use: 'True 4K herringbone red brick pavers for Conservatory interior aisles and walkways',
  },
  {
    layer: 8,
    slot: 'park_woodland_floor_4k',
    id: 'brown_mud_leaves_01',
    use: 'True 4K mossy forest soil, twigs, and leaf litter for Golden Gate Park trails and Strawberry Hill',
  },
  {
    layer: 9,
    slot: 'park_carved_limestone_4k',
    id: 'white_sandstone_blocks_02',
    use: 'True 4K weathered sandstone/limestone ashlar for Conservatory pool curbs, pedestals, and Windmill plinth',
  },
];

const MAPS = [
  { apiKey: 'Diffuse', role: 'albedo' },
  { apiKey: 'nor_gl', role: 'normal' },
  { apiKey: 'arm', role: 'arm' },
  { apiKey: 'Displacement', role: 'height' },
];

const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
const sha256 = (buf) => createHash('sha256').update(buf).digest('hex');
const md5 = (buf) => createHash('md5').update(buf).digest('hex');
const round4 = (v) => Math.round(v * 10000) / 10000;

function assertAllowed(url) {
  const u = new URL(url);
  if (u.protocol !== 'https:' || !ALLOWED_HOSTS.has(u.hostname)) {
    throw new Error(`refusing disallowed URL: ${url}`);
  }
}

let lastReq = 0;
async function politeFetch(url) {
  assertAllowed(url);
  const wait = lastReq + PAUSE_MS - Date.now();
  if (wait > 0) await sleep(wait);
  lastReq = Date.now();
  for (let attempt = 1; attempt <= 4; attempt++) {
    try {
      const res = await fetch(url, { headers: { 'User-Agent': UA } });
      if (!res.ok) {
        if (res.status >= 500 || res.status === 429) {
          throw new Error(`HTTP ${res.status}`);
        }
        throw Object.assign(new Error(`${url}: HTTP ${res.status}`), { fatal: true });
      }
      return res;
    } catch (err) {
      if (err.fatal || attempt === 4) throw err;
      console.warn(`  retrying ${url} (attempt ${attempt + 1}): ${err.message}`);
      await sleep(1000 * attempt);
    }
  }
}

async function getJson(url) {
  const res = await politeFetch(url);
  return res.json();
}

async function fetchFile(url, dest, expectedSize, expectedMd5) {
  if (existsSync(dest)) {
    const existing = readFileSync(dest);
    const sizeOk = !expectedSize || existing.length === expectedSize;
    const md5Ok = !expectedMd5 || md5(existing) === expectedMd5;
    if (sizeOk && md5Ok) {
      return { buf: existing, cached: true };
    }
  }
  const res = await politeFetch(url);
  const buf = Buffer.from(await res.arrayBuffer());
  if (expectedSize && buf.length !== expectedSize) {
    throw new Error(`${url}: size mismatch (got ${buf.length}, expected ${expectedSize})`);
  }
  if (expectedMd5 && md5(buf) !== expectedMd5) {
    throw new Error(`${url}: md5 mismatch (got ${md5(buf)}, expected ${expectedMd5})`);
  }
  mkdirSync(dirname(dest), { recursive: true });
  writeFileSync(dest, buf);
  return { buf, cached: false };
}

function inspect4kBaselineJpeg(buf, label) {
  if (buf.length < 4 || buf[0] !== 0xff || buf[1] !== 0xd8) {
    throw new Error(`${label}: not a valid JPEG`);
  }
  let pos = 2;
  while (pos + 4 < buf.length) {
    if (buf[pos] !== 0xff) { pos++; continue; }
    while (pos < buf.length && buf[pos] === 0xff) pos++;
    const m = buf[pos++];
    if (m === 0xd8 || m === 0xd9 || m === 0x01 || (m >= 0xd0 && m <= 0xd7)) continue;
    const len = buf.readUInt16BE(pos);
    if (m >= 0xc0 && m <= 0xcf && m !== 0xc4 && m !== 0xc8 && m !== 0xcc) {
      const sof = m - 0xc0;
      const bits = buf[pos + 2];
      const height = buf.readUInt16BE(pos + 3);
      const width = buf.readUInt16BE(pos + 5);
      const channels = buf[pos + 7];
      if (sof !== 0 || bits !== 8) {
        throw new Error(`${label}: unsupported JPEG SOF${sof} (${bits}-bit); requires baseline SOF0 8-bit`);
      }
      if (width !== 4096 || height !== 4096) {
        throw new Error(`${label}: expected 4096x4096, got ${width}x${height}`);
      }
      return { sof: `SOF${sof}`, width, height, channels };
    }
    pos += len;
  }
  throw new Error(`${label}: JPEG missing SOF marker`);
}

function parseRootArg() {
  const args = process.argv.slice(2);
  for (let i = 0; i < args.length; i++) {
    if (args[i] === '--root' && args[i + 1]) {
      return resolve(args[i + 1]);
    }
  }
  if (process.env.EO_PARK_TEXTURES_4K_ROOT) {
    return resolve(process.env.EO_PARK_TEXTURES_4K_ROOT);
  }
  return externalFolder('park-textures-4k');
}

async function main() {
  const root = parseRootArg();
  checkTarget(root, 'park-textures-4k');
  mkdirSync(root, { recursive: true });
  console.log(`Target folder: ${root}`);
  console.log(`Fetching ${CATALOG.length} true 4K (4096x4096) CC0 1.0 Poly Haven PBR texture sets...`);

  const assets = [];
  let grandTotalBytes = 0;

  for (const spec of CATALOG) {
    const { layer, slot, id } = spec;
    console.log(`\n[L${layer}: ${slot}] (${id})`);
    const info = await getJson(`https://api.polyhaven.com/info/${id}`);
    const filesApi = await getJson(`https://api.polyhaven.com/files/${id}`);
    const authors = Object.keys(info.authors || {});
    if (authors.length === 0) throw new Error(`${id}: missing Poly Haven authors`);

    const dimsMm = Array.isArray(info.dimensions) && info.dimensions.length >= 2
      ? info.dimensions.slice(0, 2).map((d) => round4(Number(d) / 1000))
      : [2.0, 2.0];

    const fileRecords = [];
    for (const m of MAPS) {
      const entry = filesApi[m.apiKey]?.['4k']?.jpg;
      if (!entry) {
        throw new Error(`${id}: missing 4k jpg for ${m.apiKey}`);
      }
      const baseName = decodeURIComponent(new URL(entry.url).pathname.split('/').pop());
      const rel = `${id}/${baseName}`;
      const dest = join(root, rel);
      const r = await fetchFile(entry.url, dest, entry.size, entry.md5);
      const jpg = inspect4kBaselineJpeg(r.buf, rel);
      fileRecords.push({
        role: m.role,
        path: rel,
        resolution: '4k',
        url: entry.url,
        bytes: r.buf.length,
        sha256: sha256(r.buf),
        md5: entry.md5,
        width: jpg.width,
        height: jpg.height,
        channels: jpg.channels,
        sof: jpg.sof,
      });
      grandTotalBytes += r.buf.length;
      console.log(`  ${m.role.padEnd(6)}: ${rel} (${(r.buf.length / 1e6).toFixed(2)} MB ${jpg.width}x${jpg.height} ${jpg.sof} ch=${jpg.channels}${r.cached ? ', cached' : ''})`);
    }

    assets.push({
      layer,
      slot,
      source: 'polyhaven',
      id,
      name: info.name,
      page: `https://polyhaven.com/a/${id}`,
      authors,
      licence: 'CC0-1.0',
      size_m: dimsMm,
      use: spec.use,
      files: fileRecords,
    });
  }

  const manifest = {
    schema: 1,
    generatedBy: 'native/tools/fetch-park-textures-4k.mjs',
    licence: 'CC0-1.0',
    rootEnv: 'EO_PARK_TEXTURES_4K_ROOT',
    resolution: 4096,
    note:
      'Optional true 4K (4096x4096) CC0 1.0 Poly Haven photogrammetry PBR sets for Golden Gate Park bridges, masonry, cobbles, rockwork, timber, and landmarks (--park-aaa-assets). Downloaded into git-ignored external/park-textures-4k/ via `python3 scripts/setup-assets.py --only park-textures-4k` or `node native/tools/fetch-park-textures-4k.mjs`. Every file is verified by exact byte size and SHA-256 before cooking to cached BC7/BC5 mips.',
    downloadedBytes: grandTotalBytes,
    assets,
  };

  writeFileSync(MANIFEST_PATH, JSON.stringify(manifest, null, 2) + '\n', 'utf8');
  console.log(`\nWrote ${MANIFEST_PATH}`);
  console.log(`Total: ${assets.length} sets, ${(grandTotalBytes / 1e6).toFixed(2)} MB across ${assets.reduce((s, a) => s + a.files.length, 0)} verified 4096x4096 SOF0 files.`);
}

main().catch((err) => {
  console.error(err);
  process.exit(1);
});
