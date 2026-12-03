#!/usr/bin/env node
/**
 * Fetch CC0 1.0 3D botanical & garden props from Poly Haven (2K glTF + textures)
 * into `<repo>/external/park-models/` (git-ignored) and write the tracked
 * provenance manifest `native/assets/park-models-manifest.json`.
 *
 * Rules (matching native/tools/fetch-cc0.mjs):
 *   - Only Poly Haven (api.polyhaven.com / dl.polyhaven.org); CC0 1.0 only.
 *   - Generic User-Agent; one request at a time with a polite pause.
 *   - Target folder checked via target-folder.mjs (refuses tracked paths).
 *   - Exact byte size + SHA-256 recorded for every file (.gltf, .bin, textures,
 *     and separate 2K PNG alpha masks for alphaMode=MASK foliage).
 *   - Measures exact Y-up world-transform bounds, dimensions, pivot offsets,
 *     triangle counts, per-node breakdowns, and baseline JPEG SOF0 headers.
 *
 * Usage:
 *   node native/tools/fetch-park-models.mjs
 *   node native/tools/fetch-park-models.mjs --root /path/to/external/park-models
 */

import { createHash } from 'node:crypto';
import { existsSync, mkdirSync, readFileSync, statSync, writeFileSync } from 'node:fs';
import { dirname, join, resolve } from 'node:path';
import { checkTarget, externalFolder, REPO } from './target-folder.mjs';

const UA = 'cc0-asset-fetch/1.0';
const PAUSE_MS = 250;
const ALLOWED_HOSTS = new Set(['api.polyhaven.com', 'dl.polyhaven.org']);

const MANIFEST_PATH = join(REPO, 'native', 'assets', 'park-models-manifest.json');

/**
 * Curated Golden Gate Park AAA CC0 1.0 scanned 2K glTF catalog.
 * Chosen to complement (zero overlap with) the bespoke Blender SF heroes
 * (`public/assets/park-heroes/`).
 */
const CATALOG = [
  // --- Conservatory potted botanicals & tropical foliage ---
  {
    id: 'potted_plant_04',
    slot: 'potted_succulent',
    category: 'botanical',
    use: 'Conservatory Potted Plants gallery, stone ledges, and potting bench potted aloe/succulent specimen',
  },
  {
    id: 'potted_plant_02',
    slot: 'potted_tropical_large',
    category: 'botanical',
    use: 'Conservatory Palm House & East/West gallery floor terracotta potted tropical broadleaf specimen',
    alphaKey: 'leaves_alpha',
    alphaMaterial: 'potted_plant_02_leaves',
    recommendedNodes: ['potted_plant_02_pot', 'potted_plant_02_leaves'],
  },
  {
    id: 'calathea_orbifolia_01',
    slot: 'calathea_tropical_cluster',
    category: 'botanical',
    use: 'Conservatory Lowland & Highland Tropics striped broadleaf tropical prayer plant (5 individual plant nodes _a.._e)',
    alphaKey: 'Alpha',
    alphaMaterial: 'calathea_orbifolia_01',
    multiNode: true,
  },
  {
    id: 'anthurium_botany_01',
    slot: 'anthurium_tropical_cluster',
    category: 'botanical',
    use: 'Conservatory Lowland Tropics & Aquatic gallery lush broadleaf aroid focal clumps (6 individual plant nodes)',
    alphaKey: 'Alpha',
    alphaMaterial: 'anthurium_botany_01',
    multiNode: true,
  },
  {
    id: 'fern_02',
    slot: 'woodland_fern_cluster',
    category: 'botanical',
    use: 'Conservatory Highland Tropics understory, pond rock edges, and Golden Gate Park shaded woodland ferns (4 individual fern nodes _a.._d)',
    alphaKey: 'Alpha',
    alphaMaterial: 'fern_02',
    multiNode: true,
  },

  // --- Conservatory planters & propagation staging ---
  {
    id: 'planter_pot_clay',
    slot: 'terracotta_pot_weathered',
    category: 'planter',
    use: 'Mossy weathered terracotta clay pot for Conservatory potting benches, alcoves, and grouped planter staging',
  },
  {
    id: 'planter_box_01',
    slot: 'wooden_planter_box',
    category: 'planter',
    use: 'Weathered timber rectangular planter box for Conservatory exterior terrace, side aisles, and Dahlia/garden beds',
  },
  {
    id: 'seeding_tray_01',
    slot: 'seedling_tray',
    category: 'planter',
    use: 'Conservatory propagation seedling tray for lived-in greenhouse potting bench micro-clutter',
  },

  // --- Lived-in gardener & park micro-clutter ---
  {
    id: 'watering_can_metal_01',
    slot: 'watering_can_metal',
    category: 'clutter',
    use: 'Weathered galvanized metal watering can beside Conservatory planting beds, Potted Plants gallery, and exterior beds',
  },
  {
    id: 'garden_hose_wall_mounted_01',
    slot: 'garden_hose_reel',
    category: 'clutter',
    use: 'Wall-mounted coiled garden hose on metal bracket for Conservatory service walls and gardener alcoves',
  },
  {
    id: 'trowel_01',
    slot: 'garden_trowel',
    category: 'clutter',
    use: 'Wooden-handle hand garden trowel resting on Conservatory potting benches and planter rims',
  },
  {
    id: 'rusted_spade_01',
    slot: 'garden_spade',
    category: 'clutter',
    use: 'Weathered garden spade leaning against Conservatory planter boxes, service alcoves, or exterior garden beds',
  },
  {
    id: 'wooden_bucket_01',
    slot: 'wooden_garden_bucket',
    category: 'clutter',
    use: 'Weathered timber bucket with iron bail handle for Conservatory water alcoves and Dutch/Murphy Windmill workshop',
  },
  {
    id: 'wine_barrel_01',
    slot: 'oak_garden_barrel',
    category: 'clutter',
    use: 'Weathered oak barrel with iron hoops for rustic Conservatory/garden rain barrel and Dutch Windmill historic workshop prop',
  },

  // --- Park nature (mossy boulders, fallen branches) & rustic bench ---
  {
    id: 'rock_moss_set_02',
    slot: 'mossy_boulder_set',
    category: 'nature',
    use: '7 mossy photogrammetry boulders (rock07..rock13, ~8k tris each) for Conservatory pond/waterfall rockwork and Golden Gate Park Blue Heron Lake / Strawberry Hill banks',
    multiNode: true,
  },
  {
    id: 'dry_branches_medium_01',
    slot: 'fallen_woodland_branch_set',
    category: 'nature',
    use: '3 weathered fallen woodland branches (_a.._c, ~5.5k tris each) for Golden Gate Park cypress/eucalyptus understory and Strawberry Hill floor',
    multiNode: true,
  },
  {
    id: 'painted_wooden_bench',
    slot: 'rustic_garden_bench',
    category: 'furniture',
    use: 'Lightweight weathered rustic wooden garden bench (630 tris) for Golden Gate Park shaded woodland and lakeside overlooks',
  },
];

const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
const sha256 = (buf) => createHash('sha256').update(buf).digest('hex');
const md5 = (buf) => createHash('md5').update(buf).digest('hex');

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

function inspectImage(buf, ext) {
  if (ext === '.jpg' || ext === '.jpeg') {
    if (buf.length < 4 || buf[0] !== 0xff || buf[1] !== 0xd8) {
      throw new Error('not a valid JPEG');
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
        const comps = buf[pos + 7];
        if (sof !== 0 || bits !== 8) {
          throw new Error(`unsupported JPEG SOF${sof} (${bits}-bit); eo-assets requires baseline SOF0 8-bit`);
        }
        return { format: 'jpeg', sof: `SOF${sof}`, width, height, channels: comps };
      }
      pos += len;
    }
    throw new Error('JPEG missing SOF marker');
  }
  if (ext === '.png') {
    if (buf.length < 24 || buf.toString('hex', 0, 8) !== '89504e470d0a1a0a') {
      throw new Error('not a valid PNG');
    }
    const width = buf.readUInt32BE(16);
    const height = buf.readUInt32BE(20);
    return { format: 'png', width, height };
  }
  return null;
}

// --- Minimal 4x4 column-major matrix math for exact glTF node world bounds ---
function mat4Identity() {
  return [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1];
}

function mat4Mul(a, b) {
  const out = new Array(16).fill(0);
  for (let col = 0; col < 4; col++) {
    for (let row = 0; row < 4; row++) {
      let s = 0;
      for (let k = 0; k < 4; k++) s += a[k * 4 + row] * b[col * 4 + k];
      out[col * 4 + row] = s;
    }
  }
  return out;
}

function mat4FromTRS(t = [0, 0, 0], r = [0, 0, 0, 1], s = [1, 1, 1]) {
  const [x, y, z, w] = r;
  const x2 = x + x, y2 = y + y, z2 = z + z;
  const xx = x * x2, xy = x * y2, xz = x * z2;
  const yy = y * y2, yz = y * z2, zz = z * z2;
  const wx = w * x2, wy = w * y2, wz = w * z2;
  return [
    (1 - (yy + zz)) * s[0], (xy + wz) * s[0], (xz - wy) * s[0], 0,
    (xy - wz) * s[1], (1 - (xx + zz)) * s[1], (yz + wx) * s[1], 0,
    (xz + wy) * s[2], (yz - wx) * s[2], (1 - (xx + yy)) * s[2], 0,
    t[0], t[1], t[2], 1,
  ];
}

function nodeLocalMat(n) {
  if (n.matrix) return n.matrix;
  return mat4FromTRS(n.translation, n.rotation, n.scale);
}

function transformPoint(m, p) {
  return [
    m[0] * p[0] + m[4] * p[1] + m[8] * p[2] + m[12],
    m[1] * p[0] + m[5] * p[1] + m[9] * p[2] + m[13],
    m[2] * p[0] + m[6] * p[1] + m[10] * p[2] + m[14],
  ];
}

function round4(v) {
  return Math.round(v * 10000) / 10000;
}

function readPositionVertices(gltf, buffers, accIndex) {
  const acc = gltf.accessors[accIndex];
  const bv = gltf.bufferViews[acc.bufferView];
  const buf = buffers[bv.buffer];
  const byteOffset = (bv.byteOffset || 0) + (acc.byteOffset || 0);
  const stride = bv.byteStride || 12;
  if (acc.componentType !== 5126 || acc.type !== 'VEC3') {
    throw new Error(`unexpected POSITION accessor format: ${acc.componentType}/${acc.type}`);
  }
  const verts = new Array(acc.count);
  for (let i = 0; i < acc.count; i++) {
    const o = byteOffset + i * stride;
    verts[i] = [buf.readFloatLE(o), buf.readFloatLE(o + 4), buf.readFloatLE(o + 8)];
  }
  return verts;
}

function measureGltf(gltf, assetDir) {
  const buffers = (gltf.buffers || []).map((b) => readFileSync(join(assetDir, b.uri)));
  const nodes = gltf.nodes || [];
  const meshes = gltf.meshes || [];
  const accs = gltf.accessors || [];
  const sceneIdx = gltf.scene ?? 0;
  const scene = (gltf.scenes || [])[sceneIdx] || { nodes: [] };

  let totalTris = 0;
  let totalVerts = 0;
  const sceneMin = [Infinity, Infinity, Infinity];
  const sceneMax = [-Infinity, -Infinity, -Infinity];
  const nodeReports = [];

  const stack = (scene.nodes || []).map((ni) => ({ ni, parent: mat4Identity() }));
  while (stack.length > 0) {
    const { ni, parent } = stack.pop();
    const node = nodes[ni];
    const world = mat4Mul(parent, nodeLocalMat(node));
    for (const ci of node.children || []) {
      stack.push({ ni: ci, parent: world });
    }
    if (node.mesh === undefined) continue;
    const mesh = meshes[node.mesh];
    let nTris = 0;
    let nVerts = 0;
    const nMin = [Infinity, Infinity, Infinity];
    const nMax = [-Infinity, -Infinity, -Infinity];
    const matNames = new Set();

    for (const prim of mesh.primitives || []) {
      const posAcc = prim.attributes.POSITION;
      const verts = readPositionVertices(gltf, buffers, posAcc);
      nVerts += verts.length;
      const ixCount = prim.indices !== undefined ? accs[prim.indices].count : verts.length;
      nTris += Math.floor(ixCount / 3);
      if (prim.material !== undefined && gltf.materials?.[prim.material]) {
        matNames.add(gltf.materials[prim.material].name || `mat_${prim.material}`);
      }
      for (const p of verts) {
        const wp = transformPoint(world, p);
        for (let k = 0; k < 3; k++) {
          if (wp[k] < nMin[k]) nMin[k] = wp[k];
          if (wp[k] > nMax[k]) nMax[k] = wp[k];
          if (wp[k] < sceneMin[k]) sceneMin[k] = wp[k];
          if (wp[k] > sceneMax[k]) sceneMax[k] = wp[k];
        }
      }
    }
    totalTris += nTris;
    totalVerts += nVerts;
    const dims = [round4(nMax[0] - nMin[0]), round4(nMax[1] - nMin[1]), round4(nMax[2] - nMin[2])];
    const pivot = [
      round4(-(nMin[0] + nMax[0]) * 0.5),
      round4(-nMin[1]),
      round4(-(nMin[2] + nMax[2]) * 0.5),
    ];
    nodeReports.push({
      name: node.name || `node_${ni}`,
      triangles: nTris,
      vertices: nVerts,
      dimensions_m: dims,
      bounds_min_m: nMin.map(round4),
      bounds_max_m: nMax.map(round4),
      pivot_offset_m: pivot,
      materials: [...matNames],
    });
  }

  nodeReports.sort((a, b) => a.name.localeCompare(b.name));

  const dimensions_m = [
    round4(sceneMax[0] - sceneMin[0]),
    round4(sceneMax[1] - sceneMin[1]),
    round4(sceneMax[2] - sceneMin[2]),
  ];
  const pivot_offset_m = [
    round4(-(sceneMin[0] + sceneMax[0]) * 0.5),
    round4(-sceneMin[1]),
    round4(-(sceneMin[2] + sceneMax[2]) * 0.5),
  ];

  const materials = (gltf.materials || []).map((m, idx) => {
    const pbr = m.pbrMetallicRoughness || {};
    const texUri = (ref) => {
      if (!ref) return null;
      const tex = gltf.textures?.[ref.index];
      const img = tex !== undefined ? gltf.images?.[tex.source] : null;
      return img?.uri || null;
    };
    return {
      name: m.name || `mat_${idx}`,
      alpha_mode: m.alphaMode || 'OPAQUE',
      alpha_cutoff: m.alphaCutoff ?? 0.5,
      double_sided: Boolean(m.doubleSided),
      base_color: pbr.baseColorFactor || [1, 1, 1, 1],
      metallic: pbr.metallicFactor ?? 1.0,
      roughness: pbr.roughnessFactor ?? 1.0,
      albedo_tex: texUri(pbr.baseColorTexture),
      normal_tex: texUri(m.normalTexture),
      orm_tex: texUri(pbr.metallicRoughnessTexture),
      occlusion_tex: texUri(m.occlusionTexture),
    };
  });

  return {
    triangles: totalTris,
    vertices: totalVerts,
    dimensions_m,
    bounds_min_m: sceneMin.map(round4),
    bounds_max_m: sceneMax.map(round4),
    pivot_offset_m,
    nodes: nodeReports,
    materials,
  };
}

function classifyRole(relPath) {
  if (relPath.endsWith('.gltf')) return 'gltf';
  if (relPath.endsWith('.bin')) return 'bin';
  const low = relPath.toLowerCase();
  if (low.includes('_diff_')) return 'albedo';
  if (low.includes('_nor_gl_')) return 'normal';
  if (low.includes('_arm_')) return 'orm';
  if (low.includes('_rough_')) return 'roughness';
  if (low.includes('_alpha_')) return 'alpha';
  return 'texture';
}

function parseRootArg() {
  const args = process.argv.slice(2);
  for (let i = 0; i < args.length; i++) {
    if (args[i] === '--root' && args[i + 1]) {
      return resolve(args[i + 1]);
    }
  }
  if (process.env.EO_PARK_MODELS_ROOT) {
    return resolve(process.env.EO_PARK_MODELS_ROOT);
  }
  return externalFolder('park-models');
}

async function main() {
  const root = parseRootArg();
  checkTarget(root, 'park-models');
  mkdirSync(root, { recursive: true });
  console.log(`Target folder: ${root}`);
  console.log(`Fetching ${CATALOG.length} CC0 1.0 Poly Haven 2K models...`);

  const assets = [];
  let grandTotalBytes = 0;

  for (const spec of CATALOG) {
    const { id } = spec;
    console.log(`\n[${id}] (${spec.slot})`);
    const info = await getJson(`https://api.polyhaven.com/info/${id}`);
    const filesApi = await getJson(`https://api.polyhaven.com/files/${id}`);
    const gltfEntry = filesApi.gltf?.['2k']?.gltf;
    if (!gltfEntry) {
      throw new Error(`${id}: missing 2k gltf entry on Poly Haven`);
    }

    const assetDir = join(root, id);
    const gltfName = decodeURIComponent(new URL(gltfEntry.url).pathname.split('/').pop());
    const gltfRel = `${id}/${gltfName}`;
    const gltfDest = join(root, gltfRel);

    const fileRecords = [];
    const textureInfo = [];

    // 1. Primary .gltf JSON
    const gltfRes = await fetchFile(gltfEntry.url, gltfDest, gltfEntry.size, gltfEntry.md5);
    const gltfSha = sha256(gltfRes.buf);
    fileRecords.push({
      role: 'gltf',
      path: gltfRel,
      resolution: '2k',
      url: gltfEntry.url,
      bytes: gltfRes.buf.length,
      sha256: gltfSha,
      md5: gltfEntry.md5,
    });
    console.log(`  gltf: ${gltfRel} (${gltfRes.buf.length} B${gltfRes.cached ? ', cached' : ''})`);

    // 2. All glTF include sidecars (.bin + 2K textures)
    const includes = Object.entries(gltfEntry.include || {}).sort(([a], [b]) => a.localeCompare(b));
    for (const [incRel, meta] of includes) {
      if (incRel.startsWith('/') || incRel.includes('..')) {
        throw new Error(`${id}: unsafe include path ${incRel}`);
      }
      const rel = `${id}/${incRel}`;
      const dest = join(root, rel);
      const r = await fetchFile(meta.url, dest, meta.size, meta.md5);
      const ext = incRel.slice(incRel.lastIndexOf('.')).toLowerCase();
      const imgMeta = inspectImage(r.buf, ext);
      if (imgMeta) {
        textureInfo.push({ path: incRel, ...imgMeta });
      }
      fileRecords.push({
        role: classifyRole(incRel),
        path: rel,
        resolution: '2k',
        url: meta.url,
        bytes: r.buf.length,
        sha256: sha256(r.buf),
        md5: meta.md5,
      });
      console.log(`  sidecar: ${rel} (${(r.buf.length / 1024).toFixed(0)} KB${imgMeta ? ` ${imgMeta.width}x${imgMeta.height} ${imgMeta.sof || imgMeta.format}` : ''}${r.cached ? ', cached' : ''})`);
    }

    // 3. Optional separate 2K PNG alpha mask for alphaMode=MASK foliage models
    //    (Poly Haven strips alpha when exporting 2K JPEG diffuse maps in glTF).
    let alphaOverlay = null;
    if (spec.alphaKey) {
      const alphaPng = filesApi[spec.alphaKey]?.['2k']?.png;
      if (!alphaPng) {
        throw new Error(`${id}: missing ${spec.alphaKey}[2k].png on Poly Haven`);
      }
      const alphaBase = decodeURIComponent(new URL(alphaPng.url).pathname.split('/').pop());
      const incRel = `textures/${alphaBase}`;
      const rel = `${id}/${incRel}`;
      const dest = join(root, rel);
      const r = await fetchFile(alphaPng.url, dest, alphaPng.size, alphaPng.md5);
      const imgMeta = inspectImage(r.buf, '.png');
      textureInfo.push({ path: incRel, ...imgMeta });
      fileRecords.push({
        role: 'alpha',
        material: spec.alphaMaterial,
        path: rel,
        resolution: '2k',
        url: alphaPng.url,
        bytes: r.buf.length,
        sha256: sha256(r.buf),
        md5: alphaPng.md5,
      });
      alphaOverlay = { material: spec.alphaMaterial, path: incRel };
      console.log(`  alpha: ${rel} (${(r.buf.length / 1024).toFixed(0)} KB ${imgMeta.width}x${imgMeta.height} png${r.cached ? ', cached' : ''})`);
    }

    // 4. Parse & measure exact geometry bounds, triangle counts, and per-node breakdowns
    const gltfJson = JSON.parse(gltfRes.buf.toString('utf8'));
    const geom = measureGltf(gltfJson, assetDir);
    if (alphaOverlay) {
      for (const m of geom.materials) {
        if (m.name === alphaOverlay.material) {
          m.alpha_tex = alphaOverlay.path;
        }
      }
    }

    const totalAssetBytes = fileRecords.reduce((s, f) => s + f.bytes, 0);
    grandTotalBytes += totalAssetBytes;

    const authors = Object.keys(info.authors || {});
    if (authors.length === 0) throw new Error(`${id}: missing Poly Haven authors`);

    assets.push({
      source: 'polyhaven',
      id,
      slot: spec.slot,
      name: info.name,
      category: spec.category,
      use: spec.use,
      page: `https://polyhaven.com/a/${id}`,
      authors,
      licence: 'CC0-1.0',
      url: gltfEntry.url,
      path: gltfRel,
      bytes: totalAssetBytes,
      sha256: gltfSha,
      triangles: geom.triangles,
      vertices: geom.vertices,
      dimensions_m: geom.dimensions_m,
      bounds_min_m: geom.bounds_min_m,
      bounds_max_m: geom.bounds_max_m,
      pivot_offset_m: geom.pivot_offset_m,
      multi_node: Boolean(spec.multiNode),
      recommended_nodes: spec.recommendedNodes || null,
      nodes: geom.nodes,
      materials: geom.materials,
      textures: textureInfo,
      files: fileRecords,
    });

    console.log(
      `  measured: ${geom.triangles} tris, ${geom.vertices} verts, dims=[${geom.dimensions_m.join(', ')}]m, min_y=${geom.bounds_min_m[1]}m, pivot_off=[${geom.pivot_offset_m.join(', ')}]m, nodes=${geom.nodes.length}`
    );
  }

  const manifest = {
    schema: 1,
    generatedBy: 'native/tools/fetch-park-models.mjs',
    licence: 'CC0-1.0',
    rootEnv: 'EO_PARK_MODELS_ROOT',
    note:
      'Optional CC0 1.0 Poly Haven 2K scanned botanical & park micro-clutter glTF models for Golden Gate Park (--park-aaa-assets). Downloaded into git-ignored external/park-models/ via `python3 scripts/setup-assets.py --only park-models` or `node native/tools/fetch-park-models.mjs`. Every file is verified by exact byte size and SHA-256 before loading.',
    downloadedBytes: grandTotalBytes,
    assets,
  };

  writeFileSync(MANIFEST_PATH, JSON.stringify(manifest, null, 2) + '\n', 'utf8');
  console.log(`\nWrote ${MANIFEST_PATH}`);
  console.log(`Total: ${assets.length} models, ${(grandTotalBytes / 1e6).toFixed(2)} MB across ${assets.reduce((s, a) => s + a.files.length, 0)} verified files.`);
}

main().catch((err) => {
  console.error(err);
  process.exit(1);
});
