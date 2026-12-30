'use strict';

// node server-test.cjs <absolute inventory.json> <absolute property_tags.exe>
// Only the inventory copy and this test's temporary save directory are used.
const assert = require('node:assert/strict');
const { spawn } = require('node:child_process');
const crypto = require('node:crypto');
const { once } = require('node:events');
const fs = require('node:fs');
const http = require('node:http');
const os = require('node:os');
const path = require('node:path');

const host = '127.0.0.1:47848';
const origin = 'http://' + host;
const hash = bytes => crypto.createHash('sha256').update(bytes).digest('hex');

function request(method, url, data, headers = {}) {
  return new Promise((resolve, reject) => {
    const body = data === undefined ? undefined : JSON.stringify(data);
    const req = http.request({
      hostname: '127.0.0.1', port: 47848, method, path: url, agent: false,
      headers: { host, ...headers }
    }, res => {
      const chunks = [];
      let size = 0;
      res.on('data', bytes => {
        size += bytes.length;
        if (size > 80 * 1024 * 1024) res.destroy(new Error('Unexpected response size.'));
        else chunks.push(bytes);
      });
      res.on('error', reject);
      res.on('end', () => resolve({ status: res.statusCode, body: Buffer.concat(chunks).toString('utf8') }));
    });
    req.on('error', reject);
    req.setTimeout(15000, () => req.destroy(new Error('Studio request timed out.')));
    req.end(body);
  });
}

async function page(url = '/') {
  const response = await request('GET', url);
  assert.equal(response.status, 200, response.body.slice(0, 160));
  const match = response.body.match(/<script type="application\/json" id="data">([^<]*)<\/script>/);
  assert.ok(match, 'Missing embedded inventory.');
  return JSON.parse(match[1]);
}

async function exercise(root, original) {
  const start = await page();
  assert.equal(start.revision, 'empty');
  assert.match(start.session, /^[0-9a-f]{64}$/);
  assert.deepEqual(start.document, original.document);
  assert.deepEqual(start.buildings, original.buildings);
  const { map, world, seed } = start.scope;
  const name = [map, world, seed].join('-');
  const save = path.join(root, 'saves', name + '.json');
  const headers = { origin, 'x-property-session': start.session, 'content-type': 'application/json' };
  const publish = (revision, document, override = {}) =>
    request('POST', '/publish', { revision, document }, { ...headers, ...override });
  const node = start.buildings.flatMap(site => site.nodes).find(n => n.at.level == null);
  assert.ok(node, 'Inventory needs a building node.');
  const expect = { kind: node.kind };
  for (const key of ['asset', 'plan']) if (node[key] != null) expect[key] = node[key];
  const tag = { at: node.at, expect, category: 'Test office' };
  const first = { ...start.document, tags: [tag] };

  assert.equal((await request('GET', '/', undefined, { host: 'localhost:47848' })).status, 403);
  assert.equal((await request('GET', '/saves/' + name + '.json')).status, 404);
  assert.equal((await request('GET', '/inventory.json')).status, 404);
  assert.equal((await request('POST', '/publish', { revision: 'empty', document: first },
    { 'content-type': 'application/json', 'x-property-session': start.session })).status, 403);
  assert.equal((await publish('empty', first, { origin: 'http://localhost:47848' })).status, 403);
  assert.equal((await publish('empty', first, { 'x-property-session': 'invalid' })).status, 403);
  assert.equal((await publish('empty', first, { 'content-type': 'text/plain' })).status, 415);
  assert.equal((await request('POST', '/publish', { revision: 'empty', document: first, path: '../x' }, headers)).status, 400);
  assert.ok(!fs.existsSync(save));

  const written = await publish('empty', first);
  assert.equal(written.status, 200, written.body);
  const bytes = fs.readFileSync(save);
  const revision = hash(bytes);
  assert.deepEqual(JSON.parse(written.body), { revision });
  const reopened = await page('/index.html');
  assert.equal(reopened.revision, revision);
  assert.deepEqual(reopened.document, JSON.parse(bytes));
  assert.deepEqual(reopened.document.tags, [{ ...tag, access: 'inherit' }]);

  const wrongActor = structuredClone(first);
  wrongActor.actors[0].household ^= 1;
  const wrongSeed = { ...first, scope: { ...first.scope, seed: seed === 0 ? 1 : seed - 1 } };
  assert.equal((await publish(revision, wrongActor)).status, 422);
  assert.equal((await publish(revision, wrongSeed)).status, 422);
  assert.equal((await publish('empty', start.document)).status, 409);
  assert.deepEqual(fs.readFileSync(save), bytes);

  const next = ['Test room', 'Test lobby'].map(category => ({
    ...first, tags: [{ ...tag, category }]
  }));
  const replies = await Promise.all(next.map(doc => publish(revision, doc)));
  assert.deepEqual(replies.map(r => r.status).sort(), [200, 409]);
  const winner = replies.findIndex(r => r.status === 200);
  const final = await page();
  assert.equal(final.revision, hash(fs.readFileSync(save)));
  assert.equal(final.revision, JSON.parse(replies[winner].body).revision);
  assert.equal(final.document.tags[0].category, next[winner].tags[0].category);
  assert.deepEqual(fs.readFileSync(path.join(root, 'saves', 'revisions', name + '-' + revision + '.json')), bytes);
  assert.equal((await publish(revision, start.document)).status, 409);
  assert.deepEqual(fs.readdirSync(path.dirname(save)).sort(), [name + '.json', 'revisions'].sort());
  console.log('PASS loopback, origin and session checks, canonical save and reload, roster and seed refusal, stale and concurrent writes, revision history');
}

async function main() {
  const [, , source, verifier] = process.argv;
  assert.ok(process.argv.length === 4 && path.isAbsolute(source) && path.isAbsolute(verifier),
    'Pass an absolute inventory and verifier path.');
  const root = fs.mkdtempSync(path.join(os.tmpdir(), 'eo-property-studio-'));
  let child, stopped;
  try {
    const inventory = path.join(root, 'inventory.json');
    fs.copyFileSync(source, inventory, fs.constants.COPYFILE_EXCL);
    const original = JSON.parse(fs.readFileSync(inventory, 'utf8'));
    child = spawn(process.execPath, [path.join(__dirname, 'serve.cjs'), inventory, verifier, '47848'], {
      cwd: root, windowsHide: true, shell: false, stdio: ['ignore', 'pipe', 'inherit']
    });
    stopped = once(child, 'close');
    let log = '';
    const ready = new Promise((resolve, reject) => {
      child.stdout.setEncoding('utf8');
      child.stdout.on('data', line => {
        log += line;
        if (log.includes('Property studio ' + origin + '/')) resolve();
      });
      child.once('error', reject);
      child.once('close', code => reject(new Error('Studio stopped before listening: ' + code)));
    });
    const timer = setTimeout(() => child.kill('SIGKILL'), 15000);
    try {
      await ready;
    } finally {
      clearTimeout(timer);
    }
    await exercise(root, original);
  } finally {
    if (child) {
      if (child.exitCode === null && child.signalCode === null) child.kill('SIGKILL');
      await stopped.catch(() => {});
    }
    fs.rmSync(root, { recursive: true, force: true, maxRetries: 3 });
  }
}

main().catch(error => {
  console.error(error);
  process.exitCode = 1;
});
