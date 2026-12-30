'use strict';

// Run with NODE_PATH pointing at the existing Playwright package.
// Optional arguments are the local HTML file and screenshot directory.
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const { fileURLToPath, pathToFileURL } = require('node:url');
const { chromium } = require('playwright');

const entry = process.argv[2] || path.join(__dirname, 'index.html');
const html = entry.startsWith('file:') ? fileURLToPath(entry) : path.resolve(entry);
const url = pathToFileURL(html).href;
const screenshots = path.resolve(process.argv[3] || path.dirname(html));
const floor = { building: '266146886', level: 1 };
const bedroom = { ...floor, room: 'bedroom-storey' };
const bed = { ...bedroom, object: 'double-bed' };
const shop = { building: 'sf-building-124890326', level: 0, room: 'shop' };
const chair = { ...shop, object: 'seat-0' };
const neighbor = { ...shop, object: 'seat-1' };
const owner = { resident: 8 };
const addressFields = ['building', 'level', 'room', 'object', 'part'];

function sameAddress(a, b) {
  return addressFields.every(field => a[field] === b[field]);
}

function inventoryNode(data, at) {
  const site = data.buildings.find(building => building.id === at.building);
  assert.ok(site, 'Missing site ' + at.building);
  const node = site.nodes.find(candidate => sameAddress(candidate.at, at));
  assert.ok(node, 'Missing inventory entry ' + JSON.stringify(at));
  return node;
}

function checkTag(doc, node) {
  const tag = doc.tags.find(candidate => sameAddress(candidate.at, node.at));
  assert.ok(tag, 'Missing saved tag ' + JSON.stringify(node.at));
  assert.deepEqual(tag.at, node.at);
  const witness = { kind: node.kind };
  if (node.asset != null) witness.asset = node.asset;
  if (node.plan != null) witness.plan = node.plan;
  assert.deepEqual(tag.expect, witness);
  return tag;
}

async function openEditor(browser, blockStorage = false, mock = null) {
  const context = await browser.newContext({
    acceptDownloads: true,
    serviceWorkers: 'block',
    viewport: { width: 1410, height: 1000 }
  });
  const errors = [];
  const page = await context.newPage();
  page.setDefaultTimeout(4000);
  page.on('pageerror', error => errors.push(error.message));
  const address = mock ? 'http://127.0.0.1:1/' : url;
  // Allow only the local editor and its same-directory resources.
  await context.route('**/*', route => {
    const target = new URL(route.request().url());
    if (mock) {
      if (target.href === address) {
        const body = mock.html.replace(/(<script type="application\/json" id="data">)[\s\S]*?(<\/script>)/,
          (_, start, end) => start + JSON.stringify(mock.data).replaceAll('<', '\\u003c') + end);
        return route.fulfill({ contentType: 'text/html', body });
      }
      if (target.href === address + 'publish') return mock.publish(route);
      return route.abort();
    }
    if (target.protocol === 'file:' && path.dirname(fileURLToPath(target)) === path.dirname(html)) {
      return route.continue();
    }
    return route.abort();
  });
  if (blockStorage) {
    await page.addInitScript(() => {
      Object.defineProperty(window, 'localStorage', {
        get() { throw new DOMException('Storage denied', 'SecurityError'); }
      });
    });
  }
  await page.goto(address);
  await page.getByTestId('building').waitFor();
  const data = JSON.parse(await page.locator('#data').textContent());
  const field = name => page.getByTestId(name);
  const select = async (name, value) => {
    const chosen = await field(name).selectOption(String(value));
    assert.deepEqual(chosen, [String(value)], 'Select ' + name);
  };
  const target = async at => {
    await select('building', at.building);
    await select('level', at.level);
    if (at.room) await select('room', at.room);
    if (at.object) await select('object', at.object);
    if (at.part) await select('part', at.part);
  };
  const status = async state => {
    await page.locator('[data-testid="status"][data-state="' + state + '"]').waitFor();
    assert.ok((await field('status').innerText()).trim(), 'Empty status for ' + state);
  };
  const save = async (state = 'saved') => {
    if (state !== 'error' || await field('save').isEnabled()) await field('save').click();
    await status(state);
  };
  const decide = async (resident, action, allowed) => {
    await select('actor', resident);
    await select('check-action', action);
    assert.equal(await field('decision').getAttribute('data-allowed'), String(allowed),
      'Resident ' + resident + ' ' + action + ' should be ' + (allowed ? 'allowed' : 'denied'));
  };
  const exportDraft = async (button = 'export') => {
    const [download] = await Promise.all([
      page.waitForEvent('download'),
      field(button).click()
    ]);
    const chunks = [];
    for await (const chunk of await download.createReadStream()) chunks.push(chunk);
    const doc = JSON.parse(Buffer.concat(chunks).toString('utf8'));
    assert.equal(doc.version, 1);
    const inventory = mock ? mock.data : data;
    assert.deepEqual(doc.scope, inventory.scope);
    const byResident = (a, b) => a.resident - b.resident;
    assert.deepEqual([...doc.actors].sort(byResident),
      inventory.actors.map(({ resident, household }) => ({ resident, household })).sort(byResident));
    return doc;
  };
  const importDraft = async (doc, state) => {
    await field('import').setInputFiles({
      name: 'draft.json',
      mimeType: 'application/json',
      buffer: Buffer.from(JSON.stringify(doc))
    });
    await page.waitForFunction(() => !document.getElementById('import').value);
    await status(state);
  };
  return { page, data, errors, field, select, target, status, save, decide, exportDraft, importDraft };
}

async function capture(page, widths) {
  for (const width of widths) {
    await page.setViewportSize({ width, height: 1000 });
    await page.evaluate(() => document.fonts.ready);
    const overflow = await page.evaluate(() =>
      Math.max(document.body.scrollWidth, document.documentElement.scrollWidth)
      - document.documentElement.clientWidth
    );
    assert.ok(overflow <= 0, width + 'px viewport has ' + overflow + 'px horizontal overflow');
    await page.screenshot({ path: path.join(screenshots, 'check-' + width + '.png'), fullPage: true });
  }
}

async function verify(browser) {
  const editor = await openEditor(browser);
  const { page, data, field, select, target, save, decide, exportDraft } = editor;
  const house = data.buildings.find(site => site.id === floor.building);
  assert.match(house.name, /\b21 Beaver Street\b/i);
  const levelNode = inventoryNode(data, floor);
  const roomNode = inventoryNode(data, bedroom);
  const bedNode = inventoryNode(data, bed);
  const seatNode = inventoryNode(data, chair);
  const neighborNode = inventoryNode(data, neighbor);
  assert.ok(seatNode.asset);
  assert.equal(seatNode.asset, neighborNode.asset);
  assert.ok(bedNode.possible.includes('sleep'));
  assert.ok(seatNode.possible.includes('sit'));
  const resident = data.actors.find(actor => actor.resident === owner.resident);
  assert.ok(resident, 'Missing resident 8');
  const other = data.actors.find(actor => actor.household !== resident.household);
  assert.ok(other, 'Need an unrelated resident');
  const worker = data.actors.find(actor => actor.resident !== resident.resident && actor.resident !== other.resident);
  assert.ok(worker, 'Need an independent employee');
  assert.deepEqual(data.document.tags, []);

  await target(floor);
  await select('owner', 'resident:8');
  assert.equal(await field('access').inputValue(), 'private');
  await save();
  const floorOnly = await exportDraft();
  assert.equal(floorOnly.tags.length, 1);
  const levelTag = checkTag(floorOnly, levelNode);
  assert.deepEqual(levelTag.owner, owner);
  assert.equal(levelTag.access, 'private');
  await decide(owner.resident, 'enter', true);
  await decide(other.resident, 'enter', false);
  await target(bedroom);
  assert.match(await page.locator('label:has(#residents)').innerText(), /Lives here · proposed/);
  assert.match(await page.locator('label:has(#workers)').innerText(), /Works here · proposed/);
  await select('residents', 'resident:' + other.resident);
  await select('workers', 'resident:' + worker.resident);
  assert.equal(await field('access').inputValue(), 'private');
  await save();
  const roomTag = checkTag(await exportDraft(), roomNode);
  assert.deepEqual(roomTag.residents, [{ resident: other.resident }]);
  assert.deepEqual(roomTag.workers, [worker.resident]);
  assert.equal(roomTag.owner, undefined);
  await decide(other.resident, 'enter', false);
  await decide(worker.resident, 'enter', false);
  await decide(owner.resident, 'enter', false);
  await target(floor);
  await select('allow', 'resident:' + other.resident);
  await select('allow', 'resident:' + worker.resident);
  await save();
  await target(bed);
  await decide(other.resident, 'sleep', true);
  await decide(worker.resident, 'sleep', true);
  await decide(owner.resident, 'sleep', false);
  await field('undo').click();
  await decide(worker.resident, 'sleep', false);
  await field('undo').click();
  assert.deepEqual(await exportDraft(), floorOnly);
  console.log('PASS a room resident and employee both require access through the private floor');
  await target(bed);
  await decide(owner.resident, 'sleep', true);
  assert.match(await field('decision').innerText(), /Allowed by draft/);
  assert.match(await field('decision').innerText(), /physical contact remain unverified/);
  await decide(other.resident, 'sleep', false);
  const marker = page.locator('#plan g[data-anchor-object="double-bed"]');
  const placement = house.geometry.placements.find(p => p.id === bed.object && p.level === bed.level);
  assert.equal(await marker.getAttribute('transform'), 'translate(' + placement.at[0] + ' ' + -placement.at[1] + ')');
  assert.equal(await marker.getAttribute('data-anchor-kind'), 'Bed');
  assert.equal(await marker.getAttribute('aria-pressed'), 'true');
  assert.ok(await marker.locator('.item-symbol').isVisible());
  assert.match(await page.locator('#plan .anchor-note').innerText(), /anchors, not footprints/);
  await field('floor-item').selectOption({ label: 'Bedside Lamp' });
  assert.equal(await field('object').inputValue(), 'bedside-lamp');
  await field('floor-item').selectOption({ label: 'Bedside Table' });
  assert.equal(await field('object').inputValue(), 'bedside-table');
  await field('floor-item').selectOption({ label: 'Double Bed' });
  assert.deepEqual(await exportDraft(), floorOnly);
  await capture(page, [1410, 390, 320]);
  await select('access', 'public');
  await save();
  const withBed = await exportDraft();
  assert.equal(withBed.tags.length, 2);
  assert.equal(checkTag(withBed, bedNode).access, 'public');
  await decide(other.resident, 'sleep', false);
  await field('undo').click();
  assert.deepEqual(await exportDraft(), floorOnly);
  console.log('PASS 21 Beaver Street level 1 access, public bed under private floor, undo and layouts');

  await target(chair);
  assert.equal(await page.locator('#plan g[data-anchor-object="seat-0"]').getAttribute('data-anchor-kind'), 'Seat');
  await select('owner', 'resident:8');
  await field('action-sit').uncheck();
  await field('action-sit').check();
  await save();
  const seated = await exportDraft();
  assert.equal(seated.tags.length, 2);
  const sitTag = checkTag(seated, seatNode);
  assert.deepEqual(sitTag.owner, owner);
  assert.equal(sitTag.access, 'private');
  assert.ok(sitTag.actions.includes('sit'));
  await decide(owner.resident, 'sit', true);
  await decide(other.resident, 'sit', false);
  await target(neighbor);
  await decide(other.resident, 'sit', true);
  assert.equal(await field('owner').inputValue(), '');
  console.log('PASS identical café asset, independent access on seat-0 and seat-1');
  for (const site of data.buildings.filter(b => !b.geometry?.levels?.length || b.geometry.plan?.endsWith('bay-market'))) {
    await select('building', site.id);
    assert.equal(await page.locator('#floorname').innerText(), site.name);
    assert.match(await page.locator('#source').innerText(), site.geometry?.levels?.length ? /Retail plan/ : /Catalog address only/);
    assert.match(await page.locator('label:has(#residents)').innerText(), /proposed/);
    if (!site.geometry?.levels?.length) assert.equal(await page.locator('#plan svg').count(), 0);
  }
  assert.deepEqual(await exportDraft(), seated);

  await target(chair);
  await field('action-grab').check();
  await decide(owner.resident, 'grab', false);
  assert.match(await field('decision').innerText(), /mass/i);
  assert.equal(await field('mass').inputValue(), '');
  assert.equal(await field('hands').inputValue(), '');
  await field('mass').fill('');
  for (const axis of ['x', 'y', 'z']) await field('grip-' + axis).fill('');
  await save('error');
  assert.deepEqual(await exportDraft(), seated);
  await field('mass').fill('4.5');
  assert.match(await field('decision').innerText(), /hands/i);
  await select('hands', 2);
  await field('grip-x').fill('0.125');
  await field('grip-y').fill('0.5');
  assert.match(await field('decision').innerText(), /grip/i);
  await target(neighbor);
  await page.locator('#category').fill('Spare chair');
  await target(chair);
  assert.equal(await field('mass').inputValue(), '4.5');
  assert.equal(await field('hands').inputValue(), '2');
  assert.equal(await field('grip-x').inputValue(), '0.125');
  assert.equal(await field('grip-y').inputValue(), '0.5');
  assert.equal(await field('grip-z').inputValue(), '');
  assert.ok(await field('action-grab').isChecked());
  await page.reload();
  await target(neighbor);
  assert.equal(await page.locator('#category').inputValue(), 'Spare chair');
  await field('discard').click();
  assert.equal(await page.locator('#category').inputValue(), '');
  await target(chair);
  assert.equal(await field('mass').inputValue(), '4.5');
  assert.equal(await field('grip-z').inputValue(), '');
  console.log('PASS unfinished edits survive selection changes and a reload, with independent discard');
  await save('error');
  assert.deepEqual(await exportDraft(), seated);
  await field('grip-z').fill('-0.25');
  await field('mass').fill('0');
  await save('error');
  assert.deepEqual(await exportDraft(), seated);
  await field('mass').fill('4.5');
  await save();
  const draft = await exportDraft();
  const pickupTag = checkTag(draft, seatNode);
  assert.ok(pickupTag.actions.includes('grab'));
  assert.deepEqual(pickupTag.pickup, { mass_kg: 4.5, hands: 2, grip_m: [0.125, 0.5, -0.25] });
  await decide(owner.resident, 'grab', false);
  assert.match(await field('decision').innerText(), /verified pickup/i);
  await decide(owner.resident, 'sit', true);
  await field('action-grab').uncheck();
  await save();
  const withoutGrab = checkTag(await exportDraft(), seatNode);
  assert.ok(!withoutGrab.actions.includes('grab'));
  assert.equal(withoutGrab.pickup, undefined);
  await field('undo').click();
  assert.deepEqual(await exportDraft(), draft);
  console.log('PASS explicit mass and grip, static chair denial, removing and undoing pickup');

  await page.reload();
  assert.deepEqual(await exportDraft(), draft);
  await target(chair);
  await decide(other.resident, 'sit', false);
  await decide(owner.resident, 'grab', false);
  assert.deepEqual(editor.errors, []);

  const fresh = await openEditor(browser);
  assert.deepEqual(await fresh.exportDraft(), data.document);
  await fresh.importDraft(draft, 'imported');
  assert.deepEqual(await fresh.exportDraft(), draft);
  const reversed = { ...draft, actors: [...draft.actors].reverse() };
  await fresh.importDraft(reversed, 'imported');
  assert.deepEqual(await fresh.exportDraft(), reversed);
  await fresh.importDraft(draft, 'imported');
  const changedHouseholds = draft.actors.map(a =>
    a.resident === resident.resident ? { ...a, household: other.household } : a);
  const invalid = [
    { ...draft, scope: { ...draft.scope, seed: draft.scope.seed ^ 1 } },
    { ...draft, scope: { ...draft.scope, world: draft.scope.world + 1 } },
    { ...draft, scope: { ...draft.scope, map: 'another-map' } },
    { ...draft, actors: undefined },
    { ...draft, actors: draft.actors.slice(1) },
    { ...draft, actors: [draft.actors[1], ...draft.actors.slice(1)] },
    { ...draft, actors: changedHouseholds }
  ];
  for (const wrongSave of invalid) {
    await fresh.importDraft({ ...wrongSave, tags: [] }, 'error');
    assert.deepEqual(await fresh.exportDraft(), draft);
  }
  await fresh.page.reload();
  assert.deepEqual(await fresh.exportDraft(), draft);
  assert.deepEqual(fresh.errors, []);
  console.log('PASS reload, clean-context import and atomic rejection of changed scope and roster');

  const blocked = await openEditor(browser, true);
  await blocked.target(floor);
  await blocked.select('owner', 'resident:8');
  await blocked.save('error');
  assert.deepEqual(await blocked.exportDraft(), floorOnly);
  await blocked.page.reload();
  assert.deepEqual(await blocked.exportDraft(), data.document);
  assert.deepEqual(blocked.errors, []);
  console.log('PASS denied storage retains an exportable session draft and reloads cleanly');
  await verifyRevisions(browser, data, draft, floorOnly);
}

async function verifyRevisions(browser, data, draft, floorOnly) {
  // Every request is intercepted in memory. The test never contacts a server.
  const requests = [];
  const mock = {
    html: fs.readFileSync(html, 'utf8'),
    data: { ...data, revision: 'empty', session: 'local-test' },
    publish(route) {
      const request = route.request();
      assert.equal(request.method(), 'POST');
      assert.equal(request.headers()['x-property-session'], mock.data.session);
      const body = request.postDataJSON();
      requests.push(body);
      if (body.revision !== mock.data.revision) {
        return route.fulfill({ status: 409, json: { error: 'Revision changed' } });
      }
      mock.data.document = body.document;
      mock.data.revision = String(requests.length).repeat(64);
      return route.fulfill({ json: { revision: mock.data.revision } });
    }
  };
  const editor = await openEditor(browser, false, mock);
  const { page, field, target, status, importDraft, exportDraft } = editor;
  await importDraft(draft, 'imported');
  await target(chair);
  await field('mass').fill('');
  await target(floor);
  await field('publish').click();
  await status('error');
  assert.equal(requests.length, 0, 'An unfinished edit on another target must block publication');
  await target(chair);
  await field('discard').click();
  mock.data.document = floorOnly;
  mock.data.revision = 'a'.repeat(64);
  await field('publish').click();
  await status('error');
  assert.deepEqual(requests[0], { revision: 'empty', document: draft });
  assert.deepEqual(mock.data.document, floorOnly);
  await page.reload();
  assert.deepEqual(await exportDraft(), floorOnly);
  assert.deepEqual(await exportDraft('recovery'), draft);
  await importDraft(draft, 'imported');
  await field('publish').click();
  await status('saved');
  assert.deepEqual(requests[1], { revision: 'a'.repeat(64), document: draft });
  await importDraft(floorOnly, 'imported');
  await field('publish').click();
  await status('saved');
  assert.deepEqual(requests[2], { revision: '2'.repeat(64), document: floorOnly });
  await page.reload();
  assert.deepEqual(await exportDraft(), floorOnly);
  await target(chair);
  await editor.select('owner', 'resident:8');
  mock.data.actors = mock.data.actors.map(actor => actor.resident === owner.resident
    ? { ...actor, household: actor.household + 1 } : actor);
  mock.data.document = { ...floorOnly, actors: mock.data.actors };
  await page.reload();
  await status('error');
  assert.deepEqual(await exportDraft(), mock.data.document);
  await target(chair);
  assert.equal(await field('owner').inputValue(), '', 'Old edits must not cross a changed household roster');
  assert.deepEqual(editor.errors, []);
  console.log('PASS stale revisions cannot replace newer rules, recovery is explicit, publishes advance the base');
}

async function main() {
  const options = {
    headless: true,
    args: ['--disable-gpu', '--disable-background-networking', '--disable-sync',
      '--host-resolver-rules=MAP * ~NOTFOUND']
  };
  if (!fs.existsSync(chromium.executablePath())) options.channel = 'msedge';
  else options.executablePath = chromium.executablePath();
  const browser = await chromium.launch(options);
  try {
    fs.mkdirSync(screenshots, { recursive: true });
    await verify(browser);
  } finally {
    await browser.close();
  }
}

main().catch(error => {
  console.error(error);
  process.exitCode = 1;
});
