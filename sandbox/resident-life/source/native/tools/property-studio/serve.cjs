'use strict';

// Local authoring only. The CLI fixes the inventory and executable once.
// Requests can supply a document, never a filename or a command.
const { spawn } = require('node:child_process');
const crypto = require('node:crypto');
const fs = require('node:fs');
const http = require('node:http');
const path = require('node:path');
const { TextDecoder } = require('node:util');
const { render } = require('./build.cjs');

const MAX_DOCUMENT = 4 * 1024 * 1024;
const MAX_BODY = MAX_DOCUMENT + 1024;
const MAX_INVENTORY = 64 * 1024 * 1024 - 1;
const decoder = new TextDecoder('utf-8', { fatal: true });
const digest = bytes => crypto.createHash('sha256').update(bytes).digest('hex');
const token = () => crypto.randomBytes(32).toString('hex');

class Refusal extends Error {
  constructor(status, message) {
    super(message);
    this.status = status;
  }
}

function file(name, limit, optional = false) {
  let stat;
  try {
    stat = fs.lstatSync(name);
  } catch (error) {
    if (optional && error.code === 'ENOENT') return null;
    throw error;
  }
  if (!stat.isFile() || stat.size > limit || stat.nlink !== 1) {
    throw new Refusal(409, 'Expected a regular, single-link file within the size limit.');
  }
  const bytes = fs.readFileSync(name);
  if (bytes.length > limit) throw new Refusal(413, 'File exceeds the size limit.');
  return bytes;
}

function localPath(value, extension) {
  if (!value || !path.isAbsolute(value) || path.extname(value).toLowerCase() !== extension ||
      (process.platform === 'win32' && !/^[a-z]:[\\/][^:]*$/i.test(value))) {
    throw new Error('Use absolute local paths to the inventory JSON and verifier executable.');
  }
  const target = fs.realpathSync.native(value);
  if (!fs.lstatSync(value).isFile() || (process.platform === 'win32' && !/^[a-z]:\\/i.test(target))) {
    throw new Error('Expected a regular local file.');
  }
  return target;
}

function directory(name) {
  try {
    fs.mkdirSync(name, { mode: 0o700 });
  } catch (error) {
    if (error.code !== 'EEXIST') throw error;
  }
  if (!fs.lstatSync(name).isDirectory() || fs.realpathSync.native(name) !== name) {
    throw new Refusal(409, 'The save directory must be a local directory.');
  }
}

function replace(name, bytes) {
  const temp = path.join(path.dirname(name), '.' + token() + '.tmp');
  const fd = fs.openSync(temp, 'wx', 0o600);
  try {
    try {
      fs.writeFileSync(fd, bytes);
      fs.fsyncSync(fd);
    } finally {
      fs.closeSync(fd);
    }
    fs.renameSync(temp, name);
  } catch (error) {
    fs.rmSync(temp, { force: true });
    throw error;
  }
}

function verify(executable, inventory, input) {
  if (input.length > MAX_DOCUMENT) throw new Refusal(413, 'The document exceeds 4 MiB.');
  return new Promise((resolve, reject) => {
    const child = spawn(executable, ['validate', inventory], {
      cwd: path.dirname(inventory), shell: false, windowsHide: true,
      stdio: ['pipe', 'pipe', 'ignore']
    });
    let size = 0, failed = false;
    const chunks = [];
    const timer = setTimeout(() => {
      failed = true;
      child.kill('SIGKILL');
    }, 10000);
    child.stdin.on('error', () => { failed = true; });
    child.stdout.on('data', chunk => {
      size += chunk.length;
      if (size > MAX_DOCUMENT + 1) {
        failed = true;
        child.kill('SIGKILL');
      } else {
        chunks.push(chunk);
      }
    });
    child.stdout.on('error', () => { failed = true; });
    child.on('error', () => {
      clearTimeout(timer);
      reject(new Refusal(503, 'Could not start the native verifier.'));
    });
    child.on('close', code => {
      clearTimeout(timer);
      if (failed) return reject(new Refusal(503, 'The native check could not finish safely.'));
      if (code !== 0) return reject(new Refusal(422, 'Native verification rejected this document.'));
      let bytes = Buffer.concat(chunks);
      if (bytes.length === MAX_DOCUMENT + 1 && bytes.at(-1) === 10) bytes = bytes.subarray(0, -1);
      try {
        const document = JSON.parse(decoder.decode(bytes));
        if (!document || !Array.isArray(document.tags) || !Array.isArray(document.actors) ||
            !document.scope || bytes.length > MAX_DOCUMENT) throw new Error();
        resolve({ document, bytes });
      } catch {
        reject(new Refusal(503, 'The verifier returned an invalid document.'));
      }
    });
    child.stdin.end(input);
  });
}

function readRequest(req) {
  const length = req.headers['content-length'];
  if (length && Number(length) > MAX_BODY) throw new Refusal(413, 'Request too large.');
  return new Promise((resolve, reject) => {
    let size = 0;
    const chunks = [];
    const timeout = setTimeout(() => {
      reject(new Refusal(408, 'Request timed out.'));
      req.destroy();
    }, 10000);
    req.on('data', chunk => {
      size += chunk.length;
      if (size > MAX_BODY) {
        clearTimeout(timeout);
        req.pause();
        reject(new Refusal(413, 'Request too large.'));
      } else {
        chunks.push(chunk);
      }
    });
    req.on('aborted', () => {
      clearTimeout(timeout);
      reject(new Refusal(400, 'Request interrupted.'));
    });
    req.on('error', error => {
      clearTimeout(timeout);
      reject(error);
    });
    req.on('end', () => {
      clearTimeout(timeout);
      try {
        const data = JSON.parse(decoder.decode(Buffer.concat(chunks)));
        if (!data || Object.keys(data).length !== 2 ||
            typeof data.revision !== 'string' || !/^(empty|[a-f0-9]{64})$/.test(data.revision) ||
            !data.document || Array.isArray(data.document) || typeof data.document !== 'object') {
          throw new Error();
        }
        resolve(data);
      } catch {
        reject(new Refusal(400, 'Expected a revision and a JSON document.'));
      }
    });
  });
}

function send(res, status, body, html = false) {
  if (res.destroyed) return;
  res.writeHead(status, {
    'Content-Type': (html ? 'text/html' : 'application/json') + '; charset=utf-8',
    'Cache-Control': 'no-store',
    'X-Content-Type-Options': 'nosniff',
    'Referrer-Policy': 'no-referrer',
    'X-Frame-Options': 'DENY',
    'Content-Security-Policy': "default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; connect-src 'self'; img-src data:; frame-ancestors 'none'; base-uri 'none'; form-action 'none'",
    'Connection': 'close'
  });
  res.end(html ? body : JSON.stringify(body));
}

async function main() {
  const [, , source, binary, portText = '47847'] = process.argv;
  if (process.argv.length > 5 || !/^[1-9][0-9]{0,4}$/.test(portText) || Number(portText) > 65535) {
    throw new Error('Expected an inventory, a verifier and an optional TCP port.');
  }
  const inventory = localPath(source, '.json');
  const executable = localPath(binary, process.platform === 'win32' ? '.exe' : '');
  fs.accessSync(executable, fs.constants.X_OK);
  const original = file(inventory, MAX_INVENTORY);
  const data = JSON.parse(decoder.decode(original));
  const { map, world, seed } = data.scope;
  if (typeof map !== 'string' || map.length > 64 || !/^[a-z0-9]+(?:-[a-z0-9]+)*$/.test(map) ||
      !Number.isInteger(world) || world < 0 || world > 999999 ||
      !Number.isInteger(seed) || seed < 0 || seed > 0xffffffff ||
      !Array.isArray(data.document?.tags) || data.document.tags.length !== 0) {
    throw new Error('Expected the original inventory with a valid scope and empty document.');
  }
  const blank = await verify(executable, inventory, Buffer.from(JSON.stringify(data.document)));
  const root = path.join(path.dirname(inventory), 'saves');
  const name = [map, world, seed].join('-');
  const save = path.join(root, name + '.json');
  const lock = path.join(root, name + '.lock');
  const session = token();
  const host = '127.0.0.1:' + portText;
  const origin = 'http://' + host;
  const stale = () => new Refusal(409, 'The save changed. Reload before publishing.');
  function current() {
    if (!file(inventory, MAX_INVENTORY).equals(original)) {
      throw new Refusal(409, 'The inventory changed. Restart the studio.');
    }
    directory(root);
    const bytes = file(save, MAX_DOCUMENT, true);
    return { bytes, revision: bytes ? digest(bytes) : 'empty' };
  }

  function commit(revision, bytes) {
    directory(root);
    let handle;
    try {
      handle = fs.openSync(lock, 'wx', 0o600);
    } catch (error) {
      if (error.code === 'EEXIST') throw stale();
      throw error;
    }
    try {
      const latest = current();
      if (revision !== latest.revision) throw stale();
      if (latest.bytes && !latest.bytes.equals(bytes)) {
        const history = path.join(root, 'revisions');
        directory(history);
        const previous = path.join(history, name + '-' + latest.revision + '.json');
        const archived = file(previous, MAX_DOCUMENT, true);
        if (archived && !archived.equals(latest.bytes)) throw new Refusal(409, 'Revision history conflict.');
        if (!archived) replace(previous, latest.bytes);
      }
      if (!latest.bytes?.equals(bytes)) replace(save, bytes);
      return digest(bytes);
    } finally {
      fs.closeSync(handle);
      fs.unlinkSync(lock);
    }
  }

  // A single queue bounds native work. The file lock also protects concurrent
  // hosts using the same inventory, including the final revision comparison.
  let queue = Promise.resolve(), pending = 0;
  const server = http.createServer({ requestTimeout: 15000, headersTimeout: 10000 }, async (req, res) => {
    try {
      const headers = req.headersDistinct;
      if (headers.host?.length !== 1 || req.headers.host !== host ||
          (req.headers.origin !== undefined && req.headers.origin !== origin) ||
          req.headers['sec-fetch-site'] === 'cross-site') {
        throw new Refusal(403, 'Only the local studio origin is allowed.');
      }
      const view = req.method === 'GET' && (req.url === '/' || req.url === '/index.html');
      const publish = req.method === 'POST' && req.url === '/publish';
      if (!view && !publish) throw new Refusal(404, 'Unknown studio endpoint.');
      if (publish && (headers.origin?.length !== 1 || req.headers.origin !== origin ||
                        headers['x-property-session']?.length !== 1 ||
                        req.headers['x-property-session'] !== session)) {
        throw new Refusal(403, 'Missing or invalid studio session.');
      }
      if (publish && (!/^application\/json(?:\s*;\s*charset=utf-8)?$/i.test(req.headers['content-type'] || '') ||
                      req.headers['content-encoding'])) {
        throw new Refusal(415, 'Use uncompressed UTF-8 JSON.');
      }
      if (pending >= 8) throw new Refusal(503, 'Studio is busy. Try again shortly.');
      pending++;
      try {
        const request = publish ? await readRequest(req) : null;
        const task = queue.then(async () => {
          if (res.destroyed) return;
          const saved = current();
          if (view) {
            const valid = saved.bytes ? await verify(executable, inventory, saved.bytes) : blank;
            if (current().revision !== saved.revision) throw stale();
            return send(res, 200, render({ ...data, document: valid.document, session, revision: saved.revision }), true);
          }
          if (request.revision !== saved.revision) throw stale();
          const verified = await verify(executable, inventory, Buffer.from(JSON.stringify(request.document)));
          if (!res.destroyed) send(res, 200, { revision: commit(saved.revision, verified.bytes) });
        });
        queue = task.catch(() => {});
        await task;
      } finally {
        pending--;
      }
    } catch (error) {
      if (error instanceof Refusal) send(res, error.status, { error: error.message });
      else send(res, 500, { error: 'Could not read or save this local property document.' });
    }
  });
  server.maxConnections = 16;
  server.setTimeout(30000, socket => socket.destroy());
  server.on('error', error => {
    console.error(error.message);
    process.exitCode = 1;
  });
  server.listen(Number(portText), '127.0.0.1', () => console.log('Property studio ' + origin + '/'));
}

main().catch(error => {
  console.error(error.message);
  process.exitCode = 1;
});
