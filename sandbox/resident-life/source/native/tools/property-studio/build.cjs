'use strict';
// This is an offline authoring surface. The simulator validates what is saved.
const fs = require('node:fs');
const path = require('node:path');

function render(data) {
  if (!data?.buildings?.length || !data?.actors?.length || !data.document) {
    throw new Error('This inventory needs buildings, a resident roster and a document.');
  }
  const read = name => fs.readFileSync(path.join(__dirname, name), 'utf8');
  const parts = {
    CSS: read('studio.css'), PLAN: read('plan.js'), EDITOR: read('studio.js'),
    DATA: JSON.stringify(data).replaceAll('<', '\\u003c')
  };
  return read('studio.html').replace(/\/\*(CSS|PLAN|EDITOR|DATA)\*\//g, (_, key) => parts[key]);
}

if (require.main === module) {
  const [, , file, target] = process.argv;
  if (!file || !target || path.resolve(file) === path.resolve(target)) {
    throw new Error('Pass inventory.json and a separate output HTML file.');
  }
  const data = JSON.parse(fs.readFileSync(file, 'utf8'));
  fs.writeFileSync(target, render(data), {encoding: 'utf8', flag: 'wx', mode: 0o600});
  console.log('Built ' + data.buildings.length + ' locations and ' + data.actors.length + ' residents.');
}
module.exports = {render};
