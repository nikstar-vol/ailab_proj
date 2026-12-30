const fs = require('node:fs');
const path = require('node:path');
const assert = require('node:assert/strict');
const {spawnSync} = require('node:child_process');
const events = require('../config/events.json');
const root = path.resolve(__dirname, '../..');
const command = process.argv[2] ?? 'all';
if (process.argv.length > 3 || !['all', 'verify', 'build', 'check'].includes(command)) {
  console.error('node data/pipeline/run.cjs [all|verify|build|check]');
  process.exit(2);
}
assert.equal(new Set(events.map(e=>e.meeting_key)).size, events.length, 'Duplicate event');
assert.equal(new Set(events.map(e=>e.path)).size, events.length, 'Duplicate source folder');
function runNode(args) {
  const child = spawnSync(process.execPath, args, {cwd:root, stdio:'inherit', windowsHide:true});
  if (child.error) throw child.error;
  if (child.status !== 0) process.exit(child.status ?? 1);
}
for (const event of events) {
  const {path:folder, stem, year, meeting_key, expected, adapter} = event;
  const overview = JSON.parse(fs.readFileSync(path.join(root, folder, stem+'_overview.json'), 'utf8'));
  assert.equal(overview.event.meeting_key, meeting_key);
  assert.equal(overview.event.year, year);
  for (const field of ['laps','telemetry','location']) {
    assert.equal(overview.totals[field], expected[field], folder+' '+field);
  }
  if (command === 'verify' || command === 'all') {
    assert(['legacy2023','standard'].includes(adapter), 'Unknown source verifier for '+folder);
    const args = adapter === 'legacy2023' ? ['data/pipeline/openf1/legacy2023/verify.cjs']
      : ['data/pipeline/openf1/verify.cjs', String(meeting_key)];
    console.log('Verifying source data', folder);
    runNode(['--max-old-space-size=7000', ...args]);
  }
}
if (command !== 'verify') {
  const outputs = require('./dataset.cjs').build(events);
  const dir = path.join(root, 'data', 'derived');
  if (command !== 'check') fs.mkdirSync(dir, {recursive:true});
  for (const [name, content] of Object.entries(outputs)) {
    const file = path.join(dir, name);
    if (command !== 'check') {
      const tmp = file+'.'+process.pid+'.tmp';
      fs.writeFileSync(tmp, content, {flag:'wx'});
      fs.renameSync(tmp, file);
    }
    assert(fs.readFileSync(file,'utf8') === content, 'Out of date: '+file);
    console.log(command === 'check' ? 'Verified' : 'Saved', name);
  }
  runNode(['--test','data/tests/pipeline.test.cjs']);
}
