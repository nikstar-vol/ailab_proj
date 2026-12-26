const test = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const {features, selectQ1, target} = require('../pipeline/dataset.cjs');
const events = require('../config/events.json');
const root = path.join(__dirname,'..');
const read = file => fs.readFileSync(path.join(root,file),'utf8');
const derived = name => read('data/derived/'+name).trim().split(/\r?\n/);
const key = r => r.meeting_key+'/'+r.driver_id;

test('all tables share the same unique keys and the pre-race column list is closed', () => {
  const samples = derived('q1_samples.jsonl').map(line => JSON.parse(line));
  const keys = new Set(samples.map(key));
  assert.equal(keys.size, events.length*20);
  assert.equal(samples.length, keys.size);
  for (const [name, header] of [
    ['features.csv','meeting_key,driver_id,grid_position,qualifying_position,q1_missing,q1_s,q1_min_speed_kmh,q1_max_speed_kmh'],
    ['targets.csv','meeting_key,driver_id,target'],
    ['q1.csv',null]
  ]) {
    const [columns,...lines] = derived(name);
    if (header) assert.equal(columns,header);
    const fields = columns.split(',');
    const pairs = lines.map(line => {
      const cells = line.split(',');
      return cells[fields.indexOf('meeting_key')]+'/'+cells[fields.indexOf('driver_id')];
    });
    assert.deepEqual(new Set(pairs),keys);
    assert.equal(lines.length,keys.size);
  }
  assert.deepEqual(samples.filter(s => !s.profile).map(key), ['1226/logan_sargeant']);
  assert(derived('features.csv').includes('1226,logan_sargeant,20,,1,,,'));
  assert(derived('targets.csv').includes('1252,sergio_perez,0'));
  for (const [id,n] of [['max_verstappen',326],['sergio_perez',319]]) {
    const s = samples.find(s => key(s)==='1226/'+id);
    assert.equal(s.profile.telemetry.length,n);
  }
});

test('2024 Perez restored time is accepted, deleted or ambiguous laps are rejected', () => {
  const event = events.find(e=>e.meeting_key===1252);
  const q = JSON.parse(read(event.path+'/drivers/10_PER.json')).sessions.qualifying;
  const messages = JSON.parse(read(event.path+'/raw/9658_race_control.json'));
  const selected = selectQ1(q,83.559,11,messages);
  assert.equal(selected.reinstated,1);
  assert.equal(selected.lap.lap_number,2);
  assert.throws(()=>selectQ1(q,83.559,11,messages.filter(m=>!m.message.includes('REINSTATED'))),/Deleted/);
  assert.throws(()=>selectQ1({...q,laps:[...q.laps,selected.lap]},83.559,11,messages),/Q1 car/);
});

test('outcomes cannot enter features and unknown speed cannot become zero', () => {
  const id={meeting_key:1226,driver_id:'max_verstappen'};
  const pre={grid_position:1,qualifying_position:1};
  const lap={timing:{lap_duration:84.16},telemetry:[{speed:66},{speed:331}]};
  assert.deepEqual(features(id, {...pre,points:25,target:1}, {...lap,result:{position:1}}),
    features(id,pre,lap));
  assert.throws(()=>features(id,pre,{...lap,telemetry:[{speed:null}]}));
  assert.throws(()=>target(id,{finish_position:null,target:0},{dns:true,position:null}),/non-starter/);
  assert.equal(target(id,{finish_position:null,target:0},{dns:false,position:null}).target,0);
});
