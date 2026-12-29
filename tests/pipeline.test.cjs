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
  assert.equal(keys.size, events.reduce((n,e)=>n+(e.grid?.length??20)-(e.dns?.length??0),0));
  assert(!keys.has('1231/logan_sargeant'));
  assert(!keys.has('1240/pierre_gasly'));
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
  assert.deepEqual(samples.filter(s => !s.profile).map(key), [
    '1226/logan_sargeant','1230/guanyu_zhou','1235/logan_sargeant',
    '1236/nico_hulkenberg','1236/kevin_magnussen','1243/logan_sargeant',
    '1243/alexander_albon','1245/pierre_gasly'
  ]);
  assert(!keys.has('1249/alexander_albon'));
  assert(!keys.has('1249/lance_stroll'));
  assert(keys.has('1249/nico_hulkenberg'));
  assert(derived('features.csv').includes('1226,logan_sargeant,20,,1,,,'));
  assert(derived('targets.csv').includes('1252,sergio_perez,0'));
  for (const [id,n] of [['max_verstappen',326],['sergio_perez',319]]) {
    const s = samples.find(s => key(s)==='1226/'+id);
    assert.equal(s.profile.telemetry.length,n);
  }
});

test('2024 disqualifications retain raw timing without an official Q1 profile', () => {
  const event=events.find(e=>e.meeting_key===1243);
  const driver=JSON.parse(read(event.path+'/drivers/19_ALB.json'));
  assert.equal(driver.sessions.qualifying.excluded_lap_records.length,18);
  assert.equal(driver.pre_race.qualifying_seconds.Q1,null);
  const monaco=events.find(e=>e.meeting_key===1236);
  const q=JSON.parse(read(monaco.path+'/drivers/19_HUL.json')).sessions.qualifying;
  assert(q.classification.duration[0]>0);
  assert.throws(()=>selectQ1(q,null,27,[]));
  assert.equal(selectQ1(q,null,27,[],true).lap,null);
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

test('qualifying restarts preserve the Q1 window at Bahrain, Silverstone and Suzuka', () => {
  for (const [meeting,phases] of [[1141,[1,1,2,3]],[1240,[1,1,2,3]],[1256,[1,2,2,3]]]) {
    const e = events.find(entry => entry.meeting_key===meeting);
    const messages = JSON.parse(read(e.path+'/raw/'+e.keys.qualifying+'_race_control.json'));
    assert.deepEqual(messages.filter(m=>m.message==='SESSION STARTED').map(m=>m.qualifying_phase),phases);
    const entry = JSON.parse(read(e.path+'/'+e.stem+'_overview.json')).drivers[0];
    const q = JSON.parse(read(e.path+'/'+entry.file)).sessions.qualifying;
    const selected = selectQ1(q,e.q1_ms_in_grid_order[0]/1000,entry.driver.driver_number,messages);
    assert.equal(selected.lap.segment,'Q1');
    assert.throws(()=>selectQ1(q,e.q1_ms_in_grid_order[0]/1000,entry.driver.driver_number,
      messages.filter(m=>m.qualifying_phase!==2)));
  }
});

test('withdrawals and DNS retain session data outside the starter tables', () => {
  for(const [meeting,code] of [[1231,'SAR'],[1240,'GAS']]){
    const e=events.find(event=>event.meeting_key===meeting);
    const overview=JSON.parse(read(e.path+'/'+e.stem+'_overview.json'));
    assert.equal(overview.drivers.length,19);
    assert.deepEqual(overview.non_starters.map(d=>d.driver.code),[code]);
    const driver=JSON.parse(read(e.path+'/'+overview.non_starters[0].file));
    assert.equal(driver.result?.target??null,null);
    if(meeting===1231)assert.equal(driver.sessions.race.status,'did_not_participate');
    else assert.equal(driver.sessions.race.classification.dns,true);
  }
});

test('Bahrain estimates only untimed first out laps with missing start times', () => {
  const event = events.find(e=>e.meeting_key===1141);
  const estimates = JSON.parse(read(event.path+'/quality.json'))
    .filter(row=>row[3].split(',').includes('estimated_start_first_motion'));
  assert.deepEqual(estimates.map(([session,car,lap])=>[session,car,lap].join('/')).sort(),
    ['fp1/23/1','fp2/18/1','fp2/77/1','fp3/4/1','qualifying/22/1']);
  const q = JSON.parse(read(event.path+'/drivers/14_TSU.json')).sessions.qualifying;
  assert.equal(q.pit_events_available,false);
  assert.equal(q.laps[0].timing.date_start,null);
  assert.equal(q.laps[0].timing.lap_duration,null);
  assert.equal(q.laps[0].matches_official_best,false);
  assert(q.laps[0].telemetry[0].speed>0);
});

test('Monza FP2 reproduces the original Leclerc telemetry example', () => {
  const event = events.find(e=>e.meeting_key===1244);
  const lap = JSON.parse(read(event.path+'/drivers/04_LEC.json')).sessions.fp2.laps[9];
  assert.equal(lap.lap_number,10);
  assert.equal(lap.timing.lap_duration,80.892);
  assert.equal(lap.telemetry.length,295);
  assert.equal(new Set(lap.telemetry.map(p=>p.date)).size,295);
  const speeds = lap.telemetry.map(p=>p.speed);
  assert.deepEqual([Math.min(...speeds),Math.max(...speeds)],[72,347]);
});

test('driver identity persists across car numbers and grid penalties preserve qualifying position', () => {
  const entries = derived('q1.csv').slice(1).map(line=>line.split(','));
  const numbers = new Map(entries.filter(row=>row[2]==='jack_doohan').map(row=>[row[1],row[3]]));
  assert.equal(numbers.get('1252'),'61');
  assert.equal(numbers.get('1256'),'7');
  const sainz = entries.find(row=>row[1]==='1256' && row[2]==='carlos_sainz');
  assert.deepEqual(sainz.slice(6,8),['15','12']);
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
