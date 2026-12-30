const fs = require('node:fs');
const path = require('node:path');
const assert = require('node:assert/strict');
const identities = require('../config/drivers.json');
const root = path.resolve(__dirname, '../..');
const load = file => JSON.parse(fs.readFileSync(path.join(root, file), 'utf8'));

function selectQ1(qualifying, official, driverNumber, messages, disqualified=false, tiedLaps) {
  const matches = qualifying.laps.filter(l => l.segment === 'Q1' && l.matches_official_best === true);
  if(disqualified)assert.equal(official,null);
  else assert.equal(qualifying.classification?.duration[0]??null,official);
  if (tiedLaps) {
    // Only reviewed ties may use the first occurrence of the best time.
    assert(official !== null && tiedLaps.length > 1);
    assert.deepEqual(matches.map(lap => lap.lap_number), tiedLaps);
    assert(matches.every((lap,i) => lap.timing.lap_duration === official &&
      (!i || lap.lap_number > matches[i-1].lap_number)));
  } else {
    assert.equal(matches.length, official === null ? 0 : 1, 'Q1 car '+driverNumber);
  }
  if (!matches.length) return {lap:null, reinstated:null};
  const lap = matches[0];
  assert.equal(lap.timing.lap_duration, official);
  assert(Number.isFinite(official) && official > 0);
  const start = Date.parse(lap.window.start_utc);
  const end = Date.parse(lap.window.end_utc);
  const starts = messages.filter(m => m.message === 'SESSION STARTED')
    .sort((a,b) => Date.parse(a.date)-Date.parse(b.date));
  // A restart after a red flag repeats the current phase.
  const phases = starts.map(m => m.qualifying_phase);
  assert.deepEqual(phases.filter((phase,i) => phase !== phases[i-1]), [1,2,3]);
  assert(start >= Date.parse(starts[0].date) && start < Date.parse(starts[phases.indexOf(2)].date));
  assert(end > start && end - start === Math.round(lap.window.duration_s * 1000));
  for (const stream of [lap.telemetry, lap.location]) {
    assert(stream.length > 0);
    let prev = start;
    for (const sample of stream) {
      const t = Date.parse(sample.date);
      assert(t >= prev && t < end && sample.t_s === (t-start)/1000);
      prev = t;
    }
  }
  const time = Math.floor(official/60)+':'+(official%60).toFixed(3).padStart(6,'0');
  const decisions = messages.filter(m => m.message.startsWith('CAR '+driverNumber+' (') &&
    m.message.includes('TIME '+time+' ') && /DELETED|REINSTATED/.test(m.message))
    .sort((a,b) => Date.parse(a.date)-Date.parse(b.date));
  if (decisions.length) assert(decisions.at(-1).message.includes('REINSTATED'), 'Deleted Q1 '+time);
  return {lap, reinstated:Number(decisions.length > 0)};
}

// A completed timed lap cannot have zero speed throughout (Miami 2025, car 63).
function zeroedTelemetry(lap) {
  return lap.telemetry.length > 0 && lap.telemetry.every(p =>
    p.speed===0 && p.rpm===0 && p.n_gear===0 && p.throttle===0 && p.brake===0 && p.drs===0);
}

// Only the pre-race snapshot and the selected qualifying lap enter this function.
function features(key, pre, lap) {
  const speeds = lap && !zeroedTelemetry(lap) ? lap.telemetry.map(p => p.speed) : null;
  if (speeds) assert(speeds.length && speeds.every(s => Number.isFinite(s) && s >= 0));
  assert(Number.isInteger(pre.grid_position) && pre.grid_position > 0);
  if (lap) assert(Number.isInteger(pre.qualifying_position) && pre.qualifying_position > 0);
  return {...key, grid_position:pre.grid_position, qualifying_position:pre.qualifying_position,
    q1_missing:Number(!lap), q1_s:lap?.timing.lap_duration ?? null,
    q1_min_speed_kmh:speeds ? Math.min(...speeds) : null,
    q1_max_speed_kmh:speeds ? Math.max(...speeds) : null};
}

function target(key, result, classification) {
  assert.equal(classification.dns, false, 'Review non-starter '+key.driver_id);
  assert.equal(classification.position, result.finish_position);
  const position = result.finish_position;
  assert(position === null || (Number.isInteger(position) && position >= 1));
  const value = [1,2,3].includes(position) ? position : 0;
  assert.equal(value, result.target);
  return {...key, target:value};
}

function csv(rows) {
  const columns = Object.keys(rows[0]);
  function field(value) {
    const s = String(value ?? '');
    return /[",\r\n]/.test(s) ? '"'+s.replaceAll('"','""')+'"' : s;
  }
  return [columns, ...rows.map(row => columns.map(c => row[c]))]
    .map(row => row.map(field).join(',')).join('\r\n')+'\r\n';
}

function build(events) {
  const index = [], cards = [], answers = [], samples = [];
  const seen = new Set();
  for (const e of events) {
    const {year,meeting_key,expected} = e;
    const dir = e.path+'/';
    const overview = load(dir+e.stem+'_overview.json');
    const control = load(dir+'raw/'+e.keys.qualifying+'_race_control.json');
    const missing = [], podium = [], numbers = new Set();
    const starters=e.grid?.filter(id=>!e.dns?.includes(id));
    assert.equal(overview.drivers.length,starters?.length??20);
    for (const [i, entry] of overview.drivers.entries()) {
      const file = dir+entry.file;
      const {driver, pre_race:pre, sessions, result} = load(file);
      assert.deepEqual(driver, entry.driver);
      assert.deepEqual(pre, entry.pre_race);
      assert.equal(pre.grid_position, e.grid?e.grid.indexOf(driver.driver_number)+1:i+1);
      if(starters)assert.equal(driver.driver_number,starters[i]);
      assert.equal(sessions.qualifying.session_key, e.keys.qualifying);
      assert.equal(sessions.race.session_key, e.keys.race);
      const {driver_number, code, team} = driver;
      assert(!numbers.has(driver_number));
      numbers.add(driver_number);
      assert(Object.hasOwn(identities, driver.name), 'Register driver '+driver.name);
      const driver_id = identities[driver.name];
      assert(/^[a-z0-9_]+$/.test(driver_id));
      const key = {meeting_key,driver_id};
      const id = meeting_key+'/'+driver_id;
      assert(!seen.has(id), 'Duplicate '+id);
      seen.add(id);
      const disqualified=e.qualifying_disqualifications?.includes(driver_number);
      const {lap,reinstated} = selectQ1(sessions.qualifying,pre.qualifying_seconds.Q1,driver_number,
        control,disqualified,e.q1_ties?.[driver_number]);
      if (!lap) missing.push(code);
      const card = features(key,pre,lap);
      cards.push(card);
      const profile = lap && card.q1_max_speed_kmh !== null
        ? {window:lap.window,telemetry:lap.telemetry,location:lap.location} : null;
      samples.push({...key, q1_missing:card.q1_missing,
        profile});
      index.push({year,...key,driver_number,code,team,grid_position:pre.grid_position,
        qualifying_position:pre.qualifying_position,q1_missing:card.q1_missing,q1_s:card.q1_s,
        q1_lap:lap?.lap_number,compound:lap?.compound,telemetry_count:profile?.telemetry.length,
        location_count:profile?.location.length,max_gap_s:profile ? lap.summary.max_gap_s : null,
        window_delta_ms:lap ? Math.round((lap.window.duration_s-card.q1_s)*1000) : null,
        controls_over_100:profile?.telemetry.filter(p => p.throttle>100 || p.brake>100).length,
        reinstated,flags:lap && !profile ? [...lap.flags,'zeroed_telemetry'].join('|') : lap?.flags.join('|'),file});
      const answer = target(key,result,sessions.race.classification);
      answers.push(answer);
      if (answer.target) {
        assert(!podium[answer.target-1], 'Duplicate classification');
        podium[answer.target-1] = code;
      }
    }
    assert.deepEqual(missing, expected.missing);
    assert.deepEqual(podium, expected.podium);
    console.log(year, overview.event.grand_prix, 'Q1', overview.drivers.length-missing.length, 'podium', podium.join('/'));
  }
  return {'q1.csv':csv(index),'features.csv':csv(cards),'targets.csv':csv(answers),
    'q1_samples.jsonl':samples.map(row => JSON.stringify(row)).join('\n')+'\n'};
}
module.exports = {build, selectQ1, features, target};
