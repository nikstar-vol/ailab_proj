const assert=require('node:assert/strict');
const {config,keys,load,get,stream}=require('./raw.cjs');
const {year}=config;
const stem=config.stem;
const root=load(stem+'_full.json'),brief=load(stem+'_overview.json');
assert.equal(root.event.meeting_key,config.meeting_key);
assert.equal(root.event.circuit,config.circuit);
assert.deepEqual(root.event,brief.event);
assert.deepEqual(root.event.pending_sessions,config.pending_sessions);
assert.deepEqual(Object.keys(root.by_session),Object.keys(keys));
assert.deepEqual(brief.unavailable_pit_sessions,config.unavailable_pit_sessions);
const nonStarters=root.non_starters??[];
assert.deepEqual(nonStarters.map(d=>d.driver.driver_number),[
  ...(config.dns??[]),...(config.withdrawn??[]),...(config.replacements??[]).map(x=>x.out),
  ...(config.post_qualifying_withdrawals??[])
]);
for(const d of [...root.drivers,...nonStarters]){
  const i=config.grid.indexOf(d.driver.driver_number);
  if(i<0){
    assert.equal(d.result,null);
    assert.equal(d.sessions.race.status,'did_not_participate');
    continue;
  }
  assert.equal(d.sessions.race.classification.dns,config.dns?.includes(d.driver.driver_number)??false);
  if(d.sessions.race.classification.dns)assert.equal(d.result.target,null);
  assert.equal(d.pre_race.grid_position,i+1);
  const q1=d.pre_race.qualifying_seconds.Q1;
  assert.equal(q1===null?null:Math.round(q1*1000),config.q1_ms_in_grid_order[i]);
  assert.equal(d.result.finish_position,config.classified.indexOf(d.driver.driver_number)+1||null);
  assert.equal(d.result.laps_completed,config.race_laps_in_grid_order[i]);
}
assert.deepEqual(root.totals,brief.totals);
assert.deepEqual(root.by_session,brief.by_session);
assert.deepEqual(root.drivers.map(d=>d.driver.driver_number),config.grid.filter(id=>!config.dns?.includes(id)));
assert.deepEqual(root.drivers.map(d=>d.result.target).sort(),[...Array(root.drivers.length-3).fill(0),1,2,3]);
const drivers=[...root.drivers,...root.fp1_only_drivers,...nonStarters];
assert.equal(new Set(drivers.map(d=>d.driver.driver_number)).size,drivers.length);
for (const [i,d] of [...brief.drivers,...brief.fp1_only_drivers,...(brief.non_starters??[])].entries()) {
  assert.deepEqual(drivers[i],load(d.file),d.file);
  for(const key of ['driver','result','pre_race','totals'])assert.deepEqual(d[key],drivers[i][key]);
}
let sessions=0,laps=0,samples=0,coords=0,excluded=0;
const empty=[];
for(const [key,k] of Object.entries(keys)) {
  const present=drivers.filter(d=>d.sessions[key].counts);
  assert.deepEqual(present.map(d=>d.driver.driver_number).sort((a,b)=>a-b),
    get(k,'drivers').map(d=>d.driver_number).sort((a,b)=>a-b));
  const shared=root.shared_sessions[key];
  for(const e of ['weather','race_control'])assert.deepEqual(shared[e],get(k,e),e);
  const rawLaps=Object.groupBy(get(k,'laps'),l=>l.driver_number);
  const results=Object.groupBy(get(k,'session_result'),r=>r.driver_number);
  const pitAvailable=!config.unavailable_pit_sessions?.includes(k);
  const pits=pitAvailable?Object.groupBy(get(k,'pit'),p=>p.driver_number):{};
  for(const d of present) {
    const s=d.sessions[key],id=d.driver.driver_number;
    sessions++;
    assert.equal(s.session_key,k);
    assert.equal(s.pit_events_available??true,pitAvailable);
    assert.deepEqual(s.pit_events,pits[id]??[]);
    const ambiguous=config.ambiguous_laps?.[k]?.[id]??[];
    const records=rawLaps[id]??[];
    const expectedLaps=records.filter(l=>l.lap_number<=(s.classification?.number_of_laps??0)&&!ambiguous.includes(l.lap_number)).length;
    const sparse=config.sparse_timing?.[k]?.[id];
    if(sparse!==undefined)assert.equal(expectedLaps,sparse);
    if(config.fia_q1_session===k)assert.equal(expectedLaps,d.pre_race.qualifying_seconds.Q1===null?0:1);
    assert.equal(s.laps.length,expectedLaps);
    assert.equal(s.laps.length+s.excluded_lap_records.length,records.length);
    assert.deepEqual(s.excluded_lap_records.filter(l=>ambiguous.includes(l.lap_number)).map(l=>l.lap_number),ambiguous);
    assert.deepEqual(s.classification,results[id]?.[0]??null);
    assert.equal(s.classification===null,config.unclassified_sessions?.[k]?.includes(id)??false);
    const original=records.slice().sort((a,b)=>a.lap_number-b.lap_number);
    const excludedRecords=original.filter(x=>ambiguous.includes(x.lap_number)||x.lap_number>(s.classification?.number_of_laps??0));
    if(config.excluded_timing?.[k]?.[id]!==undefined)assert.equal(excludedRecords.length,config.excluded_timing[k][id]);
    assert.deepEqual(s.excluded_lap_records,excludedRecords);
    const timing=original.filter(x=>!excludedRecords.includes(x)).map(({session_key,meeting_key,driver_number,...row})=>row);
    assert.deepEqual(s.laps.map(l=>l.timing),timing);
    excluded+=s.excluded_lap_records.length;
    let prev=-Infinity;
    for(const l of s.laps) {
      laps++;
      const start=Date.parse(l.window.start_utc),end=Date.parse(l.window.end_utc);
      assert(start>=prev&&end>start);
      if(config.fia_q1_session===k){
        assert.equal(l.timing.source,'fia_finish_whole_second');
        assert.equal(l.window.method,'fia_finish_whole_second');
        assert.equal(end-start,Math.round(l.timing.lap_duration*1000));
        assert.equal(l.matches_official_best,true);
      }
      prev=end;
      if(!l.telemetry.length||!l.location.length)empty.push([id,k,l.lap_number,l.telemetry.length,l.location.length]);
      for(const a of [l.telemetry,l.location]) {
        assert(a.every(p=>p.t_s>=0&&p.t_s<(end-start)/1000&&p.t_s===(Date.parse(p.date)-start)/1000));
      }
    }
  }
  for(const [field,e] of [['telemetry','car_data'],['location','location']]) {
    const groups=stream(k,e);
    let total=0;
    for(const d of present) {
      const s=d.sessions[key],id=d.driver.driver_number,raw=groups[id];
      const merged=[...s.laps,...s.outside_laps].flatMap(l=>l[field]).sort((a,b)=>a.date<b.date?-1:a.date>b.date?1:0);
      assert.equal(merged.length,raw.length);
      assert.equal(s.counts[field],raw.length);
      const fields=Object.keys(raw[0]).filter(f=>!['meeting_key','driver_number','session_key'].includes(f));
      for(let i=0;i<raw.length;i++)for(const f of fields)
        if(raw[i][f]!==merged[i][f])throw Error([k,id,field,i,f].join());
      total+=raw.length;
    }
    assert.equal(total,root.by_session[key][field]);
    if(field==='telemetry')samples+=total;else coords+=total;
  }
}
assert.equal(sessions,config.expected.sessions??100);
assert.equal(laps,root.totals.laps);
assert.equal(samples,root.totals.telemetry);
assert.equal(coords,root.totals.location);
console.log({year,meeting:config.meeting_key,sessions,laps,samples,coords,excluded,empty});
assert.deepEqual(empty,config.expected.empty_windows??[]);
