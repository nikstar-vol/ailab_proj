const fs = require('node:fs');
const assert = require('node:assert/strict');
process.chdir(__dirname);
const load = file => JSON.parse(fs.readFileSync(file,'utf8'));
const ms = Date.parse, utc = t=>new Date(t).toISOString();
const name = 'Max_Verstappen_Abu_Dhabi_2023';
const f1 = 'https://www.formula1.com/en/results/2023/races/1226/abu-dhabi/';
const doc = {
  driver: {driver_id:'max_verstappen', name:'Max Verstappen',driver_number:1,team:'Red Bull Racing Honda RBPT'},
  event: {year:2023,round:22,meeting_key:1226,grand_prix:'Abu Dhabi',circuit:'Yas Marina Circuit',dates:['2023-11-24','2023-11-25','2023-11-26']},
  pre_race: {grid_position:1,qualifying_seconds:{Q1:84.160,Q2:83.740,Q3:83.445}},
  result: {finish_position:1,target:1,points:26,laps_completed:58,race_time:'1:27:02.624',fastest_lap_number:45,fastest_lap_s:86.993},
  totals:{laps:0,telemetry:0,location:0,telemetry_in_laps:0,telemetry_outside_laps:0},
  guide: {
    example:'sessions.qualifying.laps[1].telemetry[0] is the first sample of the second qualifying lap.',
    units:'Timestamps use UTC. t_s measures seconds since lap start. Speed is in km/h, rpm in revolutions per minute and throttle in percent. Brake states use 0 and 100. drs and n_gear retain OpenF1 codes.',
    streams:'telemetry and location use independent date timestamps. Match them by time. Coordinates x, y and z retain the OpenF1 scale.',
    grouping:'The half-open interval [date_start, end_utc) normally ends at the next lap start. Use the start time plus lap_duration when the next start is more than one second later than the calculated end or when the last lap has no following record.',
    limits:'Out-lap durations can include waiting time before pit exit. The end of FP2 laps 4 and 6 was estimated from the start of a stop lasting at least 30 seconds at zero speed. OpenF1 times are approximate. null means missing data.',
    other:'outside_laps contains samples outside the selected intervals. Nested records inherit driver_number, meeting_key and session_key from the driver, event and session.',
    training:'For pre-race predictions exclude result, sessions.race and all summaries that include the race.'
  },
  sources:{openf1:'https://api.openf1.org/v1/{endpoint}?session_key={session_key}&driver_number=1', weather:'https://api.openf1.org/v1/weather?session_key={session_key}',endpoints:['laps','stints','pit','car_data','location','position','weather'],official:['practice/1','practice/2','practice/3','qualifying','starting-grid','race-result','fastest-laps'].map(x=>f1+x)},
  sessions:{fp1:{session_key:9190,status:'did_not_participate',laps:[]}}
};
const keys={fp2:9191,fp3:9192,qualifying:9193,race:9197};
function strip({driver_number,meeting_key,session_key,...row}){return row}
for (const [label,key] of Object.entries(keys)){
  const get = x => load(key+'_'+x+'.json').map(r=>{
    assert.equal(r.meeting_key,1226);assert.equal(r.session_key,key);
    if(x!=='weather')assert.equal(r.driver_number,1);
    return strip(r);
  });
  const source=get('laps'), stints=get('stints'), car=get('car_data'), loc=get('location');
  const race=label==='race';
  const rows=race?source.slice(0,58):source;
  const session=doc.sessions[label]={session_key:key,status:'participated',counts:{laps:rows.length,telemetry:car.length,location:loc.length},stints,pit_events:get('pit'),laps:[],position_updates:get('position'),weather:get('weather'),outside_laps:[]};
  if(race)session.excluded_lap_records=source.slice(58);
  const streams={telemetry:car,location:loc}, idx={telemetry:0,location:0};
  for(const a of Object.values(streams))assert(a.every((r,i)=>!i||ms(r.date)>=ms(a[i-1].date)));
  function take(t,start){
    const out={};
    for (const [field,a] of Object.entries(streams)){
      const p=idx[field];
      while(idx[field]<a.length && ms(a[idx[field]].date)<t)idx[field]++;
      out[field]=a.slice(p,idx[field]).map(({date,...v})=>({date,...(start==null?{}:{t_s:(ms(date)-start)/1000}),...v}));
    }
    return out;
  }
  function outside(t,prev){
    const chunk=take(t);
    if(chunk.telemetry.length||chunk.location.length)session.outside_laps.push({after_lap:prev,before_lap:prev<rows.length?prev+1:null,...chunk});
  }
  for(const [i,r] of rows.entries()){
    assert.equal(r.lap_number,i+1);
    const start=ms(r.date_start), next=ms(source[i+1]?.date_start);
    const finish=r.lap_duration==null?NaN:start+Math.round(r.lap_duration*1000);
    let end=next,method='next_start';
    if(!Number.isFinite(next)||next-finish>1000){end=finish;method='start_plus_duration'}
    if(!r.lap_duration && next-start>240000){
      const a=car.filter(x=>ms(x.date)>=start&&ms(x.date)<next);
      let since=null;
      for(const x of a){
        if(x.speed!==0){since=null;continue}
        since??=ms(x.date);
        if(ms(x.date)-since>=30000){end=since;method='estimated_stationary';break}
      }
      assert.equal(method,'estimated_stationary');
    }
    assert(end>start&&(!Number.isFinite(next)||end<=next));
    outside(start,i);
    const chunk=take(end,start);
    const stint=stints.find(x=>x.lap_start<=i+1&&x.lap_end>=i+1);
    const samples=chunk.telemetry, speeds=samples.map(x=>x.speed);
    assert(samples.length>0);
    const gaps=samples.map((x,j)=>ms(x.date)-(j?ms(samples[j-1].date):start));
    gaps.push(end-ms(samples.at(-1).date));
    const lap={lap_number:i+1,...(label==='qualifying'?{segment:i<6?'Q1':i<9?'Q2':'Q3'}:{}),compound:stint.compound,stint_number:stint.stint_number,
      timing:r,window:{end_utc:utc(end),method,duration_s:(end-start)/1000},
      summary:{telemetry_count:samples.length,location_count:chunk.location.length,min_speed_kmh:Math.min(...speeds),max_speed_kmh:Math.max(...speeds),max_gap_s:Math.max(...gaps)/1000},...chunk};
    session.laps.push(lap);
  }
  outside(Infinity,rows.length);
  const counts=session.counts;
  counts.telemetry_in_laps=session.laps.reduce((s,x)=>s+x.telemetry.length,0);
  counts.telemetry_outside_laps=session.outside_laps.reduce((s,x)=>s+x.telemetry.length,0);
  for (const field of Object.keys(doc.totals))doc.totals[field]+=counts[field];
  console.log(label,counts);
}
// One sample per line for easy browsing in an editor.
function encode(x,depth=0){
  if(!x||typeof x!=='object')return JSON.stringify(x);
  const arr=Array.isArray(x),entries=Object.entries(x);
  if(!entries.length||x.date||arr&&typeof x[0]!=='object')return JSON.stringify(x);
  const pad='  '.repeat(depth);
  return (arr?'[':'{')+'\n'+entries.map(([k,v])=>pad+'  '+(arr?'':JSON.stringify(k)+': ')+encode(v,depth+1)).join(',\n')+'\n'+pad+(arr?']':'}');
}
const file=name+'.json';
fs.writeFileSync(file,encode(doc)+'\n');
const checked=load(file);
assert.equal(checked.totals.laps,109);
assert.equal(checked.totals.telemetry,88743);
for(const [label,key] of Object.entries(keys)){
  const s=checked.sessions[label];
  assert.deepEqual([...s.laps.map(l=>l.timing),...(s.excluded_lap_records||[])],load(key+'_laps.json').map(strip));
  for(const [stream,endpoint] of [['telemetry','car_data'],['location','location']]){
    const all=[...s.laps,...s.outside_laps].flatMap(x=>x[stream]).sort((a,b)=>ms(a.date)-ms(b.date));
    assert.deepEqual(all.map(({t_s,...r})=>r),load(key+'_'+endpoint+'.json').map(strip));
  }
}
const q=checked.sessions.qualifying.laps[1];
assert.equal(q.telemetry.length,326);
const preview={note:'This preview contains only the first three samples from each stream on the second qualifying lap. Summaries cover the full dataset.',driver:doc.driver,event:doc.event,pre_race:doc.pre_race,result:doc.result,totals:doc.totals,counts_by_session:Object.fromEntries(Object.entries(checked.sessions).map(([k,s])=>[k,s.counts??s.status])),sessions:{qualifying:{session_key:9193,laps:[{...q,telemetry:q.telemetry.slice(0,3),location:q.location.slice(0,3)}]}}};
fs.writeFileSync(name+'_preview.json',JSON.stringify(preview,null,2)+'\n');
console.log(checked.totals,fs.statSync(file).size,'bytes. Verified.');
