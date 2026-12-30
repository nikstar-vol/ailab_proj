const fs=require("node:fs"),assert=require("node:assert/strict");
const {config,keys,get,stream}=require('./raw.cjs');
const {year,round,meeting_key,dates}=config;
const lateWithdrawals=config.post_qualifying_withdrawals??[];
const ms=Date.parse,iso=t=>new Date(t).toISOString();
const meta={}, common={};
for(const [key,k] of Object.entries(keys)){
  const m=meta[key]={};
  m.pitAvailable=!config.unavailable_pit_sessions?.includes(k);
  for(const e of ['drivers','session_result','laps','stints','pit','position']){
    const data=e==='pit'&&!m.pitAvailable ? [] : get(k,e);
    m[e]=Object.groupBy(data,x=>x.driver_number);
  }
  const rosterSize = config.grid.length+
    (key==='race'?0:lateWithdrawals.length)+
    (key==='fp1'||key==='fp2'?(config.withdrawn?.length??0):0);
  assert.equal(Object.keys(m.drivers).length,rosterSize);
  common[key]={session_key:k,weather:get(k,'weather'),race_control:get(k,'race_control')};
}
const grid=get(keys.qualifying,'starting_grid').sort((a,b)=>a.position-b.position);
for(const [i,row] of grid.entries())assert.equal(row.position,i+1);
assert.deepEqual(grid.filter(row=>lateWithdrawals.includes(row.driver_number)).map(row=>row.driver_number),lateWithdrawals);
const rawGrid=grid.map(x=>x.driver_number).filter(id=>!lateWithdrawals.includes(id));
const ids=config.grid;
assert.deepEqual(rawGrid,config.openf1_grid??ids);
assert.deepEqual(new Set(rawGrid),new Set(ids));
for(const [i,id] of ids.entries()){
  const result=meta.race.session_result[id][0];
  assert.equal(result.dns,config.dns?.includes(id)??false);
  assert.equal(result.position,config.classified.indexOf(id)+1||null);
  assert.equal(result.number_of_laps,config.race_laps_in_grid_order[i]);
  const q=meta.qualifying.session_result[id]?.[0];
  const time=config.qualifying_disqualifications?.includes(id)?null:q?.duration[0]??null;
  assert.equal(time===null?null:Math.round(time*1000),config.q1_ms_in_grid_order[i]);
}
const extras=Object.keys(meta.fp1?.drivers??{}).map(Number).filter(x=>!ids.includes(x)&&!lateWithdrawals.includes(x));
const withdrawn=[...(config.withdrawn??[]),...(config.replacements??[]).map(x=>x.out)];
assert.deepEqual(extras.filter(id=>meta.fp2?.drivers[id]),withdrawn);
const substitutes=extras.filter(id=>!withdrawn.includes(id));
const nonStarters=config.dns??[];
const starters=ids.filter(id=>!nonStarters.includes(id));
for(const [key,k] of Object.entries(keys)){
  if(key!=='fp1'){
    const roster=new Set(ids);
    if(key!=='race')for(const id of lateWithdrawals)roster.add(id);
    if(key==='fp2'){
      for(const id of withdrawn)roster.add(id);
      for(const change of config.replacements??[])roster.delete(change.in);
    }
    assert.deepEqual(new Set(Object.keys(meta[key].drivers).map(Number)),roster);
  }
  for(const e of ['car_data','location'])meta[key][e]=stream(k,e);
}
const qStarts=common.qualifying.race_control.filter(x=>x.message==='SESSION STARTED');
const counts=()=>({laps:0,telemetry:0,location:0,telemetry_in_laps:0,telemetry_outside_laps:0,laps_without_telemetry:0});
function add(to,from){for(const f in to)to[f]+=from[f]}
function strip({driver_number,session_key,meeting_key,...data}){return data}
const issues=[];
function buildSession(id,key){
  const k=keys[key],m=meta[key];
  if(!m.drivers[id])return {session_key:k,status:'did_not_participate',laps:[]};
  const official=m.session_result[id]?.[0]??null;
  assert.equal(official===null,config.unclassified_sessions?.[k]?.includes(id)??false);
  const source=(m.laps[id]??[]).slice().sort((a,b)=>a.lap_number-b.lap_number);
  const ambiguous=config.ambiguous_laps?.[k]?.[id]??[];
  const count=official?.number_of_laps??0;
  const excluded=config.excluded_timing?.[k]?.[id];
  const sparse=config.sparse_timing?.[k]?.[id];
  const fiaQ1=config.fia_q1_session===k;
  if(fiaQ1)assert.equal(source.length,config.q1_ms_in_grid_order[ids.indexOf(id)]===null?0:1);
  const eligible=source.filter(x=>x.lap_number<=count);
  if(excluded!==undefined)assert.equal(source.length-eligible.length,excluded);
  const rows=eligible.filter(x=>!ambiguous.includes(x.lap_number));
  if(ambiguous.length){
    assert.equal(eligible.at(-1)?.lap_number,count);
    assert.equal(new Set(source.map(x=>x.lap_number)).size,source.length);
  }else if(!fiaQ1)assert.equal(eligible.length,sparse??count);
  assert.deepEqual(source.filter(x=>ambiguous.includes(x.lap_number)).map(x=>x.lap_number),ambiguous);
  if(excluded===undefined)assert(source.filter(x=>x.lap_number>count).every(x=>x.lap_duration==null));
  const stints=m.stints[id]??[],pit=m.pit[id]??[];
  const s={session_key:k,status:'participated',counts:counts(),classification:official,
    stints,pit_events:pit,...(!m.pitAvailable?{pit_events_available:false}:{}),
    laps:[],position_updates:m.position[id]??[],outside_laps:[],excluded_lap_records:source.filter(x=>!rows.includes(x))};
  const streams={},idx={telemetry:0,location:0};
  for(const [field,e] of [['telemetry','car_data'],['location','location']]){
    const raw=m[e][id];
    assert(raw.length);
    streams[field]=raw;
    s.counts[field]=raw.length;
  }
  const take=(end,start)=>{
    const chunk={};
    for(const [field,a] of Object.entries(streams)){
      const p=idx[field];
      while(idx[field]<a.length&&ms(a[idx[field]].date)<end)idx[field]++;
      chunk[field]=a.slice(p,idx[field]).map(row=>{
        const x=strip(row);
        if(start!=null)x.t_s=(ms(row.date)-start)/1000;
        return x;
      });
    }
    return chunk;
  };
  function outside(t,i){
    const chunk=take(t);
    if(chunk.telemetry.length||chunk.location.length)s.outside_laps.push({after_lap:rows[i-1]?.lap_number??null,before_lap:rows[i]?.lap_number??null,...chunk});
  }
  let previous=-Infinity;
  for(const [i,r] of rows.entries()){
    if(sparse!==undefined)assert(r.lap_number>(rows[i-1]?.lap_number??0));
    else if(!fiaQ1)assert.equal(r.lap_number,i+1+(ambiguous.length?rows[0].lap_number-1:0));
    const flags=[];
    let start=ms(r.date_start??pit.find(x=>x.lap_number===r.lap_number)?.date);
    const next=ms(source.find(x=>x.lap_number===r.lap_number+1)?.date_start);
    if(!Number.isFinite(start)&&i===0&&r.is_pit_out_lap&&r.lap_duration>0&&Number.isFinite(next)){
      start=next-Math.round(r.lap_duration*1000);
      flags.push('estimated_start_from_duration');
    }else if(!r.date_start&&r.lap_number===1&&
      (key==='race'&&config.pit_lane_starts?.includes(id)||key==='sprint'&&config.sprint_pit_lane_starts?.includes(id)||
       sparse!==undefined&&['race','sprint'].includes(key))){
      // Use the shared start of the race, not the time of the pit exit.
      start=ms(common[key].race_control.find(x=>x.message==='SESSION STARTED')?.date);
      flags.push('start_from_race_control');
    }else if(!Number.isFinite(start)&&i===0&&r.is_pit_out_lap&&r.lap_duration==null){
      const green=ms(common[key].race_control.find(x=>x.message==='SESSION STARTED')?.date);
      const moving=streams.telemetry.find(p=>p.speed>0&&ms(p.date)>=green&&ms(p.date)<next);
      start=ms(moving?.date);
      flags.push('estimated_start_first_motion');
    }else if(!r.date_start)flags.push('start_from_pit_event');
    const finish=r.lap_duration==null?NaN:start+Math.round(r.lap_duration*1000);
    assert(Number.isFinite(start)&&start>=previous,'Invalid start '+[k,id,r.lap_number]);
    if(r.lap_duration==null)flags.push('no_official_duration');
    let end=next,method='next_start';
    if(Number.isFinite(finish)&&(!Number.isFinite(next)||next-finish>1000)){end=finish;method=fiaQ1?'fia_finish_whole_second':'start_plus_duration'}
    if(fiaQ1)flags.push('fia_finish_whole_second');
    if(!Number.isFinite(end)&&rows[i+1]){
      end=ms(rows[i+1].date_start??pit.find(x=>x.lap_number===rows[i+1].lap_number)?.date);
      assert(Number.isFinite(end),'Missing next lap boundary '+[k,id,r.lap_number]);
      method='next_recorded_start';
    }
    if(!Number.isFinite(end)){
      end=Math.max(...Object.values(streams).map(a=>ms(a.at(-1).date)))+1;
      method='end_of_stream';
    }
    if(!r.lap_duration&&(end-start>200000||!Number.isFinite(next))){
      let since=null,seenMoving=false;
      for(const p of streams.telemetry){
        const t=ms(p.date);
        if(t<start)continue;
        if(t>=end)break;
        if(p.speed>0){since=null;seenMoving=true;continue}
        if(!seenMoving)continue;
        since??=t;
        if(t-since>=30000){end=since;method='estimated_stationary';break}
      }
      if(end-start>200000){
        const red=common[key].race_control.find(x=>x.flag==='RED'&&ms(x.date)>start&&ms(x.date)<end);
        if(red&&ms(streams.telemetry[0].date)>ms(red.date)){end=ms(red.date);method='red_flag_cutoff_no_data'}
      }
      flags.push('approximate_end');
    }
    assert(end>start&&(!Number.isFinite(next)||end<=next),'Invalid window '+[k,id,r.lap_number,start,end,next]);
    previous=end;
    outside(start,i);
    const chunk=take(end,start),a=chunk.telemetry;
    const speeds=a.map(x=>x.speed);
    const stint=stints.find(x=>x.lap_start<=r.lap_number&&x.lap_end>=r.lap_number);
    if(!a.length){flags.push('no_telemetry');s.counts.laps_without_telemetry++}
    if(!chunk.location.length)flags.push('no_location');
    const gaps=a.map((x,j)=>ms(x.date)-(j?ms(a[j-1].date):start));
    if(a.length)gaps.push(end-ms(a.at(-1).date));
    const gap=a.length?Math.max(...gaps)/1000:null;
    if(gap>2)flags.push('gap_over_2s');
    if(a.some(x=>x.throttle>100||x.brake>100))flags.push('raw_control_over_100');
    const phase=key==='qualifying'?'Q'+qStarts.findLast(q=>ms(q.date)<=start).qualifying_phase:null;
    const best=phase&&!config.qualifying_disqualifications?.includes(id)?official.duration[Number(phase[1])-1]:null;
    const lap={lap_number:r.lap_number,...(phase?{segment:phase,matches_official_best:best!=null&&best===r.lap_duration}:{}),
      compound:stint?.compound??null,stint_number:stint?.stint_number??null,timing:strip(r),
      window:{start_utc:iso(start),end_utc:iso(end),method,duration_s:(end-start)/1000},flags,
      summary:{telemetry_count:a.length,location_count:chunk.location.length,min_speed_kmh:a.length?Math.min(...speeds):null,max_speed_kmh:a.length?Math.max(...speeds):null,max_gap_s:gap},...chunk};
    if(flags.length)issues.push([key,id,r.lap_number,flags.join(','),method,a.length,gap]);
    s.laps.push(lap);
  }
  outside(Infinity,rows.length);
  s.counts.laps=rows.length;
  s.counts.telemetry_in_laps=s.laps.reduce((v,x)=>v+x.telemetry.length,0);
  s.counts.telemetry_outside_laps=s.outside_laps.reduce((v,x)=>v+x.telemetry.length,0);
  assert.equal(s.counts.telemetry_in_laps+s.counts.telemetry_outside_laps,s.counts.telemetry);
  return s;
}
const event={year,round,meeting_key,grand_prix:config.grand_prix,circuit:config.circuit,dates};
if(config.pending_sessions?.length)event.pending_sessions=config.pending_sessions;
const officialBase='https://www.formula1.com/en/results/'+year+'/races/'+meeting_key+'/'+config.slug+'/';
const sources={api:'https://api.openf1.org/v1/',endpoints:['drivers','starting_grid','session_result','laps','stints','pit','position','weather','race_control','car_data','location'],official:officialBase+'race-result',grid:officialBase+'starting-grid',qualifying:officialBase+'qualifying'};
const guide={
  availability:'pit_events_available=false marks missing pit data. estimated_start_first_motion uses the first moving car sample after the session opens for an untimed initial out lap with no recorded start or pit exit.',
  example:'drivers[0].sessions.qualifying.laps[1].telemetry[0] is the first sample of the second qualifying lap for the driver on pole.',
  order:'drivers lists race starters in grid order. non_starters holds withdrawals and DNS entries. fp1_only_drivers lists FP1 substitutes. shared_sessions holds weather and race control messages.',
  units:'Timestamps use UTC. Lap time and t_s are in seconds, speed in km/h and rpm in revolutions per minute. All original OpenF1 codes and unusual values are preserved, including brake and drs. Samples have not been interpolated.',
  streams:'telemetry and location have independent date timestamps. t_s measures seconds since the window opened. Coordinates x, y and z use the original scale. Nested samples inherit the driver, session and meeting identifiers.',
  windows:'Each window covers [start_utc, end_utc). It normally ends at the next lap start. If that start is more than one second later than the end calculated from lap duration, the calculated end takes precedence. Out laps can include time in the pits.',
  flags:'start_from_pit_event uses the pit exit time. approximate_end uses a stop of at least 30 seconds, a red flag, the next lap start or the end of the stream. gap_over_2s marks gaps over two seconds, including gaps at window boundaries. Empty arrays indicate missing samples.',
  context:'outside_laps contains samples outside lap windows. excluded_lap_records holds ambiguous timing records and records beyond the official lap count. The timing field can include deleted times. Use classification for official best times.',
  prediction:'Exclude result, race data and summaries that include the race from pre-race features.'
};
if(config.fia_q1_session){
  const {classification,sector_analysis}=JSON.parse(fs.readFileSync('raw/'+config.fia_q1_session+'_fia_q1.json','utf8'));
  sources.fia={classification,sector_analysis};
  guide.example='drivers[0].sessions.qualifying.laps[0].telemetry[0] is the first sample of the pole sitter’s selected Q1 lap.';
  guide.fia_q1='Only the official Q1 laps are available. FIA durations have millisecond precision. The window start is the finish time reported to the nearest second minus the official duration.';
}
const root={event,sources,guide,totals:counts(),by_session:Object.fromEntries(Object.keys(keys).map(k=>[k,counts()])),drivers:[],fp1_only_drivers:[]};
fs.mkdirSync('drivers',{recursive:true});
const files=[];
function encode(x,depth=0){
  if(!x||typeof x!=='object')return JSON.stringify(x);
  const arr=Array.isArray(x),entries=Object.entries(x);
  if(!entries.length||x.date||arr&&typeof x[0]!=='object')return JSON.stringify(x);
  const pad='  '.repeat(depth);
  return (arr?'[':'{')+'\n'+entries.map(([k,v])=>pad+'  '+(arr?'':JSON.stringify(k)+': ')+encode(v,depth+1)).join(',\n')+'\n'+pad+(arr?']':'}');
}


const non_starters=[];
for(const id of [...starters,...substitutes,...nonStarters,...withdrawn,...lateWithdrawals]){
  const index=ids.indexOf(id);
  const main=index>=0;
  const roster=main?meta.race:lateWithdrawals.includes(id)?meta.qualifying:meta.fp1;
  const d=roster.drivers[id][0];
  const r=meta.race.session_result[id]?.[0],q=meta.qualifying.session_result[id]?.[0];
  const driver={driver_number:id,name:d.first_name+' '+d.last_name,code:d.name_acronym,team:d.team_name,country_code:d.country_code};
  const validQualifying=config.qualifying_disqualifications?.includes(id)?null:q;
  const pre_race=main?{grid_position:index+1,qualifying_position:validQualifying?.position??null,
    qualifying_seconds:{Q1:validQualifying?.duration[0]??null,Q2:validQualifying?.duration[1]??null,Q3:validQualifying?.duration[2]??null}}:null;
  const result=main?{finish_position:r.position,target:r.dns?null:r.position>=1&&r.position<=3?r.position:0,points:r.points,laps_completed:r.number_of_laps,dnf:r.dnf,duration_s:r.duration,gap_to_leader:r.gap_to_leader}:null;
  const out={driver,pre_race,result,totals:counts(),sessions:{}};
  const profile={driver,pre_race,result,totals:out.totals,sessions:{}};
  for(const key of Object.keys(keys)){
    const s=out.sessions[key]=buildSession(id,key);
    if(s.counts){
      add(out.totals,s.counts);add(root.totals,s.counts);add(root.by_session[key],s.counts);
      profile.sessions[key]={...s.counts,position:s.classification?.position??null,official_time_s:s.classification?.duration??null};
      if(key==='race'){
        const fastest=s.laps.filter(l=>l.timing.lap_duration>0).sort((a,b)=>a.timing.lap_duration-b.timing.lap_duration)[0];
        result.fastest_recorded_lap=fastest?{lap_number:fastest.lap_number,time_s:fastest.timing.lap_duration}:null;
      }
    }else profile.sessions[key]=null;
  }
  const isWithdrawal=withdrawn.includes(id)||lateWithdrawals.includes(id);
  const dest='drivers/'+(main?String(index+1).padStart(2,'0'):isWithdrawal?'WD':'FP1')+'_'+driver.code+'.json';
  const data=encode(out);
  fs.writeFileSync(dest,data+'\n');
  profile.file=dest;
  if(nonStarters.includes(id)||isWithdrawal)non_starters.push(profile);
  else {
    files.push(dest);
    root[main?'drivers':'fp1_only_drivers'].push(profile);
  }
  console.log(driver.code,out.totals.laps,out.totals.telemetry,out.totals.laps_without_telemetry);
}
fs.writeFileSync('quality.json',JSON.stringify(issues));
const stem=config.stem;
const {drivers,fp1_only_drivers,...header}=root;
const summary={event,totals:root.totals,by_session:root.by_session,drivers,fp1_only_drivers,quality_notes:issues.filter(a=>a[3].includes('no_telemetry')),note:'Each quality_notes row lists the session, driver number, lap, flags, method used to determine the end of the window, sample count and maximum gap in seconds.'};
if(config.unavailable_pit_sessions)summary.unavailable_pit_sessions=config.unavailable_pit_sessions;
if(non_starters.length)summary.non_starters=non_starters;
fs.writeFileSync(stem+'_overview.json',JSON.stringify(summary,null,2)+'\n');
const fd=fs.openSync(stem+'_full.json','w');
const write=x=>fs.writeFileSync(fd,x);
write(JSON.stringify(header,null,2).slice(0,-1));
for(const [i,f] of files.entries()){
  write(i===0?', "drivers": [\n':i===starters.length?'\n], "fp1_only_drivers": [\n':',\n');
  write(fs.readFileSync(f));
}
if(!substitutes.length)write('], "fp1_only_drivers": [');
if(non_starters.length){
  write('], "non_starters": [');
  write(non_starters.map(d=>fs.readFileSync(d.file,'utf8')).join(',\n'));
}
write('], "shared_sessions": '+encode(common)+'\n}\n');
fs.closeSync(fd);
console.log(root.totals,fs.statSync(stem+'_full.json').size);
