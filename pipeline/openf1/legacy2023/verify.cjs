const fs=require('fs'),assert=require('node:assert/strict');
process.chdir(require('node:path').resolve(__dirname,'../../../data/events/2023/abu_dhabi'));
const load=p=>JSON.parse(fs.readFileSync(p,'utf8'));
const root=load('Abu_Dhabi_2023_full.json'), brief=load('Abu_Dhabi_2023_overview.json');
const q={};
for(const field of ['car_data','location'])q[field]=Object.groupBy(load('raw/9193_'+field+'.json'),x=>x.driver_number);
let sessions=0, laps=0, samples=0, coords=0,empty=[];
for(const section of ['drivers','fp1_only_drivers']){
for(const [i,d] of root[section].entries()){
  const id=d.driver.driver_number;
  assert.deepEqual(d,load(brief[section][i].file));
  for(const [sname,s] of Object.entries(d.sessions)){
    if(!s.counts) continue;
    sessions++;
    const k=s.session_key;
    const windows=[...s.laps,...s.outside_laps];
    for(const l of s.laps){
      laps++;
      if(!l.telemetry.length)empty.push([id,k,l.lap_number]);
      assert(l.telemetry.every(x=>x.t_s>=0&&x.t_s<l.window.duration_s));
      assert(l.location.every(x=>x.t_s>=0&&x.t_s<l.window.duration_s));
    }
    for(const [field,e] of [['telemetry','car_data'],['location','location']]){
      const raw=k===9193?q[e][id]:load('raw/'+k+'_'+e+'_'+id+'.json');
      const stream=windows.flatMap(x=>x[field]).sort((x,y)=>x.date<y.date?-1:x.date>y.date?1:0);
      assert.equal(raw.length,stream.length);
      const fields=Object.keys(raw[0]).filter(a=>!['session_key','meeting_key','driver_number'].includes(a));
      for(let j=0;j<raw.length;j++)for(const a of fields)if(raw[j][a]!==stream[j][a])throw Error([k,id,field,j,a].join());
      if(field==='telemetry')samples+=raw.length;else coords+=raw.length;
    }
  }
}
}
assert.equal(sessions,100);
assert.equal(laps,2625);
assert.equal(samples,root.totals.telemetry);
assert.equal(coords,root.totals.location);
assert.deepEqual(empty, [1,2,3,4].map(i=>[3,9191,i]));
console.log({sessions,laps,samples,coords,empty});
