// Node 24+. Only public OpenF1 data. Existing complete responses are reused.
const fs = require('node:fs');
const path = require('node:path');
const {setTimeout: sleep} = require('node:timers/promises');
const events = require('../../config/events.json').filter(e=>e.adapter==='yas');
const jobs = [];
for (const {path:folder,meeting_key,keys} of events) {
  const dir=path.join(__dirname,'../..',folder,'raw');
  fs.mkdirSync(dir,{recursive:true});
  for (const name of ['qualifying','race','fp1','fp2','fp3']) {
    if(process.argv.length>2&&!process.argv.slice(2).includes(name)) continue;
    const k=keys[name];
    const endpoints=['drivers','session_result','laps','stints','pit','position','weather','race_control','car_data','location'];
    if(name==='qualifying') endpoints.unshift('starting_grid');
    for(const e of endpoints) jobs.push({dir,meeting_key,k,e,name});
  }
}
jobs.sort((a,b)=>priority(a)-priority(b));
function priority({e,name}) {
  return (['car_data','location'].includes(e)? 1 : 0) + (name==='qualifying'?0:name==='race'?2:4);
}
let next=0;
async function download({dir,meeting_key,k,e,ids}) {
  const range=ids?'&driver_number>='+ids[0]+'&driver_number<='+ids.at(-1):'';
  const file=path.join(dir,k+'_'+e+(ids?'_batch_'+ids[0]+'_'+ids.at(-1):'')+'.json');
  if(fs.existsSync(file)) return;
  const url='https://api.openf1.org/v1/'+e+'?session_key='+k+range;
  for (let attempt=1;attempt<=5;attempt++) {
    while(Date.now()<next) await sleep(next-Date.now());
    next=Date.now()+2200;
    try {
      const r=await fetch(url,{signal:AbortSignal.timeout(140000)});
      if (!r.ok) {
        if(r.status===429) next=Date.now()+Math.max(15000,(+r.headers.get('retry-after')||0)*1000);
        const msg=(await r.text()).slice(0,200);
        if([400,413,422].includes(r.status)) throw Object.assign(Error(r.status+' '+msg),{stop:true});
        throw Error(r.status+' '+msg);
      }
      const body=await r.text(), rows=JSON.parse(body);
      if (!Array.isArray(rows)||(!rows.length && e!=='pit') ||
          rows.some(x=>x.session_key!==k || x.meeting_key!==meeting_key)) throw Error('Invalid response: '+body.slice(0,150));
      if(ids) {
        const received=[...new Set(rows.map(x=>x.driver_number))].sort((a,b)=>a-b);
        if(!ids.every(id=>received.includes(id))) throw Object.assign(Error('Missing drivers, received: '+received.join()),{stop:true});
      }
      fs.writeFileSync(file+'.part',body);
      fs.renameSync(file+'.part',file);
      console.log(k,e,range,rows.length);
      return;
    } catch(err) {
      console.error(k,e,attempt,err.message,err.cause?.message??'');
      if(attempt===5||err.stop) throw err;
      await sleep(2500*attempt);
    }
  }
}
async function worker() {
  while (jobs.length) {
    const job=jobs.shift();
    try { await download(job); }
    catch (err) { console.error(job.k,job.e,err.message); process.exitCode=1; }
  }
}
async function run() {
  const streams=jobs.filter(j=>['car_data','location'].includes(j.e));
  jobs.splice(0,jobs.length,...jobs.filter(j=>!streams.includes(j)));
  await Promise.all([worker(),worker(),worker()]);
  for (const j of streams) {
    const {dir,k,e,name}=j;
    if(fs.existsSync(path.join(dir,k+'_'+e+'.json'))) continue;
    const ids=JSON.parse(fs.readFileSync(path.join(dir,k+'_drivers.json'),'utf8'))
      .map(d=>d.driver_number).sort((a,b)=>a-b);
    const n=name==='race'?5:10;
    for(let i=0;i<ids.length;i+=n) jobs.push({...j,ids:ids.slice(i,i+n)});
  }
  await Promise.all([worker(),worker(),worker()]);
}
run().catch(err=>{console.error(err);process.exitCode=1});
