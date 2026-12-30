// Node 24+. Only public OpenF1 data. Existing complete responses are reused.
const fs = require('node:fs');
const path = require('node:path');
const {setTimeout: sleep} = require('node:timers/promises');
const args = process.argv.slice(2);
const batchIndex = args.findIndex(x=>x.startsWith('--batch-size='));
const limit = batchIndex<0 ? 10 : Number(args.splice(batchIndex,1)[0].slice('--batch-size='.length));
if(!Number.isInteger(limit)||limit<1||limit>10) throw Error('Batch size must be 1 to 10');
const workerIndex=args.findIndex(x=>x.startsWith('--workers='));
const workers=workerIndex<0?3:Number(args.splice(workerIndex,1)[0].slice('--workers='.length));
if(!Number.isInteger(workers)||workers<1||workers>5)throw Error('Worker count must be 1 to 5');
const meetings = args.filter(x=>/^\d+$/.test(x)).map(Number);
const sessions = args.filter(x=>!/^\d+$/.test(x));
const events = require('../../config/events.json').filter(e=>
  e.adapter==='standard' && (!meetings.length || meetings.includes(e.meeting_key)));
if(meetings.some(k=>!events.some(e=>e.meeting_key===k)) ||
   sessions.some(s=>!events.some(e=>Object.hasOwn(e.keys,s)))) throw Error('Invalid event or session');
const jobs = [];
for (const {path:folder,meeting_key,keys,unavailable_pit_sessions=[],fia_q1_session} of events) {
  const dir=path.join(__dirname,'../../..',folder,'raw');
  fs.mkdirSync(dir,{recursive:true});
  for (const name of Object.keys(keys)) {
    if(sessions.length&&!sessions.includes(name)) continue;
    const k=keys[name];
    const endpoints=['drivers','session_result','laps','stints','pit','position','weather','race_control','car_data','location'];
    if(name==='qualifying') endpoints.unshift('starting_grid');
    for(const e of endpoints) {
      if(e==='pit' && unavailable_pit_sessions.includes(k)) continue;
      if(e==='laps' && k===fia_q1_session) continue;
      jobs.push({dir,meeting_key,k,e,name});
    }
  }
}
jobs.sort((a,b)=>priority(a)-priority(b));
function priority({e,name}) {
  return (['car_data','location'].includes(e)? 1 : 0) + (name==='qualifying'?0:name==='race'?2:4);
}
let next=0;
async function download(job) {
  const {dir,meeting_key,k,e,ids}=job;
  const range=!ids?'':ids.length===1?'&driver_number='+ids[0]:'&driver_number>='+ids[0]+'&driver_number<='+ids.at(-1);
  const file=path.join(dir,k+'_'+e+(ids?'_batch_'+ids[0]+'_'+ids.at(-1):'')+'.json');
  if(fs.existsSync(file)) return;
  const response=await request(job,range);
  if(!response)return;
  const {rows,body}=response;
  if(ids) {
    const received=new Set(rows.map(x=>x.driver_number));
    if(!ids.every(id=>received.has(id))) throw Error('Missing drivers, received: '+[...received].join());
  }
  fs.writeFileSync(file+'.part',body??JSON.stringify(rows));
  fs.renameSync(file+'.part',file);
  console.log(k,e,range,rows.length);
}
async function request(job,range,interval) {
  const {dir,meeting_key,k,e,ids}=job;
  let url='https://api.openf1.org/v1/'+e+'?session_key='+k+range;
  if(interval?.from)url+='&date>='+new Date(interval.from).toISOString();
  if(interval?.to)url+='&date<'+new Date(interval.to).toISOString();
  for (let attempt=1;attempt<=5;attempt++) {
    while(Date.now()<next) await sleep(next-Date.now());
    next=Date.now()+2200;
    try {
      const r=await fetch(url,{signal:AbortSignal.timeout(140000)});
      if (!r.ok) {
        if(r.status===429) {
          const retry=r.headers.get('retry-after');
          const delay=Number.isFinite(+retry)?+retry*1000:Date.parse(retry)-Date.now();
          next=Math.max(next,Date.now()+Math.max(15000*attempt,delay||0));
        }
        const msg=(await r.text()).slice(0,200);
        if(ids&&(r.status===413||r.status===422&&/size|too large|too many|too much data|limit|exceed/i.test(msg))){
          if(ids.length>1){
            const split=Math.floor(ids.length/2);
            for(const batch of [ids.slice(0,split),ids.slice(split)])
              jobs.push({...job,ids:batch});
            return;
          }
          return splitInterval(job,range,interval);
        }
        if(interval&&r.status===404&&/no results|no data/i.test(msg))return {rows:[]};
        if([400,404,413,422].includes(r.status)) throw Object.assign(Error(r.status+' '+msg),{stop:true});
        throw Error(r.status+' '+msg);
      }
      const body=await r.text(), rows=JSON.parse(body);
      if (!Array.isArray(rows)||(!rows.length && e!=='pit'&&!interval) ||
          rows.some(x=>x.session_key!==k || x.meeting_key!==meeting_key)) throw Error('Invalid response: '+body.slice(0,150));
      if(ids&&rows.some(x=>x.driver_number<ids[0]||x.driver_number>ids.at(-1)||
        !Number.isFinite(Date.parse(x.date))||Date.parse(x.date)<interval?.from||Date.parse(x.date)>=interval?.to)){
        throw Error('Unexpected driver or timestamp: '+url);
      }
      return {rows,body};
    } catch(err) {
      console.error(k,e,attempt,err.message,err.cause?.message??'');
      if(attempt===5||err.stop) throw err;
      await sleep(2500*attempt);
    }
  }
}
async function splitInterval(job,range,interval) {
  const {dir,k}=job;
  // Keep the outer bounds open so samples before and after the session survive.
  const weather=JSON.parse(fs.readFileSync(path.join(dir,k+'_weather.json'),'utf8'));
  const dates=weather.map(x=>Date.parse(x.date));
  const start=interval?.from??Math.min(...dates);
  const end=interval?.to??Math.max(...dates);
  if(!(end-start>1000))throw Error('Cannot split UTC interval for '+k+range);
  const middle=Math.floor((start+end)/2);
  const left=await request(job,range,{from:interval?.from,to:middle});
  const right=await request(job,range,{from:middle,to:interval?.to});
  return {rows:left.rows.concat(right.rows)};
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
  await Promise.all(Array.from({length:workers},worker));
  for (const j of streams) {
    const {dir,k,e,name}=j;
    if(fs.existsSync(path.join(dir,k+'_'+e+'.json'))) continue;
    const ids=JSON.parse(fs.readFileSync(path.join(dir,k+'_drivers.json'),'utf8'))
      .map(d=>d.driver_number).sort((a,b)=>a-b);
    const n=Math.min(limit,name==='race'||name==='sprint'?5:10);
    // Resume with a different batch size without crossing a completed range.
    const done=new Set();
    for(const f of fs.readdirSync(dir)){
      const prefix=k+'_'+e+'_batch_';
      if(!f.startsWith(prefix)||!f.endsWith('.json'))continue;
      const [lo,hi]=f.slice(prefix.length,-5).split('_').map(Number);
      const rows=JSON.parse(fs.readFileSync(path.join(dir,f),'utf8'));
      const received=new Set(rows.map(r=>r.driver_number));
      if(!ids.includes(lo)||!ids.includes(hi)||lo>hi||
         !rows.every(r=>r.meeting_key===j.meeting_key && r.session_key===k &&
           r.driver_number>=lo && r.driver_number<=hi)) throw Error('Invalid batch '+f);
      for(const id of ids.filter(id=>id>=lo&&id<=hi)){
        if(!received.has(id)||done.has(id))throw Error('Incomplete or overlapping batch '+f);
        done.add(id);
      }
    }
    let group=[];
    for(const id of ids){
      if(!done.has(id))group.push(id);
      if(group.length===n||done.has(id)||id===ids.at(-1)){
        if(group.length)jobs.push({...j,ids:group});
        group=[];
      }
    }
  }
  await Promise.all(Array.from({length:workers},worker));
}
run().catch(err=>{console.error(err);process.exitCode=1});
