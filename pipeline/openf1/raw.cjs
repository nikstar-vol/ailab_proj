const fs=require('node:fs'), path=require('node:path'), assert=require('node:assert/strict');
// Preserve the original year aliases for the two Abu Dhabi exports.
const arg=Number(process.argv[2]);
const meeting=({2024:1252,2025:1276})[arg]??arg;
const config=require('../../config/events.json').find(e=>e.adapter==='standard'&&e.meeting_key===meeting);
assert(config,'Pass a registered OpenF1 meeting key');
const pending=config.pending_sessions??[];
assert(pending.every(name=>Object.hasOwn(config.keys,name)&&!['qualifying','race'].includes(name)));
const keys=Object.fromEntries(Object.entries(config.keys).filter(([name])=>!pending.includes(name)));
process.chdir(path.join(__dirname,'../..',config.path));
const load=p=>JSON.parse(fs.readFileSync(p,'utf8'));
const get=(k,e)=>load('raw/'+k+'_'+e+'.json');
function stream(k,e) {
  const prefix=k+'_'+e;
  const files=fs.existsSync('raw/'+prefix+'.json')?[prefix+'.json']:
    fs.readdirSync('raw').filter(f=>f.startsWith(prefix+'_batch_')&&f.endsWith('.json'));
  const data={},roster=get(k,'drivers').map(d=>d.driver_number).sort((a,b)=>a-b);
  for(const f of files) {
    const rows=load('raw/'+f);
    assert(rows.every(x=>x.session_key===k&&x.meeting_key===config.meeting_key),f);
    for(const [id,group] of Object.entries(Object.groupBy(rows,x=>x.driver_number))) {
      if(!roster.includes(Number(id)))continue; // Unassigned numbers stay in raw only.
      assert(!data[id],'Overlapping batches '+f);
      if(!group.every((x,i)=>!i||x.date>=group[i-1].date))group.sort((a,b)=>Date.parse(a.date)-Date.parse(b.date));
      data[id]=group;
    }
  }
  assert.deepEqual(Object.keys(data).map(Number),roster,prefix);
  return data;
}
module.exports={config,keys,load,get,stream};
