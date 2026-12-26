const fs=require('fs'),assert=require('node:assert/strict');
process.chdir(require('node:path').resolve(__dirname,'../../../data/events/2023/abu_dhabi/raw'));
for(let file of fs.readdirSync('.').filter(f=>f.includes('batch')&&f.endsWith('.json'))){
const [k,stream]=[file.slice(0,4),file.includes('location')?'location':'car_data'];
const rows=JSON.parse(fs.readFileSync(file,'utf8'));
const parts=Object.groupBy(rows,r=>r.driver_number);
console.log(file,rows.length,Object.keys(parts).join(','));
for(let [id,arr] of Object.entries(parts)){
const f=k+'_'+stream+'_'+id+'.json';
if(!fs.existsSync(f)&&!fs.existsSync(f+'.tmp'))fs.writeFileSync(f,JSON.stringify(arr),{flag:'wx'});
else if(fs.existsSync(f))assert.deepEqual(JSON.parse(fs.readFileSync(f,'utf8')),arr);
}
}
