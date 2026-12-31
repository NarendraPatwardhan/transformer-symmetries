'use strict';
// Independently recovered actual per-slot reductions only: no fresh model runs.
const fs=require('fs'),p=require('path'),read=f=>JSON.parse(fs.readFileSync(f,'utf8')),must=(x,m)=>{if(!x)throw Error(m)};
const [dir]=process.argv.slice(2),manifest=read(p.join(__dirname,'prospective-manifest.json')),clocks=[0,32,128,256],rows=[];
for(let slot=0;slot<16;slot++){
 const x=read(p.join(dir,slot+'.json')),q=manifest.plan[slot];
 must(x.slot===slot&&x.block===q.block&&x.arm===q.arm&&x.rows.length===4,'identity slot '+slot);
 must(/^[0-9a-f]{64}$/.test(x.initialization)&&/^[0-9a-f]{64}$/.test(x.common_initialization),'initial identity');
 for(let i=0;i<4;i++){const a=x.rows[i],m=a.metrics,clock=clocks[i],params=80+2112*q.depth,per=9*(48+2048*q.depth)+2*44*q.depth*16;
  must(a.clock===clock&&/^[0-9a-f]{64}$/.test(a.stream)&&/^[0-9a-f]{64}$/.test(a.checkpoint_sha256),'checkpoint binding');
  must(m['active-parameters']===params&&m['processed-examples']===clock*16&&m['training-forward-leading-macs']===clock*16*per&&m['training-backward-leading-macs']===clock*32*per&&m['evaluation-forward-leading-macs']===256*per&&m['evaluation-vjp-backward-leading-macs']===256*per,'actual work mismatch');
  for(const field of manifest.metrics)must(Number.isFinite(m[field.name])&&(!field.nonnegative||m[field.name]>=0),'bad measurement '+field.name);
  must(a.K.length===3&&a.K.every(k=>k.length===3&&k.every(Number.isFinite)),'K shape');must(a.native.competent===(a.native.risk<=.4&&a.native.invariant>=.6&&a.native.trained>=.4),'competence mismatch');
 }
 rows.push(x);
}
const blocks=Array.from({length:4},(_,i)=>rows.filter(r=>r.block===i));
for(let i=0;i<4;i++){const b=blocks[i];must(b.length===4&&new Set(b.map(r=>r.common_initialization)).size===1,'matched common init');for(let d of [2,4])must(new Set(b.filter(r=>r.arm.startsWith('depth'+d+'-')).map(r=>r.initialization)).size===1,'within-depth matched init');for(let c=0;c<4;c++)must(new Set(b.map(r=>r.rows[c].stream)).size===1,'matched stream clock '+clocks[c]);}
must(new Set(blocks.map(b=>b[0].common_initialization)).size===4&&new Set(blocks.map(b=>b[0].rows[3].stream)).size===4,'duplicate independent block');
const summary=values=>{const mean=values.reduce((a,b)=>a+b)/values.length;return {values,mean,min:Math.min(...values),max:Math.max(...values),sampleSD:Math.sqrt(values.reduce((a,b)=>a+(b-mean)**2,0)/(values.length-1)),positive:values.filter(x=>x>0).length,negative:values.filter(x=>x<0).length}};
const contrasts={};for(const c of manifest.contrasts){let values=blocks.map(b=>Object.entries(c.coeff).reduce((total,[arm,k])=>{let r=b.find(x=>x.arm===arm).rows.find(q=>q.clock===c.clock);return total+k*r.metrics[c.metric]},0)/c.divisor);contrasts[c.name]={metric:c.metric,unit:c.unit,clock:c.clock,...summary(values)};}
const arms={};for(const arm of [...new Set(manifest.plan.map(x=>x.arm))]){let b=rows.filter(x=>x.arm===arm);arms[arm]=Object.fromEntries(clocks.map((clock,index)=>[clock,{metrics:Object.fromEntries(manifest.metrics.map(m=>[m.name,summary(b.map(v=>v.rows[index].metrics[m.name]))])),competentBlocks:b.filter(v=>v.rows[index].native.competent).length,K:Array.from({length:3},(_,i)=>Array.from({length:3},(_,j)=>summary(b.map(v=>v.rows[index].K[i][j]))))}]));}
console.log(JSON.stringify({schema:'q3-target-modes-complete-matched-summary-v1',independentBlocks:4,nativeFits:16,checkpointReadouts:64,matchedGuard:'four distinct seed blocks; exact common initialization, within-depth initial parameters, each-clock stream equality, actual work',contrasts,arms},null,2));
