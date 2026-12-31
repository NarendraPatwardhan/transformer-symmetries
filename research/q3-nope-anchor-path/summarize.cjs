'use strict';
// Aggregate independently scored exact frozen evaluations; never perform training.
const fs=require('fs'),p=require('path'),read=f=>JSON.parse(fs.readFileSync(f,'utf8')),must=(x,m)=>{if(!x)throw Error(m)};
const [dir]=process.argv.slice(2),manifest=read(p.join(__dirname,'prospective-manifest.json')),rows=[],branches=['CC','CS','SC','SS'];
for(let i=0;i<24;i++) {
 const row=read(p.join(dir,i+'.json')),expected=manifest.plan[i];
 must(row.slot===i&&row.block===expected.block&&row.arm===expected.arm&&Object.keys(row.responses).sort().join(',')===branches.join(','),'source identity '+i);
 must(row.priorParity==='512 exact actual prediction rows'&&row.firstGuard==='same first-layer masses under later intervention'&&row.zeroTraining===0,'native replay or invariant guard failure');
 must(row.measurements['prior-parity-guard']===1&&row.measurements['unchanged-first-guard']===1&&row.measurements['zero-training-work']===0,'measurement guard failure');
 for(const field of manifest.metrics)must(Number.isFinite(row.measurements[field.name])&&(!field.nonnegative||row.measurements[field.name]>=0),'nonfinite/invalid '+field.name);
 for(const b of branches)for(const m of ['risk','order','invariant','firstSpan','laterSpan'])must(Number.isFinite(row.responses[b][m]),'invalid native branch measurement');
 const r=row.responses,m=row.measurements;must(m['first-at-C']===(r.SC.order-r.CC.order)&&m['later-at-C']===(r.CS.order-r.CC.order)&&m['first-at-S']===(r.SS.order-r.CS.order)&&m['later-at-S']===(r.SS.order-r.SC.order)&&m.interaction===((r.SS.order-r.SC.order)-r.CS.order)+r.CC.order,'contrast arithmetic differs');
 rows.push(row);
}
const blocks=Array.from({length:4},(_,i)=>rows.filter(r=>r.block===i)),arms=[...new Set(manifest.plan.map(r=>r.arm))].sort();
for(const b of blocks)must(b.length===6&&b.map(r=>r.arm).sort().join(',')===arms.join(','),'matched block missing arm');
must(new Set(manifest.plan.map(r=>r.source_outcome_packet_sha256)).size===24,'source outcome twice');
const summary=values=>{const mean=values.reduce((a,b)=>a+b)/values.length;return {values,mean,min:Math.min(...values),max:Math.max(...values),sampleSD:Math.sqrt(values.reduce((a,b)=>a+(b-mean)**2,0)/(values.length-1)),positive:values.filter(x=>x>0).length,negative:values.filter(x=>x<0).length}};
const contrasts={};for(const c of manifest.contrasts){let metric=c.metric.replace(/^logic\./,''),v=blocks.map(b=>Object.entries(c.coeff).reduce((s,[arm,k])=>s+k*b.find(x=>x.arm===arm).measurements[metric],0)/c.divisor);contrasts[c.name]={metric,clock:c.clock,unit:c.unit,...summary(v)};}
const byArm=Object.fromEntries(arms.map(arm=>{let b=blocks.map(bl=>bl.find(r=>r.arm===arm));return [arm,{measurements:Object.fromEntries(manifest.metrics.map(m=>[m.name,summary(b.map(x=>x.measurements[m.name]))])),beta:Object.fromEntries(branches.map(k=>[k,Array.from({length:8},(_,j)=>summary(b.map(x=>x.responses[k].beta[j])))]))}]}));
console.log(JSON.stringify({schema:'q3-anchor-path-complete-matched-summary-v1',independentOriginalSourceBlocks:4,newIndependentUnits:0,nativeTrainingFits:0,frozenSourceCheckpoints:24,physicalPanels:96,exactPriorReplayRows:12288,guard:'both historical all-layer policies bit-identical; unchanged first-layer masses with later intervention; zero new training',contrasts,byArm},null,2));
