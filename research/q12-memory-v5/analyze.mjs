import fs from 'node:fs';
import { createHash } from 'node:crypto';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
const here=path.dirname(fileURLToPath(import.meta.url));
const raw=fs.readFileSync(path.join(here,'evidence-summary.json'));
const sha=createHash('sha256').update(raw).digest('hex');
if(sha!=='b88d865d8931c6b67452d7c9abd14807f2b3d4986ad5f0422c271436bd0eaa33')throw Error('recovered aggregate identity');
const data=JSON.parse(raw);
function need(p,msg){if(!p)throw Error(msg)}
function close(a,b,t=2e-12){return Number.isFinite(a)&&Number.isFinite(b)&&Math.abs(a-b)<=t*Math.max(1,Math.abs(a),Math.abs(b))}
const depths=['l2','l4'], arms=['pc-pc','pc-sel','guard-pc','guard-sel'];
const coordinates=['alpha','u','risk','c','first-aligned','first-u'];
const contrasts=['memory.pc','memory.guard','displacement.pc','displacement.sel','interaction','diagonal'];
const df5=2.570581835636305;
function stats(xs){const n=xs.length,m=xs.reduce((a,b)=>a+b,0)/n;
  const sd=Math.sqrt(xs.reduce((a,b)=>a+(b-m)**2,0)/(n-1)),half=df5*sd/Math.sqrt(n);
  return{n,mean:m,sd,positive:xs.filter(x=>x>0).length,negative:xs.filter(x=>x<0).length,zero:xs.filter(x=>x===0).length,min:Math.min(...xs),max:Math.max(...xs),lower:m-half,upper:m+half}}
const registry={}; const paired=[],terms=[]; let maxRisk=0;
need(data.n===6&&data.source_states===12&&data.new_units===0&&data.physical_continuations===48,'unit census');
need(data.blocks.map(x=>x.block).join(',')==='0,1,2,3,4,5','six original anonymous units');
need(Object.values(data.controls).every(x=>x===true),'common-source and first-state controls');
let fwd=0,bwd=0,opt=0,steps=0,recompute=0,pcFail=0,guardFail=0,retained=0,rawBetter=0,predCorrect=0;
for(const block of data.blocks){
 for(const d of depths){
   const ctx=block.contexts[d]; need(Object.keys(ctx.arms).sort().join()===arms.slice().sort().join(),'matched four-cell support');
   need(['firstParameterEqualityAcrossMemory','firstMomentEqualityAcrossDisplacement','firstPredictionEqualityAcrossMemory','equalNativeWork'].every(k=>ctx[k]===true),'same-source witness');
   for(const a of arms){const x=ctx.arms[a],align=x.p*(1-x.t*x.alpha)**2,nuis=x.t*x.t*x.u;
      need(x.p>0&&x.t>=0&&x.t<=1,'positive target power, retention range');
      need(close(x.alpha,x.b/x.p)&&close(x.u,x.a-x.b*x.b/x.p),'group projection identities');
      const risk=x.c+align+nuis; maxRisk=Math.max(maxRisk,Math.abs(risk-x.risk));
      need(close(risk,x.risk)&&close(x['raw-risk'],x.c+x.p*(1-x.alpha)**2+x.u)&&close(x['projection-risk'],x.c+x.p),'risk identities');
      need(close(x['assessment-d'],x['raw-risk']-x['projection-risk']),'raw-minus-hard identity');
      need(x['work-updates']===32&&x['work-candidates']===96&&x['work-first-recompute']===1,'actual work gates');
      fwd+=x['work-forward-macs'];bwd+=x['work-backward-macs'];opt+=x['work-candidates'];steps+=x['work-updates'];recompute+=x['work-first-recompute'];
      pcFail+=x['pc-fallback'];guardFail+=x['guard-fallback'];retained+=Number(x.t===1);rawBetter+=Number(x['assessment-d']<0);
      predCorrect+=Number(Math.sign(x['calibration-predicted-d'])===Math.sign(x['assessment-d']));
   }
   for(const q of coordinates){
      const [pp,ps,gp,gs]=arms.map(a=>ctx.arms[a][q]);
      const values=[pp-ps,gp-gs,pp-gp,ps-gs,(pp-ps)-(gp-gs),pp-gs];
      if(q.startsWith('first-'))need(values[0]===0&&values[1]===0&&values[4]===0,'exact first-step separation');
      contrasts.forEach((c,i)=>{
         const v=values[i],key=d+'-selective-'+c+'-'+q;
         need(close(v,ctx.contrasts[c+'.'+q]),'block contrast mismatch '+key);
         (registry[key]??=[]).push(v);
         paired.push([block.block,key,q,v]);
      });
   }
   for(const c of ['memory.pc','memory.guard','displacement.pc','displacement.sel','diagonal']){
      const [a,b]=({'memory.pc':['pc-pc','pc-sel'],'memory.guard':['guard-pc','guard-sel'],'displacement.pc':['pc-pc','guard-pc'],'displacement.sel':['pc-sel','guard-sel'],diagonal:['pc-pc','guard-sel']})[c];
      const x=ctx.arms[a],y=ctx.arms[b],dc=x.c-y.c,da=x.p*(1-x.t*x.alpha)**2-y.p*(1-y.t*y.alpha)**2,du=x.t*x.t*x.u-y.t*y.t*y.u;
      need(close(dc+da+du,x.risk-y.risk),'contrast risk decomposition');
      terms.push([block.block,d,c,dc,da,du,x.risk-y.risk]);
   }
 }
}
need(Object.keys(registry).length===72&&Object.keys(data.summary).length===72,'registered contrast census');
need(paired.length===432&&steps===1536&&opt===4608&&recompute===48,'actual physical work census');
need(predictSignCount()===data.calibration_sign_matches,'calibration sign count');
function predictSignCount(){return predCorrect}
const rows=[];
for(const [k,xs] of Object.entries(registry)){
 const s=stats(xs),orig=data.summary[k];need(orig,'missing original summary');
 for(const field of ['mean','sd','min','max','positive','negative','zero'])need(close(s[field],orig[field]),'summary mismatch '+k+' '+field);
 rows.push([k,s.n,s.mean,s.sd,s.positive,s.negative,s.zero,s.lower,s.upper,s.min,s.max]);
}
function tsv(header,rows){return header.join('\t')+'\n'+rows.map(r=>r.join('\t')).join('\n')+'\n'}
const outputs={
 'paired-contrasts.tsv':tsv(['block_index','contrast','coordinate','value'],paired),
 'contrast-summary.tsv':tsv(['contrast','n','mean','sample_sd','positive','negative','zero','95pct_t_lower','95pct_t_upper','min','max'],rows),
 'risk-decomposition.tsv':tsv(['block_index','depth','contrast','delta_invariant_C','delta_aligned_error','delta_retained_nuisance','delta_risk'],terms),
 'verification.txt':`sha256=${sha}\n6 original independent blocks; 12 source states; 48 original native continuations; 0 new independent units\n72 distinct contrasts, 432 actual paired values; 60 risk term rows; first-step memory and interaction contrasts exactly zero\nmaximum risk identity discrepancy=${maxRisk}\nmain work: forward MACs ${fwd}; backward MACs ${bwd}; candidate updates ${opt}; adopted updates ${steps}; independent first recomputes ${recompute}\nPC fallbacks ${pcFail}; guard fallbacks ${guardFail}; full retention ${retained}/48; raw better than hard ${rawBetter}/48; calibration prediction sign agreement ${predCorrect}/48\n`
};
for(const [k,v] of Object.entries(outputs)){const p=path.join(here,k);if(process.argv.includes('--verify'))need(fs.readFileSync(p,'utf8')===v,'derived exact byte mismatch '+k);else fs.writeFileSync(p,v);}
console.log(outputs['verification.txt']);
