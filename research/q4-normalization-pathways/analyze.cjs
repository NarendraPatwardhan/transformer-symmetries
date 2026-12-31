// Reproduce the reported blocked contrasts from the anonymized verified readouts.
// This is an analysis of actual observations, not a new experiment or a claim
// that the operator branches/panel rows are independent training units.
'use strict';
const fs=require('fs'),path=require('path');
const lines=fs.readFileSync(path.join(__dirname,'paired-readouts.tsv'),'utf8').trimEnd().split('\n').map(l=>l.split('\t'));
const head=lines.shift(),rows=new Map();
for(const r of lines){const key=r[0]+':'+r[1];if(rows.has(key)||r.length!==head.length)throw Error('duplicate or malformed row');rows.set(key,Object.fromEntries(head.slice(2).map((name,i)=>[name,Number(r[i+2])])));}
if(rows.size!==24)throw Error('expected exactly 24 retained sources');
const blocks=Array.from({length:6},(_,i)=>'B'+(i+1));
function column(source,metric){return blocks.map(b=>rows.get(b+':'+source)[metric]);}
function stats(values){const mean=values.reduce((a,b)=>a+b,0)/values.length;return {values,mean,sd:Math.sqrt(values.reduce((a,b)=>a+(b-mean)**2,0)/(values.length-1)),positive:values.filter(x=>x>0).length,negative:values.filter(x=>x<0).length};}
const differ=(a,b)=>a.map((v,i)=>v-b[i]);
const results={};
for(const chart of ['O','N'])for(const q of ['off','risk','template-error','template-residual']){
 const sB=chart+'-B',sC=chart+'-C';
 results[chart+'-native-CminusB-'+q]=stats(differ(column(sC,'CC.'+q),column(sB,'BB.'+q)));
 for(const source of [sB,sC]){for(const r of ['joint','interaction','twice.shapley.final','twice.shapley.internal']){let v=column(source,r+'.'+q);if(r.startsWith('twice.'))v=v.map(z=>z/2);results[source+'-'+r.replace('twice.','')+'-'+q]=stats(v)}}
 for(const op of ['BB','CC','joint','interaction','twice.shapley.final','twice.shapley.internal']){let v=differ(column(sC,op+'.'+q),column(sB,op+'.'+q));if(op.startsWith('twice.'))v=v.map(x=>x/2);results[chart+'-source-CminusB-'+op.replace('twice.','')+'-'+q]=stats(v);}
}
const fractions=[],errors=[],guards=[];
for(const chart of ['O','N'])for(const inner of ['B','C']){
 let sourceTerms={};
 for(const train of ['B','C']){const source=chart+'-'+train,power=column(source,inner+'.direct.power'),residual=column(source,inner+'.direct.residual');let fraction=power.map((v,i)=>{if(v<=0)throw Error('zero direct power');return residual[i]/v});fractions.push(...fraction);errors.push(...column(source,inner+'.direct.error'));guards.push(...column(source,inner+'.direct.guard'));
  const cross=differ(column(source,'final.'+inner+'.template-residual'),residual);sourceTerms[train]=cross;
  results[source+'-inner-'+inner+'-direct-residual-power']=stats(residual);results[source+'-inner-'+inner+'-residual-cross-term']=stats(cross);
 }
 results[chart+'-inner-'+inner+'-source-CminusB-residual-cross-term']=stats(differ(sourceTerms.C,sourceTerms.B));
}
results.directResidualFraction={n:fractions.length,minimum:Math.min(...fractions),mean:fractions.reduce((a,b)=>a+b,0)/fractions.length,maximum:Math.max(...fractions),maxNativeAlgebraDiscrepancy:Math.max(...errors),maxNativeGuard:Math.max(...guards)};
for(const [rival,route] of [['finalDominant','internal'],['internalDominant','final']]){let considered=[];for(const chart of ['O','N'])for(const train of ['B','C'])for(const conditional of ['B','C'])for(const q of ['template-error','template-residual'])considered.push(...column(chart+'-'+train,route+'.'+conditional+'.'+q));results[rival]={supportedCoordinates:considered.length,withinBand:considered.filter(v=>Math.abs(v)<=.002).length};}
console.log(JSON.stringify(results,null,2));
