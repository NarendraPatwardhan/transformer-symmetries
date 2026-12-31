'use strict';
// Owner-independent frozen family scorer. Verifies exact prior actual evaluation parity.
const fs=require('fs'),p=require('path'),crypto=require('crypto');
const read=f=>fs.readFileSync(f),local=f=>read(p.join(__dirname,f)),H=x=>crypto.createHash('sha256').update(x).digest(),hex=x=>H(x).toString('hex'),must=(b,m)=>{if(!b)throw Error(m)};
const branches=['CC','CS','SC','SS'];
const [slotText,evaluationPath,priorEvaluationPath,receiptPath,diagnosticPath,outPath]=process.argv.slice(2);
const slot=Number(slotText);must(outPath&&Number.isInteger(slot)&&slot>=0&&slot<24,'slot');
const ex=JSON.parse(local('exec-'+slot+'.json')),spec=local('native-'+slot+'.bin'),plan=local('plan-'+slot+'.packet');
const raw=read(evaluationPath),prior=read(priorEvaluationPath),receipt=read(receiptPath),diag=read(diagnosticPath),r=JSON.parse(receipt);
must(raw.length<=1048576&&diag.length<=65536&&receipt.length<=65536,'raw cap');
must(hex(prior)===ex.original_raw_evaluation_digest,'original acquired evaluator bytes differ');
must(r.slot===slot&&r.block===ex.block&&r.arm===ex.arm&&r.plan_sha256===hex(plan)&&r.evaluator_sha256===ex.eval&&r.checkpoint_sha256===ex.checkpoint_digest&&r.panel_commitment===ex.panel_commitment&&r.original_evaluation_sha256===hex(prior)&&r.evaluator_exit===0&&r.evaluator_output_sha256===hex(raw)&&/^[0-9a-f]{64}$/.test(r.reservation_sha256),'receipt identity');
must(Number.isFinite(r.evaluator_wall_ms)&&r.evaluator_wall_ms>=0&&r.evaluator_wall_ms<=15000,'wall cap');
const old=prior.toString().trimEnd().split('\n');must(old.shift()==='schema\tq3-anchor-v1\t'+slot+'\t'+ex.block+'\t'+ex.native_spec_digest,'old actual header');const original={single:[],compensated:[]};
for(const line of old){let r=line.split('\t');if(r[0]==='row'&&r[1] in original){must(r.length===4&&Number(r[2])===original[r[1]].length&&/^[0-9a-f]{8}$/.test(r[3]),'prior row identity');original[r[1]].push(r[3]);}}
must(Object.values(original).every(a=>a.length===256),'original actual complete pane');
const value=x=>{must(/^[0-9a-f]{8}$/.test(x),'float bits');let v=Buffer.from(x,'hex').readFloatBE();must(Number.isFinite(v),'nonfinite prediction');return v;};
const lines=raw.toString().trimEnd().split('\n');let q=0;must(lines[q++]==='schema\tq3-anchor-path-v1\t'+slot+'\t'+ex.block+'\t'+hex(spec)+'\t'+ex.checkpoint_digest,'new actual header');
const measurements={},responses={},massesByBranch={};
for(const branch of branches){
 let predictions=[],bitsRows=[];for(let bits=0;bits<256;bits++){let r=lines[q++].split('\t');must(r.length===4&&r[0]==='row'&&r[1]===branch&&r[2]===String(bits),'row identity');bitsRows.push(r[3]);predictions.push(value(r[3]));}
 if(branch==='SS'||branch==='CC'){const ref=original[branch==='SS'?'single':'compensated'];must(bitsRows.every((v,i)=>v===ref[i]),'actual same-operator prior replay failed');}
 let risk=0,order=0,invariant=0,beta=Array(8).fill(0);
 for(let b=0;b<256;b++){const x=Array.from({length:8},(_,j)=>b&(1<<j)?1:-1),i=x.reduce((s,v)=>s+v)/4,o=(x[5]-x[2])/2,v=predictions[b];risk+=(v-i-o)**2/256;order+=v*o/128;invariant+=v*i/128;x.forEach((v2,j)=>beta[j]+=v*v2/256);}
 let firstSpan=0,laterSpan=0,probe=[];for(let bits of [0,255]){
  let a=[],rawBits=[];for(let k=0;k<16*ex.depth;k++){const row=lines[q++].split('\t');must(row.length===5&&row[0]==='mass'&&row[1]===branch&&row[2]===String(bits)&&row[3]===String(k),'mass identity');let v=value(row[4]);must(v>=0&&v<=1.000001,'mass range');a.push(v);rawBits.push(row[4]);}
  probe.push(rawBits);
  for(let layer=0;layer<ex.depth;layer++)for(let h=0;h<2;h++){const xs=a.slice(layer*16+h*8,layer*16+h*8+8),span=Math.max(...xs)-Math.min(...xs);if(layer===0){firstSpan+=span/4;if(branch[0]==='C')must(span<=1e-5,'first homogeneous compensation guard');else must(xs.every((v,i)=>i===0||v<=xs[i-1]+1e-6),'first single guard');}else laterSpan+=span/(4*(ex.depth-1));}
 }massesByBranch[branch]=probe;
 responses[branch]={risk,order,invariant,beta,firstSpan,laterSpan};for(const [metric,v] of Object.entries({risk,order,invariant,'first-span':firstSpan,'later-span':laterSpan}))measurements[branch+'.'+metric]=v;
}
must(q===lines.length,'trailing eval rows');for(let p=0;p<2;p++){must(massesByBranch.SS[p].slice(0,16).every((v,i)=>v===massesByBranch.SC[p][i]),'first S identity failed');must(massesByBranch.CC[p].slice(0,16).every((v,i)=>v===massesByBranch.CS[p][i]),'first C identity failed');}
let CC=responses.CC.order,CS=responses.CS.order,SC=responses.SC.order,SS=responses.SS.order;
Object.assign(measurements,{'first-at-C':SC-CC,'later-at-C':CS-CC,'first-at-S':SS-CS,'later-at-S':SS-SC,'interaction':((SS-SC)-CS)+CC,'prior-parity-guard':1,'unchanged-first-guard':1,'zero-training-work':0});
const schema=JSON.parse(local('metrics.json')),chunks=[Buffer.from('CAR-DOMAIN-DERIVED-OUTCOME-v1\0')],u64=x=>{let b=Buffer.alloc(8);b.writeBigUInt64BE(BigInt(x));return b},blob=x=>{x=Buffer.from(x);chunks.push(u64(x.length),x)};
blob('transformer-symmetry');blob(ex.assignment);chunks.push(H(plan),Buffer.from(ex.panel_commitment,'hex'),Buffer.from(ex.scope_digest,'hex'),Buffer.of(0));blob('captured');blob(receipt);blob(raw);blob(diag);chunks.push(Buffer.of(1),u64(Math.floor(r.evaluator_wall_ms*1e6)),u64(1),Buffer.from([0,0,1,0]));
for(const field of schema){let v=measurements[field.name];must(Number.isFinite(v)&&(!field.nonnegative||v>=0),'bad '+field.name);let b=Buffer.alloc(8);b.writeDoubleBE(v);chunks.push(b)}
fs.writeFileSync(outPath,Buffer.concat(chunks),{flag:'wx',mode:0o600});console.log(JSON.stringify({slot,block:ex.block,arm:ex.arm,responses,measurements,priorParity:'512 exact actual prediction rows',firstGuard:'same first-layer masses under later intervention',zeroTraining:0}));
