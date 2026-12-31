// Independent exact binary decoder, complete-census scorer and frozen ridge readout intervention.
'use strict';
const fs=require('fs'),p=require('path'),crypto=require('crypto');
const read=f=>fs.readFileSync(f),local=f=>read(p.join(__dirname,f)),H=x=>crypto.createHash('sha256').update(x).digest(),hex=x=>H(x).toString('hex'),must=(ok,m)=>{if(!ok)throw Error(m)};
const clocks=[0,32,128,256],ramp=[0,-5,-3,-1,1,3,5,0],residual=[0,15,-26,3,-3,26,-15,0],width=16;
const schema=JSON.parse(local('metrics.json'));
const [slotText,trainPath,scorePath,receiptPath,workerDiagPath,evalDiagPath,outputPath]=process.argv.slice(2);
const slot=Number(slotText);must(outputPath&&Number.isInteger(slot)&&slot>=0&&slot<16,'slot');
const ex=JSON.parse(local('exec-'+slot+'.json')), plan=local('plan-'+slot+'.packet'),spec=local('native-'+slot+'.bin');
const train=read(trainPath),raw=read(scorePath),receipt=read(receiptPath),wd=read(workerDiagPath),ed=read(evalDiagPath),rec=JSON.parse(receipt);
must([train,raw].every(x=>x.length<=2097152)&&[wd,ed].every(x=>x.length<=65536)&&receipt.length<=65536,'raw cap');
must(rec.slot===slot&&rec.block===ex.block&&rec.arm===ex.arm&&rec.plan_sha256===hex(plan)&&rec.worker_sha256===ex.worker&&rec.evaluator_sha256===ex.eval&&rec.seed_pair_sha256===ex.seed_pair_sha256&&rec.worker_exit===0&&rec.evaluator_exit===0&&rec.worker_output_sha256===hex(train)&&rec.evaluator_output_sha256===hex(raw),'actual owner receipt binding mismatch');
must(Number.isFinite(rec.worker_wall_ms)&&rec.worker_wall_ms>=0&&rec.worker_wall_ms<=60000&&Number.isFinite(rec.evaluator_wall_ms)&&rec.evaluator_wall_ms>=0&&rec.evaluator_wall_ms<=30000&&/^[0-9a-f]{64}$/.test(rec.reservation_sha256),'receipt time/authority cap');
function reader(buf){let pos=0;let take=n=>{let b=buf.subarray(pos,pos+n);must(n>=0&&b.length===n,'truncated native bytes');pos+=n;return b};return {take,u32:()=>take(4).readUInt32BE(),u64:()=>Number(take(8).readBigUInt64BE()),f32:()=>{let x=take(4).readFloatBE();must(Number.isFinite(x),'nonfinite f32');return x},f64:()=>{let x=take(8).readDoubleBE();must(Number.isFinite(x),'nonfinite f64');return x},end:()=>must(pos===buf.length,'trailing native bytes')}}
function modes(bits){const x=Array.from({length:8},(_,j)=>bits&(1<<j)?1:-1);return [x.reduce((a,b)=>a+b)/4,x.reduce((a,b,j)=>a+b*ramp[j],0)/Math.sqrt(140),x.reduce((a,b,j)=>a+b*residual[j],0)/Math.sqrt(3640)]}
function reverse(bits){let n=bits&129;for(let i=1;i<=6;i++)if(bits&(1<<i))n|=1<<(7-i);return n}
function cal(bits){let r=reverse(bits),c=Math.min(bits,bits^255,r,r^255);return c%4===0||c%4===3;}
const calibration=Array.from({length:256},(_,i)=>i).filter(cal),assessment=Array.from({length:256},(_,i)=>i).filter(i=>!cal(i)),all=Array.from({length:256},(_,i)=>i);must(calibration.length===128&&assessment.length===128,'split');
const basis=all.map(modes);for(const [panel,diag] of [[all,[.5,.5,.5]],[calibration,[.5625,.5,.5]],[assessment,[.4375,.5,.5]]])for(let i=0;i<3;i++)for(let j=0;j<3;j++){let v=panel.reduce((a,b)=>a+basis[b][i]*basis[b][j],0)/panel.length;must(Math.abs(v-(i===j?diag[i]:0))<1e-12,'mode Gram');}
const dot=(a,b)=>a.reduce((s,x,i)=>s+x*b[i],0), selected=ex.teacher==='ramp'?1:2,other=3-selected;
function measure(pred,target,panel,diag){let risk=0,mode=[0,0,0];for(let b of panel){let x=basis[b],y=x[0]+x[target],v=pred[b];must(Number.isFinite(v),'bad prediction');risk+=(v-y)**2/panel.length;for(let i=0;i<3;i++)mode[i]+=v*x[i]/panel.length/diag[i];}return {risk,invariant:mode[0],ramp:mode[1],residual:mode[2],trained:mode[target],untrained:mode[3-target],competent:risk<=.4&&mode[0]>=.6&&mode[target]>=.4}}
function fit(features,target){
 const n=width,A=Array.from({length:n},()=>Array(n).fill(0)),b=Array(n).fill(0);
 for(let row of calibration){let x=features[row],y=basis[row][0]+basis[row][target];for(let i=0;i<n;i++){b[i]+=x[i]*y/128;for(let j=0;j<=i;j++)A[i][j]+=x[i]*x[j]/128;}}
 for(let i=0;i<n;i++){A[i][i]+=1e-4;for(let j=0;j<i;j++)A[j][i]=A[i][j]}
 const L=Array.from({length:n},()=>Array(n).fill(0));for(let i=0;i<n;i++)for(let j=0;j<=i;j++){let s=A[i][j];for(let k=0;k<j;k++)s-=L[i][k]*L[j][k];if(i===j){must(s>0&&Number.isFinite(s),'ridge not positive definite');L[i][j]=Math.sqrt(s)}else L[i][j]=s/L[j][j];}
 const z=Array(n).fill(0),w=Array(n).fill(0);for(let i=0;i<n;i++){let s=b[i];for(let j=0;j<i;j++)s-=L[i][j]*z[j];z[i]=s/L[i][i];}
 for(let i=n-1;i>=0;i--){let s=z[i];for(let j=i+1;j<n;j++)s-=L[j][i]*w[j];w[i]=s/L[i][i];}
 must(w.every(Number.isFinite),'nonfinite ridge weights');for(let i=0;i<n;i++)must(Math.abs(dot(A[i],w)-b[i])<1e-7*(1+Math.abs(b[i])),'ridge residual mismatch');
 return w;
}
const t=reader(train),e=reader(raw);
must(t.take(Buffer.byteLength('Q3-TARGET-MODES-CHECKPOINTS-v1\0')).equals(Buffer.from('Q3-TARGET-MODES-CHECKPOINTS-v1\0')),'training magic');must(t.take(32).equals(H(spec)),'train spec digest');
const initialization=t.take(32).toString('hex'),common_initialization=t.take(32).toString('hex');must(t.u32()===slot,'train slot');const count=t.u32();must(count===80+2112*ex.depth&&t.u32()===4,'parameter/clock count');
must(e.take(Buffer.byteLength('Q3-TARGET-MODES-EVAL-v1\0')).equals(Buffer.from('Q3-TARGET-MODES-EVAL-v1\0'))&&e.take(32).equals(H(spec))&&e.u32()===slot&&e.u32()===ex.block&&e.u32()===count&&e.u32()===4,'eval header');
const observed=[];
for(const clock of clocks){
 const row=t.take(60+4*count),q=reader(row);must(q.u32()===clock,'checkpoint clock');let stream=q.take(32).toString('hex'),examples=q.u64(),forward=q.u64(),backward=q.u64();
 const perExample=9*(48+2048*ex.depth)+2*44*ex.depth*16;must(examples===clock*16&&forward===examples*perExample&&backward===2*forward,'actual work mismatch');
 const weights=Array.from({length:count},()=>q.f32());q.end();const nativeReadout=weights.slice(-width);
 must(e.u32()===clock&&e.take(32).equals(H(row)),'frozen checkpoint binding');
 const pred=[],features=[];for(let bits=0;bits<256;bits++){let y=e.f32(),x=Array.from({length:width},()=>e.f32());let recon=0;for(let i=0;i<width;i++)recon=Math.fround(recon+Math.fround(x[i]*nativeReadout[i]));must(Math.abs(y-recon)<2e-5*(1+Math.abs(y)),'readout reconstruction mismatch');pred.push(y);features.push(x);}
 const g=Array.from({length:3},()=>Array.from({length:count},()=>e.f64())),K=Array.from({length:3},(_,i)=>Array.from({length:3},(_,j)=>dot(g[i],g[j])));must(K.flat().every(Number.isFinite)&&[0,1,2].every(i=>K[i][i]>=0),'K Gram');
 const native=measure(pred,selected,all,[.5,.5,.5]),nativeAssessment=measure(pred,selected,assessment,[.4375,.5,.5]);
 const fits=[null,fit(features,1),fit(features,2)],readouts=[null,...[1,2].map(j=>measure(features.map(x=>dot(x,fits[j])),j,assessment,[.4375,.5,.5]))],replacement=readouts[selected];
 const pref=K[1][1]+K[2][2]===0?0:(K[1][1]-K[2][2])/(K[1][1]+K[2][2]),corr=K[1][1]===0||K[2][2]===0?0:K[1][2]/Math.sqrt(K[1][1]*K[2][2]);must(Math.abs(pref)<=1+1e-10&&Math.abs(corr)<=1+1e-10,'normalized local Gram');
 const metrics={'native-risk':native.risk,'native-invariant':native.invariant,'native-ramp':native.ramp,'native-residual':native.residual,'native-trained-amp':native.trained,'native-untrained-amp':native.untrained,'native-holdout-risk':nativeAssessment.risk,'native-holdout-trained-amp':nativeAssessment.trained,'readout-trained-risk':replacement.risk,'readout-trained-amp':replacement.trained,'readout-ramp-amp':readouts[1].ramp,'readout-residual-amp':readouts[2].residual,'readout-ramp-risk':readouts[1].risk,'readout-residual-risk':readouts[2].risk,'readout-gain-risk':nativeAssessment.risk-replacement.risk,'readout-gain-amp':replacement.trained-nativeAssessment.trained,'readout-ramp-minus-residual-amp':readouts[1].ramp-readouts[2].residual,'gradient-K-II':K[0][0],'gradient-K-RR':K[1][1],'gradient-K-LL':K[2][2],'gradient-K-IR':K[0][1],'gradient-K-IL':K[0][2],'gradient-K-RL':K[1][2],'gradient-K-preference':pref,'gradient-K-RL-correlation':corr,'active-parameters':count,'processed-examples':examples,'training-forward-leading-macs':forward,'training-backward-leading-macs':backward,'evaluation-forward-leading-macs':256*perExample,'evaluation-vjp-backward-leading-macs':128*2*perExample};
 observed.push({clock,row,stream,native,nativeAssessment,readoutRamp:readouts[1],readoutResidual:readouts[2],K,metrics});
}
t.end();e.end();
const chunks=[Buffer.from('CAR-DOMAIN-OUTCOME-v1\0')],u64=x=>{let b=Buffer.alloc(8);b.writeBigUInt64BE(BigInt(x));return b},u32=x=>{let b=Buffer.alloc(4);b.writeUInt32BE(x);return b},blob=x=>{x=Buffer.from(x);chunks.push(u64(x.length),x)};
blob('transformer-symmetry');blob(ex.assignment);chunks.push(H(plan),Buffer.of(0));blob('captured');for(let x of [receipt,train,raw,wd,ed])blob(x);
chunks.push(u64(clocks.length));for(const q of observed){chunks.push(u32(q.clock));blob(q.row);for(const m of schema){let v=q.metrics[m.name];must(Number.isFinite(v)&&(!m.nonnegative||v>=0),'bad measurement '+m.name);let b=Buffer.alloc(8);b.writeDoubleBE(v);chunks.push(b)}}
fs.writeFileSync(outputPath,Buffer.concat(chunks),{flag:'wx',mode:0o600});console.log(JSON.stringify({slot,block:ex.block,arm:ex.arm,initialization,common_initialization,rows:observed.map(({row,...r})=>({...r,checkpoint_sha256:hex(row)}))}));
