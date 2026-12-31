'use strict';
// Independently recompute the finite direct perturbation from authenticated original native bytes.
const fs=require('fs'),p=require('path'),crypto=require('crypto');
const read=f=>fs.readFileSync(f),local=f=>read(p.join(__dirname,f)),H=x=>crypto.createHash('sha256').update(x).digest(),hex=x=>H(x).toString('hex'),must=(ok,m)=>{if(!ok)throw Error(m)};
const [slotText,rawPath,trainPath,priorPath,receiptPath,diagnosticPath,outPath]=process.argv.slice(2),slot=Number(slotText);must(Number.isInteger(slot)&&slot>=0&&slot<16&&outPath,'slot');
const plan=local('plan-'+slot+'.packet'),spec=local('native-'+slot+'.bin'),ex=JSON.parse(local('exec-'+slot+'.json')),schema=JSON.parse(local('metrics.json'));
const raw=read(rawPath),train=read(trainPath),prior=read(priorPath),receipt=read(receiptPath),diag=read(diagnosticPath),rec=JSON.parse(receipt);
must(raw.length<=1048576&&diag.length<=65536&&receipt.length<=65536&&hex(train)===ex.native_training_bundle_digest&&hex(prior)===ex.original_raw_evaluation_digest,'input/output custody mismatch');
must(rec.slot===slot&&rec.block===ex.block&&rec.arm===ex.arm&&rec.plan_sha256===hex(plan)&&rec.evaluator_sha256===ex.eval&&rec.training_bundle_sha256===hex(train)&&rec.original_evaluation_sha256===hex(prior)&&rec.checkpoint_digests.join(',')===ex.checkpoints.map(x=>x.checkpoint_digest).join(',')&&rec.panel_commitment===ex.panel_commitment&&rec.evaluator_exit===0&&rec.evaluator_output_sha256===hex(raw)&&/^[0-9a-f]{64}$/.test(rec.reservation_sha256),'receipt mismatch');
must(Number.isFinite(rec.evaluator_wall_ms)&&rec.evaluator_wall_ms>=0&&rec.evaluator_wall_ms<=20000,'cap');
function reader(buf){let pos=0;let take=n=>{let b=buf.subarray(pos,pos+n);must(n>=0&&b.length===n,'truncated native bytes');pos+=n;return b};return {take,u8:()=>take(1)[0],u32:()=>take(4).readUInt32BE(),f32:()=>{let x=take(4).readFloatBE();must(Number.isFinite(x),'nonfinite f32');return x},f64:()=>{let x=take(8).readDoubleBE();must(Number.isFinite(x),'nonfinite f64');return x},end:()=>must(pos===buf.length,'trailing native payload')}}
const trainMagic=Buffer.from('Q3-TARGET-MODES-CHECKPOINTS-v1\0'),priorMagic=Buffer.from('Q3-TARGET-MODES-EVAL-v1\0'),resultMagic=Buffer.from('Q3-MODE-DISPLACEMENT-EVAL-v1\0'),allClocks=[0,32,128,256],clocks=[0,32,256],branches=['RN','LN','RJ','LJ'];
must(train.subarray(0,trainMagic.length).equals(trainMagic)&&prior.subarray(0,priorMagic.length).equals(priorMagic),'prior schema');const t=train.subarray(trainMagic.length),e=prior.subarray(priorMagic.length);
const n=80+2112*ex.depth,trSize=60+4*n,erSize=36+256*17*4+3*n*8;
must(t.subarray(0,32).toString('hex')===ex.native_spec_digest&&e.subarray(0,32).equals(t.subarray(0,32))&&t.readUInt32BE(96)===slot&&t.readUInt32BE(100)===n&&t.readUInt32BE(104)===4&&e.readUInt32BE(32)===slot&&e.readUInt32BE(36)===ex.block&&e.readUInt32BE(40)===n&&e.readUInt32BE(44)===4&&t.length===108+4*trSize&&e.length===48+4*erSize,'prior source identity');
const r=reader(raw);must(r.take(resultMagic.length).equals(resultMagic)&&r.take(32).equals(H(spec))&&r.u32()===slot&&r.u32()===ex.block&&r.u32()===n&&r.u32()===clocks.length,'new evaluator header');
const ramp=[0,-5,-3,-1,1,3,5,0],residual=[0,15,-26,3,-3,26,-15,0],bits=Array.from({length:256},(_,i)=>i),matrix=Buffer.alloc(256*18*4);
function inputs(b){let x=Array(18).fill(0);x[17]=1;for(let i=0;i<8;i++)x[2*i]=b&(1<<i)?1:-1;return x;}
for(let b of bits)inputs(b).forEach((v,j)=>matrix.writeFloatBE(v,4*(18*b+j)));must(hex(matrix)===ex.panel_commitment,'exact census matrix identity');
function reverse(b){let r=b&129;for(let i=1;i<=6;i++)if(b&(1<<i))r|=1<<(7-i);return r;}
function cal(b){let r=reverse(b);return [0,3].includes(Math.min(b,255^b,r,255^r)%4);}
const calibration=bits.filter(cal),assessment=bits.filter(b=>!cal(b));must(calibration.length===128&&assessment.length===128,'split');
const mode=bits.map(b=>{let x=inputs(b);return [ramp.reduce((s,v,i)=>s+v*x[2*i],0)/Math.sqrt(140)/Math.sqrt(.5),residual.reduce((s,v,i)=>s+v*x[2*i],0)/Math.sqrt(3640)/Math.sqrt(.5)]});
for(const panel of [calibration,assessment])for(let i=0;i<2;i++)for(let j=0;j<2;j++)must(Math.abs(panel.reduce((s,b)=>s+mode[b][i]*mode[b][j],0)/128-(i===j?1:0))<1e-12,'orthonormal group');
const dot=(a,b)=>a.reduce((s,v,i)=>s+v*b[i],0),near=(a,b)=>Math.abs(a-b)<=1e-11*(1+Math.abs(b)),rows=[];
for(let i=0;i<clocks.length;i++){
 let clock=clocks[i],k=allClocks.indexOf(clock),tr=t.subarray(108+k*trSize,108+(k+1)*trSize),er=e.subarray(48+k*erSize,48+(k+1)*erSize),bound=ex.checkpoints[i];
 must(bound.checkpoint_step===clock&&bound.checkpoint_bytes===tr.length&&hex(tr)===bound.checkpoint_digest&&tr.readUInt32BE(0)===clock&&er.readUInt32BE(0)===clock&&er.subarray(4,36).equals(H(tr))&&r.u32()===clock&&r.take(32).equals(H(tr)),'retained raw checkpoint');
 const per=9*(48+2048*ex.depth)+2*44*ex.depth*16,examples=clock*16;must(tr.readBigUInt64BE(36)===BigInt(examples)&&tr.readBigUInt64BE(44)===BigInt(examples*per)&&tr.readBigUInt64BE(52)===BigInt(2*examples*per),'old work mismatch');
 const w=Array.from({length:n},(_,j)=>tr.readFloatBE(60+4*j)),off=36+256*17*4,g=[1,2].map(m=>Array.from({length:n},(_,j)=>er.readDoubleBE(off+8*(m*n+j))));must(w.every(Number.isFinite)&&g.flat().every(Number.isFinite),'source nonfinite');
 const rr=dot(g[0],g[0]),ll=dot(g[1],g[1]),rl=dot(g[0],g[1]),det=rr*ll-rl*rl,hi=(rr+ll+Math.sqrt((rr-ll)*(rr-ll)+4*rl*rl))/2,lo=det/hi,condition=hi/lo,delta=Math.min(.05,.10/Math.max(Math.sqrt(ll/det),Math.sqrt(rr/det))),epsilon=Math.min(.05,delta/Math.max(Math.sqrt(rr),Math.sqrt(ll)));
 must(rr>0&&ll>0&&lo>0&&det>0&&condition<=1e4&&delta>0&&epsilon>0,'geometry guard');for(const v of [rr,ll,rl,condition,delta,epsilon])must(near(r.f64(),v),'geometry algebra mismatch');
 const base=[];for(let b of bits){let p=r.take(4);must(p.equals(er.subarray(36+68*b,40+68*b)),'actual native baseline bit mismatch');base.push(p.readFloatBE());}
 const coefficients=[[epsilon/Math.sqrt(rr),0],[0,epsilon/Math.sqrt(ll)],[delta*ll/det,-delta*rl/det],[-delta*rl/det,delta*rr/det]],responses={},measurements={delta,epsilon,condition,'cost-ratio':0,'prior-parity-guard':1,'rounding-guard':1,'zero-training-work':0};
 for(let j=0;j<4;j++){
  const name=branches[j],selected=j%2,other=1-selected,coef=coefficients[j];must(r.u8()===j,'physical branch identity');
  const newW=w.map((p,i)=>Math.fround(p+(coef[0]*g[0][i]+coef[1]*g[1][i]))),buffer=Buffer.alloc(4*n),d=newW.map((p,i)=>{buffer.writeFloatBE(p,4*i);return p-w[i]});must(r.take(32).equals(H(buffer)),'native actually supplied different parameter vector');
  const norm=Math.sqrt(dot(d,d)),pred=[dot(g[0],d),dot(g[1],d)];must(near(r.f64(),norm)&&near(r.f64(),pred[0])&&near(r.f64(),pred[1])&&norm<=.100001,'actual rounded displacement norm/prediction');
  if(j<2)must(Math.abs(norm-epsilon)<=2e-6,'equal norm rounding failure');else must(Math.abs(pred[selected]-delta)<=.001*delta+2e-7&&Math.abs(pred[other])<=.001*delta+2e-7,'joint correction rounding failure');
  const y=bits.map(()=>r.f32()),projection=panel=>[0,1].map(m=>panel.reduce((s,b)=>s+(y[b]-base[b])*mode[b][m],0)/panel.length),c=projection(calibration),a=projection(assessment);
  const v={norm,'pred-selected':pred[selected]/delta,'pred-other':pred[other]/delta,'cal-selected':c[selected]/delta,'cal-other':c[other]/delta,'assess-selected':a[selected]/delta,'assess-other':a[other]/delta};
  Object.entries(v).forEach(([key,value])=>measurements[name+'.'+key]=value);responses[name]={...v,predictedAbsolute:pred,calibrationAbsolute:c,assessmentAbsolute:a};
 }
 measurements['cost-ratio']=responses.LJ.norm/responses.RJ.norm;
 measurements['joint-cost-gap']=responses.LJ.norm-responses.RJ.norm;
 for(const prefix of ['norm','joint'])for(const subset of ['cal','assess']){let br=prefix==='norm'?['RN','LN']:['RJ','LJ'];measurements[prefix+'-'+subset+'-gap']=responses[br[0]][subset+'-selected']-responses[br[1]][subset+'-selected'];}
 for(const m of schema)must(Number.isFinite(measurements[m.name])&&(!m.nonnegative||measurements[m.name]>=0),'invalid metric '+m.name);
 rows.push({clock,measurements,responses});
}
r.end();const chunks=[Buffer.from('CAR-DOMAIN-DERIVED-OUTCOME-v1\0')],u64=x=>{let b=Buffer.alloc(8);b.writeBigUInt64BE(BigInt(x));return b},u32=x=>{let b=Buffer.alloc(4);b.writeUInt32BE(x);return b},blob=x=>{x=Buffer.from(x);chunks.push(u64(x.length),x)};
blob('transformer-symmetry');blob(ex.assignment);chunks.push(H(plan),Buffer.from(ex.panel_commitment,'hex'),Buffer.from(ex.scope_digest,'hex'),Buffer.of(0));blob('captured');blob(receipt);blob(raw);blob(diag);chunks.push(Buffer.of(1),u64(Math.floor(rec.evaluator_wall_ms*1e6)),u64(rows.length));for(const row of rows){chunks.push(u32(row.clock));for(const m of schema){let b=Buffer.alloc(8);b.writeDoubleBE(row.measurements[m.name]);chunks.push(b);}}
fs.writeFileSync(outPath,Buffer.concat(chunks),{flag:'wx',mode:0o600});console.log(JSON.stringify({slot,block:ex.block,arm:ex.arm,rows,priorParity:'768 actual prior prediction rows bit-exact',nativeTraining:0,rounding:'all12 new parameter vectors and actual costs independently verified'}));
