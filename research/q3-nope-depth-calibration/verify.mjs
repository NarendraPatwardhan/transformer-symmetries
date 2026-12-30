// Independent external scorer; reads the immutable native checkpoint and complete panel, not the trainer.
import fs from 'node:fs';
import {createHash} from 'node:crypto';
const [mode,dir,arm,ckPath,rawPath,receiptPath,workerDiagPath,evalDiagPath,outPath]=process.argv.slice(2);
if(!['depth2','depth4'].includes(arm)||!['score','pack'].includes(mode))throw Error('usage: score|pack planDir arm checkpoint raw [receipt workerDiagnostics evaluatorDiagnostics outcome]');
const read=p=>fs.readFileSync(p), hash=x=>createHash('sha256').update(x).digest(), spec=read(dir+'/'+arm+'/spec');
const depth=Number(arm.at(-1)),ck=read(ckPath), magic=Buffer.from('Q3-NOPE-DEPTH-CKPT-v1\0');
if(!ck.subarray(0,magic.length).equals(magic)||ck[magic.length]!==depth||ck.readUInt32BE(magic.length+1)!==256)throw Error('checkpoint type');
const n=ck.readUInt32BE(magic.length+5),examples=Number(ck.readBigUInt64BE(magic.length+9)),forward=Number(ck.readBigUInt64BE(magic.length+17)),backward=Number(ck.readBigUInt64BE(magic.length+25));
if(n!==80+2112*depth||n!==ck.subarray(magic.length+33).length/4||examples!==4096||forward!==examples*(9*(48+2048*depth)+2*44*depth*16)||backward!==2*forward)throw Error('checkpoint/work cardinality');
for(let j=0;j<n;j++)if(!Number.isFinite(ck.readFloatBE(magic.length+33+4*j)))throw Error('nonfinite weight');
const raw=read(rawPath), rows=raw.toString().trimEnd().split('\n');if(rows.shift()!=='bits,prediction'||rows.length!==256)throw Error('panel size/header');
const pred=rows.map((r,j)=>{if(!/^\d+,-?\d\.\d{12}e[+-]?\d+$/.test(r))throw Error('malformed row');const [id,p]=r.split(',');if(Number(id)!==j||!Number.isFinite(Number(p)))throw Error('row identity/value');return Number(p)});
let mse=0,ia=0,oa=0,maxSwap=0,mean=0,power=0;const betas=Array(8).fill(0);
for(let j=0;j<256;j++){const signs=j.toString(2).padStart(8,'0').split('').reverse().map(v=>v==='1'?1:-1);
  const invariant=signs.reduce((x,y)=>x+y)/4, order=(signs[5]-signs[2])/2, p=pred[j];
  mse+=(p-invariant-order)**2/256;ia+=p*invariant/128;oa+=p*order/128;
  const swapped=signs[2]===signs[5]?j:j^36;maxSwap=Math.max(maxSwap,Math.abs(p-pred[swapped]));
  mean+=p/256; power+=p*p/256; signs.forEach((v,i)=>{betas[i]+=p*v/256});
}
const values=[mse,ia,oa,maxSwap,n,examples,forward,backward]; const summary={arm,risk:mse,invariantAmplitude:ia,orderAmplitude:oa,maxSwap,conditionalGate:mse<=.40&&ia>=.60&&oa>=.40,parameters:n,examples,trainingForwardMACs:forward,trainingBackwardMACs:backward,siteCoefficients:betas,nonlinearPower:Math.max(0,power-mean*mean-betas.reduce((s,b)=>s+b*b,0)),targetedSignAndPeak:betas[2]<0&&betas[5]>betas[4]&&betas[5]>betas[6]};
console.log(JSON.stringify(summary));
if(mode==='pack'){
 const receipt=read(receiptPath),wd=read(workerDiagPath),ed=read(evalDiagPath);if(!receipt.length||wd.length>65536||ed.length>65536)throw Error('receipt or diagnostics cap');
 const chunks=[Buffer.from('CAR-DOMAIN-OUTCOME-v1\0')];const u64=n=>{const b=Buffer.alloc(8);b.writeBigUInt64BE(BigInt(n));return b},blob=x=>{x=Buffer.from(x);chunks.push(u64(x.length),x)};
 blob('transformer-symmetry');blob(hash('q3-nope-depth-calibration-'+arm).toString('hex'));chunks.push(hash(read(dir+'/'+arm+'/plan.packet')),Buffer.of(0));
 blob('captured');blob(receipt);blob(ck);blob(raw);blob(wd);blob(ed);chunks.push(u64(1),Buffer.from([0,0,1,0]));blob(ck);
 for(const v of values){const b=Buffer.alloc(8);b.writeDoubleBE(v);chunks.push(b)}
 fs.writeFileSync(outPath,Buffer.concat(chunks),{flag:'wx'});
}
