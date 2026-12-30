// Exploratory decomposition, separate from registered calibration gates; no additional acquisition.
import fs from 'node:fs';
const rows=fs.readFileSync(process.argv[2],'utf8').trim().split('\n').slice(1).map(s=>s.split(',').map(Number));
if(rows.length!==256||rows.some(([i,p],j)=>i!==j||!Number.isFinite(p)))throw Error('invalid complete census');
const betas=Array(8).fill(0), target=[.25,.25,-.25,.25,.25,.75,.25,.25];
let mean=0,power=0;
for(const [i,p] of rows){mean+=p/256;power+=p*p/256;for(let j=0;j<8;j++)betas[j]+=p*((i&(1<<j))?1:-1)/256;}
const nonlinearPower=Math.max(0,power-mean**2-betas.reduce((v,b)=>v+b*b,0));
const linearError=betas.reduce((v,b,j)=>v+(b-target[j])**2,0);
console.log(JSON.stringify({analysis:'Exploratory exact Walsh singleton projection on full 256-payload population',positions:'1-indexed',target,betas,constantError:mean**2,linearError,nonlinearPower,totalRisk:mean**2+linearError+nonlinearPower}));
