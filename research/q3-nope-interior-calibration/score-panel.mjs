// Independently rescore the 256 terminal predictions emitted by the native evaluator.
import fs from 'node:fs';
const rows=fs.readFileSync(process.argv[2],'utf8').trimEnd().split('\n');
if(rows.shift()!=='bits,prediction'||rows.length!==256)throw Error('wrong panel header or cardinality');
const predictions=rows.map((row,index)=>{
    const fields=row.split(',');
    if(fields.length!==2||Number(fields[0])!==index||!Number.isFinite(Number(fields[1])))throw Error('invalid panel row');
    return Number(fields[1]);
});
let risk=0,invariantAmplitude=0,interiorOrderAmplitude=0,maxAbsoluteSwap=0;
for(let bits=0;bits<256;bits++){
    const signs=bits.toString(2).padStart(8,'0').split('').reverse().map(v=>v==='1'?1:-1);
    const invariant=signs.reduce((x,y)=>x+y)/4, order=(signs[5]-signs[2])/2, predicted=predictions[bits];
    risk+=(predicted-invariant-order)**2/256;
    invariantAmplitude+=predicted*invariant/128; interiorOrderAmplitude+=predicted*order/128;
    const swapped=signs[2]===signs[5]?bits:bits^36;
    maxAbsoluteSwap=Math.max(maxAbsoluteSwap,Math.abs(predicted-predictions[swapped]));
}
console.log(JSON.stringify({risk,invariantAmplitude,interiorOrderAmplitude,maxAbsoluteSwap}));
