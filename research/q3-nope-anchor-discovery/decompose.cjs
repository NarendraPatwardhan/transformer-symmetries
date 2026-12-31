// Controlled source/evaluator contrast decomposition. Reads only the complete,
// independently verified aggregate released after acquisition; no new runs.
'use strict';
const fs=require('fs');const data=JSON.parse(fs.readFileSync(process.argv[2],'utf8'));
if(data.independentBlocks!==4||data.nativeFits!==24||data.frozenEvaluationPanels!==72)throw Error('wrong completed aggregate');
const report={schema:'q3-anchor-v1-controlled-decomposition',independentBlocks:4,contrasts:{}};
const summarize=values=>({values,mean:values.reduce((a,b)=>a+b)/4,min:Math.min(...values),max:Math.max(...values)});
for(const depth of [2,4])for(const [a,b] of [['single','compensated'],['single','withheld'],['compensated','withheld']])for(const metric of ['order','risk','invariant']){
 const response=(train,evaluate)=>data.arms['depth'+depth+'-'+train].byEvaluationMode[evaluate][metric].values;
 const aa=response(a,a),ab=response(a,b),ba=response(b,a),bb=response(b,b);
 if([aa,ab,ba,bb].some(x=>x.length!==4||x.some(y=>!Number.isFinite(y))))throw Error('incomplete paired profile');
 const combine=(x,y)=>x.map((v,i)=>v-y[i]);
 const native=combine(aa,bb),expressionAtA=combine(aa,ab),trainingAtB=combine(ab,bb),expressionAtB=combine(ba,bb),trainingAtA=combine(aa,ba),interaction=combine(expressionAtA,expressionAtB);
 for(let i=0;i<4;i++){const tol=1e-12*(1+Math.abs(native[i]));if(Math.abs(native[i]-expressionAtA[i]-trainingAtB[i])>tol||Math.abs(native[i]-trainingAtA[i]-expressionAtB[i])>tol)throw Error('decomposition identity mismatch');}
 report.contrasts['d'+depth+'-'+a+'-minus-'+b+'-'+metric]=Object.fromEntries(Object.entries({native,expressionAtA,trainingAtB,expressionAtB,trainingAtA,interaction}).map(([k,v])=>[k,summarize(v)]));
}
console.log(JSON.stringify(report,null,2));
