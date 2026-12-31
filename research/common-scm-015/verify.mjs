import fs from 'node:fs';
import path from 'node:path';
import {createHash} from 'node:crypto';
import {fileURLToPath} from 'node:url';
const here=path.dirname(fileURLToPath(import.meta.url)), research=process.argv.find(x=>x.startsWith('--research='))?.slice(11)??path.dirname(here);
const own=n=>path.join(here,n), ext=n=>path.join(research,n), sha=n=>createHash('sha256').update(fs.readFileSync(n)).digest('hex');
function check(x,m){if(!x)throw Error(m)}
function rows(file){const [head,...rest]=fs.readFileSync(file,'utf8').trimEnd().split('\n').map(l=>l.split('\t'));return rest.map(r=>Object.fromEntries(head.map((k,i)=>[k,r[i]])))}
const graphs=new Map();
for(const r of rows(own('PARENT.tsv'))){check(sha(ext(r.registry_path))===r.registry_sha256&&sha(ext(r.manifest_path))===r.manifest_sha256,'parent identity');const p=rows(ext(r.registry_path));check(p.length===+r.inherited_contexts&&p.reduce((a,x)=>a+Number(x.vertices),0)===+r.contextual_vertices&&p.reduce((a,x)=>a+Number(x.directed_arrows),0)===+r.contextual_directed_arrows,'inherited counts')}
for(const r of rows(own('CONTEXT_REGISTRY.tsv'))){
 check(sha(ext(r.graph_path))===r.sha256,'graph identity '+r.context);
 const [vs,...ls]=fs.readFileSync(ext(r.graph_path),'utf8').trim().split('\n').map(l=>l.split(' '));const v=new Set(vs.slice(1)),a=ls.filter(l=>l[0]==='arrow'),b=ls.filter(l=>l[0]==='arc');
 check(v.size===+r.vertices&&a.length===+r.directed_arrows&&b.length===+r.bidirected_arcs&&ls.length===a.length+b.length,'graph count '+r.context);
 const edges=new Set(),degree=new Map([...v].map(k=>[k,0])),out=new Map([...v].map(k=>[k,[]]));
 for(const [t,p,q] of ls){check(v.has(p)&&v.has(q)&&p!==q,'graph endpoints');let k=t+' '+p+' '+q;check(!edges.has(k),'duplicate edge');edges.add(k);if(t==='arrow'){degree.set(q,degree.get(q)+1);out.get(p).push(q)}}
 const todo=[...v].filter(k=>degree.get(k)===0);let n=0;while(todo.length){const p=todo.pop();n++;for(const q of out.get(p))if(degree.set(q,degree.get(q)-1).get(q)===0)todo.push(q)}check(n===v.size,'acyclic directed graph '+r.context);
 graphs.set(r.context,{v,edges});
}
for(const r of rows(own('SCOPE_REGISTRY.tsv'))){check(sha(ext(r.scope_path))===r.scope_sha256&&sha(ext(r.report_path))===r.report_sha256,'Q1 scope/report identity');const t=fs.readFileSync(ext(r.report_path),'utf8');check(t.includes('working ancestors vertices='+r.working_vertices+' arrows='+r.working_arrows)&&t.includes('DAG-projected query view vertices='+r.projected_vertices+' arrows='+r.projected_arrows+' arcs='+r.projected_bidirected_arcs),'scope counts')}
for(const r of rows(own('Q12_SCOPE_REGISTRY.tsv'))){check(sha(ext(r.query_scope_path))===r.scope_sha256,'Q12 scope identity');const reports=JSON.parse(fs.readFileSync(ext('q12-memory-v5/query-reports.json')));check(reports[r.context]?.digest===r.compiled_report_sha256&&reports[r.context]?.bytes===+r.compiled_report_bytes,'registered digest')}
for(const r of rows(own('EXTERNAL_ARTIFACTS.tsv')))check(sha(ext(r.path))===r.sha256,'external artifact '+r.path);
for(const r of rows(own('CHECKED_PATHS.tsv')))check(graphs.get(r.context)?.edges.has('arrow '+r.from+' '+r.to),'checked physical parent '+r.from+' '+r.to);
let ng=graphs.get('q12-memory'),nr=rows(own('NODE_REGISTRY.tsv')),er=rows(own('EDGE_REGISTRY.tsv'));
check(nr.length===ng.v.size&&new Set(nr.map(r=>r.vertex)).size===ng.v.size&&nr.every(r=>r.context==='q12-memory'&&ng.v.has(r.vertex)&&r.physical_meaning.length>16),'node registry');
check(er.length===ng.edges.size&&new Set(er.map(r=>r.from+' '+r.to)).size===ng.edges.size&&er.every(r=>r.context==='q12-memory'&&ng.edges.has('arrow '+r.from+' '+r.to)&&r.child_mechanism.length>16),'edge registry');
const blockRows={Q1:rows(ext('q1-iso-profile/paired-contrasts.tsv')),Q12:rows(ext('q12-memory-v5/paired-contrasts.tsv'))};
const selected={
 Q1:['soft-minus-hard-p0-normalized-invariant-error-aulc','soft-minus-hard-p0-raw-risk-aulc','soft-minus-hard-p0-C-k128','soft-minus-hard-p0-U-k128','A-minus-G-p0-invariant-aulc','G-minus-A-p1-normalized-aligned-aulc','G-minus-A-p2-normalized-aligned-aulc','soft-minus-hard-p2-raw-risk-aulc'],
 Q12:[...['l2','l4'].flatMap(d=>['memory.pc','memory.guard','displacement.pc','displacement.sel','interaction','diagonal'].flatMap(c=>['alpha','risk'].map(q=>d+'-selective-'+c+'-'+q))),...['l2','l4'].flatMap(d=>['memory.pc','memory.guard'].flatMap(c=>['first-aligned','first-u'].map(q=>d+'-selective-'+c+'-'+q)))]
};
const paired=(family,key)=>{const a=blockRows[family].filter(r=>r.contrast===key);check(a.length===6&&new Set(a.map(r=>r.block_index)).size===6,'block census '+key);return a.map(r=>Number(r.value))};
function stats(a){const n=a.length,m=a.reduce((s,x)=>s+x,0)/n,sd=Math.sqrt(a.reduce((s,x)=>s+(x-m)**2,0)/(n-1)),h=2.570581835636305*sd/Math.sqrt(n);return[m,sd,a.filter(x=>x>0).length,a.filter(x=>x<0).length,a.filter(x=>x===0).length,m-h,m+h]}
function choose(n,k){let v=1;for(let i=1;i<=k;i++)v=v*(n-i+1)/i;return v;}
function cdf(x,a,b){const n=a+b-1;let p=0;for(let k=a;k<=n;k++)p+=choose(n,k)*x**k*(1-x)**(n-k);return p;}
function quantile(q,a,b){let lo=0,hi=1;for(let i=0;i<80;i++){let m=(lo+hi)/2;if(cdf(m,a,b)<q)lo=m;else hi=m}return(lo+hi)/2;}
const evidence=[];for(const [f,keys] of Object.entries(selected))for(const k of keys)evidence.push([f,k,6,...stats(paired(f,k))]);
const signs=[];function addSign(f,k,event,pred){let n=6,kPositive=paired(f,k).filter(pred).length,a=kPositive+1,b=n-kPositive+1;signs.push([f,k,event,kPositive,n,'Beta('+a+','+b+')',(a/(a+b)).toFixed(6),quantile(.025,a,b).toFixed(6),quantile(.975,a,b).toFixed(6),'comparable blocks only; not edge probability'])}
addSign('Q1',selected.Q1[0],'positive',x=>x>0);addSign('Q1',selected.Q1[0],'exceeds .02',x=>x>.02);addSign('Q1',selected.Q1[5],'positive',x=>x>0);addSign('Q1',selected.Q1[6],'exceeds .02',x=>x>.02);
for(const d of ['l2','l4'])for(const c of ['memory.pc','memory.guard']){addSign('Q12',d+'-selective-'+c+'-alpha','gain exceeds .02',x=>x>.02);addSign('Q12',d+'-selective-'+c+'-risk','risk improvement exceeds .01',x=>x<-.01)}
function tsv(head,r){return head.join('\t')+'\n'+r.map(x=>x.join('\t')).join('\n')+'\n'}
for(const [name,body] of Object.entries({
'EVIDENCE.tsv':tsv(['context','contrast','n','mean','paired_sd','positive','negative','zero','95pct_t_lower','95pct_t_upper'],evidence),
'SIGN_EVIDENCE.tsv':tsv(['context','contrast','event','k','n','posterior','mean','95pct_low','95pct_high','condition'],signs)
})){if(process.argv.includes('--generate'))fs.writeFileSync(own(name),body);else check(fs.readFileSync(own(name),'utf8')===body,'derived '+name)}
const summary='PASS '+graphs.size+' added immutable graphs, inherited Model14 registry, exact Q1 and Q12 scope bindings, 146 physical node and 325 edge definitions, '+evidence.length+' contextual measured contrasts, '+signs.length+' scoped Beta sign rows; no native acquisition.';
console.log(summary);
