// Exact integer-shape Beta CDF is a finite binomial sum. This is a declared
// exchangeable-sign model, not an edge-existence posterior or an assumption
// that different contexts/measurement clocks are independent.
import fs from 'node:fs';
const cases=[
 ['Q3 target depth2','R−L final assigned amplitude positive',4,4],
 ['Q3 target depth4','R−L final assigned amplitude positive',4,4],
 ['Q3 geometry depth2 R-trained final','joint L assessment response reverses sign',4,4],
 ['Q3 anchor depth4 S-trained','first operator effect at later C positive',3,4],
 ['Q3 anchor depth4 S-trained','later operator effect at first C positive',4,4],
 ['Q3 anchor depth4 S-trained','two-axis interaction positive',2,4],
 ['Q12 guard depth2','guard−PC endpoint risk positive',6,6],
 ['Q12 guard depth4','guard−PC endpoint risk positive',6,6],
 ['Q12 guard depth2','PC−sham endpoint risk negative',6,6],
 ['Q12 guard depth4','PC−sham endpoint risk positive',5,6],
 ['Q4 norm N','C-trained−B-trained operator interaction negative',6,6],
 ['Q4 norm O','C-trained−B-trained operator interaction negative',6,6],
 ['Q4 norm N','final equal-order attribution moderation negative',6,6],
 ['Q4 norm N internal B','residual overlap moderation negative',6,6],
 ['Q4 norm N internal C','residual overlap moderation negative',6,6],
 ['Q4 norm posthoc N internal B','standardized residual alignment moderation negative',6,6],
 ['Q4 norm posthoc N internal C','standardized residual alignment moderation negative',6,6],
];
function choose(n,k){let v=1;for(let i=1;i<=k;i++)v=v*(n-i+1)/i;return v;}
function cdf(x,a,b){const n=a+b-1;let p=0;for(let k=a;k<=n;k++)p+=choose(n,k)*x**k*(1-x)**(n-k);return p;}
function quantile(q,a,b){let lo=0,hi=1;for(let i=0;i<80;i++){const m=(lo+hi)/2;if(cdf(m,a,b)<q)lo=m;else hi=m;}return(lo+hi)/2;}
const rows=cases.map(([scope,event,k,n])=>{const a=k+1,b=n-k+1;return[scope,event,k,n,'Beta('+a+','+b+')',(a/(a+b)).toFixed(6),quantile(.025,a,b).toFixed(6),quantile(.975,a,b).toFixed(6),'Matched independent original seed blocks; Beta(1,1) sign prior only'].join('\t')});
fs.writeFileSync(process.argv[2]||'SIGN_EVIDENCE.tsv','scope\tevent\tk\tn\tposterior\tmean\t95% low\t95% high\tcondition\n'+rows.join('\n')+'\n');
