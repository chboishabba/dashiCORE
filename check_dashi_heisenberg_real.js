'use strict';
// Independent exact antipodal real-spectrum chart oracle.
// No compiled Rust or GPU claim.
function audit(){
const assert=(v,m)=>{if(!v)throw Error(m)},neg=(x,d)=>{let y=0;for(let p=1;p<d;p*=3){y+=(3-x%3)%3*p;x=Math.floor(x/3)}return y},anti=(i,d)=>neg(Math.floor(i/d),d)*d+neg(i%d,d);
let visits=0,roundtrip=0,checks=0,refusals=0;let results=[];
const conj=([a,b])=>[a-b,-b],eq=(a,b)=>a[0]===b[0]&&a[1]===b[1];
function unpack(p,d){let L=d*d;assert(p.length===L+(L+1)/2&&p[0][1]===0,"packed shape/DC");let f=new Array(3*L),k=0;
for(let i=0;i<L;i++){let j=anti(i,d);if(i<=j){f[i]=p[k];f[j]=conj(p[k++])}}
for(let i=0;i<L;i++){f[L+i]=p[k+i];f[2*L+i]=conj(p[k+i])}return f}
function pack(f,d){let L=d*d;assert(f.length===3*L&&f[0][1]===0,"full shape/DC");let p=[];
for(let i=0;i<L;i++){let j=anti(i,d);if(i<=j){assert(eq(conj(f[i]),f[j]),"scalar conjugacy");p.push(f[i])}}
for(let i=0;i<L;i++){assert(eq(conj(f[L+i]),f[2*L+i]),"matrix conjugacy");p.push(f[L+i])}return p}
function refuse(f){let rejected=false;try{f()}catch(e){rejected=true}assert(rejected,"expected refusal");refusals++}
for(let r=1;r<=6;r++){let d=3**r,L=d*d,fix=0,reps=0;for(let i=0;i<L;i++){let j=anti(i,d);assert(anti(j,d)===i,"involution");visits++;if(i===j)fix++;if(i<=j)reps++}
assert(fix===1&&reps===(L+1)/2,"orbit count");
let p=Array.from({length:L+reps},(_,i)=>[i%11-5,i%7-3]);p[0][1]=0;let f=unpack(p,d),p2=pack(f,d);assert(p.every((v,i)=>eq(v,p2[i])),"packed roundtrip");roundtrip+=p.length;
let full2=unpack(p2,d);assert(f.every((v,i)=>eq(v,full2[i])),"full roundtrip");checks+=f.length;
let bad=f.slice();bad[2*L]=[f[2*L][0]+1,f[2*L][1]];refuse(()=>pack(bad,d));
bad=f.slice();bad[1]=[f[1][0]+1,f[1][1]];refuse(()=>pack(bad,d));
bad=p.slice();bad[0]=[p[0][0],1];refuse(()=>unpack(bad,d));
results.push({rank:r,full:f.length,packed:p.length,scalarReps:reps})
}
return{visits,roundtrip,checks,refusals,results,physicalExecution:false,compiledRust:false}
}
if(require.main===module)console.log(JSON.stringify(audit(),null,2));
module.exports={audit};
