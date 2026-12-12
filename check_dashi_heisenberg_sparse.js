'use strict';
// Independent exact Eisenstein arithmetic and SWAR Weyl consumer oracle.
// Johl Brown / DASHI, ChatGPT-assisted, 2026-12-12.
function audit(){
const assert=(x,m)=>{if(!x)throw Error(m)};
const zadd=([a,b],[c,d])=>[a+c,b+d],zmul=([a,b],[c,d])=>[a*c-b*d,a*d+b*c-b*d];
const root=e=>[[1,0],[0,1],[-1,-1]][(e%3+3)%3],phase=(v,e)=>zmul(v,root(e));
const add=(a,b,d)=>{let v=0;for(let k=1;k<d;k*=3){v+=(a%3+b%3)%3*k;a=Math.floor(a/3);b=Math.floor(b/3)}return v};
const directDot=(a,b,d)=>{let v=0;for(let k=1;k<d;k*=3){v+=a%3*(b%3);a=Math.floor(a/3);b=Math.floor(b/3)}return v%3};
const signed=(x,r)=>{let s=0,p=0;for(let j=0;j<r;j++){let v=x%3;x=Math.floor(x/3);if(v)s|=1<<j;if(v===1)p|=1<<j}return[s,p]};
const pop=x=>{let n=0;while(x){n++;x&=x-1}return n};
const dot=([s,p],[t,q])=>((pop(s&t)-2*pop((p^q)&s&t))%3+3)%3;
const comp=(g,h,r)=>{let d=3**r;return [add(g[0],h[0],d),add(g[1],h[1],d),(g[2]+h[2]+dot(signed(g[1],r),signed(h[0],r)))%3]};
const word=(gs,r)=>gs.reduce((p,g)=>comp(g,p,r),[0,0,0]);
const apply=(g,x,r,s,packed)=>{let d=3**r,y=Array.from({length:d},()=>[0,0]);for(let j=0;j<d;j++){let e=packed?dot(signed(g[1],r),signed(j,r)):directDot(g[1],j,d);y[add(j,g[0],d)]=phase(x[j],s*(g[2]+e))}return y};
const equal=(x,y)=>x.every((a,i)=>a[0]===y[i][0]&&a[1]===y[i][1]);
function sparse(ts,x,r,s,fold){
let d=3**r,y=Array.from({length:d},()=>[0,0]);
if(fold){let rows=new Map();for(let [g,w] of ts){let k=g[0]*d+g[1];rows.set(k,zadd(rows.get(k)||[0,0],phase(w,s*g[2])))}
for(let [k,w] of rows){let a=Math.floor(k/d),b=k%d;if(w[0]===0&&w[1]===0)continue;for(let j=0;j<d;j++){let i=add(j,a,d);y[i]=zadd(y[i],zmul(w,phase(x[j],s*dot(signed(b,r),signed(j,r)))))}}
}else{for(let [g,w] of ts){let v=apply(g,x,r,s,false);y=y.map((z,i)=>zadd(z,zmul(w,v[i])))}}
return y}
let dotChecks=0,products=0,wordChecks=0,sparseChecks=0,cancellations=0,conjugacy=0;
for(let r=1;r<=6;r++){let d=3**r;for(let a=0;a<d;a++)for(let b=0;b<d;b++){assert(dot(signed(a,r),signed(b,r))===directDot(a,b,d),"signed dot");dotChecks++}}
let G=[];for(let a=0;a<3;a++)for(let b=0;b<3;b++)for(let c=0;c<3;c++)G.push([a,b,c]);
for(let s of [1,2])for(let g of G)for(let h of G){let x=[[1,2],[-3,1],[2,-2]];assert(equal(apply(comp(g,h,1),x,1,s,true),apply(g,apply(h,x,1,s,false),1,s,false)),"group composition");products++}
let seed=369,rng=()=>{seed=(Math.imul(seed,1664525)+1013904223)>>>0;return seed};
for(let r=1;r<=6;r++){let d=3**r;for(let s of [1,2])for(let trial=0;trial<12;trial++){let x=Array.from({length:d},()=>[rng()%7-3,rng()%5-2]),gs=Array.from({length:1+trial*3},()=>[rng()%d,rng()%d,rng()%3]);let y=gs.reduce((v,g)=>apply(g,v,r,s,false),x);assert(equal(y,apply(word(gs,r),x,r,s,true)),"word");wordChecks++;
let ts=gs.map(g=>[g,[rng()%5-2,rng()%5-2]]);let a=rng()%d,b=rng()%d;for(let c=0;c<3;c++)ts.push([[a,b,c],[1,0]]);
assert(equal(sparse(ts,x,r,s,false),sparse(ts,x,r,s,true)),"sparse fold");sparseChecks++;
assert(sparse(Array.from({length:3},(_,c)=>[[a,b,c],[1,0]]),x,r,s,true).every(v=>v[0]===0&&v[1]===0),"central cancellation");cancellations++;
}}
for(let r=1;r<=6;r++){let d=3**r,x=Array.from({length:d},()=>[rng()%5-2,0]),ts=Array.from({length:10},()=>[[rng()%d,rng()%d,rng()%3],[rng()%5-2,0]]);
let p=sparse(ts,x,r,1,true),m=sparse(ts,x,r,2,true);assert(equal(m,p.map(([a,b])=>[a-b,-b])),"real conjugacy");conjugacy++}
return{dotChecks,products,wordChecks,sparseChecks,cancellations,conjugacy,rank6:729,physicalExecution:false,compiledRust:false}
}
if(require.main===module)console.log(JSON.stringify(audit(),null,2));
module.exports={audit};
