'use strict';
// Exact F7 tile-address reproduction of compact fused Heisenberg shader.
// Not compiled shader execution. Johl Brown / DASHI, ChatGPT-assisted.
function audit(){
const assert=(v,m)=>{if(!v)throw Error(m)},mod=x=>(x%7+7)%7;
const add=(a,b,d,s)=>{let v=0;for(let k=1;k<d;k*=3){v+=((a%3+s*(b%3))%3)*k;a=Math.floor(a/3);b=Math.floor(b/3)}return v};
function plans(r,inv,fused){let d=3**r,N=3*d*d,p=[[N,1,0,0]];for(let k=1;k<d;k*=3)p.push([N,3*k,0,0]);for(let k=1;k<d;k*=3)p.push([N,3*d*k,1,0]);let a=[];if(fused){for(let i=0;i<p.length;){let [n,m,s]=p[i],c=1;while(c<4&&i+c<p.length&&p[i+c][2]===s)c++;a.push([n,m,s+4,2*c+ +inv]);i+=c}}else a=p.map(([n,m,s])=>[n,m,s,+inv]);a.push([N,d,inv?3:2,+inv]);return inv?a.reverse():a}
function stage(x,[N,m,s,f],check){
const y=new Uint8Array(N),seen=check?new Uint8Array(N):null;
const put=(i,v)=>{if(seen)assert(i<N&&!seen[i]++,"write overlap");y[i]=v};
const bf=(a,b,c,active)=>{if(!active)return[a,b,c];let w=f&1?4:2,v=f&1?2:4,t=f&1?5:1;return[mod(t*(a+b+c)),mod(t*(a+w*b+v*c)),mod(t*(a+v*b+w*c))]};
if(s===2||s===3){let d=m,L=d*d;for(let i=0;i<N;i++){let q;if(s===2){let h=Math.floor(i/L),j=i%L,z=j%d,w=Math.floor(j/d);q=h?3*(add(w,z,d,2)*d+add(0,z,d,h))+h:3*j}else{let h=i%3,j=Math.floor(i/3),a=Math.floor(j/d),k=j%d,z=add(0,k,d,h);q=h?h*L+add(a,z,d,1)*d+z:j}put(i,x[q])}}
else if(s<2){for(let i=0;i<N/3;i++){let k=i%m,b=Math.floor(i/m)*3*m+k,j=b+m,l=j+m,[v,w,z]=bf(x[b],x[j],x[l],s===0||b%3===0);put(b,v);put(j,w);put(l,z)}}
else {let c=f>>1,R=3**c,B=Math.min(m,243/R),chunks=m/B;assert(Number.isInteger(chunks)&&R*B<=243,"tile domain");let a=new Uint8Array(R*B),b=new Uint8Array(R*B);
for(let gid=0;gid<N/(R*B);gid++){let base=Math.floor(gid/chunks)*m*R,k0=(gid%chunks)*B;for(let i=0;i<R*B;i++)a[i]=x[base+Math.floor(i/B)*m+k0+i%B];
for(let h=0,step=1;h<c;h++,step*=3){for(let i=0;i<R*B/3;i++){let j=Math.floor(i/B),k=i%B,off=Math.floor(j/step)*3*step+j%step,q=off*B+k,u=q+step*B,v=u+step*B;[b[q],b[u],b[v]]=bf(a[q],a[u],a[v],s===4||(k0+k)%3===0)}[a,b]=[b,a]}
for(let i=0;i<R*B;i++)put(base+Math.floor(i/B)*m+k0+i%B,a[i])}}
if(seen)assert(seen.every(v=>v===1),"missing output");return y
}
const equal=(x,y)=>x.every((v,i)=>v===y[i]);let state=369,rng=()=>{state=(Math.imul(state,1664525)+1013904223)>>>0;return state%7};
let cases=[],writes=0;
for(let r=1;r<=6;r++){
let N=3**(2*r+1),x=Uint8Array.from({length:N},rng),p=plans(r,false,true),q=plans(r,true,true),u=plans(r,false,false),v=plans(r,true,false);
let y=p.reduce((a,b)=>stage(a,b,true),x),y0=u.reduce((a,b)=>stage(a,b,false),x);
assert(equal(y,y0),"forward fusion "+r);let z=q.reduce((a,b)=>stage(a,b,true),y);
assert(equal(z,x)&&equal(z,v.reduce((a,b)=>stage(a,b,false),y)),"inverse fusion "+r);
let groups=p.map(([n,m,s,f])=>s>=4?n/(3**(f>>1)*Math.min(m,243/3**(f>>1))):Math.ceil(n/64));writes+=N*2*p.length;
cases.push({r,N,unfused:u.length,fused:p.length,groups,outputWrites:N*2*p.length});
}
return {cases,exactOutputWrites:writes,physicalExecution:false,compiled:false}
}
if(require.main===module)console.log(JSON.stringify(audit(),null,2));
module.exports={audit};
