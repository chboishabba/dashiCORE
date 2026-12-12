'use strict';
// Independent exact F7 reproduction of compact Heisenberg shader addressing,
// ordered stages and inverse. Not a compiled shader or Rust execution.
function audit(){
  const mod=x=>(x%7+7)%7,roots=[1,2,4];
  const add3=(a,b,d,s)=>{let v=0;for(let k=1;k<d;k*=3){v+=((a%3+s*(b%3))%3)*k;a=Math.floor(a/3);b=Math.floor(b/3)}return v};
  const dot=(a,b,d)=>{let v=0;for(let k=1;k<d;k*=3){v+=a%3*(b%3);a=Math.floor(a/3);b=Math.floor(b/3)}return v%3};
  const assert=(ok,msg)=>{if(!ok)throw Error(msg)};
  function schedule(r,inv){
    let d=3**r,N=3*d*d,p=[[N,1,0,+inv]];
    for(let k=1;k<d;k*=3)p.push([N,3*k,0,+inv]);
    for(let k=1;k<d;k*=3)p.push([N,3*d*k,1,+inv]);
    p.push([N,d,2,+inv]);if(inv){p.reverse();p[0][2]=3}return p;
  }
  function stage(x,[N,stride,mode,inv],coverage=false){
    let y=new Uint8Array(N),seen=coverage?new Uint8Array(N):null;
    const put=(i,v)=>{if(seen){assert(i<N&&!seen[i],"duplicate write");seen[i]=1}y[i]=v};
    if(mode>=2){
      const d=stride,L=d*d,read=coverage?new Uint8Array(N):null;
      for(let i=0;i<N;i++){
        let q;
        if(mode===2){
          let s=Math.floor(i/L),j=i%L;
          if(!s)q=3*j;else{let y=Math.floor(j/d),x=j%d;q=3*(add3(y,x,d,2)*d+add3(0,x,d,s))+s}
        }else{
          let s=i%3,j=Math.floor(i/3);
          if(!s)q=j;else{let a=Math.floor(j/d),k=j%d,x=add3(0,k,d,s),y=add3(a,x,d,1);q=s*L+y*d+x}
        }
        if(read){assert(q<N&&!read[q],"non-bijective rechart");read[q]=1}
        put(i,x[q]);
      }
    }else{
      const w=inv?4:2,v=inv?2:4,scale=inv?5:1;
      for(let i=0;i<N/3;i++){
        let k=i%stride,base=Math.floor(i/stride)*3*stride+k,j=base+stride,l=j+stride;
        let a=x[base],b=x[j],c=x[l];
        if(mode===1&&base%3!==0){put(base,a);put(j,b);put(l,c);continue}
        put(base,mod(scale*(a+b+c)));put(j,mod(scale*(a+w*b+v*c)));put(l,mod(scale*(a+v*b+w*c)));
      }
    }
    if(seen)assert(seen.every(v=>v===1),"missing write");
    return y;
  }
  const run=(x,r,inv,c=false)=>schedule(r,inv).reduce((x,p)=>stage(x,p,c),x);
  function oracle(x,r){
    let d=3**r,L=d*d,o=new Uint8Array(3*L);
    for(let a=0;a<d;a++)for(let b=0;b<d;b++)for(let c=0;c<3;c++){
      let f=x[3*(a*d+b)+c];if(!f)continue;
      for(let u=0;u<d;u++)for(let v=0;v<d;v++)o[u*d+v]=mod(o[u*d+v]+f*roots[(dot(u,a,d)+dot(v,b,d))%3]);
      for(let z=0;z<d;z++)for(let s=1;s<3;s++){
        let j=s*L+add3(z,a,d,1)*d+z;
        o[j]=mod(o[j]+f*roots[s*(c+dot(b,z,d))%3]);
      }
    }return o;
  }
  const same=(a,b)=>a.length===b.length&&a.every((v,i)=>v===b[i]);
  let state=369,rng=()=>{state=(Math.imul(state,1664525)+1013904223)>>>0;return state%7};
  let cases=[],parity=0;
  for(let r=1;r<=6;r++){
    const N=3**(2*r+1),x=Uint8Array.from({length:N},rng),p=schedule(r,false);
    const y=run(x,r,false,true);
    assert(same(run(y,r,true,true),x),"round trip "+r);
    if(r<=2){assert(same(y,oracle(x,r)),"direct representation "+r);parity+=N}
    cases.push({rank:r,N,stages:p.length,maxGroups:Math.max(...p.map(([n,s,m])=>Math.ceil((m>=2?n:n/3)/64))),exactOutputWrites:2*N*p.length});
  }
  // Every basis input, not just a random vector, checks the small linear map.
  for(let i=0;i<27;i++){let x=new Uint8Array(27);x[i]=1;assert(same(run(x,1,false),oracle(x,1)),"basis");parity+=27}
  return {field:7,primitiveRoot:2,cases,directCoefficientComparisons:parity,physicalExecution:false,compiledShader:false};
}
if(require.main===module)console.log(JSON.stringify(audit(),null,2));
module.exports={audit};
