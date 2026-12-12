"""Host-only numerical and admission differential for the original resident
Heisenberg compiler. Optional real Vulkan execution is deliberately separate.
"""
import argparse,json
from dataclasses import replace
from unittest.mock import patch
from types import SimpleNamespace
import numpy as np
from gpu_dashi_heisenberg import compile_heisenberg,validate_plan,expected,fused_expected
from gpu_dashi_fourier_plan import dispatch_groups
from gpu_dashi_producer_admission import check_flow
from gpu_dashi_metadata_admission import check_fp_metadata

def add3(a,b,d,s):
    a=np.asarray(a);b=np.asarray(b);v=np.zeros(np.broadcast_shapes(a.shape,b.shape),dtype=np.int64)
    k=1
    while k<d:
        v+=((a%3+s*(b%3))%3)*k;a=a//3;b=b//3;k*=3
    return v

def emulate(p,x):
    stages=[]
    for op in p.ops:
        n,stride,mode,inv=op.params
        if mode in (4,5):
            stages.extend(replace(op,params=(n,stride*3**j,mode-4,inv&1)) for j in range(inv//2))
        else:stages.append(op)
    for op in stages:
        n,stride,mode,inv=op.params
        if mode>=2:
            d=stride;L=d*d;i=np.arange(n)
            if mode==2:
                s,j=i//L,i%L;y,z=j//d,j%d
                q=np.where(s==0,3*j,3*(add3(y,z,d,2)*d+add3(0,z,d,s))+s)
            else:
                s,j=i%3,i//3;a,k=j//d,j%d;z=add3(0,k,d,s)
                q=np.where(s==0,j,s*L+add3(a,z,d,1)*d+z)
            x=x[q];continue
        i=np.arange(n//3);k=i%stride;base=(i//stride)*3*stride+k
        j=base+stride;l=j+stride
        a,b,c=x[base],x[j],x[l]
        sum_=b+c;t=a-0.5*sum_;z=1j*(b-c)*op.table[1].imag
        scale=1/3 if inv else 1
        out=np.empty_like(x);active=(base%3==0) if mode==1 else True
        out[base]=np.where(active,(a+sum_)*scale,a)
        out[j]=np.where(active,(t+z)*scale,b)
        out[l]=np.where(active,(t-z)*scale,c)
        x=out
    return x

def direct(x,r):
    d=3**r;v=np.array(list(np.ndindex(*(3,)*r)),dtype=np.int64)
    # np.ndindex uses most-significant digit first; dot is unchanged under reversal.
    dots=v@v.T%3;w=np.exp(2j*np.pi/3);D=w**dots
    f=x.reshape(d,d,3)
    h=[np.sum(f*w**(s*np.arange(3)),axis=2) for s in range(3)]
    blocks=[(D@h[0]@D.T).ravel()]
    for s in (1,2):
        B=np.zeros((d,d),dtype=np.complex128)
        for a in range(d):
            for b in range(d):
                for z in range(d):
                    y=int(add3(a,z,d,1));B[y,z]+=h[s][a,b]*w**(s*dots[b,z]%3)
        blocks.append(B.ravel())
    return np.concatenate(blocks)

def main():
    ap=argparse.ArgumentParser();g=ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--rust");g.add_argument("--fixture",action="store_true")
    ap.add_argument("--max-rank",type=int,default=6)
    args=ap.parse_args()
    if not 1<=args.max_rank<=6:ap.error("rank 1..6")
    rng=np.random.default_rng(369);counts=[];refused=0
    def compile(r,inv,dt,**kw):
        if args.fixture:
            response=SimpleNamespace(stdout=json.dumps((fused_expected if kw.get('fused',True) else expected)(r,inv)))
            with patch("gpu_dashi_heisenberg.subprocess.run",return_value=response):
                return compile_heisenberg(r,inv,dt,"fixture-only",**kw)
        return compile_heisenberg(r,inv,dt,args.rust,**kw)
    def refuse(f):
        nonlocal refused
        try:f()
        except ValueError:refused+=1;return
        raise AssertionError("expected refusal")
    for dtype in (np.complex64,np.complex128):
        tol=3e-5 if dtype==np.complex64 else 3e-12
        for r in range(1,args.max_rank+1):
            p=compile(r,False,dtype);q=compile(r,True,dtype)
            base=compile(r,False,dtype,fused=False);back=compile(r,True,dtype,fused=False)
            for plan in (p,q,base,back):
                validate_plan(plan);words=plan.dtype.itemsize//4
                routes=[(i%2,(i+1)%2,-1) for i in range(len(plan.ops))]
                check_flow(plan.ops,routes,{0:plan.n*words},len(plan.ops)%2,plan.n*words,words,False)
                assert all(check_fp_metadata(op,plan.dtype,set()) for op in plan.ops)
                assert all(dispatch_groups(op)<=65535 for op in plan.ops)
            x=(rng.normal(size=p.n)+1j*rng.normal(size=p.n)).astype(dtype)
            y=emulate(p,x);z=emulate(q,y)
            assert np.linalg.norm(y-emulate(base,x))/max(np.linalg.norm(y),1e-30)<tol
            assert np.linalg.norm(z-emulate(back,y))/np.linalg.norm(x)<tol
            err=np.linalg.norm(z-x)/np.linalg.norm(x)
            assert err<tol
            if r<=2:assert np.linalg.norm(y-direct(x,r))/np.linalg.norm(y)<tol
            refuse(lambda:validate_plan(replace(p,ops=p.ops[::-1])))
            refuse(lambda:check_fp_metadata(replace(p.ops[0],table=q.ops[0].table),p.dtype,set()))
            refuse(lambda:compile(r,False,dtype,workspace_limit=1))
            counts.append(dict(rank=r,n=p.n,dtype=str(p.dtype),error=float(err)))
    print(json.dumps(dict(status="PASS_HOST",fixture=args.fixture,cases=counts,refused=refused,physical_execution=False)))
if __name__=="__main__":main()
