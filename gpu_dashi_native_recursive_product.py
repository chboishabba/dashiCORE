"""Native recursive C_(3^d) CRT product, both changing operands.

Original shell layout: DC at 0, then (A_m,B_m) at m:3m for m=1,3,...
Each twisted shell uses three scalar linear products; roots belong only
to the binary linear-product lanes, never to the original cyclic carrier.
Job lengths remain independent; no common max-length padding of shells.
"""
from dataclasses import dataclass
import numpy as np
from gpu_dashi_fourier_plan import NativePlan,Op,MAX_N,readonly,tiled_geometry,dispatch_groups
from gpu_dashi_ntt import check_field,compile_ntt,montgomery

DESC=13
IDLE=1024

@dataclass(frozen=True)
class Shell:
    m:int
    length:int
    components:int
    forward:int
    inverse:int

def shells(n):
    if not isinstance(n,int) or not 1<=n<=MAX_N:raise ValueError("cyclic length")
    jobs=[Shell(0,1,1,0,0)];f=2;i=1;m=1
    while m<n:
        L=1<<(2*m-2).bit_length()
        jobs.append(Shell(m,L,3,f,i));f+=6*L;i+=3*L;m*=3
    if m!=n:raise ValueError("power-three cyclic length")
    return tuple(jobs),f,i

def compile_recursive_product(n,p,schedule,workspace_limit=256<<20,*,generic=False):
    check_field(p);jobs,F,I=shells(n)
    if n==1:raise ValueError("singleton uses scalar product")
    if 12*max(2*n,F,I)>workspace_limit:raise ValueError("recursive product workspace")
    R=1<<32;meta=[p,-pow(p,-1,R)%R,R*R%p,n];roots=[];ops=[]
    dummy=readonly(np.array([p],dtype=np.uint32));pairs=(n+1)//2
    ops.append(Op("crt_shell_project",2*n,(n,pairs,min(2*pairs,65535),p),dummy))
    for inverse in (False,True):
        lengths={}
        for job in jobs:
            L=job.length
            if L in lengths:continue
            if L==1:
                ro=len(roots);roots.append(R%p);go=len(meta);meta.append(0)
                lengths[L]=(((1,1,0,256|512),),ro,go)
            else:
                q=compile_ntt(L,p,inverse,schedule,workspace_limit,generic=generic)
                ro=len(roots);roots.extend(map(int,q.ops[0].table))
                go=len(meta);meta.extend(map(int,q.ops[0].phase[4:4+L]))
                lengths[L]=(tuple(op.params for op in q.ops),ro,go)
        steps=max(len(v[0]) for v in lengths.values())
        for step in range(steps):
            desc=[];groups=0
            for job in jobs:
                L=job.length;stages,ro,go=lengths[L]
                if step<len(stages):
                    _,m,packed,flags=stages[step]
                    if not inverse:flags&=~512
                    if generic:flags|=131072
                    op=Op("ntt_tiled",L,(L,m,packed,flags),dummy)
                    g=tiled_geometry(op)[3]
                else:
                    m=1;packed=0;flags=IDLE;g=(L+63)//64
                groups+=g*job.components*(1 if inverse else 2)
                desc.extend((groups,g,L,m,packed,flags,ro,go,job.forward,job.inverse,
                             job.m,job.components,pow(L,-1,p) if inverse else 1))
            if groups>65535:raise ValueError("recursive product dispatch bound")
            offset=len(meta);meta.extend(desc)
            ops.append((offset,len(jobs),groups,int(inverse)))
    rt=readonly(np.array(roots,dtype=np.uint32));mt=readonly(np.array(meta,dtype=np.uint32))
    ops=[ops[0]]+[Op("crt_shell_ntt",I if args[3] else F,args,rt,mt) for args in ops[1:]]
    finish=readonly(np.array([p]+[v for job in jobs for v in (job.m,job.length,job.inverse)],dtype=np.uint32))
    ops.append(Op("crt_shell_finish",n,(n,pairs,len(jobs),0),finish))
    restore=readonly(np.array([p,-pow(p,-1,R)%R,pow(3,-1,p)*(R%p)%p],dtype=np.uint32))
    ops.append(Op("crt_shell_restore",n,(n,0,0,0),restore))
    q=NativePlan(2*n,np.dtype("uint32"),False,tuple(ops),"recursive-crt-product",p,n)
    if 12*q.capacity+2*q.metadata_bytes>workspace_limit or any(dispatch_groups(op)>65535 for op in q.ops):
        raise ValueError("recursive product resource limit")
    return q

def emulate_recursive_product(plan,x):
    """Literal descriptor and Montgomery dataflow oracle (not a GPU fallback)."""
    p=plan.modulus;n=plan.result_n
    a=list(map(int,x))
    if len(a)!=2*n or any(not 0<=v<p for v in a):raise ValueError("canonical input")
    data=[0]*(2*n)
    for o in (0,1):
        b=a[o*n:(o+1)*n];data[o*n]=sum(b)%p;m=1
        while m<n:
            for j in range(m):
                s=[sum(b[j+k*m:n:3*m])%p for k in range(3)]
                data[o*n+m+j]=(s[0]-s[2])%p
                data[o*n+2*m+j]=(s[1]-s[2])%p
            m*=3
    for op in plan.ops[1:-2]:
        offset,J,groups,iv=op.params;meta=list(map(int,op.phase));roots=list(map(int,op.table))
        ni=meta[1];out=[None]*op.n;prev_end=0
        for job in range(J):
            end,g,L,m,packed,flags,ro,go,fo,io,shell,C,scale=meta[offset+DESC*job:offset+DESC*(job+1)]
            lanes=C*(1 if iv else 2);assert end-prev_end==lanes*g
            prev_end=end
            baseoff=io if iv else fo
            for lane in range(lanes):
                start=baseoff+lane*L
                if flags&IDLE:
                    out[start:start+L]=data[start:start+L];continue
                count=flags&7;rs=[1+((packed>>(4*h))&15) for h in range(count)]
                v=[0]*L
                for j in range(L):
                    if flags&256:
                        q=meta[go+j]
                        if iv:
                            v[j]=montgomery(data[fo+lane*L+q],data[fo+(C+lane)*L+q],p,ni)
                        elif shell==0:
                            v[j]=montgomery(data[(lane//C)*n],meta[2],p,ni)
                        elif q<shell:
                            o=(lane//C)*n;c=lane%C
                            u,w=data[o+shell+q],data[o+2*shell+q]
                            v[j]=montgomery((u if c==0 else w if c==1 else (u+w)%p),meta[2],p,ni)
                    else:v[j]=data[start+j]
                # Explicit unfused stages in the same global chart.
                span=m
                for r in rs:
                    old=span;span*=r;w=[0]*L
                    for j in range(L):
                        k=j%span;b=j//span*span
                        w[j]=sum(montgomery(v[b+t*old+k%old],roots[ro+t*k*(L//span)%L],p,ni) for t in range(r))%p
                    v=w
                if flags&512:v=[montgomery(t,scale,p,ni) for t in v]
                out[start:start+L]=v
            assert prev_end<=groups
        assert prev_end==groups and None not in out
        data=out
    q=list(map(int,plan.ops[-2].table));out=[data[0]]+[0]*(n-1)
    for k in range(1,plan.ops[-2].params[2]):
        m,L,off=q[1+3*k:4+3*k]
        def pair(j):
            u,v,w=(data[off+c*L+j] for c in range(3))
            return (u-v)%p,(w-u-2*v)%p
        for j in range(m):
            a,b=pair(j)
            if j+m<2*m-1:
                c,d=pair(j+m);a=(a-d)%p;b=(b+c-d)%p
            out[m+j]=a;out[2*m+j]=b
    inv=pow(3,-1,p);result=[]
    for j in range(n):
        v=out[0];m=1
        while m<n:
            i=j%m;t=j//m%3;a,b=out[m+i],out[2*m+i]
            v=(v+(2*a-b if t==0 else 2*b-a if t==1 else -a-b))*inv%p;m*=3
        result.append(v)
    return np.array(result,dtype=np.uint32)
