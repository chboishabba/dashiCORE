"""Common character quotient for cyclic and original ramified Smith carriers.

Positive exponent finite-field Fourier. No tensor digitwise addition.
Cyclic projection implicit; ramified arbitrary character quotient uses
explicit checked CSR address chart, not full per-frequency phase masks.
"""
from dataclasses import dataclass
from math import gcd
import numpy as np
from gpu_dashi_fourier_plan import NativePlan,Op,readonly,MAX_N
from gpu_dashi_ntt import check_field

M,N=81,243
SIZE=M*N
def smith_chart(n):
    if not 0<=n<SIZE:raise ValueError("ramified digit address")
    x=y=0;a=b=1
    for _ in range(9):
        t=n%3;n//=3;x+=t*a;y+=t*b;a,b=b%M,3*(b-a)%N
    return x%M,y%N
def pairing(h,b):
    return (3*h[0]*b[0]+h[1]*b[1])%N

@dataclass(frozen=True)
class Quotient:
    kind:str
    order:int
    size:int
    reps:tuple
    fibres:tuple
    chars:tuple
    @property
    def q(self):return len(self.reps)
    @property
    def s(self):return self.size//self.q

def cyclic_quotient(n,ks):
    ks=tuple(ks)
    if not isinstance(n,int) or not 1<=n<=MAX_N or not ks or any(not isinstance(k,(int,np.integer)) or not 0<=k<n for k in ks):raise ValueError("cyclic carrier")
    g=gcd(n,*map(int,ks));q=n//g
    # All requested k are multiples of g; quotient y=j mod q.
    return Quotient("cyclic",q,n,tuple(range(q)),(),tuple(int(k)//g for k in ks))

def ramified_quotient(ks):
    ks=tuple(tuple(k) for k in ks)
    if not ks or any(len(k)!=2 or any(not isinstance(v,(int,np.integer)) for v in k) or not 0<=k[0]<M or not 0<=k[1]<N for k in ks):raise ValueError("Smith dual coordinates")
    # Generate the exact dual subgroup; redundant requested rows need no
    # additional signature coordinate. At most nine independent extensions.
    span={(0,0)};gens=[]
    for u,v in ks:
        h=(int(u),int(v))
        if h in span:continue
        gens.append(h);cosets=[];a=b=0
        while True:
            a=(a+h[0])%M;b=(b+h[1])%N
            if (a,b) in span:break
            cosets.append((a,b))
        span=span|{((x+a)%M,(y+b)%N) for x,y in span for a,b in cosets}
    groups={};seen=set()
    for j in range(SIZE):
        b=smith_chart(j)
        if b in seen:raise AssertionError("Smith chart collision")
        seen.add(b);key=tuple(pairing(h,b) for h in gens)
        groups.setdefault(key,[]).append(j)
    fibres=tuple(tuple(v) for _,v in sorted(groups.items()))
    reps=tuple(smith_chart(v[0]) for v in fibres)
    if len(fibres)!=len(span) or any(len(v)*len(fibres)!=SIZE for v in fibres):raise AssertionError("annihilator size")
    return Quotient("ramified",N,SIZE,reps,fibres,ks)

def compile_extension(q,p,workspace_limit=256<<20,*,chunk=256):
    if not isinstance(chunk,int) or not 64<=chunk<=4096 or chunk%64:raise ValueError("bounded chunk")
    g=check_field(p)
    if (p-1)%q.order:raise ValueError("field lacks original quotient root")
    Q,S,K=q.q,q.s,len(q.chars);parts=(S+chunk-1)//chunk
    if not 1<=K<=65535 or Q*parts>65535:raise ValueError("dispatch bound")
    cyclic=q.kind=="cyclic";z=pow(g,(p-1)//q.order,p);R=1<<32
    # Roots are Montgomery encoded, inputs and coarse sums canonical.
    roots=readonly(np.array([pow(z,j,p)*(R%p)%p for j in range(q.order)],dtype=np.uint32))
    layout=[p,chunk,int(cyclic),S]
    if not cyclic:layout.extend(j for row in q.fibres for j in row)
    meta=[p,-pow(p,-1,R)%R,q.order,int(cyclic),parts]
    if cyclic:meta.extend(q.chars)
    else:
        meta.extend(v for row in q.chars for v in row)
        meta.extend(v for row in q.reps for v in row)
    ops=(Op("extension_project",Q*parts,(Q,S,parts,0),readonly(np.array(layout,dtype=np.uint32))),
         Op("extension_consume",K,(Q,K,parts,0),roots,readonly(np.array(meta,dtype=np.uint32))))
    out=NativePlan(q.size,np.dtype("uint32"),False,ops,"extension-fibre-mask",p,K)
    if 12*out.capacity+2*out.metadata_bytes>workspace_limit:raise ValueError("extension workspace")
    return out

def aggregate(q,x,p):
    if len(x)!=q.size or any(not 0<=int(v)<p for v in x):raise ValueError("canonical input")
    if q.kind=="cyclic":return [sum(map(int,x[y::q.q]))%p for y in range(q.q)]
    return [sum(int(x[j]) for j in row)%p for row in q.fibres]

def evaluate(q,a,p):
    if len(a)!=q.q:raise ValueError("coarse shape")
    g=check_field(p)
    if (p-1)%q.order:raise ValueError("field lacks root")
    z=pow(g,(p-1)//q.order,p)
    return np.array([sum(int(v)*pow(z,(h*b)%q.order if q.kind=="cyclic" else pairing(h,b),p) for v,b in zip(a,q.reps))%p for h in q.chars],dtype=np.uint32)

def ramified_conductor_mask(r):
    if not isinstance(r,int) or not 0<=r<=9:raise ValueError("ramified depth")
    a,b=(1,0),(0,1)
    for _ in range(r):
        a=(a[1]%M,3*(a[1]-a[0])%N);b=(b[1]%M,3*(b[1]-b[0])%N)
    return tuple((u,v) for u in range(M) for v in range(N) if pairing((u,v),a)==pairing((u,v),b)==0)
