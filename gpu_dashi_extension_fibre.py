"""Common character quotient for cyclic and original ramified Smith carriers.

Positive exponent finite-field Fourier. No tensor digitwise addition.
Both cyclic and ramified projections have implicit relative addresses.
No per-source address atlas or per-frequency phase mask.
"""
from dataclasses import dataclass
from math import gcd
from gpu_dashi_fourier_word_admission import root_receipt,extension_receipt
from gpu_dashi_smith_kernel import kernel_chain
import numpy as np
from gpu_dashi_fourier_plan import NativePlan,Op,readonly,MAX_N
from gpu_dashi_ntt import check_field

M,N=81,243
SIZE=M*N
from gpu_dashi_ramified_digits import smith_chart,inverse_smith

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
    lattice:tuple=()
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
    (a,b,c),_=kernel_chain(M,N,tuple((int(u),int(v)) for u,v in ks))
    reps=tuple((x,y) for y in range(c) for x in range(a))
    divisor=gcd(N,*(v for u,w in ks for v in (3*int(u),int(w))))
    return Quotient("ramified",N//divisor,SIZE,reps,(),ks,(a,b,c))

def validate_quotient(q):
    """Re-admit public dataclass values from the original constructors.

    A valid rectangular enumeration alone is not a kernel certificate.
    Compare the actual requested-character kernel and canonical chart.
    No per-source address table.
    """
    if not isinstance(q,Quotient) or not isinstance(q.size,int) or not 1<=q.size<=MAX_N or not isinstance(q.order,int) or q.order<1:
        raise ValueError("invalid quotient")
    if not isinstance(q.reps,tuple) or not isinstance(q.chars,tuple) or q.fibres or not q.chars:
        raise ValueError("noncanonical quotient chart")
    if q.kind=="cyclic":
        Q=len(q.reps)
        if Q<1 or q.size%Q or q.order!=Q or q.lattice or any(not isinstance(k,(int,np.integer)) or not 0<=k<Q for k in q.chars):
            raise ValueError("cyclic quotient fields")
        if gcd(Q,*map(int,q.chars))!=1 or any(y!=i for i,y in enumerate(q.reps)):
            raise ValueError("not the requested cyclic character kernel")
    elif q.kind=="ramified":
        if q.size!=SIZE:raise ValueError("Smith carrier size")
        want=ramified_quotient(q.chars)
        if q!=want:raise ValueError("not the canonical Smith character kernel")
    else:raise ValueError("unknown quotient carrier")
    return q

def quotient_address(q,j):
    if not 0<=j<q.size:raise ValueError("source address")
    if q.kind=="cyclic":return j%q.q
    x,y=smith_chart(j);a,b,c=q.lattice
    t,y0=divmod(y,c);x0=(x-t*b)%a
    return y0*a+x0

def relative_address(q,y,z):
    if not 0<=y<q.q or not 0<=z<q.s:raise ValueError("relative address")
    if q.kind=="cyclic":return y+q.q*z
    a,b,c=q.lattice;x0,y0=q.reps[y];j,i=divmod(z,M//a)
    return inverse_smith((x0+i*a+j*b)%M,y0+j*c)


def extension_consumer(q,p):
    validate_quotient(q);g=check_field(p)
    z,ni,R=root_receipt(p,g,q.order)
    Q,K=q.q,len(q.chars)
    if not 1<=K<=65535:raise ValueError("consumer dispatch bound")
    cyclic=q.kind=="cyclic"
    roots=readonly(np.array([pow(z,j,p)*R%p for j in range(q.order)],dtype=np.uint32))
    meta=[p,ni,q.order,int(cyclic),1 if cyclic else q.lattice[0]]
    if cyclic:meta.extend(q.chars)
    else:meta.extend(v for row in q.chars for v in row)
    return Op("extension_consume",K,(Q,K,1,0),roots,readonly(np.array(meta,dtype=np.uint32)))

def compile_extension(q,p,workspace_limit=256<<20,*,chunk=256):
    if not isinstance(chunk,int) or not 64<=chunk<=4096 or chunk%64:raise ValueError("bounded chunk")
    validate_quotient(q);Q,S,K=q.q,q.s,len(q.chars);parts=(S+chunk-1)//chunk
    extension_receipt(Q,S,parts,chunk,q.order)
    if Q*parts>65535:raise ValueError("dispatch bound")
    consumer=extension_consumer(q,p)
    cyclic=q.kind=="cyclic"
    layout=[p,chunk,int(cyclic),S]
    if not cyclic:layout.extend(q.lattice)
    ops=[Op("extension_project",Q*parts,(Q,S,parts,0),readonly(np.array(layout,dtype=np.uint32)))]
    if parts>1:ops.append(Op("extension_join",Q,(Q,parts,p,0),readonly(np.array([0],dtype=np.uint32))))
    ops.append(consumer);ops=tuple(ops)
    out=NativePlan(q.size,np.dtype("uint32"),False,ops,"extension-fibre-mask",p,K)
    if 12*out.capacity+2*out.metadata_bytes>workspace_limit:raise ValueError("extension workspace")
    return out

def aggregate(q,x,p):
    if len(x)!=q.size or any(not 0<=int(v)<p for v in x):raise ValueError("canonical input")
    if q.kind=="cyclic":return [sum(map(int,x[y::q.q]))%p for y in range(q.q)]
    return [sum(int(x[relative_address(q,y,z)]) for z in range(q.s))%p for y in range(q.q)]

def evaluate(q,a,p):
    if len(a)!=q.q:raise ValueError("coarse shape")
    g=check_field(p)
    if (p-1)%q.order:raise ValueError("field lacks root")
    z=pow(g,(p-1)//q.order,p)
    return np.array([sum(int(v)*pow(z,(h*b)%q.order if q.kind=="cyclic" else pairing(h,b)//(N//q.order),p) for v,b in zip(a,q.reps))%p for h in q.chars],dtype=np.uint32)

def ramified_conductor_mask(r):
    if not isinstance(r,int) or not 0<=r<=9:raise ValueError("ramified depth")
    a,b=(1,0),(0,1)
    for _ in range(r):
        a=(a[1]%M,3*(a[1]-a[0])%N);b=(b[1]%M,3*(b[1]-b[0])%N)
    return tuple((u,v) for u in range(M) for v in range(N) if pairing((u,v),a)==pairing((u,v),b)==0)

class ExtensionCache:
    """Canonical field-valued cache in original cyclic or ramified chart.

    Reference retained quotient/refinement; native batch receiver separate.
    """
    def __init__(self,q,x,p):
        validate_quotient(q);check_field(p)
        if (p-1)%q.order:raise ValueError("root")
        a=np.asarray(x)
        if a.shape!=(q.size,) or not np.issubdtype(a.dtype,np.integer) or np.any(a<0) or np.any(a>=p):raise ValueError("canonical source")
        self.q=q;self.p=p;self._source=a.astype(np.uint32).copy()
        self._coarse=aggregate(q,self._source,p);self.generation=0
    def coarse(self):return tuple(self._coarse)
    def prepare(self,edits,expected_generation):
        if self.generation!=expected_generation:raise ValueError("stale generation")
        rows=[];delta={};seen=set()
        for j,old,new in edits:
            if any(not isinstance(v,(int,np.integer)) for v in (j,old,new)) or not 0<=j<self.q.size or j in seen or not 0<=old<self.p or not 0<=new<self.p or old==new:raise ValueError("invalid edit")
            j,old,new=map(int,(j,old,new))
            if int(self._source[j])!=old:raise ValueError("wrong predecessor")
            seen.add(j);y=quotient_address(self.q,j);delta[y]=(delta.get(y,0)+new-old)%self.p;rows.append((j,new))
        return rows,tuple((y,d) for y,d in sorted(delta.items()) if d)
    def _publish(self,rows,delta):
        for y,d in delta:self._coarse[y]=(self._coarse[y]+d)%self.p
        for j,v in rows:self._source[j]=v
        self.generation+=1
    def advance(self,edits,expected_generation):
        rows,delta=self.prepare(edits,expected_generation);self._publish(rows,delta);return delta
    def refined(self,ks):
        q=self.q
        if q.kind=="cyclic":
            old=tuple(k*(q.size//q.q) for k in q.chars)
            new=cyclic_quotient(q.size,old+tuple(ks))
        else:new=ramified_quotient(q.chars+tuple(ks))
        if (self.p-1)%new.order:raise ValueError("refinement lacks root")
        if new.q==q.q:
            # Same partition but requested frequencies can change.
            return new,self._coarse
        children=[[] for _ in range(q.q)]
        for y in range(new.q):children[quotient_address(q,relative_address(new,y,0))].append(y)
        out=[0]*new.q
        for p,ys in enumerate(children):
            if len(ys)*q.q!=new.q:raise AssertionError("nonuniform refinement")
            for y in ys[:-1]:
                out[y]=sum(int(self._source[relative_address(new,y,z)]) for z in range(new.s))%self.p
            out[ys[-1]]=(self._coarse[p]-sum(out[y] for y in ys[:-1]))%self.p
        return new,out
    def refine(self,ks,expected_generation):
        if self.generation!=expected_generation:raise ValueError("stale generation")
        q,a=self.refined(ks)
        if q!=self.q:self.q=q;self._coarse=a;self.generation+=1
    def selected(self):return evaluate(self.q,self._coarse,self.p)
