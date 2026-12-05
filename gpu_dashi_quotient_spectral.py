"""Selected exact NTT and convolution spectra on a common character quotient.

Pushing each operand to G/H^perp is an algebra homomorphism for cyclic
convolution. Output is the requested original character order, never a
claim to recover the full product from a proper quotient.
"""
from dataclasses import dataclass,replace
import numpy as np
from gpu_dashi_fourier_plan import NativePlan,Op,readonly,smooth,tiled_geometry
from gpu_dashi_ntt import check_field,compile_ntt,emulate
from gpu_dashi_extension_fibre import extension_consumer,aggregate,evaluate,validate_quotient
from gpu_dashi_products import budget,flags

@dataclass(frozen=True)
class Cut:
    original_size:int
    quotient_size:int
    requested:int
    operands:int
    mode:str
    direct_products:int
    dense_products_bound:int

def compile_quotient_spectral(q,p,schedule=None,workspace_limit=256<<20,*,product=False,mode="auto",chunk=256):
    validate_quotient(q);check_field(p)
    if mode not in ("auto","direct","dense") or not isinstance(chunk,int) or not 64<=chunk<=4096 or chunk%64:
        raise ValueError("quotient mode/chunk")
    Q,S,K=q.q,q.s,len(q.chars);C=2 if product else 1
    if Q<1 or S<1 or Q*S!=q.size or not 1<=K<=65535 or (p-1)%q.order:
        raise ValueError("quotient/field")
    if 12*C*q.size>workspace_limit:raise ValueError("input workspace")
    ops=[];parts=(S+chunk-1)//chunk
    if q.kind!="cyclic" or S!=1:
        layout=[p,chunk,int(q.kind=="cyclic"),S]
        if q.kind!="cyclic":layout.extend(q.lattice)
        ops.append(Op("extension_project",C*Q*parts,(Q,S,parts,C),readonly(np.array(layout,dtype=np.uint32))))
        if parts>1:
            ops.append(Op("extension_join",C*Q,(C*Q,parts,p,0),readonly(np.array([0],dtype=np.uint32))))
    direct=C*K*Q+2*K*(C==2)
    dense=None;cost=0
    if mode!="direct" and schedule is not None and q.kind=="cyclic" and Q>1 and smooth(Q) and (p-1)%Q==0:
        fw=compile_ntt(Q,p,False,schedule,workspace_limit)
        for op in fw.ops:
            _,m,packed,f=op.params
            for h in range(f&7):
                r=1+((packed>>(4*h))&15)
                cost+=C*Q*({2:1,3:3,4:4}.get(r,r*r))//r
        cost+=2*K*(C==2)+C*Q # first Montgomery encode
        if C==2:
            meta=readonly(np.concatenate((fw.ops[0].phase,np.array([Q,Q],dtype=np.uint32))))
            dense=[flags(op,clear=512,phase=meta,kind="ntt_two_forward",n=2*Q) for op in fw.ops]
        else:dense=list(fw.ops)
        t=readonly(np.array([p,-pow(p,-1,1<<32)%(1<<32),*q.chars],dtype=np.uint32))
        dense.append(Op("ntt_spectral_cut",K,(Q,K,C,0),t))
        try:
            candidate=budget(NativePlan(C*q.size,np.dtype("uint32"),False,tuple(ops+dense),
                                      "quotient-spectral-dense",p,K),workspace_limit)
        except ValueError:
            if mode=="dense":raise
            dense=None
    if mode=="dense" and dense is None:raise ValueError("dense cyclic quotient unavailable")
    if dense is not None and (mode=="dense" or cost<direct):
        return candidate,Cut(q.size,Q,K,C,"dense",direct,cost)
    op=extension_consumer(q,p)
    if C==2:op=replace(op,kind="extension_product_consume",params=(Q,K,1,(1<<64)%p))
    out=budget(NativePlan(C*q.size,np.dtype("uint32"),False,tuple(ops+[op]),
                          "quotient-spectral-direct",p,K),workspace_limit)
    return out,Cut(q.size,Q,K,C,"direct",direct,cost)

def emulate_quotient_spectral(plan,q,x,schedule=None):
    """Independent direct projection plus original NTT composition."""
    p=plan.modulus;C=plan.n//q.size
    if len(x)!=plan.n or any(not 0<=int(v)<p for v in x):raise ValueError("canonical input")
    a=[aggregate(q,x[o*q.size:(o+1)*q.size],p) for o in range(C)]
    if plan.algorithm=="quotient-spectral-dense":
        if schedule is None:raise ValueError("schedule required")
        z=[emulate(compile_ntt(q.q,p,False,schedule),v)[list(q.chars)] for v in a]
    else:z=[evaluate(q,v,p) for v in a]
    if C==1:return z[0]
    return np.fromiter((int(u)*int(v)%p for u,v in zip(*z)),dtype=np.uint32,count=len(q.chars))
