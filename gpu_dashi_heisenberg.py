"""Resident Heisenberg Fourier lowering. Rust owns the bounded stage sequence.
Positive exponent forward, normalized negative inverse. No CPU fallback.
"""
import json, subprocess
import numpy as np
from gpu_dashi_fourier_plan import NativePlan, Op, phase_table, dispatch_groups

def rank_of(n):
    if type(n) is not int:raise ValueError("Heisenberg extent")
    for r in range(1,7):
        if n==3**(2*r+1):return r
    raise ValueError("Heisenberg extent")

def expected(r,inverse):
    if type(r) is not int or not 1<=r<=6 or type(inverse) is not bool:
        raise ValueError("Heisenberg rank/direction")
    d=3**r;n=3*d*d;i=int(inverse)
    p=[(n,1,0,i)]+[(n,3**(j+1),0,i) for j in range(r)]
    p += [(n,3*d*3**j,1,i) for j in range(r)]+[(n,d,2,i)]
    return tuple([(n,d,3,i)]+p[-2::-1] if inverse else p)

def fused_expected(r,inverse):
    p=expected(r,False);out=[];i=0
    while i<len(p)-1:
        n,stride,mode,_=p[i];count=1
        while count<4 and i+count<len(p)-1 and p[i+count][2]==mode:
            count+=1
        out.append((n,stride,mode+4,2*count+int(inverse)));i+=count
    out.append((p[0][0],3**r,3 if inverse else 2,int(inverse)))
    return tuple(reversed(out) if inverse else out)

def fused_geometry(params):
    n,m,mode,flags=params
    if type(flags) is not int or not 1<=flags//2<=4 or not 1<=m<=n:
        raise ValueError("Heisenberg fused word domain")
    R=3**(flags//2)
    B=min(m,243//R)
    if m%B or n%(m*R):
        raise ValueError("Heisenberg fused geometry")
    return R,B,n//(R*B)

def stage_geometry(params,out):
    if len(params)!=4 or any(type(x) is not int for x in params):
        raise ValueError("Heisenberg word ABI")
    n,stride,mode,inv=params;r=rank_of(n)
    legal=fused_expected(r,bool(inv&1)) if mode in (4,5) else expected(r,bool(inv))
    if out!=n or tuple(params) not in legal:
        raise ValueError("Heisenberg stage geometry")
    if mode in (4,5):fused_geometry(params)
    if mode not in (4,5) and inv not in (0,1):
        raise ValueError("Heisenberg stage geometry")
    return n

def validate_plan(p):
    has=any(op.kind=="heisenberg" for op in p.ops)
    if not has and p.algorithm!="heisenberg-369":return
    r=rank_of(p.n)
    if (not has or p.algorithm!="heisenberg-369" or p.result_n!=p.n or
        p.modulus is not None or p.tensor_request is not None or
        p.dtype not in (np.dtype("complex64"),np.dtype("complex128")) or
        tuple(op.params for op in p.ops) not in (expected(r,p.inverse),fused_expected(r,p.inverse))):
        raise ValueError("Heisenberg request/stage mismatch")
    for op in p.ops:
        if op.kind!="heisenberg":raise ValueError("Heisenberg unexpected stage")
        stage_geometry(op.params,op.n)

def compile_heisenberg(r,inverse,dtype,rust,workspace_limit=256<<20,*,fused=True):
    if type(fused) is not bool:raise ValueError("Heisenberg fusion mode")
    want=(fused_expected if fused else expected)(r,inverse);dtype=np.dtype(dtype)
    if dtype not in (np.dtype("complex64"),np.dtype("complex128")):
        raise ValueError("Heisenberg scalar precision")
    raw=json.loads(subprocess.run([str(rust),str(r),"inverse" if inverse else "forward"]+(["--fused"] if fused else []),
        check=True,capture_output=True,text=True,timeout=90).stdout)
    if any(not isinstance(row,list) or any(type(x) is not int for x in row) for row in raw):
        raise ValueError("Heisenberg native word ABI")
    rows=tuple(tuple(row) for row in raw)
    if rows!=want:raise ValueError("Heisenberg native schedule mismatch")
    n=want[0][0];roots=phase_table(3,-1 if inverse else 1,dtype)
    p=NativePlan(n,dtype,inverse,tuple(Op("heisenberg",n,row,roots) for row in rows),"heisenberg-369")
    validate_plan(p)
    if 3*n*dtype.itemsize+2*p.metadata_bytes>workspace_limit or any(dispatch_groups(op)>65535 for op in p.ops):
        raise ValueError("Heisenberg resident budget")
    return p
