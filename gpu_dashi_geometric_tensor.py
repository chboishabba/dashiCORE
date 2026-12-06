"""Constructor-relative tensor character codec, not cyclic C_(3^d).

x=j+9*b, k=f+9*h; tensor character phase is low(j,f)+high(b,h) mod3.
Keep only two low nine-bit masks and high rank per requested frequency.
Original Pack5/C9-rank input; no per-frequency full phase table.
"""
import numpy as np
from gpu_dashi_fourier_plan import NativePlan,Op,readonly,MAX_N
from gpu_dashi_c9_rank import pack_c9_rank,unpack_c9_rank
from gpu_dashi_rank20 import decode_table

def phase(j,k):
    v=0
    while k:
        v+=(j%3)*(k%3);j//=3;k//=3
    return v%3

def pack_geometric(x):
    a=np.asarray(x)
    if a.ndim!=1 or not len(a) or len(a)%9:
        raise ValueError("complete nine-trit fibres required")
    return pack_c9_rank(a.reshape(-1,9))

def compile_geometric(depth,indices,workspace_limit=256<<20):
    if not isinstance(depth,int) or not 2<=depth<=12:
        raise ValueError("admitted tensor depth 2..12")
    n=3**depth;blocks=n//9;words=(blocks+1)//2
    ks=tuple(indices)
    if not ks or any(not isinstance(k,(int,np.integer)) or not 0<=k<n for k in ks) or len(set(ks))!=len(ks):
        raise ValueError("distinct original frequencies required")
    if len(ks)>MAX_N or 12*max(words,2*len(ks))+2*(972+12*len(ks))>workspace_limit:
        raise ValueError("geometric payload budget")
    rows=[]
    for k in map(int,ks):
        f,h=k%9,k//9
        m0=sum(1<<j for j in range(9) if phase(j,f)==0)
        m1=sum(1<<j for j in range(9) if phase(j,f)==1)
        rows.extend((m0,m1,h))
    op=Op("geometric_eisenstein",2*len(ks),(words,blocks,len(ks),0),
          readonly(np.array(rows,dtype=np.uint32)),decode_table())
    return NativePlan(words,np.dtype("uint32"),False,(op,),"geometric-selected-tensor",output_n=2*len(ks),tensor_request=(depth,tuple(map(int,ks))))

def emulate_geometric(plan,x):
    op,=plan.ops
    words,blocks,k,_=op.params
    ranks=unpack_c9_rank(x,blocks)
    a=((ranks[:,None]//np.array([3**j for j in range(9)],dtype=np.uint32))%3).astype(np.int32)-1
    out=[]
    for m0,m1,h in op.table.reshape(-1,3):
        q=np.array([phase(b,int(h)) for b in range(blocks)],dtype=np.int32)
        m0,m1=int(m0),int(m1)
        l0=a[:,[j for j in range(9) if m0>>j&1]].sum(axis=1,dtype=np.int64)
        l1=a[:,[j for j in range(9) if m1>>j&1]].sum(axis=1,dtype=np.int64)
        l2=a.sum(axis=1,dtype=np.int64)-l0-l1
        c=np.array([sum(int(v[q==(r-j)%3].sum()) for j,v in enumerate((l0,l1,l2))) for r in range(3)])
        out.extend((c[0]-c[2],c[1]-c[2]))
    return np.array(out,dtype=np.int32).view(np.uint32)

def antipode(k,depth):
    if not 0<=k<3**depth:raise ValueError("frequency outside original chart")
    a=0;place=1
    for _ in range(depth):
        a+=((-k%3)%3)*place;k//=3;place*=3
    return a

def orbit_schedule(depth,indices):
    """For base-field/real input only: return representative list and restore map."""
    ks=tuple(indices);reps=[];where={};restore=[]
    for k in ks:
        neg=antipode(k,depth);rep=min(k,neg)
        if rep not in where:where[rep]=len(reps);reps.append(rep)
        restore.append((where[rep],k!=rep))
    return tuple(reps),tuple(restore)

def restore_pairs(words,restore):
    a=words.view(np.int32).reshape(-1,2).astype(np.int64)
    # conjugation: a+b*omega -> (a-b)-b*omega
    return np.array([(int(a[i,0]-a[i,1]),-int(a[i,1])) if flip else tuple(a[i])
                     for i,flip in restore],dtype=np.int32)
