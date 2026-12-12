"""Native FFT linear operator plan; no amplitude execution or CPU fallback.

Rust owns the CT schedule. Python composes native stage manifests for the
existing Vulkan binding. Host phase/kernel preparation is explicitly charged.
"""
from dataclasses import dataclass
from functools import lru_cache
import json
from pathlib import Path
import subprocess
import numpy as np

from gpu_dashi_fourier_word_admission import MAX_N,TILE as FUSED_TILE
ZERO=np.uint32(0xffffffff)

@dataclass(frozen=True)
class Op:
    kind: str
    n: int
    params: tuple
    table: np.ndarray
    phase: np.ndarray | None=None

@dataclass(frozen=True)
class NativePlan:
    n: int
    dtype: np.dtype
    inverse: bool
    ops: tuple
    algorithm: str
    modulus: int | None=None
    output_n: int | None=None
    tensor_request: tuple | None=None
    cache_geometry: object | None=None
    cache_indices: tuple | None=None
    @property
    def result_n(self):
        return self.n if self.output_n is None else self.output_n
    @property
    def capacity(self):
        return max([self.n,self.result_n]+[op.n for op in self.ops])
    @property
    def metadata_bytes(self):
        tables={id(a):a for op in self.ops for a in (op.table,op.phase) if a is not None}
        return sum(a.nbytes for a in tables.values())

def readonly(a):
    a=np.ascontiguousarray(a)
    # Immutable backing, not merely a writable owning array with its flag cleared.
    if a.dtype.hasobject:raise ValueError("numeric metadata required")
    return np.frombuffer(a.tobytes(),dtype=a.dtype).reshape(a.shape)

def rust_schedule(binary,n,inverse,radices=None):
    args=[str(binary),str(n),"inverse" if inverse else "forward"]
    if radices is not None:args.append(",".join(map(str,radices)))
    result=subprocess.run(args,
                          check=True,capture_output=True,text=True,timeout=90)
    return json.loads(result.stdout)

def smooth(n):
    if n<1:return False
    for p in (2,3,5,7,11,13):
        while n%p==0: n//=p
    return n==1

def phase_table(n,sign,dtype):
    k=np.arange(n,dtype=np.float64)
    return readonly(np.exp(sign*2j*np.pi*k/n).astype(dtype))

def validate_schedule(n,inverse,manifest):
    """Check the literal mixed-radix DFS chart, not merely a permutation."""
    if not isinstance(n,int) or not 1<=n<=MAX_N:raise ValueError("transform length")
    raw=np.asarray(manifest["gather"])
    if raw.shape!=(n,) or not np.issubdtype(raw.dtype,np.integer) or np.any(raw<0) or np.any(raw>=n):
        raise ValueError("invalid gather range")
    stages=tuple(tuple(s) for s in manifest["stages"])
    rem=np.arange(n,dtype=np.uint32);expected=np.zeros(n,dtype=np.uint32);span=1
    for stage in stages:
        if len(stage)!=4 or any(not isinstance(v,(int,np.integer)) for v in stage):
            raise ValueError("invalid stage word")
        nn,ss,r,norm=map(int,stage)
        if nn!=n or not 2<=r<=16 or ss!=span*r or n%ss or norm!=int(inverse and ss==n):
            raise ValueError("invalid stage chain")
        expected=expected*r+rem%r;rem//=r;span=ss
    if span!=n or not np.array_equal(raw,expected):
        raise ValueError("gather is not the original mixed-radix chart")
    return readonly(expected),stages

def ct(n,inverse,dtype,schedule):
    if n==1: return ()
    manifest=schedule(n,inverse)
    idx,stages=validate_schedule(n,inverse,manifest)
    roots=phase_table(n,1 if inverse else -1,dtype)
    idx=readonly(idx)
    ops=[]
    span=1
    for nn,ss,r,norm in stages:
        if nn!=n or not 2<=r<=16 or ss!=span*r or n%ss or norm!=int(inverse and ss==n):
            raise ValueError("invalid Rust stage")
        first=span==1
        span=ss
        kind="first" if first else ("butterfly" if r in (2,3,4) else "stage")
        ops.append(Op(kind,n,(nn,ss,r,norm),roots,idx if first else None))
    if span!=n: raise ValueError("incomplete Rust plan")
    return tuple(ops)

def affine(indices,phase,src_n,dtype):
    """One fused gather, phase, mask, scale, or zero-pad operation.
    No implicit quotient: repeated indices are explicit, as are zero rows.
    """
    idx=np.asarray(indices)
    if idx.ndim!=1 or not len(idx) or not np.issubdtype(idx.dtype,np.integer):
        raise ValueError("integer gather indices required")
    if any(int(i)!=int(ZERO) and not 0<=int(i)<src_n for i in idx):
        raise ValueError("index outside original carrier")
    p=np.asarray(phase,dtype=dtype)
    if p.shape!=idx.shape or not np.all(np.isfinite(p)):
        raise ValueError("invalid phase table")
    n=len(idx)
    return Op("affine",n,(n,),readonly(idx.astype(np.uint32)),readonly(p))

def optimize(ops,dtype):
    # For B(A(x)), compose gather index and corresponding diagonal factor.
    # FP lowering reassociates two products; tolerance/precision policy applies.
    out=[]
    for op in ops:
        if out and out[-1].kind=="affine" and op.kind=="affine":
            a=out.pop(); valid=op.table!=ZERO
            idx=np.full(op.n,ZERO,dtype=np.uint32); p=np.zeros(op.n,dtype=dtype)
            idx[valid]=a.table[op.table[valid]]
            p[valid]=a.phase[op.table[valid]]*op.phase[valid]
            out.append(Op("affine",op.n,(op.n,),readonly(idx),readonly(p)))
        else: out.append(op)
    return tuple(out)


def fused_span(op):
    n,span,packed,flags=op.params
    for i in range(flags&7):
        span*=1+((packed>>(4*i))&15)
    return span

def fuse_stages(ops, max_tile=FUSED_TILE):
    """Greedy locality partition; retain unfused oracle."""
    out=[]; i=0
    while i<len(ops):
        a=ops[i]
        if a.kind not in ("first","butterfly","stage"):
            out.append(a);i+=1;continue
        n,s,r,norm=a.params
        start=s//r
        end=s;packed=r-1;count=1;j=i+1
        while j<len(ops) and count<4 and not norm:
            b=ops[j]
            if b.kind not in ("butterfly","stage") or b.table is not a.table:
                break
            nn,ss,rr,normal=b.params
            if nn!=n or ss!=end*rr or ss>max_tile:
                break
            packed|=(rr-1)<<(4*count);count+=1;end=ss;norm=normal;j+=1
        if count>1 and end<=max_tile:
            flags=count | (256 if a.kind=="first" else 0) | (512 if norm else 0)
            out.append(Op("fused",n,(n,start,packed,flags),a.table,a.phase))
            i=j
        else:
            out.append(a);i+=1
    return tuple(out)


def tiled_geometry(op):
    n,m,packed,flags=op.params
    R=1
    for i in range(flags&7):
        R*=1+((packed>>(4*i))&15)
    if not 1<=R<=FUSED_TILE or m<1 or n%(m*R):
        raise ValueError("invalid tiled geometry")
    B=min(m,FUSED_TILE//R)
    return m,R,B,(n//(m*R))*((m+B-1)//B)

def dispatch_groups(op):
    if op.kind=="heisenberg":
        if op.params[2] in (4,5):
            from gpu_dashi_heisenberg import fused_geometry
            return fused_geometry(op.params)[2]
        return ((op.n if op.params[2]>=2 else op.n//3)+63)//64
    if op.kind in ("audio_project","audio_sparse_project","audio_delta_project"):return op.params[2]
    if op.kind=="carry_init_status":return (op.params[0]+2+63)//64
    if op.kind=="carry_block_status":return (op.params[0]+255)//256
    if op.kind in ("carry_scan_status","carry_summary_status","carry_emit_status","carry_emit_blocks_status"):return (op.params[0]+63)//64
    if op.kind in ("crt_shell_project","crt_shell_ntt"):return op.params[2]
    if op.kind=="crt_shell_finish":return (op.params[1]+63)//64
    if op.kind=="fibre_edit_both":return (op.params[1]+63)//64
    if op.kind in ("refine_tensor_project","refine_field_project"):return op.params[0]*op.params[3]
    if op.kind=="refine_finish":return (op.n+63)//64
    if op.kind=="extension_join":return (op.params[0]+63)//64
    if op.kind=="fibre_cached_consume":return op.params[1]
    if op.kind=="extension_project":return min(65535,op.params[0]*op.params[2]*max(1,op.params[3]))
    if op.kind in ("extension_consume","extension_product_consume"):return op.params[1]
    if op.kind=="fibre_edit":return (op.params[1]+63)//64
    if op.kind=="fibre_project":return op.params[1]*op.params[3]
    if op.kind=="fibre_join":return (op.params[0]+63)//64
    if op.kind=="fibre_consume":return op.params[1]
    if op.kind=="dual_crt_group":
        return (op.params[0]//2+63)//64
    if op.kind=="dual_crt_signed":
        return (op.params[0]+63)//64
    if op.kind=="ntt_dual":
        return (2 if op.params[3]&65536 else 4)*tiled_geometry(op)[3]
    if op.kind=="batch_tiled":
        return (op.n//op.params[0])*tiled_geometry(op)[3]
    if op.kind=="swar_phase":
        blocks,k,chunk,groups=op.params
        return ((k+3)//4)*groups
    if op.kind=="swar_phase_reduce":
        return op.params[0]
    if op.kind=="packed_tensor_first":
        return (op.params[0]+63)//64
    if op.kind=="c9_rank_bounded":
        return (op.params[0]+63)//64
    if op.kind=="ntt_two_forward":
        return 2*tiled_geometry(op)[3]
    if op.kind=="c9_rank":
        return (op.params[0]+63)//64
    if op.kind in ("packed_eisenstein","rank20_eisenstein","geometric_eisenstein","spectral_delta","spectral_successor"):
        return op.params[2]
    if op.kind in ("tiled","ntt_tiled","eisenstein_tiled"):
        return tiled_geometry(op)[3]
    if op.kind=="fused":
        return op.n//fused_span(op)
    count=op.n//op.params[2] if op.kind=="butterfly" else op.n
    return (count+63)//64

def fuse_global(ops):
    """Partition a CT chain into strided, dependency-closed local fibres.

    Lexicographic proxy: number of passes, padded shared work, then number
    of workgroups. No hardware optimality claim; preserve unfused control.
    """
    out=[];i=0
    while i<len(ops):
        a=ops[i]
        if a.kind not in ("first","stage","butterfly"):
            out.append(a);i+=1;continue
        j=i+1
        while j<len(ops) and ops[j].kind in ("stage","butterfly") and ops[j].table is a.table:
            j+=1
        chain=ops[i:j];d=len(chain)
        dp={d:((0,0,0),())}
        for h in range(d-1,-1,-1):
            a=chain[h];n,s,r,norm=a.params;m=s//r
            # Single original stage, always a valid alternative.
            tail,rest=dp[h+1]
            best=((1+tail[0],n+tail[1],dispatch_groups(a)+tail[2]),(a,)+rest)
            R=1;packed=0
            for q in range(h,min(h+4,d)):
                b=chain[q];nn,ss,rr,normal=b.params
                if nn!=n or ss!=m*R*rr: break
                R*=rr;packed|=(rr-1)<<(4*(q-h))
                if R>FUSED_TILE:break
                count=q-h+1
                if count<2:continue
                flags=count|(256 if a.kind=="first" else 0)|(512 if normal else 0)
                candidate=Op("tiled",n,(n,m,packed,flags),a.table,a.phase)
                _,_,B,groups=tiled_geometry(candidate)
                tail,rest=dp[q+1]
                score=(1+tail[0],groups*B*R*count+tail[1],groups+tail[2])
                if score<best[0]:best=(score,(candidate,)+rest)
                if normal:break
            dp[h]=best
        out.extend(dp[0][1]);i=j
    return tuple(out)


def pack_rank16(indices):
    """Two lossless unsigned numeric rank addresses per u32; no shaderInt16."""
    a=np.asarray(indices)
    if a.ndim!=1 or not np.issubdtype(a.dtype,np.integer) or np.any(a<0) or np.any(a>65535):
        raise ValueError("rank outside 16-bit carrier")
    x=np.zeros(2*((len(a)+1)//2),dtype=np.uint32);x[:len(a)]=a
    return readonly(x[::2]|(x[1::2]<<np.uint32(16)))

def unpack_rank16(words,n):
    i=np.arange(n,dtype=np.uint32)
    return (words[i//2]>>((i&1)*16))&np.uint32(65535)

def pack_initial_gathers(ops):
    out=[]
    for op in ops:
        if op.n<=65536 and op.kind in ("fused","tiled") and op.params[3]&256:
            n,m,r,f=op.params
            out.append(Op(op.kind,op.n,(n,m,r,f|1024),op.table,pack_rank16(op.phase)))
        elif op.n<=65536 and op.kind=="first":
            n,s,r,f=op.params
            out.append(Op(op.kind,op.n,(n,s,r,f|2),op.table,pack_rank16(op.phase)))
        else:out.append(op)
    return tuple(out)

def _prime(n):
    from math import isqrt
    return n>=2 and all(n%d for d in range(2,isqrt(n)+1))

def _generator(p):
    from math import isqrt
    n=p-1;m=n;f=[];d=2
    while d*d<=m:
        if m%d==0:
            f.append(d)
            while m%d==0:m//=d
        d+=1
    if m>1:f.append(m)
    return next(g for g in range(2,p) if all(pow(g,n//q,p)!=1 for q in f))

def _as_tiled(ops):
    out=[]
    for op in fuse_global(ops):
        if op.kind=="tiled":out.append(op)
        else:
            n,s,r,norm=op.params
            out.append(Op("tiled",n,(n,s//r,r-1,1|(256 if op.kind=="first" else 0)|(512 if norm else 0)),op.table,op.phase))
    return out

def _rader(n,inverse,dtype,schedule,kernel_fft):
    from dataclasses import replace
    L=n-1;g=_generator(n)
    # Rader (classical) reversed generator input and positive generator output.
    orbit=np.array([pow(g,j,n) for j in range(L)],dtype=np.uint32)
    rev=orbit[(-np.arange(L))%L]
    sign=1 if inverse else -1
    b=np.exp(sign*2j*np.pi*orbit.astype(np.float64)/n).astype(dtype)
    kernel=readonly(np.asarray(kernel_fft(b) if kernel_fft is not None else np.fft.fft(b),dtype=dtype))
    f=_as_tiled(ct(L,False,dtype,schedule));iv=_as_tiled(ct(L,True,dtype,schedule))
    for i,op in enumerate(f):
        a,m,r,flags=op.params
        f[i]=replace(op,n=n,params=(a,m,r,flags|2048|(8192 if i==0 else 0)),
                     phase=readonly(rev[op.phase]) if i==0 else op.phase)
    for i,op in enumerate(iv):
        a,m,r,flags=op.params
        iv[i]=replace(op,n=n,params=(a,m,r,flags|2048|(4096 if i==0 else 0)),
                      table=readonly(np.concatenate((op.table,kernel))) if i==0 else op.table)
    idx=np.empty(n,dtype=np.uint32);idx[0]=L;idx[orbit]=np.arange(L,dtype=np.uint32)
    scale=np.full(n,1/n if inverse else 1,dtype=dtype)
    return tuple(f+iv+[affine(idx,scale,n,dtype)])

def prepare_native_plan(handles,n,inverse,dtype,schedule,workspace_limit=256<<20,**kw):
    """Actual native fixed chirp/Rader kernel preparation, charged setup."""
    from gpu_dashi_fourier_resident import ResidentFourier
    def kernel_fft(b):
        q=compile_plan(len(b),False,b.dtype,schedule,workspace_limit,prime_algorithm="bluestein")
        if not smooth(len(b)):raise ValueError("setup kernel requires smooth length")
        r=ResidentFourier(handles,q);y,_=r.run_io(np.ascontiguousarray(b));r.close()
        return y
    return compile_plan(n,inverse,dtype,schedule,workspace_limit,kernel_fft=kernel_fft,**kw)

def compile_plan(n,inverse,dtype,schedule,workspace_limit=256<<20,*,fuse=True,global_fusion=True,packed_gather=True,kernel_fft=None,prime_algorithm="auto"):
    dtype=np.dtype(dtype)
    if dtype not in (np.dtype("complex64"),np.dtype("complex128")) or not 1<=n<=MAX_N:
        raise ValueError("unsupported length or precision")
    if 3*n*dtype.itemsize>workspace_limit:
        raise ValueError("native workspace budget exceeded")
    if prime_algorithm not in ("auto","bluestein","rader"):raise ValueError("prime algorithm")
    eligible=n>16 and _prime(n) and smooth(n-1)
    if prime_algorithm=="rader" and not eligible:raise ValueError("Rader requires smooth prime-minus-one")
    if smooth(n):
        ops=ct(n,inverse,dtype,schedule); algorithm="mixed-radix"
    elif eligible and prime_algorithm!="bluestein" and fuse and global_fusion:
        ops=_rader(n,inverse,dtype,schedule,kernel_fft);algorithm="rader"
    else:
        if prime_algorithm=="rader":raise ValueError("Rader requires global tiled execution")
        # Arbitrary unsupported factors: linear chirp convolution, zero padded.
        L=1<<(2*n-2).bit_length()
        if L>MAX_N: raise ValueError("Bluestein workspace length exceeds native bound")
        if 3*L*dtype.itemsize>workspace_limit:
            raise ValueError("Bluestein workspace budget exceeded")
        sign=1 if inverse else -1
        # Exact exponent reduction before numerical phase lowering.
        k=np.arange(n,dtype=np.int64)
        w=np.exp(sign*1j*np.pi*((k*k)%(2*n))/n).astype(dtype)
        b=np.zeros(L,dtype=np.complex128)
        b[:n]=np.conj(w.astype(np.complex128))
        b[L-n+1:]=np.conj(w[1:][::-1].astype(np.complex128))
        # Setup only: fixed kernel spectrum, independently cached with this plan.
        # Runtime input never goes through NumPy FFT. Setup cost must be reported.
        kernel=np.asarray(kernel_fft(b.astype(dtype)) if kernel_fft is not None else np.fft.fft(b),dtype=dtype)
        idx=np.full(L,ZERO,dtype=np.uint32);idx[:n]=np.arange(n,dtype=np.uint32)
        pad=np.zeros(L,dtype=dtype);pad[:n]=w
        ops=(affine(idx,pad,n,dtype),)+ct(L,False,dtype,schedule)+(
            affine(np.arange(L),kernel,L,dtype),)+ct(L,True,dtype,schedule)+(
            affine(np.arange(n),w/n if inverse else w,L,dtype),)
        algorithm="bluestein"
    ops=optimize(ops,dtype)
    if fuse: ops=fuse_global(ops) if global_fusion else fuse_stages(ops)
    if packed_gather: ops=pack_initial_gathers(ops)
    p=NativePlan(n,dtype,inverse,ops,algorithm)
    # Two device amplitude buffers, host IO staging, immutable tables and setup staging.
    # Explicit allocation admission, excludes driver overhead/allocator granularity.
    if 3*p.capacity*dtype.itemsize+2*p.metadata_bytes>workspace_limit:
        raise ValueError("native workspace budget exceeded")
    return p

def structured_plan(n,dtype,operators,workspace_limit=256<<20):
    dtype=np.dtype(dtype)
    if not 1<=n<=MAX_N or dtype not in (np.dtype("complex64"),np.dtype("complex128")):
        raise ValueError("invalid structured carrier")
    ops=[]; size=n
    for idx,phase in operators:
        op=affine(idx,phase,size,dtype)
        if op.n>MAX_N: raise ValueError("native output limit")
        ops.append(op);size=op.n
    if size!=n: raise ValueError("public plan requires same final shape")
    p=NativePlan(n,dtype,False,optimize(ops,dtype),"structured")
    if 3*p.capacity*dtype.itemsize+2*p.metadata_bytes>workspace_limit:
        raise ValueError("native workspace budget exceeded")
    return p
