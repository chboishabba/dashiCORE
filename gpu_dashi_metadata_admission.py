"""Content admission at original integer geometry boundaries.

These checks protect address constructors and exact field tables, not
arbitrary semantic equality of a user-forged NativePlan. Work is charged
to setup, and repeated immutable tables are checked once per build.
"""
import numpy as np
from gpu_dashi_descriptor_admission import need
from gpu_dashi_fourier_word_admission import root_receipt

def mask_pair(s,p,bits):
    need(0<=p<=s<(1<<bits) and p&s==p,"signed digit masks")

def low_pair(a,b):
    need(0<=a<512 and 0<=b<512 and not a&b,"phase class masks")


def tensor_character_rows(op):
    """Recover canonical tensor frequency addresses from packed constructors.

    This checks the literal C3 character, not just disjoint mask shape.
    It does not authenticate which frequencies an external caller requested.
    """
    from gpu_dashi_geometric_tensor import phase
    kind=op.kind
    a,b,c,d=map(int,op.params)
    blocks=b if kind=="geometric_eisenstein" else a
    need(1<=blocks<=3**10,"tensor high carrier")
    extent=blocks;depth=0
    while extent%3==0:
        extent//=3;depth+=1
    need(extent==1,"tensor high carrier must be a power of three")
    low={tuple(sum(1<<j for j in range(9) if phase(j,f)==r)
               for r in (0,1)):f for f in range(9)}
    t=op.table
    if kind=="packed_tensor_first":
        need(len(t)==18,"dense low character extent")
        for f,(x,y) in enumerate(t.reshape(-1,2)):
            need(low.get((int(x),int(y)))==f,"dense low character order")
        return
    width=4 if kind=="swar_phase" else 3
    count=b if kind=="swar_phase" else c
    need(0<count<=9*blocks and len(t)==width*count,"tensor character row extent")
    seen=set(); ordered=[]
    for row in t.reshape(-1,width):
        x,y=map(int,row[:2]);f=low.get((x,y))
        need(f is not None,"noncharacter low phase masks")
        if kind=="swar_phase":
            support,positive=map(int,row[2:])
            mask_pair(support,positive,depth)
            h=sum((1 if positive>>i&1 else 2)*3**i
                  for i in range(depth) if support>>i&1)
        else:
            h=int(row[2])
            need(0<=h<blocks,"high character outside tensor depth")
        k=f+9*h
        need(k not in seen,"duplicate tensor character")
        seen.add(k);ordered.append(k)
    return tuple(ordered)

def check_tensor_request(plan):
    """Bind the ordered selected-character contract to actual dispatch metadata."""
    selected=plan.algorithm in ("geometric-selected-tensor","swar-phase-pipeline","spectral-delta","resident-successor","coarse-fine-mask","rank20-selected-tensor","packed-selected-tensor")
    if not selected and plan.tensor_request is None:return
    need(selected and plan.tensor_request is not None,"missing or misplaced tensor request")
    depth,ks=plan.tensor_request
    need(type(depth) is int and (0 if plan.algorithm in ("rank20-selected-tensor","packed-selected-tensor") else 1 if plan.algorithm=="spectral-delta" else 2)<=depth<=12 and isinstance(ks,tuple) and bool(ks),"tensor request layout")
    need(all(type(k) is int and 0<=k<3**depth for k in ks),"tensor request frequency")
    need(len(set(ks))==len(ks),"duplicate tensor request")
    need(plan.dtype==np.dtype("uint32") and not plan.inverse and plan.modulus is None,"tensor request scalar contract")
    if plan.algorithm in ("rank20-selected-tensor","packed-selected-tensor"):
        from gpu_dashi_rank20 import compile_rank20_tensor
        from gpu_dashi_packed_tensor import compile_packed_tensor
        packed=plan.algorithm=="packed-selected-tensor"
        n=3**depth;w=(n+(31 if packed else 19))//(32 if packed else 20)
        need(len(plan.ops)==1 and plan.n==w*(2 if packed else 1) and plan.result_n==2*len(ks),"packed request extent")
        op=plan.ops[0]
        need(op.kind==("packed_eisenstein" if packed else "rank20_eisenstein") and
             op.params==(w,n,len(ks),0) and op.n==2*len(ks),"packed request producer")
        width=w*(2 if packed else 1)
        need(op.table.shape==(width*len(ks),),"packed request table extent")
        compile_row=compile_packed_tensor if packed else compile_rank20_tensor
        # Check one row at a time; never duplicate the whole character atlas.
        for i,k in enumerate(ks):
            want=compile_row(depth,(k,)).ops[0]
            need(np.array_equal(op.table[i*width:(i+1)*width],want.table),"packed ordered character mismatch")
        return
    if plan.algorithm in ("spectral-delta","resident-successor"):
        need(len(plan.ops)==1,"spectral update producer count")
        op=plan.ops[0];successor=plan.algorithm=="resident-successor"
        need(op.kind==("spectral_successor" if successor else "spectral_delta"),"spectral update producer")
        a,b,c,d=map(int,op.params)
        need(a==3**depth and c==len(ks) and 0<=b<=a and d==0,"spectral update geometry")
        need(op.n==plan.result_n==2*c and plan.n==2*c+b+(3 if successor else 0),"spectral update extent")
        need(tuple(map(int,op.table))==ks,"ordered spectral update request mismatch")
        return
    need(plan.n==(3**(depth-2)+1)//2 and plan.result_n==2*len(ks),"tensor request extent")
    need(bool(plan.ops),"missing tensor producer")
    first=plan.ops[0];blocks=3**(depth-2);k=len(ks)
    if plan.algorithm=="coarse-fine-mask":
        # Reuse the original RREF, low-character and ordered consumer
        # constructors. Their metadata is compact, not a source atlas.
        from gpu_dashi_fibre_mask import compile_fibre
        need(first.kind=="fibre_project" and len(first.table)>=5,"coarse-fine producer")
        chunk=int(first.table[4])
        expected,_=compile_fibre(depth,ks,workspace_limit=max(256<<20,12*plan.capacity+2*plan.metadata_bytes),chunk=chunk)
        need(len(plan.ops)==len(expected.ops),"coarse-fine stage count")
        for actual,want in zip(plan.ops,expected.ops):
            need((actual.kind,actual.n,actual.params)==(want.kind,want.n,want.params),"coarse-fine stage chart")
            need(np.array_equal(actual.table,want.table) and np.array_equal(actual.phase,want.phase),"coarse-fine ordered character chart")
        return
    if plan.algorithm=="geometric-selected-tensor":
        need(len(plan.ops)==1 and first.kind=="geometric_eisenstein" and first.params==(plan.n,blocks,k,0) and first.n==2*k,"geometric request producer")
    else:
        need(first.kind=="swar_phase" and len(first.params)==4,"SWAR request producer")
        a,b,chunk,groups=first.params
        need(a==blocks and b==k and 64<=chunk<=4096 and chunk%64==0 and groups==(plan.n+chunk-1)//chunk and first.n==2*k*groups,"SWAR request extent")
        need(len(plan.ops)==(1 if groups==1 else 2),"SWAR request reduction count")
        if groups>1:
            last=plan.ops[1]
            need(last.kind=="swar_phase_reduce" and last.params==(k,groups,0,0) and last.n==2*k,"SWAR request reduction order")
    need(tensor_character_rows(first)==ks,"ordered tensor request mismatch")

def check_metadata(op,seen):
    from gpu_dashi_ntt import check_field
    from gpu_dashi_rank20 import decode_table
    k=op.kind;t=op.table;m=op.phase if op.phase is not None else t
    a,b,c,d=map(int,op.params)
    def once(key,fn):
        if key not in seen:
            fn();seen.add(key)
    def lut(v):
        once(("lut",id(v)),lambda:need(np.array_equal(v,decode_table()),"Pack5 decode table"))
    def field(p,ni=None,r2=None):
        g=check_field(p)
        if ni is not None:need(ni==-pow(p,-1,1<<32)%(1<<32),"Montgomery negative inverse")
        if r2 is not None:need(r2==(1<<64)%p,"Montgomery encode constant")
        return g
    def root_table(v,off,n,p,ni,iv):
        def test():
            g=field(p,ni)
            z,_,R=root_receipt(p,g,n,iv)
            x=v[off:off+n].astype(np.uint64)
            need(len(x)==n and int(x[0])==R and np.all(x<p),"Montgomery root table")
            need(np.all((x[:-1]*np.uint64(z))%np.uint64(p)==x[1:]),"root table recurrence")
        once(("roots",id(v),off,n,p,ni,iv),test)
    if k in ("ntt_tiled","ntt_two_forward","ntt_dual"):
        lanes=2 if k=="ntt_dual" else 1
        for j in range(lanes):
            p,ni,r2,scale=map(int,m[4*j:4*j+4])
            field(p,ni,r2)
            need(scale in (1,pow(a,-1,p)),"NTT normalization")
            root_table(t,j*a,a,p,ni,scale!=1)
        if d&256:
            off=4*lanes
            once(("permutation",id(m),off,a),lambda:need(
                np.array_equal(np.sort(m[off:off+a]),np.arange(a,dtype=np.uint32)),"NTT gather not a permutation"))
        if k=="ntt_tiled" and d&256 and d&4096:
            need(np.all(m[4+a:4+2*a]<int(m[0])),"fixed spectrum residue")
        if k=="ntt_tiled" and d&32768:
            need(np.all(m[4+2*a:4+2*a+op.n]<int(m[0])),"image kernel residue")
        return True
    if k in ("spectral_delta","spectral_successor"):
        need(a in tuple(3**j for j in range(2 if k=="spectral_successor" else 1,13)) and 0<=b<=a and 0<c<=min(a,65535) and d==0,"spectral update geometry")
        need(t.dtype==np.dtype("uint32") and t.shape==(c,) and np.all(t<a) and len(np.unique(t))==c,"spectral update character addresses")
        need(op.n==2*c,"spectral update output")
        return True
    if k=="ntt_fold":
        field(b)
        need(a>0 and c>=2*a-1 and d==0,"linear-to-cyclic fold extent")
        return True
    if k=="ntt_spectral_cut":
        p,ni=map(int,t[:2]);field(p,ni)
        need(c in (1,2) and d==0,"selected NTT product layout")
        return True
    if k in ("dual_crt_signed","dual_crt_group"):
        p0,p1=998244353,1004535809
        field(p0);field(p1,int(t[0]))
        R=1<<32;M=p0*p1
        need(int(t[1])==pow(p0,-1,p1)*(R%p1)%p1,"CRT inverse coefficient")
        bound=c+(d<<32)
        need(0<b<=a and 2*bound<M,"CRT unique lift bound")
        if k=="dual_crt_signed":
            need(int(t[2])+(int(t[3])<<32)==M and
                 int(t[4])+(int(t[5])<<32)==M//2,"centered CRT modulus")
        else:
            need(a%2==0,"grouped CRT pair extent")
        return True
    if k in ("carry_init_status","carry_block_status","carry_scan_status",
             "carry_summary_status","carry_emit_status","carry_emit_blocks_status"):
        need(a>0 and c==0 and d==0,"carry push layout")
        if k in ("carry_scan_status","carry_summary_status"):
            need(0<b<a and b&(b-1)==0,"carry scan power-of-two stride")
        elif k=="carry_emit_blocks_status":
            need(b==(a+255)//256,"carry block summary count")
        else:need(b==0,"reserved carry word")
        return True
    if k in ("fibre_join","swar_phase_reduce","extension_join"):
        need(a>0 and b>1 and d==0 and a*b<1<<31,"partial reduction extent")
        if k=="extension_join":
            field(c)
            need(op.n==a,"extension reduction output")
        else:
            need(c==0 and op.n==2*a,"signed pair reduction output")
        return True
    if k=="c9_crt":
        p,ni=map(int,m[:2]);field(p,ni)
        need((a,b,c,d)==(9,0,0,0) and len(m)==11 and np.all(m[2:]<p),"C9 fixed kernel layout")
        return True
    if k=="refine_finish":
        need(a>0 and b>0 and c==(1 if d else 9),"refinement lane contract")
        if d:field(d)
        return True
    if k in ("fibre_edit","fibre_edit_both"):
        need(a>0 and b>0 and (d>0 if k=="fibre_edit_both" else d==0),"sparse edit layout")
        if c:field(c)
        return True
    if k in ("extension_project","refine_field_project"):
        p,chunk,cyclic,S=map(int,t[:4]);field(p)
        Q=a if k=="extension_project" else b
        need(cyclic in (0,1),"extension carrier flag")
        if k=="refine_field_project":
            need(len(np.unique(t[7:7+a]))==a,"duplicate field refinement slot")
        if not cyclic:
            u,v,w=map(int,t[4:7])
            need(u>0 and w>0 and 81%u==0 and 243%w==0 and 0<=v<u and
                 ((243//w)*v)%u==0 and Q==u*w and Q*S==19683,"Smith lattice address geometry")
        return True
    if k in ("extension_consume","extension_product_consume"):
        p,ni,n,cyclic,base=map(int,m[:5]);field(p,ni)
        root_table(t,0,n,p,ni,False)
        if cyclic:
            need(base==1 and n==a and np.all(m[5:5+b]<n),"cyclic character metadata")
        else:
            need(base>0 and 81%base==0 and a%base==0 and 243%(a//base)==0 and 243%n==0,"Smith character chart")
            scale=243//n
            for u,v in m[5:5+2*b].reshape(-1,2):
                need(int(u)<81 and int(v)<243 and (3*int(u))%scale==0 and int(v)%scale==0,"Smith exponent scaling")
        return True
    if k in ("fibre_project","refine_tensor_project"):
        lut(m)
        r,f,L,_,chunk=map(int,t[:5]);off=5+f
        free=list(map(int,t[5:off]));pivot=list(map(int,t[off:off+3*r:3]))
        need(sorted(free+pivot)==[3**j for j in range(r+f)] and
             free==sorted(free) and pivot==sorted(pivot),"tensor positional weights")
        for j in range(r):
            mask_pair(*map(int,t[off+3*j+1:off+3*j+3]),f)
        if k=="fibre_project":
            for x,y in t[off+3*r:off+3*r+2*L].reshape(-1,2):low_pair(int(x),int(y))
        else:
            slots=t[off+3*r:off+3*r+a]
            need(len(np.unique(slots))==a,"duplicate refinement projection slot")
        return True
    if k in ("fibre_consume","fibre_cached_consume","swar_phase","geometric_eisenstein","packed_tensor_first"):
        lut(m)
        if k in ("swar_phase","geometric_eisenstein","packed_tensor_first"):
            tensor_character_rows(op)
        if k=="fibre_consume":
            for _,s,p in t[:3*b].reshape(-1,3):mask_pair(int(s),int(p),10)
        elif k=="fibre_cached_consume" or k=="swar_phase":
            for x,y,s,p in t[:4*b].reshape(-1,4):
                low_pair(int(x),int(y));mask_pair(int(s),int(p),10)
        elif k=="geometric_eisenstein":
            for x,y,h in t[:3*c].reshape(-1,3):
                low_pair(int(x),int(y));need(int(h)<59049,"high rank")
        else:
            for x,y in t[:18].reshape(-1,2):low_pair(int(x),int(y))
            field(b)
        return True
    if k in ("c9_rank","c9_rank_bounded"):
        lut(t)
        for s,p in m[:18].reshape(-1,2):mask_pair(int(s),int(p),9)
        return True
    if k=="packed_eisenstein":
        need(b in tuple(3**j for j in range(13)) and a==(b+31)//32 and
             0<c<=min(b,65535) and d==0 and len(t)==2*a*c,"packed character geometry")
        rows=t.reshape(c,a,2)
        need(not np.any(rows[:,:,0]&rows[:,:,1]),"overlapping phase classes")
        if b%32:need(not np.any(rows[:,-1,:]>>np.uint32(b%32)),"packed phase tail")
        return True
    if k=="rank20_eisenstein":
        lut(m)
        once(("rank20",id(t)),lambda:need(all(np.all(((t>>s)&255)<=242) for s in (0,8,16,24)),"Pack20 phase byte"))
        return True
    if k in ("crt_shell_project","crt_shell_ntt","crt_shell_finish","crt_shell_restore"):
        from gpu_dashi_native_recursive_product import shells
        R=1<<32
        if k=="crt_shell_project":
            field(d);jobs,_,_=shells(a)
            need(len(jobs)>1 and b==(a+1)//2 and c==min(2*b,65535),"CRT projection carrier")
        elif k=="crt_shell_ntt":
            p,ni,r2,n=map(int,m[:4]);field(p,ni,r2)
            jobs,F,I=shells(n)
            need(b==len(jobs) and d in (0,1) and op.n==(I if d else F),"CRT shell job carrier")
            for i,job in enumerate(jobs):
                end,g,L,mm,packed,flags,ro,go,fo,io,shell,C,scale=map(int,m[a+13*i:a+13*(i+1)])
                need((L,fo,io,shell,C)==(job.length,job.forward,job.inverse,job.m,job.components),"CRT shell identity")
                need(scale==(pow(L,-1,p) if d else 1),"CRT shell normalization")
                if flags&1024:
                    need(flags==1024,"CRT idle flag")
                    continue
                need(flags&~(7|256|512|131072)==0 and (d or not flags&512),"CRT shell flags")
                root_table(t,ro,L,p,ni,bool(d))
                need(go+L<=a and np.array_equal(np.sort(m[go:go+L]),np.arange(L,dtype=np.uint32)),"CRT shell gather permutation")
        elif k=="crt_shell_finish":
            p=int(t[0]);field(p);jobs,_,_=shells(a)
            need(b==(a+1)//2 and c==len(jobs) and d==0,"CRT shell finish carrier")
            need(tuple(map(int,t[1:]))==tuple(v for j in jobs for v in (j.m,j.length,j.inverse)),"CRT shell finish chart")
        else:
            p,ni,scale=map(int,t[:3]);field(p,ni);jobs,_,_=shells(a)
            need(b==c==d==0 and len(jobs)>1 and scale==pow(3,-1,p)*(R%p)%p,"CRT shell restore scale")
        return True
    if k=="eisenstein_tiled":
        p,ni,scale=map(int,m[:3]);field(p,ni);need(0<scale<p,"Eisenstein scale")
        return True
    return False

def check_fp_metadata(op,dtype,seen):
    """Check actual complex shader ABI and original phase/gather charts.

    Fixed-kernel spectral values are finite setup payloads; this does not
    independently prove the kernel transform or physical FP arithmetic.
    """
    from gpu_dashi_fourier_plan import phase_table,unpack_rank16
    dtype=np.dtype(dtype)
    need(dtype in (np.dtype("complex64"),np.dtype("complex128")),"complex precision")
    k=op.kind;t=op.table;m=op.phase
    def array(v,dt):
        need(isinstance(v,np.ndarray) and v.ndim==1 and v.dtype==dt and
             v.flags.c_contiguous and not v.flags.writeable,"metadata array ABI")
    def finite(v):
        key=("fp-finite",id(v))
        if key not in seen:
            need(np.all(np.isfinite(v)),"nonfinite complex metadata");seen.add(key)
    def roots(n):
        array(t,dtype);finite(t)
        key=("fp-roots",id(t),n)
        if key not in seen:
            need(len(t)>=n and (np.array_equal(t[:n],phase_table(n,-1,dtype)) or
                 np.array_equal(t[:n],phase_table(n,1,dtype))),"original complex root chart")
            seen.add(key)
    def gather(n,packed,side):
        array(m,np.dtype("uint32"))
        idx=unpack_rank16(m,n) if packed else m[:n]
        need(len(idx)==n and np.array_equal(np.sort(idx),np.arange(side,n+side,dtype=np.uint32)),
             "complex gather permutation")
        if packed and n%2:need(int(m[-1])>>16==0,"packed gather tail")
    if k in ("affine","gather"):
        array(t,np.dtype("uint32"))
        need(len(op.params)==1 and len(t)==op.n,"complex gather extent")
        if k=="affine":
            array(m,dtype);finite(m);need(len(m)==op.n,"affine phase extent")
        return True
    a,b,c,d=map(int,op.params)
    if k=="heisenberg":
        from gpu_dashi_heisenberg import stage_geometry
        stage_geometry(tuple(op.params),op.n);array(t,dtype);finite(t)
        need(m is None and np.array_equal(t,phase_table(3,-1 if d&1 else 1,dtype)),"Heisenberg root direction")
        return True
    if k=="audio_magnitude":
        array(t,dtype);finite(t)
        want=phase_table(2*a,-1,dtype)[:b].copy();want[0]=1;want[-1]=-1
        need(b==a+1 and np.array_equal(t,want),"audio real phase chart")
        return True
    if k in ("audio_sparse_project","audio_delta_project"):
        array(t,dtype);finite(t);array(m,np.dtype("uint32"))
        need(len(t)==d and len(m)==c+1+d and c==(b+2)//2,"audio sparse metadata")
        offsets=list(map(int,m[:c+1]))
        for pair,(lo,hi) in enumerate(zip(offsets,offsets[1:])):
            for j,v in enumerate((t[lo:hi].real,t[lo:hi].imag)):
                need(np.all(v>=0),"negative sparse audio weight")
                row=2*pair+j
                if row>=b:need(np.all(v==0),"nonzero sparse energy/padding weight")
                else:
                    norm=np.sum(v.astype(np.float64)**2)
                    need((0<=norm if k=="audio_delta_project" else 0<norm) and norm<=1.+(2e-6 if dtype.itemsize==8 else 1e-12),"sparse row norm")
        return True
    if k=="audio_project":
        array(t,dtype);finite(t)
        need(len(t)==a*c and c==(b+2)//2,"audio projection metadata extent")
        w=t.reshape(c,a)
        for j in range(2*c):
            v=w[j//2].imag if j%2 else w[j//2].real
            need(np.all(v>=0),"negative audio dictionary weight")
            if j>=b:need(np.all(v==0),"nonzero energy/padding weight")
            else:need(np.isclose(np.sum(v.astype(np.float64)**2),1.,rtol=2e-6 if dtype.itemsize==8 else 1e-12,atol=0.),"audio dictionary norm")
        return True
    if k=="selected":
        roots(d);array(m,np.dtype("uint32"))
        need(2<=b<=16 and c in (0,1) and len(m)==2*a*b and
             np.all(m[a*b:]<d),"selected complex edge metadata")
        return True
    if k in ("first","stage","butterfly"):
        roots(a)
        need(d in ((0,1,2,3) if k=="first" else (0,1)),"complex normalize flag")
        if k=="first":gather(a,bool(d&2),0)
        return True
    if k in ("fused","tiled","batch_tiled"):
        roots(a)
        allowed=7|256|512|1024
        if k=="tiled":allowed|=2048|4096|8192
        need(d&~allowed==0,"complex tiled flags")
        need(not(d&1024) or d&256,"packed gather without gather")
        need(not(d&(4096|8192)) or d&2048 and d&256,"Rader side gather flags")
        need(not(d&4096 and d&8192),"inconsistent Rader side roles")
        if d&4096:need(len(t)==2*a,"Rader fixed spectrum extent")
        if d&256:gather(a,bool(d&1024),int(bool(d&8192)))
        return True
    return False
