"""Host descriptor-span admission for audited uint32 Fourier stages.

Ranges are in uint32 words until the final descriptor-byte check. This is
not a proof of payload canonicality or of physical memory visibility.
Uncovered shaders return None, never a false complete-coverage receipt.
"""
from gpu_dashi_fourier_word_admission import tiled_receipt

MASK=(1<<32)-1

def need(ok,reason):
    if not ok:raise ValueError(reason)

def ceil(n,d):return (n+d-1)//d if d>0 else (_ for _ in ()).throw(ValueError("zero descriptor divisor"))

def spans(kind,params,out,table,phase=None):
    a,b,c,d=map(int,params)
    t=table;m=table if phase is None else phase
    def take(v,n):
        need(len(v)>=n,"truncated shader metadata")
        return tuple(map(int,v[:n]))
    def result(s,w,meta=0,roots=0):
        need(w==out,"shader output extent")
        return {i:n for i,n in enumerate((s,w,meta,roots)) if n}
    if kind in ("ntt_tiled","ntt_two_forward","ntt_dual"):
        n=a;dual=kind=="ntt_dual";two=kind=="ntt_two_forward"
        inverse=dual and bool(d&65536);lanes=(2 if inverse else 4) if dual else 2 if two else 1
        tiled_receipt(a,b,c,d,lanes)
        off=8 if dual else 4
        take(m,off+n);need(len(t)>=n*(2 if dual else 1),"root table extent")
        gather=tuple(map(int,m[off:off+n]));need(all(0<=j<n for j in gather),"gather index")
        nr=off+n;src=lanes*n;dst=lanes*n
        if d&256:
            if inverse:src=4*n
            elif two or dual:
                take(m,nr+2);la,lb=map(int,m[nr:nr+2]);need(0<la<=n and 0<lb<=n,"operand extent");src=la+lb;nr+=2
            elif d&8192:src=2*n
            elif d&16384:
                take(m,nr+n);idx=[int(j) for j in m[nr:nr+n] if int(j)!=MASK]
                need(idx and sorted(idx)==list(range(len(idx))),"compact image gather");src=len(idx);nr+=n
            elif d&2048:
                take(m,nr+1);src=int(m[nr]);need(0<src<=n,"padded input extent");nr+=1
            elif d&4096:nr+=n
        if d&32768:
            need(not dual and not two,"compact scatter lane count")
            take(m,off+2*n);idx=[int(j) for j in m[off+n:off+2*n] if int(j)!=MASK]
            need(idx and sorted(idx)==list(range(len(idx))),"compact image scatter");dst=len(idx);nr=off+2*n+dst
        take(m,nr)
        return result(src,dst,n*(2 if dual else 1),nr)
    if kind=="ntt_fold":return result(2*a-1,a)
    if kind=="ntt_spectral_cut":
        take(t,2+b);need(c in (1,2) and all(0<=int(j)<a for j in t[2:2+b]),"spectral cut address")
        return result(a*c,b,2+b)
    if kind in ("dual_crt_signed","dual_crt_group"):
        need(0<b<=a and (kind!="dual_crt_group" or a%2==0),"CRT coefficient shape")
        return result(2*a,4*a if kind=="dual_crt_signed" else 2*a,6 if kind=="dual_crt_signed" else 2)
    if kind=="carry_init_status":return result(4*a,4*(a+2))
    if kind in ("carry_scan_status","carry_summary_status"):
        need(0<b<a,"carry scan stride");return result(4*a,4*a)
    if kind=="carry_block_status":return result(4*a,4*a,4*ceil(a,256))
    if kind=="carry_emit_status":return result(4*a,a+1)
    if kind=="carry_emit_blocks_status":
        need(b==ceil(a,256),"carry block count");return result(4*a,a+1,4*b)
    if kind=="extension_project":
        p,chunk,cyclic,S=take(t,4);operands=max(1,d)
        need(S==b and c==ceil(b,chunk) and operands in (1,2),"extension projection shape")
        return result(a*b*operands,a*c*operands,4 if cyclic else 7)
    if kind=="extension_join":return result(a*b,a)
    if kind in ("extension_consume","extension_product_consume"):
        p,ni,order,cyclic,base=take(m,5)
        need(order>0 and (cyclic in (0,1)),"extension character order")
        return result(a*(2 if kind=="extension_product_consume" else 1),b,order,5+b*(1 if cyclic else 2))
    if kind=="refine_field_project":
        p,chunk,cyclic,S=take(t,4);take(t,7+a)
        need(S==c and d==ceil(c,chunk) and all(int(y)<b for y in t[7:7+a]),"field refinement slots")
        return result(b*c,a*d,7+a)
    if kind in ("fibre_project","refine_tensor_project"):
        r,f,L,_,chunk=take(t,5);off=5+f+3*r
        need(r+f<=10 and b==3**r and c==3**f and d==ceil(c,chunk),"tensor fibre shape")
        if kind=="fibre_project":
            need(a==b*c and 1<=L<=9,"tensor projection extent")
            return result(ceil(a,2),2*L*b*d,off+2*L,243)
        take(t,off+a);need(all(int(y)<b for y in t[off:off+a]),"tensor refinement slots")
        return result(ceil(b*c,2),9*a*d,off+a,243)
    if kind=="refine_finish":
        take(t,2*a+1);parents=1+max(map(int,t[:a]));need(a%parents==0,"refinement parent count")
        take(t,3*a+parents+1);width=a//parents
        offsets=list(map(int,t[2*a:2*a+parents+1]));siblings=list(map(int,t[2*a+parents+1:3*a+parents+1]))
        slots=list(map(int,t[a:2*a]));need(width>=2 and offsets==list(range(0,a+1,width)) and sorted(siblings)==list(range(a)),"refinement partition")
        for p in range(parents):
            ys=siblings[offsets[p]:offsets[p+1]]
            need(all(int(t[y])==p for y in ys) and slots[ys[-1]]==MASK and all(slots[y]!=MASK for y in ys[:-1]),"refinement omitted child")
        need(sorted(j for j in slots if j!=MASK)==list(range(a-parents)),"refinement compact slots")
        return result((a-parents)*b*c,a*c,3*a+parents+1,parents*c)
    if kind=="fibre_join":return result(2*a*b,2*a)
    if kind=="fibre_consume":
        take(t,3*b);need(all(int(j)<c for j in t[:3*b:3]),"fibre consumer slot")
        return result(2*a*c,2*b,3*b,243)
    if kind=="fibre_cached_consume":return result(9*a,2*b,4*b,243)
    if kind=="swar_phase":
        need(d==ceil(ceil(a,2),c),"SWAR partial count")
        return result(ceil(a,2),2*b*d,4*b,243)
    if kind=="swar_phase_reduce":return result(2*a*b,2*a)
    if kind=="packed_tensor_first":return result(ceil(a,2),18*a,18,243)
    if kind=="eisenstein_tiled":
        tiled_receipt(a,b,c,d);return result(2*a,2*a,0,3)
    if kind=="spectral_delta":return result(2*c+b,2*c,c)
    if kind=="spectral_successor":return result(2*c+3+b,2*c,c)
    if kind=="fibre_edit":return {0:a+1+2*b}
    if kind=="fibre_edit_both":return {0:a+2+4*b,1:d}
    return None

def admit(kind,infos,required,max_range):
    """All offsets are zero; aliases with a writer are prohibited.

    Both immutable table bindings may alias. Sparse in-place state is a
    single read/write binding, not an alias between distinct descriptors.
    """
    need(len(infos)==4 and all(0<n<=max_range for _,n in infos),"descriptor range")
    if required is None:return False
    writes={0} if kind=="fibre_edit" else {0,1} if kind=="fibre_edit_both" else {1,2} if kind=="carry_block_status" else {1}
    for i,n in required.items():
        need(n>0 and 4*n<=infos[i][1],"descriptor span: "+kind+":"+str(i))
        for j in required:
            if i!=j and (i in writes or j in writes):
                need(infos[i][0]!=infos[j][0],"descriptor write alias: "+kind)
    return True
