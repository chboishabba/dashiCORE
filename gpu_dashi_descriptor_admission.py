"""Host descriptor-span admission for audited uint32 Fourier stages.

Ranges are in uint32 words until the final descriptor-byte check. This is
not a proof of payload canonicality or of physical memory visibility.
Uncovered shaders return None, never a false complete-coverage receipt.
"""
from gpu_dashi_fourier_word_admission import tiled_receipt

MASK=(1<<32)-1

def need(ok,reason):
    if not ok:raise ValueError(reason)

def ceil(n,d):
    need(d>0,"zero descriptor divisor")
    return (n+d-1)//d

def spans(kind,params,out,table,phase=None):
    a,b,c,d=map(int,params)
    need(all(0<=v<=MASK for v in (a,b,c,d)),"push word range")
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
        need(len(m)>=off+n and len(t)>=n*(2 if dual else 1),"root or metadata extent")
        if d&256:need(all(0<=int(j)<n for j in m[off:off+n]),"gather index")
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
        need(len(m)>=nr,"truncated shader metadata")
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
    if kind=="c9_crt":
        need(a==9,"C9 carrier");return result(9,9,0,11)
    if kind in ("c9_rank","c9_rank_bounded"):
        return result(ceil(a,2),(9 if kind=="c9_rank" else 2)*a,243,18)
    if kind=="packed_eisenstein":
        need(a==ceil(b,32),"packed bitplane extent");return result(2*a,2*c,2*a*c)
    if kind=="rank20_eisenstein":
        need(a==ceil(b,20),"Pack20 extent");return result(a,2*c,a*c,243)
    if kind=="geometric_eisenstein":
        need(a==ceil(b,2),"geometric packed extent");return result(a,2*c,3*c,243)
    if kind=="eisenstein_tiled":
        need(all(1+((c>>(4*h))&15)==3 for h in range(d&7)),"Eisenstein radix")
        tiled_receipt(a,b,c,d);return result(2*a,2*a,0,3)
    if kind=="crt_shell_project":
        need(a>0 and b==(a+1)//2 and 0<c<=2*b,"CRT shell project geometry")
        return result(2*a,2*a)
    if kind=="crt_shell_ntt":
        need(a>=4 and b>0 and c>0 and d in (0,1),"CRT job header")
        take(m,a+13*b);n=int(m[3]);src=0;roots=1;prior=0;intervals=[]
        for job in range(b):
            end,g,L,mm,packed,flags,ro,go,fo,io,shell,C,scale=map(int,m[a+13*job:a+13*(job+1)])
            need(L>0 and C in (1,3) and g>0,"CRT job shape")
            lanes=C*(1 if d else 2);start=io if d else fo;limit=start+lanes*L
            intervals.append((start,limit));need(end-prior==g*lanes,"CRT job dispatch partition");prior=end
            if flags&1024:
                need(g==ceil(L,64),"idle CRT job groups");src=max(src,limit);continue
            if L==1:
                need(mm==1 and packed==0 and flags&7==0 and g==1,"singleton CRT job")
            else:
                need(tiled_receipt(L,mm,packed,flags)[2]==g,"CRT tile groups")
            roots=max(roots,ro+L)
            if flags&256:
                need(go+L<=a and all(0<=int(j)<L for j in m[go:go+L]),"CRT gather")
                if d:src=max(src,fo+2*C*L)
                else:
                    need((shell==0 and C==1) or (shell>0 and C==3 and 3*shell<=n and L>=2*shell-1),"CRT source shell")
                    src=max(src,n+(3*shell if shell else 1))
            else:src=max(src,limit)
        cursor=0
        for start,end in sorted(intervals):
            need(start==cursor,"CRT output interval partition");cursor=end
        need(prior==c and cursor==out,"CRT dispatch/output coverage")
        return result(src,cursor,roots,a+13*b)
    if kind=="crt_shell_finish":
        take(t,1+3*c);need(a>0 and b==(a+1)//2 and c>0,"CRT finish geometry")
        src=1;mm=1
        for k in range(1,c):
            shell,L,off=map(int,t[1+3*k:4+3*k]);need(shell==mm and L>=2*mm-1,"CRT finish shell")
            src=max(src,off+3*L);mm*=3
        need(mm==a,"CRT shell depth");return result(src,a,1+3*c)
    if kind=="crt_shell_restore":return result(a,a,3)
    if kind=="spectral_delta":return result(2*c+b,2*c,c)
    if kind=="spectral_successor":return result(2*c+3+b,2*c,c)
    if kind=="fibre_edit":return {0:a+1+2*b}
    if kind=="fibre_edit_both":return {0:a+2+4*b,1:d}
    return None

def fp_spans(kind,params,out,table,phase,item_words):
    need(item_words in (2,4),"complex word width")
    def result(s,w,t=0,m=0):
        need(w==out,"complex output extent")
        return {i:n for i,n in enumerate((s*item_words,w*item_words,t,m)) if n}
    def gather(n,packed,limit):
        need(phase is not None and len(phase)>=(ceil(n,2) if packed else n),"complex gather extent")
        idx=[(int(phase[j//2])>>(16*(j%2)))&65535 if packed else int(phase[j]) for j in range(n)]
        need(all(0<=j<limit for j in idx),"complex gather address")
        return ceil(n,2) if packed else n,max(idx)+1
    if kind in ("affine","gather"):
        n=int(params[0]);need(len(table)>=n,"affine index extent")
        valid=[int(j) for j in table[:n] if kind!="affine" or int(j)!=MASK]
        return result(max(valid,default=0)+1,n,n,n*item_words if kind=="affine" else 0)
    a,b,c,d=map(int,params)
    if kind=="heisenberg":
        from gpu_dashi_heisenberg import stage_geometry
        n=stage_geometry(tuple(params),out)
        need(phase is None and len(table)==3,"Heisenberg root extent")
        return result(n,n,3*item_words)
    if kind=="audio_magnitude":
        need(1<=a<=32768 and b==a+1 and c==d==0 and phase is None and len(table)==b,"audio magnitude geometry")
        return result(a,b,b*item_words)
    if kind in ("audio_sparse_project","audio_delta_project"):
        need(2<=a<=32769 and 1<=b<=512 and c==(b+2)//2 and
             0<d<=8_388_736 and phase is not None and len(table)==d and len(phase)==c+1+d,
             "audio sparse projection extent")
        offsets=list(map(int,phase[:c+1]));idx=phase[c+1:]
        need(offsets[0]==0 and offsets[-1]==d and all(x<=y for x,y in zip(offsets,offsets[1:])),
             "audio sparse offsets")
        for x,y in zip(offsets,offsets[1:]):
            v=list(map(int,idx[x:y]))
            need(all(0<=k<a for k in v) and all(l<r for l,r in zip(v,v[1:])),"audio sparse indices")
        return result(a,c,d*item_words,c+1+d)
    if kind=="audio_project":
        need(2<=a<=32769 and 1<=b<=512 and c==(b+2)//2 and d==0 and
             a*b<=8_388_736 and phase is None and len(table)==a*c,"audio projection geometry")
        return result(a,c,a*c*item_words)
    if kind in ("first","stage","butterfly"):
        need(2<=c<=16 and b%c==0 and a%b==0 and (c-1)*a<1<<32,"complex stage geometry")
        if kind=="first":
            need(b==c,"first span");mw,src=gather(a,bool(d&2),a)
        else:mw,src=0,a
        if kind=="butterfly":need(c in (2,3,4),"butterfly radix")
        return result(src,a,a*item_words,mw)
    if kind in ("fused","tiled","batch_tiled"):
        R,B,_,_=tiled_receipt(a,b,c,d)
        if kind=="fused":need(b*R<=256,"contiguous fused tile")
        side=kind=="tiled" and bool(d&2048);batch=out//a if kind=="batch_tiled" else 1
        need(batch>0 and out==batch*a+int(side),"complex batch or side extent")
        mw=0;src=out
        if d&256:
            mw,extent=gather(a,bool(d&1024),a+int(side))
            src=out if side or batch>1 else extent
        return result(src,out,a*item_words*(2 if kind=="tiled" and d&4096 else 1),mw)
    if kind=="selected":
        need(phase is not None and len(phase)>=2*a*b,"selected edge extent")
        edge=list(map(int,phase[:2*a*b]));need(a*b>0,"selected geometry")
        return result(max(edge[:a*b])+1,a,(max(edge[a*b:])+1)*item_words,2*a*b)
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
