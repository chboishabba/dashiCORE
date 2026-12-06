"""Pure shared metadata and packed edit helpers for the native refinement graph."""
def child_layout(mapping,parents):
    children=[[] for _ in range(parents)]
    for y,p in enumerate(mapping):
        if not 0<=int(p)<parents:raise ValueError("invalid parent chart")
        children[int(p)].append(y)
    if any(not v for v in children) or len({len(v) for v in children})!=1:raise ValueError("nonuniform nested quotient")
    omitted={ys[-1] for ys in children}
    offsets=[0];siblings=[]
    for ys in children:
        siblings.extend(ys);offsets.append(len(siblings))
    active=[y for y in range(len(mapping)) if y not in omitted]
    slots=[0xffffffff]*len(mapping)
    for i,y in enumerate(active):slots[y]=i
    return active,[int(v) for v in mapping]+slots+offsets+siblings

def changed_source_words(words,source,rows,modulus):
    # Rows have been admitted by the original old/new source validator.
    changed={}
    if modulus:
        for j,v in rows:changed[j]=v
    else:
        for b,l,v in rows:
            j=b//2;shift=15*(b%2)
            changed[j]=changed.get(j,int(words[j]))+(int(v-int(source[9*b+l]))*3**l<<shift)
        for j,v in changed.items():
            if not 0<=v<1<<30 or (v&32767)>=19683 or (v>>15)>=19683:raise ValueError("invalid edited C9 rank pair")
            if len(source)//9%2 and j==len(words)-1 and v>>15:raise ValueError("invalid tail")
    return changed

def emulate_finish(meta,partial,parent,Q,parts,lanes,modulus):
    """Literal finish-shader word addressing oracle, no device fallback."""
    mod=modulus or 1<<32
    def joined(y,lane):
        slot=meta[Q+y]
        if slot==0xffffffff:raise AssertionError("omitted child has no partial")
        return sum(partial[(slot*parts+j)*lanes+lane] for j in range(parts))%mod
    out=[]
    for y in range(Q):
        for lane in range(lanes):
            if meta[Q+y]!=0xffffffff:out.append(joined(y,lane));continue
            par=meta[y];off=2*Q;first,end=meta[off+par:off+par+2]
            parents=Q//(end-first);base=off+parents+1
            out.append((parent[par*lanes+lane]-sum(joined(meta[base+j],lane) for j in range(first,end-1)))%mod)
    return out


def validate_refinement_graph(plan):
    """Cross-stage compact-child contract, in physical u32 words.

    Reuse child_layout: independent stage span checks alone cannot establish
    that the projected child and the consumed compact slot are the same.
    Does not infer the original quotient from arbitrary parent labels.
    """
    def need(ok,msg):
        if not ok:raise ValueError(msg)
    need(plan.algorithm=="device-refine" and len(plan.ops)==2 and plan.n==1
         and plan.dtype.name=="uint32" and not plan.inverse and plan.modulus is None,
         "refinement graph layout")
    a,b=plan.ops
    need(a.kind in ("refine_tensor_project","refine_field_project") and b.kind=="refine_finish",
         "refinement graph stages")
    active,Q,S,parts=map(int,a.params)
    q,pp,lanes,p=map(int,b.params)
    need(0<active<Q<=1<<20 and 0<S and Q*S<=1<<20 and parts>0 and q==Q and pp==parts,
         "refinement graph carrier")
    t=a.table;u=b.table
    need(t.ndim==u.ndim==1 and t.dtype.name==u.dtype.name=="uint32",
         "refinement graph metadata")
    if a.kind=="refine_tensor_project":
        need(len(t)>=5,"tensor refinement header")
        rank,free,L,zero,chunk=map(int,t[:5])
        need(rank+free<=10 and Q==3**rank and S==3**free and L==zero==0
             and lanes==9 and p==0,"tensor refinement chart")
        off=5+free+3*rank
        fine=(Q*S+1)//2
    else:
        need(len(t)>=7,"field refinement header")
        field,chunk,cyclic,relative=map(int,t[:4])
        need(0<p<1<<31 and field==p and cyclic in (0,1) and relative==S and lanes==1,
             "field refinement chart")
        off=7;fine=Q*S
    need(64<=chunk<=4096 and chunk%64==0 and parts==(S+chunk-1)//chunk,
         "refinement partial count")
    need(len(t)==off+active and len(u)>=Q,"refinement compact extent")
    mapping=list(map(int,u[:Q]));parents=Q-active
    need(parents>0 and Q%parents==0 and Q//parents>=2 and all(0<=v<parents for v in mapping),
         "refinement parent chart")
    children,finish=child_layout(mapping,parents)
    need(list(map(int,t[off:]))==children,"refinement projected child order")
    need(list(map(int,u))==finish,"refinement finish slot order")
    need(a.n==active*parts*lanes and b.n==plan.result_n==Q*lanes,
         "refinement output extent")
    return fine,parents*lanes,Q*lanes


def validate_refinement_bindings(plan,bindings):
    """Bind the checked graph to the same original fine allocation and
    distinct parent/target edit owners before creating Vulkan resources.
    Retirement and initialized prefixes remain the existing runtime checks.
    """
    fine_words,parent_words,target_words=validate_refinement_graph(plan)
    def need(ok,msg):
        if not ok:raise ValueError(msg)
    need(set(bindings)=={(0,0),(1,1),(1,3)},"refinement binding roles")
    fine,fi,fb=bindings[0,0];target,ti,tb=bindings[1,1];parent,pi,pb=bindings[1,3]
    need(len({id(fine),id(parent),id(target)})==3 and fi==ti==pi==0,
         "refinement allocation roles")
    need(fb==4*fine_words and pb==4*parent_words and tb==4*target_words,
         "refinement binding extents")
    need(fine.p.algorithm=="fine-source" and fine.p.n==fine_words and not fine.p.ops,
         "refinement original fine owner")
    for owner,words in ((parent,parent_words),(target,target_words)):
        p=owner.p
        need(p.algorithm=="resident-fibre-edit" and len(p.ops)==1 and
             p.ops[0].kind=="fibre_edit_both" and p.result_n==words,
             "refinement coarse owner")
        size,capacity,modulus,source_words=p.ops[0].params
        need(size==words and source_words==fine_words and modulus==plan.ops[1].params[3],
             "refinement coarse scalar or carrier mismatch")
        link=owner._device_bindings.get((0,1))
        need(link is not None and link[0] is fine and link[1:]==(0,fb),
             "refinement owners do not share original fine source")
