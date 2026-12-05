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
