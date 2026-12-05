"""Exact committed helper tests, no Vulkan or external dependencies."""
from random import Random
from gpu_dashi_refinement_layout import child_layout,changed_source_words,emulate_finish

def packed(source):
    ranks=[sum((source[9*b+j]+1)*3**j for j in range(9)) for b in range(len(source)//9)]
    if len(ranks)%2:ranks.append(0)
    return [ranks[i]|(ranks[i+1]<<15) for i in range(0,len(ranks),2)]

def main():
    rng=Random(369);scalars=0;words=0;edits=0;cases=0
    for parents in (1,3,9,27,81,243):
        for index in (2,3,9,27):
            Q=parents*index;mapping=[p for p in range(parents) for _ in range(index)];rng.shuffle(mapping)
            active,meta=child_layout(mapping,parents)
            assert len(active)==Q-parents and len(meta)==3*Q+parents+1
            assert sorted(meta[Q:2*Q].count(0xffffffff) for _ in (0,))==[parents]
            for lanes,modulus in ((9,0),(1,998244353),(1,1004535809)):
                mod=modulus or 1<<32
                for parts in (1,3,7):
                    values=[rng.randrange(0,mod) if modulus else rng.randrange(-999,1000) for _ in range(Q*parts*lanes)]
                    direct=[sum(values[(y*parts+j)*lanes+l] for j in range(parts))%mod for y in range(Q) for l in range(lanes)]
                    parent=[0]*(parents*lanes)
                    for y,p in enumerate(mapping):
                        for l in range(lanes):parent[p*lanes+l]=(parent[p*lanes+l]+direct[y*lanes+l])%mod
                    partial=[values[(y*parts+j)*lanes+l]%mod for y in active for j in range(parts) for l in range(lanes)]
                    assert emulate_finish(meta,partial,parent,Q,parts,lanes,modulus)==direct
                    scalars+=len(direct);cases+=1
    for blocks in (1,3,9,27,243,2187):
        x=[rng.randrange(-1,2) for _ in range(9*blocks)];w=packed(x)
        for _ in range(30):
            rows=[]
            for j in rng.sample(range(len(x)),min(32,len(x))):
                b,l=divmod(j,9);v=rng.choice([t for t in (-1,0,1) if t!=x[j]])
                rows.append((b,l,v))
            changed=changed_source_words(w,x,rows,0)
            for j,v in changed.items():w[j]=v
            for b,l,v in rows:x[9*b+l]=v
            assert w==packed(x);words+=len(w);edits+=len(rows)
    # Opposite fine edits in one coarse slot must both survive, even when
    # the coalesced coarse delta is zero.
    x=[0]*27;w=packed(x);rows=[(0,4,1),(1,4,-1)]
    changed=changed_source_words(w,x,rows,0);assert len(changed)==1
    x[4]=1;x[13]=-1;w[0]=changed[0];assert w==packed(x)
    print("PASS",cases,"layouts",scalars,"finish scalars",words,"packed words",edits+2,"source edits")
if __name__=="__main__":main()
