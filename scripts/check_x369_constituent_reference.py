"""Independent finite relational oracle, not Rust or Vulkan acceptance.
Original Leech-LILA: Anatolii Kornienko; DASHI extension.
"""
from itertools import product
import random
D = (-1,0,1)
def bal(x): return (x+1)%3-1
# Atom ('c', value) or ('v', original immutable value address).
def c(x): return ('c',x)
def v(x): return ('v',x)
def read(a,values): return a[1] if a[0]=='c' else values[a[1]]
def original(apps,owners,transports,co):
    out=[]
    for slot,args in apps:
        theta=co[owners[slot]];m=transports[slot]
        # reconstruct contextual coefficients, then evaluate original operands
        local=[0,0]
        for i,j in enumerate(m): local[j]=theta[i]
        out.append(bal(sum(t*read(a,out) for t,a in zip(local,args))))
    return tuple(out)
def compact(apps,owners,transports):
    unique=[]; refs=[]; seen={}
    for slot,args in apps:
        args=tuple(args[j] for j in transports[slot]); args=tuple(v(refs[a[1]]) if a[0]=='v' else a for a in args)
        key=(owners[slot],args)
        if key not in seen: seen[key]=len(unique);unique.append(key)
        refs.append(seen[key])
    return unique,refs
def evaluate(unique,refs,co):
    out=[]
    for owner,args in unique:out.append(bal(sum(t*read(a,out) for t,a in zip(co[owner],args))))
    return tuple(out[i] for i in refs)
def loss(vals,labels):
    n=0
    for i,y,p in labels:
        if vals[i]!=y:
            if p is None:return None
            n+=p
    return n
def optimum(results):
    a=[x for x in results if x is not None]
    return (min(a),a.count(min(a))) if a else None
def run():
    rng=random.Random(369); comparisons=removed=0
    for _ in range(100):
        owners=[0,1,rng.randrange(2),rng.randrange(2)];maps=[rng.choice([(0,1),(1,0)]) for _ in owners]
        apps=[]
        for i in range(10):
            if i and rng.randrange(3)==0:
                slot,args=rng.choice(apps);options=[j for j in range(4) if owners[j]==owners[slot]]
                other=rng.choice(options);canonical=[args[j] for j in maps[slot]]; new=[None,None]
                for q,j in enumerate(maps[other]):new[j]=canonical[q]
                apps.append((other,tuple(new)))
            else:
                atoms=[c(a) for a in D]+[v(j) for j in range(i)]
                apps.append((rng.randrange(4),tuple(rng.choice(atoms) for _ in range(2))))
        u,refs=compact(apps,owners,maps);removed+=len(apps)-len(u)
        labels=[(rng.randrange(len(apps)),rng.choice(D),rng.choice([None,1,2,3])) for _ in range(4)]
        a=[];b=[]
        for p in product(D,repeat=4):
            co=[p[:2],p[2:]];x=original(apps,owners,maps,co);y=evaluate(u,refs,co)
            assert x==y;comparisons+=1;a.append(loss(x,labels));b.append(loss(y,labels))
        assert optimum(a)==optimum(b)
    print('random_dags',100,'assignments',comparisons,'eliminated_applications',removed)
    # Exact comparison control: two distinct contexts, four per-site F blocks.
    apps=[(0,(c(1),c(0))),(1,(c(0),c(1))),(2,(c(0),c(1))),(3,(c(1),c(0)))]
    labels=[(0,1,None),(1,-1,None),(2,-1,None),(3,1,None)]
    def fit(owners):
        n=max(owners)+1;maps=[(0,1)]*4;u,ref=compact(apps,owners,maps)
        hits=[]
        for p in product(D,repeat=2*n):
            co=[p[2*i:2*i+2] for i in range(n)]
            if loss(evaluate(u,ref,co),labels)==0:hits.append(co)
        return hits
    assert len(fit([0,1,2,3]))==81
    shared=fit([0,0,0,0]);assert shared==[[(1,-1)]]
    for a,b in product(D,repeat=2):
        assert bal(shared[0][0][0]*a+shared[0][0][1]*b)==bal(a-b)
    print('comparison independent_F_fits',81,'shared_F_fits',len(shared),'all_input_pairs',9)
    # Pairwise intersections need not imply global intersection.
    cons=[lambda x:x[0]==x[1],lambda x:x[1]==x[2],lambda x:bal(x[0]-x[2])==1]
    all_values=list(product(D,repeat=3))
    assert all(any(all(f(x) for f in pair) for x in all_values) for pair in __import__('itertools').combinations(cons,2))
    assert not any(all(f(x) for f in cons) for x in all_values)
    print('pairwise_seams',3,'global_matches',0)
if __name__=='__main__':run()
