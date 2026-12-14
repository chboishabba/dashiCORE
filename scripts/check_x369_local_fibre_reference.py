from collections import Counter,defaultdict
from random import Random
from itertools import product
R=Random(369)
M=2**32-1
H=8
D=4
features=[(0,l,0) for l in range(2,H)]+[(1,l,i) for l in range(2,H) for i in range(D)]+[(2,i,j) for i,j in product(range(D),repeat=2)]
# Original ordering: token and digits interleaved, then pair.
features=[f for l in range(2,H) for f in [(0,l,0),*((1,l,i) for i in range(D))]]+[(2,i,j) for i,j in product(range(D),repeat=2)]
def mode(c):return min(c,key=lambda y:(-c[y],y))
def value(f,h):
    kind,a,b=f
    def digit(l,i):return 3 if h[l]==M else h[l]//3**i%3
    return h[a] if kind==0 else digit(a,b) if kind==1 else digit(2,a)+4*digit(3,b)
def local(rows,prior=None):
    allc=Counter();fit=Counter();fg=set();vg=set();val=[]
    for h,y,g,n in rows:
        allc[y]+=n
        if g%4==0:val.append((h,y,n));vg.add(g)
        else:fit[y]+=n;fg.add(g)
    y=mode(allc);mass=sum(n for _,_,n in val)
    if rows[0][0][1]==M or len(fg)<2 or not vg or sum(fit.values())<16 or mass<8:return y,None,(),(0,0,0,0),0
    base=mode(fit);base_hits=sum(n for _,z,n in val if z==base)
    best=None;hits=base_hits;gain=0;visits=0
    candidates=features if prior is None else ([] if prior[1] is None else [prior[1]])
    for f in candidates:
        c=defaultdict(Counter)
        for h,z,g,n in rows:
            if g%4:c[value(f,h)][z]+=n
        assert sum(c.values(),Counter())==fit
        g=sum(max(x.values()) for x in c.values())-max(fit.values());visits+=1
        if not g:continue
        def pred(h):
            cc=c.get(value(f,h),{})
            return mode(cc) if sum(cc.values())>=2 else base
        v=sum(n for h,z,n in val if pred(h)==z)
        if v>hits:best,hits,gain=f,v,g
    out=defaultdict(Counter)
    if best is not None:
        for h,z,g,n in rows:out[value(best,h)][z]+=n
        assert sum(out.values(),Counter())==allc
    result=(y,best,tuple((k,tuple(sorted(c.items()))) for k,c in sorted(out.items())),(mass,base_hits,hits,gain))
    if prior is not None:assert result==prior[:4]
    return (*result,visits)
def acquire(rows,old=None,affected=None):
    fibres=defaultdict(list)
    for r in rows:fibres[(r[0][1],r[0][0])].append(r)
    return {k:local(v,old[k] if old is not None and k not in affected else None) for k,v in sorted(fibres.items())}
def fixture(groups,keys):
    rows=[]
    for key in keys:
        for g in groups:
            for a in range(3):
                for _ in range(3):
                    h=(key[1],key[0],3*a,R.randrange(81),M,M,M,M)
                    y=(key[0]+a)%81 if R.randrange(8) else R.randrange(81)
                    rows.append((h,y,g,R.randrange(1,6)))
    return rows
checks=reused=selected=searches_full=searches_local=0
for _ in range(64):
    old=fixture(range(20),[(20,21),(30,31),(40,41),(50,51)])
    delta=fixture(range(20,40),[(20,21),(60,61)])
    p=acquire(old);keys={(r[0][1],r[0][0]) for r in delta}
    assert {r[2] for r in old}.isdisjoint(r[2] for r in delta)
    exact=acquire(old+delta);new=acquire(old+delta,p,keys)
    assert {k:v[:4] for k,v in exact.items()}=={k:v[:4] for k,v in new.items()}
    checks+=len(exact);reused+=len(p.keys()-keys);selected+=sum(p[k][1] is not None for k in p.keys()-keys)
    searches_full+=sum(v[4] for v in exact.values());searches_local+=sum(v[4] for v in new.values())
# Counterexample to treating event confirmation as local to unchanged keys:
# a new fit observation on a different pair changes global fallback for a
# discovery pair with no fit evidence. The global mode can reverse a score.
prior_global=Counter({0:4,1:3});post_global=prior_global+Counter({1:2})
assert mode(prior_global)==0 and mode(post_global)==1
assert (int(1==1)-int(mode(prior_global)==1))==1
assert (int(1==1)-int(mode(post_global)==1))==0
print(dict(fibre_parity=checks,unchanged=reused,unchanged_selected=selected,full_feature_searches=searches_full,local_feature_searches=searches_local,global_fallback_counterexample='PASS'))
