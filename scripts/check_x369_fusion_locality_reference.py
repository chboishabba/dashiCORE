"""Independent finite fusion-credit locality reference; no native or GPU execution."""
from collections import Counter, defaultdict
from random import Random
R=Random(369)
M=2**32-1

def mode(c):return min(c,key=lambda y:(-c[y],y))
def key(h):return h[1],h[0]
def bucket(n):return 0 if n<2 else 1 if n<4 else 2 if n<8 else 3 if n<16 else 4

def fit(rows):
    g=Counter();one=defaultdict(Counter);pairs=defaultdict(Counter);long=defaultdict(Counter);bins=defaultdict(Counter)
    for h,y,group,n in rows:
        if group%5==0:continue
        g[y]+=n;one[h[0]][y]+=n;pairs[key(h)][y]+=n
        for k in dict.fromkeys(h[:d]+(M,)*(8-d) for d in (3,4,8)):
            if k[2]!=M:long[k][y]+=n
        bins[(key(h),h[2]%3)][y]+=n
    def read(h):
        k=key(h);base=mode(pairs[k] or one[h[0]] or g)
        suffix=base;depth=0;mass=0
        for d in (8,4,3):
            s=h[:d]+(M,)*(8-d)
            if sum(long[s].values())>=2:
                suffix=mode(long[s]);depth=sum(x!=M for x in s);mass=sum(long[s].values());break
        c=bins[(k,h[2]%3)]
        geometry=mode(c) if sum(c.values())>=2 else base
        return suffix,geometry,(depth,bucket(mass),2 if pairs[k] else 0,bucket(sum(c.values())))
    return read

def credit(rows,read):
    out=defaultdict(Counter)
    for h,y,g,n in rows:
        if g%5!=0:continue
        s,e,k=read(h)
        if s!=e:
            out[key(h)][k,0]+=n*(e==y);out[key(h)][k,1]+=n*(s==y);out[key(h)][k,2]+=n
    return {k:+c for k,c in out.items()}

def aggregate(c):
    out=sum(c.values(),Counter());strata={k for k,_ in out}
    return out,{k for k in strata if out[k,2]>=8 and out[k,0]>out[k,1]}

def fixture(groups,keys):
    return [((x,p,3*a+z,50+R.randrange(3),51,52,53,54),R.randrange(6),g,R.randrange(1,5))
        for p,x in keys for g in groups for a in range(3) for z in range(3)]

cases=reuse=changed_strata=absent_checks=0
for _ in range(64):
    old=fixture(range(20),[(10,11),(20,21),(30,31),(40,41)])
    # Gate-only pair has no shadow support. Its fallback can change.
    old+=fixture([0,5,10,15],[(78,79)])
    delta=fixture(range(20,40),[(10,11),(60,61)])
    h=(79,78,0,50,51,52,53,54)
    # Force a new global target without touching the gate-only pair.
    delta.append(((80,60,2,50,51,52,53,54),80,22,100000))
    before,after=fit(old),fit(old+delta)
    a=before(h);b=after(h)
    assert a[0]==a[1] and b[0]==b[1] and b[0]==80
    absent_checks+=1
    prior=credit(old,before);exact=credit(old+delta,after)
    affected={key(r[0]) for r in delta}
    result={k:v for k,v in prior.items() if k not in affected}
    result.update(credit([r for r in old+delta if key(r[0]) in affected],after))
    assert result==exact and aggregate(result)==aggregate(exact)
    reuse+=len(prior.keys()-affected);cases+=1
    changed_strata+=aggregate(prior)[1]!=aggregate(exact)[1]
assert reuse and changed_strata
print(dict(cases=cases,reused_nonzero_pair_credits=reuse,changed_global_admissions=changed_strata,absent_shadow_zero_credit=absent_checks))
