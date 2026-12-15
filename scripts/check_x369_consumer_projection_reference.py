"""Exact reduced coefficient projection of the actual transported panel.
All-missing support is a control, not a semantic inference or native timing.
Original Leech-LILA: Anatolii Kornienko; DASHI integration.
"""
from itertools import product
from collections import Counter
from functools import reduce
T=(-1,0,1)
def bal(x): return (x+1)%3-1
def const(t): return {():t} if t else {}
def var(i): return {(i,):1}
def add(*ps):
    out={}
    for p in ps:
        for m,c in p.items():
            t=bal(out.get(m,0)+c)
            if t:out[m]=t
            else:out.pop(m,None)
    return out
def mul(a,b):
    out={}
    for m,c in a.items():
        for n,d in b.items():
            k=tuple(i for i,e in sorted(Counter(m+n).items()) for _ in range(1+(e-1)%2))
            t=bal(out.get(k,0)+c*d)
            if t:out[k]=t
            else:out.pop(k,None)
    return out
def times(*ps):return reduce(mul,ps,const(1))
def neg(p):return {m:-c for m,c in p.items()}
def ev(p,v):
    return bal(sum(c*reduce(lambda x,i:x*v[i],m,1) for m,c in p.items()))
def deps(p):return {i for m in p for i in m}
# Actual per-consumer equation at two transitions, for the 384-site chart.
# IDs 0..9: r, a,b,t0,t1, A,B,U1,e,f. Capital denotes prior neighboring site.
# IDs 10..13: support coefficients, deliberately retained but inactive.
r,a,b,t0,t1,A,B,U1,e,f,cs,ds,CS,DS=map(var,range(14))
R2=mul(r,r)
def F(a,b,c,d,x,s):return add(a,times(b,r,const(x)),times(c,r,const(s)),times(d,R2,const(x*s)))
def blend(v,h):return add(mul(r,v),mul(add(const(1),neg(R2)),h))
def pair(x,xn,x2):
    h=blend(mul(t1,F(a,b,cs,ds,x,0)),{})
    H=blend(mul(U1,F(A,B,CS,DS,xn,0)),{})
    z=blend(add(times(t0,r,H),mul(t1,F(a,b,cs,ds,x2,0))),h)
    return add(e,mul(f,h)),add(e,mul(f,z))
# All lexical trit triples, maximal dependency and row envelope.
worst=[0,0]
for x,xn,x2 in product(T,repeat=3):
    p,q=pair(x,xn,x2)
    assert not ((deps(p)|deps(q)) & set(range(10,14)))
    worst=[max(worst[0],len(deps(p))),max(worst[1],len(deps(q))) ]
assert worst==[6,10],worst
p,q=pair(-1,-1,1)
assert len(deps(q))==10
checks=0
for v in product(T,repeat=10):
    R,a0,b0,t00,t10,A0,B0,U10,e0,f0=v
    # Actual packed route contract, including inactive case.
    h=bal(R*t10*bal(a0-b0*R))
    H=bal(R*U10*bal(A0-B0*R))
    z=bal(R*bal(t00*R*H+t10*bal(a0+b0*R))+(1-R*R)*h)
    assert ev(p,v)==bal(e0+f0*h)
    assert ev(q,v)==bal(e0+f0*z)
    checks+=2
print('all-missing lexical triples',27,'full coefficient endpoint comparisons',checks)
print('max endpoint coefficient scopes',worst,'one-step rows',3**worst[0],'two-step rows',3**worst[1])
print('seven digits raw endpoint row upper bound',7*sum(3**s for s in worst),'plus hard guards (4 rows)')
print('two-step polynomial',q)
