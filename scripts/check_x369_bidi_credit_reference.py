"""Independent exact reference for X369 hybrid coefficient separator and joint token credit.
No Rust compiler or physical device is invoked. Original Leech-LILA: Anatolii Kornienko.
"""
from itertools import product
from collections import Counter
import random
from math import prod
T=(-1,0,1)
def bal(x): return (x+1)%3-1
# A generic finite junction: blocks (basis, equations), terms in labels,
# atoms are (is-variable, value). Compare original trace-fibre elimination
# with explicit shared coefficients and application-local factors.
def val(atom,z): return z[atom[1]] if atom[0] else atom[1]
def fn(b,c,x): return bal(sum(a*prod(x[i] for i in t) for a,t in zip(c,b)))
def loss(z,labels):
    s=0
    for terms,y,w in labels:
        if bal(sum(c*val(a,z) for c,a in terms))!=y:
            if w is None:return None
            s+=w
    return s
def original(n,blocks,labels):
    hist=Counter()
    for z in product(T,repeat=n):
        l=loss(z,labels)
        if l is None:continue
        k=1
        for basis,eqs in blocks:
            k*=sum(all(fn(basis,c,[val(a,z) for a in xs])==val(y,z) for xs,y in eqs) for c in product(T,repeat=len(basis)))
        if k:hist[l]+=k
    return min(hist.items()) if hist else None
# Independent local sparse-factor construction and elimination over trace and
# actual coefficient coordinates, including anchored and cyclic equations.
def dual(n,blocks,labels):
    fs=[];next_id=n
    for basis,eqs in blocks:
        cs=list(range(next_id,next_id+len(basis)));next_id+=len(cs)
        for xs,y in eqs:
            scope=sorted({a[1] for a in [*xs,y] if a[0]}|set(cs))
            rows={}
            for tup in product(T,repeat=len(scope)):
                z=dict(zip(scope,tup))
                if fn(basis,[z[i] for i in cs],[val(a,z) for a in xs])==val(y,z): rows[tup]=(0,1)
            fs.append((scope,rows))
        if not eqs:
            for i in cs:fs.append(([i],{(v,):(0,1) for v in T}))
    for terms,y,w in labels:
        scope=sorted({a[1] for _,a in terms if a[0]});rows={}
        for tup in product(T,repeat=len(scope)):
            l=loss(dict(zip(scope,tup)),[(terms,y,w)])
            if l is not None:rows[tup]=(l,1)
        fs.append((scope,rows))
    todo=set(range(next_id));peak=0;cost=0
    while todo:
        def scope_for(i):return set().union(*(set(s) for s,_ in fs if i in s))
        i=min(todo,key=lambda i:(len(scope_for(i)),i));todo.remove(i)
        bucket=[(s,r) for s,r in fs if i in s];fs=[(s,r) for s,r in fs if i not in s]
        scope=sorted(scope_for(i) if not bucket else set().union(*(set(s) for s,_ in bucket)))
        if not bucket:raise ValueError('unbound variable')
        peak=max(peak,len(scope));reduced=[v for v in scope if v!=i];out={}
        for tup in product(T,repeat=len(scope)):
            cost+=1;z=dict(zip(scope,tup));l,c=0,1
            for s,r in bucket:
                hit=r.get(tuple(z[v] for v in s))
                if hit is None:break
                l+=hit[0];c*=hit[1]
            else:
                key=tuple(z[v] for v in reduced);old=out.get(key)
                if old is None or l<old[0]:out[key]=(l,c)
                elif l==old[0]:out[key]=(l,c+old[1])
        fs.append((reduced,out))
    ans=(0,1)
    for _,r in fs:
        if () not in r:return None,peak,cost
        l,c=r[()];ans=(ans[0]+l,ans[1]*c)
    return ans,peak,cost
C=lambda x:(False,x);V=lambda x:(True,x)
rng=random.Random(369);cases=0
for _ in range(450):
    n=rng.randint(1,4);blocks=[];labels=[]
    for bi in range(rng.randint(1,2)):
        basis=rng.choice([[(),(0,)],[(0,),(1,)],[(0,1)],[(0,0),(1,)]])
        eqs=[]
        for _ in range(rng.randint(1,4)):
            atom=lambda:rng.choice([C(rng.choice(T)),V(rng.randrange(n))])
            eqs.append(([atom(),atom()],atom()))
        blocks.append((basis,eqs))
    # Ensure every trace variable is covered, with mixed soft/hard labels.
    for i in range(n):labels.append(([(1,V(i))],rng.choice(T),rng.choice([None,0,1,3])))
    assert original(n,blocks,labels)==dual(n,blocks,labels)[0]
    cases+=1
print('generic junction loss/count exact:',cases)
for n in [6,12,24,48,96]:
    blocks=[([(),(0,)], [([C(T[i%3])],V(i)) for i in range(n)])]
    labels=[([(1,V(i))],bal(1-T[i%3]),None) for i in range(n)]
    a,p,w=dual(n,blocks,labels);assert a==(0,1) and p==3
    print('shared contexts',n,'peak scope',p,'assignment checks',w)
# All local transition states and independent coefficients: branch-free
# total lift of selected port semantics, including ignored inactive values.
checks=0
for r,h,x,a,b,c,d,e in product(T,repeat=8):
    y=bal(a*bal(r*x)+b*bal(r*h)+c)
    t=bal(d*y+e*bal(r*h));new=bal(r*t+(1-r*r)*h);out=bal(r*y)
    if r==0: assert new==h and out==0
    else:
        actual_y=bal(a*(r*x)+b*(r*h)+c)
        actual_t=bal(d*actual_y+e*(r*h));assert new==bal(r*actual_t) and out==bal(r*actual_y)
    checks+=1
print('orientation and inactive history exact:',checks)
# Actual task test shape: two scalar experts; route coefficients, F/T,
# readout unknown, only endpoint labels. Compare branch-free vs selective.
fits=0;all_models=0;routes=Counter()
for p in product(T,repeat=7):
    a,b,c,d,r0,r1,z=p
    good=True;g2=True
    for x in [-1,1]:
        r=[bal(r0*x),bal(r1*x)];h=[0,1]
        ys=[];hs=[];ref=h[:]
        for i,(u,v) in enumerate([(a,b),(c,d)]):
            y=bal(u*r[i]*x);t=bal(v*y);hs.append(bal(r[i]*t+(1-r[i]**2)*h[i]));ys.append(bal(r[i]*y))
            if r[i]:ref[i]=bal(r[i]*v*bal(u*r[i]*x))
        good &= any(r) and bal(z*hs[0])==x
        g2 &= any(r) and bal(z*ref[0])==x
    assert good==g2
    all_models+=1
    if good:fits+=1;routes[r0,r1]+=1;assert r0!=0
assert fits==216 and all_models==2187,(fits,all_models)
print('joint endpoint family:',fits,'of',all_models,'models; route patterns',len(routes))
