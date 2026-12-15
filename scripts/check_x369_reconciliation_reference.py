import itertools,random,struct,math
import numpy as np
from collections import Counter
# Independent integer-only implementation of raw sign projection.
def sign(raw,e,f):
    if raw>>(e+f+1): raise ValueError('width')
    exp=raw>>f&((1<<e)-1); frac=raw&((1<<f)-1)
    if exp==(1<<e)-1: raise ValueError('nonfinite')
    return 0 if exp==frac==0 else (-1 if raw>>(e+f) else 1)
r=random.Random(369);finite=nonfinite=0
for e,f,fmt in [(8,23,'f'),(11,52,'d')]:
    n=e+f+1; mask=(1<<n)-1; E=(1<<e)-1
    edge=[0,1,(1<<f)-1,1<<f,((E-1)<<f)|((1<<f)-1),E<<f,(E<<f)|1,(E<<f)|(1<<(f-1))]
    for raw in edge+[x|(1<<(n-1)) for x in edge]+[r.getrandbits(n) for _ in range(32768)]:
        v=struct.unpack('>'+fmt,raw.to_bytes(n//8,'big'))[0]
        if not math.isfinite(v):
            try:sign(raw,e,f)
            except ValueError:nonfinite+=1
            else:raise AssertionError(raw)
        else:
            assert sign(raw,e,f)==(v>0)-(v<0);finite+=1
print('sign finite',finite,'special refusals',nonfinite)
D=np.array([[0,1,-1],[1,0,-1],[0,-1,-1]],dtype=np.int64)
V=np.array([[1,a,a*a] for a in [-1,0,1]],dtype=np.int64)
assert np.array_equal(V@D.T%3,np.eye(3,dtype=np.int64))
T=np.array(list(itertools.product(range(-1,2),repeat=9)),dtype=np.int64).reshape(-1,3,3)
C=(D.T@T@D)%3
U=(V@C@V.T)%3
assert np.array_equal(U,T%3)
assert len(set(map(tuple,C.reshape(-1,9))))==19683
print('binary tables',len(T),'pointwise comparisons',T.size)
# Actual consumer counterexample with training only at (1,0) and (0,1).
pts=list(itertools.product(range(-1,2),repeat=2));m=[(a-b+1)%3-1 for a,b in pts];o=[(a>b)-(a<b) for a,b in pts]
A=list(itertools.product(range(-1,2),repeat=2));bal=lambda x:(x+1)%3-1
fit=[(a,b) for a,b in A if a==1 and b==-1];assert {bal(-a+b) for a,b in fit}=={1}
partial=[(a,b) for a,b in A if a==1];assert {bal(-a+b) for a,b in partial}=={-1,0,1}
# Direct repair from observed ordered-comparison table: min support of reduced polynomial,
# not restoring a magnitude. Fit from eight rows, retain all admissible completions.
idx=pts.index((-1,1));train=[i for i in range(9) if i!=idx];arr=T.reshape(-1,9)
fit=arr[np.all(arr[:,train]==np.array(o)[train],axis=1)]
assert len(fit)==3 and set(fit[:,idx])=={-1,0,1}
# An independently declared antisymmetry intervention determines the missing cell.
rev=pts.index((1,-1));fit=fit[fit[:,idx]==-fit[:,rev]]
assert len(fit)==1 and fit[0,idx]==-1
print('consumer obstruction: modular vs ordered',sum(a!=b for a,b in zip(m,o)),'cells; 8 observations -> 3 completions; antisymmetry -> 1')
# Role transport discovery under all compatible affine completions.
perms=list(itertools.permutations(range(2)))
for symmetric in (False,True):
    left=(1,1) if symmetric else (1,-1)
    right=(1,1) if symmetric else (-1,1)
    admissible=[]
    for perm in perms:
        if any(all(c[j]==left[j] for j in range(2)) and all(c[perm.index(j)]==right[j] for j in range(2)) for c in A):
            admissible.append(perm)
    assert admissible==(perms if symmetric else [(1,0)])
print('role binding: reversed unique; symmetric unresolved')
# Task-interface reference: route and identity readout learned by exact
# reduced unary polynomial interpolation, not precomputed decisions.
route_values=np.array([[1,0],[0,0],[0,1]],dtype=np.int64)
route_coef=D.T@route_values%3
readout_coef=D.T@np.array([-1,0,1])%3
h=[(0,0),(0,1)];codes={10:(-1,0),11:(1,0),12:(0,1)}
for token,expert in ((10,0),(11,1)):
    x=codes[token];rr=np.array([1,x[0],x[0]**2])@route_coef%3
    assert list(np.flatnonzero(rr))==[expert]
    before=h[:];h[expert]=x;assert h[1-expert]==before[1-expert]
    code=tuple(bal(int(np.array([1,t,t*t])@readout_coef)) for t in x)
    assert code==x and all(t in (-1,0,1) for field in h for t in field)
assert not np.any(np.array([1,0,0])@route_coef%3)
print('native task interface reference: two routed tokens; inactive state preserved; empty route refused')
