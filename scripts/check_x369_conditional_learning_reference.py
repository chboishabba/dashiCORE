"""Independent exact reference and brute oracle; not native Rust/GPU acceptance."""
from functools import lru_cache
from itertools import product
import numpy as np

F0 = ((), (0,), (1,))
T0 = ((), (0,), (1,), (2,))
F1, T1 = F0 + ((0, 1),), T0 + ((0, 1),)

@lru_cache(None)
def features(basis, x):
    return tuple(int(np.prod([x[i] for i in term], dtype=np.int64)) % 3 for term in basis)

def restrict(rows, q, y):
    a = list(q) + [y]; k = len(q)
    for r in rows:
        p = next(i for i in range(k) if r[i]); v = a[p]
        a = [(x-v*z) % 3 for x,z in zip(a,r)]
    p = next((i for i in range(k) if a[i]), None)
    if p is None:
        return rows if not a[-1] else None
    a = tuple(x*a[p] % 3 for x in a)
    out = [tuple((x-r[p]*z) % 3 for x,z in zip(r,a)) for r in rows] + [a]
    return tuple(sorted(out, key=lambda r: next(i for i in range(k) if r[i])))

def partition(bank, word, F, T, target=None):
    cur = [(f,t,0) for f,t in bank]; tests = 0; peak = len(cur)
    for i,x in enumerate(word):
        nxt = []; last = i+1 == len(word)
        for f,t,h in cur:
            for y in ((target,) if last and target is not None else range(3)):
                tests += 1; a = restrict(f, features(F,(x,h)), y)
                if a is None: continue
                if last: nxt.append((a,t,y)); continue
                for z in range(3):
                    tests += 1; b = restrict(t, features(T,(h,x,y)), z)
                    if b is not None: nxt.append((a,b,z))
        cur = nxt; peak = max(peak,len(cur))
    return cur,tests,peak

def size(bank,F,T):
    return sum(3**(len(F)+len(T)-len(f)-len(t)) for f,t in bank)

@lru_cache(None)
def coefficients(k):
    return np.array(list(product(range(3), repeat=k)),dtype=np.int64)

def mask(bank,F,T):
    coefs = coefficients(len(F)+len(T)); count = np.zeros(len(coefs),np.int32)
    for f,t in bank:
        a = np.ones(len(coefs),bool)
        for rows,c in ((f,coefs[:,:len(F)]),(t,coefs[:,len(F):])):
            for r in rows: a &= (c @ r[:-1])%3 == r[-1]
        count += a
    assert np.max(count,initial=0)<=1
    return count>0

@lru_cache(None)
def brute(word,F,T):
    c = coefficients(len(F)+len(T)); h = np.zeros(len(c),np.int64)
    def eval_(basis,coef,x):
        return sum(coef[:,i]*np.prod([x[j] for j in term],axis=0,dtype=np.int64) if term else coef[:,i] for i,term in enumerate(basis))%3
    for a in word:
        x = np.full(len(c),a,np.int64)
        y = eval_(F,c[:,:len(F)],(x,h)); h = eval_(T,c[:,len(F):],(h,x,y))
    return y

def query(bank,word,F,T,live):
    parts,_,_ = partition(bank,word,F,T)
    counts = [size([(f,t) for f,t,z in parts if z==y],F,T) for y in range(3)]
    assert counts == np.bincount(brute(word,F,T)[live],minlength=3).tolist()
    return counts

def campaign(train,F,T,teacher=None):
    bank=[((),())]; live=np.ones(len(coefficients(len(F)+len(T))),bool); work=0; peak=1; rows=[]
    for w,y in train:
        if teacher is not None: y=int(brute(w,F,T)[teacher])
        ret,c,p=partition(bank,w,F,T,y); bank=[(f,t) for f,t,_ in ret]; live &= brute(w,F,T)==y
        assert np.array_equal(mask(bank,F,T),live) and size(bank,F,T)==live.sum()
        work+=c; peak=max(peak,p); rows.append((int(live.sum()),len(bank),c,p))
    return bank,live,work,peak,rows

pairs=tuple(w for w in product(range(3),repeat=2) if w!=(2,2))
train=[(w,sum(w)%3) for w in pairs]+[((0,),0),((1,),1),((2,),2),((1,0,0),1),((0,1,0),1),((1,1,0),2),((2,0,1),0)]
bank,live,work,peak,rows=campaign(train,F1,T1)
assert (work,peak,len(bank),size(bank,F1,T1))==(600,57,2,6)
assert [(len(F1)-len(f),len(T1)-len(t)) for f,t in bank]==[(0,1)]*2
for w in product(range(3),repeat=3): query(bank,w,F1,T1,live)
b8,l8,_,_,_=campaign(train[:8],F1,T1)
assert query(b8,(2,2),F1,T1,l8)==[0,162,0]
assert all(query(b8,(1,0,0),F1,T1,l8))
print('original',rows,'tests',work,'peak',peak,'longer-word counts',query(b8,(1,0,0),F1,T1,l8),flush=True)

rng=np.random.default_rng(42); work=peak=0
for trial in range(24):
    teacher=int(rng.integers(3**9)); words=[tuple(map(int,rng.integers(0,3,size=int(rng.integers(1,5))))) for _ in range(6)]
    bank,live,c,p,_=campaign([(w,0) for w in words],F1,T1,teacher);work+=c;peak=max(peak,p)
    for _ in range(3): query(bank,tuple(map(int,rng.integers(0,3,size=int(rng.integers(1,5))))),F1,T1,live)
print('randomized',144,'survivor sets',72,'prediction cardinalities',work,'tests',peak,'peak',flush=True)

levels=((F0,T0),(F1,T0),(F1,T1))
for kind in ('addition','multiplication'):
    train=[(w,(sum(w) if kind=='addition' else w[0]*w[1])%3) for w in pairs]
    level=0;F,T=levels[level];bank=[((),())];live=np.ones(3**(len(F)+len(T)),bool);work=0;peak=1;lift=[]
    for i,(w,y) in enumerate(train):
        parts,c,p=partition(bank,w,F,T,y);work+=c;peak=max(peak,p);live &= brute(w,F,T)==y
        if not parts:
            assert not live.any()
            level+=1;F,T=levels[level];lift.append(i+1)
            bank,live,c,p,_=campaign(train[:i+1],F,T);work+=c;peak=max(peak,p)
        else: bank=[(f,t) for f,t,_ in parts]
        assert np.array_equal(mask(bank,F,T),live)
    assert query(bank,(2,2),F,T,live)==[0,54,0]
    assert (level,work,lift)==((0,350,[]) if kind=='addition' else (1,884,[5]))
    print(kind,'level',level,'lift',lift,'tests',work,'peak',peak,'heldout forced',flush=True)

F=tuple((0,)*i+(1,)*j for i,j in product(range(3),repeat=2))
T=tuple((0,)*i+(1,)*j+(2,)*k for i,j,k in product(range(3),repeat=3))
parts,c,p=partition([((),())],(0,),F,T,1)
assert c==p==1 and size([(f,t) for f,t,_ in parts],F,T)==3**35
print('full basis',3**36,'->',3**35,'one consistency test')
