"""Independent exact retained-credit reference, not compiled Rust acceptance."""
from itertools import product
from random import Random
from collections import defaultdict
T=(-1,0,1)
def bal(x):return (x+1)%3-1

def table(scope,fn):
    scope=tuple(sorted(set(scope)))
    rows={}
    for key in product(T,repeat=len(scope)):
        y=fn(dict(zip(scope,key)))
        if y is not None:rows[key]=y
    return scope,rows

def score(factors,c):
    loss=0
    for s,r in factors:
        v=r.get(tuple(c[i] for i in s))
        if v is None:return None
        loss+=v
    return loss

def join(a,b):
    s,r=a;t,u=b;out=tuple(sorted(set(s)|set(t)));rows={}
    for x in product(T,repeat=len(out)):
        z=dict(zip(out,x));v=r.get(tuple(z[i] for i in s));w=u.get(tuple(z[i] for i in t))
        if v is not None and w is not None:rows[x]=v+w
    return out,rows

def project(factors,trace):
    fs=list(factors)
    for i in trace:
        bucket=[f for f in fs if i in f[0]];fs=[f for f in fs if i not in f[0]]
        assert bucket
        joint=bucket[0]
        for f in bucket[1:]:joint=join(joint,f)
        s,r=joint;j=s.index(i);out={}
        for x,v in r.items():
            k=x[:j]+x[j+1:]
            assert k not in out, 'deterministic trace should have one completion'
            out[k]=v
        fs.append((s[:j]+s[j+1:],out))
    return fs

def simplify(f):
    s,r=f
    for i in reversed(range(len(s))):
        g=defaultdict(list)
        for key,v in r.items():g[key[:i]+key[i+1:]].append(v)
        if g and all(len(v)==3 and len(set(v))==1 for v in g.values()):
            s=s[:i]+s[i+1:];r={k:v[0] for k,v in g.items()}
    return s,r

def accumulate(bank,fs):
    out=dict(bank)
    for f in fs:
        while True:
            f=simplify(f);s,r=f
            if s not in out:out[s]=r;break
            f=join((s,out.pop(s)),f)
    return out

# Each operation output is a fresh trace. Operands are either constants
# or previously defined trace/learned coordinates. Independent brute
# execution uses original chronological operations, not factor tables.
def val(a,z):return a[1] if a[0]=='c' else z[a[1]]
def factors(n,ops,labels):
    fs=[]
    for i,(c,x,d) in enumerate(ops,n):
        scope=[c,d,i]+([x[1]] if x[0]=='v' else [])
        fs.append(table(scope,lambda z,c=c,x=x,d=d,i=i:0 if z[i]==bal(z[c]*val(x,z)+z[d]) else None))
    for i,y,w in labels:fs.append(table([i],lambda z,i=i,y=y,w=w:0 if z[i]==y else w))
    return fs

def direct(c,ops,labels):
    z=dict(enumerate(c));n=len(c)
    for i,(a,x,d) in enumerate(ops,n):z[i]=bal(z[a]*val(x,z)+z[d])
    l=0
    for i,y,w in labels:
        if z[i]!=y:
            if w is None:return None
            l+=w
    return l

def run():
    rng=Random(369);checks=windows=0;max_rows=0
    for _ in range(120):
        n=3;bank={};history=[];members=list(product(T,repeat=n))
        for step in range(5):
            ops=[]
            for i in range(3):
                a,d=rng.randrange(n),rng.randrange(n)
                x=rng.choice([('c',rng.choice(T))]+[('v',j) for j in range(n,n+i)])
                ops.append((a,x,d))
            labels=[(n+2,rng.choice(T),rng.choice([None,1,2,3]))]
            if step%2:labels.append((n,rng.choice(T),2))
            fs=project(factors(n,ops,labels),range(n,n+len(ops)))
            new=accumulate(bank,fs);candidate=history+[(ops,labels)]
            viable=False
            for c in members:
                losses=[direct(c,*w) for w in candidate]
                expected=None if None in losses else sum(losses)
                actual=score(list(new.items()),c)
                assert actual==expected,(c,actual,expected)
                viable|=actual is not None;checks+=1
            if viable:bank=new;history=candidate
            windows+=1;max_rows=max(max_rows,sum(len(r) for r in bank.values()))
    # Do not discard earlier nonoptima: later evidence reverses the winner.
    b={};losses=[]
    for y,w in [(1,1),(-1,3)]:
        b=accumulate(b,[table([0],lambda z:0 if z[0]==y else w)])
        losses.append([score(list(b.items()),(t,)) for t in T])
    assert losses==[[1,1,0],[1,4,3]]
    # 4096 repeated observations, same three persistent rows; no trace replay.
    b={}
    for i in range(4096):b=accumulate(b,[table([0],lambda z:0 if z[0]==1 else 1)])
    assert sum(len(r) for r in b.values())==3 and score(list(b.items()),(-1,))==4096
    print('projected windows',windows,'complete member loss comparisons',checks,'max retained rows',max_rows)
    print('winner reversal',losses,'repeated windows',4096,'retained rows',3)
if __name__=='__main__':run()
