from itertools import product
from functools import lru_cache
from random import Random

def trace(q,r,L):
    v=q//3%3-1;j=q//9%3-1;k=q//27%3-1
    out=[r%3,r//3]
    while len(out)<L:out.append((j+k*(out[-2]-1)+v*(out[-1]-1)+1)%3)
    return out

def setup(vocab,qs,anchors):
    d=len(qs);L=len(anchors);T=[[trace(q,r,L) for r in range(9)] for q in qs]
    direct=[sum(1<<r for r,row in enumerate(T[i]) if all(a is None or a//3**i%3==x for a,x in zip(anchors,row))) for i in range(d)]
    masks=[];factors=[]
    for i in range(d):
        m=511
        for t,a in enumerate(anchors):
            if a is not None:m&=sum(1<<r for r,row in enumerate(T[i]) if row[t]==a//3**i%3)
        masks.append(m)
    assert masks==direct
    for i in reversed(range(d)):
        b=(vocab-1)//3**i%3
        factors.append([(r,sum(1<<t for t,x in enumerate(row) if x==b),sum(1<<t for t,x in enumerate(row) if x>b)) for r,row in enumerate(T[i]) if masks[i]>>r&1])
    initial=(1<<L)-1
    @lru_cache(None)
    def count(i,m):
        return 1 if i==d else sum(count(i+1,m&e) for _,e,g in factors[i] if not m&g)
    def unrank(k):
        assert 0<=k<count(0,initial)
        m=initial;out=[]
        for i in range(d):
            for r,e,g in factors[i]:
                if m&g:continue
                n=count(i+1,m&e)
                if k<n:out.append(r);m&=e;break
                k-=n
            else:raise AssertionError('unrank')
        return tuple(out)
    def rank(roots):
        m=initial;k=0
        for i,w in enumerate(roots):
            for r,e,g in factors[i]:
                if m&g:continue
                if r==w:m&=e;break
                k+=count(i+1,m&e)
            else:raise AssertionError('rank')
        return k
    def reconstruct(roots):
        return tuple(sum(T[i][r][t]*3**i for i,r in enumerate(reversed(roots))) for t in range(L))
    return masks,count,initial,unrank,rank,reconstruct

def main():
    rng=Random(369);checks=ranked=cases=0
    for _ in range(600):
        d=rng.randint(1,4);vocab=rng.randint(max(2,3**(d-1)+1),3**d);L=rng.randint(3,9)
        qs=[rng.randrange(81) for _ in range(d)]
        anchors=[rng.randrange(vocab) if rng.random()<.26 else None for _ in range(L)]
        masks,c,m,u,r,rec=setup(vocab,qs,anchors)
        expected=[]
        for roots in product(range(9),repeat=d):
            row=rec(roots);checks+=1
            if all(x<vocab and (a is None or x==a) for a,x in zip(anchors,row)):expected.append(roots)
        assert c(0,m)==len(expected)
        for i,root in enumerate(expected):assert u(i)==root and r(root)==i;ranked+=1
        cases+=1
    print('random cases',cases,'ambient roots',checks,'admitted rank/unrank',ranked)
    for qs in [[40]*7,[49]*7,[65,40,55,32,66,17,23]]:
        masks,c,m,u,r,rec=setup(2048,qs,[None]*64)
        n=c(0,m);states=c.cache_info().currsize
        for k in sorted(set([0,n//2,n-1])) if n else []:
            root=u(k);assert r(root)==k and max(rec(root))<2048
        print('large',qs,'count',n,'states incl terminal',states)
        if qs==[40]*7:assert n==2048**2
    # Simulate exact shared tile launch, including all tail lanes.
    groups=0;compares=0
    for B in (1,63,64,65,127,128,4096):
        d=7;L=64;qs=[rng.randrange(81) for _ in range(d)]
        rows=[[rng.randrange(2048) if rng.random()<.08 else None for _ in range(L)] for _ in range(B)]
        ref=[]
        T=[[trace(q,r,L) for r in range(9)] for q in qs]
        for row in rows:
            ref.extend(sum(1<<r for r,t in enumerate(T[i]) if all(a is None or a//3**i%3==x for a,x in zip(row,t))) for i in range(d))
        got=[None]*(B*d)
        for g in range(d*((B+63)//64)):
            i=g%d;tile=g//d;groups+=1
            support=[[sum(1<<r for r in range(9) if T[i][r][t]==x) for x in range(3)] for t in range(L)]
            for lane in range(64):
                b=tile*64+lane
                if b>=B:continue
                m=511
                for t,a in enumerate(rows[b]):
                    if a is not None:m&=support[t][a//3**i%3]
                    if m==0:break
                assert got[b*d+i] is None;got[b*d+i]=m
        assert got==ref;compares+=len(ref)
    print('tile groups',groups,'exact masks',compares)
if __name__=='__main__':main()
