"""Independent finite reference for monotone affine block repair; no GPU."""
from functools import lru_cache
from itertools import product
from random import Random


def trace(q,r,L):
    v=q//3%3-1;j=q//9%3-1;k=q//27%3-1
    x=[r%3,r//3]
    while len(x)<L:x.append((j+k*(x[-2]-1)+v*(x[-1]-1)+1)%3)
    return tuple(x)


def equations(q,L):
    v=q//3%3;j=q//9%3;k=q//27%3
    v=(v+2)%3;k=(k+2)%3;c=(j+6-v-k)%3
    rows=[(1,0,0),(0,1,0)]
    while len(rows)<L:
        x,y=rows[-2:]
        rows.append(tuple((k*a+v*b+(c if i==2 else 0))%3 for i,(a,b) in enumerate(zip(x,y))))
    return rows


def evaluate(eq,r):
    a,b,c=eq
    return (a*(r%3)+b*(r//3)+c)%3


def reconstruct(T,roots):
    return tuple(sum(T[i][r][t]*3**i for i,r in enumerate(roots)) for t in range(len(T[0][0])))


def solve(T,masks,old,vocab):
    d=len(T);L=len(T[0][0]);factors=[]
    for i in reversed(range(d)):
        bound=(vocab-1)//3**i%3
        factors.append([(r,sum(1<<t for t,x in enumerate(row) if x==bound),
            sum(1<<t for t,x in enumerate(row) if x>bound),int(r!=old[i]))
            for r,row in enumerate(T[i]) if masks[i]>>r&1])
    @lru_cache(None)
    def opt(i,m):
        if i==d:return (0,1,())
        best=None
        for r,e,g,c in factors[i]:
            if m&g:continue
            z=opt(i+1,m&e)
            if z is None:continue
            value=(c+z[0],z[1],(r,)+z[2])
            if best is None or value[0]<best[0]:best=value
            elif value[0]==best[0]:best=(best[0],best[1]+value[1],best[2])
        return best
    ans=opt(0,(1<<L)-1)
    return None if ans is None else (ans[0],ans[1],tuple(reversed(ans[2])))


def main():
    rng=Random(369);affine=ambient=queries=successful=empty=unchanged=0
    for q,r in product(range(81),range(9)):
        for L in (3,8,64):
            assert tuple(evaluate(e,r) for e in equations(q,L))==trace(q,r,L)
            affine+=L
    for _ in range(500):
        d=rng.randint(1,3);L=rng.randint(3,9);vocab=rng.randint(max(2,3**(d-1)+1),3**d)
        qs=[rng.randrange(81) for _ in range(d)]
        T=[[trace(q,r,L) for r in range(9)] for q in qs]
        eq=[equations(q,L) for q in qs]
        all_rows=[]
        for roots in product(range(9),repeat=d):
            row=reconstruct(T,roots);ambient+=1
            if max(row)<vocab:all_rows.append((roots,row))
        if not all_rows:continue
        old,current=rng.choice(all_rows);anchors=[None]*L;masks=[511]*d
        for t in rng.sample(range(L),min(4,L)):
            value=rng.choice(all_rows)[1][t] if rng.random()<.7 else rng.randrange(vocab)
            trial=anchors[:];trial[t]=value
            nm=[masks[i]&sum(1<<r for r in range(9) if evaluate(eq[i][t],r)==value//3**i%3) for i in range(d)]
            for i in range(d):
                direct=sum(1<<r for r,row in enumerate(T[i]) if all(a is None or a//3**i%3==x for a,x in zip(trial,row)))
                assert nm[i]==direct
            z=solve(T,nm,old,vocab);queries+=1
            admitted=[(sum(a!=b for a,b in zip(roots,old)),tuple(reversed(roots)),roots,row) for roots,row in all_rows if all(a is None or a==x for a,x in zip(trial,row))]
            if not admitted:
                assert z is None;empty+=1;continue
            best=min(admitted);count=sum(x[0]==best[0] for x in admitted)
            assert z==(best[0],count,best[2]);successful+=1
            if z[0]==0:assert z[2]==old and z[1]==1;unchanged+=1
            old,current=best[2],best[3];anchors,masks=trial,nm
    print(dict(affine_endpoint_checks=affine,ambient_roots=ambient,repair_queries=queries,successful=successful,empty=empty,zero_change=unchanged))

if __name__=='__main__':main()
