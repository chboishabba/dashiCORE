"""Integer reference for the fused sparse device repair transaction.
No GPU, no shader compilation. Compare forward contraction to backward
min-plus and small exhaustive original root tuples.
"""
from itertools import product
from random import Random
from check_x369_collective_reference import trace, solve, reconstruct

CAP=64

def geometry(qs,L,vocab):
    T=[[trace(q,r,L) for r in range(9)] for q in qs]
    obs=[];seams=[]
    for i,rows in enumerate(T):
        bound=(vocab-1)//3**i%3
        obs.append([[sum(1<<t for t,x in enumerate(row) if x==a) for a in range(3)] for row in rows])
        seams.append([(sum(1<<t for t,x in enumerate(row) if x==bound),
                       sum(1<<t for t,x in enumerate(row) if x>bound)) for row in rows])
    return T,obs,seams

def forward(seams,masks,old,cap=CAP):
    d=len(seams);oldcode=sum(r*9**i for i,r in enumerate(old))
    if not all(masks):return (2,0,0,oldcode)
    if all(m>>r&1 for m,r in zip(masks,old)):return (1,0,1,oldcode)
    states={(1<<64)-1:(0,1,0)}
    for i in reversed(range(d)):
        nxt={}
        for key,(cost,count,code) in states.items():
            for r,(eq,gt) in enumerate(seams[i]):
                if not masks[i]>>r&1 or key&gt:continue
                k=key&eq;v=(cost+int(r!=old[i]),count,9*code+r)
                if k not in nxt:
                    if len(nxt)==cap:return (3,0,0,oldcode)
                    nxt[k]=v
                elif v[0]<nxt[k][0]:nxt[k]=v
                elif v[0]==nxt[k][0]:nxt[k]=(v[0],v[1]+nxt[k][1],min(v[2],nxt[k][2]))
        if not nxt:return (2,0,0,oldcode)
        states=nxt
    cost=min(v[0] for v in states.values())
    best=[v for v in states.values() if v[0]==cost]
    return (1,cost,sum(v[1] for v in best),min(v[2] for v in best))

def transaction(qs,L,vocab,masks,old,requests,cap=CAP):
    T,obs,seams=geometry(qs,L,vocab);d=len(qs);out=[];stopped=False
    assert max(reconstruct(T,old))<vocab
    for pos,token in requests:
        code=sum(r*9**i for i,r in enumerate(old))
        if stopped:out.extend((0,0,0,code));continue
        nm=[masks[i]&sum(1<<r for r in range(9) if obs[i][r][token//3**i%3]>>pos&1) for i in range(d)]
        direct=[masks[i]&sum(1<<r for r in range(9) if T[i][r][pos]==token//3**i%3) for i in range(d)]
        assert nm==direct
        z=forward(seams,nm,old,cap);back=solve(T,nm,old,vocab)
        if z[0]==1:
            assert back is not None
            roots=tuple(z[3]//9**i%9 for i in range(d))
            assert (z[1],z[2],roots)==back
            assert max(reconstruct(T,roots))<vocab
            old,masks=roots,nm
        elif z[0]==2:assert back is None
        else:assert z[0]==3
        if z[0]!=1:stopped=True;assert z[3]==code
        out.extend(z)
    return out

def emulate(p):
    assert p['schema']=='x369.block-repair.v1' and p['digits']==7 and p['vocab']==2048
    R=p['rounds'];data=p['data'];qs=data[2:9];rows=[]
    for b in range(p['blocks']):
        at=9+b*(8+2*R);code=data[at];masks=data[at+1:at+8]
        old=tuple(code//9**i%9 for i in range(7))
        req=[tuple(data[at+8+2*i:at+10+2*i]) for i in range(R)]
        rows.append(transaction(qs,p['length'],p['vocab'],masks,old,req))
    return rows

def main():
    rng=Random(369);bits=queries=ambient=large=refusals=0;statuses=[0]*4
    for q in range(81):
        for L in (3,32,33,64):
            T,O,S=geometry([q],L,3)
            for r,t,a in product(range(9),range(L),range(3)):
                # Mirror the two u32 words in GLSL, especially t=31/32/63.
                word=(O[0][r][a]>>(32*(t//32)))&0xffffffff
                assert bool(word&(1<<(t%32)))==(T[0][r][t]==a);bits+=1
    for _ in range(400):
        d=rng.randint(1,3);L=rng.randint(3,9);vocab=rng.randint(max(2,3**(d-1)+1),3**d)
        qs=[rng.randrange(81) for _ in range(d)];T,O,S=geometry(qs,L,vocab)
        valid=[]
        for roots in product(range(9),repeat=d):
            row=reconstruct(T,roots);ambient+=1
            if max(row)<vocab:valid.append((roots,row))
        if not valid:continue
        old,row=rng.choice(valid);masks=[511]*d
        for t in rng.sample(range(L),min(L,4)):
            token=rng.choice(valid)[1][t];nm=[masks[i]&sum(1<<r for r in range(9) if T[i][r][t]==token//3**i%3) for i in range(d)]
            z=forward(S,nm,old);queries+=1
            admitted=[]
            for roots,row in valid:
                if all(m>>r&1 for m,r in zip(nm,roots)):
                    admitted.append((sum(a!=b for a,b in zip(roots,old)),sum(r*9**i for i,r in enumerate(roots)),roots))
            if not admitted:assert z[0]==2;break
            best=min(admitted);assert z==(1,best[0],sum(v[0]==best[0] for v in admitted),best[1]);old=best[2];masks=nm
    for _ in range(150):
        L=rng.choice([3,16,32,33,64]);qs=[rng.randrange(81) for _ in range(7)]
        T,O,S=geometry(qs,L,2048)
        seed=solve(T,[511]*7,tuple(rng.randrange(9) for _ in range(7)),2048)
        if seed is None:continue
        old=seed[2];req=[(p,rng.randrange(2048)) for p in rng.sample(range(L),min(L,8))]
        z=transaction(qs,L,2048,[511]*7,old,req);large+=1
        for s in z[::4]:statuses[s]+=1
        # Artificial tiny cap is a negative control, not the deployed cap.
        q=transaction(qs,L,2048,[511]*7,old,req,cap=1)
        refusals+=q[::4].count(3)
    # Explicit transactional empty and tail statuses.
    z=transaction([40]*7,5,2048,[511]*7,(0,)*7,[(0,2047),(2,0),(3,1093)])
    assert z[::4]==[1,2,0] and z[3]==z[7]==z[11]
    assert refusals>0
    print(dict(packed_observation_checks=bits,ambient_root_checks=ambient,small_minimum_queries=queries,
        wide_transactions=large,wide_status_counts=statuses,tiny_cap_refusals=refusals))

if __name__=='__main__':main()
