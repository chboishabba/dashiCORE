"""Exact event projections and fused-proposal reference, not device execution."""
from collections import Counter, defaultdict
from itertools import product
from random import Random
from pathlib import Path
import argparse, importlib.util
NIL=2**32-1

def digit(bank,f):
    b,j=f
    return 3 if bank[b]==NIL else bank[b]//3**j%3

def mode(c):
    return min(c,key=lambda y:(-c[y],y)) if sum(c.values())>=2 else None

def leaves(rows,f):
    c=[Counter() for _ in range(4)]
    for bank,base,y,g,n in rows:c[digit(bank,f)][y]+=n
    return tuple(mode(v) for v in c[:3])

def score(base,pred,y,n):
    return (n*(pred==y),n*(base==y),n) if pred!=base else (0,0,0)

def sums(rows):
    out=[0,0,0]
    for r in rows:
        for i in range(3):out[i]+=r[i]
    return tuple(out)

def direct(rows,f,l,parent=None):
    return sums(score(b if parent is None else parent,
        l[k] if k<3 and l[k] is not None else (b if parent is None else parent),y,n)
        for bank,b,y,g,n in rows for k in [digit(bank,f)])

def projection(rows,f,kind,leaf=None):
    c=Counter()
    for bank,b,y,g,n in rows:
        k=digit(bank,f)
        if kind==0:c[k,y]+=n
        elif kind==1:c[k,(b<<16)|y]+=n
        elif k==leaf:c[g,(b<<16)|y]+=n
    return c

def from_fit(c):
    return tuple(mode(Counter({y:n for (k,y),n in c.items() if k==i})) for i in range(3))

def from_signed(c,l,parent):
    return sums(score(b if parent is None else parent,
        l[k] if k<3 and l[k] is not None else (b if parent is None else parent),y,n)
        for (k,p),n in c.items() for b,y in [(p>>16,p&65535)])

def from_confirmation(c,target,parent):
    grouped=defaultdict(list)
    for (g,p),n in c.items():grouped[g].append(score(p>>16 if parent is None else parent,target,p&65535,n))
    return {g:sums(v) for g,v in grouped.items()}

def direct_confirmation(rows,f,leaf,target,parent):
    grouped=defaultdict(list)
    for bank,b,y,g,n in rows:
        if digit(bank,f)==leaf:grouped[g].append(score(b if parent is None else parent,target,y,n))
    return {g:sums(v) for g,v in grouped.items()}

def packed(row,validation):
    bank,b,y,g,n=row
    a=(*bank,b if validation else NIL,NIL,NIL)
    z=sum((65536 if x==NIL else x)<<(17*i) for i,x in enumerate(a))
    return [(z>>(32*i))&NIL for i in range(3)]+[((z>>96)&63)|0x80000080|(64 if validation else 0),y,n]

def unpack(r,i):
    z=r[0]|r[1]<<32|r[2]<<64|(r[3]&63)<<96
    v=(z>>(17*i))&0x1ffff
    return NIL if v==65536 else v

def fused(rows,feature):
    # Independent sorted-stream implementation of the device kernel.
    b,j=feature
    order=sorted(range(len(rows)),key=lambda i:(digit(tuple(unpack(rows[i],k) for k in range(3)),feature),rows[i][4],i))
    ordered=[(digit(tuple(unpack(rows[i],k) for k in range(3)),feature),rows[i][4],rows[i][5],bool(rows[i][3]&64)) for i in order]
    from itertools import groupby
    l=[None]*3
    for k,rs in groupby(ordered,key=lambda r:r[0]):
        mass=hits=0;chosen=None
        for y,vs in groupby(rs,key=lambda r:r[1]):
            n=sum(n for _,_,n,val in vs if not val)
            mass+=n
            if n>hits:hits=n;chosen=y
        if k<3 and mass>=2:l[k]=chosen
    result=[]
    for r in rows:
        if not r[3]&64:continue
        k=digit(tuple(unpack(r,i) for i in range(3)),feature);base=unpack(r,3)
        pred=l[k] if k<3 and l[k] is not None else base
        result.append(score(base,pred,r[4],r[5]))
    return sums(result)

def fixture(rng,vocab,n,group_start):
    return [(tuple(NIL if rng.randrange(5)==0 else b+3*rng.randrange((vocab-1-b)//3+1) for b in range(3)),rng.randrange(vocab),rng.randrange(vocab),group_start+i%15,rng.randrange(1,8)) for i in range(n)]

def run():
    rng=Random(369);fit_n=signed_n=confirm_n=fused_n=rebased_n=0
    for vocab,d in ((27,3),(81,4),(2048,7),(65536,11)):
        fs=list(product(range(3),range(d)))
        for trial in range(20):
            old=fixture(rng,vocab,130,0);new=fixture(rng,vocab,47,15)
            root=fs[trial%len(fs)]
            for branch in [None,0,1,2]:
                sub=lambda rs:[r for r in rs if branch is None or digit(r[0],root)==branch]
                for f in fs:
                    role=lambda rs,k:[r for r in sub(rs) if (r[3]%5>=2 if k==0 else r[3]%5==k-1)]
                    fit0,fit1=role(old,0),role(new,0);disc0,disc1=role(old,1),role(new,1);conf0,conf1=role(old,2),role(new,2)
                    l=leaves(fit0+fit1,f)
                    assert from_fit(projection(fit0,f,0)+projection(fit1,f,0))==l;fit_n+=1
                    for parent in (None,trial%vocab):
                        assert from_signed(projection(disc0,f,1)+projection(disc1,f,1),l,parent)==direct(disc0+disc1,f,l,parent);signed_n+=1
                        for leaf in range(3):
                            y=l[leaf]
                            if y is None:continue
                            assert from_confirmation(projection(conf0,f,2,leaf)+projection(conf1,f,2,leaf),y,parent)==direct_confirmation(conf0+conf1,f,leaf,y,parent);confirm_n+=1
                        rows=[packed(r,False) for r in fit0+fit1]+[packed((r[0],r[1] if parent is None else parent,*r[2:]),True) for r in disc0+disc1]
                        assert fused(rows,f)==direct(disc0+disc1,f,l,parent);fused_n+=1
                    changed=[(bank,(b+1)%vocab,y,g,n) for bank,b,y,g,n in disc0]
                    # Rebuild after changed old suffix predictions, never
                    # merge stale baseline-dependent credit.
                    assert from_signed(projection(changed+disc1,f,1),l,None)==direct(changed+disc1,f,l);rebased_n+=1
    print(f'event fit={fit_n}; signed={signed_n}; group confirmation={confirm_n}; fused={fused_n}; suffix rebase={rebased_n}')

def validator(path):
    spec=importlib.util.spec_from_file_location('packet',path);mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
    rng=Random(71)
    from copy import deepcopy
    cases=0
    for n in (32,1200):
        data=fixture(rng,81,n,0);rows=[packed(r,i%2==1) for i,r in enumerate(data)]
        f=(1,2);code=1|(f[0]<<2)|(f[1]<<6);q=[0,n,16,code,NIL,NIL,NIL]
        if n>1024:
            order=sorted(range(n),key=lambda i:(digit(data[i][0],f),data[i][2],i));q=[0,n,17,code,NIL,n,(n+3)//4]
            for i in range(0,n,4):
                r=[NIL,NIL,NIL,0x20000000,NIL,1]
                for j,v in enumerate(order[i:i+4]):r[[0,1,2,4][j]]=v
                rows.append(r)
        page=dict(schema='x369.history-discovery.v3',vocab=81,digits=4,rows=rows,requests=[q])
        mod.validate_history_discovery_packet(page)
        assert mod.discovery_request_visits(q)==2*n+(q[6] if n>1024 else 0)
        for tag in ('host-leaf','missing-baseline','fit-baseline','feature','perm'):
            if tag=='perm' and n<=1024:continue
            bad=deepcopy(page)
            if tag=='host-leaf':bad['requests'][0][4]=3
            elif tag=='missing-baseline':bad['rows'][1]=packed(data[1],False);bad['rows'][1][3]|=64
            elif tag=='fit-baseline':bad['rows'][0]=packed(data[0],True);bad['rows'][0][3]&=~64
            elif tag=='feature':bad['requests'][0][3]=1|(3<<2)
            else:bad['rows'][n][0]=bad['rows'][n][1]
            try:mod.validate_history_discovery_packet(bad)
            except ValueError:cases+=1
            else:raise AssertionError(tag)
    print(f'actual proposal packet validator: 2 accepted, {cases} refused')

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--validator',type=Path);a=p.parse_args()
    run()
    if a.validator:validator(a.validator)
