"""Independent finite geometry/selector reference and actual host validator controls."""
from collections import Counter, defaultdict
from copy import deepcopy
from random import Random
from pathlib import Path
import argparse, importlib.util
NIL=2**32-1


def feature_codes(d):
    return [code for lag in range(6) for code in [lag<<2]+[1|(lag<<2)|(j<<6) for j in range(d)]]+[2|(i<<2)|(j<<6) for i in range(d) for j in range(d)]


def feature(xs,code):
    a=(code>>2)&15;b=(code>>6)&15
    def trit(v,j):return 3 if v==NIL else v//3**j%3
    if code&3==0:return xs[a]
    if code&3==1:return trit(xs[a],b)
    return trit(xs[0],a)+4*trit(xs[1],b)


def pack(xs,y,n):
    z=sum((65536 if x==NIL else x)<<(17*i) for i,x in enumerate(xs))
    out=[(z>>(32*i))&NIL for i in range(4)];out[3]|=0x80000000
    return out+[y,n]


def cells(rows,code=None):
    out=Counter()
    for xs,y,n in rows:out[(0 if code is None else feature(xs,code),y)]+=n
    return out


def mode(c):return min(c,key=lambda y:(-c[y],y))


def direct(fit,val,codes):
    parent=Counter()
    for _,y,n in fit:parent[y]+=n
    base=mode(parent);best=(0,sum(n for _,y,n in val if y==base),0)
    gains=[]
    for i,code in enumerate(codes,1):
        bins=defaultdict(Counter)
        for xs,y,n in fit:bins[feature(xs,code)][y]+=n
        gain=sum(max(c.values()) for c in bins.values())-parent[base]
        gains.append(gain)
        if not gain:continue
        hits=0
        for xs,y,n in val:
            c=bins.get(feature(xs,code),{})
            hits+=n*(y==(mode(c) if sum(c.values())>=2 else base))
        if hits>best[1]:best=(i,hits,gain)
    return best,gains


def sparse_join(meta,scores):
    # Ordered sparse join, independent of the observation-loop oracle.
    groups=defaultdict(list)
    for i,k,y,ordinal,tag,_ in meta:
        g,l,m=scores[i];assert 0<g<=m<=2_000_000 and l==0
        groups[ordinal,tag].append((k,y,g))
    pf=groups[0,10];pv=groups[0,11]
    _,base,parent_hits=max(pf,key=lambda t:(t[2],-t[1]))
    pm=sum(n for _,_,n in pf);vm=sum(n for _,_,n in pv)
    best=(0,sum(n for _,y,n in pv if y==base),0)
    for ordinal in sorted({i for i,t in groups if t==12}):
        a=groups[ordinal,12];b=groups[ordinal,13];fi=vi=0
        fit_mass=fit_hits=val_mass=hits=0
        while fi<len(a) or vi<len(b):
            k=min(a[fi][0] if fi<len(a) else NIL,b[vi][0] if vi<len(b) else NIL)
            mass=mh=0;y=base
            while fi<len(a) and a[fi][0]==k:
                _,z,n=a[fi];mass+=n
                if n>mh:mh=n;y=z
                fi+=1
            fit_mass+=mass;fit_hits+=mh
            if mass<2:y=base
            while vi<len(b) and b[vi][0]==k:
                _,z,n=b[vi];val_mass+=n;hits+=n*(z==y);vi+=1
        assert fit_mass==pm and fit_hits>=parent_hits
        gain=fit_hits-parent_hits
        assert val_mass==(vm if gain else 0)
        if gain and hits>best[1]:best=(ordinal,hits,gain)
    return best


def fixture(vocab,fit,val):
    d=1
    while 3**d<vocab:d+=1
    codes=feature_codes(d);expected,gains=direct(fit,val,codes)
    rows=[];requests=[];scores=[];meta=[]
    def span(rs):
        s=len(rows);rows.extend(rs);return s,len(rows)-s
    def request(q,score):
        i=len(requests);requests.append(q);scores.append(score);return i
    def hist(rs,code,ordinal,tag,sp):
        c=cells(rs,code);m=Counter()
        for (k,y),n in c.items():m[k]+=n
        for (k,y),n in sorted(c.items()):
            tail=[3,k,y,NIL,NIL] if code is None else [4,code,k,y,NIL]
            i=request([*sp,*tail],(n,0,m[k]));meta.append([i,k,y,ordinal,tag,1])
    for rs,tag in [(fit,10),(val,11)]:
        hist(rs,None,0,tag,span([[0,NIL,NIL,NIL,y,n] for _,y,n in rs]))
    fs=span([pack(*r) for r in fit]);vs=span([pack(*r) for r in val])
    for i,(code,gain) in enumerate(zip(codes,gains),1):
        hist(fit,code,i,12,fs)
        if gain:hist(val,code,i,13,vs)
    decision_requests=[[0,len(meta),9,0,NIL,NIL,NIL]]
    geom_end=len(meta)
    # Fit three event leaves from weighted original digit cells; missing
    # is not a proposed event leaf. A singleton must refuse.
    ef=[([0,NIL,NIL,NIL,NIL,NIL],1,1),([0,NIL,NIL,NIL,NIL,NIL],2,1),([1,NIL,NIL,NIL,NIL,NIL],0,1),([2,NIL,NIL,NIL,NIL,NIL],2,3)]
    esp=span([pack(*r) for r in ef]);em=Counter()
    for xs,y,n in ef:em[(feature(xs,1),y)]+=n
    masses=Counter()
    for (k,y),n in em.items():masses[k]+=n
    start=len(meta);best=[NIL]*3;hits=[0]*3
    for (k,y),n in sorted(em.items()):
        i=request([*esp,4,1,k,y,NIL],(n,0,masses[k]));meta.append([i,k,y,0,14,1])
        if n>hits[k]:hits[k]=n;best[k]=y
    assert [best[k] if masses[k]>=2 else NIL for k in range(3)]==[1,NIL,2]
    decision_requests.append([start,len(meta)-start,10,0,NIL,NIL,NIL])
    signed=[]
    for a,b in [(8,2),(8,2),(7,1)]:
        sp=span([[0,1,2,0,1,a],[0,1,2,0,0,b]])
        signed.append(request([*sp,0,0,1,NIL,NIL],(a,b,a+b)))
    for kind in (5,6):
        s=len(meta);meta.extend([i,0,0,0,0,1] for i in signed)
        decision_requests.append([s,len(signed),kind,0,NIL,NIL,NIL])
    sp=span([[0,1,1,0x40000000,0,5],[4,1,5,0x40000001,0,1]])
    fid=request([*sp,7,0,NIL,NIL,NIL],(9,1,10));s=len(meta);meta.append([fid,0,0,0,0,1])
    decision_requests.append([s,1,8,0,NIL,NIL,NIL])
    p=dict(schema='x369.history-discovery.v3',vocab=vocab,digits=d,rows=rows,requests=requests)
    q=dict(schema='x369.history-discovery-decisions.v1',vocab=vocab,digits=d,prior_scores=len(requests),rows=meta,requests=decision_requests)
    program=dict(schema='x369.history-discovery-program.v1',pages=[p,q])
    assert sparse_join(meta[:geom_end],scores)==expected
    return program,expected,len(meta)



def evaluate_program(plan,mod):
    """Independent CPU fixture only. Never used by physical dispatch.
    Reassemble original score and decision suffix ordinals, not shard order.
    """
    import struct
    shards,extent=mod.history_discovery_shards(plan)
    scores=[];decisions=[]
    for shard,e in shards:
        local=[];selected=[]
        pages,_=mod.history_discovery_pages(shard["packet"])
        for page in pages:
            is_decision=page["schema"]=="x369.history-discovery-decisions.v1"
            for start,n,kind,digit,*leaves in page["requests"]:
                rows=page["rows"][start:start+n]
                if is_decision:
                    if kind==9:
                        value=sparse_join(rows,local)
                    elif kind==10:
                        bins=defaultdict(Counter)
                        for index,k,y,_,_,_ in rows:
                            g,l,m=local[index];assert l==0 and 0<g<=m
                            bins[k][y]+=g
                        value=tuple(mode(bins[k]) if sum(bins[k].values())>=2 else NIL for k in range(3))
                    else:
                        a=[local[r[0]] for r in rows]
                        if kind==5:
                            eligible=[(g-l,-i) for i,(g,l,m) in enumerate(a) if m>=8 and g>l]
                            value=(0,0,0) if not eligible else (1-max(eligible)[1],max(eligible)[0],0)
                        else:
                            assert kind in (6,8)
                            g,l,m=(sum(r[i] for r in a) for i in range(3))
                            pos=sum(g0>l0 for g0,l0,_ in a);neg=sum(g0<l0 for g0,l0,_ in a)
                            value=(int(m>=8 and g>l and (kind==8 or pos>=2 and pos>neg)),g,l)
                    selected.append(tuple(value));continue
                g=l=m=0
                for r in rows:
                    if kind==7 and r[3]==0x40000001:
                        g+=r[0];l+=r[1];m+=r[2];continue
                    if kind==7:
                        a,b,y=r[:3];w=r[5]
                    elif kind in (3,4):
                        if kind==3:k=r[0];target=leaves[0];key=digit
                        else:
                            z=sum((v & (63 if i==3 else NIL))<<(32*i) for i,v in enumerate(r[:4]))
                            xs=[(z>>(17*i))&0x1ffff for i in range(6)]
                            xs=[NIL if v==65536 else v for v in xs]
                            k=feature(xs,digit);key,target=leaves[:2]
                        if k==key:m+=r[5];g+=r[5]*(r[4]==target)
                        continue
                    else:
                        assert kind<3
                        addr,a,y,w=r[kind],r[3],r[4],r[5]
                        b=a if addr==NIL else leaves[addr//3**digit%3]
                    if b!=NIL and a!=b:m+=w;g+=w*(b==y);l+=w*(a==y)
                local.append((g,l,m))
        assert len(local)==e["score_rows"] and len(selected)==e["decision_rows"]
        assert len(scores)==shard["score_start"] and len(decisions)==shard["decision_start"]
        scores.extend(local);decisions.extend(selected)
    header=struct.pack("<III",0x58334450,len(scores),len(decisions)) if decisions else b""
    return header+b"".join(struct.pack("<III",*r) for r in scores+decisions)


def check(mod):
    rng=Random(3692026);tests=refs=selected=0
    example=None
    for vocab in (3,9,81):
        for _ in range(64):
            def observations(n):
                return [([rng.choice([NIL,rng.randrange(vocab)]) for _ in range(6)],rng.randrange(vocab),rng.randrange(1,5)) for _ in range(n)]
            fit=observations(18);val=observations(11)
            example,expected,n=fixture(vocab,fit,val)
            _,extent=mod.history_discovery_pages(example)
            assert extent['decision_rows']==5 and extent['score_rows']+5==extent['candidate_count']
            tests+=1;refs+=n;selected+=bool(expected[0])
    # A forced two-shard program retains separate canonical score and
    # decision intervals. Reassembly equals a doubled original program.
    import struct
    _,extent=mod.history_discovery_shards(example)
    sharded=dict(schema="x369.history-discovery-shards.v1",shards=[
        dict(score_start=0,decision_start=0,packet=example),
        dict(score_start=extent["score_rows"],decision_start=extent["decision_rows"],packet=deepcopy(example))])
    one=evaluate_program(example,mod)
    ns,nd=extent["score_rows"],extent["decision_rows"]
    cut=12*(1+ns);scores=one[12:cut];decisions=one[cut:]
    assert evaluate_program(sharded,mod)==struct.pack("<III",0x58334450,2*ns,2*nd)+scores*2+decisions*2
    for key in ("score_start","decision_start"):
        bad=deepcopy(sharded);bad["shards"][1][key]+=1
        try:mod.history_discovery_shards(bad)
        except ValueError:pass
        else:raise AssertionError("shard offset gap admitted")
    bad=deepcopy(sharded);bad["shards"][1]["packet"]["pages"][1]["rows"][0][0]=ns
    try:mod.history_discovery_shards(bad)
    except ValueError:pass
    else:raise AssertionError("cross-shard score reference admitted")
    print("canonical two-shard replay and 3 shard refusals PASS")
    # Actual validator refusal paths: prefix/order, wrong histogram
    # identity, wrong target, incomplete coverage, signed-credit extent.
    cases=[]
    def change(fn):
        p=deepcopy(example);fn(p);cases.append(p)
    change(lambda p:p['pages'].reverse())
    change(lambda p:p['pages'][1].__setitem__('prior_scores',p['pages'][1]['prior_scores']-1))
    change(lambda p:p['pages'][1]['rows'][1].__setitem__(0,p['pages'][1]['rows'][0][0]))
    change(lambda p:p['pages'][1]['rows'][0].__setitem__(2,(p['pages'][1]['rows'][0][2]+1)%p['pages'][0]['vocab']))
    change(lambda p:p['pages'][1]['rows'][0].__setitem__(4,12))
    change(lambda p:p['pages'][1]['requests'][0].__setitem__(1,p['pages'][1]['requests'][0][1]-1))
    change(lambda p:p['pages'][0]['rows'][-1].__setitem__(2,1))
    change(lambda p:p['pages'][0]['rows'][-2].__setitem__(1,0))
    change(lambda p:p['pages'][1]['requests'][-1].__setitem__(2,9))
    change(lambda p:p['pages'][1]['rows'][p['pages'][1]['requests'][1][0]].__setitem__(1,3))
    cases.append(example['pages'][1])
    for j,p in enumerate(cases):
        try:mod.history_discovery_pages(p)
        except ValueError:continue
        raise AssertionError(f'malformed decision program admitted: {j}')
    # Group confirmation and strict tie rules independent of row layout.
    signed=0
    for _ in range(4096):
        a=[]
        for _ in range(rng.randrange(1,33)):
            g,l=rng.randrange(20),rng.randrange(20);a.append((g,l,g+l+rng.randrange(5)))
        eligible=[(g-l,-i) for i,(g,l,n) in enumerate(a) if g>l and n>=8]
        expected=0 if not eligible else 1-max(eligible)[1]
        best=net=0
        for i,(g,l,n) in enumerate(a,1):
            if n>=8 and g>l and g-l>net:best=i;net=g-l
        assert best==expected
        total=[sum(row[i] for row in a) for i in range(3)]
        directions=Counter((g>l)-(g<l) for g,l,_ in a)
        assert (total[2]>=8 and total[0]>total[1] and directions[1]>=2 and directions[1]>directions[-1])==(sum(n for _,_,n in a)>=8 and sum(g-l for g,l,_ in a)>0 and sum(g>l for g,l,_ in a)>=2 and sum(g>l for g,l,_ in a)>sum(g<l for g,l,_ in a))
        signed+=1
    print(f'geometry decisions={tests}; selected={selected}; score references={refs}; signed decisions={signed}; malformed programs={len(cases)}; PASS')

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--validator',type=Path,required=True);a=p.parse_args()
    spec=importlib.util.spec_from_file_location('packet',a.validator);mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
    check(mod)
