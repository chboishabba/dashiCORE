"""Raw u17 span packing and shader-index arithmetic, independent CPU oracle."""
from random import Random
import argparse
import importlib.util
from copy import deepcopy

NIL = 2**32-1


def pack(xs, target, n):
    v = sum((65536 if x == NIL else x) << (17*i) for i, x in enumerate(xs))
    words = [(v >> (32*i)) & NIL for i in range(4)]
    words[3] |= 0x80000000
    return words+[target,n]


def address(row, i):
    pos = 17*i
    word, offset = divmod(pos, 32)
    v = row[word] >> offset
    if offset > 15:
        v |= (row[word+1] << (32-offset)) & NIL
    return v & 0x1ffff


def digit(v, d):
    if v == 65536:
        return 3
    for _ in range(d):
        v //= 3
    return v%3


def key(row, code):
    kind, a, b = code&3, (code>>2)&15, (code>>6)&15
    if kind == 0:
        v = address(row,a)
        return NIL if v == 65536 else v
    if kind == 1:
        return digit(address(row,a),b)
    return digit(address(row,0),a)+4*digit(address(row,1),b)


def check():
    rng=Random(36917)
    addresses=features=cells=0
    for vocab in (2,9,81,65536):
        d=1
        while 3**d<vocab:
            d+=1
        for _ in range(192):
            xs=[rng.choice([0,vocab-1,NIL,rng.randrange(vocab)]) for _ in range(6)]
            row=pack(xs,0,1)
            for i,x in enumerate(xs):
                assert address(row,i)==(65536 if x==NIL else x)
                addresses+=1
                assert key(row,i<<2)==x
                features+=1
                for j in range(d):
                    assert key(row,1|(i<<2)|(j<<6))==(3 if x==NIL else x//3**j%3)
                    features+=1
            for i in range(d):
                for j in range(d):
                    want=(3 if xs[0]==NIL else xs[0]//3**i%3)+4*(3 if xs[1]==NIL else xs[1]//3**j%3)
                    assert key(row,2|(i<<2)|(j<<6))==want
                    features+=1
        for _ in range(8):
            rows=[([rng.choice([NIL,rng.randrange(vocab)]) for _ in range(6)],rng.randrange(vocab),rng.randrange(1,20)) for _ in range(68)]
            packed=[pack(*r) for r in rows]
            code=1|(rng.randrange(6)<<2)|(rng.randrange(d)<<6)
            i,j=(code>>2)&15,(code>>6)&15
            for k in range(4):
                expected={}
                mass=0
                for xs,y,n in rows:
                    if (3 if xs[i]==NIL else xs[i]//3**j%3)==k:
                        expected[y]=expected.get(y,0)+n
                        mass+=n
                for target,count in expected.items():
                    g=sum(row[5] for row in packed if key(row,code)==k and row[4]==target)
                    m=sum(row[5] for row in packed if key(row,code)==k)
                    assert (g,0,m)==(count,0,mass)
                    cells+=1
    print(f'raw addresses={addresses}; raw feature projections={features}; weighted raw cells={cells}; PASS')


def validator_check(path):
    spec=importlib.util.spec_from_file_location('packet',path)
    mod=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    p=dict(schema='x369.history-discovery.v3',vocab=65536,digits=11,
           rows=[pack([65535,NIL,0,17,65535,3],65535,2),[0,1,2,0,1,3]],
           requests=[[0,1,4,0,65535,65535,NIL],[1,1,0,0,1,NIL,NIL]])
    mod.validate_history_discovery_packet(p)
    invalid=[]
    for i,j,v in [(0,0,1),(0,1,2),(0,3,3),(0,3,6<<2),(0,4,65536),(0,5,65536),(0,6,0),(1,0,0),(1,2,4)]:
        q=deepcopy(p);q['requests'][i][j]=v;invalid.append(q)
    for i,j,v in [(0,3,0x80000040),(0,5,2_000_001),(1,3,NIL)]:
        q=deepcopy(p);q['rows'][i][j]=v;invalid.append(q)
    q=deepcopy(p);q['rows'][0]=pack([65537,0,0,0,0,0],0,1);invalid.append(q)
    q=deepcopy(p);q['schema']='x369.history-discovery.v2';invalid.append(q)
    for q in invalid:
        try:
            mod.validate_history_discovery_packet(q)
        except ValueError:
            continue
        raise AssertionError('invalid raw fit packet admitted')
    print(f'raw validator positive=1; negative={len(invalid)}; PASS')
    # All new envelope paths consume the exact same preflight-bound validator.
    pages=dict(schema='x369.history-discovery-pages.v1',pages=[deepcopy(p),deepcopy(p)])
    returned,extent=mod.history_discovery_pages(pages)
    assert returned==pages['pages'] and extent==dict(candidate_count=4,weighted_rows=4,discovery_pages=2,score_rows=4,decision_rows=0)
    assert mod.history_discovery_pages(p)[1]==dict(candidate_count=2,weighted_rows=2,discovery_pages=1,score_rows=2,decision_rows=0)
    refused=[]
    for value in ([],[p],[p]*65,[p,{'schema':'x369.history-discovery.v1'}]):
        refused.append(dict(schema=pages['schema'],pages=value))
    q=deepcopy(pages);q['pages'][1]['requests'][0][0]=1;refused.append(q)
    q=deepcopy(pages);q['pages'][1]=dict(schema=p['schema'],vocab=3,digits=1,
        rows=[[0,1,2,0,1,1]],requests=[[0,1,0,0,1,NIL,NIL]]);refused.append(q)
    q=deepcopy(pages);q['extra']=1;refused.append(q)
    for q in refused:
        try:mod.history_discovery_pages(q)
        except ValueError:continue
        raise AssertionError('invalid discovery page envelope admitted')
    large=dict(schema=p['schema'],vocab=3,digits=1,rows=[[0,1,2,0,1,1]],requests=[[0,1,0,0,1,NIL,NIL]]*65535)
    assert mod.history_discovery_pages(dict(schema=pages['schema'],pages=[large]*4))[1]['candidate_count']==262140
    try:mod.history_discovery_pages(dict(schema=pages['schema'],pages=[large]*4+[dict(large,requests=large['requests'][:1])]))
    except ValueError:pass
    else:raise AssertionError('aggregate overflow admitted')
    print(f'discovery envelope positive=3; negative={len(refused)+1}; PASS')
    page_remapping_reference(mod)


def page_remapping_reference(mod):
    # Independent finite control; deliberately small resource caps force
    # many page boundaries. This tests the representation theorem, not
    # compiled Rust planning, GLSL, or physical GPU execution.
    rng=Random(369)
    checked=page_count=0
    for _ in range(512):
        rows=[pack([rng.randrange(81) for _ in range(6)],rng.randrange(81),rng.randrange(1,31)) for _ in range(32)]
        queries=[]
        for j in range(128):
            s=rng.randrange(32);n=rng.randrange(1,min(7,32-s)+1)
            queries.append([s,n,4,0,rng.randrange(81),rng.randrange(81),NIL])
        def score(rs,q):
            a,n,_,_,k,y,_=q
            subset=[r for r in rs[a:a+n] if r[0]&0x1ffff==k]
            return sum(r[5] for r in subset if r[4]==y),0,sum(r[5] for r in subset)
        out=[];cur=[];local=[];spans={};visits=0
        def page():
            return dict(schema='x369.history-discovery.v3',vocab=81,digits=4,rows=local[:],requests=cur[:])
        for q in queries:
            s,n=q[:2];k=(s,n)
            if len(cur)+1>11 or visits+n>40 or len(local)+(0 if k in spans else n)>24:
                out.append(page());cur=[];local=[];spans={};visits=0
            if k not in spans:spans[k]=len(local);local.extend(rows[s:s+n])
            cur.append([spans[k],*q[1:]]);visits+=n
        out.append(page());page_count+=len(out)
        mod.history_discovery_pages(dict(schema='x369.history-discovery-pages.v1',pages=out))
        assert [score(p['rows'],q) for p in out for q in p['requests']]==[score(rows,q) for q in queries]
        assert [(p['rows'][q[0]:q[0]+q[1]],q[1:]) for p in out for q in p['requests']]==[(rows[q[0]:q[0]+q[1]],q[1:]) for q in queries]
        checked+=len(queries)
    print(f'independent page remapping={checked}; pages={page_count}; PASS')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--validator');a=p.parse_args()
    check()
    if a.validator:
        validator_check(a.validator)
