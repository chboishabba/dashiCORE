"""Independent weighted acquisition and integer workgroup reference; no Rust/GPU execution."""
from collections import Counter, defaultdict
from itertools import product
from random import Random

R=Random(369)
NIL=2**32-1

def digit(x,j): return 3 if x==NIL else x//3**j%3

def mode(c): return min(c,key=lambda x:(-c[x],x)) if c else None

def leaf_counts(rows,b,j):
    bins=[Counter() for _ in range(3)]
    for bank,base,y,g,n in rows:
        v=digit(bank[b],j)
        if v<3: bins[v][y]+=n
    return bins

def leaves(rows,b,j):
    return tuple(mode(c) if sum(c.values())>=2 else None for c in leaf_counts(rows,b,j))

def score(rows,b,j,l):
    g=bad=dis=0
    for banks,base,y,group,n in rows:
        v=digit(banks[b],j); pred=l[v] if v<3 else None
        if pred is None or pred==base:continue
        g+=n*(pred==y);bad+=n*(base==y);dis+=n
    return g,bad,dis

def reduction(rows,b,j,l):
    lanes=[[0,0,0] for _ in range(64)]
    for i,(banks,base,y,group,n) in enumerate(rows):
        a=banks[b]
        if a==NIL:continue
        for _ in range(j):a//=3
        candidate=l[a%3]
        if candidate is None or candidate==base:continue
        lane=lanes[i%64];lane[0]+=n*(candidate==y);lane[1]+=n*(base==y);lane[2]+=n
    for step in [32,16,8,4,2,1]:
        for i in range(step):
            lanes[i]=[x+y for x,y in zip(lanes[i],lanes[i+step])]
    return tuple(lanes[0])

def confirmed(rows,b,j,l):
    ans=[]
    for i,y in enumerate(l):
        if y is None:ans.append(None);continue
        by_group=defaultdict(list)
        for row in rows:
            if digit(row[0][b],j)==i:by_group[row[3]].append(row)
        scores=[score(rs,b,j,l) for rs in by_group.values()]
        g,bad,d=map(sum,zip(*scores)) if scores else (0,0,0)
        pos=sum(x>z for x,z,_ in scores);neg=sum(x<z for x,z,_ in scores)
        ans.append(y if d>=8 and g>bad and pos>=2 and pos>neg else None)
    return tuple(ans)

def expand(rows):
    return [(*r[:4],1) for r in rows for _ in range(r[4])]

def group(rows,role):return [r for r in rows if r[3]%5 in role]

def run():
    count_cases=score_cases=confirm_cases=winner_cases=0
    for d,vocab in [(4,81),(7,2048),(11,65536)]:
        for _ in range(64):
            rows=[]
            for k in range(96):
                bank=tuple(NIL if R.randrange(5)==0 else b+3*R.randrange((vocab-1-b)//3+1) for b in range(3))
                y=R.randrange(9);base=R.randrange(9);g=R.randrange(30);n=R.randrange(1,15)
                rows.append((bank,base,y,g,n))
            fit=group(rows,(2,3,4));disc=group(rows,(0,));conf=group(rows,(1,))
            fit_exp,disc_exp,conf_exp=map(expand,(fit,disc,conf))
            ranks=[];ranks_exp=[]
            for b,j in product(range(3),range(d)):
                l=leaves(fit,b,j);le=leaves(fit_exp,b,j)
                assert l==le and leaf_counts(fit,b,j)==leaf_counts(fit_exp,b,j)
                count_cases+=1
                s=score(disc,b,j,l);se=score(disc_exp,b,j,le)
                assert s==se==reduction(disc,b,j,l)
                assert s[0]+s[1]<=s[2]<=sum(r[4] for r in disc)
                score_cases+=1
                assert confirmed(conf,b,j,l)==confirmed(conf_exp,b,j,le)
                confirm_cases+=1
                ranks.append((s[0]-s[1] if s[2]>=8 else 0,b,j));ranks_exp.append((se[0]-se[1] if se[2]>=8 else 0,b,j))
                # The same equivalence on every nonempty parent branch.
                for v in range(3):
                    sub=[r for r in disc if digit(r[0][b],j)==v]
                    if sub:
                        z=(b+1)%3
                        assert score(sub,z,j,l)==score(expand(sub),z,j,l)==reduction(sub,z,j,l)
                        score_cases+=1
            assert max(ranks,key=lambda v:v[0])==max(ranks_exp,key=lambda v:v[0]);winner_cases+=1
    # High multiplicity stays in the same bounded arithmetic domain.
    rows=[((0,1,2),0,1,1,1_999_999),((0,1,2),0,0,6,1)]
    assert reduction(rows,0,0,(1,None,None))==(1_999_999,1,2_000_000)
    print(f'weighted fit count/leaf parity={count_cases}; signed scalar/expanded/workgroup parity={score_cases}; independent group confirmation parity={confirm_cases}; winner parity={winner_cases}; max mass edge=PASS')
if __name__=='__main__':run()
