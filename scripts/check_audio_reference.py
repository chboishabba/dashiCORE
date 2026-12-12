"""Independent exact controls of consumer-relative closed interval reference cuts."""
from collections import Counter, defaultdict
from random import Random

def worst(bands):
    starts, ends = defaultdict(list), defaultdict(list)
    for label, lo, hi in bands:
        starts[lo].append(label); ends[hi].append(label)
    live=Counter(); best=0
    for z in sorted(starts.keys() | ends.keys()):
        for k in starts[z]:live[k]+=1
        best=max(best,len(live))
        for k in ends[z]:
            live[k]-=1
            if not live[k]:del live[k]
    return best

def oracle(bands):
    points={v for _,l,u in bands for v in (l,u)}
    return max(len({k for k,l,u in bands if l<=z<=u}) for z in points)

def choose(n, queries):
    good=[]
    from fractions import Fraction
    for q,c,b in queries:
        w=worst(b)
        if w<n:good.append((Fraction(n-w,c),-w,-q,q))
    return max(good)[-1] if good else None

def main():
    rng=Random(369); cases=0; queries=0; guaranteed=0
    for _ in range(3000):
        n=rng.randrange(2,12); qs=[]
        for q in range(rng.randrange(1,9)):
            b=[]
            for k in range(n):
                for j in range(rng.randrange(1,4)):
                    l=rng.randrange(-15,16); b.append((k,l,l+rng.randrange(12)))
            assert worst(b)==oracle(b); queries+=1
            qs.append((q,rng.randrange(1,21),b))
        chosen=choose(n,qs); cases+=1
        if chosen is not None:
            _,_,b=qs[chosen]; w=worst(b)
            assert w<n
            for k,l,u in b:
                for z in range(l,u+1):
                    survivors={j for j,a,c in b if a<=z<=c}
                    assert k in survivors and len(survivors)<=w; guaranteed+=1
    assert worst([(0,0,1),(1,1,2)])==2
    assert worst([(0,0,4),(0,2,6),(1,7,9)])==1
    assert choose(2,[(0,1,[(0,0,1),(1,1,2)])]) is None
    print(f'PASS {cases} decisions; {queries} interval-sweep comparisons; {guaranteed} true-label and worst-case outcome checks')
if __name__=='__main__':main()
