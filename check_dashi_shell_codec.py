"""Exhaust finite conditional shells and compare with literal successors."""
from itertools import product
from collections import defaultdict
from random import Random
from gpu_dashi_shell_codec import encode,decode,from_payload,shell_size

def main():
    checks=0
    for n in range(6):
        states=list(product((-1,0,1),repeat=n))
        for p in states:
            seen=defaultdict(set)
            for x in states:
                s=encode(p,x)
                assert s.rank not in seen[s.r];seen[s.r].add(s.rank)
                assert decode(p,from_payload(n,s.r,s.payload()))==x
                checks+=1
            for r in range(n+1):
                assert len(seen[r])==shell_size(n,r)
    rng=Random(369)
    for n in (729,19683,531441):
        p=[rng.randrange(-1,2) for _ in range(n)]
        for r in (0,1,13,27,81):
            x=p.copy()
            for j in rng.sample(range(n),r):x[j]=rng.choice([t for t in (-1,0,1) if t!=p[j]])
            s=encode(p,x)
            assert decode(p,from_payload(n,r,s.payload()))==tuple(x);checks+=1
    print("PASS",checks,"conditional shell rank comparisons")
if __name__=="__main__":main()
