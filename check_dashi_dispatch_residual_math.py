"""Independent exact mathematics referee; not a compiled or GPU receipt."""
from itertools import product
from fractions import Fraction
from collections import Counter

def rot(a,b):return -b,a-b
def act(p,v):
    for _ in range(p):v=rot(*v)
    return v

def main():
    pcount=0
    for a,b,p,q in product(range(-32,33),range(-32,33),range(3),range(3)):
        assert act(p,act(q,(a,b)))==act((p+q)%3,(a,b));pcount+=1
    qcount=0
    for x,y,z in product(range(-10,11),repeat=3):
        D,A,B=x+y+z,x-z,y-z
        assert (Fraction(D+2*A-B,3),Fraction(D-A+2*B,3),Fraction(D-A-B,3))==(x,y,z);qcount+=1
    r=0
    supports=[{i} for i in range(64)]
    for s in (32,16,8,4,2,1):
        for i in range(s):
            assert not supports[i]&supports[i+s]
            supports[i]|=supports[i+s]
            assert supports[i]==set(range(i,64,s));r+=1
    assert supports[0]==set(range(64))
    cases=visits=0
    for n in [1,2,3,31,32,33,63,64,65,127,128,129,243,256,257,511,729]:
        for chunk in [1,2,3,31,32,33,63,64,65,127,128,129,256,729]:
            seen=Counter()
            for part in range((n+chunk-1)//chunk):
                start=part*chunk;end=min(start+chunk,n)
                for lane in range(64):seen.update(range(start+lane,end,64))
            assert seen==Counter(range(n));cases+=1;visits+=n
    print(dict(phase_compositions=pcount,integer_reopenings=qcount,reduction_nodes=r,chunk_cases=cases,source_index_visits=visits))
if __name__=="__main__":main()
