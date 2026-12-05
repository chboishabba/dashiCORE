"""Recursive CRT and adaptive signed packing, independent direct arithmetic."""
from random import Random
from gpu_dashi_recursive_crt import signed_linear,blocked_linear,ProductCost,cyclic_crt,signed_crt2
def direct(a,b,cyclic=False):
    n=len(a) if cyclic else len(a)+len(b)-1;z=[0]*n
    for i,x in enumerate(a):
        for j,y in enumerate(b):z[(i+j)%n]+=x*y
    return z
def main():
    rng=Random(369);checks=0
    for a in range(1,18):
        for b in range(1,18):
            x=[rng.randrange(-1000,1001) for _ in range(a)]
            y=[rng.randrange(-1000,1001) for _ in range(b)]
            want=direct(x,y)
            assert signed_linear(x,y)[0]==want
            assert blocked_linear(x,y,5,ProductCost())==want;checks+=2
    for p in (998244353,1004535809,483729409):
        for n in (1,3,9,27,81,243,729):
            for tile in (7,64,256):
                a=[rng.randrange(-p//2,p//2) for _ in range(n)]
                b=[rng.randrange(-p//2,p//2) for _ in range(n)]
                out,cost=cyclic_crt(a,b,p,tile)
                assert out==[v%p for v in direct(a,b,True)];checks+=n
        n=19683
        a=[rng.randrange(-10,11) for _ in range(n)];b=[0]*n;b[17]=-3
        out,_=cyclic_crt(a,b,p,256)
        assert out==[-3*a[(i-17)%n]%p for i in range(n)];checks+=n
    p,q=998244353,1004535809
    a=[rng.randrange(-100,101) for _ in range(81)];b=[rng.randrange(-100,101) for _ in range(81)]
    x,_=cyclic_crt(a,b,p);y,_=cyclic_crt(a,b,q)
    assert signed_crt2(x,y,p,q,81*10000)==direct(a,b,True);checks+=81
    print("PASS",checks,"recursive CRT / packing comparisons")
if __name__=="__main__":main()
