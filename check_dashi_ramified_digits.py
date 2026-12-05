"""Exact source acceptance for arbitrary-depth ramified digit chart."""
from random import Random
from gpu_dashi_ramified_digits import *

def main():
    rng=Random(369);finite=0;signed=0;shader=0;lifts=0
    for depth in range(11):
        M,N=periods(depth)
        for rank in range(M*N):
            x,y=smith_chart(rank,depth)
            assert inverse_smith(x,y,depth)==rank
            if depth==9:
                assert shader_inverse9(x,y)==rank;shader+=1
            finite+=1
        for _ in range(512):
            x,y=(rng.randrange(-2**60,2**60) for _ in range(2))
            rank,tail=signed_decode(x,y,depth)
            assert signed_encode(rank,depth,tail)==(x,y);signed+=1
            assert signed_decode(x+M*rng.randrange(-99,100),y+N*rng.randrange(-99,100),depth)[0]==rank
            assert inverse_smith(x%M,y%N,depth)==rank;lifts+=1
    print("PASS",finite,"finite addresses",signed,"signed reopenings",shader,"shader-lift comparisons",lifts,"period lifts")
if __name__=="__main__":main()
