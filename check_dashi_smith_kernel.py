"""Exact-source checked Smith lattice transition and period receipt tests."""
from random import Random
from gpu_dashi_smith_kernel import kernel_chain,contains_lattice

def main():
    rng=Random(369);steps=0;points=0
    for M,N in ((1,1),(1,3),(3,3),(3,9),(9,9),(9,27),(27,81),(81,243)):
        for k in range(32):
            hs=tuple((rng.randrange(M),rng.randrange(N)) for _ in range(k%5+1))
            lattice,receipts=kernel_chain(M,N,hs)
            for t in receipts:
                a,b,c=t.parent;d,e,f=t.child;g=t.kernel
                assert contains_lattice(t.parent,t.child)
                assert d==a*g.d and f==c*g.m and a*g.shear+b*g.m==e+d*t.carry
                h,l,w=t.periods
                assert M==h*d and N==l*f and e*l==w*d
                steps+=1
            a,b,c=lattice
            for x in range(M):
                for y in range(N):
                    got=y%c==0 and (x-y//c*b)%a==0
                    want=all((N//M*u*x+v*y)%N==0 for u,v in hs)
                    assert got==want;points+=1
    assert not contains_lattice((3,0,1),(1,0,3))
    assert not contains_lattice((3,1,1),(3,0,1))
    print("PASS",steps,"Smith transitions",points,"point comparisons")
if __name__=="__main__":main()
