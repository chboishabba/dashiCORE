"""Exhaust generic finite-index and exact signed representative receipts."""
from random import Random
from gpu_dashi_congruence_kernel import congruence_kernel

def main():
    points=0;kernels=0;signed=0;rng=Random(369)
    for n in range(1,26):
        for A in range(n):
            for B in range(n):
                k=congruence_kernel(n,A,B);assert k.verify()
                sig_to_rep={};rep_to_sig={}
                for i in range(n):
                    for j in range(n):
                        x,y,w,z=k.project(i,j);rep=x,y;sig=(A*i+B*j)%n
                        assert k.reopen(x,y,w,z)==(i,j)
                        assert sig_to_rep.setdefault(sig,rep)==rep
                        assert rep_to_sig.setdefault(rep,sig)==sig
                        assert (sig==0)==(rep==(0,0))
                        points+=1
                assert len(rep_to_sig)==len(sig_to_rep)==k.d*k.m
                kernels+=1
    for _ in range(4096):
        n=rng.randrange(1,2**31);A=rng.randrange(-n,n);B=rng.randrange(-n,n)
        k=congruence_kernel(n,A,B);assert k.verify()
        i=rng.randrange(-2**60,2**60);j=rng.randrange(-2**60,2**60)
        x,y,w,z=k.project(i,j)
        assert k.reopen(x,y,w,z)==(i,j)
        assert (A*i+B*j-A*x-B*y)%n==0
        u=rng.randrange(-1000,1001);v=rng.randrange(-1000,1001)
        assert k.project(i+k.d*u+k.shear*v,j+k.m*v)[:2]==(x,y)
        signed+=1
    print("PASS",kernels,"kernels",points,"finite points",signed,"signed reopenings")
if __name__=="__main__":main()
