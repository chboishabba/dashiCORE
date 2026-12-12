"""NNLS sufficient statistics and projected primal/dual diagnostics."""
import numpy as np

def main():
    rng=np.random.default_rng(369);checks=0;maxerr=0.
    for _ in range(1000):
        m=int(rng.integers(4,130));n=int(rng.integers(1,25));A=rng.random((m,n));A/=np.linalg.norm(A,axis=0)
        if n>1 and _%3==0:A[:,1]=A[:,0]
        y=rng.random(m)*2;x=rng.random(n)
        G=A.T@A;z=A.T@y;q=y@y;s=y.sum();c=A.sum(axis=0);gx=G@x
        r=y-A@x;rr=q-2*z@x+x@gx;t=max(0,np.max((z-gx)/c));u=r-t
        gap=x@gx-z@x+t*(c@x)+.5*m*t*t
        expected=.5*(r@r)-(y@u-.5*(u@u))
        assert np.isclose(rr,r@r,rtol=1e-11,atol=1e-11)
        assert np.isclose(gap,expected,rtol=1e-11,atol=1e-11)
        assert np.allclose(z-gx-t*c,A.T@u,rtol=1e-11,atol=1e-11)
        assert np.max(A.T@u)<1e-10
        maxerr=max(maxerr,abs(rr-r@r),abs(gap-expected));checks+=1
    print(f'PASS {checks} projected objective, dual gap and feasibility comparisons; max abs discrepancy {maxerr:.3g}')
if __name__=='__main__':main()
