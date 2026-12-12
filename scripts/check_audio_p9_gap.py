"""Independent strong-convexity objective bound controls."""
import numpy as np
from scipy.optimize import nnls
from check_audio_conditioned import lower

def main():
    rng=np.random.default_rng(913);paid=0;singular=0;better=0
    for trial in range(800):
        n=int(rng.integers(2,16));m=int(rng.integers(n+1,n+50))
        A=rng.random((m,n));A/=np.linalg.norm(A,axis=0)
        if trial%4==0:A[:,1]=A[:,0]
        G=A.T@A;lam=lower(G)
        if trial%4==0:
            assert lam is None;singular+=1;continue
        y=rng.random(m);z=A.T@y;q=y@y;w=rng.random(n)*.05
        l=np.maximum(0,z-w);u=z+w;mid=l+(u-l)/2
        x=rng.random(n) if trial%2 else nnls(A,y)[0];x[x<.2]=0
        gx=G@x;g=gx-mid;r=np.where(x>0,g,np.minimum(0,g));s=np.linalg.norm(r)+np.linalg.norm((u-l)/2)
        new=s*s/(2*lam);mass=A.sum(0);t=max(0,max((u-gx)/mass));old=x@gx-l@x+t*(mass@x)+m*t*t/2
        truth=nnls(A,y)[0];p=.5*np.linalg.norm(A@truth-y)**2;gap=.5*np.linalg.norm(A@x-y)**2-p
        assert gap<=min(old,new)+1e-9
        pl=max(0,(q-2*u@x+x@gx)/2-min(old,new));pu=(q-2*l@x+x@gx)/2
        assert pl<=p+1e-9 and p<=pu+1e-9
        paid+=1;better+=new<old
    print(f'PASS {paid} objective enclosures; {singular} singular refusals; tighter bound in {better} cases')
if __name__=='__main__':main()
