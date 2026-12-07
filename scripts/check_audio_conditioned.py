"""Independent conditioning controls for model-relative NNLS bounds."""
import numpy as np
from scipy.optimize import nnls

def lower(G):
    n=len(G);a=G.copy();h=np.eye(n)
    for j in range(n):
        k=j+np.argmax(abs(a[j:,j]))
        if abs(a[k,j])<1e-14:return None
        a[[j,k]]=a[[k,j]];h[[j,k]]=h[[k,j]]
        d=a[j,j];a[j]/=d;h[j]/=d
        for i in range(n):
            if i!=j:
                f=a[i,j];a[i]-=f*a[j];h[i]-=f*h[j]
    hn=np.linalg.norm(h,np.inf);gn=np.linalg.norm(G,np.inf)
    margin=512*np.finfo(float).eps*n*(1+gn*hn)
    rho=np.linalg.norm(np.eye(n)-G@h,np.inf)+margin
    return (1-rho)/(hn*(1+margin)) if rho<1 else None

def main():
    rng=np.random.default_rng(369);ok=sing=coords=0
    for t in range(800):
        n=int(rng.integers(2,15));m=int(rng.integers(n+1,n+40))
        A=rng.random((m,n));A/=np.linalg.norm(A,axis=0)
        if t%4==0:A[:,1]=A[:,0]
        G=A.T@A;lam=lower(G)
        if t%4==0:assert lam is None;sing+=1;continue
        assert lam is not None and 0<lam<=np.linalg.eigvalsh(G)[0]+1e-12
        y=rng.random(m);z=A.T@y;e=rng.random(n)*.01;lo=np.maximum(0,z-e);hi=z+e;mid=lo+(hi-lo)/2
        x=rng.random(n) if t%2 else nnls(A,y)[0];x[x<.4]=0
        g=G@x-mid;r=np.where(x>0,g,np.minimum(g,0));rad=(np.linalg.norm(r)+np.linalg.norm((hi-lo)/2))/lam
        opt=nnls(A,y)[0];assert np.linalg.norm(opt-x)<=rad+1e-10;coords+=n;ok+=1
    print(f'PASS {ok} conditioning bounds; {sing} singular refusals; {coords} coefficient coordinates')
if __name__=='__main__':main()
