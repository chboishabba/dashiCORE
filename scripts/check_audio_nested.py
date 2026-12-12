"""Independent nested projection and model-mask retention tests. No Vulkan or Rust."""
import math
import numpy as np
from scipy.optimize import nnls

SHAPES=((0,4,7),(0,3,7),(0,3,6),(0,4,8),(0,2,7),(0,5,7),(0,4,7,10),(0,4,7,11),(0,3,7,10),(0,3,7,11),(0,3,6,10),(0,3,6,9),(0,4,7,9),(0,3,7,9),(0,2,4,7,10),(0,2,4,7,11),(0,2,3,7,10))
T=np.array([[int((p-r)%12 in s) for p in range(12)] for r in range(12) for s in SHAPES])
MASK=T@ (1<<np.arange(12))

def rank_box(l,u,f=.3):
    pl=max(l);pu=max(u)
    if pu==0:return set(),True
    a=np.minimum(1,l/pu/f);b=np.minimum(1,u/pl/f) if pl else (u>0).astype(float)
    lower=(T*(1-b)+(1-T)*a).sum(1);upper=(T*(1-a)+(1-T)*b).sum(1)
    return set(MASK[lower<=min(upper)+1e-9]),pl==0

def exact_masks(c):
    if max(c)==0:return set()
    occ=np.minimum(1,c/max(c)/.3);v=np.abs(T-occ).sum(1)
    return set(MASK[v<=min(v)+1e-9])

def coeff_box(G,gx,R,q):
    norms=np.sqrt(np.diag(G));l=np.zeros(len(G));u=np.sqrt(q)/norms
    rl=np.maximum(0,gx-norms*R);ru=gx+norms*R
    for _ in range(8):
        for i in range(len(G)):
            a=G[i].copy();a[i]=0
            sl=a@l;su=a@u;slack=512*np.finfo(float).eps*(abs(ru[i])+abs(sl)+abs(su)+1)
            l[i]=max(l[i],max(0,(rl[i]-su-slack)/G[i,i]))
            u[i]=min(u[i],max(0,(ru[i]-sl+slack)/G[i,i]))
    return l,u

def fit_box(A,lo,hi,q):
    G=A.T@A;c=A.sum(0);mid=lo+(hi-lo)/2;x=np.zeros(len(lo))
    for _ in range(32):
        for j in range(len(x)):x[j]=max(0,x[j]+(mid[j]-G[j]@x)/G[j,j])
    gx=G@x;t=max(0,max((hi-gx)/c));g=x@gx
    gap=max(0,g-lo@x+t*(c@x)+len(A)*t*t/2)
    return coeff_box(G,gx,math.sqrt(2*gap),q)

def tail(v):
    s=1<<40;z=sum(math.ceil(float(x)*s)**2 for x in v);q=math.isqrt(z)
    return (q+(q*q<z))/s

def main():
    rng=np.random.default_rng(369);increments=coords=opt=rankchecks=0
    for t in range(240):
        m=int(rng.integers(3,100));n=int(rng.integers(1,9))*2
        A=rng.random((m,n));A/=np.linalg.norm(A,axis=0)
        if t%4==0:A[:,1]=A[:,0]
        y=rng.random(m);q=y@y;truth=A.T@y;order=np.argsort(-A,axis=0,kind='stable')
        levels=sorted(set(min(k,m) for k in (2,4,8,16,32,m)))
        head=np.zeros(n);pos=np.zeros(n//2,dtype=int);used=np.zeros_like(A,dtype=bool)
        def step(j,end):
            nonlocal increments
            for row in (j,j+n//2):
                ix=order[pos[j]:end,row];assert not used[ix,row].any();used[ix,row]=True
                head[row]+=A[ix,row]@y[ix];increments+=len(ix)
            pos[j]=end
        for j in range(n//2):step(j,levels[0])
        x=nnls(A,y)[0]
        while True:
            eps=np.array([tail(A[~used[:,j],j]) for j in range(n)])
            hi=head+eps*np.sqrt(q);assert np.all(head<=truth+1e-11) and np.all(truth<=hi+1e-11);coords+=n
            l,u=fit_box(A,head,hi,q);assert np.all(l<=x+1e-9) and np.all(x<=u+1e-9);opt+=n
            lc=np.bincount(np.arange(n)%12,weights=l,minlength=12);uc=np.bincount(np.arange(n)%12,weights=u,minlength=12)
            xc=np.bincount(np.arange(n)%12,weights=x,minlength=12);masks,silence=rank_box(lc,uc)
            assert exact_masks(xc)<=masks and (max(xc)>0 or silence);rankchecks+=1
            active=np.flatnonzero(pos<m)
            if not len(active):break
            j=int(rng.choice(active));step(j,levels[levels.index(pos[j])+1])
        assert used.all() and np.allclose(head,truth,atol=1e-11)
    for _ in range(3000):
        lo=rng.random(12);hi=lo+rng.random(12);c=lo+rng.random(12)*(hi-lo)
        lo[rng.random(12)<.3]=0
        masks,s=rank_box(lo,hi);assert exact_masks(c)<=masks;rankchecks+=1
    for mask in T:
        m,s=rank_box(mask,mask);assert m==exact_masks(mask) and not s;rankchecks+=1
    print(f'PASS 240 nested charts; {increments} disjoint coefficient acquisitions; {coords} projection enclosures; {opt} optimal-coefficient enclosures; {rankchecks} mask retention checks')
if __name__=='__main__':main()
