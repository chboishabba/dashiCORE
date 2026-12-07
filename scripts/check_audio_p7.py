"""Independent sparse/NNLS/coherent and temporal controls, no GPU execution."""
import math,itertools
import numpy as np
from scipy.optimize import nnls

def tail(v):
    scale=1<<40;s=sum(math.ceil(float(x)*scale)**2 for x in v);q=math.isqrt(s)
    return (q+(q*q<s))/scale

def envelope(A,lo,hi,ql,qu,x):
    G=A.T@A;c=A.sum(axis=0);gx=G@x;g=x@gx
    t=max(0.,max((hi-gx)/c));gap=g-lo@x+t*(c@x)+len(A)*t*t/2
    pl=max(0.,(ql-2*hi@x+g)/2);pu=max(0.,(qu-2*lo@x+g)/2)
    return max(0.,pl-max(0.,gap)),pu,max(0.,gap)

def margins(frames,cost):
    def go(reverse=False,upper=False):
        f=frames[::-1] if reverse else frames
        a=[np.array([x[1+upper] for x in f[0]],dtype=np.int64)]
        for left,right in zip(f,f[1:]):
            a.append(np.array([q[1+upper]+min(v+cost(p[0],q[0]) for v,p in zip(a[-1],left)) for q in right]))
        return a[::-1] if reverse else a
    l=go();b=go(True);u=go(upper=True);bound=min(u[-1]);return [[int(a+c-f[1]) for a,c,f in zip(x,y,z)] for x,y,z in zip(l,b,frames)],int(bound)

def main():
    r=np.random.default_rng(369);count=coords=0
    for _ in range(800):
        m=int(r.integers(8,80));n=int(r.integers(2,10));A=r.random((m,n));A/=np.linalg.norm(A,axis=0)
        if _%3==0:A[:,1]=A[:,0]
        B=A.copy();eps=[]
        for j in range(n):
            ix=np.argsort(-A[:,j],kind='stable')[int(r.integers(1,m)):];B[ix,j]=0;eps.append(tail(A[ix,j]))
        y=r.random(m);z=A.T@y;q=y@y;lo=B.T@y;hi=lo+np.array(eps)*math.sqrt(q)
        assert np.all(z>=lo-1e-12) and np.all(z<=hi+1e-12);coords+=n
        x=nnls(A,y)[0] if _%2 else r.random(n)
        opt=nnls(A,y)[0];p=.5*np.linalg.norm(A@opt-y)**2
        l,u,gap=envelope(A,lo,hi,q,q,x)
        assert l<=p+1e-10 and p<=u+1e-10
        assert .5*np.linalg.norm(A@(x-opt))**2<=gap+1e-10;count+=1
    for _ in range(3000):
        n=int(r.integers(1,20));z=r.normal(size=n)+1j*r.normal(size=n);amps=abs(z);caps=np.ceil(amps+r.random(n)*2).astype(int)
        v=abs(z.sum());l=math.floor(v);u=math.ceil(v);s=int(caps.sum());mx=int(caps.max());hi=min(s,u+2*(s-mx))
        assert l<=amps.sum()+1e-12<=hi+1e-12
    assert min(6,0+2*(6-3))==6
    paths=kept=0
    for _ in range(600):
        frames=[]
        for t in range(int(r.integers(1,6))):
            f=[]
            for j in range(int(r.integers(1,5))):
                l=int(r.integers(0,20));f.append((j,l,l+int(r.integers(0,8))))
            frames.append(f)
        cost=lambda a,b:abs(a-b)*3
        ls,upper=margins(frames,cost);allp=list(itertools.product(*frames));paths+=len(allp)
        def pc(p,hi):return sum(x[1+hi] for x in p)+sum(cost(a[0],b[0]) for a,b in zip(p,p[1:]))
        assert upper==min(pc(p,1) for p in allp)
        for t,f in enumerate(frames):
            for j,s in enumerate(f):assert ls[t][j]==min(pc(p,0) for p in allp if p[t][0]==s[0])
        exact=[tuple((j,int(r.integers(l,u+1))) for j,l,u in f) for f in frames];truth=list(itertools.product(*exact))
        best=min(sum(x[1] for x in p)+sum(cost(a[0],b[0]) for a,b in zip(p,p[1:])) for p in truth)
        for p in truth:
            v=sum(x[1] for x in p)+sum(cost(a[0],b[0]) for a,b in zip(p,p[1:]))
            if v==best:
                for t,s in enumerate(p):assert ls[t][s[0]]<=upper;kept+=1
    print(f'PASS {count} bounded NNLS cases, {coords} projection coordinate enclosures, 3000 coherent cap cases, 600 temporal graphs, {paths} exhaustive paths, {kept} optimal-state retentions')
if __name__=='__main__':main()
