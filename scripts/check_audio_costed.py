"""Independent P9 consumer-cut and costed acquisition experiment; no GPU or Rust."""
import numpy as np
from scipy.optimize import nnls
from check_audio_nested import T,MASK,rank_box,exact_masks

U=np.unique(T,axis=0); UM=U@(1<<np.arange(12)); D=U[:,None,:]-U[None,:,:]
DP=np.maximum(D,0); DN=np.minimum(D,0)

def occupancy(l,u):
    a=np.zeros(12);b=np.zeros(12)
    for i in range(12):
        other=np.arange(12)!=i
        den=max(l[i],max(u[other]));a[i]=min(1,l[i]/den/.3) if den else 0
        den=max(u[i],max(l[other]));b[i]=min(1,u[i]/den/.3) if den else 0
    return a,b

def pair_rank(l,u):
    if max(u)==0:return set(),True
    a,b=occupancy(l,u)
    lower=DP@(1-2*b)+DN@(1-2*a)
    return set(UM[np.max(lower,axis=1)<=1e-9]),max(l)==0

def main():
    rng=np.random.default_rng(369);strict=0;saved=0;old_total=new_total=0
    for _ in range(3000):
        center=rng.random(12);center[rng.random(12)<.5]=0
        width=rng.random(12)*rng.uniform(0,.5);lo=np.maximum(0,center-width);hi=center+width
        old,s=rank_box(lo,hi);new,ss=pair_rank(lo,hi);assert new<=old and s==ss
        for _ in range(4):
            c=lo+rng.random(12)*(hi-lo);assert exact_masks(c)<=new
        strict+=len(new)<len(old);saved+=len(old)-len(new);old_total+=len(old);new_total+=len(new)
    for t in T:
        assert pair_rank(t,t)[0]==exact_masks(t)
    print('PASS 3000 boxes, 12000 sampled chroma, 204 templates; strict',strict,'removed',saved,'total',old_total,new_total)

if __name__=='__main__':main()

# Same chart costs and greedy selection intended for the resident planner.
def choose(level,tail,cost,width,weight,limit=8,charge=256):
    groups={}
    for j,k in enumerate(level):
        if k+1==len(tail):continue
        gain=sum(max(0,width[i]-tail[k+1,i]) for i in (j,j+len(level)))*weight[j]
        groups.setdefault(k,[]).append((gain,cost[k,j],j))
    best=None
    for k,items in groups.items():
        items.sort(key=lambda x:(-x[0]/x[1],x[2]));g=c=0;js=[]
        for gain,co,j in items[:limit]:
            g+=gain;c+=co;js.append(j)
            key=(g/(charge+c),g,-c,-k)
            if best is None or key>best[0]:best=(key,tuple(sorted(js)))
    return () if best is None else best[1]

def run_music():
    import math
    from collections import Counter
    n=16384;t=np.arange(n)/48000;win=np.hanning(n);notes=np.arange(40,85);h=np.arange(1,7);families=[]
    for decay,fund in ((1.2,1.),(.45,.18)):
        cols=[]
        for p in notes:
            amp=h.astype(float)**-decay;amp[0]*=fund
            v=np.abs(np.fft.rfft(win*(np.cos(2*np.pi*t[:,None]*440*2**((p-69)/12)*h)@amp)))
            cols.append(v/np.linalg.norm(v))
        families.append(np.array(cols).T)
    A=np.concatenate(families,axis=1);rank=np.argsort(-A,axis=0,kind='stable');levels=[16,32,64,128,256,8193];tails=[];cost=[]
    for k in levels:
        tails.append(np.linalg.norm(np.take_along_axis(A,rank[k:],axis=0),axis=0))
    tails=np.array(tails)
    for l,k in enumerate(levels):
        prev=0 if l==0 else levels[l-1]
        cost.append([len(np.union1d(rank[prev:k,j],rank[prev:k,j+45])) for j in range(45)])
    cost=np.array(cost);cache=[]
    for a in families:
        g=a.T@a;H=np.linalg.inv(g);rho=np.linalg.norm(np.eye(45)-g@H,np.inf);lam=(1-rho)/np.linalg.norm(H,np.inf);cache.append((g,lam))
    rng=np.random.default_rng(369);results={p:[] for p in ('width','costed','uniform')}
    for f,a in enumerate(families):
        for root in (48,52,57):
            for shape in ((0,4,7),(0,3,7,9)):
                x=np.zeros(45);x[[np.where(notes==root+p)[0][0] for p in shape]]=rng.uniform(.7,1.3,len(shape));y=a@x;q=y@y;R=np.sqrt(q)
                full=A.T@y;truth=exact_masks(np.bincount(notes%12,weights=x,minlength=12));heads=[]
                for k in levels:
                    ix=rank[:k];heads.append((np.take_along_axis(A,ix,axis=0)*y[ix]).sum(0))
                heads=np.array(heads)
                for policy in results:
                    lev=np.zeros(45,dtype=int);spent=int(cost[0].sum());queries=1;lo=np.zeros(90);hi=np.full(90,np.inf);stop=False
                    for step in range(64):
                        lev2=np.tile(lev,2);ind=np.arange(90);head=heads[lev2,ind];width=tails[lev2,ind]*R
                        lo=np.maximum(lo,head);hi=np.minimum(hi,head+width+1e-12);assert np.all(lo<=full+1e-11) and np.all(full<=hi+1e-11)
                        fits=[]
                        for b,(G,lam) in enumerate(cache):
                            l=lo[b*45:(b+1)*45];u=hi[b*45:(b+1)*45];mid=l+(u-l)/2;z=np.zeros(45)
                            for _ in range(32):
                                for j in range(45):z[j]=max(0,z[j]+(mid[j]-G[j]@z)/G[j,j])
                            grad=G@z-mid;r=np.where(z>0,grad,np.minimum(0,grad));res=np.linalg.norm(r)+np.linalg.norm((u-l)/2);rad=res/lam
                            gap=res**2/(2*lam);g=z@G@z;pl=max(0,(q-2*u@z+g)/2-gap);pu=max(0,(q-2*l@z+g)/2)
                            cl=np.bincount(notes%12,weights=np.maximum(0,z-rad),minlength=12);cu=np.bincount(notes%12,weights=z+rad,minlength=12)
                            fits.append((pl,pu,*pair_rank(cl,cu)))
                        best=min(v[1] for v in fits);ret=[v for v in fits if v[0]<=best+1e-12];masks=set().union(*(v[2] for v in ret));silence=any(v[3] for v in ret);assert truth<=masks
                        if len(masks)==1 and not silence:stop=True;break
                        active=np.flatnonzero(lev+1<len(levels));w=hi-lo
                        if not len(active):break
                        if policy=='width':js=sorted(active,key=lambda j:(-w[j]-w[j+45],j))[:8]
                        elif policy=='uniform':js=list(active[lev[active]==min(lev[active])])
                        else:
                            p=np.mean([[(m>>i)&1 for i in range(12)] for m in masks],axis=0) if masks else np.zeros(12)
                            weight=1+4*p[notes%12]*(1-p[notes%12]);js=choose(lev,tails*R,cost[1:],w,weight,limit=45,charge=256)
                        queries+=len(set(lev[list(js)]));spent+=sum(cost[lev[j]+1,j] for j in js)
                        lev[list(js)]+=1
                    results[policy].append((stop,spent,queries))
    for p,v in results.items():print(p,'stops',sum(x[0] for x in v),'entries',sum(x[1] for x in v),'queries',sum(x[2] for x in v),'median entries',np.median([x[1] for x in v]))
