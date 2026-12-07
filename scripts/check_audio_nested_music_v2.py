"""Nominal harmonic dictionary stop-rule diagnostic; not a corpus or GPU run."""
import numpy as np
from check_audio_nested import fit_box as old_box,rank_box,exact_masks

def fit_box(A,lo,hi,q):
    G=A.T@A; H=np.linalg.inv(G);rho=np.max(np.sum(abs(np.eye(len(G))-G@H),axis=1));lam=(1-rho)/np.max(np.sum(abs(H),axis=1))
    mid=lo+(hi-lo)/2;x=np.zeros(len(lo))
    for _ in range(32):
        for j in range(len(x)):x[j]=max(0,x[j]+(mid[j]-G[j]@x)/G[j,j])
    g=G@x-mid;r=np.where(x>0,g,np.minimum(0,g));radius=(np.linalg.norm(r)+np.linalg.norm((hi-lo)/2))/lam
    l,u=old_box(A,lo,hi,q)
    return np.maximum(l,np.maximum(0,x-radius)),np.minimum(u,x+radius)
from scipy.optimize import nnls

def main():
    n=16384;rate=48000;t=np.arange(n)/rate;win=np.hanning(n);notes=np.arange(40,85);h=np.arange(1,7);families=[]
    for decay,fund in ((1.2,1.),(.45,.18)):
        cols=[]
        for p in notes:
            amps=h.astype(float)**-decay;amps[0]*=fund
            v=np.abs(np.fft.rfft(win*(np.cos(2*np.pi*t[:,None]*440*2**((p-69)/12)*h)@amps)))
            cols.append(v/np.linalg.norm(v))
        families.append(np.array(cols).T)
    rng=np.random.default_rng(369);levels=(16,32,64,128,256,8193);counts={k:0 for k in levels};unresolved=0;false=0
    # Single-family ideal additive test: known dictionary, no acoustic phase error.
    for A in families:
        ix=np.argsort(-A,axis=0,kind='stable')
        for root in (48,52,57):
            for shape in ((0,4,7),(0,3,7,9)):
                x=np.zeros(45);x[[np.where(notes==root+p)[0][0] for p in shape]]=rng.uniform(.7,1.3,len(shape))
                y=A@x;q=y@y;z=A.T@y;true=exact_masks(np.bincount(notes%12,weights=x,minlength=12));stop=False
                for k in levels:
                    B=np.zeros_like(A);np.put_along_axis(B,ix[:k],np.take_along_axis(A,ix[:k],axis=0),axis=0)
                    lo=B.T@y;hi=lo+np.linalg.norm(A-B,axis=0)*np.sqrt(q)
                    l,u=fit_box(A,lo,hi,q);m,s=rank_box(np.bincount(notes%12,weights=l,minlength=12),np.bincount(notes%12,weights=u,minlength=12))
                    if not true<=m:false+=1
                    if len(m)==1 and not s:counts[k]+=1;stop=True;break
                if not stop:unresolved+=1
    print('12 ideal additive harmonic cases; first single-mask levels:',counts,'unresolved:',unresolved,'false elimination:',false)
    assert false==0
if __name__=='__main__':main()
