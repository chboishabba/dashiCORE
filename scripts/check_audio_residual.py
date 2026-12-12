"""JMD/DASHI: exact integer envelopes, phase-cancellation counterexample."""
from random import Random
from itertools import product
from fractions import Fraction
import numpy as np

def bounds(A, bands, sweeps=8):
    n=len(A[0]); lo=[0]*n
    hi=[min((u+a[j]-1)//a[j] for a,(_,u) in zip(A,bands) if a[j]) for j in range(n)]
    for _ in range(sweeps):
        prev=(lo[:],hi[:])
        for a,(l,u) in zip(A,bands):
            for j,c in enumerate(a):
                if not c: continue
                other_hi=sum(a[k]*hi[k] for k in range(n) if k!=j)
                other_lo=sum(a[k]*lo[k] for k in range(n) if k!=j)
                if other_lo>u: return None
                lo[j]=max(lo[j],max(0,l-other_hi)//c)
                hi[j]=min(hi[j],(u-other_lo+c-1)//c)
                if lo[j]>hi[j]: return None
            if sum(c*x for c,x in zip(a,lo))>u or sum(c*x for c,x in zip(a,hi))<l:return None
        if prev==(lo,hi):break
    return lo,hi

def main():
    r=Random(369); count=0; narrow=0
    for _ in range(2000):
        n=r.randrange(2,6); m=r.randrange(2,7)
        A=[[r.randrange(5) for _ in range(n)] for _ in range(m)]
        for j in range(n):
            if not any(a[j] for a in A): A[0][j]=1
        x=[Fraction(r.randrange(25),4) for _ in range(n)]
        y=[sum(c*v for c,v in zip(a,x)) for a in A]
        bands=[(max(0,int(v)-r.randrange(3)), -(-v.numerator//v.denominator)+r.randrange(3)) for v in y]
        l,u=bounds(A,bands)
        assert all(a<=v<=b for a,v,b in zip(l,x,u)); count+=n
        # Independent exhaustive integer candidates, for small matrices only.
        if n<=3 and max(u)<=14:
            for q in product(range(15), repeat=n):
                if all(a<=sum(c*v for c,v in zip(row,q))<=b for row,(a,b) in zip(A,bands)):
                    assert all(a<=v<=b for a,v,b in zip(l,q,u)); narrow+=1
    assert bounds([[1,1]],[(6,6)])==([0,0],[6,6])
    assert bounds([[1,1],[1,0]],[(6,6),(4,4)])==([4,2],[4,2])
    assert bounds([[1],[1]],[(1,1),(2,2)]) is None
    t=np.arange(16384)/48000; f=130.81278265
    c=np.sin(2*np.pi*f*t); g=np.sin(2*np.pi*3*f*t)
    y1=c; y2=(c+g)-g
    err=np.max(np.abs(y1-y2)); fft_err=np.max(np.abs(np.fft.rfft(y1)-np.fft.rfft(y2)))
    assert err<1e-14 and fft_err<1e-10
    print('PASS 2000 rational fixtures;',count,'coordinate containments;',narrow,'integer feasible point containments; cancellation',err,fft_err)
    import matplotlib.pyplot as plt
    fig,axs=plt.subplots(1,3,figsize=(15,4.7),layout='constrained')
    k=t<.022
    ax=axs[0]; ax.plot(t[k]*1000,(c+g)[k],label='C + its third partial',alpha=.8);ax.plot(t[k]*1000,-g[k],label='G source, opposite phase');ax.plot(t[k]*1000,y2[k],label='Sum = C alone',lw=2.5);ax.set(title='1. Two sources can sound identical to one',xlabel='Time (ms)',ylabel='Pressure (relative units)');ax.legend(fontsize=8,loc='lower right')
    ax=axs[1]; ax.plot([0,6],[6,0],lw=4,label='One shared reading: x+y=6');ax.scatter([0,6,4],[6,0,2],zorder=3);ax.set(xlim=(-.3,6.3),ylim=(-.3,6.3),xlabel='Note A amplitude',ylabel='Note B amplitude',title='2. Shared energy leaves a whole segment');ax.legend(fontsize=8);ax.grid(alpha=.2)
    ax=axs[2];ax.plot([0,6],[6,0],lw=3,label='Shared reading');ax.axvline(4,ls='--',label='Independent reading: x=4');ax.scatter([4],[2],s=100,zorder=3,label='Unique solution (4,2)');ax.set(xlim=(-.3,6.3),ylim=(-.3,6.3),xlabel='Note A amplitude',ylabel='Note B amplitude',title='3. An independent reading resolves it');ax.legend(fontsize=8);ax.grid(alpha=.2)
    fig.suptitle('Acoustic ambiguity and the residual-acquisition rule',fontsize=16,weight='bold');fig.savefig(__import__('sys').argv[1] if len(__import__('sys').argv)>1 else 'audio_residual_geometry.png',dpi=150)
if __name__=='__main__':main()
