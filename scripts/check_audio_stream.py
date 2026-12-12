"""Independent reproduction of original Plan stage indices and causal PCM windows."""
import numpy as np
from random import Random
from itertools import product


def gather(n, radices):
    out=[]
    def visit(base,stride,rs):
        if not rs:out.append(base);return
        for j in range(rs[0]):visit(base+j*stride,stride*rs[0],rs[1:])
    visit(0,1,radices)
    assert sorted(out)==list(range(n))
    return out


def transform(x,radices):
    n=len(x); roots=np.exp(-2j*np.pi*np.arange(n)/n)
    a=np.array(x,dtype=complex)[gather(n,radices)]
    span=1
    for r in reversed(radices):
        span*=r;m=span//r; b=np.zeros(n,dtype=complex)
        for i in range(n):
            base=i//span*span;k=i%span
            for j in range(r):b[i]+=a[base+j*m+k%m]*roots[(j*k*(n//span))%n]
        a=b
    return a


def stream(x,n,hop,chunks,start):
    ring=np.zeros(n);window=np.hanning(n);write=0;until=n;pos=start;frames=[];i=0
    for size in chunks:
        for v in x[i:i+size]:
            ring[write]=v;write=(write+1)%n;pos+=1;until-=1
            if not until:
                frames.append((pos,ring[(write+np.arange(n))%n]*window));until=hop
        i+=size
    assert i==len(x)
    return frames


def main():
    rng=np.random.default_rng(369);random=Random(369);nfft=0;bins=0;maxerr=0
    for r in range(1,5):
        for rs in product((2,3,4,5),repeat=r):
            n=int(np.prod(rs));x=rng.uniform(-1,1,n)
            a=transform(x,rs)[:n//2+1];b=np.fft.rfft(x)
            err=float(np.max(np.abs(a-b)));maxerr=max(maxerr,err)
            assert np.allclose(a,b,rtol=1e-11,atol=1e-11);nfft+=1;bins+=len(b)
    frames=0
    for _ in range(300):
        n=random.randrange(3,257);hop=random.randrange(1,n+1);start=random.randrange(10000)
        x=rng.uniform(-1,1,random.randrange(0,1500));chunks=[];left=len(x)
        while left:
            size=min(left,random.randrange(1,100));chunks.append(size);left-=size
        got=stream(x,n,hop,chunks,start)
        expect=list(range(n,len(x)+1,hop));assert [t for t,_ in got]==[start+t for t in expect]
        for (_,v),e in zip(got,expect):assert np.allclose(v,x[e-n:e]*np.hanning(n),rtol=0,atol=0);frames+=1
    print(f'PASS {nfft} schedules, {bins} one-sided complex outputs, max error {maxerr:.3g}; 300 chunk patterns, {frames} causal window readbacks')
if __name__=='__main__':main()
