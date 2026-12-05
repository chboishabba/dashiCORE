import numpy as np
from math import prod,gcd
from itertools import product
rng=np.random.default_rng(369)
# SWAR radix3 signed digit representation, exactly as original Pack5 table reinterpretation.
lut=[]
for q in range(243):
    d=[q//3**i%3 for i in range(5)];s=sum((t!=1)<<i for i,t in enumerate(d));p=sum((t==2)<<i for i,t in enumerate(d));lut.append((s,p))
def digits5(q):
    s,p=lut[q];return (~(s&~p)&31,~s&31)
def digits10(q):
    a,b=digits5(q%243),digits5(q//243);return (a[0]|b[0]<<5,a[1]|b[1]<<5)
def phase(a,b):
    s=0
    while b:s+=(a%3)*(b%3);a//=3;b//=3
    return s%3
sw=0
for h in [0,1,2,8,9,242,243,59048,*map(int,rng.integers(0,59049,8))]:
    s,p=digits10(h)
    for b in range(59049):
        bs,bp=digits10(b);live=s&bs;q=(live.bit_count()-2*((p^bp)&live).bit_count())%3
        assert q==phase(b,h);sw+=1
# Rader sidecar with conventional negative/positive phase and exact order.
rader=0;err=0
for p,g in [(17,3),(19,2),(31,3),(37,2),(73,5),(127,3),(257,3),(1009,11)]:
    orbit=np.array([pow(g,j,p) for j in range(p-1)]);assert len(set(orbit))==p-1
    x=rng.normal(size=p)+1j*rng.normal(size=p);L=p-1
    for sign in (-1,1):
        a=x[orbit[(-np.arange(L))%L]];A=np.fft.fft(a);B=np.fft.fft(np.exp(sign*2j*np.pi*orbit/p));v=A*B;v[0]+=L*x[0]
        y=np.empty(p,complex);y[0]=A[0]+x[0];y[orbit]=np.fft.ifft(v)
        if sign==1:y/=p
        z=np.fft.fft(x) if sign==-1 else np.fft.ifft(x)
        e=np.max(np.abs(z-y));assert e<1e-10;err=max(err,e);rader+=p
# Good-Thomas original cyclic frequency mapping and explicit shape.
crt=0;errgt=0
for m,n in [(2,3),(5,9),(7,16),(13,27),(16,81),(27,64)]:
    N=m*n;a=np.arange(m)[:,None];b=np.arange(n)[None,:];g=(a*n*pow(n,-1,m)+b*m*pow(m,-1,n))%N;out=(a*n+b*m)%N
    assert len(set(g.ravel()))==len(set(out.ravel()))==N
    x=rng.normal(size=N)+1j*rng.normal(size=N)
    for inv in (False,True):
        y=(np.fft.ifftn if inv else np.fft.fftn)(x[g]);z=np.empty(N,complex);z[out]=y
        want=(np.fft.ifft if inv else np.fft.fft)(x);e=np.max(np.abs(z-want));assert e<1e-10;errgt=max(errgt,e);crt+=N
# Montgomery encoded pointwise product and compact image: independent direct finite-field DFT.
ntt=0;image=0;W=1<<32
for p,g,ns in [(998244353,3,[4,8,16,32,64]),(1004535809,3,[4,8,16,32,64]),(483729409,23,[3,9,27,81])]:
    ni=-pow(p,-1,W)%W;R=W%p
    def mont(a,b):
        v=a*b;q=(v*ni)%W;t=(v+q*p)//W;return t-p if t>=p else t
    for n in ns:
        w=pow(g,(p-1)//n,p)
        def F(x,inv=False):
            z=pow(w,-1,p) if inv else w;s=pow(n,-1,p) if inv else 1
            return [s*sum(int(v)*pow(z,j*k,p) for j,v in enumerate(x))%p for k in range(n)]
        a=list(map(int,rng.integers(0,p,n)));b=list(map(int,rng.integers(0,p,n)))
        A=F(a);B=F(b);c=[mont(mont(x,R*R%p),mont(y,R*R%p)) for x,y in zip(A,B)]
        assert F([mont(v,1) for v in c],True)==[sum(a[j]*b[(k-j)%n] for j in range(n))%p for k in range(n)];ntt+=n
        B[::3]=[0]*len(B[::3]);b=F(B,True);active=[i for i,v in enumerate(B) if v];compact=[A[i]*B[i]%p for i in active];expanded=[0]*n
        for i,v in zip(active,compact):expanded[i]=v
        assert F(expanded,True)==[sum(a[j]*b[(k-j)%n] for j in range(n))%p for k in range(n)];image+=n
print(dict(swar_dot_comparisons=sw,rader_outputs=rader,rader_max_error=err,good_thomas_outputs=crt,good_thomas_max_error=errgt,montgomery_product_outputs=ntt,image_outputs=image))
