"""Controlled C3 phase-power acquisition; JMD/DASHI, classical phase cycling."""
import numpy as np

def readback(p):
    s=sum(p)/3
    q=complex((2*p[0]-p[1]-p[2])/6,(p[2]-p[1])/(2*np.sqrt(3)))
    d=max(0,s*s-4*abs(q)**2)
    large=(s+np.sqrt(d))/2
    small=abs(q)**2/large if large else 0
    return s,q,np.array([small,large])

def main():
    rng=np.random.default_rng(369);w=np.exp(2j*np.pi*np.arange(3)/3);worst=0
    cases=[(0,0),(1,0),(0,1),(1,-1),(1,1),(1,1j)]+[(complex(*rng.normal(size=2)),complex(*rng.normal(size=2))) for _ in range(10000)]
    for a,b in cases:
        p=abs(b+a*w)**2;s,q,roots=readback(p);expected=sorted([abs(a)**2,abs(b)**2]);err=max(abs(roots-expected));worst=max(worst,err)
        assert np.allclose(s,abs(a)**2+abs(b)**2,rtol=1e-12,atol=1e-12)
        assert np.allclose(q,a*np.conj(b),rtol=1e-12,atol=1e-12)
        assert np.allclose(roots,expected,rtol=1e-7,atol=1e-7)
    print('PASS',len(cases),'controlled C3 power reconstructions; max unordered power error',worst)
if __name__=='__main__':main()
