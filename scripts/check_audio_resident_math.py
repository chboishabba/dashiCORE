"""Independent literal audio shader arithmetic; not Vulkan execution."""
import numpy as np

def emulate(x, rows, dt):
    ct=np.complex64 if dt==np.float32 else np.complex128
    m=len(x)//2; bins=m+1; count=len(rows); pairs=(count+2)//2
    packed=np.empty(m,dtype=ct);packed.real=x[::2];packed.imag=x[1::2]
    z=np.fft.fft(packed).astype(ct);k=np.arange(bins)
    w=np.exp(-2j*np.pi*k/(2*m)).astype(ct);w[0]=1;w[-1]=-1
    a=z[k%m];b=z[(-k)%m].conj();d=a-b;wd=w*d
    y=(dt(.5)*(a+b+wd.imag-1j*wd.real)).astype(ct)
    scale=np.maximum(abs(y.real),abs(y.imag));safe=np.where(scale==0,dt(1),scale)
    mag=(scale*np.sqrt((y.real/safe)**2+(y.imag/safe)**2)).astype(dt)
    weights=np.zeros((2*pairs,bins),dtype=dt);weights[:count]=rows
    terms=weights*mag;terms[count]=mag*mag
    lanes=np.zeros((2*pairs,64),dtype=dt)
    for base in range(0,bins,64):
        size=min(64,bins-base);lanes[:,:size]+=terms[:,base:base+size]
    for stride in (32,16,8,4,2,1):lanes[:,:stride]+=lanes[:,stride:2*stride]
    return lanes[:,0],mag

def main():
    rng=np.random.default_rng(369);summary=[]
    for dt in (np.float32,np.float64):
        checks=values=0;max_scaled=0.
        for n in (2,4,6,12,18,32,54,128,256,1024,4096,16384,32768,65536):
            for rows_n in (1,2,3,45,90):
                rows=rng.random((rows_n,n//2+1));rows/=np.linalg.norm(rows,axis=1,keepdims=True);rows=rows.astype(dt)
                for x in (np.zeros(n),np.ones(n),(-1.)**np.arange(n),rng.uniform(-1,1,n)):
                    x=x.astype(dt);out,mag=emulate(x,rows,dt)
                    ref=np.abs(np.fft.rfft(x.astype(np.float64)))
                    want=np.r_[rows.astype(np.float64)@ref,ref@ref]
                    err=np.max(np.abs(out[:rows_n+1]-want)/np.maximum(1,np.abs(want)))
                    max_scaled=max(max_scaled,err)
                    tol=5e-5 if dt==np.float32 else 1e-10
                    assert err<=tol,(n,rows_n,dt,err)
                    assert np.all(out[rows_n+1:]==0)
                    assert np.allclose(mag,ref,atol=tol,rtol=tol)
                    checks+=1;values+=len(want)
        summary.append((dt.__name__,checks,values,max_scaled))
    print('PASS',summary)
if __name__=='__main__':main()
