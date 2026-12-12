"""Real-input FFT via half-length complex transform; JMD/DASHI reuse, classical packing."""
import numpy as np

def pack(x):return x[::2]+1j*x[1::2]
def unpack(z):
    m=len(z);k=np.arange(m+1);a=z[k%m];b=np.conj(z[(-k)%m]);w=np.exp(-1j*np.pi*k/m)
    return .5*((a+b)-1j*w*(a-b))

def main():
    rng=np.random.default_rng(369);count=0;bins=0;worst=0
    for n in [2,4,6,8,12,18,24,36,54,96,128,256,1024,4096,8192,16384,32768,65536]:
        for x in [np.ones(n),(-1.)**np.arange(n),np.eye(1,n,0).ravel(),np.sin(2*np.pi*3*np.arange(n)/n)]+[rng.uniform(-1,1,n) for _ in range(10)]:
            y=unpack(np.fft.fft(pack(x)));ref=np.fft.rfft(x);err=np.max(np.abs(y-ref));worst=max(worst,err)
            assert np.allclose(y,ref,atol=1e-10,rtol=1e-12);count+=1;bins+=len(y)
    print(f'PASS {count} packed real transforms, {bins} complex bins, max abs error {worst:.3g}')
if __name__=='__main__':main()
