"""Local correctness harness; CPU emulation is not GPU performance."""
import argparse
import numpy as np
from gpu_dashi_fourier_plan import compile_plan, rust_schedule, structured_plan, ZERO

def emulate(p,x):
    for op in p.ops:
        if op.kind=="fused":
            n,span,packed,flags=op.params
            if flags&256:x=x[op.phase]
            for h in range(flags&7):
                r=1+((packed>>(4*h))&15);span*=r;m=span//r
                i=np.arange(n);base=i//span*span;k=i%span
                y=np.zeros(n,dtype=p.dtype)
                for j in range(r):
                    y+=x[base+j*m+k%m]*op.table[(j*k*(n//span))%n]
                x=y
            if flags&512:x=x/n
            continue
        if op.kind=="affine":
            y=np.zeros(op.n,dtype=p.dtype);valid=op.table!=ZERO
            y[valid]=x[op.table[valid]]*op.phase[valid]
        else:
            n,s,r,norm=op.params;m=s//r
            i=np.arange(n);base=i//s*s;k=i%s
            y=np.zeros(n,dtype=p.dtype)
            for j in range(r):
                idx=base+j*m+k%m
                if op.kind=="first":idx=op.phase[idx]
                y+=x[idx]*op.table[(j*k*(n//s))%n]
            if norm:y/=n
        x=y
    return x

def compare(p,x,actual):
    want=np.fft.ifft(x) if p.inverse else np.fft.fft(x)
    err=np.linalg.norm(actual-want)/max(np.linalg.norm(want),1e-30)
    tol=3e-5 if p.dtype==np.dtype("complex64") else 3e-12
    if not np.isfinite(err) or err>tol:raise AssertionError((p.n,p.dtype,p.inverse,err,tol))
    return float(err)

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--rust",required=True)
    args=ap.parse_args();schedule=lambda n,i:rust_schedule(args.rust,n,i)
    rng=np.random.default_rng(369);count=0;worst={}
    for dtype in (np.complex64,np.complex128):
        for n in (1,2,3,5,6,9,17,25,27,54,81,127,243,729,1009,4096,19683,65536,131072):
            x=(rng.normal(size=n)+1j*rng.normal(size=n)).astype(dtype)
            for inv in (False,True):
                p=compile_plan(n,inv,dtype,schedule)
                err=compare(p,x,emulate(p,x));count+=1
                baseline=compile_plan(n,inv,dtype,schedule,fuse=False)
                compare(baseline,x,emulate(baseline,x));count+=1
                assert len(p.ops)<=len(baseline.ops)
                key=str(np.dtype(dtype));worst[key]=max(worst.get(key,0),err)
        x=(rng.normal(size=27)+1j*rng.normal(size=27)).astype(dtype)
        a=np.arange(27)[::-1]; b=np.roll(np.arange(27),3)
        f=np.exp(2j*np.pi*np.arange(27)/27).astype(dtype)
        g=(np.arange(27)%3!=0).astype(dtype)
        p=structured_plan(27,dtype,[(a,f),(b,g)])
        assert len(p.ops)==1
        np.testing.assert_allclose(emulate(p,x),(x[a]*f)[b]*g,rtol=3e-6,atol=3e-6)
        count+=1
    print({"status":"PASS","checks":count,"worst_relative_l2":worst})
if __name__=="__main__":main()
