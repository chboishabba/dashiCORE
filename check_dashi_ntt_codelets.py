"""Independent scalar and original manifest controls for the NTT codelet."""
import argparse
import numpy as np
from gpu_dashi_fourier_plan import validate_schedule,rust_schedule
from gpu_dashi_ntt import FIELDS,check_field,compile_ntt,emulate

def butterfly(x,w,p):
    r=len(x);x0,x1=x[:2]
    if r==2:return [(x0+x1)%p,(x0-x1)%p]
    if r==3:
        x2=x[2];t=w*(x1-x2)
        return [(x0+x1+x2)%p,(x0-x2+t)%p,(x0-x1-t)%p]
    x2,x3=x[2:];s=x0+x2;t=x0-x2;u=x1+x3;v=w*(x1-x3)
    return [(s+u)%p,(t+v)%p,(s-u)%p,(t-v)%p]

def main():
    ap=argparse.ArgumentParser();ap.add_argument("--rust",required=True);ap.add_argument("--gpu",action="store_true");ap.add_argument("--device",type=int,default=0);args=ap.parse_args()
    rng=np.random.default_rng(369);schedule=lambda n,i:rust_schedule(args.rust,n,i);checks=0
    if args.gpu:
        from gpu_vulkan_dispatcher import create_vulkan_handles,VulkanDispatchConfig
        from gpu_dashi_fourier_resident import ResidentFourier
        h=create_vulkan_handles(VulkanDispatchConfig(device_index=args.device))
    for p in FIELDS:
        g=check_field(p)
        for r in (2,3,4):
            if (p-1)%r:continue
            for sign in (1,-1):
                w=pow(g,sign*((p-1)//r),p)
                for _ in range(256):
                    x=list(map(int,rng.integers(0,p,r,dtype=np.uint32)))
                    assert butterfly(x,w,p)==[sum(v*pow(w,j*k,p) for j,v in enumerate(x))%p for k in range(r)];checks+=r
        for n in (4,9,16,27,64,81,256,729):
            if (p-1)%n:continue
            for inverse in (False,True):
                m=schedule(n,inverse);validate_schedule(n,inverse,m)
                bad=dict(m);bad["gather"]=list(m["gather"]);bad["gather"][0],bad["gather"][1]=bad["gather"][1],bad["gather"][0]
                try:validate_schedule(n,inverse,bad)
                except ValueError:pass
                else:raise AssertionError("wrong permutation admitted")
                x=rng.integers(0,p,n,dtype=np.uint32)
                if args.gpu:
                    y=[]
                    for generic in (True,False):
                        plan=compile_ntt(n,p,inverse,schedule,generic=generic);r=ResidentFourier(h,plan);got,_=r.run_io(x);r.close()
                        np.testing.assert_array_equal(got,emulate(plan,x));y.append(got)
                    np.testing.assert_array_equal(*y);checks+=n
    if args.gpu:h.close()
    print("PASS",checks,"scalar or GPU comparisons; GPU",args.gpu)
if __name__=="__main__":main()
