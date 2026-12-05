"""Matched exact native product controls. Local Vulkan only; no CPU fallback.

Every timed result checked against independent integer arithmetic.
Host compilation, submit/fence, GPU timestamp and IO are separate.
A refused plan is recorded, not assigned a timing or silently replaced.
"""
import argparse,json,time,sys
from pathlib import Path
from statistics import median
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
from gpu_dashi_fourier_plan import rust_schedule
from gpu_dashi_fourier_resident import ResidentFourier
from gpu_vulkan_dispatcher import create_vulkan_handles,VulkanDispatchConfig,vk
from gpu_dashi_products import compile_product
from gpu_dashi_native_recursive_product import compile_recursive_product
from gpu_dashi_extension_fibre import cyclic_quotient
from gpu_dashi_quotient_spectral import compile_quotient_spectral
from gpu_dashi_limb_integer import compile_limb_integer,pack_integer_words,unpack_integer_words,carry_routes

def timed(f,*a):
    t=time.perf_counter();v=f(*a);return v,(time.perf_counter()-t)*1000

def words_value(x):
    return int.from_bytes(np.asarray(x,dtype="<u4").tobytes(),"little")

def cyclic_oracle(a,b,p):
    # Independent carry-free integer embedding, not a timed candidate.
    n=len(a);w=(int(n*(p-1)**2).bit_length()+7)//8
    x=int.from_bytes(b"".join(int(v).to_bytes(w,"little") for v in a),"little")
    y=int.from_bytes(b"".join(int(v).to_bytes(w,"little") for v in b),"little")
    z=(x*y).to_bytes(2*n*w,"little")
    c=[int.from_bytes(z[i*w:(i+1)*w],"little") for i in range(2*n)]
    return np.array([(c[i]+c[i+n])%p for i in range(n)],dtype=np.uint32)

def selected_oracle(a,b,p,q,ks,primitive=3):
    z=pow(primitive,(p-1)//q,p)
    def ev(v,k):
        w=pow(z,k,p);t=1;s=0
        for x in v:s=(s+int(x)*t)%p;t=t*w%p
        return s
    return np.array([ev(a,k)*ev(b,k)%p for k in ks],dtype=np.uint32)

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--rust",required=True);ap.add_argument("--device",type=int,default=0)
    ap.add_argument("--sizes",type=int,nargs="+",default=[9,27,81,243,729,2187,6561])
    ap.add_argument("--limbs",type=int,nargs="+",default=[64,256,1024,4096])
    ap.add_argument("--repeats",type=int,default=5)
    ap.add_argument("--gpu-timestamps",action="store_true")
    ap.add_argument("--workspace",type=int,default=256<<20)
    args=ap.parse_args()
    if args.repeats<3 or args.workspace<=0:raise ValueError("benchmark admission")
    h=create_vulkan_handles(VulkanDispatchConfig(device_index=args.device))
    props=vk.vkGetPhysicalDeviceProperties(h.physical_device)
    device={"device_index":args.device,"vendor_id":int(props.vendorID),
            "device_id":int(props.deviceID),"driver_version":int(props.driverVersion)}
    s=lambda n,i:rust_schedule(args.rust,n,i)
    rng=np.random.default_rng(369)
    def run(label,n,build,inputs,check,**meta):
        row={"candidate":label,"n":n,**device,**meta}
        try:q,setup=timed(build)
        except ValueError as e:
            print(json.dumps({**row,"refused":str(e)}),flush=True);return
        r=ResidentFourier(h,q,timing=args.gpu_timestamps)
        u=[];t=[];d=[];whole=[];gpu=[]
        for j,x in enumerate(inputs(q)):
            _,a=timed(r.upload,x);_,b=timed(r.execute);(y,_),c=timed(r.download)
            check(q,j,y)
            if j:
                u.append(a);t.append(b);d.append(c);whole.append(a+b+c)
                if args.gpu_timestamps:
                    if r.last_gpu_ms is None:raise RuntimeError("missing GPU time")
                    gpu.append(r.last_gpu_ms)
        scratch=sum(carry_routes(q)[1]) if q.algorithm=="dual-limb-integer" else 0
        print(json.dumps({**row,"setup_ms":setup+r.setup_ms,"dispatches":len(q.ops),
            "workspace_payload_bytes":3*q.capacity*q.dtype.itemsize+2*q.metadata_bytes+4*scratch,
            "upload_ms":median(u),"compute_submit_wall_ms":median(t),"download_ms":median(d),
            "total_wall_ms":median(whole),"gpu_ms":median(gpu) if gpu else None,
            "repeats":len(t),"all_outputs_exact":True}),flush=True)
        r.close()
    p=998244353
    for n in args.sizes:
        pairs=[tuple(rng.integers(0,p,n,dtype=np.uint32) for _ in range(2)) for j in range(args.repeats+1)]
        want=[cyclic_oracle(a,b,p) for a,b in pairs]
        inputs=lambda q:(np.concatenate((a,b)) for a,b in pairs)
        def check(q,j,y):
            if not np.array_equal(y,want[j]):raise AssertionError("cyclic product mismatch")
        for label,build in (
            ("binary-cyclic",lambda:compile_product(n,n,p,s,args.workspace,cyclic=True,direct=False)),
            ("recursive-crt",lambda:compile_recursive_product(n,p,s,args.workspace))):
            run(label,n,build,inputs,check,field=p,workload="two-changing-cyclic")
    # Same original requested order and same operands for both selected modes.
    for n in (1024,4096,16384):
        Q=64;ks=tuple(range(Q))
        q=cyclic_quotient(n,[k*(n//Q) for k in ks])
        if q.q!=Q:raise AssertionError("quotient chart")
        pairs=[tuple(rng.integers(0,p,n,dtype=np.uint32) for _ in range(2)) for j in range(args.repeats+1)]
        want=[selected_oracle(a,b,p,Q,ks) for a,b in pairs]
        def check(q,j,y):
            if not np.array_equal(y,want[j]):raise AssertionError("selected product mismatch")
        for mode in ("direct","dense"):
            run("quotient-"+mode,n,lambda:compile_quotient_spectral(q,p,s,args.workspace,product=True,mode=mode)[0],
                lambda plan:(np.concatenate((a,b)) for a,b in pairs),check,field=p,quotient=Q,
                requested=len(ks),workload="selected-two-changing")
    for n in args.limbs:
        pairs=[tuple(rng.integers(0,1<<32,n,dtype=np.uint32) for _ in range(2)) for j in range(args.repeats+1)]
        want=[words_value(a)*words_value(b) for a,b in pairs]
        def check(q,j,y):
            if words_value(unpack_integer_words(q,y))!=want[j]:raise AssertionError("integer mismatch")
        for hier in (False,True):
            run("carry-hierarchical" if hier else "carry-global",n,
                lambda:compile_limb_integer(n,n,s,args.workspace,hierarchical=hier),
                lambda plan:(pack_integer_words(plan,a,b) for a,b in pairs),check,workload="original-limb-product")
    h.close()
if __name__=="__main__":main()
