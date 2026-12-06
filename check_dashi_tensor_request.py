"""Ordered request binding and independent small original tensor oracle."""
from dataclasses import replace
import numpy as np
from gpu_dashi_metadata_admission import check_tensor_request
from gpu_dashi_geometric_tensor import compile_geometric,pack_geometric,emulate_geometric,orbit_schedule,restore_pairs
from gpu_dashi_swar_pipeline import compile_swar,emulate_swar
from gpu_dashi_fourier_plan import readonly

def direct(x,k,d):
    counts=[0,0,0]
    for j,v in enumerate(x):
        phase=sum((j//3**i%3)*(k//3**i%3) for i in range(d))%3
        counts[phase]+=int(v)
    return counts[0]-counts[2],counts[1]-counts[2]

def main():
    rng=np.random.default_rng(369);good=bad=coeff=0
    def refuse(p):
        nonlocal bad
        try:check_tensor_request(p)
        except ValueError:bad+=1;return
        raise AssertionError("accepted incorrect ordered request")
    for d in (2,3,4,6,9,12):
        n=3**d;ks=tuple(dict.fromkeys((n-1,0,1,8,n//2)))
        reps,restore=orbit_schedule(d,ks)
        for compiler,emulate,width in ((compile_geometric,emulate_geometric,3),(compile_swar,emulate_swar,4)):
            for req in (ks,reps):
                p=compiler(d,req);check_tensor_request(p);good+=1
                refuse(replace(p,tensor_request=None))
                refuse(replace(p,tensor_request=(d+1,req)))
                refuse(replace(p,tensor_request=(d,req[::-1])))
                op=p.ops[0];rows=op.table.reshape(-1,width)[::-1].copy()
                refuse(replace(p,ops=(replace(op,table=readonly(rows.ravel())),)+p.ops[1:]))
                if len(p.ops)>1:refuse(replace(p,ops=p.ops[:1]))
                if d<=6:
                    x=rng.integers(-1,2,n,dtype=np.int8)
                    y=emulate(p,pack_geometric(x))
                    expected=np.array([direct(x,k,d) for k in req],dtype=np.int32)
                    np.testing.assert_array_equal(y.view(np.int32).reshape(-1,2),expected);coeff+=len(req)
                    if req==reps:
                        np.testing.assert_array_equal(restore_pairs(y,restore),np.array([direct(x,k,d) for k in ks],dtype=np.int32));coeff+=len(ks)
    print(dict(positive=good,refusals=bad,exact_coefficients=coeff))
if __name__=="__main__":main()
