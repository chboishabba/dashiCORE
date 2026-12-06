"""Host-only original successor request, payload and producer checks."""
from dataclasses import replace
import numpy as np
from gpu_dashi_resident_successor import compile_successor,validate_successor_tail,validate_successor_words
from gpu_dashi_spectral_delta import compile_delta
from gpu_dashi_metadata_admission import check_tensor_request,check_metadata
from gpu_dashi_fourier_plan import readonly
from check_dashi_constructor_admission import admit_plan

def main():
    ok=bad=0
    def accept(p):
        nonlocal ok
        check_tensor_request(p);assert check_metadata(p.ops[0],set())
        assert admit_plan(p)[2]==set();ok+=1
    def reject(fn,*args):
        nonlocal bad
        try:fn(*args)
        except ValueError:bad+=1;return
        raise AssertionError("invalid successor admitted")
    for depth in (2,3,6,9,12):
        n=3**depth;ks=(n-1,0,1)
        for compiler in (compile_delta,compile_successor):
            for capacity in (0,1,3):
                p=compiler(depth,ks,capacity);accept(p)
                o=p.ops[0]
                reject(check_tensor_request,replace(p,tensor_request=(depth,ks[::-1])))
                reject(check_metadata,replace(o,table=readonly(np.array([0,0,1],dtype=np.uint32))),set())
                reject(check_metadata,replace(o,table=readonly(np.array([n,0,1],dtype=np.uint32))),set())
        p=compile_successor(depth,ks,3)
        t=np.array([1,n-1,1,(4<<20)|(n-1),0,0],dtype=np.uint32)
        validate_successor_tail(p,t);validate_successor_words(p,np.concatenate((np.zeros(6,dtype=np.uint32),t)));ok+=2
        for i,v in ((0,4),(1,n),(2,2),(3,2<<20),(3,5<<20),(3,n),(4,1)):
            x=t.copy();x[i]=v;reject(validate_successor_tail,p,x)
        x=t.copy();x[0]=2;x[4]=x[3];reject(validate_successor_tail,p,x)
        x=np.concatenate((np.zeros(6,dtype=np.uint32),t));x[0]=n+1;reject(validate_successor_words,p,x)
    print(dict(positive=ok,refusals=bad))
if __name__=="__main__":main()
