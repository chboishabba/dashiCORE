"""Malformed constructor and immutable metadata admission controls, CPU only."""
from dataclasses import replace
import numpy as np
from gpu_dashi_fourier_plan import readonly
from gpu_dashi_extension_fibre import cyclic_quotient,ramified_quotient,validate_quotient,compile_extension
from gpu_dashi_fibre_mask import common_fibre,validate_fibre
from gpu_dashi_refinement_plan import refinement_plan
from gpu_dashi_quotient_spectral import compile_quotient_spectral

def refused(f):
    try:f()
    except ValueError:return
    raise AssertionError("malformed geometry admitted")

def main():
    p=483729409
    q=cyclic_quotient(81,(9,18));s=ramified_quotient(((1,1),(2,2)))
    for good in (q,s):assert validate_quotient(good)==good
    for bad in (replace(q,order=3),replace(q,chars=(0,)),replace(q,reps=q.reps[::-1]),
                replace(q,size=82),replace(q,kind="other"),replace(s,lattice=(81,0,243)),
                replace(s,chars=((0,0),)),replace(s,reps=s.reps[::-1])):
        refused(lambda:compile_extension(bad,p))
        refused(lambda:compile_quotient_spectral(bad,p,mode="direct"))
    f=common_fibre(4,[5,9]);assert validate_fibre(f)==f
    for bad in (replace(f,free=f.free[::-1]),replace(f,pivots=f.pivots[::-1]),
                replace(f,rows=f.rows+f.rows),replace(f,rows=((0,)*4,)*len(f.rows))):
        refused(lambda:validate_fibre(bad))
    refused(lambda:refinement_plan(replace(q,order=3),cyclic_quotient(81,(1,)),p))
    a=np.arange(8,dtype=np.uint32);b=readonly(a);a[:]=9
    assert tuple(b)==tuple(range(8))
    refused(lambda:b.setflags(write=True))
    refused(lambda:b.base.setflags(write=True))
    print("PASS malformed kernel, chart, refinement and immutable metadata controls")
if __name__=="__main__":main()
