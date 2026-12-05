"""Rational root and smooth arithmetic-bound reference tests."""
import numpy as np
from fractions import Fraction
from gpu_dashi_fp_bound import root_error,root_interval,Model
from gpu_dashi_fourier_plan import phase_table
def main():
    count=0
    for dtype in (np.complex64,np.complex128):
        for n in (3,5,9,16,27):
            for sign in (-1,1):
                z=phase_table(n,sign,dtype)
                e=root_error(z,sign)
                assert e>=0
                assert e < Fraction(1,1000000 if dtype==np.complex64 else 10**12)
                model=Model(dtype);a=model.stage(model.rounded(Fraction(1),Fraction(0)),3,model.rounded(Fraction(1),e),True)
                assert a.error>0;count+=n
    print("PASS",count,"rational root interval comparisons")
if __name__=="__main__":main()
