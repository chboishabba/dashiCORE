"""Exact local host-admission regression, no compiler or device claim."""
from gpu_dashi_fourier_word_admission import *
from gpu_dashi_resident_generation import ResidentGeneration
from math import isqrt
fields={998244353:3,1004535809:3,1811939329:13,2013265921:31,483729409:23,1088391169:11}

def divisors(n):
    return sorted({x for d in range(1,isqrt(n)+1) if n%d==0 for x in (d,n//d)})

def refusal(fn):
    try:fn()
    except (ValueError,RuntimeError):return
    raise AssertionError("expected refusal")

def main():
    rc=tc=xc=mc=0
    for p,g in fields.items():
        assert all(p%d for d in range(2,isqrt(p)+1))
        assert all(pow(g,(p-1)//d,p)!=1 for d in factors(p-1))
        for n in divisors(p-1):
            if n>MAX_N:continue
            z,ni,R=root_receipt(p,g,n);zi,nii,RR=root_receipt(p,g,n,True)
            assert z*zi%p==1 and ni==nii and R==RR and pow(z,n,p)==1
            assert all(pow(z,n//d,p)!=1 for d in factors(n))
            rc+=2
            for r in range(2,17):
                if n%r:continue
                for m in divisors(n//r):
                    for lanes in (1,2,4):
                        R0,B,groups,exp=tiled_receipt(n,m,r-1,1,lanes)
                        assert R0==r and B*r<=256 and groups==(n//(m*r))*((m+B-1)//B) and exp<WORD
                        tc+=1
        for x in (0,1,p//2,p-2,p-1):
            for y in (0,1,p//2,p-2,p-1):
                _,ni,_=root_receipt(p,g,1);t=x*y;q=(t%WORD)*ni%WORD;v=(t+q*p)//WORD
                assert (t+q*p)%WORD==0 and 0<=v<2*p<WORD and (v-p if v>=p else v)==x*y*pow(WORD,-1,p)%p
                mc+=1
    for n in (1,2,9,243,19683,65535,65536,MAX_N-1,MAX_N):
        for Q in divisors(n):
            S=n//Q
            for chunk in (64,128,256,4096):
                for operands in (1,2):
                    parts=(S+chunk-1)//chunk
                    assert extension_receipt(Q,S,parts,chunk,Q,operands)==Q*parts*operands
                    xc+=1
    refusal(lambda:root_receipt(998244353,1,8))
    refusal(lambda:root_receipt(998244353,3,3))
    refusal(lambda:tiled_receipt(MAX_N,MAX_N,1,1))
    refusal(lambda:tiled_receipt(128,1,0,1))
    refusal(lambda:extension_receipt(1,MAX_N,1,64,1))
    refusal(lambda:extension_receipt(2,MAX_N,1,4096,1))
    a=ResidentGeneration();b=ResidentGeneration();x=a.admit();y=a.admit()
    refusal(a.may_close);refusal(lambda:b.validate(x))
    a.release(x);refusal(lambda:a.validate(x));refusal(a.seal)
    a.release(y);a.seal();refusal(a.admit)
    z=b.admit();b.poison(z);refusal(b.admit);refusal(lambda:b.validate(z))
    refusal(lambda:b.release(z));refusal(b.seal);refusal(lambda:a.poison(z));b.poison(z)
    print(dict(root_directions=rc,tile_cases=tc,extension_cases=xc,montgomery_cases=mc,negative_controls=16))

if __name__=="__main__":main()
