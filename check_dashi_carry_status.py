"""Standalone exact-source carry status oracle; no GPU dependency."""
from random import Random
from gpu_dashi_carry_status import MASK,BAD,normalize,compose,init

def direct(records):
    x=sum((a+(b<<32)+(c<<64))<<(32*i) for i,(a,b,c,_) in enumerate(records))
    return [(x>>(32*i))&MASK for i in range(len(records)+2)]+[(x>>(32*(len(records)+2)))|(BAD if any(r[3] for r in records) else 0)]

def main():
    rng=Random(369);words=0;cases=0
    for n in (1,2,3,63,64,65,253,254,255,256,257,510,511,512,513,1023,1024,1025,2049):
        for case in range(8):
            a=[tuple([rng.getrandbits(32) for _ in range(3)]+[0]) for _ in range(n)]
            if case==0:a=[(MASK,MASK,MASK,0)]*n
            if case==1:a=[(0,0,0,0)]*n
            if case in (2,3,4):a[(case-2)*(n-1)//2]=(*a[(case-2)*(n-1)//2][:3],1)
            want=direct(a)
            for h in (False,True):
                assert normalize(a,hierarchical=h)==want;words+=len(want);cases+=1
    print("PASS",cases,"carry paths",words,"word/status comparisons")
if __name__=="__main__":main()
