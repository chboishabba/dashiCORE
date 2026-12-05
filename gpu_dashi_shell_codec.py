"""Exact conditional finite-shell rank for video-style trit corrections.

Given a known predicted trit vector of length N and exactly R changed
positions, there are C(N,R)*2**R successors. This is an enumerative
reference codec, not an entropy-model or fast GPU decoder. The caller
must bind predictor identity, N and R. No hash-only reconstruction.
"""
from math import comb
from dataclasses import dataclass

def _trits(x):
    x=tuple(x)
    if any(t not in (-1,0,1) for t in x):raise ValueError("nontrit")
    return x

def shell_size(n,r):
    if not isinstance(n,int) or not isinstance(r,int) or not 0<=r<=n:
        raise ValueError("invalid shell")
    return comb(n,r)<<r

def shell_bits(n,r):
    return (shell_size(n,r)-1).bit_length()

@dataclass(frozen=True)
class Shell:
    n:int
    r:int
    rank:int
    @property
    def bits(self):return shell_bits(self.n,self.r)
    def payload(self):
        if not 0<=self.rank<shell_size(self.n,self.r):raise ValueError("rank outside shell")
        return self.rank.to_bytes((self.bits+7)//8,"little")

def encode(predicted,current):
    p=_trits(predicted);x=_trits(current)
    if len(p)!=len(x):raise ValueError("carrier mismatch")
    subset=flags=r=0
    for j,(a,b) in enumerate(zip(p,x)):
        if a==b:continue
        alternatives=tuple(t for t in (-1,0,1) if t!=a)
        flags|=alternatives.index(b)<<r
        r+=1;subset+=comb(j,r)
    return Shell(len(p),r,(subset<<r)|flags)

def decode(predicted,shell):
    p=list(_trits(predicted));n,r=shell.n,shell.r
    if len(p)!=n or not 0<=shell.rank<shell_size(n,r):raise ValueError("invalid shell rank")
    subset=shell.rank>>r;flags=shell.rank&((1<<r)-1)
    upper=n
    for i in range(r,0,-1):
        # Combinadic colex unranking: largest j<upper with C(j,i)<=subset.
        lo,hi=i-1,upper-1
        while lo<hi:
            mid=(lo+hi+1)//2
            if comb(mid,i)<=subset:lo=mid
            else:hi=mid-1
        j=lo;subset-=comb(j,i);upper=j
        alternatives=tuple(t for t in (-1,0,1) if t!=p[j])
        p[j]=alternatives[(flags>>(i-1))&1]
    if subset:raise AssertionError("nonzero remainder")
    return tuple(p)

def from_payload(n,r,payload):
    if len(payload)!=(shell_bits(n,r)+7)//8:raise ValueError("payload length")
    x=Shell(n,r,int.from_bytes(payload,"little"))
    if x.rank>=shell_size(n,r):raise ValueError("unused shell code")
    return x
