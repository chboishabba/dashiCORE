"""Exact host admission of the original native Fourier word geometry.

No arithmetic backend; no amplitude computation or fallback.
"""
from functools import lru_cache

WORD=1<<32
MAX_N=1<<20
TILE=256

def require(ok,msg):
    if not ok:raise ValueError(msg)

def factors(n):
    out=[];d=2
    while d*d<=n:
        if n%d==0:
            out.append(d)
            while n%d==0:n//=d
        d+=1
    if n>1:out.append(n)
    return tuple(out)

@lru_cache(None)
def root_receipt(p,g,n,inverse=False):
    # Caller supplies the original check_field(p) primitive generator.
    require(type(p) is int and 2<p<WORD//2 and type(g) is int and 0<g<p,
            "field word range")
    require(type(n) is int and 1<=n<=MAX_N and (p-1)%n==0,"root order domain")
    z=pow(g,(p-1)//n,p)
    if inverse:z=pow(z,-1,p)
    require(pow(z,n,p)==1 and all(pow(z,n//d,p)!=1 for d in factors(n)),
            "selected root not exact order")
    ni=-pow(p,-1,WORD)%WORD
    require((p*ni+1)%WORD==0,"Montgomery inverse")
    require(2*(p-1)<WORD and (p-1)**2+(WORD-1)*p<2*p*WORD,
            "Montgomery word bound")
    return z,ni,WORD%p

def tiled_receipt(n,m,packed,flags,lanes=1):
    require(all(type(x) is int for x in (n,m,packed,flags,lanes)),"tile word types")
    require(1<=n<=MAX_N and 1<=m<=n and 0<=packed<WORD and 0<=flags<WORD
            and lanes in (1,2,4),"tile word domain")
    count=flags&7
    require(1<=count<=6 and packed>>(4*count)==0,"radix encoding")
    rprod=1;max_exp=0;stages=[]
    for h in range(count):
        r=1+((packed>>(4*h))&15)
        require(2<=r<=16,"radix")
        rprod*=r
        require(rprod<=TILE and n%(m*rprod)==0,"tile span")
        # Literal shader exponent numerator: t*fullK*(n/(m*span)).
        # The specialized butterfly uses the same bound with t<=3.
        bound=(r-1)*(m*rprod-1)*(n//(m*rprod))
        require(bound<WORD,"twiddle numerator overflow")
        max_exp=max(max_exp,bound);stages.append(rprod)
    B=min(m,TILE//rprod);chunks=(m+B-1)//B
    groups=n//(m*rprod)*chunks
    require(rprod*B<=TILE and lanes*n<WORD and lanes*groups<WORD
            and m+B-1<WORD,"tile address or dispatch overflow")
    return (rprod,B,groups,max_exp)

def extension_receipt(Q,S,parts,chunk,order,operands=1):
    require(all(type(x) is int and x>0 for x in (Q,S,parts,chunk,order,operands)),
            "extension word domain")
    require(Q*S<=MAX_N and order<=MAX_N and operands in (1,2)
            and parts==(S+chunk-1)//chunk and chunk<=4096,"extension shape")
    # Each task may stride by the capped dispatch size; both the final
    # increment and the masked final chunk end must remain uint32.
    total=Q*parts*operands
    require(total+min(65535,total)<WORD and operands*Q*S<WORD
            and parts*chunk+64<WORD,"extension address overflow")
    # Shader cyclic exponent: direct multiply up to 65535, then doubling.
    require((min(order,65535)-1)**2<WORD and 2*(order-1)<WORD,
            "cyclic exponent overflow")
    return total
