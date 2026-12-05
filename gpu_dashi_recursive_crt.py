"""Recursive cyclic CRT and Paper9 signed Kronecker coefficient reference.

No padding in the algebraic carrier: each cyclic split n=3m uses m+2m
coordinates, with the fine product in Fp[omega][X]/(X^m-omega).
CPU big integers here are a reference, not a native GPU backend.
"""
from dataclasses import dataclass
from math import prod

def signed_linear(a,b):
    """Paper9 carry-isolated signed Kronecker, byte aligned."""
    a=list(map(int,a));b=list(map(int,b))
    if not a or not b:raise ValueError("nonempty polynomials")
    U=max(map(abs,a));V=max(map(abs,b));H=min(len(a),len(b))*U*V
    length=len(a)+len(b)-1
    if H==0:return [0]*length,0
    width=max(1,((2*H).bit_length()+7)//8)
    B=1<<(8*width)
    assert B>2*H
    def pack(x):
        pos=bytearray();neg=bytearray()
        for v in x:
            pos.extend(max(v,0).to_bytes(width,"little"))
            neg.extend(max(-v,0).to_bytes(width,"little"))
        return int.from_bytes(pos,"little")-int.from_bytes(neg,"little")
    value=pack(a)*pack(b)
    raw=value.to_bytes(length*width+1,"little",signed=True)
    out=[];carry=0
    for j in range(length):
        v=int.from_bytes(raw[j*width:(j+1)*width],"little")+carry
        carry=int(v>=B//2)
        d=v-B*carry
        if abs(d)>H:raise AssertionError("carry isolation")
        out.append(d)
    if (value>>(length*8*width))+carry:raise AssertionError("nonzero high carry")
    return out,8*width

@dataclass
class ProductCost:
    integer_products:int=0
    packed_operand_bits:int=0
    max_digit_bits:int=0
    def pay(self,a,b,bits):
        if bits:
            self.integer_products+=1
            self.packed_operand_bits+=(a+b)*bits
            self.max_digit_bits=max(self.max_digit_bits,bits)

def blocked_linear(a,b,tile,cost):
    if not isinstance(tile,int) or tile<1:raise ValueError("positive tile")
    a=list(map(int,a));b=list(map(int,b))
    if not a or not b:raise ValueError("nonempty polynomials")
    out=[0]*(len(a)+len(b)-1)
    for i in range(0,len(a),tile):
        x=a[i:i+tile]
        for j in range(0,len(b),tile):
            y=b[j:j+tile]
            v,w=signed_linear(x,y);cost.pay(len(x),len(y),w)
            for k,t in enumerate(v):out[i+j+k]+=t
    return out

def center(x,p):
    x=int(x)%p
    return x-p if x>p//2 else x

def twisted(a,b,c,d,p,tile,cost):
    """(a+b*w)*(c+d*w), reduced by X^m=w, 3 scalar linear products."""
    m=len(a)
    if m<1 or any(len(x)!=m for x in (b,c,d)):raise ValueError("twisted lengths")
    u,v,w,z=([center(t,p) for t in x] for x in (a,b,c,d))
    t0=blocked_linear(u,w,tile,cost)
    t1=blocked_linear(v,z,tile,cost)
    t2=blocked_linear([center(x+y,p) for x,y in zip(u,v)],
                      [center(x+y,p) for x,y in zip(w,z)],tile,cost)
    A=[0]*m;B=[0]*m
    for i in range(2*m-1):
        x=t0[i]-t1[i];y=t2[i]-t0[i]-2*t1[i]
        if i>=m:i0=i-m;x,y=-y,x-y
        else:i0=i
        A[i0]=(A[i0]+x)%p;B[i0]=(B[i0]+y)%p
    return A,B

def split(x,p):
    m=len(x)//3
    return ([ (x[i]+x[i+m]+x[i+2*m])%p for i in range(m)],
            [(x[i]-x[i+2*m])%p for i in range(m)],
            [(x[i+m]-x[i+2*m])%p for i in range(m)])

def cyclic_crt(x,y,p,tile=256,cost=None):
    """Recursive coarse cyclic branch, twisted fine branch, exact restore."""
    x=[int(v)%p for v in x];y=[int(v)%p for v in y];n=len(x)
    if len(y)!=n or n<1 or p<=3 or p%3==0:raise ValueError("carrier/field")
    q=n
    while q%3==0:q//=3
    if q!=1:raise ValueError("power-three cyclic carrier")
    if cost is None:cost=ProductCost()
    def go(x,y):
        n=len(x)
        if n==1:
            cost.pay(1,1,(p-1).bit_length());return [x[0]*y[0]%p]
        S,A,B=split(x,p);T,C,D=split(y,p)
        coarse=go(S,T)
        a,b=twisted(A,B,C,D,p,tile,cost)
        inv=pow(3,-1,p)
        return ([(s+2*u-v)*inv%p for s,u,v in zip(coarse,a,b)]
              + [(s-u+2*v)*inv%p for s,u,v in zip(coarse,a,b)]
              + [(s-u-v)*inv%p for s,u,v in zip(coarse,a,b)])
    return go(x,y),cost

def signed_crt2(a,b,p,q,bound):
    """Centered reconstruction in the original Paper9 two-prime interval."""
    if not 0<=bound or 2*bound>=p*q or len(a)!=len(b):raise ValueError("CRT range")
    inv=pow(p,-1,q);out=[]
    for x,y in zip(a,b):
        x=int(x);y=int(y)
        if not 0<=x<p or not 0<=y<q:raise ValueError("noncanonical residue")
        z=x+p*((y-x)*inv%q)
        if z>p*q//2:z-=p*q
        if abs(z)>bound:raise ValueError("bound witness violated")
        out.append(z)
    return out
