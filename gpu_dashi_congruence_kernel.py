"""Generic integer congruence kernel with explicit Bezout receipts."""
from dataclasses import dataclass
from math import gcd

def bezout(a,b):
    x,y,u,v=1,0,0,1
    while b:
        q,r=divmod(a,b)
        a,b=b,r
        x,u=u,x-q*u
        y,v=v,y-q*v
    return a,x,y

@dataclass(frozen=True)
class Kernel:
    n:int
    A:int
    B:int
    h:int
    m:int
    a:int
    b:int
    d:int
    r:int
    s:int
    u:int
    v:int
    shear:int
    def project(self,i,j):
        z,y=divmod(j,self.m)
        w,x=divmod(i-self.shear*z,self.d)
        return x,y,w,z
    def reopen(self,x,y,w,z):
        if not 0<=x<self.d or not 0<=y<self.m:raise ValueError("canonical residue")
        return x+self.d*w+self.shear*z,y+self.m*z
    def verify(self):
        return (self.n>0 and self.h>0 and self.m>0 and self.d>0
                and self.A==self.h*self.m*self.a
                and self.B==self.h*self.b
                and self.n==self.h*self.m*self.d
                and self.r*self.m+self.s*self.b==1
                and self.u*self.a+self.v*self.d==1
                and 0<=self.shear<self.d
                and (self.shear+self.u*self.b)%self.d==0)

def congruence_kernel(n,A,B):
    if any(not isinstance(x,int) for x in (n,A,B)) or n<1:raise ValueError("integer positive modulus")
    A%=n;B%=n
    g=gcd(n,A);h=gcd(g,B)
    m,a,b,d=g//h,A//g,B//h,n//g
    g1,r,s=bezout(m,b);g2,u,v=bezout(a,d)
    k=Kernel(n,A,B,h,m,a,b,d,r,s,u,v,(-u*b)%d)
    if g1!=1 or g2!=1 or not k.verify():raise AssertionError("Bezout receipt")
    return k
