"""Rational root enclosures and explicit smooth CT arithmetic-error bound.

Reference certificate, not a SPIR-V semantics proof. Assumes finite
round-to-nearest operations, no FTZ, and exact admitted op graph.
No inferred certification of NumPy/libm or driver instructions.
"""
from fractions import Fraction as Q
from math import factorial,isfinite
from dataclasses import dataclass
import numpy as np

def atan_interval(d,terms=48):
    a=sum((Q((-1)**k,(2*k+1)*d**(2*k+1)) for k in range(terms)),Q(0))
    b=a+Q((-1)**terms,(2*terms+1)*d**(2*terms+1))
    return min(a,b),max(a,b)

def pi_interval():
    a,b=atan_interval(5);c,d=atan_interval(239)
    return 16*a-4*d,16*b-4*c

def root_interval(n,k,sign):
    if n<1 or sign not in (-1,1):raise ValueError("root chart")
    q,r=divmod(4*(k%n),n)
    a,b=pi_interval();x=(a+b)*r/(4*n);dx=(b-a)*r/(4*n)
    # Taylor at midpoint, Lagrange derivative bound + angle radius.
    c=sum(((-1)**j*x**(2*j)/factorial(2*j) for j in range(24)),Q(0))
    s=sum(((-1)**j*x**(2*j+1)/factorial(2*j+1) for j in range(24)),Q(0))
    ce=x**47/factorial(47)+dx;se=x**48/factorial(48)+dx
    re,im=((c,s),(-s,c),(-c,-s),(s,-c))[q]
    er,ei=((ce,se),(se,ce),(ce,se),(se,ce))[q]
    im*=sign
    return (re-er,re+er),(im-ei,im+ei)

def root_error(table,sign):
    n=len(table);worst=Q(0)
    for k,z in enumerate(table):
        for v,(a,b) in zip((float(z.real),float(z.imag)),root_interval(n,k,sign)):
            if not isfinite(v):raise ValueError("nonfinite root")
            t=Q.from_float(v);worst=max(worst,abs(t-a),abs(t-b))
    return worst

@dataclass(frozen=True)
class Bound:
    magnitude:Q
    error:Q

class Model:
    def __init__(self,dtype):
        d=np.dtype(dtype)
        if d not in (np.dtype("complex64"),np.dtype("complex128")):raise ValueError("precision")
        self.u=Q(1,2**(24 if d.itemsize==8 else 53))
        self.eta=Q(1,2**(150 if d.itemsize==8 else 1075))
        self.maximum=Q.from_float(float(np.finfo(np.float32 if d.itemsize==8 else np.float64).max))
    def rounded(self,m,e):
        if m+e>self.maximum/(1+self.u):raise ValueError("overflow not excluded")
        return Bound(m,e+self.u*(m+e)+self.eta)
    def add(self,a,b):return self.rounded(a.magnitude+b.magnitude,a.error+b.error)
    def mul(self,a,b):
        m=a.magnitude*b.magnitude
        e=a.magnitude*b.error+b.magnitude*a.error+a.error*b.error
        return self.rounded(m,e)
    def div(self,a,n):return self.rounded(a.magnitude/n,a.error/n)
    def cmul(self,a,b):
        t=self.mul(a,b)
        return self.add(t,t)
    def stage(self,a,r,root,optimized):
        # A common bound for either component; signs/rotations preserve it.
        b=self.cmul(a,root)
        if not optimized or r not in (2,3,4):
            t=Bound(Q(0),Q(0))
            for _ in range(r):t=self.add(t,b)
            return t
        if r==2:return self.add(a,b)
        if r==3:
            s=self.add(b,b);t=self.add(a,self.mul(Bound(Q(1,2),Q(0)),s))
            z=self.mul(s,root);v=self.add(t,z);w=self.add(a,s)
            return Bound(max(v.magnitude,w.magnitude),max(v.error,w.error))
        s=self.add(a,b);u=self.add(b,b);z=self.mul(u,root)
        v=self.add(s,z);w=self.add(s,u)
        return Bound(max(v.magnitude,w.magnitude),max(v.error,w.error))

def certify_smooth(plan,input_component_bound,input_error=Q(0)):
    """Conservative componentwise forward error for ordinary smooth FFT.
    Reject other graphs instead of silently extending the proof.
    """
    if plan.algorithm not in ("mixed-radix","joint-fused"):raise ValueError("unsupported certificate graph")
    a=Bound(Q(input_component_bound),Q(input_error));model=Model(plan.dtype)
    if a.magnitude<0 or a.error<0:raise ValueError("bound")
    roots={}
    for op in plan.ops:
        if id(op.table) not in roots:
            roots[id(op.table)]=root_error(op.table,1 if plan.inverse else -1)
        root=Bound(Q(1),roots[id(op.table)])
        if op.kind in ("tiled","fused"):
            n,m,packed,flags=op.params
            if flags&~(7|256|512|1024):raise ValueError("uncertified flags")
            for j in range(flags&7):
                r=1+((packed>>(4*j))&15)
                a=model.stage(a,r,root,op.kind=="tiled")
            if flags&512:a=model.div(a,n)
        elif op.kind in ("first","stage","butterfly"):
            n,s,r,norm=op.params
            a=model.stage(a,r,root,op.kind=="butterfly")
            if norm&1:a=model.div(a,n)
        else:raise ValueError("uncertified primitive")
    return a
