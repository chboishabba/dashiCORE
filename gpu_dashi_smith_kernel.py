"""Checked triangular Smith kernel transitions, with original period receipts."""
from dataclasses import dataclass
from gpu_dashi_congruence_kernel import congruence_kernel

def period_witness(M,N,lattice):
    a,b,c=lattice
    if not (M>0 and N>0 and a>0 and c>0 and 0<=b<a and M%a==0 and N%c==0):
        raise ValueError("invalid Smith period lattice")
    h,l=M//a,N//c
    t,r=divmod(b*l,a)
    if r:raise ValueError("period twist")
    return h,l,t

def contains_lattice(parent,child):
    a,b,c=parent;d,e,f=child
    return (a>0 and c>0 and d>0 and f>0 and 0<=b<a and 0<=e<d
            and d%a==0 and f%c==0 and (e-(f//c)*b)%a==0)

@dataclass(frozen=True)
class Step:
    parent:tuple
    child:tuple
    character:tuple
    kernel:object
    carry:int
    periods:tuple

def kernel_chain(M,N,characters):
    if not isinstance(M,int) or not isinstance(N,int) or M<1 or N<1 or N%M:
        raise ValueError("Smith periods")
    lattice=(1,0,1);out=[]
    for u,v in characters:
        if not isinstance(u,int) or not isinstance(v,int) or not 0<=u<M or not 0<=v<N:
            raise ValueError("Smith dual")
        a,b,c=lattice
        A=(N//M*u*a)%N;B=(N//M*u*b+v*c)%N
        k=congruence_kernel(N,A,B)
        d,f=a*k.d,c*k.m
        carry,e=divmod(a*k.shear+b*k.m,d)
        child=(d,e,f)
        if not contains_lattice(lattice,child):raise AssertionError("non-nested kernel")
        if (N//M*u*d)%N or (N//M*u*e+v*f)%N:raise AssertionError("new character kernel")
        out.append(Step(lattice,child,(u,v),k,carry,period_witness(M,N,child)))
        lattice=child
    return lattice,tuple(out)
