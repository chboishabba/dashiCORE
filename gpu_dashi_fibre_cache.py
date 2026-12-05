"""Retained consumer-relative tensor quotient, exact edits and nested refinement.

Original source remains authoritative. Cache stores nine integer amplitude sums
per quotient address, independent of the local characters requested.
"""
import numpy as np
from gpu_dashi_fibre_mask import common_fibre,digits,rank
from gpu_dashi_geometric_tensor import phase
from gpu_dashi_swar_pipeline import low_masks

def aggregate(f,x):
    out=np.zeros((f.q,9),dtype=np.int32)
    for y in range(f.q):
        for z in range(f.size):out[y]+=x[f.reopen(y,z)]
    return out

def parent_map(old,new):
    if old.depth!=new.depth:raise ValueError("different carrier")
    c=[new.coefficients(rank(row)) for row in old.rows]
    return np.array([rank(phase(y,h) for h in c) for y in range(new.q)],dtype=np.int32)

def split_one(old,new,parent,x):
    if len(new.pivots)!=len(old.pivots)+1:raise ValueError("one independent refinement")
    mapping=parent_map(old,new)
    children=[[] for _ in range(old.q)]
    for y,p in enumerate(mapping):children[int(p)].append(y)
    out=np.zeros((new.q,9),dtype=np.int32)
    for p,ys in enumerate(children):
        if len(ys)!=3:raise AssertionError("nonternary split")
        for y in ys[:2]:
            for z in range(new.size):out[y]+=x[new.reopen(y,z)]
        out[ys[2]]=parent[p]-out[ys[0]]-out[ys[1]]
    return out

class FibreCache:
    def __init__(self,depth,source,high=(0,)):
        if not isinstance(depth,int) or not 2<=depth<=12:raise ValueError("tensor depth")
        a=np.asarray(source)
        if a.shape!=(3**depth,) or not np.issubdtype(a.dtype,np.integer) or np.any(a<-1) or np.any(a>1):raise ValueError("original trits")
        self.depth=depth;self._source=a.astype(np.int8).reshape(-1,9).copy()
        self.fibre=common_fibre(depth-2,high);self._coarse=aggregate(self.fibre,self._source)
        self.generation=0
    def source(self):return self._source.reshape(-1).copy()
    def coarse(self):return self._coarse.copy()
    def prepare(self,edits,expected_generation):
        if expected_generation!=self.generation:raise ValueError("stale generation")
        rows=[];delta={};seen=set()
        for j,old,new in edits:
            if any(not isinstance(v,(int,np.integer)) for v in (j,old,new)) or not 0<=j<self._source.size or old not in (-1,0,1) or new not in (-1,0,1) or j in seen or old==new:raise ValueError("noncanonical edit")
            j=int(j);b,l=divmod(j,9);seen.add(j)
            if int(self._source[b,l])!=old:raise ValueError("wrong predecessor trit")
            slot=9*self.fibre.project(b)+l
            delta[slot]=delta.get(slot,0)+int(new-old);rows.append((b,l,int(new)))
        return rows,tuple((s,v) for s,v in sorted(delta.items()) if v)
    def _publish(self,rows,delta):
        for s,v in delta:self._coarse.flat[s]+=v
        for b,l,v in rows:self._source[b,l]=v
        self.generation+=1
    def advance(self,edits,expected_generation):
        rows,delta=self.prepare(edits,expected_generation);self._publish(rows,delta)
        return delta
    def refined(self,high):
        # Keep parent and original source intact until child construction succeeds.
        f=self.fibre;a=self._coarse
        hs=tuple(high)
        for h in hs:
            new=common_fibre(f.depth,[rank(row) for row in f.rows]+[h])
            if new.q!=f.q:a=split_one(f,new,a,self._source);f=new
        return f,a
    def refine(self,high,expected_generation):
        if expected_generation!=self.generation:raise ValueError("stale generation")
        f,a=self.refined(high)
        if f!=self.fibre:self.fibre=f;self._coarse=a;self.generation+=1
    def selected(self,indices):
        out=[]
        for k in indices:
            if not isinstance(k,(int,np.integer)) or not 0<=k<3**self.depth:raise ValueError("frequency")
            f,h=int(k)%9,int(k)//9;c=self.fibre.coefficients(h);m0,m1=low_masks(f)
            a=self._coarse
            u=a[:,[j for j in range(9) if m0>>j&1]].sum(axis=1,dtype=np.int64)
            v=a[:,[j for j in range(9) if m1>>j&1]].sum(axis=1,dtype=np.int64)
            w=a.sum(axis=1,dtype=np.int64)-u-v
            s=t=0
            for y,(A,B) in enumerate(zip(u-w,v-w)):
                q=phase(y,c);a0,b0=((A,B),(-B,A-B),(B-A,-A))[q]
                s+=int(a0);t+=int(b0)
            out.append((s,t))
        return np.asarray(out,dtype=np.int32).reshape(-1,2)
