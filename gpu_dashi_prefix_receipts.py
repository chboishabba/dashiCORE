"""Generation-bound initialized device-prefix transactions.

A prefix describes one physical allocation, shared by all its aliases.
Command effects are recorded by the original command constructors. A
successful fence publishes their ordered transaction; uncertain submission
publishes nothing and the existing generation seal prevents reuse.
This is a host receipt, not independent physical visibility evidence.
"""
class Prefix:
    def __init__(self,generation,owner,capacity):
        if capacity<=0:raise ValueError("empty device allocation")
        self.generation=generation;self.owner=owner;self.capacity=capacity
        self.words=0;self.version=0

class PrefixTransaction:
    def __init__(self,generation,effects):
        generation.available()
        self.generation=generation
        self.before={};self.after={};self.written=set();self.done=False
        for prefix,mode,start,end in effects:
            if prefix.generation is not generation:
                raise RuntimeError("foreign device prefix generation")
            generation.validate(prefix.owner)
            if not 0<=start<=end<=prefix.capacity or end==0:
                raise ValueError("device prefix range")
            if prefix not in self.before:
                self.before[prefix]=(prefix.words,prefix.version)
                self.after[prefix]=prefix.words
            old=self.after[prefix]
            if mode=="read":
                if end>old:raise RuntimeError("uninitialized device read")
            elif mode=="replace":
                if start!=0:raise ValueError("non-prefix replacement")
                self.after[prefix]=end;self.written.add(prefix)
            elif mode=="extend":
                if start>old:raise RuntimeError("device initialization gap")
                self.after[prefix]=max(old,end);self.written.add(prefix)
            elif mode=="preserve":
                if end>old:raise RuntimeError("uninitialized sparse target")
                self.written.add(prefix)
            else:raise ValueError("unknown device prefix effect")
    def commit(self):
        if self.done:raise RuntimeError("prefix transaction already retired")
        self.generation.available()
        for p,old in self.before.items():
            self.generation.validate(p.owner)
            if (p.words,p.version)!=old:raise RuntimeError("device prefix changed in flight")
        for p in self.written:
            p.words=self.after[p];p.version+=1
        self.done=True

def shader_effects(ops,routes,receipts,prefixes,imports):
    """Map audited binding spans to the actual shared allocation objects."""
    from gpu_dashi_producer_admission import writers
    effects=[]
    for i,(op,(src,dst,aux),(_,items)) in enumerate(zip(ops,routes,receipts)):
        keys={0:prefixes[src],1:prefixes[dst]}
        if aux>=0:keys[2]=prefixes[aux]
        for j in range(4):
            if (i,j) in imports:keys[j]=imports[i,j]
        write=writers(op.kind)
        sparse=op.kind in ("fibre_edit","fibre_edit_both")
        for j,n in items:
            if j in keys and (j not in write or sparse):
                effects.append((keys[j],"read",0,n))
        for j,n in items:
            if j in write:
                effects.append((keys[j],"preserve" if sparse else "replace",0,n))
    return tuple(effects)
