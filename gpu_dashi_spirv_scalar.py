"""Restricted integer SPIR-V helper evaluator, never a production backend.

Input is spirv-dis --raw-id of the exact validated binary. Reject unknown
instructions, out-of-range accesses, writes to descriptor memory, uninitialized
loads and exhausted fuel. Whole integer dispatch mode models workgroup barrier
 epochs and rejects conflicting word accesses. It does not model atomics,
floating operations, the driver or physical Vulkan memory visibility.
"""
from dataclasses import dataclass
from copy import deepcopy
import shlex

MASK=(1<<32)-1
class _Undefined:
    def __deepcopy__(self,memo):return self
UNDEF=_Undefined()

def defined(x):
    return x is not UNDEF and (not isinstance(x,list) or all(map(defined,x)))

def same_shape(a,b):
    if isinstance(a,list) or isinstance(b,list):
        return isinstance(a,list) and isinstance(b,list) and len(a)==len(b) and all(same_shape(x,y) for x,y in zip(a,b))
    return True

def leaf_paths(x,path):
    if isinstance(x,list):
        for i,v in enumerate(x):yield from leaf_paths(v,path+(i,))
    else:yield path

class Epoch:
    """Conservative word-level race and output ownership referee."""
    def __init__(self):
        self.lane=0;self.group=0;self.accesses={};self.outputs=set()
        self.mutable_reads={};self.mutable_writes={}
    def clear(self):self.accesses.clear()
    def access(self,kind,key,path,value,write):
        need(kind!="output" or write,"output descriptor read")
        for leaf in leaf_paths(value,path):
            loc=(key,leaf)
            if kind=="output":
                need(loc not in self.outputs,"duplicate output word")
                self.outputs.add(loc)
            elif kind=="mutable":
                # Across the entire dispatch, not just one barrier epoch.
                # Only sparse scalar read/write descriptors are admitted.
                need(len(leaf)==2 and leaf[0]==0,"mutable scalar address")
                loc=(key,leaf[1]);inv=(self.group,self.lane)
                readers=self.mutable_reads.setdefault(loc,set())
                prior=self.mutable_writes.get(loc)
                if write:
                    need(prior is None and not (readers-{inv}),"mutable write conflict")
                    self.mutable_writes[loc]=inv
                else:
                    need(prior is None or prior==inv,"mutable read conflict")
                    readers.add(inv)
            else:
                readers,writers=self.accesses.setdefault(loc,(set(),set()))
                if write:
                    need(not ((readers|writers)-{self.lane}),"shared write race")
                    writers.add(self.lane)
                else:
                    need(not (writers-{self.lane}),"shared read race")
                    readers.add(self.lane)

def need(test,detail):
    if not test:raise ValueError(detail)

def u32(x):return x&MASK

def signed(x):
    return x-(1<<32) if x&(1<<31) else x

def quotient(x,y):
    need(y!=0,"zero divisor")
    return abs(x)//abs(y)*(-1 if (x<0)!=(y<0) else 1)

def lanes(f,*xs):
    if not any(isinstance(x,list) for x in xs):return f(*xs)
    n=next(len(x) for x in xs if isinstance(x,list))
    need(all(not isinstance(x,list) or len(x)==n for x in xs),"vector width")
    return [lanes(f,*(x[i] if isinstance(x,list) else x for x in xs)) for i in range(n)]

@dataclass
class Pointer:
    cell:list
    path:tuple=()
    writable:bool=True
    tracker:object=None
    kind:str=""
    key:str=""
    def address(self,indices):
        return Pointer(self.cell,self.path+tuple(indices),self.writable,self.tracker,self.kind,self.key)
    def _location(self):
        x=self.cell
        for i in self.path:
            need(isinstance(x,list) and 0<=i<len(x),"pointer bounds")
            x=x[i]
        need(isinstance(x,list) and len(x)>0,"invalid pointer cell")
        return x
    def load(self):
        x=self.cell[0]
        for i in self.path:
            need(isinstance(x,list) and 0<=i<len(x),"load bounds")
            x=x[i]
        need(defined(x),"uninitialized word")
        if self.tracker:self.tracker.access(self.kind,self.key,self.path,x,False)
        return deepcopy(x)
    def store(self,value):
        need(self.writable,"write to read-only descriptor")
        x=self.cell;i=0
        for j in self.path:
            need(isinstance(x,list) and 0<=i<len(x),"store bounds")
            x=x[i];i=j
        need(isinstance(x,list) and 0<=i<len(x),"store bounds")
        need(defined(value),"store undefined word")
        need(same_shape(x[i],value),"store shape mismatch")
        if self.tracker:self.tracker.access(self.kind,self.key,self.path,value,True)
        x[i]=deepcopy(value)

class Module:
    def __init__(self,text):
        self.names={};self.types={};self.constants={};self.variables={}
        self.functions={};self.decorations={};self.member_decorations={};self.entry=None;self.local=None
        self.capabilities=[];self.barriers=[];self.memory_model=None
        f=None;block=None
        for line in text.splitlines():
            line=line.strip()
            if not line or line.startswith(";"):continue
            row=shlex.split(line)
            dest=None
            if len(row)>2 and row[1]=="=":dest=row[0];row=row[2:]
            op,*a=row
            if op=="OpName":self.names[a[0]]=a[1]
            elif op=="OpDecorate":self.decorations.setdefault(a[0],{})[a[1]]=tuple(a[2:])
            elif op=="OpMemberDecorate":self.member_decorations.setdefault((a[0],int(a[1])),{})[a[2]]=tuple(a[3:])
            elif op=="OpCapability":self.capabilities.append(a[0])
            elif op=="OpMemoryModel":self.memory_model=tuple(a)
            elif op=="OpEntryPoint":
                need(a[0]=="GLCompute" and self.entry is None,"compute entry")
                self.entry=a[1]
            elif op=="OpExecutionMode" and a[1]=="LocalSize":self.local=tuple(map(int,a[2:]))
            elif op.startswith("OpType"):
                if op=="OpTypeInt":need(a[0]=="32","non-word integer")
                self.types[dest]=(op,a)
            elif op=="OpConstant":self.constants[dest]=u32(int(a[1],0))
            elif op in ("OpConstantTrue","OpConstantFalse"):self.constants[dest]=op.endswith("True")
            elif op=="OpConstantComposite":self.constants[dest]=[self.constants[x] for x in a[1:]]
            elif op=="OpConstantNull":self.constants[dest]=self.zero(a[0])
            elif op=="OpFunction":
                f={"params":[],"blocks":{},"entry":None};self.functions[dest]=f;block=None
            elif op=="OpFunctionEnd":f=None;block=None
            elif op=="OpFunctionParameter":
                need(f is not None and block is None,"parameter placement")
                f["params"].append((dest,a[0]))
            elif op=="OpLabel":
                need(f is not None,"label outside function")
                if f["entry"] is None:f["entry"]=dest
                block=[];f["blocks"][dest]=block
            elif f is not None:
                need(block is not None,"instruction outside block")
                block.append((dest,op,a))
                if op=="OpControlBarrier":self.barriers.append(tuple(a))
            elif op=="OpVariable":self.variables[dest]=a
            elif op in ("OpSource","OpSourceExtension","OpSourceContinued","OpExtension",
                        "OpExtInstImport","OpMemoryModel","OpMemberName","OpMemberDecorate",
                        "OpString","OpModuleProcessed","OpExecutionMode","OpLine","OpNoLine"):
                pass
            else:raise ValueError("unsupported module instruction "+op)

    def zero(self,t):
        op,a=self.types[t]
        if op in ("OpTypeInt","OpTypeBool"):return 0
        if op=="OpTypeVector":return [self.zero(a[0]) for _ in range(int(a[1]))]
        if op=="OpTypeArray":return [self.zero(a[0]) for _ in range(self.constants[a[1]])]
        if op=="OpTypeStruct":return [self.zero(x) for x in a]
        raise ValueError("unsupported null type "+op)

    def undefined(self,t):
        op,a=self.types[t]
        if op in ("OpTypeInt","OpTypeBool"):return UNDEF
        if op=="OpTypeVector":return [self.undefined(a[0]) for _ in range(int(a[1]))]
        if op=="OpTypeArray":return [self.undefined(a[0]) for _ in range(self.constants[a[1]])]
        if op=="OpTypeStruct":return [self.undefined(x) for x in a]
        raise ValueError("unsupported uninitialized type "+op)

    def abi(self,bindings,barrier,*,local_size=64,push_words=4):
        # bindings maps index -> exact std430 scalar/vector word width.
        need(self.entry in self.functions and self.local==(local_size,1,1) and local_size in (64,256),"compute ABI")
        need(set(self.capabilities)=={"Shader"},"unexpected capability")
        actual=set()
        for id in self.variables:
            d=self.decorations.get(id,{})
            if "Binding" in d:
                need(d.get("DescriptorSet")==("0",),"descriptor set")
                binding=int(d["Binding"][0])
                need(binding in bindings and binding not in actual,"unexpected or aliased descriptor")
                actual.add(binding)
                var=self.variables[id];ptr=self.types[var[0]]
                need(ptr[0]=="OpTypePointer" and ptr[1][0] in ("Uniform","StorageBuffer"),"descriptor pointer storage")
                st=ptr[1][1];typ=self.types[st]
                need(typ[0]=="OpTypeStruct" and len(typ[1])==1,"buffer block shape")
                need("Block" in self.decorations.get(st,{}) or "BufferBlock" in self.decorations.get(st,{}),"buffer block decoration")
                need(self.member_decorations.get((st,0),{}).get("Offset")==("0",),"buffer field offset")
                arr=typ[1][0];at=self.types[arr]
                need(at[0]=="OpTypeRuntimeArray","descriptor array")
                et=self.types[at[1][0]]
                if et[0]=="OpTypeInt":width=1
                elif et[0]=="OpTypeVector" and self.types[et[1][0]][0]=="OpTypeInt":width=int(et[1][1])
                else:raise ValueError("noninteger buffer element")
                need(width==bindings[binding] and self.decorations.get(arr,{}).get("ArrayStride")== (str(4*width),),"descriptor element stride")
        need(actual==set(bindings),"descriptor binding mismatch")
        need(bool(self.barriers)==barrier,"barrier presence")
        for e,m,s in self.barriers:
            need(self.constants[e]==2 and self.constants[m]==2,"barrier scope")
            mask=self.constants[s]
            need(mask&256 and mask&(8|16),"workgroup acquire/release")
        push=[a for a in self.variables.values() if a[1]=="PushConstant"]
        need(len(push)==1,"push constant count")
        typ=self.types[push[0][0]]
        need(typ[0]=="OpTypePointer" and typ[1][0]=="PushConstant","push pointer")
        fields=self.types[typ[1][1]]
        need(fields[0]=="OpTypeStruct" and len(fields[1])==push_words and all(self.types[x]==("OpTypeInt",["32","0"]) for x in fields[1]),"push word ABI")
        for j in range(push_words):
            need(self.member_decorations.get((typ[1][1],j),{}).get("Offset")== (str(4*j),),"push word offset")

    def invoke(self,name,args,*,buffers=None,push=None,fuel=100000):
        ids=[k for k,v in self.names.items() if k in self.functions and v.split("(")[0]==name]
        need(len(ids)==1,"missing/ambiguous compiled helper "+name)
        f=self.functions[ids[0]]
        need(len(args)==len(f["params"]),"helper argument count")
        env=dict(self.constants);buffers=buffers or {}
        for id,a in self.variables.items():
            d=self.decorations.get(id,{})
            if "Binding" in d and int(d["Binding"][0]) in buffers:
                env[id]=Pointer([[deepcopy(buffers[int(d["Binding"][0])])]],writable=False)
            elif a[1]=="PushConstant" and push is not None:
                env[id]=Pointer([list(push)],writable=False)
        av=[Pointer([deepcopy(x)]) if self.types[t][0]=="OpTypePointer" else deepcopy(x)
            for (_,t),x in zip(f["params"],args)]
        budget=[fuel]
        return self._call(ids[0],av,env,budget,0)

    def _call(self,id,args,global_env,budget,depth):
        g=self._steps(id,args,global_env,budget,depth)
        try:next(g)
        except StopIteration as e:return e.value
        raise ValueError("barrier in scalar invocation")

    def dispatch(self,bindings,output,push,groups,*,fuel=2000000,mutable=None):
        """Execute integer entry point, one workgroup at a time.

        bindings maps index to scalar/vector arrays; output is one index or
        a tuple of distinct output indices supplying shapes. Inputs immutable,
        outputs write-only and every
        word must be stored once. No cross-group communication is admitted.
        """
        need(self.memory_model==("Logical","GLSL450"),"dispatch memory model")
        need(self.local in ((64,1,1),(256,1,1)) and self.entry in self.functions,"dispatch entry")
        width=self.local[0]
        need(isinstance(groups,int) and 0<groups<=4096,"bounded group count")
        push_types=[self.types[self.types[a[0]][1][1]] for a in self.variables.values() if a[1]=="PushConstant"]
        need(len(push_types)<=1,"push constant count")
        if push_types:
            need(push_types[0][0]=="OpTypeStruct" and len(push)==len(push_types[0][1]),"push shape")
        else:
            need(len(push) in (0,4),"synthetic push shape")
        need(all(isinstance(x,int) and 0<=x<=MASK for x in push),"push words")
        single=isinstance(output,int)
        outputs=(output,) if single else tuple(output)
        need(outputs and len(set(outputs))==len(outputs) and all(b in bindings and len(bindings[b])>0 for b in outputs),"output shape")
        mutable={} if mutable is None else {k:set(v) for k,v in mutable.items()}
        need(set(mutable)<=set(outputs),"mutable descriptor output")
        for b,indices in mutable.items():
            need(all(type(x) is int and 0<=x<=MASK for x in bindings[b]) and
                 all(type(i) is int and 0<=i<len(bindings[b]) for i in indices),"mutable scalar shape")
        tracker=Epoch();cells={};descriptors=set()
        def shape(x):
            if isinstance(x,list):return [shape(v) for v in x]
            need(isinstance(x,int) and 0<=x<=MASK,"descriptor word")
            return UNDEF
        for b,v in bindings.items():
            need(isinstance(v,list),"descriptor array")
            blank=shape(v)
            cells[b]=[[blank if b in outputs and b not in mutable else deepcopy(v)]]
        base=dict(self.constants)
        for id,a in self.variables.items():
            d=self.decorations.get(id,{})
            if "Binding" in d:
                b=int(d["Binding"][0]);need(b in cells and b not in descriptors,"dispatch binding")
                descriptors.add(b)
                base[id]=Pointer(cells[b],writable=b in outputs,
                    tracker=tracker if b in outputs else None,kind="mutable" if b in mutable else "output",
                    key=b if b in mutable else id)
            elif a[1]=="PushConstant":base[id]=Pointer([list(push)],writable=False)
            elif a[1] not in ("Input","Workgroup","Private"):
                raise ValueError("unsupported dispatch global "+a[1])
        need(descriptors==set(bindings),"dispatch binding coverage")
        budget=[fuel]
        for group in range(groups):
            tracker.group=group;tracker.clear()
            env=dict(base)
            for id,a in self.variables.items():
                if a[1]=="Workgroup":
                    pt=self.types[a[0]];need(pt[0]=="OpTypePointer" and len(a)==2,"shared type")
                    env[id]=Pointer([self.undefined(pt[1][1])],tracker=tracker,kind="shared",key=id)
            lanes0=[]
            for lane in range(width):
                local=dict(env)
                for id,a in self.variables.items():
                    if a[1]=="Private":
                        pt=self.types[a[0]]
                        need(pt[0]=="OpTypePointer" and pt[1][0]=="Private" and len(a) in (2,3),"private type")
                        v=deepcopy(self.constants[a[2]]) if len(a)==3 else self.undefined(pt[1][1])
                        local[id]=Pointer([v])
                        continue
                    if a[1]!="Input":continue
                    name=self.decorations.get(id,{}).get("BuiltIn",())
                    values={("WorkgroupId",):[group,0,0],("LocalInvocationId",):[lane,0,0],
                            ("GlobalInvocationId",):[width*group+lane,0,0],
                            ("LocalInvocationIndex",):lane,("NumWorkgroups",):[groups,1,1]}
                    need(name in values,"unsupported builtin "+str(name))
                    local[id]=Pointer([values[name]],writable=False)
                lanes0.append(self._steps(self.entry,[],local,budget,0))
            while True:
                stops=[]
                for lane,g in enumerate(lanes0):
                    tracker.lane=lane
                    try:stops.append(next(g))
                    except StopIteration as e:
                        need(e.value is None,"entry return");stops.append(None)
                if all(s is None for s in stops):break
                need(stops[0] is not None and all(s==stops[0] for s in stops),"divergent barrier")
                tracker.clear()
        expected={(b,i) for b,indices in mutable.items() for i in indices}
        need(set(tracker.mutable_writes)==expected,"sparse mutable write set mismatch")
        results={b:cells[b][0][0] for b in outputs}
        need(all(map(defined,results.values())),"incomplete output coverage")
        return results[output] if single else results

    def _steps(self,id,args,global_env,budget,depth):
        need(depth<32,"call depth")
        f=self.functions[id];need(len(args)==len(f["params"]),"call arity")
        env=dict(global_env);env.update((p[0],x) for p,x in zip(f["params"],args))
        def get(x):
            need(x in env,"undefined id "+x)
            return env[x]
        here=f["entry"];previous=None;active_loops={}
        while True:
            # Structured merge blocks terminate their corresponding loop.
            # The active iteration ordinal distinguishes dynamic barrier
            # instances at the same static instruction in different visits.
            for h,(merge,iteration) in list(active_loops.items()):
                if here==merge:del active_loops[h]
            block=f["blocks"][here];phis={}
            for dest,op,a in block:
                if op!="OpPhi":continue
                src=[a[i] for i in range(1,len(a),2) if a[i+1]==previous]
                need(len(src)==1,"phi predecessor");phis[dest]=get(src[0])
            env.update(phis);target=None
            for ordinal,(dest,op,a) in enumerate(block):
                budget[0]-=1;need(budget[0]>=0,"instruction fuel")
                if op=="OpLoopMerge":
                    merge=a[0]
                    previous_loop=active_loops.get(here,(merge,-1))
                    need(previous_loop[0]==merge,"loop merge changed")
                    active_loops[here]=(merge,previous_loop[1]+1)
                    continue
                if op in ("OpPhi","OpLine","OpNoLine","OpSelectionMerge","OpNop"):continue
                if op=="OpBranch":target=a[0];break
                if op=="OpBranchConditional":target=a[1] if get(a[0]) else a[2];break
                if op=="OpSwitch":
                    v=get(a[0]);target=a[1]
                    for i in range(2,len(a),2):
                        if u32(int(a[i],0))==v:target=a[i+1];break
                    break
                if op=="OpReturnValue":return get(a[0])
                if op=="OpReturn":return None
                if op=="OpControlBarrier":
                    need(depth==0,"nested barrier unsupported")
                    e,m,s=map(get,a)
                    need(e==2 and m==2 and s&256 and s&(8|16),"barrier scope/semantics")
                    yield (id,here,ordinal,tuple(sorted((h,n) for h,(_,n) in active_loops.items())))
                    continue
                if op=="OpStore":get(a[0]).store(get(a[1]));continue
                need(dest is not None,"unsupported effect "+op)
                t,*b=a
                if op=="OpVariable":
                    need(b[0]=="Function","nonlocal variable")
                    pt=self.types[t];need(pt[0]=="OpTypePointer","local pointer type")
                    value=get(b[1]) if len(b)>1 else self.undefined(pt[1][1])
                    env[dest]=Pointer([value]);continue
                if op in ("OpAccessChain","OpInBoundsAccessChain"):
                    env[dest]=get(b[0]).address([get(i) for i in b[1:]]);continue
                if op=="OpLoad":env[dest]=get(b[0]).load();continue
                if op=="OpFunctionCall":
                    env[dest]=yield from self._steps(b[0],[get(x) for x in b[1:]],global_env,budget,depth+1);continue
                if op=="OpCompositeConstruct":
                    v=[get(x) for x in b]
                    if self.types[t][0]=="OpTypeVector":v=[y for x in v for y in (x if isinstance(x,list) else [x])]
                elif op=="OpCompositeExtract":
                    v=get(b[0])
                    for i in b[1:]:v=v[int(i)]
                elif op=="OpVectorExtractDynamic":
                    x,i=get(b[0]),get(b[1]);need(0<=i<len(x),"vector extract bounds");v=x[i]
                elif op=="OpVectorInsertDynamic":
                    v=deepcopy(get(b[0]));i=get(b[2]);need(0<=i<len(v),"vector insert bounds");v[i]=get(b[1])
                elif op=="OpVectorShuffle":
                    x=get(b[0])+get(b[1]);ii=list(map(int,b[2:]));need(all(0<=i<len(x) for i in ii),"undefined shuffle");v=[x[i] for i in ii]
                elif op=="OpCompositeInsert":
                    v=deepcopy(get(b[1]));q=v
                    for i in b[2:-1]:q=q[int(i)]
                    q[int(b[-1])]=get(b[0])
                elif op in ("OpCopyObject","OpBitcast","OpSConvert","OpUConvert"):
                    v=deepcopy(get(b[0]))
                elif op=="OpSelect":v=lanes(lambda c,x,y:x if c else y,*map(get,b))
                elif op=="OpExtInst":
                    need(b[1] in ("UMin","UMax","SMin","SMax"),"unsupported extended op "+b[1])
                    fn=min if b[1].endswith("Min") else max
                    v=lanes(lambda x,y:u32(fn(signed(x),signed(y))) if b[1].startswith("S") else fn(x,y),*map(get,b[2:]))
                elif op in ("OpUMulExtended","OpIAddCarry","OpISubBorrow"):
                    x,y=map(get,b);need(isinstance(x,int) and isinstance(y,int),"scalar extended word")
                    z=x*y if op=="OpUMulExtended" else x+y if op=="OpIAddCarry" else x-y
                    v=[u32(z),int(x<y) if op=="OpISubBorrow" else u32(z>>32)]
                else:
                    fn=OPS.get(op);need(fn is not None,"unsupported scalar instruction "+op)
                    v=lanes(fn,*map(get,b))
                env[dest]=v
            need(target in f["blocks"],"missing terminator")
            previous,here=here,target

def shift(x,y,left,arith=False):
    need(0<=y<32,"undefined shift")
    return u32(x<<y) if left else u32(signed(x)>>y) if arith else x>>y

def sdiv(x,y):
    a,b=signed(x),signed(y);need((a,b)!=(-(1<<31),-1),"signed divide overflow")
    return u32(quotient(a,b))

OPS={
 "OpIAdd":lambda x,y:u32(x+y),"OpISub":lambda x,y:u32(x-y),"OpIMul":lambda x,y:u32(x*y),
 "OpUDiv":lambda x,y:x//y,"OpUMod":lambda x,y:x%y,"OpSDiv":sdiv,
 "OpSRem":lambda x,y:u32(signed(x)-quotient(signed(x),signed(y))*signed(y)),
 "OpSMod":lambda x,y:u32(signed(x)%signed(y)),
 "OpSNegate":lambda x:u32(-x),"OpNot":lambda x:u32(~x),
 "OpBitwiseAnd":lambda x,y:x&y,"OpBitwiseOr":lambda x,y:x|y,"OpBitwiseXor":lambda x,y:x^y,
 "OpShiftLeftLogical":lambda x,y:shift(x,y,True),"OpShiftRightLogical":lambda x,y:shift(x,y,False),
 "OpShiftRightArithmetic":lambda x,y:shift(x,y,False,True),"OpBitCount":lambda x:x.bit_count(),
 "OpIEqual":lambda x,y:x==y,"OpINotEqual":lambda x,y:x!=y,
 "OpULessThan":lambda x,y:x<y,"OpULessThanEqual":lambda x,y:x<=y,
 "OpUGreaterThan":lambda x,y:x>y,"OpUGreaterThanEqual":lambda x,y:x>=y,
 "OpSLessThan":lambda x,y:signed(x)<signed(y),"OpSLessThanEqual":lambda x,y:signed(x)<=signed(y),
 "OpSGreaterThan":lambda x,y:signed(x)>signed(y),"OpSGreaterThanEqual":lambda x,y:signed(x)>=signed(y),
 "OpLogicalNot":lambda x:not x,"OpLogicalAnd":lambda x,y:bool(x and y),"OpLogicalOr":lambda x,y:bool(x or y),
 "OpLogicalEqual":lambda x,y:x==y,"OpLogicalNotEqual":lambda x,y:x!=y,
}
