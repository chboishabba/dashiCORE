"""Host-only validation of numeric Rust X369 packets; no Vulkan imports."""
import numpy as np

def _ints(row,n,lo=0,hi=0xffffffff):
    if not isinstance(row,list) or len(row)!=n or any(type(v) is not int or not lo<=v<=hi for v in row):
        raise ValueError("X369 packet integer extent")
    return row

def _pairs(rows,n,width):
    if not isinstance(rows,list) or len(rows)!=n:raise ValueError("X369 packed extent")
    w=(width+31)//32
    for i,p in enumerate(rows):
        s,q=_ints(p,2);mask=(1<<min(32,width-32*(i%w)))-1
        if q&~s or s&~mask:raise ValueError("X369 packed support/tail")
    return np.asarray(rows,dtype=np.uint32)

def validate_packet(p):
    """Return fresh typed arrays; validate every actual shader read/write.
    No device open; no floating model execution or expected-result oracle.
    """
    if not isinstance(p,dict) or p.get("schema")!="x369.dispatch.v1":raise ValueError("X369 packet schema")
    steps=p["steps"]
    if not isinstance(steps,list) or not 1<=len(steps)<=64:raise ValueError("bounded resident batch (1..64)")
    width,w,n,k=_ints(steps[0]["push"],4)
    if not 1<=width<=2048 or w!=(width+31)//32 or not 1<=n<=16:raise ValueError("X369 packet carrier")
    descriptors=p["descriptors"];gates=p["gates"];gather=p["gather"];literals=p["literals"]
    if len(descriptors)!=2*n or not 1<=len(gates)<=2*n*4096 or len(gather)>1<<24 or len(literals)>1<<24:
        raise ValueError("X369 program bank extent")
    for g in gates:_ints(g,6)
    _ints(gather,len(gather),0,width-1)
    literal_array=_pairs(literals,len(literals),width)
    if len(literals)%w:raise ValueError("X369 literal field extent")
    for i,d in enumerate(descriptors):
        start,count,out,chart=_ints(d,4)
        if not 1<=count<=4096 or start+count>len(gates) or out>=32 or chart>1:
            raise ValueError("X369 descriptor")
        defined=set();arity=2+i%2
        for op,a,b,c,e,dst in gates[start:start+count]:
            if dst>=32 or op>7:raise ValueError("X369 device instruction")
            refs=() if op in (0,1,7) else (a,b) if op in (2,3) else (a,b,c,e) if op==5 else (a,)
            if any(r not in defined or r==dst for r in refs):raise ValueError("X369 undefined/alias register")
            if op==0 and a>=arity or op==1 and a>2:
                raise ValueError("X369 device constant/input")
            if op==6 and (b+width>len(gather) or b%width):
                raise ValueError("X369 gather extent")
            if op==7 and (a+w>len(literals) or a%w):raise ValueError("X369 literal extent")
            defined.add(dst)
        if out not in defined:raise ValueError("X369 output register")
    out=[]
    for s in steps:
        a,b,c,k=_ints(s["push"],4)
        if (a,b,c)!=(width,w,n) or not 1<=k<=n:raise ValueError("X369 step shape")
        d=_ints(s["decision"],1+2*k,-1,max(n,1))
        if d[0]!=0 or len(set(d[1:1+k]))!=k or any(not 0<=e<n for e in d[1:1+k]) or any(v not in (-1,1) for v in d[1+k:]):
            raise ValueError("X369 step decision")
        out.append((_pairs(s["input"],w,width),np.asarray(d,dtype=np.int32),(width,w,n,k)))
    bank=(np.asarray(descriptors,dtype=np.uint32),np.asarray(gates,dtype=np.uint32),
        np.asarray(gather or [0],dtype=np.uint32),
        literal_array if len(literals) else np.zeros((1,2),dtype=np.uint32))
    return bank,_pairs(p["history"],n*w,width),out

def validate_credit_packet(p):
    """Checked numeric histogram packet; no semantic inference on host."""
    keys={"schema","vocab","width","digits","windows","transitions","counts"}
    if not isinstance(p,dict) or set(p)!=keys or p["schema"] not in ("x369.credit-batch.v2","x369.credit-future.v1"):
        raise ValueError("X369 credit packet schema")
    vocab,width,digits,windows,transitions=_ints(
        [p[k] for k in ("vocab","width","digits","windows","transitions")],5)
    if (not 2<=vocab<=65536 or not 1<=digits<=11 or
        not 3**(digits-1)<vocab<=3**digits or not digits+65<=width<=2048 or
        2*width+digits+5>4096 or not 1<=windows<=1000000 or
        not windows<=transitions<=2*windows):
        raise ValueError("X369 credit packet carrier")
    counts=_ints(p["counts"],digits*36,0,windows)
    for i in range(digits):
        k=i*36
        if sum(counts[k:k+9])!=windows or sum(counts[k+9:k+36])!=transitions-windows:
            raise ValueError("X369 credit histogram mass")
        for pair in range(9):
            if sum(counts[k+9+3*pair:k+12+3*pair])>counts[k+pair]:
                raise ValueError("X369 credit histogram causal seam")
    rows=423 if p["schema"]=="x369.credit-future.v1" else 81
    groups=(digits*rows+63)//64
    # Keep the original eight binding ABI. Only bindings 0 and 6
    # are read/written by the credit kernel. Others are inert dummies.
    bank=tuple(np.zeros(1,dtype=np.uint32) for _ in range(4))
    h=np.zeros((1,2),dtype=np.uint32)
    return bank,h,[(np.asarray(counts,dtype=np.uint32),
        np.zeros(1,dtype=np.int32),(digits,rows,transitions,groups))]

def validate_generation_packet(p):
    """Validate actual packed programs and bounded resident feedback.
    The dummy second port carries the padded readout program; only the
    original first history is allocated by the generation owner.
    """
    keys={"schema","width","digits","vocab","steps","orientation","descriptors",
          "gates","gather","literals","history","prompt"}
    if not isinstance(p,dict) or set(p)!=keys or p["schema"]!="x369.generation.v1":
        raise ValueError("X369 generation packet schema")
    width,digits,vocab,count=_ints([p[k] for k in ("width","digits","vocab","steps")],4)
    orientation=_ints([p["orientation"]],1,-1,1)[0]
    prompts=p["prompt"]
    if (not 1<=width<=2048 or not 1<=digits<=min(11,width) or
        not 2<=vocab<=65536 or not 3**(digits-1)<vocab<=3**digits or
        not 1<=count<=64 or orientation==0 or not isinstance(prompts,list) or
        not 1<=len(prompts)<=65-count):
        raise ValueError("X369 generation extent")
    w=(width+31)//32
    h=_pairs(p["history"],w,width)
    if np.any(h):raise ValueError("X369 generation initial history must reset")
    words=[]
    for row in prompts:
        a=_pairs(row,w,width)
        if np.any(a[1:]) or int(a[0,0])>>digits:
            raise ValueError("X369 generation input outside lexical carrier")
        s,q=map(int,a[0])
        ident=sum((1 if not s&(1<<i) else 2 if q&(1<<i) else 0)*3**i
                  for i in range(digits))
        if ident>=vocab:raise ValueError("X369 generation prompt codeword")
        words.append(a)
    surrogate=dict(schema="x369.dispatch.v1",
        **{k:p[k] for k in ("descriptors","gates","gather","literals")},
        history=p["history"]+p["history"],
        steps=[dict(input=prompts[0],decision=[0,0,orientation],push=[width,w,2,1])])
    bank,_,_=validate_packet(surrogate)
    d=np.asarray([0,orientation,digits,vocab,len(prompts),count],dtype=np.int32)
    return bank,h,[(np.concatenate(words,axis=0),d,(width,w,2,1))]

def validate_block_packet(p):
    keys={"schema","vocab","digits","blocks","length","data"}
    if not isinstance(p,dict) or set(p)!=keys or p["schema"]!="x369.block-section.v1":
        raise ValueError("X369 block packet schema")
    vocab,digits,blocks,length=_ints([p[k] for k in ("vocab","digits","blocks","length")],4)
    if (not 2<=vocab<=65536 or not 1<=digits<=11 or not 3**(digits-1)<vocab<=3**digits
        or not 1<=blocks<=4096 or not 3<=length<=64):
        raise ValueError("X369 block packet carrier")
    data=_ints(p["data"],digits+blocks*length,0,max(vocab,80))
    if any(x>80 for x in data[:digits]) or any(x>vocab for x in data[digits:]):
        raise ValueError("X369 block anchor/class extent")
    bank=tuple(np.zeros(1,dtype=np.uint32) for _ in range(4))
    h=np.zeros((1,2),dtype=np.uint32)
    return bank,h,[(np.asarray(data,dtype=np.uint32),np.zeros(1,dtype=np.int32),
        (blocks,digits,length,digits*((blocks+63)//64)))]

def validate_repair_packet(p):
    """Bounded multi-request repair ABI. No Vulkan or oracle inputs."""
    keys={"schema","vocab","digits","blocks","length","rounds","data"}
    if not isinstance(p,dict) or set(p)!=keys or p["schema"]!="x369.block-repair.v1":
        raise ValueError("X369 repair packet schema")
    vocab,digits,blocks,length,rounds=_ints([p[k] for k in ("vocab","digits","blocks","length","rounds")],5)
    if vocab!=2048 or digits!=7 or not 1<=blocks<=64 or not 3<=length<=64 or not 1<=rounds<=min(8,length):
        raise ValueError("X369 repair extent")
    stride=8+2*rounds
    data=_ints(p["data"],9+blocks*stride,0,9**7-1)
    if data[:2]!=[vocab,rounds] or any(q>80 for q in data[2:9]):
        raise ValueError("X369 repair geometry")
    for b in range(blocks):
        base=9+b*stride;code=data[base];masks=data[base+1:base+8]
        if any(not 1<=m<=511 or not (m & (1<<(code//9**i%9))) for i,m in enumerate(masks)):
            raise ValueError("X369 repair original root support")
        seen=set()
        for i in range(rounds):
            pos,token=data[base+8+2*i:base+10+2*i]
            if pos>=length or token>=vocab or pos in seen:
                raise ValueError("X369 repair sparse demand")
            seen.add(pos)
    bank=tuple(np.zeros(1,dtype=np.uint32) for _ in range(4))
    h=np.zeros((1,2),dtype=np.uint32)
    return bank,h,[(np.asarray(data,dtype=np.uint32),np.zeros(1,dtype=np.int32),
        (blocks,4*rounds,length,blocks))]
