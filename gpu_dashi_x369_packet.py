"""Host-only validation of numeric Rust X369 packets; no Vulkan imports."""
import numpy as np
import hashlib
import json
import struct

class _PackedRows:
    """Read-only u32 view. Only individual inspected rows become Python ints."""
    def __init__(self,data):
        self.data=data
    def __len__(self):return len(self.data)
    def __iter__(self):
        for row in self.data:yield row.tolist()
    def __getitem__(self,key):
        v=self.data[key]
        return _PackedRows(v) if isinstance(key,slice) else v.tolist()
    def __array__(self,dtype=None,copy=None):
        return np.array(self.data,dtype=dtype,copy=True) if copy else np.asarray(self.data,dtype=dtype)


def decode_history_discovery(raw):
    """Decode native X369DP01 or legacy JSON, then use the same admission gates."""
    if not raw.startswith(b"X369DP01"):
        return json.loads(raw)
    if not isinstance(raw,bytes) or len(raw)>(1024<<20)+65536:
        raise ValueError("packed discovery byte extent")
    cursor=8
    def words(n):
        nonlocal cursor
        if cursor+4*n>len(raw):raise ValueError("truncated packed discovery header")
        v=struct.unpack_from("<"+"I"*n,raw,cursor);cursor+=4*n
        return v
    def rows(n,width):
        nonlocal cursor
        size=4*n*width
        if cursor+size>len(raw):raise ValueError("truncated packed discovery rows")
        v=np.frombuffer(raw,dtype="<u4",count=n*width,offset=cursor).reshape(n,width)
        cursor+=size
        return _PackedRows(v)
    count,=words(1)
    if not 1<=count<=128:raise ValueError("packed discovery shard extent")
    shards=[];total_pages=0
    for _ in range(count):
        score,decision,n=words(3)
        total_pages+=n
        if not 1<=n<=64 or total_pages>1024:raise ValueError("packed discovery page extent")
        pages=[]
        for _ in range(n):
            vocab,d,prior,nr,nq=words(5)
            if not 1<=nr<=1_000_000 or not 1<=nq<=65_535 or 4*(6*nr+7*nq)>24<<20:
                raise ValueError("packed discovery page payload")
            p=dict(schema="x369.history-discovery-decisions.v1" if prior else "x369.history-discovery.v3",
                   vocab=vocab,digits=d,rows=rows(nr,6),requests=rows(nq,7))
            if prior:p["prior_scores"]=prior
            pages.append(p)
        program=any("prior_scores" in p for p in pages)
        packet=pages[0] if n==1 else dict(schema="x369.history-discovery-program.v1" if program else "x369.history-discovery-pages.v1",pages=pages)
        shards.append(dict(score_start=score,decision_start=decision,packet=packet))
    if cursor!=len(raw):raise ValueError("extra packed discovery bytes")
    if count==1:
        if shards[0]["score_start"] or shards[0]["decision_start"]:raise ValueError("packed first shard offset")
        return shards[0]["packet"]
    return dict(schema="x369.history-discovery-shards.v1",shards=shards)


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
    if not isinstance(p,dict) or set(p)!=keys or p["schema"]!="x369.credit-batch.v2":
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
    rows=81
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

def validate_weld_generation_packet(p):
    """Validate every sparse lookup extent before existing resident allocation.
    This validates structure, not learned-model identity or physical admission.
    """
    keys={"schema","width","digits","vocab","steps","prompt","history","global","live_mask",
          "one","two","long","refined","bins","events","deep","children","fusion"}
    opt={"cycle_escape","domain_mask"}
    if type(p) is not dict or not keys.issubset(p) or not set(p).issubset(keys|opt) or p["schema"]!="x369.weld-generation.v1":
        raise ValueError("weld generation schema")
    cycle_escape=_ints([p.get("cycle_escape",0)],1,0,1)[0]
    domain_mask=_ints(p.get("domain_mask",[]),len(p.get("domain_mask",[])))
    width,d,vocab,steps,global_id,live=_ints([p[k] for k in
        ("width","digits","vocab","steps","global","live_mask")],6)
    if domain_mask and len(domain_mask)!=(vocab+31)//32:
        raise ValueError("weld generation domain_mask length")
    if width!=384 or not 1<=d<=11 or not 2<=vocab<=65536 or not 3**(d-1)<vocab<=3**d or not 1<=steps<=4096 or global_id>=vocab or live>7:
        raise ValueError("weld generation scope")
    nil=0xffffffff
    def addr(x,missing=False):
        if not (x<vocab or missing and x==nil):raise ValueError("weld token address")
    def rows(key,n):
        v=p[key]
        if type(v) is not list or len(v)>2_000_000:raise ValueError("weld table extent")
        for row in v:_ints(row,n)
        return v
    def ordered(v,n):
        if any(a[:n]>=b[:n] for a,b in zip(v,v[1:])):raise ValueError("weld unsorted or duplicate key")
    def feature(b,i):
        if b>=3 or i>=d or not live&(1<<b):raise ValueError("weld event feature")
    if type(p["prompt"]) is not list or not 1<=len(p["prompt"])<=64:
        raise ValueError("weld prompt scope")
    _ints(p["prompt"],len(p["prompt"]),0,vocab-1)
    h=_pairs(p["history"],12,384)
    if np.any(h):raise ValueError("weld initial state must reset")
    one=_ints(p["one"],vocab)
    for x in one:addr(x,True)
    two=rows("two",3);ordered(two,2)
    if not two:raise ValueError("empty weld two table")
    for a,b,y in two:addr(a,True);addr(b);addr(y)
    parents={tuple(row[:2]) for row in two}
    long=rows("long",10);ordered(long,8)
    for row in long:
        depth=next((i for i,x in enumerate(row[:8]) if x==nil),8)
        if depth<3 or any(x!=nil for x in row[depth:8]) or not 1<=row[9]<=4:
            raise ValueError("weld suffix extent")
        for x in row[:depth]:addr(x)
        addr(row[8])
    refined=rows("refined",7);ordered(refined,2)
    bins=rows("bins",3);cursor=0
    for a,b,kind,l,i,start,n in refined:
        addr(a);addr(b)
        if (a,b) not in parents or start!=cursor or not 1<=n<=len(bins)-cursor:
            raise ValueError("weld geometry bin span")
        if not ((kind==0 and 2<=l<8 and i==0) or
            (kind==1 and 2<=l<8 and i<d) or (kind==2 and l<d and i<d)):
            raise ValueError("weld geometry feature")
        group=bins[start:start+n];ordered(group,1)
        for k,y,support in group:
            if kind==0:addr(k,True)
            elif k>=(4 if kind==1 else 16):raise ValueError("weld geometry bin key")
            addr(y,True)
            if support>4 or (y==nil)!=(support==0):raise ValueError("weld geometry support")
        cursor+=n
    if cursor!=len(bins):raise ValueError("weld unreachable bins")
    events=rows("events",7);ordered(events,2)
    used=0
    for a,b,bank,i,*leaves in events:
        addr(a);addr(b);feature(bank,i);used|=1<<bank
        if (a,b) not in parents or all(x==nil for x in leaves):raise ValueError("weld event root")
        for x in leaves:addr(x,True)
    deep=rows("deep",7);ordered(deep,2);children=rows("children",5);cursor=0
    for a,b,bank,i,*refs in deep:
        addr(a);addr(b);feature(bank,i);used|=1<<bank
        if (a,b) not in parents or all(x==nil for x in refs):raise ValueError("weld recursive root")
        for ref in refs:
            if ref==nil:continue
            if ref!=cursor or ref>=len(children):raise ValueError("weld recursive child span")
            z,j,*leaves=children[ref];feature(z,j);used|=1<<z
            if (z,j)==(bank,i) or all(x==nil for x in leaves):raise ValueError("weld recursive child")
            for x in leaves:addr(x,True)
            cursor+=1
    if cursor!=len(children) or used!=live:raise ValueError("weld live dependency extent")
    fusion=_ints(p["fusion"],900,0,1)
    sizes=[7*len(refined),3*len(bins),7*len(events),7*len(deep),5*len(children),900]
    if 4*(len(one)+3*len(two)+10*len(long)+sum(sizes))>24<<20:
        raise ValueError("weld table byte budget")
    offsets=np.cumsum([0]+sizes[:-1]).tolist()
    flat=lambda v:np.asarray(v,dtype=np.uint32).reshape(-1)
    extra=np.concatenate([flat(v) for v in (refined,bins,events,deep,children,fusion)])
    bank=[flat(one),flat(two),flat(long) if long else np.zeros(1,dtype=np.uint32),extra]
    meta=np.asarray([0,1,d,vocab,len(p["prompt"]),steps,global_id,live,
        len(two),len(long),len(refined),offsets[1],offsets[2],len(events),
        offsets[3],len(deep),offsets[4],offsets[5],cycle_escape,len(domain_mask),*domain_mask],dtype=np.uint32)
    return bank,h,[(flat(p["prompt"]),meta,(384,12,1,1))]

def _validate_history_decision_page(p):
    """A selector may refer only to the original, earlier signed-score prefix."""
    if type(p) is not dict or set(p)!={"schema","vocab","digits","prior_scores","rows","requests"}:
        raise ValueError("history decision schema")
    vocab,d,prior=_ints([p["vocab"],p["digits"],p["prior_scores"]],3)
    if not 2<=vocab<=65536 or not 1<=d<=11 or not 3**(d-1)<vocab<=3**d or not 1<=prior<=262140:
        raise ValueError("history decision chart/prefix")
    rows,requests=p["rows"],p["requests"];nil=0xffffffff
    if type(rows) not in (list,_PackedRows) or type(requests) not in (list,_PackedRows) or not 1<=len(rows)<=1_000_000 or not 1<=len(requests)<=65535:
        raise ValueError("history decision extent")
    if 4*(6*len(rows)+7*len(requests))>24<<20:
        raise ValueError("history decision payload")
    for r in rows:
        _ints(r,6)
        i,k,y,ordinal,tag,n=r
        if i>=prior or n!=1 or tag not in (0,10,11,12,13,14):
            raise ValueError("history decision original score reference")
        if tag==0 and r[1:]!=[0,0,0,0,1]:
            raise ValueError("history signed decision metadata")
        if tag and (y>=vocab or (tag in (10,11) and (k!=0 or ordinal!=0)) or
            (tag in (12,13) and not 1<=ordinal<=6*(1+d)+d*d) or
            (tag==14 and (ordinal!=0 or k>=3))):
            raise ValueError("history geometry decision metadata")
    visits=0;spans=[]
    for q in requests:
        start,count,kind,digit,*leaves=_ints(q,7)
        if (not start<len(rows) or not 1<=count<=min(65535,len(rows)-start) or
            kind not in (5,6,8,9,10,12) or (kind==5 and count>3*d) or (kind==8 and count!=1) or digit or leaves!=[nil]*3):
            raise ValueError("history decision request")
        subset=rows[start:start+count]
        ids=[r[0] for r in subset]
        if any(a>=b for a,b in zip(ids,ids[1:])):
            raise ValueError("history decision order/duplicate")
        if kind==9:
            groups=[]
            for r in subset:
                key=(r[3],r[4])
                if not groups or groups[-1][0]!=key:groups.append((key,[]))
                groups[-1][1].append((r[1],r[2]))
            if len(groups)<3 or groups[0][0]!=(0,10) or groups[1][0]!=(0,11):
                raise ValueError("history geometry parent")
            if any(any(a>=b for a,b in zip(cells,cells[1:])) for _,cells in groups):
                raise ValueError("history geometry histogram order")
            cursor=2
            for ordinal in range(1,6*(1+d)+d*d+1):
                if cursor>=len(groups) or groups[cursor][0]!=(ordinal,12):
                    raise ValueError("history geometry feature coverage")
                cursor+=1
                if cursor<len(groups) and groups[cursor][0]==(ordinal,13):cursor+=1
            if cursor!=len(groups):raise ValueError("history geometry extra feature")
        elif kind==12:
            if count!=1+6*(1+d)+d*d or any(r[4] for r in subset) or any(b!=a+1 for a,b in zip(ids,ids[1:])):
                raise ValueError("history compact geometry feature coverage")
        elif kind==10:
            cells=[(r[1],r[2]) for r in subset]
            if any(r[4]!=14 for r in subset) or any(a>=b for a,b in zip(cells,cells[1:])):
                raise ValueError("history event mode metadata")
        elif any(r[4] for r in subset):
            raise ValueError("history signed decision metadata")
        visits+=count;spans.append((start,start+count))
        if visits>100_000_000:raise ValueError("history decision visit budget")
    covered=0
    for start,end in sorted(spans):
        if start>covered:raise ValueError("unreferenced history decision rows")
        covered=max(covered,end)
    if covered!=len(rows):raise ValueError("unreferenced history decision tail")
    bank=tuple(np.zeros(1,dtype=np.uint32) for _ in range(4))
    h=np.zeros((1,2),dtype=np.uint32)
    data=np.concatenate((np.asarray(rows,dtype=np.uint32).reshape(-1),
        np.asarray(requests,dtype=np.uint32).reshape(-1)))
    return bank,h,[(data,np.zeros(1,dtype=np.int32),(len(requests),3,len(rows),len(requests)))]

def _compact_feature_keys(rows,code):
    if code==0xffffffff:return np.zeros(len(rows),dtype=np.uint32)
    def address(i):
        pos=17*i;word,off=divmod(pos,32)
        v=rows[:,word]>>off
        if off>15:v=v|(rows[:,word+1]<<(32-off))
        return v&0x1ffff
    def trit(v,d):return np.where(v==65536,3,v//3**d%3).astype(np.uint32)
    a=(code>>2)&15;b=(code>>6)&15;kind=code&3
    if kind==0:
        v=address(a)
        return np.where(v==65536,0xffffffff,v).astype(np.uint32)
    if kind==1:return trit(address(a),b)
    return trit(address(0),a)+4*trit(address(1),b)

def _validate_compact_permutation(data,start,count,code,perm,words):
    if words!=(count+3)//4:
        raise ValueError("history compact permutation length")
    order=data[perm:perm+words][:,[0,1,2,4]].reshape(-1)
    if np.any(order[count:]!=0xffffffff):
        raise ValueError("history compact permutation padding")
    ids=order[:count]
    if np.any(ids>=count) or np.any(np.bincount(ids.astype(np.intp),minlength=count)!=1):
        raise ValueError("history compact permutation coverage")
    source=data[start:start+count]
    keys=_compact_feature_keys(source,code)[ids]
    targets=source[:,4][ids]
    if np.any((keys[:-1]>keys[1:])|((keys[:-1]==keys[1:])&
        ((targets[:-1]>targets[1:])|((targets[:-1]==targets[1:])&(ids[:-1]>=ids[1:]))))):
        raise ValueError("history compact permutation order")

def discovery_request_visits(q):
    return q[1]+(q[6] if q[2] in (13,15) else 0)

def discovery_sort_work(q):
    if q[2] not in (11,14):return 0
    log=(q[1]-1).bit_length()
    return (1<<log)*(1+log*(log+1)//2)

def validate_history_discovery_packet(p):
    """Bounded original weighted candidate inputs; no oracle scores."""
    if type(p) is dict and p.get("schema")=="x369.history-discovery-decisions.v1":
        return _validate_history_decision_page(p)
    if type(p) is not dict or set(p)!={"schema","vocab","digits","rows","requests"} or p["schema"] not in ("x369.history-discovery.v1","x369.history-discovery.v2","x369.history-discovery.v3"):
        raise ValueError("history discovery schema")
    vocab,d=_ints([p["vocab"],p["digits"]],2)
    if not 2<=vocab<=65536 or not 1<=d<=11 or not 3**(d-1)<vocab<=3**d:
        raise ValueError("history discovery chart")
    rows,requests=p["rows"],p["requests"];nil=0xffffffff
    if type(rows) not in (list,_PackedRows) or type(requests) not in (list,_PackedRows) or not 1<=len(rows)<=1_000_000 or not 1<=len(requests)<=65_535:
        raise ValueError("history discovery extent")
    if 4*(6*len(rows)+7*len(requests))>24<<20:
        raise ValueError("history discovery payload bytes")
    prefix=[0]; fit_prefix=[0]; raw_prefix=[0]; fusion_prefix=[0]; compact_prefix=[0]; val_prefix=[0]; perm_prefix=[0]
    def key_ok(x):return x==nil or x<max(vocab,16)
    if isinstance(rows,_PackedRows):
        # The binary decoder fixes the dtype, shape and range. Check the
        # same row predicates in bulk, without millions of Python objects.
        a,b,c,base,target,n=rows.data.T
        fit=base==nil
        raw=(~fit)&((base&0x80000000)!=0)
        fusion=(base==0x40000000)|(base==0x40000001)
        compact=raw&((base&128)!=0)
        val=compact&((base&64)!=0)
        permutation=base==0x20000000
        ordinary=~(fit|raw|fusion|permutation)
        def refuse(mask,message):
            if np.any(mask):raise ValueError(message)
        refuse(permutation&(n!=1),"history compact permutation record")
        refuse(fusion&(target!=0),"history fusion credit row")
        refuse((base==0x40000000)&((a>=vocab)|(b>=vocab)|(c>=vocab)|(a==b)),"history original paired readout")
        refuse((base==0x40000001)&((c==0)|(c>2_000_000)|(a.astype(np.uint64)+b>c)|(n!=1)),"history retained signed credit")
        mask=np.where(compact,np.uint32(0x7fffff00),np.uint32(0x7fffffc0))
        refuse(raw&((base&mask)!=0),"history raw fitting row")
        for i in range(6):
            word,off=divmod(i*17,32)
            bits=rows.data[:,word]>>off
            if off>15:bits=bits|(rows.data[:,word+1]<<(32-off))
            bits=bits&0x1ffff
            refuse(raw&(bits!=65536)&(bits>=vocab),"history raw fitting address")
        refuse(fit&((b!=nil)|(c!=nil)|((a!=nil)&(a>=max(vocab,16)))),"history fitting original projection")
        for i,x in enumerate((a,b,c)):
            refuse(ordinary&(x!=nil)&((x>=vocab)|(x%3!=i)),"history discovery original row")
        refuse(ordinary&(base>=vocab),"history discovery original row")
        refuse((~permutation)&((target>=vocab)|(n==0)|(n>2_000_000)),"history original target/mass")
        mass=np.where(permutation,0,np.where(base==0x40000001,c,n))
        def pref(x):
            # A single page is bounded, so its exact mass fits signed i64.
            return np.concatenate((np.zeros(1,dtype=np.int64),np.cumsum(x,dtype=np.int64)))
        prefix,fit_prefix,raw_prefix,fusion_prefix,compact_prefix,val_prefix,perm_prefix=map(pref,(mass,fit,raw,fusion,compact,val,permutation))
    else:
        for row in rows:
            a,b,c,base,target,n=_ints(row,6)
            fit=base==nil
            raw=not fit and bool(base&0x80000000)
            fusion=base in (0x40000000,0x40000001)
            compact=raw and bool(base&128)
            val=compact and bool(base&64)
            permutation=base==0x20000000
            mass=n
            if permutation:
                if p["schema"]!="x369.history-discovery.v3" or n!=1:
                    raise ValueError("history compact permutation record")
                mass=0
            elif fusion:
                if p["schema"]!="x369.history-discovery.v3" or target!=0:
                    raise ValueError("history fusion credit row")
                if base==0x40000000:
                    if a>=vocab or b>=vocab or c>=vocab or a==b:
                        raise ValueError("history original paired readout")
                else:
                    if not 0<c<=2_000_000 or a+b>c or n!=1:
                        raise ValueError("history retained signed credit")
                    mass=c
            elif raw:
                if p["schema"]!="x369.history-discovery.v3" or base&~(0x800000ff if compact else 0x8000003f):
                    raise ValueError("history raw fitting row")
                bits=a|(b<<32)|(c<<64)|((base&63)<<96)
                if any(v!=65536 and v>=vocab for v in ((bits>>(17*i))&0x1ffff for i in range(6))):
                    raise ValueError("history raw fitting address")
            elif fit:
                if p["schema"]=="x369.history-discovery.v1" or b!=nil or c!=nil or not key_ok(a):
                    raise ValueError("history fitting original projection")
            elif any(x!=nil and (x>=vocab or x%3!=i) for i,x in enumerate((a,b,c))) or base>=vocab:
                raise ValueError("history discovery original row")
            if not permutation and (target>=vocab or not 1<=n<=2_000_000):raise ValueError("history original target/mass")
            prefix.append(prefix[-1]+mass);fit_prefix.append(fit_prefix[-1]+int(fit));raw_prefix.append(raw_prefix[-1]+int(raw));fusion_prefix.append(fusion_prefix[-1]+int(fusion))
            compact_prefix.append(compact_prefix[-1]+int(compact));val_prefix.append(val_prefix[-1]+int(val))
            perm_prefix.append(perm_prefix[-1]+int(permutation))
    visits=sort_work=sort_requests=ordered_work=0
    data_rows=np.asarray(rows,dtype=np.uint32)
    for row in requests:
        start,count,bank,digit,*leaves=_ints(row,7)
        if not 0<=start<len(rows) or not 1<=count<=len(rows)-start:raise ValueError("history discovery span")
        fit_count=fit_prefix[start+count]-fit_prefix[start]
        raw_count=raw_prefix[start+count]-raw_prefix[start]
        fusion_count=fusion_prefix[start+count]-fusion_prefix[start]
        compact_count=compact_prefix[start+count]-compact_prefix[start]
        permutation_count=perm_prefix[start+count]-perm_prefix[start]
        if bank in (11,13,14,15):
            kind=digit&3;a=(digit>>2)&15;b=(digit>>6)&15
            valid=(digit==nil and leaves[0]==nil) or (digit<1024 and leaves[0]<vocab and (
                (kind==0 and a<6 and b==0) or (kind==1 and a<6 and b<d) or (kind==2 and a<d and b<d)))
            v=val_prefix[start+count]-val_prefix[start]
            if bank in (14,15):
                valid=(raw_count==count and not compact_count and digit<1024 and kind==1 and a<3 and b<d and leaves[0]==nil)
            else:
                valid=valid and compact_count==count and 0<v<count
            if p["schema"]!="x369.history-discovery.v3" or not valid:
                raise ValueError("history compact fitting request")
            if bank in (11,14):
                if count>1024 or leaves[1:]!=[nil,nil]:
                    raise ValueError("history compact workgroup extent")
                sort_work+=discovery_sort_work(row);sort_requests+=1
                if sort_work>32_000_000 or sort_requests>8192:
                    raise ValueError("history compact sort work budget")
            else:
                perm,words=leaves[1:]
                if (count<=1024 or not 0<=perm<len(rows) or not 1<=words<=len(rows)-perm or
                    perm_prefix[perm+words]-perm_prefix[perm]!=words):
                    raise ValueError("history compact permutation span")
                ordered_work+=count
                if ordered_work>8_000_000:raise ValueError("history compact ordered work budget")
                _validate_compact_permutation(data_rows,start,count,digit,perm,words)
        elif bank==7:
            if fusion_count!=count or digit or leaves!=[nil]*3:
                raise ValueError("history fusion reduction request")
        elif bank==4:
            kind=digit&3;a=(digit>>2)&15;b=(digit>>6)&15
            k,y,reserved=leaves
            valid=(kind==0 and a<6 and b==0 and (k==nil or k<vocab)) or (kind==1 and a<6 and b<d and k<4) or (kind==2 and a<d and b<d and k<16)
            if p["schema"]!="x369.history-discovery.v3" or raw_count!=count or compact_count or digit>=1024 or not valid or y>=vocab or reserved!=nil:
                raise ValueError("history raw fitting request")
        elif bank==3:
            if p["schema"]=="x369.history-discovery.v1" or fit_count!=count or not key_ok(digit) or leaves[0]>=vocab or leaves[1:]!=[nil,nil]:
                raise ValueError("history fitting request")
        elif bank>=3 or fit_count or raw_count or fusion_count or permutation_count or digit>=d or any(x!=nil and x>=vocab for x in leaves):
            raise ValueError("history discovery request")
        if prefix[start+count]-prefix[start]>2_000_000:
            raise ValueError("history discovery weighted mass")
        visits+=discovery_request_visits(row)
        if visits>100_000_000:raise ValueError("history discovery visit budget")
    bank=tuple(np.zeros(1,dtype=np.uint32) for _ in range(4))
    h=np.zeros((1,2),dtype=np.uint32)
    data=np.concatenate((np.asarray(rows,dtype=np.uint32).reshape(-1),
        np.asarray(requests,dtype=np.uint32).reshape(-1)))
    return bank,h,[(data,np.zeros(1,dtype=np.int32),(len(requests),3,len(rows),len(requests)))]


def history_discovery_pages(plan,*,with_steps=False):
    """Validate the complete ordinary-score -> nonlinear-decision program.
    All scores are retained device-side until the complete ordered readback.
    No score arithmetic, decision or device execution occurs here.
    """
    if type(plan) is not dict:
        raise ValueError("history discovery plan")
    program=plan.get("schema")=="x369.history-discovery-program.v1"
    if program or plan.get("schema")=="x369.history-discovery-pages.v1":
        if set(plan)!={"schema","pages"} or type(plan["pages"]) is not list or not 2<=len(plan["pages"])<=64:
            raise ValueError("history discovery page envelope")
        pages=plan["pages"]
        allowed=("x369.history-discovery.v3","x369.history-discovery-decisions.v1") if program else ("x369.history-discovery.v3",)
        if any(type(p) is not dict or p.get("schema") not in allowed for p in pages):
            raise ValueError("history discovery page schema")
    else:
        if plan.get("schema")=="x369.history-discovery-decisions.v1":
            raise ValueError("unbound history decision prefix")
        pages=[plan]
    requests=rows=visits=payload=score_rows=decision_rows=0
    chart=None;ordinary=[];compact_source={};steps=[]
    for p in pages:
        validated=validate_history_discovery_packet(p)
        if with_steps:steps.append(validated[2][0])
        here=(p["vocab"],p["digits"])
        if chart is not None and here!=chart:
            raise ValueError("history discovery mixed charts")
        chart=here
        if p["schema"]=="x369.history-discovery-decisions.v1":
            if not program or p["prior_scores"]!=score_rows or not score_rows:
                raise ValueError("history decision prefix not bound")
            for r in p["rows"]:
                i,k,y,ordinal,tag,_=r
                q=ordinary[i]
                if tag==0:
                    if not (q[2]<3 or q[2] in (7,11,13)):raise ValueError("history decision references incompatible score")
                elif tag in (10,11):
                    if q[2]!=3 or q[3]!=0 or q[4]!=y:
                        raise ValueError("history geometry parent reference")
                elif tag==14:
                    if q[2]!=4 or q[3]&3!=1 or (q[3]>>2)&15>=3 or q[4]!=k or q[5]!=y:
                        raise ValueError("history event mode reference")
                else:
                    j=ordinal-1
                    if j<6*(1+p["digits"]):
                        lag,sub=divmod(j,1+p["digits"])
                        code=(lag<<2) if sub==0 else 1|(lag<<2)|((sub-1)<<6)
                    else:
                        a,b=divmod(j-6*(1+p["digits"]),p["digits"])
                        code=2|(a<<2)|(b<<6)
                    if q[2]!=4 or q[3]!=code or q[4]!=k or q[5]!=y:
                        raise ValueError("history geometry cell reference")
            for start,count,kind,*_ in p["requests"]:
                if kind==12:
                    qs=[ordinary[r[0]] for r in p["rows"][start:start+count]]
                    codes=[c for a in range(6) for c in [a<<2]+[1|(a<<2)|(j<<6) for j in range(p["digits"])]]+[2|(a<<2)|(b<<6) for a in range(p["digits"]) for b in range(p["digits"])]
                    ids=[r[0] for r in p["rows"][start:start+count]]
                    if (any(q[2] not in (11,13) for q in qs) or qs[0][3]!=0xffffffff or
                        [q[3] for q in qs[1:]]!=codes or len({q[4] for q in qs[1:]})!=1 or
                        len({compact_source[i] for i in ids})!=1):
                        raise ValueError("history compact geometry code order")
                elif kind in (5,6,8):
                    if any(ordinary[r[0]][2] in (11,13) for r in p["rows"][start:start+count]):
                        raise ValueError("compact summary in signed decision")
                if kind==10 and len({ordinary[r[0]][3] for r in p["rows"][start:start+count]})!=1:
                    raise ValueError("mixed event feature mode")
            decision_rows+=len(p["requests"])
        else:
            if decision_rows:raise ValueError("ordinary score after nonlinear decisions")
            spans={}
            for i,q in enumerate(p["requests"]):
                if q[2] in (11,13):
                    key=tuple(q[:2])
                    if key not in spans:
                        a,n=key
                        spans[key]=hashlib.sha256(np.asarray(p["rows"][a:a+n],dtype="<u4").tobytes()).digest()
                    compact_source[score_rows+i]=spans[key]
            ordinary.extend(p["requests"])
            score_rows+=len(p["requests"])
        requests+=len(p["requests"]);rows+=len(p["rows"])
        visits+=sum(discovery_request_visits(q) for q in p["requests"])
        payload+=4*(6*len(p["rows"])+7*len(p["requests"]))
        if requests>262_140 or visits>400_000_000 or payload>96<<20:
            raise ValueError("history discovery aggregate page budget")
    if program and not decision_rows:raise ValueError("empty nonlinear decision stage")
    extent=dict(candidate_count=requests,weighted_rows=rows,discovery_pages=len(pages),
        score_rows=score_rows,decision_rows=decision_rows)
    return (pages,extent,tuple(steps)) if with_steps else (pages,extent)


# Whole logical programme limits are separate from the unchanged limits
# of a resident shard. No physical shard may reference another shard.
MAX_DISCOVERY_LOGICAL_ROWS = 4_194_240
MAX_DISCOVERY_LOGICAL_VISITS = 3_200_000_000
MAX_DISCOVERY_LOGICAL_PAYLOAD = 1024 << 20
MAX_DISCOVERY_LOGICAL_PAGES = 1024
MAX_DISCOVERY_SHARDS = 128

def history_discovery_shards(plan):
    """Admit all dependency-closed shards before any physical submission.

    Each shard's scores and decisions occupy separate contiguous intervals
    in the original native replay table. The score prefix in its ordinary
    program is local; no decision can address an earlier shard.
    """
    if type(plan) is not dict:
        raise ValueError("history discovery logical plan")
    if plan.get("schema") == "x369.history-discovery-shards.v1":
        if set(plan) != {"schema", "shards"} or type(plan["shards"]) is not list or not 2 <= len(plan["shards"]) <= MAX_DISCOVERY_SHARDS:
            raise ValueError("history discovery shard envelope")
        shards = plan["shards"]
    else:
        shards = [dict(score_start=0, decision_start=0, packet=plan)]
    score_rows = decision_rows = rows = page_count = visits = payload = 0
    chart = None
    admitted = []
    for s in shards:
        if type(s) is not dict or set(s) != {"score_start", "decision_start", "packet"}:
            raise ValueError("history discovery shard metadata")
        _ints([s["score_start"], s["decision_start"]], 2)
        if (s["score_start"], s["decision_start"]) != (score_rows, decision_rows):
            raise ValueError("history discovery shard gap, overlap or reordering")
        pages, e = history_discovery_pages(s["packet"])
        here = (pages[0]["vocab"], pages[0]["digits"])
        if chart is not None and chart != here:
            raise ValueError("history discovery mixed shard charts")
        chart = here
        score_rows += e["score_rows"]
        decision_rows += e["decision_rows"]
        rows += e["weighted_rows"]
        page_count += e["discovery_pages"]
        visits += sum(discovery_request_visits(q) for p in pages for q in p["requests"])
        payload += sum(4 * (6 * len(p["rows"]) + 7 * len(p["requests"])) for p in pages)
        if (score_rows + decision_rows > MAX_DISCOVERY_LOGICAL_ROWS or
            page_count > MAX_DISCOVERY_LOGICAL_PAGES or
            visits > MAX_DISCOVERY_LOGICAL_VISITS or payload > MAX_DISCOVERY_LOGICAL_PAYLOAD):
            raise ValueError("history discovery logical shard budget")
        admitted.append((s, e))
    return admitted, dict(candidate_count=score_rows+decision_rows, weighted_rows=rows,
        discovery_pages=page_count, discovery_shards=len(shards),
        score_rows=score_rows, decision_rows=decision_rows)


def discovery_workspace_capacity(packets):
    """One physical working set for sequential independently bound shards.

    Inspect validated pages one shard at a time; never combine decision
    prefixes or treat the total logical program as one physical allocation.
    """
    source=scratch=scores=groups=0;chart=None
    for packet in packets:
        pages,extent=history_discovery_pages(packet)
        here=(pages[0]["vocab"],pages[0]["digits"])
        if chart is not None and chart!=here:raise ValueError("mixed discovery workspace charts")
        chart=here
        scores=max(scores,12*extent["candidate_count"])
        for page in pages:
            x,_,push=validate_history_discovery_packet(page)[2][0]
            source=max(source,x.nbytes);scratch=max(scratch,12*push[0]);groups=max(groups,push[3])
    if min(source,scratch,scores,groups)<=0:raise ValueError("empty discovery workspace")
    return (source,scratch,scores,groups)



def admitted_discovery_capacity(stages):
    """Capacity from already admitted shard intervals; no second row scan."""
    source=scratch=scores=groups=0;chart=None
    for shards,_ in stages:
        for s,e in shards:
            p=s["packet"];pages=p.get("pages",[p])
            here=(pages[0]["vocab"],pages[0]["digits"])
            if chart is not None and chart!=here:raise ValueError("mixed discovery workspace charts")
            chart=here
            scores=max(scores,12*e["candidate_count"])
            for page in pages:
                n=len(page["requests"])
                source=max(source,4*(6*len(page["rows"])+7*n))
                scratch=max(scratch,12*n);groups=max(groups,n)
    if min(source,scratch,scores,groups)<=0:raise ValueError("empty discovery workspace")
    return (source,scratch,scores,groups)
