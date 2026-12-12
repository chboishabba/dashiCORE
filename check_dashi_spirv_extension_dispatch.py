"""Compiled whole-dispatch extension, Montgomery NTT and carry gates.

Uses original shaders and independent direct oracles. No Vulkan execution.
"""
import hashlib,json,random,shutil,tempfile
from pathlib import Path
from gpu_dashi_spirv_scalar import Module,MASK
from gpu_dashi_shader_build import build as build_shader
from check_dashi_spirv_geometry import call,chart

R=1<<32
FIELDS=(998244353,1004535809,1811939329,2013265921,483729409,1088391169)
def ceil(n,d):return (n+d-1)//d
def root(p,n):
    if (p-1)%n:raise ValueError("root order")
    for a in range(2,10000):
        w=pow(a,(p-1)//n,p)
        if pow(w,n,p)==1 and all(pow(w,j,p)!=1 for j in range(1,n)):
            return w
    raise ValueError("root search")
def words(p,n,w):return [pow(w,j,p)*R%p for j in range(n)]
def params(p,scale):return [p,-pow(p,-1,R)%R,R*R%p,scale]
def direct(xs,w,p):
    return [sum(x*pow(w,j*k,p) for j,x in enumerate(xs))%p for k in range(len(xs))]
def reverse(i,radices):
    k=0
    for r in radices:k=k*r+i%r;i//=r
    return k
def check(got,want,label):
    if got!=want:raise ValueError(label)

def extension(load,rng):
    project=load("extension_project",{0:1,1:1,2:1},True)
    join=load("extension_join",{0:1,1:1},False)
    consume=load("extension_consume",{0:1,1:1,2:1,3:1},True)
    prod=load("extension_product_consume",{0:1,1:1,2:1,3:1},True)
    refine=load("refine_field_project",{0:1,1:1,2:1},True)
    finish=load("refine_finish",{0:1,1:1,2:1,3:1},False)
    cases=0
    def run(m,inputs,push,groups,want,label):
        nonlocal cases
        got=m.dispatch({**inputs,1:[0]*len(want)},1,push,groups,fuel=80000000)
        check(got,want,label);cases+=1;return got
    for p in FIELDS:
        Q,S,chunk=8,65,64;parts=ceil(S,chunk)
        data=[rng.randrange(p) for _ in range(2*Q*S)]
        want=[sum(data[o*Q*S+y+Q*z] for z in range(j*chunk,min(S,(j+1)*chunk)))%p
              for o in range(2) for y in range(Q) for j in range(parts)]
        partial=run(project,{0:data,2:[p,chunk,1,S]},[Q,S,parts,2],3,want,"cyclic multi-task projection")
        coarse=run(join,{0:partial},[2*Q,parts,p,0],1,
            [sum(want[i*parts:(i+1)*parts])%p for i in range(2*Q)],"join")
        w=root(p,Q);rt=words(p,Q,w);meta=[p,-pow(p,-1,R)%R,Q,1,1]+list(range(Q))
        left=direct(coarse[:Q],w,p);right=direct(coarse[Q:],w,p)
        run(consume,{0:coarse[:Q],2:rt,3:meta},[Q,Q,1,0],Q,left,"cyclic consume")
        run(prod,{0:coarse,2:rt,3:meta},[Q,Q,1,R*R%p],Q,
            [a*b%p for a,b in zip(left,right)],"cyclic product")
    # Genuine oblique Smith lattice, using forward chart inversion as oracle.
    p=483729409;a,b,c=3,1,81;Q=a*c;S=19683//Q;chunk=41;parts=ceil(S,chunk)
    inv={chart(r):r for r in range(19683)}
    if len(inv)!=19683:raise ValueError("Smith chart")
    def addr(y,z):
        i,j=z%(81//a),z//(81//a)
        return inv[(y%a+i*a+j*b)%81,y//a+j*c]
    if len({addr(y,z) for y in range(Q) for z in range(S)})!=19683:raise ValueError("partition")
    raw=[rng.randrange(p) for _ in range(19683)]
    meta=[p,chunk,0,S,a,b,c]
    slots=[0,1,80,81,Q-1]
    partial=[sum(raw[addr(y,z)] for z in range(j*chunk,min(S,(j+1)*chunk)))%p for y in slots for j in range(parts)]
    run(refine,{0:raw,2:meta+slots},[len(slots),Q,S,parts],len(slots)*parts,partial,"oblique refinement")
    # Full projected chart, but bounded to one data operand; two task groups
    # deliberately revisit their shared arrays over multiple uniform epochs.
    want=[sum(raw[addr(y,z)] for z in range(j*chunk,min(S,(j+1)*chunk)))%p for y in range(Q) for j in range(parts)]
    got=run(project,{0:raw,2:meta},[Q,S,parts,1],min(64,Q*parts),want,"oblique projection")
    coarse=run(join,{0:got},[Q,parts,p,0],ceil(Q,64),[sum(want[y*parts:(y+1)*parts])%p for y in range(Q)],"oblique join")
    # Characters vanish on both lattice generators: (a,0),(b,c).
    chars=[(u,v) for u,v in [(0,0),(0,3),(9,8),(27,2)] if (3*u*a)%243==0 and (3*u*b+v*c)%243==0]
    # Include a nontrivial horizontal character satisfying the lattice.
    chars.append((27,2))
    chars=list(dict.fromkeys(chars))
    if not all((3*u*a)%243==0 and (3*u*b+v*c)%243==0 for u,v in chars):raise ValueError("character kernel")
    w=root(p,243);rt=words(p,243,w)
    cm=[p,-pow(p,-1,R)%R,243,0,a]+[x for pair in chars for x in pair]
    # Compare against original fine source directly, not the projected values.
    expect=[]
    for u,v in chars:
        expect.append(sum(x*pow(w,(3*u*chart(i)[0]+v*chart(i)[1])%243,p) for i,x in enumerate(raw))%p)
    run(consume,{0:coarse,2:rt,3:cm},[Q,len(chars),1,0],len(chars),expect,"oblique characters")
    # Nested cyclic refinement: omit the final child per parent; recover by subtraction.
    Q=6;lanes=2;parts=2;groups=[[0,2,4],[1,3,5]]
    children=[[rng.randrange(p) for _ in range(lanes)] for _ in range(Q)]
    parent=[sum(children[y][l] for y in ys)%p for ys in groups for l in range(lanes)]
    selected=[0,2,1,3];index=[selected.index(y) if y in selected else MASK for y in range(Q)]
    src=[]
    for y in selected:
        a0=[rng.randrange(p) for _ in range(lanes)]
        src+=a0+[(children[y][l]-a0[l])%p for l in range(lanes)]
    meta=[y%2 for y in range(Q)]+index+[0,3,6]+[y for ys in groups for y in ys]
    run(finish,{0:src,2:meta,3:parent},[Q,parts,lanes,p],1,[v for xs in children for v in xs],"omitted child")
    return cases

def ntt(load,rng):
    m=load("ntt_dual",{0:1,1:1,2:1,3:1},True)
    fold=load("ntt_fold",{0:1,1:1},False)
    cases=0
    for pa,pb in zip(FIELDS[::2],FIELDS[1::2]):
        for radices in ((2,2,2),(4,2)):
            n=8;packed=sum((r-1)<<(4*i) for i,r in enumerate(radices))
            a=[rng.randrange(-200,201) for _ in range(n)]
            b=[rng.randrange(-200,201) for _ in range(n)]
            src=[x&MASK for x in a+b];ps=[pa,pb]
            ws=[root(p,n) for p in ps];idx=[reverse(i,radices) for i in range(n)]
            mt=[x for p in ps for x in params(p,1)]+idx+[n,n]
            rt=[x for p,w in zip(ps,ws) for x in words(p,n,w)]
            want=[x*R%p for p,w in zip(ps,ws) for data in (a,b) for x in direct(data,w,p)]
            for generic in (0,131072):
                forward=m.dispatch({0:src,1:[0]*(4*n),2:rt,3:mt},1,[n,1,packed,len(radices)|256|generic],4,fuel=8000000)
                check(forward,want,"dual forward");cases+=1
                inv=[x for p,w in zip(ps,ws) for x in words(p,n,pow(w,-1,p))]
                mi=[x for p in ps for x in params(p,pow(n,-1,p))]+idx+[n,n]
                out=m.dispatch({0:forward,1:[0]*(2*n),2:inv,3:mi},1,
                    [n,1,packed,len(radices)|256|512|65536|generic],2,fuel=8000000)
                expect=[sum(a[j]*b[(k-j)%n] for j in range(n))%p for p in ps for k in range(n)]
                check(out,expect,"dual inverse product");cases+=1
        p=pa;n=5;v=[rng.randrange(p) for _ in range(2*n-1)]
        got=fold.dispatch({0:v,1:[0]*n},1,[n,p,len(v),0],1)
        check(got,[(v[i]+(v[i+n] if i<n-1 else 0))%p for i in range(n)],"fold");cases+=1
    return cases

def crt(load,rng):
    """Actual compiled signed and grouped CRT, including refusal bits."""
    signed=load("dual_crt_signed",{0:1,1:4,2:1},False)
    group=load("dual_crt_group",{0:1,1:4,2:1},False)
    p0,p1=FIELDS[:2];M=p0*p1;H=1<<45
    def split(x):return [x&MASK,(x>>32)&MASK]
    meta=[-pow(p1,-1,R)%R,pow(p0,-1,p1)*(R%p1)%p1]+split(M)+split(M//2)
    cases=0
    for n in (2,64,66,128):
        active=n-1
        for negative in (False,True):
            data=[rng.randrange(-H,H+1) if negative else rng.randrange(H+1) for _ in range(active)]+[0]
            data[0]=-H if negative else H
            src=[x%p0 for x in data]+[x%p1 for x in data]
            for bad in ("none","canonical","padding","bound"):
                raw=src.copy()
                if bad=="canonical":raw[0]=p0
                if bad=="padding":raw[n-1]=1
                if bad=="bound":raw[0]=(H+1)%p0;raw[n]=(H+1)%p1
                def lift(i,centered):
                    a,b=raw[i],raw[n+i]
                    if a>=p0 or b>=p1:return 0,1
                    if i>=active:return 0,2 if a or b else 0
                    z=a+p0*((b-a)*pow(p0,-1,p1)%p1)
                    if centered and z>M//2:z-=M
                    if abs(z)>H:
                        return (z if centered else 0),4
                    return z,0
                want=[]
                for i in range(n):
                    z,flag=lift(i,True)
                    want.append(split(z)+[flag,0])
                check(signed.dispatch({0:raw,1:[[0]*4 for _ in range(n)],2:meta},1,
                    [n,active,*split(H)],ceil(n,64)),want,"centered CRT "+bad);cases+=1
                want=[]
                for i in range(0,n,2):
                    a,fa=lift(i,False);b,fb=lift(i+1,False);z=a+(b<<16)
                    want.append([z&MASK,(z>>32)&MASK,z>>64,fa|fb])
                check(group.dispatch({0:raw,1:[[0]*4 for _ in range(n//2)],2:meta},1,
                    [n,active,*split(H)],ceil(n//2,64)),want,"grouped CRT "+bad);cases+=1
    return cases

def carry(load,rng):
    init=load("carry_init_status",{0:4,1:4},False,push_words=1)
    scan=load("carry_scan_status",{0:4,1:4},False,push_words=2)
    block=load("carry_block_status",{0:4,1:4,2:4},True,local_size=256,push_words=1)
    summary=load("carry_summary_status",{0:4,1:4},False,push_words=2)
    emit=load("carry_emit_status",{0:4,1:1},False,push_words=1)
    emitb=load("carry_emit_blocks_status",{0:4,1:1,2:4},False)
    cases=0
    for n in (1,63,255,257):
        for bad in (False,True):
            coeff=[[rng.randrange(R),rng.randrange(R),rng.randrange(R),0] for _ in range(n)]
            if bad:coeff[n//2][3]=1
            N=n+2;groups=ceil(N,64);blocks=ceil(N,256)
            col=[sum(coeff[i-j][j] for j in range(3) if 0<=i-j<n) for i in range(N)]
            local=[[x%R,(x//R)|((1<<31) if bad and i==n//2 else 0),(x+1)//R,(x+2)//R] for i,x in enumerate(col)]
            t=init.dispatch({0:coeff,1:[[0]*4 for _ in col]},1,[n],groups)
            check(t,local,"carry init");cases+=1
            def prefix(lo,hi):
                out=[];flag=0;cs=[0,1,2]
                for i in range(lo,hi):
                    flag|=local[i][1]&(1<<31)
                    cs=[(col[i]+c)//R for c in cs]
                    out.append([col[i]%R,cs[0]|flag,cs[1],cs[2]])
                return out
            ref=prefix(0,N)
            step=1;scanned=t
            while step<N:
                scanned=scan.dispatch({0:scanned,1:[[0]*4 for _ in col]},1,[N,step],groups)
                step*=2;cases+=1
            check(scanned,ref,"ordered full prefix")
            out=block.dispatch({0:t,1:[[0]*4 for _ in col],2:[[0]*4 for _ in range(blocks)]},(1,2),[N],blocks,fuel=12000000)
            bp=[prefix(i,min(i+256,N)) for i in range(0,N,256)]
            check(out[1],[x for v in bp for x in v],"local blocks");check(out[2],[v[-1] for v in bp],"block summaries");cases+=1
            sp=out[2];step=1
            while step<blocks:
                sp=summary.dispatch({0:sp,1:[[0]*4 for _ in sp]},1,[blocks,step],ceil(blocks,64));step*=2;cases+=1
            check(sp,[ref[min((i+1)*256,N)-1] for i in range(blocks)],"ordered block prefix")
            c=0;want=[]
            for x in col:want.append((x+c)%R);c=(x+c)//R
            want.append(c|((1<<31) if bad else 0))
            check(emit.dispatch({0:scanned,1:[0]*(N+1)},1,[N],groups),want,"carry emit");cases+=1
            check(emitb.dispatch({0:out[1],1:[0]*(N+1),2:sp},1,[N,blocks,0,0],groups),want,"fused carry emit");cases+=1
    return cases

def main():
    for t in ("glslc","spirv-val","spirv-dis"):
        if shutil.which(t) is None:raise SystemExit("BLOCKED missing "+t)
    rootdir=Path(__file__).resolve().parent/"gpu_shaders";rng=random.Random(369)
    with tempfile.TemporaryDirectory(prefix="dashi-extension-dispatch-") as tmp:
        def load(kind,bindings,barrier,**abi):
            src=rootdir/("dashi_fft_"+kind+".comp");spv=Path(tmp)/(kind+".spv")
            code,receipt=build_shader(kind,"u32");spv.write_bytes(code)
            m=Module(call(["spirv-dis","--raw-id",str(spv)]));m.abi(bindings,barrier,**abi)
            print(json.dumps({"shader":kind,"source_sha256":hashlib.sha256(src.read_bytes()).hexdigest(),
                "binary_sha256":hashlib.sha256(spv.read_bytes()).hexdigest(),"build_key":receipt["key"],"physical_execution":False}),flush=True)
            return m
        for name,fn in (("extension",extension),("ntt",ntt),("crt",crt),("carry",carry)):
            print(json.dumps({"family":name,"dispatch_cases":fn(load,rng),"status":"PASS","physical_execution":False}),flush=True)
if __name__=="__main__":main()
