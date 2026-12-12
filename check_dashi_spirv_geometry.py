"""Validate exact compiled integer helpers against original independent charts.

No shader translation fallback. glslc, spirv-val and spirv-dis are mandatory.
Default compiles with the same default flags as the resident uint32 receiver.
--spv-dir can instead admit exact installed *_u32.spv binaries.
Reports source/binary hashes, ABI and finite scalar instruction comparisons;
does not assert workgroup or driver semantics.
"""
import argparse,hashlib,json,random,shutil,subprocess,tempfile
from pathlib import Path
from gpu_dashi_spirv_scalar import Module
from gpu_dashi_shader_build import build as build_shader
from gpu_dashi_spirv_scalar import signed

def call(args):
    return subprocess.run(args,check=True,capture_output=True,text=True,timeout=90).stdout

def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()

def phase(a,b):
    v=0
    while b:v+=(a%3)*(b%3);a//=3;b//=3
    return v%3

def masks(a):
    s=p=0;i=0
    while a:
        d=a%3
        if d:s|=1<<i
        if d==1:p|=1<<i
        i+=1;a//=3
    return [s,p]

def lut():
    out=[]
    for n in range(243):
        d=[n//3**j%3 for j in range(5)]
        out.append(sum(1<<j for j,x in enumerate(d) if x!=1)|sum(1<<(j+5) for j,x in enumerate(d) if x==2))
    return out

def chart(r):
    x=y=0
    for j in reversed(range(9)):
        t=r//3**j%3;x,y=t+y,t+3*(y-x)
    return x%81,y%243

def main():
    ap=argparse.ArgumentParser();ap.add_argument("--spv-dir",type=Path)
    ap.add_argument("--samples",type=int,default=128);args=ap.parse_args()
    if not 1<=args.samples<=4096:raise ValueError("bounded samples")
    for t in ("spirv-val","spirv-dis")+(() if args.spv_dir else ("glslc",)):
        if shutil.which(t) is None:raise SystemExit("BLOCKED missing "+t)
    root=Path(__file__).resolve().parent/"gpu_shaders";rng=random.Random(369);table=lut()
    smith_inverse={chart(r):r for r in range(19683)}
    if len(smith_inverse)!=19683:raise ValueError("independent Smith chart not bijective")
    with tempfile.TemporaryDirectory(prefix="dashi-compiled-geometry-") as tmp:
        for kind,bindings,barrier in [
            ("extension_project",{0:1,1:1,2:1},True),("refine_field_project",{0:1,1:1,2:1},True),
            ("extension_consume",{0:1,1:1,2:1,3:1},True),("extension_product_consume",{0:1,1:1,2:1,3:1},True),
            ("fibre_project",{0:1,1:2,2:1,3:1},True),("refine_tensor_project",{0:1,1:1,2:1,3:1},True),
            ("fibre_consume",{0:2,1:2,2:1,3:1},True),("fibre_cached_consume",{0:1,1:2,2:4,3:1},True),
            ("packed_tensor_first",{0:1,1:2,2:2,3:1},False)]:
            stem="dashi_fft_"+kind;src=root/(stem+".comp")
            spv=(args.spv_dir/(stem+"_u32.spv")) if args.spv_dir else Path(tmp)/(stem+"_u32.spv")
            if args.spv_dir is None:
                code,receipt=build_shader(kind,"u32");spv.write_bytes(code)
            else:call(["spirv-val",str(spv)])
            m=Module(call(["spirv-dis","--raw-id",str(spv)]));m.abi(bindings,barrier);count=0
            def check(name,a,want,**kw):
                nonlocal count
                got=m.invoke(name,a,**kw)
                if got!=want:raise ValueError(f"{kind}.{name} {a}: {got} != {want}")
                count+=1
            if kind in ("extension_project","refine_field_project"):
                for i in range(args.samples):
                    rank=rng.randrange(19683);x,y=chart(rank)
                    check("inverseSmith",[x,y],rank)
                    Q=3**rng.randrange(10);S=19683//Q;a=rng.randrange(Q);b=rng.randrange(S)
                    push=[Q,S,1,0] if kind=="extension_project" else [Q,Q,S,1]
                    check("addressOf",[a,b],a+Q*b,buffers={2:[483729409,64,1,S]},push=push)
                    # A genuine nontrivial oblique Smith lattice: (3,0),(1,81).
                    Q=243;S=81;a=rng.randrange(Q);b=rng.randrange(S)
                    xx=(a%3+(b%27)*3+b//27)%81;yy=a//3+(b//27)*81
                    push=[Q,S,1,0] if kind=="extension_project" else [Q,Q,S,1]
                    expected=smith_inverse[xx,yy]
                    check("addressOf",[a,b],expected,buffers={2:[483729409,64,0,S,3,1,81]},push=push)
            elif kind in ("extension_consume","extension_product_consume"):
                for p in (998244353,1004535809,1811939329,2013265921,483729409,1088391169):
                    R=1<<32;ni=-pow(p,-1,R)%R;ri=pow(R,-1,p);meta=[p,ni,1,1,1]
                    for i in range(args.samples):
                        a=p-1 if i%3==0 else rng.randrange(p);b=p-1 if i%5==0 else rng.randrange(p)
                        check("mont",[a,b],a*b*ri%p,buffers={3:meta})
                        check("addmod",[a,b],(a+b)%p,buffers={3:meta})
                for order in (1,3,243,65535,65536,1048576):
                    for i in range(args.samples):
                        a=rng.randrange(order);b=rng.randrange(order)
                        check("exponent",[0,b],a*b%order,buffers={3:[483729409,0,order,1,1,a]})
                for order in (1,3,9,27,81,243):
                    scale=243//order
                    for i in range(args.samples):
                        u=rng.randrange(81);v=rng.randrange(243);us=max(1,scale//3);u=u//us*us;v=v//scale*scale
                        a=3**rng.randrange(5);y=rng.randrange(a*243)
                        check("exponent",[0,y],((3*u*(y%a)+v*(y//a))%243)//scale,buffers={3:[483729409,0,order,0,a,u,v]})
            elif kind=="packed_tensor_first":
                for i in range(args.samples):
                    rank=rng.randrange(19683);ds=[rank//3**j%3-1 for j in range(9)]
                    s=sum(1<<j for j,x in enumerate(ds) if x);p=sum(1<<j for j,x in enumerate(ds) if x==1)
                    check("decode9",[rank],[s,p],buffers={3:table})
                    for k in range(9):
                        masks0=[sum(1<<j for j in range(9) if phase(j,k)==r) for r in range(2)]
                        c=[sum(x for j,x in enumerate(ds) if phase(j,k)==r) for r in range(3)]
                        check("localPair",[[s,p],*masks0],[(c[0]-c[2])&0xffffffff,(c[1]-c[2])&0xffffffff],buffers={3:table})
                    for a in range(-9,10):check("canon",[a&0xffffffff],a%998244353,push=[1,998244353,0,0])
            else:
                for i in range(args.samples):
                    a=rng.randrange(59049);b=rng.randrange(59049)
                    check("digits10",[a],masks(a),buffers={3:table})
                    check("dot3",[masks(a),masks(b)],phase(a,b))
                    if kind in ("fibre_project","refine_tensor_project"):
                        # Leading pivots, arbitrary free coefficients, complete rank range.
                        d=rng.randrange(11);r=rng.randrange(d+1);S=3**(d-r);Q=3**r
                        y=rng.randrange(Q);z=rng.randrange(S);rows=[rng.randrange(S) for _ in range(r)]
                        meta=[r,d-r,0,1,64]+[3**j for j in range(r,d)]
                        for j,h in enumerate(rows):meta.extend([3**j,*masks(h)])
                        want=Q*z+sum((y//3**j%3-phase(z,h))%3*3**j for j,h in enumerate(rows))
                        check("address",[y,z],want,buffers={2:meta,3:table})
            print(json.dumps({"shader":kind,"source_sha256":sha(src),"binary_sha256":sha(spv),
                 "compiler":"installed (source association not authenticated)" if args.spv_dir else call(["glslc","--version"]).strip(),
                 "build_key":None if args.spv_dir else receipt["key"],
                 "scalar_comparisons":count,"abi":"PASS","physical_execution":False}),flush=True)
if __name__=="__main__":main()
