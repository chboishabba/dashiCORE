"""Compiled integer dispatch acceptance, not physical GPU acceptance."""
import hashlib,json,random,shutil,subprocess,tempfile
from pathlib import Path
from gpu_dashi_spirv_scalar import Module,MASK
from gpu_dashi_shader_build import build as build_shader
from check_dashi_spirv_geometry import call,lut,phase,masks

def word(x):return x&MASK

def main():
    for t in ("glslc","spirv-val","spirv-dis"):
        if shutil.which(t) is None:raise SystemExit("BLOCKED missing "+t)
    root=Path(__file__).resolve().parent/"gpu_shaders"
    rng=random.Random(369);cases=0
    with tempfile.TemporaryDirectory(prefix="dashi-dispatch-") as tmp:
        def load(kind,bindings,barrier):
            src=root/("dashi_fft_"+kind+".comp")
            spv=Path(tmp)/(kind+".spv")
            code,receipt=build_shader(kind,"u32");spv.write_bytes(code)
            m=Module(call(["spirv-dis","--raw-id",str(spv)]));m.abi(bindings,barrier)
            print(json.dumps({"shader":kind,"source_sha256":hashlib.sha256(src.read_bytes()).hexdigest(),
                "binary_sha256":hashlib.sha256(spv.read_bytes()).hexdigest(),"build_key":receipt["key"],"physical_execution":False}),flush=True)
            return m
        for kind in ("swar_phase_reduce","fibre_join"):
            m=load(kind,{0:2,1:2},kind=="swar_phase_reduce")
            for parts in (1,2,31,32,33,63,64,65,127,129):
                n=3
                raw=[[rng.randrange(-1000,1001),rng.randrange(-1000,1001)] for _ in range(n*parts)]
                want=[[word(sum(raw[i*parts+j][k] for j in range(parts))) for k in range(2)] for i in range(n)]
                got=m.dispatch({0:[[word(x) for x in v] for v in raw],1:[[0,0] for _ in range(n)]},
                    1,[n,parts,0,0],n if kind=="swar_phase_reduce" else 1)
                if got!=want:raise ValueError((kind,parts,got,want))
                cases+=1
        # Actual packed signed rank producer plus independent direct character sum.
        m=load("swar_phase",{0:1,1:2,2:4,3:1},True)
        table=lut()
        for blocks,k,chunk in ((1,1,1),(3,5,1),(129,5,65),(131,4,64),(257,5,65)):
            ranks=[rng.randrange(19683) for _ in range(blocks)]
            packed=[ranks[i]|((ranks[i+1] if i+1<blocks else 0)<<15) for i in range(0,blocks,2)]
            groups=(len(packed)+chunk-1)//chunk
            chars=[(j%9,(j*137+1)%59049) for j in range(k)]
            ct=[]
            for low,high in chars:
                ct.append([sum(1<<j for j in range(9) if phase(j,low)==q) for q in range(2)]+masks(high))
            want=[]
            for low,high in chars:
                for g in range(groups):
                    c=[0,0,0]
                    for i in range(2*g*chunk,min(blocks,2*(g+1)*chunk)):
                        for j in range(9):
                            c[(phase(j,low)+phase(i,high))%3]+=ranks[i]//3**j%3-1
                    want.append([word(c[0]-c[2]),word(c[1]-c[2])])
            got=m.dispatch({0:packed,1:[[0,0] for _ in want],2:ct,3:table},1,
                [blocks,k,chunk,groups],((k+3)//4)*groups,fuel=20000000)
            if got!=want:raise ValueError(("swar_phase",blocks,k,chunk,got,want))
            cases+=1
            # Feed the actual produced partials into the actual compiled receiver.
            # Separate dispatches; inter-dispatch Vulkan visibility is not modeled.
            # Reloading here also authenticates the exact receiver.
            reduce=load("swar_phase_reduce",{0:2,1:2},True)
            result=reduce.dispatch({0:got,1:[[0,0] for _ in range(k)]},1,[k,groups,0,0],k)
            full=[[word(sum(want[i*groups+j][a] for j in range(groups))) for a in range(2)] for i in range(k)]
            if result!=full:raise ValueError("producer/receiver composition")
            cases+=1
        # Canonical RREF chart: one pivot with arbitrary free row, plus
        # zero-pivot and zero-free boundaries. Direct oracle uses ternary digits.
        m=load("fibre_project",{0:1,1:2,2:1,3:1},True)
        for d,r,chunk in ((0,0,1),(2,0,4),(2,2,1),(3,1,2),(5,1,65),(5,2,7)):
            Q,S=3**r,3**(d-r);parts=(S+chunk-1)//chunk
            rows=[rng.randrange(S) for _ in range(r)]
            ranks=[rng.randrange(19683) for _ in range(Q*S)]
            packed=[ranks[i]|((ranks[i+1] if i+1<len(ranks) else 0)<<15) for i in range(0,len(ranks),2)]
            lows=[0,1,4,8]
            meta=[r,d-r,len(lows),0,chunk]+[3**j for j in range(r,d)]
            for j,h in enumerate(rows):meta.extend([3**j,*masks(h)])
            for low in lows:
                meta.extend(sum(1<<j for j in range(9) if phase(j,low)==q) for q in range(2))
            want=[]
            for low in lows:
                for y in range(Q):
                    for part in range(parts):
                        c=[0,0,0]
                        for z in range(part*chunk,min(S,(part+1)*chunk)):
                            addr=Q*z+sum(3**j*((y//3**j-phase(z,h))%3) for j,h in enumerate(rows))
                            rank=ranks[addr]
                            for j in range(9):c[phase(j,low)]+=rank//3**j%3-1
                        want.append([word(c[0]-c[2]),word(c[1]-c[2])])
            got=m.dispatch({0:packed,1:[[0,0] for _ in want],2:meta,3:table},1,
                [Q*S,Q,S,parts],Q*parts,fuel=20000000)
            if got!=want:raise ValueError(("fibre_project",d,r,chunk,got,want))
            cases+=1
    print(json.dumps({"dispatch_cases":cases,"status":"PASS","physical_execution":False}))
if __name__=="__main__":main()
