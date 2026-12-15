"""Host-only differential for actual batched credit packet and checkpoint.
Vectorized independent direct F/T reference. No Vulkan handles or fake
device acceptance. GPU readback parity is required by supervised runner.
"""
import json
from pathlib import Path
import subprocess
import shutil
import sys
import tempfile
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from gpu_dashi_x369_packet import validate_credit_packet

def table(p):
    # Independent direct oriented F/T recurrence; no reduced formula.
    n=39366;q=np.arange(n,dtype=np.int32)
    r=np.where(q<19683,-1,1);q=q%19683
    coeff=[]
    for _ in range(9):
        coeff.append(q%3-1);q=q//3
    a,b,t,u,A,B,U,e,f=coeff
    bal=lambda v:(v+1)%3-1
    result=[]
    for i in range(p["digits"]):
        hist=p["counts"][i*36:(i+1)*36]
        loss=np.zeros(n,dtype=np.uint32)
        for x in range(3):
            h=bal(r*bal(u*bal(a+b*r*(x-1))))
            H=bal(r*bal(U*bal(A+B*r*(x-1))))
            y=bal(e+f*h)
            for k in range(3):
                loss+=(y!=k-1).astype(np.uint32)*hist[3*x+k]
            for z in range(3):
                h2=bal(r*bal(t*r*H+u*bal(a+b*r*(z-1))))
                y2=bal(e+f*h2)
                for k in range(3):
                    loss+=(y2!=k-1).astype(np.uint32)*hist[9+9*x+3*z+k]
        result.append(loss)
    return np.stack(result).astype("<u4")

def quotient(p):
    # Enumerate every ORIGINAL member independently. The observable
    # map is many-to-one and both route signs must cover all classes.
    n=39366;q=np.arange(n,dtype=np.int32)
    r=np.where(q<19683,-1,1);q=q%19683
    coeff=[]
    for _ in range(9):
        coeff.append(q%3-1);q=q//3
    a,b,t,u,A,B,U,e,f=coeff
    bal=lambda v:(v+1)%3-1
    E=bal(e+f*r*u*a);V=bal(f*u*b);J=bal(E+f*t*r*U*A);K=bal(f*t*U*B)
    classes=(E+1)+3*(V+1)+9*(J+1)+27*(K+1)
    for s in (0,19683):
        assert set(classes[s:s+19683])==set(range(81))
    result=np.zeros((p["digits"],81),dtype="<u4")
    for i in range(p["digits"]):
        hist=p["counts"][i*36:(i+1)*36]
        for j in range(81):
            q=j;v=[]
            for _ in range(4):v.append(q%3-1);q//=3
            e,vv,k,kk=v
            hits=sum(hist[3*x+int(bal(e+vv*(x-1)))+1] for x in range(3))
            hits+=sum(hist[9+9*x+3*z+int(bal(k+kk*(x-1)+vv*(z-1)))+1]
                      for x in range(3) for z in range(3))
            result[i,j]=p["transitions"]-hits
    assert np.array_equal(result[:,classes],table(p))
    return result

def future_quotient(p):
    # Evaluate the original selected ports and all original members
    # independently; compare the compact geometric address decoder.
    n=39366;q=np.arange(n,dtype=np.int32)
    r=np.where(q<19683,-1,1);q=q%19683
    coeff=[]
    for _ in range(9):
        coeff.append(q%3-1);q=q//3
    a,b,t,u,A,B,U,e,f=coeff
    bal=lambda v:(v+1)%3-1
    H=bal(r*u*a);G=bal(u*b)
    E=bal(e+f*H);V=bal(f*G);J=bal(E+f*t*r*U*A);K=bal(f*t*U*B)
    base=E+1+3*(J+1)+9*(K+1)+27*(H+1)
    classes=np.where(G==0,base,np.where(V!=0,81+81*((G+1)//2*2+(V+1)//2)+base,
        405+9*((G+1)//2)+E+1+3*(H+1)))
    assert set(classes)==set(range(423))
    assert np.array_equal(np.bincount(classes[:19683],minlength=423),
                          np.bincount(classes[19683:],minlength=423))
    def decode(q):
        if q>=405:
            q-=405;e=q%3-1
            return e,0,e,0,q//3%3-1,2*(q//9)-1
        v=g=0
        if q>=81:
            q-=81;k=q//81;q%=81
            v=2*(k%2)-1;g=2*(k//2)-1
        return q%3-1,v,q//3%3-1,q//9%3-1,q//27-1,g
    chart=np.array([decode(i) for i in range(423)])
    assert np.array_equal(chart[classes],np.stack([E,V,J,K,H,G],axis=1))
    E1,V1,J1,K1,H1,G1=chart.T
    result=np.zeros((p["digits"],423),dtype="<u4")
    original=table(p)
    for i in range(p["digits"]):
        hist=p["counts"][36*i:36*(i+1)]
        for x in range(3):
            h=bal(r*bal(u*bal(a+b*r*(x-1))))
            first=bal(E1+V1*(x-1))
            future=bal(H1+G1*(x-1))
            for z in range(3):
                result[i]+=(first!=z-1).astype(np.uint32)*hist[3*x+z]
                for y in range(3):
                    mass=hist[9+9*x+3*z+y]
                    result[i]+=((bal(J1+K1*(x-1)+V1*(z-1))!=y-1).astype(np.uint32)+
                                (future!=z-1).astype(np.uint32))*mass
                    original[i]+=(h!=z-1).astype(np.uint32)*mass
    assert np.array_equal(result[:,classes],original)
    return result

def main(binary,artifact_dir):
    identity="9"*64;limits=["10000000","1000000000","24"]
    def call(*args):
        q=subprocess.run([str(binary),*map(str,args)],capture_output=True,text=True,check=True,timeout=45)
        return [json.loads(s) for s in q.stdout.splitlines()]
    with tempfile.TemporaryDirectory() as tmp:
        d=Path(tmp);src=d/"source.tokens"
        row=lambda tokens:" ".join(map(str,[len(tokens)-1,*[v for x,y in zip(tokens,tokens[1:]) for v in [x,y,*([0]*65)]]]))
        src.write_text("X369PARALLEL2 2048 384 2\n"+row([0,2,0])+"\n"+row([2047,1024])+"\n")
        p=call("parallel-credit-plan",src,2)[0]
        validate_credit_packet(p)
        assert p["digits"]==7 and p["windows"]==2 and p["transitions"]==3
        bad=dict(p,counts=p["counts"][:]);bad["counts"][0]+=1
        try:validate_credit_packet(bad)
        except ValueError:pass
        else:raise AssertionError("bad histogram accepted")
        losses=quotient(p)
        f=d/"reference.u32";f.write_bytes(losses.tobytes())
        z=call("parallel-credit-commit",src,identity,2,f,d/"batch",*limits)[0]
        assert z["tokens"]==3 and z["verified_gpu_rows"]==7*81 and z["represented_member_rows"]==7*39366 and z["windows"]==2
        # Exercise the real disjoint-range CLI, not just the additive identity.
        p0=call("parallel-credit-range-plan",src,0,1)[0]
        p1=call("parallel-credit-range-plan",src,1,2)[0]
        validate_credit_packet(p0);validate_credit_packet(p1)
        assert p0["windows"]==p1["windows"]==1
        d0=d/"delta0.u32";d1=d/"delta1.u32";c0=d/"cumulative0.u32";c1=d/"cumulative1.u32"
        d0.write_bytes(quotient(p0).tobytes());d1.write_bytes(quotient(p1).tobytes())
        call("parallel-credit-merge-range",src,0,1,"-",d0,c0)
        call("parallel-credit-merge-range",src,1,2,c0,d1,c1)
        assert c1.read_bytes()==f.read_bytes()
        merged=call("parallel-credit-commit",src,identity,2,c1,d/"merged",*limits)[0]
        assert merged["trit_loss"]==z["trit_loss"] and merged["tokens"]==z["tokens"]
        broken=bytearray(d1.read_bytes());broken[0]^=1;d1.write_bytes(broken)
        rejected=subprocess.run([str(binary),"parallel-credit-merge-range",str(src),"1","2",str(c0),
            str(d1),str(d/"rejected.u32")],capture_output=True,timeout=45)
        assert rejected.returncode!=0 and not (d/"rejected.u32").exists()
        cp=d/"batch"/z["checkpoint"]
        call("parallel-generation-plan",src,identity,cp,16,artifact_dir,*limits,0,2)
        shutil.copyfile(src,artifact_dir/"block-source.tokens")
        shutil.copyfile(cp,artifact_dir/"block-model.x369")
        e=call("parallel-eval",src,identity,cp,0,*limits)[0]
        assert e["trit_loss"]==z["trit_loss"]
        # The same preflight stage now checks the future objective end to end.
        fp=call("parallel-future-credit-plan",src,2)[0]
        assert fp["schema"]=="x369.credit-future.v1"
        _,_,steps=validate_credit_packet(fp);assert steps[0][2][1]==423
        future=future_quotient(fp);ff=d/"future.u32";ff.write_bytes(future.tobytes())
        fz=call("parallel-future-credit-commit",src,identity,2,ff,d/"future",*limits)[0]
        assert fz["future_targets"]==7 and fz["combined_loss"]==fz["trit_loss"]+fz["future_misses"]
        fcp=d/"future"/fz["checkpoint"]
        # Compact checkpoint retains the whole class cost function, not
        # only one optimum. Parse exact source histogram and GPU loss rows.
        head,extent,hist,credit=fcp.read_text().splitlines()
        assert head.startswith("X369MODEL2 ") and extent=="2 3"
        assert list(map(int,hist.split()))==fp["counts"]
        assert list(map(int,credit.split()))==future.flatten().tolist()
        assert fcp.stat().st_size<65536
        call("parallel-future-generation-plan",src,identity,fcp,16,d/"future-gen",*limits,0,2)
        corrupt=d/"corrupt-compact.x369"
        broken=credit.split();broken[0]=str(int(broken[0])^1)
        corrupt.write_text("\n".join([head,extent,hist," ".join(broken)])+"\n")
        refusal=subprocess.run([str(binary),"parallel-future-credit-eval",str(src),identity,
            str(corrupt),*limits],capture_output=True,timeout=45)
        assert refusal.returncode!=0
        # Recompute a fully consistent checkpoint on a different prefix.
        # Generation against the original source must refuse even when
        # the altered histogram and its complete loss table agree.
        alt=d/"alt.tokens"
        alt.write_text("X369PARALLEL2 2048 384 2\n"+row([1,2,0])+"\n"+row([2047,1024])+"\n")
        ap=call("parallel-future-credit-plan",alt,2)[0]
        af=d/"alt.u32";af.write_bytes(future_quotient(ap).tobytes())
        az=call("parallel-future-credit-commit",alt,identity,2,af,d/"alt",*limits)[0]
        bad_gen=subprocess.run([str(binary),"parallel-future-generation-plan",str(src),identity,
            str(d/"alt"/az["checkpoint"]),"16",str(d/"bad-gen"),*limits,"0","2"],capture_output=True,timeout=45)
        assert bad_gen.returncode!=0 and not (d/"bad-gen").exists()
        ev=call("parallel-future-credit-eval",src,identity,fcp,*limits)[0]
        assert ev["combined_loss"]==fz["combined_loss"]
        control=call("parallel-token-future-eval",src,identity,cp,*limits)[0]
        assert fz["combined_loss"]<=control["combined_loss"]
        wrong=subprocess.run([str(binary),"parallel-eval",str(src),identity,str(fcp),"0",*limits],
                             capture_output=True,timeout=45)
        assert wrong.returncode!=0
        for i in range(2):
            pp=call("parallel-future-credit-range-plan",src,i,i+1)[0]
            table_path=d/f"future-delta{i}.u32";table_path.write_bytes(future_quotient(pp).tobytes())
            dest=d/f"future-range{i}.u32"
            call("parallel-future-credit-merge-range",src,i,i+1,
                 "-" if i==0 else d/"future-range0.u32",table_path,dest)
        assert (d/"future-range1.u32").read_bytes()==ff.read_bytes()
        # Resident future table is independently verified, not rewritten
        # by the native host merger. Test each boundary with the exact
        # cumulative table from the independent reference.
        for i in range(2):
            current=d/f"future-range{i}.u32"
            prior="-" if i==0 else d/"future-range0.u32"
            resident_receipt=call("parallel-future-credit-verify-resident-range",src,i,i+1,prior,current)[0]
            assert resident_receipt["device_cumulative_parity"] is True and resident_receipt["verified_gpu_rows"]==7*423
        changed=d/"resident-corrupt.u32"
        bad=future.copy();bad[0,0]^=np.uint32(1);changed.write_bytes(bad.tobytes())
        refused=subprocess.run([str(binary),"parallel-future-credit-verify-resident-range",str(src),"1","2",
            str(d/"future-range0.u32"),str(changed)],capture_output=True,timeout=45)
        assert refused.returncode!=0

        bad_future=future.copy();bad_future[0,0]^=np.uint32(1)
        bad_file=d/"bad-future.u32";bad_file.write_bytes(bad_future.tobytes())
        bad=subprocess.run([str(binary),"parallel-future-credit-commit",str(src),identity,"2",
                            str(bad_file),str(d/"bad-future"),*limits],capture_output=True,timeout=45)
        assert bad.returncode!=0 and not (d/"bad-future").exists()
        bad_source=d/"bad-seam.tokens"
        # Explicit causal seam mutation, independent of string matching.
        parts=row([0,2,0]).split();parts[68]="3"
        bad_source.write_text("X369PARALLEL2 2048 384 1\n"+" ".join(parts)+"\n")
        seam=subprocess.run([str(binary),"parallel-future-credit-plan",str(bad_source),"1"],
                            capture_output=True,timeout=45)
        assert seam.returncode!=0
        print("future joint fibre, cumulative ranges, original replay, matched control and seam refusal PASS")
        # Ordinary source projection remains the correctness reference.
        original=call("parallel-train",src,identity,d/"original",2,*limits,"-")
        assert original[-1]["trit_loss"]==z["trit_loss"]
        losses[0,0]^=np.uint32(1);f.write_bytes(losses.tobytes())
        q=subprocess.run([str(binary),"parallel-credit-commit",str(src),identity,"2",str(f),
            str(d/"refused"),*limits],capture_output=True,timeout=45)
        assert q.returncode!=0 and not (d/"refused").exists()
        print("384-wide cumulative consumer table, original training optimum, corrupt-row refusal PASS")
if __name__=="__main__":main(Path(sys.argv[1]).resolve(),Path(sys.argv[2]).resolve())
