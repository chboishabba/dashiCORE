"""Native functional gate: actual binary, checkpoint resume, heldout, generation.
A tiny finite control, NOT language corpus quality or physical device acceptance.
"""
import json
from itertools import product
from pathlib import Path
import subprocess
import sys
import tempfile
T=(-1,0,1)
def bal(x):return (x+1)%3-1
def oracle(rows):
    losses=[]
    for a,b,c,d,r,e,f in product(T,repeat=7):
        if not r:continue
        loss=0
        for row in rows:
            h=0
            for x,y in zip(row,row[1:]):
                x=x-1;y=y-1
                v=bal(a+b*r*x)
                h=bal(r*bal(c*r*h+d*v))
                z=bal(e+f*h)
                loss+=z!=y
        losses.append(loss)
    return min(losses),losses.count(min(losses))
def run(binary):
    identity="1"*64
    limits=["4000000","200000000","16"]
    rows=[[0,1],[0,2],[1,2],[2,1]]
    expected,count=oracle(rows)
    with tempfile.TemporaryDirectory() as t:
        d=Path(t);tokens=d/"train.tokens"
        tokens.write_text("X369TOKENS1 3 4\n"+"".join("2 "+" ".join(map(str,row))+"\n" for row in rows))
        def call(*args):
            q=subprocess.run([str(binary),*map(str,args)],capture_output=True,text=True,timeout=25,check=True)
            return [json.loads(s) for s in q.stdout.splitlines()]
        full=call("train",tokens,identity,d/"full",4,*limits,"-")
        first=call("train",tokens,identity,d/"first",2,*limits,"-")
        resume=d/"first"/first[-1]["checkpoint"]
        rest=call("train",tokens,identity,d/"rest",2,*limits,resume)
        final=d/"full"/full[-1]["checkpoint"];resumed=d/"rest"/rest[-1]["checkpoint"]
        assert final.read_bytes()==resumed.read_bytes(),"resume changed retained evidence"
        assert full[-1]["trit_loss"]==rest[-1]["trit_loss"]==expected
        ev=call("eval",tokens,identity,final,2,*limits)[0]
        assert ev["tokens"]==4 and ev["trit_loss"]==expected and ev["invalid"]==0
        held=d/"heldout.tokens";held.write_text("X369TOKENS1 3 1\n3 2 0 1\n")
        h=call("eval",held,identity,final,2,*limits)[0]
        assert h["tokens"]==2
        before=final.read_bytes()
        g=call("generate",identity,3,final,5,*limits,0)[0]
        assert len(g["generated"])==5 and not g["invalid_readout_stop"]
        assert all(0<=i<3 for i in g["generated"])
        assert final.read_bytes()==before
        audit=call("audit",tokens,held,identity,final,*limits)[0]
        assert audit["training_windows"]==4 and audit["training_transitions"]==4
        assert audit["evaluation"]["tokens"]==2 and audit["unseen_windows"]["tokens"]==2
        assert audit["evaluation"]["native_exact"]==h["exact"]
        assert audit["train"]["repair_exact"]>=audit["train"]["native_exact"]
        assert final.read_bytes()==before

        q=subprocess.run([str(binary),"eval",str(tokens),"2"*64,str(final),"2",*limits],
            capture_output=True,timeout=10)
        assert q.returncode!=0,"wrong training identity accepted"
        print("native train/resume/eval/generate",expected,"oracle optimum models",count)

def parallel(binary):
    identity="3"*64;limits=["4000000","200000000","16"]
    def row(sign,target):
        # Same lexical input. Only the first independent support axis
        # changes. Other axes explicitly missing; no semantic authority.
        axis=[sign,1,int(sign==1),int(sign==-1),1]
        return " ".join(map(str,[1,0,target,*axis,*([0]*60)]))+"\n"
    with tempfile.TemporaryDirectory() as t:
        d=Path(t);data=d/"parallel.tokens";header="X369PARALLEL1 2 66 2\n"
        data.write_text(header+row(-1,0)+row(1,1))
        def call(*args):
            q=subprocess.run([str(binary),*map(str,args)],capture_output=True,text=True,timeout=25,check=True)
            return [json.loads(s) for s in q.stdout.splitlines()]
        full=call("parallel-train",data,identity,d/"full",2,*limits,"-")
        first=call("parallel-train",data,identity,d/"first",1,*limits,"-")
        resume=d/"first"/first[-1]["checkpoint"]
        rest=call("parallel-train",data,identity,d/"rest",1,*limits,resume)
        final=d/"full"/full[-1]["checkpoint"]
        assert final.read_bytes()==(d/"rest"/rest[-1]["checkpoint"]).read_bytes()
        assert full[-1]["trit_loss"]==0
        assert full[-1]["computational_width"]==66 and full[-1]["demanded_trace"]<20
        e=call("parallel-eval",data,identity,final,0,*limits)[0]
        assert e["tokens"]==2 and e["exact"]==2 and e["invalid"]==0
        swapped=d/"swapped.tokens";swapped.write_text(header+row(1,0)+row(-1,1))
        e=call("parallel-eval",swapped,identity,final,0,*limits)[0]
        assert e["exact"]==0,"independent support intervention did not distinguish input"
        wrong=d/"wrong.tokens";wrong.write_text("X369PARALLEL1 2 67 2\n"+row(-1,0)+row(1,1))
        q=subprocess.run([str(binary),"parallel-eval",str(wrong),identity,str(final),"0",*limits],
            capture_output=True,timeout=10)
        assert q.returncode!=0,"wrong computational width checkpoint admitted"
        # V2 retains the same one-step contextual learning capability,
        # but is not allowed to restore an identically shaped V1 bank.
        moved=d/"transported.tokens"
        moved.write_text("X369PARALLEL2 2 66 2\n"+row(-1,0)+row(1,1))
        q=subprocess.run([str(binary),"parallel-eval",str(moved),identity,str(final),"0",*limits],
            capture_output=True,timeout=10)
        assert q.returncode!=0,"wrong history topology checkpoint admitted"
        tr=call("parallel-train",moved,identity,d/"transported",2,*limits,"-")
        m=d/"transported"/tr[-1]["checkpoint"]
        e=call("parallel-eval",moved,identity,m,0,*limits)[0]
        assert e["exact"]==2 and e["invalid"]==0
        print("parallel field training / resume / intervention / width identity PASS")
def transported_two_step(binary):
    # Original 2048-vocabulary, 384-wide, two-transition ablated panel.
    # Both input addresses have every radix digit nonzero. This exercises
    # the maximal lexical support rather than the earlier scalar control.
    identity="4"*64;limits=["10000000","1000000000","24"]
    with tempfile.TemporaryDirectory() as t:
        d=Path(t);data=d/"wide.tokens"
        row=[2,0,2,*([0]*65),2,0,*([0]*65)]
        data.write_text("X369PARALLEL2 2048 384 1\n"+" ".join(map(str,row))+"\n")
        def call(*args):
            q=subprocess.run([str(binary),*map(str,args)],capture_output=True,text=True,timeout=45,check=True)
            return [json.loads(s) for s in q.stdout.splitlines()]
        s=call("parallel-train",data,identity,d/"run",1,*limits,"-")[0]
        assert s["windows"]==1 and s["trit_loss"]==0
        assert s["computational_width"]==384 and s["charged_cells"]<=10000000
        assert s["peak_scope"]<=10
        m=d/"run"/s["checkpoint"]
        e=call("parallel-eval",data,identity,m,0,*limits)[0]
        assert e["tokens"]==2 and e["exact"]==2 and e["invalid"]==0
        print("wide two-step transported all-missing credit PASS",s)
def sealed_discovery_verification(binary):
    import struct
    with tempfile.TemporaryDirectory() as t:
        d=Path(t);expected=d/"expected.u32";actual=d/"actual.u32"
        # Cover multiple reader chunks and a nonlinear decision suffix.
        scores=[(i,i%17,i%29) for i in range(8192)]
        table=b"".join(struct.pack("<III",*r) for r in [(0x58334450,len(scores),1),*scores,(7,5,2)])
        expected.write_bytes(table);actual.write_bytes(table)
        cmd=[str(binary),"history-discovery-verify-seal",str(expected),str(actual)]
        q=subprocess.run(cmd,capture_output=True,text=True,timeout=10,check=True)
        assert json.loads(q.stdout)==dict(schema="x369.sealed-device-table.v1",bytes=len(table),full_score_parity=True)
        for offset in (0,12,65535,len(table)-1):
            corrupt=bytearray(table);corrupt[offset]^=1;actual.write_bytes(corrupt)
            assert subprocess.run(cmd,capture_output=True,timeout=10).returncode!=0
        for corrupt in (b"",table[:-1],table+b"\x00"*12):
            actual.write_bytes(corrupt)
            assert subprocess.run(cmd,capture_output=True,timeout=10).returncode!=0
        # Compact semantic certificate rejects any changed terminal
        # decision without copying the ordinary score carrier back to host.
        actual_decisions=d/"actual-decisions.u32"
        actual_decisions.write_bytes(table[-12:])
        compact=[str(binary),"history-discovery-verify-decisions",str(expected),str(actual_decisions)]
        q=subprocess.run(compact,capture_output=True,text=True,timeout=10,check=True)
        assert json.loads(q.stdout)==dict(schema="x369.sealed-device-decisions.v1",
            decision_rows=1,bytes=12,terminal_decision_parity=True)
        corrupt=bytearray(table[-12:]);corrupt[4]^=1;actual_decisions.write_bytes(corrupt)
        assert subprocess.run(compact,capture_output=True,timeout=10).returncode!=0
        for bad in (b"",table[-12:]+b"\0"*12):
            actual_decisions.write_bytes(bad)
            assert subprocess.run(compact,capture_output=True,timeout=10).returncode!=0
        print("sealed device transcript: exact table, seven full-table + three terminal-decision controls PASS")
if __name__=="__main__":
    binary=Path(sys.argv[1]).resolve();run(binary);parallel(binary);transported_two_step(binary);sealed_discovery_verification(binary)
