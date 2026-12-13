"""Host-only independent block mask checker on actual learned checkpoint.
No device execution: the supervised path checks real masks after readback.
"""
import json
import copy
from itertools import product
from pathlib import Path
import subprocess
import sys
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from gpu_dashi_x369_packet import validate_block_packet,validate_repair_packet
from check_x369_device_repair_reference import emulate as repair_emulate
from check_x369_ranked_block_reference import setup

def oracle(p):
    validate_block_packet(p)
    d=p["digits"];data=p["data"];l=p["length"];m=[]
    for b in range(p["blocks"]):
        anchors=data[d+b*l:d+(b+1)*l]
        for i,q in enumerate(data[:d]):
            e,v,j,k=[q//(3**a)%3-1 for a in range(4)]
            mask=0
            for root in range(9):
                x=[root%3,root//3]
                for _ in range(l-2):
                    x.append((j+k*(x[-2]-1)+v*(x[-1]-1)+1)%3)
                if all(a==0 or (a-1)//(3**i)%3==z for a,z in zip(anchors,x)):
                    mask|=1<<root
            m.append(mask)
    return np.asarray(m,dtype="<u4")

def main(binary,art):
    limits=["10000000","1000000000","24"]
    src=art/"block-source.tokens";cp=art/"block-model.x369"
    anchors=art/"block-anchors.tokens";packet=art/"block-dispatch.json";table=art/"block-reference.u32"
    # Prefix, suffix, interior and entirely missing anchors.
    anchors.write_text("X369BLOCK1 4 5\n0 2 -1 -1 -1\n-1 -1 -1 -1 0\n-1 2 -1 0 -1\n-1 -1 -1 -1 -1\n")
    def call(mode,out,check=True):
        return subprocess.run([str(binary),mode,str(src),"9"*64,str(cp),str(anchors),str(out),*limits],
            check=check,capture_output=True,text=True,timeout=45)
    call("parallel-block-plan",packet)
    p=json.loads(packet.read_text());assert p["blocks"]==4 and p["length"]==5 and p["digits"]==7
    expected=oracle(p);table.write_bytes(expected.tobytes())
    result=json.loads(call("parallel-block-commit",table).stdout)
    assert result["completed_blocks"]+result["empty_blocks"]==4
    assert result["root_masks"]==expected.tolist()
    # Independent count and original first/mid/last rank references.
    # The actual native receiver currently publishes rank zero.
    assert result["distinct_fibres"]<=p["blocks"]
    for i,row in enumerate(result["sections"]):
        anchor_values=[a-1 if a else None for a in p["data"][7+i*5:7+(i+1)*5]]
        masks,count,initial,unrank,rank,reconstruct=setup(p["vocab"],p["data"][:7],anchor_values)
        n=count(0,initial)
        assert result["section_counts"][i]==n
        assert (row is None)==(n==0)
        if n:
            assert tuple(row)==reconstruct(unrank(0))
            for k in {0,n//2,n-1}:assert rank(unrank(k))==k
    # Packet must request one full 64-lane tile per digit, including tails.
    for blocks in (1,63,64,65,127,128,4096):
        z=dict(schema="x369.block-section.v1",vocab=2048,digits=7,blocks=blocks,length=3,
            data=[40]*7+[0]*(blocks*3))
        _,_,steps=validate_block_packet(z)
        assert steps[0][2]==(blocks,7,3,7*((blocks+63)//64))

    for i,row in enumerate(result["sections"]):
        if row is not None:
            assert len(row)==5 and all(0<=x<p["vocab"] for x in row)
            for j,x in enumerate(p["data"][7+i*5:7+(i+1)*5]):
                assert x==0 or row[j]==x-1
    # Reopen an actual completed original point, then retain it across
    # several monotone observations. No new model or teacher is created.
    for row in result["sections"]:
        if row is None:continue
        initial=art/"repair-initial.tokens";witness=art/"repair-witness.tokens"
        requests=art/"repair-requests.tokens"
        initial.write_text("X369BLOCK1 1 5\n-1 -1 -1 -1 -1\n")
        witness.write_text("X369BLOCK1 1 5\n"+" ".join(map(str,row))+"\n")
        requests.write_text("X369BLOCK1 2 5\n"+
            " ".join(map(str,[row[0],-1,-1,-1,-1]))+"\n"+
            " ".join(map(str,[row[0],-1,-1,-1,row[4]]))+"\n")
        q=subprocess.run([str(binary),"parallel-block-refine",str(src),"9"*64,str(cp),
            str(initial),str(witness),str(requests),*limits],capture_output=True,text=True,check=True,timeout=45)
        receipts=[json.loads(s) for s in q.stdout.splitlines()]
        assert len(receipts)==2 and all(z["status"]=="REPAIRED" and z["section"]==row and
            z["minimum_changes"]==0 and z["minimizing_sections"]==1 for z in receipts)
        sparse=art/"repair-sparse.tokens";plan=art/"repair-device-plan"
        sparse.write_text("X369REPAIR1 1 3\n0 "+str(row[0])+" 4 "+str(row[4])+" 2 "+str((row[2]+1)%2048)+"\n")
        subprocess.run([str(binary),"parallel-block-repair-plan",str(src),"9"*64,str(cp),
            str(initial),str(witness),str(sparse),str(plan),*limits],check=True,timeout=45)
        packet=json.loads((plan/"dispatch.json").read_text())
        repair_expected=json.loads((plan/"oracle.json").read_text())
        _,_,steps=validate_repair_packet(packet)
        assert steps[0][2]==(1,12,5,1)
        assert repair_expected["outputs"]==[repair_emulate(packet)]
        assert repair_expected["outputs"][0][0][:8]==[1,0,1,repair_expected["outputs"][0][0][3]]*2
        assert repair_expected["native_triples_checked"]>=9
        for mutate in ("root","duplicate","rounds"):
            bad=copy.deepcopy(packet)
            if mutate=="root":bad["data"][9]=9**7
            elif mutate=="duplicate":bad["data"][19]=bad["data"][17]
            else:bad["rounds"]=9
            try:validate_repair_packet(bad)
            except ValueError:pass
            else:raise AssertionError("invalid sparse repair packet accepted")
        break
    else:raise AssertionError("missing original completion fixture")
    expected[0]^=np.uint32(1);table.write_bytes(expected.tobytes())
    corrupt=call("parallel-block-commit",table,False)
    assert corrupt.returncode!=0 and "device root-mask parity" in corrupt.stderr
    # All 81 local laws, every root and every possible anchor at positions 0..4.
    for q in range(81):
        _,v,j,k=[q//3**i%3-1 for i in range(4)]
        # Exhaustive global assignments are independent of root traversal.
        valid=[x for x in product(range(3),repeat=5) if all(
            x[i+2]==(j+k*(x[i]-1)+v*(x[i+1]-1)+1)%3 for i in range(3))]
        assert len(valid)==9
        for pos in range(5):
            for a in range(1,4):
                row=[0]*5;row[pos]=a
                z=dict(schema="x369.block-section.v1",vocab=3,digits=1,blocks=1,length=5,data=[q,*row])
                expected=sum(1<<(x[0]+3*x[1]) for x in valid if x[pos]==a-1)
                assert int(oracle(z)[0])==expected
    print("native learned block root masks, vocabulary/anchor replay and corrupt mask refusal PASS")
if __name__=="__main__":main(Path(sys.argv[1]).resolve(),Path(sys.argv[2]).resolve())
