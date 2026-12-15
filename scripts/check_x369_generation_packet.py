"""Independent scalar program interpreter for the generated GPU packet.
Host-only; expected output never feeds the GPU packet.
"""
import copy
import json
from pathlib import Path
import sys
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from gpu_dashi_x369_packet import validate_generation_packet

def emulate(p):
    validate_generation_packet(p)
    w=p["width"];d=p["digits"];s=p["orientation"];words=(w+31)//32
    bal=lambda x:(x+1)%3-1
    def unpack(pairs):
        return np.asarray([0 if not pairs[i//32][0]&(1<<(i%32)) else
            1 if pairs[i//32][1]&(1<<(i%32)) else -1 for i in range(w)],dtype=np.int32)
    def pack(v):
        out=[[0,0] for _ in range(words)]
        for i,t in enumerate(v):
            if t:out[i//32][0]|=1<<(i%32)
            if t>0:out[i//32][1]|=1<<(i%32)
        return out
    def run(desc,inputs):
        start,count,out,chart=p["descriptors"][desc];regs={}
        for op,a,b,c,e,dst in p["gates"][start:start+count]:
            if op==0:v=bal(inputs[a]+1) if chart else inputs[a].copy()
            elif op==1:v=np.full(w,-1 if a==2 else a,dtype=np.int32)
            elif op==2:v=bal(regs[a]+regs[b])
            elif op==3:v=bal(regs[a]*regs[b])
            elif op==4:v=-regs[a]
            elif op==5:v=np.where(regs[a]<0,regs[b],np.where(regs[a]==0,regs[c],regs[e]))
            elif op==6:v=regs[a][p["gather"][b:b+w]]
            elif op==7:v=unpack(p["literals"][a:a+words])
            else:raise AssertionError("unknown op")
            regs[dst]=v
        return bal(regs[out]-1) if chart else regs[out].copy()
    h=unpack(p["history"]);zero=np.zeros(w,dtype=np.int32)
    def step(x,h):
        y=run(0,[s*x,s*h]);return s*run(1,[s*h,s*x,y])
    for x in p["prompt"][:-1]:h=step(unpack(x),h)
    x=unpack(p["prompt"][-1]);rows=[]
    for _ in range(p["steps"]):
        nh=step(x,h);r=run(2,[nh,zero])
        token=sum((int(r[i])+1)*3**i for i in range(d))
        if token>=p["vocab"]:
            rows.append([0,2]);break
        rows.append([token,1]);h=nh
        x=zero.copy();x[:d]=r[:d]
    rows.extend([[0,0] for _ in range(p["steps"]-len(rows))])
    return dict(outputs=[rows],histories=[pack(h)])

def main(path):
    p=json.loads((path/"dispatch.json").read_text())
    expected=json.loads((path/"oracle.json").read_text())
    assert emulate(p)==expected,"padded native program differs from original task oracle"
    bad=copy.deepcopy(p);bad["steps"]=65
    try:validate_generation_packet(bad)
    except ValueError:pass
    else:raise AssertionError("overlong generation packet accepted")
    # Explicit invalid code must retain the pre-step history, not the
    # calculated but uncommitted next history. Check both orientations.
    for sign in (-1,1):
        q=dict(schema="x369.generation.v1",width=72,digits=7,vocab=2048,steps=4,
            orientation=sign,descriptors=[[0,1,0,0],[1,1,0,0],[2,1,0,0],[3,1,0,0]],
            gates=[[0,0,0,0,0,0],[0,2,0,0,0,0],[1,1,0,0,0,0],[0,0,0,0,0,0]],
            gather=[],literals=[],history=[[0,0]]*3,prompt=[[[127,0],[0,0],[0,0]]])
        assert emulate(q)==dict(outputs=[[[0,2],[0,0],[0,0],[0,0]]],histories=[q["history"]])
        q["gates"][2][1]=0
        assert emulate(q)==dict(outputs=[[[1093,1]]*4],histories=[q["history"]])
    print("real restored checkpoint padded-program parity and exact invalid-code stop PASS")
if __name__=="__main__":main(Path(sys.argv[1]).resolve())
