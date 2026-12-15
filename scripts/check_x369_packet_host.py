"""Device-free selected-port packet checks, plus optional native CLI packet."""
from copy import deepcopy
import json
from pathlib import Path
import sys
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from gpu_dashi_x369_packet import validate_packet

def fixture(width):
    w=(width+31)//32
    x=[[0xffffffff,0xffffffff] for _ in range(w)]
    x[-1]=[(1<<min(32,width-32*(w-1)))-1]*2
    return dict(schema='x369.dispatch.v1',descriptors=[[0,3,2,0],[3,1,0,0]]*2,
        gates=[[0,0,0,0,0,0],[6,0,0,0,0,1],[2,0,1,0,0,2],[0,2,0,0,0,0]],
        gather=list(reversed(range(width))),literals=[],history=[[0,0] for _ in range(2*w)],
        steps=[dict(input=x,decision=[0,0,1,1,-1],push=[width,w,2,2])])

def run():
    good=bad=0
    for width in (1,31,32,33,65,384,2048):
        p=fixture(width);bank,h,s=validate_packet(p)
        assert bank[0].shape==(4,4) and bank[1].shape==(4,6) and bank[2].size==width
        assert h.shape==(2*((width+31)//32),2) and s[0][0].dtype==np.uint32
        good+=1
        mutations=[(('descriptors',0,1),100000), (('descriptors',0,2),31),
            (('gates',1,1),7),(('gates',1,5),0),(('gates',1,2),width),
            (('gather',0),width),(('gates',3,1),3),(('gates',0,0),8),
            (('gates',0,0),7),(('steps',0,'decision',2),0),
            (('steps',0,'decision',3),0),(('steps',0,'decision',1),2),
            (('history',0,1),1),(('steps',0,'push',1),0)]
        for path,value in mutations:
            q=deepcopy(p);a=q
            for k in path[:-1]:a=a[k]
            a[path[-1]]=value
            try:validate_packet(q)
            except ValueError:bad+=1
            else:raise AssertionError(path)
    print('host packet valid',good,'malformed refused',bad,'no device')
    if len(sys.argv)>1:
        p=json.loads(Path(sys.argv[1]).read_text());validate_packet(p)
        assert p['descriptors'][0]==p['descriptors'][2]
        print('actual Rust dispatch packet accepted; no device')
if __name__=='__main__':run()
