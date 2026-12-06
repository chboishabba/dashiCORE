"""Host-only route/initialization controls using the committed span referee."""
from types import SimpleNamespace as Op
import numpy as np
from gpu_dashi_producer_admission import check_flow
from gpu_dashi_raw_device_owner import RawDeviceOwners,raw_device_address

def op(kind,n,params,table=(0,),phase=None):
    return Op(kind=kind,n=n,params=params,table=np.asarray(table,dtype=np.uint32),
              phase=None if phase is None else np.asarray(phase,dtype=np.uint32))

def main():
    passed=refusals=0
    def check(ops,routes,initial,final,n,imports=None,w=1):
        nonlocal passed
        out=check_flow(ops,routes,initial,final,n,w,w==1,imports)
        passed+=1
        return out
    def refuse(fn):
        nonlocal refusals
        try:fn()
        except (ValueError,RuntimeError):refusals+=1;return
        raise AssertionError("expected refusal")
    # Hierarchical carry: summary ping-pongs independently of full columns.
    for cols in (3,63,255,256,257,513,1025):
        B=(cols+255)//256
        ops=[op("carry_block_status",4*cols,(cols,0,0,0))]
        routes=[(0,1,2)]
        s=1;summary=2
        while s<B:
            ops.append(op("carry_summary_status",4*B,(B,s,0,0)))
            routes.append((summary,5-summary,-1));summary=5-summary;s*=2
        ops.append(op("carry_emit_blocks_status",cols+1,(cols,B,0,0)))
        routes.append((1,0,summary))
        check(ops,routes,{0:4*cols},0,cols+1)
        refuse(lambda:check_flow(ops,routes,{0:4*cols-1},0,cols+1,1,True))
        bad=routes.copy();bad[-1]=(1,0,4)
        refuse(lambda:check_flow(ops,bad,{0:4*cols},0,cols+1,1,True))
    # Capacity of the reused ping-pong allocation is larger than the
    # producer's actual prefix. The old larger prefix must not survive.
    ops=[op("extension_join",8,(8,2,17,0)),
         op("extension_join",4,(4,2,17,0)),
         op("extension_join",3,(3,2,17,0))]
    refuse(lambda:check_flow(ops,[(0,1,-1),(1,0,-1),(0,1,-1)],{0:16},1,3,1,True))
    check(ops[:2],[(0,1,-1),(1,0,-1)],{0:16},0,4)
    refuse(lambda:check_flow(ops[:2],[(0,1,-1),(1,0,-1)],{0:16},0,5,1,True))
    # Borrowed fine input and parent prefix, separate refined output.
    projection=op("refine_field_project",8,(4,6,65,2),[17,64,1,65,0,0,0,0,2,1,3])
    meta=[0,1,0,1,0,1]+[0,2,1,3,0xffffffff,0xffffffff]+[0,3,6]+[0,2,4,1,3,5]
    finish=op("refine_finish",6,(6,2,1,17),meta)
    imports={(0,0):("fine",390),(1,1):("target",6),(1,3):("parent",2)}
    _,state=check([projection,finish],[(0,1,-1),(1,0,-1)],{},"target",6,imports)
    assert state["target"]==6
    bad=dict(imports);bad[1,3]=("parent",1)
    refuse(lambda:check_flow([projection,finish],[(0,1,-1),(1,0,-1)],{},None,6,1,True,bad))
    # Sparse update consumes both old state and old fine words.
    edit=op("fibre_edit_both",27,(27,5,0,14))
    check([edit],[(0,1,-1)],{0:49},0,27,{(0,1):("fine",14)})
    refuse(lambda:check_flow([edit],[(0,1,-1)],{0:48},0,27,1,True,{(0,1):("fine",14)}))
    refuse(lambda:check_flow([edit],[(0,1,-1)],{0:49},0,27,1,True,{(0,1):("fine",13)}))
    # FP64 affine prefix; a valid index can still point beyond initialized data.
    gather=op("gather",3,(3,),[0,3,1])
    check([gather],[(0,1,-1)],{0:16},1,12,w=4)
    refuse(lambda:check_flow([gather],[(0,1,-1)],{0:12},1,12,4,False))
    # Raw device identity: no duplicate wrapper or unauthorized removal.
    r=RawDeviceOwners();a,b=object(),object()
    r.claim(123,a);r.validate(123,a);passed+=1
    refuse(lambda:r.claim(123,b));refuse(lambda:r.validate(123,b));refuse(lambda:r.destroyed(123,b))
    r.destroyed(123,a);r.claim(123,b);r.validate(123,b);passed+=1
    refuse(lambda:r.validate(123,a));refuse(lambda:r.claim(0,a))
    assert raw_device_address(None,123)==123
    print(dict(positive=passed,refusals=refusals))
if __name__=="__main__":main()
