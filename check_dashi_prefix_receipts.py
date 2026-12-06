"""Host-only test of generation-bound prefix transactions and recorded commands."""
from gpu_dashi_prefix_receipts import Prefix,PrefixTransaction,shader_effects
from gpu_dashi_resident_generation import ResidentGeneration
from check_dashi_resident_lease_model import load
from types import SimpleNamespace as S

def main():
    positive=negative=0
    def passed(ok):
        nonlocal positive
        assert ok
        positive+=1
    def refuse(fn):
        nonlocal negative
        try:fn()
        except (ValueError,RuntimeError):negative+=1;return
        raise AssertionError("expected refusal")
    g=ResidentGeneration();owner=g.admit();fine=Prefix(g,owner,32)
    target=Prefix(g,g.admit(),48);parent=Prefix(g,g.admit(),16)
    def tx(*effects):return PrefixTransaction(g,effects)
    refuse(lambda:tx((fine,"read",0,1)))
    pending=tx((fine,"replace",0,20))
    passed((fine.words,fine.version)==(0,0));pending.commit()
    passed((fine.words,fine.version)==(20,1))
    refuse(pending.commit)
    tx((parent,"replace",0,6)).commit()
    # Exact same shared allocation objects for imported bindings.
    ops=[S(kind="refine_field_project"),S(kind="refine_finish")]
    scratch=Prefix(g,g.admit(),16)
    e=shader_effects(ops,[(0,1,-1),(1,0,-1)],
        [("refine_field_project",((0,20),(1,8))),("refine_finish",((0,8),(1,12),(3,6)))],
        [fine,scratch],{(0,0):fine,(1,1):target,(1,3):parent})
    pending=PrefixTransaction(g,e)
    passed(target.words==0 and scratch.words==0);pending.commit()
    passed(target.words==12 and scratch.words==8 and fine.version==1 and parent.version==1)
    refuse(lambda:tx((target,"read",0,13)))
    refuse(lambda:tx((target,"extend",13,48)))
    tx((target,"extend",12,48),(target,"preserve",0,48),(fine,"preserve",0,20)).commit()
    passed(target.words==48 and target.version==2 and fine.version==2)
    tx((target,"replace",0,12)).commit()
    passed(target.words==12)
    refuse(lambda:tx((target,"read",0,48)))
    stale=tx((target,"read",0,12),(fine,"replace",0,10))
    tx((target,"replace",0,12)).commit()
    refuse(stale.commit);passed(fine.words==20)
    foreign=ResidentGeneration();f=Prefix(foreign,foreign.admit(),4)
    refuse(lambda:tx((f,"replace",0,1)))
    dead=g.admit();p=Prefix(g,dead,4);g.release(dead)
    refuse(lambda:tx((p,"replace",0,1)))
    refuse(lambda:tx((target,"replace",1,2)))
    refuse(lambda:tx((target,"replace",0,49)))
    refuse(lambda:tx((target,"unknown",0,1)))
    # Actual extracted resident methods with synthetic Vulkan success/failure.
    cls,vk=load()
    def make(gen):
        o=cls();o.h=S(queue=object(),resident_generation=gen,validate_owner=gen.available)
        o._generation_receipt=gen.admit();o._device_owners=[];o._device_user=None;o._leased_owners=[]
        o._pending=o._poisoned=o._closed=o._batch=False;o.d=o.fence=object()
        o._prefix_transaction=None;o._prefix_commands={}
        return o
    gen=ResidentGeneration();r=make(gen);b=Prefix(gen,r._generation_receipt,16)
    r._prefix_commands[1]=((b,"replace",0,8),)
    r._prefix_commands[2]=((b,"read",0,8),)
    refuse(lambda:r._enqueue([2]));passed(not r._pending and not r._poisoned)
    refuse(lambda:r._enqueue([3]))
    r._enqueue([1,2]);passed(b.words==0 and b.version==0)
    r._retire();passed(b.words==8 and b.version==1)
    for method in ("vkResetFences","vkQueueSubmit","vkWaitForFences"):
        original=getattr(vk,method)
        for raises in (False,True):
            gen=ResidentGeneration();r=make(gen);b=Prefix(gen,r._generation_receipt,16)
            r._prefix_commands[1]=((b,"replace",0,8),)
            def fail(*a):
                if raises:raise RuntimeError("synthetic driver failure")
                return 2
            setattr(vk,method,fail)
            if method=="vkWaitForFences":
                r._enqueue([1]);refuse(r._retire)
            else:refuse(lambda:r._enqueue([1]))
            passed(b.words==0 and b.version==0 and r._pending and r._poisoned)
            refuse(gen.available)
            setattr(vk,method,original)
    print(dict(positive=positive,refusals=negative))
if __name__=="__main__":main()
