"""Host-only tests of the actual resident submission/retirement methods.

Use AST to load only the original class methods: no Vulkan import/device,
no command execution, no duplicate production ownership semantics.
"""
import ast
from pathlib import Path
from types import SimpleNamespace
import time
from gpu_dashi_resident_generation import ResidentGeneration
from gpu_dashi_prefix_receipts import PrefixTransaction

def load():
    path=Path(__file__).resolve().parent/"gpu_dashi_fourier_resident.py"
    tree=ast.parse(path.read_text())
    cls=next(n for n in tree.body if isinstance(n,ast.ClassDef) and n.name=="ResidentFourier")
    names={"_mutable_owner_closure","_enqueue","_retire","close"}
    cls.body=[n for n in cls.body if isinstance(n,ast.FunctionDef) and n.name in names]
    assert {n.name for n in cls.body}==names
    vk=SimpleNamespace(VK_SUCCESS=0,VK_TRUE=1,VK_STRUCTURE_TYPE_SUBMIT_INFO=1,
        VkSubmitInfo=lambda **kw:kw,vkResetFences=lambda *a:0,
        vkQueueSubmit=lambda *a:0,vkWaitForFences=lambda *a:0)
    env={"time":time,"vk":vk,"PrefixTransaction":PrefixTransaction}
    exec(compile(ast.Module(body=[cls],type_ignores=[]),str(path),"exec"),env)
    return env["ResidentFourier"],vk

def refused(f):
    try:f()
    except RuntimeError:return
    raise AssertionError("expected refusal")

def main():
    cls,vk=load()
    def obj(*owners, generation=None):
        o=cls()
        o._device_owners=list(owners);o._device_user=None;o._leased_owners=[]
        o._prefix_commands={1:()};o._prefix_transaction=None
        o._pending=o._poisoned=o._closed=o._batch=o._borrowed=False
        gen=owners[0].h.resident_generation if owners else (generation or ResidentGeneration())
        o._cleanup=[];o._borrowers=0;o.d=o.fence=object();o.h=SimpleNamespace(queue=object(),resident_generation=gen,validate_owner=gen.available)
        o._generation_receipt=gen.admit()
        for owner in owners:owner._borrowers+=1
        return o
    base=obj();middle=obj(base);top=obj(middle,base);sibling=obj(base)
    top._enqueue([1])
    assert base._device_user is top and middle._device_user is top
    assert len(top._leased_owners)==2
    refused(lambda:base._enqueue([1]))
    refused(lambda:middle._enqueue([1]))
    refused(lambda:sibling._enqueue([1]))
    refused(base.close)
    top._retire()
    assert base._device_user is None and middle._device_user is None
    base._enqueue([1]);base._retire()
    sibling._enqueue([1]);sibling._retire()
    top.close();middle.close();sibling.close();base.close()
    for method in ("vkResetFences","vkQueueSubmit","vkWaitForFences"):
        original=getattr(vk,method)
        for raises in (False,True):
            base=obj();owner=obj(base);peer=obj(base)
            def fail(*a):
                if raises:raise RuntimeError("synthetic driver failure")
                return 2
            setattr(vk,method,fail)
            if method=="vkWaitForFences":
                owner._enqueue([1]);refused(owner._retire)
            else:refused(lambda:owner._enqueue([1]))
            assert owner._pending and owner._poisoned and base._device_user is owner
            refused(base.h.resident_generation.may_close)
            refused(lambda:obj(generation=base.h.resident_generation))
            refused(lambda:base._enqueue([1]))
            refused(lambda:peer._enqueue([1]))
            refused(base.close);refused(owner.close)
            setattr(vk,method,original)
    print("PASS transitive lease, successful reuse, six uncertain-retirement cases; host-only")
if __name__=="__main__":main()
