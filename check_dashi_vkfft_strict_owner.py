"""Host regression of actual strict comparator methods; no native execution."""
import ast
from pathlib import Path
from types import SimpleNamespace as S
from gpu_dashi_resident_generation import ResidentGeneration

def load():
    path=Path(__file__).with_name("gpu_vkfft_adapter.py")
    cls=next(n for n in ast.parse(path.read_text()).body if isinstance(n,ast.ClassDef) and n.name=="VkFFTExecutor")
    names={"_strict_owner","_poison_strict","close","_execute","_run_vkfft","_submit_and_wait"}
    cls.body=[n for n in cls.body if isinstance(n,ast.FunctionDef) and n.name in names]
    assert {n.name for n in cls.body}==names
    # No NumPy fallback may be attempted by strict execution.
    def fallback(*a,**kw):raise AssertionError("unexpected fallback")
    vk=S(VK_SUCCESS=0,VK_TRUE=1,VK_STRUCTURE_TYPE_SUBMIT_INFO=1,VK_STRUCTURE_TYPE_FENCE_CREATE_INFO=2,
         VkSubmitInfo=lambda **kw:kw,VkFenceCreateInfo=lambda **kw:kw,
         vkCreateFence=lambda *a:object(),vkQueueSubmit=lambda *a:0,vkWaitForFences=lambda *a:0,
         vkDestroyFence=lambda *a:None,vkFreeCommandBuffers=lambda *a:None,vkDestroyCommandPool=lambda *a:None)
    env={"np":S(ndarray=object,fft=S(fft2=fallback,ifft2=fallback)),"_PlanCtx":object,
         "vk":vk}
    exec(compile(ast.Module(body=[cls],type_ignores=[]),str(path),"exec"),env)
    c=env["VkFFTExecutor"];c._strict_quarantine=[]
    return c,vk

def main():
    cls,vk=load();positive=negative=0
    def check(ok):
        nonlocal positive
        assert ok;positive+=1
    def refuse(fn):
        nonlocal negative
        try:fn()
        except RuntimeError:negative+=1;return
        raise AssertionError("expected refusal")
    def make(g):
        r=cls();r.strict=True;r._strict_poisoned=False;r._strict_receipt=None
        r.handles=S(resident_generation=g,validate_owner=g.available,device=object(),queue=object())
        r._plans={};r._command_pool=None;r.timing_enabled=False;r._timing_last={}
        r._timing_reset=lambda:None;r._destroy_plan_buffers=lambda p:None
        return r
    def fail(*a,**kw):raise RuntimeError("synthetic failure")
    g=ResidentGeneration();r=make(g)
    refuse(r._strict_owner)
    r._strict_owner(admit=True);refuse(g.may_close)
    r._strict_owner();r.close();g.may_close();check(r._strict_receipt is None)
    r._strict_owner(admit=True);r.close();g.may_close();check(r._strict_receipt is None)
    for timed in (False,True):
        g=ResidentGeneration();r=make(g);r._strict_owner(admit=True);r.timing_enabled=timed
        p=S(backend="vulkan",app=S(exec=lambda:None,exec_timed=lambda:1.25))
        r._run_vkfft(p,inverse=False);check(not r._strict_poisoned)
        if timed:check(r._timing_last["vkfft_gpu_time_ms"]==1.25)
        p.app=S(exec=fail,exec_timed=fail);r._plans["p"]=p
        refuse(lambda:r._run_vkfft(p,inverse=False));refuse(g.available);refuse(r.close)
        check(r in cls._strict_quarantine and r._plans["p"] is p)
    for inverse in (False,True):
        g=ResidentGeneration();r=make(g);r._strict_owner(admit=True)
        r._upload=fail
        refuse(lambda:r._execute(S(backend="vulkan"),object(),inverse=inverse))
        check(r._strict_poisoned);refuse(g.may_close)
    for method in ("vkQueueSubmit","vkWaitForFences"):
        old=getattr(vk,method)
        for returns in (False,True):
            g=ResidentGeneration();r=make(g);r._strict_owner(admit=True)
            setattr(vk,method,(lambda *a:2) if returns else fail)
            refuse(lambda:r._submit_and_wait(1))
            check(r._strict_poisoned and r in cls._strict_quarantine)
            refuse(g.available);refuse(r.close)
            setattr(vk,method,old)
    print(dict(positive=positive,refusals=negative))
if __name__=="__main__":main()
