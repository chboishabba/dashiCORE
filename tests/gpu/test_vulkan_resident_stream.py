"""GPU-only acceptance for reusable resident command stream.
Run on the target Vulkan device; no software fallback.
"""
import unittest, numpy as np
from gpu_vulkan_stream import ResidentStream,Port,Stage,uints,validate_plan
from gpu_vulkan_dispatcher import vk

class StreamPlan(unittest.TestCase):
    def test_port_contract(self):
        a=Stage("gemv_or_rollout",(Port("h","r"),Port("A","r"),Port("b","r"),Port("next","w")),(1,1,1),uints(3))
        b=Stage("gemv_or_rollout",(Port("next","r"),Port("A","r"),Port("b","r"),Port("h","w")),(1,1,1),uints(3))
        required,produced=validate_plan({x:1 for x in ("h","A","b","next")},(a,b),("h","A","b"),("h",))
        self.assertEqual(required,frozenset());self.assertEqual(produced,frozenset(("h","A","b","next")))
        self.assertEqual(validate_plan({"h":1},(),(),("h",))[0],frozenset(("h",)))
        self.assertEqual(validate_plan({"h":1},(),("h",),())[1],frozenset(("h",)))
        with self.assertRaises(ValueError):
            validate_plan({"h":1},(Stage("gemv_or_rollout",(Port("h","r"),Port("h","w")),(1,1,1)),),(),())
        with self.assertRaises(ValueError):
            validate_plan({"h":1},(Stage("gemv_or_rollout",(Port("h","r"),),(0,1,1)),),(),())

@unittest.skipIf(vk is None,"Vulkan bindings unavailable")
class NativeStream(unittest.TestCase):
    def test_owned_vulkan_limits_and_queue(self):
        import gc
        with ResidentStream(max_allocation_bytes=16*1024**2,vendor_id=0x1002) as s:
            expected=(s.limits.maxStorageBufferRange,s.limits.maxComputeWorkGroupCount)
            self.assertIsInstance(expected[0],int)
            self.assertIsInstance(expected[1],tuple)
            gc.collect()
            for i in range(32):
                # Exercise CFFI allocator churn after properties owner dies.
                vk.vkGetPhysicalDeviceProperties(s.handles.physical_device)
            gc.collect()
            self.assertEqual(expected,(s.limits.maxStorageBufferRange,s.limits.maxComputeWorkGroupCount))
            self.assertGreater(expected[0],0)
            families=vk.vkGetPhysicalDeviceQueueFamilyProperties(s.handles.physical_device)
            dedicated=[i for i,p in enumerate(families) if p.queueCount and
                p.queueFlags & vk.VK_QUEUE_COMPUTE_BIT and not p.queueFlags & vk.VK_QUEUE_GRAPHICS_BIT]
            if dedicated:self.assertIn(s.handles.queue_family_index,dedicated)

    def test_real_dependency_and_program_replay(self):
        D=8;eye=np.eye(D,dtype=np.float32);bias=np.ones(D,dtype=np.float32)
        with ResidentStream(max_allocation_bytes=16*1024**2,vendor_id=0x1002) as s:
            for n,shape in (("h",(D,)),("next",(D,)),("A",(D,D)),("b",(D,))):s.buffer(n,shape,np.float32)
            load=s.record((),uploads=("h","A","b"))
            a=Stage("gemv_or_rollout",(Port("h","r"),Port("A","r"),Port("b","r"),Port("next","w")),(1,1,1),uints(D))
            b=Stage("gemv_or_rollout",(Port("next","r"),Port("A","r"),Port("b","r"),Port("h","w")),(1,1,1),uints(D))
            p=s.record((a,b,a,b));read=s.record((),downloads=("h",))
            with self.assertRaises(ValueError):p.run()
            load.run(dict(h=np.zeros(D,dtype=np.float32),A=eye,b=bias))
            _,r=p.run();self.assertEqual(r["dispatches"],4);self.assertEqual(r["fence_waits"],1)
            self.assertEqual(r["upload_bytes"]+r["download_bytes"],0)
            p.run()
            v,_=read.run();np.testing.assert_array_equal(v["h"],np.full(D,8,dtype=np.float32))
            load.run(dict(h=np.zeros(D,dtype=np.float32),A=eye,b=2*bias))
            p.run();v,_=read.run();np.testing.assert_array_equal(v["h"],np.full(D,8,dtype=np.float32))

    def test_ordered_finite_map_chunks(self):
        rng=np.random.default_rng(41);B,T,K=3,7,16
        m=rng.integers(0,K,size=(B,2*T,K),dtype=np.uint32)
        h=rng.integers(0,K,size=B,dtype=np.uint32);want=[]
        for t in range(2*T):
            h=m[np.arange(B),t,h];want.append(h.copy())
        initial=np.random.default_rng(41) # initial from original RNG stream
        _=initial.integers(0,K,size=(B,2*T,K),dtype=np.uint32)
        start=initial.integers(0,K,size=B,dtype=np.uint32)
        with ResidentStream(max_allocation_bytes=16*1024**2,vendor_id=0x1002) as s:
            s.buffer("maps",(B,T,K),np.uint32);s.buffer("state",(B,),np.uint32);s.buffer("trace",(B,T),np.uint32)
            load=s.record((),uploads=("state",))
            step=s.record((Stage("stream_finite_maps",(Port("maps","r"),Port("state","rw"),Port("trace","w")),((B+63)//64,1,1),uints(B,T,K)),),uploads=("maps",),downloads=("trace",))
            load.run(dict(state=start))
            a,_=step.run(dict(maps=m[:,:T]));b,_=step.run(dict(maps=m[:,T:]))
            np.testing.assert_array_equal(np.concatenate((a["trace"],b["trace"]),1),np.stack(want,1))
            state,_=s.record((),downloads=("state",)).run()
            np.testing.assert_array_equal(state["state"],want[-1])

if __name__=="__main__":unittest.main()
