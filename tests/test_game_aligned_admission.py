"""CPU-only allocator admission/rollback tests. No Vulkan device calls."""
import types
import unittest
from unittest.mock import patch
import gpu_vulkan_dispatcher as d

class AlignedAdmission(unittest.TestCase):
    def run_case(self, size=100, cap=200, actual=256, fail=None):
        calls=[]
        def event(name, result=None):
            def f(*args,**kwargs):
                calls.append(name)
                if fail==name:raise RuntimeError(name)
                return result
            return f
        fake=types.SimpleNamespace(
            VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO=1,VK_SHARING_MODE_EXCLUSIVE=0,
            VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO=2,
            VkBufferCreateInfo=lambda **kw:kw,VkMemoryAllocateInfo=lambda **kw:kw,
            vkCreateBuffer=event("create","buffer"),
            vkGetBufferMemoryRequirements=event("requirements",types.SimpleNamespace(size=actual,memoryTypeBits=1)),
            vkAllocateMemory=event("allocate","memory"),vkBindBufferMemory=event("bind"),
            vkDestroyBuffer=event("destroy"),vkFreeMemory=event("free"))
        error=result=None
        with patch.object(d,"vk",fake),patch.object(d,"setup_call",lambda name,fn,*args,**kwargs:fn(*args)),patch.object(d,"find_memory_type",lambda *args:0):
            try:result=d._create_buffer(None,None,size,1,1,max_allocation_bytes=cap,return_size=True)
            except (RuntimeError,ValueError) as exc:error=exc
        return calls,result,error
    def test_reject_logical_without_create(self):
        calls,result,error=self.run_case(cap=99)
        self.assertEqual(calls,[]);self.assertIsInstance(error,ValueError)
    def test_alignment_refusal_precedes_allocation(self):
        calls,result,error=self.run_case()
        self.assertEqual(calls,["create","requirements","destroy"])
        self.assertIsInstance(error,ValueError)
    def test_bound_exact_and_failure_cleanup(self):
        calls,result,error=self.run_case(cap=256)
        self.assertEqual(calls,["create","requirements","allocate","bind"])
        self.assertEqual(result,("buffer","memory",256));self.assertIsNone(error)
        for fail,want in [
            ("requirements",["create","requirements","destroy"]),
            ("allocate",["create","requirements","allocate","destroy"]),
            ("bind",["create","requirements","allocate","bind","destroy","free"])]:
            calls,result,error=self.run_case(cap=256,fail=fail)
            self.assertEqual(calls,want);self.assertIsInstance(error,RuntimeError)

if __name__=="__main__":
    unittest.main()
