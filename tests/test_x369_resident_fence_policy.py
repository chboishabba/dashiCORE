"""Exercise the actual retirement methods without importing a Vulkan driver."""
import ast
import pathlib
import time
import types
import unittest
from unittest.mock import Mock

ROOT=pathlib.Path(__file__).resolve().parents[1]

def methods(vk):
    tree=ast.parse((ROOT/"gpu_dashi_fourier_resident.py").read_text())
    owner=next(n for n in tree.body if isinstance(n,ast.ClassDef) and n.name=="ResidentFourier")
    nodes=[n for n in owner.body if isinstance(n,ast.FunctionDef) and n.name in ("_retire","_submit")]
    ns={"vk":vk,"time":time}
    exec(compile(ast.Module(body=nodes,type_ignores=[]),"<resident retirement>", "exec"),ns)
    return ns

class FencePolicy(unittest.TestCase):
    def setup_owner(self):
        vk=types.SimpleNamespace(VK_TRUE=1,VK_SUCCESS=0,vkWaitForFences=Mock(return_value=0))
        ns=methods(vk)
        h=types.SimpleNamespace(resident_generation=Mock())
        owner=types.SimpleNamespace(_pending=True,_poisoned=False,_closed=False,d=1,fence=2,
            _leased_owners=[],_prefix_transaction=Mock(),h=h,_generation_receipt=3,_submit_start=time.perf_counter(),
            _enqueue=Mock())
        owner._retire=types.MethodType(ns["_retire"],owner)
        owner._submit=types.MethodType(ns["_submit"],owner)
        return vk,owner

    def test_default_and_display_timeout(self):
        for timeout in (None,1_000_000_000):
            vk,owner=self.setup_owner()
            if timeout is None:owner._submit("cmd")
            else:owner._submit("cmd",timeout_ns=timeout)
            vk.vkWaitForFences.assert_called_once_with(1,1,[2],1,timeout or 90_000_000_000)
            self.assertFalse(owner._pending)

    def test_invalid_timeout_never_enqueues(self):
        for timeout in (0,-1,True,90_000_000_001,1.0):
            vk,owner=self.setup_owner()
            with self.assertRaises(ValueError):owner._submit("cmd",timeout_ns=timeout)
            owner._enqueue.assert_not_called()
            vk.vkWaitForFences.assert_not_called()

    def test_failed_fence_retains_and_poisons(self):
        vk,owner=self.setup_owner()
        transaction=owner._prefix_transaction
        vk.vkWaitForFences.return_value=2
        with self.assertRaises(RuntimeError):owner._submit("cmd",timeout_ns=1_000_000_000)
        self.assertTrue(owner._pending)
        self.assertTrue(owner._poisoned)
        self.assertIs(owner._prefix_transaction,transaction)
        transaction.commit.assert_not_called()
        owner.h.resident_generation.poison.assert_called_once_with(3)

if __name__=="__main__":unittest.main()
