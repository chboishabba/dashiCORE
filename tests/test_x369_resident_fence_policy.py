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


class FutureCreditStreamPolicy(unittest.TestCase):
    def owner(self):
        import numpy as np
        from gpu_dashi_x369_packet import validate_credit_packet
        tree=ast.parse((ROOT/"gpu_dashi_x369_resident.py").read_text())
        cls=next(n for n in tree.body if isinstance(n,ast.ClassDef) and n.name=="ResidentX369")
        node=next(n for n in cls.body if isinstance(n,ast.FunctionDef) and n.name=="run_range")
        upload=Mock();readback=Mock(return_value=np.zeros((1,423),dtype=np.uint32))
        ns={"np":np,"time":time,"validate_credit_packet":validate_credit_packet,
            "_write_buffer":upload,"_read_buffer":readback}
        exec(compile(ast.Module(body=[node],type_ignores=[]),"<future range>", "exec"),ns)
        h=types.SimpleNamespace(validate_owner=Mock(),resident_generation=Mock())
        owner=types.SimpleNamespace(credit_stream=True,_closed=False,_poisoned=False,_pending=False,
            h=h,_generation_receipt=3,credit_cursor=0,_credit_initialised=False,_credit_ranges=0,
            _credit_carrier=("x369.credit-future.v1",3,80,1),_credit_init_cmd="init",_cmd="range",
            _fence_timeout_ns=1_000_000_000,d=1,_credit_input_staging=(7,8),
            _output_io=[((9,10),(1,423))],_bytes=5000,_quarantine=[],_submit=Mock(return_value=1.))
        owner.run_range=types.MethodType(ns["run_range"],owner)
        counts=[0]*36;counts[0]=1
        packet=dict(schema="x369.credit-future.v1",vocab=3,width=80,digits=1,
            windows=1,transitions=1,counts=counts)
        return owner,packet,upload,readback

    def test_resident_ranges_use_same_command_and_seed_once(self):
        owner,p,upload,readback=self.owner()
        self.assertEqual(owner.run_range(p,0)["submissions"],2)
        self.assertEqual(owner.run_range(p,1)["submissions"],1)
        self.assertEqual(owner.credit_cursor,2)
        self.assertEqual([x.args[0] for x in owner._submit.call_args_list],["init","range","range"])
        self.assertEqual(upload.call_count,2)
        self.assertEqual(readback.call_count,2)
        with self.assertRaises(ValueError):owner.run_range(p,1)
        self.assertEqual(owner._submit.call_count,3)

    def test_ambiguous_advance_never_retries_or_publishes_cursor(self):
        owner,p,upload,readback=self.owner()
        def submit(command,**kwargs):
            if command=="range":
                owner._pending=True
                raise RuntimeError("ambiguous retirement")
            return 1.
        owner._submit.side_effect=submit
        with self.assertRaises(RuntimeError):owner.run_range(p,0)
        self.assertEqual(owner.credit_cursor,0)
        self.assertTrue(owner._poisoned)
        self.assertEqual(owner._quarantine,[owner])
        readback.assert_not_called()
        with self.assertRaises(RuntimeError):owner.run_range(p,0)
        self.assertEqual(owner._submit.call_count,2)

if __name__=="__main__":unittest.main()
