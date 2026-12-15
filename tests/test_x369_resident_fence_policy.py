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


class DiscoveryReusePolicy(unittest.TestCase):
    def owner(self):
        import numpy as np
        from gpu_dashi_prefix_receipts import Prefix
        class VK:
            def __getattr__(self,name):
                v=1 if name.startswith("VK_") else Mock()
                setattr(self,name,v);return v
        vk=VK();vk.VK_SUCCESS=0;vk.vkResetCommandPool=Mock(return_value=0)
        vk.ffi=types.SimpleNamespace(new=Mock())
        tree=ast.parse((ROOT/"gpu_dashi_x369_resident.py").read_text())
        cls=next(n for n in tree.body if isinstance(n,ast.ClassDef) and n.name=="ResidentX369")
        nodes=[n for n in cls.body if isinstance(n,ast.FunctionDef) and n.name in
               ("_record_discovery_page","run_next_discovery","_run_discovery_workspace")]
        ns={"vk":vk,"np":np,"time":time,"_write_buffer":Mock(),"_read_buffer":Mock()}
        exec(compile(ast.Module(body=nodes,type_ignores=[]),"<resident discovery>","exec"),ns)
        generation=Mock();h=types.SimpleNamespace(validate_owner=Mock(),resident_generation=generation)
        owner=types.SimpleNamespace(discovery=True,_ran=True,_discovery_runs=1,_discovery_failed=False,
            _pending=False,_poisoned=False,_closed=False,_prefix_transaction=None,_prefix_commands={},
            _leased_owners=[],h=h,_generation_receipt=1,d=2,pool=3,_page_cmd=4,_page_set=5,
            _page_pipeline=6,_page_layout=7,_page_used=False,_upload_bytes=0,_readback_bytes=0,
            _page_upload=(10,11),_page_source=(12,13),_page_scratch=(14,15),
            _page_scores=(16,17),_page_download=(18,19),_page_dummy=(20,21),
            _page_x_prefix=Prefix(generation,1,128),_page_y_prefix=Prefix(generation,1,128),
            _page_score_prefix=Prefix(generation,1,128),
            _begin=Mock(),_barrier=Mock(),_copy=Mock(),_record_prefix_effects=Mock(),
            _load_discovery=Mock())
        owner._record_discovery_page=types.MethodType(ns["_record_discovery_page"],owner)
        owner.run_next_discovery=types.MethodType(ns["run_next_discovery"],owner)
        return vk,owner,np

    def test_new_shard_replaces_retired_prefix_and_resets_command_pool(self):
        from gpu_dashi_prefix_receipts import PrefixTransaction
        vk,o,np=self.owner()
        def record(count,offset,final,prior=0):
            step=(np.zeros(16,dtype="uint32"),None,(count,3,1,count))
            o._record_discovery_page(step,offset,final,prior)
            effects=o._record_prefix_effects.call_args.args[1]
            PrefixTransaction(o.h.resident_generation,effects).commit()
        o._discovery_extent={"candidate_count":3}
        record(2,0,False)
        record(1,24,True,2)
        self.assertEqual(o._page_score_prefix.words,9)
        o._discovery_extent={"candidate_count":1}
        record(1,0,True)
        self.assertEqual(o._page_score_prefix.words,3)
        self.assertEqual(vk.vkResetCommandPool.call_count,2)
        self.assertEqual(o._readback_bytes,48)
        # No earlier shard's tail is initialized for a later decision.
        with self.assertRaises(RuntimeError):
            PrefixTransaction(o.h.resident_generation,[(o._page_score_prefix,"read",0,6)])

    def test_next_shard_requires_complete_retirement_and_never_retries_failure(self):
        _,o,_=self.owner();o._run_discovery_workspace=Mock(return_value={"result":1})
        for attr in ("_pending","_poisoned","_closed","_discovery_failed"):
            setattr(o,attr,True)
            with self.assertRaises(RuntimeError):o.run_next_discovery({})
            setattr(o,attr,False)
        o._run_discovery_workspace.assert_not_called()
        self.assertEqual(o.run_next_discovery({"packet":1}),{"result":1})
        o._load_discovery.assert_called_once_with({"packet":1})
        o._run_discovery_workspace.side_effect=RuntimeError("failed shard")
        with self.assertRaises(RuntimeError):o.run_next_discovery({})
        self.assertTrue(o._discovery_failed)
        with self.assertRaises(RuntimeError):o.run_next_discovery({})
        self.assertEqual(o._run_discovery_workspace.call_count,2)

if __name__=="__main__":unittest.main()
