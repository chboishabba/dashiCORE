import unittest,io,json,os
from contextlib import redirect_stderr
from unittest.mock import patch
from types import SimpleNamespace
from gpu_vulkan_dispatcher import setup_call
from gpu_vulkan_stream import Program

class SetupTrace(unittest.TestCase):
    def test_trace_success_and_refusal(self):
        f=io.StringIO()
        with patch.dict(os.environ,{"DASHI_VULKAN_SETUP_TRACE":"1"}),redirect_stderr(f):
            self.assertEqual(setup_call("sample",lambda:3),3)
            with self.assertRaisesRegex(ValueError,"bad"):
                setup_call("reject",lambda:(_ for _ in ()).throw(ValueError("bad")))
        rows=[json.loads(x) for x in f.getvalue().splitlines()]
        self.assertEqual([r["event"] for r in rows],["begin","end","begin","error"])
    def test_setup_only_refuses_before_owner_or_driver_access(self):
        p=Program(SimpleNamespace(setup_only=True),None,None,(),(),frozenset(),frozenset(),(),0)
        with self.assertRaisesRegex(RuntimeError,"forbids every submission"):p.run()
