"""CPU-only selector and ambiguous-retirement controls; no Vulkan calls."""
import unittest
from gpu_vulkan_dispatcher import select_compute_family
from gpu_vulkan_stream import ResidentStream

class QueuePolicy(unittest.TestCase):
    def test_topologies(self):
        f=[(1,3),(2,2),(0,2),(1,1)]
        self.assertEqual(select_compute_family(f,2,1),1)
        self.assertEqual(select_compute_family(f,2,1,policy="graphics_compute_required"),0)
        self.assertEqual(select_compute_family(f,2,1,policy="dedicated_compute_required"),1)
        for i in (-1,2,3,4):
            with self.assertRaises(ValueError):select_compute_family(f,2,1,i)
        with self.assertRaises(ValueError):select_compute_family(f,2,1,1,"graphics_compute_required")
        with self.assertRaises(RuntimeError):select_compute_family([(1,2)],2,1,policy="graphics_compute_required")
    def test_quarantined_close(self):
        import threading
        stream=ResidentStream.__new__(ResidentStream)
        stream.closed=False;stream.thread=threading.get_ident();stream.submission_state="unretired"
        with self.assertRaisesRegex(RuntimeError,"unretired"):stream.close()

if __name__=="__main__":unittest.main()
