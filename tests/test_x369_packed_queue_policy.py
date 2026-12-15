"""CPU-only tests of the restored pinned queue selector.

Donor: tests/test_x369_queue_diagnostic.py and gpu_vulkan_dispatcher.py
at 2fce981d1a8f872a94d898d766fd5b7e1d2663a0.
This tests selection, not display safety or device admission.
"""
import unittest
from types import SimpleNamespace
from unittest.mock import patch
import gpu_vulkan_dispatcher as dispatch

class QueuePolicy(unittest.TestCase):
    def test_donor_topologies(self):
        f=[(1,3),(2,2),(0,2),(1,1)]
        choose=dispatch.select_compute_family
        self.assertEqual(choose(f,2,1),1)
        self.assertEqual(choose(f,2,1,policy="graphics_compute_required"),0)
        self.assertEqual(choose(f,2,1,policy="dedicated_compute_required"),1)
        for i in (-1,2,3,4,True):
            with self.assertRaises(ValueError):choose(f,2,1,i)
        with self.assertRaises(ValueError):choose(f,2,1,1,"graphics_compute_required")
        with self.assertRaises(RuntimeError):choose([(1,2)],2,1,policy="graphics_compute_required")
        with self.assertRaises(ValueError):choose(f,2,1,policy="unknown")

    def test_actual_dispatch_selection_no_device_open(self):
        f=[SimpleNamespace(queueCount=1,queueFlags=2),
           SimpleNamespace(queueCount=1,queueFlags=3)]
        stub=SimpleNamespace(VK_QUEUE_COMPUTE_BIT=2,VK_QUEUE_GRAPHICS_BIT=1,
            vkGetPhysicalDeviceQueueFamilyProperties=lambda _:f)
        self.assertIsNone(dispatch.VulkanDispatchConfig().queue_policy)
        with patch.object(dispatch,"vk",stub):
            self.assertEqual(dispatch._pick_compute_queue_family(None),0)
            self.assertEqual(dispatch._pick_compute_queue_family(None,policy="graphics_compute_required"),1)
            with self.assertRaises(ValueError):
                dispatch._pick_compute_queue_family(None,0,"graphics_compute_required")
            with self.assertRaises(RuntimeError):
                dispatch.select_compute_family([(1,3)],2,1,policy="dedicated_compute_required")

if __name__=="__main__":unittest.main()
