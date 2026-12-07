"""CPU-only exact immutable setup interning controls."""
import unittest
from types import SimpleNamespace
from gpu_vulkan_stream import setup_object,descriptor_key

class SetupReuse(unittest.TestCase):
    def test_ordered_binding_and_owner_identity(self):
        a,b=object(),object()
        slots={"x":(a,4),"y":(b,4)}
        l=object();other=object()
        def p(name,access="r"):return SimpleNamespace(name=name,access=access)
        k=descriptor_key(l,[p("x"),p("y")],slots)
        self.assertEqual(k,descriptor_key(l,[p("x","rw"),p("y","w")],slots))
        self.assertNotEqual(k,descriptor_key(l,[p("y"),p("x")],slots))
        self.assertNotEqual(k,descriptor_key(other,[p("x"),p("y")],slots))
        # Same extent does not authorize another actual allocation.
        old=slots["x"];slots["x"]=(object(),4)
        self.assertNotEqual(k,descriptor_key(l,[p("x"),p("y")],slots))
        slots["x"]=old
        self.assertEqual(k,descriptor_key(l,[p("x"),p("y")],slots))
    def test_interned_resources_and_failure(self):
        cache={};calls=[]
        def build():calls.append(1);return object()
        a=setup_object(cache,(3,16),build)
        self.assertIs(a,setup_object(cache,(3,16),build))
        self.assertIsNot(a,setup_object(cache,(3,20),build))
        self.assertEqual(len(calls),2)
        with self.assertRaises(ZeroDivisionError):setup_object(cache,(4,16),lambda:1/0)
        self.assertNotIn((4,16),cache)
