"""Host-only binary carrier regression, independent of a Vulkan device."""
import struct
import unittest
from gpu_dashi_shader_build import require_x369_integer_spirv

def module(*instructions):
    words=[0x07230203,0x00010000,0,20,0]
    for opcode,operands in instructions:
        words.extend(((len(operands)+1)<<16|opcode,*operands))
    return struct.pack("<"+"I"*len(words),*words)

class IntegerModule(unittest.TestCase):
    def test_integer_type_and_operands(self):
        # Operand value 22 is not an opcode.
        self.assertTrue(require_x369_integer_spirv(module((21,[1,32,0]),(43,[1,2,22]))))
    def test_floating_types_refused_even_when_unused(self):
        for width in (16,32,64):
            with self.assertRaises(ValueError):
                require_x369_integer_spirv(module((22,[1,width])))
    def test_bad_instruction_extent(self):
        for bad in (b"",module()+b"x",module()+struct.pack("<I",0),
                    module()+struct.pack("<I",(4<<16)|21)):
            with self.assertRaises(ValueError):require_x369_integer_spirv(bad)

if __name__=="__main__":unittest.main()
