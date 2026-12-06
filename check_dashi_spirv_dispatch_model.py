"""Synthetic barrier, race and coverage controls for the integer evaluator."""
from gpu_dashi_spirv_scalar import Module
from check_dashi_spirv_scalar_model import refused

PROGRAM="""
OpCapability Shader
OpMemoryModel Logical GLSL450
OpEntryPoint GLCompute %main "main" %lid
OpExecutionMode %main LocalSize 64 1 1
OpDecorate %lid BuiltIn LocalInvocationIndex
OpDecorate %out Binding 1
OpDecorate %out DescriptorSet 0
%u = OpTypeInt 32 0
%bool = OpTypeBool
%void = OpTypeVoid
%z = OpConstant %u 0
%one = OpConstant %u 1
%two = OpConstant %u 2
%sixtyfour = OpConstant %u 64
%sixtythree = OpConstant %u 63
%sem = OpConstant %u 264
%array = OpTypeArray %u %sixtyfour
%rt = OpTypeRuntimeArray %u
%struct = OpTypeStruct %rt
%inp = OpTypePointer Input %u
%sh = OpTypePointer Workgroup %array
%sp = OpTypePointer Workgroup %u
%op = OpTypePointer StorageBuffer %struct
%ow = OpTypePointer StorageBuffer %u
%ft = OpTypeFunction %void
%lid = OpVariable %inp Input
%shared = OpVariable %sh Workgroup
%out = OpVariable %op StorageBuffer
%main = OpFunction %void None %ft
%entry = OpLabel
%i = OpLoad %u %lid
%p = OpAccessChain %sp %shared %i
OpStore %p %i
OpControlBarrier %two %two %sem
%j = OpISub %u %sixtythree %i
%q = OpAccessChain %sp %shared %j
%v = OpLoad %u %q
%o = OpAccessChain %ow %out %z %i
OpStore %o %v
OpReturn
OpFunctionEnd
"""

def run(text,groups=1,n=64,fuel=200000):
    return Module(text).dispatch({1:[0]*n},1,[0,0,0,0],groups,fuel=fuel)

def main():
    assert run(PROGRAM)==list(reversed(range(64)))
    # Missing barrier, same-epoch cross-lane reads.
    refused(lambda:run(PROGRAM.replace("OpControlBarrier %two %two %sem","")))
    # Wrong scope/semantics.
    refused(lambda:run(PROGRAM.replace("%two %two %sem","%one %two %sem")))
    refused(lambda:run(PROGRAM.replace("%u 264","%u 256")))
    # Shared write race, uninitialized read and output ownership.
    refused(lambda:run(PROGRAM.replace("%shared %i","%shared %z")))
    refused(lambda:run(PROGRAM.replace("OpStore %p %i","")))
    refused(lambda:run(PROGRAM.replace("%out %z %i","%out %z %z")))
    refused(lambda:run(PROGRAM,groups=2))
    refused(lambda:run(PROGRAM,n=65))
    refused(lambda:run(PROGRAM,fuel=5))
    # A subset reaches the barrier; remaining lanes terminate.
    divergent=PROGRAM.replace("OpControlBarrier %two %two %sem",
        "%cond = OpIEqual %bool %i %z\nOpSelectionMerge %merge None\n"
        "OpBranchConditional %cond %wait %merge\n%wait = OpLabel\n"
        "OpControlBarrier %two %two %sem\nOpBranch %merge\n%merge = OpLabel")
    refused(lambda:run(divergent))
    # Same static barrier site, different dynamic loop iterations.
    # Each lane reaches exactly one barrier, but not the same instance.
    dyn=PROGRAM.replace("OpControlBarrier %two %two %sem",
        "%first = OpIEqual %bool %i %z\\n"
        "%wanted = OpSelect %u %first %z %one\\n"
        "OpBranch %loop\\n%loop = OpLabel\\n"
        "%jloop = OpPhi %u %z %entry %next %continue\\n"
        "%more = OpULessThan %bool %jloop %two\\n"
        "OpLoopMerge %done %continue None\\n"
        "OpBranchConditional %more %body %done\\n%body = OpLabel\\n"
        "%hit = OpIEqual %bool %jloop %wanted\\n"
        "OpSelectionMerge %join None\\n"
        "OpBranchConditional %hit %sync %join\\n%sync = OpLabel\\n"
        "OpControlBarrier %two %two %sem\\nOpBranch %join\\n"
        "%join = OpLabel\\nOpBranch %continue\\n%continue = OpLabel\\n"
        "%next = OpIAdd %u %jloop %one\\nOpBranch %loop\\n%done = OpLabel")
    # Keep all other memory behavior identical to the original fixture.
    refused(lambda:run(dyn))
    print("PASS synthetic barrier readback and eleven refusals; no compiled shader claim")
if __name__=="__main__":main()
