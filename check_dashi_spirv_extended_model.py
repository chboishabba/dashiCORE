"""Synthetic controls for extended carry/NTT dispatch ABI; no compiled claim."""
from gpu_dashi_spirv_scalar import Module
from check_dashi_spirv_scalar_model import refused

PROGRAM="""
OpCapability Shader
OpMemoryModel Logical GLSL450
OpEntryPoint GLCompute %main "main" %lid %gid
OpExecutionMode %main LocalSize 256 1 1
OpDecorate %lid BuiltIn LocalInvocationIndex
OpDecorate %gid BuiltIn GlobalInvocationId
OpDecorate %a Binding 1
OpDecorate %a DescriptorSet 0
OpDecorate %b Binding 2
OpDecorate %b DescriptorSet 0
OpDecorate %arr ArrayStride 4
OpDecorate %buf Block
OpMemberDecorate %buf 0 Offset 0
OpDecorate %pc Block
OpMemberDecorate %pc 0 Offset 0
OpMemberDecorate %pc 1 Offset 4
%u = OpTypeInt 32 0
%void = OpTypeVoid
%vec = OpTypeVector %u 3
%zero = OpConstant %u 0
%one = OpConstant %u 1
%two = OpConstant %u 2
%sem = OpConstant %u 264
%arr = OpTypeRuntimeArray %u
%buf = OpTypeStruct %arr
%pc = OpTypeStruct %u %u
%in = OpTypePointer Input %u
%inv = OpTypePointer Input %vec
%pbuf = OpTypePointer StorageBuffer %buf
%pw = OpTypePointer StorageBuffer %u
%priv = OpTypePointer Private %u
%push = OpTypePointer PushConstant %pc
%pushword = OpTypePointer PushConstant %u
%ft = OpTypeFunction %void
%lid = OpVariable %in Input
%gid = OpVariable %inv Input
%a = OpVariable %pbuf StorageBuffer
%b = OpVariable %pbuf StorageBuffer
%q = OpVariable %priv Private
%p = OpVariable %push PushConstant
%main = OpFunction %void None %ft
%entry = OpLabel
%g = OpLoad %vec %gid
%i = OpCompositeExtract %u %g 0
%l = OpLoad %u %lid
%pa = OpAccessChain %pushword %p %zero
%pb = OpAccessChain %pushword %p %one
%av = OpLoad %u %pa
%bv = OpLoad %u %pb
%x = OpIAdd %u %i %av
OpStore %q %x
OpControlBarrier %two %two %sem
%v = OpLoad %u %q
%w = OpIAdd %u %v %bv
%oa = OpAccessChain %pw %a %zero %i
%ob = OpAccessChain %pw %b %zero %i
OpStore %oa %v
OpStore %ob %w
OpReturn
OpFunctionEnd
"""

def run(program=PROGRAM,outputs=(1,2),push=(17,31)):
    m=Module(program);m.abi({1:1,2:1},True,local_size=256,push_words=2)
    return m.dispatch({1:[0]*512,2:[0]*512},outputs,push,2)

def main():
    out=run()
    assert out=={1:[i+17 for i in range(512)],2:[i+48 for i in range(512)]}
    refused(lambda:run(PROGRAM.replace("OpStore %q %x","")))
    refused(lambda:run(PROGRAM.replace("OpStore %ob %w","")))
    refused(lambda:run(PROGRAM.replace("%b %zero %i","%b %zero %l")))
    refused(lambda:run(outputs=(1,1)))
    refused(lambda:run(push=(17,)))
    refused(lambda:run(PROGRAM.replace("%pc 1 Offset 4","%pc 1 Offset 8")))
    print("PASS 1024 extended ABI outputs and six refusals; synthetic only")
if __name__=="__main__":main()
