"""Small synthetic instruction fixtures; never claim compiled shader parity."""
from gpu_dashi_spirv_scalar import Module,Pointer,MASK

PROGRAM="""
OpCapability Shader
OpMemoryModel Logical GLSL450
OpName %mul "wide(u1;u1;"
OpName %loop "loop(u1;"
OpName %bad "bad("
%u = OpTypeInt 32 0
%b = OpTypeBool
%pair = OpTypeStruct %u %u
%ptr = OpTypePointer Function %u
%ft = OpTypeFunction %pair %ptr %ptr
%lt = OpTypeFunction %u %ptr
%bt = OpTypeFunction %u
%one = OpConstant %u 1
%zero = OpConstant %u 0
%mul = OpFunction %pair None %ft
%pa = OpFunctionParameter %ptr
%pb = OpFunctionParameter %ptr
%l = OpLabel
%a = OpLoad %u %pa
%b0 = OpLoad %u %pb
%z = OpUMulExtended %pair %a %b0
OpReturnValue %z
OpFunctionEnd
%loop = OpFunction %u None %lt
%n = OpFunctionParameter %ptr
%l0 = OpLabel
%nn = OpLoad %u %n
OpBranch %h
%h = OpLabel
%i = OpPhi %u %zero %l0 %j %back
%s = OpPhi %u %zero %l0 %t %back
%cond = OpULessThan %b %i %nn
OpLoopMerge %exit %back None
OpBranchConditional %cond %body %exit
%body = OpLabel
%t = OpIAdd %u %s %i
OpBranch %back
%back = OpLabel
%j = OpIAdd %u %i %one
OpBranch %h
%exit = OpLabel
OpReturnValue %s
OpFunctionEnd
%bad = OpFunction %u None %bt
%x = OpLabel
%p = OpVariable %ptr Function
%v = OpLoad %u %p
OpReturnValue %v
OpFunctionEnd
"""

def refused(f):
    try:f()
    except ValueError:return
    raise AssertionError("expected refusal")

def main():
    m=Module(PROGRAM)
    for a in (0,1,2,1<<31,MASK):
        for b in (0,1,2,1<<31,MASK):
            z=a*b;assert m.invoke("wide",[a,b])==[z&MASK,z>>32]
    for n in range(100):assert m.invoke("loop",[n])==n*(n-1)//2
    refused(lambda:m.invoke("loop",[100],fuel=4))
    refused(lambda:m.invoke("bad",[]))
    refused(lambda:Pointer([[1]],writable=False).store(2))
    refused(lambda:Pointer([[1]]).address([1]).load())
    print("PASS 125 synthetic instruction outputs and four refusals; no compiled shader claim")
if __name__=="__main__":main()
