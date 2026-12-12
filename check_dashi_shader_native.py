"""Host-only real compiler/validator gate for every admitted native shader variant.

Unlike the compiler-stub regression, this calls the same content-bound
build owner used by ResidentFourier. It never imports Vulkan or creates
a device. Run in a separate worktree, with the local toolchain installed.
"""
import argparse,json,subprocess,tempfile
from pathlib import Path
import gpu_dashi_shader_build as b

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--cache",type=Path,help="Optional explicit cache; default fresh temporary cache")
    args=ap.parse_args()
    tools={t:b.tool(t) for t in ("glslc","spirv-val")}
    requests=[(k,p) for k in sorted(b.FP|b.INTEGER)
              for p in (("f32","f64") if k in b.FP else ("u32",))]
    failures=[];receipts=[]
    def run(cache):
        for k,p in requests:
            try:
                code,receipt=b.build(k,p,cache)
                assert receipt["binary_sha256"]==b.sha(code)
                receipts.append(receipt)
                print(json.dumps({"kind":k,"precision":p,"key":receipt["key"],"binary_sha256":receipt["binary_sha256"],"status":"PASS"}),flush=True)
            except (subprocess.SubprocessError,RuntimeError,OSError,ValueError,AssertionError) as exc:
                output=getattr(exc,"output",None)
                msg=output.decode(errors="replace") if isinstance(output,bytes) else str(exc)
                failures.append({"kind":k,"precision":p,"error":msg[-4000:]})
                print(json.dumps({**failures[-1],"status":"FAIL"}),flush=True)
    if args.cache is None:
        with tempfile.TemporaryDirectory(prefix="dashi-shader-native-") as d:run(Path(d))
    else:run(args.cache)
    print(json.dumps({"requested":len(requests),"passed":len(receipts),"failed":len(failures),
        "tools":tools,"physical_execution":False,"compiler_stub":False,
        "status":"PASS" if not failures else "FAIL"}),flush=True)
    return int(bool(failures))

if __name__=="__main__":raise SystemExit(main())
