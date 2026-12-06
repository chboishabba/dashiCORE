"""Compile and validate all original native shader variants; no GPU."""
import argparse,json
from gpu_dashi_shader_build import FP,INTEGER,COMPAT,build

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--kind",required=True,choices=sorted(FP|INTEGER))
    ap.add_argument("--precision",required=True,choices=("u32","f32","f64"))
    args=ap.parse_args()
    _,receipt=build(args.kind,args.precision)
    print(json.dumps(dict(receipt,status="COMPILED_VALIDATED",
        compatibility=args.kind in COMPAT,differential_accepted=False,
        physical_execution=False)),flush=True)
if __name__=="__main__":main()
