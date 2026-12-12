"""Bounded host-only P0 acceptance orchestration over existing owners.

Never launches Vulkan, GPU benchmarks, CI or resets. Fixture schedules are
not native Rust schedules. Compiled SPIR-V interpreter checks are opt-in.
Every invocation creates fresh per-step logs and incrementally checkpoints.
"""
import argparse,json,os,subprocess,sys,time,shutil
from pathlib import Path
from gpu_dashi_shader_build import FP,INTEGER

ROOT=Path(__file__).resolve().parent
def main():
    ap=argparse.ArgumentParser()
    g=ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--fixture",action="store_true");g.add_argument("--rust",type=Path)
    ap.add_argument("--compiled",action="store_true")
    ap.add_argument("--output",type=Path,required=True)
    ap.add_argument("--timeout",type=int,default=90)
    args=ap.parse_args()
    if not 1<=args.timeout<=90:ap.error("timeout must be in 1..90 seconds")
    if args.rust and not args.rust.is_file():ap.error("Rust schedule binary missing")
    out=args.output.resolve();out.mkdir(parents=True,exist_ok=False)
    mode=["--fixture"] if args.fixture else ["--rust",str(args.rust.resolve())]
    steps=[("check_dashi_constructor_admission.py",mode+["--suite","all"]),
           ("check_dashi_geometric_constructor_admission.py",mode),
           ("check_dashi_quotient_constructor_admission.py",mode),
           ("check_dashi_cached_constructor_admission.py",[])]
    steps += [(name,[]) for name in (
        "check_dashi_descriptor_admission.py","check_dashi_metadata_admission.py",
        "check_dashi_producer_admission.py","check_dashi_prefix_receipts.py",
        "check_dashi_geometry_admission.py","check_dashi_tensor_character_admission.py",
        "check_dashi_tensor_request.py","check_dashi_successor_admission.py",
        "check_dashi_refinement_layout.py","check_dashi_refinement_graph.py",
        "check_dashi_cached_query.py","check_dashi_resident_lease_model.py",
        "check_dashi_vkfft_strict_owner.py","check_dashi_fourier_word_admission.py",
        "check_dashi_spirv_scalar_model.py","check_dashi_spirv_dispatch_model.py",
        "check_dashi_spirv_extended_model.py","check_dashi_shader_build.py")]
    steps.append(("check_dashi_spirv_sparse_dispatch.py",["--synthetic-only"]))
    if args.rust:steps.append(("check_dashi_fourier_native.py",mode))
    steps.append(("check_dashi_heisenberg.py",["--fixture"] if args.fixture else ["--rust",str(args.rust.resolve().with_name("heisenberg_plan"))]))
    if args.compiled:
        # One bounded subprocess per precision variant; no aggregate timeout
        # masks individual compiler receipts. Both legacy routes are built.
        steps.extend(("check_dashi_shader_variant.py",["--kind",kind,"--precision",precision])
                     for kind in sorted(FP|INTEGER)
                     for precision in (("f32","f64") if kind in FP else ("u32",)))
    if args.compiled:steps += [(name,[]) for name in (
        "check_dashi_spirv_geometry.py","check_dashi_spirv_dispatch.py",
        "check_dashi_spirv_extension_dispatch.py","check_dashi_spirv_sparse_dispatch.py")]
    production="check_dashi_spirv_production_dispatch.py"
    if args.compiled:steps.append((production,["--list-cases"]))
    manifest=None;expected_kinds=set();accepted={}
    receipt={"schedule":"fixture" if args.fixture else "rust","compiled_requested":args.compiled,
             "physical_execution":False,"timeout_seconds":args.timeout,"steps":[]}
    def save():
        tmp=out/"receipt.tmp";tmp.write_text(json.dumps(receipt,indent=2)+"\n")
        os.replace(tmp,out/"receipt.json")
    save()
    for name,argv in steps:
        suffix="-"+"-".join(argv[1::2]) if name=="check_dashi_shader_variant.py" else "-synthetic" if argv==["--synthetic-only"] else ""
        if name==production:suffix="-manifest" if argv==["--list-cases"] else "-case-"+argv[1]
        log=out/(name+suffix+".log");start=time.monotonic()
        row={"script":name,"args":argv,"log":log.name,"status":"RUNNING"}
        receipt["steps"].append(row);save()
        with log.open("wb") as stream:
            if not (ROOT/name).is_file():
                row["status"]="BLOCKED_MISSING_SOURCE"
            elif name=="check_dashi_shader_variant.py" and any(not shutil.which(t) for t in ("glslc","spirv-val")):
                row["status"]="BLOCKED_TOOLCHAIN"
            elif name in ("check_dashi_spirv_geometry.py","check_dashi_spirv_dispatch.py","check_dashi_spirv_extension_dispatch.py","check_dashi_spirv_production_dispatch.py","check_dashi_spirv_sparse_dispatch.py") and argv!=["--synthetic-only"] and any(not shutil.which(t) for t in ("glslc","spirv-val","spirv-dis")):
                row["status"]="BLOCKED_TOOLCHAIN"
            else:
                try:
                    result=subprocess.run([sys.executable,str(ROOT/name),*argv],cwd=ROOT,
                        stdout=stream,stderr=subprocess.STDOUT,timeout=args.timeout)
                    row["returncode"]=result.returncode
                    row["status"]="PASS_STEP" if result.returncode==0 else "FAIL"
                except subprocess.TimeoutExpired:row["status"]="TIMEOUT"
        if name==production and row["status"]=="PASS_STEP":
            try:
                last=json.loads(log.read_text().splitlines()[-1])
                if last.get("physical_execution") is not False:raise ValueError("host-only receipt required")
                if argv==["--list-cases"]:
                    if last.get("status")!="PRODUCTION_CASE_MANIFEST":raise ValueError("missing production manifest")
                    entries=last["manifest"];kinds=set(last["expected_kinds"])
                    if not isinstance(entries,list) or not entries or not kinds:raise ValueError("empty production inventory")
                    if any(not isinstance(e,dict) or not isinstance(e.get("kinds"),list)
                           or not e["kinds"] or not set(e["kinds"])<=kinds for e in entries):
                        raise ValueError("invalid case inventory")
                    manifest=entries;expected_kinds=kinds
                    receipt["production_manifest"]={"cases":len(manifest),"expected_kinds":sorted(expected_kinds)}
                    steps.extend((production,["--case",str(i)]) for i in range(len(manifest)))
                else:
                    i=int(argv[1])
                    if (manifest is None or i in accepted or last.get("status")!="PASS_COMPILED_PRODUCTION_CASE"
                        or last.get("case_index")!=i or last.get("manifest_cases")!=len(manifest)
                        or last.get("label")!=manifest[i] or last.get("cases")!=1
                        or last.get("stages")!=len(manifest[i]["kinds"])
                        or last.get("kinds")!=sorted(set(manifest[i]["kinds"]))):
                        raise ValueError("incomplete or mismatched production case")
                    accepted[i]=last
                    row["production_case"]=last
            except (ValueError,TypeError,KeyError,IndexError,OSError) as exc:
                row["status"]="FAIL_RECEIPT";row["receipt_error"]=str(exc)
        row["seconds"]=time.monotonic()-start
        save()
        print(json.dumps(row),flush=True)
    production_ok=True
    if args.compiled:
        covered={k for case in accepted.values() for k in case["kinds"]}
        missing_cases=sorted(set(range(len(manifest or [])))-set(accepted))
        production_ok=(manifest is not None and not missing_cases and covered==expected_kinds)
        receipt["production_dispatch"]={"status":"PASS" if production_ok else "INCOMPLETE_OR_FAILED",
            "expected_cases":len(manifest or []),"accepted_cases":len(accepted),
            "missing_cases":missing_cases,"stages":sum(c["stages"] for c in accepted.values()),
            "covered_kinds":sorted(covered),"missing_kinds":sorted(expected_kinds-covered),
            "physical_execution":False}
    receipt["status"]="PASS_SELECTED_HOST_STEPS" if production_ok and all(r["status"]=="PASS_STEP" for r in receipt["steps"]) else "INCOMPLETE_OR_FAILED"
    save()
    return int(receipt["status"]!="PASS_SELECTED_HOST_STEPS")
if __name__=="__main__":raise SystemExit(main())
