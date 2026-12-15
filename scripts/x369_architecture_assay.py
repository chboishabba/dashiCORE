"""Separate native architecture max-cut assay on frozen context artifacts."""
from pathlib import Path
import argparse,json,subprocess,time
from x369_context_residual_assay import sha,read,require
ROOT=Path(__file__).resolve().parents[1]

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--handoff",type=Path,required=True)
    p.add_argument("--context-receipt",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    a=p.parse_args()
    h=read(a.handoff);c=read(a.context_receipt);out=a.output.resolve()
    require(c["status"]=="PASS_NATIVE_EXPERIMENT","frozen context assay")
    require(h["status"] in ("PASS_BOUNDED_HOST_CANDIDATE","PASS_BOUNDED_HOST_AND_DISPLAY_REGISTERED"),"host handoff")
    base=Path(h["model"]);prepared=Path(h["prepared"])
    require(sha(base)==h["model_sha256"]==c["base_model_sha256"],"base identity")
    require(sha(prepared/"manifest.json")==h["prepared_sha256"]==c["prepared_sha256"],"prepared identity")
    manifest=read(prepared/"manifest.json");identity=manifest["training_identity"]
    require(identity==c["training_identity"],"training identity")
    train=prepared/"train.tokens";dev=prepared/"development.tokens"
    require(sha(train)==manifest["splits"]["train"]["sha256"] and sha(dev)==manifest["splits"]["development"]["sha256"],"source splits")
    model=a.context_receipt.resolve().parent/"context.x369";credit=model.with_suffix(".credit")
    require(sha(model)==c["context_model_sha256"] and sha(credit)==c["context_credit_sha256"],"frozen context bytes")
    require(not out.is_relative_to(ROOT),"output outside checkout")
    out.mkdir(parents=True,exist_ok=False)
    elapsed={}
    def run(name,cmd):
        began=time.monotonic()
        with (out/(name+".stdout")).open("xb") as f,(out/(name+".stderr")).open("xb") as e:
            subprocess.run(list(map(str,cmd)),cwd=ROOT,stdout=f,stderr=e,check=True,timeout=90)
        elapsed[name]=time.monotonic()-began
    target=out/"rust";binary=target/"release/x369_corpus"
    run("build",["cargo","build","--offline","--release","--manifest-path",ROOT/"native_fourier/Cargo.toml","--target-dir",target,"--bin","x369_corpus"])
    run("tests",["cargo","test","--offline","--manifest-path",ROOT/"native_fourier/Cargo.toml","--target-dir",target,"--lib","x369_architecture"])
    policy=out/"architecture.x369";limits=["4000000","800000000","16"]
    run("acquire",[binary,"history-weld-architecture-acquire",train,identity,base,model,credit,policy,*limits])
    frozen=sha(policy)
    run("report",[binary,"history-weld-architecture-report",dev,identity,base,model,policy,*limits])
    run("reopen",[binary,"history-weld-architecture-report",dev,identity,base,model,policy,*limits])
    report=read(out/"report.stdout")
    require(report==read(out/"reopen.stdout") and sha(policy)==frozen,"architecture persistence")
    require(report["context_exact"]==c["report"]["exact"] and report["tokens"]==c["report"]["tokens"] and report["context_repeated_8gram_prompts"]==c["report"]["repeated_8gram_prompts"] and report["context_unique_token_sum"]==c["report"]["unique_token_sum"],"frozen context controls")
    receipt=dict(schema="x369.architecture-assay.v1",status="PASS_NATIVE_ARCHITECTURE_ASSAY",
        core_head=subprocess.check_output(["git","rev-parse","HEAD"],cwd=ROOT,text=True,timeout=5).strip(),
        training_identity=identity,base_model_sha256=sha(base),context_model_sha256=sha(model),
        architecture_sha256=frozen,architecture_credit_sha256=sha(policy.with_suffix(".credit")),gpu_executed=False,counts_as_new_source_training=False,elapsed_seconds=elapsed,report=report)
    (out/"receipt.json").write_text(json.dumps(receipt,sort_keys=True,indent=2)+"\n")
    print(json.dumps({k:v for k,v in report.items() if k!="samples"},sort_keys=True))
if __name__=="__main__":main()
