"""Native-only language learning assay against an already qualified LILA weld.

Build the experimental Rust consumer, acquire the new counted context
credit from original train, restore the sidecar, compare development
and free-running generation. No device setup, shader build or CI.
"""
from pathlib import Path
import argparse, hashlib, json, subprocess, time

ROOT=Path(__file__).resolve().parents[1]

def sha(p):
    h=hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda:f.read(1<<20),b""):h.update(chunk)
    return h.hexdigest()

def read(p):return json.loads(p.read_text())

def require(ok,message):
    if not ok:raise RuntimeError(message)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--handoff",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--tokenizer",type=Path)
    a=p.parse_args()
    h=read(a.handoff);out=a.output.resolve()
    require(h["status"] in ("PASS_BOUNDED_HOST_CANDIDATE","PASS_BOUNDED_HOST_AND_DISPLAY_REGISTERED"),"existing host candidate required")
    integrated=Path(h["integrated"]);prepared=Path(h["prepared"]);base=Path(h["model"])
    require(sha(integrated/"receipt.json")==h["integrated_sha256"],"original integrated receipt")
    require(sha(prepared/"manifest.json")==h["prepared_sha256"],"original prepared manifest")
    q=read(integrated/"receipt.json");m=read(prepared/"manifest.json")
    require(q["status"]=="PASS_HOST_INTEGRATED_ONLY" and q["training_identity"]==m["training_identity"],"original weld identity")
    require(sha(base)==h["model_sha256"]==q["model_sha256"],"original model bytes")
    train=prepared/"train.tokens";dev=prepared/"development.tokens"
    require(sha(train)==m["splits"]["train"]["sha256"] and sha(dev)==m["splits"]["development"]["sha256"],"original source splits")
    require(sha(base.with_suffix(".evidence"))==sha(train),"original weld evidence")
    require(not out.is_relative_to(ROOT),"output outside source checkout")
    out.mkdir(parents=True,exist_ok=False)
    head=subprocess.check_output(["git","rev-parse","HEAD"],cwd=ROOT,text=True,timeout=5).strip()
    elapsed={}
    def run(name,cmd):
        began=time.monotonic()
        with (out/(name+".stdout")).open("xb") as f,(out/(name+".stderr")).open("xb") as e:
            subprocess.run(list(map(str,cmd)),cwd=ROOT,stdout=f,stderr=e,check=True,timeout=90)
        elapsed[name]=time.monotonic()-began
    target=out/"rust"
    run("build",["cargo","build","--offline","--release","--manifest-path",ROOT/"native_fourier/Cargo.toml","--target-dir",target,"--bin","x369_corpus"])
    binary=target/"release/x369_corpus";sidecar=out/"context.x369";identity=m["training_identity"]
    limits=["4000000","800000000","16"]
    run("learn",[binary,"history-weld-context-persist",train,dev,identity,base,sidecar,*limits])
    run("reopen",[binary,"history-weld-context-reopen","-",dev,identity,base,sidecar,*limits])
    report=read(out/"learn.stdout")
    require(report==read(out/"reopen.stdout"),"native sidecar reopen")
    original=read(integrated/"persist/stdout.jsonl")
    require(report["baseline_exact"]==original["exact"] and report["tokens"]==original["tokens"],"same original development baseline")
    if a.tokenizer:
        require(sha(a.tokenizer)==m["tokenizer_sha256"],"original tokenizer")
        import sentencepiece as spm
        tok=spm.SentencePieceProcessor(model_proto=a.tokenizer.read_bytes())
        decoded=[{k:tok.decode(v) for k,v in sample.items()} for sample in report["samples"]]
        (out/"decoded-samples.json").write_text(json.dumps(decoded,ensure_ascii=False,indent=2)+"\n")
    receipt=dict(schema="x369.context-residual-assay.v1",status="PASS_NATIVE_EXPERIMENT",
        core_head=head,base_model_sha256=sha(base),training_identity=identity,
        prepared_sha256=h["prepared_sha256"],context_model_sha256=sha(sidecar),
        context_credit_sha256=sha(sidecar.with_suffix(".credit")),elapsed_seconds=elapsed,
        report=report,gpu_executed=False,counts_as_new_source_training=False)
    (out/"receipt.json").write_text(json.dumps(receipt,sort_keys=True,indent=2)+"\n")
    print(json.dumps({k:v for k,v in report.items() if k!="samples"},sort_keys=True))
    print("receipt:",out/"receipt.json")

if __name__=="__main__":main()
