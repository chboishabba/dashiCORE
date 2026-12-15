"""Native LILA trajectory assay, using the frozen +94 context checkpoint.

No acquisition of another next-token model, no GPU/driver qualification.
Only the generation receiver is trained on original training prompts.
"""
from pathlib import Path
import argparse, hashlib, json, subprocess, time
from x369_context_residual_assay import sha, read, require

ROOT=Path(__file__).resolve().parents[1]

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--handoff",type=Path,required=True)
    p.add_argument("--context-receipt",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--vocab",type=Path,help="original morpheme vocabulary text, one token per line")
    a=p.parse_args()
    h=read(a.handoff);c=read(a.context_receipt);out=a.output.resolve()
    require(c["status"]=="PASS_NATIVE_EXPERIMENT","frozen context checkpoint")
    require(h["status"] in ("PASS_BOUNDED_HOST_CANDIDATE","PASS_BOUNDED_HOST_AND_DISPLAY_REGISTERED"),"original host qualification")
    prepared=Path(h["prepared"]);base=Path(h["model"]);integrated=Path(h["integrated"])
    require(sha(integrated/"receipt.json")==h["integrated_sha256"],"original integrated receipt")
    require(sha(prepared/"manifest.json")==h["prepared_sha256"]==c["prepared_sha256"],"original prepared identity")
    m=read(prepared/"manifest.json");identity=m["training_identity"]
    require(identity==c["training_identity"],"context training identity")
    require(sha(base)==h["model_sha256"]==c["base_model_sha256"],"original weld identity")
    train=prepared/"train.tokens";dev=prepared/"development.tokens"
    require(sha(train)==m["splits"]["train"]["sha256"] and sha(dev)==m["splits"]["development"]["sha256"],"source split identity")
    source=a.context_receipt.resolve().parent
    model=source/"context.x369";credit=source/"context.credit"
    require(sha(model)==c["context_model_sha256"] and sha(credit)==c["context_credit_sha256"],"frozen context artifacts")
    require(not out.is_relative_to(ROOT),"output outside source tree")
    out.mkdir(parents=True,exist_ok=False)
    elapsed={}
    def run(name,cmd):
        began=time.monotonic()
        with (out/(name+".stdout")).open("xb") as f,(out/(name+".stderr")).open("xb") as e:
            subprocess.run(list(map(str,cmd)),cwd=ROOT,stdout=f,stderr=e,check=True,timeout=90)
        elapsed[name]=time.monotonic()-began
    def save(data):
        tmp=out/"receipt.tmp";tmp.write_text(json.dumps(data,sort_keys=True,indent=2)+"\n")
        tmp.replace(out/"receipt.json")
    head=subprocess.check_output(["git","rev-parse","HEAD"],cwd=ROOT,text=True,timeout=5).strip()
    receipt=dict(schema="x369.context-rollout-assay.v1",status="INCOMPLETE",core_head=head,
        training_identity=identity,prepared_sha256=h["prepared_sha256"],base_model_sha256=sha(base),
        context_model_sha256=sha(model),context_credit_sha256=sha(credit),
        gpu_executed=False,counts_as_new_source_training=False,elapsed_seconds=elapsed)
    save(receipt)
    target=out/"rust"
    run("build",["cargo","build","--offline","--release","--manifest-path",ROOT/"native_fourier/Cargo.toml","--target-dir",target,"--bin","x369_corpus"])
    binary=target/"release/x369_corpus";policy=out/"rollout.x369"
    limits=["4000000","800000000","16"]
    run("acquire",[binary,"history-weld-context-rollout-acquire",train,identity,base,model,credit,policy,*limits])
    acquisition=read(out/"acquire.stdout")
    receipt.update(acquisition=acquisition,policy_sha256=sha(policy),status="POLICY_FROZEN")
    save(receipt)
    # No policy selection based on development results.
    run("report",[binary,"history-weld-context-rollout-report",dev,identity,base,model,policy,*limits])
    report=read(out/"report.stdout")
    require(report["selected"]==acquisition["selected"],"frozen policy selection")
    old=c["report"]
    require(report["teacher_forced_exact"]==old["exact"] and report["teacher_forced_tokens"]==old["tokens"]
        and report["teacher_forced_gain"]==old["gain"] and report["teacher_forced_loss"]==old["loss"],"frozen next-token learner")
    require(report["baseline"]["repeated_prompts"]==old["baseline_repeated_8gram_prompts"] and
        report["context"]["repeated_prompts"]==old["repeated_8gram_prompts"] and
        report["context"]["unique_token_sum"]==old["unique_token_sum"],"original free-running controls")
    if a.vocab:
        # Optional display only: no tokenizer or decoded sample enters learning.
        vocab=a.vocab.read_text().splitlines()
        def decode(ids):
            return "".join(vocab[i].split("\t",1)[0] if 0<=i<len(vocab) else f"<{i}>" for i in ids).replace("▁"," ")
        (out/"decoded-samples.json").write_text(json.dumps([{k:decode(v) for k,v in row.items()} for row in report["samples"]],ensure_ascii=False,indent=2)+"\n")
    receipt.update(report=report,status="PASS_NATIVE_ROLLOUT_ASSAY")
    save(receipt)
    print(json.dumps({k:v for k,v in report.items() if k!="samples"},sort_keys=True))
    print("acquisition:",json.dumps(acquisition,sort_keys=True))
    print("receipt:",out/"receipt.json")

if __name__=="__main__":main()
