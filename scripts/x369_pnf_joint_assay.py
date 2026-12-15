"""Frozen factorial PNF structural projection / architecture rollout assay.

No model or policy fitting on development. Structural ordering is a conditional fit-only policy candidate,
not a learned semantic predicate model. No resident GPU claim.
"""
from pathlib import Path
import argparse,json,subprocess,time
from x369_context_residual_assay import sha,read,require
ROOT=Path(__file__).resolve().parents[1]

# Do not regress the already-qualified rollout improvement to the weaker
# pre-rollout baseline. Execution and frozen-policy quality remain separate.
def quality(x, baseline, rollout):
    return (all(x[k]==rollout[k] for k in ("prompts","tokens","prefix_tokens")) and
            x["repeated_prompts"]<=min(baseline["repeated_prompts"],rollout["repeated_prompts"]) and
            x["repeated_8grams"]<=rollout["repeated_8grams"] and
            x["unique_token_sum"]>=max(baseline["unique_token_sum"],rollout["unique_token_sum"]) and
            x["supported_pairs"]>=rollout["supported_pairs"] and
            x["prefix_hits"]>=rollout["prefix_hits"])

def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("handoff","context-receipt","architecture-receipt","rollout-receipt","output"):
        p.add_argument("--"+name,type=Path,required=True)
    p.add_argument("--pnf-rank-receipt",type=Path)
    p.add_argument("--pnf-rank-receipt-sha256")
    a=p.parse_args()
    require((a.pnf_rank_receipt is None)==(a.pnf_rank_receipt_sha256 is None),"rank receipt identity arguments")
    h,c,g,r=map(read,(a.handoff,a.context_receipt,a.architecture_receipt,a.rollout_receipt))
    require(c["status"]=="PASS_NATIVE_EXPERIMENT" and g["status"]=="PASS_NATIVE_ARCHITECTURE_ASSAY"
        and r["status"]=="PASS_NATIVE_ROLLOUT_ASSAY","frozen native receipts")
    require(h["status"] in ("PASS_BOUNDED_HOST_CANDIDATE","PASS_BOUNDED_HOST_AND_DISPLAY_REGISTERED"),"host handoff")
    prepared=Path(h["prepared"]);base=Path(h["model"])
    manifest=read(prepared/"manifest.json");identity=manifest["training_identity"]
    require(all(v["training_identity"]==identity for v in (c,g,r)),"training identity")
    require(sha(prepared/"manifest.json")==h["prepared_sha256"]==c["prepared_sha256"]==r["prepared_sha256"],"prepared identity")
    dev=prepared/"development.tokens";train=prepared/"train.tokens"
    require(sha(dev)==manifest["splits"]["development"]["sha256"] and sha(train)==manifest["splits"]["train"]["sha256"],"source splits")
    context=a.context_receipt.resolve().parent/"context.x369"
    arch=a.architecture_receipt.resolve().parent/"architecture.x369"
    rollout=a.rollout_receipt.resolve().parent/"rollout.x369"
    require(sha(base)==h["model_sha256"]==c["base_model_sha256"]==g["base_model_sha256"]==r["base_model_sha256"],"weld identity")
    require(sha(context)==c["context_model_sha256"]==g["context_model_sha256"]==r["context_model_sha256"],"context identity")
    require(sha(context.with_suffix(".credit"))==c["context_credit_sha256"]==r["context_credit_sha256"],"context credit")
    require(sha(arch)==g["architecture_sha256"] and sha(arch.with_suffix(".credit"))==g["architecture_credit_sha256"],"architecture identity")
    require(sha(rollout)==r["policy_sha256"],"rollout identity")
    frozen={str(x):sha(x) for x in (base,context,context.with_suffix(".credit"),arch,arch.with_suffix(".credit"),rollout,dev,train)}
    rank=None;rank_receipt=None
    if a.pnf_rank_receipt is not None:
        rp=a.pnf_rank_receipt.resolve(strict=True)
        require(sha(rp)==a.pnf_rank_receipt_sha256,"SLR rank receipt digest")
        rank_receipt=read(rp)
        require(rank_receipt["schema"]=="x369.slr-pnf-rank.v1" and
                rank_receipt["slr_pin"]=="807d4f62bde9eeff36108a1491dd886a2e746db9" and
                rank_receipt["training_identity"]==identity and rank_receipt["train_sha256"]==sha(train) and
                rank_receipt["vocab"]==manifest["vocab"] and rank_receipt["semantic_authority"] is False and
                rank_receipt["fit_transitions"]==rank_receipt["represented_transitions"]+rank_receipt["unresolved_transitions"],
                "SLR rank scope")
        rank=rp.parent/"rank.x369"
        for name,k in (("rank.x369","rank_sha256"),("postings.jsonl","postings_sha256"),
                       ("dependencies.jsonl","dependencies_sha256"),("moments.json","moments_sha256")):
            file=rp.parent/name;require(sha(file)==rank_receipt[k],"SLR attachment artifact identity")
            frozen[str(file)]=rank_receipt[k]
        frozen[str(rp)]=a.pnf_rank_receipt_sha256

    out=a.output.resolve();require(not out.is_relative_to(ROOT),"output outside checkout");out.mkdir(parents=True,exist_ok=False)
    elapsed={}
    def run(name,cmd):
        began=time.monotonic()
        with (out/(name+".stdout")).open("xb") as f,(out/(name+".stderr")).open("xb") as e:
            subprocess.run(list(map(str,cmd)),cwd=ROOT,stdout=f,stderr=e,check=True,timeout=90)
        elapsed[name]=time.monotonic()-began
    target=out/"rust";binary=target/"release/x369_corpus"
    cargo=["--offline","--manifest-path",ROOT/"native_fourier/Cargo.toml","--target-dir",target]
    receipt=dict(schema="x369.pnf-joint-assay.v1",status="INCOMPLETE",training_identity=identity,
        core_head=subprocess.check_output(["git","rev-parse","HEAD"],cwd=ROOT,text=True,timeout=5).strip(),
        frozen_sha256=frozen,gpu_executed=False,counts_as_new_source_training=False,elapsed_seconds=elapsed)
    def save():
        tmp=out/"receipt.tmp";tmp.write_text(json.dumps(receipt,sort_keys=True,indent=2)+"\n");tmp.replace(out/"receipt.json")
    save()
    run("build",["cargo","build","--release",*cargo,"--bin","x369_corpus"])
    run("architecture-tests",["cargo","test",*cargo,"--lib","x369_architecture"])
    run("rollout-tests",["cargo","test",*cargo,"--lib","x369_rollout"])
    limits=["4000000","800000000","16"]
    policy=out/"pnf-rollout.x369"
    run("acquire",[binary,"history-weld-pnf-joint-acquire",train,identity,base,context,context.with_suffix(".credit"),arch,arch.with_suffix(".credit"),policy,*limits])
    acquisition=read(out/"acquire.stdout")
    receipt.update(acquisition=acquisition,policy_sha256=sha(policy),status="POLICY_FROZEN")
    save()
    learned_cmd=[binary,"history-weld-pnf-learned-report",dev,identity,base,context,arch,policy,*limits]
    run("learned",learned_cmd);run("learned-reopen",learned_cmd)
    learned=read(out/"learned.stdout")
    require(learned==read(out/"learned-reopen.stdout") and sha(policy)==receipt["policy_sha256"],"learned replay")
    require(all(learned[k]==acquisition[k] for k in ("selected","horizon","structural")),"frozen joint selection")
    receipt["learned"]=learned;save()
    run("witness",[binary,"history-weld-pnf-witness-report",train,dev,identity,base,context,arch,*limits])
    witness=read(out/"witness.stdout")
    require(witness["observed"]+witness["unresolved"]==len(witness["demands"]),"witness partition")
    require(all((row["count"]>0 and "first_group" in row and "first_scan_ordinal" in row) if row["status"]=="observed" else (row["count"]==0 and row["status"]=="unresolved") for row in witness["demands"]),"witness status")
    receipt["structural_witness"]=witness;save()
    command=[binary,"history-weld-pnf-joint-report",dev,identity,base,context,arch,rollout,*limits]
    run("report",command);run("reopen",command)
    report=read(out/"report.stdout");receipt["report"]=report;save()
    require(report==read(out/"reopen.stdout") and all(sha(Path(k))==v for k,v in frozen.items()),"frozen replay")
    old=g["report"];rr=r["report"]
    require(report["teacher_tokens"]==old["tokens"] and report["context_exact"]==old["context_exact"] and report["architecture_exact"]==old["exact"],"teacher forced controls")
    require(report["horizon"]==rr["horizon"] and report["context"]==rr["context"] and report["context_rollout"]==rr["rollout"],"context rollout controls")
    require(report["architecture"]["repeated_prompts"]==old["repeated_8gram_prompts"] and report["architecture"]["unique_token_sum"]==old["unique_token_sum"],"architecture controls")
    require(0<len(report["samples"])==len(old["samples"])==len(rr["samples"]),"frozen sample coverage")
    for arow,brow in zip(old["samples"],report["samples"]):
        require(arow["prompt_ids"]==brow["prompt_ids"] and arow["tokens"]==brow["architecture"],"architecture sample parity")
    for arow,brow in zip(rr["samples"],report["samples"]):
        require(arow["prompt_ids"]==brow["prompt_ids"] and arow["tokens"]==brow["context_rollout"],"rollout sample parity")
    # Admission separated from execution, no post-hoc policy selection.
    if rank is not None:
        sp=out/"semantic-rollout.x369"
        run("semantic-acquire",[binary,"history-weld-pnf-semantic-acquire",train,identity,base,context,context.with_suffix(".credit"),arch,arch.with_suffix(".credit"),sp,rank,*limits])
        sa=read(out/"semantic-acquire.stdout")
        receipt.update(semantic_acquisition=sa,slr_rank=rank_receipt,semantic_policy_sha256=sha(sp))
        save()
        semantic_cmd=[binary,"history-weld-pnf-semantic-report",dev,identity,base,context,arch,sp,rank,*limits]
        run("semantic-report",semantic_cmd);run("semantic-reopen",semantic_cmd)
        sr=read(out/"semantic-report.stdout")
        require(sr==read(out/"semantic-reopen.stdout") and sha(sp)==receipt["semantic_policy_sha256"] and
                all(sa[k]==sr[k] for k in ("selected","horizon","structural")),"semantic frozen replay")
        # Fixed same-horizon lexical/structural comparison, not development
        # selection: the control policy is the already frozen semantic choice.
        control=out/"semantic-same-horizon-control.x369"
        with control.open("x") as f:f.write(f"X369PNFROLLOUT1 {identity} {sa['selected']}\n")
        run("semantic-control",[binary,"history-weld-pnf-learned-report",dev,identity,base,context,arch,control,*limits])
        control_metrics=read(out/"semantic-control.stdout")["metrics"]
        sm=sr["metrics"]
        improvement=(quality(sm,control_metrics,control_metrics) and
                     any(sm[k]!=control_metrics[k] for k in ("repeated_prompts","repeated_8grams","unique_token_sum","supported_pairs","prefix_hits")))
        receipt.update(semantic_report=sr,semantic_same_horizon_control=control_metrics,
            semantic_quality_pass=(sa["semantic_admitted"] is True and rank_receipt["represented_transitions"]>0 and
                improvement and quality(sm,rr["baseline"],rr["rollout"]) and
                quality(sm,learned["metrics"],learned["metrics"])))
        require(all(sha(Path(k))==v for k,v in frozen.items()),"semantic frozen artifact change")
        save()
    receipt.update(status="PASS_NATIVE_PNF_JOINT_ASSAY",joint_quality_pass=quality(report["architecture_rollout"],rr["baseline"],rr["rollout"]),
        structural_quality_pass=quality(report["structural_rollout"],rr["baseline"],rr["rollout"]),
        learned_quality_pass=quality(learned["metrics"],rr["baseline"],rr["rollout"]))
    save()
    print(json.dumps({k:v for k,v in receipt.items() if k!="report"},sort_keys=True))
    print(json.dumps({k:v for k,v in report.items() if k!="samples"},sort_keys=True))
if __name__=="__main__":main()
