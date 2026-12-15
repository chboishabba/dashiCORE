"""Local bounded SLR original-source acquisition and native LILA attachment.

The source-map is a source-owner receipt mapping selected fit assets to their
ALREADY registered SLR revision/parser run. The SLR parser worker must have
produced actual original observations. No invented parser, no cloud upload.
Fresh output, per-page checkpoints, 90 second subprocess limits.
"""
from pathlib import Path
import argparse, hashlib, json, subprocess, os, sys

PIN="6e88fc4ccd07044d6d3310b8e13b6cdcc1008bff"
ROOT=Path(__file__).resolve().parents[1]

def sha(path):
    h=hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda:f.read(1<<20),b""):h.update(block)
    return h.hexdigest()

def require(ok,msg):
    if not ok:raise ValueError(msg)

def read(path,expected=None):
    if expected is not None:require(sha(path)==expected,"digest mismatch: "+path.name)
    return json.loads(path.read_text())

def publish(path,obj):
    with path.open("x",encoding="utf-8") as f:
        json.dump(obj,f,sort_keys=True,indent=2);f.write("\n");f.flush();os.fsync(f.fileno())

def run(cmd,cwd):
    return subprocess.run(list(map(str,cmd)),cwd=cwd,check=True,timeout=90,
                          stdout=subprocess.PIPE,stderr=subprocess.PIPE).stdout

def main():
    p=argparse.ArgumentParser(description=__doc__)
    for n in ("alignment-receipt","source-map","slr-root","agda-root","output"):
        p.add_argument("--"+n,type=Path,required=True)
    for n in ("alignment-receipt-sha256","source-map-sha256"):
        p.add_argument("--"+n,required=True)
    a=p.parse_args()
    slr=a.slr_root.resolve(strict=True)
    require(slr==(ROOT.parent/"slr").resolve(strict=True),"native bridge sibling SLR checkout")
    require(run(["git","rev-parse","HEAD"],slr).decode().strip()==PIN and
            not run(["git","status","--porcelain","--untracked-files=no"],slr),"exact clean SLR donor")
    alignment=a.alignment_receipt.resolve(strict=True);ar=read(alignment,a.alignment_receipt_sha256)
    source=read(a.source_map,a.source_map_sha256)
    require(ar["schema"]=="x369.original-pnf-alignment.v1" and source["schema"]=="x369.slr-original-source-map.v1"
            and source["alignment_sha256"]==a.alignment_receipt_sha256,"source-map scope")
    rows=alignment.parent/"rows.jsonl"
    require(sha(rows)==ar["rows_sha256"],"alignment rows")
    fit=set()
    with rows.open() as f:
        for line in f:
            r=json.loads(line)
            if r["split"]=="train" and r["group"]%5>=2:fit.add(r["asset"])
    docs={d["asset"]:d for d in ar["documents"]}
    mapped={d["asset"]:d for d in source["assets"]}
    require(len(mapped)==len(source["assets"]) and set(mapped)==fit,"exact fit asset source map")
    require(all(mapped[x]["canonical_sha256"]==docs[x]["canonical_sha256"] for x in fit),"source byte correspondence")
    out=a.output.resolve();require(not out.is_relative_to(ROOT) and not out.is_relative_to(slr),"output outside checkouts")
    out.mkdir(mode=0o700,parents=False,exist_ok=False)
    slices=out/"slices";slices.mkdir(mode=0o700)
    target=out/"slr-build"
    run(["cargo","build","--offline","--release","--manifest-path",slr/"Cargo.toml",
         "--target-dir",target,"-p","sensiblaw-cli","--bin","sensiblaw"],slr)
    cli=target/"release/sensiblaw"
    bindings=[]
    for ordinal,asset in enumerate(sorted(fit)):
        b=mapped[asset];rev=b["source_revision_ref"];parser=b["original_parser_run_ref"]
        require(isinstance(rev,str) and rev and isinstance(parser,str) and parser,"original source IDs")
        first=0;inventory=None;pages=[]
        while True:
            raw=run([cli,"numeric-pnf-native","direct-inspect",rev,parser,first,64],slr)
            d=json.loads(raw)
            require(d["schema"]=="slr-direct-numeric-candidate-slice-v1" and d["candidate_only"] is True and
                    d["source_revision_ref"]==rev and d["original_parser_run_ref"]==parser and
                    d["original_source_sha256"]==docs[asset]["canonical_sha256"] and
                    d["first_sentence"]==first,"SLR page source identity")
            key=(d["source_inventory_sha256"],d["numeric_run_ref"],d["source_document_ref"],d["represented_sentence_count"])
            require(key[0] and (inventory is None or key==inventory),"SLR inventory fence")
            inventory=key
            nxt=d["next_sentence"]
            require(nxt==first+len(d["sentences"]) and first<=nxt<=key[3],"SLR page cursor")
            file=slices/f"{ordinal:08d}-{first:08d}.json"
            with file.open("xb") as f:f.write(raw);f.flush();os.fsync(f.fileno())
            pages.append(dict(path=str(file.relative_to(out)),sha256=sha(file)))
            if nxt==key[3]:break
            require(nxt>first,"SLR original parser not complete")
            first=nxt
        bindings.append(dict(asset=asset,source_revision_ref=rev,original_parser_run_ref=parser,slices=pages))
        publish(out/f"asset-{ordinal:08d}.json",bindings[-1])
    binding_file=out/"bindings.json"
    publish(binding_file,dict(schema="x369.slr-source-bindings.v1",alignment_sha256=a.alignment_receipt_sha256,
                              slr_pin=PIN,assets=bindings))
    bridge_target=out/"bridge-build"
    manifest=ROOT/"native_pnf_bridge/Cargo.toml"
    cargo=["--offline","--manifest-path",manifest,"--target-dir",bridge_target]
    run(["cargo","test",*cargo],ROOT)
    run(["cargo","build","--release",*cargo],ROOT)
    run([bridge_target/"release/dashi-lila-pnf-attachment",alignment,a.alignment_receipt_sha256,
         binding_file,sha(binding_file),out/"rank"],ROOT)
    require(sha(alignment)==a.alignment_receipt_sha256 and sha(a.source_map)==a.source_map_sha256,"source changed")
    base=out/"rank/receipt.json";proposal=base.parent/"spectral.proposal.json"
    run([sys.executable,ROOT/"scripts/x369_pnf_mp_propose.py","--agda-root",a.agda_root.resolve(strict=True),
         "--base-receipt",base,"--base-receipt-sha256",sha(base)],ROOT)
    run([bridge_target/"release/dashi-lila-pnf-attachment","spectral-rank",base,sha(base),proposal,sha(proposal)],ROOT)
    spectral=base.parent/"spectral.receipt.json"
    print(json.dumps(dict(rank_receipt=str(base),rank_receipt_sha256=sha(base),
                          spectral_rank_receipt=str(spectral),spectral_rank_receipt_sha256=sha(spectral)),sort_keys=True))

if __name__=="__main__":main()
