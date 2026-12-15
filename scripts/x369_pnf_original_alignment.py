"""Reopen the ORIGINAL Leech corpus windows into exact Unicode source coordinates.

Local orchestration only: reuse the pinned Leech admission and SentencePiece
coordinate owners. Never decode token IDs as a substitute for source bytes,
retokenize a window in isolation, or attach future annotations to a prefix.
Canonical text copies are local, permission-restricted SLR ingest inputs.
"""
from pathlib import Path
import argparse, hashlib, json, os, struct, subprocess, sys

LEECH_PIN = "17142bce086d39d6224c2d3ef12221000f9cc693"
SPLITS = ("train", "development", "heldout")

def sha(raw):
    return hashlib.sha256(raw).hexdigest()

def require(ok, message):
    if not ok:
        raise ValueError(message)

def verified(path, expected):
    raw = path.read_bytes()
    require(sha(raw) == expected, "digest mismatch: " + path.name)
    return raw

def history(raw):
    head, body = raw.split(b"\n", 1)
    tag, vocab, count, length = head.decode("ascii").split()
    vocab, count, length = map(int, (vocab, count, length))
    require(tag == "X369HISTORY1" and 2 <= vocab <= 65536 and
            count > 0 and 2 <= length <= 4096 and count*length <= 2000000,
            "history extent")
    stride = 4 + 2*length
    require(len(body) == stride*count, "history byte extent")
    for row in struct.iter_unpack("<I" + "H"*length, body):
        require(all(y < vocab for y in row[1:]), "history token range")
        yield row[0], row[1:]

def align_rows(index, wire, documents, split):
    """documents maps asset -> (token IDs, Unicode spans, metadata)."""
    require(len(index) == len(wire), "row inventory extent")
    groups = {a:i for i,a in enumerate(sorted({loc["asset"] for loc in index}))}
    seen = set()
    for row, (loc, (group, tokens)) in enumerate(zip(index, wire)):
        asset, start = loc["asset"], loc["token_start"]
        ids, spans, meta = documents[asset]
        require(meta["split"] == split and meta["family"] == loc["family"] and
                group == groups[asset] and type(start) is int and start >= 0 and
                (asset,start) not in seen, "original group/position identity")
        seen.add((asset,start))
        require(tuple(ids[start:start+len(tokens)]) == tuple(tokens),
                "original tokenizer/window identity")
        selected = spans[start:start+len(tokens)]
        require(len(selected) == len(tokens), "source span extent")
        yield dict(split=split,row=row,group=group,asset=asset,token_start=start,
                   tokens=[[y,lo,hi] for y,(lo,hi) in zip(tokens,selected)])

def write_private(path, data):
    with os.fdopen(os.open(path, os.O_CREAT|os.O_EXCL|os.O_WRONLY, 0o600),"wb") as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())

def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("leech-root","asset-root","manifest","windows","prepared","tokenizer","output"):
        p.add_argument("--"+name,type=Path,required=True)
    p.add_argument("--prepared-sha256",required=True)
    a=p.parse_args()
    leech=a.leech_root.resolve(strict=True)
    require(subprocess.check_output(["git","rev-parse","HEAD"],cwd=leech,text=True,timeout=5).strip()
            == LEECH_PIN, "Leech source pin")
    donor_paths=["scripts/x369_corpus_admission.py","scripts/spm_original_source_coordinates.py"]
    require(not subprocess.check_output(["git","diff","HEAD","--",*donor_paths],cwd=leech,timeout=5),
            "modified Leech donor")
    sys.path.insert(0,str(leech))
    from scripts.x369_corpus_admission import admit, strict_json
    from scripts.spm_original_source_coordinates import (
        original_sentencepiece_pieces, normalize_sentencepiece_piece_spans)
    import sentencepiece as spm
    prepared_raw=verified(a.prepared/"manifest.json",a.prepared_sha256)
    m=json.loads(prepared_raw)
    require(m["architecture"]=="history-v1" and m["schema"]=="x369.native-corpus.v1",
            "prepared history contract")
    provenance_raw=verified(a.windows/"provenance.json",m["source_provenance_sha256"])
    q=json.loads(provenance_raw)
    require(q["schema"]=="x369.local-token-windows.v1" and
            q["manifest_sha256"]==m["manifest_sha256"] and q["tokenizer_sha256"]==m["tokenizer_sha256"] and
            q["length"]==m["original_row_length"] and q["vocab"]==m["vocab"],
            "original provenance contract")
    raw=verified(a.manifest,m["manifest_sha256"])
    root=a.asset_root.resolve(strict=True)
    admit(raw,root)
    tok=spm.SentencePieceProcessor(model_proto=verified(a.tokenizer,m["tokenizer_sha256"]))
    require(tok.get_piece_size()==m["vocab"],"vocabulary")
    require(q.get("gpt_format") in ("reviewed-json","plain-text"),"source projection mode")
    assets={x["id"]:x for x in strict_json(raw)["assets"]}
    chosen={loc["asset"] for split in SPLITS for loc in q["index"][split]}
    require(chosen<=assets.keys(),"unknown selected asset")
    out=a.output.resolve()
    out.mkdir(mode=0o700,parents=False,exist_ok=False)
    canonical=out/"canonical"; canonical.mkdir(mode=0o700)
    documents={}
    for ordinal, asset in enumerate(sorted(chosen)):
        x=assets[asset]; path=(root/x["path"]).resolve(strict=True)
        require(path.is_relative_to(root),"asset escaped root")
        data=verified(path,x["sha256"]); text=data.decode("utf-8")
        if x["family"]=="gpt" and q["gpt_format"]=="reviewed-json":
            j=strict_json(data)
            require(set(j)=={"role","parts"} and j["role"] in ("user","assistant") and
                    isinstance(j["parts"],list) and all(isinstance(s,str) for s in j["parts"]),
                    "reviewed GPT projection")
            text=j["role"]+":\n"+"\n".join(j["parts"])
        pieces=original_sentencepiece_pieces(tok,text)
        spans,unit=normalize_sentencepiece_piece_spans(text,pieces)
        ids=[p.id for p in pieces]
        require(ids==list(tok.encode(text)), "tokenizer proto/id disagreement")
        projected=text.encode("utf-8")
        target=canonical/("%08d.txt"%ordinal)
        write_private(target,projected)
        meta=dict(asset=asset,family=x["family"],split=x["split"],revision=x["revision"],
                  lineage=x["lineage"],asset_sha256=x["sha256"],canonical_sha256=sha(projected),
                  codepoints=len(text),canonical_path=str(target.relative_to(out)),span_unit=unit)
        documents[asset]=(ids,spans,meta)
    rows=0
    with os.fdopen(os.open(out/"rows.jsonl",os.O_CREAT|os.O_EXCL|os.O_WRONLY,0o600),"wb") as f:
        for split in SPLITS:
            s=m["splits"][split]
            require(s["source_array_sha256"]==q["array_sha256"][split],"array lineage")
            wire=list(history(verified(a.prepared/(split+".tokens"),s["sha256"])))
            require(len(wire)==q["counts"][split]==s["windows"] and
                    all(len(t)==q["length"] for _,t in wire),"split extent")
            for row in align_rows(q["index"][split],wire,documents,split):
                f.write((json.dumps(row,separators=(",",":"))+"\n").encode())
                rows+=1
        f.flush();os.fsync(f.fileno())
    receipt=dict(schema="x369.original-pnf-alignment.v1",prepared_sha256=a.prepared_sha256,
                 training_identity=m["training_identity"],tokenizer_sha256=m["tokenizer_sha256"],
                 source_provenance_sha256=m["source_provenance_sha256"],leech_pin=LEECH_PIN,
                 vocab=m["vocab"],split_sha256={s:m["splits"][s]["sha256"] for s in SPLITS},
                 rows=rows,rows_sha256=sha((out/"rows.jsonl").read_bytes()),
                 documents=[v[2] for v in documents.values()],semantic_authority=False)
    write_private(out/"receipt.json",(json.dumps(receipt,sort_keys=True,indent=2)+"\n").encode())

if __name__=="__main__":
    main()
