"""Bounded fit-only MP nomination on the existing SLR moment/occurrence panel.

Reuse the original DASHI MP numerical owner at its immutable source pin.
The block circular-shift reference is conditional on represented, contiguous
source runs. It is not an IID test, finite p-value, semantic authority, or
permission to omit any consumer-relevant coordinate.
"""
from pathlib import Path
import argparse, hashlib, json, math, subprocess, sys, types
import numpy as np

PIN="e8982e96cb6d26d80f4fd09d6eae11917c57f3a5"
SEED=369
REPS=63
MAX_ROWS=4096

def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def require(ok,msg):
    if not ok:raise ValueError(msg)

def donor(root):
    raw=subprocess.check_output(["git","show",PIN+":scripts/pnf_marchenko_pastur_numeric.py"],
                                cwd=root,timeout=5)
    m=types.ModuleType("x369_pinned_mp_numeric")
    sys.modules[m.__name__]=m
    exec(compile(raw,"pinned_pnf_marchenko_pastur_numeric.py","exec"),m.__dict__)
    return m,hashlib.sha256(raw).hexdigest()

def choose_blocks(rows,p,seed):
    by_window={};seen=set()
    for row in rows:
        o=row["owner"];asset=o["asset"];group=o["group"];start=o["window_start"];pos=o["position"]
        key=(asset,pos)
        cols=row["columns"]
        require(group%5>=2 and pos>start and key not in seen and
                cols==sorted(set(cols)) and all(type(i) is int and 0<=i<p for i in cols),
                "invalid represented source coordinate")
        seen.add(key);by_window.setdefault((asset,group,start),[]).append((pos,cols))
    blocks=[]
    for (asset,group,start),items in by_window.items():
        items.sort(key=lambda x:x[0]);run=[]
        for pos,cols in items:
            if run and pos!=run[-1][0]+1:
                if len(run)>=2:blocks.append((asset,group,start,run))
                run=[]
            run.append((pos,cols))
        if len(run)>=2:blocks.append((asset,group,start,run))
    # Deterministic round-robin across source assets; keep whole contiguous
    # blocks and do not let a long document monopolize the null reference.
    by_asset={}
    for block in blocks:by_asset.setdefault(block[0],[]).append(block)
    order=lambda obj:hashlib.sha256((str(seed)+repr(obj)).encode()).digest()
    for items in by_asset.values():items.sort(key=lambda b:order((b[2],b[3][0][0])))
    assets=sorted(by_asset,key=order);selected=[];n=0
    for i in range(max((len(v) for v in by_asset.values()),default=0)):
        for asset in assets:
            if i>=len(by_asset[asset]):continue
            block=by_asset[asset][i]
            if n+len(block[3])<=MAX_ROWS:
                selected.append(block);n+=len(block[3])
        if n==MAX_ROWS:break
    x=np.zeros((n,p),dtype=np.float64);slices=[];groups=set();cursor=0
    for asset,group,_,items in selected:
        groups.add(group)
        for j,(_,cols) in enumerate(items):x[cursor+j,cols]=1
        slices.append(slice(cursor,cursor+len(items)));cursor+=len(items)
    return x,slices,groups,len(seen)

def propose(rows,panel,mp):
    cols=panel["columns"];n=panel["n"];p=len(cols)
    require(type(n) is int and n>=0 and p<=128 and panel["conditional_on_represented"] is True,
            "retained moment scope")
    x,blocks,groups,seen=choose_blocks(rows,p,SEED)
    require(seen==n,"moment/source row coverage")
    out=dict(n=n,p=p,sample_n=len(x),sample_groups=len(groups),sample_blocks=len(blocks),
             selected_columns=[],null_calibrated=False,source_specific_exchangeability_paid=False,
             finite_significance_paid=False,block_shift_reference="contiguous represented original reset-window runs",
             replicates=REPS,seed=SEED)
    if n<2 or p<1:return out
    m=np.array([row[1] for row in cols],dtype=np.float64)
    pairs=np.asarray(panel["pairs"],dtype=np.float64)
    require(pairs.shape==(p,p) and np.array_equal(pairs,pairs.T) and np.array_equal(np.diag(pairs),m)
            and np.all((m>0)&(m<n)),"moment panel extent")
    covariance=(pairs-np.outer(m,m)/n)/(n-1)
    d=np.diag(covariance);c=covariance/np.sqrt(np.outer(d,d))
    full=mp.MPNull(p/(n-1));full_eig=np.linalg.eigvalsh(c)
    require(full_eig[0]>=-1e-8,"retained moment PSD")
    _,clean=mp.clean(c,full)
    out.update(full_iid_edges=list(map(float,full.edges)),full_eigenvalues=full_eig.tolist(),full_cleaning=clean)
    if len(x)<4 or len(groups)<2:return out
    active=np.flatnonzero((x.sum(axis=0)>0)&(x.sum(axis=0)<len(x)))
    if len(active)<2:return out
    x=x[:,active]
    variable=sum(bool(np.any((x[s].sum(axis=0)>0)&(x[s].sum(axis=0)<len(x[s])))) for s in blocks)
    if variable<2:return out
    observed=mp.covariance(x);w,v=np.linalg.eigh(observed)
    null=mp.MPNull(len(active)/(len(x)-1))
    rng=np.random.default_rng(SEED);maxima=[]
    for _ in range(REPS):
        shuffled=x.copy()
        for s in blocks:
            length=s.stop-s.start
            for j in range(x.shape[1]):shuffled[s,j]=np.roll(x[s,j],int(rng.integers(length)))
        maxima.append(float(np.linalg.eigvalsh(mp.covariance(shuffled))[-1]))
    threshold=max(float(null.edges[1]),sorted(maxima)[math.ceil(.95*len(maxima))-1])
    modes=np.flatnonzero(w>threshold)
    load=np.max(v[:,modes]**2,axis=1) if len(modes) else np.zeros(len(active))
    selected=[int(active[i]) for i in range(len(active)) if load[i]>=1/len(active) and
              isinstance(cols[int(active[i])][0],dict) and "Candidate" not in cols[int(active[i])][0]]
    out.update(null_calibrated=True,sample_columns=active.tolist(),sample_eigenvalues=w.tolist(),
               sample_iid_edges=list(map(float,null.edges)),block_shift_maxima=maxima,
               nomination_threshold=threshold,nominated_modes=modes.tolist(),selected_columns=selected)
    return out

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--agda-root",type=Path,required=True)
    p.add_argument("--base-receipt",type=Path,required=True)
    p.add_argument("--base-receipt-sha256",required=True)
    a=p.parse_args();base=a.base_receipt.resolve(strict=True);root=base.parent
    require(base.name=="receipt.json" and sha(base)==a.base_receipt_sha256,"original rank receipt")
    r=json.loads(base.read_text())
    require(r["schema"]=="x369.slr-pnf-rank.v1" and r["rank_mode"]=="full-candidate" and r["semantic_authority"] is False,
            "MP source rank")
    panel=root/"moments.json";rows=root/"panel_rows.jsonl"
    require(sha(panel)==r["moments_sha256"] and sha(rows)==r["panel_rows_sha256"],"native panel bytes")
    mp,donor_sha=donor(a.agda_root.resolve(strict=True))
    with rows.open() as stream:
        receipt=propose((json.loads(line) for line in stream),json.loads(panel.read_text()),mp)
    receipt.update(schema="x369.pnf-mp-proposal.v1",source_rank_receipt_sha256=a.base_receipt_sha256,
                   panel_rows_sha256=r["panel_rows_sha256"],mp_owner_pin=PIN,mp_owner_sha256=donor_sha,
                   candidate_only=True,semantic_authority=False,omission_authority=False)
    require(sha(base)==a.base_receipt_sha256 and sha(panel)==r["moments_sha256"] and sha(rows)==r["panel_rows_sha256"],
            "native panel changed")
    with (root/"spectral.proposal.json").open("x") as f:json.dump(receipt,f,sort_keys=True,indent=2);f.write("\n")

if __name__=="__main__":main()
